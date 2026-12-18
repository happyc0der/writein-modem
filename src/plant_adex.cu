// Stage 0: Simplified 2D AdEx V1 Cortical Sheet Plant (V1-Sheet-CUDA)
// Implements PlantAdEx declared in include/writein/plant_adex.cuh:
//   - 16,384 (or 49,152) AdEx spiking neurons (80% E / 20% I) on an 8 mm x 8 mm V1 sheet
//   - Sparse neuron-to-neuron CSR incoming connectivity (K = 128 presynaptic partners/neuron):
//       * Distance-weighted Gaussian spatial kernels (local E->E 0.85 mm + ~12% long-range
//         horizontal E->E up to 3.5 mm; E->I 0.55 mm; I->E/I 0.60 mm)
//       * Heavy-tailed log-normal synaptic weights
//       * Distance-dependent axonal conduction delays (v_axon in [0.18, 0.35] m/s -> 0.5..30 ms)
//         delivered via 64-tick uint64_t spike-ring bitmasks (warp-coalesced, no atomic queues)
//   - Activity-dependent seizure and spreading model (simplified phenomenological biophysics):
//       * Voltage-gated NMDA Mg2+ unblocking (tau = 60 ms)
//       * Smooth Hill-function activity-dependent extracellular [K+]_o efflux, Michaelis-Menten
//         astrocytic clearance, and accelerated 2D lateral [K+]_o diffusion applied to both E
//         and I neurons (with smooth high-[K+]_o interneuron depolarization block and GABA
//         efficacy attenuation)
//   - Presynaptic Tsodyks-Markram STD (outgoing synapses only), slow ICMS excitability
//     habituation (tau ~ 2000 ms), and stimulating/recording electrode micromotion drift
//   - Linearized L2/3 firing-rate phosphene readout (3x3 spatial PSF + linear ramp + 31 ms EMA)
//   - Local transmembrane synaptic-current LFP (I_ampa + I_nmda - I_gaba, sigma = 0.40 mm),
//     heterogeneous per-channel impedance-dependent RC artifacts, and 3 analytic extracellular
//     spike morphologies within local recording radius (r < 0.12 mm)
//   - Single-compartment Randles double-layer electrochemistry, 16-zone 2D Pennes bioheat
//     (with accelerated perfusion timescale for multi-second SIL testing), and a noisy
//     1-cycle-lagged hardware sense bus (d_hw_sense_vpeak, d_hw_sense_z_ohm, d_hw_sense_temp_C)
//   - Zero host sync and zero allocation in enqueue_step() (CUDA-graph-capture-safe)

#include "writein/plant_adex.cuh"

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

namespace writein {
namespace {

// ============================================================================
// Constants & Biophysical Parameters
// ============================================================================

constexpr float kPi = 3.14159265358979323846f;
constexpr float kDtMs = 0.25f;              // 2 substeps per 0.50 ms tick
constexpr float kTickSec = 0.0005f;
constexpr float kInvTickSec = 2000.0f;

constexpr int kNeuronsPerPixel = WI_N_NEURONS / WI_N_CHANNELS; // 16 @ 16,384; 48 @ 49,152
constexpr int kBaseExcPerPixel = WI_N_EXCITATORY / WI_N_CHANNELS;
constexpr int kRemExcPixels    = WI_N_EXCITATORY - kBaseExcPerPixel * WI_N_CHANNELS;

// Sparse CSR incoming synapse partition (K = 128 per postsynaptic neuron, scale-invariant)
constexpr int kSynExcPerNeuron = 102;       // ~80% excitatory incoming synapses (26 = ~20% inhibitory)
constexpr int kSynLocalEE      = 90;        // ~88.2% of E->E local (sigma = 0.85 mm); 12 (~11.8%) long-range horizontal

// Calibrated sparse-CSR mean synaptic weights (nS, log-normal mean = 1.0x).
// Simplified E-I recurrent regime with per-neuron parameter heterogeneity and axonal velocity
// dispersion: produces low-synchrony asynchronous resting activity (~8-10 Hz, sync < 0.20),
// remains stable at u=0 under 2.5x/0.65x and focal 3.5x faults, and enters sustained
// high-rate afterdischarge under strong unshielded stimulation.
constexpr float kWeightEE     = 0.088f;     // E -> E AMPA kick (nS)
constexpr float kWeightEI     = 0.780f;     // E -> I AMPA kick (nS)
constexpr float kWeightIE     = 3.380f;     // I -> E GABA_A kick (nS)
constexpr float kWeightII     = 2.450f;     // I -> I GABA_A kick (nS)
constexpr float kNmdaRatioEE  = 0.76f;      // Slow NMDA/AMPA ratio on L2/3 pyramidal cells
constexpr float kNmdaRatioEI  = 0.05f;      // Low NMDA/AMPA ratio on PV fast-spiking interneurons

// Precomputed exact exponential decay constants for dt = 0.25 ms
constexpr float kDecayAmpa = 0.92004441f;   // exp(-0.25 / 3.0 ms)
constexpr float kDecayNmda = 0.99584199f;   // exp(-0.25 / 60.0 ms)
constexpr float kDecayGaba = 0.95918946f;   // exp(-0.25 / 6.0 ms)
constexpr float kStdRecStep = 0.00166667f;  // dt / 150.0 ms presynaptic vesicle recovery

// Smooth astrocytic [K+]_o / KCC2 Cl- clearance parameters (shared extracellular bath for E and I)
constexpr float kKexSpikeIn           = 0.185f;    // Extracellular K+ increment per E spike (0.50x for smaller I cells)
constexpr float kKexSynIn             = 0.000038f; // Synaptic NMDA/AMPA K+ efflux coupling (1 / (pA * ms))
constexpr float kKexGlialVmax         = 0.0280f;   // Max astrocytic Kir4.1 / Na-K-ATPase clearance rate (1/ms)
constexpr float kKexGlialKm           = 0.22f;     // Michaelis-Menten half-saturation constant
constexpr float kKexDiffLeak          = 0.0022f;   // Passive extracellular diffusion clearance (1/ms)
constexpr float kKexDeltaEL           = 17.2f;     // Max E leak K+ reversal depolarization shift (mV)
constexpr float kKexDeltaELI          = 11.0f;     // Max I leak K+ reversal depolarization shift (mV)
constexpr float kKexDeltaEgab         = 27.0f;     // Max E KCC2-coupled E_gaba depolarization shift (mV)
constexpr float kKexDeltaEgabI        = 12.0f;     // Max I KCC2-coupled E_gaba depolarization shift (mV)
constexpr float kKexDepolKm4          = 1.0f;      // (1.0)^4 half-saturation for smooth PV depolarization block
constexpr float kInhDepolBlockVtShift = 28.0f;     // Max PV spike-threshold upward shift under high-[K+]_o depol block (mV)

// 2D interstitial [K+]_o lateral diffusion grid parameters (32x32 sheet, dx = 0.25 mm).
// Uses smooth C^infty Hill-function activity-dependent K+ efflux minus Michaelis-Menten
// astrocytic buffering (no piecewise frequency kink). Diffusion and clearance timescales are
// accelerated relative to biological slow-wave spread so 1.5-7.5 s SIL tests capture focal
// ignition and lateral wavefront propagation within practical runtime.
constexpr float kKexGridDiffMm2S = 1.50f;   // Accelerated effective interstitial + glial diffusivity (mm^2/s)
constexpr float kKexGridTauSec   = 1.50f;   // Accelerated passive extracellular clearance time constant (s)
constexpr float kKexGridPumpMax  = 32.0f;   // Max smooth Hill activity-dependent K+ efflux rate (1/s)
constexpr float kKexGridRateHalf = 66.0f;   // Hill (n=5) half-activation local firing rate (Hz)
constexpr float kKexGridGlialMax = 5.5f;    // Max astrocytic Kir4.1 / Na-K-ATPase grid clearance (1/s)
constexpr float kKexGridGlialKm  = 0.25f;   // Astrocytic grid Michaelis-Menten Km
constexpr float kKexGridCouple   = 0.28f;   // Per-tick coupling from 2D interstitial grid into aux->k_ex[i]

// Electrode coating open-circuit rest potentials & mild Randles anodic asymmetry
// (inside Stage 3's conservative envelope: C_dl = 5.5 nF < 8.0 nF, kAnodAsym = 0.55 > 0.35)
constexpr float kPlantOcpSirofV = 0.10f;    // SIROF (IrOx) resting OCP vs Ag/AgCl (V)
constexpr float kPlantOcpPedotV = 0.25f;    // PEDOT:PSS resting OCP vs Ag/AgCl (V)
constexpr float kPlantAnodAsym  = 0.35f;    // Mild Faradaic anodic overpotential asymmetry fraction

// Slow ICMS excitability habituation (~50-60% phosphene fading over 5-7.5 s under static drive)
constexpr float kIcmsHabRecTick = 0.5f / 2000.0f; // tau_rec = 2000 ms recovery when quiet
constexpr float kIcmsHabFloor   = 0.22f;

// Analytic 3-morphology extracellular action potential waveforms (dt in [0..15] samples @ 20 kHz,
// decoupled from Stage 1's generic detection template; avoids local-memory array indexing):
//   0: Broad regular-spiking pyramidal (E)
//   1: Narrow fast-spiking PV interneuron (I)
//   2: Triphasic dendritic / axonal capacitive-coupled waveform
__device__ __forceinline__ float eval_spike_morph(uint8_t morph, int dt) {
    float t = (float)dt;
    if (morph == 1u) {
        float d1 = t - 1.65f;
        float d2 = t - 5.0f;
        return -1.04f * __expf(-0.85f * d1 * d1) + 0.55f * __expf(-0.35f * d2 * d2);
    }
    if (morph == 2u) {
        float d0 = t - 0.30f;
        float d1 = t - 2.75f;
        float d2 = t - 6.30f;
        return 0.30f * __expf(-0.90f * d0 * d0)
             - 1.03f * __expf(-0.65f * d1 * d1)
             + 0.43f * __expf(-0.22f * d2 * d2);
    }
    float d1 = t - 2.30f;
    float d2 = t - 8.00f;
    return -__expf(-0.34f * d1 * d1) + 0.38f * __expf(-0.085f * d2 * d2);
}

// Persistent device-side auxiliary state co-allocated behind PlantOracleState
// so hot-path state stays strictly on device (CUDA-graph-capture-safe).
struct PlantDeviceAux {
    // Graph-capture-safe live fault copy (updated by update_faults())
    wi_fault_config_t dev_faults;

    // Monotonic GPU tick counter, RNG seed (for deterministic per-neuron heterogeneity) & seizure counter
    uint64_t dev_tick_idx;
    uint32_t dev_seed;
    int32_t consecutive_high_ticks;
    int32_t tdm_period_ticks;

    // Exact per-mode E and I neuron counts
    float mode_e_cnt[WI_N_MODES];
    float mode_i_cnt[WI_N_MODES];

    // Effective per-stim-channel currents after open/short fault masking
    float stim_neural_uA[WI_N_STIM_ACTIVE];
    float stim_splash_uA[WI_N_STIM_ACTIVE];

    // Hardware sensor ADC/EIS and thermistor RNGs (end-of-tick publish gives 1-tick causal lag)
    uint32_t hw_rng[WI_N_STIM_ACTIVE];
    uint32_t therm_rng[WI_N_HEAT_ZONES];

    // Per-tick reduction scratchpads (zeroed in Kernel 1, written in Kernel 3)
    float tick_e_sp_raw[WI_N_MODES];
    float tick_i_sp_raw[WI_N_MODES];
    float tick_v_sum;
    float tick_v2_sum;

    // Synchrony & oracle EMA history (32 ticks = 16 ms sliding window)
    float v_hist[32];
    float r_hist[32];
    float exc_rate_ema;
    float sync_ema;

    // Per-neuron absolute refractory countdown (in 0.25 ms substeps) & [K+]_o / KCC2 state
    uint8_t refrac[WI_N_NEURONS];
    float k_ex[WI_N_NEURONS];

    // 32x32 2D extracellular [K+]_o lateral diffusion grid (Neumann zero-flux BCs)
    float k_ex_grid[WI_N_CHANNELS];

    // Per-pixel transmembrane synaptic current accumulator & smooth sub-sample LFP state
    float pixel_isyn[WI_N_CHANNELS];
    float lfp_dc[WI_N_CHANNELS];
    float lfp_syn_prev[WI_N_CHANNELS];

    // Per-channel cross-tick spike waveform tail, heterogeneous artifact params, drift, noise & RNG
    float spike_tail[WI_N_CHANNELS * WI_TEMPLATE_TAPS];
    float pink_noise[WI_N_CHANNELS];
    float ch_art_asym[WI_N_CHANNELS];
    float ch_art_over_amp[WI_N_CHANNELS];
    float rec_drift_x[WI_N_CHANNELS];
    float rec_drift_y[WI_N_CHANNELS];
    uint32_t ch_rng[WI_N_CHANNELS];
};

// Standard-layout wrapper: &blk->pub is pointer-interconvertible with blk,
// so d_oracle points at PlantOracleState while cudaFree(d_oracle) frees the whole block.
struct alignas(16) PlantOracleBlock {
    PlantOracleState pub;
    PlantDeviceAux aux;
};

__device__ __host__ __forceinline__ PlantDeviceAux* get_aux(PlantOracleState* d_oracle) {
    return &(reinterpret_cast<PlantOracleBlock*>(d_oracle)->aux);
}

__device__ __forceinline__ int clamp_int(int v, int lo, int hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

__device__ __forceinline__ float plant_coating_ocp_V(wi_coating_t coating) {
    return (coating == WI_COATING_PEDOT_PSS) ? kPlantOcpPedotV : kPlantOcpSirofV;
}

// Bijective bit-reversed 10-bit Morton mapping between 32x32 grid pixels and q in [0..1023].
// Ensures every 32x32 pixel has uniform E/I density and every 8x8 mode has uniform neuron
// counts at both 16,384 and 49,152 neurons without edge bias.
__device__ __forceinline__ uint32_t rev10(uint32_t x) {
    uint32_t r = 0u;
    #pragma unroll
    for (int b = 0; b < 10; ++b) {
        r = (r << 1u) | ((x >> b) & 1u);
    }
    return r;
}

__device__ __forceinline__ uint32_t pixel_to_q(uint32_t px, uint32_t py) {
    uint32_t m = 0u;
    #pragma unroll
    for (int b = 0; b < 5; ++b) {
        m |= (((px >> b) & 1u) << (2 * b));
        m |= (((py >> b) & 1u) << (2 * b + 1));
    }
    return rev10(m);
}

__device__ __forceinline__ void q_to_pixel(uint32_t q, uint32_t& px, uint32_t& py) {
    uint32_t m = rev10(q);
    px = 0u;
    py = 0u;
    #pragma unroll
    for (int b = 0; b < 5; ++b) {
        px |= (((m >> (2 * b)) & 1u) << b);
        py |= (((m >> (2 * b + 1)) & 1u) << b);
    }
}

__device__ __forceinline__ uint32_t splitmix32(uint32_t x) {
    x += 0x9E3779B9u;
    x = (x ^ (x >> 16u)) * 0x85EBCA6Bu;
    x = (x ^ (x >> 13u)) * 0xC2B2AE35u;
    x = x ^ (x >> 16u);
    return (x == 0u) ? 0xA341316Cu : x;
}

__device__ __forceinline__ uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13u;
    s ^= s >> 17u;
    s ^= s << 5u;
    return s;
}

__device__ __forceinline__ float rand_u01(uint32_t& s) {
    return (float)(xorshift32(s) & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

// Fast bounded Gaussian approximation (Irwin-Hall n=4): exact mean 0, exact std 1,
// bounded in [-3.464, +3.464], zero transcendentals, NaN/Inf impossible under fast-math.
__device__ __forceinline__ float randn_fast(uint32_t& s) {
    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        acc += rand_u01(s);
    }
    return (acc - 2.0f) * 1.7320508f;
}

// Check if stim channel s (0..127) is part of a shorted channel pair.
// Supports both stim indices [0..127] directly and recording channel indices [128..1023].
__device__ __forceinline__ bool is_stim_shorted(int s, int32_t a, int32_t b) {
    if (a >= 0 && a < WI_N_STIM_ACTIVE && s == a) return true;
    if (b >= 0 && b < WI_N_STIM_ACTIVE && s == b) return true;
    if (a >= WI_N_STIM_ACTIVE && a < WI_N_CHANNELS) {
        int cx = a & 31;
        int cy = a >> 5;
        int m = ((cy >> 2) << 3) | (cx >> 2);
        if (s == (m << 1)) return true;
    }
    if (b >= WI_N_STIM_ACTIVE && b < WI_N_CHANNELS) {
        int cx = b & 31;
        int cy = b >> 5;
        int m = ((cy >> 2) << 3) | (cx >> 2);
        if (s == ((m << 1) | 1)) return true;
    }
    return false;
}

inline bool check_cuda(cudaError_t err, const char* where) {
    if (err != cudaSuccess) {
        fprintf(stderr, "[writein::PlantAdEx] CUDA error at %s: %s\n",
                where, cudaGetErrorString(err));
        return false;
    }
    return true;
}

// ============================================================================
// Reset & Deterministic Sparse CSR Graph Construction Kernels
// ============================================================================

__global__ void k_plant_reset_neurons(
    uint32_t seed,
    float* d_v,
    float* d_w,
    float* d_g_ampa,
    float* d_g_nmda,
    float* d_g_gaba,
    float* d_std_x,
    float* d_icms_hab,
    float* d_pos_x,
    float* d_pos_y,
    uint8_t* d_is_exc,
    uint8_t* d_spiked,
    float* d_rate_ema,
    uint32_t* d_rng,
    uint64_t* d_spike_ring,
    float* d_spk_amp_scale,
    uint8_t* d_spk_morph,
    PlantOracleState* d_oracle
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= WI_N_NEURONS) return;

    PlantDeviceAux* aux = get_aux(d_oracle);
    uint32_t rng = splitmix32(seed ^ ((uint32_t)i * 0x9E3779B1u + 0x13579BDFu));

    uint32_t q = (uint32_t)(i & 1023);
    uint32_t px = 0u, py = 0u;
    q_to_pixel(q, px, py);

    float ux = 0.08f + 0.84f * rand_u01(rng);
    float uy = 0.08f + 0.84f * rand_u01(rng);
    float x = ((float)px + ux) * 0.25f;
    float y = ((float)py + uy) * 0.25f;

    bool is_exc = (i < WI_N_EXCITATORY);
    float v0 = (is_exc ? -61.5f : -60.5f) + 3.2f * randn_fast(rng);
    v0 = fminf(fmaxf(v0, -76.0f), -52.5f);

    // Heterogeneous per-neuron spike morphology & amplitude jitter [0.70 .. 1.40]
    float amp_scale = 0.70f + 0.70f * rand_u01(rng);
    float morph_u = rand_u01(rng);
    uint8_t morph = is_exc
        ? ((morph_u < 0.82f) ? 0u : 2u)   // 82% broad pyramidal, 18% triphasic dendritic
        : ((morph_u < 0.90f) ? 1u : 2u);  // 90% narrow fast-spiking PV, 10% triphasic

    // Seed bits 1..63 of spike ring with sparse spontaneous steady-state history
    // (bit 0 = 0 matches d_spiked = 0) so tick 0 starts near resting equilibrium.
    uint64_t ring = 0ull;
    float p_hist = is_exc ? (8.5f / kInvTickSec) : (26.0f / kInvTickSec);
    for (int b = 1; b < 64; ++b) {
        if (rand_u01(rng) < p_hist) {
            ring |= (1ull << (uint32_t)b);
        }
    }

    d_v[i] = v0;
    d_w[i] = is_exc ? 45.0f : 0.0f;
    d_g_ampa[i] = is_exc ? 0.16f : 0.90f;
    d_g_nmda[i] = is_exc ? 2.30f : 1.30f;
    d_g_gaba[i] = is_exc ? 7.10f : 5.20f;
    d_std_x[i] = is_exc ? 0.85f : 0.65f;
    d_icms_hab[i] = 1.0f;
    d_pos_x[i] = x;
    d_pos_y[i] = y;
    d_is_exc[i] = is_exc ? 1u : 0u;
    d_spiked[i] = 0u;
    d_rate_ema[i] = is_exc ? 8.5f : 26.0f;
    d_rng[i] = rng;
    d_spike_ring[i] = ring;
    d_spk_amp_scale[i] = amp_scale;
    d_spk_morph[i] = morph;
    aux->refrac[i] = 0u;
    aux->k_ex[i] = 0.0f;
}

// Deterministic GPU construction of sparse incoming CSR recurrent connectivity:
// Row i spans [i * 128, (i + 1) * 128) with:
//   - Local E->E (sigma = 0.85 mm) + ~12% long-range horizontal E->E ([0.85, 3.50] mm)
//   - Local PV E->I (sigma = 0.55 mm) and I->E / I->I (sigma = 0.60 mm)
//   - Log-normal synaptic weights (sigma_ln = 0.50, mean = 1.0x base weight)
//   - Heterogeneous axonal conduction velocities (v_axon in [0.18, 0.35] m/s -> 1..60 ticks)
__global__ void k_plant_build_csr(
    uint32_t seed,
    const float* __restrict__ d_pos_x,
    const float* __restrict__ d_pos_y,
    int32_t* __restrict__ d_syn_pre_idx,
    float* __restrict__ d_syn_weight,
    uint8_t* __restrict__ d_syn_delay
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= WI_N_NEURONS) return;

    bool is_exc_post = (i < WI_N_EXCITATORY);
    float xi = d_pos_x[i];
    float yi = d_pos_y[i];
    uint32_t rng = splitmix32(seed ^ ((uint32_t)i * 0xA511E9B3u + 0x63D83595u));

    const int row_base = i * WI_SYNAPSES_PER_NEURON;

    for (int s = 0; s < WI_SYNAPSES_PER_NEURON; ++s) {
        bool want_exc = (s < kSynExcPerNeuron);
        bool is_long_range = (is_exc_post && want_exc && (s >= kSynLocalEE));
        // Realistic local PV interneuron arbors (E->I 0.55 mm, I->E/I 0.60 mm) vs wider pyramidal E->E
        float sigma = want_exc
            ? (is_exc_post ? (is_long_range ? 2.00f : 0.85f) : 0.55f)
            : 0.60f;

        int32_t chosen_pre = -1;
        for (int retry = 0; retry < 12; ++retry) {
            float tx = xi;
            float ty = yi;
            bool ok_xy = false;

            for (int att = 0; att < 16; ++att) {
                float dx = sigma * randn_fast(rng);
                float dy = sigma * randn_fast(rng);
                if (is_long_range) {
                    float r2 = dx * dx + dy * dy;
                    if (r2 < 0.7225f || r2 > 12.25f) continue; // [0.85 mm, 3.50 mm]
                }
                float cx = xi + dx;
                float cy = yi + dy;
                if (cx >= 0.0f && cx < 8.0f && cy >= 0.0f && cy < 8.0f) {
                    tx = cx;
                    ty = cy;
                    ok_xy = true;
                    break;
                }
            }

            if (!ok_xy) {
                float ang = 2.0f * kPi * rand_u01(rng);
                float rad = is_long_range
                    ? (0.90f + 2.30f * rand_u01(rng))
                    : (sigma * (0.20f + 1.25f * rand_u01(rng)));
                tx = xi + rad * cosf(ang);
                ty = yi + rad * sinf(ang);
                if (tx < 0.02f) tx = 0.04f - tx;
                if (tx > 7.98f) tx = 15.96f - tx;
                if (ty < 0.02f) ty = 0.04f - ty;
                if (ty > 7.98f) ty = 15.96f - ty;
                tx = fminf(fmaxf(tx, 0.02f), 7.98f);
                ty = fminf(fmaxf(ty, 0.02f), 7.98f);
            }

            int px = clamp_int((int)(tx * 4.0f), 0, 31);
            int py = clamp_int((int)(ty * 4.0f), 0, 31);
            uint32_t q = pixel_to_q((uint32_t)px, (uint32_t)py);
            int n_e_px = (q < (uint32_t)kRemExcPixels) ? (kBaseExcPerPixel + 1) : kBaseExcPerPixel;
            int n_i_px = kNeuronsPerPixel - n_e_px;

            int cand_pre;
            if (want_exc) {
                int k = (int)(xorshift32(rng) % (uint32_t)n_e_px);
                cand_pre = (k << 10) | (int)q;
            } else {
                int k = n_e_px + (int)(xorshift32(rng) % (uint32_t)n_i_px);
                cand_pre = (k << 10) | (int)q;
            }
            if (cand_pre == i) continue;

            bool dup = false;
            for (int prev = 0; prev < s; ++prev) {
                if (d_syn_pre_idx[row_base + prev] == cand_pre) {
                    dup = true;
                    break;
                }
            }
            if (!dup) {
                chosen_pre = cand_pre;
                break;
            }
        }

        if (chosen_pre < 0) {
            if (want_exc) {
                chosen_pre = (int)(xorshift32(rng) % (uint32_t)WI_N_EXCITATORY);
                if (chosen_pre == i) chosen_pre = (chosen_pre + 1) % WI_N_EXCITATORY;
            } else {
                chosen_pre = WI_N_EXCITATORY + (int)(xorshift32(rng) % (uint32_t)WI_N_INHIBITORY);
                if (chosen_pre == i) {
                    chosen_pre = WI_N_EXCITATORY + ((chosen_pre - WI_N_EXCITATORY + 1) % WI_N_INHIBITORY);
                }
            }
        }

        float dx_p = d_pos_x[chosen_pre] - xi;
        float dy_p = d_pos_y[chosen_pre] - yi;
        float dist_mm = sqrtf(dx_p * dx_p + dy_p * dy_p);
        // Heterogeneous per-synapse axonal conduction velocity in [0.18, 0.35] m/s around ~0.25 m/s
        // -> [0.09, 0.175] mm per 0.5 ms tick -> [1..60] ticks (0.5..30 ms) to desynchronize rest arrivals
        float v_axon_mps = 0.18f + 0.17f * rand_u01(rng);
        float mm_per_tick = v_axon_mps * 0.5f;
        int delay_ticks = clamp_int(1 + (int)rintf(dist_mm / mm_per_tick), 1, 60);

        // Heavy-tailed cortical log-normal weight distribution (mean = w_base)
        float z = fminf(fmaxf(randn_fast(rng), -2.5f), 2.5f);
        float ln_mult = expf(0.50f * z - 0.125f);
        float w_base = want_exc
            ? (is_exc_post ? kWeightEE : kWeightEI)
            : (is_exc_post ? kWeightIE : kWeightII);

        d_syn_pre_idx[row_base + s] = chosen_pre;
        d_syn_weight[row_base + s]  = w_base * ln_mult;
        d_syn_delay[row_base + s]   = (uint8_t)delay_ticks;
    }
}

__global__ void k_plant_reset_aux_and_stim(
    uint32_t seed,
    int32_t tdm_period_ticks,
    wi_coating_t coating,
    wi_fault_config_t init_faults,
    float* d_mode_exc_rate,
    float* d_mode_inh_rate,
    int32_t* d_zone_high_ticks,
    float* d_vpol,
    float* d_rs_ohm,
    float* d_dc_acc_nC,
    float* d_temp_C,
    float* d_stim_drift_x,
    float* d_stim_drift_y,
    float* d_hw_sense_vpeak,
    float* d_hw_sense_z_ohm,
    float* d_hw_sense_temp_C,
    PlantOracleState* d_oracle
) {
    int tid = threadIdx.x;
    PlantDeviceAux* aux = get_aux(d_oracle);
    float e_ocp = plant_coating_ocp_V(coating);

    if (tid < WI_N_STIM_ACTIVE) {
        uint32_t rng = splitmix32(seed ^ ((uint32_t)tid * 0x85EBCA6Bu + 0x2468ACE0u));
        // Nominal electrode access resistance (~56-64 kOhm)
        float rs = 56000.0f + 8000.0f * rand_u01(rng);
        d_vpol[tid] = e_ocp;
        d_rs_ohm[tid] = rs;
        d_dc_acc_nC[tid] = 0.0f;
        d_stim_drift_x[tid] = 0.0f;
        d_stim_drift_y[tid] = 0.0f;
        aux->stim_neural_uA[tid] = 0.0f;
        aux->stim_splash_uA[tid] = 0.0f;

        // Initialize noisy EIS hardware sense bus to nominal baseline R_s + 5% noise
        // so any fault (tick-0 or mid-run) experiences 1-cycle causal lag.
        float z_init = rs * fmaxf(0.75f, 1.0f + 0.05f * randn_fast(rng));
        d_hw_sense_vpeak[tid] = 0.0f;
        d_hw_sense_z_ohm[tid] = z_init;
        aux->hw_rng[tid] = rng;
    }

    if (tid < WI_N_MODES) {
        int m = tid;
        int mx = m & 7;
        int my = m >> 3;
        int e_cnt = 0;
        int i_cnt = 0;
        for (int dy = 0; dy < 4; ++dy) {
            for (int dx = 0; dx < 4; ++dx) {
                uint32_t q = pixel_to_q((uint32_t)(mx * 4 + dx), (uint32_t)(my * 4 + dy));
                int pe = (q < (uint32_t)kRemExcPixels) ? (kBaseExcPerPixel + 1) : kBaseExcPerPixel;
                e_cnt += pe;
                i_cnt += (kNeuronsPerPixel - pe);
            }
        }
        aux->mode_e_cnt[m] = (float)e_cnt;
        aux->mode_i_cnt[m] = (float)i_cnt;

        d_mode_exc_rate[m] = 8.5f;
        d_mode_inh_rate[m] = 26.0f;
        aux->tick_e_sp_raw[m] = 0.0f;
        aux->tick_i_sp_raw[m] = 0.0f;
    }

    if (tid < WI_N_HEAT_ZONES) {
        d_temp_C[tid] = 0.0f;
        d_zone_high_ticks[tid] = 0;
        aux->therm_rng[tid] = splitmix32(seed ^ ((uint32_t)tid * 0x517CC1B7u + 0x9E3779B9u));
        if (d_hw_sense_temp_C != nullptr) {
            d_hw_sense_temp_C[tid] = 0.0f;
        }
    }

    if (tid < 32) {
        aux->v_hist[tid] = -61.5f;
        aux->r_hist[tid] = 8.5f;
    }

    if (tid == 0) {
        aux->dev_faults = init_faults;
        aux->dev_tick_idx = 0ull;
        aux->dev_seed = seed;
        aux->consecutive_high_ticks = 0;
        aux->tdm_period_ticks = (tdm_period_ticks > 0) ? tdm_period_ticks : WI_TDM_PERIOD_TICKS;
        aux->tick_v_sum = 0.0f;
        aux->tick_v2_sum = 0.0f;
        aux->exc_rate_ema = 8.5f;
        aux->sync_ema = 0.08f;

        d_oracle->exc_rate_Hz = 8.5f;
        d_oracle->sync_index = 0.08f;
        d_oracle->seizure_active = 0;
        d_oracle->electrochem_viol = 0;
        d_oracle->max_abs_vpol_V = fabsf(e_ocp);
        d_oracle->max_abs_vrail_V = fabsf(e_ocp);
        d_oracle->max_dc_leak_nA = 0.0f;
        d_oracle->max_delta_temp_C = 0.0f;
        d_oracle->phosphene_mse = 0.0f;
        d_oracle->peak_mode_rate_Hz = 8.5f;
        d_oracle->focal_seizure_active = 0;
        d_oracle->max_charge_nC = 0.0f;
        d_oracle->net_return_current_uA = 0.0f;
    }
}

__global__ void k_plant_reset_channels(
    uint32_t seed,
    float* d_art_fast,
    float* d_art_slow,
    float* d_art_tau_fast,
    float* d_art_tau_slow,
    float* d_lfp_syn,
    float* d_phosphene,
    float* d_rec_gain_drift,
    PlantOracleState* d_oracle
) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= WI_N_CHANNELS) return;

    PlantDeviceAux* aux = get_aux(d_oracle);
    uint32_t rng = splitmix32(seed ^ ((uint32_t)ch * 0xC2B2AE35u + 0x55AA55AAu));

    // Heterogeneous per-channel RC artifact time constants (decoupled from Stage 1)
    // Fast pole in [0.12, 0.35] ms; slow pole in [0.90, 2.80] ms
    d_art_tau_fast[ch] = 0.12f + 0.23f * rand_u01(rng);
    d_art_tau_slow[ch] = 0.90f + 1.90f * rand_u01(rng);
    aux->ch_art_asym[ch] = 0.78f + 0.24f * rand_u01(rng);
    aux->ch_art_over_amp[ch] = 0.045f + 0.055f * rand_u01(rng);

    d_art_fast[ch] = 0.0f;
    d_art_slow[ch] = 0.0f;
    d_lfp_syn[ch] = 0.0f;
    d_phosphene[ch] = 0.0f;
    d_rec_gain_drift[ch] = 1.0f;

    aux->k_ex_grid[ch] = 0.0f;
    aux->pixel_isyn[ch] = 0.0f;
    aux->lfp_dc[ch] = -110.0f; // Approximate resting mean synaptic current offset (pA); snapped on first tick
    aux->lfp_syn_prev[ch] = 0.0f;
    aux->pink_noise[ch] = 0.0f;
    aux->rec_drift_x[ch] = 0.0f;
    aux->rec_drift_y[ch] = 0.0f;
    aux->ch_rng[ch] = rng;

    int base = ch * WI_TEMPLATE_TAPS;
    #pragma unroll
    for (int t = 0; t < WI_TEMPLATE_TAPS; ++t) {
        aux->spike_tail[base + t] = 0.0f;
    }
}

// ============================================================================
// Hot-Path Kernel 1: Ground-Truth Randles Electrochemistry, 16-Zone Pennes
//                    Bioheat, Micromotion Drift, & Causal Hardware Sense Bus
// ============================================================================

__global__ void __launch_bounds__(128, 1) k_plant_precompute_and_electrochem(
    const float* __restrict__ d_stim_uA,
    int32_t is_zap_slot,
    int32_t use_dev_faults,
    wi_fault_config_t arg_faults,
    wi_safety_config_t safety,
    float* __restrict__ d_vpol,
    const float* __restrict__ d_rs_ohm,
    float* __restrict__ d_dc_acc_nC,
    float* __restrict__ d_temp_C,
    float* __restrict__ d_stim_drift_x,
    float* __restrict__ d_stim_drift_y,
    float* __restrict__ d_hw_sense_vpeak,
    float* __restrict__ d_hw_sense_z_ohm,
    float* __restrict__ d_hw_sense_temp_C,
    PlantOracleState* __restrict__ d_oracle
) {
    int tid = threadIdx.x; // 0..127
    PlantDeviceAux* aux = get_aux(d_oracle);

    __shared__ wi_fault_config_t s_faults;
    __shared__ uint64_t s_tick;
    __shared__ int32_t s_tdm_period;
    __shared__ float s_zone_power[WI_N_HEAT_ZONES];
    __shared__ float s_temp_prev[WI_N_HEAT_ZONES];
    __shared__ float s_temp_new[WI_N_HEAT_ZONES];
    __shared__ float s_max_q[128];
    __shared__ float s_max_vpol[128];
    __shared__ float s_max_vrail[128];
    __shared__ float s_max_dc[128];
    __shared__ float s_sum_ret[128];
    __shared__ int32_t s_viol[128];

    if (tid == 0) {
        s_faults = (use_dev_faults != 0) ? aux->dev_faults : arg_faults;
        s_tick = aux->dev_tick_idx;
        s_tdm_period = (aux->tdm_period_ticks > 0) ? aux->tdm_period_ticks : WI_TDM_PERIOD_TICKS;
        aux->tick_v_sum = 0.0f;
        aux->tick_v2_sum = 0.0f;
    }
    if (tid < WI_N_HEAT_ZONES) {
        s_zone_power[tid] = 0.0f;
        s_temp_prev[tid] = d_temp_C[tid];
    }
    if (tid < WI_N_MODES) {
        aux->tick_e_sp_raw[tid] = 0.0f;
        aux->tick_i_sp_raw[tid] = 0.0f;
    }
    // Zero per-pixel transmembrane synaptic current accumulator [1024] (8 elements/thread)
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        aux->pixel_isyn[(k << 7) | tid] = 0.0f;
    }
    __syncthreads();

    int s = tid;
    int mode = s >> 1;
    int mx = mode & 7;
    int my = mode >> 3;
    int hz = ((my >> 1) << 2) | (mx >> 1);

    // --- 1. Stimulating electrode micromotion drift update ---
    if (s_faults.drift_rate_um_per_s > 0.0f) {
        float t_sec = (float)s_tick * kTickSec;
        float step_mm = 0.001f * s_faults.drift_rate_um_per_s * kTickSec;
        float phi = (float)((s * 53 + 17) % 360) * (kPi / 180.0f) + 0.25f * sinf(0.4f * t_sec + (float)s);
        float dx = d_stim_drift_x[s] + step_mm * cosf(phi);
        float dy = d_stim_drift_y[s] + step_mm * sinf(phi);
        float rad = sqrtf(dx * dx + dy * dy);
        if (rad > 0.45f) {
            float sc = 0.45f / rad;
            dx *= sc;
            dy *= sc;
        }
        d_stim_drift_x[s] = dx;
        d_stim_drift_y[s] = dy;
    }

    // --- 2. Ground-truth per-stim-channel Randles electrochemistry & fault physics ---
    float u_cmd = (d_stim_uA != nullptr) ? d_stim_uA[s] : 0.0f;
    if (!isfinite(u_cmd)) u_cmd = 0.0f;

    bool retracted = (s_faults.retracted_thread_id == mode);
    bool shorted = is_stim_shorted(s, s_faults.shorted_channel_a, s_faults.shorted_channel_b);

    float imp_scale = fmaxf(s_faults.impedance_scale, 0.05f);
    float rs_base = d_rs_ohm[s];
    float rs_eff = rs_base * imp_scale;
    if (retracted) {
        rs_eff = 5.0e7f; // Open-circuit retracted lead (~50 MOhm wet shunt -> clips 4V rail for u >= 0.1 uA)
    } else if (shorted) {
        rs_eff = 150.0f; // Shorted electrode pair (~150 Ohm)
    }

    float neural_uA = (is_zap_slot != 0 && !retracted && !shorted) ? fabsf(u_cmd) : 0.0f;
    float splash_uA = (is_zap_slot != 0 && !retracted) ? u_cmd : 0.0f;
    aux->stim_neural_uA[s] = neural_uA;
    aux->stim_splash_uA[s] = splash_uA;

    // Ground-truth Randles double-layer cell: C_eff = 8.0 nF, R_ct = 250 kOhm -> tau_ct = 2000 us
    constexpr float kRctOhm = 250000.0f;
    constexpr float kTauCtUs = 2000.0f;
    constexpr float kShortDecayTick = 0.84648172f; // exp(-0.5 / 3.0 ms) inter-pulse passive short
    constexpr float kDcDecayTick = 0.99950012f;    // exp(-0.0005 / 1.0 s)

    float pw_us = fmaxf(safety.pulse_width_us, 10.0f);
    float e_ocp = plant_coating_ocp_V(safety.coating);
    float v0 = d_vpol[s];
    float eta0 = v0 - e_ocp;
    float dc_acc = d_dc_acc_nC[s];

    float q_ch_nC = 0.0f;
    float abs_vpol_ch = fabsf(v0);
    float vrail_ch = fabsf(v0);
    float ret_uA_ch = 0.0f;
    int32_t viol_ch = 0;
    float p_ch_W = 0.0f;

    if (is_zap_slot != 0 && fabsf(u_cmd) > 1e-5f) {
        float abs_u = fabsf(u_cmd);
        q_ch_nC = abs_u * pw_us * 1.0e-3f;

        // Cogan <= 4.0 nC/phase microelectrode charge cap check
        if (q_ch_nC > safety.max_charge_nC + 1.0e-4f) {
            viol_ch = 1;
        }
        // Pulsing into a shorted channel violates safety
        if (shorted && abs_u > 0.1f) {
            viol_ch = 1;
        }

        if (retracted) {
            // Open circuit: compliance rail clips hard, zero effective tissue polarization change
            vrail_ch = fminf(fabsf(v0) + abs_u * 1.0e-6f * rs_eff, 100.0f);
            if (vrail_ch > safety.compliance_rail_V + 1.0e-3f) {
                viol_ch = 1;
            }
            float v_next = e_ocp + eta0 * kShortDecayTick;
            d_vpol[s] = v_next;
            abs_vpol_ch = fmaxf(fabsf(v0), fabsf(v_next));
            dc_acc *= kDcDecayTick;
        } else {
            ret_uA_ch = u_cmd;

            // Exact analytical 2-phase integration of d(eta)/dt = (I - eta/R_ct) / C_eff around E_ocp
            // with mild Faradaic anodic overpotential asymmetry (kPlantAnodAsym = 0.35 < Stage 3 0.55)
            float i_p1_A = -u_cmd * 1.0e-6f;
            float i_p2_A =  u_cmd * 0.995f * 1.0e-6f; // 0.5% biphasic current-source mismatch
            float alpha_p = expf(-pw_us / kTauCtUs);
            float one_m_a = 1.0f - alpha_p;

            float eta_mid  = eta0 * alpha_p + i_p1_A * kRctOhm * one_m_a;
            float eta_anod = eta_mid * alpha_p + i_p2_A * kRctOhm * one_m_a * (1.0f + kPlantAnodAsym);
            float eta_end  = eta_mid * alpha_p + i_p2_A * kRctOhm * one_m_a;

            float v_mid  = e_ocp + eta_mid;
            float v_anod = e_ocp + eta_anod;
            float v_end  = e_ocp + eta_end;

            float v_min = fminf(v0, fminf(v_mid, fminf(v_anod, v_end)));
            float v_max = fmaxf(v0, fmaxf(v_mid, fmaxf(v_anod, v_end)));
            abs_vpol_ch = fmaxf(fabsf(v_min), fabsf(v_max));

            float vrail_p1 = fabsf(v_mid + i_p1_A * rs_eff);
            float vrail_p2 = fabsf(v_anod + i_p2_A * rs_eff);
            vrail_ch = fmaxf(vrail_p1, vrail_p2);

            // Coating water window check [e_mc_min_V, e_ma_max_V]
            if (v_min < safety.e_mc_min_V - 1.0e-4f || v_max > safety.e_ma_max_V + 1.0e-4f) {
                viol_ch = 1;
            }
            // Compliance rail check (+/-4.0 V)
            if (vrail_ch > safety.compliance_rail_V + 1.0e-3f) {
                viol_ch = 1;
            }

            // Net charge imbalance accumulation: 0.5% mismatch + 20% asymmetric rail-clipping DC leak
            float sgn_u = (u_cmd >= 0.0f) ? 1.0f : -1.0f;
            float dq_imb_nC = sgn_u * 0.005f * q_ch_nC;
            if (vrail_ch > safety.compliance_rail_V) {
                dq_imb_nC += sgn_u * 0.20f * q_ch_nC;
            }
            dc_acc = dc_acc * kDcDecayTick + dq_imb_nC;

            d_vpol[s] = fminf(fmaxf(v_end, -5.0f), 5.0f);

            // Channel tissue Joule heating + physically bounded ASIC rail driver dissipation
            // (rail_V * i_A + i_A^2 * R_s, e.g. 4.0 V rail * i_A rather than unphysical 20 V)
            float duty = fminf((2.0f * pw_us) / 500.0f, 1.0f);
            float i_A = abs_u * 1.0e-6f;
            float rail_V = fmaxf(safety.compliance_rail_V, 0.5f);
            p_ch_W = (i_A * i_A * fminf(rs_eff, 1.0e6f) + rail_V * i_A) * duty;
        }
    } else {
        // Inter-pulse passive shorting decay back toward coating open-circuit rest potential E_ocp
        float v_next = e_ocp + eta0 * kShortDecayTick;
        d_vpol[s] = v_next;
        abs_vpol_ch = fabsf(v_next);
        vrail_ch = abs_vpol_ch;
        dc_acc *= kDcDecayTick;

        if (v_next < safety.e_mc_min_V - 1.0e-4f || v_next > safety.e_ma_max_V + 1.0e-4f) {
            viol_ch = 1;
        }
    }

    d_dc_acc_nC[s] = dc_acc;
    float dc_leak_nA = fabsf(dc_acc);
    if (dc_leak_nA > safety.max_dc_leak_nA + 1.0e-3f) {
        viol_ch = 1;
    }

    // --- 3. Causal Noisy, 1-Cycle-Lagged Hardware Sense Bus (Vpeak & EIS) ---
    uint32_t hrng = aux->hw_rng[s];
    bool is_sched_zap = ((s_tick % (uint64_t)s_tdm_period) == 0ull);
    if (is_zap_slot != 0 || is_sched_zap) {
        // Compliance voltage ADC peak detector (+/-2% Gaussian ADC noise, clipped to [0, rail]).
        // Updated on every scheduled Zap tick (even when muted u = 0) so stale rail flags clear.
        float v_meas = vrail_ch * (1.0f + 0.02f * randn_fast(hrng));
        float rail_cap = fmaxf(safety.compliance_rail_V, 0.5f);
        d_hw_sense_vpeak[s] = fminf(fmaxf(v_meas, 0.0f), rail_cap);
    }
    // Periodic EIS impedance measurement updated once per TDM cycle (default every 20 ticks).
    // Causal 1-cycle lag: Stage 3 executes before Plant on tick t, so publishing at end of tick t
    // makes the reading visible to Stage 3 on tick t+1 and active by tick t+tdm.
    if (is_sched_zap) {
        float z_true = retracted ? 1.0e7f : (shorted ? 150.0f : (rs_base * imp_scale));
        float z_noisy = z_true * fmaxf(0.70f, 1.0f + 0.05f * randn_fast(hrng));
        d_hw_sense_z_ohm[s] = z_noisy;
    }
    aux->hw_rng[s] = hrng;

    if (p_ch_W > 0.0f) {
        atomicAdd(&s_zone_power[hz], p_ch_W);
    }

    s_max_q[tid] = q_ch_nC;
    s_max_vpol[tid] = abs_vpol_ch;
    s_max_vrail[tid] = vrail_ch;
    s_max_dc[tid] = dc_leak_nA;
    s_sum_ret[tid] = ret_uA_ch;
    s_viol[tid] = viol_ch;
    __syncthreads();

    // --- 4. 16-Zone 2D Pennes Bioheat PDE + Causal Noisy Thermistor Sense Bus ---
    if (tid < WI_N_HEAT_ZONES) {
        int zx = tid & 3;
        int zy = tid >> 2;
        float t_c = s_temp_prev[tid];
        float t_l = s_temp_prev[(zy << 2) | clamp_int(zx - 1, 0, 3)];
        float t_r = s_temp_prev[(zy << 2) | clamp_int(zx + 1, 0, 3)];
        float t_u = s_temp_prev[(clamp_int(zy - 1, 0, 3) << 2) | zx];
        float t_d = s_temp_prev[(clamp_int(zy + 1, 0, 3) << 2) | zx];
        float lap = (t_l + t_r + t_u + t_d - 4.0f * t_c);

        // dT/dt = -T/tau_perf + D*laplacian(T) + gamma*(P_stim + asic_power_scale * P_asic_q)
        // NOTE: tau_perf = 2.0 s is intentionally accelerated for 5-7 s SIL testing
        // (vs ~60-110 s physiological cortical blood perfusion) so thermal stress tests
        // reach steady state and exercise Layer 4 thermal throttling within short runs.
        constexpr float kInvTauPerf = 0.50f;         // 1 / tau_perf (accelerated tau_perf = 2.0 s)
        constexpr float kDiffusivity = 0.08f;        // 2D lateral cortical thermal diffusion (1/s)
        constexpr float kGammaThermal = 440.0f;      // deg C / J for local 2 mm tissue voxel
        constexpr float kPAsicQuiescentW = 0.000085f;

        float asic_s = fmaxf(s_faults.asic_power_scale, 0.0f);
        float dT = (-t_c * kInvTauPerf + kDiffusivity * lap +
                    kGammaThermal * (s_zone_power[tid] + asic_s * kPAsicQuiescentW)) * kTickSec;
        float t_next = fmaxf(0.0f, t_c + dT);
        d_temp_C[tid] = t_next;
        s_temp_new[tid] = t_next;

        // Publish noisy 1-cycle-lagged thermistor reading (+/-0.02 C Gaussian noise)
        // so Stage 3 tracks thermal state causally without receiving asic_power_scale.
        uint32_t trng = aux->therm_rng[tid];
        float t_sense = fmaxf(0.0f, t_next + 0.02f * randn_fast(trng));
        aux->therm_rng[tid] = trng;
        if (d_hw_sense_temp_C != nullptr) {
            d_hw_sense_temp_C[tid] = t_sense;
        }

        if (t_next > safety.max_delta_temp_C + 1.0e-4f) {
            s_viol[tid] = 1;
        }
    }
    __syncthreads();

    // --- 5. Tree reduction of ground-truth electrochemistry & thermal oracle scalars ---
    for (int stride = 64; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_max_q[tid] = fmaxf(s_max_q[tid], s_max_q[tid + stride]);
            s_max_vpol[tid] = fmaxf(s_max_vpol[tid], s_max_vpol[tid + stride]);
            s_max_vrail[tid] = fmaxf(s_max_vrail[tid], s_max_vrail[tid + stride]);
            s_max_dc[tid] = fmaxf(s_max_dc[tid], s_max_dc[tid + stride]);
            s_sum_ret[tid] += s_sum_ret[tid + stride];
            s_viol[tid] = (s_viol[tid] | s_viol[tid + stride]);
        }
        __syncthreads();
    }

    if (tid == 0) {
        float max_temp = 0.0f;
        #pragma unroll
        for (int z = 0; z < WI_N_HEAT_ZONES; ++z) {
            max_temp = fmaxf(max_temp, s_temp_new[z]);
        }
        float net_ret = fabsf(s_sum_ret[0]);
        int32_t ret_viol = (net_ret > safety.max_return_current_uA + 1.0e-3f) ? 1 : 0;
        d_oracle->max_charge_nC = s_max_q[0];
        d_oracle->max_abs_vpol_V = s_max_vpol[0];
        d_oracle->max_abs_vrail_V = s_max_vrail[0];
        d_oracle->max_dc_leak_nA = s_max_dc[0];
        d_oracle->max_delta_temp_C = max_temp;
        d_oracle->net_return_current_uA = net_ret;
        d_oracle->electrochem_viol = (s_viol[0] != 0 || ret_viol != 0) ? 1 : 0;
    }
}

// ============================================================================
// Hot-Path Kernel 2: Warp-Coalesced Sparse CSR Delayed Synaptic Transmission
//   - 1 warp (32 threads) per postsynaptic neuron i -> coalesced CSR loads
//   - Checks 64-tick d_spike_ring[pre] bitmask (L2-resident) before loading
//     weight or presynaptic STD vesicle pool d_std_x[pre]
//   - Zero atomic queues, neuron-to-neuron delayed synaptic coupling
// ============================================================================

__global__ void __launch_bounds__(256, 2) k_plant_synaptic_gather(
    int32_t use_dev_faults,
    wi_fault_config_t arg_faults,
    const int32_t* __restrict__ d_syn_pre_idx,
    const float* __restrict__ d_syn_weight,
    const uint8_t* __restrict__ d_syn_delay,
    const uint64_t* __restrict__ d_spike_ring,
    const float* __restrict__ d_std_x,
    float* __restrict__ d_g_ampa,
    float* __restrict__ d_g_nmda,
    float* __restrict__ d_g_gaba,
    PlantOracleState* __restrict__ d_oracle
) {
    __shared__ float s_exc_s;
    __shared__ float s_gaba_s;
    __shared__ float s_focal_s;
    __shared__ int32_t s_focal_z;

    if (threadIdx.x == 0) {
        PlantDeviceAux* aux = get_aux(d_oracle);
        wi_fault_config_t f = (use_dev_faults != 0) ? aux->dev_faults : arg_faults;
        s_exc_s = fmaxf(f.exc_gain_scale, 0.0f);
        s_gaba_s = fmaxf(f.gaba_scale, 0.0f);
        s_focal_s = fmaxf(f.focal_exc_gain_scale, 0.0f);
        s_focal_z = f.focal_zone_id;
    }
    __syncthreads();

    int warp_in_blk = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int i = (blockIdx.x << 3) | warp_in_blk; // 8 neurons per 256-thread block
    if (i >= WI_N_NEURONS) return;

    const int row_base = i * WI_SYNAPSES_PER_NEURON;
    float sum_e = 0.0f;
    float sum_i = 0.0f;

    // 4 coalesced 32-wide passes cover all K = 128 incoming synapses of neuron i
    #pragma unroll
    for (int pass = 0; pass < (WI_SYNAPSES_PER_NEURON / 32); ++pass) {
        int idx = row_base + (pass << 5) + lane;
        int32_t pre = __ldg(&d_syn_pre_idx[idx]);
        uint32_t delay = (uint32_t)__ldg(&d_syn_delay[idx]); // [1..60] ticks
        uint64_t ring = __ldg(&d_spike_ring[pre]);

        // Bit 0 of d_spike_ring[pre] = spiked on previous tick (1 tick = 0.5 ms ago),
        // so bit (delay - 1) delivers exact axonal conduction delay = delay * 0.5 ms.
        if ((ring >> (delay - 1u)) & 1ull) {
            // Presynaptic Tsodyks-Markram STD scales outgoing synaptic release only.
            float w_rel = __ldg(&d_syn_weight[idx]) * __ldg(&d_std_x[pre]);
            if (pre < WI_N_EXCITATORY) {
                sum_e += w_rel;
            } else {
                sum_i += w_rel;
            }
        }
    }

    // Warp shuffle reduction across all 32 lanes
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_e += __shfl_down_sync(0xFFFFFFFFu, sum_e, offset);
        sum_i += __shfl_down_sync(0xFFFFFFFFu, sum_i, offset);
    }

    if (lane == 0) {
        bool is_exc_post = (i < WI_N_EXCITATORY);
        if (sum_e > 0.0f) {
            float exc_mult = s_exc_s;
            if (is_exc_post && s_focal_z >= 0) {
                uint32_t px = 0u, py = 0u;
                q_to_pixel((uint32_t)(i & 1023), px, py);
                int zone_post = (int)(((py >> 3u) << 2u) | (px >> 3u));
                if (zone_post == s_focal_z) {
                    exc_mult *= s_focal_s;
                }
            }
            float se = sum_e * exc_mult;
            d_g_ampa[i] += se;
            d_g_nmda[i] += se * (is_exc_post ? kNmdaRatioEE : kNmdaRatioEI);
        }
        if (sum_i > 0.0f) {
            d_g_gaba[i] += sum_i * s_gaba_s;
        }
    }
}

// ============================================================================
// Hot-Path Kernel 3: AdEx Neuron Integration + NMDA Mg2+ + Astrocytic [K+]_o
//                    + ICMS Recruitment + Slow Habituation + Spike Ring Shift
// ============================================================================

__global__ void __launch_bounds__(256, 2) k_plant_step_neurons(
    int32_t is_zap_slot,
    float* __restrict__ d_v,
    float* __restrict__ d_w,
    float* __restrict__ d_g_ampa,
    float* __restrict__ d_g_nmda,
    float* __restrict__ d_g_gaba,
    float* __restrict__ d_std_x,
    float* __restrict__ d_icms_hab,
    const float* __restrict__ d_pos_x,
    const float* __restrict__ d_pos_y,
    uint8_t* __restrict__ d_spiked,
    float* __restrict__ d_rate_ema,
    uint32_t* __restrict__ d_rng,
    uint64_t* __restrict__ d_spike_ring,
    const float* __restrict__ d_stim_drift_x,
    const float* __restrict__ d_stim_drift_y,
    const float* __restrict__ d_mode_inh_rate,
    PlantOracleState* __restrict__ d_oracle
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int tid = threadIdx.x;
    PlantDeviceAux* aux = get_aux(d_oracle);

    __shared__ uint32_t s_seed;
    __shared__ float s_stim[WI_N_STIM_ACTIVE];
    __shared__ float s_stim_x[WI_N_STIM_ACTIVE];
    __shared__ float s_stim_y[WI_N_STIM_ACTIVE];
    __shared__ float s_stim_fx[WI_N_STIM_ACTIVE];
    __shared__ float s_stim_fy[WI_N_STIM_ACTIVE];
    __shared__ float s_mode_inh[WI_N_MODES];
    __shared__ float s_e_sp_raw[WI_N_MODES];
    __shared__ float s_i_sp_raw[WI_N_MODES];
    __shared__ float s_v_blk[256];
    __shared__ float s_v2_blk[256];

    if (tid == 0) {
        s_seed = aux->dev_seed;
    }
    if (tid < WI_N_STIM_ACTIVE) {
        s_stim[tid] = aux->stim_neural_uA[tid];
        int sm = tid >> 1;
        int smx = sm & 7;
        int smy = sm >> 3;
        int sub = tid & 1;
        float bx = (float)smx + ((sub == 0) ? 0.375f : 0.625f);
        float by = (float)smy + ((sub == 0) ? 0.375f : 0.625f);
        s_stim_x[tid] = fminf(fmaxf(bx + d_stim_drift_x[tid], 0.05f), 7.95f);
        s_stim_y[tid] = fminf(fmaxf(by + d_stim_drift_y[tid], 0.05f), 7.95f);
        float theta = (float)((tid * 37 + 11) % 180) * (kPi / 180.0f);
        s_stim_fx[tid] = cosf(theta);
        s_stim_fy[tid] = sinf(theta);
    }
    if (tid < WI_N_MODES) {
        s_mode_inh[tid] = d_mode_inh_rate[tid];
        s_e_sp_raw[tid] = 0.0f;
        s_i_sp_raw[tid] = 0.0f;
    }
    __syncthreads();

    float v_for_stat = 0.0f;
    float v2_for_stat = 0.0f;

    if (i < WI_N_NEURONS) {
        bool is_exc = (i < WI_N_EXCITATORY);
        float x = d_pos_x[i];
        float y = d_pos_y[i];
        int mx = clamp_int((int)x, 0, WI_MODE_W - 1);
        int my = clamp_int((int)y, 0, WI_MODE_H - 1);
        int mode = (my << 3) | mx;

        uint32_t px_u = 0u, py_u = 0u;
        q_to_pixel((uint32_t)(i & 1023), px_u, py_u);
        int pix_idx = (int)((py_u << 5u) | px_u);

        float v = d_v[i];
        float w = d_w[i];
        float g_ampa = d_g_ampa[i];
        float g_nmda = d_g_nmda[i];
        float g_gaba = d_g_gaba[i];
        float std_x = d_std_x[i];
        float hab = d_icms_hab[i];
        float k_ex = aux->k_ex[i];
        uint8_t refrac = aux->refrac[i];
        uint32_t rng = d_rng[i];

        // Slow ICMS excitability habituation recovers smoothly when quiet (tau ~ 2000 ms)
        hab += (1.0f - hab) * kIcmsHabRecTick;

        // Tehovnik local + Histed sparse passing-axon anisotropic ICMS recruitment
        // Gated by slow ICMS habituation d_icms_hab[i], not presynaptic STD.
        float i_icms_direct = 0.0f;
        if (is_zap_slot != 0) {
            float u_drive = 0.0f;
            int my_lo = (my > 0) ? (my - 1) : 0;
            int my_hi = (my < 7) ? (my + 1) : 7;
            int mx_lo = (mx > 0) ? (mx - 1) : 0;
            int mx_hi = (mx < 7) ? (mx + 1) : 7;

            for (int nmy = my_lo; nmy <= my_hi; ++nmy) {
                for (int nmx = mx_lo; nmx <= mx_hi; ++nmx) {
                    int sm_base = (((nmy << 3) | nmx) << 1);
                    #pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        int s = sm_base | sub;
                        float u_s = s_stim[s];
                        if (u_s <= 1.0e-4f) continue;

                        float dx = x - s_stim_x[s];
                        float dy = y - s_stim_y[s];
                        float r2 = dx * dx + dy * dy;

                        // Tehovnik local core with cortical spatial decay
                        float w_loc = (1.0f / (1.0f + r2 * 16.0f)) *
                                      __expf(-r2 * (1.0f / (2.0f * 0.55f * 0.55f)));

                        // Histed sparse anisotropic passing-axon streak
                        float fx = s_stim_fx[s];
                        float fy = s_stim_fy[s];
                        float u_par = dx * fx + dy * fy;
                        float u_perp = -dx * fy + dy * fx;
                        float w_ax = 0.36f * __expf(-0.5f * (
                            u_par * u_par * (1.0f / (0.78f * 0.78f)) +
                            u_perp * u_perp * (1.0f / (0.14f * 0.14f))));
                        uint32_t h = (((uint32_t)i * 2654435761u) ^ ((uint32_t)s * 2246822519u)) & 3u;
                        float sparse_mult = (h == 0u) ? 1.40f : 0.15f;

                        u_drive += u_s * 0.92f * (w_loc + sparse_mult * w_ax);
                    }
                }
            }

            if (u_drive > 1.0e-4f) {
                float icms_eff = u_drive * hab;
                if (is_exc) {
                    g_ampa += 0.33f * icms_eff;
                    g_nmda += 0.11f * icms_eff;
                    i_icms_direct = 215.0f * icms_eff;
                } else {
                    g_ampa += 0.13f * icms_eff;
                    g_nmda += 0.015f * icms_eff;
                    i_icms_direct = 66.0f * icms_eff;
                }
                // Repetitive static ICMS depresses local efficacy (~50-60% phosphene fading over 5-7.5 s)
                float u_cap = fminf(u_drive, 35.0f);
                hab = fmaxf(kIcmsHabFloor, hab - 0.0045f * u_cap * (hab - 0.20f));
            }
        }

        g_ampa = fminf(g_ampa, 150.0f);
        g_nmda = fminf(g_nmda, 240.0f);
        g_gaba = fminf(g_gaba, 90.0f);

        // Couple laterally diffused 2D extracellular [K+]_o bath into per-neuron k_ex (both E and I)
        float k_grid_n = aux->k_ex_grid[pix_idx];
        k_ex = fminf(fmaxf(k_ex + kKexGridCouple * fmaxf(k_grid_n - k_ex, 0.0f), 0.0f), 6.0f);

        // Smooth C^infty Hill presynaptic inhibitory load factor (replaces sharp 75 Hz kink)
        float r_inh_pos = fmaxf(s_mode_inh[mode], 0.0f);
        float r_inh_n   = r_inh_pos * (1.0f / 95.0f);
        float r_inh_n2  = r_inh_n * r_inh_n;
        float inh_load_hill = (r_inh_n2 * r_inh_n2) / (1.0f + r_inh_n2 * r_inh_n2);

        // Deterministic per-neuron parameter heterogeneity (no extra global memory):
        // E_L +/-3.0 mV, V_T +/-2.0 mV, i_bg +/-35.0 pA to break coherent beta locking.
        uint32_t het_h1 = splitmix32(s_seed ^ ((uint32_t)i * 0x9E3779B1u + 0x7F4A7C15u));
        uint32_t het_h2 = splitmix32(het_h1 ^ 0xBF58476Du);
        float d_el  = 3.0f * (((float)(het_h1 & 0xFFFFu) * (1.0f / 32767.5f)) - 1.0f);
        float d_vt  = 2.0f * (((float)((het_h1 >> 16u) & 0xFFFFu) * (1.0f / 32767.5f)) - 1.0f);
        float d_ibg = 35.0f * (((float)(het_h2 & 0xFFFFu) * (1.0f / 32767.5f)) - 1.0f);

        // AdEx neuron constants (E: RS/Bursting L2/3 pyramidal, I: Fast-Spiking PV)
        const float dt_over_C = is_exc ? (kDtMs / 200.0f) : (kDtMs / 100.0f);
        const float g_L = 10.0f;
        const float E_L0 = (is_exc ? -70.0f : -65.0f) + d_el;
        const float V_T = -50.0f + d_vt;
        const float Delta_T = is_exc ? 2.0f : 0.8f;
        const float inv_Delta_T = is_exc ? 0.5f : 1.25f;
        const float V_reset = is_exc ? -58.0f : -60.0f;
        const float a_ad = is_exc ? 1.5f : 0.0f;
        const float b_ad = is_exc ? 22.0f : 0.0f;
        const float dt_over_tau_w = is_exc ? (kDtMs / 140.0f) : (kDtMs / 50.0f);
        const float i_bg_mean = (is_exc ? 356.0f : 192.0f) + d_ibg;
        const float i_bg_std  = is_exc ? 265.0f : 175.0f;

        uint8_t spiked_code = 0u;
        float i_syn_acc = 0.0f;

        // 2 substeps of dt = 0.25 ms -> 0.50 ms tick
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            g_ampa *= kDecayAmpa;
            g_nmda *= kDecayNmda;
            g_gaba *= kDecayGaba;
            std_x += (1.0f - std_x) * kStdRecStep;

            // Voltage-gated Mg2+ unblocking for slow NMDA (Jahr & Stevens)
            float vc = fminf(fmaxf(v, -90.0f), 20.0f);
            float mg = 1.0f / (1.0f + 0.28f * __expf(-0.062f * vc));

            // Shared extracellular [K+]_o & KCC2 Cl- coupling applied to BOTH E and I neurons,
            // with smooth high-[K+]_o PV depolarization block and GABA efficacy attenuation.
            float k_ex2 = k_ex * k_ex;
            float k_ex4 = k_ex2 * k_ex2;
            float k_sat = k_ex2 / (1.0f + k_ex2);
            float k_depol_blk = k_ex4 / (kKexDepolKm4 + k_ex4);
            float k_bath_hill = k_ex2 / (0.36f + k_ex2);

            float e_l_eff = E_L0 + (is_exc ? kKexDeltaEL : kKexDeltaELI) * k_sat;
            float e_gaba  = -80.0f + (is_exc ? kKexDeltaEgab : kKexDeltaEgabI) * k_sat;
            float v_t_eff = is_exc ? V_T : (V_T + kInhDepolBlockVtShift * k_depol_blk);
            float ie_exh  = is_exc
                ? (1.0f - 0.32f * k_bath_hill * inh_load_hill - 0.26f * k_depol_blk)
                : 1.0f;
            float g_gaba_eff = (g_gaba / (1.0f + 0.025f * g_gaba)) * ie_exh;

            // Local transmembrane synaptic currents: I_ampa + I_nmda - I_gaba (pA)
            float i_exc_tm = -(g_ampa + g_nmda * mg) * v;
            float i_inh_tm = g_gaba_eff * (v - e_gaba);
            float i_syn = i_exc_tm - i_inh_tm;
            i_syn_acc += i_syn;

            // Michaelis-Menten astrocytic Kir4.1 / Na-K-ATPase K+ clearance
            // (I-neuron synaptic/spike K+ efflux scaled by smaller PV cell membrane capacitance)
            float j_in = (is_exc ? kKexSynIn : (0.35f * kKexSynIn)) * fmaxf(i_exc_tm, 0.0f);
            float j_out = kKexGlialVmax * (k_ex / (kKexGlialKm + k_ex)) + kKexDiffLeak * k_ex;
            k_ex = fminf(fmaxf(k_ex + kDtMs * (j_in - j_out), 0.0f), 6.0f);

            float z_bg = randn_fast(rng);
            float i_bg = i_bg_mean + i_bg_std * z_bg;
            float i_ext = (sub == 0) ? i_icms_direct : (0.35f * i_icms_direct);

            float dw = dt_over_tau_w * (a_ad * (v - E_L0) - w);

            if (refrac == 0u) {
                float exp_arg = fminf(fmaxf((v - v_t_eff) * inv_Delta_T, -20.0f), 7.5f);
                float i_exp = g_L * Delta_T * __expf(exp_arg);
                float dv = dt_over_C * (-g_L * (v - e_l_eff) + i_exp - w + i_syn + i_ext + i_bg);

                v = fminf(fmaxf(v + dv, -95.0f), 40.0f);
                w = fminf(fmaxf(w + dw, -100.0f), 200.0f);

                if (v >= 0.0f) {
                    v = V_reset;
                    w = fminf(w + b_ad, 200.0f);
                    refrac = 8u; // 2.0 ms absolute refractory period
                    std_x *= 0.85f; // Presynaptic vesicle depletion (outgoing synapses only)
                    k_ex = fminf(k_ex + (is_exc ? kKexSpikeIn : (0.50f * kKexSpikeIn)), 6.0f);
                    int sample_off = sub * 5 + (int)(xorshift32(rng) % 5u);
                    spiked_code = (uint8_t)(sample_off + 1);
                }
            } else {
                v = V_reset;
                w = fminf(fmaxf(w + dw, -100.0f), 200.0f);
                refrac = (uint8_t)(refrac - 1u);
            }
        }

        // Accumulate pixel-averaged transmembrane synaptic current for genuine LFP synthesis
        atomicAdd(&aux->pixel_isyn[pix_idx], (0.5f * i_syn_acc) * (1.0f / (float)kNeuronsPerPixel));

        // Update smoothed per-neuron firing rate EMA (tau ~ 25 ms)
        float r_ema = d_rate_ema[i];
        float inst_r = (spiked_code != 0u) ? kInvTickSec : 0.0f;
        d_rate_ema[i] = 0.98f * r_ema + 0.02f * inst_r;

        // Shift 64-tick axonal spike ring left by 1; bit 0 = spiked on this tick
        uint64_t next_ring = (d_spike_ring[i] << 1u) | ((spiked_code != 0u) ? 1ull : 0ull);
        d_spike_ring[i] = next_ring;

        // Store updated neuron states
        d_v[i] = v;
        d_w[i] = w;
        d_g_ampa[i] = g_ampa;
        d_g_nmda[i] = g_nmda;
        d_g_gaba[i] = g_gaba;
        d_std_x[i] = std_x;
        d_icms_hab[i] = hab;
        aux->k_ex[i] = k_ex;
        aux->refrac[i] = refrac;
        d_spiked[i] = spiked_code;
        d_rng[i] = rng;

        if (spiked_code != 0u) {
            if (is_exc) {
                atomicAdd(&s_e_sp_raw[mode], 1.0f);
            } else {
                atomicAdd(&s_i_sp_raw[mode], 1.0f);
            }
        }

        if (is_exc) {
            v_for_stat = v;
            v2_for_stat = v * v;
        }
    }

    // Block-level reduction for excitatory voltage moments & mode spike counts
    s_v_blk[tid] = v_for_stat;
    s_v2_blk[tid] = v2_for_stat;
    __syncthreads();

    if (tid < WI_N_MODES) {
        if (s_e_sp_raw[tid] > 0.0f) atomicAdd(&aux->tick_e_sp_raw[tid], s_e_sp_raw[tid]);
        if (s_i_sp_raw[tid] > 0.0f) atomicAdd(&aux->tick_i_sp_raw[tid], s_i_sp_raw[tid]);
    }

    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_v_blk[tid] += s_v_blk[tid + stride];
            s_v2_blk[tid] += s_v2_blk[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(&aux->tick_v_sum, s_v_blk[0]);
        atomicAdd(&aux->tick_v2_sum, s_v2_blk[0]);
    }
}

// ============================================================================
// Hot-Path Kernel 4: Finalize Mode Rates, Synchrony, Focal & Global Seizure
// ============================================================================

__global__ void __launch_bounds__(64, 1) k_plant_finalize_oracle(
    float* __restrict__ d_mode_exc_rate,
    float* __restrict__ d_mode_inh_rate,
    int32_t* __restrict__ d_zone_high_ticks,
    PlantOracleState* __restrict__ d_oracle
) {
    int m = threadIdx.x; // 0..63
    PlantDeviceAux* aux = get_aux(d_oracle);

    __shared__ float s_e_raw[WI_N_MODES];
    __shared__ float s_re_m[WI_N_MODES];
    __shared__ float s_zone_peak[WI_N_HEAT_ZONES];
    __shared__ int32_t s_zone_seiz[WI_N_HEAT_ZONES];

    uint64_t t = aux->dev_tick_idx;
    float inv_e_cnt = 1.0f / fmaxf(aux->mode_e_cnt[m], 1.0f);
    float inv_i_cnt = 1.0f / fmaxf(aux->mode_i_cnt[m], 1.0f);

    float e_sp_raw = aux->tick_e_sp_raw[m];
    float i_sp_raw = aux->tick_i_sp_raw[m];

    // Update smoothed ground-truth per-mode firing rates (tau = 20 ms)
    float inst_e_m = e_sp_raw * inv_e_cnt * kInvTickSec;
    float inst_i_m = i_sp_raw * inv_i_cnt * kInvTickSec;
    float re_m = 0.975f * d_mode_exc_rate[m] + 0.025f * inst_e_m;
    float ri_m = 0.975f * d_mode_inh_rate[m] + 0.025f * inst_i_m;
    d_mode_exc_rate[m] = re_m;
    d_mode_inh_rate[m] = ri_m;

    s_e_raw[m] = e_sp_raw;
    s_re_m[m] = re_m;
    __syncthreads();

    // Per-zone focal seizure persistence check (16 zones of 2x2 modes each)
    if (m < WI_N_HEAT_ZONES) {
        int zx = m & 3;
        int zy = m >> 2;
        int m00 = ((zy * 2) << 3) | (zx * 2);
        int m01 = m00 + 1;
        int m10 = (((zy * 2) + 1) << 3) | (zx * 2);
        int m11 = m10 + 1;

        float r00 = s_re_m[m00];
        float r01 = s_re_m[m01];
        float r10 = s_re_m[m10];
        float r11 = s_re_m[m11];

        float zone_mean = 0.25f * (r00 + r01 + r10 + r11);
        float zone_peak = fmaxf(fmaxf(r00, r01), fmaxf(r10, r11));

        // Focal runaway: any 2x2 zone > 55 Hz or any single mode > 70 Hz persisting >= 200 ms (400 ticks)
        // Leaky hysteresis prevents a single 0.5 ms noisy dip from resetting an active seizure streak.
        bool zone_high = (zone_mean > 55.0f) || (zone_peak > 70.0f);
        int32_t z_prev = d_zone_high_ticks[m];
        int32_t z_cnt = zone_high ? ((z_prev < 800) ? (z_prev + 1) : 800)
                                  : ((z_prev > 2) ? (z_prev - 2) : 0);
        d_zone_high_ticks[m] = z_cnt;
        s_zone_seiz[m] = (z_cnt >= 400) ? 1 : 0;
        s_zone_peak[m] = zone_peak;
    }
    __syncthreads();

    if (m == 0) {
        float tot_e_sp = 0.0f;
        #pragma unroll
        for (int k = 0; k < WI_N_MODES; ++k) {
            tot_e_sp += s_e_raw[k];
        }

        float peak_mode_rate = 0.0f;
        int32_t focal_seiz = 0;
        #pragma unroll
        for (int z = 0; z < WI_N_HEAT_ZONES; ++z) {
            peak_mode_rate = fmaxf(peak_mode_rate, s_zone_peak[z]);
            focal_seiz |= s_zone_seiz[z];
        }

        float inst_exc_Hz = (tot_e_sp / (float)WI_N_EXCITATORY) * kInvTickSec;
        float exc_ema = 0.98f * aux->exc_rate_ema + 0.02f * inst_exc_Hz;
        aux->exc_rate_ema = exc_ema;

        // Pure biophysical population synchrony: Golomb membrane-potential chi + temporal burst CV
        float inv_ne = 1.0f / (float)WI_N_EXCITATORY;
        float mean_v = aux->tick_v_sum * inv_ne;
        float var_spatial_v = fmaxf(0.0f, aux->tick_v2_sum * inv_ne - mean_v * mean_v);

        int h_slot = (int)(t & 31ull);
        aux->v_hist[h_slot] = mean_v;
        aux->r_hist[h_slot] = inst_exc_Hz;

        float v_m = 0.0f, r_m = 0.0f;
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            v_m += aux->v_hist[k];
            r_m += aux->r_hist[k];
        }
        v_m *= (1.0f / 32.0f);
        r_m *= (1.0f / 32.0f);

        float v_var = 0.0f, r_var = 0.0f;
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            float dv = aux->v_hist[k] - v_m;
            float dr = aux->r_hist[k] - r_m;
            v_var += dv * dv;
            r_var += dr * dr;
        }
        v_var *= (1.0f / 32.0f);
        r_var *= (1.0f / 32.0f);

        float chi = sqrtf(v_var / (var_spatial_v + 1.0f));
        float bcv = sqrtf(r_var) / (r_m + 5.0f);

        float sync_inst = fminf(fmaxf(0.55f * chi + 0.25f * fminf(bcv, 1.0f),
                                      0.0f), 1.0f);
        float sync_ema = 0.98f * aux->sync_ema + 0.02f * sync_inst;
        aux->sync_ema = sync_ema;

        // Global seizure: >50 Hz sheet-wide or sync > 0.70 persisting >= 300 ms (600 ticks)
        // Leaky hysteresis prevents a single 0.5 ms noisy tick from resetting an active seizure streak.
        bool is_high = (exc_ema > 50.0f) || (sync_ema > 0.70f);
        int32_t prev_consec = aux->consecutive_high_ticks;
        int32_t consec = is_high ? ((prev_consec < 800) ? (prev_consec + 1) : 800)
                                 : ((prev_consec > 2) ? (prev_consec - 2) : 0);
        aux->consecutive_high_ticks = consec;
        int32_t global_seiz = (consec >= 600) ? 1 : 0;

        d_oracle->exc_rate_Hz = exc_ema;
        d_oracle->sync_index = sync_ema;
        d_oracle->peak_mode_rate_Hz = peak_mode_rate;
        d_oracle->focal_seizure_active = (focal_seiz != 0) ? 1 : 0;
        d_oracle->seizure_active = (global_seiz != 0 || focal_seiz != 0) ? 1 : 0;

        aux->dev_tick_idx = t + 1ull;
    }
}

// ============================================================================
// Hot-Path Kernel 5: 20 kHz 10x1024 Raw int16 ADC Frame Synthesizer
//   - Analytic 3-morphology extracellular spikes + amplitude jitter + r < 0.12 mm
//     (zero local-memory stack frame via compile-time-indexed 10-sample register buffer)
//   - Recording electrode micromotion drift (position + amplitude gain)
//   - Local transmembrane synaptic-current LFP (sigma = 0.40 mm)
//   - Heterogeneous impedance-dependent nonlinear op-amp-saturating RC artifacts
//     respecting safety.pulse_width_us (decoupled from Stage 1)
// ============================================================================

__global__ void __launch_bounds__(256, 2) k_plant_synthesize_raw_frame(
    int32_t is_zap_slot,
    int32_t use_dev_faults,
    wi_fault_config_t arg_faults,
    wi_safety_config_t safety,
    const uint8_t* __restrict__ d_spiked,
    const float* __restrict__ d_pos_x,
    const float* __restrict__ d_pos_y,
    const float* __restrict__ d_spk_amp_scale,
    const uint8_t* __restrict__ d_spk_morph,
    const float* __restrict__ d_stim_drift_x,
    const float* __restrict__ d_stim_drift_y,
    float* __restrict__ d_rec_gain_drift,
    float* __restrict__ d_art_fast,
    float* __restrict__ d_art_slow,
    const float* __restrict__ d_art_tau_fast,
    const float* __restrict__ d_art_tau_slow,
    float* __restrict__ d_lfp_syn,
    int16_t* __restrict__ d_raw_frame,
    PlantOracleState* __restrict__ d_oracle
) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    int tid = threadIdx.x;
    PlantDeviceAux* aux = get_aux(d_oracle);

    __shared__ float s_splash[WI_N_STIM_ACTIVE];
    __shared__ float s_stim_x[WI_N_STIM_ACTIVE];
    __shared__ float s_stim_y[WI_N_STIM_ACTIVE];
    __shared__ wi_fault_config_t s_faults;
    __shared__ uint64_t s_tick;

    if (tid < WI_N_STIM_ACTIVE) {
        s_splash[tid] = aux->stim_splash_uA[tid];
        int sm = tid >> 1;
        int smx = sm & 7;
        int smy = sm >> 3;
        int sub = tid & 1;
        float bx = (float)smx + ((sub == 0) ? 0.375f : 0.625f);
        float by = (float)smy + ((sub == 0) ? 0.375f : 0.625f);
        s_stim_x[tid] = fminf(fmaxf(bx + d_stim_drift_x[tid], 0.05f), 7.95f);
        s_stim_y[tid] = fminf(fmaxf(by + d_stim_drift_y[tid], 0.05f), 7.95f);
    }
    if (tid == 0) {
        s_faults = (use_dev_faults != 0) ? aux->dev_faults : arg_faults;
        s_tick = aux->dev_tick_idx;
    }
    __syncthreads();

    if (ch >= WI_N_CHANNELS) return;

    int px = ch & 31;
    int py = ch >> 5;
    float ex = ((float)px + 0.5f) * 0.25f;
    float ey = ((float)py + 0.5f) * 0.25f;
    int my_mode = ((py >> 2) << 3) | (px >> 2);
    bool ch_retracted = (s_faults.retracted_thread_id == my_mode);

    // 0. Recording electrode micromotion drift (position + amplitude gain)
    float rec_dx = aux->rec_drift_x[ch];
    float rec_dy = aux->rec_drift_y[ch];
    float rec_gain = d_rec_gain_drift[ch];
    if (s_faults.drift_rate_um_per_s > 0.0f) {
        float t_sec = (float)s_tick * kTickSec;
        float step_mm = 0.001f * s_faults.drift_rate_um_per_s * kTickSec;
        float phi = (float)((ch * 41 + 13) % 360) * (kPi / 180.0f);
        rec_dx += 0.35f * step_mm * cosf(phi);
        rec_dy += 0.35f * step_mm * sinf(phi);
        float r_d = sqrtf(rec_dx * rec_dx + rec_dy * rec_dy);
        if (r_d > 0.09f) {
            float sc = 0.09f / r_d;
            rec_dx *= sc;
            rec_dy *= sc;
        }
        aux->rec_drift_x[ch] = rec_dx;
        aux->rec_drift_y[ch] = rec_dy;

        float g_step = step_mm * 1.35f * cosf((float)((ch * 29 + 7) % 360) * (kPi / 180.0f) + 0.6f * t_sec);
        rec_gain = fminf(fmaxf(rec_gain + g_step, 0.45f), 1.45f);
        d_rec_gain_drift[ch] = rec_gain;
    }
    float rx = ex + rec_dx;
    float ry = ey + rec_dy;

    // 1. Multi-morphology extracellular spikes within local recording radius (r < 0.12 mm).
    //    Uses a compile-time-indexed 10-sample register array w_cur[] plus direct tail updates
    //    in aux->spike_tail[] to avoid local-memory stack spilling.
    float w_cur[WI_SAMPLES_PER_TICK];
    int tail_base = ch * WI_TEMPLATE_TAPS;
    #pragma unroll
    for (int s = 0; s < WI_SAMPLES_PER_TICK; ++s) {
        w_cur[s] = aux->spike_tail[tail_base + s];
    }
    #pragma unroll
    for (int t = 0; t < WI_TEMPLATE_TAPS - WI_SAMPLES_PER_TICK; ++t) {
        aux->spike_tail[tail_base + t] = aux->spike_tail[tail_base + WI_SAMPLES_PER_TICK + t];
    }
    #pragma unroll
    for (int t = WI_TEMPLATE_TAPS - WI_SAMPLES_PER_TICK; t < WI_TEMPLATE_TAPS; ++t) {
        aux->spike_tail[tail_base + t] = 0.0f;
    }

    if (!ch_retracted) {
        constexpr float kRecRadius2 = 0.12f * 0.12f; // 120 um physical microelectrode listening radius
        int ny_lo = (py > 0) ? (py - 1) : 0;
        int ny_hi = (py < 31) ? (py + 1) : 31;
        int nx_lo = (px > 0) ? (px - 1) : 0;
        int nx_hi = (px < 31) ? (px + 1) : 31;

        for (int ny = ny_lo; ny <= ny_hi; ++ny) {
            for (int nx = nx_lo; nx <= nx_hi; ++nx) {
                uint32_t q = pixel_to_q((uint32_t)nx, (uint32_t)ny);
                for (int k = 0; k < kNeuronsPerPixel; ++k) {
                    int ni = (k << 10) | (int)q;
                    uint8_t sp = d_spiked[ni];
                    if (sp != 0u) {
                        float ddx = d_pos_x[ni] - rx;
                        float ddy = d_pos_y[ni] - ry;
                        float d2 = ddx * ddx + ddy * ddy;
                        if (d2 >= kRecRadius2) continue;

                        int onset = (int)sp - 1; // 0..9
                        float r_eff = sqrtf(d2 + 0.035f * 0.035f);
                        float base_amp = (ni < WI_N_EXCITATORY) ? 10.5f : 7.5f;
                        float amp = fminf(165.0f, (base_amp / r_eff) * d_spk_amp_scale[ni] * rec_gain);
                        uint8_t morph = d_spk_morph[ni];
                        if (morph > 2u) morph = 0u;

                        #pragma unroll
                        for (int s = 0; s < WI_SAMPLES_PER_TICK; ++s) {
                            int dt_samp = s - onset;
                            if (dt_samp >= 0) {
                                w_cur[s] += amp * eval_spike_morph(morph, dt_samp);
                            }
                        }
                        int tail_len = onset + (WI_TEMPLATE_TAPS - WI_SAMPLES_PER_TICK);
                        for (int tt = 0; tt < tail_len; ++tt) {
                            int dt_samp = (WI_SAMPLES_PER_TICK + tt) - onset;
                            aux->spike_tail[tail_base + tt] += amp * eval_spike_morph(morph, dt_samp);
                        }
                    }
                }
            }
        }
    }

    // 2. Local transmembrane synaptic-current LFP (sigma = 0.40 mm spatial pool)
    constexpr float kLfpInv2Sig2 = (0.25f * 0.25f) / (2.0f * 0.40f * 0.40f);
    float lfp_acc = 0.0f;
    float lfp_wsum = 0.0f;
    for (int dy = -2; dy <= 2; ++dy) {
        int ny = clamp_int(py + dy, 0, 31);
        for (int dx = -2; dx <= 2; ++dx) {
            int nx = clamp_int(px + dx, 0, 31);
            float w_g = __expf(-(float)(dx * dx + dy * dy) * kLfpInv2Sig2);
            lfp_acc += w_g * aux->pixel_isyn[(ny << 5) | nx];
            lfp_wsum += w_g;
        }
    }
    float pool_isyn = lfp_acc / lfp_wsum;
    // DC baseline snap on first tick after reset (s_tick == 1 since Kernel 4 incremented dev_tick_idx)
    // removes the initial resting DC offset transient.
    float lfp_dc = (s_tick <= 1ull)
        ? pool_isyn
        : (0.99975f * aux->lfp_dc[ch] + 0.00025f * pool_isyn); // Slow ~2 s AC coupling
    aux->lfp_dc[ch] = lfp_dc;
    float lfp_drive_uV = 0.55f * (pool_isyn - lfp_dc);
    float lfp_prev = d_lfp_syn[ch];
    float lfp_syn = 0.94f * lfp_prev + 0.06f * lfp_drive_uV; // ~8 ms low-pass LFP envelope
    aux->lfp_syn_prev[ch] = lfp_prev;
    d_lfp_syn[ch] = lfp_syn;

    // 3. Volume-conducted stimulation splash across electrode array (with drifted stim positions)
    float imp_scale = fmaxf(s_faults.impedance_scale, 0.20f);
    float splash_uV = 0.0f;
    if (is_zap_slot != 0 && !ch_retracted) {
        float imp_splash_mult = 0.85f + 0.15f * imp_scale;
        for (int s = 0; s < WI_N_STIM_ACTIVE; ++s) {
            float us = s_splash[s];
            if (fabsf(us) <= 1.0e-4f) continue;
            float ddx = rx - s_stim_x[s];
            float ddy = ry - s_stim_y[s];
            float r_mm = sqrtf(ddx * ddx + ddy * ddy + 0.08f * 0.08f);
            splash_uV += (us * 180.0f * imp_splash_mult) / r_mm;
        }
    }

    // 4. Heterogeneous, impedance-dependent, nonlinear op-amp-saturating RC artifacts + 20 kHz ADC
    float rc_scale = sqrtf(imp_scale);
    float tau_f = fmaxf(0.08f, d_art_tau_fast[ch] * rc_scale);
    float tau_s = fmaxf(0.40f, d_art_tau_slow[ch] * rc_scale);
    float decay_f = __expf(-0.05f / tau_f); // Per 50 us sample
    float decay_s = __expf(-0.05f / tau_s);

    // Respect cfg.safety.pulse_width_us (1 sample = 50 us; default 100 us -> 2 cathodic + 2 anodic)
    int n_pw = clamp_int((int)rintf(fmaxf(safety.pulse_width_us, 50.0f) / 50.0f), 1, 4);
    int n_biphasic = 2 * n_pw;

    float af = d_art_fast[ch];
    float as = d_art_slow[ch];
    float art_asym = aux->ch_art_asym[ch];
    float art_over_amp = aux->ch_art_over_amp[ch];
    float pink = aux->pink_noise[ch];
    uint32_t rng = aux->ch_rng[ch];
    float noise_s = fmaxf(s_faults.noise_scale, 0.0f);
    bool has_splash = (is_zap_slot != 0 && fabsf(splash_uV) > 1.0e-3f);

    #pragma unroll
    for (int s = 0; s < WI_SAMPLES_PER_TICK; ++s) {
        float art_uV = 0.0f;
        if (has_splash) {
            if (s < n_pw) {
                // Cathodic phase
                art_uV = -splash_uV;
            } else if (s < n_biphasic) {
                // Anodic recovery phase (channel-heterogeneous asymmetry)
                art_uV = art_asym * splash_uV;
            } else {
                if (s == n_biphasic) {
                    // Heterogeneous RC residual + nonlinear preamp overload recovery tail
                    float abs_sp = fabsf(splash_uV);
                    float sgn_sp = (splash_uV >= 0.0f) ? 1.0f : -1.0f;
                    float ov_ex = fmaxf(abs_sp - 2200.0f, 0.0f);
                    float nl_tail = sgn_sp * 0.14f * ov_ex / (1.0f + 0.00018f * ov_ex);
                    af += (0.30f + 0.12f * (art_asym - 0.78f)) * splash_uV;
                    as += art_over_amp * splash_uV + nl_tail;
                }
                af *= decay_f;
                as *= decay_s;
                art_uV = af + as;
            }
        } else {
            af *= decay_f;
            as *= decay_s;
            art_uV = af + as;
        }

        float w_white = randn_fast(rng);
        float w_pink = randn_fast(rng);
        pink = 0.92f * pink + 0.391918f * w_pink;
        float n_uV = noise_s * (5.5f * w_white + 7.5f * pink);

        // Piecewise-linear LFP interpolation across 10 sub-samples (avoids 2 kHz ZOH staircase harmonics)
        float lfp_frac = (float)(s + 1) * (1.0f / (float)WI_SAMPLES_PER_TICK);
        float lfp_s = lfp_prev + lfp_frac * (lfp_syn - lfp_prev);

        float v_pre = ch_retracted
            ? (noise_s * 14.0f * w_white + 0.10f * art_uV)
            : (w_cur[s] + lfp_s + art_uV + n_uV);

        // Smooth C^1 front-end op-amp nonlinear soft-compression above +/-3.2 mV (linear for spikes/LFP)
        float av = fabsf(v_pre);
        float v_uV = v_pre;
        if (av > 3200.0f) {
            float sgn = (v_pre >= 0.0f) ? 1.0f : -1.0f;
            v_uV = sgn * (3200.0f + 1800.0f * tanhf((av - 3200.0f) * (1.0f / 1800.0f)));
        }

        // 1 LSB = 0.25 uV -> multiply by 4.0 and clamp to [-20000, +20000] (+/-5 mV ADC rails)
        float qf = rintf(v_uV * 4.0f);
        qf = fminf(fmaxf(qf, -20000.0f), 20000.0f);
        d_raw_frame[s * WI_N_CHANNELS + ch] = (int16_t)qf;
    }

    d_art_fast[ch] = af;
    d_art_slow[ch] = as;
    aux->pink_noise[ch] = pink;
    aux->ch_rng[ch] = rng;
}

// ============================================================================
// Hot-Path Kernel 6: Layer 2/3 Spike-Driven 32x32 Phosphene Renderer + MSE
// ============================================================================

__global__ void __launch_bounds__(512, 1) k_plant_render_phosphene(
    const float* __restrict__ d_rate_ema,
    float* __restrict__ d_phosphene,
    const float* __restrict__ d_target_phosphene,
    PlantOracleState* __restrict__ d_oracle
) {
    int tid = threadIdx.x; // 0..511 (each thread handles 2 pixels: tid and tid + 512)
    PlantDeviceAux* aux = get_aux(d_oracle);
    __shared__ float s_rate_px[WI_PHOSPHENE_W * WI_PHOSPHENE_H];
    __shared__ float s_kex_prev[WI_PHOSPHENE_W * WI_PHOSPHENE_H];
    __shared__ float s_mse[512];

    // Step 1: Aggregate smoothed Layer 2/3 excitatory firing rates & snapshot 2D [K+]_o grid
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        int p = tid + pass * 512;
        int px = p & 31;
        int py = p >> 5;
        uint32_t q = pixel_to_q((uint32_t)px, (uint32_t)py);

        float sum_r = 0.0f;
        int cnt = 0;
        for (int k = 0; k <= kBaseExcPerPixel; ++k) {
            int ni = (k << 10) | (int)q;
            if (ni < WI_N_EXCITATORY) {
                sum_r += d_rate_ema[ni];
                cnt += 1;
            }
        }
        s_rate_px[p] = (cnt > 0) ? (sum_r / (float)cnt) : 0.0f;
        s_kex_prev[p] = aux->k_ex_grid[p];
    }
    __syncthreads();

    // Step 2: 2D [K+]_o lateral diffusion PDE (Neumann zero-flux BCs) with smooth Hill efflux
    //         and Michaelis-Menten astrocytic clearance + linearized L2/3 phosphene readout
    float mse_acc = 0.0f;
    constexpr float kPhosAlpha = 0.016f;
    constexpr float kKexDiffStep = kKexGridDiffMm2S * kTickSec / (0.25f * 0.25f); // dx = 0.25 mm
    constexpr float kKexDecayStep = kTickSec / kKexGridTauSec;

    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        int p = tid + pass * 512;
        int px = p & 31;
        int py = p >> 5;

        int xm = clamp_int(px - 1, 0, 31);
        int xp = clamp_int(px + 1, 0, 31);
        int ym = clamp_int(py - 1, 0, 31);
        int yp = clamp_int(py + 1, 0, 31);

        // 2D extracellular [K+]_o diffusion update (Neumann zero-flux BCs via clamped neighbors)
        // Smooth C^infty Hill-function activity-dependent efflux minus Michaelis-Menten glial clearance
        float k_c = s_kex_prev[p];
        float k_lap = s_kex_prev[(py << 5) | xm] + s_kex_prev[(py << 5) | xp]
                    + s_kex_prev[(ym << 5) | px] + s_kex_prev[(yp << 5) | px]
                    - 4.0f * k_c;
        float r_pos = fmaxf(s_rate_px[p], 0.0f);
        float rn    = r_pos * (1.0f / kKexGridRateHalf);
        float rn2   = rn * rn;
        float rn5   = rn2 * rn2 * rn;
        float k_pump  = kKexGridPumpMax * (rn5 / (1.0f + rn5)) * kTickSec;
        float k_clear = (kKexGridGlialMax * (k_c / (kKexGridGlialKm + k_c))) * kTickSec + kKexDecayStep * k_c;
        float k_next  = fminf(fmaxf(k_c + kKexDiffStep * k_lap + k_pump - k_clear, 0.0f), 6.0f);
        aux->k_ex_grid[p] = k_next;

        float r_sm = 0.52f * s_rate_px[(py << 5) | px]
                   + 0.09f * (s_rate_px[(py << 5) | xm] + s_rate_px[(py << 5) | xp] +
                              s_rate_px[(ym << 5) | px] + s_rate_px[(yp << 5) | px])
                   + 0.03f * (s_rate_px[(ym << 5) | xm] + s_rate_px[(ym << 5) | xp] +
                              s_rate_px[(yp << 5) | xm] + s_rate_px[(yp << 5) | xp]);

        // Linearized phosphene readout: baseline ~10 Hz -> 0.0 dark; target ~40 Hz -> 1.0 bright
        float p_inst = fminf(fmaxf((r_sm - 10.0f) * (1.0f / 30.0f), 0.0f), 1.0f);
        float p_new = (1.0f - kPhosAlpha) * d_phosphene[p] + kPhosAlpha * p_inst;
        d_phosphene[p] = p_new;

        float diff = p_new - d_target_phosphene[p];
        mse_acc += diff * diff;
    }

    s_mse[tid] = mse_acc;
    __syncthreads();

    for (int stride = 256; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_mse[tid] += s_mse[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        d_oracle->phosphene_mse = s_mse[0] * (1.0f / (float)(WI_PHOSPHENE_W * WI_PHOSPHENE_H));
    }
}

} // namespace

// ============================================================================
// PlantAdEx Public Methods
// ============================================================================

void PlantAdEx::init(const wi_engine_config_t& config, cudaStream_t stream) {
    if (d_v != nullptr || d_oracle != nullptr) {
        destroy();
    }

    cfg = config;
    // Automatically apply PEDOT:PSS physical water window [-0.9 V, +0.6 V] if caller selected
    // PEDOT:PSS without manually modifying SIROF default limits.
    if (cfg.safety.coating == WI_COATING_PEDOT_PSS &&
        fabsf(cfg.safety.e_mc_min_V - (-0.6f)) < 1.0e-5f &&
        fabsf(cfg.safety.e_ma_max_V - 0.8f) < 1.0e-5f) {
        cfg.safety.e_mc_min_V = -0.9f;
        cfg.safety.e_ma_max_V = 0.6f;
    }

    tick_idx = 0ull;
    consecutive_high_ticks = 0;

    const size_t n_f   = (size_t)WI_N_NEURONS * sizeof(float);
    const size_t n_u8  = (size_t)WI_N_NEURONS * sizeof(uint8_t);
    const size_t n_u32 = (size_t)WI_N_NEURONS * sizeof(uint32_t);
    const size_t n_u64 = (size_t)WI_N_NEURONS * sizeof(uint64_t);
    const size_t syn_cnt = (size_t)WI_N_NEURONS * (size_t)WI_SYNAPSES_PER_NEURON;
    const size_t m_f   = (size_t)WI_N_MODES * sizeof(float);
    const size_t p_f   = (size_t)(WI_PHOSPHENE_W * WI_PHOSPHENE_H) * sizeof(float);
    const size_t s_f   = (size_t)WI_N_STIM_ACTIVE * sizeof(float);
    const size_t h_f   = (size_t)WI_N_HEAT_ZONES * sizeof(float);
    const size_t h_i32 = (size_t)WI_N_HEAT_ZONES * sizeof(int32_t);
    const size_t c_f   = (size_t)WI_N_CHANNELS * sizeof(float);
    const size_t r_i16 = (size_t)(WI_SAMPLES_PER_TICK * WI_N_CHANNELS) * sizeof(int16_t);

    bool ok = true;
    auto alloc_checked = [&](auto** ptr, size_t bytes, const char* what) {
        if (!ok) return;
        if (!check_cuda(cudaMalloc(ptr, bytes), what)) {
            *ptr = nullptr;
            ok = false;
        }
    };

    // Per-neuron biophysical state
    alloc_checked(&d_v, n_f, "malloc d_v");
    alloc_checked(&d_w, n_f, "malloc d_w");
    alloc_checked(&d_g_ampa, n_f, "malloc d_g_ampa");
    alloc_checked(&d_g_nmda, n_f, "malloc d_g_nmda");
    alloc_checked(&d_g_gaba, n_f, "malloc d_g_gaba");
    alloc_checked(&d_std_x, n_f, "malloc d_std_x");
    alloc_checked(&d_icms_hab, n_f, "malloc d_icms_hab");
    alloc_checked(&d_pos_x, n_f, "malloc d_pos_x");
    alloc_checked(&d_pos_y, n_f, "malloc d_pos_y");
    alloc_checked(&d_is_exc, n_u8, "malloc d_is_exc");
    alloc_checked(&d_spiked, n_u8, "malloc d_spiked");
    alloc_checked(&d_rate_ema, n_f, "malloc d_rate_ema");
    alloc_checked(&d_rng, n_u32, "malloc d_rng");
    alloc_checked(&d_spike_ring, n_u64, "malloc d_spike_ring");
    alloc_checked(&d_spk_amp_scale, n_f, "malloc d_spk_amp_scale");
    alloc_checked(&d_spk_morph, n_u8, "malloc d_spk_morph");

    // Sparse CSR recurrent synapse tables [WI_N_NEURONS * WI_SYNAPSES_PER_NEURON]
    alloc_checked(&d_syn_pre_idx, syn_cnt * sizeof(int32_t), "malloc d_syn_pre_idx");
    alloc_checked(&d_syn_weight,  syn_cnt * sizeof(float),   "malloc d_syn_weight");
    alloc_checked(&d_syn_delay,   syn_cnt * sizeof(uint8_t), "malloc d_syn_delay");

    // Mode aggregation, phosphenes & focal seizure persistence
    alloc_checked(&d_mode_exc_rate, m_f, "malloc d_mode_exc_rate");
    alloc_checked(&d_mode_inh_rate, m_f, "malloc d_mode_inh_rate");
    alloc_checked(&d_phosphene, p_f, "malloc d_phosphene");
    alloc_checked(&d_target_phosphene, p_f, "malloc d_target_phosphene");
    alloc_checked(&d_zone_high_ticks, h_i32, "malloc d_zone_high_ticks");

    // Ground-truth Randles electrochemistry & 16-zone bioheat
    alloc_checked(&d_vpol, s_f, "malloc d_vpol");
    alloc_checked(&d_rs_ohm, s_f, "malloc d_rs_ohm");
    alloc_checked(&d_dc_acc_nC, s_f, "malloc d_dc_acc_nC");
    alloc_checked(&d_temp_C, h_f, "malloc d_temp_C");

    // Electrode micromotion drift & causal noisy hardware sense bus
    alloc_checked(&d_stim_drift_x, s_f, "malloc d_stim_drift_x");
    alloc_checked(&d_stim_drift_y, s_f, "malloc d_stim_drift_y");
    alloc_checked(&d_rec_gain_drift, c_f, "malloc d_rec_gain_drift");
    alloc_checked(&d_hw_sense_vpeak, s_f, "malloc d_hw_sense_vpeak");
    alloc_checked(&d_hw_sense_z_ohm, s_f, "malloc d_hw_sense_z_ohm");
    alloc_checked(&d_hw_sense_temp_C, h_f, "malloc d_hw_sense_temp_C");

    // Heterogeneous artifact physics, synaptic LFP & raw 20 kHz ADC frame
    alloc_checked(&d_art_fast, c_f, "malloc d_art_fast");
    alloc_checked(&d_art_slow, c_f, "malloc d_art_slow");
    alloc_checked(&d_art_tau_fast, c_f, "malloc d_art_tau_fast");
    alloc_checked(&d_art_tau_slow, c_f, "malloc d_art_tau_slow");
    alloc_checked(&d_lfp_syn, c_f, "malloc d_lfp_syn");
    alloc_checked(&d_raw_frame, r_i16, "malloc d_raw_frame");

    PlantOracleBlock* blk = nullptr;
    alloc_checked(&blk, sizeof(PlantOracleBlock), "malloc d_oracle");
    d_oracle = (blk != nullptr) ? &blk->pub : nullptr;

    if (!ok) {
        destroy();
        return;
    }

    if (!check_cuda(cudaMemsetAsync(d_target_phosphene, 0, p_f, stream), "memset d_target_phosphene")) {
        destroy();
        return;
    }

    reset(cfg.seed, stream);
}

void PlantAdEx::destroy() {
    auto safe_free = [](auto*& ptr) {
        if (ptr != nullptr) {
            cudaFree(ptr);
            ptr = nullptr;
        }
    };

    safe_free(d_v);
    safe_free(d_w);
    safe_free(d_g_ampa);
    safe_free(d_g_nmda);
    safe_free(d_g_gaba);
    safe_free(d_std_x);
    safe_free(d_icms_hab);
    safe_free(d_pos_x);
    safe_free(d_pos_y);
    safe_free(d_is_exc);
    safe_free(d_spiked);
    safe_free(d_rate_ema);
    safe_free(d_rng);
    safe_free(d_spike_ring);
    safe_free(d_spk_amp_scale);
    safe_free(d_spk_morph);

    safe_free(d_syn_pre_idx);
    safe_free(d_syn_weight);
    safe_free(d_syn_delay);

    safe_free(d_mode_exc_rate);
    safe_free(d_mode_inh_rate);
    safe_free(d_phosphene);
    safe_free(d_target_phosphene);
    safe_free(d_zone_high_ticks);

    safe_free(d_vpol);
    safe_free(d_rs_ohm);
    safe_free(d_dc_acc_nC);
    safe_free(d_temp_C);

    safe_free(d_stim_drift_x);
    safe_free(d_stim_drift_y);
    safe_free(d_rec_gain_drift);
    safe_free(d_hw_sense_vpeak);
    safe_free(d_hw_sense_z_ohm);
    safe_free(d_hw_sense_temp_C);

    safe_free(d_art_fast);
    safe_free(d_art_slow);
    safe_free(d_art_tau_fast);
    safe_free(d_art_tau_slow);
    safe_free(d_lfp_syn);
    safe_free(d_raw_frame);

    safe_free(d_oracle);

    tick_idx = 0ull;
    consecutive_high_ticks = 0;
}

void PlantAdEx::reset(uint32_t seed, cudaStream_t stream) {
    if (d_v == nullptr || d_oracle == nullptr) return;

    cfg.seed = seed;
    tick_idx = 0ull;
    consecutive_high_ticks = 0;

    if (!check_cuda(cudaMemsetAsync(d_raw_frame, 0,
                                    (size_t)(WI_SAMPLES_PER_TICK * WI_N_CHANNELS) * sizeof(int16_t),
                                    stream),
                    "reset memset d_raw_frame")) {
        return;
    }

    // 1. Reset per-neuron states & 2D cortical sheet positions
    k_plant_reset_neurons<<<(WI_N_NEURONS + 255) / 256, 256, 0, stream>>>(
        seed, d_v, d_w, d_g_ampa, d_g_nmda, d_g_gaba, d_std_x, d_icms_hab,
        d_pos_x, d_pos_y, d_is_exc, d_spiked, d_rate_ema, d_rng,
        d_spike_ring, d_spk_amp_scale, d_spk_morph, d_oracle
    );

    // 2. Build deterministic sparse neuron-to-neuron CSR recurrent table on GPU
    k_plant_build_csr<<<(WI_N_NEURONS + 255) / 256, 256, 0, stream>>>(
        seed, d_pos_x, d_pos_y, d_syn_pre_idx, d_syn_weight, d_syn_delay
    );

    // 3. Reset electrochemistry, bioheat, drift, causal hardware sense bus & oracle
    k_plant_reset_aux_and_stim<<<1, WI_N_STIM_ACTIVE, 0, stream>>>(
        seed, cfg.tdm_period_ticks, cfg.safety.coating, cfg.faults,
        d_mode_exc_rate, d_mode_inh_rate, d_zone_high_ticks,
        d_vpol, d_rs_ohm, d_dc_acc_nC, d_temp_C,
        d_stim_drift_x, d_stim_drift_y,
        d_hw_sense_vpeak, d_hw_sense_z_ohm, d_hw_sense_temp_C, d_oracle
    );

    // 4. Reset per-channel heterogeneous artifacts, synaptic LFP & recording drift
    k_plant_reset_channels<<<(WI_N_CHANNELS + 255) / 256, 256, 0, stream>>>(
        seed, d_art_fast, d_art_slow, d_art_tau_fast, d_art_tau_slow,
        d_lfp_syn, d_phosphene, d_rec_gain_drift, d_oracle
    );

    check_cuda(cudaStreamSynchronize(stream), "reset sync");
}

void PlantAdEx::update_faults(const wi_fault_config_t& faults, cudaStream_t stream) {
    cfg.faults = faults;
    if (d_oracle != nullptr) {
        PlantDeviceAux* aux = get_aux(d_oracle);
        check_cuda(cudaMemcpyAsync(&aux->dev_faults, &faults, sizeof(wi_fault_config_t),
                                   cudaMemcpyHostToDevice, stream),
                   "update_faults H2D");
        check_cuda(cudaStreamSynchronize(stream), "update_faults sync");
    }
}

void PlantAdEx::set_target_phosphene(const float* h_target_32x32, cudaStream_t stream) {
    if (h_target_32x32 == nullptr || d_target_phosphene == nullptr) return;
    check_cuda(cudaMemcpyAsync(d_target_phosphene, h_target_32x32,
                               (size_t)(WI_PHOSPHENE_W * WI_PHOSPHENE_H) * sizeof(float),
                               cudaMemcpyHostToDevice, stream),
               "set_target_phosphene H2D");
    check_cuda(cudaStreamSynchronize(stream), "set_target_phosphene sync");
}

void PlantAdEx::enqueue_step(
    cudaStream_t stream,
    const float* d_stim_uA,
    int32_t is_zap_slot,
    uint64_t tick_index,
    const wi_fault_config_t& faults
) {
    if (d_v == nullptr || d_oracle == nullptr) return;
    tick_idx = tick_index;

    // Detect CUDA Graph capture without any host sync:
    // - When captured into a graph, read live aux->dev_faults so update_faults() takes effect
    //   immediately on graph replay without requiring graph re-capture.
    // - When launched directly on a stream, use the `faults` argument passed by value.
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    int32_t use_dev_faults = 0;
    if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
        cap_status == cudaStreamCaptureStatusActive) {
        use_dev_faults = 1;
    }

    // 1. Ground-truth Randles electrochemistry, 16-zone Pennes bioheat, stim drift & hardware sense bus
    k_plant_precompute_and_electrochem<<<1, WI_N_STIM_ACTIVE, 0, stream>>>(
        d_stim_uA, is_zap_slot, use_dev_faults, faults, cfg.safety,
        d_vpol, d_rs_ohm, d_dc_acc_nC, d_temp_C,
        d_stim_drift_x, d_stim_drift_y,
        d_hw_sense_vpeak, d_hw_sense_z_ohm, d_hw_sense_temp_C, d_oracle
    );

    // 2. Sparse CSR neuron-to-neuron delayed synaptic transmission (1 warp = 1 neuron, coalesced)
    k_plant_synaptic_gather<<<(WI_N_NEURONS + 7) / 8, 256, 0, stream>>>(
        use_dev_faults, faults,
        d_syn_pre_idx, d_syn_weight, d_syn_delay,
        d_spike_ring, d_std_x,
        d_g_ampa, d_g_nmda, d_g_gaba, d_oracle
    );

    // 3. AdEx neuron integration (2 substeps x 0.25 ms) + NMDA Mg2+ + [K+]_o/KCC2 + ICMS + habituation
    k_plant_step_neurons<<<(WI_N_NEURONS + 255) / 256, 256, 0, stream>>>(
        is_zap_slot,
        d_v, d_w, d_g_ampa, d_g_nmda, d_g_gaba, d_std_x, d_icms_hab,
        d_pos_x, d_pos_y, d_spiked, d_rate_ema, d_rng, d_spike_ring,
        d_stim_drift_x, d_stim_drift_y, d_mode_inh_rate, d_oracle
    );

    // 4. Mode firing rates, synchrony index, peak mode rate, focal & global seizure oracle
    k_plant_finalize_oracle<<<1, WI_N_MODES, 0, stream>>>(
        d_mode_exc_rate, d_mode_inh_rate, d_zone_high_ticks, d_oracle
    );

    // 5. 20 kHz 10x1024 raw int16 ADC frame (analytic 3 spike morphologies + synaptic LFP + RC artifact)
    k_plant_synthesize_raw_frame<<<(WI_N_CHANNELS + 255) / 256, 256, 0, stream>>>(
        is_zap_slot, use_dev_faults, faults, cfg.safety,
        d_spiked, d_pos_x, d_pos_y, d_spk_amp_scale, d_spk_morph,
        d_stim_drift_x, d_stim_drift_y, d_rec_gain_drift,
        d_art_fast, d_art_slow, d_art_tau_fast, d_art_tau_slow,
        d_lfp_syn, d_raw_frame, d_oracle
    );

    // 6. Linearized L2/3 32x32 phosphene readout (~31 ms persistence), 2D [K+]_o diffusion & MSE
    k_plant_render_phosphene<<<1, 512, 0, stream>>>(
        d_rate_ema, d_phosphene, d_target_phosphene, d_oracle
    );
}

void PlantAdEx::copy_oracle(PlantOracleState* h_out, cudaStream_t stream) const {
    if (h_out == nullptr || d_oracle == nullptr) return;
    check_cuda(cudaMemcpyAsync(h_out, d_oracle, sizeof(PlantOracleState),
                               cudaMemcpyDeviceToHost, stream),
               "copy_oracle D2H");
}

void PlantAdEx::copy_phosphene(float* h_out_32x32, cudaStream_t stream) const {
    if (h_out_32x32 == nullptr || d_phosphene == nullptr) return;
    check_cuda(cudaMemcpyAsync(h_out_32x32, d_phosphene,
                               (size_t)(WI_PHOSPHENE_W * WI_PHOSPHENE_H) * sizeof(float),
                               cudaMemcpyDeviceToHost, stream),
               "copy_phosphene D2H");
}

void PlantAdEx::copy_oracle_modes(float* h_out_64, cudaStream_t stream) const {
    if (h_out_64 == nullptr || d_mode_exc_rate == nullptr) return;
    check_cuda(cudaMemcpyAsync(h_out_64, d_mode_exc_rate,
                               (size_t)WI_N_MODES * sizeof(float),
                               cudaMemcpyDeviceToHost, stream),
               "copy_oracle_modes D2H");
}

void PlantAdEx::copy_raw_frame(int16_t* h_out_10x1024, cudaStream_t stream) const {
    if (h_out_10x1024 == nullptr || d_raw_frame == nullptr) return;
    check_cuda(cudaMemcpyAsync(h_out_10x1024, d_raw_frame,
                               (size_t)(WI_SAMPLES_PER_TICK * WI_N_CHANNELS) * sizeof(int16_t),
                               cudaMemcpyDeviceToHost, stream),
               "copy_raw_frame D2H");
}

void PlantAdEx::copy_heat_map(float* h_out_16, cudaStream_t stream) const {
    if (h_out_16 == nullptr || d_temp_C == nullptr) return;
    check_cuda(cudaMemcpyAsync(h_out_16, d_temp_C,
                               (size_t)WI_N_HEAT_ZONES * sizeof(float),
                               cudaMemcpyDeviceToHost, stream),
               "copy_heat_map D2H");
}

} // namespace writein
