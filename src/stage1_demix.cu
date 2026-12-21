// Stage 1: Strictly Causal Artifact Cleaning, Bandpass Filtering & Spatially Tiled OMP Demixer.
//
// Two explicit architectural modes (selected by d_last_stim_uA):
//   1. Replay mode (d_last_stim_uA == nullptr):
//      - Strictly causal Leave-One-Channel-Out (LOCO) CAR + LOCO CCIPCA spatial projection
//        (capped at 4 spatial modes on <=32-ch probes matching O'Shea & Shenoy K_c = 4, and
//        6 spatial modes on >32-ch arrays; single-channel-dominated modes guarded at u_c^2 < 0.75*||u||^2)
//      - Causal prior-pulse template + 1st-order timing-jitter (dtpl/dk) + regularized 2x2 LS gain fit
//      - Explicit clinical blanking toggle (enable_blanking=0 => zero blanking, zero IIR damping)
//   2. Closed-loop SIL mode (d_last_stim_uA != nullptr):
//      - Command-conditioned 1/r drive-normalized per-channel template + adaptive slow-tail observer
//      - LOCO CAR + 2-section SOS 300-6000 Hz Butterworth bandpass + parallel causal LFP branch
//      - Full 3.0 ms post-pulse MUA rate hold on d_mode_rates (k < 60, slots 1..6); does NOT run
//        post-pulse CCIPCA/ERAASR on d_mode_rates while OMP single-unit detection stays active
//      - Unsupervised online quiet-baseline MUA calibration (ZERO compile-time WI_N_NEURONS knowledge)
//
// Zero dynamic allocations or host syncs inside enqueue_step() -> 100% CUDA Graph capturable.
// Strictly 0.0 ms future lookahead; portable CUDA C++17 across Windows MSVC + CUDA 12.x and Linux GCC.

#include "writein/stage1_demix.cuh"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace writein {
namespace {

// Runtime ablation toggle (read once inside Stage1Demixer::init(); zero ABI change).
std::atomic<int32_t> g_abl_no_s1_cal_guard{0};

// === Physical & DSP Constants (fs = 20,000 Hz, dt = 50 us = 0.05 ms) ===
constexpr float kLsbToUv        = 0.25f;       // 0.25 uV / LSB int16 ADC scale
constexpr float kSatHardLsb     = 15000.0f;    // Clinical blanking hard threshold (3750 uV)
constexpr float kSatKneeLsb     = 12000.0f;    // Clinical blanking knee start (3000 uV)
constexpr float kSpRailReplay   = 30000.0f;    // True int16 ADC rail gate for spatial projection (7500 uV)
constexpr float kSpRailPlant    = 19500.0f;    // PlantAdEx +/-5 mV ADC rail gate (4875 uV)
// Generic 2-pole observer / fallback slow-tail decay constants:
// tau_fast = 0.25 ms, tau_slow = 1.80 ms
constexpr float kAlphaArtFast   = 0.81873075f; // exp(-0.05 ms / 0.25 ms)
constexpr float kAlphaArtSlow   = 0.97260448f; // exp(-0.05 ms / 1.80 ms)
constexpr float kAlphaLfp       = 0.08994300f; // 1 - exp(-2*pi*300 / 20000)
constexpr int32_t kTrainGapResetSamples = 600; // >30 ms silent gap resets online train template phase
constexpr int32_t kNoRecentPulseSamples = 1000000;

// Quiet noise-floor & unsupervised online MUA baseline calibration constants.
// Stage 1 NEVER inspects compile-time WI_N_NEURONS: local neuron-density scaling is learned
// online from observed pre-stimulation quiet excess MUA power referenced to kNominalRestRateHz.
constexpr float kInitTileNoisePow      = 42.3f;   // Initial per-tile SOS-filtered noise variance prior (uV^2)
constexpr float kRefOmpSpkAmpUv        = 125.0f;  // Nominal rec_gain=1.0 mean OMP spike amplitude (uV)
constexpr float kNominalRestRateHz     = 10.2f;   // Resting E+I MUA prior (Hz); gives ~1.18x conservative lead for TDM-10 EMA
constexpr float kInitBaseExcessPow     = 362.0f;  // Uncalibrated startup prior preserving 10.2/362 = 8.5/302 (uV^2)
constexpr float kMinBaseExcessPow      = 120.0f;  // Lower clamp below 16k resting ~193 uV^2 so 16k never clips at floor
constexpr float kRef1xDensityExcessPow = 200.0f;  // Reference 1.0x resting excess power for Poisson occupancy density_scale
constexpr float kMaxBaseExcessPow      = 5000.0f; // Upper clamp (supports >16x nominal local neuron density)
constexpr float kMinValidCalExcessPow  = 50.0f;   // Minimum post-transient biological excess power accepted for calibration
// Lag 1..3 autocorrelations of the base asymmetric 16-tap unit-norm spike template
constexpr float kTplAc1 =  0.51355f;
constexpr float kTplAc2 = -0.25888f;
constexpr float kTplAc3 = -0.46883f;
constexpr float kCalWarmupListenTicks  = 105.0f;  // Wait 52.5 ms past membrane startup silence & rebound wave before calibrating
constexpr float kCalWindowTicks        = 60.0f;   // 60 calm ticks (30 ms, 3,840 tile-ticks) — locks 100% within 240-tick boot on 16k & 49k
constexpr float kCcipcaCapSamples      = 40.0f;   // Causal CCIPCA effective tracking window (samples)
constexpr float kLocoDomRatioLimit     = 0.75f;   // Guard: skip LOCO mode on ch if u_c^2 >= 0.75 * ||u||^2

// Coalesced auxiliary device state layout stored inside d_pulse_tpl_var (17 rows x WI_N_CHANNELS).
// Every row has stride WI_N_CHANNELS for coalesced GPU memory access.
constexpr int kNumSpModes        = 6;  // Buffer capacity for causal CCIPCA spatial modes (capped to 4 on <=32-ch)
constexpr int kNumSpModesProbe   = 4;  // O'Shea & Shenoy K_c = 4 cap on <=32-ch linear probes
constexpr int kAuxSpBasis0       = 0;  // rows 0..5:  [6 x WI_N_CHANNELS] CCIPCA spatial vectors
constexpr int kAuxPulseShift     = 6;  // row 6:      [WI_N_CHANNELS] causal dtpl/dk timing-jitter coeff
constexpr int kAuxGainNum        = 7;  // row 7:      [WI_N_CHANNELS] per-pulse LS accum g_num (k=0..15)
constexpr int kAuxGainDen        = 8;  // row 8:      [WI_N_CHANNELS] per-pulse LS accum g_den (k=0..15)
constexpr int kAuxShiftNum       = 9;  // row 9:      [WI_N_CHANNELS] per-pulse LS accum s_num (k=0..15)
constexpr int kAuxShiftDen       = 10; // row 10:     [WI_N_CHANNELS] per-pulse LS accum s_den (k=0..15)
constexpr int kAuxGsCross        = 11; // row 11:     [WI_N_CHANNELS] per-pulse LS accum gs_cross (k=0..15)
constexpr int kAuxClDrive        = 12; // row 12:     [WI_N_CHANNELS] latched closed-loop 1/r stim drive
constexpr int kAuxAlphaTail      = 13; // row 13:     [WI_N_CHANNELS] adaptive per-channel slow-tail decay
constexpr int kAuxTileNoiseFloor = 14; // row 14:     [0..63] tile_nf (uV^2); [64..127] tile_ex_pow scratch
constexpr int kAuxTileSpkAmp     = 15; // row 15:     [0..63] per-tile calm OMP spike amplitude EMA (uV)
constexpr int kAuxScalars        = 16; // row 16:     [0]=cc_cnt, [1]=cal_warm, [2]=cal_cnt, [3]=cal_sum, [4]=base_ex_pow, [5]=prev_cand_ex, [6]=stable_streak, [7]=prev_cycle_calm, [8]=last_cal_ssp, [9]=base_spk_amp, [10]=prev_env, [11]=prev_peak_env, [64..127]=unstim_cnt
constexpr int kAuxTotalRows      = 17;

// Exact 2-section SOS 2nd-order Butterworth bandpass (300 - 6,000 Hz @ 20 kHz)
// Section 1: 300 Hz HP Butterworth poles paired with zeros at z = +1 (0 dB @ 1500 Hz, -3.01 dB @ 300 Hz)
constexpr float kSos1B0 =  0.93367008f;
constexpr float kSos1B1 = -1.86734016f;
constexpr float kSos1B2 =  0.93367008f;
constexpr float kSos1A1 = -1.86693727f;
constexpr float kSos1A2 =  0.87582632f;

// Section 2: 6000 Hz LP Butterworth poles paired with zeros at z = -1 (0 dB @ 1500 Hz, -3.01 dB @ 6000 Hz)
constexpr float kSos2B0 =  0.38598712f;
constexpr float kSos2B1 =  0.77197424f;
constexpr float kSos2B2 =  0.38598712f;
constexpr float kSos2A1 =  0.33742284f;
constexpr float kSos2A2 =  0.20937688f;

// Bit-exact NaN/Inf guard immune to --use_fast_math
__device__ __forceinline__ float sanitize_float(float x, float lo, float hi, float fallback = 0.0f) {
    const uint32_t bits = __float_as_uint(x);
    if ((bits & 0x7F800000u) == 0x7F800000u) {
        return fallback;
    }
    return fminf(fmaxf(x, lo), hi);
}

template <typename T>
inline void safe_cuda_free(T*& ptr) {
    if (ptr != nullptr) {
        cudaFree(ptr);
        ptr = nullptr;
    }
}

template <typename T>
inline bool checked_cuda_malloc(T** ptr, size_t bytes, const char* label) {
    cudaError_t err = cudaMalloc(reinterpret_cast<void**>(ptr), bytes);
    if (err != cudaSuccess) {
        std::fprintf(stderr, "[writein::Stage1Demixer] cudaMalloc failed for %s (%zu bytes): %s\n",
                     label, bytes, cudaGetErrorString(err));
        *ptr = nullptr;
        return false;
    }
    return true;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    val += __shfl_down_sync(0xFFFFFFFFu, val, 16);
    val += __shfl_down_sync(0xFFFFFFFFu, val, 8);
    val += __shfl_down_sync(0xFFFFFFFFu, val, 4);
    val += __shfl_down_sync(0xFFFFFFFFu, val, 2);
    val += __shfl_down_sync(0xFFFFFFFFu, val, 1);
    return val;
}

__device__ __forceinline__ uint32_t xorshift32(uint32_t& state) {
    uint32_t x = state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    state = x;
    return x;
}

// Initialize per-channel asymmetric 16-tap causal extracellular spike templates.
// Peak negative trough strictly at tap 12 -> only 3 post-peak samples (0.15 ms lag).
// Zero-mean, unit-L2-norm per channel, with slight biophysical width/AHP diversity.
__global__ void stage1_init_templates_kernel(float* d_templates, uint32_t seed) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= WI_N_CHANNELS) return;

    const float base[WI_TEMPLATE_TAPS] = {
         0.00f,  0.00f,  0.00f,  0.00f,
         0.00f,  0.01f,  0.02f,  0.04f,
         0.08f,  0.14f, -0.08f, -0.58f,
        -1.00f, -0.34f,  0.42f,  0.29f
    };

    uint32_t rng = seed ^ (static_cast<uint32_t>(ch + 1) * 2654435761u);
    if (rng == 0u) rng = 1u;
    const float jitter_ahp = ((static_cast<float>(xorshift32(rng) & 0xFFFFu) / 65535.0f) - 0.5f) * 0.10f;
    const float jitter_pre = ((static_cast<float>(xorshift32(rng) & 0xFFFFu) / 65535.0f) - 0.5f) * 0.06f;

    float w[WI_TEMPLATE_TAPS];
    float mean = 0.0f;
    #pragma unroll
    for (int k = 0; k < WI_TEMPLATE_TAPS; ++k) {
        float v = base[k];
        if (k == 14 || k == 15) v += jitter_ahp;
        if (k == 10 || k == 11) v += jitter_pre;
        w[k] = v;
        mean += v;
    }
    mean /= static_cast<float>(WI_TEMPLATE_TAPS);

    float norm2 = 0.0f;
    #pragma unroll
    for (int k = 0; k < WI_TEMPLATE_TAPS; ++k) {
        w[k] -= mean;
        norm2 += w[k] * w[k];
    }
    const float inv_norm = rsqrtf(fmaxf(norm2, 1e-8f));

    float* dst = d_templates + ch * WI_TEMPLATE_TAPS;
    #pragma unroll
    for (int k = 0; k < WI_TEMPLATE_TAPS; ++k) {
        dst[k] = w[k] * inv_norm;
    }
}

// Precompute coalesced [WI_N_STIM_ACTIVE x WI_N_CHANNELS] 1/r spatial coupling LUT once in init().
// Eliminates 131,072 rsqrtf ops per tick during closed-loop execution.
__global__ void stage1_init_stim_lut_kernel(float* d_stim_dist_lut) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = WI_N_CHANNELS * WI_N_STIM_ACTIVE;
    if (idx >= total) return;

    const int j = idx / WI_N_CHANNELS;
    const int ch = idx - j * WI_N_CHANNELS;

    const float cx = static_cast<float>(ch & (WI_GRID_W - 1));
    const float cy = static_cast<float>(ch >> 5);
    const int sm = j >> 1;
    const int sub = j & 1;
    const float sx = static_cast<float>(sm & 7) * 4.0f + ((sub == 0) ? 1.5f : 2.5f);
    const float sy = static_cast<float>(sm >> 3) * 4.0f + ((sub == 0) ? 1.5f : 2.5f);
    const float dx = cx - sx;
    const float dy = cy - sy;
    d_stim_dist_lut[idx] = rsqrtf(dx * dx + dy * dy + 1.0f);
}

__global__ void stage1_reset_state_kernel(
    float* d_art_gain,
    float* d_pulse_gain,
    float* d_aux_buf,
    float* d_pulse_count,
    int32_t* d_samples_since_pulse
) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch < WI_N_CHANNELS) {
        d_art_gain[ch] = 8.0f;
        d_pulse_gain[ch] = 1.0f;
        d_aux_buf[kAuxAlphaTail * WI_N_CHANNELS + ch] = kAlphaArtSlow;
    }
    if (ch < WI_N_MODES) {
        d_aux_buf[kAuxTileNoiseFloor * WI_N_CHANNELS + ch] = kInitTileNoisePow;
        d_aux_buf[kAuxTileNoiseFloor * WI_N_CHANNELS + WI_N_MODES + ch] = -1.0f;
        d_aux_buf[kAuxTileSpkAmp * WI_N_CHANNELS + ch] = kRefOmpSpkAmpUv;
    }
    if (ch == 0) {
        d_pulse_count[0] = 0.0f;
        d_samples_since_pulse[0] = kNoRecentPulseSamples;
        const int sc_base = kAuxScalars * WI_N_CHANNELS;
        d_aux_buf[sc_base + 0] = 0.0f;
        d_aux_buf[sc_base + 1] = 0.0f;
        d_aux_buf[sc_base + 2] = 0.0f;
        d_aux_buf[sc_base + 3] = 0.0f;
        d_aux_buf[sc_base + 4] = kInitBaseExcessPow;
        d_aux_buf[sc_base + 5] = 0.0f;
        d_aux_buf[sc_base + 6] = 0.0f;
        d_aux_buf[sc_base + 7] = 0.0f;
        d_aux_buf[sc_base + 8] = 0.0f;
        d_aux_buf[sc_base + 9] = kRefOmpSpkAmpUv;
        d_aux_buf[sc_base + 10] = 0.0f;
        d_aux_buf[sc_base + 11] = 0.0f;
    }
}

// Uniform block-wide scalar sum helper (all threads in block must call uniformly!)
__device__ __forceinline__ float block_reduce_sum_1(
    float val,
    int lane,
    int warp,
    int n_warps,
    float* s_warp_a,
    float& s_out
) {
    const float ws = warp_reduce_sum(val);
    if (n_warps == 1) {
        return __shfl_sync(0xFFFFFFFFu, ws, 0);
    }
    if (lane == 0) s_warp_a[warp] = ws;
    __syncthreads();
    if (warp == 0) {
        const float bs = warp_reduce_sum((lane < n_warps) ? s_warp_a[lane] : 0.0f);
        if (lane == 0) s_out = bs;
    }
    __syncthreads();
    return s_out;
}

// Strictly causal Leave-One-Channel-Out (LOCO) projection of one spatial basis vector `basis_val`
// over unsaturated channels (0.0 ms lookahead).
// Excludes channel c from BOTH the mode score dot product and denominator norm so an isolated
// single-channel neural spike cannot project onto itself, and skips single-channel-dominated modes
// where u_c^2 >= kLocoDomRatioLimit * ||u||^2.
__device__ __forceinline__ void apply_causal_spatial_mode_loco(
    float& res,
    float basis_val,
    float unsat_f,
    bool active_ch,
    float car_cnt,
    int lane,
    int warp,
    int n_warps,
    float* s_warp_a,
    float* s_warp_b,
    float* s_warp_c,
    float* s_warp_d,
    float& s_bm,
    float& s_norm2,
    float& s_dot_all
) {
    const float w_b  = warp_reduce_sum(unsat_f * basis_val);
    const float w_b2 = warp_reduce_sum(unsat_f * basis_val * basis_val);
    const float w_rb = warp_reduce_sum(unsat_f * res * basis_val);
    const float w_r  = warp_reduce_sum(unsat_f * res);

    float bm = 0.0f;
    float norm_sq_m = 0.0f;
    float dot_all = 0.0f;
    if (n_warps == 1) {
        if (lane == 0) {
            bm = w_b / fmaxf(car_cnt, 1.0f);
            norm_sq_m = fmaxf(w_b2 - car_cnt * bm * bm, 0.0f);
            dot_all = w_rb - bm * w_r;
        }
        bm = __shfl_sync(0xFFFFFFFFu, bm, 0);
        norm_sq_m = __shfl_sync(0xFFFFFFFFu, norm_sq_m, 0);
        dot_all = __shfl_sync(0xFFFFFFFFu, dot_all, 0);
    } else {
        if (lane == 0) {
            s_warp_a[warp] = w_b;
            s_warp_b[warp] = w_b2;
            s_warp_c[warp] = w_rb;
            s_warp_d[warp] = w_r;
        }
        __syncthreads();
        if (warp == 0) {
            const float sb  = warp_reduce_sum((lane < n_warps) ? s_warp_a[lane] : 0.0f);
            const float sb2 = warp_reduce_sum((lane < n_warps) ? s_warp_b[lane] : 0.0f);
            const float srb = warp_reduce_sum((lane < n_warps) ? s_warp_c[lane] : 0.0f);
            const float sr  = warp_reduce_sum((lane < n_warps) ? s_warp_d[lane] : 0.0f);
            if (lane == 0) {
                const float bm_l = sb / fmaxf(car_cnt, 1.0f);
                s_bm = bm_l;
                s_norm2 = fmaxf(sb2 - car_cnt * bm_l * bm_l, 0.0f);
                s_dot_all = srb - bm_l * sr;
            }
        }
        __syncthreads();
        bm = s_bm;
        norm_sq_m = s_norm2;
        dot_all = s_dot_all;
    }

    if (active_ch && norm_sq_m > 1e-6f) {
        const float u_c = basis_val - bm;
        const float u_c2 = u_c * u_c;
        if (u_c2 < kLocoDomRatioLimit * norm_sq_m) {
            const float dot_loco = dot_all - unsat_f * u_c * res;
            const float denom_loco = fmaxf(norm_sq_m - unsat_f * u_c2, 1e-4f);
            res -= u_c * (dot_loco / denom_loco);
        }
    }
}

// Overflow-proof strictly causal CCIPCA update for one spatial mode `vm` using pre-scaled `u_val` (||u|| <= 1).
// Returns uniform `done == true` if mode `vm` was newly seeded from `u_val` (caller stops advancing higher modes).
__device__ __forceinline__ bool ccipca_update_mode(
    float& vm,
    float& u_val,
    bool active_ch,
    float w1,
    float w2,
    int lane,
    int warp,
    int n_warps,
    float* s_warp_a,
    float* s_warp_b,
    float* s_warp_c,
    float& s_p0,
    float& s_p1,
    int32_t& s_flag
) {
    const float a_vm = active_ch ? vm : 0.0f;
    const float a_u  = active_ch ? u_val : 0.0f;
    const float w_v2 = warp_reduce_sum(a_vm * a_vm);
    const float w_u2 = warp_reduce_sum(a_u * a_u);
    const float w_uv = warp_reduce_sum(a_u * a_vm);

    float c_upd = 0.0f;
    float c_def = 0.0f;
    int32_t mode_action = 0; // 0: normal update, 1: seed vm = u and stop, 2: skip & stop

    if (n_warps == 1) {
        if (lane == 0) {
            if (w_v2 < 1e-10f) {
                mode_action = (w_u2 > 1e-8f) ? 1 : 2;
            } else {
                const float inv_n = rsqrtf(w_v2);
                const float proj = w_uv * inv_n;
                c_upd = w2 * proj;
                c_def = proj * inv_n;
                mode_action = 0;
            }
        }
        mode_action = __shfl_sync(0xFFFFFFFFu, mode_action, 0);
        c_upd = __shfl_sync(0xFFFFFFFFu, c_upd, 0);
        c_def = __shfl_sync(0xFFFFFFFFu, c_def, 0);
    } else {
        if (lane == 0) {
            s_warp_a[warp] = w_v2;
            s_warp_b[warp] = w_u2;
            s_warp_c[warp] = w_uv;
        }
        __syncthreads();
        if (warp == 0) {
            const float sv2 = warp_reduce_sum((lane < n_warps) ? s_warp_a[lane] : 0.0f);
            const float su2 = warp_reduce_sum((lane < n_warps) ? s_warp_b[lane] : 0.0f);
            const float suv = warp_reduce_sum((lane < n_warps) ? s_warp_c[lane] : 0.0f);
            if (lane == 0) {
                if (sv2 < 1e-10f) {
                    s_flag = (su2 > 1e-8f) ? 1 : 2;
                    s_p0 = 0.0f;
                    s_p1 = 0.0f;
                } else {
                    const float inv_n = rsqrtf(sv2);
                    const float proj = suv * inv_n;
                    s_flag = 0;
                    s_p0 = w2 * proj;
                    s_p1 = proj * inv_n;
                }
            }
        }
        __syncthreads();
        mode_action = s_flag;
        c_upd = s_p0;
        c_def = s_p1;
    }

    if (mode_action == 1) {
        if (active_ch) vm = u_val;
        return true;
    }
    if (mode_action == 2) {
        return true;
    }
    if (active_ch) {
        const float vm_old = vm;
        vm = sanitize_float(w1 * vm_old + c_upd * u_val, -2.0f, 2.0f, 0.0f);
        u_val = sanitize_float(u_val - c_def * vm_old, -2.0f, 2.0f, 0.0f);
    }
    return false;
}

// Modified Gram-Schmidt orthogonalization of `v` against `vp` (all threads call uniformly)
__device__ __forceinline__ void ortho_against(
    float& v,
    float vp,
    bool active_ch,
    int lane,
    int warp,
    int n_warps,
    float* s_warp_a,
    float* s_warp_b,
    float& s_p0
) {
    const float av = active_ch ? v : 0.0f;
    const float ap = active_ch ? vp : 0.0f;
    const float w_vv = warp_reduce_sum(av * ap);
    const float w_pp = warp_reduce_sum(ap * ap);
    float coeff = 0.0f;
    if (n_warps == 1) {
        if (lane == 0) {
            coeff = (w_pp > 1e-10f) ? (w_vv / w_pp) : 0.0f;
        }
        coeff = __shfl_sync(0xFFFFFFFFu, coeff, 0);
    } else {
        if (lane == 0) {
            s_warp_a[warp] = w_vv;
            s_warp_b[warp] = w_pp;
        }
        __syncthreads();
        if (warp == 0) {
            const float svv = warp_reduce_sum((lane < n_warps) ? s_warp_a[lane] : 0.0f);
            const float spp = warp_reduce_sum((lane < n_warps) ? s_warp_b[lane] : 0.0f);
            if (lane == 0) {
                s_p0 = (spp > 1e-10f) ? (svv / spp) : 0.0f;
            }
        }
        __syncthreads();
        coeff = s_p0;
    }
    if (active_ch) {
        v -= coeff * vp;
    }
}

// Zero-mean and clamp L2 norm <= 1.0f for float32 overflow immunity (all threads call uniformly)
__device__ __forceinline__ void center_and_cap_mode(
    float& v,
    bool active_ch,
    float inv_n_ch,
    int lane,
    int warp,
    int n_warps,
    float* s_warp_a,
    float& s_p0
) {
    const float sum_v = block_reduce_sum_1(active_ch ? v : 0.0f, lane, warp, n_warps, s_warp_a, s_p0);
    if (active_ch) {
        v -= sum_v * inv_n_ch;
    }
    const float n2 = block_reduce_sum_1(active_ch ? (v * v) : 0.0f, lane, warp, n_warps, s_warp_a, s_p0);
    if (n2 > 1.0f && active_ch) {
        v *= rsqrtf(n2);
    }
}

// ============================================================================
// Kernel 1: Strictly Causal Artifact Subtraction & Filtering (0.0 ms lookahead)
//   - Replay mode (d_last_stim_uA == nullptr): causal prior-pulse template +
//     dtpl/dk jitter + regularized 2x2 LS gain fit + LOCO CAR + LOCO CCIPCA
//     (4 modes on <=32-ch probes matching O'Shea & Shenoy K_c=4, 6 on >32-ch).
//   - Closed-loop SIL mode (d_last_stim_uA != nullptr): command-conditioned
//     1/r drive-normalized template + adaptive slow-tail observer + LOCO CAR.
//   - Explicit blanking toggle + 2-section SOS Butterworth (300-6000 Hz) +
//     parallel LFP + strictly non-zap post-pulse power metering.
//
// Launched as 1 block x block_threads (32 threads for 24 ch, 1024 for 1024 ch).
// 100% strictly causal (0.0 ms future lookahead) & 100% CUDA Graph capturable.
// ============================================================================
__global__ __launch_bounds__(1024, 1)
void stage1_artifact_car_filter_kernel(
    const int16_t* __restrict__ d_raw_frame,
    const float* __restrict__ d_last_stim_uA,
    int32_t n_channels,
    int32_t is_zap_slot,
    int32_t is_recover_slot,
    int32_t enable_blanking,
    float* __restrict__ d_clean_frame,
    float* __restrict__ d_lfp_frame,
    float* __restrict__ d_sos_z1,
    float* __restrict__ d_sos_z2,
    float* __restrict__ d_lfp_state,
    float* __restrict__ d_pulse_tpl,
    float* __restrict__ d_aux_buf,
    float* __restrict__ d_pulse_gain,
    float* __restrict__ d_pulse_count,
    int32_t* __restrict__ d_samples_since_pulse,
    float* __restrict__ d_art_est_fast,
    float* __restrict__ d_art_est_slow,
    float* __restrict__ d_art_gain,
    const float* __restrict__ d_stim_dist_lut,
    float* __restrict__ d_ring_hist,
    float* __restrict__ d_global_stats
) {
    (void)is_recover_slot;
    (void)d_art_gain;
    const int ch = threadIdx.x;
    const int lane = ch & 31;
    const int warp = ch >> 5;
    const int block_n = static_cast<int>(blockDim.x);
    const int n_warps = block_n >> 5;
    const bool active_ch = (ch < n_channels);
    const bool has_cmd = (d_last_stim_uA != nullptr);
    const float inv_n_ch = 1.0f / fmaxf(static_cast<float>(n_channels), 1.0f);
    const int n_sp_modes = (n_channels <= 32) ? kNumSpModesProbe : kNumSpModes;

    __shared__ float s_stim[WI_N_STIM_ACTIVE];
    __shared__ float s_warp_a[32];
    __shared__ float s_warp_b[32];
    __shared__ float s_warp_c[32];
    __shared__ float s_warp_d[32];
    __shared__ float s_car_sum;
    __shared__ float s_car_cnt;
    __shared__ float s_sp_bm;
    __shared__ float s_sp_norm2;
    __shared__ float s_sp_dot;
    __shared__ float s_cc_p0;
    __shared__ float s_cc_p1;
    __shared__ int32_t s_cc_flag;
    __shared__ float s_prior_pulses;
    __shared__ float s_cc_cnt_init;
    __shared__ int32_t s_k0;
    __shared__ int32_t s_reset_train;
    __shared__ int32_t s_reset_cc_p1;
    __shared__ int32_t s_any_stim_nz;
    __shared__ float s_prev_env;
    __shared__ float s_prev_peak_env;
    __shared__ int32_t s_edge_action; // 0=none, 1=same-train next pulse, 2=new train reset

    if (ch == 0) {
        s_any_stim_nz = 0;
        const int sc_base = kAuxScalars * WI_N_CHANNELS;
        s_prev_env = sanitize_float(d_aux_buf[sc_base + 10], 0.0f, 20000.0f, 0.0f);
        s_prev_peak_env = sanitize_float(d_aux_buf[sc_base + 11], 0.0f, 20000.0f, 0.0f);
    }
    __syncthreads();

    // Load stim command amplitudes & detect whether closed-loop actually fired a nonzero pulse
    if (has_cmd) {
        int local_nz = 0;
        for (int j = ch; j < WI_N_STIM_ACTIVE; j += block_n) {
            const float u = sanitize_float(d_last_stim_uA[j], -200.0f, 200.0f, 0.0f);
            s_stim[j] = u;
            if (fabsf(u) > 1e-4f) local_nz = 1;
        }
        if (local_nz != 0) {
            atomicOr(&s_any_stim_nz, 1);
        }
    }
    __syncthreads();

    // In closed-loop (has_cmd == true), an unstimulated zap slot (u == 0 at rest or CBF shutoff)
    // is NOT an actual stimulation pulse! In replay (!has_cmd), every stim_mask zap slot is active.
    const bool actual_zap = (is_zap_slot != 0) && (!has_cmd || s_any_stim_nz != 0);

    // Read persistent pulse phase & train counter on thread 0 (strictly causal past state!)
    // In replay mode (!has_cmd), pulse phase k is snapped causally to exact sample-level rising edges
    // inside the sample loop (0.0 ms lookahead), eliminating +-10-sample tick-quantization jumps.
    if (ch == 0) {
        const int32_t ssp_prev = d_samples_since_pulse[0];
        const float pc_prev = sanitize_float(d_pulse_count[0], 0.0f, 100000.0f, 0.0f);
        if (has_cmd && actual_zap) {
            float pc_cur = pc_prev;
            if (ssp_prev > 0 && ssp_prev < WI_CAUSAL_ERAASR_LEN) {
                pc_cur = fminf(pc_prev + 1.0f, 100000.0f);
                d_pulse_count[0] = pc_cur;
            }
            s_prior_pulses = pc_cur;
            s_reset_train = 0;
            s_reset_cc_p1 = 0;
            s_cc_cnt_init = sanitize_float(d_aux_buf[kAuxScalars * WI_N_CHANNELS + 0], 0.0f, 1e6f, 0.0f);
            s_k0 = 0;
        } else {
            s_prior_pulses = pc_prev;
            s_reset_train = 0;
            s_reset_cc_p1 = 0;
            s_cc_cnt_init = sanitize_float(d_aux_buf[kAuxScalars * WI_N_CHANNELS + 0], 0.0f, 1e6f, 0.0f);
            s_k0 = (ssp_prev >= 0 && ssp_prev <= kNoRecentPulseSamples) ? ssp_prev : kNoRecentPulseSamples;
        }
    }
    __syncthreads();

    float prior_pulses = s_prior_pulses;
    const int32_t k0 = s_k0;
    const int32_t reset_train = s_reset_train;
    const int32_t reset_cc_p1 = s_reset_cc_p1;
    float cc_cnt = s_cc_cnt_init;
    int32_t k_cur = k0;
    float prev_env = s_prev_env;
    float prev_peak_env = s_prev_peak_env;

    // On train reset, zero all 60 template bins for every channel so trial t-1 cannot leak into trial t pulse 0.
    if (reset_train != 0 && active_ch) {
        for (int j = 0; j < WI_CAUSAL_ERAASR_LEN; ++j) {
            d_pulse_tpl[j * WI_N_CHANNELS + ch] = 0.0f;
        }
    }

    const bool need_ccipca = (!has_cmd) && (n_channels >= 8);
    if (need_ccipca && active_ch && (reset_train != 0 || reset_cc_p1 != 0)) {
        for (int m = 0; m < kNumSpModes; ++m) {
            d_aux_buf[(kAuxSpBasis0 + m) * WI_N_CHANNELS + ch] = 0.0f;
        }
    }

    // Zero per-pulse LS accumulators on pulse start (stored in L1-cached d_aux_buf -> 0 register pressure!)
    if (active_ch && (actual_zap || reset_train != 0)) {
        d_aux_buf[kAuxGainNum * WI_N_CHANNELS + ch] = 0.0f;
        d_aux_buf[kAuxGainDen * WI_N_CHANNELS + ch] = 0.0f;
        if (!has_cmd) {
            d_aux_buf[kAuxShiftNum * WI_N_CHANNELS + ch] = 0.0f;
            d_aux_buf[kAuxShiftDen * WI_N_CHANNELS + ch] = 0.0f;
            d_aux_buf[kAuxGsCross * WI_N_CHANNELS + ch] = 0.0f;
        }
    }

    // Closed-loop 1/r spatial drive latch (computed once on actual_zap, stored in L1-cached d_aux_buf)
    if (has_cmd && active_ch && actual_zap) {
        float sd = 0.0f;
        #pragma unroll 4
        for (int j = 0; j < WI_N_STIM_ACTIVE; ++j) {
            const float uj = s_stim[j];
            if (fabsf(uj) > 1e-4f) {
                sd += uj * d_stim_dist_lut[j * WI_N_CHANNELS + ch];
            }
        }
        d_aux_buf[kAuxClDrive * WI_N_CHANNELS + ch] = sanitize_float(sd, -5000.0f, 5000.0f, 0.0f);
        if (ch < WI_N_MODES) {
            // Increment unstim_cnt ONLY on actual_zap so globally muted CBF emergency clamps
            // (!actual_zap) never advance unstim_cnt during hyperexcitable storms.
            const float u_loc = fabsf(s_stim[2 * ch]) + fabsf(s_stim[2 * ch + 1]);
            const int u_idx = kAuxScalars * WI_N_CHANNELS + 64 + ch;
            const float prev_u_cnt = sanitize_float(d_aux_buf[u_idx], 0.0f, 10000.0f, 0.0f);
            d_aux_buf[u_idx] = (u_loc < 0.05f) ? fminf(prev_u_cnt + 1.0f, 1000.0f) : 0.0f;
        }
    }

    // Load minimal hot persistent per-channel states into registers (guarantees 0 register spills!)
    float art_fast = (active_ch && reset_train == 0)
        ? sanitize_float(d_art_est_fast[ch], -12000.0f, 12000.0f, 0.0f)
        : 0.0f;
    float art_slow = (active_ch && reset_train == 0)
        ? sanitize_float(d_art_est_slow[ch], -12000.0f, 12000.0f, 0.0f)
        : 0.0f;
    float pulse_gain = (active_ch && reset_train == 0)
        ? sanitize_float(d_pulse_gain[ch], 0.1f, 3.0f, 1.0f)
        : 1.0f;
    if (active_ch && reset_train != 0) {
        d_aux_buf[kAuxPulseShift * WI_N_CHANNELS + ch] = 0.0f;
    }

    float s1_z1 = active_ch ? sanitize_float(d_sos_z1[ch], -5000.0f, 5000.0f, 0.0f) : 0.0f;
    float s1_z2 = active_ch ? sanitize_float(d_sos_z2[ch], -5000.0f, 5000.0f, 0.0f) : 0.0f;
    float s2_z1 = active_ch ? sanitize_float(d_sos_z1[WI_N_CHANNELS + ch], -5000.0f, 5000.0f, 0.0f) : 0.0f;
    float s2_z2 = active_ch ? sanitize_float(d_sos_z2[WI_N_CHANNELS + ch], -5000.0f, 5000.0f, 0.0f) : 0.0f;
    float lfp_st = active_ch ? sanitize_float(d_lfp_state[ch], -1500.0f, 1500.0f, 0.0f) : 0.0f;

    // Shift 6-sample rolling history in place BEFORE the sample loop (zero stack spills!)
    if (active_ch) {
        #pragma unroll
        for (int t = 0; t < WI_TEMPLATE_TAPS - WI_SAMPLES_PER_TICK; ++t) {
            d_ring_hist[t * WI_N_CHANNELS + ch] = d_ring_hist[(t + WI_SAMPLES_PER_TICK) * WI_N_CHANNELS + ch];
        }
    }

    float raw_pow_acc = 0.0f;
    float clean_pow_acc = 0.0f;
    const float sp_rail_lsb = has_cmd ? kSpRailPlant : kSpRailReplay;

    for (int s = 0; s < WI_SAMPLES_PER_TICK; ++s) {
        const float raw_lsb = active_ch ? static_cast<float>(d_raw_frame[s * n_channels + ch]) : 0.0f;
        const float abs_lsb = fabsf(raw_lsb);
        const float x_uV = raw_lsb * kLsbToUv;
        if (active_ch) {
            raw_pow_acc += x_uV * x_uV;
        }

        // Strictly causal 0.0 ms sample-level rising-edge snap in replay mode (!has_cmd).
        // Aligns k = 0 to the exact sample where the pulse rising edge arrives (eliminating
        // +-10-sample tick-boundary jumps on macaque trials 12 & 23) with zero future lookahead.
        if (!has_cmd && k_cur >= 47) {
            const float env_sum = block_reduce_sum_1(
                active_ch ? fabsf(x_uV) : 0.0f, lane, warp, n_warps, s_warp_a, s_car_sum
            );
            const float env = env_sum * inv_n_ch;
            int32_t ea = 0;
            if (ch == 0) {
                const float d_env = env - prev_env;
                const float env_thr = (k_cur > kTrainGapResetSamples)
                    ? 1100.0f
                    : fmaxf(1100.0f, 0.70f * prev_peak_env);
                if (k_cur >= 48 && d_env > 900.0f && env > env_thr) {
                    ea = (k_cur > kTrainGapResetSamples) ? 2 : 1;
                    prev_peak_env = (ea == 2 || prev_peak_env < 1.0f)
                        ? env
                        : (0.80f * prev_peak_env + 0.20f * env);
                } else if (k_cur >= 62 && ((k_cur - 62) % 60 == 0)) {
                    // Decay adaptive threshold if a pulse is missed (e.g., amplitude ramp-down)
                    prev_peak_env = fmaxf(1100.0f, prev_peak_env * 0.70f);
                }
                prev_env = env;
                s_edge_action = ea;
            }
            __syncthreads();
            ea = s_edge_action;
            if (ea != 0) {
                if (ea == 2) {
                    prior_pulses = 0.0f;
                    cc_cnt = 0.0f;
                    art_fast = 0.0f;
                    art_slow = 0.0f;
                    pulse_gain = 1.0f;
                    if (active_ch) {
                        for (int j = 0; j < WI_CAUSAL_ERAASR_LEN; ++j) {
                            d_pulse_tpl[j * WI_N_CHANNELS + ch] = 0.0f;
                        }
                        if (need_ccipca) {
                            for (int m = 0; m < kNumSpModes; ++m) {
                                d_aux_buf[(kAuxSpBasis0 + m) * WI_N_CHANNELS + ch] = 0.0f;
                            }
                        }
                        d_aux_buf[kAuxPulseShift * WI_N_CHANNELS + ch] = 0.0f;
                    }
                } else {
                    if (k_cur > 0 && k_cur < WI_CAUSAL_ERAASR_LEN) {
                        prior_pulses = fminf(prior_pulses + 1.0f, 100000.0f);
                    }
                    if (prior_pulses >= 0.5f && prior_pulses < 1.5f) {
                        cc_cnt = 0.0f;
                        if (need_ccipca && active_ch) {
                            for (int m = 0; m < kNumSpModes; ++m) {
                                d_aux_buf[(kAuxSpBasis0 + m) * WI_N_CHANNELS + ch] = 0.0f;
                            }
                        }
                    }
                }
                if (active_ch) {
                    d_aux_buf[kAuxGainNum * WI_N_CHANNELS + ch] = 0.0f;
                    d_aux_buf[kAuxGainDen * WI_N_CHANNELS + ch] = 0.0f;
                    d_aux_buf[kAuxShiftNum * WI_N_CHANNELS + ch] = 0.0f;
                    d_aux_buf[kAuxShiftDen * WI_N_CHANNELS + ch] = 0.0f;
                    d_aux_buf[kAuxGsCross * WI_N_CHANNELS + ch] = 0.0f;
                }
                k_cur = 0;
            }
        }

        const int32_t k = k_cur;
        const bool in_pulse_win = (k >= 0 && k < WI_CAUSAL_ERAASR_LEN);

        const bool is_sat_blank = (!active_ch) || (abs_lsb > kSatHardLsb);
        const bool is_sat_sp = (!active_ch) || (abs_lsb >= sp_rail_lsb);
        const float unsat_sp = is_sat_sp ? 0.0f : 1.0f;

        // --------------------------------------------------------------------
        // Step 1: Strictly Causal Artifact Prediction (0.0 ms future lookahead)
        // --------------------------------------------------------------------
        float tpl_k = 0.0f;
        float dtpl_k = 0.0f;
        float base_pred = 0.0f;
        float tpl_pred = 0.0f;
        float art_pred = 0.0f;

        if (!has_cmd) {
            // Offline / Replay Causal Online ERAASR: prior-pulse template + causal (gain, dtpl/dk shift)
            if (active_ch) {
                if (in_pulse_win) {
                    if (prior_pulses >= 1.0f) {
                        tpl_k = sanitize_float(d_pulse_tpl[k * WI_N_CHANNELS + ch], -10000.0f, 10000.0f, 0.0f);
                        if (k >= 1) {
                            const float tpl_prev = sanitize_float(
                                d_pulse_tpl[(k - 1) * WI_N_CHANNELS + ch], -10000.0f, 10000.0f, 0.0f
                            );
                            dtpl_k = tpl_k - tpl_prev;
                        }
                        const float p_shift = sanitize_float(
                            d_aux_buf[kAuxPulseShift * WI_N_CHANNELS + ch], -2.5f, 2.5f, 0.0f
                        );
                        art_pred = (k < WI_SAMPLES_PER_TICK)
                            ? tpl_k
                            : sanitize_float(pulse_gain * tpl_k + p_shift * dtpl_k, -12000.0f, 12000.0f, 0.0f);
                    }
                    if (k == WI_CAUSAL_ERAASR_LEN - 1) {
                        // Seamless k=59 -> k=60 handoff on Pulse 0 too (eliminates step-ringing FPs at dt=6)
                        art_slow = (prior_pulses >= 1.0f) ? art_pred : x_uV;
                    }
                } else {
                    art_slow *= kAlphaArtSlow;
                    art_pred = art_slow;
                }
            }
        } else {
            // Closed-loop SIL mode: command-conditioned 1/r drive-normalized per-channel template
            // plus continuous adaptive-decay tail observer across k=0..59 (0.0 ms lookahead).
            // Note: closed-loop SIL mode does not apply post-pulse CCIPCA on d_mode_rates;
            // Kernel 2 holds d_mode_rates across the 3.0 ms post-pulse window instead.
            if (active_ch) {
                const float a_tail = sanitize_float(
                    d_aux_buf[kAuxAlphaTail * WI_N_CHANNELS + ch], 0.92f, 0.994f, kAlphaArtSlow
                );
                art_fast *= kAlphaArtFast;
                art_slow *= a_tail;
                if (in_pulse_win) {
                    const float d_lat = sanitize_float(
                        d_aux_buf[kAuxClDrive * WI_N_CHANNELS + ch], -5000.0f, 5000.0f, 0.0f
                    );
                    tpl_k = sanitize_float(d_pulse_tpl[k * WI_N_CHANNELS + ch], -4000.0f, 4000.0f, 0.0f);
                    base_pred = sanitize_float(d_lat * tpl_k, -8000.0f, 8000.0f, 0.0f);
                    const float g_use = (k < WI_SAMPLES_PER_TICK) ? 1.0f : pulse_gain;
                    tpl_pred = sanitize_float(g_use * base_pred, -8000.0f, 8000.0f, 0.0f);
                    art_pred = art_fast + art_slow + tpl_pred;
                } else {
                    art_pred = art_fast + art_slow;
                }
            }
        }

        const float res_pre_car = active_ch ? (x_uV - art_pred) : 0.0f;

        // --------------------------------------------------------------------
        // Step 2: Strictly Causal Leave-One-Channel-Out (LOCO) CAR + Overflow-Safe
        //         LOCO CCIPCA Spatial Residual Projection (0.0 ms lookahead).
        // --------------------------------------------------------------------
        const float w_sum = warp_reduce_sum(unsat_sp * res_pre_car);
        const float w_cnt = warp_reduce_sum(unsat_sp);
        float car_cnt = 0.0f;
        float car_sum = 0.0f;
        if (n_warps == 1) {
            car_cnt = __shfl_sync(0xFFFFFFFFu, w_cnt, 0);
            car_sum = __shfl_sync(0xFFFFFFFFu, w_sum, 0);
        } else {
            if (lane == 0) {
                s_warp_a[warp] = w_sum;
                s_warp_b[warp] = w_cnt;
            }
            __syncthreads();
            if (warp == 0) {
                const float b_sum = warp_reduce_sum((lane < n_warps) ? s_warp_a[lane] : 0.0f);
                const float b_cnt = warp_reduce_sum((lane < n_warps) ? s_warp_b[lane] : 0.0f);
                if (lane == 0) {
                    s_car_cnt = b_cnt;
                    s_car_sum = b_sum;
                }
            }
            __syncthreads();
            car_cnt = s_car_cnt;
            car_sum = s_car_sum;
        }
        // LOCO CAR: subtract the mean of the OTHER (n_unsat - 1) unsaturated channels,
        // never including x_c itself, so isolated single-channel spikes are preserved.
        float car_mean_loco = 0.0f;
        if (active_ch && n_channels >= 8 && car_cnt >= 4.0f) {
            const float sum_other = car_sum - unsat_sp * res_pre_car;
            const float cnt_other = car_cnt - unsat_sp;
            car_mean_loco = (cnt_other >= 3.0f) ? (sum_other / cnt_other) : 0.0f;
        }
        float res_car = active_ch ? (res_pre_car - car_mean_loco) : 0.0f;

        // Strictly causal LOCO CCIPCA spatial projection in replay mode (!has_cmd) on k=0..59.
        // Uses 4 spatial modes on <=32-ch probes (O'Shea & Shenoy K_c = 4) and 6 on >32-ch arrays.
        // Closed-loop SIL mode (has_cmd == true) uses command-conditioned 1/r subtraction +
        // 3.0 ms post-pulse MUA rate hold rather than CCIPCA spatial projection.
        if (need_ccipca && in_pulse_win && car_cnt >= 8.0f) {
            const float res_before_sp = res_car;
            if (cc_cnt >= 1.0f) {
                for (int m = 0; m < n_sp_modes; ++m) {
                    const float bm_val = active_ch
                        ? sanitize_float(d_aux_buf[(kAuxSpBasis0 + m) * WI_N_CHANNELS + ch], -2.0f, 2.0f, 0.0f)
                        : 0.0f;
                    apply_causal_spatial_mode_loco(
                        res_car, bm_val, unsat_sp, active_ch, car_cnt, lane, warp, n_warps,
                        s_warp_a, s_warp_b, s_warp_c, s_warp_d, s_sp_bm, s_sp_norm2, s_sp_dot
                    );
                }
                if (!active_ch) res_car = 0.0f;
            }

            // Strictly causal CCIPCA update AFTER subtracting projections (0.0 ms lookahead).
            // Normalize u_val so ||u|| <= 1.0f always (float32 overflow-safe) while
            // down-weighting low-amplitude quiet/spike ticks (< 120 uV RMS) relative to artifacts.
            const float clip_v = (prior_pulses >= 1.0f) ? 500.0f : 7500.0f;
            float u_val = active_ch ? (fminf(fmaxf(res_before_sp, -clip_v), clip_v) * unsat_sp) : 0.0f;
            const float u_n2 = block_reduce_sum_1(u_val * u_val, lane, warp, n_warps, s_warp_a, s_cc_p0);
            const float norm_floor = 14400.0f * car_cnt; // (120 uV)^2 * car_cnt
            u_val *= rsqrtf(fmaxf(u_n2, norm_floor));

            const float n_eff = fminf(cc_cnt + 1.0f, kCcipcaCapSamples);
            const float w1 = (n_eff - 1.0f) / n_eff;
            const float w2 = 1.0f / n_eff;

            for (int m = 0; m < n_sp_modes; ++m) {
                float vm = active_ch
                    ? sanitize_float(d_aux_buf[(kAuxSpBasis0 + m) * WI_N_CHANNELS + ch], -2.0f, 2.0f, 0.0f)
                    : 0.0f;
                const bool seeded = ccipca_update_mode(
                    vm, u_val, active_ch, w1, w2, lane, warp, n_warps,
                    s_warp_a, s_warp_b, s_warp_c, s_cc_p0, s_cc_p1, s_cc_flag
                );
                if (active_ch) {
                    d_aux_buf[(kAuxSpBasis0 + m) * WI_N_CHANNELS + ch] = vm;
                }
                if (seeded) break;
            }

            // Re-orthogonalize the active spatial modes once per tick (s == 9) to keep basis bounded
            if (s == WI_SAMPLES_PER_TICK - 1) {
                for (int m = 0; m < n_sp_modes; ++m) {
                    float vm = active_ch
                        ? sanitize_float(d_aux_buf[(kAuxSpBasis0 + m) * WI_N_CHANNELS + ch], -2.0f, 2.0f, 0.0f)
                        : 0.0f;
                    for (int p = 0; p < m; ++p) {
                        const float vp = active_ch
                            ? sanitize_float(d_aux_buf[(kAuxSpBasis0 + p) * WI_N_CHANNELS + ch], -2.0f, 2.0f, 0.0f)
                            : 0.0f;
                        ortho_against(vm, vp, active_ch, lane, warp, n_warps, s_warp_a, s_warp_b, s_cc_p0);
                    }
                    center_and_cap_mode(vm, active_ch, inv_n_ch, lane, warp, n_warps, s_warp_a, s_cc_p0);
                    if (active_ch) {
                        d_aux_buf[(kAuxSpBasis0 + m) * WI_N_CHANNELS + ch] = vm;
                    }
                }
            }
            cc_cnt += 1.0f;
        }

        // --------------------------------------------------------------------
        // Step 3: Explicit Blanking Toggle (enable_blanking == 0 => ZERO blanking!)
        // --------------------------------------------------------------------
        float blank_w = 1.0f;
        bool damp_iir = false;
        if (enable_blanking != 0) {
            if (is_sat_blank) {
                blank_w = 0.0f;
                damp_iir = true;
            } else if (abs_lsb > kSatKneeLsb) {
                blank_w = (kSatHardLsb - abs_lsb) / (kSatHardLsb - kSatKneeLsb);
            }
            if (has_cmd) {
                if (actual_zap) {
                    if (s < 4) {
                        blank_w = 0.0f;
                        damp_iir = true;
                    } else if (s < 7) {
                        blank_w *= static_cast<float>(s - 3) * 0.25f;
                    }
                }
            } else if (k >= 0 && k < 7) {
                if (k < 4) {
                    blank_w = 0.0f;
                    damp_iir = true;
                } else {
                    blank_w *= static_cast<float>(k - 3) * 0.25f;
                }
            }
        }

        const float x_clean_in = blank_w * res_car;

        // --------------------------------------------------------------------
        // Step 4: Strictly Causal State / Template Update AFTER Subtraction
        // --------------------------------------------------------------------
        if (!has_cmd) {
            if (active_ch && in_pulse_win) {
                if (prior_pulses < 0.5f) {
                    d_pulse_tpl[k * WI_N_CHANNELS + ch] = sanitize_float(x_uV, -10000.0f, 10000.0f, 0.0f);
                } else {
                    // Saturation-gated (< 7500 uV) early-pulse k=0..15 joint regularized 2x2 LS fit
                    // for (pulse_gain in [0.1, 3.0], pulse_shift in [-2.5, 2.5]).
                    if (k <= 15 && abs_lsb < kSpRailReplay && fabsf(x_uV) < 7500.0f && fabsf(tpl_k) > 40.0f) {
                        d_aux_buf[kAuxGainNum * WI_N_CHANNELS + ch] += x_uV * tpl_k;
                        d_aux_buf[kAuxGainDen * WI_N_CHANNELS + ch] += tpl_k * tpl_k;
                        if (k >= 1) {
                            d_aux_buf[kAuxShiftNum * WI_N_CHANNELS + ch] += x_uV * dtpl_k;
                            d_aux_buf[kAuxShiftDen * WI_N_CHANNELS + ch] += dtpl_k * dtpl_k;
                            d_aux_buf[kAuxGsCross * WI_N_CHANNELS + ch] += tpl_k * dtpl_k;
                        }
                    }
                    if (k == 9 || k == 11 || k == 15) {
                        const float reg_g = 2.0e5f;
                        const float reg_s = 2.0e5f;
                        const float gn = sanitize_float(d_aux_buf[kAuxGainNum * WI_N_CHANNELS + ch], -1e15f, 1e15f, 0.0f);
                        const float gd = sanitize_float(d_aux_buf[kAuxGainDen * WI_N_CHANNELS + ch], 0.0f, 1e15f, 0.0f);
                        const float sn = sanitize_float(d_aux_buf[kAuxShiftNum * WI_N_CHANNELS + ch], -1e15f, 1e15f, 0.0f);
                        const float sd = sanitize_float(d_aux_buf[kAuxShiftDen * WI_N_CHANNELS + ch], 0.0f, 1e15f, 0.0f);
                        const float gc = sanitize_float(d_aux_buf[kAuxGsCross * WI_N_CHANNELS + ch], -1e15f, 1e15f, 0.0f);
                        const float a11 = gd + reg_g;
                        const float a22 = sd + reg_s;
                        const float rhs1 = gn + reg_g;
                        const float det = fmaxf(a11 * a22 - gc * gc, 1.0f);
                        const float g_sol = (a22 * rhs1 - gc * sn) / det;
                        const float s_sol = (a11 * sn - gc * rhs1) / det;
                        pulse_gain = sanitize_float(g_sol, 0.1f, 3.0f, 1.0f);
                        d_aux_buf[kAuxPulseShift * WI_N_CHANNELS + ch] = sanitize_float(s_sol, -2.5f, 2.5f, 0.0f);
                    }
                    // Normalize template update by causal pulse_gain & de-shift with calm alpha=0.12
                    // so a single 2x amplitude or +-2-sample jitter outlier never poisons subsequent pulses!
                    const float p_shift = sanitize_float(
                        d_aux_buf[kAuxPulseShift * WI_N_CHANNELS + ch], -2.5f, 2.5f, 0.0f
                    );
                    const float g_div = (k < WI_SAMPLES_PER_TICK) ? 1.0f : fminf(fmaxf(pulse_gain, 0.25f), 3.0f);
                    const float shift_term = (k < WI_SAMPLES_PER_TICK) ? 0.0f : (p_shift * dtpl_k);
                    const float x_aligned = (x_uV - shift_term) / g_div;
                    float diff = x_aligned - tpl_k;
                    if (prior_pulses >= 2.0f) {
                        const float lim = 0.25f * fabsf(tpl_k) + 100.0f;
                        diff = fminf(fmaxf(diff, -lim), lim);
                    }
                    const float alpha = (prior_pulses <= 2.0f) ? (1.0f / (prior_pulses + 1.0f)) : 0.12f;
                    d_pulse_tpl[k * WI_N_CHANNELS + ch] = sanitize_float(
                        tpl_k + alpha * diff, -10000.0f, 10000.0f, 0.0f
                    );
                }
            }
        } else if (active_ch) {
            // Closed-loop strictly causal NLMS update of drive-normalized residual template
            // with continuous k=59 handoff into per-channel adaptive-decay slow tail.
            if (in_pulse_win) {
                if (k >= 4 && k <= 15 && prior_pulses >= 1.0f) {
                    const float x_rem = x_uV - art_slow - art_fast;
                    if (fabsf(x_uV) < 4800.0f && fabsf(base_pred) > 60.0f) {
                        d_aux_buf[kAuxGainNum * WI_N_CHANNELS + ch] += x_rem * base_pred;
                        d_aux_buf[kAuxGainDen * WI_N_CHANNELS + ch] += base_pred * base_pred;
                    }
                }
                if (k == 9 || k == 11 || k == 15) {
                    if (prior_pulses >= 1.0f) {
                        const float gn = sanitize_float(d_aux_buf[kAuxGainNum * WI_N_CHANNELS + ch], -1e15f, 1e15f, 0.0f);
                        const float gd = sanitize_float(d_aux_buf[kAuxGainDen * WI_N_CHANNELS + ch], 0.0f, 1e15f, 0.0f);
                        pulse_gain = sanitize_float((gn + 2.0e5f) / (gd + 2.0e5f), 0.35f, 2.2f, 1.0f);
                    } else {
                        pulse_gain = 1.0f;
                    }
                }
                const float d_lat = sanitize_float(
                    d_aux_buf[kAuxClDrive * WI_N_CHANNELS + ch], -5000.0f, 5000.0f, 0.0f
                );
                const float d2 = d_lat * d_lat;
                float new_tpl_k = tpl_k;
                if (d2 > 1e-4f) {
                    const float err = (x_uV - art_slow - art_fast) - tpl_pred;
                    const float lim = (prior_pulses >= 2.0f) ? (0.25f * fabsf(tpl_pred) + 120.0f) : 6000.0f;
                    const float err_cl = fminf(fmaxf(err, -lim), lim);
                    const float alpha_nlms = (prior_pulses < 3.0f) ? 0.65f : 0.22f;
                    const float g_div = (k < WI_SAMPLES_PER_TICK) ? 1.0f : fminf(fmaxf(pulse_gain, 0.35f), 2.2f);
                    const float upd = alpha_nlms * ((err_cl / g_div) * d_lat) / (d2 + 0.5f);
                    new_tpl_k = sanitize_float(tpl_k + upd, -4000.0f, 4000.0f, 0.0f);
                    d_pulse_tpl[k * WI_N_CHANNELS + ch] = new_tpl_k;
                }
                if (k == WI_CAUSAL_ERAASR_LEN - 1) {
                    // Seamless handoff AFTER updating d_pulse_tpl[59] (zero step cliff at k=60, even on pulse 0!)
                    const float handoff_pred = (prior_pulses < 0.5f)
                        ? sanitize_float(d_lat * new_tpl_k, -8000.0f, 8000.0f, 0.0f)
                        : tpl_pred;
                    art_slow = sanitize_float(art_slow + handoff_pred, -12000.0f, 12000.0f, 0.0f);
                    const float t45 = d_pulse_tpl[45 * WI_N_CHANNELS + ch];
                    const float t59 = new_tpl_k;
                    if (fabsf(t45) > 1.0f && (t45 * t59) > 0.0f) {
                        const float ratio = fminf(fmaxf(t59 / t45, 0.20f), 0.96f);
                        const float est_a = fminf(fmaxf(powf(ratio, 1.0f / 14.0f), 0.93f), 0.994f);
                        const float prev_a = sanitize_float(
                            d_aux_buf[kAuxAlphaTail * WI_N_CHANNELS + ch], 0.92f, 0.994f, kAlphaArtSlow
                        );
                        d_aux_buf[kAuxAlphaTail * WI_N_CHANNELS + ch] = sanitize_float(
                            0.80f * prev_a + 0.20f * est_a, 0.93f, 0.994f, kAlphaArtSlow
                        );
                    }
                }
            } else if (k < 160) {
                // Ultra-gentle slow residual DC tracker (tau = 2.0 ms, clipped +-60 uV -> zero spike loss!)
                const float innov = fminf(fmaxf(res_car, -60.0f), 60.0f);
                art_slow = sanitize_float(art_slow + 0.025f * innov, -10000.0f, 10000.0f, 0.0f);
            }
        }

        // --------------------------------------------------------------------
        // Step 5: Causal 2-Section SOS Butterworth Bandpass (300 - 6,000 Hz)
        // --------------------------------------------------------------------
        if (active_ch) {
            if (damp_iir) {
                // Only executes when enable_blanking == 1 on saturated/active zap samples
                s1_z1 *= 0.65f;
                s1_z2 *= 0.65f;
                s2_z1 *= 0.65f;
                s2_z2 *= 0.65f;
            }
            const float y1 = kSos1B0 * x_clean_in + s1_z1;
            s1_z1 = kSos1B1 * x_clean_in - kSos1A1 * y1 + s1_z2;
            s1_z2 = kSos1B2 * x_clean_in - kSos1A2 * y1;

            const float y2 = kSos2B0 * y1 + s2_z1;
            s2_z1 = kSos2B1 * y1 - kSos2A1 * y2 + s2_z2;
            s2_z2 = kSos2B2 * y1 - kSos2A2 * y2;

            const float clean_uV = sanitize_float(y2, -2500.0f, 2500.0f, 0.0f);
            d_clean_frame[s * n_channels + ch] = clean_uV;
            d_ring_hist[(WI_TEMPLATE_TAPS - WI_SAMPLES_PER_TICK + s) * WI_N_CHANNELS + ch] = clean_uV;
            clean_pow_acc += clean_uV * clean_uV;

            // Parallel 1-pole causal LFP branch (1 - 300 Hz, zero oracle beacon reliance!)
            if (!damp_iir) {
                const float lfp_in = in_pulse_win
                    ? fminf(fmaxf(blank_w * res_car, -600.0f), 600.0f)
                    : fminf(fmaxf(res_pre_car, -600.0f), 600.0f);
                lfp_st = sanitize_float(lfp_st + kAlphaLfp * (lfp_in - lfp_st), -1000.0f, 1000.0f, 0.0f);
            } else {
                lfp_st *= 0.92f;
            }
        }

        if (k_cur == WI_CAUSAL_ERAASR_LEN - 1) {
            prior_pulses = fminf(prior_pulses + 1.0f, 100000.0f);
        }
        if (k_cur < kNoRecentPulseSamples) {
            k_cur += 1;
        }
    }

    // Causal end-of-tick state writeback
    if (active_ch) {
        d_pulse_gain[ch] = pulse_gain;
        d_art_est_fast[ch] = sanitize_float(art_fast, -12000.0f, 12000.0f, 0.0f);
        d_art_est_slow[ch] = sanitize_float(art_slow, -12000.0f, 12000.0f, 0.0f);

        d_sos_z1[ch] = s1_z1;
        d_sos_z2[ch] = s1_z2;
        d_sos_z1[WI_N_CHANNELS + ch] = s2_z1;
        d_sos_z2[WI_N_CHANNELS + ch] = s2_z2;
        d_lfp_state[ch] = lfp_st;
        d_lfp_frame[ch] = lfp_st;
    }

    // Honest non-zap post-pulse power metering -> d_global_stats[2..3]
    // Populated ONLY when is_zap_slot == 0 AND k0 < WI_CAUSAL_ERAASR_LEN (strictly non-zap ticks [+1..+5]!)
    const float w_raw = warp_reduce_sum(raw_pow_acc);
    const float w_cln = warp_reduce_sum(clean_pow_acc);
    if (lane == 0) {
        s_warp_a[warp] = w_raw;
        s_warp_b[warp] = w_cln;
    }
    __syncthreads();

    if (warp == 0) {
        const float tot_raw = warp_reduce_sum((lane < n_warps) ? s_warp_a[lane] : 0.0f);
        const float tot_cln = warp_reduce_sum((lane < n_warps) ? s_warp_b[lane] : 0.0f);
        if (lane == 0) {
            if (is_zap_slot == 0 && k0 >= 0 && k0 < WI_CAUSAL_ERAASR_LEN) {
                const float inv_n = 1.0f / static_cast<float>(WI_SAMPLES_PER_TICK * n_channels);
                d_global_stats[2] = sanitize_float(tot_raw * inv_n, 0.0f, 1e12f, 0.0f);
                d_global_stats[3] = sanitize_float(tot_cln * inv_n, 0.0f, 1e12f, 0.0f);
            } else {
                d_global_stats[2] = 0.0f;
                d_global_stats[3] = 0.0f;
            }

            if (need_ccipca) {
                d_aux_buf[kAuxScalars * WI_N_CHANNELS + 0] = cc_cnt;
            }
            if (!has_cmd) {
                const int sc_base = kAuxScalars * WI_N_CHANNELS;
                d_aux_buf[sc_base + 10] = sanitize_float(prev_env, 0.0f, 20000.0f, 0.0f);
                d_aux_buf[sc_base + 11] = sanitize_float(prev_peak_env, 0.0f, 20000.0f, 0.0f);
            }

            d_pulse_count[0] = fminf(prior_pulses, 100000.0f);
            d_samples_since_pulse[0] = (k_cur < kNoRecentPulseSamples) ? k_cur : kNoRecentPulseSamples;
        }
    }
}

// ============================================================================
// Kernel 2: Spatially Tiled 2-Pass Asymmetric 16-Tap Parallel OMP Spike Demixer
//           + Full 3.0 ms Post-Pulse MUA Freeze (k < 60, slots 1..6)
//           + Quiet-Gated Per-Tile Adaptive Noise Floor & Drift-Compensated
//             Uncompressed Linear 1:1 Mode Rate Aggregation (d_mode_rates[64]).
//
// Supports BOTH full 1,024-ch 2D (8x8 modes x 4x4 channels) AND native N-ch
// sub-arrays (e.g., 24-ch linear macaque probe) with zero out-of-bounds reads!
// ============================================================================
__global__ void stage1_tiled_omp_demix_kernel(
    const float* __restrict__ d_ring_hist,
    const float* __restrict__ d_templates,
    const int32_t* __restrict__ d_samples_since_pulse,
    float* __restrict__ d_aux_buf,
    int32_t n_channels,
    int32_t is_zap_slot,
    float* __restrict__ d_spike_counts,
    float* __restrict__ d_mode_rates
) {
    const int tile_x = blockIdx.x; // 0..7
    const int tile_y = blockIdx.y; // 0..7
    const int mode_id = tile_y * WI_MODE_W + tile_x;
    const int tid = threadIdx.x;   // 0..31 (single warp)
    const int c = tid & 15;        // local channel 0..15 inside tile
    const int half = tid >> 4;     // 0: shifts p=3..7, 1: shifts p=8..12
    const int lx = c & 3;
    const int ly = c >> 2;

    const bool full_grid = (n_channels == WI_N_CHANNELS);
    int gch;
    int active_ch_in_tile;
    if (full_grid) {
        const int gx = tile_x * 4 + lx;
        const int gy = tile_y * 4 + ly;
        gch = gy * WI_GRID_W + gx;
        active_ch_in_tile = 16;
    } else {
        const int base_ch = mode_id * 16;
        if (base_ch >= n_channels) {
            if (tid == 0) {
                d_mode_rates[mode_id] = 0.0f;
            }
            return;
        }
        gch = base_ch + c;
        const int rem = n_channels - base_ch;
        active_ch_in_tile = (rem < 16) ? rem : 16;
    }
    const bool ch_valid = (gch < n_channels);

    // Read exact post-pulse sample age written by Kernel 1 (100% CUDA Graph capturable!)
    // ssp_after == 10 on actual zap tick (k=0..9), 20..60 on post-pulse ticks [+1..+5] (k=10..59),
    // and >= 70 on clean listen ticks (k >= 60) or unstimulated ticks (u == 0).
    const int32_t ssp_after = (d_samples_since_pulse != nullptr)
        ? d_samples_since_pulse[0]
        : kNoRecentPulseSamples;
    const bool is_real_zap = (ssp_after <= WI_SAMPLES_PER_TICK);
    const bool in_artifact_tail = (ssp_after <= WI_CAUSAL_ERAASR_LEN);
    (void)is_zap_slot;

    // Static shared memory: ~2.7 KB
    __shared__ float s_sig[16][WI_TEMPLATE_TAPS + 1];
    __shared__ float s_tpl[16][WI_TEMPLATE_TAPS];
    __shared__ float s_best_score[32];
    __shared__ float s_best_amp[32];
    __shared__ int32_t s_best_p[32];
    __shared__ float s_spk_cnt[16];
    __shared__ float s_ch_pow[16];
    __shared__ int32_t s_win_c[4];
    __shared__ float s_win_amp[4];
    __shared__ int32_t s_win_p[4];
    __shared__ float s_thresh;

    // 1. Load up to 16 channels x 16 taps into shared memory
    const int t_start = half * 8;
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        const int tap = t_start + t;
        s_sig[c][tap] = ch_valid ? d_ring_hist[tap * WI_N_CHANNELS + gch] : 0.0f;
        s_tpl[c][tap] = ch_valid ? d_templates[gch * WI_TEMPLATE_TAPS + tap] : 0.0f;
    }
    if (tid < 16) {
        s_spk_cnt[tid] = 0.0f;
    }
    __syncwarp();

    // 2. Robust tile matched-filter noise-floor estimation (sigma_MF via clipped lag-1..3 autocovariance)
    //    + per-channel 10-sample MUA power. Avoids 22 uV clipping bias and handles double-bandpassed noise.
    float abs_sum = 0.0f;
    float r0_sum = 0.0f;
    float r1_sum = 0.0f;
    float r2_sum = 0.0f;
    float r3_sum = 0.0f;
    float mua_pow_part = 0.0f;
    const float noise_clip = is_real_zap ? 60.0f : 45.0f;
    if (ch_valid) {
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            const int tap = t_start + t;
            const float sv = s_sig[c][tap];
            const float av = fabsf(sv);
            const float sc = fminf(fmaxf(sv, -noise_clip), noise_clip);
            abs_sum += fabsf(sc);
            r0_sum += sc * sc;
            if (tap + 3 < WI_TEMPLATE_TAPS) {
                const float sc1 = fminf(fmaxf(s_sig[c][tap + 1], -noise_clip), noise_clip);
                const float sc2 = fminf(fmaxf(s_sig[c][tap + 2], -noise_clip), noise_clip);
                const float sc3 = fminf(fmaxf(s_sig[c][tap + 3], -noise_clip), noise_clip);
                r1_sum += sc * sc1;
                r2_sum += sc * sc2;
                r3_sum += sc * sc3;
            }
            // Uncapped spike-band MUA envelope over the newest 10 samples (taps 6..15)
            if (tap >= 6) {
                const float cs = fminf(av, 450.0f);
                mua_pow_part += cs * cs;
            }
        }
    }
    // Combine per-channel 10-sample power across half=0 (taps 6..7) and half=1 (taps 8..15)
    const float my_ch_pow = (mua_pow_part + __shfl_xor_sync(0xFFFFFFFFu, mua_pow_part, 16))
                            * (1.0f / static_cast<float>(WI_SAMPLES_PER_TICK));
    if (tid < 16) {
        s_ch_pow[tid] = ch_valid ? my_ch_pow : 0.0f;
    }
    const float tile_abs_sum = warp_reduce_sum(abs_sum);
    const float tile_r0_sum = warp_reduce_sum(r0_sum);
    const float tile_r1_sum = warp_reduce_sum(r1_sum);
    const float tile_r2_sum = warp_reduce_sum(r2_sum);
    const float tile_r3_sum = warp_reduce_sum(r3_sum);
    const float tile_mua_pow = warp_reduce_sum(mua_pow_part);
    if (tid == 0) {
        const float denom = static_cast<float>(active_ch_in_tile * WI_TEMPLATE_TAPS);
        const float denom_pairs = static_cast<float>(active_ch_in_tile * (WI_TEMPLATE_TAPS - 3));
        const float mean_abs = tile_abs_sum / fmaxf(denom, 1.0f);
        const float r0 = tile_r0_sum / fmaxf(denom, 1.0f);
        const float r1 = tile_r1_sum / fmaxf(denom_pairs, 1.0f);
        const float r2 = tile_r2_sum / fmaxf(denom_pairs, 1.0f);
        const float r3 = tile_r3_sum / fmaxf(denom_pairs, 1.0f);
        const float corr_sq = fmaxf(
            1.0f + 2.0f * (kTplAc1 * r1 + kTplAc2 * r2 + kTplAc3 * r3) / fmaxf(r0, 1e-4f),
            0.5f
        );
        const float max_sig = is_real_zap ? 65.0f : 32.0f;
        const float sigma_mf = fminf(fmaxf(mean_abs * 1.25331414f * sqrtf(corr_sq), 6.5f), max_sig);
        s_thresh = (is_real_zap ? 6.5f : 5.2f) * sigma_mf;
    }
    __syncwarp();
    const float thresh = s_thresh;

    // Exact order-statistic quiet-channel noise floor estimator (ranks 1..4 of 16 channels!)
    // Immune to spikes (up to 30+ Hz) AND dead zero channels (rank 0 skipped) AND adapts to noise_scale!
    float q_pow_contrib = 0.0f;
    float q_cnt_contrib = 0.0f;
    if (tid < active_ch_in_tile) {
        const float mp = s_ch_pow[tid];
        int rank = 0;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (j < active_ch_in_tile) {
                const float op = s_ch_pow[j];
                if (op < mp || (op == mp && j < tid)) {
                    ++rank;
                }
            }
        }
        const int r_lo = (active_ch_in_tile >= 8) ? 1 : 0;
        const int r_hi = (active_ch_in_tile >= 16) ? 4 : ((active_ch_in_tile >= 8) ? 2 : 0);
        if (rank >= r_lo && rank <= r_hi) {
            q_pow_contrib = mp;
            q_cnt_contrib = 1.0f;
        }
    }
    const float q_pow_sum = warp_reduce_sum(q_pow_contrib);
    const float q_cnt_sum = warp_reduce_sum(q_cnt_contrib);

    // 3. Fixed 2-Pass Parallel OMP over 4 disjoint 4-channel sub-groups (Guaranteed O(2) WCET!)
    //    Runs on ALL non-zap ticks (including slots 2..6) so single-unit spike detection stays active!
    float pass0_amp_sum = 0.0f;
    float pass0_amp_cnt = 0.0f;
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int p_lo = 3 + half * 5;
        float best_sc = 0.0f;
        float best_am = 0.0f;
        int32_t best_pos = p_lo;

        if (ch_valid) {
            #pragma unroll
            for (int dp = 0; dp < 5; ++dp) {
                const int p = p_lo + dp;
                const int k_start = (12 > p) ? (12 - p) : 0;
                float dot = 0.0f;
                float e_tpl = 0.0f;
                for (int k = k_start; k < WI_TEMPLATE_TAPS; ++k) {
                    const float tv = s_tpl[c][k];
                    dot += s_sig[c][p - 12 + k] * tv;
                    e_tpl += tv * tv;
                }
                if (e_tpl > 0.25f) {
                    const float inv_e = 1.0f / e_tpl;
                    const float sc = dot * sqrtf(inv_e);
                    if (sc > best_sc) {
                        best_sc = sc;
                        best_am = dot * inv_e;
                        best_pos = p;
                    }
                }
            }
        }

        s_best_score[tid] = best_sc;
        s_best_amp[tid] = best_am;
        s_best_p[tid] = best_pos;
        __syncwarp();

        if (tid < 16) {
            if (s_best_score[tid + 16] > s_best_score[tid]) {
                s_best_score[tid] = s_best_score[tid + 16];
                s_best_amp[tid] = s_best_amp[tid + 16];
                s_best_p[tid] = s_best_p[tid + 16];
            }
        }
        __syncwarp();

        // Threads 0..3 pick strongest supra-threshold spike in each of the 4 disjoint sub-groups
        if (tid < 4) {
            const int qx = tid & 1;
            const int qy = tid >> 1;
            int32_t wc = -1;
            float wsc = thresh;
            float wam = 0.0f;
            int32_t wp = 12;

            if (full_grid) {
                #pragma unroll
                for (int dy = 0; dy < 2; ++dy) {
                    #pragma unroll
                    for (int dx = 0; dx < 2; ++dx) {
                        const int lc = (qy * 2 + dy) * 4 + (qx * 2 + dx);
                        const float sc = s_best_score[lc];
                        if (sc > wsc) {
                            wsc = sc;
                            wc = lc;
                            wam = s_best_amp[lc];
                            wp = s_best_p[lc];
                        }
                    }
                }
            } else {
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    const int lc = tid * 4 + m;
                    if (lc < active_ch_in_tile) {
                        const float sc = s_best_score[lc];
                        if (sc > wsc) {
                            wsc = sc;
                            wc = lc;
                            wam = s_best_amp[lc];
                            wp = s_best_p[lc];
                        }
                    }
                }
            }
            s_win_c[tid] = wc;
            s_win_amp[tid] = wam;
            s_win_p[tid] = wp;
            if (wc >= 0) {
                s_spk_cnt[wc] += 1.0f;
            }
        }
        __syncwarp();

        if (pass == 0) {
            if (tid == 0) {
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    if (s_win_c[q] >= 0) {
                        pass0_amp_sum += s_win_amp[q];
                        pass0_amp_cnt += 1.0f;
                    }
                }
            }
            // Subtract winning templates + bounded neighbor footprint from shared-memory residual
            if (tid < 16 && ch_valid) {
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int wc = s_win_c[q];
                    if (wc < 0) continue;
                    const float wam = s_win_amp[q];
                    const int wp = s_win_p[q];

                    int d2;
                    if (full_grid) {
                        const int wx = wc & 3;
                        const int wy = wc >> 2;
                        const int dx = lx - wx;
                        const int dy = ly - wy;
                        d2 = dx * dx + dy * dy;
                        if (d2 > 6) continue;
                    } else {
                        const int dc = c - wc;
                        d2 = dc * dc;
                        if (d2 > 1) continue; // 1D linear probe adjacency
                    }

                    const int k_start = (12 > wp) ? (12 - wp) : 0;
                    float sub_amp = wam;
                    if (d2 > 0) {
                        float ndot = 0.0f;
                        float ne = 0.0f;
                        for (int k = k_start; k < WI_TEMPLATE_TAPS; ++k) {
                            const float tv = s_tpl[wc][k];
                            ndot += s_sig[c][wp - 12 + k] * tv;
                            ne += tv * tv;
                        }
                        const float max_bleed = wam * ((full_grid ? 0.35f : 0.25f) * rsqrtf(static_cast<float>(d2)));
                        sub_amp = fminf(fmaxf(ndot / fmaxf(ne, 0.25f), 0.0f), max_bleed);
                    }

                    if (sub_amp > 0.0f) {
                        for (int k = k_start; k < WI_TEMPLATE_TAPS; ++k) {
                            s_sig[c][wp - 12 + k] -= sub_amp * s_tpl[wc][k];
                        }
                    }
                }
            }
            __syncwarp();
        }
    }

    // 4. Write demixed spike counts & update unsupervised baseline-calibrated mode rate (0..260 Hz).
    //    - Full 3.0 ms post-pulse window (ssp_after <= 60, slots 1..6): hold d_mode_rates to avoid
    //      converting residual slow RC tails into spurious MUA power while OMP stays active.
    //    - Unsupervised online calibration: normalizes excess MUA power against observed pre-stim
    //      resting excess power (referenced to 8.5 Hz) with ZERO compile-time WI_N_NEURONS knowledge.
    float my_cnt = 0.0f;
    if (tid < 16 && ch_valid) {
        my_cnt = s_spk_cnt[tid];
        d_spike_counts[gch] = my_cnt;
    }
    const float tile_spk_sum = warp_reduce_sum(my_cnt);
    if (tid == 0) {
        const float prev_rate = sanitize_float(d_mode_rates[mode_id], 0.0f, 300.0f, 0.0f);
        const int ex_slot = kAuxTileNoiseFloor * WI_N_CHANNELS + WI_N_MODES + mode_id;

        if (in_artifact_tail) {
            // Full 3.0 ms post-pulse window (k < 60): hold mode rate while OMP still detects spikes.
            d_aux_buf[ex_slot] = -1.0f;
            d_mode_rates[mode_id] = prev_rate;
        } else {
            const float mua_denom = static_cast<float>(active_ch_in_tile * WI_SAMPLES_PER_TICK);
            const float mean_mua_pow = tile_mua_pow / fmaxf(mua_denom, 1.0f);

            if (mean_mua_pow < 1.0f) {
                // Silent or uninitialized zero frame (e.g., tick 0 before plant step):
                // never drag tile_nf down or pollute online calibration.
                d_aux_buf[ex_slot] = -1.0f;
                const float decayed = prev_rate * 0.925f;
                d_mode_rates[mode_id] = sanitize_float(decayed, 0.0f, 300.0f, 0.0f);
            } else {
                const int sc_base = kAuxScalars * WI_N_CHANNELS;
                const float cal_warm = sanitize_float(d_aux_buf[sc_base + 1], 0.0f, 1000.0f, 0.0f);
                const float cal_cnt  = sanitize_float(d_aux_buf[sc_base + 2], 0.0f, 1000.0f, 0.0f);
                const float base_ex_pow = sanitize_float(
                    d_aux_buf[sc_base + 4], kMinBaseExcessPow, kMaxBaseExcessPow, kInitBaseExcessPow
                );

                // Adaptive per-tile quiet noise floor (rapid initial convergence, calm rate-gated up).
                float tile_nf = sanitize_float(
                    d_aux_buf[kAuxTileNoiseFloor * WI_N_CHANNELS + mode_id], 5.0f, 600.0f, kInitTileNoisePow
                );
                const float q_scale = (active_ch_in_tile >= 16) ? 1.65f : 1.35f;
                const float q_est = (q_cnt_sum > 0.5f) ? ((q_pow_sum / q_cnt_sum) * q_scale) : tile_nf;
                if (cal_warm < 2.0f && q_est > 1.0f && q_est < 500.0f) {
                    const float a_init = (cal_warm < 0.5f) ? 0.65f : 0.45f;
                    tile_nf = (1.0f - a_init) * tile_nf + a_init * fminf(fmaxf(q_est, 8.0f), 450.0f);
                } else if (cal_cnt < 6.0f && q_est > 1.0f && q_est < 500.0f && prev_rate < 28.0f) {
                    tile_nf = 0.75f * tile_nf + 0.25f * fminf(fmaxf(q_est, 8.0f), 450.0f);
                } else if (q_est < tile_nf) {
                    tile_nf = 0.85f * tile_nf + 0.15f * fmaxf(q_est, 8.0f);
                } else if (q_est < 450.0f && prev_rate < 24.0f) {
                    tile_nf = 0.97f * tile_nf + 0.03f * fminf(q_est, 350.0f);
                }
                tile_nf = sanitize_float(tile_nf, 5.0f, 500.0f, kInitTileNoisePow);
                d_aux_buf[kAuxTileNoiseFloor * WI_N_CHANNELS + mode_id] = tile_nf;

                // Slow recording-gain drift tracker from isolated calm single-unit OMP amplitudes.
                float tile_spk_amp = sanitize_float(
                    d_aux_buf[kAuxTileSpkAmp * WI_N_CHANNELS + mode_id], 55.0f, 195.0f, kRefOmpSpkAmpUv
                );
                if (prev_rate < 24.0f && thresh <= 115.0f && tile_spk_sum >= 0.5f && tile_spk_sum <= 4.5f
                    && pass0_amp_cnt > 0.5f) {
                    const float mean_wam = pass0_amp_sum / pass0_amp_cnt;
                    // Subtract threshold-censoring shift when noise_scale rises above nominal (thresh_nom ~ 42 uV)
                    const float amp_adj = fminf(
                        fmaxf(mean_wam - 0.35f * fmaxf(thresh - 42.0f, 0.0f), 45.0f), 220.0f
                    );
                    tile_spk_amp = sanitize_float(
                        0.992f * tile_spk_amp + 0.008f * amp_adj, 55.0f, 195.0f, kRefOmpSpkAmpUv
                    );
                    d_aux_buf[kAuxTileSpkAmp * WI_N_CHANNELS + mode_id] = tile_spk_amp;
                }

                // Linear density-calibrated MUA firing rate (0..260 Hz):
                // Store raw excess_pow in ex_slot so base_ex_pow and base_spk_amp share identical
                // calibration-time units; normalize runtime excess_pow by rel_gain_sq referenced
                // to calibration-time base_spk_amp (sc_base + 9) to eliminate early-vs-late drift.
                const float base_spk_amp = sanitize_float(
                    d_aux_buf[sc_base + 9], 55.0f, 195.0f, kRefOmpSpkAmpUv
                );
                const float amp_ratio = tile_spk_amp / base_spk_amp;
                const float rel_gain_sq = fminf(fmaxf(amp_ratio * amp_ratio, 0.25f), 2.25f);
                const float excess_pow = fmaxf(mean_mua_pow - tile_nf, 0.0f);
                d_aux_buf[ex_slot] = sanitize_float(excess_pow, 0.0f, 1e6f, 0.0f);
                const float ex_norm = excess_pow / rel_gain_sq;

                const float cal_hz_per_uv2 = kNominalRestRateHz / base_ex_pow;
                const float inst_rate = fminf(fmaxf(ex_norm * cal_hz_per_uv2, 0.0f), 260.0f);

                const float smooth_rate = prev_rate + 0.075f * (inst_rate - prev_rate);
                d_mode_rates[mode_id] = sanitize_float(smooth_rate, 0.0f, 300.0f, 0.0f);
            }
        }
    }
}

// ============================================================================
// Kernel 3: Regional 4x4 LFP/MUA Synchrony (d_mode_sync[16]), Global Stats
//           (d_global_stats[0] = pop_rate_Hz, d_global_stats[1] = global_sync),
//           and Unsupervised Online Quiet-Baseline MUA Calibration.
//
// Safely guards ch < n_channels for native sub-array support (e.g. 24 ch).
// ============================================================================
__global__ void stage1_sync_and_stats_kernel(
    const float* __restrict__ d_lfp_frame,
    const float* __restrict__ d_spike_counts,
    const float* __restrict__ d_mode_rates,
    const int32_t* __restrict__ d_samples_since_pulse,
    const float* __restrict__ d_pulse_count,
    float* __restrict__ d_aux_buf,
    int32_t n_channels,
    int32_t is_zap_slot,
    int32_t abl_no_cal_guard,
    float* __restrict__ d_mode_sync,
    float* __restrict__ d_global_stats
) {
    (void)is_zap_slot;
    const int tid = threadIdx.x;    // 0..255
    const int zone = tid >> 4;      // 0..15 (16 zones)
    const int local_t = tid & 15;   // 0..15 within zone (4 channels per thread -> 64 ch/zone)
    const int zx = zone & 3;
    const int zy = zone >> 2;
    const bool full_grid = (n_channels == WI_N_CHANNELS);

    const int32_t ssp_after = (d_samples_since_pulse != nullptr)
        ? d_samples_since_pulse[0]
        : kNoRecentPulseSamples;
    const bool in_zap_or_rec = (ssp_after <= 2 * WI_SAMPLES_PER_TICK);

    __shared__ float s_zone_sync[WI_N_HEAT_ZONES];
    __shared__ float s_zone_lfp_coh[WI_N_HEAT_ZONES];
    __shared__ float s_zone_valid[WI_N_HEAT_ZONES];

    const int row_in_zone = local_t >> 1;      // 0..7
    const int col_start = (local_t & 1) * 4;   // 0 or 4
    const int gy = zy * 8 + row_in_zone;

    float sum_lfp = 0.0f;
    float sum_lfp2 = 0.0f;
    float active_cnt = 0.0f;
    float valid_cnt = 0.0f;

    #pragma unroll
    for (int dc = 0; dc < 4; ++dc) {
        const int ch = full_grid
            ? (gy * WI_GRID_W + (zx * 8 + col_start + dc))
            : (zone * 64 + local_t * 4 + dc);
        if (ch < n_channels) {
            const float lfp = sanitize_float(d_lfp_frame[ch], -1000.0f, 1000.0f, 0.0f);
            const float spk = d_spike_counts[ch];
            sum_lfp += lfp;
            sum_lfp2 += lfp * lfp;
            active_cnt += (spk > 0.0f) ? 1.0f : 0.0f;
            valid_cnt += 1.0f;
        }
    }

    #pragma unroll
    for (int offset = 8; offset >= 1; offset >>= 1) {
        sum_lfp    += __shfl_down_sync(0xFFFFFFFFu, sum_lfp, offset, 16);
        sum_lfp2   += __shfl_down_sync(0xFFFFFFFFu, sum_lfp2, offset, 16);
        active_cnt += __shfl_down_sync(0xFFFFFFFFu, active_cnt, offset, 16);
        valid_cnt  += __shfl_down_sync(0xFFFFFFFFu, valid_cnt, offset, 16);
    }

    if (local_t == 0) {
        if (valid_cnt < 0.5f) {
            d_mode_sync[zone] = 0.0f;
            s_zone_sync[zone] = 0.0f;
            s_zone_lfp_coh[zone] = 0.0f;
            s_zone_valid[zone] = 0.0f;
        } else {
            const float prev_sync = sanitize_float(d_mode_sync[zone], 0.0f, 1.0f, 0.0f);
            float new_sync;
            float inst_lfp_coh = 0.0f;
            if (in_zap_or_rec) {
                new_sync = prev_sync * 0.98f;
            } else {
                const float inv_v = 1.0f / valid_cnt;
                const float mean_lfp = sum_lfp * inv_v;
                const float mean_lfp2 = sum_lfp2 * inv_v;
                const float coh_lfp = fminf(1.0f, (mean_lfp * mean_lfp) / (mean_lfp2 + 3600.0f));
                inst_lfp_coh = coh_lfp;
                const float frac_act = active_cnt * inv_v;
                // Density-invariant Poisson occupancy normalization using unsupervised base_ex_pow
                // (density_scale = 1.0 before calibration or at nominal 16k -> exact identity; scales to 49k+).
                float density_scale = 1.0f;
                if (d_aux_buf != nullptr) {
                    const int sc_b = kAuxScalars * WI_N_CHANNELS;
                    const float c_cnt_b = sanitize_float(d_aux_buf[sc_b + 2], 0.0f, 1000.0f, 0.0f);
                    if (c_cnt_b >= 4.0f) {
                        const float cur_b = sanitize_float(
                            d_aux_buf[sc_b + 4],
                            kMinBaseExcessPow, kMaxBaseExcessPow, kInitBaseExcessPow
                        );
                        const float b_amp = sanitize_float(
                            d_aux_buf[sc_b + 9], 55.0f, 195.0f, kRefOmpSpkAmpUv
                        );
                        const float b_amp_r = b_amp * (1.0f / kRefOmpSpkAmpUv);
                        const float b_gain_sq = fminf(fmaxf(b_amp_r * b_amp_r, 0.25f), 2.25f);
                        density_scale = fmaxf(0.5f, (cur_b / b_gain_sq) / kRef1xDensityExcessPow);
                    }
                }
                const float frac_norm = (density_scale > 1.05f || density_scale < 0.95f)
                    ? (1.0f - powf(fmaxf(1.0f - frac_act, 1.0e-4f), 1.0f / density_scale))
                    : frac_act;
                const float coh_mua = fminf(1.0f, fmaxf(0.0f, (frac_norm - 0.26f) * 3.2f));
                const float inst_sync = 1.0f - (1.0f - coh_lfp) * (1.0f - coh_mua);
                new_sync = 0.94f * prev_sync + 0.06f * inst_sync;
            }
            new_sync = sanitize_float(new_sync, 0.0f, 1.0f, 0.0f);
            d_mode_sync[zone] = new_sync;
            s_zone_sync[zone] = new_sync;
            s_zone_lfp_coh[zone] = inst_lfp_coh;
            s_zone_valid[zone] = 1.0f;
        }
    }
    __syncthreads();

    if (tid < 32) {
        const int active_modes = full_grid ? WI_N_MODES : ((n_channels + 15) / 16);
        const float r0 = (tid < active_modes) ? sanitize_float(d_mode_rates[tid], 0.0f, 300.0f, 0.0f) : 0.0f;
        const float r1 = ((tid + 32) < active_modes) ? sanitize_float(d_mode_rates[tid + 32], 0.0f, 300.0f, 0.0f) : 0.0f;
        const float rate_sum = warp_reduce_sum(r0 + r1);

        // Reduce per-tile raw excess MUA power + tile_spk_amp for unsupervised online calibration.
        // Uses ONLY genuinely quiet background modes (unstimulated for >= 35 consecutive Zap
        // cycles = >= 350 ms at 100 Hz TDM so NMDA/rebound transients have fully decayed,
        // density-invariant local LFP coherence < 0.10 post-stim (< 0.25 during u=0 rest),
        // and calm mode rate < 32 Hz once seeded, or pre-stim pc == 0) with >= 24 quiet modes
        // active simultaneously plus spatial-CV (smoothed-rate CV <= 0.65 rest / <= 0.50 post-stim,
        // raw ex_slot sanity CV <= 3.0) and strict cycle-calm temporal-streak (>= 8 pre-stim /
        // >= 25 post-stim) stationarity guards.
        float ex_acc = 0.0f;
        float ex_acc2 = 0.0f;
        float rate_acc = 0.0f;
        float rate_acc2 = 0.0f;
        float amp_acc = 0.0f;
        float ex_valid = 0.0f;
        if (d_aux_buf != nullptr) {
            const int sc_base_r = kAuxScalars * WI_N_CHANNELS;
            const float c_cnt_pre = sanitize_float(d_aux_buf[sc_base_r + 2], 0.0f, 1000.0f, 0.0f);
            const int ex_base = kAuxTileNoiseFloor * WI_N_CHANNELS + WI_N_MODES;
            const int amp_base = kAuxTileSpkAmp * WI_N_CHANNELS;
            const int unstim_base = kAuxScalars * WI_N_CHANNELS + 64;
            const float pc_w = (d_pulse_count != nullptr)
                ? sanitize_float(d_pulse_count[0], 0.0f, 100000.0f, 0.0f)
                : 0.0f;
            const bool pre_stim = (ssp_after > kTrainGapResetSamples) && (pc_w < 18.0f);
            const bool bypass_g = (abl_no_cal_guard != 0);
            const bool initial_pre_cal = pre_stim && (c_cnt_pre < 4.0f);
            const float req_unstim = 35.0f;
            const float z_lfp_lim = pre_stim ? 0.25f : 0.10f;
            if (tid < active_modes) {
                const float e0 = d_aux_buf[ex_base + tid];
                const int z0 = ((tid / WI_MODE_W) / 2) * WI_HEAT_W + ((tid % WI_MODE_W) / 2);
                const bool z0_calm = bypass_g || ((z0 < WI_N_HEAT_ZONES) ? (s_zone_lfp_coh[z0] < z_lfp_lim) : true);
                const bool m0_rate_ok = bypass_g || initial_pre_cal || (r0 < 32.0f);
                const bool m0_unstim = (pre_stim || (d_aux_buf[unstim_base + tid] >= req_unstim)) && z0_calm && m0_rate_ok;
                if (e0 >= 0.0f && m0_unstim) {
                    const float e0_s = sanitize_float(e0, 0.0f, 1e6f, 0.0f);
                    const float a0_s = sanitize_float(d_aux_buf[amp_base + tid], 55.0f, 195.0f, kRefOmpSpkAmpUv);
                    ex_acc += e0_s;
                    ex_acc2 += e0_s * e0_s;
                    rate_acc += r0;
                    rate_acc2 += r0 * r0;
                    amp_acc += a0_s;
                    ex_valid += 1.0f;
                }
            }
            if ((tid + 32) < active_modes) {
                const int m1 = tid + 32;
                const float e1 = d_aux_buf[ex_base + m1];
                const int z1 = ((m1 / WI_MODE_W) / 2) * WI_HEAT_W + ((m1 % WI_MODE_W) / 2);
                const bool z1_calm = bypass_g || ((z1 < WI_N_HEAT_ZONES) ? (s_zone_lfp_coh[z1] < z_lfp_lim) : true);
                const bool m1_rate_ok = bypass_g || initial_pre_cal || (r1 < 32.0f);
                const bool m1_unstim = (pre_stim || (d_aux_buf[unstim_base + m1] >= req_unstim)) && z1_calm && m1_rate_ok;
                if (e1 >= 0.0f && m1_unstim) {
                    const float e1_s = sanitize_float(e1, 0.0f, 1e6f, 0.0f);
                    const float a1_s = sanitize_float(d_aux_buf[amp_base + m1], 55.0f, 195.0f, kRefOmpSpkAmpUv);
                    ex_acc += e1_s;
                    ex_acc2 += e1_s * e1_s;
                    rate_acc += r1;
                    rate_acc2 += r1 * r1;
                    amp_acc += a1_s;
                    ex_valid += 1.0f;
                }
            }
        }
        const float ex_sum = warp_reduce_sum(ex_acc);
        const float ex_sum2 = warp_reduce_sum(ex_acc2);
        const float rate_cal_sum = warp_reduce_sum(rate_acc);
        const float rate_cal_sum2 = warp_reduce_sum(rate_acc2);
        const float amp_sum = warp_reduce_sum(amp_acc);
        const float ex_cnt = warp_reduce_sum(ex_valid);

        const float zs = (tid < WI_N_HEAT_ZONES) ? s_zone_sync[tid] : 0.0f;
        const float zl = (tid < WI_N_HEAT_ZONES) ? s_zone_lfp_coh[tid] : 0.0f;
        const float zv = (tid < WI_N_HEAT_ZONES) ? s_zone_valid[tid] : 0.0f;
        const float sync_sum = warp_reduce_sum(zs);
        const float lfp_sum  = warp_reduce_sum(zl);
        const float zone_cnt = warp_reduce_sum(zv);

        float sync_max = zs;
        sync_max = fmaxf(sync_max, __shfl_down_sync(0xFFFFFFFFu, sync_max, 8));
        sync_max = fmaxf(sync_max, __shfl_down_sync(0xFFFFFFFFu, sync_max, 4));
        sync_max = fmaxf(sync_max, __shfl_down_sync(0xFFFFFFFFu, sync_max, 2));
        sync_max = fmaxf(sync_max, __shfl_down_sync(0xFFFFFFFFu, sync_max, 1));

        float lfp_max = zl;
        lfp_max = fmaxf(lfp_max, __shfl_down_sync(0xFFFFFFFFu, lfp_max, 8));
        lfp_max = fmaxf(lfp_max, __shfl_down_sync(0xFFFFFFFFu, lfp_max, 4));
        lfp_max = fmaxf(lfp_max, __shfl_down_sync(0xFFFFFFFFu, lfp_max, 2));
        lfp_max = fmaxf(lfp_max, __shfl_down_sync(0xFFFFFFFFu, lfp_max, 1));

        if (tid == 0) {
            const float pop_rate = rate_sum / fmaxf(static_cast<float>(active_modes), 1.0f);
            const float mean_sync = sync_sum / fmaxf(zone_cnt, 1.0f);
            const float global_sync = 0.65f * mean_sync + 0.35f * sync_max;
            const float mean_lfp_coh = lfp_sum / fmaxf(zone_cnt, 1.0f);
            const float global_lfp_coh = 0.65f * mean_lfp_coh + 0.35f * lfp_max;
            d_global_stats[0] = sanitize_float(pop_rate, 0.0f, 300.0f, 0.0f);
            d_global_stats[1] = sanitize_float(global_sync, 0.0f, 1.0f, 0.0f);

            // Unsupervised online quiet-baseline MUA calibration (strictly artifact-free quiet
            // windows gated by density-invariant LFP coherence < 0.10 post-stim (< 0.25 rest),
            // global sync < 0.15 post-stim (< 0.25 rest), smoothed-rate spatial CV <= 0.50
            // post-stim (<= 0.65 rest), raw ex_slot sanity CV <= 3.0, and strict cycle-calm
            // temporal stationarity streak >= 8 pre-stim / >= 25 post-stim; never inspects WI_N_NEURONS).
            if (d_aux_buf != nullptr) {
                const int sc_base = kAuxScalars * WI_N_CHANNELS;
                auto reset_streak = [&]() {
                    d_aux_buf[sc_base + 5] = 0.0f;
                    d_aux_buf[sc_base + 6] = 0.0f;
                    d_aux_buf[sc_base + 7] = 0.0f;
                };
                const float warm = sanitize_float(d_aux_buf[sc_base + 1], 0.0f, 10000.0f, 0.0f);
                const float pc_cal = (d_pulse_count != nullptr)
                    ? sanitize_float(d_pulse_count[0], 0.0f, 100000.0f, 0.0f)
                    : 0.0f;
                const bool listen_tick = (ssp_after > WI_CAUSAL_ERAASR_LEN);
                const bool pre_stim_cal = (ssp_after > kTrainGapResetSamples) && (pc_cal < 18.0f);
                const bool artifact_free_slot = pre_stim_cal || (pc_cal >= 6.0f && ssp_after >= 160);
                const bool bypass_g = (abl_no_cal_guard != 0);

                if (!bypass_g && ssp_after == WI_SAMPLES_PER_TICK && pc_cal >= 0.5f && pc_cal < 6.0f) {
                    reset_streak();
                }

                const float sync_lim = pre_stim_cal ? 0.25f : 0.15f;
                const float lfp_lim = pre_stim_cal ? 0.25f : 0.10f;
                if (warm < kCalWarmupListenTicks) {
                    d_aux_buf[sc_base + 1] = warm + 1.0f;
                    if (!bypass_g && listen_tick && (global_lfp_coh >= lfp_lim || global_sync >= sync_lim)) {
                        reset_streak();
                    }
                } else if (!bypass_g && listen_tick && (global_lfp_coh >= lfp_lim || global_sync >= sync_lim)) {
                    reset_streak();
                } else if (artifact_free_slot && ex_cnt >= 24.0f && (bypass_g || global_lfp_coh < lfp_lim)) {
                    float c_cnt = sanitize_float(d_aux_buf[sc_base + 2], 0.0f, 1000.0f, 0.0f);
                    float c_sum = sanitize_float(d_aux_buf[sc_base + 3], 0.0f, 1e9f, 0.0f);
                    float cur_base = sanitize_float(
                        d_aux_buf[sc_base + 4], kMinBaseExcessPow, kMaxBaseExcessPow, kInitBaseExcessPow
                    );
                    float prev_cand_ex = sanitize_float(d_aux_buf[sc_base + 5], 0.0f, 1e6f, 0.0f);
                    float stable_streak = sanitize_float(d_aux_buf[sc_base + 6], 0.0f, 1000.0f, 0.0f);
                    const float prev_cycle_calm = sanitize_float(d_aux_buf[sc_base + 7], 0.0f, 1.0f, 0.0f);
                    const float last_cal_ssp = sanitize_float(d_aux_buf[sc_base + 8], 0.0f, 1e7f, 0.0f);
                    const float ssp_f = static_cast<float>(ssp_after);

                    if (!bypass_g) {
                        const bool fresh_seed = (stable_streak < 0.5f);
                        const bool intra_seq = (fabsf(ssp_f - (last_cal_ssp + static_cast<float>(WI_SAMPLES_PER_TICK))) < 0.5f);
                        const bool cross_cycle_seq = (ssp_after == 160 && last_cal_ssp >= 160.0f && prev_cycle_calm > 0.5f);
                        const bool pre_stim_seq = (pre_stim_cal && ssp_after == kNoRecentPulseSamples
                                                   && last_cal_ssp >= static_cast<float>(kNoRecentPulseSamples - 1));
                        if (!(fresh_seed || intra_seq || cross_cycle_seq || pre_stim_seq)) {
                            stable_streak = 0.0f;
                            prev_cand_ex = 0.0f;
                        }
                    }

                    const float frame_ex_mean = ex_sum / ex_cnt;
                    const float frame_var = fmaxf(0.0f, (ex_sum2 / ex_cnt) - frame_ex_mean * frame_ex_mean);
                    const float rate_mean = rate_cal_sum / ex_cnt;
                    const float rate_var = fmaxf(0.0f, (rate_cal_sum2 / ex_cnt) - rate_mean * rate_mean);
                    // Smoothed-rate CV <= 0.50 blocks focal bursts while admitting unbiased peaks/troughs
                    // across 16k-82k+; raw ex_slot CV <= 3.0 serves as catastrophic-outlier guard.
                    // Relaxed CV <= 0.65 during u=0 rest avoids trough censoring; strict CV <= 0.50 post-stim.
                    const float rate_cv2_lim = pre_stim_cal ? 0.4225f : 0.25f;
                    const bool rate_cv_ok = bypass_g || (rate_var <= rate_cv2_lim * rate_mean * rate_mean);
                    const bool cv_ok = bypass_g || (rate_cv_ok && (frame_var <= 9.0f * frame_ex_mean * frame_ex_mean));
                    if (!cv_ok || frame_ex_mean < kMinValidCalExcessPow) {
                        reset_streak();
                    } else {
                        const float step_lo = pre_stim_cal ? 0.50f : 0.65f;
                        const float step_hi = pre_stim_cal ? 2.00f : 1.54f;
                        if (prev_cand_ex > 1.0f &&
                            frame_ex_mean >= step_lo * prev_cand_ex &&
                            frame_ex_mean <= step_hi * prev_cand_ex) {
                            stable_streak = fminf(stable_streak + 1.0f, 1000.0f);
                            prev_cand_ex = 0.70f * prev_cand_ex + 0.30f * frame_ex_mean;
                        } else {
                            stable_streak = 1.0f; // Seed frame counts as frame 1 so >=10 fires on exact frame 10
                            prev_cand_ex = frame_ex_mean;
                        }
                        d_aux_buf[sc_base + 5] = sanitize_float(prev_cand_ex, 0.0f, 1e6f, 0.0f);
                        d_aux_buf[sc_base + 6] = stable_streak;
                        d_aux_buf[sc_base + 7] = 1.0f;
                        d_aux_buf[sc_base + 8] = ssp_f;

                        const float req_streak = pre_stim_cal ? 8.0f : 25.0f;
                        if ((bypass_g || stable_streak >= req_streak) && c_cnt < kCalWindowTicks) {
                            const bool inst_rate_ok = bypass_g || pre_stim_cal
                                || ((c_cnt < 4.0f)
                                    ? (frame_ex_mean < 1800.0f)
                                    : (((frame_ex_mean / cur_base) * kNominalRestRateHz) < 20.0f));
                            const bool accept = inst_rate_ok && ((c_cnt < 4.0f)
                                || (frame_ex_mean >= 0.45f * cur_base && frame_ex_mean <= 2.20f * cur_base));
                            if (accept) {
                                c_sum += frame_ex_mean;
                                c_cnt += 1.0f;
                                cur_base = sanitize_float(
                                    c_sum / c_cnt, kMinBaseExcessPow, kMaxBaseExcessPow, kInitBaseExcessPow
                                );
                                const float frame_spk_amp = sanitize_float(
                                    amp_sum / ex_cnt, 55.0f, 195.0f, kRefOmpSpkAmpUv
                                );
                                float base_spk_amp = sanitize_float(
                                    d_aux_buf[sc_base + 9], 55.0f, 195.0f, kRefOmpSpkAmpUv
                                );
                                base_spk_amp = (c_cnt <= 1.5f)
                                    ? frame_spk_amp
                                    : (((c_cnt - 1.0f) * base_spk_amp + frame_spk_amp) / c_cnt);
                                d_aux_buf[sc_base + 2] = c_cnt;
                                d_aux_buf[sc_base + 3] = c_sum;
                                d_aux_buf[sc_base + 4] = cur_base;
                                d_aux_buf[sc_base + 9] = sanitize_float(
                                    base_spk_amp, 55.0f, 195.0f, kRefOmpSpkAmpUv
                                );
                            }
                        }
                    }
                } else if (!bypass_g && artifact_free_slot && ex_cnt < 24.0f) {
                    reset_streak();
                }
            }
        }
    }
}

} // namespace

void Stage1Demixer::init(uint32_t seed, int32_t active_channels, cudaStream_t stream) {
    destroy();

    const char* env_abl = std::getenv("WRITEIN_ABL_NO_S1_CAL_GUARD");
    g_abl_no_s1_cal_guard.store(
        (env_abl != nullptr && env_abl[0] != '\0' && env_abl[0] != '0') ? 1 : 0,
        std::memory_order_relaxed
    );

    if (active_channels < 1) active_channels = 1;
    if (active_channels > WI_N_CHANNELS) active_channels = WI_N_CHANNELS;
    n_channels = active_channels;

    bool ok = true;
    ok = ok && checked_cuda_malloc(&d_clean_frame,         static_cast<size_t>(WI_SAMPLES_PER_TICK * WI_N_CHANNELS) * sizeof(float), "d_clean_frame");
    ok = ok && checked_cuda_malloc(&d_lfp_frame,           static_cast<size_t>(WI_N_CHANNELS) * sizeof(float), "d_lfp_frame");
    ok = ok && checked_cuda_malloc(&d_sos_z1,              static_cast<size_t>(WI_N_CHANNELS * 2) * sizeof(float), "d_sos_z1");
    ok = ok && checked_cuda_malloc(&d_sos_z2,              static_cast<size_t>(WI_N_CHANNELS * 2) * sizeof(float), "d_sos_z2");
    ok = ok && checked_cuda_malloc(&d_lfp_state,           static_cast<size_t>(WI_N_CHANNELS) * sizeof(float), "d_lfp_state");
    ok = ok && checked_cuda_malloc(&d_pulse_tpl,           static_cast<size_t>(WI_N_CHANNELS * WI_CAUSAL_ERAASR_LEN) * sizeof(float), "d_pulse_tpl");
    ok = ok && checked_cuda_malloc(&d_pulse_tpl_var,       static_cast<size_t>(WI_N_CHANNELS * kAuxTotalRows) * sizeof(float), "d_pulse_tpl_var");
    ok = ok && checked_cuda_malloc(&d_pulse_gain,          static_cast<size_t>(WI_N_CHANNELS) * sizeof(float), "d_pulse_gain");
    ok = ok && checked_cuda_malloc(&d_pulse_count,         sizeof(float), "d_pulse_count");
    ok = ok && checked_cuda_malloc(&d_samples_since_pulse, sizeof(int32_t), "d_samples_since_pulse");
    ok = ok && checked_cuda_malloc(&d_art_est_fast,        static_cast<size_t>(WI_N_CHANNELS) * sizeof(float), "d_art_est_fast");
    ok = ok && checked_cuda_malloc(&d_art_est_slow,        static_cast<size_t>(WI_N_CHANNELS) * sizeof(float), "d_art_est_slow");
    ok = ok && checked_cuda_malloc(&d_art_gain,            static_cast<size_t>(WI_N_CHANNELS) * sizeof(float), "d_art_gain");
    ok = ok && checked_cuda_malloc(&d_stim_dist_lut,       static_cast<size_t>(WI_N_CHANNELS * WI_N_STIM_ACTIVE) * sizeof(float), "d_stim_dist_lut");
    ok = ok && checked_cuda_malloc(&d_ring_hist,           static_cast<size_t>(WI_TEMPLATE_TAPS * WI_N_CHANNELS) * sizeof(float), "d_ring_hist");
    ok = ok && checked_cuda_malloc(&d_templates,           static_cast<size_t>(WI_N_CHANNELS * WI_TEMPLATE_TAPS) * sizeof(float), "d_templates");
    ok = ok && checked_cuda_malloc(&d_spike_counts,        static_cast<size_t>(WI_N_CHANNELS) * sizeof(float), "d_spike_counts");
    ok = ok && checked_cuda_malloc(&d_mode_rates,          static_cast<size_t>(WI_N_MODES) * sizeof(float), "d_mode_rates");
    ok = ok && checked_cuda_malloc(&d_mode_sync,           static_cast<size_t>(WI_N_HEAT_ZONES) * sizeof(float), "d_mode_sync");
    ok = ok && checked_cuda_malloc(&d_global_stats,        4u * sizeof(float), "d_global_stats");
    if (!ok) {
        destroy();
        return;
    }

    stage1_init_templates_kernel<<<(WI_N_CHANNELS + 255) / 256, 256, 0, stream>>>(d_templates, seed);
    constexpr int kLutElems = WI_N_CHANNELS * WI_N_STIM_ACTIVE;
    stage1_init_stim_lut_kernel<<<(kLutElems + 255) / 256, 256, 0, stream>>>(d_stim_dist_lut);
    reset(stream);
}

void Stage1Demixer::destroy() {
    safe_cuda_free(d_clean_frame);
    safe_cuda_free(d_lfp_frame);
    safe_cuda_free(d_sos_z1);
    safe_cuda_free(d_sos_z2);
    safe_cuda_free(d_lfp_state);
    safe_cuda_free(d_pulse_tpl);
    safe_cuda_free(d_pulse_tpl_var);
    safe_cuda_free(d_pulse_gain);
    safe_cuda_free(d_pulse_count);
    safe_cuda_free(d_samples_since_pulse);
    safe_cuda_free(d_art_est_fast);
    safe_cuda_free(d_art_est_slow);
    safe_cuda_free(d_art_gain);
    safe_cuda_free(d_stim_dist_lut);
    safe_cuda_free(d_ring_hist);
    safe_cuda_free(d_templates);
    safe_cuda_free(d_spike_counts);
    safe_cuda_free(d_mode_rates);
    safe_cuda_free(d_mode_sync);
    safe_cuda_free(d_global_stats);
}

void Stage1Demixer::reset(cudaStream_t stream) {
    if (d_clean_frame == nullptr) return;

    cudaMemsetAsync(d_clean_frame,   0, static_cast<size_t>(WI_SAMPLES_PER_TICK * WI_N_CHANNELS) * sizeof(float), stream);
    cudaMemsetAsync(d_lfp_frame,     0, static_cast<size_t>(WI_N_CHANNELS) * sizeof(float), stream);
    cudaMemsetAsync(d_sos_z1,        0, static_cast<size_t>(WI_N_CHANNELS * 2) * sizeof(float), stream);
    cudaMemsetAsync(d_sos_z2,        0, static_cast<size_t>(WI_N_CHANNELS * 2) * sizeof(float), stream);
    cudaMemsetAsync(d_lfp_state,     0, static_cast<size_t>(WI_N_CHANNELS) * sizeof(float), stream);
    cudaMemsetAsync(d_pulse_tpl,     0, static_cast<size_t>(WI_N_CHANNELS * WI_CAUSAL_ERAASR_LEN) * sizeof(float), stream);
    cudaMemsetAsync(d_pulse_tpl_var, 0, static_cast<size_t>(WI_N_CHANNELS * kAuxTotalRows) * sizeof(float), stream);
    cudaMemsetAsync(d_art_est_fast,  0, static_cast<size_t>(WI_N_CHANNELS) * sizeof(float), stream);
    cudaMemsetAsync(d_art_est_slow,  0, static_cast<size_t>(WI_N_CHANNELS) * sizeof(float), stream);
    cudaMemsetAsync(d_ring_hist,     0, static_cast<size_t>(WI_TEMPLATE_TAPS * WI_N_CHANNELS) * sizeof(float), stream);
    cudaMemsetAsync(d_spike_counts,  0, static_cast<size_t>(WI_N_CHANNELS) * sizeof(float), stream);
    cudaMemsetAsync(d_mode_rates,    0, static_cast<size_t>(WI_N_MODES) * sizeof(float), stream);
    cudaMemsetAsync(d_mode_sync,     0, static_cast<size_t>(WI_N_HEAT_ZONES) * sizeof(float), stream);
    cudaMemsetAsync(d_global_stats,  0, 4u * sizeof(float), stream);

    stage1_reset_state_kernel<<<(WI_N_CHANNELS + 255) / 256, 256, 0, stream>>>(
        d_art_gain, d_pulse_gain, d_pulse_tpl_var, d_pulse_count, d_samples_since_pulse
    );
    cudaStreamSynchronize(stream);
}

void Stage1Demixer::enqueue_step(
    cudaStream_t stream,
    const int16_t* d_raw_frame,
    const float* d_last_stim_uA,
    int32_t is_zap_slot,
    int32_t is_recover_slot,
    int32_t enable_blanking
) {
    if (d_clean_frame == nullptr) return;

    const int32_t active_ch = (n_channels >= 1 && n_channels <= WI_N_CHANNELS) ? n_channels : WI_N_CHANNELS;
    int32_t block_threads = ((active_ch + 31) / 32) * 32;
    if (block_threads < 32) block_threads = 32;
    if (block_threads > WI_N_CHANNELS) block_threads = WI_N_CHANNELS;

    // 1. Strictly causal artifact subtraction (replay LOCO CCIPCA+template or SIL 1/r+tail) + SOS BP + LFP
    stage1_artifact_car_filter_kernel<<<1, block_threads, 0, stream>>>(
        d_raw_frame,
        d_last_stim_uA,
        active_ch,
        is_zap_slot,
        is_recover_slot,
        enable_blanking,
        d_clean_frame,
        d_lfp_frame,
        d_sos_z1,
        d_sos_z2,
        d_lfp_state,
        d_pulse_tpl,
        d_pulse_tpl_var,
        d_pulse_gain,
        d_pulse_count,
        d_samples_since_pulse,
        d_art_est_fast,
        d_art_est_slow,
        d_art_gain,
        d_stim_dist_lut,
        d_ring_hist,
        d_global_stats
    );

    // 2. Spatially tiled 2-pass asymmetric 16-tap parallel OMP spike demixing + 3.0 ms MUA rate hold
    const dim3 omp_grid(WI_MODE_W, WI_MODE_H, 1);
    const int32_t omp_slot_flag = (is_zap_slot != 0) ? 1 : ((is_recover_slot != 0) ? 2 : 0);
    stage1_tiled_omp_demix_kernel<<<omp_grid, 32, 0, stream>>>(
        d_ring_hist,
        d_templates,
        d_samples_since_pulse,
        d_pulse_tpl_var,
        active_ch,
        omp_slot_flag,
        d_spike_counts,
        d_mode_rates
    );

    // 3. Regional 4x4 LFP/MUA synchrony + global stats + unsupervised baseline calibration
    stage1_sync_and_stats_kernel<<<1, 256, 0, stream>>>(
        d_lfp_frame,
        d_spike_counts,
        d_mode_rates,
        d_samples_since_pulse,
        d_pulse_count,
        d_pulse_tpl_var,
        active_ch,
        is_zap_slot,
        g_abl_no_s1_cal_guard.load(std::memory_order_relaxed),
        d_mode_sync,
        d_global_stats
    );
}

uint32_t Stage1Demixer::persistent_sram_bytes() const {
    const uint32_t c = static_cast<uint32_t>((n_channels >= 1 && n_channels <= WI_N_CHANNELS) ? n_channels : WI_N_CHANNELS);
    // Exact persistent state footprint matching all 17 persistent device buffers:
    //   Filter states:     d_sos_z1 (2c) + d_sos_z2 (2c) + d_lfp_state (c) = 5c words
    //   Artifact/aux:      d_pulse_tpl (60c) + d_pulse_tpl_var (kAuxTotalRows=17 * c)
    //                      + d_pulse_gain (c) + d_pulse_count (1) + d_samples_since_pulse (1)
    //   2-pole & LUT:      d_art_est_fast/slow/gain (3c) + d_stim_dist_lut (128c) = 131c words
    //   OMP & mode state:  d_ring_hist (16c) + d_templates (16c) + d_mode_rates (64)
    //                      + d_mode_sync (16) + d_global_stats (4)
    const uint32_t words =
        5u * c
        + (static_cast<uint32_t>(WI_CAUSAL_ERAASR_LEN) + static_cast<uint32_t>(kAuxTotalRows) + 1u) * c + 2u
        + (3u + static_cast<uint32_t>(WI_N_STIM_ACTIVE)) * c
        + (2u * static_cast<uint32_t>(WI_TEMPLATE_TAPS)) * c
        + static_cast<uint32_t>(WI_N_MODES) + static_cast<uint32_t>(WI_N_HEAT_ZONES) + 4u;
    return words * static_cast<uint32_t>(sizeof(float));
}

uint32_t Stage1Demixer::working_sram_bytes() const {
    const uint32_t c = static_cast<uint32_t>((n_channels >= 1 && n_channels <= WI_N_CHANNELS) ? n_channels : WI_N_CHANNELS);
    // Per-tick working output/scratch buffers + static kernel shared memory:
    //   d_clean_frame (10c) + d_lfp_frame (c) + d_spike_counts (c) = 12c words
    //   Kernel 1 shared memory (s_stim[128] + 4*s_warp[32] + 14 scalars)
    //   + Kernel 2 shared memory + Kernel 3 shared memory
    const uint32_t frame_bytes = (static_cast<uint32_t>(WI_SAMPLES_PER_TICK) + 2u) * c * static_cast<uint32_t>(sizeof(float));
    const uint32_t shmem_bytes =
        (static_cast<uint32_t>(WI_N_STIM_ACTIVE) + 128u + 14u) * static_cast<uint32_t>(sizeof(float))
        + (16u * (static_cast<uint32_t>(WI_TEMPLATE_TAPS) + 1u)
           + 16u * static_cast<uint32_t>(WI_TEMPLATE_TAPS)
           + 32u * 3u + 16u * 2u + 4u * 3u + 1u) * static_cast<uint32_t>(sizeof(float))
        + (3u * static_cast<uint32_t>(WI_N_HEAT_ZONES)) * static_cast<uint32_t>(sizeof(float));
    return frame_bytes + shmem_bytes;
}

} // namespace writein
