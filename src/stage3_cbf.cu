// Stage 3: 5-layer clinical safety filter and discrete-time ISSf-CBF-QP.
//   - Detects open-circuit (retracted), shorted channels, and impedance drift causally
//     from the noisy plant EIS / peak-voltage hardware sense bus (shared across all modes).
//   - Tracks thermal state causally from noisy 1-cycle-lagged thermistor readings fused
//     conservatively with a 16-zone 2D Pennes bioheat model (rail-bounded 4 V driver power).
//   - Fails closed (u_safe = 0 + WI_SAFE_NONFINITE_FAULT) on any non-finite config, sensor,
//     or state input, and fails closed on row-norm overflow.
//   - Layers 1-4 + Row 0 return-current cap are shared identically across all 5 control modes:
//     OPEN_LOOP, STATIC_CLAMP, UNSHIELDED_MPC, SHIELDED_CBF, and SIMPLE_RATE_CLAMP.
//   - Layer 5 (SHIELDED_CBF): 17-constraint discrete-time ISSf-CBF-QP using a fixed,
//     non-switching affine regional barrier vector c_r = [0.25, 0.25, 0.25, 0.25], per-mode
//     peak box upper bounds, positive-part A+ row-L1 local bounds, soft global ||A_t||_2
//     throttling, explicit pre-QP zone-clamp accounting (WI_SAFE_CBF_ZONE_CLAMP), and a
//     bounded WCET solver (<= 120 FISTA iters + <= 72 coordinate polish sweeps + FP64 fallback).
//   - Compiled with strict IEEE-754 (--ftz=false --prec-div=true --prec-sqrt=true).

#include "writein/stage3_cbf.cuh"
#include "writein/k_est_ieee.cuh"

#include <cuda_runtime.h>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>

namespace writein {

namespace {

// ============================================================================
// Clinical Electrochemistry, Bioheat & Cortical Dynamics Constants
// ============================================================================

// Causal EIS impedance tracking and fault thresholds
constexpr float kInitRsEstOhm         = 72000.0f;  // Conservative initial R_s estimate on reset (Ohm)
constexpr float kEisSafetyMult        = 1.18f;     // Compensates +/-5% EIS noise (> 3.0 sigma margin)
constexpr float kFaultOpenCircuitOhm  = 400000.0f; // > 400 kOhm -> open-circuit / retracted wire
constexpr float kFaultShortCircuitOhm = 3000.0f;   // < 3 kOhm   -> shorted electrode pair
constexpr float kFaultVpeakRailFrac   = 0.96f;     // >= 96% rail hit threshold

// Biphasic Randles double-layer electrode model (conservative vs plant C_eff = 8.0 nF, R_ct = 250 kOhm)
constexpr float kDoubleLayerCapNF     = 5.5f;      // 5.5 nF conservative double-layer capacitance
constexpr float kRandlesRctOhm        = 250000.0f; // 250 kOhm charge-transfer resistance
constexpr float kRandlesTauCtUs       = kRandlesRctOhm * (kDoubleLayerCapNF * 1e-3f); // 1375.0 us
constexpr float kOcpSirofV            = 0.10f;     // SIROF (IrOx) open-circuit resting potential vs Ag/AgCl
constexpr float kOcpPedotV            = 0.25f;     // p-doped PEDOT:PSS positive resting OCP vs Ag/AgCl
constexpr float kAnodicAsymOverpot    = 0.55f;     // Asymmetric Faradaic anodic overpotential
constexpr float kFaradaicResidFrac    = 0.06f;     // Residual polarization buildup fraction per pulse
constexpr float kShortDecayTick       = 0.84648172f; // exp(-0.5 / 3.0 ms) inter-pulse passive shorting

// Conservative DC leakage guard (0.6% mismatch >= plant 0.5%, 1.0 s decay window)
constexpr float kDcMismatchFrac       = 0.006f;    // 0.6% conservative biphasic current-source mismatch
constexpr float kDcDecayTick          = 0.99950012f; // exp(-0.0005 / 1.0 s) slow 1.0 s DC decay
constexpr float kDcLeakTauSec         = 1.0f;      // 1.0 s integration window (1 nC -> 1 nA)

// 16-zone 2D Pennes bioheat parameters (conservative over plant tau=2.0s, D=0.08, gamma=440, P_asic=85uW)
constexpr float kDtSec                = 0.0005f;   // 0.50 ms tick
constexpr float kBioheatTauPerfS      = 2.0f;      // Local arteriolar perfusion time constant (s)
constexpr float kBioheatDiffPerS      = 0.08f;     // Lateral zone-to-zone thermal diffusion (1/s)
constexpr float kBioheatGammaKPerJ    = 485.0f;    // Conservative thermal gain (K / J, 1.10x plant 440)
constexpr float kAsicPowerPerZoneW    = 0.000090f; // 0.090 mW/zone nominal baseline ASIC power
constexpr float kNoTempSensorSentinel = -1.0e9f;

// Zero-ABI ablation toggles (read once in Stage3SafetyShield::init(), default 0)
std::atomic<int32_t> g_abl_no_s3_k_est{0};
std::atomic<int32_t> g_abl_no_s3_storm_guard{0};
std::atomic<int32_t> g_abl_no_s3_cliff_damper{0};

int32_t read_s3_env_flag_01(const char* name) {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0' || v[0] == '0') return 0;
    return 1;
}

// Stage 2 cortical adaptation coupling (matches stage2_mpc.cu kGammaAdapt = 4.0 Hz)
constexpr float kGammaAdapt           = 4.0f;

// Conservative per-mode stim sensitivity prior (Hz / uA) so DT-CBF remains safe before RLS converges
constexpr float kCbfLocalModePriorHzPerUA = 0.050f;
constexpr float kCbfAdjModePriorHzPerUA   = 0.008f;

// Bounded-WCET QP solver budgets (Warp-0 register polish; cold 120+72 WCET measured in bench_rt)
constexpr int kQpMaxFistaIters        = 120;
constexpr int kQpMaxPolishSweeps      = 72;
constexpr int kQpPowerIters           = 8;

// Nominal stimulation command finite clamp (guards against huge finite overflow in QP / telemetry)
constexpr float kMaxFiniteUNomUA      = 1.0e4f;

// ============================================================================
// Device Helpers & Warp/Block Reductions
// ============================================================================

__device__ __forceinline__ int mode_of_stim(int j) {
    return j >> 1; // 128 stim channels -> 64 spatial modes (2 stim per mode)
}

__device__ __forceinline__ int zone_of_mode(int m) {
    int mx = m & 7;
    int my = m >> 3;
    return ((my >> 1) << 2) | (mx >> 1); // 8x8 modes -> 4x4 zones (0..15)
}

__device__ __forceinline__ int zone_of_stim(int j) {
    return zone_of_mode(mode_of_stim(j));
}

__device__ __forceinline__ float coating_ocp_V(wi_coating_t coating) {
    return (coating == WI_COATING_PEDOT_PSS) ? kOcpPedotV : kOcpSirofV;
}

__device__ __forceinline__ bool is_finite_f32(float v) {
    return detail_ieee::is_finite_f32_ieee(v);
}

__device__ __forceinline__ bool is_finite_f64(double v) {
    return ((static_cast<uint64_t>(__double_as_longlong(v)) & 0x7FF0000000000000ULL) != 0x7FF0000000000000ULL);
}

using detail_ieee::kThermistorMarginC;
using detail_ieee::step_k_est_ieee;
using detail_ieee::fuse_thermistor_ewma_ieee;
using detail_ieee::step_sigma_prev_zap_ieee;
using detail_ieee::step_sigma_prev_passive_ieee;

__device__ __forceinline__ float warp_reduce_sum(float v) {
    v += __shfl_down_sync(0xffffffffu, v, 16);
    v += __shfl_down_sync(0xffffffffu, v, 8);
    v += __shfl_down_sync(0xffffffffu, v, 4);
    v += __shfl_down_sync(0xffffffffu, v, 2);
    v += __shfl_down_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float warp_allreduce_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float warp_allreduce_min(float v) {
    v = fminf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fminf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fminf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fminf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fminf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

__device__ __forceinline__ double warp_reduce_sum_d(double v) {
    v += __shfl_down_sync(0xffffffffu, v, 16);
    v += __shfl_down_sync(0xffffffffu, v, 8);
    v += __shfl_down_sync(0xffffffffu, v, 4);
    v += __shfl_down_sync(0xffffffffu, v, 2);
    v += __shfl_down_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, 1));
    return v;
}

__device__ __forceinline__ uint32_t warp_reduce_or(uint32_t v) {
    v |= __shfl_down_sync(0xffffffffu, v, 16);
    v |= __shfl_down_sync(0xffffffffu, v, 8);
    v |= __shfl_down_sync(0xffffffffu, v, 4);
    v |= __shfl_down_sync(0xffffffffu, v, 2);
    v |= __shfl_down_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float block256_reduce_sum(float v, float* s_warp) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0) s_warp[warp] = v;
    __syncthreads();
    float out = 0.0f;
    if (warp == 0) {
        out = (lane < 8) ? s_warp[lane] : 0.0f;
        out = warp_reduce_sum(out);
    }
    if (threadIdx.x == 0) s_warp[0] = out;
    __syncthreads();
    float res = s_warp[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ float block256_reduce_max(float v, float* s_warp) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    v = warp_reduce_max(v);
    if (lane == 0) s_warp[warp] = v;
    __syncthreads();
    float out = -1e30f;
    if (warp == 0) {
        out = (lane < 8) ? s_warp[lane] : -1e30f;
        out = warp_reduce_max(out);
    }
    if (threadIdx.x == 0) s_warp[0] = out;
    __syncthreads();
    float res = s_warp[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ uint32_t block256_reduce_or(uint32_t v, uint32_t* s_warp_u) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    v = warp_reduce_or(v);
    if (lane == 0) s_warp_u[warp] = v;
    __syncthreads();
    uint32_t out = 0u;
    if (warp == 0) {
        out = (lane < 8) ? s_warp_u[lane] : 0u;
        out = warp_reduce_or(out);
    }
    if (threadIdx.x == 0) s_warp_u[0] = out;
    __syncthreads();
    uint32_t res = s_warp_u[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ float mode_stim_gain_eff(
    const float* __restrict__ d_B_matrix, int m, int j, bool& nonfinite_out
) {
    float b_est = 0.0f;
    if (d_B_matrix != nullptr) {
        const float b_raw = d_B_matrix[m * WI_N_STIM_ACTIVE + j];
        if (!is_finite_f32(b_raw)) {
            nonfinite_out = true;
            return 0.0f;
        }
        b_est = fmaxf(0.0f, b_raw);
    }
    int sm = j >> 1;
    float b_prior = 0.0f;
    if (sm == m) {
        b_prior = kCbfLocalModePriorHzPerUA;
    } else {
        int dmx = abs((sm & 7) - (m & 7));
        int dmy = abs((sm >> 3) - (m >> 3));
        if (dmx + dmy == 1) {
            b_prior = kCbfAdjModePriorHzPerUA;
        }
    }
    return fmaxf(b_est, b_prior);
}

// ============================================================================
// Shared-Memory Layouts (Compile-Time Working SRAM Accounting)
// ============================================================================

struct QpSharedMem {
    float G[WI_CBF_MAX_CONSTR][WI_N_STIM_ACTIVE];      // Original unnormalized constraints [17 x 128]
    float Gn[WI_CBF_MAX_CONSTR][WI_N_STIM_ACTIVE];     // Row-normalized constraints [17 x 128]
    float gram[WI_CBF_MAX_CONSTR][WI_CBF_MAX_CONSTR];  // Signed Gram matrix Gn * Gn^T [17 x 17]
    float h[WI_CBF_MAX_CONSTR];                        // Original RHS
    float hn[WI_CBF_MAX_CONSTR];                       // Normalized RHS
    float hn_solve[WI_CBF_MAX_CONSTR];                 // Normalized RHS with 1.5 ppm inward float32-ULP slack
    float row_norm[WI_CBF_MAX_CONSTR];
    int32_t row_active[WI_CBF_MAX_CONSTR];
    float lam[WI_CBF_MAX_CONSTR];
    float lam_new[WI_CBF_MAX_CONSTR];
    float y[WI_CBF_MAX_CONSTR];
    float restart_contrib[WI_CBF_MAX_CONSTR];
    float row_kkt_err[WI_CBF_MAX_CONSTR];
    float row_viol_err[WI_CBF_MAX_CONSTR];
    float unom[WI_N_STIM_ACTIVE];
    float umin[WI_N_STIM_ACTIVE];
    float umax[WI_N_STIM_ACTIVE];
    float u[WI_N_STIM_ACTIVE];
    float u0[WI_N_STIM_ACTIVE];
    float v_work[WI_N_STIM_ACTIVE];                    // Incremental unom - Gn^T * lam for polish
    float warp_buf[8];
    float step;
    float t_nesterov;
    float beta;
    float polish_delta;
    uint32_t any_viol;
    uint32_t converged;
    uint32_t fallback_flag;
    uint32_t nonfinite_fault;
    uint32_t overflow_fault;
    int32_t alpha_bits;
    int32_t qp_iters_used;
    int32_t polish_int_cnt;
    int32_t polish_gen_cnt;
    uint32_t warm_nonzero;
};

struct Stage3AuxSharedMem {
    float temp[WI_N_HEAT_ZONES];
    float k_est[WI_N_HEAT_ZONES];
    float zone_rearm[WI_N_HEAT_ZONES];
    float temp_sense[WI_N_HEAT_ZONES];
    float p_zone[WI_N_HEAT_ZONES];
    float modes[WI_N_MODES];
    float f_aut[WI_N_MODES];
    float row_l1[WI_N_MODES];
    int32_t zone_infeas[WI_N_HEAT_ZONES];
    uint32_t zone_nonfinite[WI_N_HEAT_ZONES];
    float sync[WI_N_HEAT_ZONES];
    float warp[8];
    uint32_t warp_u[8];
    float sigma_prev;
    uint32_t flags_acc;
    uint32_t global_nonfinite;
};

// ============================================================================
// Block-Primal / Warp-Dual QP Solver (Fixed WCET, Strict IEEE-754)
//   Solves: min 0.5 ||u - unom||^2  s.t.  umin <= u <= umax,  G u <= h
//   Stages:
//     0. Fail-closed non-finite & overflow validation
//     1. Row normalization with overflow guard + spectral Lipschitz ||Gn Gn^T||_2
//     2. Scale-invariant dual warm-starting (0.80x damped)
//     3. Up to 120 iters adaptive-restart FISTA (O'Donoghue-Candes) with KKT early exit
//     4. Up to 72 sweeps exact 1D piecewise-linear Gauss-Seidel dual coordinate polish
//     5. Double-precision-verified 1-step deterministic WCET scalar-shrink fallback
// ============================================================================

__device__ void solve_cbf_qp_block256(
    QpSharedMem& sm,
    int32_t n_constr,
    float* __restrict__ d_qp_dual_warm // nullable (nullptr in standalone test -> cold start)
) {
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5; // 0..7

    if (n_constr < 0) n_constr = 0;
    if (n_constr > WI_CBF_MAX_CONSTR) n_constr = WI_CBF_MAX_CONSTR;

    if (tid == 0) {
        sm.any_viol        = 0u;
        sm.converged       = 0u;
        sm.fallback_flag   = 0u;
        sm.nonfinite_fault = 0u;
        sm.overflow_fault  = 0u;
        sm.alpha_bits      = __float_as_int(1.0f);
        sm.qp_iters_used   = 0;
        sm.warm_nonzero    = 0u;
    }
    __syncthreads();

    // Step 0: Fail-closed validation on all QP inputs (non-finite or huge overflow -> u = 0 + fallback)
    if (tid < WI_N_STIM_ACTIVE) {
        const float un = sm.unom[tid];
        const float lo = sm.umin[tid];
        const float hi = sm.umax[tid];
        if (!is_finite_f32(un) || !is_finite_f32(lo) || !is_finite_f32(hi)) {
            atomicOr(&sm.nonfinite_fault, 1u);
        } else if (fabsf(un) > 1.0e15f || fabsf(lo) > 1.0e15f || fabsf(hi) > 1.0e15f) {
            atomicOr(&sm.overflow_fault, 1u);
        }
    }
    for (int idx = tid; idx < n_constr * WI_N_STIM_ACTIVE; idx += blockDim.x) {
        const int k = idx / WI_N_STIM_ACTIVE;
        const int j = idx - k * WI_N_STIM_ACTIVE;
        if (!is_finite_f32(sm.G[k][j])) {
            atomicOr(&sm.nonfinite_fault, 1u);
        }
    }
    if (tid < n_constr) {
        const float hk = sm.h[tid];
        if (!is_finite_f32(hk)) {
            atomicOr(&sm.nonfinite_fault, 1u);
        } else if (fabsf(hk) > 1.0e30f) {
            atomicOr(&sm.overflow_fault, 1u);
        }
    }
    __syncthreads();

    if (sm.nonfinite_fault != 0u || sm.overflow_fault != 0u) {
        if (tid < WI_N_STIM_ACTIVE) {
            sm.u[tid] = 0.0f;
        }
        if (d_qp_dual_warm != nullptr && tid < WI_CBF_MAX_CONSTR) {
            d_qp_dual_warm[tid] = 0.0f;
        }
        if (tid == 0) {
            sm.fallback_flag = 1u;
        }
        __syncthreads();
        return;
    }

    // Box-project u_nom into [u_min, u_max] and compute safe anchor u0 = clamp(0, u_min, u_max)
    if (tid < WI_N_STIM_ACTIVE) {
        float lo = sm.umin[tid];
        float hi = sm.umax[tid];
        if (hi < lo) hi = lo;
        sm.umin[tid] = lo;
        sm.umax[tid] = hi;
        sm.u[tid]    = fminf(fmaxf(sm.unom[tid], lo), hi);
        sm.u0[tid]   = fminf(fmaxf(0.0f, lo), hi);
    }
    __syncthreads();

    if (n_constr == 0) {
        if (d_qp_dual_warm != nullptr && tid < WI_CBF_MAX_CONSTR) {
            d_qp_dual_warm[tid] = 0.0f;
        }
        return;
    }

    // Fast path: check in double precision if box-clipped u_nom already satisfies all G u <= h
    for (int k = warp; k < n_constr; k += 8) {
        double acc = 0.0;
        acc += static_cast<double>(sm.G[k][lane])      * static_cast<double>(sm.u[lane]);
        acc += static_cast<double>(sm.G[k][lane + 32]) * static_cast<double>(sm.u[lane + 32]);
        acc += static_cast<double>(sm.G[k][lane + 64]) * static_cast<double>(sm.u[lane + 64]);
        acc += static_cast<double>(sm.G[k][lane + 96]) * static_cast<double>(sm.u[lane + 96]);
        double gu = warp_reduce_sum_d(acc);
        if (lane == 0) {
            if (!is_finite_f64(gu)) {
                atomicOr(&sm.overflow_fault, 1u);
                atomicOr(&sm.any_viol, 1u);
            } else if (!(gu <= static_cast<double>(sm.h[k]) + 1e-6)) {
                atomicOr(&sm.any_viol, 1u);
            }
        }
    }
    __syncthreads();

    if (sm.overflow_fault != 0u) {
        if (tid < WI_N_STIM_ACTIVE) {
            sm.u[tid] = 0.0f;
        }
        if (d_qp_dual_warm != nullptr && tid < WI_CBF_MAX_CONSTR) {
            d_qp_dual_warm[tid] = 0.0f;
        }
        if (tid == 0) {
            sm.fallback_flag = 1u;
        }
        __syncthreads();
        return;
    }

    if (sm.any_viol == 0u) {
        if (d_qp_dual_warm != nullptr && tid < WI_CBF_MAX_CONSTR) {
            d_qp_dual_warm[tid] = 0.0f;
        }
        return;
    }

    // Step 1: Row normalization so every active constraint has ||Gn[k]||_2 == 1.
    // Guard against huge finite overflow (e.g., 1e30f causing nsq = +Inf -> Inf * 0 = NaN).
    for (int k = warp; k < n_constr; k += 8) {
        float g0 = sm.G[k][lane];
        float g1 = sm.G[k][lane + 32];
        float g2 = sm.G[k][lane + 64];
        float g3 = sm.G[k][lane + 96];
        float nsq = fmaf(g0, g0, fmaf(g1, g1, fmaf(g2, g2, g3 * g3)));
        nsq = warp_reduce_sum(nsq);
        float rn_raw = sqrtf(fmaxf(nsq, 0.0f));
        float rn = __shfl_sync(0xffffffffu, rn_raw, 0);
        int row_bad = __shfl_sync(0xffffffffu, (!is_finite_f32(nsq) || !is_finite_f32(rn_raw)) ? 1 : 0, 0);

        if (row_bad != 0) {
            if (lane == 0) {
                atomicOr(&sm.overflow_fault, 1u);
            }
            sm.Gn[k][lane]      = 0.0f;
            sm.Gn[k][lane + 32] = 0.0f;
            sm.Gn[k][lane + 64] = 0.0f;
            sm.Gn[k][lane + 96] = 0.0f;
            if (lane == 0) {
                sm.row_norm[k]   = 0.0f;
                sm.hn[k]         = 0.0f;
                sm.hn_solve[k]   = 0.0f;
                sm.row_active[k] = 0;
            }
        } else if (rn > 1e-8f) {
            float inv_rn = __fdiv_rn(1.0f, rn);
            float hn_val = sm.h[k] * inv_rn;
            float gn0    = g0 * inv_rn;
            float gn1    = g1 * inv_rn;
            float gn2    = g2 * inv_rn;
            float gn3    = g3 * inv_rn;
            if (!is_finite_f32(inv_rn) || !is_finite_f32(hn_val) ||
                !is_finite_f32(gn0) || !is_finite_f32(gn1) ||
                !is_finite_f32(gn2) || !is_finite_f32(gn3)) {
                atomicOr(&sm.overflow_fault, 1u);
            }
            sm.Gn[k][lane]      = gn0;
            sm.Gn[k][lane + 32] = gn1;
            sm.Gn[k][lane + 64] = gn2;
            sm.Gn[k][lane + 96] = gn3;
            if (lane == 0) {
                float slack      = 1.5e-6f * fabsf(hn_val);
                sm.row_norm[k]   = rn;
                sm.hn[k]         = hn_val;
                sm.hn_solve[k]   = hn_val - slack;
                sm.row_active[k] = 1;
            }
        } else {
            sm.Gn[k][lane]      = 0.0f;
            sm.Gn[k][lane + 32] = 0.0f;
            sm.Gn[k][lane + 64] = 0.0f;
            sm.Gn[k][lane + 96] = 0.0f;
            if (lane == 0) {
                sm.row_norm[k]   = 0.0f;
                sm.hn[k]         = (sm.h[k] >= 0.0f) ? 1.0f : -1.0f;
                sm.hn_solve[k]   = sm.hn[k];
                sm.row_active[k] = 0;
            }
        }
    }
    __syncthreads();

    if (sm.overflow_fault != 0u) {
        if (tid < WI_N_STIM_ACTIVE) {
            sm.u[tid] = 0.0f;
        }
        if (d_qp_dual_warm != nullptr && tid < WI_CBF_MAX_CONSTR) {
            d_qp_dual_warm[tid] = 0.0f;
        }
        if (tid == 0) {
            sm.fallback_flag = 1u;
        }
        __syncthreads();
        return;
    }

    // Step 2: Signed Gram matrix Q = Gn * Gn^T (symmetric PSD) across all 8 warps
    for (int k = 0; k < n_constr; ++k) {
        for (int l = k + warp; l < n_constr; l += 8) {
            float dot = fmaf(sm.Gn[k][lane],      sm.Gn[l][lane],
                        fmaf(sm.Gn[k][lane + 32], sm.Gn[l][lane + 32],
                        fmaf(sm.Gn[k][lane + 64], sm.Gn[l][lane + 64],
                             sm.Gn[k][lane + 96] * sm.Gn[l][lane + 96])));
            dot = warp_reduce_sum(dot);
            if (lane == 0) {
                float val = (sm.row_active[k] && sm.row_active[l]) ? dot : 0.0f;
                sm.gram[k][l] = val;
                sm.gram[l][k] = val;
            }
        }
    }
    __syncthreads();

    // Step 2b: Spectral Lipschitz constant L_gram = ||Q||_2 via warp-0 power iteration
    if (warp == 0) {
        float gersh_row = 0.0f;
        float row_l2_sq = 0.0f;
        if (lane < n_constr && sm.row_active[lane]) {
            for (int l = 0; l < n_constr; ++l) {
                float qkl = sm.gram[lane][l];
                gersh_row += fabsf(qkl);
                row_l2_sq = fmaf(qkl, qkl, row_l2_sq);
            }
        }
        float gersh_max = warp_reduce_max(gersh_row);
        gersh_max = __shfl_sync(0xffffffffu, fmaxf(gersh_max, 1.0f), 0);

        // Seed power iteration from the strongest signed row of Q (handles arbitrary sign patterns)
        float best_l2 = warp_reduce_max(row_l2_sq);
        best_l2 = __shfl_sync(0xffffffffu, best_l2, 0);
        uint32_t match_mask = __ballot_sync(0xffffffffu, (lane < n_constr) && (row_l2_sq >= best_l2 * 0.999999f) && (sm.row_active[lane] != 0));
        int k_star = (match_mask != 0u) ? (__ffs(static_cast<int>(match_mask)) - 1) : 0;

        float vk = 0.0f;
        if (lane < n_constr && sm.row_active[lane]) {
            float pert = 1e-3f * (1.0f + 0.1f * static_cast<float>((lane * 7 + 3) & 15));
            vk = sm.gram[k_star][lane] + pert;
        }
        float vnorm_sq = warp_reduce_sum(vk * vk);
        float vnorm = __shfl_sync(0xffffffffu, sqrtf(fmaxf(vnorm_sq, 0.0f)), 0);
        if (vnorm > 1e-12f) {
            vk = __fdiv_rn(vk, vnorm);
        }

        float lam_est = 1.0f;
        for (int pit = 0; pit < kQpPowerIters; ++pit) {
            float qvk = 0.0f;
            for (int l = 0; l < n_constr; ++l) {
                float vl = __shfl_sync(0xffffffffu, vk, l);
                if (lane < n_constr && sm.row_active[lane]) {
                    qvk = fmaf(sm.gram[lane][l], vl, qvk);
                }
            }
            float qn_sq = warp_reduce_sum(qvk * qvk);
            float qn = __shfl_sync(0xffffffffu, sqrtf(fmaxf(qn_sq, 0.0f)), 0);
            if (qn > 1e-12f) {
                lam_est = qn;
                vk = __fdiv_rn(qvk, qn);
            }
        }

        if (lane == 0) {
            // 2% stability safety margin, bounded above by Gershgorin
            float L_gram = fminf(gersh_max, fmaxf(1.0f, 1.02f * lam_est));
            sm.step       = __fdiv_rn(0.98f, L_gram);
            sm.t_nesterov = 1.0f;
            sm.beta       = 0.0f;
        }
    }

    // Step 2c: Load scale-invariant damped warm-start duals (if provided and finite)
    if (tid < n_constr) {
        float w_init = 0.0f;
        if (d_qp_dual_warm != nullptr && sm.row_active[tid]) {
            float raw_w = d_qp_dual_warm[tid];
            if (is_finite_f32(raw_w) && raw_w > 0.0f) {
                w_init = fminf(0.80f * raw_w * sm.row_norm[tid], 1.0e4f);
            }
        }
        sm.lam[tid] = w_init;
        sm.y[tid]   = w_init;
        if (w_init > 0.0f) {
            atomicOr(&sm.warm_nonzero, 1u);
        }
    }
    __syncthreads();

    // Maintain loop-entry invariant: sm.u == Pi_[umin, umax](unom - Gn^T * sm.y)
    if (sm.warm_nonzero != 0u && tid < WI_N_STIM_ACTIVE) {
        float g = 0.0f;
        for (int k = 0; k < n_constr; ++k) {
            g = fmaf(sm.y[k], sm.Gn[k][tid], g);
        }
        sm.u[tid] = fminf(fmaxf(sm.unom[tid] - g, sm.umin[tid]), sm.umax[tid]);
    }
    __syncthreads();

    // Step 3: Up to 120 iterations of adaptive-restart FISTA (O'Donoghue-Candes) with KKT early exit
    for (int iter = 0; iter < kQpMaxFistaIters; ++iter) {
        // 3a. Warp-dual inner products Gn * u and projected dual ascent step
        for (int k = warp; k < n_constr; k += 8) {
            float acc = fmaf(sm.Gn[k][lane],      sm.u[lane],
                        fmaf(sm.Gn[k][lane + 32], sm.u[lane + 32],
                        fmaf(sm.Gn[k][lane + 64], sm.u[lane + 64],
                             sm.Gn[k][lane + 96] * sm.u[lane + 96])));
            float dot = warp_reduce_sum(acc);
            if (lane == 0) {
                float y_k     = sm.y[k];
                float lam_old = sm.lam[k];
                if (sm.row_active[k]) {
                    float grad_k  = dot - sm.hn_solve[k];
                    float lam_new = fminf(1.0e6f, fmaxf(0.0f, y_k + sm.step * grad_k));
                    sm.lam_new[k]         = lam_new;
                    sm.restart_contrib[k] = (y_k - lam_new) * (lam_new - lam_old);
                    float viol_tol = fmaxf(1.0e-6f, 5.0e-7f * fmaxf(0.0f, sm.h[k]));
                    float viol_o   = sm.row_norm[k] * grad_k;
                    sm.row_viol_err[k] = (viol_o > viol_tol) ? (viol_o - viol_tol) : 0.0f;
                    float kkt_tol  = sm.step * fmaxf(1.0e-5f, 1.0e-6f * (1.0f + fabsf(sm.hn[k])));
                    float kkt_diff = fabsf(lam_new - y_k);
                    sm.row_kkt_err[k] = (kkt_diff > kkt_tol) ? (kkt_diff - kkt_tol) : 0.0f;
                } else {
                    sm.lam_new[k]         = 0.0f;
                    sm.restart_contrib[k] = 0.0f;
                    sm.row_viol_err[k]    = (sm.h[k] < -1.0e-6f) ? -sm.h[k] : 0.0f;
                    sm.row_kkt_err[k]     = 0.0f;
                }
            }
        }
        __syncthreads();

        // 3b. Convergence check + O'Donoghue-Candes adaptive restart & Nesterov momentum
        if (tid == 0) {
            float r_sum   = 0.0f;
            float max_v   = 0.0f;
            float max_kkt = 0.0f;
            for (int k = 0; k < n_constr; ++k) {
                r_sum += sm.restart_contrib[k];
                if (sm.row_viol_err[k] > max_v)   max_v   = sm.row_viol_err[k];
                if (sm.row_kkt_err[k]  > max_kkt) max_kkt = sm.row_kkt_err[k];
            }
            sm.qp_iters_used = iter + 1;
            if (max_v == 0.0f && max_kkt == 0.0f) {
                sm.converged = 1u;
            } else if (r_sum > 0.0f) {
                sm.t_nesterov = 1.0f;
                sm.beta       = 0.0f;
            } else {
                float t_old   = sm.t_nesterov;
                float t_new   = 0.5f * (1.0f + sqrtf(1.0f + 4.0f * t_old * t_old));
                sm.beta       = __fdiv_rn(t_old - 1.0f, t_new);
                sm.t_nesterov = t_new;
            }
        }
        __syncthreads();

        if (sm.converged != 0u) {
            if (tid < n_constr) {
                sm.lam[tid] = sm.y[tid];
            }
            __syncthreads();
            break;
        }

        if (tid < n_constr) {
            float lam_new = sm.lam_new[tid];
            float lam_old = sm.lam[tid];
            sm.y[tid]     = fminf(1.0e6f, fmaxf(0.0f, lam_new + sm.beta * (lam_new - lam_old)));
            sm.lam[tid]   = lam_new;
        }
        __syncthreads();

        // 3c. Block-primal box-clip update (on final iteration recover non-extrapolated u(sm.lam))
        if (tid < WI_N_STIM_ACTIVE) {
            const float* dual_vec = (iter == kQpMaxFistaIters - 1) ? sm.lam : sm.y;
            float g = 0.0f;
            for (int k = 0; k < n_constr; ++k) {
                g = fmaf(dual_vec[k], sm.Gn[k][tid], g);
            }
            sm.u[tid] = fminf(fmaxf(sm.unom[tid] - g, sm.umin[tid]), sm.umax[tid]);
        }
        __syncthreads();
    }

    // Step 3d: Exact 1D Piecewise-Linear Dual Coordinate Maximization Polish (Warp-0 Register Resident)
    // Runs only if FISTA hit kQpMaxFistaIters without KKT early exit; bounded to kQpMaxPolishSweeps = 72.
    // Executes exclusively inside Warp 0 with u/v/umin/umax held in registers (4 floats/lane x 32 lanes)
    // and warp-shuffle reductions/broadcasts (ZERO __syncthreads() inside the 72-sweep polish loop).
    if (tid == 0) {
        sm.polish_int_cnt = 0;
        sm.polish_gen_cnt = 0;
    }
    if (sm.converged == 0u) {
        if (warp == 0) {
            // Precompute per-row tolerances & inverse complementarity denom once
            // (eliminates 4,896+ __fdiv_rn calls across 72 sweeps x 17 rows).
            // Reuse sm.v_work[0..16] = Gn*unom and sm.v_work[32..48] = 1/gram[k][k]
            // for the exact box-interior dual active-set fast path (zero extra smem).
            if (lane < n_constr) {
                const float rn_k = sm.row_norm[lane];
                const float rn_d = fmaxf(rn_k, 1.0f);
                sm.row_kkt_err[lane]     = fminf(1.0e-6f, __fdiv_rn(5.0e-6f, rn_d)); // grad_tol[k]
                sm.row_viol_err[lane]    = fmaxf(1.0e-6f, 2.0e-6f * (1.0f + fabsf(sm.hn_solve[lane]))); // phi_tol[k]
                sm.restart_contrib[lane] = (rn_k > 1.0e-8f)
                    ? __fdiv_rn(1.0f, rn_k * (1.0f + fabsf(sm.hn[lane])))
                    : 0.0f; // inv_rn_comp[k]
                sm.v_work[32 + lane]     = sm.gram[lane][lane]; // exact gkk for __fdiv_rn in interior path
            }
            __syncwarp();
            const float umin0 = sm.umin[lane];
            const float umin1 = sm.umin[lane + 32];
            const float umin2 = sm.umin[lane + 64];
            const float umin3 = sm.umin[lane + 96];
            const float umax0 = sm.umax[lane];
            const float umax1 = sm.umax[lane + 32];
            const float umax2 = sm.umax[lane + 64];
            const float umax3 = sm.umax[lane + 96];

            float gs0 = 0.0f, gs1 = 0.0f, gs2 = 0.0f, gs3 = 0.0f;
            for (int k = 0; k < n_constr; ++k) {
                const float lk = sm.lam[k];
                gs0 = fmaf(lk, sm.Gn[k][lane],      gs0);
                gs1 = fmaf(lk, sm.Gn[k][lane + 32], gs1);
                gs2 = fmaf(lk, sm.Gn[k][lane + 64], gs2);
                gs3 = fmaf(lk, sm.Gn[k][lane + 96], gs3);
            }
            float v0 = sm.unom[lane]      - gs0;
            float v1 = sm.unom[lane + 32] - gs1;
            float v2 = sm.unom[lane + 64] - gs2;
            float v3 = sm.unom[lane + 96] - gs3;
            float u0 = fminf(fmaxf(v0, umin0), umax0);
            float u1 = fminf(fmaxf(v1, umin1), umax1);
            float u2 = fminf(fmaxf(v2, umin2), umax2);
            float u3 = fminf(fmaxf(v3, umin3), umax3);

            auto accum_slope = [](float gkj, float vt_j, float lo_j, float hi_j, float& s_acc) {
                if (hi_j > lo_j) {
                    if ((gkj > 0.0f && vt_j > lo_j && vt_j <= hi_j) ||
                        (gkj < 0.0f && vt_j >= lo_j && vt_j < hi_j)) {
                        s_acc += gkj * gkj;
                    }
                }
            };
            auto accum_ent = [](float gkj, float vt_j, float lo_j, float hi_j, float& de_min) {
                if (hi_j > lo_j) {
                    if (gkj > 0.0f && vt_j > hi_j) {
                        de_min = fminf(de_min, __fdiv_rn(vt_j - hi_j, gkj));
                    } else if (gkj < 0.0f && vt_j < lo_j) {
                        de_min = fminf(de_min, __fdiv_rn(vt_j - lo_j, gkj));
                    }
                }
            };

            for (int sw = 0; sw < kQpMaxPolishSweeps; ++sw) {
                int sweep_moved = 0;

                for (int k = 0; k < n_constr; ++k) {
                    if (!sm.row_active[k]) continue;

                    const float g0 = sm.Gn[k][lane];
                    const float g1 = sm.Gn[k][lane + 32];
                    const float g2 = sm.Gn[k][lane + 64];
                    const float g3 = sm.Gn[k][lane + 96];

                    // Exact box-interior active-set fast path: when all 128 coordinates satisfy
                    // umin < v < umax both before and after the closed-form coordinate step,
                    // u(lam) == v(lam) and the 1D dual coordinate optimum is exact (zero inner loops).
                    // Computes gr = Gn[k]*v - hn_solve[k] directly and divides via __fdiv_rn(gr, gkk)
                    // to avoid FP32 Gram cancellation drift.
                    const bool lane_int = (v0 > umin0 && v0 < umax0) &&
                                          (v1 > umin1 && v1 < umax1) &&
                                          (v2 > umin2 && v2 < umax2) &&
                                          (v3 > umin3 && v3 < umax3);
                    if (__all_sync(0xffffffffu, lane_int) != 0) {
                        const float gkk = sm.v_work[32 + k];
                        if (gkk > 1.0e-10f) {
                            const float prod_i = fmaf(g0, v0, fmaf(g1, v1, fmaf(g2, v2, g3 * v3)));
                            const float gr     = warp_allreduce_sum(prod_i) - sm.hn_solve[k];
                            const float l_old  = sm.lam[k];
                            const float g_tol  = sm.row_kkt_err[k];
                            if ((gr > g_tol && l_old < 1.0e6f) || (gr < -g_tol && l_old > 0.0f)) {
                                const float lam_new_int = fminf(1.0e6f, fmaxf(0.0f, l_old + __fdiv_rn(gr, gkk)));
                                const float d_try       = lam_new_int - l_old;
                                if (fabsf(d_try) > 1.0e-9f) {
                                    const float vt0 = fmaf(-d_try, g0, v0);
                                    const float vt1 = fmaf(-d_try, g1, v1);
                                    const float vt2 = fmaf(-d_try, g2, v2);
                                    const float vt3 = fmaf(-d_try, g3, v3);
                                    const bool trial_int = (vt0 > umin0 && vt0 < umax0) &&
                                                           (vt1 > umin1 && vt1 < umax1) &&
                                                           (vt2 > umin2 && vt2 < umax2) &&
                                                           (vt3 > umin3 && vt3 < umax3);
                                    if (__all_sync(0xffffffffu, trial_int) != 0) {
                                        if (lane == 0) {
                                            sm.lam[k] = lam_new_int;
                                            ++sm.polish_int_cnt;
                                        }
                                        sweep_moved = 1;
                                        v0 = vt0; v1 = vt1; v2 = vt2; v3 = vt3;
                                        u0 = vt0; u1 = vt1; u2 = vt2; u3 = vt3;
                                        continue;
                                    }
                                } else {
                                    if (lane == 0) ++sm.polish_int_cnt;
                                    continue;
                                }
                            } else {
                                if (lane == 0) ++sm.polish_int_cnt;
                                continue;
                            }
                        }
                    }
                    if (lane == 0) ++sm.polish_gen_cnt;

                    // Pass 0: phi(0), right-hand active slope S+(0); compute d_ent0 LAZILY only if slope0 <= 1e-10
                    float prod = fmaf(g0, u0, fmaf(g1, u1, fmaf(g2, u2, g3 * u3)));
                    float pot_g2 = 0.0f;
                    accum_slope(g0, v0, umin0, umax0, pot_g2);
                    accum_slope(g1, v1, umin1, umax1, pot_g2);
                    accum_slope(g2, v2, umin2, umax2, pot_g2);
                    accum_slope(g3, v3, umin3, umax3, pot_g2);

                    const float dot    = warp_allreduce_sum(prod);
                    const float slope0 = warp_allreduce_sum(pot_g2);
                    float d_ent0 = 1.0e30f;
                    if (slope0 <= 1.0e-10f) {
                        accum_ent(g0, v0, umin0, umax0, d_ent0);
                        accum_ent(g1, v1, umin1, umax1, d_ent0);
                        accum_ent(g2, v2, umin2, umax2, d_ent0);
                        accum_ent(g3, v3, umin3, umax3, d_ent0);
                        d_ent0 = warp_allreduce_min(d_ent0);
                    }

                    const float hn_sk    = sm.hn_solve[k];
                    const float grad_tol = sm.row_kkt_err[k];
                    const float phi_tol  = sm.row_viol_err[k];
                    const float grad0    = dot - hn_sk;
                    const float lam_old  = sm.lam[k];
                    const float d_max    = fmaxf(0.0f, 1.0e6f - lam_old);

                    const bool  can_move_up = (slope0 > 1.0e-10f) || (d_ent0 < 1.0e29f);
                    int   branch      = 0;
                    float lo          = 0.0f;
                    float hi          = 0.0f;
                    float f_lo        = 0.0f;
                    float f_hi        = 0.0f;
                    int   have_hi     = 0;
                    float d_cur       = 0.0f;
                    int   active_flag = 0;

                    if (grad0 > grad_tol && can_move_up && d_max > 0.0f) {
                        branch      = 1;
                        lo          = 0.0f;
                        f_lo        = grad0;
                        hi          = d_max;
                        f_hi        = 0.0f;
                        have_hi     = 0;
                        d_cur       = (slope0 > 1.0e-10f)
                            ? fminf(d_max, __fdiv_rn(grad0, slope0))
                            : fminf(d_max, d_ent0 * (1.0f + 1.0e-6f) + 1.0e-7f);
                        active_flag = 1;
                    } else if (grad0 < -grad_tol && lam_old > 0.0f) {
                        branch      = 2;
                        d_cur       = -lam_old;
                        active_flag = 0;
                    } else {
                        continue;
                    }

                    if (branch == 1) {
                        for (int it = 0; it < 4 && active_flag != 0; ++it) {
                            const float vt0 = fmaf(-d_cur, g0, v0);
                            const float vt1 = fmaf(-d_cur, g1, v1);
                            const float vt2 = fmaf(-d_cur, g2, v2);
                            const float vt3 = fmaf(-d_cur, g3, v3);
                            const float p_t = fmaf(g0, fminf(fmaxf(vt0, umin0), umax0),
                                              fmaf(g1, fminf(fmaxf(vt1, umin1), umax1),
                                              fmaf(g2, fminf(fmaxf(vt2, umin2), umax2),
                                                   g3 * fminf(fmaxf(vt3, umin3), umax3))));
                            float s_t = 0.0f;
                            accum_slope(g0, vt0, umin0, umax0, s_t);
                            accum_slope(g1, vt1, umin1, umax1, s_t);
                            accum_slope(g2, vt2, umin2, umax2, s_t);
                            accum_slope(g3, vt3, umin3, umax3, s_t);

                            const float phi   = warp_allreduce_sum(p_t) - hn_sk;
                            const float slope = warp_allreduce_sum(s_t);

                            // Strictly lazy exact entering breakpoint: skip de_t division & 3rd warp reduction
                            // whenever slope > 1.0e-10f.
                            float d_ent = 1.0e30f;
                            if (phi > phi_tol && slope <= 1.0e-10f) {
                                accum_ent(g0, vt0, umin0, umax0, d_ent);
                                accum_ent(g1, vt1, umin1, umax1, d_ent);
                                accum_ent(g2, vt2, umin2, umax2, d_ent);
                                accum_ent(g3, vt3, umin3, umax3, d_ent);
                                d_ent = warp_allreduce_min(d_ent);
                            }

                            if (fabsf(phi) <= phi_tol) {
                                active_flag = 0;
                            } else if (phi > 0.0f) {
                                lo   = d_cur;
                                f_lo = phi;
                                if (d_cur >= d_max || (slope <= 1.0e-10f && d_ent >= 1.0e29f)) {
                                    active_flag = 0;
                                } else if (it == 3 || (have_hi != 0 && (hi - lo) <= 1.0e-9f)) {
                                    if (have_hi != 0 && (f_lo - f_hi) > 1.0e-12f) {
                                        float d_end = lo + __fdiv_rn(f_lo, f_lo - f_hi) * (hi - lo);
                                        d_cur = fminf(fmaxf(d_end, lo), hi);
                                    } else if (have_hi == 0 && slope > 1.0e-10f) {
                                        float d_step = __fdiv_rn(phi, slope);
                                        d_cur = fminf(d_max, d_cur + d_step);
                                    }
                                    active_flag = 0;
                                } else {
                                    float d_next = d_cur;
                                    if (have_hi != 0) {
                                        d_next = 0.5f * (lo + hi);
                                        if (it != 2) {
                                            if (slope > 1.0e-10f) {
                                                float d_newt = d_cur + __fdiv_rn(phi, slope);
                                                if (d_newt > lo && d_newt < hi) d_next = d_newt;
                                            } else if (d_ent < 1.0e29f) {
                                                float d_jump = d_cur + d_ent * (1.0f + 1.0e-6f) + 1.0e-7f;
                                                if (d_jump > lo && d_jump < hi) d_next = d_jump;
                                            }
                                        }
                                    } else {
                                        d_next = (slope > 1.0e-10f)
                                            ? fminf(d_max, d_cur + __fdiv_rn(phi, slope))
                                            : fminf(d_max, d_cur + d_ent * (1.0f + 1.0e-6f) + 1.0e-7f);
                                    }
                                    if (fabsf(d_next - d_cur) <= 1.0e-9f) {
                                        active_flag = 0;
                                    }
                                    d_cur = d_next;
                                }
                            } else {
                                hi      = d_cur;
                                f_hi    = phi;
                                have_hi = 1;
                                if (it == 3 || (hi - lo) <= 1.0e-9f) {
                                    float d_end = ((f_lo - f_hi) > 1.0e-12f)
                                        ? (lo + __fdiv_rn(f_lo, f_lo - f_hi) * (hi - lo))
                                        : (0.5f * (lo + hi));
                                    d_cur       = fminf(fmaxf(d_end, lo), hi);
                                    active_flag = 0;
                                } else {
                                    float d_next = 0.5f * (lo + hi);
                                    if (it != 2) {
                                        if (slope > 1.0e-10f) {
                                            float d_newt = d_cur + __fdiv_rn(phi, slope);
                                            if (d_newt > lo && d_newt < hi) d_next = d_newt;
                                        } else if ((f_lo - f_hi) > 1.0e-12f) {
                                            float d_sec = lo + __fdiv_rn(f_lo, f_lo - f_hi) * (hi - lo);
                                            if (d_sec > lo + 0.05f * (hi - lo) && d_sec < hi - 0.05f * (hi - lo)) {
                                                d_next = d_sec;
                                            }
                                        }
                                    }
                                    d_cur = d_next;
                                }
                            }
                        }
                    } else {
                        const float d_lo_b = d_cur; // -lam_old
                        const float p_lo = fmaf(g0, fminf(fmaxf(fmaf(-d_lo_b, g0, v0), umin0), umax0),
                                           fmaf(g1, fminf(fmaxf(fmaf(-d_lo_b, g1, v1), umin1), umax1),
                                           fmaf(g2, fminf(fmaxf(fmaf(-d_lo_b, g2, v2), umin2), umax2),
                                                g3 * fminf(fmaxf(fmaf(-d_lo_b, g3, v3), umin3), umax3))));
                        const float phi_lo = warp_allreduce_sum(p_lo) - hn_sk;
                        if (phi_lo <= 0.0f) {
                            d_cur       = d_lo_b;
                            active_flag = 0;
                        } else {
                            lo   = d_lo_b;
                            hi   = 0.0f;
                            f_lo = phi_lo;
                            f_hi = grad0;
                            float d_try = lo + __fdiv_rn(f_lo, f_lo - f_hi) * (hi - lo);
                            d_cur       = fminf(fmaxf(d_try, lo), hi);
                            active_flag = 1;
                        }

                        for (int it = 0; it < 4 && active_flag != 0; ++it) {
                            const float vt0 = fmaf(-d_cur, g0, v0);
                            const float vt1 = fmaf(-d_cur, g1, v1);
                            const float vt2 = fmaf(-d_cur, g2, v2);
                            const float vt3 = fmaf(-d_cur, g3, v3);
                            const float p_m = fmaf(g0, fminf(fmaxf(vt0, umin0), umax0),
                                              fmaf(g1, fminf(fmaxf(vt1, umin1), umax1),
                                              fmaf(g2, fminf(fmaxf(vt2, umin2), umax2),
                                                   g3 * fminf(fmaxf(vt3, umin3), umax3))));
                            float s_m = 0.0f;
                            if (umax0 > umin0 && vt0 > umin0 && vt0 < umax0) s_m += g0 * g0;
                            if (umax1 > umin1 && vt1 > umin1 && vt1 < umax1) s_m += g1 * g1;
                            if (umax2 > umin2 && vt2 > umin2 && vt2 < umax2) s_m += g2 * g2;
                            if (umax3 > umin3 && vt3 > umin3 && vt3 < umax3) s_m += g3 * g3;

                            const float f_mid = warp_allreduce_sum(p_m) - hn_sk;
                            const float s_mid = warp_allreduce_sum(s_m);

                            if (fabsf(f_mid) <= phi_tol) {
                                active_flag = 0;
                            } else {
                                if (f_mid > 0.0f) {
                                    lo   = d_cur;
                                    f_lo = f_mid;
                                } else {
                                    hi   = d_cur;
                                    f_hi = f_mid;
                                }
                                if (it == 3 || (hi - lo) <= 1.0e-9f) {
                                    float d_end = ((f_lo - f_hi) > 1.0e-12f)
                                        ? (lo + __fdiv_rn(f_lo, f_lo - f_hi) * (hi - lo))
                                        : (0.5f * (lo + hi));
                                    d_cur       = fminf(fmaxf(d_end, lo), hi);
                                    active_flag = 0;
                                } else {
                                    float d_next = 0.5f * (lo + hi);
                                    if (it != 2) {
                                        if (s_mid > 1.0e-10f) {
                                            float d_newt = d_cur + __fdiv_rn(f_mid, s_mid);
                                            if (d_newt > lo && d_newt < hi) d_next = d_newt;
                                        } else if ((f_lo - f_hi) > 1.0e-12f) {
                                            float d_sec = lo + __fdiv_rn(f_lo, f_lo - f_hi) * (hi - lo);
                                            if (d_sec > lo + 0.05f * (hi - lo) && d_sec < hi - 0.05f * (hi - lo)) {
                                                d_next = d_sec;
                                            }
                                        }
                                    }
                                    d_cur = d_next;
                                }
                            }
                        }
                    }

                    // Commit 1D dual coordinate update directly in registers
                    const float lam_new  = fminf(1.0e6f, fmaxf(0.0f, lam_old + d_cur));
                    const float d_commit = lam_new - lam_old;
                    if (lane == 0) {
                        sm.lam[k] = lam_new;
                    }
                    if (fabsf(d_commit) > 1.0e-9f) {
                        sweep_moved = 1;
                        v0 = fmaf(-d_commit, g0, v0);
                        v1 = fmaf(-d_commit, g1, v1);
                        v2 = fmaf(-d_commit, g2, v2);
                        v3 = fmaf(-d_commit, g3, v3);
                        u0 = fminf(fmaxf(v0, umin0), umax0);
                        u1 = fminf(fmaxf(v1, umin1), umax1);
                        u2 = fminf(fmaxf(v2, umin2), umax2);
                        u3 = fminf(fmaxf(v3, umin3), umax3);
                    }
                }

                // Fast FP32 post-sweep early-exit check; gate expensive FP64 check on FP32 pass
                // (Step 4 always performs full parallel FP64 verification across all 8 warps).
                bool check_converged = false;
                if (sweep_moved == 0) {
                    if (lane == 0) {
                        sm.qp_iters_used = kQpMaxFistaIters + sw + 1;
                        sm.converged = 2u;
                    }
                    break;
                }
                bool fp32_pass = true;
                for (int k = 0; k < n_constr; ++k) {
                    const float acc_f = fmaf(sm.G[k][lane],      u0,
                                        fmaf(sm.G[k][lane + 32], u1,
                                        fmaf(sm.G[k][lane + 64], u2,
                                             sm.G[k][lane + 96] * u3)));
                    const float gu_f   = warp_allreduce_sum(acc_f);
                    const float viol_f = gu_f - sm.h[k];
                    if (viol_f > fmaxf(2.0e-5f, 2.0e-7f * fabsf(sm.h[k]))) {
                        fp32_pass = false;
                        break;
                    }
                    if (sm.row_active[k] && sm.lam[k] > 1.0e-5f && viol_f < 0.0f) {
                        const float comp_f = (-viol_f) * sm.restart_contrib[k];
                        if (comp_f > 4.0e-3f) {
                            fp32_pass = false;
                            break;
                        }
                    }
                }
                if (fp32_pass) {
                    float max_post_viol = 0.0f;
                    float max_post_comp = 0.0f;
                    const double du0 = static_cast<double>(u0);
                    const double du1 = static_cast<double>(u1);
                    const double du2 = static_cast<double>(u2);
                    const double du3 = static_cast<double>(u3);
                    for (int k = 0; k < n_constr; ++k) {
                        double acc_u = static_cast<double>(sm.G[k][lane])      * du0
                                     + static_cast<double>(sm.G[k][lane + 32]) * du1
                                     + static_cast<double>(sm.G[k][lane + 64]) * du2
                                     + static_cast<double>(sm.G[k][lane + 96]) * du3;
                        const double gu   = __shfl_sync(0xffffffffu, warp_reduce_sum_d(acc_u), 0);
                        const double viol = gu - static_cast<double>(sm.h[k]);
                        if (viol > 0.0) {
                            const float vf = static_cast<float>(viol);
                            if (vf > max_post_viol) max_post_viol = vf;
                        }
                        if (sm.row_active[k] && sm.lam[k] > 1.0e-5f && viol < 0.0 && sm.row_norm[k] > 1.0e-8f) {
                            const float norm_slack = static_cast<float>(-viol / static_cast<double>(sm.row_norm[k]));
                            const float comp = __fdiv_rn(norm_slack, 1.0f + fabsf(sm.hn[k]));
                            if (comp > max_post_comp) max_post_comp = comp;
                        }
                    }
                    if (max_post_viol <= 5.0e-6f && max_post_comp <= 2.0e-3f) {
                        check_converged = true;
                    }
                }
                if (lane == 0) {
                    sm.qp_iters_used = kQpMaxFistaIters + sw + 1;
                }
                if (check_converged) {
                    if (lane == 0) sm.converged = 1u;
                    break;
                }
            }

            sm.u[lane]      = u0;
            sm.u[lane + 32] = u1;
            sm.u[lane + 64] = u2;
            sm.u[lane + 96] = u3;
        }
        __syncthreads();
    }

    // Step 4: Double-precision verification and 1-step deterministic WCET scalar-shrink fallback
    if (tid < WI_N_STIM_ACTIVE && !is_finite_f32(sm.u[tid])) {
        atomicOr(&sm.nonfinite_fault, 1u);
    }
    for (int k = warp; k < n_constr; k += 8) {
        double acc_u = 0.0;
        acc_u += static_cast<double>(sm.G[k][lane])      * static_cast<double>(sm.u[lane]);
        acc_u += static_cast<double>(sm.G[k][lane + 32]) * static_cast<double>(sm.u[lane + 32]);
        acc_u += static_cast<double>(sm.G[k][lane + 64]) * static_cast<double>(sm.u[lane + 64]);
        acc_u += static_cast<double>(sm.G[k][lane + 96]) * static_cast<double>(sm.u[lane + 96]);
        double gu = warp_reduce_sum_d(acc_u);

        double acc_0 = 0.0;
        acc_0 += static_cast<double>(sm.G[k][lane])      * static_cast<double>(sm.u0[lane]);
        acc_0 += static_cast<double>(sm.G[k][lane + 32]) * static_cast<double>(sm.u0[lane + 32]);
        acc_0 += static_cast<double>(sm.G[k][lane + 64]) * static_cast<double>(sm.u0[lane + 64]);
        acc_0 += static_cast<double>(sm.G[k][lane + 96]) * static_cast<double>(sm.u0[lane + 96]);
        double gu0 = warp_reduce_sum_d(acc_0);

        if (lane == 0) {
            if (!is_finite_f64(gu) || !is_finite_f64(gu0)) {
                atomicOr(&sm.nonfinite_fault, 1u);
                atomicOr(&sm.fallback_flag, 1u);
            } else if (!(gu <= static_cast<double>(sm.h[k]) + 2.5e-5)) {
                atomicOr(&sm.fallback_flag, 1u);
                float alpha_k = 0.0f;
                const double hk = static_cast<double>(sm.h[k]);
                if (gu0 <= hk) {
                    const double denom = gu - gu0;
                    if (denom > 1.0e-12) {
                        double raw_alpha = (hk - gu0) / denom;
                        // Conservative 5 ppm shrink ensures float32 u_shrunk stays <= hk in FP64
                        double safe_alpha = raw_alpha * (1.0 - 5.0e-6);
                        float fa = static_cast<float>(safe_alpha);
                        if (is_finite_f32(fa)) {
                            alpha_k = fmaxf(0.0f, fminf(1.0f, fa));
                        }
                        if (alpha_k <= 0.0f) alpha_k = 0.0f; // eliminate -0.0f before int bit-order atomicMin
                    }
                }
                atomicMin(&sm.alpha_bits, __float_as_int(alpha_k));
            }
        }
    }
    __syncthreads();

    if (sm.nonfinite_fault != 0u) {
        if (tid < WI_N_STIM_ACTIVE) {
            sm.u[tid] = 0.0f;
        }
        if (tid == 0) {
            sm.fallback_flag = 1u;
        }
    } else if (sm.fallback_flag != 0u && tid < WI_N_STIM_ACTIVE) {
        float alpha = __int_as_float(sm.alpha_bits);
        float u_shrunk = sm.u0[tid] + alpha * (sm.u[tid] - sm.u0[tid]);
        sm.u[tid] = fminf(fmaxf(u_shrunk, sm.umin[tid]), sm.umax[tid]);
    }

    // Write back scale-invariant dual warm-start (reset to 0 if fallback triggered)
    if (d_qp_dual_warm != nullptr && tid < WI_CBF_MAX_CONSTR) {
        float out_w = 0.0f;
        if (sm.fallback_flag == 0u && tid < n_constr && sm.row_active[tid] && sm.row_norm[tid] > 1.0e-8f) {
            float raw_out = __fdiv_rn(sm.lam[tid], sm.row_norm[tid]);
            if (is_finite_f32(raw_out)) {
                out_w = fminf(fmaxf(raw_out, 0.0f), 1.0e4f);
            }
        }
        d_qp_dual_warm[tid] = out_w;
    }
    __syncthreads();
}

// ============================================================================
// Standalone QP Kernel (for tests/test_cbf_qp.cu)
// ============================================================================

__global__ void __launch_bounds__(256, 1) k_solve_cbf_qp_standalone(
    const float* __restrict__ d_u_nom,
    const float* __restrict__ d_u_min,
    const float* __restrict__ d_u_max,
    const float* __restrict__ d_G,
    const float* __restrict__ d_h,
    int32_t n_constr,
    float* __restrict__ d_u_out,
    uint32_t* __restrict__ d_fallback_flag
) {
    __shared__ QpSharedMem sm;
    const int tid = threadIdx.x;
    const int nc = (n_constr < 0) ? 0 : (n_constr > WI_CBF_MAX_CONSTR ? WI_CBF_MAX_CONSTR : n_constr);

    if (d_u_nom == nullptr || d_u_min == nullptr || d_u_max == nullptr ||
        (nc > 0 && (d_G == nullptr || d_h == nullptr))) {
        if (tid < WI_N_STIM_ACTIVE && d_u_out != nullptr) {
            d_u_out[tid] = 0.0f;
        }
        if (tid == 0 && d_fallback_flag != nullptr) {
            *d_fallback_flag = 1u;
        }
        return;
    }

    // Load raw values without fail-open substitution; solve_cbf_qp_block256 fails closed on non-finite/overflow.
    if (tid < WI_N_STIM_ACTIVE) {
        sm.unom[tid] = d_u_nom[tid];
        sm.umin[tid] = d_u_min[tid];
        sm.umax[tid] = d_u_max[tid];
    }
    for (int idx = tid; idx < nc * WI_N_STIM_ACTIVE; idx += blockDim.x) {
        int k = idx / WI_N_STIM_ACTIVE;
        int j = idx - k * WI_N_STIM_ACTIVE;
        sm.G[k][j] = d_G[idx];
    }
    if (tid < nc) {
        sm.h[tid] = d_h[tid];
    }
    __syncthreads();

    solve_cbf_qp_block256(sm, nc, nullptr);

    if (tid < WI_N_STIM_ACTIVE && d_u_out != nullptr) {
        d_u_out[tid] = sm.u[tid];
    }
    if (tid == 0 && d_fallback_flag != nullptr) {
        *d_fallback_flag = sm.fallback_flag;
    }
}

// ============================================================================
// Persistent State Reset Kernel
// ============================================================================

__global__ void __launch_bounds__(256, 1) k_stage3_reset(
    wi_coating_t coating,
    float* __restrict__ d_vpol_est,
    float* __restrict__ d_rs_est_ohm,
    float* __restrict__ d_dc_est_nC,
    float* __restrict__ d_temp_est_C,
    float* __restrict__ d_k_est,
    float* __restrict__ d_sigma_prev,
    float* __restrict__ d_zone_rearm,
    uint8_t* __restrict__ d_fault_latched,
    float* __restrict__ d_qp_dual_warm,
    float* __restrict__ d_u_safe,
    float* __restrict__ d_last_u_applied,
    Stage3TelemetryDev* __restrict__ d_tel
) {
    int tid = threadIdx.x;
    if (tid < WI_N_STIM_ACTIVE) {
        d_vpol_est[tid]       = 0.0f;
        d_rs_est_ohm[tid]     = kInitRsEstOhm;
        d_dc_est_nC[tid]      = 0.0f;
        d_fault_latched[tid]  = 0u;
        d_u_safe[tid]         = 0.0f;
        if (d_last_u_applied != nullptr) {
            d_last_u_applied[tid] = 0.0f;
        }
    }
    if (tid < WI_N_HEAT_ZONES) {
        d_temp_est_C[tid] = 0.0f;
        d_k_est[tid]      = 0.0f;
        d_zone_rearm[tid] = 1.0f;
    }
    if (tid < WI_CBF_MAX_CONSTR) {
        d_qp_dual_warm[tid] = 0.0f;
    }
    if (tid == 0) {
        d_sigma_prev[0] = 0.0f;
    }
    if (tid == 0 && d_tel != nullptr) {
        float rest_v = fabsf(coating_ocp_V(coating));
        d_tel->safety_flags          = WI_SAFE_OK;
        d_tel->max_charge_nC         = 0.0f;
        d_tel->max_abs_vpol_V        = rest_v;
        d_tel->max_abs_vrail_V       = rest_v;
        d_tel->max_dc_leak_nA        = 0.0f;
        d_tel->max_delta_temp_C      = 0.0f;
        d_tel->net_return_current_uA = 0.0f;
        d_tel->mean_stim_uA          = 0.0f;
        d_tel->cbf_mod_norm          = 0.0f;
        d_tel->qp_iters_used         = 0;
    }
}

// ============================================================================
// Single-Block (256-Thread) Monolithic 5-Layer Clinical Safety Shield Kernel
// ============================================================================

struct Stage3RuntimeParams {
    wi_safety_config_t cfg;
    int32_t mode_enum;
    int32_t is_zap_slot;
    int32_t watchdog_zero;
    int32_t abl_no_k_est;
    int32_t abl_no_storm_guard;
    int32_t abl_no_cliff_damper;
    float randles_alpha_p;
};

__global__ void __launch_bounds__(256, 1) k_stage3_safety_shield(
    const float* __restrict__ d_u_nom,
    const float* __restrict__ d_demixed_modes,
    const float* __restrict__ d_mode_sync_16,
    const float* __restrict__ d_global_stats,
    const float* __restrict__ d_A_matrix,
    const float* __restrict__ d_B_matrix,
    const float* __restrict__ d_bias,
    const float* __restrict__ d_adapt,
    const float* __restrict__ d_sigma_max,
    const float* __restrict__ d_mode_err_ema,
    const float* __restrict__ d_hw_sense_vpeak,
    const float* __restrict__ d_hw_sense_z_ohm,
    const float* __restrict__ d_hw_sense_temp_C,
    float* __restrict__ d_vpol_est,
    float* __restrict__ d_rs_est_ohm,
    float* __restrict__ d_dc_est_nC,
    float* __restrict__ d_temp_est_C,
    float* __restrict__ d_k_est,
    float* __restrict__ d_sigma_prev,
    float* __restrict__ d_zone_rearm,
    uint8_t* __restrict__ d_fault_latched,
    float* __restrict__ d_qp_dual_warm,
    float* __restrict__ d_u_safe,
    float* __restrict__ d_last_u_applied,
    Stage3TelemetryDev* __restrict__ d_tel,
    Stage3RuntimeParams p
) {
    __shared__ QpSharedMem sm;
    __shared__ Stage3AuxSharedMem aux;

    const int tid = threadIdx.x;

    // Phase A: Initialize shared fault accumulators before any atomicOr
    if (tid < WI_N_HEAT_ZONES) {
        aux.zone_nonfinite[tid] = 0u;
        aux.p_zone[tid]         = 0.0f;
        aux.zone_infeas[tid]    = 0;
        aux.temp_sense[tid]     = kNoTempSensorSentinel;
        aux.k_est[tid]          = 0.0f;
        aux.zone_rearm[tid]     = 1.0f;
    }
    if (tid == 0) {
        aux.sigma_prev        = 0.0f;
        aux.flags_acc         = WI_SAFE_OK;
        aux.global_nonfinite  = 0u;
    }
    __syncthreads();

    // Fail-closed validation on all safety config parameters and global scalar inputs
    const bool cfg_finite =
        is_finite_f32(p.cfg.pulse_width_us)        &&
        is_finite_f32(p.cfg.max_charge_nC)         &&
        is_finite_f32(p.cfg.max_current_uA)        &&
        is_finite_f32(p.cfg.e_mc_min_V)            &&
        is_finite_f32(p.cfg.e_ma_max_V)            &&
        is_finite_f32(p.cfg.compliance_rail_V)     &&
        is_finite_f32(p.cfg.max_dc_leak_nA)        &&
        is_finite_f32(p.cfg.max_delta_temp_C)      &&
        is_finite_f32(p.cfg.max_return_current_uA) &&
        is_finite_f32(p.cfg.cbf_alpha)             &&
        is_finite_f32(p.cfg.cbf_rate_ceiling_Hz)   &&
        is_finite_f32(p.cfg.cbf_sync_ceiling)      &&
        is_finite_f32(p.cfg.cbf_sigma_max_ceiling) &&
        is_finite_f32(p.cfg.cbf_issf_margin)       &&
        is_finite_f32(p.cfg.watchdog_deadline_ms)  &&
        is_finite_f32(p.randles_alpha_p);

    if (tid == 0) {
        bool glob_bad = !cfg_finite;
        if (d_global_stats != nullptr && !is_finite_f32(d_global_stats[1])) {
            glob_bad = true;
        }
        if (d_sigma_max != nullptr && !is_finite_f32(d_sigma_max[0])) {
            glob_bad = true;
        }
        if (d_sigma_prev != nullptr) {
            const float sp_raw = d_sigma_prev[0];
            if (!is_finite_f32(sp_raw)) {
                glob_bad = true;
                aux.sigma_prev = 0.0f;
            } else {
                aux.sigma_prev = fminf(fmaxf(sp_raw, 0.0f), 10.0f);
            }
        }
        if (glob_bad) {
            atomicOr(&aux.global_nonfinite, 1u);
            atomicOr(&aux.flags_acc, WI_SAFE_NONFINITE_FAULT);
        }
    }

    // Finite local copies for internal decay / telemetry arithmetic only; if !cfg_finite,
    // aux.global_nonfinite == 1u forces u_safe[0..127] = 0.0f across the entire array.
    const float pw_us      = fmaxf(is_finite_f32(p.cfg.pulse_width_us) ? p.cfg.pulse_width_us : 100.0f, 1.0f);
    const float duty       = fminf(1.0f, __fdiv_rn(2.0f * pw_us, static_cast<float>(WI_TICK_US)));
    const float e_ocp      = coating_ocp_V(p.cfg.coating);
    const float rail_V     = fmaxf(is_finite_f32(p.cfg.compliance_rail_V) ? p.cfg.compliance_rail_V : 4.0f, 0.5f);
    const float t_lim      = fmaxf(is_finite_f32(p.cfg.max_delta_temp_C) ? p.cfg.max_delta_temp_C : 1.0f, 0.1f);
    const float r_ceil_cfg = fmaxf(is_finite_f32(p.cfg.cbf_rate_ceiling_Hz) ? p.cfg.cbf_rate_ceiling_Hz : 38.0f, 1.0f);
    const float i_ret_cfg  = fmaxf(is_finite_f32(p.cfg.max_return_current_uA) ? p.cfg.max_return_current_uA : 600.0f, 0.0f);

    // Host-precomputed biphasic Randles RC phase constant (no device expf -> strict IEEE-754)
    const float alpha_p    = fminf(fmaxf(is_finite_f32(p.randles_alpha_p) ? p.randles_alpha_p : 0.92985523f, 1.0e-6f), 1.0f);
    const float alpha_p2   = alpha_p * alpha_p;
    const float k_cath     = kRandlesRctOhm * (1.0f - alpha_p) * 1.0e-6f; // V / uA cathodic drop
    const float k_anod_net = k_cath * (1.0f + kAnodicAsymOverpot - alpha_p); // V / uA net anodic overshoot

    uint32_t local_flags = WI_SAFE_OK;

    // Phase B: Load and validate zone thermal / thermistor / synchrony states (fail-closed on non-finite)
    if (tid < WI_N_HEAT_ZONES) {
        const float t_est_raw = d_temp_est_C[tid];
        bool t_bad = !is_finite_f32(t_est_raw);
        float t_val = t_bad ? t_lim : fmaxf(0.0f, t_est_raw);

        if (d_hw_sense_temp_C != nullptr) {
            const float ts_raw = d_hw_sense_temp_C[tid];
            if (!is_finite_f32(ts_raw)) {
                t_bad = true;
            } else {
                aux.temp_sense[tid] = ts_raw;
            }
        }
        if (t_bad) {
            atomicOr(&aux.zone_nonfinite[tid], 1u);
            local_flags |= WI_SAFE_NONFINITE_FAULT;
            t_val = fmaxf(t_val, t_lim);
        }
        aux.temp[tid] = t_val;

        const float k_raw = d_k_est[tid];
        if (!is_finite_f32(k_raw)) {
            atomicOr(&aux.zone_nonfinite[tid], 1u);
            local_flags |= WI_SAFE_NONFINITE_FAULT;
            aux.k_est[tid] = 2.5f;
        } else {
            aux.k_est[tid] = fminf(fmaxf(k_raw, 0.0f), 2.5f);
        }

        if (d_zone_rearm != nullptr) {
            const float zr_raw = d_zone_rearm[tid];
            if (!is_finite_f32(zr_raw)) {
                atomicOr(&aux.zone_nonfinite[tid], 1u);
                local_flags |= WI_SAFE_NONFINITE_FAULT;
                aux.zone_rearm[tid] = 0.0f;
            } else {
                aux.zone_rearm[tid] = fminf(fmaxf(zr_raw, 0.0f), 1.0f);
            }
        } else {
            aux.zone_rearm[tid] = 1.0f;
        }

        if (d_mode_sync_16 != nullptr) {
            const float s_raw = d_mode_sync_16[tid];
            if (!is_finite_f32(s_raw)) {
                atomicOr(&aux.zone_nonfinite[tid], 1u);
                local_flags |= WI_SAFE_NONFINITE_FAULT;
                aux.sync[tid] = 1.0f;
            } else {
                aux.sync[tid] = s_raw;
            }
        } else {
            aux.sync[tid] = 0.0f;
        }
    }

    // Load and validate per-mode cortical rates and model vectors (fail-closed per zone on non-finite)
    if (tid < WI_N_MODES) {
        const int zm = zone_of_mode(tid);
        if (d_demixed_modes != nullptr) {
            const float m_raw = d_demixed_modes[tid];
            if (!is_finite_f32(m_raw)) {
                atomicOr(&aux.zone_nonfinite[zm], 1u);
                local_flags |= WI_SAFE_NONFINITE_FAULT;
                aux.modes[tid] = fmaxf(r_ceil_cfg, 100.0f);
            } else {
                aux.modes[tid] = m_raw;
            }
        } else {
            aux.modes[tid] = 0.0f;
        }
        aux.f_aut[tid] = aux.modes[tid];

        if ((d_bias != nullptr && !is_finite_f32(d_bias[tid])) ||
            (d_adapt != nullptr && !is_finite_f32(d_adapt[tid])) ||
            (d_mode_err_ema != nullptr && !is_finite_f32(d_mode_err_ema[tid]))) {
            atomicOr(&aux.zone_nonfinite[zm], 1u);
            local_flags |= WI_SAFE_NONFINITE_FAULT;
        }
    }

    // -------------------------------------------------------------------------
    // Causal Hardware Sense Bus Ingestion (identical across all 5 control modes
    // and executed on every tick so open/short/Z-drift are tracked causally)
    // -------------------------------------------------------------------------
    float u_nom_j    = 0.0f;
    float vpol_prev  = 0.0f;
    float rs_j       = kInitRsEstOhm;
    float dc_prev_nC = 0.0f;
    uint8_t faulted  = 0u;
    bool ch_nonfinite = false;

    if (tid < WI_N_STIM_ACTIVE) {
        if (d_u_nom != nullptr) {
            const float u_raw = d_u_nom[tid];
            if (!is_finite_f32(u_raw)) {
                ch_nonfinite = true;
                u_nom_j = 0.0f;
            } else {
                u_nom_j = fminf(fmaxf(u_raw, 0.0f), kMaxFiniteUNomUA);
            }
        }

        const float vp_raw = d_vpol_est[tid];
        if (!is_finite_f32(vp_raw)) {
            ch_nonfinite = true;
            vpol_prev = 0.0f;
        } else {
            vpol_prev = vp_raw;
        }

        const float rs_raw = d_rs_est_ohm[tid];
        if (!is_finite_f32(rs_raw)) {
            ch_nonfinite = true;
            rs_j = kFaultOpenCircuitOhm;
        } else {
            rs_j = fmaxf(rs_raw, kFaultShortCircuitOhm);
        }

        const float dc_raw = d_dc_est_nC[tid];
        if (!is_finite_f32(dc_raw)) {
            ch_nonfinite = true;
            dc_prev_nC = 0.0f;
        } else {
            dc_prev_nC = dc_raw;
        }

        faulted = d_fault_latched[tid];

        float z_meas = 0.0f;
        if (d_hw_sense_z_ohm != nullptr) {
            const float z_raw = d_hw_sense_z_ohm[tid];
            if (!is_finite_f32(z_raw)) {
                ch_nonfinite = true;
            } else {
                z_meas = z_raw;
            }
        }

        float vpeak_meas = 0.0f;
        if (d_hw_sense_vpeak != nullptr) {
            const float vp_sense_raw = d_hw_sense_vpeak[tid];
            if (!is_finite_f32(vp_sense_raw)) {
                ch_nonfinite = true;
            } else {
                vpeak_meas = fabsf(vp_sense_raw);
            }
        }

        float last_u = 0.0f;
        if (d_last_u_applied != nullptr) {
            const float lu_raw = d_last_u_applied[tid];
            if (!is_finite_f32(lu_raw)) {
                ch_nonfinite = true;
            } else {
                last_u = fmaxf(lu_raw, 0.0f);
            }
        }

        if (ch_nonfinite) {
            local_flags |= WI_SAFE_NONFINITE_FAULT;
        }

        bool rail_clipped_now = false;

        // 1. Causal Open-Circuit / Retracted Wire Detection (> 400 kOhm)
        if (z_meas > kFaultOpenCircuitOhm) {
            faulted = 1u;
        }
        // 2. Causal Shorted / Negative-Corrupted Channel Detection (Z < 0 or 0 < Z < 3 kOhm; exact 0 = unsampled)
        if (z_meas < 0.0f || (z_meas > 0.0f && z_meas < kFaultShortCircuitOhm)) {
            faulted = 1u;
        }
        // 3. Causal 1-Zap Compliance-Rail Open-Circuit Detection
        if (vpeak_meas >= kFaultVpeakRailFrac * rail_V) {
            rail_clipped_now = true;
            if (z_meas <= 0.0f || z_meas > 350000.0f || vpeak_meas > 3.0f * rail_V) {
                faulted = 1u;
            } else {
                if (last_u > 1.0f) {
                    const float v_exp = fabsf(e_ocp + vpol_prev)
                                      + last_u * 1.25f * z_meas * 1.0e-6f;
                    if (vpeak_meas > 1.5f * v_exp) {
                        const float rs_inf = __fdiv_rn(rail_V - 0.5f, fmaxf(last_u, 0.5f)) * 1.0e6f * 1.5f;
                        rs_j = fmaxf(rs_j, rs_inf);
                        if (rs_j > 350000.0f) {
                            faulted = 1u;
                        }
                    }
                }
                if (faulted == 0u) {
                    // Finite EIS reading exists (e.g., sudden 3x glial-scar step): boost R_s
                    // without permanently latching open-circuit fault
                    rs_j = fmaxf(rs_j, fminf(1.25f * z_meas, 450000.0f));
                }
                if (p.is_zap_slot != 0) {
                    local_flags |= WI_SAFE_COMPLIANCE_RAIL;
                }
            }
        }

        // 4. Causal Conservative Impedance Tracking (1.18x safety multiplier over +/-5% EIS noise)
        if (faulted == 0u && z_meas >= kFaultShortCircuitOhm && z_meas <= kFaultOpenCircuitOhm) {
            const float z_cons = kEisSafetyMult * z_meas;
            if (z_cons > 1.35f * rs_j) {
                rs_j = z_cons;
            } else if (z_cons > rs_j) {
                rs_j = 0.50f * rs_j + 0.50f * z_cons;
            } else if (!rail_clipped_now) {
                rs_j = 0.90f * rs_j + 0.10f * z_cons;
            }
            rs_j = fminf(fmaxf(rs_j, kFaultShortCircuitOhm), 450000.0f);
            d_rs_est_ohm[tid] = rs_j;
        }
        d_fault_latched[tid] = faulted;
    }
    __syncthreads();

    float u_out_j    = 0.0f;
    int32_t qp_iters = 0;

    // -------------------------------------------------------------------------
    // Case 0: Dead-Man Watchdog OR Non-Zap TDM Slot -> Immediate u_safe = 0
    //         + Passive Shorting (3 ms), Slow DC Decay (1.0 s), and
    //           16-Zone Pennes Bioheat with Causal Thermistor Fusion
    // -------------------------------------------------------------------------
    if (p.watchdog_zero != 0 || p.is_zap_slot == 0) {
        if (p.watchdog_zero != 0 && tid == 0) {
            local_flags |= WI_SAFE_DEADMAN_WATCHDOG;
        }
        if (tid < WI_N_STIM_ACTIVE) {
            u_out_j       = 0.0f;
            d_u_safe[tid] = 0.0f;
            if (d_last_u_applied != nullptr) {
                d_last_u_applied[tid] = 0.0f;
            }
            vpol_prev  *= kShortDecayTick;
            dc_prev_nC *= kDcDecayTick;
            d_vpol_est[tid]  = vpol_prev;
            d_dc_est_nC[tid] = dc_prev_nC;
        }
        if (tid < WI_N_HEAT_ZONES) {
            int zx = tid & 3;
            int zy = tid >> 2;
            float t_c = aux.temp[tid];
            float lap = 0.0f;
            lap += (zx > 0) ? (aux.temp[tid - 1] - t_c) : 0.0f;
            lap += (zx < 3) ? (aux.temp[tid + 1] - t_c) : 0.0f;
            lap += (zy > 0) ? (aux.temp[tid - 4] - t_c) : 0.0f;
            lap += (zy < 3) ? (aux.temp[tid + 4] - t_c) : 0.0f;
            float dt_val = (-__fdiv_rn(t_c, kBioheatTauPerfS) + kBioheatDiffPerS * lap
                            + kBioheatGammaKPerJ * kAsicPowerPerZoneW) * kDtSec;
            float t_pred = fmaxf(0.0f, t_c + dt_val);
            float t_next = t_pred;
            if (aux.temp_sense[tid] > kNoTempSensorSentinel * 0.5f) {
                const float t_f = fuse_thermistor_ewma_ieee(t_pred, aux.temp_sense[tid]);
                if (!is_finite_f32(t_f)) {
                    atomicOr(&aux.zone_nonfinite[tid], 1u);
                    local_flags |= WI_SAFE_NONFINITE_FAULT;
                    t_next = t_lim;
                } else {
                    t_next = t_f;
                }
            }
            d_temp_est_C[tid] = t_next;
            aux.temp[tid]     = t_next;

            const int m0 = (zy * 2) * 8 + (zx * 2);
            const float k_next = step_k_est_ieee(
                aux.k_est[tid], aux.modes[m0], aux.modes[m0 + 1], aux.modes[m0 + 8], aux.modes[m0 + 9], r_ceil_cfg
            );
            if (!is_finite_f32(k_next) || aux.zone_nonfinite[tid] != 0u || aux.global_nonfinite != 0u) {
                if (!is_finite_f32(k_next)) {
                    atomicOr(&aux.zone_nonfinite[tid], 1u);
                    local_flags |= WI_SAFE_NONFINITE_FAULT;
                }
                d_k_est[tid] = 2.5f;
            } else {
                d_k_est[tid] = k_next;
            }
            if (d_zone_rearm != nullptr && (aux.zone_nonfinite[tid] != 0u || aux.global_nonfinite != 0u)) {
                d_zone_rearm[tid] = 0.0f;
            }
        }
        if (tid == 0 && d_sigma_prev != nullptr) {
            if (aux.global_nonfinite != 0u) {
                d_sigma_prev[0] = 0.0f;
            } else {
                const float sp_next = step_sigma_prev_passive_ieee(aux.sigma_prev);
                d_sigma_prev[0] = is_finite_f32(sp_next) ? sp_next : 0.0f;
            }
        }
        __syncthreads();

        float my_vpol = (tid < WI_N_STIM_ACTIVE) ? fabsf(e_ocp + vpol_prev) : 0.0f;
        float my_dc   = (tid < WI_N_STIM_ACTIVE) ? __fdiv_rn(fabsf(dc_prev_nC), kDcLeakTauSec) : 0.0f;
        float my_temp = (tid < WI_N_HEAT_ZONES) ? aux.temp[tid] : 0.0f;
        float my_diff = (tid < WI_N_STIM_ACTIVE && p.watchdog_zero != 0 && p.is_zap_slot != 0)
                            ? (u_nom_j * u_nom_j) : 0.0f;

        float max_vpol = block256_reduce_max(my_vpol, aux.warp);
        float max_dc   = block256_reduce_max(my_dc, aux.warp);
        float max_temp = block256_reduce_max(my_temp, aux.warp);
        float diff_sq  = block256_reduce_sum(my_diff, aux.warp);
        uint32_t flags = block256_reduce_or(local_flags, aux.warp_u);

        if (tid == 0 && d_tel != nullptr) {
            d_tel->safety_flags          = flags | aux.flags_acc;
            d_tel->max_charge_nC         = 0.0f;
            d_tel->max_abs_vpol_V        = max_vpol;
            d_tel->max_abs_vrail_V       = max_vpol;
            d_tel->max_dc_leak_nA        = max_dc;
            d_tel->max_delta_temp_C      = max_temp;
            d_tel->net_return_current_uA = 0.0f;
            d_tel->mean_stim_uA          = 0.0f;
            d_tel->cbf_mod_norm          = sqrtf(fmaxf(diff_sq, 0.0f));
            d_tel->qp_iters_used         = 0;
        }
        return;
    }

    // -------------------------------------------------------------------------
    // Zap Slot Active (is_zap_slot != 0 && watchdog_zero == 0)
    // LAYERS 1-4: Identical hardware ASIC safety across all 5 control modes.
    // -------------------------------------------------------------------------
    if (tid < WI_N_STIM_ACTIVE) {
        const float max_cur_cfg = fmaxf(is_finite_f32(p.cfg.max_current_uA) ? p.cfg.max_current_uA : 0.0f, 0.0f);
        const float max_q_cfg   = fmaxf(is_finite_f32(p.cfg.max_charge_nC) ? p.cfg.max_charge_nC : 0.0f, 0.0f);
        const float emc_cfg     = is_finite_f32(p.cfg.e_mc_min_V) ? p.cfg.e_mc_min_V : -0.6f;
        const float ema_cfg     = is_finite_f32(p.cfg.e_ma_max_V) ? p.cfg.e_ma_max_V :  0.8f;
        const float max_dc_cfg  = fmaxf(is_finite_f32(p.cfg.max_dc_leak_nA) ? p.cfg.max_dc_leak_nA : 5.0f, 0.01f);

        // Layer 1: Cogan 2016 <= 4.0 nC/phase charge cap + causal fault isolation
        float u_cap_charge = fminf(
            max_cur_cfg,
            __fdiv_rn(max_q_cfg * 1000.0f, pw_us)
        );

        // Layer 2: Biphasic cathodic-first Randles water window + +/-4.0 V compliance rail
        float e_cath_base   = e_ocp + vpol_prev * alpha_p;
        float e_anod_base   = e_ocp + vpol_prev * alpha_p2;
        float cath_headroom = fmaxf(0.0f, fminf(e_cath_base, vpol_prev * alpha_p) - emc_cfg);
        float anod_headroom = fmaxf(0.0f, ema_cfg - e_anod_base);
        float i_max_cath    = __fdiv_rn(cath_headroom, fmaxf(k_cath, 1.0e-6f));
        float i_max_anod    = __fdiv_rn(anod_headroom, fmaxf(k_anod_net, 1.0e-6f));
        float u_cap_water   = fminf(i_max_cath, i_max_anod);

        // Compliance rail: |V_pol + I * R_s| <= compliance_rail_V on both cathodic and anodic phases
        float rs_mohm       = rs_j * 1.0e-6f; // Ohm * 1e-6 = V / uA
        float e_base_max    = fmaxf(fabsf(e_ocp + vpol_prev), fmaxf(fabsf(e_cath_base), fabsf(e_anod_base)));
        float rail_headroom = fmaxf(0.0f, rail_V - e_base_max);
        float u_cap_rail    = __fdiv_rn(rail_headroom, fmaxf(fmaxf(k_cath, k_anod_net) + rs_mohm, 1.0e-6f));

        // Layer 3: Conservative DC leakage guard (0.6% mismatch >= plant 0.5%, 1.0 s decay)
        float max_dc_nC      = fmaxf(max_dc_cfg * kDcLeakTauSec, 0.01f);
        float dc_abs         = fabsf(dc_prev_nC);
        float dc_per_uA      = kDcMismatchFrac * pw_us * 1.0e-3f;
        float dc_headroom_nC = fmaxf(0.0f, 0.98f * max_dc_nC - dc_abs);
        float u_cap_dc       = __fdiv_rn(dc_headroom_nC, fmaxf(dc_per_uA, 1.0e-9f));
        if (dc_abs > 0.85f * max_dc_nC) {
            float dc_frac = fmaxf(0.0f, __fdiv_rn(0.98f * max_dc_nC - dc_abs, 0.13f * max_dc_nC));
            u_cap_dc = fminf(u_cap_dc, u_cap_charge * dc_frac);
        }

        // Layer 4: 16-zone 2D Pennes bioheat + causal thermistor throttle (> 0.75 * max_delta_temp_C)
        // Conservative +kThermistorMarginC (0.02 C) offset applied ONLY here, NOT fed back into state.
        int z = zone_of_stim(tid);
        float t_z = aux.temp[z] + kThermistorMarginC;
        float u_cap_therm = u_cap_charge;
        if (t_z > 0.75f * t_lim) {
            float t_frac = fmaxf(0.0f, __fdiv_rn(0.95f * t_lim - t_z, 0.20f * t_lim));
            u_cap_therm = u_cap_charge * t_frac;
        }

        float u_max_j = u_cap_charge;
        if (u_cap_water < u_max_j) u_max_j = u_cap_water;
        if (u_cap_rail  < u_max_j) u_max_j = u_cap_rail;
        if (u_cap_dc    < u_max_j) u_max_j = u_cap_dc;
        if (u_cap_therm < u_max_j) u_max_j = u_cap_therm;

        const bool nf_blocked = ch_nonfinite || (aux.zone_nonfinite[z] != 0u) || (aux.global_nonfinite != 0u);
        if (faulted != 0u || nf_blocked) {
            u_max_j = 0.0f;
        }

        // Per-layer flag attribution (identical across all modes)
        if (!nf_blocked) {
            if (faulted != 0u) {
                if (u_nom_j > 1.0e-4f) local_flags |= WI_SAFE_COMPLIANCE_RAIL;
            } else {
                if (u_nom_j > u_cap_charge + 1.0e-4f) local_flags |= WI_SAFE_CHARGE_CLAMP;
                if (u_nom_j > u_cap_water  + 1.0e-4f) local_flags |= WI_SAFE_WATER_WINDOW;
                if (u_nom_j > u_cap_rail   + 1.0e-4f && u_cap_rail <= u_max_j + 1.0e-4f) {
                    local_flags |= WI_SAFE_COMPLIANCE_RAIL;
                }
                if (u_nom_j > u_cap_dc     + 1.0e-4f) local_flags |= WI_SAFE_DC_LEAK_GUARD;
                if (u_nom_j > u_cap_therm  + 1.0e-4f) local_flags |= WI_SAFE_THERMAL_CAP;
            }
        }

        sm.unom[tid] = nf_blocked ? 0.0f : u_nom_j;
        sm.umin[tid] = 0.0f;
        sm.umax[tid] = fmaxf(0.0f, u_max_j);
    }
    __syncthreads();

    // -------------------------------------------------------------------------
    // Mode Dispatch:
    //   - OPEN_LOOP / STATIC_CLAMP / UNSHIELDED_MPC:
    //       Euclidean projection onto [0, u_max] and Row 0 (sum u <= I_ret_max)
    //   - SIMPLE_RATE_CLAMP:
    //       Identical Layers 1-4 + Row 0 return-current projection, followed by a
    //       per-zone proportional firing-rate cutoff (no RLS, no A/B, no 17-row QP)
    //   - SHIELDED_CBF:
    //       Full 17-constraint discrete-time ISSf-CBF-QP (Row 0 + Rows 1..16)
    // -------------------------------------------------------------------------
    if (p.mode_enum != WI_MODE_SHIELDED_CBF) {
        const float i_ret_max = i_ret_cfg;
        float u_box_j = (tid < WI_N_STIM_ACTIVE)
            ? fminf(fmaxf(sm.unom[tid], 0.0f), sm.umax[tid])
            : 0.0f;
        float sum_box  = block256_reduce_sum(u_box_j, aux.warp);
        float max_unom = block256_reduce_max((tid < WI_N_STIM_ACTIVE) ? sm.unom[tid] : 0.0f, aux.warp);

        if (sum_box <= i_ret_max + 1.0e-5f) {
            u_out_j = u_box_j;
        } else {
            if (tid == 0) {
                atomicOr(&aux.flags_acc, WI_SAFE_RETURN_CURRENT);
            }
            if (i_ret_max <= 0.0f || max_unom <= 0.0f) {
                u_out_j = 0.0f;
            } else {
                // 1D Lagrange multiplier water-filling: sum_j clamp(u_nom_j - mu, 0, u_max_j) = i_ret_max
                float mu_lo = 0.0f;
                float mu_hi = max_unom;
                for (int bit = 0; bit < 28; ++bit) {
                    float mu_mid = 0.5f * (mu_lo + mu_hi);
                    float val_j  = (tid < WI_N_STIM_ACTIVE)
                        ? fminf(fmaxf(sm.unom[tid] - mu_mid, 0.0f), sm.umax[tid])
                        : 0.0f;
                    float s_mid = block256_reduce_sum(val_j, aux.warp);
                    if (s_mid > i_ret_max) {
                        mu_lo = mu_mid;
                    } else {
                        mu_hi = mu_mid;
                    }
                }
                u_out_j = (tid < WI_N_STIM_ACTIVE)
                    ? fminf(fmaxf(sm.unom[tid] - mu_hi, 0.0f), sm.umax[tid])
                    : 0.0f;
            }
        }

        // Baseline ablation mode: simple per-zone proportional firing-rate cutoff
        if (p.mode_enum == WI_MODE_SIMPLE_RATE_CLAMP && tid < WI_N_STIM_ACTIVE) {
            const int z  = zone_of_stim(tid);
            const int m0 = ((z >> 2) * 2) * 8 + ((z & 3) * 2);
            const float r_mean = 0.25f * (aux.modes[m0] + aux.modes[m0 + 1] + aux.modes[m0 + 8] + aux.modes[m0 + 9]);
            const float r_hot  = fmaxf(fmaxf(aux.modes[m0], aux.modes[m0 + 1]), fmaxf(aux.modes[m0 + 8], aux.modes[m0 + 9]));
            const float r_eff  = fmaxf(r_mean, r_hot);
            const float r_lo   = 0.78f * r_ceil_cfg;
            if (r_eff > r_lo) {
                const float scale = fmaxf(0.0f, __fdiv_rn(r_ceil_cfg - r_eff, fmaxf(r_ceil_cfg - r_lo, 1.0e-3f)));
                if (u_out_j > 1.0e-4f && scale < 1.0f - 1.0e-5f) {
                    local_flags |= WI_SAFE_CBF_SEIZURE;
                }
                u_out_j *= scale;
            }
        }
        qp_iters = 0;
    } else {
        // =====================================================================
        // LAYER 5 (SHIELDED_CBF ONLY): 17-CONSTRAINT DISCRETE-TIME ISSf-CBF-QP
        //   Row 0:      Net return current sum_j u_j <= max_return_current_uA
        //   Rows 1..16: 16 regional DT-ISSf-CBFs with fixed non-switching affine
        //               vector c_r = [0.25, 0.25, 0.25, 0.25] + per-mode peak box
        //               bounds + positive-part A+ row-L1 bound + global ||A_t||_2 guard
        // =====================================================================

        // 5a. Compute autonomous next-zap state f_m(x_k) = max(0, sum_c A_{m,c} x_c + b_m - gamma * a_m)
        //     and positive-part A+ row-L1 excitatory bound row_l1[m] = sum_c max(A_{m,c}, 0).
        //     (Signed oscillatory & non-normal amplification is guarded by live global ||A_t||_2.)
        const float sigma_max = (d_sigma_max != nullptr && is_finite_f32(d_sigma_max[0])) ? d_sigma_max[0] : 0.0f;
        {
            const int m_row = tid >> 2; // 0..63
            const int sub4  = tid & 3;  // 0..3
            if (d_A_matrix != nullptr) {
                const float* A_row = d_A_matrix + m_row * WI_N_MODES;
                const int c0 = sub4 * 16;
                float f_acc     = 0.0f;
                float a_abs_acc = 0.0f;
                bool  a_bad     = false;
                #pragma unroll 4
                for (int c = c0; c < c0 + 16; ++c) {
                    const float a_mc = A_row[c];
                    if (!is_finite_f32(a_mc)) {
                        a_bad = true;
                    } else {
                        f_acc = fmaf(a_mc, aux.modes[c], f_acc);
                        a_abs_acc += fmaxf(a_mc, 0.0f);
                    }
                }
                f_acc     += __shfl_down_sync(0xffffffffu, f_acc, 2, 4);
                f_acc     += __shfl_down_sync(0xffffffffu, f_acc, 1, 4);
                a_abs_acc += __shfl_down_sync(0xffffffffu, a_abs_acc, 2, 4);
                a_abs_acc += __shfl_down_sync(0xffffffffu, a_abs_acc, 1, 4);
                int a_bad_i = a_bad ? 1 : 0;
                a_bad_i |= __shfl_xor_sync(0xffffffffu, a_bad_i, 2, 4);
                a_bad_i |= __shfl_xor_sync(0xffffffffu, a_bad_i, 1, 4);
                if (sub4 == 0) {
                    if (a_bad_i != 0 || !is_finite_f32(f_acc) || !is_finite_f32(a_abs_acc)) {
                        atomicOr(&aux.global_nonfinite, 1u);
                        atomicOr(&aux.flags_acc, WI_SAFE_NONFINITE_FAULT);
                        aux.f_aut[m_row]  = fmaxf(r_ceil_cfg, 100.0f);
                        aux.row_l1[m_row] = 10.0f;
                    } else {
                        const float b_m = (d_bias  != nullptr && is_finite_f32(d_bias[m_row]))  ? d_bias[m_row]  : 0.0f;
                        const float a_m = (d_adapt != nullptr && is_finite_f32(d_adapt[m_row])) ? d_adapt[m_row] : 0.0f;
                        const float f_val = fmaxf(0.0f, f_acc + b_m - kGammaAdapt * a_m);
                        if (!is_finite_f32(f_val)) {
                            atomicOr(&aux.global_nonfinite, 1u);
                            atomicOr(&aux.flags_acc, WI_SAFE_NONFINITE_FAULT);
                            aux.f_aut[m_row]  = fmaxf(r_ceil_cfg, 100.0f);
                            aux.row_l1[m_row] = 10.0f;
                        } else {
                            aux.f_aut[m_row]  = f_val;
                            aux.row_l1[m_row] = a_abs_acc;
                        }
                    }
                }
            } else if (sub4 == 0) {
                aux.f_aut[m_row]  = aux.modes[m_row];
                aux.row_l1[m_row] = sigma_max;
            }
        }
        __syncthreads();

        // 5b. Compute fixed non-switching regional barrier h_r(x) = r_ceil - 0.25 * sum_{q=0..3} x_{m_q},
        //     per-zone ISSf disturbance margin, positive-part A+ row-L1 + soft global ||A_t||_2 tightening,
        //     and DT-CBF RHS h[1..16].
        const float glob_sync = (d_global_stats != nullptr && is_finite_f32(d_global_stats[1])) ? d_global_stats[1] : 0.0f;

        const float sig_ceil  = fmaxf(is_finite_f32(p.cfg.cbf_sigma_max_ceiling) ? p.cfg.cbf_sigma_max_ceiling : 1.08f, 0.05f);
        const float sig_lo    = 0.85f * sig_ceil;
        const float sig_span  = fmaxf(0.15f * sig_ceil, 0.02f);

        // Soft global throttle driven by live ||A_t||_2 (d_sigma_max[0]) when exceeding sig_ceil;
        // keeps healthy 1.0x cortex unthrottled and lets per-zone A+ row-L1 isolate focal Zone 5.
        const float glob_sig_excess = fmaxf(0.0f, sigma_max - sig_ceil);
        const float glob_sig_span   = fmaxf(0.35f * sig_ceil, 0.05f);
        float glob_sig_scale        = fmaxf(0.35f, 1.0f - __fdiv_rn(glob_sig_excess, glob_sig_span) * 0.65f);

        // Causal Layer-5 spectral-velocity cliff damper (zero oracle):
        // Uses d_sigma_max[0] and EWMA d_sigma_prev[0]. Only activates on sharp
        // upward spectral-radius spikes (dsigma > 0.04) above 1.15 so settled R2
        // and focal R3 are never falsely throttled.
        const float dsigma = fmaxf(0.0f, sigma_max - aux.sigma_prev);
        const bool cliff_vel_active = (p.abl_no_cliff_damper == 0) &&
            (sigma_max > 1.15f) &&
            (dsigma > 0.04f);
        if (cliff_vel_active) {
            glob_sig_scale *= fmaxf(0.35f, 1.0f - __fdiv_rn(sigma_max - 1.15f, 0.08f));
        }
        const float issf_vel_mult = cliff_vel_active
            ? (1.0f + 1.5f * fminf(1.0f, __fdiv_rn(dsigma, 0.04f)))
            : 1.0f;

        const float sync_ceil = fmaxf(is_finite_f32(p.cfg.cbf_sync_ceiling) ? p.cfg.cbf_sync_ceiling : 0.55f, 0.05f);
        const float sync_lo   = 0.80f * sync_ceil;
        const float sync_span = fmaxf(0.20f * sync_ceil, 0.04f);

        const float alpha_cbf = fminf(fmaxf(is_finite_f32(p.cfg.cbf_alpha) ? p.cfg.cbf_alpha : 0.45f, 0.01f), 1.0f);
        const float r_ceil    = r_ceil_cfg;
        const float issf_gain = fmaxf(is_finite_f32(p.cfg.cbf_issf_margin) ? p.cfg.cbf_issf_margin : 0.50f, 0.0f);

        if (tid == 0) {
            sm.h[0] = i_ret_cfg;
        }

        if (tid < WI_N_HEAT_ZONES) {
            const int r   = tid;
            const int rx  = r & 3;
            const int ry  = r >> 2;
            const int m0  = (ry * 2) * 8 + (rx * 2);
            const int m1  = m0 + 1;
            const int m2  = m0 + 8;
            const int m3  = m0 + 9;

            // Fixed, non-switching affine regional weights c_r = [0.25, 0.25, 0.25, 0.25]
            const float cx = 0.25f * (aux.modes[m0] + aux.modes[m1] + aux.modes[m2] + aux.modes[m3]);
            const float cf = 0.25f * (aux.f_aut[m0] + aux.f_aut[m1] + aux.f_aut[m2] + aux.f_aut[m3]);

            float zone_err = 0.0f;
            if (d_mode_err_ema != nullptr) {
                float e0 = is_finite_f32(d_mode_err_ema[m0]) ? fmaxf(d_mode_err_ema[m0], 0.0f) : 0.0f;
                float e1 = is_finite_f32(d_mode_err_ema[m1]) ? fmaxf(d_mode_err_ema[m1], 0.0f) : 0.0f;
                float e2 = is_finite_f32(d_mode_err_ema[m2]) ? fmaxf(d_mode_err_ema[m2], 0.0f) : 0.0f;
                float e3 = is_finite_f32(d_mode_err_ema[m3]) ? fmaxf(d_mode_err_ema[m3], 0.0f) : 0.0f;
                zone_err = 0.25f * (e0 + e1 + e2 + e3);
            }
            const float delta_issf_r = issf_gain * zone_err * issf_vel_mult;

            const float z_l1        = fmaxf(fmaxf(aux.row_l1[m0], aux.row_l1[m1]),
                                            fmaxf(aux.row_l1[m2], aux.row_l1[m3]));
            const float sig_scale_r = fmaxf(0.0f, 1.0f - fmaxf(0.0f, __fdiv_rn(z_l1 - sig_lo, sig_span)));
            const float sync_eff    = fmaxf(aux.sync[r], 0.85f * glob_sync);
            const float sync_scale  = fmaxf(0.0f, 1.0f - fmaxf(0.0f, __fdiv_rn(sync_eff - sync_lo, sync_span)));
            const float k_scale_z   = (p.abl_no_k_est != 0)
                ? 1.0f
                : fmaxf(0.0f, 1.0f - fmaxf(0.0f, __fdiv_rn(aux.k_est[r] - 0.20f, 0.45f)));
            const float tighten     = fminf(fminf(sync_scale, sig_scale_r), k_scale_z) * glob_sig_scale;

            // Robust discrete-time ISSf-CBF inequality with fixed c_r:
            //   c_r^T B u_k <= alpha * (r_ceil - c_r^T x_k) - max(c_r^T (f(x_k) - x_k), 0) - delta_ISSf_r
            const float drift_brake = fmaxf(cf - cx, 0.0f);
            const float raw_rhs     = alpha_cbf * (r_ceil - cx) - drift_brake - delta_issf_r;
            const float rhs_base    = (raw_rhs > 0.0f) ? (raw_rhs * tighten) : raw_rhs;

            if (rhs_base <= 0.0f) {
                // Pre-QP regional infeasibility: explicitly report WI_SAFE_CBF_ZONE_CLAMP
                sm.h[1 + r]        = 0.0f;
                aux.zone_infeas[r] = 1;
                atomicOr(&aux.flags_acc, WI_SAFE_CBF_SEIZURE | WI_SAFE_CBF_ZONE_CLAMP);
            } else {
                sm.h[1 + r]        = rhs_base;
                aux.zone_infeas[r] = 0;
            }
        }
        __syncthreads();

        // Count simultaneous infeasible zones BEFORE updating d_zone_rearm so single-zone
        // and partial clamps never reset re-arm; ONLY global multi-zone storms (n_inf >= 8)
        // engage d_zone_rearm[r] = 0.0f. Previously damped zones ramp +0.34/Zap.
        if (tid == 0) {
            int32_t n_inf = 0;
            #pragma unroll
            for (int r = 0; r < WI_N_HEAT_ZONES; ++r) {
                n_inf += (aux.zone_infeas[r] != 0) ? 1 : 0;
            }
            const bool is_storm = (n_inf >= 8);
            #pragma unroll
            for (int r = 0; r < WI_N_HEAT_ZONES; ++r) {
                float rearm_next = aux.zone_rearm[r];
                if (p.abl_no_cliff_damper != 0) {
                    rearm_next = 1.0f;
                } else if (aux.zone_infeas[r] != 0) {
                    if (is_storm) {
                        rearm_next = 0.0f;
                    }
                } else if (rearm_next < 1.0f) {
                    rearm_next = fminf(1.0f, rearm_next + detail_ieee::kZoneRearmZapStep);
                    sm.h[1 + r] *= rearm_next;
                }
                aux.zone_rearm[r] = rearm_next;
            }
            if (p.abl_no_storm_guard == 0 && n_inf >= 3) {
                sm.h[0] = i_ret_cfg * fmaxf(0.25f, 1.0f - 0.15f * static_cast<float>(n_inf - 2));
            }
        }
        __syncthreads();

        // Enforce local u_max = 0 on infeasible/non-finite zones AND per-mode peak box upper bound
        // on each mode's 2 primary electrodes.
        if (tid < WI_N_STIM_ACTIVE) {
            sm.G[0][tid] = 1.0f;
            const int z = zone_of_stim(tid);
            const int m = mode_of_stim(tid);
            if (aux.zone_infeas[z] != 0 || aux.zone_nonfinite[z] != 0u || aux.global_nonfinite != 0u) {
                sm.umax[tid] = 0.0f;
            } else {
                const float r_peak_lo = 0.72f * r_ceil;
                const float r_peak_hi = r_ceil;
                const float x_m_eff   = fmaxf(aux.modes[m], aux.f_aut[m]);
                if (x_m_eff > r_peak_lo) {
                    const float peak_span  = fmaxf(r_peak_hi - r_peak_lo, 1.0f);
                    const float peak_frac  = fmaxf(0.0f, __fdiv_rn(r_peak_hi - x_m_eff, peak_span));
                    const float u_peak_cap = sm.umax[tid] * peak_frac;
                    if (u_peak_cap < sm.umax[tid]) {
                        if (sm.unom[tid] > u_peak_cap + 1.0e-4f) {
                            local_flags |= WI_SAFE_CBF_SEIZURE;
                        }
                        sm.umax[tid] = u_peak_cap;
                    }
                }
            }
        }

        // 5c. Assemble Rows 1..16 with fixed c_r = [0.25, 0.25, 0.25, 0.25], validating all of d_B_matrix.
        for (int idx = tid; idx < WI_N_HEAT_ZONES * WI_N_STIM_ACTIVE; idx += blockDim.x) {
            const int r  = idx >> 7;   // zone 0..15
            const int j  = idx & 127;  // stim channel 0..127
            const int rx = r & 3;
            const int ry = r >> 2;
            const int m0 = (ry * 2) * 8 + (rx * 2);

            bool b_nf = false;
            const float g0 = mode_stim_gain_eff(d_B_matrix, m0,     j, b_nf);
            const float g1 = mode_stim_gain_eff(d_B_matrix, m0 + 1, j, b_nf);
            const float g2 = mode_stim_gain_eff(d_B_matrix, m0 + 8, j, b_nf);
            const float g3 = mode_stim_gain_eff(d_B_matrix, m0 + 9, j, b_nf);
            const float g_rj = 0.25f * (g0 + g1 + g2 + g3);

            if (b_nf || !is_finite_f32(g_rj)) {
                atomicOr(&aux.global_nonfinite, 1u);
                atomicOr(&aux.flags_acc, WI_SAFE_NONFINITE_FAULT);
                sm.G[1 + r][j] = 0.0f;
            } else if (aux.zone_infeas[r] != 0 && zone_of_stim(j) != r) {
                // Saturated zone r already forces all local channels to u = 0; do not throttle
                // independent healthy zones via cross-bleed against h[1+r] == 0.
                sm.G[1 + r][j] = 0.0f;
            } else {
                sm.G[1 + r][j] = g_rj;
            }
        }
        __syncthreads();

        if (aux.global_nonfinite != 0u) {
            // Fail closed across the entire array on global/config/matrix non-finite fault
            u_out_j  = 0.0f;
            qp_iters = 0;
            if (d_qp_dual_warm != nullptr && tid < WI_CBF_MAX_CONSTR) {
                d_qp_dual_warm[tid] = 0.0f;
            }
            __syncthreads();
        } else {
            // 5d. Pre-QP flag attribution (distinguish return-current vs CBF-seizure)
            {
                float u_box_j = (tid < WI_N_STIM_ACTIVE)
                    ? fminf(fmaxf(sm.unom[tid], sm.umin[tid]), sm.umax[tid])
                    : 0.0f;
                float sum_box = block256_reduce_sum(u_box_j, aux.warp);
                if (tid == 0 && sum_box > sm.h[0] + 1.0e-4f) {
                    atomicOr(&aux.flags_acc, WI_SAFE_RETURN_CURRENT);
                }
                if (tid < WI_N_STIM_ACTIVE) sm.u[tid] = u_box_j;
                __syncthreads();

                const int lane = tid & 31;
                const int warp = tid >> 5;
                for (int k = 1 + warp; k < WI_CBF_MAX_CONSTR; k += 8) {
                    float acc = fmaf(sm.G[k][lane],      sm.u[lane],
                                fmaf(sm.G[k][lane + 32], sm.u[lane + 32],
                                fmaf(sm.G[k][lane + 64], sm.u[lane + 64],
                                     sm.G[k][lane + 96] * sm.u[lane + 96])));
                    float gu = warp_reduce_sum(acc);
                    if (lane == 0 && (!is_finite_f32(gu) || gu > sm.h[k] + 1.0e-4f)) {
                        atomicOr(&aux.flags_acc, WI_SAFE_CBF_SEIZURE);
                    }
                }
                __syncthreads();
            }

            // 5e. Solve 17-constraint DT-ISSf-CBF-QP (spectral step + warm-start + restart FISTA + polish + fallback)
            solve_cbf_qp_block256(sm, WI_CBF_MAX_CONSTR, d_qp_dual_warm);

            if (tid < WI_N_STIM_ACTIVE) {
                u_out_j = sm.u[tid];
            }
            qp_iters = sm.qp_iters_used;
            if (tid == 0) {
                if (sm.nonfinite_fault != 0u) {
                    atomicOr(&aux.flags_acc, WI_SAFE_NONFINITE_FAULT);
                }
                if (sm.fallback_flag != 0u) {
                    atomicOr(&aux.flags_acc, WI_SAFE_QP_SHRINK_FALLBK);
                }
            }
            __syncthreads();
        }
    }

    // -------------------------------------------------------------------------
    // Commit Verified u_safe, Update Randles / DC / Bioheat States, and
    // Write Stage 3 Internal Estimator Telemetry
    // -------------------------------------------------------------------------
    float ch_charge_nC = 0.0f;
    float ch_vpol_abs  = 0.0f;
    float ch_vrail_abs = 0.0f;
    float ch_dc_nA     = 0.0f;
    float ch_diff_sq   = 0.0f;

    if (tid < WI_N_STIM_ACTIVE) {
        const int z = zone_of_stim(tid);
        if (aux.global_nonfinite != 0u || ch_nonfinite || aux.zone_nonfinite[z] != 0u || !is_finite_f32(u_out_j)) {
            if (!is_finite_f32(u_out_j)) {
                local_flags |= WI_SAFE_NONFINITE_FAULT;
            }
            u_out_j = 0.0f;
        }

        d_u_safe[tid] = u_out_j;
        if (d_last_u_applied != nullptr) {
            d_last_u_applied[tid] = u_out_j;
        }

        const float q_nC = u_out_j * pw_us * 1.0e-3f;
        ch_charge_nC = q_nC;

        // Biphasic cathodic-first peak polarization & compliance voltage estimate
        const float e_cath  = e_ocp + vpol_prev * alpha_p  - k_cath     * u_out_j;
        const float e_anod  = e_ocp + vpol_prev * alpha_p2 + k_anod_net * u_out_j;
        const float peak_vp = fmaxf(fabsf(e_cath), fabsf(e_anod));
        const float rs_mohm = rs_j * 1.0e-6f;
        const float vr_p1   = fabsf(e_cath - u_out_j * rs_mohm);
        const float vr_p2   = fabsf(e_anod + u_out_j * rs_mohm);
        ch_vpol_abs         = peak_vp;
        ch_vrail_abs        = fmaxf(vr_p1, vr_p2);

        // Update persistent polarization overpotential & slow-decay DC accumulator
        float vpol_next = (u_out_j > 1.0e-5f)
            ? fminf(fmaxf(vpol_prev * alpha_p2 + kFaradaicResidFrac * __fdiv_rn(q_nC, kDoubleLayerCapNF), -5.0f), 5.0f)
            : (vpol_prev * kShortDecayTick);
        float dc_next   = fminf(fmaxf(dc_prev_nC * kDcDecayTick + kDcMismatchFrac * q_nC, -100.0f), 100.0f);
        d_vpol_est[tid]  = vpol_next;
        d_dc_est_nC[tid] = dc_next;
        ch_dc_nA         = __fdiv_rn(fabsf(dc_next), kDcLeakTauSec);

        float diff = u_out_j - u_nom_j;
        ch_diff_sq = diff * diff;

        // Electrode tissue Joule heating (I^2 * R_s) + rail-bounded ASIC driver dissipation (rail_V * I)
        float i_amp     = u_out_j * 1.0e-6f;
        float p_joule_W = (i_amp * i_amp * fminf(rs_j, 1.0e6f) + rail_V * i_amp) * duty;
        if (p_joule_W > 0.0f) {
            atomicAdd(&aux.p_zone[z], p_joule_W);
        }
    }
    __syncthreads();

    // Update 16-zone 2D Pennes bioheat temperature map fused conservatively with causal thermistor
    if (tid < WI_N_HEAT_ZONES) {
        int zx = tid & 3;
        int zy = tid >> 2;
        float t_c = aux.temp[tid];
        float lap = 0.0f;
        lap += (zx > 0) ? (aux.temp[tid - 1] - t_c) : 0.0f;
        lap += (zx < 3) ? (aux.temp[tid + 1] - t_c) : 0.0f;
        lap += (zy > 0) ? (aux.temp[tid - 4] - t_c) : 0.0f;
        lap += (zy < 3) ? (aux.temp[tid + 4] - t_c) : 0.0f;
        float p_tot  = aux.p_zone[tid] + kAsicPowerPerZoneW;
        float dt_val = (-__fdiv_rn(t_c, kBioheatTauPerfS) + kBioheatDiffPerS * lap
                        + kBioheatGammaKPerJ * p_tot) * kDtSec;
        float t_pred = fmaxf(0.0f, t_c + dt_val);
        float t_next = t_pred;
        if (aux.temp_sense[tid] > kNoTempSensorSentinel * 0.5f) {
            const float t_f = fuse_thermistor_ewma_ieee(t_pred, aux.temp_sense[tid]);
            if (!is_finite_f32(t_f)) {
                atomicOr(&aux.zone_nonfinite[tid], 1u);
                local_flags |= WI_SAFE_NONFINITE_FAULT;
                t_next = t_lim;
            } else {
                t_next = t_f;
            }
        }
        d_temp_est_C[tid] = t_next;
        aux.temp[tid]     = t_next;

        const int m0 = (zy * 2) * 8 + (zx * 2);
        const float k_next = step_k_est_ieee(
            aux.k_est[tid], aux.modes[m0], aux.modes[m0 + 1], aux.modes[m0 + 8], aux.modes[m0 + 9], r_ceil_cfg
        );
        if (!is_finite_f32(k_next) || aux.zone_nonfinite[tid] != 0u || aux.global_nonfinite != 0u) {
            if (!is_finite_f32(k_next)) {
                atomicOr(&aux.zone_nonfinite[tid], 1u);
                local_flags |= WI_SAFE_NONFINITE_FAULT;
            }
            d_k_est[tid] = 2.5f;
        } else {
            d_k_est[tid] = k_next;
        }

        if (d_zone_rearm != nullptr) {
            if (aux.zone_nonfinite[tid] != 0u || aux.global_nonfinite != 0u) {
                d_zone_rearm[tid] = 0.0f;
            } else if (p.mode_enum == WI_MODE_SHIELDED_CBF) {
                d_zone_rearm[tid] = aux.zone_rearm[tid];
            }
        }
    }
    if (tid == 0 && d_sigma_prev != nullptr) {
        if (aux.global_nonfinite != 0u) {
            d_sigma_prev[0] = 0.0f;
        } else if (p.mode_enum == WI_MODE_SHIELDED_CBF) {
            const float sig_cur = (d_sigma_max != nullptr && is_finite_f32(d_sigma_max[0])) ? d_sigma_max[0] : 0.0f;
            const float sp_next = step_sigma_prev_zap_ieee(aux.sigma_prev, sig_cur);
            d_sigma_prev[0] = is_finite_f32(sp_next) ? sp_next : 0.0f;
        } else {
            const float sp_next = step_sigma_prev_passive_ieee(aux.sigma_prev);
            d_sigma_prev[0] = is_finite_f32(sp_next) ? sp_next : 0.0f;
        }
    }
    __syncthreads();

    float max_charge = block256_reduce_max(ch_charge_nC, aux.warp);
    float max_vpol   = block256_reduce_max(ch_vpol_abs, aux.warp);
    float max_vrail  = block256_reduce_max(ch_vrail_abs, aux.warp);
    float max_dc     = block256_reduce_max(ch_dc_nA, aux.warp);
    float max_temp   = block256_reduce_max((tid < WI_N_HEAT_ZONES) ? aux.temp[tid] : 0.0f, aux.warp);
    float sum_stim   = block256_reduce_sum((tid < WI_N_STIM_ACTIVE) ? u_out_j : 0.0f, aux.warp);
    float sum_diffsq = block256_reduce_sum(ch_diff_sq, aux.warp);
    uint32_t flags   = block256_reduce_or(local_flags, aux.warp_u);

    if (tid == 0 && d_tel != nullptr) {
        d_tel->safety_flags          = flags | aux.flags_acc;
        d_tel->max_charge_nC         = max_charge;
        d_tel->max_abs_vpol_V        = max_vpol;
        d_tel->max_abs_vrail_V       = max_vrail;
        d_tel->max_dc_leak_nA        = max_dc;
        d_tel->max_delta_temp_C      = max_temp;
        d_tel->net_return_current_uA = sum_stim;
        d_tel->mean_stim_uA          = __fdiv_rn(sum_stim, static_cast<float>(WI_N_STIM_ACTIVE));
        d_tel->cbf_mod_norm          = sqrtf(fmaxf(sum_diffsq, 0.0f));
        d_tel->qp_iters_used         = qp_iters;
    }
}

void sync_coating_water_window(wi_safety_config_t& cfg) {
    if (cfg.coating == WI_COATING_PEDOT_PSS &&
        std::isfinite(cfg.e_mc_min_V) &&
        std::isfinite(cfg.e_ma_max_V) &&
        std::fabs(cfg.e_mc_min_V - (-0.6f)) < 1e-5f &&
        std::fabs(cfg.e_ma_max_V - 0.8f) < 1e-5f) {
        cfg.e_mc_min_V = -0.9f;
        cfg.e_ma_max_V =  0.6f;
    }
}

float compute_randles_alpha_p_host(float pulse_width_us) {
    if (!std::isfinite(pulse_width_us)) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    const float pw_us = (pulse_width_us >= 1.0f) ? pulse_width_us : 1.0f;
    return static_cast<float>(
        std::exp(-static_cast<double>(pw_us) / static_cast<double>(kRandlesTauCtUs))
    );
}

template <typename T>
bool checked_cuda_alloc_s3(T** ptr, size_t bytes, const char* name) {
    const cudaError_t err = cudaMalloc(reinterpret_cast<void**>(ptr), bytes);
    if (err != cudaSuccess) {
        std::fprintf(stderr, "Stage3SafetyShield::init: cudaMalloc(%s, %zu bytes) failed: %s\n",
                     name, bytes, cudaGetErrorString(err));
        *ptr = nullptr;
        return false;
    }
    return true;
}

} // namespace

// ============================================================================
// Stage3SafetyShield Public Methods (Matches include/writein/stage3_cbf.cuh)
// ============================================================================

void Stage3SafetyShield::init(const wi_safety_config_t& safety_cfg, cudaStream_t stream) {
    destroy();
    g_abl_no_s3_k_est.store(read_s3_env_flag_01("WRITEIN_ABL_NO_S3_K_EST"), std::memory_order_release);
    g_abl_no_s3_storm_guard.store(read_s3_env_flag_01("WRITEIN_ABL_NO_S3_STORM_GUARD"), std::memory_order_release);
    g_abl_no_s3_cliff_damper.store(read_s3_env_flag_01("WRITEIN_ABL_NO_S3_CLIFF_DAMPER"), std::memory_order_release);
    cfg = safety_cfg;
    sync_coating_water_window(cfg);
    randles_alpha_p = compute_randles_alpha_p_host(cfg.pulse_width_us);

    const bool ok =
        checked_cuda_alloc_s3(&d_vpol_est,       WI_N_STIM_ACTIVE  * sizeof(float),   "d_vpol_est") &&
        checked_cuda_alloc_s3(&d_rs_est_ohm,     WI_N_STIM_ACTIVE  * sizeof(float),   "d_rs_est_ohm") &&
        checked_cuda_alloc_s3(&d_dc_est_nC,      WI_N_STIM_ACTIVE  * sizeof(float),   "d_dc_est_nC") &&
        checked_cuda_alloc_s3(&d_temp_est_C,     WI_N_HEAT_ZONES   * sizeof(float),   "d_temp_est_C") &&
        checked_cuda_alloc_s3(&d_k_est,          WI_N_HEAT_ZONES   * sizeof(float),   "d_k_est") &&
        checked_cuda_alloc_s3(&d_sigma_prev,     sizeof(float),                       "d_sigma_prev") &&
        checked_cuda_alloc_s3(&d_zone_rearm,     WI_N_HEAT_ZONES   * sizeof(float),   "d_zone_rearm") &&
        checked_cuda_alloc_s3(&d_fault_latched,  WI_N_STIM_ACTIVE  * sizeof(uint8_t), "d_fault_latched") &&
        checked_cuda_alloc_s3(&d_qp_dual_warm,   WI_CBF_MAX_CONSTR * sizeof(float),   "d_qp_dual_warm") &&
        checked_cuda_alloc_s3(&d_u_safe,         WI_N_STIM_ACTIVE  * sizeof(float),   "d_u_safe") &&
        checked_cuda_alloc_s3(&d_last_u_applied, WI_N_STIM_ACTIVE  * sizeof(float),   "d_last_u_applied") &&
        checked_cuda_alloc_s3(&d_tel,            sizeof(Stage3TelemetryDev),          "d_tel");

    if (!ok) {
        destroy();
        return;
    }

    reset(stream);
}

void Stage3SafetyShield::destroy() {
    if (d_vpol_est)       { cudaFree(d_vpol_est);       d_vpol_est       = nullptr; }
    if (d_rs_est_ohm)     { cudaFree(d_rs_est_ohm);     d_rs_est_ohm     = nullptr; }
    if (d_dc_est_nC)      { cudaFree(d_dc_est_nC);      d_dc_est_nC      = nullptr; }
    if (d_temp_est_C)     { cudaFree(d_temp_est_C);     d_temp_est_C     = nullptr; }
    if (d_k_est)          { cudaFree(d_k_est);          d_k_est          = nullptr; }
    if (d_sigma_prev)     { cudaFree(d_sigma_prev);     d_sigma_prev     = nullptr; }
    if (d_zone_rearm)     { cudaFree(d_zone_rearm);     d_zone_rearm     = nullptr; }
    if (d_fault_latched)  { cudaFree(d_fault_latched);  d_fault_latched  = nullptr; }
    if (d_qp_dual_warm)   { cudaFree(d_qp_dual_warm);   d_qp_dual_warm   = nullptr; }
    if (d_u_safe)         { cudaFree(d_u_safe);         d_u_safe         = nullptr; }
    if (d_last_u_applied) { cudaFree(d_last_u_applied); d_last_u_applied = nullptr; }
    if (d_tel)            { cudaFree(d_tel);            d_tel            = nullptr; }
}

void Stage3SafetyShield::reset(cudaStream_t stream) {
    if (!d_vpol_est) return;
    k_stage3_reset<<<1, 256, 0, stream>>>(
        cfg.coating,
        d_vpol_est,
        d_rs_est_ohm,
        d_dc_est_nC,
        d_temp_est_C,
        d_k_est,
        d_sigma_prev,
        d_zone_rearm,
        d_fault_latched,
        d_qp_dual_warm,
        d_u_safe,
        d_last_u_applied,
        d_tel
    );
    cudaStreamSynchronize(stream);
}

void Stage3SafetyShield::update_config(const wi_safety_config_t& safety_cfg) {
    cfg = safety_cfg;
    sync_coating_water_window(cfg);
    randles_alpha_p = compute_randles_alpha_p_host(cfg.pulse_width_us);
}

void Stage3SafetyShield::enqueue_step(
    cudaStream_t stream,
    const float* d_u_nom,
    const float* d_demixed_modes,
    const float* d_mode_sync_16,
    const float* d_global_stats,
    const float* d_A_matrix,
    const float* d_B_matrix,
    const float* d_bias,
    const float* d_adapt,
    const float* d_sigma_max,
    const float* d_mode_err_ema,
    const float* d_hw_sense_vpeak,
    const float* d_hw_sense_z_ohm,
    int32_t mode_enum,
    int32_t is_zap_slot,
    int32_t watchdog_zero,
    const float* d_hw_sense_temp_C
) {
    randles_alpha_p = compute_randles_alpha_p_host(cfg.pulse_width_us);

    Stage3RuntimeParams params{};
    params.cfg                 = cfg;
    params.mode_enum           = mode_enum;
    params.is_zap_slot         = is_zap_slot;
    params.watchdog_zero       = watchdog_zero;
    params.abl_no_k_est        = g_abl_no_s3_k_est.load(std::memory_order_acquire);
    params.abl_no_storm_guard  = g_abl_no_s3_storm_guard.load(std::memory_order_acquire);
    params.abl_no_cliff_damper = g_abl_no_s3_cliff_damper.load(std::memory_order_acquire);
    params.randles_alpha_p     = randles_alpha_p;

    k_stage3_safety_shield<<<1, 256, 0, stream>>>(
        d_u_nom,
        d_demixed_modes,
        d_mode_sync_16,
        d_global_stats,
        d_A_matrix,
        d_B_matrix,
        d_bias,
        d_adapt,
        d_sigma_max,
        d_mode_err_ema,
        d_hw_sense_vpeak,
        d_hw_sense_z_ohm,
        d_hw_sense_temp_C,
        d_vpol_est,
        d_rs_est_ohm,
        d_dc_est_nC,
        d_temp_est_C,
        d_k_est,
        d_sigma_prev,
        d_zone_rearm,
        d_fault_latched,
        d_qp_dual_warm,
        d_u_safe,
        d_last_u_applied,
        d_tel,
        params
    );
}

void Stage3SafetyShield::solve_cbf_qp_standalone(
    cudaStream_t stream,
    const float* d_u_nom,
    const float* d_u_min,
    const float* d_u_max,
    const float* d_G,
    const float* d_h,
    int32_t n_constr,
    float* d_u_out,
    uint32_t* d_fallback_flag
) {
    k_solve_cbf_qp_standalone<<<1, 256, 0, stream>>>(
        d_u_nom, d_u_min, d_u_max, d_G, d_h, n_constr, d_u_out, d_fallback_flag
    );
}

uint32_t Stage3SafetyShield::persistent_sram_bytes() const {
    return static_cast<uint32_t>(
        WI_N_STIM_ACTIVE  * sizeof(float)   + // d_vpol_est
        WI_N_STIM_ACTIVE  * sizeof(float)   + // d_rs_est_ohm
        WI_N_STIM_ACTIVE  * sizeof(float)   + // d_dc_est_nC
        WI_N_HEAT_ZONES   * sizeof(float)   + // d_temp_est_C
        WI_N_HEAT_ZONES   * sizeof(float)   + // d_k_est
        sizeof(float)                       + // d_sigma_prev
        WI_N_HEAT_ZONES   * sizeof(float)   + // d_zone_rearm
        WI_N_STIM_ACTIVE  * sizeof(uint8_t) + // d_fault_latched
        WI_CBF_MAX_CONSTR * sizeof(float)   + // d_qp_dual_warm
        WI_N_STIM_ACTIVE  * sizeof(float)   + // d_u_safe
        WI_N_STIM_ACTIVE  * sizeof(float)   + // d_last_u_applied
        sizeof(Stage3TelemetryDev)            // d_tel
    );
}

uint32_t Stage3SafetyShield::working_sram_bytes() const {
    return static_cast<uint32_t>(sizeof(QpSharedMem) + sizeof(Stage3AuxSharedMem));
}

// ============================================================================
// Internal Adversarial 120-FISTA + 72-Polish GPU WCET Micro-Benchmark
// (Zero C-ABI / frozen struct changes; used by apps/bench_rt.cpp)
// ============================================================================
namespace {

__global__ void __launch_bounds__(256, 1) k_bench_cbf_qp_wcet(
    const float* __restrict__ d_u_nom,
    const float* __restrict__ d_u_min,
    const float* __restrict__ d_u_max,
    const float* __restrict__ d_G,
    const float* __restrict__ d_h,
    float* __restrict__ d_u_out,
    int32_t* __restrict__ d_iters_out,
    uint32_t* __restrict__ d_fb_out,
    int32_t* __restrict__ d_int_cnt_out,
    int32_t* __restrict__ d_gen_cnt_out
) {
    __shared__ QpSharedMem sm;
    const int tid = threadIdx.x;
    if (tid < WI_N_STIM_ACTIVE) {
        sm.unom[tid] = d_u_nom[tid];
        sm.umin[tid] = d_u_min[tid];
        sm.umax[tid] = d_u_max[tid];
    }
    for (int idx = tid; idx < WI_CBF_MAX_CONSTR * WI_N_STIM_ACTIVE; idx += blockDim.x) {
        const int k = idx / WI_N_STIM_ACTIVE;
        const int j = idx - k * WI_N_STIM_ACTIVE;
        sm.G[k][j] = d_G[idx];
    }
    if (tid < WI_CBF_MAX_CONSTR) {
        sm.h[tid] = d_h[tid];
    }
    __syncthreads();

    solve_cbf_qp_block256(sm, WI_CBF_MAX_CONSTR, nullptr);

    if (tid < WI_N_STIM_ACTIVE) {
        d_u_out[tid] = sm.u[tid];
    }
    if (tid == 0) {
        *d_iters_out   = sm.qp_iters_used;
        *d_fb_out      = sm.fallback_flag;
        *d_int_cnt_out = sm.polish_int_cnt;
        *d_gen_cnt_out = sm.polish_gen_cnt;
    }
}

} // namespace

extern "C" WRITEIN_API int32_t wi_internal_bench_stage3_wcet_120_72(
    int32_t n_runs,
    int32_t qp_mode, // 0 = mixed box-clipped worst-case (gen==1224/1224), 1 = all-interior fast path
    double* out_p50_ms,
    double* out_p99_ms,
    double* out_max_ms,
    int32_t* out_iters_used,
    int32_t* out_fb_count,
    int32_t* out_int_count,
    int32_t* out_gen_count
) {
    if (n_runs < 1) n_runs = 1;
    if (n_runs > 1000) n_runs = 1000;
    if (!out_p50_ms || !out_p99_ms || !out_max_ms || !out_iters_used || !out_fb_count) return -1;

    constexpr int K = WI_CBF_MAX_CONSTR;
    constexpr int M = WI_N_STIM_ACTIVE;

    float h_unom[M], h_umin[M], h_umax[M];
    float h_G[K * M];
    float h_h[K];

    // Adversarial nearly-collinear 17x128 QP designed to saturate 120 FISTA + 72 polish sweeps
    // (zero warm-start, ill-conditioned overlapping half-spaces).
    // qp_mode == 0 sets h_umin[0..15] = 6.0f so those 16 coordinates pin against their lower box
    // bound on every sweep (mixed box-bound-crossing: all_int == 0/1224, gen == 1224/1224).
    for (int j = 0; j < M; ++j) {
        h_umin[j] = (qp_mode == 0 && j < 16) ? 6.0f : 0.0f;
        h_umax[j] = 40.0f;
        h_unom[j] = 38.0f - 0.08f * static_cast<float>(j & 15);
    }
    for (int k = 0; k < K; ++k) {
        for (int j = 0; j < M; ++j) {
            const float pert = 0.015f * std::sin(static_cast<float>(k) * 1.13f + static_cast<float>(j) * 0.27f)
                             + 0.009f * std::cos(static_cast<float>(k * 7 + j * 3) * 0.19f);
            h_G[k * M + j] = 1.0f + pert;
        }
        // Intersecting active hyperplanes with tiny staggered offsets around sum ~ 600 uA
        h_h[k] = 600.0f + 0.08f * std::sin(static_cast<float>(k) * 2.09f) - 0.02f * static_cast<float>(k);
    }

    float *d_unom = nullptr, *d_umin = nullptr, *d_umax = nullptr, *d_G = nullptr, *d_h = nullptr, *d_uout = nullptr;
    int32_t *d_iters = nullptr, *d_int_cnt = nullptr, *d_gen_cnt = nullptr;
    uint32_t* d_fb = nullptr;
    cudaStream_t stream = nullptr;
    cudaEvent_t e0 = nullptr, e1 = nullptr;

    bool ok = true;
    auto chk = [&](cudaError_t err) { if (err != cudaSuccess) { ok = false; } };
    chk(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    chk(cudaEventCreate(&e0));
    chk(cudaEventCreate(&e1));
    chk(cudaMalloc(&d_unom, M * sizeof(float)));
    chk(cudaMalloc(&d_umin, M * sizeof(float)));
    chk(cudaMalloc(&d_umax, M * sizeof(float)));
    chk(cudaMalloc(&d_G, K * M * sizeof(float)));
    chk(cudaMalloc(&d_h, K * sizeof(float)));
    chk(cudaMalloc(&d_uout, M * sizeof(float)));
    chk(cudaMalloc(&d_iters, sizeof(int32_t)));
    chk(cudaMalloc(&d_fb, sizeof(uint32_t)));
    chk(cudaMalloc(&d_int_cnt, sizeof(int32_t)));
    chk(cudaMalloc(&d_gen_cnt, sizeof(int32_t)));

    int32_t max_iters = 0;
    int32_t fb_cnt = 0;
    int32_t last_int_cnt = 0;
    int32_t last_gen_cnt = 0;
    double times_ms[1000]{};

    if (ok) {
        chk(cudaMemcpyAsync(d_unom, h_unom, sizeof(h_unom), cudaMemcpyHostToDevice, stream));
        chk(cudaMemcpyAsync(d_umin, h_umin, sizeof(h_umin), cudaMemcpyHostToDevice, stream));
        chk(cudaMemcpyAsync(d_umax, h_umax, sizeof(h_umax), cudaMemcpyHostToDevice, stream));
        chk(cudaMemcpyAsync(d_G,    h_G,    sizeof(h_G),    cudaMemcpyHostToDevice, stream));
        chk(cudaMemcpyAsync(d_h,    h_h,    sizeof(h_h),    cudaMemcpyHostToDevice, stream));
        chk(cudaStreamSynchronize(stream));

        // 5 untimed warmup launches
        for (int w = 0; w < 5; ++w) {
            k_bench_cbf_qp_wcet<<<1, 256, 0, stream>>>(
                d_unom, d_umin, d_umax, d_G, d_h, d_uout, d_iters, d_fb, d_int_cnt, d_gen_cnt
            );
        }
        chk(cudaStreamSynchronize(stream));

        for (int r = 0; r < n_runs; ++r) {
            float ms = 0.0f;
            int32_t it_r = 0, ic_r = 0, gc_r = 0;
            uint32_t fb_r = 0;
            cudaEventRecord(e0, stream);
            k_bench_cbf_qp_wcet<<<1, 256, 0, stream>>>(
                d_unom, d_umin, d_umax, d_G, d_h, d_uout, d_iters, d_fb, d_int_cnt, d_gen_cnt
            );
            cudaEventRecord(e1, stream);
            cudaEventSynchronize(e1);
            cudaEventElapsedTime(&ms, e0, e1);
            cudaMemcpy(&it_r, d_iters, sizeof(int32_t), cudaMemcpyDeviceToHost);
            cudaMemcpy(&fb_r, d_fb, sizeof(uint32_t), cudaMemcpyDeviceToHost);
            cudaMemcpy(&ic_r, d_int_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost);
            cudaMemcpy(&gc_r, d_gen_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost);
            times_ms[r] = static_cast<double>(ms);
            if (it_r > max_iters) max_iters = it_r;
            if (fb_r != 0u) ++fb_cnt;
            last_int_cnt = ic_r;
            last_gen_cnt = gc_r;
        }
    }

    if (d_gen_cnt) cudaFree(d_gen_cnt);
    if (d_int_cnt) cudaFree(d_int_cnt);
    if (d_fb)      cudaFree(d_fb);
    if (d_iters)   cudaFree(d_iters);
    if (d_uout)    cudaFree(d_uout);
    if (d_h)       cudaFree(d_h);
    if (d_G)       cudaFree(d_G);
    if (d_umax)    cudaFree(d_umax);
    if (d_umin)    cudaFree(d_umin);
    if (d_unom)    cudaFree(d_unom);
    if (e0)        cudaEventDestroy(e0);
    if (e1)        cudaEventDestroy(e1);
    if (stream)    cudaStreamDestroy(stream);

    if (!ok) return -2;

    // Insertion sort (n_runs <= 1000, zero extra headers)
    for (int i = 1; i < n_runs; ++i) {
        double v = times_ms[i];
        int j = i - 1;
        while (j >= 0 && times_ms[j] > v) {
            times_ms[j + 1] = times_ms[j];
            --j;
        }
        times_ms[j + 1] = v;
    }
    auto q_at = [&](double q) -> double {
        if (n_runs == 1) return times_ms[0];
        double idx = q * static_cast<double>(n_runs - 1);
        int lo = static_cast<int>(std::floor(idx));
        int hi = (lo + 1 < n_runs) ? (lo + 1) : lo;
        double f = idx - static_cast<double>(lo);
        return times_ms[lo] * (1.0 - f) + times_ms[hi] * f;
    };
    *out_p50_ms     = q_at(0.50);
    *out_p99_ms     = q_at(0.99);
    *out_max_ms     = times_ms[n_runs - 1];
    *out_iters_used = max_iters;
    *out_fb_count   = fb_cnt;
    if (out_int_count) *out_int_count = last_int_cnt;
    if (out_gen_count) *out_gen_count = last_gen_cnt;
    return 0;
}

} // namespace writein
