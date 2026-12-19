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

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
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
constexpr float kThermistorMarginC    = 0.03f;     // Conservative additive offset on noisy thermistor reading (deg C)
constexpr float kNoTempSensorSentinel = -1.0e9f;

// Stage 2 cortical adaptation coupling (matches stage2_mpc.cu kGammaAdapt = 4.0 Hz)
constexpr float kGammaAdapt           = 4.0f;

// Conservative per-mode stim sensitivity prior (Hz / uA) so DT-CBF remains safe before RLS converges
constexpr float kCbfLocalModePriorHzPerUA = 0.050f;
constexpr float kCbfAdjModePriorHzPerUA   = 0.008f;

// Bounded-WCET QP solver budgets (worst-case GPU <= 1.08 ms, total <= 1.93 ms < 2.0 ms hard deadline)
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
    return ((__float_as_uint(v) & 0x7F800000u) != 0x7F800000u);
}

__device__ __forceinline__ bool is_finite_f64(double v) {
    return ((static_cast<uint64_t>(__double_as_longlong(v)) & 0x7FF0000000000000ULL) != 0x7FF0000000000000ULL);
}

// Strict IEEE-754 slow extracellular-K+ proxy step (no expf/powf; __fdiv_rn + mul/add only).
// Wall-clock kDtSec = 0.0005 s makes accumulation automatically TDM-invariant.
__device__ __forceinline__ float step_k_est_ieee(
    float k_prev,
    float r0, float r1, float r2, float r3,
    float r_ceil_cfg
) {
    const float r_mean_z = 0.25f * (r0 + r1 + r2 + r3);
    const float r_max_z  = fmaxf(fmaxf(r0, r1), fmaxf(r2, r3));
    const float r_z_eff  = 0.50f * r_mean_z + 0.50f * r_max_z;
    const float r_k0     = fmaxf(r_ceil_cfg + 6.0f, 1.0f);
    const float r_norm   = __fdiv_rn(r_z_eff, r_k0);
    const float r2_v     = r_norm * r_norm;
    const float r4_v     = r2_v * r2_v;
    const float j_in     = __fdiv_rn(4.5f * r4_v, 1.0f + r4_v);
    const float j_out    = __fdiv_rn(2.6f * k_prev, 0.25f + k_prev) + __fdiv_rn(k_prev, 1.50f);
    return fminf(fmaxf(k_prev + kDtSec * (j_in - j_out), 0.0f), 2.5f);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    v += __shfl_down_sync(0xffffffffu, v, 16);
    v += __shfl_down_sync(0xffffffffu, v, 8);
    v += __shfl_down_sync(0xffffffffu, v, 4);
    v += __shfl_down_sync(0xffffffffu, v, 2);
    v += __shfl_down_sync(0xffffffffu, v, 1);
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

__device__ __forceinline__ float warp_reduce_min(float v) {
    v = fminf(v, __shfl_down_sync(0xffffffffu, v, 16));
    v = fminf(v, __shfl_down_sync(0xffffffffu, v, 8));
    v = fminf(v, __shfl_down_sync(0xffffffffu, v, 4));
    v = fminf(v, __shfl_down_sync(0xffffffffu, v, 2));
    v = fminf(v, __shfl_down_sync(0xffffffffu, v, 1));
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
    uint32_t warm_nonzero;
};

struct Stage3AuxSharedMem {
    float temp[WI_N_HEAT_ZONES];
    float k_est[WI_N_HEAT_ZONES];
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
    uint32_t flags_acc;
    uint32_t global_nonfinite;
    int32_t n_infeas;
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

    // Step 3d: Exact 1D Piecewise-Linear Dual Coordinate Maximization Polish
    // Runs only if FISTA hit kQpMaxFistaIters without KKT early exit; bounded to kQpMaxPolishSweeps = 72.
    if (sm.converged == 0u) {
        if (tid < WI_N_STIM_ACTIVE) {
            float g = 0.0f;
            for (int k = 0; k < n_constr; ++k) {
                g = fmaf(sm.lam[k], sm.Gn[k][tid], g);
            }
            float v = sm.unom[tid] - g;
            sm.v_work[tid] = v;
            sm.u[tid]      = fminf(fmaxf(v, sm.umin[tid]), sm.umax[tid]);
        }
        __syncthreads();

        for (int sw = 0; sw < kQpMaxPolishSweeps; ++sw) {
            if (tid == 0) {
                sm.restart_contrib[2] = 0.0f; // sweep_moved flag
            }
            __syncthreads();

            for (int k = 0; k < n_constr; ++k) {
                if (!sm.row_active[k]) continue;

                const float gkj = (tid < WI_N_STIM_ACTIVE) ? sm.Gn[k][tid] : 0.0f;

                // Pass 0: evaluate phi(0), exact right-hand active slope S+(0) (strictly excluding
                // already upper/lower saturated coordinates waiting to enter), and nearest entry distance.
                float prod   = 0.0f;
                float pot_g2 = 0.0f;
                float de_j   = 1.0e30f;
                if (tid < WI_N_STIM_ACTIVE) {
                    const float umin_j = sm.umin[tid];
                    const float umax_j = sm.umax[tid];
                    const float vt_j   = sm.v_work[tid];
                    prod = gkj * sm.u[tid];
                    if (umax_j > umin_j) {
                        if (gkj > 0.0f) {
                            if (vt_j > umin_j && vt_j <= umax_j) {
                                pot_g2 = gkj * gkj;
                            } else if (vt_j > umax_j) {
                                de_j = __fdiv_rn(vt_j - umax_j, gkj);
                            }
                        } else if (gkj < 0.0f) {
                            if (vt_j >= umin_j && vt_j < umax_j) {
                                pot_g2 = gkj * gkj;
                            } else if (vt_j < umin_j) {
                                de_j = __fdiv_rn(vt_j - umin_j, gkj);
                            }
                        }
                    }
                }
                float wsum = warp_reduce_sum(prod);
                float ssum = warp_reduce_sum(pot_g2);
                float dmin = warp_reduce_min(de_j);
                if (lane == 0 && warp < 4) {
                    sm.warp_buf[warp]     = wsum;
                    sm.warp_buf[warp + 4] = ssum;
                    sm.row_kkt_err[warp]  = dmin;
                }
                __syncthreads();

                float lam_old = 0.0f;
                float d_max   = 0.0f;
                float grad0   = 0.0f;
                float lo      = 0.0f;
                float hi      = 0.0f;
                float f_lo    = 0.0f;
                float f_hi    = 0.0f;
                int   have_hi = 0;
                if (tid == 0) {
                    const float dot    = sm.warp_buf[0] + sm.warp_buf[1] + sm.warp_buf[2] + sm.warp_buf[3];
                    const float slope0 = sm.warp_buf[4] + sm.warp_buf[5] + sm.warp_buf[6] + sm.warp_buf[7];
                    const float d_ent0 = fminf(fminf(sm.row_kkt_err[0], sm.row_kkt_err[1]),
                                               fminf(sm.row_kkt_err[2], sm.row_kkt_err[3]));

                    grad0   = dot - sm.hn_solve[k];
                    lam_old = sm.lam[k];
                    d_max   = fmaxf(0.0f, 1.0e6f - lam_old);

                    const float grad_tol = fminf(1.0e-6f, __fdiv_rn(5.0e-6f, fmaxf(sm.row_norm[k], 1.0f)));
                    const bool can_move_up = (slope0 > 1.0e-10f) || (d_ent0 < 1.0e29f);
                    int branch = 0;
                    if (grad0 > grad_tol && can_move_up && d_max > 0.0f) {
                        branch  = 1;
                        lo      = 0.0f;
                        f_lo    = grad0;
                        hi      = d_max;
                        f_hi    = 0.0f;
                        have_hi = 0;
                        float d_init = 0.0f;
                        if (slope0 > 1.0e-10f) {
                            d_init = fminf(d_max, __fdiv_rn(grad0, slope0));
                        } else {
                            // Flat plateau: jump directly to nearest entering breakpoint
                            d_init = fminf(d_max, d_ent0 * (1.0f + 1.0e-6f) + 1.0e-7f);
                        }
                        sm.polish_delta       = d_init;
                        sm.restart_contrib[1] = 1.0f;
                    } else if (grad0 < -grad_tol && lam_old > 0.0f) {
                        branch = 2;
                        sm.polish_delta       = -lam_old; // test exact drop to lam[k] == 0 first
                        sm.restart_contrib[1] = 0.0f;
                    } else {
                        sm.polish_delta       = 0.0f;
                        sm.restart_contrib[1] = 0.0f;
                    }
                    sm.restart_contrib[0] = static_cast<float>(branch);
                }
                __syncthreads();

                const int branch = static_cast<int>(sm.restart_contrib[0]);
                if (branch == 0) continue;

                const float phi_tol = fminf(1.0e-7f, __fdiv_rn(1.0e-6f, fmaxf(sm.row_norm[k], 1.0f)));

                if (branch == 1) {
                    // Upward exact 1D maximization with safeguarded Newton / plateau jump / bisection
                    for (int it = 0; it < 6; ++it) {
                        if (sm.restart_contrib[1] == 0.0f) break;
                        const float d_cur = sm.polish_delta;
                        float p_t  = 0.0f;
                        float s_t  = 0.0f;
                        float de_t = 1.0e30f;
                        if (tid < WI_N_STIM_ACTIVE) {
                            const float umin_j = sm.umin[tid];
                            const float umax_j = sm.umax[tid];
                            const float vt_j   = fmaf(-d_cur, gkj, sm.v_work[tid]);
                            const float u_t    = fminf(fmaxf(vt_j, umin_j), umax_j);
                            p_t = gkj * u_t;
                            if (umax_j > umin_j) {
                                if (gkj > 0.0f) {
                                    if (vt_j > umin_j && vt_j <= umax_j) {
                                        s_t = gkj * gkj;
                                    } else if (vt_j > umax_j) {
                                        de_t = __fdiv_rn(vt_j - umax_j, gkj);
                                    }
                                } else if (gkj < 0.0f) {
                                    if (vt_j >= umin_j && vt_j < umax_j) {
                                        s_t = gkj * gkj;
                                    } else if (vt_j < umin_j) {
                                        de_t = __fdiv_rn(vt_j - umin_j, gkj);
                                    }
                                }
                            }
                        }
                        float wp = warp_reduce_sum(p_t);
                        float ws = warp_reduce_sum(s_t);
                        float wd = warp_reduce_min(de_t);
                        if (lane == 0 && warp < 4) {
                            sm.warp_buf[warp]     = wp;
                            sm.warp_buf[warp + 4] = ws;
                            sm.row_kkt_err[warp]  = wd;
                        }
                        __syncthreads();

                        if (tid == 0) {
                            const float phi   = (sm.warp_buf[0] + sm.warp_buf[1] + sm.warp_buf[2] + sm.warp_buf[3]) - sm.hn_solve[k];
                            const float slope = sm.warp_buf[4] + sm.warp_buf[5] + sm.warp_buf[6] + sm.warp_buf[7];
                            const float d_ent = fminf(fminf(sm.row_kkt_err[0], sm.row_kkt_err[1]),
                                                      fminf(sm.row_kkt_err[2], sm.row_kkt_err[3]));

                            if (fabsf(phi) <= phi_tol) {
                                sm.restart_contrib[1] = 0.0f;
                            } else if (phi > 0.0f) {
                                lo   = d_cur;
                                f_lo = phi;
                                if (d_cur >= d_max || (slope <= 1.0e-10f && d_ent >= 1.0e29f)) {
                                    sm.restart_contrib[1] = 0.0f;
                                } else if (it == 5 || (have_hi != 0 && (hi - lo) <= 1.0e-9f)) {
                                    if (have_hi != 0 && (f_lo - f_hi) > 1.0e-12f) {
                                        float d_end = lo + __fdiv_rn(f_lo, f_lo - f_hi) * (hi - lo);
                                        sm.polish_delta = fminf(fmaxf(d_end, lo), hi);
                                    } else if (have_hi == 0 && slope > 1.0e-10f) {
                                        float d_step = fminf(__fdiv_rn(phi, slope), d_ent);
                                        sm.polish_delta = fminf(d_max, d_cur + d_step);
                                    }
                                    sm.restart_contrib[1] = 0.0f;
                                } else {
                                    float d_next = d_cur;
                                    if (have_hi != 0) {
                                        d_next = 0.5f * (lo + hi);
                                        if (it != 3) {
                                            if (slope > 1.0e-10f) {
                                                float d_newt = d_cur + __fdiv_rn(phi, slope);
                                                if (d_newt > lo && d_newt < hi) d_next = d_newt;
                                            } else if (d_ent < 1.0e29f) {
                                                float d_jump = d_cur + d_ent * (1.0f + 1.0e-6f) + 1.0e-7f;
                                                if (d_jump > lo && d_jump < hi) d_next = d_jump;
                                            }
                                        }
                                    } else {
                                        if (slope > 1.0e-10f) {
                                            d_next = fminf(d_max, d_cur + __fdiv_rn(phi, slope));
                                        } else {
                                            d_next = fminf(d_max, d_cur + d_ent * (1.0f + 1.0e-6f) + 1.0e-7f);
                                        }
                                    }
                                    sm.polish_delta = d_next;
                                    if (fabsf(d_next - d_cur) <= 1.0e-9f) {
                                        sm.restart_contrib[1] = 0.0f;
                                    }
                                }
                            } else {
                                // phi < -phi_tol: overshot root due to coordinates entering box; bracket [lo, hi]
                                hi      = d_cur;
                                f_hi    = phi;
                                have_hi = 1;
                                if (it == 5 || (hi - lo) <= 1.0e-9f) {
                                    float d_end = ((f_lo - f_hi) > 1.0e-12f)
                                        ? (lo + __fdiv_rn(f_lo, f_lo - f_hi) * (hi - lo))
                                        : (0.5f * (lo + hi));
                                    sm.polish_delta       = fminf(fmaxf(d_end, lo), hi);
                                    sm.restart_contrib[1] = 0.0f;
                                } else {
                                    float d_next = 0.5f * (lo + hi);
                                    if (it != 3) {
                                        if (slope > 1.0e-10f) {
                                            float d_newt = d_cur + __fdiv_rn(phi, slope);
                                            if (d_newt > lo && d_newt < hi) {
                                                d_next = d_newt;
                                            }
                                        } else if ((f_lo - f_hi) > 1.0e-12f) {
                                            float d_sec = lo + __fdiv_rn(f_lo, f_lo - f_hi) * (hi - lo);
                                            if (d_sec > lo + 0.05f * (hi - lo) && d_sec < hi - 0.05f * (hi - lo)) {
                                                d_next = d_sec;
                                            }
                                        }
                                    }
                                    sm.polish_delta = d_next;
                                }
                            }
                        }
                        __syncthreads();
                    }
                } else {
                    // Downward exact 1D maximization (grad < 0 && lam[k] > 0):
                    // Test d_lo = -lam[k] for exact drop to 0; else 7-iter safeguarded Newton-bisection
                    const float d_lo_b = sm.polish_delta;
                    float p_lo = 0.0f;
                    if (tid < WI_N_STIM_ACTIVE) {
                        const float vt_j = fmaf(-d_lo_b, gkj, sm.v_work[tid]);
                        const float u_t  = fminf(fmaxf(vt_j, sm.umin[tid]), sm.umax[tid]);
                        p_lo = gkj * u_t;
                    }
                    float wlo = warp_reduce_sum(p_lo);
                    if (lane == 0 && warp < 4) {
                        sm.warp_buf[warp] = wlo;
                    }
                    __syncthreads();

                    if (tid == 0) {
                        const float phi_lo = (sm.warp_buf[0] + sm.warp_buf[1] + sm.warp_buf[2] + sm.warp_buf[3]) - sm.hn_solve[k];
                        if (phi_lo <= 0.0f) {
                            sm.polish_delta       = d_lo_b; // exact drop to lam[k] == 0
                            sm.restart_contrib[1] = 0.0f;
                        } else {
                            lo   = d_lo_b;
                            hi   = 0.0f;
                            f_lo = phi_lo; // > 0
                            f_hi = grad0;  // < 0
                            float d_try = lo + __fdiv_rn(f_lo, f_lo - f_hi) * (hi - lo);
                            sm.polish_delta       = fminf(fmaxf(d_try, lo), hi);
                            sm.restart_contrib[1] = 1.0f;
                        }
                    }
                    __syncthreads();

                    for (int it = 0; it < 7; ++it) {
                        if (sm.restart_contrib[1] == 0.0f) break;
                        const float d_try = sm.polish_delta;
                        float p_m = 0.0f;
                        float s_m = 0.0f;
                        if (tid < WI_N_STIM_ACTIVE) {
                            const float umin_j = sm.umin[tid];
                            const float umax_j = sm.umax[tid];
                            const float vt_j   = fmaf(-d_try, gkj, sm.v_work[tid]);
                            const float u_t    = fminf(fmaxf(vt_j, umin_j), umax_j);
                            p_m = gkj * u_t;
                            if (umax_j > umin_j && vt_j > umin_j && vt_j < umax_j) {
                                s_m = gkj * gkj;
                            }
                        }
                        float wp = warp_reduce_sum(p_m);
                        float ws = warp_reduce_sum(s_m);
                        if (lane == 0 && warp < 4) {
                            sm.warp_buf[warp]     = wp;
                            sm.warp_buf[warp + 4] = ws;
                        }
                        __syncthreads();

                        if (tid == 0) {
                            const float f_mid = (sm.warp_buf[0] + sm.warp_buf[1] + sm.warp_buf[2] + sm.warp_buf[3]) - sm.hn_solve[k];
                            const float s_mid = sm.warp_buf[4] + sm.warp_buf[5] + sm.warp_buf[6] + sm.warp_buf[7];
                            if (fabsf(f_mid) <= phi_tol) {
                                sm.polish_delta       = d_try;
                                sm.restart_contrib[1] = 0.0f;
                            } else {
                                if (f_mid > 0.0f) {
                                    lo   = d_try;
                                    f_lo = f_mid;
                                } else {
                                    hi   = d_try;
                                    f_hi = f_mid;
                                }
                                if (it == 6 || (hi - lo) <= 1.0e-9f) {
                                    float d_end = ((f_lo - f_hi) > 1.0e-12f)
                                        ? (lo + __fdiv_rn(f_lo, f_lo - f_hi) * (hi - lo))
                                        : (0.5f * (lo + hi));
                                    sm.polish_delta       = fminf(fmaxf(d_end, lo), hi);
                                    sm.restart_contrib[1] = 0.0f;
                                } else {
                                    float d_next = 0.5f * (lo + hi);
                                    if (it != 3 && it != 5) {
                                        if (s_mid > 1.0e-10f) {
                                            float d_newt = d_try + __fdiv_rn(f_mid, s_mid);
                                            if (d_newt > lo && d_newt < hi) {
                                                d_next = d_newt;
                                            }
                                        } else if ((f_lo - f_hi) > 1.0e-12f) {
                                            float d_sec = lo + __fdiv_rn(f_lo, f_lo - f_hi) * (hi - lo);
                                            if (d_sec > lo + 0.05f * (hi - lo) && d_sec < hi - 0.05f * (hi - lo)) {
                                                d_next = d_sec;
                                            }
                                        }
                                    }
                                    sm.polish_delta = d_next;
                                }
                            }
                        }
                        __syncthreads();
                    }
                }

                // Commit 1D dual coordinate update: lam[k] += d, v_work[j] -= d * gkj
                if (tid == 0) {
                    const float l_old = sm.lam[k];
                    const float l_new = fminf(1.0e6f, fmaxf(0.0f, l_old + sm.polish_delta));
                    const float d_c   = l_new - l_old;
                    sm.lam[k]         = l_new;
                    sm.polish_delta   = d_c;
                    if (fabsf(d_c) > 1.0e-9f) {
                        sm.restart_contrib[2] = 1.0f;
                    }
                }
                __syncthreads();

                const float d_commit = sm.polish_delta;
                if (fabsf(d_commit) > 1.0e-9f && tid < WI_N_STIM_ACTIVE) {
                    const float v = fmaf(-d_commit, gkj, sm.v_work[tid]);
                    sm.v_work[tid] = v;
                    sm.u[tid]      = fminf(fmaxf(v, sm.umin[tid]), sm.umax[tid]);
                }
                __syncthreads();
            }

            // Post-sweep unnormalized max_k (G[k] . u - h[k]) in FP64 + complementary slackness
            if (tid < n_constr) {
                sm.row_viol_err[tid] = 0.0f;
                sm.lam_new[tid]      = 0.0f;
            }
            __syncthreads();

            for (int k = warp; k < n_constr; k += 8) {
                double acc_u = 0.0;
                acc_u += static_cast<double>(sm.G[k][lane])      * static_cast<double>(sm.u[lane]);
                acc_u += static_cast<double>(sm.G[k][lane + 32]) * static_cast<double>(sm.u[lane + 32]);
                acc_u += static_cast<double>(sm.G[k][lane + 64]) * static_cast<double>(sm.u[lane + 64]);
                acc_u += static_cast<double>(sm.G[k][lane + 96]) * static_cast<double>(sm.u[lane + 96]);
                double gu = warp_reduce_sum_d(acc_u);
                if (lane == 0) {
                    double viol = gu - static_cast<double>(sm.h[k]);
                    sm.row_viol_err[k] = (viol > 0.0) ? static_cast<float>(viol) : 0.0f;
                    float comp = 0.0f;
                    if (sm.row_active[k] && sm.lam[k] > 1.0e-5f && viol < 0.0 && sm.row_norm[k] > 1.0e-8f) {
                        float norm_slack = static_cast<float>(-viol / static_cast<double>(sm.row_norm[k]));
                        comp = __fdiv_rn(norm_slack, 1.0f + fabsf(sm.hn[k]));
                    }
                    sm.lam_new[k] = comp;
                }
            }
            __syncthreads();

            if (tid == 0) {
                float max_post_viol = 0.0f;
                float max_post_comp = 0.0f;
                for (int k = 0; k < n_constr; ++k) {
                    if (sm.row_viol_err[k] > max_post_viol) max_post_viol = sm.row_viol_err[k];
                    if (sm.lam_new[k]      > max_post_comp) max_post_comp = sm.lam_new[k];
                }
                sm.qp_iters_used = kQpMaxFistaIters + sw + 1;
                if (max_post_viol <= 5.0e-6f && max_post_comp <= 2.0e-3f) {
                    sm.converged = 1u;
                } else if (sm.restart_contrib[2] == 0.0f) {
                    // Fixed point reached (converged or infeasible box saturation)
                    sm.converged = 2u;
                }
            }
            __syncthreads();
            if (sm.converged != 0u) {
                break;
            }
        }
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
    }
    if (tid < WI_CBF_MAX_CONSTR) {
        d_qp_dual_warm[tid] = 0.0f;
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
    }
    if (tid == 0) {
        aux.flags_acc        = WI_SAFE_OK;
        aux.global_nonfinite = 0u;
        aux.n_infeas         = 0;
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
                // Conservative causal thermistor fusion: track elevated heat without oracle power scale
                t_val = fmaxf(t_val, ts_raw + kThermistorMarginC);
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
        // 2. Causal Shorted Channel Detection (0 < Z < 3 kOhm; exact 0 = unsampled)
        if (z_meas > 0.0f && z_meas < kFaultShortCircuitOhm) {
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
            float t_next = fmaxf(0.0f, t_c + dt_val);
            if (aux.temp_sense[tid] > kNoTempSensorSentinel * 0.5f) {
                t_next = fmaxf(t_next, aux.temp_sense[tid] + kThermistorMarginC);
            }
            d_temp_est_C[tid] = t_next;
            aux.temp[tid]     = t_next;

            const int m0 = (zy * 2) * 8 + (zx * 2);
            const float k_next = step_k_est_ieee(
                aux.k_est[tid], aux.modes[m0], aux.modes[m0 + 1], aux.modes[m0 + 8], aux.modes[m0 + 9], r_ceil_cfg
            );
            if (!is_finite_f32(k_next)) {
                atomicOr(&aux.zone_nonfinite[tid], 1u);
                local_flags |= WI_SAFE_NONFINITE_FAULT;
                d_k_est[tid] = 2.5f;
            } else {
                d_k_est[tid] = k_next;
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
        int z = zone_of_stim(tid);
        float t_z = aux.temp[z];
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
        const float glob_sig_scale  = fmaxf(0.35f, 1.0f - __fdiv_rn(glob_sig_excess, glob_sig_span) * 0.65f);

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
            const float delta_issf_r = issf_gain * zone_err;

            const float z_l1        = fmaxf(fmaxf(aux.row_l1[m0], aux.row_l1[m1]),
                                            fmaxf(aux.row_l1[m2], aux.row_l1[m3]));
            const float sig_scale_r = fmaxf(0.0f, 1.0f - fmaxf(0.0f, __fdiv_rn(z_l1 - sig_lo, sig_span)));
            const float sync_eff    = fmaxf(aux.sync[r], 0.85f * glob_sync);
            const float sync_scale  = fmaxf(0.0f, 1.0f - fmaxf(0.0f, __fdiv_rn(sync_eff - sync_lo, sync_span)));
            const float k_scale_z   = fmaxf(0.0f, 1.0f - fmaxf(0.0f, __fdiv_rn(aux.k_est[r] - 0.20f, 0.45f)));
            const float tighten     = fminf(fminf(sync_scale, sig_scale_r), k_scale_z) * glob_sig_scale;

            // Robust discrete-time ISSf-CBF inequality with fixed c_r:
            //   c_r^T B u_k <= alpha * (r_ceil - c_r^T x_k) - max(c_r^T (f(x_k) - x_k), 0) - delta_ISSf_r
            const float drift_brake = fmaxf(cf - cx, 0.0f);
            const float raw_rhs     = alpha_cbf * (r_ceil - cx) - drift_brake - delta_issf_r;
            const float rhs_r       = (raw_rhs > 0.0f) ? (raw_rhs * tighten) : raw_rhs;

            if (rhs_r <= 0.0f) {
                // Pre-QP regional infeasibility: explicitly report WI_SAFE_CBF_ZONE_CLAMP
                sm.h[1 + r]        = 0.0f;
                aux.zone_infeas[r] = 1;
                atomicOr(&aux.flags_acc, WI_SAFE_CBF_SEIZURE | WI_SAFE_CBF_ZONE_CLAMP);
            } else {
                sm.h[1 + r]        = rhs_r;
                aux.zone_infeas[r] = 0;
            }
        }
        __syncthreads();

        // Multi-zone global storm guard: shrink global return-current cap when >= 3 zones saturate.
        if (tid == 0) {
            int32_t n_inf = 0;
            #pragma unroll
            for (int r = 0; r < WI_N_HEAT_ZONES; ++r) {
                n_inf += (aux.zone_infeas[r] != 0) ? 1 : 0;
            }
            aux.n_infeas = n_inf;
            if (n_inf >= 3) {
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
        float t_next = fmaxf(0.0f, t_c + dt_val);
        if (aux.temp_sense[tid] > kNoTempSensorSentinel * 0.5f) {
            t_next = fmaxf(t_next, aux.temp_sense[tid] + kThermistorMarginC);
        }
        d_temp_est_C[tid] = t_next;
        aux.temp[tid]     = t_next;

        const int m0 = (zy * 2) * 8 + (zx * 2);
        const float k_next = step_k_est_ieee(
            aux.k_est[tid], aux.modes[m0], aux.modes[m0 + 1], aux.modes[m0 + 8], aux.modes[m0 + 9], r_ceil_cfg
        );
        if (!is_finite_f32(k_next)) {
            atomicOr(&aux.zone_nonfinite[tid], 1u);
            local_flags |= WI_SAFE_NONFINITE_FAULT;
            d_k_est[tid] = 2.5f;
        } else {
            d_k_est[tid] = k_next;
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
    cfg = safety_cfg;
    sync_coating_water_window(cfg);
    randles_alpha_p = compute_randles_alpha_p_host(cfg.pulse_width_us);

    const bool ok =
        checked_cuda_alloc_s3(&d_vpol_est,       WI_N_STIM_ACTIVE  * sizeof(float),   "d_vpol_est") &&
        checked_cuda_alloc_s3(&d_rs_est_ohm,     WI_N_STIM_ACTIVE  * sizeof(float),   "d_rs_est_ohm") &&
        checked_cuda_alloc_s3(&d_dc_est_nC,      WI_N_STIM_ACTIVE  * sizeof(float),   "d_dc_est_nC") &&
        checked_cuda_alloc_s3(&d_temp_est_C,     WI_N_HEAT_ZONES   * sizeof(float),   "d_temp_est_C") &&
        checked_cuda_alloc_s3(&d_k_est,          WI_N_HEAT_ZONES   * sizeof(float),   "d_k_est") &&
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
    params.cfg             = cfg;
    params.mode_enum       = mode_enum;
    params.is_zap_slot     = is_zap_slot;
    params.watchdog_zero   = watchdog_zero;
    params.randles_alpha_p = randles_alpha_p;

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

} // namespace writein
