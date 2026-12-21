// Stage 2: TDM-matched online RLS system identification (d=64 modes, m=128 stim channels),
// 5-step symmetric power iteration for sigma_max(A_t) = ||A_t||_2 (3x3 Moore A_t),
// and TDM-amortized projected FISTA MPC with adaptive gradient restart (runs once per Zap cycle).
//
// Design properties:
// 1. Zap-cadence RLS (is_zap_applied == 1 only): prevents listen-tick covariance windup, uses
//    latched Zap current u_prev, per-row local LM denominator, and excitation-gated covariance
//    freeze when u_prev[j] < 0.25 uA.
// 2. Non-negative excitatory stimulation gains: B[i, j] >= 0.0f, primary floor
//    B[prim_m(j), j] >= 0.04f (clamped to [0.04, 0.80]), cardinal neighbors (mdist == 1)
//    attenuated and capped at 0.030, and B[i, j] == 0.0f for mdist >= 2.
// 3. 3x3 Moore A_t (diag [0, 1.15], 8 neighbors [-0.15, 0.35], asymmetric, weak 0.001 decay
//    when |err| < 3 Hz) with 5-iter column-norm-seeded power iteration for ||A_t||_2.
// 4. Per-mode disturbance bound d_mode_err_ema[m] for Stage 3 ISSf-CBF and normalized [0, 1]
//    habituation tracker d_adapt[m] matched to cortical fading (tau ~ 800 ms).
// 5. TDM-amortized FISTA MPC (is_zap_next == 1 only, single receding shift) with geometric
//    Lipschitz step bound using sigma_actual = max(sigma_max, 0.5f) and O'Donoghue & Candes
//    (2015) global gradient restart.
// 6. Baseline-subtracted WI_MODE_OPEN_LOOP (default 10 uA peak) and WI_MODE_STATIC_CLAMP (40 uA);
//    WI_MODE_UNSHIELDED_MPC, WI_MODE_SHIELDED_CBF, and WI_MODE_SIMPLE_RATE_CLAMP all share the
//    same FISTA MPC nominal drive.
// 7. Zero dynamic allocations or host syncs inside enqueue_step() for CUDA Graph capture.

#include "writein/stage2_mpc.cuh"

#include <cuda_fp16.h>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace writein {
namespace {

// === Zap-Cadence Cortical Dynamics, RLS, and Habituation Constants ===
constexpr int   kRlsFeatDim      = WI_N_MODES + WI_N_STIM_ACTIVE + 1; // 64 + 128 + 1 = 193
constexpr float kADiagPrior      = 0.58f;   // Calm V1 Zap-to-Zap persistence (10 ms cadence)
constexpr float kACardPrior      = 0.020f;  // Calm 4-cardinal lateral coupling
constexpr float kADiagNbrPrior   = 0.008f;  // Calm 4-diagonal lateral coupling
constexpr float kBPrimaryPrior   = 0.11f;   // Primary stim-to-mode gain (Hz / uA per Zap cycle)
constexpr float kBPrimaryFloor   = 0.04f;   // Physical excitatory floor on primary B[prim_m(j), j]
constexpr float kBPrimaryMax     = 0.80f;   // Upper bound on primary stim-to-mode gain (mdist == 0)
constexpr float kBNeighborMax    = 0.030f;  // Strict cap on cardinal neighbor gain (mdist == 1)
constexpr float kBiasPrior       = 2.5f;    // Baseline spontaneous drive (~8 Hz steady state)
constexpr float kMinStimExcitUA  = 0.25f;   // Excitation threshold below which B[:, j] cov freezes
constexpr float kLmFloor         = 40.0f;   // Levenberg-Marquardt damping floor per mode row
constexpr float kRhoAdapt        = 0.9875f; // Habituation decay per 10 ms Zap cycle (tau ~ 800 ms)
constexpr float kEtaAdapt        = 0.00045f;// Habituation buildup per Hz above baseline per Zap
constexpr float kAdaptRateFloor  = 8.0f;    // Spontaneous baseline Hz below which no fading builds
constexpr float kGammaAdapt      = 4.0f;    // Habituation subtractive coupling -gamma * a_k (Hz)
constexpr float kSoftplusBeta    = 0.5f;    // Smooth ReLU/softplus sharpness
constexpr float kAccumSentinel   = -1.0f;   // Uninitialized listen-window accumulator sentinel

// Zero-ABI ablation toggle (read once in Stage2MPC::init(), default 0)
std::atomic<int32_t> g_abl_no_s2_held_skip{0};

int32_t read_env_flag_01(const char* name) {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0' || v[0] == '0') return 0;
    return 1;
}

// Bit-exact NaN/Inf guard immune to --use_fast_math
__device__ __forceinline__ float sanitize_float(float x, float lo, float hi, float fallback = 0.0f) {
    const uint32_t bits = __float_as_uint(x);
    if ((bits & 0x7F800000u) == 0x7F800000u) {
        return fallback;
    }
    return fminf(fmaxf(x, lo), hi);
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    val += __shfl_down_sync(0xFFFFFFFFu, val, 16);
    val += __shfl_down_sync(0xFFFFFFFFu, val, 8);
    val += __shfl_down_sync(0xFFFFFFFFu, val, 4);
    val += __shfl_down_sync(0xFFFFFFFFu, val, 2);
    val += __shfl_down_sync(0xFFFFFFFFu, val, 1);
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    val = fmaxf(val, __shfl_down_sync(0xFFFFFFFFu, val, 16));
    val = fmaxf(val, __shfl_down_sync(0xFFFFFFFFu, val, 8));
    val = fmaxf(val, __shfl_down_sync(0xFFFFFFFFu, val, 4));
    val = fmaxf(val, __shfl_down_sync(0xFFFFFFFFu, val, 2));
    val = fmaxf(val, __shfl_down_sync(0xFFFFFFFFu, val, 1));
    return val;
}

// Numerically stable smooth softplus phi(z) and exact derivative phi'(z) = sigmoid(beta * z)
__device__ __forceinline__ float smooth_softplus(float z, float& dphi_out) {
    const float bz = kSoftplusBeta * z;
    if (bz > 15.0f) {
        dphi_out = 1.0f;
        return z;
    }
    if (bz < -15.0f) {
        dphi_out = 0.0f;
        return 0.0f;
    }
    const float eb = expf(bz);
    dphi_out = eb / (1.0f + eb);
    return log1pf(eb) * (1.0f / kSoftplusBeta);
}

// Physical excitatory spatial prior for B[row, j] (strictly non-negative, 0 for mdist >= 2)
__device__ __forceinline__ float b_spatial_prior(int row, int j) {
    const int prim_m = j >> 1;
    const int rx = row & 7;
    const int ry = row >> 3;
    const int px = prim_m & 7;
    const int py = prim_m >> 3;
    const int mdist = abs(rx - px) + abs(ry - py);
    if (mdist >= 2) {
        return 0.0f;
    }
    if (prim_m == row) {
        return kBPrimaryPrior;
    }
    const float mx_ch = static_cast<float>(rx) * 4.0f + 1.5f;
    const float my_ch = static_cast<float>(ry) * 4.0f + 1.5f;
    const int sub = j & 1;
    const float sx_ch = static_cast<float>(px) * 4.0f + ((sub == 0) ? 1.5f : 2.5f);
    const float sy_ch = static_cast<float>(py) * 4.0f + ((sub == 0) ? 1.5f : 2.5f);
    const float dx = (mx_ch - sx_ch) * 0.25f;
    const float dy = (my_ch - sy_ch) * 0.25f;
    const float d2 = dx * dx + dy * dy;
    const float bleed = kBPrimaryPrior * expf(-d2 * (1.0f / 0.28f));
    return (bleed >= 0.002f) ? bleed : 0.0f;
}

// Shared-memory layout for stage2_mpc_fista_kernel (compile-time working SRAM accounting).
// +1 padding on s_A and s_B eliminates 4-way/8-way shared-memory bank conflicts.
struct MpcFistaSharedMem {
    __half2 s_A[WI_N_MODES][WI_N_MODES / 2 + 1];       //  8,448 B (64 x 33 __half2)
    __half2 s_B[WI_N_MODES][WI_N_STIM_ACTIVE / 2 + 1]; // 16,640 B (64 x 65 __half2)
    float   s_r[WI_MPC_HORIZON][WI_N_MODES];           //  2,560 B (r_1 .. r_H)
    __half  s_dphi[WI_MPC_HORIZON][WI_N_MODES];        //  1,280 B (phi'(z_0..z_{H-1}))
    float   s_u[WI_MPC_HORIZON][WI_N_STIM_ACTIVE];     //  5,120 B (FISTA iterate u_k)
    float   s_y[WI_MPC_HORIZON][WI_N_STIM_ACTIVE];     //  5,120 B (Nesterov point y_k / stashed du_k)
    float   s_r0[WI_N_MODES];                          //    256 B
    float   s_a0[WI_N_MODES];                          //    256 B
    float   s_a_cur[WI_N_MODES];                       //    256 B
    float   s_bias[WI_N_MODES];                        //    256 B
    float   s_target[WI_N_MODES];                      //    256 B
    float   s_lam[WI_N_MODES];                         //    256 B
    float   s_gz[WI_N_MODES];                          //    256 B
    float   s_mu[WI_N_MODES];                          //    256 B
    float   s_u_prev[WI_N_STIM_ACTIVE];                //    512 B
    float   s_warp_buf[16];                            //     64 B
    float   s_step_size;                               //      4 B
    float   s_restart_dot;                             //      4 B
};

static_assert(sizeof(MpcFistaSharedMem) <= 48u * 1024u,
              "MpcFistaSharedMem must fit within 48 KB default shared memory on SM75..SM90");

// ============================================================================
// Kernel 0: Initialize Zap-Cadence Cortical Surrogate Model & State Buffers
// ============================================================================
__global__ void stage2_init_model_kernel(
    float* __restrict__ d_A,
    float* __restrict__ d_B,
    float* __restrict__ d_bias,
    float* __restrict__ d_adapt,
    float* __restrict__ d_rate_accum,
    float* __restrict__ d_rls_p_diag,
    float* __restrict__ d_mode_err_ema,
    float* __restrict__ d_rls_err_ema,
    float* __restrict__ d_sigma_max
) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;

    // Initialize A [64 x 64 = 4096]: calm 3x3 Moore cortical persistence
    if (tid < WI_N_MODES * WI_N_MODES) {
        const int i = tid / WI_N_MODES;
        const int j = tid % WI_N_MODES;
        const int dx = abs((i & 7) - (j & 7));
        const int dy = abs((i >> 3) - (j >> 3));

        float val = 0.0f;
        if (i == j) {
            val = kADiagPrior;
        } else if (dx + dy == 1) {
            val = kACardPrior;
        } else if (dx == 1 && dy == 1) {
            val = kADiagNbrPrior;
        }
        d_A[tid] = val;
    }

    // Initialize B [64 x 128 = 8192]: strictly non-negative local stim-to-mode gain
    if (tid < WI_N_MODES * WI_N_STIM_ACTIVE) {
        const int row = tid / WI_N_STIM_ACTIVE;
        const int j   = tid % WI_N_STIM_ACTIVE;
        d_B[tid] = b_spatial_prior(row, j);
    }

    if (tid < WI_N_MODES) {
        d_bias[tid]         = kBiasPrior;
        d_adapt[tid]        = 0.0f;
        d_rate_accum[tid]   = kAccumSentinel;
        d_mode_err_ema[tid] = 1.0f;
    }
    if (tid < kRlsFeatDim) {
        d_rls_p_diag[tid] = 0.5f;
    }
    if (tid == 0) {
        d_rls_err_ema[0] = 1.0f;
        d_sigma_max[0]   = 0.692f;
    }
}

// ============================================================================
// Kernel 1a (Listen Ticks, is_zap_applied == 0):
//   Inter-zap firing-rate accumulator and applied Zap current latch.
//   Does not run RLS updates or inflate d_rls_p_diag on listen ticks.
//
// Grid: 1 block, Block: 128 threads (4 warps, 16 B shared mem, ~2 us)
// ============================================================================
__global__ void stage2_listen_accum_kernel(
    const float* __restrict__ d_demixed_modes,
    const float* __restrict__ d_applied_u,
    const int32_t* __restrict__ d_samples_since_pulse,
    int32_t abl_no_held_skip,
    float* __restrict__ d_rate_accum,
    float* __restrict__ d_prev_u
) {
    const int tid  = threadIdx.x; // 0..127
    const int warp = tid >> 5;    // 0..3
    const int lane = tid & 31;

    __shared__ float s_warp_u[4];

    // 1. Accumulate clean post-pulse demixed mode rates into d_rate_accum[0..63]
    //    only after the 3.0 ms causal ERAASR artifact-hold window has cleared.
    const int32_t ssp_after = (d_samples_since_pulse != nullptr)
        ? d_samples_since_pulse[0]
        : 1000000;
    if (tid < WI_N_MODES && (abl_no_held_skip != 0 || ssp_after > WI_CAUSAL_ERAASR_LEN)) {
        const float r_curr = (d_demixed_modes != nullptr)
                             ? sanitize_float(d_demixed_modes[tid], 0.0f, 300.0f, 0.0f)
                             : 0.0f;
        const float acc = d_rate_accum[tid];
        if (acc < 0.0f) {
            d_rate_accum[tid] = r_curr;
        } else {
            d_rate_accum[tid] = sanitize_float(0.82f * acc + 0.18f * r_curr, 0.0f, 300.0f, r_curr);
        }
    }

    // 2. Latch exact applied Zap current into d_prev_u ONLY when d_applied_u has non-zero energy
    const float u_in = (d_applied_u != nullptr)
                       ? sanitize_float(d_applied_u[tid], 0.0f, 200.0f, 0.0f)
                       : 0.0f;
    const float w_sum = warp_reduce_sum(u_in);
    if (lane == 0) {
        s_warp_u[warp] = w_sum;
    }
    __syncthreads();

    const float tot_u = s_warp_u[0] + s_warp_u[1] + s_warp_u[2] + s_warp_u[3];
    if (tot_u > 1e-3f) {
        d_prev_u[tid] = u_in;
    }
}

// ============================================================================
// Kernel 1b (Zap-Cadence RLS, is_zap_applied == 1 only):
//   - Per-row local LM denominator over 3x3 Moore A + mdist<=1 B
//   - Non-negative B >= 0 (B[prim_m(j), j] >= 0.04, B == 0 for mdist >= 2)
//   - Excitation-gated covariance freeze when u_prev[j] < 0.25 uA
//   - 3x3 Moore A_t (diag [0, 1.15], neighbors [-0.15, 0.35], asymmetric,
//     weak 0.001 prior pull when |err| < 3 Hz)
//   - Per-mode disturbance EMA d_mode_err_ema[m] + global RMS telemetry
//   - Normalized [0, 1] habituation tracker d_adapt[m] (tau ~ 800 ms)
//
// Grid: 1 block, Block: 512 threads (8 threads per mode row i = 0..63)
// Static shared memory: ~2.6 KB
// ============================================================================
__global__ __launch_bounds__(512, 1)
void stage2_rls_update_kernel(
    const float* __restrict__ d_demixed_modes,
    const float* __restrict__ d_applied_u,
    float rls_forgetting,
    int32_t tdm_period_ticks,
    float* __restrict__ d_A,
    float* __restrict__ d_B,
    float* __restrict__ d_bias,
    float* __restrict__ d_adapt,
    float* __restrict__ d_prev_rates,
    float* __restrict__ d_rate_accum,
    float* __restrict__ d_prev_u,
    float* __restrict__ d_rls_p_diag,
    float* __restrict__ d_mode_err_ema,
    float* __restrict__ d_rls_err_ema
) {
    const int tid  = threadIdx.x; // 0..511
    const int row  = tid >> 3;    // 0..63 (mode index)
    const int sub  = tid & 7;     // 0..7  (8 cooperating lanes per row)
    const int warp = tid >> 5;    // 0..15
    const int lane = tid & 31;

    __shared__ float s_r_prev[WI_N_MODES];
    __shared__ float s_r_curr[WI_N_MODES];
    __shared__ float s_a_prev[WI_N_MODES];
    __shared__ float s_u_prev[WI_N_STIM_ACTIVE];
    __shared__ float s_p_diag[kRlsFeatDim];
    __shared__ float s_row_denom[WI_N_MODES];
    __shared__ float s_err[WI_N_MODES];
    __shared__ float s_warp_red[16];
    __shared__ int32_t s_cold_start;

    // 1. Load previous Zap-cadence state, accumulated inter-zap response, and diagonal precision
    if (tid < WI_N_MODES) {
        s_r_prev[tid] = sanitize_float(d_prev_rates[tid], 0.0f, 300.0f, 0.0f);
        const float r_dmx = (d_demixed_modes != nullptr)
                            ? sanitize_float(d_demixed_modes[tid], 0.0f, 300.0f, 0.0f)
                            : 0.0f;
        const float r_acc = d_rate_accum[tid];
        s_r_curr[tid] = (r_acc >= 0.0f)
                        ? sanitize_float(r_acc, 0.0f, 300.0f, r_dmx)
                        : r_dmx;
        s_a_prev[tid] = sanitize_float(d_adapt[tid], 0.0f, 1.0f, 0.0f);
    }
    if (tid < WI_N_STIM_ACTIVE) {
        s_u_prev[tid] = sanitize_float(d_prev_u[tid], 0.0f, 200.0f, 0.0f);
    }
    if (tid < kRlsFeatDim) {
        s_p_diag[tid] = sanitize_float(d_rls_p_diag[tid], 0.05f, 2.0f, 0.5f);
    }
    __syncthreads();

    // Cold-start guard: on first Zap cycle after reset() when prev_rates == 0 and prev_u == 0,
    // seed prev_rates and latch current applied_u cleanly without corrupting A, B, or bias.
    const float cold_val = (tid < WI_N_MODES)
                           ? s_r_prev[tid]
                           : ((tid < WI_N_MODES + WI_N_STIM_ACTIVE)
                              ? s_u_prev[tid - WI_N_MODES]
                              : 0.0f);
    const float w_cold = warp_reduce_sum(cold_val);
    if (lane == 0) {
        s_warp_red[warp] = w_cold;
    }
    __syncthreads();

    if (tid == 0) {
        float tot_prev = 0.0f;
        #pragma unroll
        for (int w = 0; w < 6; ++w) { // 192 features span warps 0..5
            tot_prev += s_warp_red[w];
        }
        s_cold_start = (tot_prev < 1e-3f) ? 1 : 0;
    }
    __syncthreads();

    if (s_cold_start != 0) {
        if (tid < WI_N_MODES) {
            d_prev_rates[tid] = s_r_curr[tid];
            d_rate_accum[tid] = kAccumSentinel;
        }
        if (tid < WI_N_STIM_ACTIVE) {
            const float u_app = (d_applied_u != nullptr)
                                ? sanitize_float(d_applied_u[tid], 0.0f, 200.0f, 0.0f)
                                : 0.0f;
            d_prev_u[tid] = u_app;
        }
        return;
    }

    const float lam = fminf(fmaxf(rls_forgetting, 0.90f), 0.9999f);
    const int rx = row & 7;
    const int ry = row >> 3;
    const int a_start = sub * 8;
    const int b_start = sub * 16;

    // 2. Per-row local RLS denominator (3x3 Moore A + mdist<=1 excited B + bias + LM floor)
    //    AND 1-step Zap-to-Zap prediction r_hat[row] = phi(A*r_prev + B*u_prev - gamma*a_prev + bias)
    float loc_pphi2 = 0.0f;
    float dot       = 0.0f;
    const float* A_row = d_A + row * WI_N_MODES;
    const float* B_row = d_B + row * WI_N_STIM_ACTIVE;

    #pragma unroll
    for (int j = a_start; j < a_start + 8; ++j) {
        const int dx = abs(rx - (j & 7));
        const int dy = abs(ry - (j >> 3));
        const float rv = s_r_prev[j];
        if (dx <= 1 && dy <= 1) {
            loc_pphi2 = fmaf(s_p_diag[j], rv * rv, loc_pphi2);
            dot = fmaf(A_row[j], rv, dot);
        }
    }
    #pragma unroll 4
    for (int j = b_start; j < b_start + 16; ++j) {
        const int prim_m = j >> 1;
        const int mdist = abs(rx - (prim_m & 7)) + abs(ry - (prim_m >> 3));
        if (mdist <= 1) {
            const float uv = s_u_prev[j];
            dot = fmaf(B_row[j], uv, dot);
            if (uv >= kMinStimExcitUA) {
                loc_pphi2 = fmaf(s_p_diag[WI_N_MODES + j], uv * uv, loc_pphi2);
            }
        }
    }

    // Width-8 sub-warp reductions (all 8 lanes per row stay within one warp)
    loc_pphi2 += __shfl_down_sync(0xFFFFFFFFu, loc_pphi2, 4, 8);
    loc_pphi2 += __shfl_down_sync(0xFFFFFFFFu, loc_pphi2, 2, 8);
    loc_pphi2 += __shfl_down_sync(0xFFFFFFFFu, loc_pphi2, 1, 8);

    dot += __shfl_down_sync(0xFFFFFFFFu, dot, 4, 8);
    dot += __shfl_down_sync(0xFFFFFFFFu, dot, 2, 8);
    dot += __shfl_down_sync(0xFFFFFFFFu, dot, 1, 8);

    if (sub == 0) {
        const float p_bias = s_p_diag[WI_N_MODES + WI_N_STIM_ACTIVE];
        s_row_denom[row] = lam + loc_pphi2 + p_bias + kLmFloor;

        const float z = dot - kGammaAdapt * s_a_prev[row] + d_bias[row];
        float dphi_unused = 0.0f;
        const float pred = smooth_softplus(z, dphi_unused);
        const float err  = sanitize_float(s_r_curr[row] - pred, -200.0f, 200.0f, 0.0f);
        s_err[row] = err;
    }
    __syncthreads();

    const float dt_scale = fminf(fmaxf(static_cast<float>(tdm_period_ticks) * 0.05f, 0.25f), 2.0f);

    // 3. Update per-mode one-sided positive disturbance bound d_mode_err_ema[m].
    //    Asymmetric attack (0.25/0.75) / dt-scaled decay EMA: tracks hyperexcitability onset
    //    within 2-3 Zaps while rejecting single-tick Poisson outliers and boot-warmup cold start
    //    (s_r_prev < 1.5 Hz on first Zap). For upper-barrier safety h(x) = r_ceil - c^T x >= 0,
    //    only positive unmodeled excitation (r_curr > pred) threatens the barrier.
    if (tid < WI_N_MODES) {
        const float pos_e   = fminf(fmaxf(s_err[tid], 0.0f), 100.0f);
        const float prev_me = sanitize_float(d_mode_err_ema[tid], 0.0f, 100.0f, 0.5f);
        const float dec_w   = 1.0f - 0.10f * dt_scale;
        const float next_me = (s_r_prev[tid] < 1.5f)
                              ? prev_me
                              : ((pos_e > prev_me)
                                    ? (0.75f * prev_me + 0.25f * pos_e)
                                    : (dec_w * prev_me + (1.0f - dec_w) * pos_e));
        d_mode_err_ema[tid] = sanitize_float(next_me, 0.0f, 100.0f, 0.5f);
    }

    const float e_sq = (tid < WI_N_MODES) ? (s_err[tid] * s_err[tid]) : 0.0f;
    const float w_esq = warp_reduce_sum(e_sq);
    if (lane == 0) {
        s_warp_red[warp] = w_esq;
    }
    __syncthreads();

    if (tid == 0) {
        const float tot_esq = s_warp_red[0] + s_warp_red[1]; // threads 0..63 in warps 0..1
        const float rms_err = sqrtf(fmaxf(tot_esq * (1.0f / static_cast<float>(WI_N_MODES)), 0.0f));
        const float prev_ema = sanitize_float(d_rls_err_ema[0], 0.0f, 100.0f, 1.0f);
        const float new_ema  = 0.85f * prev_ema + 0.15f * fminf(rms_err, 100.0f);
        d_rls_err_ema[0] = sanitize_float(new_ema, 0.0f, 100.0f, 1.0f);
    }

    // 4. Unpinned 3x3 Moore A_t update + Strictly Physical B >= 0 update + Bias update
    const float denom_row = s_row_denom[row];
    const float raw_err   = s_err[row];
    const float e_clip    = fminf(fmaxf(raw_err, -40.0f), 40.0f);
    const float inv_denom = 1.0f / denom_row;

    // Weak prior pull on calm low-rate modes (< 22 Hz) and 0.002 L2 prior pull on off-diagonals
    // when r_curr < 25 Hz && |err| < 5 Hz prevents random-walk sigma_max(A) drift over 100k+ ticks,
    // while keeping A_t responsive during hyperexcitability.
    const bool mode_calm      = (s_r_curr[row] < 22.0f && s_r_prev[row] < 22.0f);
    const bool prim_unexcited = (s_u_prev[row * 2] < kMinStimExcitUA)
                             && (s_u_prev[row * 2 + 1] < kMinStimExcitUA);
    const float boot_gate     = (s_r_prev[row] < 1.5f) ? 0.0f : 1.0f;
    float a_reg               = mode_calm ? (0.008f * dt_scale) : ((fabsf(raw_err) < 3.0f) ? 0.001f : 0.0f);
    if (prim_unexcited) {
        a_reg = fmaxf(a_reg, 0.006f * dt_scale);
    }
    float a_off_extra         = (s_r_curr[row] < 25.0f && fabsf(raw_err) < 5.0f) ? 0.002f : 0.0f;
    a_off_extra               = fmaxf(a_off_extra, 0.002f * dt_scale);
    const float step_a_d     = (0.45f * e_clip) * inv_denom * boot_gate;
    const float step_a_n     = (0.35f * e_clip) * inv_denom * boot_gate;
    const float step_b       = (0.50f * e_clip) * inv_denom * boot_gate;
    constexpr float kRestCenterHz = 9.5f;

    // Centered regressor (r_prev - 9.5 Hz) prevents resting DC baseline from leaking into A_t
    // and inflating sigma_max(A_t) > 1.0 on calm cortex; shift bias equivalently.
    float delta_a_sum = 0.0f;
    float* A_row_mut = d_A + row * WI_N_MODES;
    #pragma unroll
    for (int j = a_start; j < a_start + 8; ++j) {
        const int dx = abs(rx - (j & 7));
        const int dy = abs(ry - (j >> 3));
        float a_old = A_row_mut[j];
        float a_val = a_old;
        const float raw_dev = s_r_prev[j] - kRestCenterHz;
        const float r_dev = (fabsf(raw_dev) > 3.0f) ? raw_dev : 0.0f;
        if (dx > 1 || dy > 1) {
            a_val = 0.0f;
        } else if (j == row) {
            a_val = a_val + a_reg * (kADiagPrior - a_val) + step_a_d * s_p_diag[j] * r_dev;
            a_val = sanitize_float(a_val, 0.0f, 1.15f, kADiagPrior);
            delta_a_sum += (a_val - a_old);
        } else {
            const float nbr_prior = (dx + dy == 1) ? kACardPrior : kADiagNbrPrior;
            a_val = a_val + (a_reg + a_off_extra) * (nbr_prior - a_val) + step_a_n * s_p_diag[j] * r_dev;
            a_val = sanitize_float(a_val, -0.15f, 0.20f, nbr_prior);
            delta_a_sum += (a_val - a_old);
        }
        A_row_mut[j] = a_val;
    }
    // Sum row's delta_a across its 8 cooperating lanes to keep A*r_rest + bias invariant
    delta_a_sum += __shfl_down_sync(0xFFFFFFFFu, delta_a_sum, 4, 8);
    delta_a_sum += __shfl_down_sync(0xFFFFFFFFu, delta_a_sum, 2, 8);
    delta_a_sum += __shfl_down_sync(0xFFFFFFFFu, delta_a_sum, 1, 8);

    float* B_row_mut = d_B + row * WI_N_STIM_ACTIVE;
    #pragma unroll 4
    for (int j = b_start; j < b_start + 16; ++j) {
        const int prim_m = j >> 1;
        const int mdist  = abs(rx - (prim_m & 7)) + abs(ry - (prim_m >> 3));
        if (mdist >= 2) {
            // Keep B[row, j] strictly 0 for mdist >= 2 to prevent cross-mode co-inflation.
            B_row_mut[j] = 0.0f;
            continue;
        }
        float b_val = B_row_mut[j];
        const float uv = s_u_prev[j];
        const float b_pr = b_spatial_prior(row, j);
        if (prim_m == row) {
            // Full adaptive learning [0.04, 0.80] on primary channels (fading & micromotion compensation)
            if (uv >= kMinStimExcitUA) {
                b_val += step_b * s_p_diag[WI_N_MODES + j] * uv;
            } else {
                // Soft Tikhonov pull toward physical spatial prior ONLY on unexcited primary channels
                b_val += 0.002f * (b_pr - b_val);
            }
            B_row_mut[j] = sanitize_float(b_val, kBPrimaryFloor, kBPrimaryMax, b_pr);
        } else {
            // mdist == 1 (cardinal neighbors): attenuated 0.12x step + gentle 0.01 prior pull + strict 0.030 cap
            b_val += 0.01f * (b_pr - b_val);
            if (uv >= kMinStimExcitUA) {
                b_val += (0.12f * step_b) * s_p_diag[WI_N_MODES + j] * uv;
            }
            B_row_mut[j] = sanitize_float(b_val, 0.0f, kBNeighborMax, b_pr);
        }
    }

    if (sub == 0) {
        const float b_old = d_bias[row];
        float b0 = b_old - delta_a_sum * kRestCenterHz
                 + (12.0f * e_clip * inv_denom) * s_p_diag[WI_N_MODES + WI_N_STIM_ACTIVE];
        if (prim_unexcited && s_r_curr[row] < 15.0f) {
            // Gentle prior pull on unexcited/calm surround modes kills 100k-tick surround uA creep
            b0 += 0.005f * (kBiasPrior - b_old);
        }
        d_bias[row] = sanitize_float(b0, -8.0f, 20.0f, kBiasPrior);
    }

    // 5. Excitation-gated bounded RLS precision update (freezes quiet/throttled channels)
    if (tid < kRlsFeatDim) {
        const float p_val = s_p_diag[tid];
        float p_new = p_val;
        if (tid < WI_N_MODES) {
            const float rv = s_r_prev[tid];
            if (rv >= 1.0f) {
                const float d_eff = s_row_denom[tid];
                p_new = (p_val - (p_val * p_val * rv * rv) / d_eff) / lam;
            }
        } else if (tid < WI_N_MODES + WI_N_STIM_ACTIVE) {
            const int j = tid - WI_N_MODES;
            const float uv = s_u_prev[j];
            if (uv >= kMinStimExcitUA) {
                const float d_eff = s_row_denom[j >> 1];
                p_new = (p_val - (p_val * p_val * uv * uv) / d_eff) / lam;
            }
            // Else u_prev[j] < 0.25 uA -> freeze p_diag[WI_N_MODES + j]
        } else {
            const float phi2_b = 144.0f; // matches 12.0f effective bias scaling
            const float d_eff  = lam + p_val * phi2_b + 400.0f;
            p_new = (p_val - (p_val * p_val * phi2_b) / d_eff) / lam;
        }
        d_rls_p_diag[tid] = sanitize_float(p_new, 0.05f, 2.0f, 0.5f);
    }

    // 6. Smooth [0, 1] habituation tracker + Zap-cadence state roll + exact next-Zap latch
    if (tid < WI_N_MODES) {
        const float exc_over_base = fmaxf(s_r_curr[tid] - kAdaptRateFloor, 0.0f);
        const float rho_adapt = 1.0f - (1.0f - kRhoAdapt) * dt_scale;
        const float eta_adapt = kEtaAdapt * dt_scale;
        const float a_next = rho_adapt * s_a_prev[tid] + eta_adapt * exc_over_base;
        d_adapt[tid]      = sanitize_float(a_next, 0.0f, 1.0f, 0.0f);
        d_prev_rates[tid] = s_r_curr[tid];
        d_rate_accum[tid] = kAccumSentinel; // Start fresh inter-zap accumulation on next listen tick
    }
    if (tid < WI_N_STIM_ACTIVE) {
        // Latch applied Zap current for the upcoming TDM cycle (without IIR attenuation)
        const float u_app = (d_applied_u != nullptr)
                            ? sanitize_float(d_applied_u[tid], 0.0f, 200.0f, 0.0f)
                            : 0.0f;
        d_prev_u[tid] = u_app;
    }
}

// ============================================================================
// Kernel 2: 5-Iteration Symmetric Power Iteration on A_t^T A_t
//           Seeded from column squared-L2 norms so localized 2x2 focal
//           hotspots converge to <0.5% error in 5 iterations.
//
// Grid: 1 block, Block: 256 threads (4 threads per row/col, padded against bank conflicts)
// Static shared memory: ~17.2 KB (<= 48 KB)
// ============================================================================
__global__ void stage2_sigma_max_kernel(
    const float* __restrict__ d_A,
    float* __restrict__ d_sigma_max
) {
    const int tid  = threadIdx.x; // 0..255
    const int idx  = tid >> 2;    // 0..63
    const int sub  = tid & 3;     // 0..3
    const int warp = tid >> 5;    // 0..7
    const int lane = tid & 31;

    __shared__ float s_A[WI_N_MODES][WI_N_MODES + 1]; // +1 padding eliminates 4-way bank conflicts
    __shared__ float s_v[WI_N_MODES];
    __shared__ float s_w[WI_N_MODES];
    __shared__ float s_warp_red[8];
    __shared__ float s_inv_norm;

    // Coalesced load of A (4096 floats / 256 threads = 16 floats/thread)
    #pragma unroll 4
    for (int k = tid; k < WI_N_MODES * WI_N_MODES; k += 256) {
        s_A[k >> 6][k & 63] = sanitize_float(d_A[k], -5.0f, 5.0f, 0.0f);
    }
    __syncthreads();

    const int k_start = sub * 16;

    // Seed initial right singular vector from column squared-L2 norms (targets focal hotspots)
    float col_sq = 0.0f;
    #pragma unroll 4
    for (int i = k_start; i < k_start + 16; ++i) {
        const float a = s_A[i][idx];
        col_sq = fmaf(a, a, col_sq);
    }
    col_sq += __shfl_down_sync(0xFFFFFFFFu, col_sq, 2, 4);
    col_sq += __shfl_down_sync(0xFFFFFFFFu, col_sq, 1, 4);

    const float v0    = (sub == 0) ? (col_sq + 1e-4f) : 0.0f;
    const float w_vsq = warp_reduce_sum(v0 * v0);
    if (lane == 0) {
        s_warp_red[warp] = w_vsq;
    }
    __syncthreads();

    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_warp_red[w];
        s_inv_norm = (tot > 1e-12f) ? rsqrtf(tot) : 0.0f;
    }
    __syncthreads();

    if (sub == 0) {
        s_v[idx] = (s_inv_norm > 0.0f) ? (v0 * s_inv_norm) : 0.125f;
    }
    __syncthreads();

    // 5 symmetric power iterations on A^T A: v <- normalize(A^T (A v))
    #pragma unroll
    for (int iter = 0; iter < 5; ++iter) {
        // w = A * v
        float av = 0.0f;
        #pragma unroll 4
        for (int j = k_start; j < k_start + 16; ++j) {
            av = fmaf(s_A[idx][j], s_v[j], av);
        }
        av += __shfl_down_sync(0xFFFFFFFFu, av, 2, 4);
        av += __shfl_down_sync(0xFFFFFFFFu, av, 1, 4);
        if (sub == 0) {
            s_w[idx] = av;
        }
        __syncthreads();

        // u = A^T * w
        float atw = 0.0f;
        #pragma unroll 4
        for (int i = k_start; i < k_start + 16; ++i) {
            atw = fmaf(s_A[i][idx], s_w[i], atw);
        }
        atw += __shfl_down_sync(0xFFFFFFFFu, atw, 2, 4);
        atw += __shfl_down_sync(0xFFFFFFFFu, atw, 1, 4);

        const float u_sq  = (sub == 0) ? (atw * atw) : 0.0f;
        const float w_usq = warp_reduce_sum(u_sq);
        if (lane == 0) {
            s_warp_red[warp] = w_usq;
        }
        __syncthreads();

        if (tid == 0) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) tot += s_warp_red[w];
            s_inv_norm = (tot > 1e-12f) ? rsqrtf(tot) : 0.0f;
        }
        __syncthreads();

        if (sub == 0) {
            s_v[idx] = (s_inv_norm > 0.0f) ? (atw * s_inv_norm) : 0.125f;
        }
        __syncthreads();
    }

    // Final Rayleigh estimate ||A * v||_2 after 5 full power iterations
    float av_final = 0.0f;
    #pragma unroll 4
    for (int j = k_start; j < k_start + 16; ++j) {
        av_final = fmaf(s_A[idx][j], s_v[j], av_final);
    }
    av_final += __shfl_down_sync(0xFFFFFFFFu, av_final, 2, 4);
    av_final += __shfl_down_sync(0xFFFFFFFFu, av_final, 1, 4);

    const float f_sq  = (sub == 0) ? (av_final * av_final) : 0.0f;
    const float w_fsq = warp_reduce_sum(f_sq);
    if (lane == 0) {
        s_warp_red[warp] = w_fsq;
    }
    __syncthreads();

    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_warp_red[w];
        const float sigma = sqrtf(fmaxf(tot, 0.0f));
        d_sigma_max[0] = sanitize_float(sigma, 0.0f, 10.0f, 0.692f);
    }
}

// ============================================================================
// Kernel 3 (Pre-Zap Slot, is_zap_next == 1 only):
//   Mode dispatch and fused unrolled adjoint FISTA MPC over H = WI_MPC_HORIZON (10)
//   Zap-cadence steps with O'Donoghue & Candes (2015) adaptive gradient restart
//   and geometric Lipschitz step size.
//
// Grid: 1 block, Block: 512 threads (16 warps, padded __half2)
// Static shared memory: sizeof(MpcFistaSharedMem) = 41,800 B (~40.82 KB <= 48 KB)
// ============================================================================
__global__ __launch_bounds__(512, 1)
void stage2_mpc_fista_kernel(
    const float* __restrict__ d_A,
    const float* __restrict__ d_B,
    const float* __restrict__ d_bias,
    const float* __restrict__ d_adapt,
    const float* __restrict__ d_demixed_modes,
    const float* __restrict__ d_rate_accum,
    const float* __restrict__ d_prev_u,
    const float* __restrict__ d_target_modes,
    const float* __restrict__ d_sigma_max,
    int32_t mode_enum,
    int32_t mpc_iters,
    int32_t tdm_period_ticks,
    float q_weight,
    float r_weight,
    float smooth_weight,
    float max_current_uA,
    float open_loop_peak_uA,
    float* __restrict__ d_u_plan,
    float* __restrict__ d_u_nom
) {
    const int tid = threadIdx.x; // 0..511
    const float u_max = fmaxf(max_current_uA, 1.0f);
    const float dt_scale = fminf(fmaxf(static_cast<float>(tdm_period_ticks) * 0.05f, 0.25f), 2.0f);
    const float rho_adapt_eff = 1.0f - (1.0f - kRhoAdapt) * dt_scale;
    const float eta_adapt_eff = kEtaAdapt * dt_scale;

    // Calibrated open-loop and static-clamp baselines (baseline-subtracted)
    if (mode_enum == WI_MODE_OPEN_LOOP || mode_enum == WI_MODE_STATIC_CLAMP) {
        if (tid < WI_N_STIM_ACTIVE) {
            const int prim_m = tid >> 1; // 2 stim electrodes per 8x8 spatial mode
            const float r_star = sanitize_float(d_target_modes[prim_m], 0.0f, 300.0f, 0.0f);
            const float frac   = fminf(fmaxf((r_star - 10.0f) * (1.0f / 35.0f), 0.0f), 1.0f);
            float u_ol;
            if (mode_enum == WI_MODE_OPEN_LOOP) {
                const float peak = sanitize_float(open_loop_peak_uA, 0.0f, 100.0f, 10.0f);
                u_ol = frac * peak;
                d_u_nom[tid] = sanitize_float(u_ol, 0.0f, 100.0f, 0.0f);
            } else {
                u_ol = frac * u_max;
                d_u_nom[tid] = sanitize_float(u_ol, 0.0f, u_max, 0.0f);
            }
        }
        return;
    }

    // Closed-loop fused shared-memory adjoint FISTA MPC
    // (WI_MODE_UNSHIELDED_MPC, WI_MODE_SHIELDED_CBF, WI_MODE_SIMPLE_RATE_CLAMP)
    __shared__ MpcFistaSharedMem sm;

    // 1. Cooperative coalesced loads into shared memory (512 threads, vectorized __half2 packing)
    #pragma unroll
    for (int idx = tid; idx < WI_N_MODES * (WI_N_MODES / 2); idx += 512) {
        const float a0 = sanitize_float(d_A[idx * 2],     -5.0f, 5.0f, 0.0f);
        const float a1 = sanitize_float(d_A[idx * 2 + 1], -5.0f, 5.0f, 0.0f);
        sm.s_A[idx >> 5][idx & 31] = __floats2half2_rn(a0, a1);
    }
    #pragma unroll
    for (int idx = tid; idx < WI_N_MODES * (WI_N_STIM_ACTIVE / 2); idx += 512) {
        const float b0 = sanitize_float(d_B[idx * 2],     0.0f, 5.0f, 0.0f);
        const float b1 = sanitize_float(d_B[idx * 2 + 1], 0.0f, 5.0f, 0.0f);
        sm.s_B[idx >> 6][idx & 63] = __floats2half2_rn(b0, b1);
    }
    #pragma unroll
    for (int idx = tid; idx < WI_MPC_HORIZON * WI_N_STIM_ACTIVE; idx += 512) {
        const int k = idx / WI_N_STIM_ACTIVE;
        const int j = idx % WI_N_STIM_ACTIVE;
        const float u_init = sanitize_float(d_u_plan[idx], 0.0f, u_max, 0.0f);
        sm.s_u[k][j] = u_init;
        sm.s_y[k][j] = u_init;
    }
    if (tid < WI_N_STIM_ACTIVE) {
        sm.s_u_prev[tid] = sanitize_float(d_prev_u[tid], 0.0f, u_max, 0.0f);
    }
    if (tid < WI_N_MODES) {
        const float r_dmx = (d_demixed_modes != nullptr)
                            ? sanitize_float(d_demixed_modes[tid], 0.0f, 300.0f, 0.0f)
                            : 0.0f;
        const float r_acc = d_rate_accum[tid];
        sm.s_r0[tid]     = (r_acc >= 0.0f)
                           ? sanitize_float(0.5f * r_acc + 0.5f * r_dmx, 0.0f, 300.0f, r_dmx)
                           : r_dmx;
        sm.s_a0[tid]     = sanitize_float(d_adapt[tid], 0.0f, 1.0f, 0.0f);
        sm.s_bias[tid]   = sanitize_float(d_bias[tid], -8.0f, 20.0f, kBiasPrior);
        sm.s_target[tid] = sanitize_float(d_target_modes[tid], 0.0f, 300.0f, 0.0f);
    }
    __syncthreads();

    // 2. Spectral-norm Lipschitz bound L_est (geometric sum using sigma_actual >= 0.5)
    const int warp  = tid >> 5;  // 0..15
    const int lane  = tid & 31;
    const int e_idx = tid >> 3;  // 0..63 (8 threads per mode row / stim pair)
    const int e_sub = tid & 7;   // 0..7
    const int i_lo8 = e_sub * 8; // 8 rows or 8 half2 pairs per thread

    // Column L1 norm max across 128 cols (64 pairs x 8 threads/pair = 8 rows/thread)
    float c0 = 0.0f, c1 = 0.0f;
    #pragma unroll
    for (int i = i_lo8; i < i_lo8 + 8; ++i) {
        const float2 b2 = __half22float2(sm.s_B[i][e_idx]);
        c0 += fabsf(b2.x);
        c1 += fabsf(b2.y);
    }
    c0 += __shfl_down_sync(0xFFFFFFFFu, c0, 4, 8);
    c0 += __shfl_down_sync(0xFFFFFFFFu, c0, 2, 8);
    c0 += __shfl_down_sync(0xFFFFFFFFu, c0, 1, 8);
    c1 += __shfl_down_sync(0xFFFFFFFFu, c1, 4, 8);
    c1 += __shfl_down_sync(0xFFFFFFFFu, c1, 2, 8);
    c1 += __shfl_down_sync(0xFFFFFFFFu, c1, 1, 8);
    const float w_col_max = warp_reduce_max((e_sub == 0) ? fmaxf(c0, c1) : 0.0f);
    if (lane == 0) sm.s_warp_buf[warp] = w_col_max;
    __syncthreads();

    float max_col_l1 = 0.0f;
    if (tid == 0) {
        #pragma unroll
        for (int w = 0; w < 16; ++w) max_col_l1 = fmaxf(max_col_l1, sm.s_warp_buf[w]);
    }
    __syncthreads();

    // Row L1 norm max across 64 rows (64 rows x 8 threads/row = 8 half2/thread)
    float rsum = 0.0f;
    #pragma unroll
    for (int jp = i_lo8; jp < i_lo8 + 8; ++jp) {
        const float2 b2 = __half22float2(sm.s_B[e_idx][jp]);
        rsum += fabsf(b2.x) + fabsf(b2.y);
    }
    rsum += __shfl_down_sync(0xFFFFFFFFu, rsum, 4, 8);
    rsum += __shfl_down_sync(0xFFFFFFFFu, rsum, 2, 8);
    rsum += __shfl_down_sync(0xFFFFFFFFu, rsum, 1, 8);
    const float w_row_max = warp_reduce_max((e_sub == 0) ? rsum : 0.0f);
    if (lane == 0) sm.s_warp_buf[warp] = w_row_max;
    __syncthreads();

    const float Q = fmaxf(q_weight, 1e-4f);
    const float R = fmaxf(r_weight, 0.0f);
    const float S = fmaxf(smooth_weight, 0.0f);

    if (tid == 0) {
        float max_row_l1 = 0.0f;
        #pragma unroll
        for (int w = 0; w < 16; ++w) max_row_l1 = fmaxf(max_row_l1, sm.s_warp_buf[w]);

        const float sigma_actual = fmaxf(sanitize_float(d_sigma_max[0], 0.0f, 5.0f, 0.692f), 0.5f);
        float amp_h = 0.0f;
        float s_pow = 1.0f;
        #pragma unroll
        for (int d = 0; d < WI_MPC_HORIZON; ++d) {
            amp_h += s_pow;
            s_pow *= sigma_actual;
        }
        amp_h = fminf(amp_h, 1000.0f);

        const float b_spec = fmaxf(max_col_l1 * max_row_l1, 1e-4f);
        const float L_est  = Q * b_spec * (amp_h * amp_h) + R + 4.0f * S + 0.05f;
        sm.s_step_size = 1.0f / L_est;
    }
    __syncthreads();
    const float step_size = sm.s_step_size;

    // 3. Warm-Started Projected FISTA Loop with O'Donoghue & Candes (2015) Gradient Restart
    const int n_iters   = (mpc_iters < 1) ? 1 : ((mpc_iters > 16) ? 16 : mpc_iters);
    const int a_pair_lo = e_sub * 4; // 4 half2 = 8 floats per thread
    const int b_pair_lo = e_sub * 8; // 8 half2 = 16 floats per thread
    const int at_pair   = tid >> 4;  // 0..31 (32 mode pairs for A^T)
    const int at_sub    = tid & 15;  // 0..15 (16 threads/pair -> 4 rows/thread)
    const int at_i_lo   = at_sub * 4;

    float t_fista = 1.0f;

    for (int iter = 0; iter < n_iters; ++iter) {
        // --- (a) Forward Rollout over H = 10 Zap-Cadence Steps ---
        if (tid < WI_N_MODES) {
            sm.s_a_cur[tid] = sm.s_a0[tid];
        }
        __syncthreads();

        for (int k = 0; k < WI_MPC_HORIZON; ++k) {
            const float* r_in = (k == 0) ? sm.s_r0 : sm.s_r[k - 1];
            const float* y_k  = sm.s_y[k];
            float acc = 0.0f;

            #pragma unroll
            for (int jp = a_pair_lo; jp < a_pair_lo + 4; ++jp) {
                const float2 a2 = __half22float2(sm.s_A[e_idx][jp]);
                acc = fmaf(a2.x, r_in[jp * 2], fmaf(a2.y, r_in[jp * 2 + 1], acc));
            }
            #pragma unroll
            for (int jp = b_pair_lo; jp < b_pair_lo + 8; ++jp) {
                const float2 b2 = __half22float2(sm.s_B[e_idx][jp]);
                acc = fmaf(b2.x, y_k[jp * 2], fmaf(b2.y, y_k[jp * 2 + 1], acc));
            }

            // Combine 8 threads per mode row in 3 warp shuffles
            acc += __shfl_down_sync(0xFFFFFFFFu, acc, 4, 8);
            acc += __shfl_down_sync(0xFFFFFFFFu, acc, 2, 8);
            acc += __shfl_down_sync(0xFFFFFFFFu, acc, 1, 8);

            if (e_sub == 0) {
                const float z = acc - kGammaAdapt * sm.s_a_cur[e_idx] + sm.s_bias[e_idx];
                float dphi = 0.0f;
                const float r_next = sanitize_float(smooth_softplus(z, dphi), 0.0f, 300.0f, 0.0f);
                sm.s_r[k][e_idx]    = r_next;
                sm.s_dphi[k][e_idx] = __float2half(dphi);

                const float exc_over_base = fmaxf(r_in[e_idx] - kAdaptRateFloor, 0.0f);
                sm.s_a_cur[e_idx] = sanitize_float(
                    rho_adapt_eff * sm.s_a_cur[e_idx] + eta_adapt_eff * exc_over_base,
                    0.0f, 1.0f, 0.0f
                );
            }
            __syncthreads();
        }

        // --- (b) Exact Backward Adjoint Pass ("Backprop-to-Input") + Projected Gradient Step ---
        if (tid < WI_N_MODES) {
            sm.s_lam[tid] = Q * (sm.s_r[WI_MPC_HORIZON - 1][tid] - sm.s_target[tid]);
            sm.s_mu[tid]  = 0.0f;
        }
        __syncthreads();

        float y_after_old0      = 0.0f;
        float y_after_old1      = 0.0f;
        float restart_dot_local = 0.0f;

        for (int k = WI_MPC_HORIZON - 1; k >= 0; --k) {
            // g_z = lam_{k+1} .* phi'(z_k)
            if (tid < WI_N_MODES) {
                sm.s_gz[tid] = sanitize_float(
                    sm.s_lam[tid] * __half2float(sm.s_dphi[k][tid]),
                    -1e4f, 1e4f, 0.0f
                );
            }
            __syncthreads();

            // Zero-conflict vectorized B^T * g_z (64 stim pairs x 8 threads/pair = 8 half2 FMAs/thread)
            float g0 = 0.0f;
            float g1 = 0.0f;
            #pragma unroll
            for (int i = i_lo8; i < i_lo8 + 8; ++i) {
                const float2 b2 = __half22float2(sm.s_B[i][e_idx]);
                const float gz  = sm.s_gz[i];
                g0 = fmaf(b2.x, gz, g0);
                g1 = fmaf(b2.y, gz, g1);
            }
            g0 += __shfl_down_sync(0xFFFFFFFFu, g0, 4, 8);
            g0 += __shfl_down_sync(0xFFFFFFFFu, g0, 2, 8);
            g0 += __shfl_down_sync(0xFFFFFFFFu, g0, 1, 8);
            g1 += __shfl_down_sync(0xFFFFFFFFu, g1, 4, 8);
            g1 += __shfl_down_sync(0xFFFFFFFFu, g1, 2, 8);
            g1 += __shfl_down_sync(0xFFFFFFFFu, g1, 1, 8);

            if (e_sub == 0) {
                const int j0 = e_idx * 2;
                const int j1 = j0 + 1;

                const float y0_old = sm.s_y[k][j0];
                const float y1_old = sm.s_y[k][j1];
                const float y0_bef = (k == 0) ? sm.s_u_prev[j0] : sm.s_y[k - 1][j0];
                const float y1_bef = (k == 0) ? sm.s_u_prev[j1] : sm.s_y[k - 1][j1];

                g0 += R * y0_old + S * (y0_old - y0_bef);
                g1 += R * y1_old + S * (y1_old - y1_bef);
                if (k < WI_MPC_HORIZON - 1) {
                    g0 -= S * (y_after_old0 - y0_old);
                    g1 -= S * (y_after_old1 - y1_old);
                }
                y_after_old0 = y0_old;
                y_after_old1 = y1_old;

                const float u0_old = sm.s_u[k][j0];
                const float u1_old = sm.s_u[k][j1];
                const float u0_new = sanitize_float(y0_old - step_size * g0, 0.0f, u_max, u0_old);
                const float u1_new = sanitize_float(y1_old - step_size * g1, 0.0f, u_max, u1_old);

                const float du0 = u0_new - u0_old;
                const float du1 = u1_new - u1_old;
                restart_dot_local = fmaf(y0_old - u0_new, du0, restart_dot_local);
                restart_dot_local = fmaf(y1_old - u1_new, du1, restart_dot_local);

                sm.s_u[k][j0] = u0_new;
                sm.s_u[k][j1] = u1_new;
                // Temporarily stash du = u_new - u_old in s_y[k] (s_y[k] is not read again for k' < k)
                sm.s_y[k][j0] = du0;
                sm.s_y[k][j1] = du1;
            }

            // Zero-conflict vectorized A^T * g_z (32 mode pairs x 16 threads/pair = 4 half2 FMAs/thread)
            if (k > 0) {
                float at0 = 0.0f;
                float at1 = 0.0f;
                #pragma unroll
                for (int i = at_i_lo; i < at_i_lo + 4; ++i) {
                    const float2 a2 = __half22float2(sm.s_A[i][at_pair]);
                    const float gz  = sm.s_gz[i];
                    at0 = fmaf(a2.x, gz, at0);
                    at1 = fmaf(a2.y, gz, at1);
                }
                at0 += __shfl_down_sync(0xFFFFFFFFu, at0, 8, 16);
                at0 += __shfl_down_sync(0xFFFFFFFFu, at0, 4, 16);
                at0 += __shfl_down_sync(0xFFFFFFFFu, at0, 2, 16);
                at0 += __shfl_down_sync(0xFFFFFFFFu, at0, 1, 16);
                at1 += __shfl_down_sync(0xFFFFFFFFu, at1, 8, 16);
                at1 += __shfl_down_sync(0xFFFFFFFFu, at1, 4, 16);
                at1 += __shfl_down_sync(0xFFFFFFFFu, at1, 2, 16);
                at1 += __shfl_down_sync(0xFFFFFFFFu, at1, 1, 16);

                if (at_sub == 0) {
                    const int m0 = at_pair * 2;
                    const int m1 = m0 + 1;
                    const float r0_prev  = sm.s_r[k - 1][m0];
                    const float r1_prev  = sm.s_r[k - 1][m1];
                    const float mu0_next = sm.s_mu[m0];
                    const float mu1_next = sm.s_mu[m1];
                    const float da0 = (r0_prev > kAdaptRateFloor) ? eta_adapt_eff : 0.0f;
                    const float da1 = (r1_prev > kAdaptRateFloor) ? eta_adapt_eff : 0.0f;

                    sm.s_lam[m0] = sanitize_float(
                        Q * (r0_prev - sm.s_target[m0]) + at0 + da0 * mu0_next, -1e4f, 1e4f, 0.0f
                    );
                    sm.s_lam[m1] = sanitize_float(
                        Q * (r1_prev - sm.s_target[m1]) + at1 + da1 * mu1_next, -1e4f, 1e4f, 0.0f
                    );
                    sm.s_mu[m0] = sanitize_float(
                        rho_adapt_eff * mu0_next - kGammaAdapt * sm.s_gz[m0], -1e4f, 1e4f, 0.0f
                    );
                    sm.s_mu[m1] = sanitize_float(
                        rho_adapt_eff * mu1_next - kGammaAdapt * sm.s_gz[m1], -1e4f, 1e4f, 0.0f
                    );
                }
            }
            __syncthreads();
        }

        // --- (c) Global O'Donoghue & Candes (2015) Adaptive Gradient Restart ---
        const float w_rdot = warp_reduce_sum(restart_dot_local);
        if (lane == 0) {
            sm.s_warp_buf[warp] = w_rdot;
        }
        __syncthreads();

        if (tid == 0) {
            float tot_rdot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 16; ++w) {
                tot_rdot += sm.s_warp_buf[w];
            }
            sm.s_restart_dot = tot_rdot;
        }
        __syncthreads();

        float beta_use = 0.0f;
        if (sm.s_restart_dot > 0.0f) {
            // Momentum overshot -> restart cleanly with zero momentum
            t_fista  = 1.0f;
            beta_use = 0.0f;
        } else {
            const float t_next = 0.5f * (1.0f + sqrtf(1.0f + 4.0f * t_fista * t_fista));
            beta_use = (t_fista - 1.0f) / t_next;
            t_fista  = t_next;
        }

        #pragma unroll
        for (int idx = tid; idx < WI_MPC_HORIZON * WI_N_STIM_ACTIVE; idx += 512) {
            const int k = idx / WI_N_STIM_ACTIVE;
            const int j = idx % WI_N_STIM_ACTIVE;
            const float u_cur = sm.s_u[k][j];
            const float du    = sm.s_y[k][j];
            sm.s_y[k][j] = sanitize_float(u_cur + beta_use * du, 0.0f, u_max, u_cur);
        }
        __syncthreads();
    }

    // 4. Emit first horizon step u_0 -> d_u_nom and shift d_u_plan forward by EXACTLY 1 Zap step
    if (tid < WI_N_STIM_ACTIVE) {
        d_u_nom[tid] = sanitize_float(sm.s_u[0][tid], 0.0f, u_max, 0.0f);
    }
    #pragma unroll
    for (int idx = tid; idx < WI_MPC_HORIZON * WI_N_STIM_ACTIVE; idx += 512) {
        const int k = idx / WI_N_STIM_ACTIVE;
        const int j = idx % WI_N_STIM_ACTIVE;
        const int src_k = (k < WI_MPC_HORIZON - 1) ? (k + 1) : (WI_MPC_HORIZON - 1);
        d_u_plan[idx] = sm.s_u[src_k][j];
    }
}

} // namespace

void Stage2MPC::init(const wi_engine_config_t& config, cudaStream_t stream) {
    destroy();
    g_abl_no_s2_held_skip.store(read_env_flag_01("WRITEIN_ABL_NO_S2_HELD_SKIP"), std::memory_order_release);
    cfg = config;
    open_loop_peak_uA = 10.0f;

    auto checked_alloc = [](float** ptr, size_t bytes, const char* name) -> bool {
        const cudaError_t err = cudaMalloc(reinterpret_cast<void**>(ptr), bytes);
        if (err != cudaSuccess) {
            std::fprintf(stderr, "Stage2MPC::init: cudaMalloc(%s, %zu bytes) failed: %s\n",
                         name, bytes, cudaGetErrorString(err));
            *ptr = nullptr;
            return false;
        }
        return true;
    };

    const bool ok =
        checked_alloc(&d_A,            static_cast<size_t>(WI_N_MODES * WI_N_MODES) * sizeof(float),       "d_A") &&
        checked_alloc(&d_B,            static_cast<size_t>(WI_N_MODES * WI_N_STIM_ACTIVE) * sizeof(float), "d_B") &&
        checked_alloc(&d_bias,         static_cast<size_t>(WI_N_MODES) * sizeof(float),                    "d_bias") &&
        checked_alloc(&d_adapt,        static_cast<size_t>(WI_N_MODES) * sizeof(float),                    "d_adapt") &&
        checked_alloc(&d_prev_rates,   static_cast<size_t>(WI_N_MODES) * sizeof(float),                    "d_prev_rates") &&
        checked_alloc(&d_rate_accum,   static_cast<size_t>(WI_N_MODES) * sizeof(float),                    "d_rate_accum") &&
        checked_alloc(&d_prev_u,       static_cast<size_t>(WI_N_STIM_ACTIVE) * sizeof(float),              "d_prev_u") &&
        checked_alloc(&d_rls_p_diag,   static_cast<size_t>(kRlsFeatDim) * sizeof(float),                   "d_rls_p_diag") &&
        checked_alloc(&d_target_modes, static_cast<size_t>(WI_N_MODES) * sizeof(float),                    "d_target_modes") &&
        checked_alloc(&d_u_plan,       static_cast<size_t>(WI_MPC_HORIZON * WI_N_STIM_ACTIVE) * sizeof(float), "d_u_plan") &&
        checked_alloc(&d_u_nom,        static_cast<size_t>(WI_N_STIM_ACTIVE) * sizeof(float),              "d_u_nom") &&
        checked_alloc(&d_rls_err_ema,  sizeof(float),                                                      "d_rls_err_ema") &&
        checked_alloc(&d_mode_err_ema, static_cast<size_t>(WI_N_MODES) * sizeof(float),                    "d_mode_err_ema") &&
        checked_alloc(&d_sigma_max,    sizeof(float),                                                      "d_sigma_max");

    if (!ok) {
        destroy();
        return;
    }

    reset(stream);
}

void Stage2MPC::destroy() {
    auto safe_free = [](float*& ptr) {
        if (ptr != nullptr) {
            cudaFree(ptr);
            ptr = nullptr;
        }
    };
    safe_free(d_A);
    safe_free(d_B);
    safe_free(d_bias);
    safe_free(d_adapt);
    safe_free(d_prev_rates);
    safe_free(d_rate_accum);
    safe_free(d_prev_u);
    safe_free(d_rls_p_diag);
    safe_free(d_target_modes);
    safe_free(d_u_plan);
    safe_free(d_u_nom);
    safe_free(d_rls_err_ema);
    safe_free(d_mode_err_ema);
    safe_free(d_sigma_max);
}

void Stage2MPC::reset(cudaStream_t stream) {
    if (d_A == nullptr) return;

    cudaMemsetAsync(d_prev_rates,   0, static_cast<size_t>(WI_N_MODES) * sizeof(float), stream);
    cudaMemsetAsync(d_prev_u,       0, static_cast<size_t>(WI_N_STIM_ACTIVE) * sizeof(float), stream);
    cudaMemsetAsync(d_target_modes, 0, static_cast<size_t>(WI_N_MODES) * sizeof(float), stream);
    cudaMemsetAsync(d_u_plan,       0, static_cast<size_t>(WI_MPC_HORIZON * WI_N_STIM_ACTIVE) * sizeof(float), stream);
    cudaMemsetAsync(d_u_nom,        0, static_cast<size_t>(WI_N_STIM_ACTIVE) * sizeof(float), stream);

    const int max_elems = WI_N_MODES * WI_N_STIM_ACTIVE; // 8192
    stage2_init_model_kernel<<<(max_elems + 255) / 256, 256, 0, stream>>>(
        d_A, d_B, d_bias, d_adapt, d_rate_accum,
        d_rls_p_diag, d_mode_err_ema, d_rls_err_ema, d_sigma_max
    );
    // Compute initial ||A_0||_2 before first tick
    stage2_sigma_max_kernel<<<1, 256, 0, stream>>>(d_A, d_sigma_max);
    cudaStreamSynchronize(stream);
}

void Stage2MPC::set_target_modes(const float* h_target_64, cudaStream_t stream) {
    if (h_target_64 == nullptr || d_target_modes == nullptr) return;
    cudaMemcpyAsync(
        d_target_modes,
        h_target_64,
        static_cast<size_t>(WI_N_MODES) * sizeof(float),
        cudaMemcpyHostToDevice,
        stream
    );
}

void Stage2MPC::set_open_loop_gain(float peak_uA) {
    if (std::isfinite(peak_uA)) {
        open_loop_peak_uA = (peak_uA < 0.0f) ? 0.0f : ((peak_uA > 100.0f) ? 100.0f : peak_uA);
    } else {
        open_loop_peak_uA = 10.0f;
    }
}

void Stage2MPC::enqueue_step(
    cudaStream_t stream,
    const float* d_demixed_modes,
    const float* d_applied_u,
    int32_t mode_enum,
    int32_t is_zap_applied,
    int32_t is_zap_next,
    const int32_t* d_samples_since_pulse,
    int32_t tdm_period_ticks
) {
    if (is_zap_applied != 0) {
        // 1. Zap-cadence RLS update (B >= 0, 3x3 A_t, per-mode ISSf error, habituation)
        stage2_rls_update_kernel<<<1, 512, 0, stream>>>(
            d_demixed_modes,
            d_applied_u,
            cfg.rls_forgetting,
            tdm_period_ticks,
            d_A,
            d_B,
            d_bias,
            d_adapt,
            d_prev_rates,
            d_rate_accum,
            d_prev_u,
            d_rls_p_diag,
            d_mode_err_ema,
            d_rls_err_ema
        );

        // 2. 5-step symmetric power iteration on A_t^T A_t for ||A_t||_2
        stage2_sigma_max_kernel<<<1, 256, 0, stream>>>(
            d_A,
            d_sigma_max
        );
    } else {
        // Listen ticks: accumulate post-Zap firing rate and latch applied Zap u_prev
        stage2_listen_accum_kernel<<<1, 128, 0, stream>>>(
            d_demixed_modes,
            d_applied_u,
            d_samples_since_pulse,
            g_abl_no_s2_held_skip.load(std::memory_order_acquire),
            d_rate_accum,
            d_prev_u
        );
    }

    if (is_zap_next != 0) {
        // 3. TDM-amortized FISTA MPC (or calibrated open-loop / static-clamp) once per Zap cycle
        stage2_mpc_fista_kernel<<<1, 512, 0, stream>>>(
            d_A,
            d_B,
            d_bias,
            d_adapt,
            d_demixed_modes,
            d_rate_accum,
            d_prev_u,
            d_target_modes,
            d_sigma_max,
            mode_enum,
            cfg.mpc_iters,
            tdm_period_ticks,
            cfg.mpc_q_weight,
            cfg.mpc_r_weight,
            cfg.mpc_smooth_weight,
            cfg.safety.max_current_uA,
            open_loop_peak_uA,
            d_u_plan,
            d_u_nom
        );
    }
}

uint32_t Stage2MPC::persistent_sram_bytes() const {
    const size_t total =
        static_cast<size_t>(WI_N_MODES * WI_N_MODES) * sizeof(float) +          // d_A
        static_cast<size_t>(WI_N_MODES * WI_N_STIM_ACTIVE) * sizeof(float) +    // d_B
        static_cast<size_t>(WI_N_MODES) * sizeof(float) +                       // d_bias
        static_cast<size_t>(WI_N_MODES) * sizeof(float) +                       // d_adapt
        static_cast<size_t>(WI_N_MODES) * sizeof(float) +                       // d_prev_rates
        static_cast<size_t>(WI_N_MODES) * sizeof(float) +                       // d_rate_accum
        static_cast<size_t>(WI_N_STIM_ACTIVE) * sizeof(float) +                 // d_prev_u
        static_cast<size_t>(kRlsFeatDim) * sizeof(float) +                      // d_rls_p_diag
        static_cast<size_t>(WI_N_MODES) * sizeof(float) +                       // d_target_modes
        static_cast<size_t>(WI_MPC_HORIZON * WI_N_STIM_ACTIVE) * sizeof(float) +// d_u_plan
        static_cast<size_t>(WI_N_STIM_ACTIVE) * sizeof(float) +                 // d_u_nom
        sizeof(float) +                                                         // d_rls_err_ema
        static_cast<size_t>(WI_N_MODES) * sizeof(float) +                       // d_mode_err_ema
        sizeof(float);                                                          // d_sigma_max
    return static_cast<uint32_t>(total);
}

uint32_t Stage2MPC::working_sram_bytes() const {
    return static_cast<uint32_t>(sizeof(MpcFistaSharedMem));
}

} // namespace writein
