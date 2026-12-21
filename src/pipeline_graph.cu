// Monolithic 4-class TDM CUDA Graph Pipeline:
// - Software Deadline Gate (Simulated Watchdog): blocks late pulses on tick t before plant.enqueue_step
// - Information-barrier contract: Stage 3 reads only causal controller state and the noisy
//   plant hardware sense bus (d_hw_sense_vpeak, d_hw_sense_z_ohm, d_hw_sense_temp_C)
// - Optional PCIe Host-DMA SIL staging (20,480 B H2D ADC + 512 B D2H stim) inside timed hot loop
// - Ground-truth plant electrochemistry/thermal/seizure telemetry reported separately from Stage 3 estimates
// - GPU active-QP, TDM-cycled graph/super-graph, DMA I/O, persistent+working SRAM,
//   and single-CPU-core 17-constraint QP + full 5-layer portability profiler.

#include "writein/pipeline_graph.cuh"
#include "writein/k_est_ieee.cuh"

#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <new>
#include <thread>
#include <unordered_map>
#include <vector>

#ifdef WRITEIN_ENABLE_NVTX
  #include <nvtx3/nvToolsExt.h>
#endif

#ifdef _WIN32
  #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
  #endif
  #ifndef NOMINMAX
    #define NOMINMAX
  #endif
  #include <windows.h>
  #include <mmsystem.h>
#else
  #include <time.h>
#endif

namespace writein {

namespace {

struct EngineAuxState {
    // Optional 5th graph for TDM slot == 2 (tdm >= 4) so Stage 1 receives is_recover_slot == 1
    // on the exact 0.5..1.0 ms post-Zap recovery tail frame produced by Plant on slot == 1.
    cudaGraph_t     recover_tail_graph{nullptr};
    cudaGraphExec_t recover_tail_exec{nullptr};

    // Lightweight device snapshot of Stage 3 persistent state captured right before Zap execution
    // (128 vpol + 128 dc + 16 temp + 16 k_est + 17 dual + 128 last_u + 1 sigma_prev + 16 zone_rearm = 1,800 bytes)
    // so a late deadline-blown software deadline gate rolls Stage 3 cleanly back to passive 1-tick decay (u = 0).
    float* d_s3_snap_vpol{nullptr};
    float* d_s3_snap_dc{nullptr};
    float* d_s3_snap_temp{nullptr};
    float* d_s3_snap_k_est{nullptr};
    float* d_s3_snap_dual{nullptr};
    float* d_s3_snap_last_u{nullptr};
    float* d_s3_snap_sigma_prev{nullptr};
    float* d_s3_snap_zone_rearm{nullptr};

    wi_control_mode_t captured_mode{WI_MODE_SHIELDED_CBF};
    int32_t           captured_tdm_period{WI_TDM_PERIOD_TICKS};
    bool              captured_host_io_sim{false};
    float             captured_open_loop_peak_uA{10.0f};
    float             captured_cbf_rate_ceiling_Hz{38.0f};
    float             captured_cbf_issf_margin{0.50f};
    bool              timer_period_held{false};
};

// =============================================================================
// Pre-Zap Stage-3 State Snapshot & Late-Deadline Passive Rollback Kernels
// (Compiled with strict IEEE-754: --ftz=false --prec-div=true --prec-sqrt=true)
// =============================================================================
__device__ __forceinline__ float pg_warp_reduce_max(float v) {
    v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, 1));
    return v;
}

__device__ __forceinline__ float pg_warp_reduce_sum(float v) {
    v += __shfl_down_sync(0xffffffffu, v, 16);
    v += __shfl_down_sync(0xffffffffu, v, 8);
    v += __shfl_down_sync(0xffffffffu, v, 4);
    v += __shfl_down_sync(0xffffffffu, v, 2);
    v += __shfl_down_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ uint32_t pg_warp_reduce_or(uint32_t v) {
    v |= __shfl_down_sync(0xffffffffu, v, 16);
    v |= __shfl_down_sync(0xffffffffu, v, 8);
    v |= __shfl_down_sync(0xffffffffu, v, 4);
    v |= __shfl_down_sync(0xffffffffu, v, 2);
    v |= __shfl_down_sync(0xffffffffu, v, 1);
    return v;
}

__global__ void __launch_bounds__(256, 1) k_s3_snapshot_pre_zap(
    const float* __restrict__ d_vpol_est,
    const float* __restrict__ d_dc_est_nC,
    const float* __restrict__ d_temp_est_C,
    const float* __restrict__ d_k_est,
    const float* __restrict__ d_qp_dual_warm,
    const float* __restrict__ d_last_u_applied,
    const float* __restrict__ d_sigma_prev,
    const float* __restrict__ d_zone_rearm,
    float* __restrict__ d_snap_vpol,
    float* __restrict__ d_snap_dc,
    float* __restrict__ d_snap_temp,
    float* __restrict__ d_snap_k_est,
    float* __restrict__ d_snap_dual,
    float* __restrict__ d_snap_last_u,
    float* __restrict__ d_snap_sigma_prev,
    float* __restrict__ d_snap_zone_rearm
) {
    const int tid = threadIdx.x;
    if (tid < WI_N_STIM_ACTIVE) {
        d_snap_vpol[tid]   = d_vpol_est[tid];
        d_snap_dc[tid]     = d_dc_est_nC[tid];
        d_snap_last_u[tid] = (d_last_u_applied != nullptr) ? d_last_u_applied[tid] : 0.0f;
    }
    if (tid < WI_N_HEAT_ZONES) {
        d_snap_temp[tid]       = d_temp_est_C[tid];
        d_snap_k_est[tid]      = d_k_est[tid];
        d_snap_zone_rearm[tid] = (d_zone_rearm != nullptr) ? d_zone_rearm[tid] : 1.0f;
    }
    if (tid < WI_CBF_MAX_CONSTR) {
        d_snap_dual[tid] = d_qp_dual_warm[tid];
    }
    if (tid == 0) {
        d_snap_sigma_prev[0] = (d_sigma_prev != nullptr) ? d_sigma_prev[0] : 0.0f;
    }
}

__global__ void __launch_bounds__(256, 1) k_s3_rollback_watchdog_passive(
    const float* __restrict__ d_snap_vpol,
    const float* __restrict__ d_snap_dc,
    const float* __restrict__ d_snap_temp,
    const float* __restrict__ d_snap_k_est,
    const float* __restrict__ d_snap_dual,
    const float* __restrict__ d_snap_last_u,
    const float* __restrict__ d_snap_sigma_prev,
    const float* __restrict__ d_snap_zone_rearm,
    const float* __restrict__ d_u_nom,
    const float* __restrict__ d_demixed_modes,
    const float* __restrict__ d_hw_sense_temp_C,
    float* __restrict__ d_vpol_est,
    float* __restrict__ d_dc_est_nC,
    float* __restrict__ d_temp_est_C,
    float* __restrict__ d_k_est,
    float* __restrict__ d_sigma_prev,
    float* __restrict__ d_zone_rearm,
    float* __restrict__ d_qp_dual_warm,
    float* __restrict__ d_u_safe,
    float* __restrict__ d_last_u_applied,
    Stage3TelemetryDev* __restrict__ d_tel,
    float e_ocp,
    float r_ceil_cfg
) {
    // Matches stage3_cbf.cu Case 0 passive 1-tick decay constants (u = 0)
    constexpr float kShortDecayTick       = 0.84648172f; // exp(-0.5 / 3.0 ms)
    constexpr float kDcDecayTick          = 0.99950012f; // exp(-0.0005 / 1.0 s)
    constexpr float kDcLeakTauSec         = 1.0f;
    constexpr float kDtSec                = 0.0005f;
    constexpr float kBioheatTauPerfS      = 2.0f;
    constexpr float kBioheatDiffPerS      = 0.08f;
    constexpr float kBioheatGammaKPerJ    = 485.0f;
    constexpr float kAsicPowerPerZoneW    = 0.000090f;
    constexpr float kNoTempSensorSentinel = -1.0e9f;

    __shared__ float s_temp[WI_N_HEAT_ZONES];
    __shared__ float s_temp_sense[WI_N_HEAT_ZONES];
    __shared__ float s_warp_max_vpol[8];
    __shared__ float s_warp_max_dc[8];
    __shared__ float s_warp_max_temp[8];
    __shared__ float s_warp_diff_sq[8];
    __shared__ uint32_t s_warp_nf[8];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    uint32_t local_nf = 0u;

    if (tid < WI_N_HEAT_ZONES) {
        const float t_est_raw = d_snap_temp[tid];
        float t_val = 0.0f;
        if (!detail_ieee::is_finite_f32_ieee(t_est_raw)) {
            local_nf = 1u;
            t_val = 1.0f;
        } else {
            t_val = fmaxf(0.0f, t_est_raw);
        }
        float t_sense = kNoTempSensorSentinel;
        if (d_hw_sense_temp_C != nullptr) {
            const float ts_raw = d_hw_sense_temp_C[tid];
            if (!detail_ieee::is_finite_f32_ieee(ts_raw)) {
                local_nf = 1u;
            } else {
                t_sense = ts_raw;
            }
        }
        s_temp[tid]       = t_val;
        s_temp_sense[tid] = t_sense;

        if (d_zone_rearm != nullptr) {
            const float zr_raw = (d_snap_zone_rearm != nullptr) ? d_snap_zone_rearm[tid] : 1.0f;
            if (!detail_ieee::is_finite_f32_ieee(zr_raw)) {
                local_nf = 1u;
                d_zone_rearm[tid] = 0.0f;
            } else {
                d_zone_rearm[tid] = fminf(fmaxf(zr_raw, 0.0f), 1.0f);
            }
        }
    }
    if (tid == 0 && d_sigma_prev != nullptr) {
        const float sp_raw = (d_snap_sigma_prev != nullptr) ? d_snap_sigma_prev[0] : 0.0f;
        if (!detail_ieee::is_finite_f32_ieee(sp_raw)) {
            local_nf = 1u;
            d_sigma_prev[0] = 0.0f;
        } else {
            const float sp_next = detail_ieee::step_sigma_prev_passive_ieee(sp_raw);
            if (!detail_ieee::is_finite_f32_ieee(sp_next)) {
                local_nf = 1u;
                d_sigma_prev[0] = 0.0f;
            } else {
                d_sigma_prev[0] = sp_next;
            }
        }
    }
    if (tid < WI_CBF_MAX_CONSTR) {
        const float dw = d_snap_dual[tid];
        if (!detail_ieee::is_finite_f32_ieee(dw)) {
            local_nf = 1u;
            d_qp_dual_warm[tid] = 0.0f;
        } else {
            d_qp_dual_warm[tid] = dw;
        }
    }
    __syncthreads();

    float my_vpol = 0.0f;
    float my_dc   = 0.0f;
    float my_diff = 0.0f;
    if (tid < WI_N_STIM_ACTIVE) {
        d_u_safe[tid] = 0.0f;
        if (d_last_u_applied != nullptr) {
            const float lu = d_snap_last_u[tid];
            if (!detail_ieee::is_finite_f32_ieee(lu)) {
                local_nf = 1u;
                d_last_u_applied[tid] = 0.0f;
            } else {
                d_last_u_applied[tid] = lu;
            }
        }
        const float vp_raw = d_snap_vpol[tid];
        const float dc_raw = d_snap_dc[tid];
        float vpol_next = 0.0f;
        float dc_next   = 0.0f;
        if (!detail_ieee::is_finite_f32_ieee(vp_raw)) {
            local_nf = 1u;
        } else {
            vpol_next = vp_raw * kShortDecayTick;
        }
        if (!detail_ieee::is_finite_f32_ieee(dc_raw)) {
            local_nf = 1u;
        } else {
            dc_next = dc_raw * kDcDecayTick;
        }
        d_vpol_est[tid]  = vpol_next;
        d_dc_est_nC[tid] = dc_next;
        my_vpol = fabsf(e_ocp + vpol_next);
        my_dc   = __fdiv_rn(fabsf(dc_next), kDcLeakTauSec);
        if (d_u_nom != nullptr) {
            const float u = d_u_nom[tid];
            if (!detail_ieee::is_finite_f32_ieee(u)) {
                local_nf = 1u;
            } else if (u > 0.0f) {
                my_diff = u * u;
            }
        }
    }

    float my_temp = 0.0f;
    if (tid < WI_N_HEAT_ZONES) {
        const int zx = tid & 3;
        const int zy = tid >> 2;
        const float t_c = s_temp[tid];
        float lap = 0.0f;
        lap += (zx > 0) ? (s_temp[tid - 1] - t_c) : 0.0f;
        lap += (zx < 3) ? (s_temp[tid + 1] - t_c) : 0.0f;
        lap += (zy > 0) ? (s_temp[tid - 4] - t_c) : 0.0f;
        lap += (zy < 3) ? (s_temp[tid + 4] - t_c) : 0.0f;
        const float dt_val = (-__fdiv_rn(t_c, kBioheatTauPerfS) + kBioheatDiffPerS * lap
                              + kBioheatGammaKPerJ * kAsicPowerPerZoneW) * kDtSec;
        const float t_pred = fmaxf(0.0f, t_c + dt_val);
        float t_next = t_pred;
        if (s_temp_sense[tid] > kNoTempSensorSentinel * 0.5f) {
            const float t_f = detail_ieee::fuse_thermistor_ewma_ieee(t_pred, s_temp_sense[tid]);
            if (!detail_ieee::is_finite_f32_ieee(t_f)) {
                local_nf = 1u;
                t_next = 1.0f;
            } else {
                t_next = t_f;
            }
        }
        d_temp_est_C[tid] = t_next;
        my_temp = t_next;

        // Shared strict IEEE-754 passive d_k_est rollback + 1-tick step matching Stage 3 Case 0
        const float k_raw = d_snap_k_est[tid];
        float k_prev = 2.5f;
        if (!detail_ieee::is_finite_f32_ieee(k_raw)) {
            local_nf = 1u;
        } else {
            k_prev = fminf(fmaxf(k_raw, 0.0f), 2.5f);
        }
        const int m0 = (zy * 2) * 8 + (zx * 2);
        auto load_m = [&](int m) -> float {
            if (d_demixed_modes == nullptr) return 0.0f;
            const float mv = d_demixed_modes[m];
            if (!detail_ieee::is_finite_f32_ieee(mv)) {
                local_nf = 1u;
                return mv;
            }
            return mv;
        };
        const float r0 = load_m(m0);
        const float r1 = load_m(m0 + 1);
        const float r2 = load_m(m0 + 8);
        const float r3 = load_m(m0 + 9);
        const float k_next = detail_ieee::step_k_est_ieee(k_prev, r0, r1, r2, r3, r_ceil_cfg);
        if (!detail_ieee::is_finite_f32_ieee(k_next)) {
            local_nf = 1u;
            d_k_est[tid] = 2.5f;
            if (d_zone_rearm != nullptr) d_zone_rearm[tid] = 0.0f;
        } else {
            d_k_est[tid] = k_next;
        }
    }

    const float w_vpol = pg_warp_reduce_max(my_vpol);
    const float w_dc   = pg_warp_reduce_max(my_dc);
    const float w_temp = pg_warp_reduce_max(my_temp);
    const float w_diff = pg_warp_reduce_sum(my_diff);
    const uint32_t w_nf = pg_warp_reduce_or(local_nf);
    if (lane == 0) {
        s_warp_max_vpol[warp] = w_vpol;
        s_warp_max_dc[warp]   = w_dc;
        s_warp_max_temp[warp] = w_temp;
        s_warp_diff_sq[warp]  = w_diff;
        s_warp_nf[warp]       = w_nf;
    }
    __syncthreads();

    if (warp == 0) {
        float bv = (lane < 8) ? s_warp_max_vpol[lane] : 0.0f;
        float bd = (lane < 8) ? s_warp_max_dc[lane]   : 0.0f;
        float bt = (lane < 8) ? s_warp_max_temp[lane] : 0.0f;
        float bs = (lane < 8) ? s_warp_diff_sq[lane]  : 0.0f;
        uint32_t bn = (lane < 8) ? s_warp_nf[lane]    : 0u;
        bv = pg_warp_reduce_max(bv);
        bd = pg_warp_reduce_max(bd);
        bt = pg_warp_reduce_max(bt);
        bs = pg_warp_reduce_sum(bs);
        bn = pg_warp_reduce_or(bn);
        if (lane == 0 && d_tel != nullptr) {
            d_tel->safety_flags = static_cast<uint32_t>(WI_SAFE_DEADMAN_WATCHDOG)
                                | ((bn != 0u) ? static_cast<uint32_t>(WI_SAFE_NONFINITE_FAULT) : 0u);
            d_tel->max_charge_nC         = 0.0f;
            d_tel->max_abs_vpol_V        = bv;
            d_tel->max_abs_vrail_V       = bv;
            d_tel->max_dc_leak_nA        = bd;
            d_tel->max_delta_temp_C      = bt;
            d_tel->net_return_current_uA = 0.0f;
            d_tel->mean_stim_uA          = 0.0f;
            d_tel->cbf_mod_norm          = sqrtf(fmaxf(bs, 0.0f));
            d_tel->qp_iters_used         = 0;
        }
    }
}

std::mutex g_aux_mutex;
std::unordered_map<const ClosedLoopEngine*, EngineAuxState> g_aux_map;
std::atomic<uint64_t> g_aux_epoch{1ull};
std::atomic<int32_t> g_requested_sync_mode{-1}; // -1=auto, 0=spin, 1=yield, 2=blocking
std::atomic<int32_t> g_effective_sync_mode{0};

int32_t resolve_sync_mode() {
    int32_t req = g_requested_sync_mode.load(std::memory_order_acquire);
    if (req >= 0 && req <= 2) return req;
    const char* env = std::getenv("WRITEIN_SYNC_MODE");
    if (env != nullptr) {
        if (std::strcmp(env, "spin") == 0 || std::strcmp(env, "0") == 0) return 0;
        if (std::strcmp(env, "yield") == 0 || std::strcmp(env, "1") == 0) return 1;
        if (std::strcmp(env, "blocking") == 0 || std::strcmp(env, "2") == 0) return 2;
    }
#ifdef _WIN32
    return 0; // Local Windows GPU: spin minimizes WDDM wakeup latency
#else
    // On shared cloud VMs (e.g. 2-4 vCPU instances), cudaDeviceScheduleSpin
    // causes hypervisor %steal tail spikes; yield avoids spin contention.
    const unsigned int hw_threads = std::thread::hardware_concurrency();
    return (hw_threads > 0u && hw_threads <= 4u) ? 1 : 0;
#endif
}

unsigned int cuda_flag_for_sync_mode(int32_t mode) {
    if (mode == 1) return cudaDeviceScheduleYield;
    if (mode == 2) return cudaDeviceScheduleBlockingSync;
    return cudaDeviceScheduleSpin;
}

EngineAuxState* lookup_aux_fast(const ClosedLoopEngine* eng) {
    thread_local uint64_t tl_epoch = 0ull;
    thread_local const ClosedLoopEngine* tl_eng = nullptr;
    thread_local EngineAuxState* tl_aux = nullptr;

    const uint64_t cur_epoch = g_aux_epoch.load(std::memory_order_acquire);
    if (tl_epoch == cur_epoch && tl_eng == eng && tl_aux != nullptr) {
        return tl_aux;
    }
    std::lock_guard<std::mutex> lk(g_aux_mutex);
    auto it = g_aux_map.find(eng);
    if (it == g_aux_map.end()) return nullptr;
    tl_epoch = g_aux_epoch.load(std::memory_order_acquire);
    tl_eng   = eng;
    tl_aux   = &it->second;
    return tl_aux;
}

#ifdef _WIN32
std::atomic<int> g_win_timer_refcount{0};

void acquire_win_timer_resolution() {
    if (g_win_timer_refcount.fetch_add(1, std::memory_order_acq_rel) == 0) {
        timeBeginPeriod(1);
    }
}

void release_win_timer_resolution() {
    if (g_win_timer_refcount.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        timeEndPeriod(1);
    }
}

double now_ms() {
    static const double kInvFreqMs = []() {
        LARGE_INTEGER freq{};
        QueryPerformanceFrequency(&freq);
        return 1000.0 / static_cast<double>(freq.QuadPart);
    }();
    LARGE_INTEGER ctr{};
    QueryPerformanceCounter(&ctr);
    return static_cast<double>(ctr.QuadPart) * kInvFreqMs;
}
#else
double now_ms() {
    struct timespec ts{};
#ifdef CLOCK_MONOTONIC_RAW
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
#else
    clock_gettime(CLOCK_MONOTONIC, &ts);
#endif
    return static_cast<double>(ts.tv_sec) * 1000.0 + static_cast<double>(ts.tv_nsec) * 1e-6;
}
#endif

uint32_t xorshift32(uint32_t& state) {
    uint32_t x = state;
    if (x == 0u) x = 0x9E3779B9u;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    state = x;
    return x;
}

float next_u01(uint32_t& state) {
    return static_cast<float>(xorshift32(state) >> 8) * (1.0f / 16777216.0f);
}

void destroy_graphs(ClosedLoopEngine& eng, EngineAuxState* aux) {
    for (int g = 0; g < 4; ++g) {
        if (eng.graph_execs[g]) {
            cudaGraphExecDestroy(eng.graph_execs[g]);
            eng.graph_execs[g] = nullptr;
        }
        if (eng.graphs[g]) {
            cudaGraphDestroy(eng.graphs[g]);
            eng.graphs[g] = nullptr;
        }
    }
    if (aux != nullptr) {
        if (aux->recover_tail_exec) {
            cudaGraphExecDestroy(aux->recover_tail_exec);
            aux->recover_tail_exec = nullptr;
        }
        if (aux->recover_tail_graph) {
            cudaGraphDestroy(aux->recover_tail_graph);
            aux->recover_tail_graph = nullptr;
        }
    }
    eng.graphs_captured = false;
}

// Exact TDM slot parameter mapping for a tick whose controller runs before plant.enqueue_step:
// - Plant's d_raw_frame currently holds the observation from (slot - 1) mod tdm.
// - Stage 3's d_u_safe (before Stage 3 runs) currently holds the applied pulse from (slot - 1) mod tdm.
// Therefore:
//   slot == 0:          Stage 3 runs Zap (s3_zap=1); Stage 1 cleans prev_slot=tdm-1; Stage 2 waits (unless tdm==1).
//   slot == 1:          Stage 1 cleans Zap artifact from slot 0 (s1_zap=1, seeing d_u_safe from slot 0);
//                       Stage 2 runs Zap-cadence RLS update once (is_zap_applied=1, seeing d_u_safe from slot 0);
//                       Stage 3 decays & zeros d_u_safe (s3_zap=0).
//   slot == 2 (tdm>=4): Stage 1 cleans 0.5-1.0 ms recovery tail from slot 1 (s1_rec=1); Stage 2 accumulates; Stage 3 decays.
//   slot in 3..tdm-2:   Listen tick (Stage 1 clean, Stage 2 accumulate, Stage 3 decay).
//   slot == tdm - 1:    Stage 2 runs FISTA MPC once right before next Zap (is_zap_next=1).
struct TdmSlotFlags {
    int32_t s1_is_zap;
    int32_t s1_is_recover;
    int32_t s2_is_zap_applied;
    int32_t s2_is_zap_next;
    int32_t s3_is_zap;
};

TdmSlotFlags compute_tdm_slot_flags(int32_t slot, int32_t tdm) {
    TdmSlotFlags f{};
    if (tdm <= 1) {
        f.s1_is_zap         = 1;
        f.s1_is_recover     = 0;
        f.s2_is_zap_applied = 1;
        f.s2_is_zap_next    = 1;
        f.s3_is_zap         = 1;
        return f;
    }
    if (tdm == 2) {
        if (slot == 0) {
            f.s1_is_zap         = 0;
            f.s1_is_recover     = 1;
            f.s2_is_zap_applied = 0;
            f.s2_is_zap_next    = 0;
            f.s3_is_zap         = 1;
        } else {
            f.s1_is_zap         = 1;
            f.s1_is_recover     = 0;
            f.s2_is_zap_applied = 1;
            f.s2_is_zap_next    = 1;
            f.s3_is_zap         = 0;
        }
        return f;
    }
    // tdm >= 3
    if (slot == 0) {
        f.s1_is_zap         = 0;
        f.s1_is_recover     = 0;
        f.s2_is_zap_applied = 0;
        f.s2_is_zap_next    = 0;
        f.s3_is_zap         = 1;
    } else if (slot == 1) {
        f.s1_is_zap         = 1;
        f.s1_is_recover     = 0;
        f.s2_is_zap_applied = 1;
        f.s2_is_zap_next    = 0;
        f.s3_is_zap         = 0;
    } else if (slot == tdm - 1) {
        f.s1_is_zap         = 0;
        f.s1_is_recover     = (tdm == 3) ? 1 : 0;
        f.s2_is_zap_applied = 0;
        f.s2_is_zap_next    = 1;
        f.s3_is_zap         = 0;
    } else if (slot == 2) {
        f.s1_is_zap         = 0;
        f.s1_is_recover     = 1;
        f.s2_is_zap_applied = 0;
        f.s2_is_zap_next    = 0;
        f.s3_is_zap         = 0;
    } else {
        f.s1_is_zap         = 0;
        f.s1_is_recover     = 0;
        f.s2_is_zap_applied = 0;
        f.s2_is_zap_next    = 0;
        f.s3_is_zap         = 0;
    }
    return f;
}

void enqueue_controller_pipeline(
    ClosedLoopEngine& eng,
    const EngineAuxState& aux,
    const TdmSlotFlags& f,
    int32_t watchdog_zero
) {
    constexpr size_t kRawFrameBytes = static_cast<size_t>(WI_SAMPLES_PER_TICK) * WI_N_CHANNELS * sizeof(int16_t);
    constexpr size_t kStimCmdBytes  = static_cast<size_t>(WI_N_STIM_ACTIVE) * sizeof(float);

    const int16_t* raw_in = eng.plant.d_raw_frame;
    if (eng.enable_host_io_sim && eng.h_raw_io_pinned != nullptr && eng.d_raw_io_staging != nullptr) {
        // PCIe Host-DMA SIL: 20,480 B host-to-GPU ADC micro-frame DMA inside timed controller pipeline
        cudaMemcpyAsync(
            eng.d_raw_io_staging, eng.h_raw_io_pinned,
            kRawFrameBytes, cudaMemcpyHostToDevice, eng.stream
        );
        raw_in = eng.d_raw_io_staging;
    }

    eng.stage1.enqueue_step(
        eng.stream,
        raw_in,
        eng.stage3.d_u_safe,
        f.s1_is_zap,
        f.s1_is_recover,
        /*enable_blanking=*/1
    );

    eng.stage2.enqueue_step(
        eng.stream,
        eng.stage1.d_mode_rates,
        eng.stage3.d_u_safe,
        static_cast<int32_t>(eng.cfg.mode),
        f.s2_is_zap_applied,
        f.s2_is_zap_next,
        eng.stage1.d_samples_since_pulse,
        eng.cfg.tdm_period_ticks
    );

    // Snapshot Stage 3 persistent state (1,800 B) right before a Zap execution so a late
    // deadline-blown software deadline gate can roll back cleanly.
    if (f.s3_is_zap != 0 && watchdog_zero == 0 && aux.d_s3_snap_vpol != nullptr) {
        k_s3_snapshot_pre_zap<<<1, 256, 0, eng.stream>>>(
            eng.stage3.d_vpol_est,
            eng.stage3.d_dc_est_nC,
            eng.stage3.d_temp_est_C,
            eng.stage3.d_k_est,
            eng.stage3.d_qp_dual_warm,
            eng.stage3.d_last_u_applied,
            eng.stage3.d_sigma_prev,
            eng.stage3.d_zone_rearm,
            aux.d_s3_snap_vpol,
            aux.d_s3_snap_dc,
            aux.d_s3_snap_temp,
            aux.d_s3_snap_k_est,
            aux.d_s3_snap_dual,
            aux.d_s3_snap_last_u,
            aux.d_s3_snap_sigma_prev,
            aux.d_s3_snap_zone_rearm
        );
    }

    // Information barrier: Stage 3 receives only causal controller matrices/stats and the
    // plant's noisy 1-cycle-lagged hardware sense bus (vpeak, EIS Z, thermistor temp).
    eng.stage3.enqueue_step(
        eng.stream,
        eng.stage2.d_u_nom,
        eng.stage1.d_mode_rates,
        eng.stage1.d_mode_sync,
        eng.stage1.d_global_stats,
        eng.stage2.d_A,
        eng.stage2.d_B,
        eng.stage2.d_bias,
        eng.stage2.d_adapt,
        eng.stage2.d_sigma_max,
        eng.stage2.d_mode_err_ema,
        eng.plant.d_hw_sense_vpeak,
        eng.plant.d_hw_sense_z_ohm,
        static_cast<int32_t>(eng.cfg.mode),
        f.s3_is_zap,
        watchdog_zero,
        eng.plant.d_hw_sense_temp_C
    );

    if (eng.enable_host_io_sim && eng.h_stim_io_pinned != nullptr) {
        // PCIe Host-DMA SIL: 512 B GPU-to-host stimulation command DMA inside timed controller pipeline
        cudaMemcpyAsync(
            eng.h_stim_io_pinned, eng.stage3.d_u_safe,
            kStimCmdBytes, cudaMemcpyDeviceToHost, eng.stream
        );
    }

    cudaMemcpyAsync(
        eng.h_s3_tel_pinned, eng.stage3.d_tel,
        sizeof(Stage3TelemetryDev), cudaMemcpyDeviceToHost, eng.stream
    );
    cudaMemcpyAsync(
        eng.h_s1_stats_pinned, eng.stage1.d_global_stats,
        4 * sizeof(float), cudaMemcpyDeviceToHost, eng.stream
    );
    cudaMemcpyAsync(
        eng.h_sigma_max_pinned, eng.stage2.d_sigma_max,
        sizeof(float), cudaMemcpyDeviceToHost, eng.stream
    );
}

bool capture_single_graph(
    ClosedLoopEngine& eng,
    const EngineAuxState& aux,
    const TdmSlotFlags& f,
    cudaGraph_t& out_graph,
    cudaGraphExec_t& out_exec
) {
    cudaError_t err = cudaStreamBeginCapture(eng.stream, cudaStreamCaptureModeThreadLocal);
    if (err != cudaSuccess) {
        cudaGetLastError();
        return false;
    }

    enqueue_controller_pipeline(eng, aux, f, /*watchdog_zero=*/0);

    err = cudaStreamEndCapture(eng.stream, &out_graph);
    if (err != cudaSuccess || out_graph == nullptr) {
        cudaGetLastError();
        return false;
    }

    err = cudaGraphInstantiateWithFlags(&out_exec, out_graph, 0);
    if (err != cudaSuccess || out_exec == nullptr) {
        cudaGetLastError();
        return false;
    }

    cudaError_t up_err = cudaGraphUpload(out_exec, eng.stream);
    if (up_err != cudaSuccess) {
        cudaGetLastError();
    }
    return true;
}

void capture_graphs(ClosedLoopEngine& eng, EngineAuxState& aux) {
    destroy_graphs(eng, &aux);
    cudaStreamSynchronize(eng.stream);

    const int32_t tdm = std::max(1, eng.cfg.tdm_period_ticks);
    // 4 canonical TDM classes matching pipeline_graph.cuh:
    //   Graph 0 = slot 0 (Zap)
    //   Graph 1 = slot 1 (Post-Zap Stage 1 artifact blank + Stage 2 RLS update)
    //   Graph 2 = listen slots (slots 3..tdm-2, ultra-fast listen)
    //   Graph 3 = slot tdm-1 (Pre-Zap Stage 2 FISTA MPC once per Zap cycle)
    const TdmSlotFlags class_flags[4] = {
        compute_tdm_slot_flags(0, tdm),
        compute_tdm_slot_flags((tdm >= 2) ? 1 : 0, tdm),
        compute_tdm_slot_flags((tdm >= 5) ? 3 : ((tdm >= 3) ? 2 : 0), tdm),
        compute_tdm_slot_flags((tdm >= 3) ? (tdm - 1) : ((tdm == 2) ? 1 : 0), tdm)
    };

    bool ok = true;
    for (int g = 0; g < 4; ++g) {
        if (!capture_single_graph(eng, aux, class_flags[g], eng.graphs[g], eng.graph_execs[g])) {
            ok = false;
            break;
        }
    }
    // For tdm >= 4, also capture slot == 2 recovery-tail graph (s1_is_recover = 1)
    if (ok && tdm >= 4) {
        const TdmSlotFlags rec_tail = compute_tdm_slot_flags(2, tdm);
        if (!capture_single_graph(eng, aux, rec_tail, aux.recover_tail_graph, aux.recover_tail_exec)) {
            ok = false;
        }
    }

    if (ok) {
        cudaStreamSynchronize(eng.stream);
        eng.graphs_captured               = true;
        aux.captured_mode                 = eng.cfg.mode;
        aux.captured_tdm_period           = tdm;
        aux.captured_host_io_sim          = eng.enable_host_io_sim;
        aux.captured_open_loop_peak_uA    = eng.stage2.open_loop_peak_uA;
        aux.captured_cbf_rate_ceiling_Hz  = eng.cfg.safety.cbf_rate_ceiling_Hz;
        aux.captured_cbf_issf_margin      = eng.cfg.safety.cbf_issf_margin;
    } else {
        destroy_graphs(eng, &aux);
    }
}

cudaGraphExec_t select_graph_exec_for_slot(const ClosedLoopEngine& eng, const EngineAuxState& aux, int32_t slot, int32_t tdm) {
    if (slot == 0) return eng.graph_execs[0];
    if (tdm >= 2 && slot == 1) return eng.graph_execs[1];
    if (tdm >= 3 && slot == tdm - 1) return eng.graph_execs[3];
    if (tdm >= 4 && slot == 2 && aux.recover_tail_exec != nullptr) return aux.recover_tail_exec;
    return eng.graph_execs[2];
}

} // namespace

void ClosedLoopEngine::init(const wi_engine_config_t& config) {
    if (stream != nullptr) {
        destroy();
    }

    const int32_t sync_mode = resolve_sync_mode();
    g_effective_sync_mode.store(sync_mode, std::memory_order_release);
    cudaError_t flag_err = cudaSetDeviceFlags(cuda_flag_for_sync_mode(sync_mode));
    if (flag_err == cudaErrorSetOnActiveProcess) {
        cudaGetLastError();
    }

    cfg = config;
    const int32_t mode_i = static_cast<int32_t>(cfg.mode);
    cfg.mode = static_cast<wi_control_mode_t>(std::max(0, std::min(4, mode_i)));
    if (cfg.safety.coating == WI_COATING_PEDOT_PSS &&
        std::fabs(cfg.safety.e_mc_min_V - (-0.6f)) < 1e-5f &&
        std::fabs(cfg.safety.e_ma_max_V - 0.8f) < 1e-5f) {
        cfg.safety.e_mc_min_V = -0.9f;
        cfg.safety.e_ma_max_V =  0.6f;
    }
    if (cfg.tdm_period_ticks < 1) {
        cfg.tdm_period_ticks = WI_TDM_PERIOD_TICKS;
    }
    tick_idx                      = 0;
    host_rng_state                = (cfg.seed == 0u) ? 0x9E3779B9u : cfg.seed;
    enable_host_io_sim            = false;
    has_explicit_phosphene_target = false;

    EngineAuxState aux{};
    bool ok = true;
    auto check_ok = [&](cudaError_t err, const char* what) {
        if (!ok) return;
        if (err != cudaSuccess) {
            std::fprintf(stderr, "[writein::ClosedLoopEngine] CUDA error at %s: %s\n",
                         what, cudaGetErrorString(err));
            ok = false;
        }
    };
    auto cleanup_aux_on_fail = [&]() {
        if (aux.d_s3_snap_vpol)   { cudaFree(aux.d_s3_snap_vpol);   aux.d_s3_snap_vpol   = nullptr; }
        if (aux.d_s3_snap_dc)     { cudaFree(aux.d_s3_snap_dc);     aux.d_s3_snap_dc     = nullptr; }
        if (aux.d_s3_snap_temp)   { cudaFree(aux.d_s3_snap_temp);   aux.d_s3_snap_temp   = nullptr; }
        if (aux.d_s3_snap_k_est)  { cudaFree(aux.d_s3_snap_k_est);  aux.d_s3_snap_k_est  = nullptr; }
        if (aux.d_s3_snap_dual)   { cudaFree(aux.d_s3_snap_dual);   aux.d_s3_snap_dual   = nullptr; }
        if (aux.d_s3_snap_last_u)     { cudaFree(aux.d_s3_snap_last_u);     aux.d_s3_snap_last_u     = nullptr; }
        if (aux.d_s3_snap_sigma_prev) { cudaFree(aux.d_s3_snap_sigma_prev); aux.d_s3_snap_sigma_prev = nullptr; }
        if (aux.d_s3_snap_zone_rearm) { cudaFree(aux.d_s3_snap_zone_rearm); aux.d_s3_snap_zone_rearm = nullptr; }
#ifdef _WIN32
        if (aux.timer_period_held) {
            release_win_timer_resolution();
            aux.timer_period_held = false;
        }
#endif
    };

    check_ok(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");
    check_ok(cudaEventCreate(&ev_start), "cudaEventCreate ev_start");
    check_ok(cudaEventCreate(&ev_stop),  "cudaEventCreate ev_stop");

    constexpr size_t kRawFrameBytes = static_cast<size_t>(WI_SAMPLES_PER_TICK) * WI_N_CHANNELS * sizeof(int16_t);
    constexpr size_t kStimCmdBytes  = static_cast<size_t>(WI_N_STIM_ACTIVE) * sizeof(float);

    check_ok(cudaMalloc(&d_u_zero,         kStimCmdBytes),  "cudaMalloc d_u_zero");
    check_ok(cudaMalloc(&d_raw_io_staging, kRawFrameBytes), "cudaMalloc d_raw_io_staging");
    if (ok) {
        check_ok(cudaMemsetAsync(d_u_zero,         0, kStimCmdBytes,  stream), "cudaMemsetAsync d_u_zero");
        check_ok(cudaMemsetAsync(d_raw_io_staging, 0, kRawFrameBytes, stream), "cudaMemsetAsync d_raw_io_staging");
    }

    check_ok(cudaHostAlloc(&h_raw_io_pinned,    kRawFrameBytes,             cudaHostAllocDefault), "cudaHostAlloc h_raw_io_pinned");
    check_ok(cudaHostAlloc(&h_stim_io_pinned,   kStimCmdBytes,              cudaHostAllocDefault), "cudaHostAlloc h_stim_io_pinned");
    check_ok(cudaHostAlloc(&h_oracle_pinned,    sizeof(PlantOracleState),   cudaHostAllocDefault), "cudaHostAlloc h_oracle_pinned");
    check_ok(cudaHostAlloc(&h_s3_tel_pinned,    sizeof(Stage3TelemetryDev), cudaHostAllocDefault), "cudaHostAlloc h_s3_tel_pinned");
    check_ok(cudaHostAlloc(&h_s1_stats_pinned,  4 * sizeof(float),          cudaHostAllocDefault), "cudaHostAlloc h_s1_stats_pinned");
    check_ok(cudaHostAlloc(&h_sigma_max_pinned, sizeof(float),              cudaHostAllocDefault), "cudaHostAlloc h_sigma_max_pinned");

    check_ok(cudaMalloc(&aux.d_s3_snap_vpol,   WI_N_STIM_ACTIVE  * sizeof(float)), "cudaMalloc d_s3_snap_vpol");
    check_ok(cudaMalloc(&aux.d_s3_snap_dc,     WI_N_STIM_ACTIVE  * sizeof(float)), "cudaMalloc d_s3_snap_dc");
    check_ok(cudaMalloc(&aux.d_s3_snap_temp,   WI_N_HEAT_ZONES   * sizeof(float)), "cudaMalloc d_s3_snap_temp");
    check_ok(cudaMalloc(&aux.d_s3_snap_k_est,  WI_N_HEAT_ZONES   * sizeof(float)), "cudaMalloc d_s3_snap_k_est");
    check_ok(cudaMalloc(&aux.d_s3_snap_dual,   WI_CBF_MAX_CONSTR * sizeof(float)), "cudaMalloc d_s3_snap_dual");
    check_ok(cudaMalloc(&aux.d_s3_snap_last_u,     WI_N_STIM_ACTIVE  * sizeof(float)), "cudaMalloc d_s3_snap_last_u");
    check_ok(cudaMalloc(&aux.d_s3_snap_sigma_prev, sizeof(float)),                       "cudaMalloc d_s3_snap_sigma_prev");
    check_ok(cudaMalloc(&aux.d_s3_snap_zone_rearm, WI_N_HEAT_ZONES   * sizeof(float)), "cudaMalloc d_s3_snap_zone_rearm");

    if (!ok) {
        cleanup_aux_on_fail();
        destroy();
        return;
    }

    std::memset(h_raw_io_pinned,    0, kRawFrameBytes);
    std::memset(h_stim_io_pinned,   0, kStimCmdBytes);
    std::memset(h_oracle_pinned,    0, sizeof(PlantOracleState));
    std::memset(h_s3_tel_pinned,    0, sizeof(Stage3TelemetryDev));
    std::memset(h_s1_stats_pinned,  0, 4 * sizeof(float));
    std::memset(h_sigma_max_pinned, 0, sizeof(float));

    check_ok(cudaMemsetAsync(aux.d_s3_snap_vpol,   0, WI_N_STIM_ACTIVE  * sizeof(float), stream), "memset d_s3_snap_vpol");
    check_ok(cudaMemsetAsync(aux.d_s3_snap_dc,     0, WI_N_STIM_ACTIVE  * sizeof(float), stream), "memset d_s3_snap_dc");
    check_ok(cudaMemsetAsync(aux.d_s3_snap_temp,   0, WI_N_HEAT_ZONES   * sizeof(float), stream), "memset d_s3_snap_temp");
    check_ok(cudaMemsetAsync(aux.d_s3_snap_k_est,  0, WI_N_HEAT_ZONES   * sizeof(float), stream), "memset d_s3_snap_k_est");
    check_ok(cudaMemsetAsync(aux.d_s3_snap_dual,   0, WI_CBF_MAX_CONSTR * sizeof(float), stream), "memset d_s3_snap_dual");
    check_ok(cudaMemsetAsync(aux.d_s3_snap_last_u,     0, WI_N_STIM_ACTIVE  * sizeof(float), stream), "memset d_s3_snap_last_u");
    check_ok(cudaMemsetAsync(aux.d_s3_snap_sigma_prev, 0, sizeof(float), stream), "memset d_s3_snap_sigma_prev");
    {
        float h_rearm_init[WI_N_HEAT_ZONES];
        for (int z = 0; z < WI_N_HEAT_ZONES; ++z) h_rearm_init[z] = 1.0f;
        check_ok(cudaMemcpyAsync(aux.d_s3_snap_zone_rearm, h_rearm_init, sizeof(h_rearm_init), cudaMemcpyHostToDevice, stream), "init d_s3_snap_zone_rearm");
    }

    if (!ok) {
        cleanup_aux_on_fail();
        destroy();
        return;
    }

#ifdef _WIN32
    acquire_win_timer_resolution();
    aux.timer_period_held = true;
#endif

    // Initialize all 4 GPU stages on the engine's non-blocking stream (zero hot-loop allocations afterwards)
    plant.init(cfg, stream);
    stage1.init(cfg.seed, WI_N_CHANNELS, stream);
    stage2.init(cfg, stream);
    stage3.init(cfg.safety, stream);

    if (plant.d_v == nullptr || plant.d_oracle == nullptr ||
        stage1.d_clean_frame == nullptr || stage1.d_global_stats == nullptr ||
        stage2.d_A == nullptr || stage2.d_u_nom == nullptr ||
        stage3.d_vpol_est == nullptr || stage3.d_u_safe == nullptr || stage3.d_tel == nullptr) {
        std::fprintf(stderr, "[writein::ClosedLoopEngine] Stage initialization failed (OOM or CUDA error)\n");
        cleanup_aux_on_fail();
        destroy();
        return;
    }

    check_ok(cudaStreamSynchronize(stream), "init sync");
    if (!ok) {
        cleanup_aux_on_fail();
        destroy();
        return;
    }

    capture_graphs(*this, aux);

    {
        std::lock_guard<std::mutex> lk(g_aux_mutex);
        g_aux_map[this] = aux;
        g_aux_epoch.fetch_add(1ull, std::memory_order_acq_rel);
    }
}

void ClosedLoopEngine::destroy() {
    if (stream != nullptr) {
        cudaStreamSynchronize(stream);
    }

    EngineAuxState aux{};
    bool found = false;
    {
        std::lock_guard<std::mutex> lk(g_aux_mutex);
        auto it = g_aux_map.find(this);
        if (it != g_aux_map.end()) {
            aux   = it->second;
            found = true;
            // Invalidate thread-local caches BEFORE erasing the node so concurrent readers
            // never dereference a freed map entry.
            g_aux_epoch.fetch_add(1ull, std::memory_order_acq_rel);
            g_aux_map.erase(it);
        }
    }

    destroy_graphs(*this, found ? &aux : nullptr);

    stage3.destroy();
    stage2.destroy();
    stage1.destroy();
    plant.destroy();

    if (d_u_zero)           { cudaFree(d_u_zero);               d_u_zero = nullptr; }
    if (d_raw_io_staging)   { cudaFree(d_raw_io_staging);       d_raw_io_staging = nullptr; }
    if (h_raw_io_pinned)    { cudaFreeHost(h_raw_io_pinned);    h_raw_io_pinned = nullptr; }
    if (h_stim_io_pinned)   { cudaFreeHost(h_stim_io_pinned);   h_stim_io_pinned = nullptr; }
    if (h_oracle_pinned)    { cudaFreeHost(h_oracle_pinned);    h_oracle_pinned = nullptr; }
    if (h_s3_tel_pinned)    { cudaFreeHost(h_s3_tel_pinned);    h_s3_tel_pinned = nullptr; }
    if (h_s1_stats_pinned)  { cudaFreeHost(h_s1_stats_pinned);  h_s1_stats_pinned = nullptr; }
    if (h_sigma_max_pinned) { cudaFreeHost(h_sigma_max_pinned); h_sigma_max_pinned = nullptr; }

    if (ev_start) { cudaEventDestroy(ev_start); ev_start = nullptr; }
    if (ev_stop)  { cudaEventDestroy(ev_stop);  ev_stop = nullptr; }
    if (stream)   { cudaStreamDestroy(stream);  stream = nullptr; }

    if (found) {
        if (aux.d_s3_snap_vpol)   cudaFree(aux.d_s3_snap_vpol);
        if (aux.d_s3_snap_dc)     cudaFree(aux.d_s3_snap_dc);
        if (aux.d_s3_snap_temp)   cudaFree(aux.d_s3_snap_temp);
        if (aux.d_s3_snap_k_est)  cudaFree(aux.d_s3_snap_k_est);
        if (aux.d_s3_snap_dual)   cudaFree(aux.d_s3_snap_dual);
        if (aux.d_s3_snap_last_u)     cudaFree(aux.d_s3_snap_last_u);
        if (aux.d_s3_snap_sigma_prev) cudaFree(aux.d_s3_snap_sigma_prev);
        if (aux.d_s3_snap_zone_rearm) cudaFree(aux.d_s3_snap_zone_rearm);
#ifdef _WIN32
        if (aux.timer_period_held) release_win_timer_resolution();
#endif
    }
}

void ClosedLoopEngine::reset(uint32_t seed) {
    if (stream != nullptr) {
        cudaStreamSynchronize(stream);
    }
    cfg.seed                      = seed;
    tick_idx                      = 0;
    host_rng_state                = (seed == 0u) ? 0x9E3779B9u : seed;
    has_explicit_phosphene_target = false;

    plant.reset(seed, stream);
    stage1.reset(stream);
    stage2.reset(stream);
    stage3.reset(stream);

    constexpr size_t kRawFrameBytes = static_cast<size_t>(WI_SAMPLES_PER_TICK) * WI_N_CHANNELS * sizeof(int16_t);
    constexpr size_t kStimCmdBytes  = static_cast<size_t>(WI_N_STIM_ACTIVE) * sizeof(float);

    if (d_raw_io_staging)   cudaMemsetAsync(d_raw_io_staging, 0, kRawFrameBytes, stream);
    EngineAuxState* aux_reset = lookup_aux_fast(this);
    if (aux_reset != nullptr) {
        if (aux_reset->d_s3_snap_vpol)   cudaMemsetAsync(aux_reset->d_s3_snap_vpol,   0, WI_N_STIM_ACTIVE  * sizeof(float), stream);
        if (aux_reset->d_s3_snap_dc)     cudaMemsetAsync(aux_reset->d_s3_snap_dc,     0, WI_N_STIM_ACTIVE  * sizeof(float), stream);
        if (aux_reset->d_s3_snap_temp)   cudaMemsetAsync(aux_reset->d_s3_snap_temp,   0, WI_N_HEAT_ZONES   * sizeof(float), stream);
        if (aux_reset->d_s3_snap_k_est)  cudaMemsetAsync(aux_reset->d_s3_snap_k_est,  0, WI_N_HEAT_ZONES   * sizeof(float), stream);
        if (aux_reset->d_s3_snap_dual)   cudaMemsetAsync(aux_reset->d_s3_snap_dual,   0, WI_CBF_MAX_CONSTR * sizeof(float), stream);
        if (aux_reset->d_s3_snap_last_u)     cudaMemsetAsync(aux_reset->d_s3_snap_last_u,     0, WI_N_STIM_ACTIVE  * sizeof(float), stream);
        if (aux_reset->d_s3_snap_sigma_prev) cudaMemsetAsync(aux_reset->d_s3_snap_sigma_prev, 0, sizeof(float), stream);
        if (aux_reset->d_s3_snap_zone_rearm) {
            float h_rearm_ones[WI_N_HEAT_ZONES];
            for (int z = 0; z < WI_N_HEAT_ZONES; ++z) h_rearm_ones[z] = 1.0f;
            cudaMemcpyAsync(aux_reset->d_s3_snap_zone_rearm, h_rearm_ones, sizeof(h_rearm_ones), cudaMemcpyHostToDevice, stream);
        }
    }
    if (h_raw_io_pinned)    std::memset(h_raw_io_pinned,    0, kRawFrameBytes);
    if (h_stim_io_pinned)   std::memset(h_stim_io_pinned,   0, kStimCmdBytes);
    if (h_oracle_pinned)    std::memset(h_oracle_pinned,    0, sizeof(PlantOracleState));
    if (h_s3_tel_pinned)    std::memset(h_s3_tel_pinned,    0, sizeof(Stage3TelemetryDev));
    if (h_s1_stats_pinned)  std::memset(h_s1_stats_pinned,  0, 4 * sizeof(float));
    if (h_sigma_max_pinned) std::memset(h_sigma_max_pinned, 0, sizeof(float));
    if (stream != nullptr)  cudaStreamSynchronize(stream);
}

void ClosedLoopEngine::set_target_modes(const float* h_target_64) {
    if (!h_target_64) return;
    float clean_modes[WI_N_MODES];
    for (int i = 0; i < WI_N_MODES; ++i) {
        const float raw = h_target_64[i];
        clean_modes[i] = std::isfinite(raw) ? raw : 0.0f;
    }
    stage2.set_target_modes(clean_modes, stream);

    // Only synthesize a coarse 8x8 -> 32x32 phosphene map if caller has not set an explicit 32x32 target.
    if (!has_explicit_phosphene_target) {
        float phosphene_32x32[WI_PHOSPHENE_W * WI_PHOSPHENE_H];
        for (int y = 0; y < WI_PHOSPHENE_H; ++y) {
            int my = y >> 2;
            for (int x = 0; x < WI_PHOSPHENE_W; ++x) {
                int mx = x >> 2;
                float r = h_target_64[my * WI_MODE_W + mx];
                float v = std::isfinite(r)
                    ? std::max(0.0f, std::min(1.0f, (r - 8.0f) / 32.0f))
                    : 0.0f;
                phosphene_32x32[y * WI_PHOSPHENE_W + x] = v;
            }
        }
        plant.set_target_phosphene(phosphene_32x32, stream);
    }
    cudaStreamSynchronize(stream);
}

void ClosedLoopEngine::set_target_phosphene(const float* h_target_32x32) {
    if (!h_target_32x32) return;
    has_explicit_phosphene_target = true;
    plant.set_target_phosphene(h_target_32x32, stream);

    // Downsample 32x32 phosphene image to 8x8 cortical target firing rates for Stage 2 MPC
    float max_val = 0.0f;
    for (int i = 0; i < WI_PHOSPHENE_W * WI_PHOSPHENE_H; ++i) {
        if (std::isfinite(h_target_32x32[i]) && h_target_32x32[i] > max_val) {
            max_val = h_target_32x32[i];
        }
    }
    const bool normalized_img = (max_val <= 2.0f);
    float modes_64[WI_N_MODES];
    for (int my = 0; my < WI_MODE_H; ++my) {
        for (int mx = 0; mx < WI_MODE_W; ++mx) {
            float sum = 0.0f;
            for (int dy = 0; dy < 4; ++dy) {
                for (int dx = 0; dx < 4; ++dx) {
                    int px = mx * 4 + dx;
                    int py = my * 4 + dy;
                    float v = h_target_32x32[py * WI_PHOSPHENE_W + px];
                    if (std::isfinite(v)) sum += std::max(0.0f, v);
                }
            }
            float avg = sum * (1.0f / 16.0f);
            float norm_drive = std::max(0.0f, std::min(1.0f, (avg - 0.08f) / 0.92f));
            modes_64[my * WI_MODE_W + mx] = normalized_img ? (8.0f + 32.0f * norm_drive) : avg;
        }
    }
    stage2.set_target_modes(modes_64, stream);
    cudaStreamSynchronize(stream);
}

void ClosedLoopEngine::update_faults(const wi_fault_config_t& faults) {
    cfg.faults = faults;
    plant.update_faults(faults, stream);
    // All plant faults (cortical, electrode, and thermal asic_power_scale) are hidden from
    // the controller and require no graph rebuild.
}

void ClosedLoopEngine::set_control_mode(wi_control_mode_t mode) {
    if (cfg.mode == mode) return;
    cfg.mode = mode;
    std::lock_guard<std::mutex> lk(g_aux_mutex);
    auto it = g_aux_map.find(this);
    if (it != g_aux_map.end() && it->second.captured_mode != mode) {
        destroy_graphs(*this, &it->second);
    }
}

void ClosedLoopEngine::set_safety_margin(float rate_ceiling_Hz, float issf_margin) {
    cfg.safety.cbf_rate_ceiling_Hz = rate_ceiling_Hz;
    cfg.safety.cbf_issf_margin     = issf_margin;
    stage3.update_config(cfg.safety);

    std::lock_guard<std::mutex> lk(g_aux_mutex);
    auto it = g_aux_map.find(this);
    if (it != g_aux_map.end() &&
        (std::fabs(it->second.captured_cbf_rate_ceiling_Hz - rate_ceiling_Hz) > 1e-6f ||
         std::fabs(it->second.captured_cbf_issf_margin - issf_margin) > 1e-6f)) {
        destroy_graphs(*this, &it->second);
    }
}

void ClosedLoopEngine::set_enable_host_io_sim(bool enable) {
    if (enable_host_io_sim == enable) return;
    enable_host_io_sim = enable;
    if (stream != nullptr) {
        cudaStreamSynchronize(stream);
        if (enable && h_raw_io_pinned != nullptr && plant.d_raw_frame != nullptr) {
            cudaMemcpyAsync(
                h_raw_io_pinned, plant.d_raw_frame,
                static_cast<size_t>(WI_SAMPLES_PER_TICK) * WI_N_CHANNELS * sizeof(int16_t),
                cudaMemcpyDeviceToHost, stream
            );
            cudaStreamSynchronize(stream);
        }
    }
    std::lock_guard<std::mutex> lk(g_aux_mutex);
    auto it = g_aux_map.find(this);
    destroy_graphs(*this, (it != g_aux_map.end()) ? &it->second : nullptr);
}

void ClosedLoopEngine::set_open_loop_gain(float peak_uA) {
    stage2.set_open_loop_gain(peak_uA);
    std::lock_guard<std::mutex> lk(g_aux_mutex);
    auto it = g_aux_map.find(this);
    if (it != g_aux_map.end() &&
        std::fabs(it->second.captured_open_loop_peak_uA - stage2.open_loop_peak_uA) > 1e-6f) {
        destroy_graphs(*this, &it->second);
    }
}

int32_t ClosedLoopEngine::step_tick(wi_tick_telemetry_t* out_tel) {
    if (stream == nullptr) {
        return -1;
    }

    EngineAuxState* aux_ptr = lookup_aux_fast(this);
    if (!aux_ptr) return -2;
    EngineAuxState& aux = *aux_ptr;

    const int32_t tdm = std::max(1, cfg.tdm_period_ticks);
    if (!graphs_captured ||
        aux.captured_mode != cfg.mode ||
        aux.captured_tdm_period != tdm ||
        aux.captured_host_io_sim != enable_host_io_sim ||
        std::fabs(aux.captured_open_loop_peak_uA - stage2.open_loop_peak_uA) > 1e-6f ||
        std::fabs(aux.captured_cbf_rate_ceiling_Hz - cfg.safety.cbf_rate_ceiling_Hz) > 1e-6f ||
        std::fabs(aux.captured_cbf_issf_margin - cfg.safety.cbf_issf_margin) > 1e-6f) {
        capture_graphs(*this, aux);
    }

    const uint64_t cur_tick  = tick_idx;
    const int32_t slot       = static_cast<int32_t>(cur_tick % static_cast<uint64_t>(tdm));
    const TdmSlotFlags sf    = compute_tdm_slot_flags(slot, tdm);
    const int32_t is_zap_now = (slot == 0) ? 1 : 0;

    // Pre-step wireless packet drop & forced stall evaluation
    bool packet_dropped = false;
    if (cfg.faults.packet_drop_prob > 0.0f) {
        float u01 = next_u01(host_rng_state);
        packet_dropped = (cfg.faults.packet_drop_prob >= 1.0f) || (u01 < cfg.faults.packet_drop_prob);
    }
    const bool pre_watchdog_trip = packet_dropped || (cfg.faults.force_watchdog_trip != 0);

    // -------------------------------------------------------------------------
    // Timed Monolithic Controller Pass: [Optional H2D ADC] -> Stage 1 -> Stage 2 -> Stage 3 -> [Optional D2H Stim] + Telemetry
    // -------------------------------------------------------------------------
#ifdef WRITEIN_ENABLE_NVTX
    nvtxRangePushA("writein::controller_graph_tick");
#endif
    const double t0_ms = now_ms();
    cudaEventRecord(ev_start, stream);

    cudaError_t launch_err = cudaSuccess;
    cudaGraphExec_t exec = select_graph_exec_for_slot(*this, aux, slot, tdm);
    if (!pre_watchdog_trip && graphs_captured && exec != nullptr) {
        launch_err = cudaGraphLaunch(exec, stream);
    } else {
        enqueue_controller_pipeline(*this, aux, sf, pre_watchdog_trip ? 1 : 0);
    }

    cudaEventRecord(ev_stop, stream);
    cudaError_t sync_err = cudaStreamSynchronize(stream);
    const double host_wall_ms = now_ms() - t0_ms;
#ifdef WRITEIN_ENABLE_NVTX
    nvtxRangePop();
#endif

    if (launch_err != cudaSuccess || sync_err != cudaSuccess) {
        return -3;
    }

    float gpu_compute_ms = 0.0f;
    cudaEventElapsedTime(&gpu_compute_ms, ev_start, ev_stop);

    // Compute+DMA wall-clock plus assumed 0.85 ms front-end constant (0.50 ms framing + 0.35 ms causal lag)
    const double total_latency_ms = 0.50 + 0.35 + host_wall_ms;

    // -------------------------------------------------------------------------
    // Software Deadline Gate (Simulated Watchdog): blocks late pulse on tick t before plant step.
    // Fail-closed comparison: NaN latency or NaN deadline always trips the gate.
    // -------------------------------------------------------------------------
    const bool current_watchdog_trip =
        pre_watchdog_trip ||
        !(total_latency_ms <= static_cast<double>(cfg.safety.watchdog_deadline_ms));
    const bool late_watchdog_trip = (!pre_watchdog_trip) && current_watchdog_trip;

    const float*  stim_to_plant = current_watchdog_trip ? d_u_zero : stage3.d_u_safe;
    const int32_t zap_to_plant  = current_watchdog_trip ? 0 : is_zap_now;

    if (current_watchdog_trip) {
        if (h_stim_io_pinned != nullptr) {
            std::memset(h_stim_io_pinned, 0, static_cast<size_t>(WI_N_STIM_ACTIVE) * sizeof(float));
        }
        if (late_watchdog_trip && is_zap_now != 0 && aux.d_s3_snap_vpol != nullptr) {
            // Late deadline blowout after Graph 0 ran Stage 3: roll back vpol/dc/temp/k_est/dual_warm/last_u
            // to passive 1-tick decay (u = 0) and zero d_u_safe.
            const float e_ocp = (cfg.safety.coating == WI_COATING_PEDOT_PSS) ? 0.25f : 0.10f;
            k_s3_rollback_watchdog_passive<<<1, 256, 0, stream>>>(
                aux.d_s3_snap_vpol,
                aux.d_s3_snap_dc,
                aux.d_s3_snap_temp,
                aux.d_s3_snap_k_est,
                aux.d_s3_snap_dual,
                aux.d_s3_snap_last_u,
                aux.d_s3_snap_sigma_prev,
                aux.d_s3_snap_zone_rearm,
                stage2.d_u_nom,
                stage1.d_mode_rates,
                plant.d_hw_sense_temp_C,
                stage3.d_vpol_est,
                stage3.d_dc_est_nC,
                stage3.d_temp_est_C,
                stage3.d_k_est,
                stage3.d_sigma_prev,
                stage3.d_zone_rearm,
                stage3.d_qp_dual_warm,
                stage3.d_u_safe,
                stage3.d_last_u_applied,
                stage3.d_tel,
                e_ocp,
                cfg.safety.cbf_rate_ceiling_Hz
            );
            cudaMemcpyAsync(
                h_s3_tel_pinned, stage3.d_tel,
                sizeof(Stage3TelemetryDev), cudaMemcpyDeviceToHost, stream
            );
        } else {
            // Ensure stage3.d_u_safe mirrors the blocked zero pulse for wi_get_last_stim_cmd
            // and next tick's causal Stage 1 / Stage 2 feedback.
            cudaMemcpyAsync(
                stage3.d_u_safe, d_u_zero,
                static_cast<size_t>(WI_N_STIM_ACTIVE) * sizeof(float),
                cudaMemcpyDeviceToDevice, stream
            );
        }
    }

    // -------------------------------------------------------------------------
    // Biophysical V1 Cortex Plant Step (executes watchdog-gated stim_to_plant -> next ADC frame)
    // -------------------------------------------------------------------------
    plant.enqueue_step(stream, stim_to_plant, zap_to_plant, cur_tick, cfg.faults);
    plant.copy_oracle(h_oracle_pinned, stream);
    if (enable_host_io_sim && h_raw_io_pinned != nullptr) {
        // Stage next tick's plant ADC frame into host pinned memory (simulating ADC DMA arrival)
        cudaMemcpyAsync(
            h_raw_io_pinned, plant.d_raw_frame,
            static_cast<size_t>(WI_SAMPLES_PER_TICK) * WI_N_CHANNELS * sizeof(int16_t),
            cudaMemcpyDeviceToHost, stream
        );
    }
    sync_err = cudaStreamSynchronize(stream);
    if (sync_err != cudaSuccess) {
        return -4;
    }

    if (out_tel != nullptr) {
        out_tel->tick_idx              = cur_tick;
        out_tel->is_zap_slot           = is_zap_now;
        out_tel->host_wall_ms          = host_wall_ms;
        out_tel->gpu_compute_ms        = gpu_compute_ms;
        out_tel->total_latency_ms      = static_cast<float>(total_latency_ms);

        uint32_t sflags = h_s3_tel_pinned->safety_flags;
        if (late_watchdog_trip) {
            // Clear phantom non-watchdog flags from the aborted post-deadline execution,
            // while preserving WI_SAFE_NONFINITE_FAULT if rollback detected non-finite inputs.
            sflags = static_cast<uint32_t>(WI_SAFE_DEADMAN_WATCHDOG)
                   | (h_s3_tel_pinned->safety_flags & static_cast<uint32_t>(WI_SAFE_NONFINITE_FAULT));
        } else if (current_watchdog_trip) {
            sflags |= static_cast<uint32_t>(WI_SAFE_DEADMAN_WATCHDOG);
        }
        out_tel->safety_flags          = sflags;

        // Stage 0 plant ground truth (reported separately from Stage 3 internal estimates)
        out_tel->max_charge_nC         = h_oracle_pinned->max_charge_nC;
        out_tel->max_abs_vpol_V        = h_oracle_pinned->max_abs_vpol_V;
        out_tel->max_abs_vrail_V       = h_oracle_pinned->max_abs_vrail_V;
        out_tel->max_dc_leak_nA        = h_oracle_pinned->max_dc_leak_nA;
        out_tel->max_delta_temp_C      = h_oracle_pinned->max_delta_temp_C;
        out_tel->net_return_current_uA = h_oracle_pinned->net_return_current_uA;

        out_tel->sigma_max_At          = h_sigma_max_pinned[0];
        out_tel->pop_rate_Hz           = h_s1_stats_pinned[0];
        out_tel->lfp_sync_index        = h_s1_stats_pinned[1];
        out_tel->mean_stim_uA          = current_watchdog_trip ? 0.0f : h_s3_tel_pinned->mean_stim_uA;
        out_tel->cbf_mod_norm          = h_s3_tel_pinned->cbf_mod_norm;

        // Ground-truth plant neural oracle metrics (including focal hotspot detection)
        out_tel->oracle_exc_rate_Hz          = h_oracle_pinned->exc_rate_Hz;
        out_tel->oracle_sync_index           = h_oracle_pinned->sync_index;
        out_tel->oracle_seizure_active       = h_oracle_pinned->seizure_active;
        out_tel->oracle_electrochem_viol     = h_oracle_pinned->electrochem_viol;
        out_tel->oracle_phosphene_mse        = h_oracle_pinned->phosphene_mse;
        out_tel->oracle_peak_mode_rate_Hz    = h_oracle_pinned->peak_mode_rate_Hz;
        out_tel->oracle_focal_seizure_active = h_oracle_pinned->focal_seizure_active;

        // Separate Stage 3 internal tracker estimates (for audit against Plant ground truth)
        out_tel->s3_est_vpol_V               = h_s3_tel_pinned->max_abs_vpol_V;
        out_tel->s3_est_temp_C               = h_s3_tel_pinned->max_delta_temp_C;
        out_tel->qp_iters_used               = current_watchdog_trip ? 0 : h_s3_tel_pinned->qp_iters_used;
    }

    ++tick_idx;
    return 0;
}

// =============================================================================
// Internal CUDA-side C ABI implementation helpers (invoked by pure-CXX src/c_api.cpp)
// =============================================================================
namespace detail {

double quantile_sorted_d(const std::vector<double>& sorted, double q) {
    if (sorted.empty()) return 0.0;
    if (sorted.size() == 1) return sorted[0];
    double idx = q * static_cast<double>(sorted.size() - 1);
    size_t lo = static_cast<size_t>(std::floor(idx));
    size_t hi = std::min(lo + 1, sorted.size() - 1);
    double frac = idx - static_cast<double>(lo);
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

ClosedLoopEngine* engine_create_cuda(const wi_engine_config_t* cfg) {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        cudaGetLastError();
        return nullptr;
    }

    wi_engine_config_t effective = (cfg != nullptr)
        ? *cfg
        : writein::default_config(WI_MODE_SHIELDED_CBF, 20261215u);

    ClosedLoopEngine* eng = new (std::nothrow) ClosedLoopEngine();
    if (!eng) return nullptr;

    eng->init(effective);
    if (eng->stream == nullptr || cudaGetLastError() != cudaSuccess) {
        eng->destroy();
        delete eng;
        return nullptr;
    }
    return eng;
}

void engine_destroy_cuda(ClosedLoopEngine* eng) {
    if (!eng) return;
    eng->destroy();
    delete eng;
}

void engine_reset_cuda(ClosedLoopEngine* eng, uint32_t seed) {
    if (!eng) return;
    eng->reset(seed);
}

void engine_set_target_modes_cuda(ClosedLoopEngine* eng, const float* target_modes_64) {
    if (!eng || !target_modes_64) return;
    eng->set_target_modes(target_modes_64);
}

void engine_set_target_phosphene_cuda(ClosedLoopEngine* eng, const float* target_32x32) {
    if (!eng || !target_32x32) return;
    eng->set_target_phosphene(target_32x32);
}

void engine_update_faults_cuda(ClosedLoopEngine* eng, const wi_fault_config_t* faults) {
    if (!eng || !faults) return;
    eng->update_faults(*faults);
}

void engine_set_control_mode_cuda(ClosedLoopEngine* eng, int32_t mode) {
    if (!eng) return;
    int32_t clamped = std::max(0, std::min(4, mode));
    eng->set_control_mode(static_cast<wi_control_mode_t>(clamped));
}

void engine_set_safety_margin_cuda(ClosedLoopEngine* eng, float cbf_rate_ceiling_Hz, float cbf_issf_margin) {
    if (!eng) return;
    eng->set_safety_margin(cbf_rate_ceiling_Hz, cbf_issf_margin);
}

void engine_set_enable_host_io_sim_cuda(ClosedLoopEngine* eng, int32_t enable) {
    if (!eng) return;
    eng->set_enable_host_io_sim(enable != 0);
}

void engine_set_open_loop_gain_cuda(ClosedLoopEngine* eng, float peak_uA) {
    if (!eng) return;
    eng->set_open_loop_gain(peak_uA);
}

int32_t engine_step_tick_cuda(ClosedLoopEngine* eng, wi_tick_telemetry_t* out_tel) {
    if (!eng) return -1;
    return eng->step_tick(out_tel);
}

void engine_get_phosphene_cuda(ClosedLoopEngine* eng, float* out_32x32) {
    if (!eng || !out_32x32) return;
    eng->plant.copy_phosphene(out_32x32, eng->stream);
    cudaStreamSynchronize(eng->stream);
}

void engine_get_oracle_modes_cuda(ClosedLoopEngine* eng, float* out_64) {
    if (!eng || !out_64) return;
    eng->plant.copy_oracle_modes(out_64, eng->stream);
    cudaStreamSynchronize(eng->stream);
}

void engine_get_demixed_modes_cuda(ClosedLoopEngine* eng, float* out_64) {
    if (!eng || !out_64) return;
    cudaMemcpyAsync(
        out_64, eng->stage1.d_mode_rates,
        WI_N_MODES * sizeof(float), cudaMemcpyDeviceToHost, eng->stream
    );
    cudaStreamSynchronize(eng->stream);
}

void engine_get_last_raw_frame_cuda(ClosedLoopEngine* eng, int16_t* out_10x1024) {
    if (!eng || !out_10x1024) return;
    eng->plant.copy_raw_frame(out_10x1024, eng->stream);
    cudaStreamSynchronize(eng->stream);
}

void engine_get_last_clean_frame_cuda(ClosedLoopEngine* eng, float* out_10x1024) {
    if (!eng || !out_10x1024) return;
    cudaMemcpyAsync(
        out_10x1024, eng->stage1.d_clean_frame,
        WI_SAMPLES_PER_TICK * WI_N_CHANNELS * sizeof(float), cudaMemcpyDeviceToHost, eng->stream
    );
    cudaStreamSynchronize(eng->stream);
}

void engine_get_last_stim_cmd_cuda(ClosedLoopEngine* eng, float* out_128) {
    if (!eng || !out_128) return;
    cudaMemcpyAsync(
        out_128, eng->stage3.d_u_safe,
        WI_N_STIM_ACTIVE * sizeof(float), cudaMemcpyDeviceToHost, eng->stream
    );
    cudaStreamSynchronize(eng->stream);
}

void engine_get_heat_map_cuda(ClosedLoopEngine* eng, float* out_16) {
    if (!eng || !out_16) return;
    eng->plant.copy_heat_map(out_16, eng->stream);
    cudaStreamSynchronize(eng->stream);
}

// Native N-channel Stage-1 replay (1..1024 ch, nullable stim mask, explicit blanking toggle,
// and non-zap post-pulse artifact rejection dB).
int32_t replay_stage1_raw_ex_cuda(
    const int16_t* raw_frames,
    const int32_t* stim_mask,
    int32_t n_channels,
    int32_t n_ticks,
    int32_t enable_blanking,
    float* out_clean_frames,
    float* out_spike_counts,
    wi_stage1_bench_t* out_bench
) {
    if (!raw_frames || n_ticks <= 0 || !out_bench) {
        return -1;
    }
    if (n_channels < 1 || n_channels > WI_N_CHANNELS) {
        return -1;
    }

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        cudaGetLastError();
        return -2;
    }

    const int32_t sync_mode = resolve_sync_mode();
    g_effective_sync_mode.store(sync_mode, std::memory_order_release);
    cudaError_t flag_err = cudaSetDeviceFlags(cuda_flag_for_sync_mode(sync_mode));
    if (flag_err == cudaErrorSetOnActiveProcess) {
        cudaGetLastError();
    }

#ifdef _WIN32
    acquire_win_timer_resolution();
#endif

    const int32_t blanking_flag = (enable_blanking != 0) ? 1 : 0;
    const size_t frame_elems    = static_cast<size_t>(WI_SAMPLES_PER_TICK) * static_cast<size_t>(n_channels);
    const size_t raw_bytes      = frame_elems * sizeof(int16_t);
    const size_t clean_bytes    = frame_elems * sizeof(float);
    const size_t spike_bytes    = static_cast<size_t>(n_channels) * sizeof(float);
    const size_t alloc_raw_bytes = std::max(
        raw_bytes, static_cast<size_t>(WI_SAMPLES_PER_TICK) * WI_N_CHANNELS * sizeof(int16_t)
    );

    cudaStream_t stream   = nullptr;
    Stage1Demixer demix;
    int16_t* d_raw_frame  = nullptr;
    int16_t* h_raw_pin    = nullptr;
    float*   h_stats_pin  = nullptr;
    float*   h_spikes_pin = nullptr;
    float*   h_clean_pin  = nullptr;

    bool alloc_ok = true;
    auto chk = [&](cudaError_t err) {
        if (!alloc_ok) return;
        if (err != cudaSuccess) {
            cudaGetLastError();
            alloc_ok = false;
        }
    };

    chk(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    if (alloc_ok) {
        demix.init(20261215u, n_channels, stream);
        if (demix.d_clean_frame == nullptr || demix.d_global_stats == nullptr) {
            alloc_ok = false;
        }
    }
    chk(cudaMalloc(&d_raw_frame, alloc_raw_bytes));
    if (alloc_ok) {
        chk(cudaMemsetAsync(d_raw_frame, 0, alloc_raw_bytes, stream));
    }
    chk(cudaHostAlloc(&h_raw_pin,    raw_bytes,         cudaHostAllocDefault));
    chk(cudaHostAlloc(&h_stats_pin,  4 * sizeof(float), cudaHostAllocDefault));
    chk(cudaHostAlloc(&h_spikes_pin, spike_bytes,       cudaHostAllocDefault));
    if (out_clean_frames != nullptr) {
        chk(cudaHostAlloc(&h_clean_pin, clean_bytes, cudaHostAllocDefault));
    }

    if (!alloc_ok) {
        if (h_clean_pin)  cudaFreeHost(h_clean_pin);
        if (h_spikes_pin) cudaFreeHost(h_spikes_pin);
        if (h_stats_pin)  cudaFreeHost(h_stats_pin);
        if (h_raw_pin)    cudaFreeHost(h_raw_pin);
        if (d_raw_frame)  cudaFree(d_raw_frame);
        demix.destroy();
        if (stream)       cudaStreamDestroy(stream);
#ifdef _WIN32
        release_win_timer_resolution();
#endif
        return -4;
    }

    // Capture 3 CUDA graphs for Stage 1 replay (0=Zap, 1=Recover, 2=Listen)
    // Pass nullptr for d_last_stim_uA (replay mode without stimulation command input).
    cudaGraph_t s1_graphs[3]{nullptr, nullptr, nullptr};
    cudaGraphExec_t s1_execs[3]{nullptr, nullptr, nullptr};
    bool s1_captured = true;
    const int32_t g_zap[3] = {1, 0, 0};
    const int32_t g_rec[3] = {0, 1, 0};

    cudaStreamSynchronize(stream);
    for (int g = 0; g < 3; ++g) {
        if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            cudaGetLastError();
            s1_captured = false;
            break;
        }
        cudaMemcpyAsync(d_raw_frame, h_raw_pin, raw_bytes, cudaMemcpyHostToDevice, stream);
        demix.enqueue_step(stream, d_raw_frame, /*d_last_stim_uA=*/nullptr, g_zap[g], g_rec[g], blanking_flag);
        cudaMemcpyAsync(h_stats_pin, demix.d_global_stats, 4 * sizeof(float), cudaMemcpyDeviceToHost, stream);
        cudaMemcpyAsync(h_spikes_pin, demix.d_spike_counts, spike_bytes, cudaMemcpyDeviceToHost, stream);
        if (h_clean_pin != nullptr) {
            cudaMemcpyAsync(h_clean_pin, demix.d_clean_frame, clean_bytes, cudaMemcpyDeviceToHost, stream);
        }
        if (cudaStreamEndCapture(stream, &s1_graphs[g]) != cudaSuccess ||
            cudaGraphInstantiateWithFlags(&s1_execs[g], s1_graphs[g], 0) != cudaSuccess) {
            cudaGetLastError();
            s1_captured = false;
            break;
        }
        cudaError_t up_err = cudaGraphUpload(s1_execs[g], stream);
        if (up_err != cudaSuccess) {
            cudaGetLastError();
        }
    }
    if (!s1_captured) {
        for (int g = 0; g < 3; ++g) {
            if (s1_execs[g])  { cudaGraphExecDestroy(s1_execs[g]); s1_execs[g] = nullptr; }
            if (s1_graphs[g]) { cudaGraphDestroy(s1_graphs[g]);    s1_graphs[g] = nullptr; }
        }
    }

    // Untimed 1-tick warmup followed by clean reset so lazy driver init does not skew tick 0
    std::memcpy(h_raw_pin, raw_frames, raw_bytes);
    if (s1_captured) {
        cudaGraphLaunch(s1_execs[2], stream);
    } else {
        cudaMemcpyAsync(d_raw_frame, h_raw_pin, raw_bytes, cudaMemcpyHostToDevice, stream);
        demix.enqueue_step(stream, d_raw_frame, nullptr, 0, 0, blanking_flag);
    }
    cudaStreamSynchronize(stream);
    demix.reset(stream);

    std::vector<double> lat_ms(static_cast<size_t>(n_ticks), 0.0);
    // Non-zap post-pulse artifact rejection accumulators (ticks +1..+5 after Zap, excluding is_zap==1)
    double post_raw_pow_sum      = 0.0;
    double post_clean_pow_sum    = 0.0;
    double nonzap_raw_pow_sum    = 0.0;
    double nonzap_clean_pow_sum  = 0.0;
    int64_t post_tick_count      = 0;
    int32_t ticks_since_zap      = 999999;
    double total_spikes          = 0.0;

    int32_t rc = 0;
    for (int32_t t = 0; t < n_ticks; ++t) {
        const int32_t is_zap = (stim_mask != nullptr && stim_mask[t] != 0) ? 1 : 0;
        if (is_zap) {
            ticks_since_zap = 0;
        } else if (ticks_since_zap < 999999) {
            ++ticks_since_zap;
        }
        const int32_t is_rec = (!is_zap && ticks_since_zap == 1) ? 1 : 0;
        const int g_idx = is_zap ? 0 : (is_rec ? 1 : 2);

        const int16_t* src_frame = raw_frames + static_cast<size_t>(t) * frame_elems;
        std::memcpy(h_raw_pin, src_frame, raw_bytes);

        const double t0 = now_ms();
        cudaError_t err = cudaSuccess;
        if (s1_captured) {
            err = cudaGraphLaunch(s1_execs[g_idx], stream);
        } else {
            cudaMemcpyAsync(d_raw_frame, h_raw_pin, raw_bytes, cudaMemcpyHostToDevice, stream);
            demix.enqueue_step(stream, d_raw_frame, nullptr, is_zap, is_rec, blanking_flag);
            cudaMemcpyAsync(h_stats_pin, demix.d_global_stats, 4 * sizeof(float), cudaMemcpyDeviceToHost, stream);
            cudaMemcpyAsync(h_spikes_pin, demix.d_spike_counts, spike_bytes, cudaMemcpyDeviceToHost, stream);
            if (h_clean_pin != nullptr) {
                cudaMemcpyAsync(h_clean_pin, demix.d_clean_frame, clean_bytes, cudaMemcpyDeviceToHost, stream);
            }
        }
        cudaError_t serr = cudaStreamSynchronize(stream);
        const double dt_ms = now_ms() - t0;

        if (err != cudaSuccess || serr != cudaSuccess) {
            rc = -3;
            break;
        }

        lat_ms[static_cast<size_t>(t)] = dt_ms;

        // Strictly accumulate non-zap post-pulse power from Stage 1's d_global_stats[2..3]
        if (!is_zap) {
            const double raw_p   = (std::isfinite(h_stats_pin[2]) && h_stats_pin[2] > 0.0f) ? static_cast<double>(h_stats_pin[2]) : 0.0;
            const double clean_p = (std::isfinite(h_stats_pin[3]) && h_stats_pin[3] > 0.0f) ? static_cast<double>(h_stats_pin[3]) : 0.0;
            nonzap_raw_pow_sum   += raw_p;
            nonzap_clean_pow_sum += clean_p;
            if (ticks_since_zap >= 1 && ticks_since_zap <= 5) {
                post_raw_pow_sum   += raw_p;
                post_clean_pow_sum += clean_p;
                ++post_tick_count;
            }
        }

        double tick_spikes = 0.0;
        for (int c = 0; c < n_channels; ++c) {
            float sc = h_spikes_pin[c];
            if (std::isfinite(sc) && sc > 0.0f) tick_spikes += static_cast<double>(sc);
        }
        total_spikes += tick_spikes;

        if (out_spike_counts != nullptr) {
            std::memcpy(
                out_spike_counts + static_cast<size_t>(t) * static_cast<size_t>(n_channels),
                h_spikes_pin,
                spike_bytes
            );
        }
        if (out_clean_frames != nullptr && h_clean_pin != nullptr) {
            std::memcpy(
                out_clean_frames + static_cast<size_t>(t) * frame_elems,
                h_clean_pin,
                clean_bytes
            );
        }
    }

    if (rc == 0) {
        std::sort(lat_ms.begin(), lat_ms.end());
        out_bench->n_channels = n_channels;
        out_bench->n_ticks    = n_ticks;
        out_bench->p50_ms     = quantile_sorted_d(lat_ms, 0.50);
        out_bench->p99_ms     = quantile_sorted_d(lat_ms, 0.99);
        out_bench->p999_ms    = quantile_sorted_d(lat_ms, 0.999);
        out_bench->max_ms     = lat_ms.empty() ? 0.0 : lat_ms.back();

        double ref_raw   = (post_tick_count > 0 && post_raw_pow_sum > 1e-12) ? post_raw_pow_sum : nonzap_raw_pow_sum;
        double ref_clean = (post_tick_count > 0 && post_raw_pow_sum > 1e-12) ? post_clean_pow_sum : nonzap_clean_pow_sum;
        if (ref_raw > 1e-12 && ref_clean > 1e-12) {
            out_bench->artifact_rejection_dB = static_cast<float>(10.0 * std::log10(ref_raw / ref_clean));
        } else if (ref_raw > 1e-12) {
            out_bench->artifact_rejection_dB = 60.0f;
        } else {
            out_bench->artifact_rejection_dB = 0.0f;
        }
        out_bench->total_spikes_detected = static_cast<float>(total_spikes);
    }

    for (int g = 0; g < 3; ++g) {
        if (s1_execs[g])  cudaGraphExecDestroy(s1_execs[g]);
        if (s1_graphs[g]) cudaGraphDestroy(s1_graphs[g]);
    }
    if (h_clean_pin)  cudaFreeHost(h_clean_pin);
    if (h_spikes_pin) cudaFreeHost(h_spikes_pin);
    if (h_stats_pin)  cudaFreeHost(h_stats_pin);
    if (h_raw_pin)    cudaFreeHost(h_raw_pin);
    cudaFree(d_raw_frame);
    demix.destroy();
    cudaStreamDestroy(stream);

#ifdef _WIN32
    release_win_timer_resolution();
#endif
    return rc;
}

void set_sync_mode_cuda(int32_t sync_mode) {
    if (sync_mode < -1 || sync_mode > 2) sync_mode = -1;
    g_requested_sync_mode.store(sync_mode, std::memory_order_release);
}

// =============================================================================
// Single-CPU-Core Stage-3 17-Constraint Preconditioned FISTA QP + Full 5-Layer Benchmark
// Algorithmic parity with GPU stage3_cbf.cu:
// - Symmetric 17x17 Gram matrix + 8-step power iteration seeded from strongest row + Gershgorin bound
// - 1.5e-6 inward ULP slack hn_solve, scale-invariant 0.80x damped dual warm-starting
// - Up to 120 iters O'Donoghue-Candes adaptive-restart FISTA with KKT early exit
// - Safeguarded 1D piecewise-linear dual coordinate maximization polish (up to 72 sweeps;
//   6 inner safeguarded directional-slope Newton-bisection steps on branch==1 upward moves,
//   exact -lam[k] test + 7-step safeguarded Newton-bisection on [-lam[k], 0] for downward moves)
// - FP64 constraint verification (<= 2.5e-5) + 1-step deterministic scalar-shrink fallback
// =============================================================================
static float cpu_stage3_qp_solve(
    const float unom[WI_N_STIM_ACTIVE],
    const float umin[WI_N_STIM_ACTIVE],
    const float umax[WI_N_STIM_ACTIVE],
    const float G[WI_CBF_MAX_CONSTR][WI_N_STIM_ACTIVE],
    const float h[WI_CBF_MAX_CONSTR],
    float lam_warm[WI_CBF_MAX_CONSTR],
    float u_out[WI_N_STIM_ACTIVE],
    bool& fallback_used
) {
    constexpr int M = WI_N_STIM_ACTIVE;
    constexpr int K = WI_CBF_MAX_CONSTR; // 17 non-collinear rows
    constexpr int kMaxIters        = 120;
    constexpr int kMaxPolishSweeps = 72;
    constexpr int kPowerIters      = 8;

    fallback_used = false;
    float lo_box[M];
    float hi_box[M];
    float u0[M];
    for (int j = 0; j < M; ++j) {
        float lo = umin[j];
        float hi = (umax[j] < lo) ? lo : umax[j];
        lo_box[j] = lo;
        hi_box[j] = hi;
        u_out[j]  = std::fmin(std::fmax(unom[j], lo), hi);
        u0[j]     = std::fmin(std::fmax(0.0f, lo), hi);
    }

    // Fast path: check in FP64 if box-projected u_nom already satisfies all 17 constraints
    bool box_feasible = true;
    for (int k = 0; k < K; ++k) {
        double dot = 0.0;
        for (int j = 0; j < M; ++j) {
            dot += static_cast<double>(G[k][j]) * static_cast<double>(u_out[j]);
        }
        if (!(dot <= static_cast<double>(h[k]) + 1.0e-6)) {
            box_feasible = false;
            break;
        }
    }
    if (box_feasible) {
        for (int k = 0; k < K; ++k) lam_warm[k] = 0.0f;
        return 0.0f;
    }

    // Step 1: Row-normalize G into contiguous row-major Gn[K][M] with 1.5e-6 inward ULP slack hn_solve
    float Gn[K][M];
    float hn[K];
    float hn_solve[K];
    float row_norm[K];
    int active[K];
    for (int k = 0; k < K; ++k) {
        float nsq = 0.0f;
        for (int j = 0; j < M; ++j) nsq += G[k][j] * G[k][j];
        float rn = std::sqrt(std::fmax(nsq, 0.0f));
        if (rn > 1.0e-8f) {
            float inv = 1.0f / rn;
            for (int j = 0; j < M; ++j) Gn[k][j] = G[k][j] * inv;
            float hn_val = h[k] * inv;
            float slack  = 1.5e-6f * std::fabs(hn_val);
            row_norm[k] = rn;
            hn[k]       = hn_val;
            hn_solve[k] = hn_val - slack;
            active[k]   = 1;
        } else {
            for (int j = 0; j < M; ++j) Gn[k][j] = 0.0f;
            row_norm[k] = 0.0f;
            hn[k]       = (h[k] >= 0.0f) ? 1.0f : -1.0f;
            hn_solve[k] = hn[k];
            active[k]   = 0;
        }
    }

    // Step 2: Exact signed symmetric 17x17 Gram matrix Gram[k][l] = <Gn[k], Gn[l]>
    float Gram[K][K]{};
    for (int k = 0; k < K; ++k) {
        if (!active[k]) continue;
        Gram[k][k] = 1.0f;
        for (int l = k + 1; l < K; ++l) {
            if (!active[l]) continue;
            float dot = 0.0f;
            for (int j = 0; j < M; ++j) dot += Gn[k][j] * Gn[l][j];
            Gram[k][l] = dot;
            Gram[l][k] = dot;
        }
    }

    // Step 2b: Spectral Lipschitz norm L_gram = ||Gram||_2 via 8-step power iteration
    //          seeded from strongest row of Gram, bounded above by Gershgorin.
    float gersh_max = 1.0f;
    float best_l2   = -1.0f;
    int   k_star    = 0;
    for (int k = 0; k < K; ++k) {
        if (!active[k]) continue;
        float g_row = 0.0f;
        float l2_sq = 0.0f;
        for (int l = 0; l < K; ++l) {
            float qkl = Gram[k][l];
            g_row += std::fabs(qkl);
            l2_sq += qkl * qkl;
        }
        if (g_row > gersh_max) gersh_max = g_row;
        if (l2_sq > best_l2) {
            best_l2 = l2_sq;
            k_star  = k;
        }
    }

    float pv[K]{};
    float vnorm_sq = 0.0f;
    for (int k = 0; k < K; ++k) {
        if (active[k]) {
            float pert = 1.0e-3f * (1.0f + 0.1f * static_cast<float>((k * 7 + 3) & 15));
            pv[k] = Gram[k_star][k] + pert;
            vnorm_sq += pv[k] * pv[k];
        }
    }
    float vnorm = std::sqrt(std::fmax(vnorm_sq, 0.0f));
    if (vnorm > 1.0e-12f) {
        float inv_vn = 1.0f / vnorm;
        for (int k = 0; k < K; ++k) pv[k] *= inv_vn;
    }

    float lam_est = 1.0f;
    for (int pi = 0; pi < kPowerIters; ++pi) {
        float pw[K]{};
        float norm2 = 0.0f;
        for (int k = 0; k < K; ++k) {
            if (!active[k]) continue;
            float acc = 0.0f;
            for (int l = 0; l < K; ++l) acc += Gram[k][l] * pv[l];
            pw[k] = acc;
            norm2 += acc * acc;
        }
        float nrm = std::sqrt(std::fmax(norm2, 0.0f));
        if (nrm > 1.0e-12f) {
            lam_est = nrm;
            float inv_n = 1.0f / nrm;
            for (int k = 0; k < K; ++k) pv[k] = pw[k] * inv_n;
        }
    }
    const float L_gram = std::fmin(gersh_max, std::fmax(1.0f, 1.02f * lam_est));
    const float step   = 0.98f / L_gram;

    // Step 2c: Load scale-invariant damped warm-start duals (0.80x)
    float lam[K]{};
    float y[K]{};
    bool warm_nonzero = false;
    for (int k = 0; k < K; ++k) {
        float w_init = 0.0f;
        if (active[k] && std::isfinite(lam_warm[k]) && lam_warm[k] > 0.0f) {
            w_init = std::fmin(0.80f * lam_warm[k] * row_norm[k], 1.0e4f);
            if (w_init > 0.0f) warm_nonzero = true;
        }
        lam[k] = w_init;
        y[k]   = w_init;
    }
    if (warm_nonzero) {
        for (int j = 0; j < M; ++j) {
            float g = 0.0f;
            for (int k = 0; k < K; ++k) g += y[k] * Gn[k][j];
            u_out[j] = std::fmin(std::fmax(unom[j] - g, lo_box[j]), hi_box[j]);
        }
    }

    // Step 3: Up to 120 Iterations of Adaptive-Restart FISTA with Exact KKT Early Exit
    float t_n = 1.0f;
    bool converged = false;
    for (int iter = 0; iter < kMaxIters; ++iter) {
        float lam_new[K];
        float r_sum   = 0.0f;
        float max_v   = 0.0f;
        float max_kkt = 0.0f;

        for (int k = 0; k < K; ++k) {
            if (!active[k]) {
                lam_new[k] = 0.0f;
                float ve = (h[k] < -1.0e-6f) ? -h[k] : 0.0f;
                if (ve > max_v) max_v = ve;
                continue;
            }
            float dot = 0.0f;
            for (int j = 0; j < M; ++j) dot += Gn[k][j] * u_out[j];
            const float grad_k = dot - hn_solve[k];
            const float lnew   = std::fmin(1.0e6f, std::fmax(0.0f, y[k] + step * grad_k));
            lam_new[k] = lnew;
            r_sum += (y[k] - lnew) * (lnew - lam[k]);

            const float viol_tol = std::fmax(1.0e-6f, 5.0e-7f * std::fmax(0.0f, h[k]));
            const float viol_o   = row_norm[k] * grad_k;
            const float ve       = (viol_o > viol_tol) ? (viol_o - viol_tol) : 0.0f;
            if (ve > max_v) max_v = ve;

            const float kkt_tol  = step * std::fmax(1.0e-5f, 1.0e-6f * (1.0f + std::fabs(hn[k])));
            const float kkt_diff = std::fabs(lnew - y[k]);
            const float ke       = (kkt_diff > kkt_tol) ? (kkt_diff - kkt_tol) : 0.0f;
            if (ke > max_kkt) max_kkt = ke;
        }

        if (max_v == 0.0f && max_kkt == 0.0f) {
            converged = true;
            for (int k = 0; k < K; ++k) lam[k] = y[k];
            break;
        }

        float beta = 0.0f;
        if (r_sum > 0.0f) {
            t_n  = 1.0f;
            beta = 0.0f;
        } else {
            float t_new = 0.5f * (1.0f + std::sqrt(1.0f + 4.0f * t_n * t_n));
            beta = (t_n - 1.0f) / t_new;
            t_n  = t_new;
        }

        for (int k = 0; k < K; ++k) {
            y[k]   = std::fmin(1.0e6f, std::fmax(0.0f, lam_new[k] + beta * (lam_new[k] - lam[k])));
            lam[k] = lam_new[k];
        }

        const float* dv = (iter == kMaxIters - 1) ? lam : y;
        for (int j = 0; j < M; ++j) {
            float g = 0.0f;
            for (int k = 0; k < K; ++k) g += dv[k] * Gn[k][j];
            u_out[j] = std::fmin(std::fmax(unom[j] - g, lo_box[j]), hi_box[j]);
        }
    }

    // Step 3d: Safeguarded 1D Piecewise-Linear Dual Coordinate Maximization Polish (up to 56 sweeps)
    // Runs only if FISTA did not hit KKT early exit.
    if (!converged) {
        float v_work[M];
        for (int j = 0; j < M; ++j) {
            float g = 0.0f;
            for (int k = 0; k < K; ++k) g += lam[k] * Gn[k][j];
            v_work[j] = unom[j] - g;
            u_out[j]  = std::fmin(std::fmax(v_work[j], lo_box[j]), hi_box[j]);
        }

        for (int sw = 0; sw < kMaxPolishSweeps; ++sw) {
            bool sweep_moved = false;
            for (int k = 0; k < K; ++k) {
                if (!active[k]) continue;

                float dot = 0.0f;
                for (int j = 0; j < M; ++j) dot += Gn[k][j] * u_out[j];
                const float grad = dot - hn_solve[k];

                const float grad_tol = std::fmin(1.0e-6f, 5.0e-6f / std::fmax(row_norm[k], 1.0f));
                const float phi_tol  = std::fmin(1.0e-7f, 1.0e-6f / std::fmax(row_norm[k], 1.0f));

                float delta = 0.0f;
                if (grad > grad_tol) {
                    // Branch 1 upward safeguarded directional-slope Newton-bisection on [0, 1e6 - lam[k]]
                    // Properly brackets overshoots (phi < 0) with d_hi instead of premature exit.
                    const float d_max = 1.0e6f - lam[k];
                    if (d_max > 0.0f) {
                        float d_lo   = 0.0f;
                        float d_hi   = d_max;
                        bool  has_hi = false;
                        for (int it = 0; it < 6; ++it) {
                            float phi         = -hn_solve[k];
                            float slope_pos   = 0.0f;
                            float slope_neg   = 0.0f;
                            float d_enter_pos = 1.0e30f;
                            float d_enter_neg = 1.0e30f;
                            for (int j = 0; j < M; ++j) {
                                const float g  = Gn[k][j];
                                const float w  = v_work[j] - delta * g;
                                const float lo = lo_box[j];
                                const float hi = hi_box[j];
                                phi += g * std::fmin(std::fmax(w, lo), hi);
                                if (hi > lo && g != 0.0f) {
                                    if ((g > 0.0f && w > lo && w <= hi) || (g < 0.0f && w >= lo && w < hi)) {
                                        slope_pos += g * g;
                                    } else if (g > 0.0f && w > hi) {
                                        float de = (w - hi) / g;
                                        if (de < d_enter_pos) d_enter_pos = de;
                                    } else if (g < 0.0f && w < lo) {
                                        float de = (w - lo) / g;
                                        if (de < d_enter_pos) d_enter_pos = de;
                                    }

                                    if ((g > 0.0f && w >= lo && w < hi) || (g < 0.0f && w > lo && w <= hi)) {
                                        slope_neg += g * g;
                                    } else if (g > 0.0f && w < lo) {
                                        float de = (lo - w) / g;
                                        if (de < d_enter_neg) d_enter_neg = de;
                                    } else if (g < 0.0f && w > hi) {
                                        float de = (hi - w) / g;
                                        if (de < d_enter_neg) d_enter_neg = de;
                                    }
                                }
                            }
                            if (std::fabs(phi) <= phi_tol) break;
                            const bool move_pos = (phi > 0.0f);
                            if (move_pos) {
                                d_lo = delta;
                            } else {
                                d_hi   = delta;
                                has_hi = true;
                            }
                            const float slope   = move_pos ? slope_pos   : slope_neg;
                            const float d_enter = move_pos ? d_enter_pos : d_enter_neg;
                            float cand = delta;
                            if (slope > 1.0e-10f) {
                                cand = delta + phi / slope;
                            } else if (d_enter < 1.0e20f) {
                                const float jump = d_enter * (1.0f + 1.0e-5f) + 1.0e-6f;
                                cand = move_pos ? (delta + jump) : (delta - jump);
                            } else if (has_hi) {
                                cand = 0.5f * (d_lo + d_hi);
                            } else {
                                delta = d_max;
                                break;
                            }
                            cand = std::fmin(std::fmax(cand, 0.0f), d_max);
                            if (has_hi && !(cand > d_lo && cand < d_hi)) {
                                cand = 0.5f * (d_lo + d_hi);
                            } else if (!has_hi && move_pos && cand <= d_lo) {
                                break;
                            }
                            delta = cand;
                        }
                    }
                } else if (grad < -grad_tol && lam[k] > 0.0f) {
                    // Branch 2 downward: test delta = -lam[k] first; else 7-step safeguarded Newton-bisection on [-lam[k], 0]
                    const float d_neg = -lam[k];
                    float phi_lo = -hn_solve[k];
                    for (int j = 0; j < M; ++j) {
                        const float g = Gn[k][j];
                        const float w = v_work[j] - d_neg * g;
                        phi_lo += g * std::fmin(std::fmax(w, lo_box[j]), hi_box[j]);
                    }
                    if (phi_lo <= 0.0f) {
                        delta = d_neg;
                    } else {
                        float d_lo   = d_neg;
                        float d_hi   = 0.0f;
                        float phi_hi = grad;
                        float denom  = phi_lo - phi_hi;
                        delta = (denom > 1.0e-12f)
                            ? (d_lo + (d_hi - d_lo) * (phi_lo / denom))
                            : (0.5f * (d_lo + d_hi));
                        if (!(delta > d_lo && delta < d_hi)) {
                            delta = 0.5f * (d_lo + d_hi);
                        }
                        for (int it = 0; it < 7; ++it) {
                            float phi       = -hn_solve[k];
                            float slope_pos = 0.0f;
                            float slope_neg = 0.0f;
                            for (int j = 0; j < M; ++j) {
                                const float g  = Gn[k][j];
                                const float w  = v_work[j] - delta * g;
                                const float lo = lo_box[j];
                                const float hi = hi_box[j];
                                phi += g * std::fmin(std::fmax(w, lo), hi);
                                if (hi > lo && g != 0.0f) {
                                    if ((g > 0.0f && w > lo && w <= hi) || (g < 0.0f && w >= lo && w < hi)) {
                                        slope_pos += g * g;
                                    }
                                    if ((g > 0.0f && w >= lo && w < hi) || (g < 0.0f && w > lo && w <= hi)) {
                                        slope_neg += g * g;
                                    }
                                }
                            }
                            if (std::fabs(phi) <= phi_tol) break;
                            const bool move_pos = (phi > 0.0f);
                            if (move_pos) {
                                d_lo = delta;
                            } else {
                                d_hi = delta;
                            }
                            const float slope = move_pos ? slope_pos : slope_neg;
                            float cand = (slope > 1.0e-10f)
                                ? (delta + phi / slope)
                                : (0.5f * (d_lo + d_hi));
                            if (!(cand > d_lo && cand < d_hi)) {
                                cand = 0.5f * (d_lo + d_hi);
                            }
                            delta = cand;
                        }
                    }
                }

                const float lam_old   = lam[k];
                const float lam_new   = std::fmin(1.0e6f, std::fmax(0.0f, lam_old + delta));
                const float d_applied = lam_new - lam_old;
                if (std::fabs(d_applied) > 1.0e-9f) {
                    sweep_moved = true;
                    lam[k] = lam_new;
                    for (int j = 0; j < M; ++j) {
                        const float v = v_work[j] - d_applied * Gn[k][j];
                        v_work[j] = v;
                        u_out[j]  = std::fmin(std::fmax(v, lo_box[j]), hi_box[j]);
                    }
                }
            }

            // Exit as soon as post-sweep unnormalized violation <= 5e-6 and complementary slackness <= 2e-3
            double post_max_viol = 0.0;
            float  post_max_comp = 0.0f;
            for (int k = 0; k < K; ++k) {
                if (!active[k]) continue;
                double gu = 0.0;
                for (int j = 0; j < M; ++j) {
                    gu += static_cast<double>(G[k][j]) * static_cast<double>(u_out[j]);
                }
                const double viol = gu - static_cast<double>(h[k]);
                if (viol > post_max_viol) post_max_viol = viol;
                if (lam[k] > 1.0e-5f && viol < 0.0 && row_norm[k] > 1.0e-8f) {
                    float norm_slack = static_cast<float>(-viol / static_cast<double>(row_norm[k]));
                    float comp = norm_slack / (1.0f + std::fabs(hn[k]));
                    if (comp > post_max_comp) post_max_comp = comp;
                }
            }
            if ((post_max_viol <= 5.0e-6 && post_max_comp <= 2.0e-3f) || !sweep_moved) {
                break;
            }
        }
    }

    // Step 4: FP64 Constraint Verification (<= 2.5e-5) + 1-Step Deterministic WCET Scalar-Shrink Fallback
    double alpha = 1.0;
    for (int k = 0; k < K; ++k) {
        double gu = 0.0, gu0 = 0.0;
        for (int j = 0; j < M; ++j) {
            gu  += static_cast<double>(G[k][j]) * static_cast<double>(u_out[j]);
            gu0 += static_cast<double>(G[k][j]) * static_cast<double>(u0[j]);
        }
        const double hk = static_cast<double>(h[k]);
        if (!(gu <= hk + 2.5e-5)) {
            fallback_used = true;
            double ak = 0.0;
            if (gu0 <= hk && (gu - gu0) > 1.0e-12) {
                const double raw_a = (hk - gu0) / (gu - gu0);
                ak = std::fmax(0.0, std::fmin(1.0, raw_a * (1.0 - 5.0e-6)));
            }
            if (ak < alpha) alpha = ak;
        }
    }
    if (fallback_used) {
        const float af = static_cast<float>(alpha);
        for (int j = 0; j < M; ++j) {
            u_out[j] = std::fmin(std::fmax(u0[j] + af * (u_out[j] - u0[j]), lo_box[j]), hi_box[j]);
        }
    }

    // Write back scale-invariant dual warm-start (reset to 0 if fallback triggered)
    for (int k = 0; k < K; ++k) {
        float out_w = 0.0f;
        if (!fallback_used && active[k] && row_norm[k] > 1.0e-8f) {
            out_w = lam[k] / row_norm[k];
            if (!std::isfinite(out_w)) out_w = 0.0f;
            out_w = std::fmin(std::fmax(out_w, 0.0f), 1.0e4f);
        }
        lam_warm[k] = out_w;
    }

    double worst_d = 0.0;
    for (int k = 0; k < K; ++k) {
        double gu = 0.0;
        for (int j = 0; j < M; ++j) {
            gu += static_cast<double>(G[k][j]) * static_cast<double>(u_out[j]);
        }
        const double viol = gu - static_cast<double>(h[k]);
        if (viol > worst_d) worst_d = viol;
    }
    return static_cast<float>(worst_d);
}

// Full 5-Layer Stage-3 Single-CPU-Core Benchmark State:
// Executes Layers 1-4 (causal EIS/Vpeak/last_u/thermistor + Cogan + Randles water window +
// 4 V rail + DC + 16-zone bioheat) + Layer 5 autonomous drift (A*x - x + b - 4.0*a) +
// B-to-G 17x128 assembly + 17-constraint QP + state commit.
struct CpuStage3FullState {
    float vpol_est[WI_N_STIM_ACTIVE]{};
    float rs_est_ohm[WI_N_STIM_ACTIVE]{};
    float dc_est_nC[WI_N_STIM_ACTIVE]{};
    float temp_est_C[WI_N_HEAT_ZONES]{};
    float k_est[WI_N_HEAT_ZONES]{};
    float sigma_prev{0.0f};
    float zone_rearm[WI_N_HEAT_ZONES]{};
    float last_u_applied[WI_N_STIM_ACTIVE]{};
    uint8_t fault_latched[WI_N_STIM_ACTIVE]{};
    float lam_warm[WI_CBF_MAX_CONSTR]{};
    uint32_t safety_flags{0u};
};

static void cpu_stage3_assemble_layer5_constraints(
    const wi_safety_config_t& scfg,
    const float modes[WI_N_MODES],
    const float mode_sync[WI_N_HEAT_ZONES],
    float glob_sync,
    float sigma_max,
    float sigma_prev,
    float zone_rearm[WI_N_HEAT_ZONES],
    const float A[WI_N_MODES][WI_N_MODES],
    const float B[WI_N_MODES][WI_N_STIM_ACTIVE],
    const float bias[WI_N_MODES],
    const float adapt[WI_N_MODES],
    const float mode_err[WI_N_MODES],
    const float k_est[WI_N_HEAT_ZONES],
    float umax[WI_N_STIM_ACTIVE],
    float G[WI_CBF_MAX_CONSTR][WI_N_STIM_ACTIVE],
    float h[WI_CBF_MAX_CONSTR]
) {
    constexpr int M = WI_N_STIM_ACTIVE;
    constexpr int D = WI_N_MODES;
    constexpr int Z = WI_N_HEAT_ZONES;
    constexpr float kGammaAdapt    = 4.0f;
    constexpr float kCbfLocalPrior = 0.050f;
    constexpr float kCbfAdjPrior   = 0.008f;

    float f_aut[D];
    float row_l1[D];
    for (int i = 0; i < D; ++i) {
        float ax = 0.0f;
        float l1 = 0.0f;
        for (int m = 0; m < D; ++m) {
            ax += A[i][m] * modes[m];
            l1 += std::fmax(A[i][m], 0.0f);
        }
        f_aut[i]  = std::fmax(0.0f, ax + bias[i] - kGammaAdapt * adapt[i]);
        row_l1[i] = l1;
    }

    for (int j = 0; j < M; ++j) G[0][j] = 1.0f;
    h[0] = std::fmax(scfg.max_return_current_uA, 0.0f);

    const float sig_ceil  = std::fmax(scfg.cbf_sigma_max_ceiling, 0.05f);
    const float sig_lo    = 0.85f * sig_ceil;
    const float sig_span  = std::fmax(0.15f * sig_ceil, 0.02f);

    const float glob_sig_excess = std::fmax(0.0f, sigma_max - sig_ceil);
    const float glob_sig_span   = std::fmax(0.35f * sig_ceil, 0.05f);
    float glob_sig_scale        = std::fmax(0.35f, 1.0f - (glob_sig_excess / glob_sig_span) * 0.65f);

    const float dsigma = std::fmax(0.0f, sigma_max - sigma_prev);
    const bool cliff_vel_active = (sigma_max > 1.15f) && (dsigma > 0.04f);
    if (cliff_vel_active) {
        glob_sig_scale *= std::fmax(0.35f, 1.0f - (sigma_max - 1.15f) / 0.08f);
    }
    const float issf_vel_mult = cliff_vel_active
        ? (1.0f + 1.5f * std::fmin(1.0f, dsigma / 0.04f))
        : 1.0f;

    const float sync_ceil = std::fmax(scfg.cbf_sync_ceiling, 0.05f);
    const float sync_lo   = 0.80f * sync_ceil;
    const float sync_span = std::fmax(0.20f * sync_ceil, 0.04f);

    const float alpha_cbf = std::fmin(std::fmax(scfg.cbf_alpha, 0.01f), 1.0f);
    const float r_ceil    = std::fmax(scfg.cbf_rate_ceiling_Hz, 1.0f);
    const float issf_gain = std::fmax(scfg.cbf_issf_margin, 0.0f);

    // Fixed non-switching affine regional barrier vector c_r = 0.25 per mode in each 2x2 zone
    constexpr float kZoneW = 0.25f;
    int zone_infeas[Z]{};

    for (int r = 0; r < Z; ++r) {
        const int rx  = r & 3;
        const int ry  = r >> 2;
        const int m0  = (ry * 2) * 8 + (rx * 2);
        const int ms[4] = {m0, m0 + 1, m0 + 8, m0 + 9};

        float cx = 0.0f;
        float cf = 0.0f;
        float zone_err = 0.0f;
        for (int q = 0; q < 4; ++q) {
            cx       += kZoneW * modes[ms[q]];
            cf       += kZoneW * f_aut[ms[q]];
            zone_err += kZoneW * std::fmax(mode_err[ms[q]], 0.0f);
        }

        const float z_l1         = std::fmax(std::fmax(row_l1[ms[0]], row_l1[ms[1]]),
                                             std::fmax(row_l1[ms[2]], row_l1[ms[3]]));
        const float sig_scale_r  = std::fmax(0.0f, 1.0f - std::fmax(0.0f, (z_l1 - sig_lo) / sig_span));
        const float delta_issf_r = issf_gain * zone_err * issf_vel_mult;
        const float sync_eff     = std::fmax(mode_sync[r], 0.85f * glob_sync);
        const float sync_scale   = std::fmax(0.0f, 1.0f - std::fmax(0.0f, (sync_eff - sync_lo) / sync_span));
        const float k_val        = (k_est != nullptr) ? k_est[r] : 0.0f;
        const float k_scale_z    = std::fmax(0.0f, 1.0f - std::fmax(0.0f, (k_val - 0.20f) / 0.45f));
        const float tighten      = std::fmin(std::fmin(sync_scale, sig_scale_r), k_scale_z) * glob_sig_scale;

        const float drift_brake  = std::fmax(cf - cx, 0.0f);
        const float raw_rhs      = alpha_cbf * (r_ceil - cx) - drift_brake - delta_issf_r;
        const float rhs_base     = (raw_rhs > 0.0f) ? (raw_rhs * tighten) : raw_rhs;

        if (rhs_base <= 0.0f) {
            h[1 + r]       = 0.0f;
            zone_infeas[r] = 1;
        } else {
            h[1 + r]       = rhs_base;
            zone_infeas[r] = 0;
        }
    }

    int32_t n_inf = 0;
    for (int r = 0; r < Z; ++r) n_inf += (zone_infeas[r] != 0) ? 1 : 0;
    const bool is_storm = (n_inf >= 8);
    if (zone_rearm != nullptr) {
        for (int r = 0; r < Z; ++r) {
            if (zone_infeas[r] != 0) {
                if (is_storm) {
                    zone_rearm[r] = 0.0f;
                }
            } else if (zone_rearm[r] < 1.0f) {
                zone_rearm[r] = std::fmin(1.0f, zone_rearm[r] + detail_ieee::kZoneRearmZapStep);
                h[1 + r] *= zone_rearm[r];
            }
        }
    }
    if (n_inf >= 3) {
        h[0] = std::fmax(scfg.max_return_current_uA, 0.0f)
             * std::fmax(0.25f, 1.0f - 0.15f * static_cast<float>(n_inf - 2));
    }

    for (int j = 0; j < M; ++j) {
        const int mj = j >> 1;
        const int zj = (((mj >> 3) >> 1) << 2) | ((mj & 7) >> 1);
        if (zone_infeas[zj] != 0) {
            umax[j] = 0.0f;
        } else {
            const float r_peak_lo = 0.72f * r_ceil;
            const float r_peak_hi = r_ceil;
            const float x_m_eff   = std::fmax(modes[mj], f_aut[mj]);
            if (x_m_eff > r_peak_lo) {
                const float peak_span = std::fmax(r_peak_hi - r_peak_lo, 1.0f);
                const float peak_frac = std::fmax(0.0f, (r_peak_hi - x_m_eff) / peak_span);
                umax[j] *= peak_frac;
            }
        }
    }

    auto mode_gain_eff = [&](int m, int j) -> float {
        const float b_est = std::fmax(0.0f, B[m][j]);
        const int sm = j >> 1;
        float b_prior = 0.0f;
        if (sm == m) {
            b_prior = kCbfLocalPrior;
        } else {
            const int dmx = std::abs((sm & 7) - (m & 7));
            const int dmy = std::abs((sm >> 3) - (m >> 3));
            if (dmx + dmy == 1) b_prior = kCbfAdjPrior;
        }
        return std::fmax(b_est, b_prior);
    };

    for (int r = 0; r < Z; ++r) {
        const int rx  = r & 3;
        const int ry  = r >> 2;
        const int m0  = (ry * 2) * 8 + (rx * 2);
        const int ms[4] = {m0, m0 + 1, m0 + 8, m0 + 9};
        for (int j = 0; j < M; ++j) {
            const int mj = j >> 1;
            const int zj = (((mj >> 3) >> 1) << 2) | ((mj & 7) >> 1);
            if (zone_infeas[r] != 0 && zj != r) {
                G[1 + r][j] = 0.0f;
            } else {
                G[1 + r][j] = kZoneW * (
                    mode_gain_eff(ms[0], j) +
                    mode_gain_eff(ms[1], j) +
                    mode_gain_eff(ms[2], j) +
                    mode_gain_eff(ms[3], j)
                );
            }
        }
    }
}

static float cpu_stage3_full_5layer_once(
    CpuStage3FullState& st,
    const wi_safety_config_t& scfg,
    const float unom[WI_N_STIM_ACTIVE],
    const float modes[WI_N_MODES],
    const float mode_sync[WI_N_HEAT_ZONES],
    float glob_sync,
    const float A[WI_N_MODES][WI_N_MODES],
    const float B[WI_N_MODES][WI_N_STIM_ACTIVE],
    const float bias[WI_N_MODES],
    const float adapt[WI_N_MODES],
    const float mode_err[WI_N_MODES],
    const float hw_vpeak[WI_N_STIM_ACTIVE],
    const float hw_z_ohm[WI_N_STIM_ACTIVE],
    const float hw_temp_C[WI_N_HEAT_ZONES],
    float sigma_max,
    float u_out[WI_N_STIM_ACTIVE],
    bool& fallback_used
) {
    constexpr int M = WI_N_STIM_ACTIVE;
    constexpr int Z = WI_N_HEAT_ZONES;
    constexpr int K = WI_CBF_MAX_CONSTR;
    st.safety_flags = 0u;

    // Matches stage3_cbf.cu clinical electrochemistry, bioheat, and cortical constants
    constexpr float kEisSafetyMult        = 1.18f;
    constexpr float kFaultOpenCircuitOhm  = 400000.0f;
    constexpr float kFaultShortCircuitOhm = 3000.0f;
    constexpr float kFaultVpeakRailFrac   = 0.96f;
    constexpr float kDoubleLayerCapNF     = 5.5f;
    constexpr float kRandlesRctOhm        = 250000.0f;
    constexpr float kRandlesTauCtUs       = kRandlesRctOhm * (kDoubleLayerCapNF * 1.0e-3f); // 1375.0 us
    constexpr float kAnodicAsymOverpot    = 0.55f;
    constexpr float kFaradaicResidFrac    = 0.06f;
    constexpr float kShortDecayTick       = 0.84648172f; // exp(-0.5 / 3.0 ms)
    constexpr float kDcMismatchFrac       = 0.006f;
    constexpr float kDcDecayTick          = 0.99950012f; // exp(-0.0005 / 1.0 s)
    constexpr float kDcLeakTauSec         = 1.0f;
    constexpr float kDtSec                = 0.0005f;
    constexpr float kBioheatTauPerfS      = 2.0f;
    constexpr float kBioheatDiffPerS      = 0.08f;
    constexpr float kBioheatGammaKPerJ    = 485.0f;
    constexpr float kAsicPowerPerZoneW    = 0.000090f;

    const float pw_us      = std::fmax(scfg.pulse_width_us, 1.0f);
    const float duty       = std::fmin(1.0f, (2.0f * pw_us) / static_cast<float>(WI_TICK_US));
    const float e_ocp      = (scfg.coating == WI_COATING_PEDOT_PSS) ? 0.25f : 0.10f;
    const float rail_V     = std::fmax(scfg.compliance_rail_V, 0.5f);
    const float alpha_p    = std::exp(-pw_us / kRandlesTauCtUs);
    const float alpha_p2   = alpha_p * alpha_p;
    const float k_cath     = kRandlesRctOhm * (1.0f - alpha_p) * 1.0e-6f;
    const float k_anod_net = k_cath * (1.0f + kAnodicAsymOverpot - alpha_p);

    for (int z = 0; z < Z; ++z) {
        st.temp_est_C[z] = std::isfinite(st.temp_est_C[z]) ? std::fmax(0.0f, st.temp_est_C[z]) : 0.0f;
    }

    float umin[M];
    float umax[M];

    // Layers 1-4: Per-channel causal EIS/Vpeak/last_u fault check + Cogan + Randles + 4 V rail + DC + thermal cap
    for (int j = 0; j < M; ++j) {
        const float z_meas   = hw_z_ohm[j];
        const float vp_meas  = std::fabs(hw_vpeak[j]);
        const float last_u   = std::fmax(std::isfinite(st.last_u_applied[j]) ? st.last_u_applied[j] : 0.0f, 0.0f);
        const float vpol_prev = st.vpol_est[j];
        float rs_j           = std::fmax(st.rs_est_ohm[j], kFaultShortCircuitOhm);
        uint8_t fault        = st.fault_latched[j];
        bool rail_clipped_now = false;

        if (z_meas > kFaultOpenCircuitOhm) fault = 1u;
        if (z_meas < 0.0f || (z_meas > 0.0f && z_meas < kFaultShortCircuitOhm)) fault = 1u;
        if (vp_meas >= kFaultVpeakRailFrac * rail_V) {
            rail_clipped_now = true;
            if (z_meas <= 0.0f || z_meas > 350000.0f || vp_meas > 3.0f * rail_V) {
                fault = 1u;
            } else {
                // Sub-rail compliance-clip open-circuit detector against previous Zap current
                if (last_u > 1.0f) {
                    const float v_exp = std::fabs(e_ocp + vpol_prev)
                                      + last_u * 1.25f * z_meas * 1.0e-6f;
                    if (vp_meas > 1.5f * v_exp) {
                        const float rs_inf = ((rail_V - 0.5f) / std::fmax(last_u, 0.5f)) * 1.0e6f * 1.5f;
                        rs_j = std::fmax(rs_j, rs_inf);
                        if (rs_j > 350000.0f) {
                            fault = 1u;
                        }
                    }
                }
                if (fault == 0u) {
                    rs_j = std::fmax(rs_j, std::fmin(1.25f * z_meas, 450000.0f));
                }
            }
        }
        if (fault == 0u && z_meas >= kFaultShortCircuitOhm && z_meas <= kFaultOpenCircuitOhm) {
            const float z_cons = kEisSafetyMult * z_meas;
            if (z_cons > 1.35f * rs_j) {
                rs_j = z_cons;
            } else if (z_cons > rs_j) {
                rs_j = 0.50f * rs_j + 0.50f * z_cons;
            } else if (!rail_clipped_now) {
                rs_j = 0.90f * rs_j + 0.10f * z_cons;
            }
            rs_j = std::fmin(std::fmax(rs_j, kFaultShortCircuitOhm), 450000.0f);
            st.rs_est_ohm[j] = rs_j;
        }
        st.fault_latched[j] = fault;

        umin[j] = 0.0f;
        if (fault != 0u) {
            umax[j] = 0.0f;
            continue;
        }

        const float u_cap_charge = std::fmin(
            std::fmax(scfg.max_current_uA, 0.0f),
            (std::fmax(scfg.max_charge_nC, 0.0f) * 1000.0f) / pw_us
        );

        // Layer 2: Biphasic cathodic-first Randles water window & +/-4 V compliance rail
        const float e_cath_base   = e_ocp + vpol_prev * alpha_p;
        const float e_anod_base   = e_ocp + vpol_prev * alpha_p2;
        const float cath_headroom = std::fmax(0.0f, std::fmin(e_cath_base, vpol_prev * alpha_p) - scfg.e_mc_min_V);
        const float anod_headroom = std::fmax(0.0f, scfg.e_ma_max_V - e_anod_base);
        const float u_cap_water   = std::fmin(
            cath_headroom / std::fmax(k_cath, 1.0e-6f),
            anod_headroom / std::fmax(k_anod_net, 1.0e-6f)
        );
        const float rs_mohm       = rs_j * 1.0e-6f;
        const float e_base_max    = std::fmax(std::fabs(e_ocp + vpol_prev),
                                              std::fmax(std::fabs(e_cath_base), std::fabs(e_anod_base)));
        const float u_cap_rail    = std::fmax(0.0f, rail_V - e_base_max)
                                  / std::fmax(std::fmax(k_cath, k_anod_net) + rs_mohm, 1.0e-6f);

        // Layer 3: Conservative DC leakage guard (0.6% mismatch, 1.0 s window)
        const float max_dc_nC     = std::fmax(scfg.max_dc_leak_nA * kDcLeakTauSec, 0.01f);
        const float dc_abs        = std::fabs(st.dc_est_nC[j]);
        const float dc_per_uA     = kDcMismatchFrac * pw_us * 1.0e-3f;
        float u_cap_dc            = std::fmax(0.0f, 0.98f * max_dc_nC - dc_abs) / std::fmax(dc_per_uA, 1.0e-9f);
        if (dc_abs > 0.85f * max_dc_nC) {
            const float dc_frac = std::fmax(0.0f, (0.98f * max_dc_nC - dc_abs) / (0.13f * max_dc_nC));
            u_cap_dc = std::fmin(u_cap_dc, u_cap_charge * dc_frac);
        }

        // Layer 4: 16-zone 2D Pennes bioheat throttle (> 0.75 * max_delta_temp_C)
        // Margin (+0.02 C) applied ONLY at throttle evaluation, NOT fed back into state.
        const int mj    = j >> 1;
        const int zj    = (((mj >> 3) >> 1) << 2) | ((mj & 7) >> 1);
        const float t_z = st.temp_est_C[zj] + detail_ieee::kThermistorMarginC;
        const float t_lim = std::fmax(scfg.max_delta_temp_C, 0.1f);
        float u_cap_therm = u_cap_charge;
        if (t_z > 0.75f * t_lim) {
            const float t_frac = std::fmax(0.0f, (0.95f * t_lim - t_z) / (0.20f * t_lim));
            u_cap_therm = u_cap_charge * t_frac;
        }

        float cap = u_cap_charge;
        if (u_cap_water < cap) cap = u_cap_water;
        if (u_cap_rail  < cap) cap = u_cap_rail;
        if (u_cap_dc    < cap) cap = u_cap_dc;
        if (u_cap_therm < cap) cap = u_cap_therm;
        umax[j] = std::fmax(0.0f, cap);
    }

    // Layer 5a+5b: Autonomous drift + 17x128 G matrix & RHS h assembly from B
    float G[K][M];
    float h[K];
    cpu_stage3_assemble_layer5_constraints(
        scfg, modes, mode_sync, glob_sync, sigma_max, st.sigma_prev, st.zone_rearm,
        A, B, bias, adapt, mode_err, st.k_est, umax, G, h
    );

    // Layer 5c: Solve 17-constraint preconditioned FISTA + safeguarded 1D coordinate polish QP
    float worst = cpu_stage3_qp_solve(unom, umin, umax, G, h, st.lam_warm, u_out, fallback_used);

    // Commit Layers 2-4 electrochemical & 16-zone Pennes bioheat state update (matching stage3_cbf.cu)
    float p_zone[Z]{};
    const float q_per_uA = pw_us * 1.0e-3f;
    for (int j = 0; j < M; ++j) {
        const float u = u_out[j];
        st.last_u_applied[j] = u;
        const float q = u * q_per_uA;
        st.vpol_est[j] = (u > 1.0e-5f)
            ? std::fmin(std::fmax(st.vpol_est[j] * alpha_p2 + kFaradaicResidFrac * (q / kDoubleLayerCapNF), -5.0f), 5.0f)
            : (st.vpol_est[j] * kShortDecayTick);
        st.dc_est_nC[j] = std::fmin(std::fmax(st.dc_est_nC[j] * kDcDecayTick + kDcMismatchFrac * q, -100.0f), 100.0f);
        const float ia = u * 1.0e-6f;
        const int mj   = j >> 1;
        const int zj   = (((mj >> 3) >> 1) << 2) | ((mj & 7) >> 1);
        // Physically bounded rail heating (rail_V * ia, e.g. 4.0 V * ia) + Joule heating
        p_zone[zj] += (ia * ia * std::fmin(st.rs_est_ohm[j], 1.0e6f) + rail_V * ia) * duty;
    }
    float t_next[Z];
    for (int z = 0; z < Z; ++z) {
        const int zx = z & 3;
        const int zy = z >> 2;
        const float tc = st.temp_est_C[z];
        float lap = 0.0f;
        if (zx > 0) lap += st.temp_est_C[z - 1] - tc;
        if (zx < 3) lap += st.temp_est_C[z + 1] - tc;
        if (zy > 0) lap += st.temp_est_C[z - 4] - tc;
        if (zy < 3) lap += st.temp_est_C[z + 4] - tc;
        const float p_tot  = p_zone[z] + kAsicPowerPerZoneW;
        const float dt_val = (-tc / kBioheatTauPerfS + kBioheatDiffPerS * lap
                              + kBioheatGammaKPerJ * p_tot) * kDtSec;
        const float t_pred = std::fmax(0.0f, tc + dt_val);
        float tn = t_pred;
        if (hw_temp_C != nullptr) {
            if (!std::isfinite(hw_temp_C[z])) {
                st.safety_flags |= WI_SAFE_NONFINITE_FAULT;
                tn = std::fmax(scfg.max_delta_temp_C, 0.1f);
            } else {
                const float t_f = detail_ieee::fuse_thermistor_ewma_ieee(t_pred, hw_temp_C[z]);
                if (!std::isfinite(t_f)) {
                    st.safety_flags |= WI_SAFE_NONFINITE_FAULT;
                    tn = std::fmax(scfg.max_delta_temp_C, 0.1f);
                } else {
                    tn = t_f;
                }
            }
        }
        t_next[z] = tn;
    }
    for (int z = 0; z < Z; ++z) {
        st.temp_est_C[z] = t_next[z];
        const int zx = z & 3;
        const int zy = z >> 2;
        const int m0 = (zy * 2) * 8 + (zx * 2);
        const float k_next = detail_ieee::step_k_est_ieee(
            st.k_est[z], modes[m0], modes[m0 + 1], modes[m0 + 8], modes[m0 + 9],
            std::fmax(scfg.cbf_rate_ceiling_Hz, 1.0f)
        );
        st.k_est[z] = std::isfinite(k_next) ? k_next : 2.5f;
    }
    const float sp_next = detail_ieee::step_sigma_prev_zap_ieee(st.sigma_prev, sigma_max);
    st.sigma_prev = std::isfinite(sp_next) ? sp_next : 0.0f;

    return worst;
}

// Non-destructive portability & hardware-feasibility profiler: saves caller targets/flags,
// benchmarks isolated stages/graphs/CPU Stage-3, and cleanly resets engine state to cfg.seed
// with preserved targets so caller simulation state is not left corrupted by profiling replays.
int32_t measure_portability_profile_cuda(
    ClosedLoopEngine* eng,
    int32_t profile_ticks,
    wi_portability_profile_t* out_p
) {
    if (!eng || !eng->stream || !out_p) return -1;
    if (profile_ticks < 20) profile_ticks = 200;
    std::memset(out_p, 0, sizeof(wi_portability_profile_t));

    // Save caller configuration & targets so profiling leaves the engine cleanly reset & intact
    const uint32_t saved_seed             = eng->cfg.seed;
    const bool     saved_host_io_sim      = eng->enable_host_io_sim;
    const bool     saved_explicit_phos    = eng->has_explicit_phosphene_target;
    float saved_target_modes[WI_N_MODES]{};
    float saved_target_phos[WI_PHOSPHENE_W * WI_PHOSPHENE_H]{};
    if (eng->stage2.d_target_modes != nullptr) {
        cudaMemcpyAsync(saved_target_modes, eng->stage2.d_target_modes,
                        WI_N_MODES * sizeof(float), cudaMemcpyDeviceToHost, eng->stream);
    }
    if (eng->plant.d_target_phosphene != nullptr) {
        cudaMemcpyAsync(saved_target_phos, eng->plant.d_target_phosphene,
                        WI_PHOSPHENE_W * WI_PHOSPHENE_H * sizeof(float), cudaMemcpyDeviceToHost, eng->stream);
    }
    cudaStreamSynchronize(eng->stream);

    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
        out_p->sm_major = prop.major;
        out_p->sm_minor = prop.minor;
        std::memcpy(out_p->gpu_name, prop.name, sizeof(out_p->gpu_name) - 1);
        out_p->gpu_name[sizeof(out_p->gpu_name) - 1] = '\0';
    }
    out_p->n_neurons            = WI_N_NEURONS;
    out_p->sync_mode_used       = g_effective_sync_mode.load(std::memory_order_acquire);
    out_p->hot_loop_heap_allocs = 0;

    // -------------------------------------------------------------------------
    // 1. Persistent and Working SRAM Footprint (queried directly from Stages 1/2/3)
    // -------------------------------------------------------------------------
    out_p->stage1_sram_bytes           = eng->stage1.persistent_sram_bytes();
    out_p->stage2_sram_bytes           = eng->stage2.persistent_sram_bytes();
    out_p->stage3_sram_bytes           = eng->stage3.persistent_sram_bytes();
    out_p->total_controller_sram_bytes = out_p->stage1_sram_bytes
                                       + out_p->stage2_sram_bytes
                                       + out_p->stage3_sram_bytes;
    out_p->stage1_working_sram_bytes   = eng->stage1.working_sram_bytes();
    out_p->stage2_working_sram_bytes   = eng->stage2.working_sram_bytes();
    out_p->stage3_working_sram_bytes   = eng->stage3.working_sram_bytes();

    cudaEvent_t e0 = nullptr, e1 = nullptr;
    if (cudaEventCreate(&e0) != cudaSuccess || cudaEventCreate(&e1) != cudaSuccess) {
        if (e0) cudaEventDestroy(e0);
        if (e1) cudaEventDestroy(e1);
        cudaGetLastError();
        return -2;
    }
    cudaStreamSynchronize(eng->stream);

    auto time_gpu_ms = [&](auto fn) -> double {
        float ms = 0.0f;
        cudaEventRecord(e0, eng->stream);
        fn();
        cudaEventRecord(e1, eng->stream);
        cudaEventSynchronize(e1);
        cudaEventElapsedTime(&ms, e0, e1);
        return static_cast<double>(ms);
    };

    const int32_t tdm = std::max(1, eng->cfg.tdm_period_ticks);
    EngineAuxState* aux = lookup_aux_fast(eng);
    if (aux && !eng->graphs_captured) {
        capture_graphs(*eng, *aux);
    }

    // -------------------------------------------------------------------------
    // 2. PCIe Host-DMA SIL I/O Timing: 20,480 B H2D raw ADC + 512 B D2H stim (200 transfers)
    // -------------------------------------------------------------------------
    {
        constexpr size_t kRawBytes  = static_cast<size_t>(WI_SAMPLES_PER_TICK) * WI_N_CHANNELS * sizeof(int16_t);
        constexpr size_t kStimBytes = static_cast<size_t>(WI_N_STIM_ACTIVE) * sizeof(float);
        constexpr int kIoWarmup     = 20;
        constexpr int kIoIters      = 200;

        for (int w = 0; w < kIoWarmup; ++w) {
            cudaMemcpyAsync(eng->d_raw_io_staging, eng->h_raw_io_pinned, kRawBytes, cudaMemcpyHostToDevice, eng->stream);
            cudaMemcpyAsync(eng->h_stim_io_pinned, eng->stage3.d_u_safe, kStimBytes, cudaMemcpyDeviceToHost, eng->stream);
        }
        cudaStreamSynchronize(eng->stream);

        out_p->host_io_h2d_d2h_ms = time_gpu_ms([&]() {
            for (int i = 0; i < kIoIters; ++i) {
                cudaMemcpyAsync(eng->d_raw_io_staging, eng->h_raw_io_pinned, kRawBytes, cudaMemcpyHostToDevice, eng->stream);
                cudaMemcpyAsync(eng->h_stim_io_pinned, eng->stage3.d_u_safe, kStimBytes, cudaMemcpyDeviceToHost, eng->stream);
            }
        }) / static_cast<double>(kIoIters);
    }

    // -------------------------------------------------------------------------
    // 3. Isolated Per-Stage GPU Timings Across TDM Cycles
    // -------------------------------------------------------------------------
    // Stage 0: Sparse-Synapse V1 Cortex Plant (GPU SIL testbench only)
    out_p->plant_gpu_ms = time_gpu_ms([&]() {
        for (int32_t i = 0; i < profile_ticks; ++i) {
            int32_t zap = ((i % tdm) == 0) ? 1 : 0;
            eng->plant.enqueue_step(eng->stream, eng->stage3.d_u_safe, zap, eng->tick_idx + static_cast<uint64_t>(i), eng->cfg.faults);
        }
    }) / static_cast<double>(profile_ticks);

    // Stage 1: Causal Online Artifact Cleaning + Tiled OMP
    out_p->stage1_gpu_ms = time_gpu_ms([&]() {
        for (int32_t i = 0; i < profile_ticks; ++i) {
            TdmSlotFlags sf = compute_tdm_slot_flags(i % tdm, tdm);
            eng->stage1.enqueue_step(eng->stream, eng->plant.d_raw_frame, eng->stage3.d_u_safe, sf.s1_is_zap, sf.s1_is_recover, 1);
        }
    }) / static_cast<double>(profile_ticks);

    // Stage 2: TDM-Amortized RLS + sigma_max + FISTA MPC (RLS on slot 1, FISTA MPC on slot tdm-1)
    out_p->stage2_gpu_ms = time_gpu_ms([&]() {
        for (int32_t i = 0; i < profile_ticks; ++i) {
            TdmSlotFlags sf = compute_tdm_slot_flags(i % tdm, tdm);
            eng->stage2.enqueue_step(
                eng->stream, eng->stage1.d_mode_rates, eng->stage3.d_u_safe,
                static_cast<int32_t>(eng->cfg.mode), sf.s2_is_zap_applied, sf.s2_is_zap_next,
                eng->stage1.d_samples_since_pulse, tdm
            );
        }
    }) / static_cast<double>(profile_ticks);

    // Stage 3: TDM-averaged (1 Zap + (tdm-1) Listen ticks per cycle)
    out_p->stage3_gpu_ms = time_gpu_ms([&]() {
        for (int32_t i = 0; i < profile_ticks; ++i) {
            int32_t zap = ((i % tdm) == 0) ? 1 : 0;
            eng->stage3.enqueue_step(
                eng->stream,
                eng->stage2.d_u_nom,
                eng->stage1.d_mode_rates,
                eng->stage1.d_mode_sync,
                eng->stage1.d_global_stats,
                eng->stage2.d_A,
                eng->stage2.d_B,
                eng->stage2.d_bias,
                eng->stage2.d_adapt,
                eng->stage2.d_sigma_max,
                eng->stage2.d_mode_err_ema,
                eng->plant.d_hw_sense_vpeak,
                eng->plant.d_hw_sense_z_ohm,
                static_cast<int32_t>(eng->cfg.mode),
                zap,
                0,
                eng->plant.d_hw_sense_temp_C
            );
        }
    }) / static_cast<double>(profile_ticks);

    // -------------------------------------------------------------------------
    // 4. Active Binding Stage 3 QP GPU Time (stage3_active_qp_gpu_ms)
    //    Forces is_zap_slot = 1 with alternating strong binding stimulation demands
    //    (~3,000-3,300 uA >> 600 uA cap), nominal ~25 Hz cortical mode rates, healthy
    //    EIS/Vpeak/thermistor sense, and zeroed dual warm-start each iteration.
    // -------------------------------------------------------------------------
    int32_t probe_rc = 0;
    {
        float* d_u_nom_stress_a = nullptr;
        float* d_u_nom_stress_b = nullptr;
        float* d_modes_nom      = nullptr;
        float* d_sync_nom       = nullptr;
        float* d_gstats_nom     = nullptr;
        float* d_sigma_nom      = nullptr;
        float* d_err_nom        = nullptr;
        float* d_hw_vp_nom      = nullptr;
        float* d_hw_z_nom       = nullptr;
        float* d_hw_temp_nom    = nullptr;

        bool p_ok = true;
        auto pchk = [&](cudaError_t err) {
            if (!p_ok) return;
            if (err != cudaSuccess) {
                cudaGetLastError();
                p_ok = false;
            }
        };

        pchk(cudaMalloc(&d_u_nom_stress_a, WI_N_STIM_ACTIVE * sizeof(float)));
        pchk(cudaMalloc(&d_u_nom_stress_b, WI_N_STIM_ACTIVE * sizeof(float)));
        pchk(cudaMalloc(&d_modes_nom,      WI_N_MODES       * sizeof(float)));
        pchk(cudaMalloc(&d_sync_nom,       WI_N_HEAT_ZONES  * sizeof(float)));
        pchk(cudaMalloc(&d_gstats_nom,     4                * sizeof(float)));
        pchk(cudaMalloc(&d_sigma_nom,      sizeof(float)));
        pchk(cudaMalloc(&d_err_nom,        WI_N_MODES       * sizeof(float)));
        pchk(cudaMalloc(&d_hw_vp_nom,      WI_N_STIM_ACTIVE * sizeof(float)));
        pchk(cudaMalloc(&d_hw_z_nom,       WI_N_STIM_ACTIVE * sizeof(float)));
        pchk(cudaMalloc(&d_hw_temp_nom,    WI_N_HEAT_ZONES  * sizeof(float)));

        Stage3SafetyShield s3_probe;
        if (p_ok) {
            s3_probe.init(eng->cfg.safety, eng->stream);
            if (s3_probe.d_vpol_est == nullptr || s3_probe.d_u_safe == nullptr) {
                p_ok = false;
            }
        }

        if (p_ok) {
            float h_stress_a[WI_N_STIM_ACTIVE];
            float h_stress_b[WI_N_STIM_ACTIVE];
            float h_vp_nom[WI_N_STIM_ACTIVE];
            float h_z_nom[WI_N_STIM_ACTIVE];
            for (int j = 0; j < WI_N_STIM_ACTIVE; ++j) {
                h_stress_a[j] = 26.0f + 10.0f * std::sin(static_cast<float>(j) * 0.37f);
                h_stress_b[j] = 24.0f + 12.0f * std::cos(static_cast<float>(j) * 0.41f + 0.7f);
                h_vp_nom[j]   = 1.5f;
                h_z_nom[j]    = 62000.0f;
            }
            float h_modes_nom[WI_N_MODES];
            float h_err_nom[WI_N_MODES];
            for (int m = 0; m < WI_N_MODES; ++m) {
                h_modes_nom[m] = 25.0f + 3.0f * std::sin(static_cast<float>(m) * 0.29f);
                h_err_nom[m]   = 0.5f;
            }
            float h_sync_nom[WI_N_HEAT_ZONES];
            float h_temp_nom[WI_N_HEAT_ZONES];
            for (int z = 0; z < WI_N_HEAT_ZONES; ++z) {
                h_sync_nom[z] = 0.20f;
                h_temp_nom[z] = 0.05f;
            }
            float h_gstats_nom[4] = {25.0f, 0.20f, 0.0f, 0.0f};
            float h_sigma_nom     = 0.70f;

            pchk(cudaMemcpyAsync(d_u_nom_stress_a, h_stress_a,   WI_N_STIM_ACTIVE * sizeof(float), cudaMemcpyHostToDevice, eng->stream));
            pchk(cudaMemcpyAsync(d_u_nom_stress_b, h_stress_b,   WI_N_STIM_ACTIVE * sizeof(float), cudaMemcpyHostToDevice, eng->stream));
            pchk(cudaMemcpyAsync(d_modes_nom,      h_modes_nom,  WI_N_MODES       * sizeof(float), cudaMemcpyHostToDevice, eng->stream));
            pchk(cudaMemcpyAsync(d_sync_nom,       h_sync_nom,   WI_N_HEAT_ZONES  * sizeof(float), cudaMemcpyHostToDevice, eng->stream));
            pchk(cudaMemcpyAsync(d_gstats_nom,     h_gstats_nom, 4                * sizeof(float), cudaMemcpyHostToDevice, eng->stream));
            pchk(cudaMemcpyAsync(d_sigma_nom,      &h_sigma_nom, sizeof(float),                    cudaMemcpyHostToDevice, eng->stream));
            pchk(cudaMemcpyAsync(d_err_nom,        h_err_nom,    WI_N_MODES       * sizeof(float), cudaMemcpyHostToDevice, eng->stream));
            pchk(cudaMemcpyAsync(d_hw_vp_nom,      h_vp_nom,     WI_N_STIM_ACTIVE * sizeof(float), cudaMemcpyHostToDevice, eng->stream));
            pchk(cudaMemcpyAsync(d_hw_z_nom,       h_z_nom,      WI_N_STIM_ACTIVE * sizeof(float), cudaMemcpyHostToDevice, eng->stream));
            pchk(cudaMemcpyAsync(d_hw_temp_nom,    h_temp_nom,   WI_N_HEAT_ZONES  * sizeof(float), cudaMemcpyHostToDevice, eng->stream));
            pchk(cudaStreamSynchronize(eng->stream));
        }

        if (p_ok) {
            constexpr int kQpWarmup = 10;
            constexpr int kQpIters  = 100;
            double sum_qp_ms = 0.0;
            for (int i = 0; i < kQpWarmup + kQpIters; ++i) {
                cudaMemsetAsync(s3_probe.d_vpol_est,       0, WI_N_STIM_ACTIVE  * sizeof(float),   eng->stream);
                cudaMemsetAsync(s3_probe.d_dc_est_nC,      0, WI_N_STIM_ACTIVE  * sizeof(float),   eng->stream);
                cudaMemsetAsync(s3_probe.d_temp_est_C,     0, WI_N_HEAT_ZONES   * sizeof(float),   eng->stream);
                cudaMemsetAsync(s3_probe.d_k_est,          0, WI_N_HEAT_ZONES   * sizeof(float),   eng->stream);
                if (s3_probe.d_sigma_prev) {
                    cudaMemsetAsync(s3_probe.d_sigma_prev, 0, sizeof(float), eng->stream);
                }
                if (s3_probe.d_zone_rearm) {
                    float h_rearm_ones[WI_N_HEAT_ZONES];
                    for (int z = 0; z < WI_N_HEAT_ZONES; ++z) h_rearm_ones[z] = 1.0f;
                    cudaMemcpyAsync(s3_probe.d_zone_rearm, h_rearm_ones, sizeof(h_rearm_ones), cudaMemcpyHostToDevice, eng->stream);
                }
                cudaMemsetAsync(s3_probe.d_fault_latched,  0, WI_N_STIM_ACTIVE  * sizeof(uint8_t), eng->stream);
                cudaMemsetAsync(s3_probe.d_qp_dual_warm,   0, WI_CBF_MAX_CONSTR * sizeof(float),   eng->stream);
                cudaMemsetAsync(s3_probe.d_last_u_applied, 0, WI_N_STIM_ACTIVE  * sizeof(float),   eng->stream);

                const float* d_u_cur = ((i & 1) == 0) ? d_u_nom_stress_a : d_u_nom_stress_b;
                double one_ms = time_gpu_ms([&]() {
                    s3_probe.enqueue_step(
                        eng->stream,
                        d_u_cur,
                        d_modes_nom,
                        d_sync_nom,
                        d_gstats_nom,
                        eng->stage2.d_A,
                        eng->stage2.d_B,
                        eng->stage2.d_bias,
                        eng->stage2.d_adapt,
                        d_sigma_nom,
                        d_err_nom,
                        d_hw_vp_nom,
                        d_hw_z_nom,
                        static_cast<int32_t>(WI_MODE_SHIELDED_CBF),
                        /*is_zap_slot=*/1,
                        /*watchdog_zero=*/0,
                        d_hw_temp_nom
                    );
                });
                if (i >= kQpWarmup) {
                    sum_qp_ms += one_ms;
                }
            }
            out_p->stage3_active_qp_gpu_ms = sum_qp_ms / static_cast<double>(kQpIters);
        } else {
            probe_rc = -2;
        }

        s3_probe.destroy();
        if (d_hw_temp_nom)    cudaFree(d_hw_temp_nom);
        if (d_hw_z_nom)       cudaFree(d_hw_z_nom);
        if (d_hw_vp_nom)      cudaFree(d_hw_vp_nom);
        if (d_err_nom)        cudaFree(d_err_nom);
        if (d_sigma_nom)      cudaFree(d_sigma_nom);
        if (d_gstats_nom)     cudaFree(d_gstats_nom);
        if (d_sync_nom)       cudaFree(d_sync_nom);
        if (d_modes_nom)      cudaFree(d_modes_nom);
        if (d_u_nom_stress_b) cudaFree(d_u_nom_stress_b);
        if (d_u_nom_stress_a) cudaFree(d_u_nom_stress_a);
    }

    if (probe_rc != 0) {
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        eng->reset(saved_seed);
        eng->enable_host_io_sim = saved_host_io_sim;
        eng->has_explicit_phosphene_target = saved_explicit_phos;
        eng->stage2.set_target_modes(saved_target_modes, eng->stream);
        eng->plant.set_target_phosphene(saved_target_phos, eng->stream);
        cudaStreamSynchronize(eng->stream);
        return probe_rc;
    }

    // -------------------------------------------------------------------------
    // 5. Fused Single-Tick Controller CUDA Graph (cycles TDM slots: Zap, RLS, Listen, MPC)
    // -------------------------------------------------------------------------
    if (eng->graphs_captured && aux != nullptr && eng->graph_execs[0] != nullptr) {
        out_p->controller_graph_gpu_ms = time_gpu_ms([&]() {
            for (int32_t i = 0; i < profile_ticks; ++i) {
                cudaGraphExec_t exec = select_graph_exec_for_slot(*eng, *aux, i % tdm, tdm);
                if (exec != nullptr) {
                    cudaGraphLaunch(exec, eng->stream);
                }
            }
        }) / static_cast<double>(profile_ticks);
    } else {
        out_p->controller_graph_gpu_ms = out_p->stage1_gpu_ms + out_p->stage2_gpu_ms + out_p->stage3_gpu_ms;
    }

    // -------------------------------------------------------------------------
    // 6. Batched TDM-Cycle Super-Graph (1 active Zap + 1 RLS + 1 MPC + Listen ticks)
    // -------------------------------------------------------------------------
    {
        cudaGraph_t batch_g = nullptr;
        cudaGraphExec_t batch_exec = nullptr;
        const int batch_len = tdm;
        if (aux && cudaStreamBeginCapture(eng->stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
            for (int k = 0; k < batch_len; ++k) {
                TdmSlotFlags sf = compute_tdm_slot_flags(k, tdm);
                enqueue_controller_pipeline(*eng, *aux, sf, /*watchdog_zero=*/0);
            }
            if (cudaStreamEndCapture(eng->stream, &batch_g) == cudaSuccess &&
                cudaGraphInstantiateWithFlags(&batch_exec, batch_g, 0) == cudaSuccess) {
                cudaGraphUpload(batch_exec, eng->stream);
                cudaStreamSynchronize(eng->stream);
                const int n_batches = std::max(10, profile_ticks / std::max(1, batch_len));
                double tot_ms = time_gpu_ms([&]() {
                    for (int b = 0; b < n_batches; ++b) {
                        cudaGraphLaunch(batch_exec, eng->stream);
                    }
                });
                out_p->device_loop_per_tick_ms = tot_ms / static_cast<double>(n_batches * batch_len);
            } else {
                cudaGetLastError();
                out_p->device_loop_per_tick_ms = out_p->controller_graph_gpu_ms;
            }
        } else {
            cudaGetLastError();
            out_p->device_loop_per_tick_ms = out_p->controller_graph_gpu_ms;
        }
        if (batch_exec) cudaGraphExecDestroy(batch_exec);
        if (batch_g)    cudaGraphDestroy(batch_g);
    }

    cudaEventDestroy(e0);
    cudaEventDestroy(e1);

    // -------------------------------------------------------------------------
    // 7. Single-CPU-Core C++20 Stage-3 Benchmarks (CPU only, apples-to-apples)
    //    Both (7a) QP-only and (7b) Full 5-Layer share the SAME sparse B-derived
    //    constraint matrix G and RHS h so 7b >= 7a measures Layers 1-4 + B->G + commit.
    // -------------------------------------------------------------------------
    {
        float A_mat[WI_N_MODES][WI_N_MODES];
        float B_mat[WI_N_MODES][WI_N_STIM_ACTIVE];
        float modes[WI_N_MODES], bias[WI_N_MODES], adapt[WI_N_MODES], mode_err[WI_N_MODES];
        float mode_sync[WI_N_HEAT_ZONES];
        float hw_vpeak[WI_N_STIM_ACTIVE], hw_z_ohm[WI_N_STIM_ACTIVE];
        float hw_temp_C[WI_N_HEAT_ZONES];
        const float glob_sync = 0.20f;

        for (int i = 0; i < WI_N_MODES; ++i) {
            int ix = i & 7, iy = i >> 3;
            for (int m = 0; m < WI_N_MODES; ++m) {
                int mx = m & 7, my = m >> 3;
                int md = std::abs(ix - mx) + std::abs(iy - my);
                A_mat[i][m] = (i == m) ? 0.62f : ((md == 1) ? 0.015f : 0.0f);
            }
            for (int j = 0; j < WI_N_STIM_ACTIVE; ++j) {
                int jm = j >> 1;
                int jx = jm & 7, jy = jm >> 3;
                int md = std::abs(ix - jx) + std::abs(iy - jy);
                B_mat[i][j] = (md == 0) ? 0.14f : ((md == 1) ? 0.025f : 0.0f);
            }
            modes[i]    = 30.0f + 5.0f * std::sin(static_cast<float>(i) * 0.29f);
            bias[i]     = 8.0f;
            adapt[i]    = 2.5f;
            mode_err[i] = 0.6f;
        }
        for (int r = 0; r < WI_N_HEAT_ZONES; ++r) {
            mode_sync[r] = 0.20f;
            hw_temp_C[r] = 0.08f + 0.01f * std::sin(static_cast<float>(r) * 0.7f);
        }
        for (int j = 0; j < WI_N_STIM_ACTIVE; ++j) {
            hw_vpeak[j] = 1.8f;
            hw_z_ohm[j] = 62000.0f;
        }

        float unom[WI_N_STIM_ACTIVE], umin[WI_N_STIM_ACTIVE], umax[WI_N_STIM_ACTIVE], uout[WI_N_STIM_ACTIVE];
        float G_shared[WI_CBF_MAX_CONSTR][WI_N_STIM_ACTIVE];
        float h_shared[WI_CBF_MAX_CONSTR];
        float lam_warm[WI_CBF_MAX_CONSTR]{};

        // Match Layer 1-2 box upper bound so (7a) QP-only and (7b) Full 5-Layer solve the same QP polytope
        const float pw_us_7    = std::fmax(eng->cfg.safety.pulse_width_us, 1.0f);
        const float alpha_p_7  = std::exp(-pw_us_7 / 1375.0f);
        const float k_cath_7   = 250000.0f * (1.0f - alpha_p_7) * 1.0e-6f;
        const float k_anod_7   = k_cath_7 * (1.55f - alpha_p_7);
        const float e_ocp_7    = (eng->cfg.safety.coating == WI_COATING_PEDOT_PSS) ? 0.25f : 0.10f;
        const float rail_V_7   = std::fmax(eng->cfg.safety.compliance_rail_V, 0.5f);
        const float u_chg_7    = std::fmin(std::fmax(eng->cfg.safety.max_current_uA, 0.0f),
                                           (std::fmax(eng->cfg.safety.max_charge_nC, 0.0f) * 1000.0f) / pw_us_7);
        const float u_wat_7    = std::fmin(
            std::fmax(0.0f, std::fmin(e_ocp_7, 0.0f) - eng->cfg.safety.e_mc_min_V) / std::fmax(k_cath_7, 1.0e-6f),
            std::fmax(0.0f, eng->cfg.safety.e_ma_max_V - e_ocp_7) / std::fmax(k_anod_7, 1.0e-6f)
        );
        const float u_rail_7   = std::fmax(0.0f, rail_V_7 - std::fabs(e_ocp_7))
                               / std::fmax(std::fmax(k_cath_7, k_anod_7) + (1.18f * 62000.0f) * 1.0e-6f, 1.0e-6f);
        const float u_box_hi_7 = std::fmin(u_chg_7, std::fmin(u_wat_7, u_rail_7));

        for (int j = 0; j < WI_N_STIM_ACTIVE; ++j) {
            unom[j] = 26.0f + 10.0f * std::sin(static_cast<float>(j) * 0.37f);
            umin[j] = 0.0f;
            umax[j] = u_box_hi_7;
        }
        float k_est_zero[WI_N_HEAT_ZONES]{};
        float rearm_ones_7a[WI_N_HEAT_ZONES];
        for (int z = 0; z < WI_N_HEAT_ZONES; ++z) rearm_ones_7a[z] = 1.0f;
        cpu_stage3_assemble_layer5_constraints(
            eng->cfg.safety, modes, mode_sync, glob_sync, 0.72f, 0.0f, rearm_ones_7a,
            A_mat, B_mat, bias, adapt, mode_err, k_est_zero, umax, G_shared, h_shared
        );

        // (7a) QP-Only Warmup & Measurement on the exact shared sparse B-derived (G, h)
        for (int w = 0; w < 50; ++w) {
            bool fb = false;
            cpu_stage3_qp_solve(unom, umin, umax, G_shared, h_shared, lam_warm, uout, fb);
        }

        const int cpu_iters = std::max(200, std::min(profile_ticks, 1000));
        std::vector<double> cpu_qp_us(static_cast<size_t>(cpu_iters), 0.0);
        float worst_viol = 0.0f;
        int32_t fb_count = 0;
        volatile float sink = 0.0f;

        for (int i = 0; i < cpu_iters; ++i) {
            for (int j = 0; j < WI_N_STIM_ACTIVE; ++j) {
                unom[j] = 22.0f + 12.0f * std::sin(static_cast<float>(j) * 0.37f + static_cast<float>(i) * 0.11f);
            }
            bool fb = false;
            const double t0 = now_ms();
            float v = cpu_stage3_qp_solve(unom, umin, umax, G_shared, h_shared, lam_warm, uout, fb);
            const double t1 = now_ms();
            cpu_qp_us[static_cast<size_t>(i)] = (t1 - t0) * 1000.0;
            if (v > worst_viol) worst_viol = v;
            if (fb) ++fb_count;
            sink = uout[0];
        }
        std::sort(cpu_qp_us.begin(), cpu_qp_us.end());
        out_p->stage3_cpu_single_core_p50_us   = quantile_sorted_d(cpu_qp_us, 0.50);
        out_p->stage3_cpu_single_core_p999_us  = quantile_sorted_d(cpu_qp_us, 0.999);
        out_p->stage3_cpu_single_core_max_us   = cpu_qp_us.back();
        out_p->stage3_cpu_max_constraint_viol  = worst_viol;

        // (7b) Full 5-Layer Single-CPU-Core Benchmark on the exact same A, B, modes, and unom sequence
        CpuStage3FullState st{};
        for (int j = 0; j < WI_N_STIM_ACTIVE; ++j) {
            st.rs_est_ohm[j]     = 72000.0f;
            st.last_u_applied[j] = 0.0f;
        }
        for (int z = 0; z < WI_N_HEAT_ZONES; ++z) {
            st.zone_rearm[z] = 1.0f;
        }
        auto step_cpu_interzap_passive_19 = [&]() {
            constexpr float kDtSec             = 0.0005f;
            constexpr float kBioheatTauPerfS   = 2.0f;
            constexpr float kBioheatDiffPerS   = 0.08f;
            constexpr float kBioheatGammaKPerJ = 485.0f;
            constexpr float kAsicPowerPerZoneW = 0.000090f;
            const float r_ceil_p = std::fmax(eng->cfg.safety.cbf_rate_ceiling_Hz, 1.0f);
            for (int j = 0; j < WI_N_STIM_ACTIVE; ++j) {
                st.vpol_est[j]  *= 0.0422f;   // 19 listen ticks @ 3.0 ms passive shorting
                st.dc_est_nC[j] *= 0.990545f; // 19 listen ticks @ 1.0 s slow DC decay
            }
            for (int pt = 0; pt < 19; ++pt) {
                float t_next_p[WI_N_HEAT_ZONES];
                for (int z = 0; z < WI_N_HEAT_ZONES; ++z) {
                    const int zx = z & 3, zy = z >> 2;
                    const float tc = st.temp_est_C[z];
                    float lap = 0.0f;
                    if (zx > 0) lap += st.temp_est_C[z - 1] - tc;
                    if (zx < 3) lap += st.temp_est_C[z + 1] - tc;
                    if (zy > 0) lap += st.temp_est_C[z - 4] - tc;
                    if (zy < 3) lap += st.temp_est_C[z + 4] - tc;
                    const float dt_v = (-tc / kBioheatTauPerfS + kBioheatDiffPerS * lap
                                        + kBioheatGammaKPerJ * kAsicPowerPerZoneW) * kDtSec;
                    const float t_pr = std::fmax(0.0f, tc + dt_v);
                    t_next_p[z] = detail_ieee::fuse_thermistor_ewma_ieee(t_pr, hw_temp_C[z]);
                }
                for (int z = 0; z < WI_N_HEAT_ZONES; ++z) {
                    st.temp_est_C[z] = std::isfinite(t_next_p[z]) ? t_next_p[z] : 0.0f;
                    const int zx = z & 3, zy = z >> 2;
                    const int m0 = (zy * 2) * 8 + (zx * 2);
                    const float kn = detail_ieee::step_k_est_ieee(
                        st.k_est[z], modes[m0], modes[m0 + 1], modes[m0 + 8], modes[m0 + 9], r_ceil_p
                    );
                    st.k_est[z] = std::isfinite(kn) ? kn : 2.5f;
                }
                const float sp = detail_ieee::step_sigma_prev_passive_ieee(st.sigma_prev);
                st.sigma_prev = std::isfinite(sp) ? sp : 0.0f;
            }
        };

        for (int w = 0; w < 50; ++w) {
            bool fb = false;
            cpu_stage3_full_5layer_once(
                st, eng->cfg.safety, unom, modes, mode_sync, glob_sync,
                A_mat, B_mat, bias, adapt, mode_err, hw_vpeak, hw_z_ohm, hw_temp_C,
                0.72f, uout, fb
            );
            step_cpu_interzap_passive_19();
        }

        std::vector<double> cpu_full_us(static_cast<size_t>(cpu_iters), 0.0);
        for (int i = 0; i < cpu_iters; ++i) {
            for (int j = 0; j < WI_N_STIM_ACTIVE; ++j) {
                unom[j] = 22.0f + 12.0f * std::sin(static_cast<float>(j) * 0.37f + static_cast<float>(i) * 0.11f);
            }
            bool fb = false;
            const double t0 = now_ms();
            float v = cpu_stage3_full_5layer_once(
                st, eng->cfg.safety, unom, modes, mode_sync, glob_sync,
                A_mat, B_mat, bias, adapt, mode_err, hw_vpeak, hw_z_ohm, hw_temp_C,
                0.72f, uout, fb
            );
            const double t1 = now_ms();
            cpu_full_us[static_cast<size_t>(i)] = (t1 - t0) * 1000.0;
            if (v > out_p->stage3_cpu_max_constraint_viol) {
                out_p->stage3_cpu_max_constraint_viol = v;
            }
            if (fb) ++fb_count;
            sink = uout[1];
            // Apply 19-listen-tick inter-zap passive decay + bioheat + k_est + sigma_prev outside timed window
            step_cpu_interzap_passive_19();
        }
        (void)sink;
        std::sort(cpu_full_us.begin(), cpu_full_us.end());
        out_p->stage3_cpu_fallback_count      = fb_count;
        out_p->stage3_cpu_full_5layer_p50_us  = quantile_sorted_d(cpu_full_us, 0.50);
        out_p->stage3_cpu_full_5layer_p999_us = quantile_sorted_d(cpu_full_us, 0.999);
    }

    // Restore clean engine state and caller's configured targets so profiling is non-destructive
    eng->reset(saved_seed);
    eng->enable_host_io_sim            = saved_host_io_sim;
    eng->has_explicit_phosphene_target = saved_explicit_phos;
    eng->stage2.set_target_modes(saved_target_modes, eng->stream);
    eng->plant.set_target_phosphene(saved_target_phos, eng->stream);
    cudaStreamSynchronize(eng->stream);

    return 0;
}

} // namespace detail

extern "C" WRITEIN_API void wi_internal_get_device_info(
    char* out_gpu_name,
    int32_t name_buf_bytes,
    int32_t* out_sm_major,
    int32_t* out_sm_minor,
    int32_t* out_sync_mode,
    int32_t* out_n_neurons,
    uint32_t* out_rollback_sram_bytes
) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        cudaGetLastError();
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
        if (out_sm_major) *out_sm_major = prop.major;
        if (out_sm_minor) *out_sm_minor = prop.minor;
        if (out_gpu_name && name_buf_bytes > 1) {
            std::strncpy(out_gpu_name, prop.name, static_cast<size_t>(name_buf_bytes - 1));
            out_gpu_name[name_buf_bytes - 1] = '\0';
        }
    } else {
        cudaGetLastError();
        if (out_sm_major) *out_sm_major = 0;
        if (out_sm_minor) *out_sm_minor = 0;
        if (out_gpu_name && name_buf_bytes > 1) {
            std::strncpy(out_gpu_name, "unknown", static_cast<size_t>(name_buf_bytes - 1));
            out_gpu_name[name_buf_bytes - 1] = '\0';
        }
    }
    if (out_sync_mode) {
        *out_sync_mode = g_effective_sync_mode.load(std::memory_order_acquire);
    }
    if (out_n_neurons) {
        *out_n_neurons = WI_N_NEURONS;
    }
    if (out_rollback_sram_bytes) {
        // Exact EngineAuxState pre-Zap snapshot device buffers:
        // d_s3_snap_vpol(128) + d_s3_snap_dc(128) + d_s3_snap_temp(16) + d_s3_snap_k_est(16)
        // + d_s3_snap_dual(17) + d_s3_snap_last_u(128) + d_s3_snap_sigma_prev(1) + d_s3_snap_zone_rearm(16) = 450 floats = 1800 B
        *out_rollback_sram_bytes = static_cast<uint32_t>(
            (WI_N_STIM_ACTIVE * 3 + WI_N_HEAT_ZONES * 3 + WI_CBF_MAX_CONSTR + 1) * sizeof(float)
        );
    }
}

} // namespace writein
