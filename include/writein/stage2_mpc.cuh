#pragma once
// Stage 2: TDM-matched online RLS system identification (d=64 modes, m=128 stim channels),
// 5-step power iteration for sigma_max(A_t), and TDM-amortized FISTA MPC (executes once
// per Zap cycle with non-negative stimulation gain matrix B >= 0).

#include <cuda_runtime.h>
#include "types.hpp"

namespace writein {

struct Stage2MPC {
    wi_engine_config_t cfg{};
    float open_loop_peak_uA{10.0f}; // Calibrated open-loop peak amplitude (default 10 uA, baseline-subtracted)

    // Device state
    float* d_A{nullptr};            // [WI_N_MODES * WI_N_MODES] (16 KB) Zap-to-Zap cortical dynamics
    float* d_B{nullptr};            // [WI_N_MODES * WI_N_STIM_ACTIVE] (32 KB) stim-to-mode gain (B >= 0)
    float* d_bias{nullptr};         // [WI_N_MODES] baseline firing offset
    float* d_adapt{nullptr};        // [WI_N_MODES] estimated synaptic habituation state a_t
    float* d_prev_rates{nullptr};   // [WI_N_MODES] r_{k-1} sampled at Zap cadence
    float* d_rate_accum{nullptr};   // [WI_N_MODES] inter-zap rate accumulator across listen window
    float* d_prev_u{nullptr};       // [WI_N_STIM_ACTIVE] applied u_{k-1} from previous Zap
    float* d_rls_p_diag{nullptr};   // [WI_N_MODES + WI_N_STIM_ACTIVE + 1] Zap-gated RLS diagonal precision
    float* d_target_modes{nullptr}; // [WI_N_MODES] desired 8x8 cortical mode firing pattern r*
    float* d_u_plan{nullptr};       // [WI_MPC_HORIZON * WI_N_STIM_ACTIVE] warm-started Zap-cadence MPC horizon
    float* d_u_nom{nullptr};        // [WI_N_STIM_ACTIVE] nominal stim command u_nom(t) -> Stage 3
    float* d_rls_err_ema{nullptr};  // [1] global RMS prediction error (telemetry)
    float* d_mode_err_ema{nullptr}; // [WI_N_MODES] per-mode disturbance bound |e_i| for Stage 3 ISSf-CBF
    float* d_sigma_max{nullptr};    // [1] 5-step power iteration estimate of ||A_t||_2

    void init(const wi_engine_config_t& config, cudaStream_t stream = nullptr);
    void destroy();
    void reset(cudaStream_t stream = nullptr);
    void set_target_modes(const float* h_target_64, cudaStream_t stream);
    void set_open_loop_gain(float peak_uA);

    // TDM-matched step:
    // - is_zap_applied: 1 on the tick immediately after a Zap pulse settled (triggers Zap-cadence RLS update)
    // - is_zap_next: 1 on the tick immediately before the next Zap (runs FISTA MPC once per Zap cycle)
    void enqueue_step(
        cudaStream_t stream,
        const float* d_demixed_modes,
        const float* d_applied_u,
        int32_t mode_enum,
        int32_t is_zap_applied,
        int32_t is_zap_next,
        const int32_t* d_samples_since_pulse = nullptr,
        int32_t tdm_period_ticks = WI_TDM_PERIOD_TICKS
    );

    uint32_t persistent_sram_bytes() const;
    uint32_t working_sram_bytes() const;
};

} // namespace writein
