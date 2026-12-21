#pragma once
// Stage 3: 5-layer clinical safety filter and discrete-time ISSf-CBF-QP.
// - Detects retracted/shorted channels and impedance drift causally from
//   d_hw_sense_vpeak and d_hw_sense_z_ohm (shared identically across all control modes).
// - Tracks thermal state causally from d_hw_sense_temp_C (noisy 1-cycle-lagged thermistor)
//   fused conservatively with a local Pennes bioheat model.
// - Discrete-time ISSf-CBF receives d_A_matrix, d_B_matrix, d_bias, d_adapt, d_sigma_max,
//   and d_mode_err_ema, using a fixed non-switching affine regional barrier vector c_r.
// - Compiled with strict IEEE-754 (--ftz=false --prec-div=true --prec-sqrt=true).

#include <cuda_runtime.h>
#include "types.hpp"

namespace writein {

struct Stage3TelemetryDev {
    uint32_t safety_flags;
    float max_charge_nC;
    float max_abs_vpol_V;
    float max_abs_vrail_V;
    float max_dc_leak_nA;
    float max_delta_temp_C;
    float net_return_current_uA;
    float mean_stim_uA;
    float cbf_mod_norm;
    int32_t qp_iters_used;
};

struct Stage3SafetyShield {
    wi_safety_config_t cfg{};

    // Persistent electrochemical, thermal, causal fault-latch, and warm-start QP state
    float* d_vpol_est{nullptr};      // [WI_N_STIM_ACTIVE] tracked electrode polarization V_pol (V)
    float* d_rs_est_ohm{nullptr};    // [WI_N_STIM_ACTIVE] causally tracked electrode impedance R_s (Ohm)
    float* d_dc_est_nC{nullptr};     // [WI_N_STIM_ACTIVE] tracked residual charge imbalance (nC)
    float* d_temp_est_C{nullptr};    // [WI_N_HEAT_ZONES] 16-zone conservative bioheat estimate (deg C)
    float* d_k_est{nullptr};         // [WI_N_HEAT_ZONES] 16-zone slow extracellular-K+ proxy state
    float* d_sigma_prev{nullptr};    // [1] causal EWMA of ||A_t||_2 for spectral-velocity cliff damping (4 B)
    float* d_zone_rearm{nullptr};    // [WI_N_HEAT_ZONES] causal post-clamp re-arm slew factor in [0, 1] (64 B)
    uint8_t* d_fault_latched{nullptr}; // [WI_N_STIM_ACTIVE] causally latched open/short channel faults
    float* d_qp_dual_warm{nullptr};  // [WI_CBF_MAX_CONSTR] warm-started dual multipliers
    float* d_u_safe{nullptr};        // [WI_N_STIM_ACTIVE] verified safe stim output u* (uA)
    float* d_last_u_applied{nullptr};// [WI_N_STIM_ACTIVE] applied Zap u* from previous tick
    Stage3TelemetryDev* d_tel{nullptr};
    float randles_alpha_p{0.92985523f}; // Host-precomputed exp(-pulse_width_us / kRandlesTauCtUs)

    WRITEIN_API void init(const wi_safety_config_t& safety_cfg, cudaStream_t stream = nullptr);
    WRITEIN_API void destroy();
    WRITEIN_API void reset(cudaStream_t stream = nullptr);
    WRITEIN_API void update_config(const wi_safety_config_t& safety_cfg);

    // Reads only causal controller state and noisy hardware sense buses (vpeak, EIS Z, thermistor).
    WRITEIN_API void enqueue_step(
        cudaStream_t stream,
        const float* d_u_nom,
        const float* d_demixed_modes,
        const float* d_mode_sync_16,
        const float* d_global_stats,
        const float* d_A_matrix,        // [64 x 64] cortical dynamics for autonomous drift
        const float* d_B_matrix,        // [64 x 128] stimulation-to-mode gain
        const float* d_bias,            // [64] autonomous drift bias
        const float* d_adapt,           // [64] adaptation state
        const float* d_sigma_max,       // [1] global ||A_t||_2
        const float* d_mode_err_ema,    // [64] per-mode disturbance bound (ISSf)
        const float* d_hw_sense_vpeak,  // [128] noisy previous-zap peak voltage sense
        const float* d_hw_sense_z_ohm,  // [128] noisy 1-cycle-lagged EIS impedance sense
        int32_t mode_enum,
        int32_t is_zap_slot,
        int32_t watchdog_zero,
        const float* d_hw_sense_temp_C  // [WI_N_HEAT_ZONES] nullable; noisy 1-cycle-lagged thermistor (deg C rise)
    );

    // Direct standalone QP entry point for tests/test_cbf_qp.cu
    static WRITEIN_API void solve_cbf_qp_standalone(
        cudaStream_t stream,
        const float* d_u_nom,
        const float* d_u_min,
        const float* d_u_max,
        const float* d_G,    // [n_constr x WI_N_STIM_ACTIVE]
        const float* d_h,    // [n_constr]
        int32_t n_constr,
        float* d_u_out,
        uint32_t* d_fallback_flag
    );

    WRITEIN_API uint32_t persistent_sram_bytes() const;
    WRITEIN_API uint32_t working_sram_bytes() const;
};

} // namespace writein
