#pragma once
// Monolithic 4-class TDM CUDA Graph Pipeline:
// - Software Deadline Gate (Simulated Watchdog): blocks late pulses on tick t before plant.enqueue_step
// - No hidden plant fault leakage: Stage 3 reads only causal controller state and the noisy
//   plant hardware sense bus (d_hw_sense_vpeak, d_hw_sense_z_ohm, d_hw_sense_temp_C)
// - Optional PCIe Host-DMA SIL staging (20,480 B H2D ADC + 512 B D2H stim) inside timed hot loop
// - Ground-truth plant electrochemistry/thermal/seizure telemetry reported separately from Stage 3 estimates

#include <cuda_runtime.h>
#include "types.hpp"
#include "plant_adex.cuh"
#include "stage1_demix.cuh"
#include "stage2_mpc.cuh"
#include "stage3_cbf.cuh"

namespace writein {

struct ClosedLoopEngine {
    wi_engine_config_t cfg{};
    uint64_t tick_idx{0};
    uint32_t host_rng_state{1u};
    bool enable_host_io_sim{false};
    bool has_explicit_phosphene_target{false};

    cudaStream_t stream{nullptr};
    cudaEvent_t ev_start{nullptr};
    cudaEvent_t ev_stop{nullptr};

    // Captured graphs for 4 TDM tick classes:
    // 0 = Zap (slot 0), 1 = Recover/RLS-update (slot 1), 2 = Listen (slots 2..tdm-2), 3 = Pre-Zap MPC (slot tdm-1)
    cudaGraph_t graphs[4]{nullptr, nullptr, nullptr, nullptr};
    cudaGraphExec_t graph_execs[4]{nullptr, nullptr, nullptr, nullptr};
    bool graphs_captured{false};

    // Pre-zeroed stimulation command buffer for current-tick software deadline gate cutoff
    float* d_u_zero{nullptr};           // [WI_N_STIM_ACTIVE] always 0.0f

    // PCIe Host-DMA SIL staging buffers (20,480 B raw ADC H2D + 512 B stim D2H)
    int16_t* h_raw_io_pinned{nullptr};  // [WI_SAMPLES_PER_TICK * WI_N_CHANNELS]
    int16_t* d_raw_io_staging{nullptr}; // [WI_SAMPLES_PER_TICK * WI_N_CHANNELS]
    float* h_stim_io_pinned{nullptr};   // [WI_N_STIM_ACTIVE]

    PlantAdEx plant;
    Stage1Demixer stage1;
    Stage2MPC stage2;
    Stage3SafetyShield stage3;

    // Pinned host staging buffers for async D2H telemetry
    PlantOracleState* h_oracle_pinned{nullptr};
    Stage3TelemetryDev* h_s3_tel_pinned{nullptr};
    float* h_s1_stats_pinned{nullptr};
    float* h_sigma_max_pinned{nullptr};

    void init(const wi_engine_config_t& config);
    void destroy();
    void reset(uint32_t seed);
    void set_target_modes(const float* h_target_64);
    void set_target_phosphene(const float* h_target_32x32);
    void update_faults(const wi_fault_config_t& faults);
    void set_control_mode(wi_control_mode_t mode);
    void set_safety_margin(float rate_ceiling_Hz, float issf_margin);
    void set_enable_host_io_sim(bool enable);
    void set_open_loop_gain(float peak_uA);

    int32_t step_tick(wi_tick_telemetry_t* out_tel);
};

} // namespace writein
