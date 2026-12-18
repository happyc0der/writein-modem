#pragma once
// Stage 1: Strictly Causal Artifact Cleaning, Bandpass Filtering & Spatially Tiled OMP Demixer.
//
// Architectural modes (selected by whether d_last_stim_uA is null):
//   - Replay mode (d_last_stim_uA == nullptr): strictly causal Leave-One-Channel-Out (LOCO)
//     CAR + LOCO CCIPCA spatial projection (capped at 4 modes on <=32-ch probes, 6 on >32-ch)
//     + prior-pulse template & timing-jitter subtraction (0.0 ms future lookahead).
//   - Closed-loop SIL mode (d_last_stim_uA != nullptr): command-conditioned 1/r drive-normalized
//     template + adaptive per-channel slow-tail observer + 3.0 ms post-pulse MUA rate hold on
//     d_mode_rates (OMP single-unit detection remains active on post-pulse ticks).
//
// Supports native channel counts 1..WI_N_CHANNELS (e.g., 24-ch linear probe or 1,024-ch array)
// and an explicit clinical blanking toggle (enable_blanking=0 for pure subtraction ablation).

#include <cuda_runtime.h>
#include "types.hpp"

namespace writein {

struct Stage1Demixer {
    int32_t n_channels{WI_N_CHANNELS};

    // Persistent causal filter and artifact-estimator states on device (zero hot-path allocs).
    float* d_clean_frame{nullptr};      // [WI_SAMPLES_PER_TICK * WI_N_CHANNELS]
    float* d_lfp_frame{nullptr};        // [WI_N_CHANNELS]
    float* d_sos_z1{nullptr};           // [WI_N_CHANNELS * 2]
    float* d_sos_z2{nullptr};           // [WI_N_CHANNELS * 2]
    float* d_lfp_state{nullptr};        // [WI_N_CHANNELS]
    // Strictly causal online per-channel multi-pulse artifact template (60 samples = 3.0 ms),
    // updated only from past samples/pulses (0.0 ms future lookahead).
    float* d_pulse_tpl{nullptr};        // [WI_N_CHANNELS * WI_CAUSAL_ERAASR_LEN]
    float* d_pulse_tpl_var{nullptr};    // [WI_N_CHANNELS * 17] coalesced auxiliary state rows
    float* d_pulse_gain{nullptr};       // [WI_N_CHANNELS] causal recursive per-pulse gain
    float* d_pulse_count{nullptr};      // [1] count of completed past pulses
    int32_t* d_samples_since_pulse{nullptr}; // [1] samples elapsed since most recent pulse onset
    float* d_art_est_fast{nullptr};     // [WI_N_CHANNELS] residual causal fast-tail observer
    float* d_art_est_slow{nullptr};     // [WI_N_CHANNELS] residual causal slow-tail observer
    float* d_art_gain{nullptr};         // [WI_N_CHANNELS] adaptive residual splash gain
    float* d_stim_dist_lut{nullptr};    // [WI_N_CHANNELS * WI_N_STIM_ACTIVE] precomputed 1/r LUT
    float* d_ring_hist{nullptr};        // [WI_TEMPLATE_TAPS * WI_N_CHANNELS]
    float* d_templates{nullptr};        // [WI_N_CHANNELS * WI_TEMPLATE_TAPS]
    float* d_spike_counts{nullptr};     // [WI_N_CHANNELS]
    float* d_mode_rates{nullptr};       // [WI_N_MODES]
    float* d_mode_sync{nullptr};        // [WI_N_HEAT_ZONES]
    float* d_global_stats{nullptr};     // [4]: [0]=pop_rate_Hz, [1]=lfp_sync, [2]=raw_nonzap_pow, [3]=clean_nonzap_pow

    void init(uint32_t seed, int32_t active_channels = WI_N_CHANNELS, cudaStream_t stream = nullptr);
    void destroy();
    void reset(cudaStream_t stream = nullptr);

    // Strictly causal 0.50 ms step: reads only d_raw_frame [10 x n_channels] and optional
    // d_last_stim_uA (nullable -> replay mode).
    // enable_blanking: 1 = clinical blanking on saturated/zap samples; 0 = pure subtraction ablation.
    void enqueue_step(
        cudaStream_t stream,
        const int16_t* d_raw_frame,
        const float* d_last_stim_uA, /* nullable -> replay mode (LOCO CCIPCA + template) */
        int32_t is_zap_slot,
        int32_t is_recover_slot,
        int32_t enable_blanking = 1
    );

    uint32_t persistent_sram_bytes() const;
    uint32_t working_sram_bytes() const;
};

} // namespace writein
