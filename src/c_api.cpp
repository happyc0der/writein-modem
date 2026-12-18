// C ABI shim for Python (ctypes), C++ apps, and unit tests.
// Standard C++20 with zero CUDA header dependency (delegates GPU ops to src/pipeline_graph.cu).

#include "writein/types.hpp"
using namespace writein;
#include "writein/c_api.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <new>

// Compile-time ABI layout lock for all 6 exported POD structs (matches python/writein/bridge.py)
static_assert(sizeof(wi_fault_config_t) == 52, "wi_fault_config_t ABI size must be 52 bytes");
static_assert(sizeof(wi_safety_config_t) == 64, "wi_safety_config_t ABI size must be 64 bytes");
static_assert(sizeof(wi_engine_config_t) == 148, "wi_engine_config_t ABI size must be 148 bytes");
static_assert(offsetof(wi_engine_config_t, safety) == 32, "wi_engine_config_t::safety offset mismatch");
static_assert(offsetof(wi_engine_config_t, faults) == 96, "wi_engine_config_t::faults offset mismatch");
static_assert(sizeof(wi_tick_telemetry_t) == 120, "wi_tick_telemetry_t ABI size must be 120 bytes");
static_assert(offsetof(wi_tick_telemetry_t, is_zap_slot) == 8, "wi_tick_telemetry_t::is_zap_slot offset mismatch");
static_assert(offsetof(wi_tick_telemetry_t, host_wall_ms) == 16, "wi_tick_telemetry_t::host_wall_ms offset mismatch");
static_assert(offsetof(wi_tick_telemetry_t, gpu_compute_ms) == 24, "wi_tick_telemetry_t::gpu_compute_ms offset mismatch");
static_assert(offsetof(wi_tick_telemetry_t, safety_flags) == 32, "wi_tick_telemetry_t::safety_flags offset mismatch");
static_assert(offsetof(wi_tick_telemetry_t, oracle_exc_rate_Hz) == 80, "wi_tick_telemetry_t::oracle_exc_rate_Hz offset mismatch");
static_assert(offsetof(wi_tick_telemetry_t, oracle_seizure_active) == 88, "wi_tick_telemetry_t::oracle_seizure_active offset mismatch");
static_assert(offsetof(wi_tick_telemetry_t, oracle_phosphene_mse) == 96, "wi_tick_telemetry_t::oracle_phosphene_mse offset mismatch");
static_assert(offsetof(wi_tick_telemetry_t, oracle_peak_mode_rate_Hz) == 100, "wi_tick_telemetry_t::oracle_peak_mode_rate_Hz offset mismatch");
static_assert(offsetof(wi_tick_telemetry_t, qp_iters_used) == 116, "wi_tick_telemetry_t::qp_iters_used offset mismatch");
static_assert(sizeof(wi_stage1_bench_t) == 48, "wi_stage1_bench_t ABI size must be 48 bytes");
static_assert(offsetof(wi_stage1_bench_t, p50_ms) == 8, "wi_stage1_bench_t::p50_ms offset mismatch");
static_assert(offsetof(wi_stage1_bench_t, artifact_rejection_dB) == 40, "wi_stage1_bench_t::artifact_rejection_dB offset mismatch");
static_assert(sizeof(wi_portability_profile_t) == 296, "wi_portability_profile_t ABI size must be 296 bytes");
static_assert(offsetof(wi_portability_profile_t, gpu_name) == 20, "wi_portability_profile_t::gpu_name offset mismatch");
static_assert(offsetof(wi_portability_profile_t, plant_gpu_ms) == 152, "wi_portability_profile_t::plant_gpu_ms offset mismatch");
static_assert(offsetof(wi_portability_profile_t, stage1_sram_bytes) == 200, "wi_portability_profile_t::stage1_sram_bytes offset mismatch");
static_assert(offsetof(wi_portability_profile_t, stage3_cpu_single_core_p50_us) == 216, "wi_portability_profile_t::stage3_cpu_single_core_p50_us offset mismatch");
static_assert(offsetof(wi_portability_profile_t, stage3_cpu_max_constraint_viol) == 240, "wi_portability_profile_t::stage3_cpu_max_constraint_viol offset mismatch");
static_assert(offsetof(wi_portability_profile_t, host_io_h2d_d2h_ms) == 248, "wi_portability_profile_t::host_io_h2d_d2h_ms offset mismatch");
static_assert(offsetof(wi_portability_profile_t, stage1_working_sram_bytes) == 264, "wi_portability_profile_t::stage1_working_sram_bytes offset mismatch");
static_assert(offsetof(wi_portability_profile_t, stage3_cpu_fallback_count) == 276, "wi_portability_profile_t::stage3_cpu_fallback_count offset mismatch");
static_assert(offsetof(wi_portability_profile_t, stage3_cpu_full_5layer_p50_us) == 280, "wi_portability_profile_t::stage3_cpu_full_5layer_p50_us offset mismatch");

namespace writein {
struct ClosedLoopEngine;
namespace detail {
ClosedLoopEngine* engine_create_cuda(const wi_engine_config_t* cfg);
void engine_destroy_cuda(ClosedLoopEngine* eng);
void engine_reset_cuda(ClosedLoopEngine* eng, uint32_t seed);
void engine_set_target_modes_cuda(ClosedLoopEngine* eng, const float* target_modes_64);
void engine_set_target_phosphene_cuda(ClosedLoopEngine* eng, const float* target_32x32);
void engine_update_faults_cuda(ClosedLoopEngine* eng, const wi_fault_config_t* faults);
void engine_set_control_mode_cuda(ClosedLoopEngine* eng, int32_t mode);
void engine_set_safety_margin_cuda(ClosedLoopEngine* eng, float cbf_rate_ceiling_Hz, float cbf_issf_margin);
void engine_set_enable_host_io_sim_cuda(ClosedLoopEngine* eng, int32_t enable);
void engine_set_open_loop_gain_cuda(ClosedLoopEngine* eng, float peak_uA);
int32_t engine_step_tick_cuda(ClosedLoopEngine* eng, wi_tick_telemetry_t* out_tel);
void engine_get_phosphene_cuda(ClosedLoopEngine* eng, float* out_32x32);
void engine_get_oracle_modes_cuda(ClosedLoopEngine* eng, float* out_64);
void engine_get_demixed_modes_cuda(ClosedLoopEngine* eng, float* out_64);
void engine_get_last_raw_frame_cuda(ClosedLoopEngine* eng, int16_t* out_10x1024);
void engine_get_last_clean_frame_cuda(ClosedLoopEngine* eng, float* out_10x1024);
void engine_get_last_stim_cmd_cuda(ClosedLoopEngine* eng, float* out_128);
void engine_get_heat_map_cuda(ClosedLoopEngine* eng, float* out_16);
int32_t replay_stage1_raw_ex_cuda(
    const int16_t* raw_frames,
    const int32_t* stim_mask,
    int32_t n_channels,
    int32_t n_ticks,
    int32_t enable_blanking,
    float* out_clean_frames,
    float* out_spike_counts,
    wi_stage1_bench_t* out_bench
);
void set_sync_mode_cuda(int32_t sync_mode);
int32_t measure_portability_profile_cuda(
    ClosedLoopEngine* eng,
    int32_t profile_ticks,
    wi_portability_profile_t* out_profile
);
} // namespace detail
} // namespace writein

struct wi_engine_handle {
    ClosedLoopEngine* impl{nullptr};
};

extern "C" {

WRITEIN_API int32_t wi_get_abi_version(void) {
    return 3;
}

WRITEIN_API int32_t wi_get_compiled_n_neurons(void) {
    return WI_N_NEURONS;
}

WRITEIN_API void wi_set_sync_mode(int32_t sync_mode) {
    writein::detail::set_sync_mode_cuda(sync_mode);
}

WRITEIN_API void wi_default_config(wi_engine_config_t* out_cfg, int32_t mode, uint32_t seed) {
    if (!out_cfg) return;
    int32_t clamped = std::max(0, std::min(4, mode));
    *out_cfg = writein::default_config(static_cast<wi_control_mode_t>(clamped), seed);
}

WRITEIN_API wi_engine_handle_t* wi_create(const wi_engine_config_t* cfg) {
    ClosedLoopEngine* eng = writein::detail::engine_create_cuda(cfg);
    if (!eng) return nullptr;
    wi_engine_handle_t* h = new (std::nothrow) wi_engine_handle();
    if (!h) {
        writein::detail::engine_destroy_cuda(eng);
        return nullptr;
    }
    h->impl = eng;
    return h;
}

WRITEIN_API void wi_destroy(wi_engine_handle_t* h) {
    if (!h) return;
    writein::detail::engine_destroy_cuda(h->impl);
    h->impl = nullptr;
    delete h;
}

WRITEIN_API void wi_reset(wi_engine_handle_t* h, uint32_t seed) {
    if (!h) return;
    writein::detail::engine_reset_cuda(h->impl, seed);
}

WRITEIN_API void wi_set_target_pattern(wi_engine_handle_t* h, const float* target_modes_64) {
    if (!h || !target_modes_64) return;
    writein::detail::engine_set_target_modes_cuda(h->impl, target_modes_64);
}

WRITEIN_API void wi_set_target_phosphene(wi_engine_handle_t* h, const float* target_32x32) {
    if (!h || !target_32x32) return;
    writein::detail::engine_set_target_phosphene_cuda(h->impl, target_32x32);
}

WRITEIN_API void wi_update_faults(wi_engine_handle_t* h, const wi_fault_config_t* faults) {
    if (!h || !faults) return;
    writein::detail::engine_update_faults_cuda(h->impl, faults);
}

WRITEIN_API void wi_set_control_mode(wi_engine_handle_t* h, int32_t mode) {
    if (!h) return;
    writein::detail::engine_set_control_mode_cuda(h->impl, mode);
}

WRITEIN_API void wi_set_safety_margin(wi_engine_handle_t* h, float cbf_rate_ceiling_Hz, float cbf_issf_margin) {
    if (!h) return;
    writein::detail::engine_set_safety_margin_cuda(h->impl, cbf_rate_ceiling_Hz, cbf_issf_margin);
}

WRITEIN_API void wi_set_enable_host_io_sim(wi_engine_handle_t* h, int32_t enable) {
    if (!h) return;
    writein::detail::engine_set_enable_host_io_sim_cuda(h->impl, enable);
}

WRITEIN_API void wi_set_open_loop_gain(wi_engine_handle_t* h, float peak_uA) {
    if (!h) return;
    writein::detail::engine_set_open_loop_gain_cuda(h->impl, peak_uA);
}

WRITEIN_API int32_t wi_step_tick(wi_engine_handle_t* h, wi_tick_telemetry_t* out_tel) {
    if (!h) return -1;
    return writein::detail::engine_step_tick_cuda(h->impl, out_tel);
}

WRITEIN_API int32_t wi_run_ticks(
    wi_engine_handle_t* h,
    int32_t n_ticks,
    wi_tick_telemetry_t* out_tel_array
) {
    if (!h) return -1;
    if (n_ticks <= 0) return 0;
    for (int32_t i = 0; i < n_ticks; ++i) {
        wi_tick_telemetry_t* dst = (out_tel_array != nullptr) ? &out_tel_array[i] : nullptr;
        int32_t rc = writein::detail::engine_step_tick_cuda(h->impl, dst);
        if (rc != 0) return rc;
    }
    return 0;
}

WRITEIN_API void wi_get_phosphene_image(wi_engine_handle_t* h, float* out_32x32) {
    if (!h || !out_32x32) return;
    writein::detail::engine_get_phosphene_cuda(h->impl, out_32x32);
}

WRITEIN_API void wi_get_oracle_mode_rates(wi_engine_handle_t* h, float* out_64) {
    if (!h || !out_64) return;
    writein::detail::engine_get_oracle_modes_cuda(h->impl, out_64);
}

WRITEIN_API void wi_get_demixed_mode_rates(wi_engine_handle_t* h, float* out_64) {
    if (!h || !out_64) return;
    writein::detail::engine_get_demixed_modes_cuda(h->impl, out_64);
}

WRITEIN_API void wi_get_last_raw_frame(wi_engine_handle_t* h, int16_t* out_10x1024) {
    if (!h || !out_10x1024) return;
    writein::detail::engine_get_last_raw_frame_cuda(h->impl, out_10x1024);
}

WRITEIN_API void wi_get_last_clean_frame(wi_engine_handle_t* h, float* out_10x1024) {
    if (!h || !out_10x1024) return;
    writein::detail::engine_get_last_clean_frame_cuda(h->impl, out_10x1024);
}

WRITEIN_API void wi_get_last_stim_cmd(wi_engine_handle_t* h, float* out_128) {
    if (!h || !out_128) return;
    writein::detail::engine_get_last_stim_cmd_cuda(h->impl, out_128);
}

WRITEIN_API void wi_get_heat_map(wi_engine_handle_t* h, float* out_16) {
    if (!h || !out_16) return;
    writein::detail::engine_get_heat_map_cuda(h->impl, out_16);
}

WRITEIN_API int32_t wi_replay_stage1_raw(
    const int16_t* raw_frames,
    const int32_t* stim_mask,
    int32_t n_ticks,
    float* out_clean_frames,
    float* out_spike_counts,
    wi_stage1_bench_t* out_bench
) {
    return writein::detail::replay_stage1_raw_ex_cuda(
        raw_frames, stim_mask, WI_N_CHANNELS, n_ticks, 1,
        out_clean_frames, out_spike_counts, out_bench
    );
}

WRITEIN_API int32_t wi_replay_stage1_raw_ex(
    const int16_t* raw_frames,
    const int32_t* stim_mask,
    int32_t n_channels,
    int32_t n_ticks,
    int32_t enable_blanking,
    float* out_clean_frames,
    float* out_spike_counts,
    wi_stage1_bench_t* out_bench
) {
    return writein::detail::replay_stage1_raw_ex_cuda(
        raw_frames, stim_mask, n_channels, n_ticks, enable_blanking,
        out_clean_frames, out_spike_counts, out_bench
    );
}

WRITEIN_API int32_t wi_measure_portability_profile(
    wi_engine_handle_t* h,
    int32_t profile_ticks,
    wi_portability_profile_t* out_profile
) {
    if (!h || !out_profile) return -1;
    return writein::detail::measure_portability_profile_cuda(h->impl, profile_ticks, out_profile);
}

} // extern "C"
