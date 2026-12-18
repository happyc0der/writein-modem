#pragma once
// C ABI for Python (ctypes) and C++ evaluation harnesses.
// Zero Python runs inside the < 2.0 ms hot loop; Python calls into writein_core.dll / libwritein_core.so.

#include "types.hpp"

#ifdef __cplusplus
using writein::wi_coating_t;
using writein::wi_control_mode_t;
using writein::wi_safety_flag_t;
using writein::wi_fault_config_t;
using writein::wi_safety_config_t;
using writein::wi_engine_config_t;
using writein::wi_tick_telemetry_t;
using writein::wi_stage1_bench_t;
using writein::wi_portability_profile_t;
extern "C" {
#endif

typedef struct wi_engine_handle wi_engine_handle_t;

// ABI and compile-time configuration queries
WRITEIN_API int32_t wi_get_abi_version(void);
WRITEIN_API int32_t wi_get_compiled_n_neurons(void);

// Optional synchronization mode selector (call BEFORE wi_create; -1=auto, 0=spin, 1=yield, 2=blocking)
WRITEIN_API void wi_set_sync_mode(int32_t sync_mode);

// Lifecycle
WRITEIN_API void wi_default_config(wi_engine_config_t* out_cfg, int32_t mode, uint32_t seed);
WRITEIN_API wi_engine_handle_t* wi_create(const wi_engine_config_t* cfg);
WRITEIN_API void wi_destroy(wi_engine_handle_t* h);
WRITEIN_API void wi_reset(wi_engine_handle_t* h, uint32_t seed);

// Live runtime target & fault controls
WRITEIN_API void wi_set_target_pattern(wi_engine_handle_t* h, const float* target_modes_64);
WRITEIN_API void wi_set_target_phosphene(wi_engine_handle_t* h, const float* target_32x32);
WRITEIN_API void wi_update_faults(wi_engine_handle_t* h, const wi_fault_config_t* faults);
WRITEIN_API void wi_set_control_mode(wi_engine_handle_t* h, int32_t mode);
WRITEIN_API void wi_set_safety_margin(wi_engine_handle_t* h, float cbf_rate_ceiling_Hz, float cbf_issf_margin);

// Runtime controls: explicit PCIe Host-DMA SIL I/O timing toggle and open-loop calibration gain
WRITEIN_API void wi_set_enable_host_io_sim(wi_engine_handle_t* h, int32_t enable);
WRITEIN_API void wi_set_open_loop_gain(wi_engine_handle_t* h, float peak_uA);

// Step one 0.50 ms closed-loop tick (Plant -> Stage 1 -> Stage 2 -> Stage 3 -> Software Deadline Gate -> Plant)
WRITEIN_API int32_t wi_step_tick(wi_engine_handle_t* h, wi_tick_telemetry_t* out_tel);

// High-speed batch runner
WRITEIN_API int32_t wi_run_ticks(
    wi_engine_handle_t* h,
    int32_t n_ticks,
    wi_tick_telemetry_t* out_tel_array /* nullable */
);

// Snapshot readouts
WRITEIN_API void wi_get_phosphene_image(wi_engine_handle_t* h, float* out_32x32);
WRITEIN_API void wi_get_oracle_mode_rates(wi_engine_handle_t* h, float* out_64);
WRITEIN_API void wi_get_demixed_mode_rates(wi_engine_handle_t* h, float* out_64);
WRITEIN_API void wi_get_last_raw_frame(wi_engine_handle_t* h, int16_t* out_10x1024);
WRITEIN_API void wi_get_last_clean_frame(wi_engine_handle_t* h, float* out_10x1024);
WRITEIN_API void wi_get_last_stim_cmd(wi_engine_handle_t* h, float* out_128);
WRITEIN_API void wi_get_heat_map(wi_engine_handle_t* h, float* out_16);

// Standalone Stage-1 dataset replay (1,024 ch compatibility wrapper)
WRITEIN_API int32_t wi_replay_stage1_raw(
    const int16_t* raw_frames,
    const int32_t* stim_mask,
    int32_t n_ticks,
    float* out_clean_frames /* nullable */,
    float* out_spike_counts /* nullable */,
    wi_stage1_bench_t* out_bench
);

// Extended Stage-1 dataset replay: supports native n_channels (e.g. 24 macaque channels
// without channel tiling) and explicit enable_blanking toggle (0=subtraction only, 1=blanking enabled).
// raw_frames shape: (n_ticks * 10, n_channels) int16; stim_mask shape: (n_ticks,) int32
WRITEIN_API int32_t wi_replay_stage1_raw_ex(
    const int16_t* raw_frames,
    const int32_t* stim_mask,
    int32_t n_channels,
    int32_t n_ticks,
    int32_t enable_blanking,
    float* out_clean_frames /* nullable, shape (n_ticks*10, n_channels) */,
    float* out_spike_counts /* nullable, shape (n_ticks, n_channels) */,
    wi_stage1_bench_t* out_bench
);

// Hardware Portability & Embedded Feasibility Profiler (PCIe Host-DMA SIL I/O, active QP, working SRAM)
WRITEIN_API int32_t wi_measure_portability_profile(
    wi_engine_handle_t* h,
    int32_t profile_ticks,
    wi_portability_profile_t* out_profile
);

#ifdef __cplusplus
}
#endif
