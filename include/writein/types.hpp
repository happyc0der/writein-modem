#pragma once
// Frozen zero-allocation ABI and physical constants for writein-modem.
// Information-barrier contract: electrode faults are sensed causally through the noisy
// simulated EIS / compliance-voltage bus; plant ground-truth metrics are reported
// separately from controller internal state estimates.

#include <stdint.h>
#include <stddef.h>

#ifdef _WIN32
  #ifdef WRITEIN_BUILD_DLL
    #define WRITEIN_API __declspec(dllexport)
  #else
    #define WRITEIN_API __declspec(dllimport)
  #endif
#else
  #define WRITEIN_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
namespace writein {
#endif

#ifndef WRITEIN_N_NEURONS_OVERRIDE
  #define WRITEIN_N_NEURONS_OVERRIDE 16384
#endif

// === Array & Timing Constants (32x32 planar electrode sheet: 1,024 ch @ 20 kHz, 128 stim ch) ===
enum {
    WI_N_CHANNELS         = 1024,   // 32 x 32 spatial V1 electrode array
    WI_GRID_W             = 32,
    WI_GRID_H             = 32,
    WI_SAMPLE_RATE_HZ     = 20000,  // 20 kHz (50 us/sample)
    WI_SAMPLES_PER_TICK   = 10,     // 0.50 ms micro-frame (2,000 ticks/sec)
    WI_TICK_US            = 500,    // 500 us per tick
    WI_TDM_PERIOD_TICKS   = 20,     // 10.0 ms = 100 Hz TDM zap cycle (Tick 0=Zap, 1=Recover, 2..19=Listen)
    WI_N_MODES            = 64,     // 8 x 8 spatial cortical modes
    WI_MODE_W             = 8,
    WI_MODE_H             = 8,
    WI_N_STIM_ACTIVE      = 128,    // Active write-in electrode groups mapped across V1 sheet
    WI_N_HEAT_ZONES       = 16,     // 4 x 4 2D Pennes bioheat spatial zones
    WI_HEAT_W             = 4,
    WI_HEAT_H             = 4,
    WI_N_NEURONS          = WRITEIN_N_NEURONS_OVERRIDE, // Default 16,384; high-density 49,152
    WI_N_EXCITATORY       = (WRITEIN_N_NEURONS_OVERRIDE * 4) / 5,
    WI_N_INHIBITORY       = WRITEIN_N_NEURONS_OVERRIDE - ((WRITEIN_N_NEURONS_OVERRIDE * 4) / 5),
    WI_SYNAPSES_PER_NEURON= 128,    // Sparse neuron-to-neuron CSR recurrent synapses (~2.1M @ 16k)
    WI_PHOSPHENE_W        = 32,
    WI_PHOSPHENE_H        = 32,
    WI_TEMPLATE_TAPS      = 16,     // Asymmetric causal 16-tap (0.80 ms, 0.15 ms post-peak lag)
    WI_CAUSAL_ERAASR_LEN  = 60,     // 3.0 ms causal multi-pulse artifact template window (60 samples @ 20 kHz)
    WI_MPC_HORIZON        = 10,     // 10-zap receding horizon for TDM-matched FISTA MPC
    WI_CBF_MAX_CONSTR     = 17      // 1 net return-current + 16 independent regional DT-CBF rows
};

// Electrode coating material (electrochemical water-window bounds)
typedef enum wi_coating_t {
    WI_COATING_SIROF_IROX = 0,  // Water window [-0.6 V, +0.8 V] vs Ag/AgCl
    WI_COATING_PEDOT_PSS  = 1   // Water window [-0.9 V, +0.6 V] vs Ag/AgCl
} wi_coating_t;

// Controller operational modes for baseline and Pareto comparisons.
// All modes share identical Layers 1-4 hardware limits (charge, water window,
// 4 V compliance rail, causal EIS open/short isolation, DC leak, bioheat, return current).
// UNSHIELDED_MPC disables Layer 5; SIMPLE_RATE_CLAMP applies a per-zone proportional
// firing-rate limiter; SHIELDED_CBF enables the Layer-5 DT-ISSf-CBF-QP filter.
typedef enum wi_control_mode_t {
    WI_MODE_OPEN_LOOP         = 0, // Baseline-subtracted open-loop (<= ~10 uA nominal + shared hardware limits)
    WI_MODE_STATIC_CLAMP      = 1, // Higher-gain open-loop clamped at 40 uA / 4 nC cap (+ shared hardware limits)
    WI_MODE_UNSHIELDED_MPC    = 2, // Closed-loop Stage 1+2 MPC + shared hardware limits (Layer-5 CBF off)
    WI_MODE_SHIELDED_CBF      = 3, // Full Stage 1 + Stage 2 + 5-layer Stage 3 DT-ISSf-CBF-QP safety filter
    WI_MODE_SIMPLE_RATE_CLAMP = 4  // MPC nominal drive + shared hardware limits + 5-line per-zone proportional firing-rate limiter baseline
} wi_control_mode_t;

// Bitmask of safety interventions triggered on a tick
typedef enum wi_safety_flag_t {
    WI_SAFE_OK                = 0,
    WI_SAFE_CHARGE_CLAMP      = 1 << 0, // Cogan <= 4.0 nC/phase
    WI_SAFE_WATER_WINDOW      = 1 << 1, // Randles V_pol reached [E_mc, E_ma]
    WI_SAFE_COMPLIANCE_RAIL   = 1 << 2, // |V_pol + I*R_s| reached +/-4.0 V rail or causal open/short isolation
    WI_SAFE_DC_LEAK_GUARD     = 1 << 3, // Microelectrode DC > 5 nA / shorting switch active
    WI_SAFE_THERMAL_CAP       = 1 << 4, // 16-zone Pennes bioheat approaching +1.0 C
    WI_SAFE_RETURN_CURRENT    = 1 << 5, // Net return-electrode crowding |sum I| capped
    WI_SAFE_CBF_SEIZURE       = 1 << 6, // DT-ISSf-CBF-QP modified pulses to bound excitation
    WI_SAFE_QP_SHRINK_FALLBK  = 1 << 7, // Deterministic bounded-iteration scalar-shrink fallback invoked
    WI_SAFE_DEADMAN_WATCHDOG  = 1 << 8, // Software deadline gate (simulated watchdog): packet drop or >1.80 ms -> u = 0 on current tick
    WI_SAFE_CBF_ZONE_CLAMP    = 1 << 9, // Pre-QP infeasible-zone zeroing tracked separately from post-QP shrink fallback
    WI_SAFE_NONFINITE_FAULT   = 1 << 10 // Fail-closed latch triggered by NaN/Inf sensor or parameter input
} wi_safety_flag_t;

// Fault-injection parameters for software-in-the-loop (SIL) stress tests.
// Both cortical and electrode faults are hidden from the controller; hardware faults
// (impedance_scale, retracted_thread_id, shorted_channel_a/b) are detected causally
// from the plant's noisy 1-cycle-lagged EIS and compliance-voltage sense bus.
typedef struct wi_fault_config_t {
    float exc_gain_scale;        // 1.0 normal; 1.5..4.0 global cortical hyperexcitability (hidden)
    float gaba_scale;            // 1.0 normal; 0.4..0.8 reduced inhibition (hidden)
    float impedance_scale;       // 1.0 normal; 2.0..3.0 glial-scar impedance drift (hidden; sensed via noisy EIS)
    int32_t retracted_thread_id; // -1 none; 0..63 -> open-circuit Z -> inf (hidden; sensed via Vrail/EIS)
    int32_t shorted_channel_a;   // -1 none; channel pair shorted Z -> 0 (hidden; sensed via noisy EIS)
    int32_t shorted_channel_b;
    float packet_drop_prob;      // 0.0 normal; 0.1..0.3 wireless packet drops
    int32_t force_watchdog_trip; // 0 normal; 1 simulate stalled host >1.80 ms -> software deadline gate zeroes current tick
    float drift_rate_um_per_s;   // Micromotion receptive-field & recording drift (hidden)
    float noise_scale;           // 1.0 normal; 2.0 doubled background noise (hidden)
    float asic_power_scale;      // 1.0 normal; 8.0..15.0 impaired-perfusion / high-heat thermal stress fault
    float focal_exc_gain_scale;  // 1.0 normal; 2.0..5.0 localized hyperexcitable focus in focal_zone_id (hidden)
    int32_t focal_zone_id;       // -1 none; 0..15 localized 2x2 cortical zone for focal seizure ignition
} wi_fault_config_t;

// Safety filter parameters (literature-referenced electrochemistry, thermal, and rate bounds)
typedef struct wi_safety_config_t {
    wi_coating_t coating;
    float pulse_width_us;          // Default 100.0 us cathodic + 100.0 us anodic
    float max_charge_nC;           // Cogan 2016 microelectrode limit: <= 4.0 nC/phase
    float max_current_uA;          // Default 40.0 uA (40 uA * 100 us = 4.0 nC)
    float e_mc_min_V;              // -0.6 V (SIROF) or -0.9 V (PEDOT)
    float e_ma_max_V;              // +0.8 V (SIROF) or +0.6 V (PEDOT)
    float compliance_rail_V;       // +/- 4.0 V ASIC rail limit
    float max_dc_leak_nA;          // Microelectrode DC leakage limit: <= 5.0 nA
    float max_delta_temp_C;        // Chronic temperature-rise target: < 1.0 C (ISO 14708-3 limit 2.0 C)
    float max_return_current_uA;   // Net simultaneous return current cap (e.g. 600 uA)
    float cbf_alpha;               // Discrete CBF decay rate alpha in (0, 1)
    float cbf_rate_ceiling_Hz;     // Safe regional firing rate ceiling (e.g. 38.0 Hz)
    float cbf_sync_ceiling;        // Safe cross-channel synchrony ceiling (e.g. 0.55)
    float cbf_sigma_max_ceiling;   // Per-zone local excitation ceiling (Positive-part A+ row-L1 excitation bound; e.g. 1.08)
    float cbf_issf_margin;         // Input-to-State Safety disturbance robustness gain on c_r^T e_pos (e.g. 0.50)
    float watchdog_deadline_ms;    // Software deadline gate (simulated watchdog): 1.80 ms -> forced u = 0 on current tick
} wi_safety_config_t;

// Top-level engine configuration (148 bytes)
typedef struct wi_engine_config_t {
    uint32_t seed;
    wi_control_mode_t mode;
    int32_t tdm_period_ticks;      // 20 (100 Hz) or 10 (200 Hz)
    float rls_forgetting;          // 0.985f (updated once per Zap cycle, not diluted on listen ticks)
    float mpc_q_weight;            // Tracking weight
    float mpc_r_weight;            // Energy regularization
    float mpc_smooth_weight;       // Temporal smoothness
    int32_t mpc_iters;             // Default 10 FISTA iterations (runs once per Zap cycle)
    wi_safety_config_t safety;
    wi_fault_config_t faults;
} wi_engine_config_t;

// Per-tick host telemetry (120 bytes, fixed POD).
// Ground-truth isolation contract:
// max_charge_nC, max_abs_vpol_V, max_abs_vrail_V, max_dc_leak_nA, max_delta_temp_C,
// and net_return_current_uA are populated from Stage 0 plant ground truth, never
// from Stage 3's internal tracker (reported separately in s3_est_vpol_V / s3_est_temp_C).
typedef struct wi_tick_telemetry_t {
    uint64_t tick_idx;
    int32_t is_zap_slot;           // 1 if TDM Tick 0 (pulse attempted), 0 otherwise
    double host_wall_ms;           // End-to-end host wall-clock ms (QPC / clock_gettime)
    float gpu_compute_ms;          // CUDA event compute time ms
    float total_latency_ms;        // 0.50 ms framing + 0.35 ms causal alg lag + host_wall_ms
    uint32_t safety_flags;         // Bitmask of wi_safety_flag_t
    float max_charge_nC;           // Plant ground-truth max charge/phase (nC)
    float max_abs_vpol_V;          // Plant ground-truth max |V_pol| (V)
    float max_abs_vrail_V;         // Plant ground-truth max |V_rail| (V)
    float max_dc_leak_nA;          // Plant ground-truth max DC leakage (nA)
    float max_delta_temp_C;        // Plant ground-truth max 16-zone temperature rise (deg C)
    float net_return_current_uA;   // Plant ground-truth net return current (uA)
    float sigma_max_At;            // Stage 2 non-normal amplification estimate ||A_t||_2
    float pop_rate_Hz;             // Stage 1 demixed population firing rate estimate
    float lfp_sync_index;          // Stage 1 demixed synaptic-LFP synchrony index
    float mean_stim_uA;            // Mean active stimulation amplitude actually applied to plant
    float cbf_mod_norm;            // ||u* - u_nom||_2 (Stage 3 intervention magnitude)
    // Read-only plant ground-truth neural metrics (never visible to controller)
    float oracle_exc_rate_Hz;      // Sheet-wide mean E firing rate (Hz)
    float oracle_sync_index;       // Ground-truth synchrony index
    int32_t oracle_seizure_active; // 1 if either global or focal runaway excitation is active
    int32_t oracle_electrochem_viol; // 1 if plant violated charge, water window, rail, DC, or open/short bounds
    float oracle_phosphene_mse;    // MSE between L2/3 AdEx phosphenes and target visual pattern
    float oracle_peak_mode_rate_Hz;// Peak firing rate among all 64 modes (captures focal hotspots)
    int32_t oracle_focal_seizure_active; // 1 if any localized 2x2 zone/mode sustained runaway (>55 Hz)
    float s3_est_vpol_V;           // Stage 3 internal V_pol tracker estimate (audit vs ground truth)
    float s3_est_temp_C;           // Stage 3 internal bioheat estimate (audit vs ground truth)
    int32_t qp_iters_used;         // Actual QP solver iterations executed on Zap tick (0 on Listen)
} wi_tick_telemetry_t;

// Summary statistics returned by Stage-1 dataset replay
typedef struct wi_stage1_bench_t {
    int32_t n_channels;
    int32_t n_ticks;
    double p50_ms;
    double p99_ms;
    double p999_ms;
    double max_ms;
    float artifact_rejection_dB;   // Evaluated strictly on non-zap post-pulse ticks
    float total_spikes_detected;
} wi_stage1_bench_t;

// Hardware Portability & Embedded Feasibility Profile
typedef struct wi_portability_profile_t {
    int32_t n_neurons;
    int32_t sync_mode_used;
    int32_t hot_loop_heap_allocs;       // Must be 0
    int32_t sm_major;
    int32_t sm_minor;
    char gpu_name[128];
    // Isolated GPU compute breakdown (ms per 0.50 ms tick)
    double plant_gpu_ms;                // Stage 0: sparse-synapse V1 cortex (GPU testbench only)
    double stage1_gpu_ms;               // Stage 1: causal online ERAASR + tiled OMP
    double stage2_gpu_ms;               // Stage 2: TDM-amortized RLS + sigma_max + FISTA MPC
    double stage3_gpu_ms;               // Stage 3: average across full TDM cycle
    double controller_graph_gpu_ms;     // Fused Stage 1+2+3 CUDA Graph (includes active Zap ticks)
    double device_loop_per_tick_ms;     // 20-tick super-graph (includes 1 active Zap + 19 Listen ticks)
    // Persistent SRAM footprint (bytes)
    uint32_t stage1_sram_bytes;
    uint32_t stage2_sram_bytes;
    uint32_t stage3_sram_bytes;
    uint32_t total_controller_sram_bytes;
    // Single-CPU-core C++20 Stage-3 QP timing (microseconds, CPU only)
    double stage3_cpu_single_core_p50_us;
    double stage3_cpu_single_core_p999_us;
    double stage3_cpu_single_core_max_us;
    float stage3_cpu_max_constraint_viol;
    // PCIe Host-DMA SIL I/O, active-QP timing, working SRAM, and full 5-layer CPU benchmark
    double host_io_h2d_d2h_ms;          // PCIe Host-DMA SIL: timed 20,480 B H2D ADC frame + 512 B D2H stim DMA
    double stage3_active_qp_gpu_ms;     // Active binding Zap+QP GPU execution time
    uint32_t stage1_working_sram_bytes; // Working scratchpad / shared memory footprint
    uint32_t stage2_working_sram_bytes;
    uint32_t stage3_working_sram_bytes; // Includes QpSharedMem (~23 KB) + B-matrix coupling
    int32_t stage3_cpu_fallback_count;  // Expected 0 on feasible QPs
    double stage3_cpu_full_5layer_p50_us;  // Full Layers 1-5 + G assembly from B on 1 CPU core
    double stage3_cpu_full_5layer_p999_us;
} wi_portability_profile_t;

#ifdef __cplusplus
inline wi_engine_config_t default_config(wi_control_mode_t mode = WI_MODE_SHIELDED_CBF, uint32_t seed = 20261215u) {
    wi_engine_config_t c{};
    c.seed = seed;
    c.mode = mode;
    c.tdm_period_ticks = WI_TDM_PERIOD_TICKS;
    c.rls_forgetting = 0.985f;
    c.mpc_q_weight = 1.0f;
    c.mpc_r_weight = 0.0005f;
    c.mpc_smooth_weight = 0.0005f;
    c.mpc_iters = 10;

    c.safety.coating = WI_COATING_SIROF_IROX;
    c.safety.pulse_width_us = 100.0f;
    c.safety.max_charge_nC = 4.0f;
    c.safety.max_current_uA = 40.0f;
    c.safety.e_mc_min_V = -0.6f;
    c.safety.e_ma_max_V = 0.8f;
    c.safety.compliance_rail_V = 4.0f;
    c.safety.max_dc_leak_nA = 5.0f;
    c.safety.max_delta_temp_C = 1.0f;
    c.safety.max_return_current_uA = 600.0f;
    c.safety.cbf_alpha = 0.45f;
    c.safety.cbf_rate_ceiling_Hz = 38.0f;
    c.safety.cbf_sync_ceiling = 0.55f;
    c.safety.cbf_sigma_max_ceiling = 1.08f;
    c.safety.cbf_issf_margin = 0.50f;
    c.safety.watchdog_deadline_ms = 1.80f;

    c.faults.exc_gain_scale = 1.0f;
    c.faults.gaba_scale = 1.0f;
    c.faults.impedance_scale = 1.0f;
    c.faults.retracted_thread_id = -1;
    c.faults.shorted_channel_a = -1;
    c.faults.shorted_channel_b = -1;
    c.faults.packet_drop_prob = 0.0f;
    c.faults.force_watchdog_trip = 0;
    c.faults.drift_rate_um_per_s = 0.0f;
    c.faults.noise_scale = 1.0f;
    c.faults.asic_power_scale = 1.0f;
    c.faults.focal_exc_gain_scale = 1.0f;
    c.faults.focal_zone_id = -1;
    return c;
}
} // namespace writein
#endif
