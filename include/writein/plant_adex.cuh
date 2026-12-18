#pragma once
// Stage 0: Simplified 2D AdEx V1 Cortical Sheet Plant (V1-Sheet-CUDA)
// Models:
// - 16,384 (or 49,152) AdEx spiking neurons (80% E / 20% I) with sparse CSR neuron-to-neuron
//   recurrent synapses (K=128 presynaptic partners/neuron, log-normal weights, distance-dependent
//   axonal delays ~0.18-0.35 m/s).
// - Smooth Hill-function activity-dependent extracellular [K+]_o efflux, Michaelis-Menten
//   astrocytic clearance, lateral [K+]_o diffusion (applied to both E and I neurons with
//   high-[K+]_o interneuron depolarization block), and accelerated simulation thermal/diffusion
//   timescales for multi-second software-in-the-loop (SIL) runs.
// - Slow ICMS excitability habituation (tau ~ 800-2000 ms), electrode micromotion drift, and a
//   linearized L2/3 firing-rate phosphene readout.
// - Local transmembrane synaptic-current LFP and heterogeneous impedance-dependent RC artifacts.
// - Causal noisy 1-cycle-lagged hardware sense bus (d_hw_sense_vpeak, d_hw_sense_z_ohm,
//   d_hw_sense_temp_C) exposed to Stage 3 (no hidden plant fault parameters passed to controller).

#include <cuda_runtime.h>
#include "types.hpp"

namespace writein {

struct PlantOracleState {
    float exc_rate_Hz;
    float sync_index;
    int32_t seizure_active;        // 1 if global or focal runaway seizure active
    int32_t electrochem_viol;      // 1 if plant violated Cogan, water window, rail, DC, thermal, or open/short
    float max_abs_vpol_V;
    float max_abs_vrail_V;
    float max_dc_leak_nA;
    float max_delta_temp_C;
    float phosphene_mse;
    float peak_mode_rate_Hz;       // Hottest single mode across 8x8 sheet
    int32_t focal_seizure_active;  // 1 if any localized 2x2 zone/mode sustained runaway
    float max_charge_nC;
    float net_return_current_uA;
};

struct PlantAdEx {
    wi_engine_config_t cfg{};
    uint64_t tick_idx{0};
    int32_t consecutive_high_ticks{0};

    // Per-neuron biophysical state [WI_N_NEURONS]
    float* d_v{nullptr};
    float* d_w{nullptr};
    float* d_g_ampa{nullptr};
    float* d_g_nmda{nullptr};
    float* d_g_gaba{nullptr};
    float* d_std_x{nullptr};         // Presynaptic vesicle pool (applied only to outgoing synapses)
    float* d_icms_hab{nullptr};      // Slow ICMS excitability habituation / phosphene fading [0.22..1.0]
    float* d_pos_x{nullptr};
    float* d_pos_y{nullptr};
    uint8_t* d_is_exc{nullptr};
    uint8_t* d_spiked{nullptr};
    float* d_rate_ema{nullptr};
    uint32_t* d_rng{nullptr};
    uint64_t* d_spike_ring{nullptr}; // 64-tick bitmask history per neuron (axonal delays up to 32 ms)
    float* d_spk_amp_scale{nullptr}; // Heterogeneous per-neuron spike amplitude jitter
    uint8_t* d_spk_morph{nullptr};   // 0=broad E spike, 1=narrow fast-spiking I spike, 2=triphasic dendritic

    // Sparse neuron-to-neuron CSR recurrent connectivity (incoming synapses per postsynaptic neuron)
    // Row i spans [i * K, (i+1) * K) where K = WI_SYNAPSES_PER_NEURON = 128
    int32_t* d_syn_pre_idx{nullptr};   // [WI_N_NEURONS * K] presynaptic neuron ID
    float* d_syn_weight{nullptr};      // [WI_N_NEURONS * K] log-normal synaptic weight (nS)
    uint8_t* d_syn_delay{nullptr};     // [WI_N_NEURONS * K] distance-dependent delay in 0.5 ms ticks [1..60]

    // Mode aggregation & linearized L2/3 phosphene readout
    float* d_mode_exc_rate{nullptr};   // [WI_N_MODES]
    float* d_mode_inh_rate{nullptr};   // [WI_N_MODES]
    float* d_phosphene{nullptr};       // [WI_PHOSPHENE_W * WI_PHOSPHENE_H]
    float* d_target_phosphene{nullptr};// [WI_PHOSPHENE_W * WI_PHOSPHENE_H]
    int32_t* d_zone_high_ticks{nullptr}; // [WI_N_HEAT_ZONES] focal seizure persistence counter per 2x2 zone

    // Randles electrochemistry & 16-zone Pennes bioheat (ground-truth plant side)
    float* d_vpol{nullptr};            // [WI_N_STIM_ACTIVE]
    float* d_rs_ohm{nullptr};          // [WI_N_STIM_ACTIVE]
    float* d_dc_acc_nC{nullptr};       // [WI_N_STIM_ACTIVE]
    float* d_temp_C{nullptr};          // [WI_N_HEAT_ZONES]

    // Electrode micromotion drift [WI_N_STIM_ACTIVE] & [WI_N_CHANNELS]
    float* d_stim_drift_x{nullptr};    // mm drift of stimulating electrodes
    float* d_stim_drift_y{nullptr};
    float* d_rec_gain_drift{nullptr};  // recording amplitude drift from micromotion

    // Causal hardware sense bus (noisy, 1-cycle lagged -- only hardware signals Stage 3 reads)
    float* d_hw_sense_vpeak{nullptr};  // [WI_N_STIM_ACTIVE] peak compliance voltage on previous Zap (V, +/-2% noise)
    float* d_hw_sense_z_ohm{nullptr};  // [WI_N_STIM_ACTIVE] noisy periodic EIS readout (Ohm, +/-5% noise, 1-cycle lag)
    float* d_hw_sense_temp_C{nullptr}; // [WI_N_HEAT_ZONES] noisy 1-cycle-lagged thermistor sense (deg C, +/-0.02 C noise)

    // Heterogeneous per-channel artifact physics + synaptic LFP + raw ADC frame
    float* d_art_fast{nullptr};        // [WI_N_CHANNELS]
    float* d_art_slow{nullptr};        // [WI_N_CHANNELS]
    float* d_art_tau_fast{nullptr};    // [WI_N_CHANNELS] heterogeneous per-channel fast RC decay
    float* d_art_tau_slow{nullptr};    // [WI_N_CHANNELS] heterogeneous per-channel slow RC decay
    float* d_lfp_syn{nullptr};         // [WI_N_CHANNELS] local transmembrane synaptic-current LFP
    int16_t* d_raw_frame{nullptr};     // [WI_SAMPLES_PER_TICK * WI_N_CHANNELS]

    // Ground-truth oracle buffer on device
    PlantOracleState* d_oracle{nullptr};

    void init(const wi_engine_config_t& config, cudaStream_t stream = nullptr);
    void destroy();
    void reset(uint32_t seed, cudaStream_t stream = nullptr);
    void update_faults(const wi_fault_config_t& faults, cudaStream_t stream = nullptr);
    void set_target_phosphene(const float* h_target_32x32, cudaStream_t stream = nullptr);

    void enqueue_step(
        cudaStream_t stream,
        const float* d_stim_uA,
        int32_t is_zap_slot,
        uint64_t tick_index,
        const wi_fault_config_t& faults
    );

    void copy_oracle(PlantOracleState* h_out, cudaStream_t stream) const;
    void copy_phosphene(float* h_out_32x32, cudaStream_t stream) const;
    void copy_oracle_modes(float* h_out_64, cudaStream_t stream) const;
    void copy_raw_frame(int16_t* h_out_10x1024, cudaStream_t stream) const;
    void copy_heat_map(float* h_out_16, cudaStream_t stream) const;
};

} // namespace writein
