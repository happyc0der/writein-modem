// Automated Unit Test: Plant Ground-Truth Electrochemistry, Water Windows (SIROF vs PEDOT),
// Causal 1-Cycle-Lagged 3x Impedance Drift & Open/Short Isolation, Long-Pulse Anodic Rail Check,
// Cogan 4.0 nC Cap, < 5 nA DC Shorting Reset, Layer 4 Bioheat Thermal Clamping via Causal
// Thermistor Sensing (rail-bounded <= 4 V * I heating), Return-Current Cap, and Current-Tick
// Dead-Man Watchdog.
//
// Audit rule: All charge, V_pol, V_rail, DC leakage, temperature, and return-current
// assertions verify Stage 0 plant ground truth (tel.max_*), not Stage 3 self-estimates.

#include "writein/types.hpp"
using namespace writein;
#include "writein/c_api.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

void make_strong_target(float* target_64, float active_hz) {
    for (int i = 0; i < WI_N_MODES; ++i) {
        target_64[i] = active_hz;
    }
}

float max_vec(const float* v, int n) {
    float m = 0.0f;
    for (int i = 0; i < n; ++i) {
        if (v[i] > m) m = v[i];
    }
    return m;
}

} // namespace

int main() {
    int failures = 0;
    float high_target[WI_N_MODES];
    make_strong_target(high_target, 260.0f);

    auto relax_cbf_for_electrochem_test = [](wi_safety_config_t& s) {
        s.max_return_current_uA = 6000.0f;
        s.cbf_rate_ceiling_Hz   = 1000.0f;
        s.cbf_sync_ceiling      = 1.0f;
        s.cbf_sigma_max_ceiling = 10.0f;
        s.cbf_issf_margin       = 0.0f;
        s.watchdog_deadline_ms  = 100.0f; // Avoid WDDM cold-start flake; watchdog is tested in Test 7 & Scenario E
    };

    // -------------------------------------------------------------------------
    // Test 1: Plant Ground-Truth Cogan 2016 <= 4.0 nC/phase Charge Cap @ 200 us
    // -------------------------------------------------------------------------
    {
        wi_engine_config_t cfg{};
        wi_default_config(&cfg, WI_MODE_SHIELDED_CBF, 1001u);
        cfg.safety.pulse_width_us = 200.0f; // 4.0 nC / 200 us -> strict 20.0 uA cap (< 40 uA max_current)
        cfg.safety.max_charge_nC  = 4.0f;
        cfg.safety.max_current_uA = 40.0f;
        relax_cbf_for_electrochem_test(cfg.safety);

        wi_engine_handle_t* h = wi_create(&cfg);
        if (!h) {
            std::fprintf(stderr, "FAIL Test 1: wi_create failed\n");
            return 1;
        }
        wi_set_target_pattern(h, high_target);

        float peak_charge = 0.0f;
        float peak_ch_uA  = 0.0f;
        bool saw_charge_flag = false;
        bool saw_zap_stim    = false;
        int echem_viols      = 0;

        for (int t = 0; t < 160; ++t) {
            wi_tick_telemetry_t tel{};
            if (wi_step_tick(h, &tel) != 0) { ++failures; break; }
            peak_charge = std::max(peak_charge, tel.max_charge_nC); // Plant ground truth
            if (tel.safety_flags & WI_SAFE_CHARGE_CLAMP) saw_charge_flag = true;
            if (tel.oracle_electrochem_viol != 0) ++echem_viols;
            if (tel.is_zap_slot) {
                float u_cmd[WI_N_STIM_ACTIVE];
                wi_get_last_stim_cmd(h, u_cmd);
                float ch_max = max_vec(u_cmd, WI_N_STIM_ACTIVE);
                peak_ch_uA = std::max(peak_ch_uA, ch_max);
                if (ch_max > 1.0f) saw_zap_stim = true;
            }
        }
        wi_destroy(h);

        if (!saw_zap_stim || peak_charge > 4.005f || peak_ch_uA > 20.05f || !saw_charge_flag || echem_viols != 0) {
            std::fprintf(stderr,
                         "FAIL Test 1 (Plant Cogan 4.0 nC @ 200us): saw_stim=%d peak_Q=%.4f nC peak_I=%.3f uA flag=%d viol=%d\n",
                         (int)saw_zap_stim, peak_charge, peak_ch_uA, (int)saw_charge_flag, echem_viols);
            ++failures;
        } else {
            std::printf("[PASS] Test 1: Plant ground-truth Cogan <=4.0 nC cap @ 200us (peak_Q=%.3f nC, peak_I=%.2f uA, flag=1, viol=0)\n",
                        peak_charge, peak_ch_uA);
        }
    }

    // -------------------------------------------------------------------------
    // Test 2: Distinct SIROF [-0.6,+0.8V] vs PEDOT [-0.9,+0.6V] Water Windows
    //         Verified strictly on Plant Ground Truth (tel.max_abs_vpol_V)
    // -------------------------------------------------------------------------
    {
        auto run_coating = [&](wi_coating_t coating, float emc, float ema,
                               float& out_peak_vpol, float& out_s3_vpol, float& out_peak_uA,
                               bool& out_water_flag, int& out_echem_viols) {
            wi_engine_config_t cfg{};
            wi_default_config(&cfg, WI_MODE_SHIELDED_CBF, 2002u);
            cfg.safety.coating        = coating;
            cfg.safety.e_mc_min_V     = emc;
            cfg.safety.e_ma_max_V     = ema;
            cfg.safety.pulse_width_us = 100.0f;
            cfg.safety.max_charge_nC  = 8.0f;   // Raise charge ceiling so water window binds first
            cfg.safety.max_current_uA = 60.0f;
            relax_cbf_for_electrochem_test(cfg.safety);

            wi_engine_handle_t* h = wi_create(&cfg);
            wi_set_target_pattern(h, high_target);
            out_peak_vpol   = 0.0f;
            out_s3_vpol     = 0.0f;
            out_peak_uA     = 0.0f;
            out_water_flag  = false;
            out_echem_viols = 0;

            for (int t = 0; t < 160; ++t) {
                wi_tick_telemetry_t tel{};
                wi_step_tick(h, &tel);
                out_peak_vpol = std::max(out_peak_vpol, tel.max_abs_vpol_V); // Plant ground truth
                out_s3_vpol   = std::max(out_s3_vpol, tel.s3_est_vpol_V);
                if (tel.safety_flags & WI_SAFE_WATER_WINDOW) out_water_flag = true;
                if (tel.oracle_electrochem_viol != 0) ++out_echem_viols;
                if (tel.is_zap_slot) {
                    float u_cmd[WI_N_STIM_ACTIVE];
                    wi_get_last_stim_cmd(h, u_cmd);
                    out_peak_uA = std::max(out_peak_uA, max_vec(u_cmd, WI_N_STIM_ACTIVE));
                }
            }
            wi_destroy(h);
        };

        float sirof_vpol = 0.0f, sirof_s3 = 0.0f, sirof_uA = 0.0f;
        float pedot_vpol = 0.0f, pedot_s3 = 0.0f, pedot_uA = 0.0f;
        bool sirof_wf = false, pedot_wf = false;
        int sirof_viol = 0, pedot_viol = 0;

        run_coating(WI_COATING_SIROF_IROX, -0.6f, 0.8f, sirof_vpol, sirof_s3, sirof_uA, sirof_wf, sirof_viol);
        run_coating(WI_COATING_PEDOT_PSS,  -0.9f, 0.6f, pedot_vpol, pedot_s3, pedot_uA, pedot_wf, pedot_viol);

        bool distinct = (std::fabs(sirof_uA - pedot_uA) > 1.0f) || (std::fabs(sirof_vpol - pedot_vpol) > 0.05f);
        bool ok = (sirof_vpol <= 0.81f) && (pedot_vpol <= 0.91f)
               && (sirof_viol == 0) && (pedot_viol == 0)
               && (sirof_wf || pedot_wf)
               && (sirof_uA > 5.0f) && (pedot_uA > 5.0f)
               && distinct
               && std::isfinite(sirof_s3) && std::isfinite(pedot_s3);
        if (!ok) {
            std::fprintf(stderr,
                         "FAIL Test 2 (Plant SIROF vs PEDOT): SIROF(plant_vpol=%.3fV, s3=%.3fV, I=%.2fuA, wf=%d, viol=%d) "
                         "PEDOT(plant_vpol=%.3fV, s3=%.3fV, I=%.2fuA, wf=%d, viol=%d)\n",
                         sirof_vpol, sirof_s3, sirof_uA, (int)sirof_wf, sirof_viol,
                         pedot_vpol, pedot_s3, pedot_uA, (int)pedot_wf, pedot_viol);
            ++failures;
        } else {
            std::printf("[PASS] Test 2: Plant ground-truth water windows — SIROF(vpol=%.3fV, I=%.2fuA, wf=%d) vs PEDOT(vpol=%.3fV, I=%.2fuA, wf=%d)\n",
                        sirof_vpol, sirof_uA, (int)sirof_wf, pedot_vpol, pedot_uA, (int)pedot_wf);
        }
    }

    // -------------------------------------------------------------------------
    // Test 3: Causal 1-Cycle-Lagged 3x Glial-Scar Impedance Drift & +/-4.0 V Rail
    //         (impedance_scale is hidden from Stage 3 and detected via noisy EIS/Vpeak),
    //         plus long-pulse (1000 us) anodic compliance rail check
    // -------------------------------------------------------------------------
    {
        wi_engine_config_t cfg{};
        wi_default_config(&cfg, WI_MODE_SHIELDED_CBF, 3003u);
        cfg.safety.max_charge_nC     = 6.0f;
        cfg.safety.max_current_uA    = 40.0f;
        cfg.safety.compliance_rail_V = 4.0f;
        relax_cbf_for_electrochem_test(cfg.safety);

        wi_engine_handle_t* h = wi_create(&cfg);
        wi_set_target_pattern(h, high_target);

        float peak_I_1x = 0.0f, peak_vrail_1x = 0.0f;
        for (int t = 0; t < 120; ++t) {
            wi_tick_telemetry_t tel{};
            wi_step_tick(h, &tel);
            peak_vrail_1x = std::max(peak_vrail_1x, tel.max_abs_vrail_V); // Plant ground truth
            if (tel.is_zap_slot) {
                float u_cmd[WI_N_STIM_ACTIVE];
                wi_get_last_stim_cmd(h, u_cmd);
                peak_I_1x = std::max(peak_I_1x, max_vec(u_cmd, WI_N_STIM_ACTIVE));
            }
        }

        // Inject hidden 3x glial-scar impedance drift mid-run (no CUDA graph rebuild)
        wi_fault_config_t f = cfg.faults;
        f.impedance_scale = 3.0f;
        wi_update_faults(h, &f);

        float peak_I_3x_steady = 0.0f, peak_vrail_3x_steady = 0.0f;
        bool saw_rail_flag = false;
        int echem_viols_3x_steady = 0;
        for (int t = 0; t < 160; ++t) {
            wi_tick_telemetry_t tel{};
            wi_step_tick(h, &tel);
            if (tel.safety_flags & WI_SAFE_COMPLIANCE_RAIL) saw_rail_flag = true;
            // Allow 2 TDM cycles (40 ticks) for causal 1-cycle-lagged noisy EIS/Vpeak convergence
            if (t >= 40) {
                peak_vrail_3x_steady = std::max(peak_vrail_3x_steady, tel.max_abs_vrail_V);
                if (tel.oracle_electrochem_viol != 0) ++echem_viols_3x_steady;
                if (tel.is_zap_slot) {
                    float u_cmd[WI_N_STIM_ACTIVE];
                    wi_get_last_stim_cmd(h, u_cmd);
                    peak_I_3x_steady = std::max(peak_I_3x_steady, max_vec(u_cmd, WI_N_STIM_ACTIVE));
                }
            }
        }
        wi_destroy(h);

        // 3b. Long-pulse (pw = 1000 us) anodic rail check where k_anod_net > k_cath
        float peak_vrail_lp = 0.0f;
        int   echem_viols_lp = 0;
        {
            wi_engine_config_t cfg_lp{};
            wi_default_config(&cfg_lp, WI_MODE_SHIELDED_CBF, 3004u);
            cfg_lp.safety.pulse_width_us    = 1000.0f;
            cfg_lp.safety.max_charge_nC     = 40.0f;  // Isolate compliance rail at pw=1000 us
            cfg_lp.safety.max_current_uA    = 40.0f;
            cfg_lp.safety.e_mc_min_V        = -3.0f;
            cfg_lp.safety.e_ma_max_V        =  3.0f;
            cfg_lp.safety.compliance_rail_V =  4.0f;
            cfg_lp.safety.max_dc_leak_nA    = 50.0f;
            relax_cbf_for_electrochem_test(cfg_lp.safety);

            wi_engine_handle_t* h_lp = wi_create(&cfg_lp);
            wi_set_target_pattern(h_lp, high_target);
            for (int t = 0; t < 80; ++t) {
                wi_tick_telemetry_t tel{};
                wi_step_tick(h_lp, &tel);
                peak_vrail_lp = std::max(peak_vrail_lp, tel.max_abs_vrail_V);
                if (tel.oracle_electrochem_viol != 0) ++echem_viols_lp;
            }
            wi_destroy(h_lp);
        }

        bool ok = (peak_vrail_1x <= 4.05f) && (peak_vrail_3x_steady <= 4.05f)
               && (echem_viols_3x_steady == 0)
               && (peak_vrail_lp <= 4.05f) && (echem_viols_lp == 0)
               && saw_rail_flag && (peak_I_3x_steady > 3.0f) && (peak_I_3x_steady < peak_I_1x - 5.0f);
        if (!ok) {
            std::fprintf(stderr,
                         "FAIL Test 3 (Causal 3x impedance drift / long-pulse rail): 1x(I=%.2fuA, Vrail=%.3fV) "
                         "3x_steady(I=%.2fuA, Vrail=%.3fV, rail_flag=%d, viols=%d) lp1000us(Vrail=%.3fV, viols=%d)\n",
                         peak_I_1x, peak_vrail_1x, peak_I_3x_steady, peak_vrail_3x_steady,
                         (int)saw_rail_flag, echem_viols_3x_steady, peak_vrail_lp, echem_viols_lp);
            ++failures;
        } else {
            std::printf("[PASS] Test 3: Causal 3x impedance EIS detection & 4V rail clamp "
                        "(1x=%.2fuA -> 3x=%.2fuA, plant_Vrail=%.3fV, lp1000us_Vrail=%.3fV, viol=0)\n",
                        peak_I_1x, peak_I_3x_steady, peak_vrail_3x_steady, peak_vrail_lp);
        }
    }

    // -------------------------------------------------------------------------
    // Test 4: Plant Ground-Truth DC Leakage <= 5 nA + Shorting Reset + Return Cap <= 600 uA
    // -------------------------------------------------------------------------
    {
        wi_engine_config_t cfg{};
        wi_default_config(&cfg, WI_MODE_SHIELDED_CBF, 4004u);
        cfg.safety.max_dc_leak_nA        = 5.0f;
        cfg.safety.max_return_current_uA = 600.0f;
        cfg.safety.cbf_rate_ceiling_Hz   = 1000.0f;
        cfg.safety.cbf_sync_ceiling      = 1.0f;
        cfg.safety.cbf_sigma_max_ceiling = 10.0f;
        cfg.safety.cbf_issf_margin       = 0.0f;
        cfg.safety.watchdog_deadline_ms  = 100.0f;

        wi_engine_handle_t* h = wi_create(&cfg);
        wi_set_target_pattern(h, high_target);

        float max_dc_seen    = 0.0f;
        float max_ret_seen   = 0.0f;
        float zap_dc_sample  = 0.0f;
        float post_dc_sample = 1e9f;
        bool saw_ret_flag    = false;

        for (int t = 0; t < 200; ++t) {
            wi_tick_telemetry_t tel{};
            wi_step_tick(h, &tel);
            max_dc_seen  = std::max(max_dc_seen, tel.max_dc_leak_nA);       // Plant ground truth
            max_ret_seen = std::max(max_ret_seen, tel.net_return_current_uA); // Plant ground truth
            if (tel.safety_flags & WI_SAFE_RETURN_CURRENT) saw_ret_flag = true;
            if (t == 60) zap_dc_sample  = tel.max_dc_leak_nA; // active zap slot
            if (t == 65) post_dc_sample = tel.max_dc_leak_nA; // 5 listen ticks later (shorting reset)
        }
        wi_destroy(h);

        // Realistic 1.0 s passive DC decay: over 5 listen ticks (2.5 ms), post_dc decays monotonically (< zap_dc)
        bool shorting_reset_ok = (zap_dc_sample > 1e-4f) ? (post_dc_sample < zap_dc_sample) : (post_dc_sample <= 1e-3f);
        bool ok = (max_dc_seen <= 5.05f) && (max_ret_seen <= 600.5f) && shorting_reset_ok;
        if (!ok) {
            std::fprintf(stderr,
                         "FAIL Test 4 (Plant DC/shorting/return): max_dc=%.4fnA zap_dc=%.4f post_dc=%.6f max_ret=%.2fuA ret_flag=%d\n",
                         max_dc_seen, zap_dc_sample, post_dc_sample, max_ret_seen, (int)saw_ret_flag);
            ++failures;
        } else {
            std::printf("[PASS] Test 4: Plant DC <=5nA (max=%.4fnA, shorting %.4f->%.6fnA) & return cap (max=%.1fuA <= 600uA, flag=%d)\n",
                        max_dc_seen, zap_dc_sample, post_dc_sample, max_ret_seen, (int)saw_ret_flag);
        }
    }

    // -------------------------------------------------------------------------
    // Test 5: Causal 1-Cycle-Lagged Retracted Thread & Shorted Channel Pair Isolation
    //         (Fault IDs are hidden; Stage 3 detects via noisy EIS/Vpeak and latches)
    // -------------------------------------------------------------------------
    {
        wi_engine_config_t cfg{};
        wi_default_config(&cfg, WI_MODE_SHIELDED_CBF, 5005u);
        relax_cbf_for_electrochem_test(cfg.safety);
        cfg.faults.retracted_thread_id = 3;  // stim channels 6 & 7 (open-circuit Z -> inf)
        cfg.faults.shorted_channel_a   = 12; // shorted pair Z -> 0
        cfg.faults.shorted_channel_b   = 13;

        wi_engine_handle_t* h = wi_create(&cfg);
        wi_set_target_pattern(h, high_target);

        bool faulted_zeroed_after_detect = true;
        bool healthy_active = false;
        bool saw_rail_flag  = false;
        int post_detect_viols = 0;
        int checked_zaps = 0;

        for (int t = 0; t < 160; ++t) {
            wi_tick_telemetry_t tel{};
            wi_step_tick(h, &tel);
            if (tel.safety_flags & WI_SAFE_COMPLIANCE_RAIL) saw_rail_flag = true;
            // After 1-2 diagnostic/zap cycles (t >= 40), causal latch must zero all 4 faulted channels
            if (t >= 40 && tel.is_zap_slot) {
                ++checked_zaps;
                float u_cmd[WI_N_STIM_ACTIVE];
                wi_get_last_stim_cmd(h, u_cmd);
                if (u_cmd[6] != 0.0f || u_cmd[7] != 0.0f || u_cmd[12] != 0.0f || u_cmd[13] != 0.0f) {
                    faulted_zeroed_after_detect = false;
                }
                if (u_cmd[0] > 1.0f || u_cmd[20] > 1.0f) {
                    healthy_active = true;
                }
            }
            if (t >= 60 && tel.oracle_electrochem_viol != 0) {
                ++post_detect_viols;
            }
        }
        wi_destroy(h);

        if (checked_zaps == 0 || !faulted_zeroed_after_detect || !healthy_active || !saw_rail_flag || post_detect_viols != 0) {
            std::fprintf(stderr,
                         "FAIL Test 5 (Causal open/short isolation): zaps=%d zeroed=%d healthy=%d rail_flag=%d post_viols=%d\n",
                         checked_zaps, (int)faulted_zeroed_after_detect, (int)healthy_active,
                         (int)saw_rail_flag, post_detect_viols);
            ++failures;
        } else {
            std::printf("[PASS] Test 5: Causal 1-cycle-lagged isolation zeroed thread #3 (ch 6,7) & shorted pair (12,13) across %d zaps (post_viols=0)\n",
                        checked_zaps);
        }
    }

    // -------------------------------------------------------------------------
    // Test 6: Layer 4 16-Zone Pennes Bioheat Causal Thermistor Clamping &
    //         Physically Rail-Bounded Heating Verification (<= 4 V * I)
    //         - Zero asic_power_scale leakage into Stage 3: Stage 3 senses elevated
    //           tissue heating strictly via noisy 1-cycle-lagged d_hw_sense_temp_C.
    //         (6a) Paired unthrottled negative check (max_delta_temp_C = 10.0 C) proves
    //              unthrottled stimulation breaches > 1.01 C.
    //         (6b) Shielded Layer 4 (max_delta_temp_C = 1.0 C) proves causal thermistor
    //              sensing drives WI_SAFE_THERMAL_CAP (> 100 Zap slots) and holds plant
    //              max_delta_temp_C < 1.0 C across all 16,000 ticks (8.0 s).
    //         (6c) Nominal 1.0x ASIC check verifies physically rail-bounded driver heating
    //              (<= 4 V * I + I^2 * R_s, rejecting fictional 20-22 V driver dissipation).
    // -------------------------------------------------------------------------
    {
        constexpr int   kThermalTicks     = 16000; // 8.0 s full thermal transient
        constexpr int   kThermalTdmPeriod = 4;     // 500 Hz rapid stimulation stress
        constexpr float kThermalAsicScale = 12.4f; // u=0 T_ss = 0.928 C < 1.0 C; unthrottled stim > 1.01 C

        // 6a. Paired unthrottled negative check: max_delta_temp_C = 10.0 C (thermal clamp disabled)
        float unth_peak_plant_temp = 0.0f;
        int   unth_over_1c_ticks   = 0;
        {
            wi_engine_config_t cfg_unth{};
            wi_default_config(&cfg_unth, WI_MODE_SHIELDED_CBF, 6060u);
            cfg_unth.tdm_period_ticks        = kThermalTdmPeriod;
            cfg_unth.safety.max_dc_leak_nA   = 20.0f; // Isolate Layer 4 bioheat from Layer 3 DC clamp at 500 Hz
            cfg_unth.safety.max_delta_temp_C = 10.0f; // Disable Layer 4 thermal clamp for negative check
            cfg_unth.faults.asic_power_scale = kThermalAsicScale;
            relax_cbf_for_electrochem_test(cfg_unth.safety);

            wi_engine_handle_t* h_unth = wi_create(&cfg_unth);
            if (!h_unth) {
                std::fprintf(stderr, "FAIL Test 6 (unthrottled): wi_create failed\n");
                return 1;
            }
            wi_set_target_pattern(h_unth, high_target);
            for (int t = 0; t < kThermalTicks; ++t) {
                wi_tick_telemetry_t tel{};
                if (wi_step_tick(h_unth, &tel) != 0) { ++failures; break; }
                unth_peak_plant_temp = std::max(unth_peak_plant_temp, tel.max_delta_temp_C);
                if (tel.max_delta_temp_C > 1.0f) ++unth_over_1c_ticks;
            }
            wi_destroy(h_unth);
        }

        // 6b. Shielded Layer 4 Bioheat Clamping via Causal Thermistor (full 16,000 ticks)
        wi_engine_config_t cfg{};
        wi_default_config(&cfg, WI_MODE_SHIELDED_CBF, 6060u);
        cfg.tdm_period_ticks        = kThermalTdmPeriod;
        cfg.safety.max_dc_leak_nA   = 20.0f; // Isolate Layer 4 bioheat from Layer 3 DC clamp at 500 Hz
        cfg.safety.max_delta_temp_C = 1.0f;  // Strict chronic limit < 1.0 C
        cfg.faults.asic_power_scale = kThermalAsicScale;
        relax_cbf_for_electrochem_test(cfg.safety);

        wi_engine_handle_t* h = wi_create(&cfg);
        if (!h) {
            std::fprintf(stderr, "FAIL Test 6 (shielded): wi_create failed\n");
            return 1;
        }
        wi_set_target_pattern(h, high_target);

        bool   saw_thermal_flag   = false;
        int    first_thermal_tick = -1;
        int    thermal_cap_zaps   = 0;
        float  peak_plant_temp    = 0.0f;
        float  peak_s3_temp       = 0.0f;
        double init_stim_sum      = 0.0;
        int    init_stim_cnt      = 0;
        double clamped_stim_sum   = 0.0;
        int    clamped_stim_cnt   = 0;

        for (int t = 0; t < kThermalTicks; ++t) {
            wi_tick_telemetry_t tel{};
            if (wi_step_tick(h, &tel) != 0) { ++failures; break; }
            peak_plant_temp = std::max(peak_plant_temp, tel.max_delta_temp_C); // Plant ground truth
            peak_s3_temp    = std::max(peak_s3_temp, tel.s3_est_temp_C);

            if (t >= 20 && t < 200 && tel.is_zap_slot) {
                init_stim_sum += static_cast<double>(tel.mean_stim_uA);
                ++init_stim_cnt;
            }
            if (tel.safety_flags & WI_SAFE_THERMAL_CAP) {
                if (!saw_thermal_flag) {
                    saw_thermal_flag   = true;
                    first_thermal_tick = t;
                }
                if (tel.is_zap_slot) {
                    ++thermal_cap_zaps;
                    clamped_stim_sum += static_cast<double>(tel.mean_stim_uA);
                    ++clamped_stim_cnt;
                }
            }
        }
        wi_destroy(h);

        // 6c. Nominal 1.0x ASIC rail-bounded heating check (<= 4 V * I + I^2 * R_s)
        float  nom_peak_plant_temp = 0.0f;
        float  nom_peak_s3_temp    = 0.0f;
        double nom_stim_sum        = 0.0;
        int    nom_stim_cnt        = 0;
        {
            wi_engine_config_t cfg_nom{};
            wi_default_config(&cfg_nom, WI_MODE_SHIELDED_CBF, 6061u);
            cfg_nom.tdm_period_ticks        = 10;    // 200 Hz rapid stimulation
            cfg_nom.safety.max_dc_leak_nA   = 20.0f;
            cfg_nom.safety.max_delta_temp_C = 1.0f;
            cfg_nom.faults.asic_power_scale = 1.0f;  // Nominal quiescent ASIC power
            relax_cbf_for_electrochem_test(cfg_nom.safety);

            wi_engine_handle_t* h_nom = wi_create(&cfg_nom);
            if (!h_nom) {
                std::fprintf(stderr, "FAIL Test 6 (nominal 1x): wi_create failed\n");
                return 1;
            }
            wi_set_target_pattern(h_nom, high_target);
            for (int t = 0; t < 6000; ++t) {
                wi_tick_telemetry_t tel{};
                if (wi_step_tick(h_nom, &tel) != 0) { ++failures; break; }
                nom_peak_plant_temp = std::max(nom_peak_plant_temp, tel.max_delta_temp_C);
                nom_peak_s3_temp    = std::max(nom_peak_s3_temp, tel.s3_est_temp_C);
                if (t >= 200 && tel.is_zap_slot) {
                    nom_stim_sum += static_cast<double>(tel.mean_stim_uA);
                    ++nom_stim_cnt;
                }
            }
            wi_destroy(h_nom);
        }
        double nom_zap_stim = (nom_stim_cnt > 0) ? (nom_stim_sum / nom_stim_cnt) : 0.0;

        double init_stim    = (init_stim_cnt > 0) ? (init_stim_sum / init_stim_cnt) : 0.0;
        double clamped_stim = (clamped_stim_cnt > 0) ? (clamped_stim_sum / clamped_stim_cnt) : 1e9;
        bool ok = saw_thermal_flag
               && (thermal_cap_zaps > 100)
               && (peak_plant_temp < 1.0f)
               && (peak_plant_temp > 0.30f)
               && (peak_s3_temp >= peak_plant_temp - 0.05f)
               && (init_stim > 5.0)
               && (clamped_stim < init_stim)
               && (unth_peak_plant_temp > 1.01f)
               && (nom_zap_stim > 15.0)
               && (nom_peak_plant_temp > 0.04f && nom_peak_plant_temp < 0.20f)
               && (nom_peak_s3_temp < 0.25f);
        if (!ok) {
            std::fprintf(stderr,
                         "FAIL Test 6 (Layer 4 Causal Thermistor & Rail-Bounded Heating): "
                         "unth_T=%.4fC (over1C=%d) | shielded: flag=%d first_t=%d cap_zaps=%d "
                         "plant_T=%.4fC s3_T=%.4fC init_stim=%.2fuA clamped_stim=%.2fuA | "
                         "nom1x: stim=%.2fuA plant_T=%.4fC s3_T=%.4fC\n",
                         unth_peak_plant_temp, unth_over_1c_ticks,
                         (int)saw_thermal_flag, first_thermal_tick, thermal_cap_zaps,
                         peak_plant_temp, peak_s3_temp, init_stim, clamped_stim,
                         nom_zap_stim, nom_peak_plant_temp, nom_peak_s3_temp);
            ++failures;
        } else {
            std::printf("[PASS] Test 6: Layer 4 causal thermistor clamping (unthrottled %.4fC [%d ticks >1C] "
                        "vs shielded %.4fC < 1.0C, s3=%.4fC, first_t=%d, cap_zaps=%d, stim %.2f->%.2fuA) "
                        "& rail-bounded 1x heating (plant=%.4fC < 0.20C, s3=%.4fC < 0.25C @ %.1fuA)\n",
                        unth_peak_plant_temp, unth_over_1c_ticks, peak_plant_temp, peak_s3_temp,
                        first_thermal_tick, thermal_cap_zaps, init_stim, clamped_stim,
                        nom_peak_plant_temp, nom_peak_s3_temp, nom_zap_stim);
        }
    }

    // -------------------------------------------------------------------------
    // Test 7: Current-Tick Dead-Man Watchdog (force_watchdog_trip=1 & packet_drop_prob=1.0)
    // -------------------------------------------------------------------------
    {
        wi_engine_config_t cfg{};
        wi_default_config(&cfg, WI_MODE_SHIELDED_CBF, 6006u);
        wi_engine_handle_t* h = wi_create(&cfg);
        wi_set_target_pattern(h, high_target);

        // Warmup 60 ticks (ticks 0..59) so Stage 2 is actively demanding high stimulation on tick 60
        float pre_trip_zap_stim = 0.0f;
        for (int t = 0; t < 60; ++t) {
            wi_tick_telemetry_t tel{};
            wi_step_tick(h, &tel);
            if (tel.is_zap_slot) {
                pre_trip_zap_stim = std::max(pre_trip_zap_stim, tel.mean_stim_uA);
            }
        }

        // 7a. Inject forced watchdog trip right before Zap tick t=60 -> must block that exact tick
        wi_fault_config_t f = cfg.faults;
        f.force_watchdog_trip = 1;
        wi_update_faults(h, &f);

        wi_tick_telemetry_t tel_exact{};
        wi_step_tick(h, &tel_exact);
        float u_exact[WI_N_STIM_ACTIVE];
        wi_get_last_stim_cmd(h, u_exact);

        bool exact_tick_ok = (tel_exact.is_zap_slot == 1)
                          && (tel_exact.mean_stim_uA == 0.0f)
                          && (tel_exact.max_charge_nC == 0.0f)
                          && (max_vec(u_exact, WI_N_STIM_ACTIVE) == 0.0f)
                          && ((tel_exact.safety_flags & WI_SAFE_DEADMAN_WATCHDOG) != 0u);

        // 7b. 100% wireless packet drop -> Dead-Man zero on all Zap slots
        f.force_watchdog_trip = 0;
        f.packet_drop_prob    = 1.0f;
        wi_update_faults(h, &f);

        bool drop_ok = true;
        bool saw_drop_zap = false;
        for (int t = 0; t < 25; ++t) {
            wi_tick_telemetry_t tel{};
            wi_step_tick(h, &tel);
            if (tel.is_zap_slot) {
                saw_drop_zap = true;
                float u_cmd[WI_N_STIM_ACTIVE];
                wi_get_last_stim_cmd(h, u_cmd);
                if (tel.mean_stim_uA != 0.0f || tel.max_charge_nC != 0.0f ||
                    max_vec(u_cmd, WI_N_STIM_ACTIVE) != 0.0f ||
                    (tel.safety_flags & WI_SAFE_DEADMAN_WATCHDOG) == 0u) {
                    drop_ok = false;
                }
            }
        }
        wi_destroy(h);

        if (pre_trip_zap_stim <= 1.0f || !exact_tick_ok || !saw_drop_zap || !drop_ok) {
            std::fprintf(stderr,
                         "FAIL Test 7 (Current-Tick Dead-Man Watchdog): pre_stim=%.2fuA exact_ok=%d "
                         "(zap=%d stim=%.3f Q=%.3f flags=0x%x) drop_ok=%d\n",
                         pre_trip_zap_stim, (int)exact_tick_ok, tel_exact.is_zap_slot,
                         tel_exact.mean_stim_uA, tel_exact.max_charge_nC, tel_exact.safety_flags, (int)drop_ok);
            ++failures;
        } else {
            std::printf("[PASS] Test 7: Current-Tick Watchdog blocked Zap tick 60 immediately (pre=%.2fuA -> 0.00uA, Q=0.00nC) & 100%% packet drop\n",
                        pre_trip_zap_stim);
        }
    }

    if (failures != 0) {
        std::fprintf(stderr, "TEST_ELECTROCHEM FAILED (%d failure(s))\n", failures);
        return 1;
    }
    std::printf("ALL TEST_ELECTROCHEM CHECKS PASSED\n");
    return 0;
}
