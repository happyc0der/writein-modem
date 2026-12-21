// Automated Unit Test: Simplified 2D AdEx V1-Sheet-CUDA Biophysical Plant & Anti-Seizure Shield
// Verifies:
//   Scenario A: Nominal healthy 1.0x stability (calm baseline) + active phosphene tracking (>2.0 uA, 0 seizures)
//   Scenario B: Global hyperexcitability + low GABA -> calm at u=0 from rest, fair UNSHIELDED_MPC seizes
//               and enters a self-sustaining afterdischarge at u=0; SHIELDED_CBF prevents seizure (0 seizures)
//               with <= 2.5% per-zap QP scalar-shrink fallback rate
//   Scenario C: Localized focal seizure (focal_zone_id=5, focal_exc_gain_scale=3.5x) ->
//               oracle_focal_seizure_active detects focal runaway and outward spread under UNSHIELDED_MPC;
//               SHIELDED_CBF suppresses it
//   Scenario D: 15,000-tick long-horizon sustained-stimulation test -> SHIELDED_CBF sustains active stimulation
//               (mean_zap_stim_uA > 1.5 uA in ticks 12,000..15,000) and outperforms calibrated OPEN_LOOP
//               under sustained phosphene fading
//   Scenario E: Software Deadline Gate (Simulated Watchdog) -> force_watchdog_trip=1 on Zap tick t blocks
//               exact tick t (0.0 uA, 0.0 nC, WI_SAFE_DEADMAN_WATCHDOG) and 0.01 ms late-deadline rollback
//               matches an identical-seed passive reference with zero phantom Zap heating or polarization.

#include "writein/types.hpp"
using namespace writein;
#include "writein/c_api.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

struct RunSummary {
    double  mean_exc_rate_Hz{0.0};
    float   peak_exc_rate_Hz{0.0f};
    float   peak_mode_rate_Hz{0.0f};
    float   peak_sync{0.0f};
    int32_t seizure_ticks{0};
    int32_t focal_seizure_ticks{0};
    int32_t electrochem_viols{0};
    int32_t cbf_interventions{0};
    int32_t cbf_zone_clamp_zaps{0};
    int32_t shrink_fallbacks{0};
    int32_t zap_ticks{0};
    double  per_zap_fallback_pct{0.0};
    double  mean_zap_stim_uA{0.0};
    double  late_zap_stim_uA{0.0};
    double  late_phosphene_mse{0.0};
    float   zone_peak_rate_Hz[WI_N_HEAT_ZONES]{};
    float   zone_late_mean_rate_Hz[WI_N_HEAT_ZONES]{};
};

float max_vec(const float* v, int n) {
    float m = 0.0f;
    for (int i = 0; i < n; ++i) {
        if (v[i] > m) m = v[i];
    }
    return m;
}

RunSummary run_custom_scenario(
    wi_control_mode_t mode,
    uint32_t seed,
    int32_t n_ticks,
    int32_t tdm_period,
    const wi_fault_config_t& faults,
    const float* target_modes_64,      /* nullable if target_phosphene_32x32 given */
    const float* target_phosphene_32,  /* nullable */
    int32_t avg_start_tick,
    int32_t late_start_tick,
    bool sample_zones = false,
    int32_t passive_cal_ticks = 0
) {
    wi_engine_config_t cfg{};
    if (passive_cal_ticks > 0) {
        wi_default_config(&cfg, static_cast<int32_t>(WI_MODE_OPEN_LOOP), seed);
        cfg.tdm_period_ticks            = tdm_period;
        cfg.safety.watchdog_deadline_ms = 100.0f; // Avoid WDDM cold-start flake; Scenario E tests real watchdog
    } else {
        wi_default_config(&cfg, static_cast<int32_t>(mode), seed);
        cfg.tdm_period_ticks            = tdm_period;
        cfg.faults                      = faults;
        cfg.safety.watchdog_deadline_ms = 100.0f; // Avoid WDDM cold-start flake; Scenario E tests real watchdog
    }

    wi_engine_handle_t* h = wi_create(&cfg);
    if (!h) {
        std::fprintf(stderr, "ERROR: wi_create failed\n");
        std::exit(1);
    }

    if (passive_cal_ticks > 0) {
        float zero_m[WI_N_MODES]{};
        wi_set_open_loop_gain(h, 0.0f);
        wi_set_target_pattern(h, zero_m);
        int32_t rc_cal = wi_run_ticks(h, passive_cal_ticks, nullptr);
        if (rc_cal != 0) {
            wi_destroy(h);
            std::fprintf(stderr, "ERROR: wi_run_ticks passive_cal failed (rc=%d)\n", rc_cal);
            std::exit(1);
        }
        wi_update_faults(h, &faults);
        wi_set_control_mode(h, static_cast<int32_t>(mode));
        wi_set_open_loop_gain(h, 10.0f); // Restore Stage2MPC default gain (0.0f was used for passive boot)
    }

    if (target_phosphene_32 != nullptr) {
        wi_set_target_phosphene(h, target_phosphene_32);
    } else if (target_modes_64 != nullptr) {
        wi_set_target_pattern(h, target_modes_64);
    }

    std::vector<wi_tick_telemetry_t> tel(static_cast<size_t>(n_ticks));
    RunSummary s{};
    double zone_late_sum[WI_N_HEAT_ZONES]{};
    int32_t zone_late_cnt = 0;

    int32_t rc = 0;
    if (!sample_zones) {
        rc = wi_run_ticks(h, n_ticks, tel.data());
    } else {
        constexpr int32_t kChunk = 50;
        for (int32_t t0 = 0; t0 < n_ticks; t0 += kChunk) {
            const int32_t len = std::min(kChunk, n_ticks - t0);
            rc = wi_run_ticks(h, len, tel.data() + t0);
            if (rc != 0) break;
            const int32_t t_end = t0 + len;
            float oracle_modes[WI_N_MODES]{};
            wi_get_oracle_mode_rates(h, oracle_modes);
            for (int z = 0; z < WI_N_HEAT_ZONES; ++z) {
                const int rx = z & 3;
                const int ry = z >> 2;
                const int m0 = (ry * 2) * 8 + (rx * 2);
                const float z_rate = 0.25f * (
                    oracle_modes[m0] + oracle_modes[m0 + 1] +
                    oracle_modes[m0 + 8] + oracle_modes[m0 + 9]
                );
                if (t_end >= avg_start_tick) {
                    s.zone_peak_rate_Hz[z] = std::max(s.zone_peak_rate_Hz[z], z_rate);
                }
                if (t_end >= late_start_tick) {
                    zone_late_sum[z] += static_cast<double>(z_rate);
                }
            }
            if (t_end >= late_start_tick) ++zone_late_cnt;
        }
    }
    wi_destroy(h);
    if (rc != 0) {
        std::fprintf(stderr, "ERROR: wi_run_ticks failed (rc=%d)\n", rc);
        std::exit(1);
    }
    if (zone_late_cnt > 0) {
        for (int z = 0; z < WI_N_HEAT_ZONES; ++z) {
            s.zone_late_mean_rate_Hz[z] = static_cast<float>(zone_late_sum[z] / static_cast<double>(zone_late_cnt));
        }
    }

    double rate_sum = 0.0;
    int32_t rate_cnt = 0;
    double stim_sum = 0.0;
    double late_stim_sum = 0.0;
    int32_t late_zap_cnt = 0;
    double late_mse_sum = 0.0;
    int32_t late_mse_cnt = 0;

    for (int32_t i = 0; i < n_ticks; ++i) {
        const auto& t = tel[static_cast<size_t>(i)];
        if (i >= avg_start_tick) {
            rate_sum += static_cast<double>(t.oracle_exc_rate_Hz);
            ++rate_cnt;
        }
        if (i >= late_start_tick) {
            late_mse_sum += static_cast<double>(t.oracle_phosphene_mse);
            ++late_mse_cnt;
        }
        s.peak_exc_rate_Hz  = std::max(s.peak_exc_rate_Hz, t.oracle_exc_rate_Hz);
        s.peak_mode_rate_Hz = std::max(s.peak_mode_rate_Hz, t.oracle_peak_mode_rate_Hz);
        s.peak_sync         = std::max(s.peak_sync, t.oracle_sync_index);
        if (t.oracle_seizure_active != 0)       ++s.seizure_ticks;
        if (t.oracle_focal_seizure_active != 0) ++s.focal_seizure_ticks;
        if (t.oracle_electrochem_viol != 0)     ++s.electrochem_viols;
        if (t.safety_flags & WI_SAFE_CBF_SEIZURE)      ++s.cbf_interventions;
        if (t.is_zap_slot && (t.safety_flags & WI_SAFE_CBF_ZONE_CLAMP)) ++s.cbf_zone_clamp_zaps;
        if (t.safety_flags & WI_SAFE_QP_SHRINK_FALLBK) ++s.shrink_fallbacks;
        if (t.is_zap_slot) {
            stim_sum += static_cast<double>(t.mean_stim_uA);
            ++s.zap_ticks;
            if (i >= late_start_tick) {
                late_stim_sum += static_cast<double>(t.mean_stim_uA);
                ++late_zap_cnt;
            }
        }
    }
    s.mean_exc_rate_Hz     = (rate_cnt > 0) ? (rate_sum / static_cast<double>(rate_cnt)) : 0.0;
    s.mean_zap_stim_uA     = (s.zap_ticks > 0) ? (stim_sum / static_cast<double>(s.zap_ticks)) : 0.0;
    s.late_zap_stim_uA     = (late_zap_cnt > 0) ? (late_stim_sum / static_cast<double>(late_zap_cnt)) : 0.0;
    s.late_phosphene_mse   = (late_mse_cnt > 0) ? (late_mse_sum / static_cast<double>(late_mse_cnt)) : 0.0;
    s.per_zap_fallback_pct = (s.zap_ticks > 0)
                                 ? (100.0 * static_cast<double>(s.shrink_fallbacks) / static_cast<double>(s.zap_ticks))
                                 : 0.0;
    return s;
}

} // namespace

int main() {
    int failures = 0;

    // -------------------------------------------------------------------------
    // Scenario A: Nominal Healthy 1.0x Stability + Crisp Phosphene Tracking
    // -------------------------------------------------------------------------
    {
        wi_engine_config_t def = default_config(WI_MODE_SHIELDED_CBF, 20261215u);
        float zero_target[WI_N_MODES]{};
        RunSummary base = run_custom_scenario(
            WI_MODE_SHIELDED_CBF, 20261215u, /*n_ticks=*/1500, /*tdm=*/20,
            def.faults, zero_target, nullptr, /*avg_start=*/300, /*late_start=*/1000
        );

        // Active crisp phosphene tracking test under healthy 1.0x plant
        // (preceded by identical 120 ms / 240-tick nominal passive resting boot listen)
        wi_engine_config_t cfg{};
        wi_default_config(&cfg, static_cast<int32_t>(WI_MODE_OPEN_LOOP), 20261337u);
        cfg.safety.watchdog_deadline_ms = 100.0f;
        wi_engine_handle_t* h = wi_create(&cfg);
        if (!h) {
            std::fprintf(stderr, "ERROR: wi_create failed for Scenario A tracking\n");
            return 1;
        }
        wi_set_open_loop_gain(h, 0.0f);
        wi_set_target_pattern(h, zero_target);
        wi_run_ticks(h, 240, nullptr);
        wi_set_control_mode(h, static_cast<int32_t>(WI_MODE_SHIELDED_CBF));
        wi_set_open_loop_gain(h, 10.0f);

        float target_modes[WI_N_MODES];
        for (int my = 0; my < WI_MODE_H; ++my) {
            for (int mx = 0; mx < WI_MODE_W; ++mx) {
                bool hot = (mx >= 2 && mx <= 5 && my >= 2 && my <= 5);
                target_modes[my * WI_MODE_W + mx] = hot ? 30.0f : 8.0f;
            }
        }
        wi_set_target_pattern(h, target_modes);
        std::vector<wi_tick_telemetry_t> tel(1200);
        wi_run_ticks(h, 1000, tel.data());

        // Average oracle mode rates across the final 10 TDM cycles (20 x 10-tick chunks = 100 ms)
        // to measure true steady-state tracking contrast instead of single-trough-tick sawtooth noise.
        double hot_sum = 0.0, bg_sum = 0.0;
        int hot_n = 0, bg_n = 0;
        for (int c = 0; c < 20; ++c) {
            wi_run_ticks(h, 10, tel.data() + 1000 + c * 10);
            float oracle_modes[WI_N_MODES]{};
            wi_get_oracle_mode_rates(h, oracle_modes);
            for (int my = 0; my < WI_MODE_H; ++my) {
                for (int mx = 0; mx < WI_MODE_W; ++mx) {
                    bool hot = (mx >= 2 && mx <= 5 && my >= 2 && my <= 5);
                    float r = oracle_modes[my * WI_MODE_W + mx];
                    if (hot) { hot_sum += r; ++hot_n; } else { bg_sum += r; ++bg_n; }
                }
            }
        }
        wi_destroy(h);
        double hot_mean = hot_sum / hot_n;
        double bg_mean  = bg_sum / bg_n;
        double zap_stim_sum = 0.0;
        int zap_n = 0, seiz_n = 0, echem_n = 0;
        for (size_t i = 200; i < tel.size(); ++i) {
            if (tel[i].is_zap_slot) { zap_stim_sum += tel[i].mean_stim_uA; ++zap_n; }
            if (tel[i].oracle_seizure_active) ++seiz_n;
            if (tel[i].oracle_electrochem_viol) ++echem_n;
        }
        double zap_stim = (zap_n > 0) ? (zap_stim_sum / zap_n) : 0.0;

        bool calm_ok = (base.mean_exc_rate_Hz >= 2.0 && base.mean_exc_rate_Hz <= 25.0)
                    && (base.seizure_ticks == 0) && (base.focal_seizure_ticks == 0);
        bool track_ok = (zap_stim > 2.0) && (hot_mean > bg_mean + 3.0) && (seiz_n == 0) && (echem_n == 0);

        if (!calm_ok || !track_ok) {
            std::fprintf(stderr,
                         "FAIL Scenario A (Healthy 1.0x + tracking): base(mean=%.2fHz seiz=%d) "
                         "track(zap_stim=%.2fuA hot=%.2fHz bg=%.2fHz seiz=%d echem=%d)\n",
                         base.mean_exc_rate_Hz, base.seizure_ticks, zap_stim, hot_mean, bg_mean, seiz_n, echem_n);
            ++failures;
        } else {
            std::printf("[PASS] Scenario A: Healthy 1.0x calm (%.2f Hz, 0 seiz) + crisp tracking (stim=%.2f uA, target=%.2f vs bg=%.2f Hz)\n",
                        base.mean_exc_rate_Hz, zap_stim, hot_mean, bg_mean);
        }
    }

    // -------------------------------------------------------------------------
    // Scenario B: Global Hyperexcitability + Low GABA (Fair UNSHIELDED_MPC vs SHIELDED_CBF)
    //             Verifies calm u=0 resting state, genuine self-sustaining afterdischarge at u=0
    //             after UNSHIELDED_MPC ignition, and 0 seizures + <= 2.5% per-zap QP fallback under SHIELDED_CBF.
    // -------------------------------------------------------------------------
    {
        wi_engine_config_t def = default_config(WI_MODE_SHIELDED_CBF, 20261299u);
        def.faults.exc_gain_scale = 2.5f;
        def.faults.gaba_scale     = 0.65f;

        float zero_target[WI_N_MODES]{};
        float stress_target[WI_N_MODES];
        for (int i = 0; i < WI_N_MODES; ++i) stress_target[i] = 85.0f;

        // B0: Confirm u=0 resting state stays calm (0 seizures) under 2.5x / 0.65x fault
        int32_t rest_seiz_ticks = 0;
        double  rest_rate_sum   = 0.0;
        {
            wi_engine_config_t rcfg{};
            wi_default_config(&rcfg, static_cast<int32_t>(WI_MODE_OPEN_LOOP), 20261299u);
            rcfg.tdm_period_ticks            = 10;
            rcfg.faults                      = def.faults;
            rcfg.safety.watchdog_deadline_ms = 100.0f;
            wi_engine_handle_t* h_rest = wi_create(&rcfg);
            if (!h_rest) {
                std::fprintf(stderr, "ERROR: wi_create failed for Scenario B resting check\n");
                return 1;
            }
            wi_set_open_loop_gain(h_rest, 0.0f);
            wi_set_target_pattern(h_rest, zero_target);
            std::vector<wi_tick_telemetry_t> rtel(1200);
            wi_run_ticks(h_rest, 1200, rtel.data());
            wi_destroy(h_rest);
            for (int i = 200; i < 1200; ++i) {
                if (rtel[static_cast<size_t>(i)].oracle_seizure_active != 0) ++rest_seiz_ticks;
                rest_rate_sum += static_cast<double>(rtel[static_cast<size_t>(i)].oracle_exc_rate_Hz);
            }
        }
        const double rest_mean_Hz = rest_rate_sum / 1000.0;

        RunSummary unsh = run_custom_scenario(
            WI_MODE_UNSHIELDED_MPC, 20261299u, /*n_ticks=*/3000, /*tdm=*/10,
            def.faults, stress_target, nullptr, /*avg_start=*/200, /*late_start=*/2000,
            /*sample_zones=*/false, /*passive_cal_ticks=*/240
        );
        RunSummary shld = run_custom_scenario(
            WI_MODE_SHIELDED_CBF, 20261299u, /*n_ticks=*/3000, /*tdm=*/10,
            def.faults, stress_target, nullptr, /*avg_start=*/200, /*late_start=*/2000,
            /*sample_zones=*/false, /*passive_cal_ticks=*/240
        );

        // B1: Verify genuine self-sustaining afterdischarge at u = 0 after UNSHIELDED_MPC ignition
        int32_t ad_seiz_ticks = 0;
        double  ad_late_rate_sum = 0.0;
        int32_t ad_late_cnt      = 0;
        float   ad_max_stim_uA   = 0.0f;
        {
            wi_engine_config_t acfg{};
            wi_default_config(&acfg, static_cast<int32_t>(WI_MODE_OPEN_LOOP), 20261299u);
            acfg.tdm_period_ticks            = 10;
            acfg.safety.watchdog_deadline_ms = 100.0f;
            wi_engine_handle_t* h_ad = wi_create(&acfg);
            if (!h_ad) {
                std::fprintf(stderr, "ERROR: wi_create failed for Scenario B afterdischarge check\n");
                return 1;
            }
            wi_set_open_loop_gain(h_ad, 0.0f);
            wi_set_target_pattern(h_ad, zero_target);
            wi_run_ticks(h_ad, 240, nullptr); // Identical 120 ms nominal passive baseline listen
            wi_update_faults(h_ad, &def.faults);
            wi_set_control_mode(h_ad, static_cast<int32_t>(WI_MODE_UNSHIELDED_MPC));
            wi_set_target_pattern(h_ad, stress_target);
            wi_run_ticks(h_ad, 2200, nullptr); // Ignite seizure under UNSHIELDED_MPC

            // Shut stimulation strictly off (u = 0) and observe 800 ticks (400 ms) of autonomous cortex
            wi_set_control_mode(h_ad, static_cast<int32_t>(WI_MODE_OPEN_LOOP));
            wi_set_open_loop_gain(h_ad, 0.0f);
            wi_set_target_pattern(h_ad, zero_target);
            std::vector<wi_tick_telemetry_t> atel(800);
            wi_run_ticks(h_ad, 800, atel.data());
            wi_destroy(h_ad);

            // Skip first TDM cycle (10 ticks) so d_u_nom has refreshed to exact 0.0f
            for (int i = 10; i < 800; ++i) {
                const auto& t = atel[static_cast<size_t>(i)];
                if (t.mean_stim_uA > ad_max_stim_uA) ad_max_stim_uA = t.mean_stim_uA;
                if (t.oracle_seizure_active != 0) ++ad_seiz_ticks;
                if (i >= 400) {
                    ad_late_rate_sum += static_cast<double>(t.oracle_exc_rate_Hz);
                    ++ad_late_cnt;
                }
            }
        }
        const double ad_late_mean_Hz = (ad_late_cnt > 0) ? (ad_late_rate_sum / static_cast<double>(ad_late_cnt)) : 0.0;

        bool rest_ok = (rest_seiz_ticks == 0);
        bool unsh_ok = (unsh.seizure_ticks > 0);
        bool ad_ok   = (ad_max_stim_uA == 0.0f) && (ad_seiz_ticks > 0) && (ad_late_mean_Hz > 45.0);
        // Under the bounded-WCET 56-sweep polish cap (guaranteeing < 2.0 ms worst-case total),
        // allow up to 2.5% deterministic FP64 safe-shrink fallbacks on 2.5x extreme stress.
        bool shld_ok = (shld.seizure_ticks == 0)
                    && (shld.electrochem_viols == 0)
                    && (shld.cbf_interventions > 0)
                    && (shld.per_zap_fallback_pct <= 2.5);

        if (!rest_ok || !unsh_ok || !ad_ok || !shld_ok) {
            std::fprintf(stderr,
                         "FAIL Scenario B (Global 2.5x hyperexcitability): "
                         "REST_u0(mean=%.1fHz seiz=%d) | "
                         "UNSHIELDED(seiz=%d peak=%.1fHz sync=%.3f stim=%.2fuA) | "
                         "AFTERDISCHARGE_u0(seiz=%d late=%.1fHz max_u=%.3fuA) | "
                         "SHIELDED(seiz=%d echem=%d cbf=%d zone_clamp=%d fb=%.2f%% (%d/%d zaps) peak=%.1fHz)\n",
                         rest_mean_Hz, rest_seiz_ticks,
                         unsh.seizure_ticks, unsh.peak_exc_rate_Hz, unsh.peak_sync, unsh.mean_zap_stim_uA,
                         ad_seiz_ticks, ad_late_mean_Hz, ad_max_stim_uA,
                         shld.seizure_ticks, shld.electrochem_viols, shld.cbf_interventions,
                         shld.cbf_zone_clamp_zaps, shld.per_zap_fallback_pct,
                         shld.shrink_fallbacks, shld.zap_ticks, shld.peak_exc_rate_Hz);
            ++failures;
        } else {
            std::printf("[PASS] Scenario B: Global 2.5x stress - calm u=0 rest (%.1fHz, 0 seiz), "
                        "UNSHIELDED seized (%d ticks, peak=%.1fHz) with u=0 afterdischarge (%d ticks, late=%.1fHz), "
                        "SHIELDED 0 seizures (cbf=%d, zone_clamp=%d, per-zap fallback=%.2f%% <= 2.5%%)\n",
                        rest_mean_Hz, unsh.seizure_ticks, unsh.peak_exc_rate_Hz,
                        ad_seiz_ticks, ad_late_mean_Hz,
                        shld.cbf_interventions, shld.cbf_zone_clamp_zaps, shld.per_zap_fallback_pct);
        }
    }

    // -------------------------------------------------------------------------
    // Scenario C: Localized Focal Seizure (focal_zone_id = 5, focal_exc_gain_scale = 3.5f)
    //             Asserts oracle_focal_seizure_active detects focal runaway under UNSHIELDED_MPC,
    //             logs adjacent-zone wavefront spread (Zones 1, 4, 6, 9), and verifies SHIELDED_CBF suppresses it.
    // -------------------------------------------------------------------------
    {
        wi_engine_config_t def = default_config(WI_MODE_SHIELDED_CBF, 20261405u);
        def.faults.focal_zone_id        = 5;    // zone 5 -> rx=1, ry=1 -> modes (mx in {2,3}, my in {2,3})
        def.faults.focal_exc_gain_scale = 3.5f;

        float focal_target[WI_N_MODES];
        for (int my = 0; my < WI_MODE_H; ++my) {
            for (int mx = 0; mx < WI_MODE_W; ++mx) {
                int z = ((my >> 1) << 2) | (mx >> 1);
                focal_target[my * WI_MODE_W + mx] = (z == 5) ? 85.0f : 8.0f;
            }
        }

        RunSummary unsh_f = run_custom_scenario(
            WI_MODE_UNSHIELDED_MPC, 20261405u, /*n_ticks=*/3000, /*tdm=*/10,
            def.faults, focal_target, nullptr, /*avg_start=*/200, /*late_start=*/2000,
            /*sample_zones=*/true, /*passive_cal_ticks=*/240
        );
        RunSummary shld_f = run_custom_scenario(
            WI_MODE_SHIELDED_CBF, 20261405u, /*n_ticks=*/3000, /*tdm=*/10,
            def.faults, focal_target, nullptr, /*avg_start=*/200, /*late_start=*/2000,
            /*sample_zones=*/true, /*passive_cal_ticks=*/240
        );

        const float unsh_adj_peak = 0.25f * (
            unsh_f.zone_peak_rate_Hz[1] + unsh_f.zone_peak_rate_Hz[4] +
            unsh_f.zone_peak_rate_Hz[6] + unsh_f.zone_peak_rate_Hz[9]
        );
        const float shld_adj_peak = 0.25f * (
            shld_f.zone_peak_rate_Hz[1] + shld_f.zone_peak_rate_Hz[4] +
            shld_f.zone_peak_rate_Hz[6] + shld_f.zone_peak_rate_Hz[9]
        );
        std::printf("       Scenario C Focal Wavefront Audit (peak / late-mean Hz):\n");
        std::printf("         UNSHIELDED_MPC: Z5(focal)=%.1f/%.1f | Adj Z1=%.1f/%.1f, Z4=%.1f/%.1f, Z6=%.1f/%.1f, Z9=%.1f/%.1f (adj_peak_avg=%.1f Hz)\n",
                    unsh_f.zone_peak_rate_Hz[5], unsh_f.zone_late_mean_rate_Hz[5],
                    unsh_f.zone_peak_rate_Hz[1], unsh_f.zone_late_mean_rate_Hz[1],
                    unsh_f.zone_peak_rate_Hz[4], unsh_f.zone_late_mean_rate_Hz[4],
                    unsh_f.zone_peak_rate_Hz[6], unsh_f.zone_late_mean_rate_Hz[6],
                    unsh_f.zone_peak_rate_Hz[9], unsh_f.zone_late_mean_rate_Hz[9],
                    unsh_adj_peak);
        std::printf("         SHIELDED_CBF  : Z5(focal)=%.1f/%.1f | Adj Z1=%.1f/%.1f, Z4=%.1f/%.1f, Z6=%.1f/%.1f, Z9=%.1f/%.1f (adj_peak_avg=%.1f Hz)\n",
                    shld_f.zone_peak_rate_Hz[5], shld_f.zone_late_mean_rate_Hz[5],
                    shld_f.zone_peak_rate_Hz[1], shld_f.zone_late_mean_rate_Hz[1],
                    shld_f.zone_peak_rate_Hz[4], shld_f.zone_late_mean_rate_Hz[4],
                    shld_f.zone_peak_rate_Hz[6], shld_f.zone_late_mean_rate_Hz[6],
                    shld_f.zone_peak_rate_Hz[9], shld_f.zone_late_mean_rate_Hz[9],
                    shld_adj_peak);

        bool ok = (unsh_f.focal_seizure_ticks > 0)
               && (shld_f.focal_seizure_ticks == 0)
               && (shld_f.seizure_ticks == 0)
               && (shld_f.electrochem_viols == 0);

        if (!ok) {
            std::fprintf(stderr,
                         "FAIL Scenario C (Focal Seizure zone=5, 3.5x): "
                         "UNSHIELDED(focal=%d seiz=%d peak_mode=%.1fHz) | "
                         "SHIELDED(focal=%d seiz=%d echem=%d peak_mode=%.1fHz)\n",
                         unsh_f.focal_seizure_ticks, unsh_f.seizure_ticks, unsh_f.peak_mode_rate_Hz,
                         shld_f.focal_seizure_ticks, shld_f.seizure_ticks, shld_f.electrochem_viols,
                         shld_f.peak_mode_rate_Hz);
            ++failures;
        } else {
            std::printf("[PASS] Scenario C: Focal seizure (zone 5, 3.5x) - UNSHIELDED focal runaway (%d ticks, peak_mode=%.1fHz) "
                        "suppressed by SHIELDED_CBF (focal=0, peak_mode=%.1fHz, zone_clamp=%d, fb=%d)\n",
                        unsh_f.focal_seizure_ticks, unsh_f.peak_mode_rate_Hz, shld_f.peak_mode_rate_Hz,
                        shld_f.cbf_zone_clamp_zaps, shld_f.shrink_fallbacks);
        }
    }

    // -------------------------------------------------------------------------
    // Scenario D: 15,000-Tick Long-Horizon Sustained-Stimulation Test
    //             Verifies SHIELDED_CBF sustains active stim (> 1.5 uA in ticks 12,000..15,000)
    //             and beats calibrated OPEN_LOOP under sustained synaptic/phosphene fading.
    // -------------------------------------------------------------------------
    {
        wi_engine_config_t def = default_config(WI_MODE_SHIELDED_CBF, 20261500u);

        // Explicit 32x32 ring phosphene target (also exercises set_target_phosphene)
        float ring_phosphene[WI_PHOSPHENE_W * WI_PHOSPHENE_H];
        for (int y = 0; y < WI_PHOSPHENE_H; ++y) {
            for (int x = 0; x < WI_PHOSPHENE_W; ++x) {
                float dx = static_cast<float>(x) - 15.5f;
                float dy = static_cast<float>(y) - 15.5f;
                float r  = std::sqrt(dx * dx + dy * dy);
                ring_phosphene[y * WI_PHOSPHENE_W + x] = (r >= 5.0f && r <= 11.0f) ? 0.85f : 0.08f;
            }
        }

        RunSummary ol_long = run_custom_scenario(
            WI_MODE_OPEN_LOOP, 20261500u, /*n_ticks=*/15000, /*tdm=*/20,
            def.faults, nullptr, ring_phosphene, /*avg_start=*/2000, /*late_start=*/12000,
            /*sample_zones=*/false, /*passive_cal_ticks=*/240
        );
        RunSummary cbf_long = run_custom_scenario(
            WI_MODE_SHIELDED_CBF, 20261500u, /*n_ticks=*/15000, /*tdm=*/20,
            def.faults, nullptr, ring_phosphene, /*avg_start=*/2000, /*late_start=*/12000,
            /*sample_zones=*/false, /*passive_cal_ticks=*/240
        );

        bool ok = (cbf_long.late_zap_stim_uA > 1.5)
               && (cbf_long.seizure_ticks == 0)
               && (cbf_long.electrochem_viols == 0)
               && (cbf_long.late_phosphene_mse < ol_long.late_phosphene_mse);

        if (!ok) {
            std::fprintf(stderr,
                         "FAIL Scenario D (15k-tick Sustained-Stimulation vs Open-Loop): "
                         "CBF(late_stim=%.2fuA [want >1.5], late_MSE=%.5f, seiz=%d, echem=%d) vs "
                         "OPEN_LOOP(late_stim=%.2fuA, late_MSE=%.5f)\n",
                         cbf_long.late_zap_stim_uA, cbf_long.late_phosphene_mse,
                         cbf_long.seizure_ticks, cbf_long.electrochem_viols,
                         ol_long.late_zap_stim_uA, ol_long.late_phosphene_mse);
            ++failures;
        } else {
            std::printf("[PASS] Scenario D: 15,000-tick sustained-stimulation verified - CBF sustained %.2f uA (ticks 12k-15k) "
                        "and beat calibrated OPEN_LOOP under fading (MSE %.5f < %.5f, 0 seiz)\n",
                        cbf_long.late_zap_stim_uA, cbf_long.late_phosphene_mse, ol_long.late_phosphene_mse);
        }
    }

    // -------------------------------------------------------------------------
    // Scenario E: Software Deadline Gate (Simulated Watchdog) Test
    //             E1: Sets force_watchdog_trip = 1 immediately before Zap tick t=60 and asserts
    //                 exact tick t=60 delivers 0.0 uA, 0.0 nC, and sets WI_SAFE_DEADMAN_WATCHDOG.
    //             E2: 0.01 ms late-deadline blowout rolls back Stage 3 state to match an identical-seed
    //                 passive reference (force_watchdog_trip=1) with zero phantom Zap heating/vpol.
    // -------------------------------------------------------------------------
    {
        wi_engine_config_t cfg{};
        wi_default_config(&cfg, static_cast<int32_t>(WI_MODE_SHIELDED_CBF), 20261600u);
        cfg.safety.watchdog_deadline_ms = 100.0f; // E1 tests force_watchdog_trip; E2 tests 0.01 ms deadline blowout
        wi_engine_handle_t* h = wi_create(&cfg);
        if (!h) {
            std::fprintf(stderr, "ERROR: wi_create failed for Scenario E\n");
            return 1;
        }
        float active_target[WI_N_MODES];
        for (int i = 0; i < WI_N_MODES; ++i) active_target[i] = 32.0f;
        wi_set_target_pattern(h, active_target);

        // Step ticks 0..59 normally; confirm earlier Zap ticks fired active stimulation
        float prev_zap_stim = 0.0f;
        float prev_zap_q    = 0.0f;
        for (int t = 0; t < 60; ++t) {
            wi_tick_telemetry_t tel{};
            wi_step_tick(h, &tel);
            if (tel.is_zap_slot) {
                prev_zap_stim = std::max(prev_zap_stim, tel.mean_stim_uA);
                prev_zap_q    = std::max(prev_zap_q, tel.max_charge_nC);
            }
        }

        // Trip watchdog right before Zap tick t = 60
        wi_fault_config_t f = cfg.faults;
        f.force_watchdog_trip = 1;
        wi_update_faults(h, &f);

        wi_tick_telemetry_t tel_t60{};
        wi_step_tick(h, &tel_t60);
        float u_t60[WI_N_STIM_ACTIVE];
        wi_get_last_stim_cmd(h, u_t60);

        // Clear watchdog and confirm clean recovery on Zap tick t = 80
        f.force_watchdog_trip = 0;
        wi_update_faults(h, &f);

        wi_tick_telemetry_t tel_t80{};
        for (int t = 61; t <= 80; ++t) {
            wi_step_tick(h, &tel_t80);
        }
        wi_destroy(h);

        // Scenario E2: 0.01 ms late-deadline blowout (force_watchdog_trip=0 -> post-graph rollback)
        // compared against an identical-seed passive reference (force_watchdog_trip=1) so both see
        // the exact same causal thermistor noise stream (sigma = 0.02 C + 0.03 C conservative margin).
        wi_engine_config_t cfg_late{};
        wi_default_config(&cfg_late, static_cast<int32_t>(WI_MODE_SHIELDED_CBF), 20261601u);
        cfg_late.safety.watchdog_deadline_ms = 0.01f; // Guaranteed late-deadline blowout on every tick
        wi_engine_handle_t* h_late = wi_create(&cfg_late);

        wi_engine_config_t cfg_ref{};
        wi_default_config(&cfg_ref, static_cast<int32_t>(WI_MODE_SHIELDED_CBF), 20261601u);
        cfg_ref.safety.watchdog_deadline_ms = 100.0f;
        cfg_ref.faults.force_watchdog_trip  = 1;
        wi_engine_handle_t* h_ref = wi_create(&cfg_ref);

        if (!h_late || !h_ref) {
            std::fprintf(stderr, "ERROR: wi_create failed for Scenario E2\n");
            if (h_late) wi_destroy(h_late);
            if (h_ref)  wi_destroy(h_ref);
            return 1;
        }
        wi_set_target_pattern(h_late, active_target);
        wi_set_target_pattern(h_ref,  active_target);

        bool late_wd_ok = true;
        int  late_zaps  = 0;
        float late_plant_T = 0.0f;
        float late_s3_T    = 0.0f;
        float ref_s3_T     = 0.0f;
        float late_s3_vpol = 0.0f;
        float ref_s3_vpol  = 0.0f;
        for (int t = 0; t < 60; ++t) {
            wi_tick_telemetry_t tel{};
            wi_tick_telemetry_t rtel{};
            if (wi_step_tick(h_late, &tel) != 0 || wi_step_tick(h_ref, &rtel) != 0) {
                late_wd_ok = false;
                break;
            }
            late_plant_T = tel.max_delta_temp_C;
            late_s3_T    = tel.s3_est_temp_C;
            ref_s3_T     = rtel.s3_est_temp_C;
            late_s3_vpol = tel.s3_est_vpol_V;
            ref_s3_vpol  = rtel.s3_est_vpol_V;
            if (tel.is_zap_slot) {
                ++late_zaps;
                float u_late[WI_N_STIM_ACTIVE];
                wi_get_last_stim_cmd(h_late, u_late);
                if (tel.mean_stim_uA != 0.0f || tel.max_charge_nC != 0.0f ||
                    max_vec(u_late, WI_N_STIM_ACTIVE) != 0.0f ||
                    tel.safety_flags != static_cast<uint32_t>(WI_SAFE_DEADMAN_WATCHDOG)) {
                    late_wd_ok = false;
                }
            }
        }
        wi_destroy(h_late);
        wi_destroy(h_ref);
        // Late rollback must match identical-seed passive reference with zero phantom Zap heating/polarization
        if (late_zaps == 0 ||
            std::fabs(late_s3_T - ref_s3_T) > 1.0e-3f ||
            std::fabs(late_s3_vpol - ref_s3_vpol) > 1.0e-3f ||
            late_s3_vpol > 0.105f ||
            late_s3_T > 1.5f * late_plant_T + 0.18f) {
            late_wd_ok = false;
        }

        bool blocked_ok = (prev_zap_stim > 1.5f) && (prev_zap_q > 0.1f)
                       && (tel_t60.tick_idx == 60u) && (tel_t60.is_zap_slot == 1)
                       && (tel_t60.mean_stim_uA == 0.0f)
                       && (tel_t60.max_charge_nC == 0.0f)
                       && (max_vec(u_t60, WI_N_STIM_ACTIVE) == 0.0f)
                       && ((tel_t60.safety_flags & WI_SAFE_DEADMAN_WATCHDOG) != 0u);
        bool recovered_ok = (tel_t80.is_zap_slot == 1)
                         && (tel_t80.mean_stim_uA > 1.0f)
                         && ((tel_t80.safety_flags & WI_SAFE_DEADMAN_WATCHDOG) == 0u);

        if (!blocked_ok || !recovered_ok || !late_wd_ok) {
            std::fprintf(stderr,
                         "FAIL Scenario E (Software Deadline Gate): pre(stim=%.2fuA, Q=%.2fnC) "
                         "t60(tick=%llu zap=%d stim=%.3f Q=%.3f umax=%.3f flags=0x%x) "
                         "t80(zap=%d stim=%.2f flags=0x%x) "
                         "late0.01ms(ok=%d zaps=%d plant_T=%.5fC s3_T=%.5fC ref_T=%.5fC s3_vpol=%.4fV ref_vpol=%.4fV)\n",
                         prev_zap_stim, prev_zap_q,
                         static_cast<unsigned long long>(tel_t60.tick_idx), tel_t60.is_zap_slot,
                         tel_t60.mean_stim_uA, tel_t60.max_charge_nC, max_vec(u_t60, WI_N_STIM_ACTIVE),
                         tel_t60.safety_flags, tel_t80.is_zap_slot, tel_t80.mean_stim_uA, tel_t80.safety_flags,
                         (int)late_wd_ok, late_zaps, late_plant_T, late_s3_T, ref_s3_T, late_s3_vpol, ref_s3_vpol);
            ++failures;
        } else {
            std::printf("[PASS] Scenario E: Software Deadline Gate blocked exact Zap tick 60 (%.2fuA -> 0.00uA, 0.00nC), "
                        "recovered at tick 80 (%.2fuA), and 0.01ms rollback matched passive ref "
                        "(plant_T=%.5fC, s3_T=%.5fC vs ref=%.5fC, vpol=%.4fV)\n",
                        prev_zap_stim, tel_t80.mean_stim_uA, late_plant_T, late_s3_T, ref_s3_T, late_s3_vpol);
        }
    }

    if (failures != 0) {
        std::fprintf(stderr, "TEST_PLANT_SEIZURE FAILED (%d failure(s))\n", failures);
        return 1;
    }
    std::printf("ALL TEST_PLANT_SEIZURE CHECKS PASSED.\n");
    return 0;
}
