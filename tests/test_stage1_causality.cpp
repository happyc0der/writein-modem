// Automated Unit Test: Stage 1 Strictly Causal Cleaning, LOCO Spike Preservation & Blanking Toggle.
//
// Verifies three core Stage 1 properties via the public C ABI (wi_replay_stage1_raw_ex):
//   Test 1 (Bit-Exact Causality):
//     Run twice on a 24-ch synthetic ICMS stream (400 ticks = 4,000 samples), adding +8,000 LSB
//     to all samples s >= 2,000 on Run 2. Asserts max |clean1[s] - clean2[s]| == 0.0f
//     (0.000000000 uV) for all s < 2,000 across all 24 channels (both enable_blanking=0 and 1).
//   Test 2 (LOCO Single-Channel Spike Preservation):
//     Inject an isolated -150 uV extracellular spike on a single channel (Ch 10, with a localized
//     rank-4 dipole artifact peaked near Ch 10, plus a cross-probe sweep of Ch 0, 5, 10, 15, 20)
//     during steady-state post-pulse recovery. Asserts >= 75% spike trough amplitude survival
//     relative to the SOS-filtered spike reference (eliminating non-LOCO single-channel erasure).
//   Test 3 (Zero-Blanking vs Blanking Toggle):
//     Verifies enable_blanking=0 leaves zap/saturated samples unblanked while still achieving
//     > 15 dB strictly non-zap post-pulse [+1..+5] artifact rejection on a rank-4 ICMS stream.

#include "writein/types.hpp"
using namespace writein;
#include "writein/c_api.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

constexpr int32_t kTestChannels   = 24;
constexpr int32_t kTestTicks      = 400; // 4,000 samples = 200 ms @ 20 kHz
constexpr int32_t kTestSamples    = kTestTicks * WI_SAMPLES_PER_TICK;
constexpr float   kLsbToUv        = 0.25f;
constexpr int32_t kPulseIpiTicks  = 6;   // 3.00 ms (333 Hz ICMS pulse train)
constexpr int32_t kPulseStartTick = 40;  // 20 ms quiet baseline before train onset

uint32_t xorshift32(uint32_t& s) {
    uint32_t x = s ? s : 0x9E3779B9u;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    s = x;
    return x;
}

float rand_normal(uint32_t& s) {
    float sum = 0.0f;
    for (int i = 0; i < 6; ++i) {
        sum += static_cast<float>(xorshift32(s) >> 8) * (1.0f / 16777216.0f);
    }
    return (sum - 3.0f) * 1.41421356f;
}

// Asymmetric negative-first 16-tap extracellular spike waveform (unit peak negative trough).
void make_spike_waveform(float out_wf[WI_TEMPLATE_TAPS]) {
    float mean = 0.0f;
    for (int k = 0; k < WI_TEMPLATE_TAPS; ++k) {
        const float t_ms = static_cast<float>(k) * 0.05f;
        const float g1 = (t_ms - 0.18f) / 0.075f;
        const float g2 = (t_ms - 0.48f) / 0.14f;
        out_wf[k] = -std::exp(-0.5f * g1 * g1) + 0.42f * std::exp(-0.5f * g2 * g2);
        mean += out_wf[k];
    }
    mean /= static_cast<float>(WI_TEMPLATE_TAPS);
    float max_abs = 0.0f;
    for (int k = 0; k < WI_TEMPLATE_TAPS; ++k) {
        out_wf[k] -= mean;
        max_abs = std::max(max_abs, std::fabs(out_wf[k]));
    }
    const float inv = 1.0f / std::max(max_abs, 1e-8f);
    for (int k = 0; k < WI_TEMPLATE_TAPS; ++k) {
        out_wf[k] *= inv;
    }
}

// Reference 2-section SOS Butterworth bandpass (300-6000 Hz @ 20 kHz, matching Stage 1).
float compute_sos_spike_trough_uV(float spike_amp_uV) {
    constexpr float b10 =  0.93367008f, b11 = -1.86734016f, b12 =  0.93367008f;
    constexpr float a11 = -1.86693727f, a12 =  0.87582632f;
    constexpr float b20 =  0.38598712f, b21 =  0.77197424f, b22 =  0.38598712f;
    constexpr float a21 =  0.33742284f, a22 =  0.20937688f;

    float wf[WI_TEMPLATE_TAPS];
    make_spike_waveform(wf);

    float s1_z1 = 0.0f, s1_z2 = 0.0f, s2_z1 = 0.0f, s2_z2 = 0.0f;
    float min_y = 0.0f;
    for (int k = 0; k < WI_TEMPLATE_TAPS + 8; ++k) {
        const float x = (k < WI_TEMPLATE_TAPS) ? (spike_amp_uV * wf[k]) : 0.0f;
        const float y1 = b10 * x + s1_z1;
        s1_z1 = b11 * x - a11 * y1 + s1_z2;
        s1_z2 = b12 * x - a12 * y1;
        const float y2 = b20 * y1 + s2_z1;
        s2_z1 = b21 * y1 - a21 * y2 + s2_z2;
        s2_z2 = b22 * y1 - a22 * y2;
        min_y = std::min(min_y, y2);
    }
    return min_y;
}

// Synthesize a 24-ch 20 kHz stream with a rank-4 spatially structured ICMS artifact
// (including a localized dipole peaking near Ch 10 to stress-test LOCO spatial projection)
// plus heterogeneous per-channel RC decays, pulse-to-pulse drift, and background noise.
void generate_rank4_24ch_icms(
    uint32_t seed,
    float noise_std_uV,
    std::vector<int16_t>& raw_frames,
    std::vector<int32_t>& stim_mask
) {
    raw_frames.assign(static_cast<size_t>(kTestSamples) * kTestChannels, 0);
    stim_mask.assign(static_cast<size_t>(kTestTicks), 0);

    // 4 linearly independent spatial artifact profiles across the 24-ch linear probe
    float modes[4][kTestChannels];
    for (int c = 0; c < kTestChannels; ++c) {
        const float u = (static_cast<float>(c) - 11.5f) / 11.5f;
        const float d10 = static_cast<float>(c - 10);
        modes[0][c] = 1.0f + 0.25f * u;                                   // Common + linear gradient
        modes[1][c] = u * u - 0.35f;                                      // Quadratic bow
        modes[2][c] = std::sin(3.14159265f * u);                          // Odd spatial dipole
        modes[3][c] = std::exp(-0.5f * (d10 * d10) / (1.8f * 1.8f)) - 0.15f; // Localized mode near Ch 10
    }

    float decay_f[kTestChannels];
    float decay_s[kTestChannels];
    for (int c = 0; c < kTestChannels; ++c) {
        const float tau_f = 0.15f + 0.12f * (0.5f + 0.5f * std::sin(static_cast<float>(c) * 0.41f));
        const float tau_s = 1.10f + 0.75f * (0.5f + 0.5f * std::cos(static_cast<float>(c) * 0.29f));
        decay_f[c] = std::exp(-0.05f / tau_f);
        decay_s[c] = std::exp(-0.05f / tau_s);
    }

    float art_f[kTestChannels]{};
    float art_s[kTestChannels]{};
    uint32_t rng = seed;
    int pulse_idx = 0;

    for (int32_t t = 0; t < kTestTicks; ++t) {
        const bool is_zap = (t >= kPulseStartTick) && (((t - kPulseStartTick) % kPulseIpiTicks) == 0);
        stim_mask[static_cast<size_t>(t)] = is_zap ? 1 : 0;

        float m_amp[4]{};
        if (is_zap) {
            const float p = static_cast<float>(pulse_idx);
            m_amp[0] = 3600.0f * (1.0f + 0.12f * std::sin(0.21f * p));
            m_amp[1] = 1500.0f * (1.0f + 0.18f * std::cos(0.31f * p));
            m_amp[2] = 1100.0f * (1.0f + 0.16f * std::sin(0.47f * p + 0.5f));
            m_amp[3] = 1400.0f * (1.0f + 0.20f * std::cos(0.37f * p + 1.1f));
            ++pulse_idx;
        }

        for (int s = 0; s < WI_SAMPLES_PER_TICK; ++s) {
            const int32_t s_abs = t * WI_SAMPLES_PER_TICK + s;
            int16_t* row = raw_frames.data() + static_cast<size_t>(s_abs) * kTestChannels;
            for (int c = 0; c < kTestChannels; ++c) {
                float zap_uV = 0.0f;
                if (is_zap) {
                    float sp = 0.0f;
                    for (int m = 0; m < 4; ++m) sp += m_amp[m] * modes[m][c];
                    if (s < 2) {
                        zap_uV = -1.45f * sp; // Exceeds 3,750 uV clinical blanking threshold on zap samples
                    } else if (s < 4) {
                        zap_uV = 1.15f * sp;
                    } else if (s == 4) {
                        art_f[c] += 0.42f * sp;
                        art_s[c] += 0.30f * sp;
                    }
                }
                art_f[c] *= decay_f[c];
                art_s[c] *= decay_s[c];
                const float val_uV = zap_uV + art_f[c] + art_s[c] + noise_std_uV * rand_normal(rng);
                float q = std::round(val_uV / kLsbToUv);
                q = std::max(-32000.0f, std::min(32000.0f, q));
                row[c] = static_cast<int16_t>(q);
            }
        }
    }
}

double compute_nonzap_post_pulse_rejection_db(
    const std::vector<int16_t>& raw_frames,
    const std::vector<float>& clean_frames,
    const std::vector<int32_t>& stim_mask
) {
    std::vector<uint8_t> post(static_cast<size_t>(kTestTicks), 0u);
    for (int32_t t = 0; t < kTestTicks; ++t) {
        if (stim_mask[static_cast<size_t>(t)] != 0) {
            for (int32_t d = 1; d <= 5; ++d) {
                if (t + d < kTestTicks && stim_mask[static_cast<size_t>(t + d)] == 0) {
                    post[static_cast<size_t>(t + d)] = 1u;
                }
            }
        }
    }
    double p_raw = 0.0;
    double p_cln = 0.0;
    size_t count = 0;
    for (int32_t t = 0; t < kTestTicks; ++t) {
        if (!post[static_cast<size_t>(t)]) continue;
        for (int s = 0; s < WI_SAMPLES_PER_TICK; ++s) {
            const size_t base = static_cast<size_t>(t * WI_SAMPLES_PER_TICK + s) * kTestChannels;
            for (int c = 0; c < kTestChannels; ++c) {
                const double r_uV = static_cast<double>(raw_frames[base + c]) * static_cast<double>(kLsbToUv);
                const double c_uV = static_cast<double>(clean_frames[base + c]);
                p_raw += r_uV * r_uV;
                p_cln += c_uV * c_uV;
                ++count;
            }
        }
    }
    if (count == 0) return 0.0;
    p_raw = p_raw / static_cast<double>(count) + 1e-9;
    p_cln = p_cln / static_cast<double>(count) + 1e-9;
    return 10.0 * std::log10(p_raw / p_cln);
}

} // namespace

int main() {
    int failures = 0;

    // -------------------------------------------------------------------------
    // Test 1: Bit-Exact Causality (0.000000000 uV future perturbation for s < 2,000)
    // -------------------------------------------------------------------------
    {
        std::vector<int16_t> raw1;
        std::vector<int32_t> mask;
        generate_rank4_24ch_icms(20260401u, 14.0f, raw1, mask);

        std::vector<int16_t> raw2 = raw1;
        constexpr int32_t kSplitSample = 2000;
        for (int32_t s = kSplitSample; s < kTestSamples; ++s) {
            for (int c = 0; c < kTestChannels; ++c) {
                const size_t idx = static_cast<size_t>(s) * kTestChannels + static_cast<size_t>(c);
                const int32_t v = static_cast<int32_t>(raw2[idx]) + 8000;
                raw2[idx] = static_cast<int16_t>(std::max(-32768, std::min(32767, v)));
            }
        }

        bool test1_ok = true;
        for (int blank_mode = 0; blank_mode <= 1; ++blank_mode) {
            std::vector<float> clean1(raw1.size(), 0.0f);
            std::vector<float> clean2(raw2.size(), 0.0f);
            wi_stage1_bench_t b1{};
            wi_stage1_bench_t b2{};

            const int32_t rc1 = wi_replay_stage1_raw_ex(
                raw1.data(), mask.data(), kTestChannels, kTestTicks, blank_mode,
                clean1.data(), nullptr, &b1
            );
            const int32_t rc2 = wi_replay_stage1_raw_ex(
                raw2.data(), mask.data(), kTestChannels, kTestTicks, blank_mode,
                clean2.data(), nullptr, &b2
            );
            if (rc1 != 0 || rc2 != 0) {
                std::fprintf(stderr, "FAIL Test 1 (blank=%d): wi_replay_stage1_raw_ex rc=(%d,%d)\n",
                             blank_mode, rc1, rc2);
                test1_ok = false;
                continue;
            }

            float max_past_diff = 0.0f;
            float max_future_diff = 0.0f;
            bool all_finite = true;
            for (int32_t s = 0; s < kTestSamples; ++s) {
                for (int c = 0; c < kTestChannels; ++c) {
                    const size_t idx = static_cast<size_t>(s) * kTestChannels + static_cast<size_t>(c);
                    if (!std::isfinite(clean1[idx]) || !std::isfinite(clean2[idx])) {
                        all_finite = false;
                    }
                    const float d = std::fabs(clean1[idx] - clean2[idx]);
                    if (s < kSplitSample) {
                        max_past_diff = std::max(max_past_diff, d);
                    } else {
                        max_future_diff = std::max(max_future_diff, d);
                    }
                }
            }

            if (!all_finite || max_past_diff != 0.0f || max_future_diff < 5.0f) {
                std::fprintf(stderr,
                             "FAIL Test 1 (Causality, blank=%d): finite=%d max_past_diff=%.9f uV (want 0.0) "
                             "max_future_diff=%.3f uV (want >= 5.0)\n",
                             blank_mode, static_cast<int>(all_finite), max_past_diff, max_future_diff);
                test1_ok = false;
            } else {
                std::printf("[PASS] Test 1 (blank=%d): Bit-exact causality verified "
                            "(max_past_diff=%.9f uV for s < %d, max_future_diff=%.2f uV for s >= %d)\n",
                            blank_mode, max_past_diff, kSplitSample, max_future_diff, kSplitSample);
            }
        }
        if (!test1_ok) ++failures;
    }

    // -------------------------------------------------------------------------
    // Test 2: LOCO Single-Channel Spike Preservation (>= 75% survival on Ch 10 & sweep)
    // -------------------------------------------------------------------------
    {
        std::vector<int16_t> raw_base;
        std::vector<int32_t> mask;
        // Low noise so isolated -150 uV spike amplitude survival is measured cleanly
        generate_rank4_24ch_icms(20260402u, 2.0f, raw_base, mask);

        std::vector<float> clean_base(raw_base.size(), 0.0f);
        wi_stage1_bench_t b_base{};
        const int32_t rc_base = wi_replay_stage1_raw_ex(
            raw_base.data(), mask.data(), kTestChannels, kTestTicks, /*enable_blanking=*/0,
            clean_base.data(), nullptr, &b_base
        );
        if (rc_base != 0) {
            std::fprintf(stderr, "FAIL Test 2: base wi_replay_stage1_raw_ex failed (rc=%d)\n", rc_base);
            ++failures;
        } else {
            constexpr float kSpikeAmpUv = 150.0f;
            float wf[WI_TEMPLATE_TAPS];
            make_spike_waveform(wf);
            const float ref_trough = compute_sos_spike_trough_uV(kSpikeAmpUv); // Negative uV

            // Inject mid post-pulse recovery (k = 25 samples = 1.25 ms after pulse #18 onset)
            // when all 4 LOCO CCIPCA modes and prior-pulse templates are in steady state.
            const int32_t steady_pulse_tick = kPulseStartTick + 18 * kPulseIpiTicks;
            const int32_t s_inj = steady_pulse_tick * WI_SAMPLES_PER_TICK + 25;

            const int test_chs[] = {0, 5, 10, 15, 20};
            float min_surv_pct = 1000.0f;
            float ch10_surv_pct = 0.0f;
            bool all_ok = true;

            for (int ch : test_chs) {
                std::vector<int16_t> raw_spk = raw_base;
                for (int k = 0; k < WI_TEMPLATE_TAPS; ++k) {
                    const size_t idx = static_cast<size_t>(s_inj + k) * kTestChannels + static_cast<size_t>(ch);
                    const int32_t delta = static_cast<int32_t>(std::round((kSpikeAmpUv * wf[k]) / kLsbToUv));
                    const int32_t v = static_cast<int32_t>(raw_spk[idx]) + delta;
                    raw_spk[idx] = static_cast<int16_t>(std::max(-32000, std::min(32000, v)));
                }

                std::vector<float> clean_spk(raw_spk.size(), 0.0f);
                wi_stage1_bench_t b_spk{};
                const int32_t rc_spk = wi_replay_stage1_raw_ex(
                    raw_spk.data(), mask.data(), kTestChannels, kTestTicks, /*enable_blanking=*/0,
                    clean_spk.data(), nullptr, &b_spk
                );
                if (rc_spk != 0) {
                    std::fprintf(stderr, "FAIL Test 2 (Ch %d): replay failed rc=%d\n", ch, rc_spk);
                    all_ok = false;
                    continue;
                }

                float min_diff = 0.0f;
                for (int k = 0; k < WI_TEMPLATE_TAPS + 6; ++k) {
                    const size_t idx = static_cast<size_t>(s_inj + k) * kTestChannels + static_cast<size_t>(ch);
                    min_diff = std::min(min_diff, clean_spk[idx] - clean_base[idx]);
                }
                const float surv_pct = (ref_trough < -1.0f) ? (100.0f * (min_diff / ref_trough)) : 0.0f;
                min_surv_pct = std::min(min_surv_pct, surv_pct);
                if (ch == 10) ch10_surv_pct = surv_pct;
                if (surv_pct < 75.0f) {
                    std::fprintf(stderr,
                                 "FAIL Test 2 (LOCO Ch %d): survival=%.2f%% < 75.0%% (min_diff=%.2f uV vs ref=%.2f uV)\n",
                                 ch, surv_pct, min_diff, ref_trough);
                    all_ok = false;
                }
            }

            if (!all_ok) {
                ++failures;
            } else {
                std::printf("[PASS] Test 2: LOCO single-channel -150 uV spike survival verified "
                            "(Ch 10=%.1f%%, min across [0,5,10,15,20]=%.1f%% >= 75.0%%, ref_trough=%.1f uV)\n",
                            ch10_surv_pct, min_surv_pct, ref_trough);
            }
        }
    }

    // -------------------------------------------------------------------------
    // Test 3: Zero-Blanking vs Blanking Toggle (0 blanked samples & > 15 dB rejection)
    // -------------------------------------------------------------------------
    {
        std::vector<int16_t> raw;
        std::vector<int32_t> mask;
        generate_rank4_24ch_icms(20260403u, 14.0f, raw, mask);

        std::vector<float> clean_b0(raw.size(), 0.0f);
        std::vector<float> clean_b1(raw.size(), 0.0f);
        wi_stage1_bench_t bench_b0{};
        wi_stage1_bench_t bench_b1{};

        const int32_t rc0 = wi_replay_stage1_raw_ex(
            raw.data(), mask.data(), kTestChannels, kTestTicks, /*enable_blanking=*/0,
            clean_b0.data(), nullptr, &bench_b0
        );
        const int32_t rc1 = wi_replay_stage1_raw_ex(
            raw.data(), mask.data(), kTestChannels, kTestTicks, /*enable_blanking=*/1,
            clean_b1.data(), nullptr, &bench_b1
        );

        const double rej_b0_ext = compute_nonzap_post_pulse_rejection_db(raw, clean_b0, mask);
        const double rej_b1_ext = compute_nonzap_post_pulse_rejection_db(raw, clean_b1, mask);

        // Verify enable_blanking=0 leaves pulse-0 saturated zap samples unblanked while
        // enable_blanking=1 zeroes them (s=0..3 on the first pulse where template is still zero).
        const int32_t p0_s0 = kPulseStartTick * WI_SAMPLES_PER_TICK;
        double zap0_pow_b0 = 0.0;
        double zap0_pow_b1 = 0.0;
        int exact_zero_zap0_b0 = 0;
        int sat_zap_samples = 0;
        for (int s = 0; s < 4; ++s) {
            for (int c = 0; c < kTestChannels; ++c) {
                const size_t idx = static_cast<size_t>(p0_s0 + s) * kTestChannels + static_cast<size_t>(c);
                const float v0 = clean_b0[idx];
                const float v1 = clean_b1[idx];
                zap0_pow_b0 += static_cast<double>(v0) * static_cast<double>(v0);
                zap0_pow_b1 += static_cast<double>(v1) * static_cast<double>(v1);
                if (v0 == 0.0f) ++exact_zero_zap0_b0;
                if (std::abs(static_cast<int>(raw[idx])) > 15000) ++sat_zap_samples;
            }
        }
        const double zap0_rms_b0 = std::sqrt(zap0_pow_b0 / static_cast<double>(4 * kTestChannels));
        const double zap0_rms_b1 = std::sqrt(zap0_pow_b1 / static_cast<double>(4 * kTestChannels));

        const bool ok = (rc0 == 0) && (rc1 == 0)
                     && (sat_zap_samples > 0)
                     && (exact_zero_zap0_b0 == 0)
                     && (zap0_rms_b0 > 50.0)
                     && (zap0_rms_b0 > 2.0 * zap0_rms_b1)
                     && (rej_b0_ext > 15.0)
                     && (bench_b0.artifact_rejection_dB > 15.0f)
                     && (rej_b1_ext > 15.0);

        if (!ok) {
            std::fprintf(stderr,
                         "FAIL Test 3 (Zero-Blanking vs Blanking): rc=(%d,%d) sat_zap=%d zero_b0=%d "
                         "zap0_rms=(b0=%.2f uV, b1=%.2f uV) rej_b0=(ext=%.2f dB, int=%.2f dB) rej_b1=%.2f dB\n",
                         rc0, rc1, sat_zap_samples, exact_zero_zap0_b0,
                         zap0_rms_b0, zap0_rms_b1, rej_b0_ext, bench_b0.artifact_rejection_dB, rej_b1_ext);
            ++failures;
        } else {
            std::printf("[PASS] Test 3: Zero-blanking toggle verified (zero_b0=0, zap0_rms b0=%.1f uV vs b1=%.1f uV, "
                        "rank-4 non-zap rejection b0=%.2f dB [int=%.2f dB] > 15 dB, b1=%.2f dB)\n",
                        zap0_rms_b0, zap0_rms_b1, rej_b0_ext, bench_b0.artifact_rejection_dB, rej_b1_ext);
        }
    }

    if (failures != 0) {
        std::fprintf(stderr, "TEST_STAGE1_CAUSALITY FAILED (%d failure(s))\n", failures);
        return 1;
    }
    std::printf("ALL TEST_STAGE1_CAUSALITY CHECKS PASSED.\n");
    return 0;
}
