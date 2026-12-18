// Standalone Stage-1 Causal Demixer Replay CLI (1..1,024-ch 20 kHz streams).
// Streams raw int16 N-channel (1..1024) 20 kHz chunks ([n_ticks * 10, n_channels]) through
// wi_replay_stage1_raw_ex and reports real-time throughput, latency quantiles, and
// strictly non-zap post-pulse artifact rejection (dB).

#include "writein/types.hpp"
using namespace writein;
#include "writein/c_api.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

void print_usage(const char* prog) {
    std::printf(
        "Usage: %s [options]\n"
        "  --raw PATH          Binary int16 file of shape [n_ticks * 10, n_channels]\n"
        "  --mask PATH         Optional binary int32 file of shape [n_ticks] (1=zap tick)\n"
        "  --channels C        Native channel count in 1..1024 (default: 1024; e.g. 24 for macaque ERAASR)\n"
        "  --no-blanking       Disable Zap-sample blanking (pure causal subtraction ablation)\n"
        "  --ticks N           Optional cap on number of ticks to replay\n"
        "  --tdm P             Optional periodic stim mask period if --mask omitted (default: 0=none)\n"
        "  --synthetic N       Generate N ticks of synthetic N-ch 20 kHz ICMS+spike stream if --raw omitted\n"
        "  --out-clean PATH    Optional output float32 binary for cleaned spike-band frames\n"
        "  --out-spikes PATH   Optional output float32 binary for per-tick spike counts\n"
        "  --help              Show this help\n",
        prog
    );
}

uint32_t xorshift32(uint32_t& s) {
    uint32_t x = s ? s : 0x9E3779B9u;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    s = x;
    return x;
}

float rand_normal_approx(uint32_t& s) {
    // Fast Irwin-Hall(6) approximate N(0, 1)
    float sum = 0.0f;
    for (int i = 0; i < 6; ++i) {
        sum += static_cast<float>(xorshift32(s) >> 8) * (1.0f / 16777216.0f);
    }
    return (sum - 3.0f) * 1.41421356f;
}

void generate_synthetic_stream(
    int32_t n_channels,
    int32_t n_ticks,
    int32_t tdm_period,
    std::vector<int16_t>& raw_frames,
    std::vector<int32_t>& stim_mask
) {
    const size_t frame_elems = static_cast<size_t>(WI_SAMPLES_PER_TICK) * static_cast<size_t>(n_channels);
    raw_frames.assign(static_cast<size_t>(n_ticks) * frame_elems, 0);
    stim_mask.assign(static_cast<size_t>(n_ticks), 0);

    // Heterogeneous per-channel RC decays decoupled from fixed filter poles.
    std::vector<float> art_fast(static_cast<size_t>(n_channels), 0.0f);
    std::vector<float> art_slow(static_cast<size_t>(n_channels), 0.0f);
    std::vector<float> decay_fast(static_cast<size_t>(n_channels), 0.0f);
    std::vector<float> decay_slow(static_cast<size_t>(n_channels), 0.0f);
    for (int c = 0; c < n_channels; ++c) {
        float tau_f = 0.16f + 0.10f * (0.5f + 0.5f * std::sin(static_cast<float>(c) * 0.27f));
        float tau_s = 1.15f + 0.65f * (0.5f + 0.5f * std::cos(static_cast<float>(c) * 0.19f));
        decay_fast[static_cast<size_t>(c)] = std::exp(-0.05f / tau_f);
        decay_slow[static_cast<size_t>(c)] = std::exp(-0.05f / tau_s);
    }

    uint32_t rng = 20261215u;
    for (int32_t t = 0; t < n_ticks; ++t) {
        bool is_zap = (tdm_period > 0) && ((t % tdm_period) == 0);
        stim_mask[static_cast<size_t>(t)] = is_zap ? 1 : 0;

        if (is_zap) {
            for (int c = 0; c < n_channels; ++c) {
                float spatial = 1.0f + 0.35f * std::sin(static_cast<float>(c) * 0.13f);
                art_fast[static_cast<size_t>(c)] += 4500.0f * spatial;
                art_slow[static_cast<size_t>(c)] += 1200.0f * spatial;
            }
        }

        int16_t* frame = raw_frames.data() + static_cast<size_t>(t) * frame_elems;
        for (int s = 0; s < WI_SAMPLES_PER_TICK; ++s) {
            int16_t* row = frame + static_cast<size_t>(s) * static_cast<size_t>(n_channels);
            for (int c = 0; c < n_channels; ++c) {
                art_fast[static_cast<size_t>(c)] *= decay_fast[static_cast<size_t>(c)];
                art_slow[static_cast<size_t>(c)] *= decay_slow[static_cast<size_t>(c)];
                float val = art_fast[static_cast<size_t>(c)] + art_slow[static_cast<size_t>(c)]
                          + 18.0f * rand_normal_approx(rng);
                if ((xorshift32(rng) & 1023u) == 0u) {
                    val -= 280.0f;
                }
                if (val > 32767.0f) val = 32767.0f;
                if (val < -32768.0f) val = -32768.0f;
                row[c] = static_cast<int16_t>(val);
            }
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    std::string raw_path;
    std::string mask_path;
    std::string out_clean_path;
    std::string out_spikes_path;
    int32_t n_channels      = WI_N_CHANNELS;
    int32_t enable_blanking = 1;
    int32_t max_ticks       = 0;
    int32_t tdm_override    = -1;
    int32_t synthetic_ticks = 0;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need_val = [&](const char* opt) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", opt);
                std::exit(2);
            }
            return argv[++i];
        };

        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "--raw") {
            raw_path = need_val("--raw");
        } else if (arg == "--mask") {
            mask_path = need_val("--mask");
        } else if (arg == "--channels") {
            n_channels = std::atoi(need_val("--channels"));
        } else if (arg == "--no-blanking") {
            enable_blanking = 0;
        } else if (arg == "--ticks") {
            max_ticks = std::atoi(need_val("--ticks"));
        } else if (arg == "--tdm") {
            tdm_override = std::atoi(need_val("--tdm"));
        } else if (arg == "--synthetic") {
            synthetic_ticks = std::atoi(need_val("--synthetic"));
        } else if (arg == "--out-clean") {
            out_clean_path = need_val("--out-clean");
        } else if (arg == "--out-spikes") {
            out_spikes_path = need_val("--out-spikes");
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
            print_usage(argv[0]);
            return 2;
        }
    }

    if (n_channels < 1 || n_channels > WI_N_CHANNELS) {
        std::fprintf(stderr, "ERROR: --channels must be in 1..%d\n", WI_N_CHANNELS);
        return 2;
    }

    const size_t frame_elems = static_cast<size_t>(WI_SAMPLES_PER_TICK) * static_cast<size_t>(n_channels);
    const size_t tick_bytes  = frame_elems * sizeof(int16_t);

    std::vector<int16_t> raw_frames;
    std::vector<int32_t> stim_mask;
    int32_t n_ticks = 0;

    if (raw_path.empty()) {
        if (synthetic_ticks <= 0) {
            synthetic_ticks = 2000;
        }
        int32_t synth_tdm = (tdm_override >= 0) ? tdm_override : WI_TDM_PERIOD_TICKS;
        n_ticks = synthetic_ticks;
        std::printf("No --raw file provided; generating %d synthetic %d-ch 20 kHz ticks (TDM=%d)...\n",
                    n_ticks, n_channels, synth_tdm);
        generate_synthetic_stream(n_channels, n_ticks, synth_tdm, raw_frames, stim_mask);
    } else {
        std::ifstream ifs(raw_path, std::ios::binary | std::ios::ate);
        if (!ifs) {
            std::fprintf(stderr, "ERROR: cannot open raw stream file: %s\n", raw_path.c_str());
            return 1;
        }
        std::streamsize file_bytes = ifs.tellg();
        if (file_bytes < static_cast<std::streamsize>(tick_bytes)) {
            std::fprintf(stderr, "ERROR: raw file too small (%lld bytes < 1 tick = %zu bytes)\n",
                         static_cast<long long>(file_bytes), tick_bytes);
            return 1;
        }
        int32_t avail_ticks = static_cast<int32_t>(static_cast<size_t>(file_bytes) / tick_bytes);
        n_ticks = (max_ticks > 0 && max_ticks < avail_ticks) ? max_ticks : avail_ticks;

        raw_frames.resize(static_cast<size_t>(n_ticks) * frame_elems);
        ifs.seekg(0, std::ios::beg);
        ifs.read(reinterpret_cast<char*>(raw_frames.data()),
                 static_cast<std::streamsize>(raw_frames.size() * sizeof(int16_t)));
        if (!ifs) {
            std::fprintf(stderr, "ERROR: failed reading %d ticks from %s\n", n_ticks, raw_path.c_str());
            return 1;
        }

        stim_mask.assign(static_cast<size_t>(n_ticks), 0);
        if (!mask_path.empty()) {
            std::ifstream mfs(mask_path, std::ios::binary);
            if (!mfs) {
                std::fprintf(stderr, "ERROR: cannot open stim mask file: %s\n", mask_path.c_str());
                return 1;
            }
            mfs.read(reinterpret_cast<char*>(stim_mask.data()),
                     static_cast<std::streamsize>(stim_mask.size() * sizeof(int32_t)));
            if (!mfs) {
                std::fprintf(stderr, "WARNING: stim mask file shorter than %d ticks; remaining padded with 0\n",
                             n_ticks);
            }
        } else if (tdm_override > 0) {
            for (int32_t t = 0; t < n_ticks; ++t) {
                stim_mask[static_cast<size_t>(t)] = ((t % tdm_override) == 0) ? 1 : 0;
            }
        }
    }

    std::vector<float> clean_frames;
    std::vector<float> spike_counts;
    if (!out_clean_path.empty()) {
        clean_frames.resize(static_cast<size_t>(n_ticks) * frame_elems);
    }
    if (!out_spikes_path.empty()) {
        spike_counts.resize(static_cast<size_t>(n_ticks) * static_cast<size_t>(n_channels));
    }

    wi_stage1_bench_t bench{};
    int32_t rc = wi_replay_stage1_raw_ex(
        raw_frames.data(),
        stim_mask.data(),
        n_channels,
        n_ticks,
        enable_blanking,
        clean_frames.empty() ? nullptr : clean_frames.data(),
        spike_counts.empty() ? nullptr : spike_counts.data(),
        &bench
    );
    if (rc != 0) {
        std::fprintf(stderr, "ERROR: wi_replay_stage1_raw_ex failed (rc=%d)\n", rc);
        return 1;
    }

    if (!out_clean_path.empty()) {
        std::ofstream ofs(out_clean_path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(clean_frames.data()),
                  static_cast<std::streamsize>(clean_frames.size() * sizeof(float)));
    }
    if (!out_spikes_path.empty()) {
        std::ofstream ofs(out_spikes_path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(spike_counts.data()),
                  static_cast<std::streamsize>(spike_counts.size() * sizeof(float)));
    }

    const double bio_sec    = static_cast<double>(bench.n_ticks) * 0.0005;
    const double rt_p50     = (bench.p50_ms > 1e-9) ? (0.50 / bench.p50_ms) : 0.0;
    const double rt_p99     = (bench.p99_ms > 1e-9) ? (0.50 / bench.p99_ms) : 0.0;
    const double rate_hz_ch = (bio_sec > 1e-9 && bench.n_channels > 0)
                                  ? (static_cast<double>(bench.total_spikes_detected)
                                     / (bio_sec * static_cast<double>(bench.n_channels)))
                                  : 0.0;

    std::printf("===========================================================================\n");
    std::printf(" writein-modem Stage-1 Causal Artifact Cleaner & Replay Benchmark\n");
    std::printf("===========================================================================\n");
    std::printf(" Source             : %s\n", raw_path.empty() ? "<synthetic 20 kHz>" : raw_path.c_str());
    std::printf(" Channels / Ticks   : %d ch (native) | %d ticks (%.3f s bio-time) | Blanking: %s\n",
                bench.n_channels, bench.n_ticks, bio_sec, enable_blanking ? "ON" : "OFF");
    std::printf("---------------------------------------------------------------------------\n");
    std::printf(" Latency (ms/tick)  : p50=%.4f | p99=%.4f | p99.9=%.4f | max=%.4f\n",
                bench.p50_ms, bench.p99_ms, bench.p999_ms, bench.max_ms);
    std::printf(" Real-Time Factor   : %.2fx real-time (p50) | %.2fx real-time (p99)\n",
                rt_p50, rt_p99);
    std::printf(" Post-Pulse Reject  : %.2f dB (strictly non-zap post-pulse ticks [+1..+5])\n",
                bench.artifact_rejection_dB);
    std::printf(" Spikes Detected    : %.0f total (%.2f Hz/ch mean)\n",
                bench.total_spikes_detected, rate_hz_ch);
    std::printf("===========================================================================\n");
    return 0;
}
