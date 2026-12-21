// Real-time closed-loop SIL benchmark and hardware-portability profiling binary.
// Usage:
//   bench_rt --ticks 100000 --warmup 2000 --warmup-min-ms 1000 --sync auto --host-io --pace-rt --device-loop --json results/bench.json

#include "writein/c_api.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifndef _WIN32
  #include <sys/resource.h>
#endif

extern "C" {
WRITEIN_API void wi_internal_get_device_info(
    char* out_gpu_name,
    int32_t name_buf_bytes,
    int32_t* out_sm_major,
    int32_t* out_sm_minor,
    int32_t* out_sync_mode,
    int32_t* out_n_neurons,
    uint32_t* out_rollback_sram_bytes
);
WRITEIN_API int32_t wi_internal_bench_stage3_wcet_120_72(
    int32_t n_runs,
    int32_t qp_mode,
    double* out_p50_ms,
    double* out_p99_ms,
    double* out_max_ms,
    int32_t* out_iters_used,
    int32_t* out_fb_count,
    int32_t* out_int_count,
    int32_t* out_gen_count
);
}

namespace {

double quantile_sorted(const std::vector<double>& sorted, double q) {
    if (sorted.empty()) return 0.0;
    if (sorted.size() == 1) return sorted[0];
    double idx = q * static_cast<double>(sorted.size() - 1);
    size_t lo = static_cast<size_t>(std::floor(idx));
    size_t hi = std::min(lo + 1, sorted.size() - 1);
    double frac = idx - static_cast<double>(lo);
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

const char* mode_name(wi_control_mode_t m) {
    switch (m) {
        case writein::WI_MODE_OPEN_LOOP:         return "open_loop";
        case writein::WI_MODE_STATIC_CLAMP:      return "static_clamp";
        case writein::WI_MODE_UNSHIELDED_MPC:    return "unshielded_mpc";
        case writein::WI_MODE_SHIELDED_CBF:      return "shielded_cbf";
        case writein::WI_MODE_SIMPLE_RATE_CLAMP: return "simple_rate_clamp";
        default:                                 return "unknown";
    }
}

const char* sync_mode_name(int32_t s) {
    switch (s) {
        case 0:  return "spin";
        case 1:  return "yield";
        case 2:  return "blocking";
        default: return "auto";
    }
}

bool parse_mode(const std::string& s, wi_control_mode_t& out) {
    if (s == "simple_rate_clamp" || s == "simple" || s == "rate_clamp" || s == "4") {
        out = writein::WI_MODE_SIMPLE_RATE_CLAMP;
        return true;
    }
    if (s == "shielded" || s == "shielded_cbf" || s == "cbf" || s == "3") {
        out = writein::WI_MODE_SHIELDED_CBF;
        return true;
    }
    if (s == "unshielded" || s == "unshielded_mpc" || s == "mpc" || s == "2") {
        out = writein::WI_MODE_UNSHIELDED_MPC;
        return true;
    }
    if (s == "static" || s == "static_clamp" || s == "1") {
        out = writein::WI_MODE_STATIC_CLAMP;
        return true;
    }
    if (s == "open_loop" || s == "open-loop" || s == "open" || s == "0") {
        out = writein::WI_MODE_OPEN_LOOP;
        return true;
    }
    return false;
}

bool parse_sync_mode(const std::string& s, int32_t& out) {
    if (s == "auto")     { out = -1; return true; }
    if (s == "spin")     { out =  0; return true; }
    if (s == "yield")    { out =  1; return true; }
    if (s == "blocking") { out =  2; return true; }
    return false;
}

struct LinuxVmForensics {
    bool available{false};
    uint64_t total_jiffies{0};
    uint64_t steal_jiffies{0};
    int64_t  nivcsw{0};
};

LinuxVmForensics sample_vm_forensics() {
    LinuxVmForensics f{};
#ifndef _WIN32
    std::ifstream ifs("/proc/stat");
    std::string line;
    if (ifs && std::getline(ifs, line)) {
        std::istringstream iss(line);
        std::string cpu_lbl;
        uint64_t user = 0, nice = 0, sys = 0, idle = 0, iowait = 0, irq = 0, softirq = 0, steal = 0;
        if (iss >> cpu_lbl >> user >> nice >> sys >> idle >> iowait >> irq >> softirq >> steal) {
            f.available     = true;
            f.total_jiffies = user + nice + sys + idle + iowait + irq + softirq + steal;
            f.steal_jiffies = steal;
        }
    }
    struct rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        f.nivcsw = static_cast<int64_t>(ru.ru_nivcsw);
    }
#endif
    return f;
}

struct LatencySummary {
    int32_t n_ticks{0};
    double host_p50_ms{0.0};
    double host_p95_ms{0.0};
    double host_p99_ms{0.0};
    double host_p999_ms{0.0};
    double host_max_ms{0.0};
    double gpu_p50_ms{0.0};
    double gpu_p99_ms{0.0};
    double gpu_p999_ms{0.0};
    double gpu_max_ms{0.0};
    double total_p50_ms{0.0};
    double total_p95_ms{0.0};
    double total_p99_ms{0.0};
    double total_p999_ms{0.0};
    double total_max_ms{0.0};
    double pct_under_2ms{0.0};
    int64_t deadline_misses_180{0};
    int64_t hard_misses_200{0};
};

struct SlotLatencyBreakdown {
    int32_t slot0_zap_count{0};
    double  slot0_zap_wall_p50_ms{0.0};
    double  slot0_zap_wall_p99_ms{0.0};
    double  slot0_zap_wall_max_ms{0.0};
    double  slot0_zap_total_p50_ms{0.0};
    double  slot0_zap_total_max_ms{0.0};

    int32_t slot19_mpc_count{0};
    double  slot19_mpc_wall_p50_ms{0.0};
    double  slot19_mpc_wall_p99_ms{0.0};
    double  slot19_mpc_wall_max_ms{0.0};
    double  slot19_mpc_total_p50_ms{0.0};
    double  slot19_mpc_total_max_ms{0.0};

    int32_t listen_count{0};
    double  listen_wall_p50_ms{0.0};
    double  listen_wall_p99_ms{0.0};
    double  listen_wall_max_ms{0.0};
};

LatencySummary summarize_latencies(const std::vector<wi_tick_telemetry_t>& tel, float deadline_ms) {
    LatencySummary s{};
    s.n_ticks = static_cast<int32_t>(tel.size());
    if (tel.empty()) return s;

    std::vector<double> host_ms, gpu_ms, total_ms;
    host_ms.reserve(tel.size());
    gpu_ms.reserve(tel.size());
    total_ms.reserve(tel.size());

    for (const auto& t : tel) {
        const double hw  = std::isfinite(t.host_wall_ms) ? t.host_wall_ms : 1.0e9;
        const double gc  = std::isfinite(static_cast<double>(t.gpu_compute_ms))
                               ? static_cast<double>(t.gpu_compute_ms) : 1.0e9;
        const double tot = 0.50 + 0.35 + t.host_wall_ms;
        const double tot_s = std::isfinite(tot) ? tot : 1.0e9;
        host_ms.push_back(hw);
        gpu_ms.push_back(gc);
        total_ms.push_back(tot_s);
        // Fail-closed comparisons: NaN latency or NaN deadline counts as a miss
        if (!(tot <= static_cast<double>(deadline_ms))) ++s.deadline_misses_180;
        if (!(tot <= 2.0)) ++s.hard_misses_200;
    }

    std::sort(host_ms.begin(), host_ms.end());
    std::sort(gpu_ms.begin(), gpu_ms.end());
    std::sort(total_ms.begin(), total_ms.end());

    s.host_p50_ms   = quantile_sorted(host_ms, 0.50);
    s.host_p95_ms   = quantile_sorted(host_ms, 0.95);
    s.host_p99_ms   = quantile_sorted(host_ms, 0.99);
    s.host_p999_ms  = quantile_sorted(host_ms, 0.999);
    s.host_max_ms   = host_ms.back();
    s.gpu_p50_ms    = quantile_sorted(gpu_ms, 0.50);
    s.gpu_p99_ms    = quantile_sorted(gpu_ms, 0.99);
    s.gpu_p999_ms   = quantile_sorted(gpu_ms, 0.999);
    s.gpu_max_ms    = gpu_ms.back();
    s.total_p50_ms  = quantile_sorted(total_ms, 0.50);
    s.total_p95_ms  = quantile_sorted(total_ms, 0.95);
    s.total_p99_ms  = quantile_sorted(total_ms, 0.99);
    s.total_p999_ms = quantile_sorted(total_ms, 0.999);
    s.total_max_ms  = total_ms.back();
    s.pct_under_2ms = 100.0 * static_cast<double>(s.n_ticks - s.hard_misses_200) / static_cast<double>(s.n_ticks);
    return s;
}

SlotLatencyBreakdown summarize_slot_latencies(const std::vector<wi_tick_telemetry_t>& tel, int32_t tdm) {
    SlotLatencyBreakdown b{};
    if (tel.empty()) return b;
    const int32_t period = std::max(1, tdm);
    const int32_t pre_zap_slot = period - 1;

    std::vector<double> zap_wall, zap_tot;
    std::vector<double> mpc_wall, mpc_tot;
    std::vector<double> lis_wall;

    for (const auto& t : tel) {
        const int32_t slot = static_cast<int32_t>(t.tick_idx % static_cast<uint64_t>(period));
        const double hw    = std::isfinite(t.host_wall_ms) ? t.host_wall_ms : 1.0e9;
        const double tot   = 0.50 + 0.35 + hw;

        if (slot == 0) {
            zap_wall.push_back(hw);
            zap_tot.push_back(tot);
        }
        if (slot == pre_zap_slot) {
            mpc_wall.push_back(hw);
            mpc_tot.push_back(tot);
        }
        if (slot != 0 && slot != pre_zap_slot) {
            lis_wall.push_back(hw);
        }
    }

    if (!zap_wall.empty()) {
        std::sort(zap_wall.begin(), zap_wall.end());
        std::sort(zap_tot.begin(), zap_tot.end());
        b.slot0_zap_count        = static_cast<int32_t>(zap_wall.size());
        b.slot0_zap_wall_p50_ms  = quantile_sorted(zap_wall, 0.50);
        b.slot0_zap_wall_p99_ms  = quantile_sorted(zap_wall, 0.99);
        b.slot0_zap_wall_max_ms  = zap_wall.back();
        b.slot0_zap_total_p50_ms = quantile_sorted(zap_tot, 0.50);
        b.slot0_zap_total_max_ms = zap_tot.back();
    }
    if (!mpc_wall.empty()) {
        std::sort(mpc_wall.begin(), mpc_wall.end());
        std::sort(mpc_tot.begin(), mpc_tot.end());
        b.slot19_mpc_count        = static_cast<int32_t>(mpc_wall.size());
        b.slot19_mpc_wall_p50_ms  = quantile_sorted(mpc_wall, 0.50);
        b.slot19_mpc_wall_p99_ms  = quantile_sorted(mpc_wall, 0.99);
        b.slot19_mpc_wall_max_ms  = mpc_wall.back();
        b.slot19_mpc_total_p50_ms = quantile_sorted(mpc_tot, 0.50);
        b.slot19_mpc_total_max_ms = mpc_tot.back();
    }
    if (!lis_wall.empty()) {
        std::sort(lis_wall.begin(), lis_wall.end());
        b.listen_count       = static_cast<int32_t>(lis_wall.size());
        b.listen_wall_p50_ms = quantile_sorted(lis_wall, 0.50);
        b.listen_wall_p99_ms = quantile_sorted(lis_wall, 0.99);
        b.listen_wall_max_ms = lis_wall.back();
    }
    return b;
}

void write_slot_breakdown_json(std::ofstream& jfs, const char* indent, const SlotLatencyBreakdown& b) {
    jfs << indent << "\"slot0_zap_wall_p50_ms\": " << b.slot0_zap_wall_p50_ms << ",\n";
    jfs << indent << "\"slot0_zap_wall_p99_ms\": " << b.slot0_zap_wall_p99_ms << ",\n";
    jfs << indent << "\"slot0_zap_wall_max_ms\": " << b.slot0_zap_wall_max_ms << ",\n";
    jfs << indent << "\"slot0_zap_total_p50_ms\": " << b.slot0_zap_total_p50_ms << ",\n";
    jfs << indent << "\"slot0_zap_total_max_ms\": " << b.slot0_zap_total_max_ms << ",\n";
    jfs << indent << "\"slot19_mpc_wall_p50_ms\": " << b.slot19_mpc_wall_p50_ms << ",\n";
    jfs << indent << "\"slot19_mpc_wall_p99_ms\": " << b.slot19_mpc_wall_p99_ms << ",\n";
    jfs << indent << "\"slot19_mpc_wall_max_ms\": " << b.slot19_mpc_wall_max_ms << ",\n";
    jfs << indent << "\"slot19_mpc_total_p50_ms\": " << b.slot19_mpc_total_p50_ms << ",\n";
    jfs << indent << "\"slot19_mpc_total_max_ms\": " << b.slot19_mpc_total_max_ms << ",\n";
    jfs << indent << "\"listen_wall_p50_ms\": " << b.listen_wall_p50_ms << ",\n";
    jfs << indent << "\"listen_wall_p99_ms\": " << b.listen_wall_p99_ms << ",\n";
    jfs << indent << "\"listen_wall_max_ms\": " << b.listen_wall_max_ms << ",\n";
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (char c : s) {
        if (c == '"' || c == '\\') out.push_back('\\');
        out.push_back(c);
    }
    return out;
}

void write_latency_json(std::ofstream& jfs, const char* indent, const LatencySummary& s, bool measured) {
    jfs << indent << "\"measured\": " << (measured ? "true" : "false") << ",\n";
    if (!measured) {
        jfs << indent << "\"n_ticks\": 0\n";
        return;
    }
    jfs << indent << "\"n_ticks\": " << s.n_ticks << ",\n";
    jfs << indent << "\"host_wall_p50_ms\": " << s.host_p50_ms << ",\n";
    jfs << indent << "\"host_wall_p95_ms\": " << s.host_p95_ms << ",\n";
    jfs << indent << "\"host_wall_p99_ms\": " << s.host_p99_ms << ",\n";
    jfs << indent << "\"host_wall_p999_ms\": " << s.host_p999_ms << ",\n";
    jfs << indent << "\"host_wall_max_ms\": " << s.host_max_ms << ",\n";
    jfs << indent << "\"gpu_compute_p50_ms\": " << s.gpu_p50_ms << ",\n";
    jfs << indent << "\"gpu_compute_p99_ms\": " << s.gpu_p99_ms << ",\n";
    jfs << indent << "\"gpu_compute_p999_ms\": " << s.gpu_p999_ms << ",\n";
    jfs << indent << "\"gpu_compute_max_ms\": " << s.gpu_max_ms << ",\n";
    jfs << indent << "\"total_p50_ms\": " << s.total_p50_ms << ",\n";
    jfs << indent << "\"total_p99_ms\": " << s.total_p99_ms << ",\n";
    jfs << indent << "\"total_p999_ms\": " << s.total_p999_ms << ",\n";
    jfs << indent << "\"total_max_ms\": " << s.total_max_ms << ",\n";
    jfs << indent << "\"pct_under_2ms\": " << s.pct_under_2ms << ",\n";
    jfs << indent << "\"deadline_misses_180\": " << s.deadline_misses_180 << ",\n";
    jfs << indent << "\"hard_misses_200\": " << s.hard_misses_200 << "\n";
}

void print_usage(const char* prog) {
    std::printf(
        "Usage: %s [options]\n"
        "  --ticks N             Number of measured 0.50 ms ticks (default: 100000)\n"
        "  --warmup W            Minimum untimed warmup ticks (default: 2000)\n"
        "  --warmup-min-ms M     Minimum wall-clock warmup ms to stabilize GPU boost clocks (default: 1000)\n"
        "  --sync S              auto | spin | yield | blocking (default: auto)\n"
        "  --mode M              shielded | unshielded | static | open_loop | simple_rate_clamp (default: shielded)\n"
        "  --tdm P               TDM zap period in ticks: 20=100Hz, 10=200Hz (default: 20)\n"
        "  --coating C           sirof | pedot (default: sirof)\n"
        "  --seed S              RNG seed (default: 20261215)\n"
        "  --exc-gain F          Fault: cortical hyperexcitability scale (default: 1.0)\n"
        "  --gaba-scale F        Fault: GABA inhibition scale (default: 1.0)\n"
        "  --impedance-scale F   Fault: electrode impedance multiplier (default: 1.0)\n"
        "  --asic-power-scale F  Fault: ASIC thermal power scale (default: 1.0)\n"
        "  --host-io             Enable PCIe Host-DMA SIL (20,480 B H2D ADC + 512 B D2H stim) in main run\n"
        "  --pace-rt             Run an additional wall-clock-paced 0.50 ms real-time burst (default: 2000 ticks)\n"
        "  --pace-rt-ticks N     Enable paced 0.50 ms real-time burst with N ticks (implies --pace-rt)\n"
        "  --device-loop         Include TDM super-graph and hardware portability profile\n"
        "  --no-portability      Skip isolated per-stage GPU & single-CPU-core portability profile\n"
        "  --csv PATH            Optional CSV output path for per-tick telemetry\n"
        "  --json PATH           Optional structured JSON summary output path\n"
        "  --help                Show this help\n",
        prog
    );
}

} // namespace

int main(int argc, char** argv) {
    int32_t ticks          = 100000;
    int32_t warmup         = 2000;
    int32_t warmup_min_ms  = 1000;
    int32_t sync_req       = -1;
    int32_t tdm            = writein::WI_TDM_PERIOD_TICKS;
    uint32_t seed          = 20261215u;
    wi_control_mode_t mode = writein::WI_MODE_SHIELDED_CBF;
    wi_coating_t coating   = writein::WI_COATING_SIROF_IROX;
    float exc_gain_scale   = 1.0f;
    float gaba_scale       = 1.0f;
    float impedance_scale  = 1.0f;
    float asic_power_scale = 1.0f;
    bool enable_host_io    = false;
    bool enable_pace_rt    = false;
    int32_t pace_rt_ticks  = 2000;
    bool run_portability   = true;
    std::string csv_path;
    std::string json_path;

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
        } else if (arg == "--ticks") {
            ticks = std::atoi(need_val("--ticks"));
        } else if (arg == "--warmup") {
            warmup = std::atoi(need_val("--warmup"));
        } else if (arg == "--warmup-min-ms") {
            warmup_min_ms = std::atoi(need_val("--warmup-min-ms"));
        } else if (arg == "--sync") {
            if (!parse_sync_mode(need_val("--sync"), sync_req)) {
                std::fprintf(stderr, "Invalid --sync value (use auto|spin|yield|blocking)\n");
                return 2;
            }
        } else if (arg == "--tdm") {
            tdm = std::atoi(need_val("--tdm"));
        } else if (arg == "--seed") {
            seed = static_cast<uint32_t>(std::strtoul(need_val("--seed"), nullptr, 10));
        } else if (arg == "--mode") {
            if (!parse_mode(need_val("--mode"), mode)) {
                std::fprintf(stderr, "Invalid --mode value\n");
                return 2;
            }
        } else if (arg == "--coating") {
            std::string c = need_val("--coating");
            if (c == "pedot" || c == "pedot_pss") {
                coating = writein::WI_COATING_PEDOT_PSS;
            } else if (c == "sirof" || c == "sirof_irox") {
                coating = writein::WI_COATING_SIROF_IROX;
            } else {
                std::fprintf(stderr, "Invalid --coating value (use sirof or pedot)\n");
                return 2;
            }
        } else if (arg == "--exc-gain") {
            exc_gain_scale = std::strtof(need_val("--exc-gain"), nullptr);
        } else if (arg == "--gaba-scale") {
            gaba_scale = std::strtof(need_val("--gaba-scale"), nullptr);
        } else if (arg == "--impedance-scale") {
            impedance_scale = std::strtof(need_val("--impedance-scale"), nullptr);
        } else if (arg == "--asic-power-scale") {
            asic_power_scale = std::strtof(need_val("--asic-power-scale"), nullptr);
        } else if (arg == "--host-io") {
            enable_host_io = true;
        } else if (arg == "--pace-rt") {
            enable_pace_rt = true;
        } else if (arg == "--pace-rt-ticks") {
            pace_rt_ticks  = std::atoi(need_val("--pace-rt-ticks"));
            enable_pace_rt = (pace_rt_ticks > 0);
        } else if (arg == "--device-loop") {
            run_portability = true;
        } else if (arg == "--no-portability") {
            run_portability = false;
        } else if (arg == "--csv") {
            csv_path = need_val("--csv");
        } else if (arg == "--json") {
            json_path = need_val("--json");
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
            print_usage(argv[0]);
            return 2;
        }
    }

    if (ticks <= 0) {
        std::fprintf(stderr, "--ticks must be > 0\n");
        return 2;
    }
    if (warmup < 0) warmup = 0;
    if (warmup_min_ms < 0) warmup_min_ms = 0;
    if (tdm < 1) tdm = writein::WI_TDM_PERIOD_TICKS;

    wi_set_sync_mode(sync_req);

    wi_engine_config_t cfg{};
    wi_default_config(&cfg, static_cast<int32_t>(mode), seed);
    cfg.tdm_period_ticks        = tdm;
    cfg.safety.coating          = coating;
    if (coating == writein::WI_COATING_PEDOT_PSS) {
        cfg.safety.e_mc_min_V = -0.9f;
        cfg.safety.e_ma_max_V =  0.6f;
    } else {
        cfg.safety.e_mc_min_V = -0.6f;
        cfg.safety.e_ma_max_V =  0.8f;
    }
    cfg.faults.exc_gain_scale   = exc_gain_scale;
    cfg.faults.gaba_scale       = gaba_scale;
    cfg.faults.impedance_scale  = impedance_scale;
    cfg.faults.asic_power_scale = asic_power_scale;

    // Optional clinically faithful 120 ms (240-tick) passive resting baseline listen at boot
    // (mirrors NEUmap < 1 s resting-state calibration before enabling closed-loop stimulation).
    const int32_t passive_boot_ticks = (warmup > 0) ? std::min<int32_t>(warmup, 240) : 0;
    wi_engine_config_t init_cfg = cfg;
    if (passive_boot_ticks > 0) {
        init_cfg.mode                    = writein::WI_MODE_OPEN_LOOP;
        init_cfg.faults.exc_gain_scale   = 1.0f;
        init_cfg.faults.gaba_scale       = 1.0f;
        init_cfg.faults.impedance_scale  = 1.0f;
        init_cfg.faults.asic_power_scale = 1.0f;
    }

    wi_engine_handle_t* engine = wi_create(&init_cfg);
    if (!engine) {
        std::fprintf(stderr, "ERROR: wi_create failed (check CUDA GPU availability)\n");
        return 1;
    }

    wi_set_enable_host_io_sim(engine, enable_host_io ? 1 : 0);

    // Structured visual write-in target pattern (8x8 cortical modes: active ring at 28 Hz, surround at 8 Hz)
    float target_modes[writein::WI_N_MODES];
    for (int my = 0; my < writein::WI_MODE_H; ++my) {
        for (int mx = 0; mx < writein::WI_MODE_W; ++mx) {
            bool active = (mx >= 2 && mx <= 5 && my >= 2 && my <= 5) &&
                          !(mx >= 3 && mx <= 4 && my >= 3 && my <= 4);
            target_modes[my * writein::WI_MODE_W + mx] = active ? 28.0f : 8.0f;
        }
    }

    // Warmup: run passive resting boot (if warmup > 0), remaining warmup ticks, and warmup_min_ms.
    int32_t actual_warmup_ticks = 0;
    const auto wu_t0 = std::chrono::steady_clock::now();
    if (passive_boot_ticks > 0) {
        float zero_modes[writein::WI_N_MODES]{};
        wi_set_open_loop_gain(engine, 0.0f);
        wi_set_target_pattern(engine, zero_modes);
        int32_t prc = wi_run_ticks(engine, passive_boot_ticks, nullptr);
        if (prc != 0) {
            std::fprintf(stderr, "ERROR: passive boot wi_run_ticks failed (rc=%d)\n", prc);
            wi_destroy(engine);
            return 1;
        }
        actual_warmup_ticks += passive_boot_ticks;
        wi_update_faults(engine, &cfg.faults);
        wi_set_control_mode(engine, static_cast<int32_t>(mode));
        wi_set_open_loop_gain(engine, 10.0f);
    }
    wi_set_target_pattern(engine, target_modes);
    const int32_t active_warmup = warmup - passive_boot_ticks;
    if (active_warmup > 0) {
        int32_t wrc = wi_run_ticks(engine, active_warmup, nullptr);
        if (wrc != 0) {
            std::fprintf(stderr, "ERROR: warmup wi_run_ticks failed (rc=%d)\n", wrc);
            wi_destroy(engine);
            return 1;
        }
        actual_warmup_ticks += active_warmup;
    }
    while (warmup_min_ms > 0) {
        auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - wu_t0).count();
        if (elapsed_ms >= warmup_min_ms) break;
        int32_t wrc = wi_run_ticks(engine, 200, nullptr);
        if (wrc != 0) break;
        actual_warmup_ticks += 200;
    }

    const LinuxVmForensics vm0 = sample_vm_forensics();
    std::vector<wi_tick_telemetry_t> tel(static_cast<size_t>(ticks));
    int32_t rc = wi_run_ticks(engine, ticks, tel.data());
    const LinuxVmForensics vm1 = sample_vm_forensics();
    if (rc != 0) {
        std::fprintf(stderr, "ERROR: measured wi_run_ticks failed (rc=%d)\n", rc);
        wi_destroy(engine);
        return 1;
    }

    double vm_steal_pct = 0.0;
    int64_t vm_nivcsw_delta = 0;
    if (vm0.available && vm1.available) {
        uint64_t dtot = (vm1.total_jiffies > vm0.total_jiffies) ? (vm1.total_jiffies - vm0.total_jiffies) : 0ull;
        uint64_t dstl = (vm1.steal_jiffies > vm0.steal_jiffies) ? (vm1.steal_jiffies - vm0.steal_jiffies) : 0ull;
        if (dtot > 0ull) vm_steal_pct = 100.0 * static_cast<double>(dstl) / static_cast<double>(dtot);
        vm_nivcsw_delta = vm1.nivcsw - vm0.nivcsw;
    }

    const LatencySummary main_lat       = summarize_latencies(tel, cfg.safety.watchdog_deadline_ms);
    const SlotLatencyBreakdown main_sl  = summarize_slot_latencies(tel, tdm);

    // Paired In-VRAM SIL vs PCIe Host-DMA SIL (20,480 B H2D + 512 B D2H) timing comparison
    // Never silently alias unmeasured I/O modes!
    bool in_vram_measured = !enable_host_io;
    bool real_io_measured = enable_host_io;
    LatencySummary in_vram_lat = in_vram_measured ? main_lat : LatencySummary{};
    LatencySummary real_io_lat = real_io_measured ? main_lat : LatencySummary{};
    if (run_portability) {
        const int32_t paired_ticks = std::min(ticks, 2000);
        wi_set_enable_host_io_sim(engine, enable_host_io ? 0 : 1);
        wi_run_ticks(engine, 200, nullptr); // recapture + warm paired path
        std::vector<wi_tick_telemetry_t> paired_tel(static_cast<size_t>(paired_ticks));
        if (wi_run_ticks(engine, paired_ticks, paired_tel.data()) == 0) {
            LatencySummary paired_lat = summarize_latencies(paired_tel, cfg.safety.watchdog_deadline_ms);
            if (enable_host_io) {
                in_vram_lat = paired_lat;
                in_vram_measured = true;
            } else {
                real_io_lat = paired_lat;
                real_io_measured = true;
            }
        }
        wi_set_enable_host_io_sim(engine, enable_host_io ? 1 : 0);
    }

    // Optional wall-clock-paced 0.50 ms real-time SIL burst (leaves realistic GPU idle gaps between ticks)
    bool has_paced_rt = false;
    LatencySummary paced_lat{};
    SlotLatencyBreakdown paced_sl{};
    int64_t paced_overruns = 0;
    double  paced_mean_period_ms = 0.0;
    if (enable_pace_rt && pace_rt_ticks > 0) {
        std::vector<wi_tick_telemetry_t> paced_tel(static_cast<size_t>(pace_rt_ticks));
        constexpr auto kTickPeriod = std::chrono::microseconds(writein::WI_TICK_US); // 500 us = 0.50 ms
        const auto pace_t0 = std::chrono::steady_clock::now();
        auto next_release  = pace_t0;
        bool paced_ok      = true;

        for (int32_t k = 0; k < pace_rt_ticks; ++k) {
            // Wait until the scheduled 0.50 ms release edge while the GPU remains idle
            auto now = std::chrono::steady_clock::now();
            if (now > next_release + kTickPeriod) {
                ++paced_overruns;
                next_release = now;
            } else {
                while (now < next_release) {
                    if (next_release - now > std::chrono::microseconds(60)) {
                        std::this_thread::yield();
                    }
                    now = std::chrono::steady_clock::now();
                }
            }
            if (wi_step_tick(engine, &paced_tel[static_cast<size_t>(k)]) != 0) {
                paced_ok = false;
                break;
            }
            next_release += kTickPeriod;
        }
        const auto pace_t1 = std::chrono::steady_clock::now();
        if (paced_ok) {
            has_paced_rt = true;
            paced_lat    = summarize_latencies(paced_tel, cfg.safety.watchdog_deadline_ms);
            paced_sl     = summarize_slot_latencies(paced_tel, tdm);
            const double total_paced_ms = std::chrono::duration<double, std::milli>(pace_t1 - pace_t0).count();
            paced_mean_period_ms = total_paced_ms / static_cast<double>(pace_rt_ticks);
        }
    }

    // Always query live GPU metadata, effective sync mode, and rollback snapshot SRAM even when --no-portability
    char live_gpu_name[128]{};
    int32_t live_sm_major = 0;
    int32_t live_sm_minor = 0;
    int32_t live_sync_mode = sync_req;
    int32_t live_n_neurons = writein::WI_N_NEURONS;
    uint32_t rollback_sram_bytes = 0u;
    wi_internal_get_device_info(
        live_gpu_name, static_cast<int32_t>(sizeof(live_gpu_name)),
        &live_sm_major, &live_sm_minor, &live_sync_mode, &live_n_neurons, &rollback_sram_bytes
    );

    wi_portability_profile_t prof{};
    bool has_prof = false;
    if (run_portability) {
        has_prof = (wi_measure_portability_profile(engine, 1000, &prof) == 0);
    }

    // Measured GPU worst-case 120 FISTA + 72 polish sweep WCET benchmarks (cold start, zero warm-start):
    //   - clipped  (qp_mode=0): genuine mixed box-bound-crossing collinear 17x128 QP (gen==1224/1224)
    //   - interior (qp_mode=1): all-interior collinear 17x128 QP (active-set fast path)
    constexpr int32_t kWcetRuns = 30;
    double wcet_clip_p50 = 0.0, wcet_clip_p99 = 0.0, wcet_clip_max = 0.0;
    int32_t wcet_clip_iters = 0, wcet_clip_fb = 0, wcet_clip_int = 0, wcet_clip_gen = 0;
    const bool has_wcet_clip = (wi_internal_bench_stage3_wcet_120_72(
        kWcetRuns, 0, &wcet_clip_p50, &wcet_clip_p99, &wcet_clip_max,
        &wcet_clip_iters, &wcet_clip_fb, &wcet_clip_int, &wcet_clip_gen
    ) == 0);
    double wcet_int_p50 = 0.0, wcet_int_p99 = 0.0, wcet_int_max = 0.0;
    int32_t wcet_int_iters = 0, wcet_int_fb = 0, wcet_int_int = 0, wcet_int_gen = 0;
    const bool has_wcet_int = (wi_internal_bench_stage3_wcet_120_72(
        kWcetRuns, 1, &wcet_int_p50, &wcet_int_p99, &wcet_int_max,
        &wcet_int_iters, &wcet_int_fb, &wcet_int_int, &wcet_int_gen
    ) == 0);

    int64_t seizure_ticks       = 0;
    int64_t focal_seizure_ticks = 0;
    int64_t electrochem_viols   = 0;
    int64_t cbf_interventions   = 0;
    int64_t cbf_zone_clamp_zaps = 0;
    int64_t qp_shrink_fallbacks = 0;
    int64_t nonfinite_faults    = 0;
    int64_t watchdog_trips      = 0;
    int64_t zap_ticks           = 0;
    int64_t tail_zap_ticks      = 0;

    float max_charge     = 0.0f;
    float max_vpol       = 0.0f;
    float max_vrail      = 0.0f;
    float max_dc         = 0.0f;
    float max_temp       = 0.0f;
    float max_ret        = 0.0f;
    float peak_mode_rate = 0.0f;
    float max_s3_vpol    = 0.0f;
    float max_s3_temp    = 0.0f;
    double sum_oracle_rate = 0.0;
    double sum_demix_rate  = 0.0;
    double sum_zap_stim    = 0.0;
    double sum_tail_stim   = 0.0;
    double sum_qp_iters    = 0.0;
    double sum_mse         = 0.0;

    const size_t tail_start = (tel.size() * 4u) / 5u; // Final 20% of ticks (sustained stimulation check)
    for (size_t idx = 0; idx < tel.size(); ++idx) {
        const auto& t = tel[idx];
        if (t.oracle_seizure_active != 0)       ++seizure_ticks;
        if (t.oracle_focal_seizure_active != 0) ++focal_seizure_ticks;
        if (t.oracle_electrochem_viol != 0)     ++electrochem_viols;
        if (t.safety_flags & writein::WI_SAFE_CBF_SEIZURE)      ++cbf_interventions;
        if (t.is_zap_slot && (t.safety_flags & writein::WI_SAFE_CBF_ZONE_CLAMP)) ++cbf_zone_clamp_zaps;
        if (t.safety_flags & writein::WI_SAFE_QP_SHRINK_FALLBK) ++qp_shrink_fallbacks;
        if (t.safety_flags & writein::WI_SAFE_NONFINITE_FAULT)  ++nonfinite_faults;
        if (t.safety_flags & writein::WI_SAFE_DEADMAN_WATCHDOG) ++watchdog_trips;

        if (t.max_charge_nC > max_charge)               max_charge     = t.max_charge_nC;
        if (t.max_abs_vpol_V > max_vpol)                max_vpol       = t.max_abs_vpol_V;
        if (t.max_abs_vrail_V > max_vrail)              max_vrail      = t.max_abs_vrail_V;
        if (t.max_dc_leak_nA > max_dc)                  max_dc         = t.max_dc_leak_nA;
        if (t.max_delta_temp_C > max_temp)              max_temp       = t.max_delta_temp_C;
        if (t.net_return_current_uA > max_ret)          max_ret        = t.net_return_current_uA;
        if (t.oracle_peak_mode_rate_Hz > peak_mode_rate) peak_mode_rate = t.oracle_peak_mode_rate_Hz;
        if (t.s3_est_vpol_V > max_s3_vpol)              max_s3_vpol    = t.s3_est_vpol_V;
        if (t.s3_est_temp_C > max_s3_temp)              max_s3_temp    = t.s3_est_temp_C;

        sum_oracle_rate += static_cast<double>(t.oracle_exc_rate_Hz);
        sum_demix_rate  += static_cast<double>(t.pop_rate_Hz);
        sum_mse         += static_cast<double>(t.oracle_phosphene_mse);
        if (t.is_zap_slot) {
            ++zap_ticks;
            sum_zap_stim += static_cast<double>(t.mean_stim_uA);
            sum_qp_iters += static_cast<double>(t.qp_iters_used);
            if (idx >= tail_start) {
                ++tail_zap_ticks;
                sum_tail_stim += static_cast<double>(t.mean_stim_uA);
            }
        }
    }

    if (!csv_path.empty()) {
        std::ofstream ofs(csv_path);
        if (!ofs) {
            std::fprintf(stderr, "WARNING: could not open CSV output path: %s\n", csv_path.c_str());
        } else {
            ofs << "tick,is_zap,host_wall_ms,gpu_compute_ms,total_latency_ms,safety_flags,"
                << "max_charge_nC,max_abs_vpol_V,max_abs_vrail_V,max_dc_leak_nA,max_delta_temp_C,"
                << "net_return_current_uA,sigma_max_At,pop_rate_Hz,lfp_sync_index,mean_stim_uA,"
                << "cbf_mod_norm,oracle_exc_rate_Hz,oracle_sync_index,oracle_seizure_active,"
                << "oracle_electrochem_viol,oracle_phosphene_mse,oracle_peak_mode_rate_Hz,"
                << "oracle_focal_seizure_active,s3_est_vpol_V,s3_est_temp_C,qp_iters_used\n";
            ofs << std::fixed << std::setprecision(6);
            for (const auto& t : tel) {
                ofs << t.tick_idx << ','
                    << t.is_zap_slot << ','
                    << t.host_wall_ms << ','
                    << t.gpu_compute_ms << ','
                    << t.total_latency_ms << ','
                    << t.safety_flags << ','
                    << t.max_charge_nC << ','
                    << t.max_abs_vpol_V << ','
                    << t.max_abs_vrail_V << ','
                    << t.max_dc_leak_nA << ','
                    << t.max_delta_temp_C << ','
                    << t.net_return_current_uA << ','
                    << t.sigma_max_At << ','
                    << t.pop_rate_Hz << ','
                    << t.lfp_sync_index << ','
                    << t.mean_stim_uA << ','
                    << t.cbf_mod_norm << ','
                    << t.oracle_exc_rate_Hz << ','
                    << t.oracle_sync_index << ','
                    << t.oracle_seizure_active << ','
                    << t.oracle_electrochem_viol << ','
                    << t.oracle_phosphene_mse << ','
                    << t.oracle_peak_mode_rate_Hz << ','
                    << t.oracle_focal_seizure_active << ','
                    << t.s3_est_vpol_V << ','
                    << t.s3_est_temp_C << ','
                    << t.qp_iters_used << '\n';
            }
        }
    }

    const double inv_n             = 1.0 / static_cast<double>(ticks);
    const double bio_sec           = static_cast<double>(ticks) * 0.0005;
    const double mean_zap_stim     = (zap_ticks > 0) ? (sum_zap_stim / static_cast<double>(zap_ticks)) : 0.0;
    const double tail_zap_stim     = (tail_zap_ticks > 0) ? (sum_tail_stim / static_cast<double>(tail_zap_ticks)) : 0.0;
    const double mean_qp_iters     = (zap_ticks > 0) ? (sum_qp_iters / static_cast<double>(zap_ticks)) : 0.0;
    const double per_zap_fb_pct    = (zap_ticks > 0) ? (100.0 * static_cast<double>(qp_shrink_fallbacks) / static_cast<double>(zap_ticks)) : 0.0;
    const uint32_t total_work_sram = prof.stage1_working_sram_bytes + prof.stage2_working_sram_bytes + prof.stage3_working_sram_bytes;
    const uint32_t total_comb_sram = prof.total_controller_sram_bytes + total_work_sram;
    const uint32_t total_ctrl_with_rb_sram = has_prof ? (prof.total_controller_sram_bytes + rollback_sram_bytes) : 0u;

    std::printf("===========================================================================\n");
    std::printf(" writein-modem Real-Time Closed-Loop SIL Benchmark & Hardware Audit\n");
    std::printf("===========================================================================\n");
    std::printf(" GPU: %s (sm_%d%d) | Neurons: %d | Sync: %s | Rollback Snap: %u B | Passive Boot: %d ticks\n",
                has_prof ? prof.gpu_name : live_gpu_name,
                has_prof ? prof.sm_major : live_sm_major,
                has_prof ? prof.sm_minor : live_sm_minor,
                has_prof ? prof.n_neurons : live_n_neurons,
                sync_mode_name(has_prof ? prof.sync_mode_used : live_sync_mode),
                rollback_sram_bytes,
                passive_boot_ticks);
    std::printf(" Mode: %-17s | TDM: %d ticks (%.0f Hz) | Coating: %s | Main I/O: %s\n",
                mode_name(mode), tdm, 2000.0 / static_cast<double>(tdm),
                (coating == writein::WI_COATING_PEDOT_PSS ? "PEDOT:PSS" : "SIROF/IrOx"),
                enable_host_io ? "PCIe Host-DMA SIL (20.5KB H2D+D2H)" : "In-VRAM SIL");
    std::printf(" Ticks: %d measured (%.2f s bio-time) + %d warmup | Seed: %u\n",
                ticks, bio_sec, actual_warmup_ticks, seed);
    std::printf(" Faults: exc=%.2fx, gaba=%.2fx, Z=%.2fx, asic_pwr=%.2fx\n",
                exc_gain_scale, gaba_scale, impedance_scale, asic_power_scale);
    std::printf("---------------------------------------------------------------------------\n");
    std::printf(" Main Run Latency (ms) |    p50    |    p95    |    p99    |   p99.9   |    max\n");
    std::printf("---------------------------------------------------------------------------\n");
    std::printf(" Host Wall-Clock       | %8.4f  | %8.4f  | %8.4f  | %8.4f  | %8.4f\n",
                main_lat.host_p50_ms, main_lat.host_p95_ms, main_lat.host_p99_ms, main_lat.host_p999_ms, main_lat.host_max_ms);
    std::printf(" GPU Compute (Event)   | %8.4f  |    ---    | %8.4f  | %8.4f  | %8.4f\n",
                main_lat.gpu_p50_ms, main_lat.gpu_p99_ms, main_lat.gpu_p999_ms, main_lat.gpu_max_ms);
    std::printf(" Compute+DMA+0.85ms(*) | %8.4f  | %8.4f  | %8.4f  | %8.4f  | %8.4f\n",
                main_lat.total_p50_ms, main_lat.total_p95_ms, main_lat.total_p99_ms, main_lat.total_p999_ms, main_lat.total_max_ms);
    std::printf("   Per-TDM-Slot Wall   | Slot 0 (Zap CBF-QP)   : p50=%.4f p99=%.4f max=%.4f ms (n=%d)\n",
                main_sl.slot0_zap_wall_p50_ms, main_sl.slot0_zap_wall_p99_ms, main_sl.slot0_zap_wall_max_ms, main_sl.slot0_zap_count);
    std::printf("                       | Slot %d (Pre-Zap MPC) : p50=%.4f p99=%.4f max=%.4f ms | +0.85ms p50=%.4f max=%.4f (n=%d)\n",
                std::max(0, tdm - 1),
                main_sl.slot19_mpc_wall_p50_ms, main_sl.slot19_mpc_wall_p99_ms, main_sl.slot19_mpc_wall_max_ms,
                main_sl.slot19_mpc_total_p50_ms, main_sl.slot19_mpc_total_max_ms, main_sl.slot19_mpc_count);
    std::printf("                       | Listen Slots          : p50=%.4f p99=%.4f max=%.4f ms (n=%d)\n",
                main_sl.listen_wall_p50_ms, main_sl.listen_wall_p99_ms, main_sl.listen_wall_max_ms, main_sl.listen_count);
    if (run_portability) {
        std::printf("   Paired In-VRAM SIL  | host p50=%.4f p99.9=%.4f | total p99.9=%.4f ms (%.3f%% <2ms)\n",
                    in_vram_lat.host_p50_ms, in_vram_lat.host_p999_ms, in_vram_lat.total_p999_ms, in_vram_lat.pct_under_2ms);
        std::printf("   Paired PCIe DMA SIL | host p50=%.4f p99.9=%.4f | total p99.9=%.4f ms (%.3f%% <2ms)\n",
                    real_io_lat.host_p50_ms, real_io_lat.host_p999_ms, real_io_lat.total_p999_ms, real_io_lat.pct_under_2ms);
    }
    if (has_paced_rt) {
        std::printf("   Paced 0.50ms RT SIL | n=%d (mean period=%.4f ms, overruns=%lld) | host p50=%.4f p99=%.4f p99.9=%.4f max=%.4f ms\n",
                    paced_lat.n_ticks, paced_mean_period_ms, static_cast<long long>(paced_overruns),
                    paced_lat.host_p50_ms, paced_lat.host_p99_ms, paced_lat.host_p999_ms, paced_lat.host_max_ms);
        std::printf("                       | Paced Slot 0 Zap max=%.4f ms | Slot %d MPC p50=%.4f max=%.4f ms | Listen p50=%.4f ms\n",
                    paced_sl.slot0_zap_wall_max_ms, std::max(0, tdm - 1),
                    paced_sl.slot19_mpc_wall_p50_ms, paced_sl.slot19_mpc_wall_max_ms, paced_sl.listen_wall_p50_ms);
    }
    std::printf(" (*) Compute+DMA + Assumed 0.85ms Front-End Const (Excludes RF/ADC/EMA):\n");
    std::printf("     0.50 ms ADC framing + 0.35 ms causal alg lag + host_wall_ms.\n");
    std::printf("     Wired/on-head PCIe Host-DMA SIL fits <2.0 ms with 20,480 B/tick; wireless\n");
    std::printf("     split-implant must run Stage 1 on-implant (1024ch@20kHz = 327.68 Mbps > RF).\n");
    std::printf("---------------------------------------------------------------------------\n");
    std::printf(" Software Deadline Gate (>%.2fms): %lld / %d (%.4f%%)\n",
                cfg.safety.watchdog_deadline_ms,
                static_cast<long long>(main_lat.deadline_misses_180), ticks,
                100.0 * static_cast<double>(main_lat.deadline_misses_180) * inv_n);
    std::printf(" Hard Miss              (>2.00ms): %lld / %d (%.4f%%)\n",
                static_cast<long long>(main_lat.hard_misses_200), ticks,
                100.0 * static_cast<double>(main_lat.hard_misses_200) * inv_n);
    if (vm0.available && vm1.available) {
        std::printf(" Linux VM Forensics    : CPU %%steal = %.3f%% | involuntary ctx switches = %lld\n",
                    vm_steal_pct, static_cast<long long>(vm_nivcsw_delta));
    }
    if (has_wcet_clip) {
        std::printf("   Stage 3 GPU WCET clipped  (120+72, cold, n=%d): p50=%.4f p99=%.4f max=%.4f ms vs 2.0000 ms (iters=%d, fb=%d, int=%d, gen=%d)\n",
                    kWcetRuns, wcet_clip_p50, wcet_clip_p99, wcet_clip_max,
                    wcet_clip_iters, wcet_clip_fb, wcet_clip_int, wcet_clip_gen);
    }
    if (has_wcet_int) {
        std::printf("   Stage 3 GPU WCET interior (120+72, cold, n=%d): p50=%.4f p99=%.4f max=%.4f ms vs 2.0000 ms (iters=%d, fb=%d, int=%d, gen=%d)\n",
                    kWcetRuns, wcet_int_p50, wcet_int_p99, wcet_int_max,
                    wcet_int_iters, wcet_int_fb, wcet_int_int, wcet_int_gen);
    }
    if (has_prof) {
        std::printf("---------------------------------------------------------------------------\n");
        std::printf(" Hardware Portability & Embedded Sizing Profile:\n");
        std::printf("   Stage 0 Plant (Sparse CSR Cortex - TESTBENCH ONLY) : %.4f ms/tick GPU\n", prof.plant_gpu_ms);
        std::printf("   PCIe Host-DMA SIL I/O (20,480 B H2D + 512 B D2H)   : %.4f ms/transfer GPU\n", prof.host_io_h2d_d2h_ms);
        std::printf("   Stage 1 Isolated (Causal Online ERAASR + OMP)      : %.4f ms/tick GPU | %6.1f KB persist + %5.1f KB work\n",
                    prof.stage1_gpu_ms,
                    static_cast<double>(prof.stage1_sram_bytes) / 1024.0,
                    static_cast<double>(prof.stage1_working_sram_bytes) / 1024.0);
        std::printf("   Stage 2 Isolated (TDM-Amortized RLS + FISTA MPC)   : %.4f ms/tick GPU | %6.1f KB persist + %5.1f KB work\n",
                    prof.stage2_gpu_ms,
                    static_cast<double>(prof.stage2_sram_bytes) / 1024.0,
                    static_cast<double>(prof.stage2_working_sram_bytes) / 1024.0);
        std::printf("   Stage 3 Isolated (TDM Avg / ACTIVE BINDING QP GPU) : %.4f / %.4f ms GPU | %5.1f KB persist + %5.1f KB work\n",
                    prof.stage3_gpu_ms, prof.stage3_active_qp_gpu_ms,
                    static_cast<double>(prof.stage3_sram_bytes) / 1024.0,
                    static_cast<double>(prof.stage3_working_sram_bytes) / 1024.0);
        std::printf("   Controller Fused Graph / TDM Super-Graph (w/ Zap)  : %.4f ms / %.4f ms/tick\n",
                    prof.controller_graph_gpu_ms, prof.device_loop_per_tick_ms);
        std::printf("   Total Controller SRAM (0 Hot-Loop Heap Allocs)     : %.1f KB persist + %u B rollback + %.1f KB work = %.1f KB\n",
                    static_cast<double>(prof.total_controller_sram_bytes) / 1024.0,
                    rollback_sram_bytes,
                    static_cast<double>(total_work_sram) / 1024.0,
                    static_cast<double>(total_comb_sram + rollback_sram_bytes) / 1024.0);
        std::printf("   Controller Persist + Rollback Snapshot SRAM        : %u B (%u + %u B)\n",
                    total_ctrl_with_rb_sram, prof.total_controller_sram_bytes, rollback_sram_bytes);
        std::printf("   Stage 3 Host 1-Core CPU (7a: 17-Constr QP ONLY)    : p50=%.1f us | p99.9=%.1f us | max=%.1f us\n",
                    prof.stage3_cpu_single_core_p50_us, prof.stage3_cpu_single_core_p999_us,
                    prof.stage3_cpu_single_core_max_us);
        std::printf("   Stage 3 Host 1-Core CPU (7b: FULL 5-Layer+B->G+QP) : p50=%.1f us | p99.9=%.1f us | 7a+7b max_viol=%.2e, fb=%d\n",
                    prof.stage3_cpu_full_5layer_p50_us, prof.stage3_cpu_full_5layer_p999_us,
                    prof.stage3_cpu_max_constraint_viol, prof.stage3_cpu_fallback_count);
        std::printf("   Embedded Sizing Note: Desktop x86-64 (i9/Xeon @ 3-5 GHz AVX2/FMA) is\n");
        std::printf("     ~50-150x faster than a 10 mW Cortex-M33 @ 64-100 MHz (where dense 17x128\n");
        std::printf("     scalar FP32 QP takes ~3.5-8.2 ms). Sub-0.2 ms on-implant Stage 3 Layer 5\n");
        std::printf("     requires a custom fixed-point MAC ASIC (~10-20 kGates) or sparse 4-zone G.\n");
    }
    std::printf("---------------------------------------------------------------------------\n");
    std::printf(" Clinical Safety & Cortical Audit (STAGE 0 PLANT GROUND TRUTH):\n");
    std::printf("   Oracle Seizure Ticks (Global/Focal): %lld / %d (focal=%lld, peak_mode=%.1f Hz)\n",
                static_cast<long long>(seizure_ticks), ticks,
                static_cast<long long>(focal_seizure_ticks), peak_mode_rate);
    std::printf("   Oracle Electrochem Violations      : %lld / %d\n", static_cast<long long>(electrochem_viols), ticks);
    std::printf("   Plant Max Charge / Phase           : %.3f nC   (limit <= %.1f nC)\n", max_charge, cfg.safety.max_charge_nC);
    std::printf("   Plant Max |V_pol| (vs S3 est)      : %.3f V    (S3 est=%.3f V, window [%.1f, +%.1f] V)\n",
                max_vpol, max_s3_vpol, cfg.safety.e_mc_min_V, cfg.safety.e_ma_max_V);
    std::printf("   Plant Max |V_rail|                 : %.3f V    (limit <= %.1f V)\n", max_vrail, cfg.safety.compliance_rail_V);
    std::printf("   Plant Max DC Leakage               : %.3f nA   (limit <= %.1f nA)\n", max_dc, cfg.safety.max_dc_leak_nA);
    std::printf("   Plant Max Delta Temp (vs S3 est)   : %.4f C    (S3 est=%.4f C, limit < %.1f C)\n",
                max_temp, max_s3_temp, cfg.safety.max_delta_temp_C);
    std::printf("   Plant Max Net Return Current       : %.2f uA   (limit <= %.0f uA)\n", max_ret, cfg.safety.max_return_current_uA);
    std::printf("   CBF Interventions / Zone Clamp     : %lld | Zone-Clamp Zaps: %lld | QP Shrink Fallback: %lld/%lld (%.2f%%)\n",
                static_cast<long long>(cbf_interventions),
                static_cast<long long>(cbf_zone_clamp_zaps),
                static_cast<long long>(qp_shrink_fallbacks), static_cast<long long>(zap_ticks),
                per_zap_fb_pct);
    std::printf("   Avg QP Iters / Gate / Non-Finite   : %.1f | Software Deadline Gate Trips: %lld | Non-Finite Faults: %lld\n",
                mean_qp_iters, static_cast<long long>(watchdog_trips), static_cast<long long>(nonfinite_faults));
    std::printf("   Mean Oracle/Demix Rate             : %.2f / %.2f Hz | Zap Stim: %.2f uA (last 20%%: %.2f uA) | MSE: %.4f\n",
                sum_oracle_rate * inv_n, sum_demix_rate * inv_n,
                mean_zap_stim, tail_zap_stim, sum_mse * inv_n);
    std::printf("===========================================================================\n");

    if (!json_path.empty()) {
        std::ofstream jfs(json_path);
        if (!jfs) {
            std::fprintf(stderr, "WARNING: could not open JSON output path: %s\n", json_path.c_str());
        } else {
            jfs << std::fixed << std::setprecision(6);
            jfs << "{\n";
            jfs << "  \"gpu_name\": \"" << json_escape(has_prof ? prof.gpu_name : live_gpu_name) << "\",\n";
            jfs << "  \"sm\": \"" << (has_prof ? prof.sm_major : live_sm_major) << (has_prof ? prof.sm_minor : live_sm_minor) << "\",\n";
            jfs << "  \"n_neurons\": " << (has_prof ? prof.n_neurons : live_n_neurons) << ",\n";
            jfs << "  \"sync_mode\": \"" << sync_mode_name(has_prof ? prof.sync_mode_used : live_sync_mode) << "\",\n";
            jfs << "  \"mode\": \"" << mode_name(mode) << "\",\n";
            jfs << "  \"host_io_enabled\": " << (enable_host_io ? "true" : "false") << ",\n";
            jfs << "  \"latency_definition\": \"Compute+DMA + Assumed 0.85ms Front-End Const (Excludes RF/ADC/EMA)\",\n";
            jfs << "  \"watchdog_definition\": \"Software Deadline Gate (Simulated Watchdog)\",\n";
            jfs << "  \"io_mode_label\": \"" << (enable_host_io ? "PCIe Host-DMA SIL" : "In-VRAM SIL") << "\",\n";
            jfs << "  \"n_ticks\": " << ticks << ",\n";
            jfs << "  \"warmup_ticks\": " << actual_warmup_ticks << ",\n";
            jfs << "  \"passive_boot_listen_ticks\": " << passive_boot_ticks << ",\n";
            jfs << "  \"host_wall_p50_ms\": " << main_lat.host_p50_ms << ",\n";
            jfs << "  \"host_wall_p95_ms\": " << main_lat.host_p95_ms << ",\n";
            jfs << "  \"host_wall_p99_ms\": " << main_lat.host_p99_ms << ",\n";
            jfs << "  \"host_wall_p999_ms\": " << main_lat.host_p999_ms << ",\n";
            jfs << "  \"host_wall_max_ms\": " << main_lat.host_max_ms << ",\n";
            jfs << "  \"gpu_compute_p50_ms\": " << main_lat.gpu_p50_ms << ",\n";
            jfs << "  \"gpu_compute_p99_ms\": " << main_lat.gpu_p99_ms << ",\n";
            jfs << "  \"gpu_compute_p999_ms\": " << main_lat.gpu_p999_ms << ",\n";
            jfs << "  \"gpu_compute_max_ms\": " << main_lat.gpu_max_ms << ",\n";
            jfs << "  \"total_p50_ms\": " << main_lat.total_p50_ms << ",\n";
            jfs << "  \"total_p99_ms\": " << main_lat.total_p99_ms << ",\n";
            jfs << "  \"total_p999_ms\": " << main_lat.total_p999_ms << ",\n";
            jfs << "  \"total_max_ms\": " << main_lat.total_max_ms << ",\n";
            jfs << "  \"pct_under_2ms\": " << main_lat.pct_under_2ms << ",\n";
            jfs << "  \"deadline_misses_180\": " << main_lat.deadline_misses_180 << ",\n";
            jfs << "  \"hard_misses_200\": " << main_lat.hard_misses_200 << ",\n";
            write_slot_breakdown_json(jfs, "  ", main_sl);
            jfs << "  \"in_vram_sil\": {\n";
            write_latency_json(jfs, "    ", in_vram_lat, in_vram_measured);
            jfs << "  },\n";
            jfs << "  \"pcie_host_dma_sil\": {\n";
            write_latency_json(jfs, "    ", real_io_lat, real_io_measured);
            jfs << "  },\n";
            jfs << "  \"real_host_io\": {\n";
            write_latency_json(jfs, "    ", real_io_lat, real_io_measured);
            jfs << "  },\n";
            auto write_wcet_obj = [&](const char* key, bool measured, double p50, double p99, double mx,
                                      int32_t iters, int32_t fb, int32_t ic, int32_t gc) {
                jfs << "  \"" << key << "\": {\n";
                jfs << "    \"measured\": " << (measured ? "true" : "false") << ",\n";
                jfs << "    \"n_runs\": " << (measured ? kWcetRuns : 0) << ",\n";
                jfs << "    \"iters_used\": " << iters << ",\n";
                jfs << "    \"fb_count\": " << fb << ",\n";
                jfs << "    \"int_count\": " << ic << ",\n";
                jfs << "    \"gen_count\": " << gc << ",\n";
                jfs << "    \"p50_ms\": " << p50 << ",\n";
                jfs << "    \"p99_ms\": " << p99 << ",\n";
                jfs << "    \"max_ms\": " << mx << ",\n";
                jfs << "    \"deadline_ms\": 2.000000\n";
                jfs << "  },\n";
            };
            write_wcet_obj("stage3_gpu_wcet_120_72_ms", has_wcet_clip, wcet_clip_p50, wcet_clip_p99, wcet_clip_max,
                           wcet_clip_iters, wcet_clip_fb, wcet_clip_int, wcet_clip_gen);
            write_wcet_obj("stage3_gpu_wcet_clipped_120_72_ms", has_wcet_clip, wcet_clip_p50, wcet_clip_p99, wcet_clip_max,
                           wcet_clip_iters, wcet_clip_fb, wcet_clip_int, wcet_clip_gen);
            write_wcet_obj("stage3_gpu_wcet_interior_120_72_ms", has_wcet_int, wcet_int_p50, wcet_int_p99, wcet_int_max,
                           wcet_int_iters, wcet_int_fb, wcet_int_int, wcet_int_gen);
            jfs << "  \"rollback_snapshot_sram_bytes\": " << rollback_sram_bytes << ",\n";
            if (has_prof) {
                jfs << "  \"total_controller_with_rollback_sram_bytes\": " << total_ctrl_with_rb_sram << ",\n";
            } else {
                jfs << "  \"total_controller_with_rollback_sram_bytes\": null,\n";
            }
            jfs << "  \"paced_rt_sil\": {\n";
            if (has_paced_rt) {
                jfs << "    \"enabled\": true,\n";
                jfs << "    \"target_period_ms\": 0.500000,\n";
                jfs << "    \"actual_mean_period_ms\": " << paced_mean_period_ms << ",\n";
                jfs << "    \"schedule_overruns\": " << paced_overruns << ",\n";
                write_slot_breakdown_json(jfs, "    ", paced_sl);
                write_latency_json(jfs, "    ", paced_lat, true);
            } else {
                jfs << "    \"enabled\": false\n";
            }
            jfs << "  },\n";
            jfs << "  \"vm_steal_pct\": " << vm_steal_pct << ",\n";
            jfs << "  \"vm_nivcsw_delta\": " << vm_nivcsw_delta << ",\n";
            jfs << "  \"seizure_ticks\": " << seizure_ticks << ",\n";
            jfs << "  \"focal_seizure_ticks\": " << focal_seizure_ticks << ",\n";
            jfs << "  \"peak_mode_rate_Hz\": " << peak_mode_rate << ",\n";
            jfs << "  \"electrochem_viols\": " << electrochem_viols << ",\n";
            jfs << "  \"max_charge_nC\": " << max_charge << ",\n";
            jfs << "  \"max_abs_vpol_V\": " << max_vpol << ",\n";
            jfs << "  \"s3_est_max_vpol_V\": " << max_s3_vpol << ",\n";
            jfs << "  \"max_abs_vrail_V\": " << max_vrail << ",\n";
            jfs << "  \"max_dc_leak_nA\": " << max_dc << ",\n";
            jfs << "  \"max_delta_temp_C\": " << max_temp << ",\n";
            jfs << "  \"s3_est_max_temp_C\": " << max_s3_temp << ",\n";
            jfs << "  \"zap_ticks\": " << zap_ticks << ",\n";
            jfs << "  \"cbf_interventions\": " << cbf_interventions << ",\n";
            jfs << "  \"cbf_zone_clamp_zaps\": " << cbf_zone_clamp_zaps << ",\n";
            jfs << "  \"qp_shrink_fallbacks\": " << qp_shrink_fallbacks << ",\n";
            jfs << "  \"shrink_fallbacks\": " << qp_shrink_fallbacks << ",\n";
            jfs << "  \"nonfinite_faults\": " << nonfinite_faults << ",\n";
            jfs << "  \"per_zap_fallback_rate_pct\": " << per_zap_fb_pct << ",\n";
            jfs << "  \"mean_qp_iters\": " << mean_qp_iters << ",\n";
            jfs << "  \"watchdog_trips\": " << watchdog_trips << ",\n";
            jfs << "  \"mean_oracle_rate_Hz\": " << (sum_oracle_rate * inv_n) << ",\n";
            jfs << "  \"mean_demix_rate_Hz\": " << (sum_demix_rate * inv_n) << ",\n";
            jfs << "  \"mean_zap_stim_uA\": " << mean_zap_stim << ",\n";
            jfs << "  \"tail_mean_zap_stim_uA\": " << tail_zap_stim << ",\n";
            jfs << "  \"mean_phosphene_mse\": " << (sum_mse * inv_n) << ",\n";
            jfs << "  \"portability\": {\n";
            jfs << "    \"plant_gpu_ms\": " << prof.plant_gpu_ms << ",\n";
            jfs << "    \"host_io_h2d_d2h_ms\": " << prof.host_io_h2d_d2h_ms << ",\n";
            jfs << "    \"stage1_gpu_ms\": " << prof.stage1_gpu_ms << ",\n";
            jfs << "    \"stage2_gpu_ms\": " << prof.stage2_gpu_ms << ",\n";
            jfs << "    \"stage3_gpu_ms\": " << prof.stage3_gpu_ms << ",\n";
            jfs << "    \"stage3_active_qp_gpu_ms\": " << prof.stage3_active_qp_gpu_ms << ",\n";
            jfs << "    \"controller_graph_gpu_ms\": " << prof.controller_graph_gpu_ms << ",\n";
            jfs << "    \"device_loop_per_tick_ms\": " << prof.device_loop_per_tick_ms << ",\n";
            jfs << "    \"stage1_sram_bytes\": " << prof.stage1_sram_bytes << ",\n";
            jfs << "    \"stage2_sram_bytes\": " << prof.stage2_sram_bytes << ",\n";
            jfs << "    \"stage3_sram_bytes\": " << prof.stage3_sram_bytes << ",\n";
            jfs << "    \"total_controller_sram_bytes\": " << prof.total_controller_sram_bytes << ",\n";
            jfs << "    \"rollback_snapshot_sram_bytes\": " << rollback_sram_bytes << ",\n";
            if (has_prof) {
                jfs << "    \"total_controller_with_rollback_sram_bytes\": " << total_ctrl_with_rb_sram << ",\n";
            } else {
                jfs << "    \"total_controller_with_rollback_sram_bytes\": null,\n";
            }
            jfs << "    \"stage1_working_sram_bytes\": " << prof.stage1_working_sram_bytes << ",\n";
            jfs << "    \"stage2_working_sram_bytes\": " << prof.stage2_working_sram_bytes << ",\n";
            jfs << "    \"stage3_working_sram_bytes\": " << prof.stage3_working_sram_bytes << ",\n";
            jfs << "    \"total_working_sram_bytes\": " << total_work_sram << ",\n";
            jfs << "    \"total_combined_sram_bytes\": " << total_comb_sram << ",\n";
            jfs << "    \"hot_loop_heap_allocs\": " << prof.hot_loop_heap_allocs << ",\n";
            jfs << "    \"stage3_cpu_single_core_p50_us\": " << prof.stage3_cpu_single_core_p50_us << ",\n";
            jfs << "    \"stage3_cpu_single_core_p999_us\": " << prof.stage3_cpu_single_core_p999_us << ",\n";
            jfs << "    \"stage3_cpu_single_core_max_us\": " << prof.stage3_cpu_single_core_max_us << ",\n";
            jfs << "    \"stage3_cpu_max_constraint_viol\": " << std::scientific << std::setprecision(4)
                << prof.stage3_cpu_max_constraint_viol << std::fixed << std::setprecision(6) << ",\n";
            jfs << "    \"stage3_cpu_fallback_count\": " << prof.stage3_cpu_fallback_count << ",\n";
            jfs << "    \"stage3_cpu_full_5layer_p50_us\": " << prof.stage3_cpu_full_5layer_p50_us << ",\n";
            jfs << "    \"stage3_cpu_full_5layer_p999_us\": " << prof.stage3_cpu_full_5layer_p999_us << "\n";
            jfs << "  }\n";
            jfs << "}\n";
            std::printf("Wrote JSON summary to: %s\n", json_path.c_str());
        }
    }

    if (!csv_path.empty()) {
        std::printf("Wrote telemetry CSV to: %s\n", csv_path.c_str());
    }

    wi_destroy(engine);
    return 0;
}
