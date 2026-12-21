// Automated Unit Test:
// Stage 3 Block-Primal / Warp-Dual DT-ISSf-CBF-QP (K <= WI_CBF_MAX_CONSTR = 17, M = 128),
// Double-Precision-Verified Deterministic WCET Scalar-Shrink Fallback, and Stage 3 Fail-Closed
// Safety Verification.
//
// Verifies:
//   Suite 1: Deterministic hand-crafted edge cases
//            (1a analytical half-space, 1b feasible fast path, 1c single-row return cap w/ active box,
//             1d localized zero-feasible zone h=0, 1e tight pinned box umin==umax, 1f n_constr==0,
//             1g 1-active + 127-upper-clipped branch==1 polish regression,
//             1h signed G with negative entries and non-zero feasible polytope)
//   Suite 2: 100 random feasible clinical-like QPs (K = 17, M = 128)
//            Assertions: fb_count <= 2 (target 0/100), worst_viol <= 1e-4,
//            worst_rel_gap <= 5e-3 vs FP64 CPU reference, avg_gpu_ms <= 0.25 ms
//   Suite 3: Collinear / near-singular 10^4 multi-scale stress (30 trials, viol <= 1e-5)
//            + 20 strictly infeasible QPs (clean fallback == 1 & safe anchor)
//            + 10 ultra-tight singular feasible-at-0 fallback safety checks (viol <= 1e-5)
//   Suite 4: Fail-closed NaN / Inf / 1e30f overflow injection (standalone QP & Stage3SafetyShield),
//            explicit WI_SAFE_NONFINITE_FAULT, WI_SAFE_CBF_ZONE_CLAMP, and WI_MODE_SIMPLE_RATE_CLAMP

#include "writein/stage3_cbf.cuh"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

namespace {

using namespace writein;

// Exact independent double-precision CPU reference QP solver
// Solves: min 0.5 ||u - u_nom||^2  s.t.  u_min <= u <= u_max,  G u <= h
void solve_qp_cpu_ref(
    const std::vector<float>& u_nom,
    const std::vector<float>& u_min,
    const std::vector<float>& u_max,
    const std::vector<float>& G,
    const std::vector<float>& h,
    int n_constr,
    std::vector<double>& u_ref
) {
    constexpr int N = WI_N_STIM_ACTIVE;
    u_ref.assign(N, 0.0);
    for (int j = 0; j < N; ++j) {
        u_ref[j] = std::min(std::max(static_cast<double>(u_nom[j]),
                                     static_cast<double>(u_min[j])),
                            static_cast<double>(u_max[j]));
    }
    if (n_constr <= 0) return;

    std::vector<double> Gn(static_cast<size_t>(n_constr) * N, 0.0);
    std::vector<double> hn(static_cast<size_t>(n_constr), 0.0);
    std::vector<double> rn_vec(static_cast<size_t>(n_constr), 0.0);
    std::vector<int> active(static_cast<size_t>(n_constr), 0);

    for (int k = 0; k < n_constr; ++k) {
        double nsq = 0.0;
        for (int j = 0; j < N; ++j) {
            double g = static_cast<double>(G[k * N + j]);
            nsq += g * g;
        }
        double rn = std::sqrt(nsq);
        if (rn > 1e-12) {
            active[k] = 1;
            rn_vec[k] = rn;
            hn[k] = static_cast<double>(h[k]) / rn;
            for (int j = 0; j < N; ++j) {
                Gn[k * N + j] = static_cast<double>(G[k * N + j]) / rn;
            }
        }
    }

    // Build exact signed Gram matrix Q = Gn * Gn^T and compute exact spectral norm via power iter
    std::vector<double> Q(static_cast<size_t>(n_constr) * n_constr, 0.0);
    double gersh_max = 1.0;
    for (int k = 0; k < n_constr; ++k) {
        if (!active[k]) continue;
        double rs = 0.0;
        for (int l = 0; l < n_constr; ++l) {
            if (!active[l]) continue;
            double d = 0.0;
            for (int j = 0; j < N; ++j) d += Gn[k * N + j] * Gn[l * N + j];
            Q[k * n_constr + l] = d;
            rs += std::abs(d);
        }
        if (rs > gersh_max) gersh_max = rs;
    }

    std::vector<double> pv(static_cast<size_t>(n_constr), 0.0);
    double pv_nsq = 0.0;
    for (int k = 0; k < n_constr; ++k) {
        if (active[k]) {
            pv[k] = 1.0 + 0.07 * static_cast<double>((k * 7 + 3) & 15);
            pv_nsq += pv[k] * pv[k];
        }
    }
    if (pv_nsq > 1e-24) {
        double inv = 1.0 / std::sqrt(pv_nsq);
        for (int k = 0; k < n_constr; ++k) pv[k] *= inv;
    }
    double lam_est = 1.0;
    for (int pit = 0; pit < 25; ++pit) {
        std::vector<double> qv(static_cast<size_t>(n_constr), 0.0);
        double qn_sq = 0.0;
        for (int k = 0; k < n_constr; ++k) {
            if (!active[k]) continue;
            double s = 0.0;
            for (int l = 0; l < n_constr; ++l) s += Q[k * n_constr + l] * pv[l];
            qv[k] = s;
            qn_sq += s * s;
        }
        double qn = std::sqrt(qn_sq);
        if (qn > 1e-15) {
            lam_est = qn;
            for (int k = 0; k < n_constr; ++k) pv[k] = qv[k] / qn;
        }
    }
    const double L_gram = std::min(gersh_max, std::max(1.0, 1.01 * lam_est));
    const double step = 0.99 / L_gram;

    std::vector<double> lam(static_cast<size_t>(n_constr), 0.0);
    std::vector<double> y(static_cast<size_t>(n_constr), 0.0);
    std::vector<double> lam_new(static_cast<size_t>(n_constr), 0.0);
    double t = 1.0;
    bool converged = false;

    // Phase 1: High-precision Adaptive-Restart FISTA (up to 2500 iters)
    for (int iter = 0; iter < 2500; ++iter) {
        for (int j = 0; j < N; ++j) {
            double g = 0.0;
            for (int k = 0; k < n_constr; ++k) g += y[k] * Gn[k * N + j];
            double val = static_cast<double>(u_nom[j]) - g;
            u_ref[j] = std::min(std::max(val, static_cast<double>(u_min[j])),
                                static_cast<double>(u_max[j]));
        }

        double r_sum = 0.0;
        double max_kkt = 0.0;
        for (int k = 0; k < n_constr; ++k) {
            if (!active[k]) {
                lam_new[k] = 0.0;
                continue;
            }
            double dot = 0.0;
            for (int j = 0; j < N; ++j) dot += Gn[k * N + j] * u_ref[j];
            double grad = dot - hn[k];
            lam_new[k] = std::max(0.0, y[k] + step * grad);
            r_sum += (y[k] - lam_new[k]) * (lam_new[k] - lam[k]);
            double kkt = std::abs(lam_new[k] - y[k]) / step;
            if (kkt > max_kkt) max_kkt = kkt;
        }

        if (max_kkt < 1e-11) {
            lam = y;
            converged = true;
            break;
        }

        double beta = 0.0;
        if (r_sum > 0.0) {
            t = 1.0;
        } else {
            double t_new = 0.5 * (1.0 + std::sqrt(1.0 + 4.0 * t * t));
            beta = (t - 1.0) / t_new;
            t = t_new;
        }
        for (int k = 0; k < n_constr; ++k) {
            y[k] = std::max(0.0, lam_new[k] + beta * (lam_new[k] - lam[k]));
            lam[k] = lam_new[k];
        }
    }

    // Recover primal from lam
    std::vector<double> v_work(N, 0.0);
    for (int j = 0; j < N; ++j) {
        double g = 0.0;
        for (int k = 0; k < n_constr; ++k) g += lam[k] * Gn[k * N + j];
        v_work[j] = static_cast<double>(u_nom[j]) - g;
        u_ref[j] = std::min(std::max(v_work[j], static_cast<double>(u_min[j])),
                            static_cast<double>(u_max[j]));
    }

    // Phase 2: Exact Gauss-Seidel Dual Coordinate Polish if needed
    if (!converged) {
        for (int sw = 0; sw < 400; ++sw) {
            double max_d = 0.0;
            for (int k = 0; k < n_constr; ++k) {
                if (!active[k]) continue;
                double dot = 0.0;
                for (int j = 0; j < N; ++j) dot += Gn[k * N + j] * u_ref[j];
                double grad = dot - hn[k];
                double l_new = std::max(0.0, lam[k] + grad);
                double delta = l_new - lam[k];
                if (std::abs(delta) > 1e-15) {
                    lam[k] = l_new;
                    if (std::abs(delta) > max_d) max_d = std::abs(delta);
                    for (int j = 0; j < N; ++j) {
                        v_work[j] -= delta * Gn[k * N + j];
                        u_ref[j] = std::min(std::max(v_work[j], static_cast<double>(u_min[j])),
                                            static_cast<double>(u_max[j]));
                    }
                }
            }
            if (max_d < 1e-11) break;
        }
    }
}

struct GpuQpRunner {
    cudaStream_t stream{nullptr};
    float* d_unom{nullptr};
    float* d_umin{nullptr};
    float* d_umax{nullptr};
    float* d_G{nullptr};
    float* d_h{nullptr};
    float* d_uout{nullptr};
    uint32_t* d_fb{nullptr};

    void init() {
        cudaStreamCreate(&stream);
        cudaMalloc(&d_unom, WI_N_STIM_ACTIVE * sizeof(float));
        cudaMalloc(&d_umin, WI_N_STIM_ACTIVE * sizeof(float));
        cudaMalloc(&d_umax, WI_N_STIM_ACTIVE * sizeof(float));
        cudaMalloc(&d_G,    WI_CBF_MAX_CONSTR * WI_N_STIM_ACTIVE * sizeof(float));
        cudaMalloc(&d_h,    WI_CBF_MAX_CONSTR * sizeof(float));
        cudaMalloc(&d_uout, WI_N_STIM_ACTIVE * sizeof(float));
        cudaMalloc(&d_fb,   sizeof(uint32_t));
    }

    void destroy() {
        cudaFree(d_unom);
        cudaFree(d_umin);
        cudaFree(d_umax);
        cudaFree(d_G);
        cudaFree(d_h);
        cudaFree(d_uout);
        cudaFree(d_fb);
        cudaStreamDestroy(stream);
    }

    void solve(
        const std::vector<float>& unom,
        const std::vector<float>& umin,
        const std::vector<float>& umax,
        const std::vector<float>& G,
        const std::vector<float>& h,
        int n_constr,
        std::vector<float>& uout,
        uint32_t& fb_flag
    ) {
        cudaMemcpyAsync(d_unom, unom.data(), WI_N_STIM_ACTIVE * sizeof(float), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_umin, umin.data(), WI_N_STIM_ACTIVE * sizeof(float), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_umax, umax.data(), WI_N_STIM_ACTIVE * sizeof(float), cudaMemcpyHostToDevice, stream);
        if (n_constr > 0) {
            cudaMemcpyAsync(d_G, G.data(), static_cast<size_t>(n_constr) * WI_N_STIM_ACTIVE * sizeof(float), cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(d_h, h.data(), static_cast<size_t>(n_constr) * sizeof(float), cudaMemcpyHostToDevice, stream);
        }
        Stage3SafetyShield::solve_cbf_qp_standalone(stream, d_unom, d_umin, d_umax, d_G, d_h, n_constr, d_uout, d_fb);
        uout.resize(WI_N_STIM_ACTIVE);
        cudaMemcpyAsync(uout.data(), d_uout, WI_N_STIM_ACTIVE * sizeof(float), cudaMemcpyDeviceToHost, stream);
        cudaMemcpyAsync(&fb_flag, d_fb, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
    }
};

double check_max_violation(const std::vector<float>& G, const std::vector<float>& h, int n_constr, const std::vector<float>& u) {
    double max_v = -1e30;
    for (int k = 0; k < n_constr; ++k) {
        double gu = 0.0;
        for (int j = 0; j < WI_N_STIM_ACTIVE; ++j) {
            gu += static_cast<double>(G[k * WI_N_STIM_ACTIVE + j]) * static_cast<double>(u[j]);
        }
        double v = gu - static_cast<double>(h[k]);
        if (v > max_v) max_v = v;
    }
    return max_v;
}

bool check_box_and_finite(const std::vector<float>& u, const std::vector<float>& umin, const std::vector<float>& umax) {
    for (int j = 0; j < WI_N_STIM_ACTIVE; ++j) {
        if (!std::isfinite(u[j])) return false;
        if (u[j] < umin[j] - 1e-4f || u[j] > umax[j] + 1e-4f) return false;
    }
    return true;
}

double objective(const std::vector<float>& u, const std::vector<float>& unom) {
    double s = 0.0;
    for (int j = 0; j < WI_N_STIM_ACTIVE; ++j) {
        double d = static_cast<double>(u[j]) - static_cast<double>(unom[j]);
        s += 0.5 * d * d;
    }
    return s;
}

double objective_d(const std::vector<double>& u, const std::vector<float>& unom) {
    double s = 0.0;
    for (int j = 0; j < WI_N_STIM_ACTIVE; ++j) {
        double d = u[j] - static_cast<double>(unom[j]);
        s += 0.5 * d * d;
    }
    return s;
}

int stim_zone(int j) {
    int m = j >> 1;
    int mx = m & 7;
    int my = m >> 3;
    return ((my >> 1) << 2) | (mx >> 1);
}

} // namespace

int main() {
    static_assert(WI_CBF_MAX_CONSTR == 17, "DT-CBF requires WI_CBF_MAX_CONSTR == 17 (1 return + 16 zones)");

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        std::fprintf(stderr, "FAIL: No CUDA device available\n");
        return 1;
    }

    GpuQpRunner runner;
    runner.init();
    std::mt19937 rng(20261217u);

    constexpr int N = WI_N_STIM_ACTIVE;
    int failures = 0;

    // -------------------------------------------------------------------------
    // Suite 1: Deterministic Hand-Crafted Edge Cases
    // -------------------------------------------------------------------------
    {
        // 1a. Analytical active half-space projection (interior solution)
        std::vector<float> umin(N, 0.0f), umax(N, 40.0f);
        std::vector<float> unom(N, 20.0f);
        std::vector<float> G(N, 0.0f);
        double norm_sq = 0.0;
        double dot_nom = 0.0;
        std::uniform_real_distribution<float> dist_a(0.5f, 1.5f);
        for (int j = 0; j < N; ++j) {
            G[j] = dist_a(rng);
            norm_sq += static_cast<double>(G[j]) * static_cast<double>(G[j]);
            dot_nom += static_cast<double>(G[j]) * static_cast<double>(unom[j]);
        }

        std::vector<float> h_active = { static_cast<float>(dot_nom - 0.15 * norm_sq * 5.0) };
        double scale = (dot_nom - static_cast<double>(h_active[0])) / norm_sq;
        std::vector<float> u_exact(N);
        for (int j = 0; j < N; ++j) {
            u_exact[j] = static_cast<float>(static_cast<double>(unom[j]) - scale * static_cast<double>(G[j]));
        }

        std::vector<float> uout;
        uint32_t fb = 0;
        runner.solve(unom, umin, umax, G, h_active, 1, uout, fb);

        float max_err = 0.0f;
        for (int j = 0; j < N; ++j) max_err = std::max(max_err, std::fabs(uout[j] - u_exact[j]));
        double viol = check_max_violation(G, h_active, 1, uout);
        if (!check_box_and_finite(uout, umin, umax) || max_err > 1e-3f || viol > 1e-4 || fb != 0u) {
            std::fprintf(stderr, "FAIL Suite 1a (analytical projection): max_err=%.6f viol=%.6e fb=%u\n",
                         max_err, viol, fb);
            ++failures;
        } else {
            std::printf("[PASS] Suite 1a: Analytical half-space projection (max_err=%.2e, viol=%.2e, fb=%u)\n",
                        max_err, viol, fb);
        }

        // 1b. Strictly feasible fast path
        std::vector<float> h_feas = { static_cast<float>(dot_nom + 100.0) };
        runner.solve(unom, umin, umax, G, h_feas, 1, uout, fb);
        float fast_err = 0.0f;
        for (int j = 0; j < N; ++j) fast_err = std::max(fast_err, std::fabs(uout[j] - unom[j]));
        if (fast_err > 1e-6f || fb != 0u) {
            std::fprintf(stderr, "FAIL Suite 1b (feasible fast path): fast_err=%.6e fb=%u\n", fast_err, fb);
            ++failures;
        } else {
            std::printf("[PASS] Suite 1b: Strictly feasible fast path (err=%.2e, fb=%u)\n", fast_err, fb);
        }

        // 1c. Single-row return-current simplex projection with active lower & upper box bounds
        {
            std::vector<float> umin_c(N, 0.0f), umax_c(N, 0.0f), unom_c(N, 0.0f), G_c(N, 1.0f);
            for (int j = 0; j < N; ++j) {
                umax_c[j] = (j % 4 == 0) ? 10.0f : 40.0f;
                unom_c[j] = (j < 40) ? 2.0f : ((j < 96) ? 18.0f : 35.0f);
            }
            std::vector<float> h_c = { 600.0f };
            std::vector<double> u_ref_c;
            solve_qp_cpu_ref(unom_c, umin_c, umax_c, G_c, h_c, 1, u_ref_c);
            runner.solve(unom_c, umin_c, umax_c, G_c, h_c, 1, uout, fb);

            float err_c = 0.0f;
            for (int j = 0; j < N; ++j) err_c = std::max(err_c, static_cast<float>(std::abs(uout[j] - u_ref_c[j])));
            double viol_c = check_max_violation(G_c, h_c, 1, uout);
            if (!check_box_and_finite(uout, umin_c, umax_c) || err_c > 1e-3f || viol_c > 1e-4 || fb != 0u) {
                std::fprintf(stderr, "FAIL Suite 1c (single-row active box): err=%.6f viol=%.6e fb=%u\n",
                             err_c, viol_c, fb);
                ++failures;
            } else {
                std::printf("[PASS] Suite 1c: Single-row return cap w/ active box (err=%.2e, viol=%.2e, fb=%u)\n",
                            err_c, viol_c, fb);
            }
        }

        // 1d. Zero-feasible localized zone (h[1+5] == 0.0f for zone 5; other 15 zones healthy & active)
        {
            constexpr int K = WI_CBF_MAX_CONSTR;
            std::vector<float> umin_d(N, 0.0f), umax_d(N, 40.0f), unom_d(N, 12.0f);
            std::vector<float> G_d(static_cast<size_t>(K) * N, 0.0f);
            std::vector<float> h_d(K, 0.0f);
            for (int j = 0; j < N; ++j) G_d[j] = 1.0f;
            h_d[0] = 600.0f;
            for (int r = 0; r < WI_N_HEAT_ZONES; ++r) {
                for (int j = 0; j < N; ++j) {
                    if (stim_zone(j) == r) {
                        G_d[(1 + r) * N + j] = 0.12f;
                    }
                }
                h_d[1 + r] = (r == 5) ? 0.0f : 6.0f;
            }
            runner.solve(unom_d, umin_d, umax_d, G_d, h_d, K, uout, fb);
            double viol_d = check_max_violation(G_d, h_d, K, uout);
            float zone5_max = 0.0f;
            float healthy_min = 1e9f;
            for (int j = 0; j < N; ++j) {
                if (stim_zone(j) == 5) zone5_max = std::max(zone5_max, std::fabs(uout[j]));
                else healthy_min = std::min(healthy_min, uout[j]);
            }
            if (!check_box_and_finite(uout, umin_d, umax_d) || viol_d > 1e-5 || zone5_max > 1e-4f || healthy_min < 2.0f || fb != 0u) {
                std::fprintf(stderr, "FAIL Suite 1d (zero-feasible zone 5): viol=%.6e z5_max=%.6f healthy_min=%.3f fb=%u\n",
                             viol_d, zone5_max, healthy_min, fb);
                ++failures;
            } else {
                std::printf("[PASS] Suite 1d: Zero-feasible localized zone (viol=%.2e, z5_max=%.2e, healthy_min=%.2f uA, fb=%u)\n",
                            viol_d, zone5_max, healthy_min, fb);
            }
        }

        // 1e. Tight pinned box (umin == umax on 32 channels + active multi-row clinical constraints)
        {
            constexpr int K = WI_CBF_MAX_CONSTR;
            std::vector<float> umin_e(N, 0.0f), umax_e(N, 40.0f), unom_e(N, 25.0f);
            for (int j = 0; j < N; ++j) {
                if ((j & 3) == 0) {
                    umin_e[j] = 4.0f;
                    umax_e[j] = 4.0f; // pinned exact value
                } else if ((j & 7) == 7) {
                    umin_e[j] = 0.0f;
                    umax_e[j] = 0.0f; // fault-latched zero channel
                }
            }
            std::vector<float> G_e(static_cast<size_t>(K) * N, 0.0f);
            std::vector<float> h_e(K, 0.0f);
            for (int j = 0; j < N; ++j) G_e[j] = 1.0f;
            h_e[0] = 550.0f;
            for (int r = 0; r < WI_N_HEAT_ZONES; ++r) {
                for (int j = 0; j < N; ++j) {
                    if (stim_zone(j) == r) G_e[(1 + r) * N + j] = 0.10f;
                }
                h_e[1 + r] = 5.0f;
            }
            std::vector<double> u_ref_e;
            solve_qp_cpu_ref(unom_e, umin_e, umax_e, G_e, h_e, K, u_ref_e);
            runner.solve(unom_e, umin_e, umax_e, G_e, h_e, K, uout, fb);
            double viol_e = check_max_violation(G_e, h_e, K, uout);
            double obj_g = objective(uout, unom_e);
            double obj_r = objective_d(u_ref_e, unom_e);
            double gap_e = (obj_g - obj_r) / std::max(1.0, obj_r);
            if (!check_box_and_finite(uout, umin_e, umax_e) || viol_e > 1e-4 || gap_e > 5e-3 || fb != 0u) {
                std::fprintf(stderr, "FAIL Suite 1e (tight pinned box): viol=%.6e gap=%.6e fb=%u\n",
                             viol_e, gap_e, fb);
                ++failures;
            } else {
                std::printf("[PASS] Suite 1e: Tight pinned box + K=17 active QP (viol=%.2e, rel_gap=%.2e, fb=%u)\n",
                            viol_e, gap_e, fb);
            }
        }

        // 1f. Zero constraints (n_constr == 0 -> pure box clip)
        {
            std::vector<float> unom_f(N, 55.0f), umin_f(N, 5.0f), umax_f(N, 30.0f);
            unom_f[0] = -10.0f;
            unom_f[1] = 15.0f;
            std::vector<float> G_empty, h_empty;
            runner.solve(unom_f, umin_f, umax_f, G_empty, h_empty, 0, uout, fb);
            bool ok_f = (fb == 0u) && (std::fabs(uout[0] - 5.0f) < 1e-6f)
                     && (std::fabs(uout[1] - 15.0f) < 1e-6f) && (std::fabs(uout[2] - 30.0f) < 1e-6f);
            if (!ok_f) {
                std::fprintf(stderr, "FAIL Suite 1f (n_constr==0): u[0]=%.3f u[1]=%.3f u[2]=%.3f fb=%u\n",
                             uout[0], uout[1], uout[2], fb);
                ++failures;
            } else {
                std::printf("[PASS] Suite 1f: n_constr == 0 pure box projection (fb=%u)\n", fb);
            }
        }

        // 1g. Upward 1D polish regression: 1 active interior coordinate + 127 upper-clipped coordinates.
        //     With G[0][0] = 0.1 and G[0][1..127] = 1.0, active slope g_0^2 = 7.87e-5 is ~12,700x
        //     smaller than ||G[0]||_2^2 = 1.0, forcing Step 3d branch==1 polish to run and verifying
        //     exact active-only slope without counting upper-saturated coordinates.
        {
            std::vector<float> umin_g(N, 0.0f), umax_g(N, 40.0f), unom_g(N, 1000.0f);
            unom_g[0] = 35.0f; // single interior active channel; channels 1..127 are far upper-clipped
            std::vector<float> G_g(N, 1.0f);
            G_g[0] = 0.1f;
            std::vector<float> h_g = { 127.0f * 40.0f + 0.1f * 10.0f }; // exact analytical u*[0] = 10.0, u*[1..127] = 40.0

            std::vector<double> u_ref_g;
            solve_qp_cpu_ref(unom_g, umin_g, umax_g, G_g, h_g, 1, u_ref_g);
            runner.solve(unom_g, umin_g, umax_g, G_g, h_g, 1, uout, fb);

            float max_err_exact = std::fabs(uout[0] - 10.0f);
            float max_err_ref   = static_cast<float>(std::abs(uout[0] - u_ref_g[0]));
            for (int j = 1; j < N; ++j) {
                max_err_exact = std::max(max_err_exact, std::fabs(uout[j] - 40.0f));
                max_err_ref   = std::max(max_err_ref, static_cast<float>(std::abs(uout[j] - u_ref_g[j])));
            }
            double viol_g = check_max_violation(G_g, h_g, 1, uout);

            // Second subcase: uniform weights + 16 tightly coupled rows (high Gram norm -> forces polish)
            constexpr int K17 = WI_CBF_MAX_CONSTR;
            std::vector<float> unom_g2(N, 600.0f);
            unom_g2[0] = 30.0f;
            std::vector<float> G_g2(static_cast<size_t>(K17) * N, 1.0f);
            std::vector<float> h_g2(K17, 127.0f * 40.0f + 20.0f);
            h_g2[0] = 127.0f * 40.0f + 10.0f; // binding row -> exact u*[0] = 10.0, u*[1..127] = 40.0
            std::vector<double> u_ref_g2;
            solve_qp_cpu_ref(unom_g2, umin_g, umax_g, G_g2, h_g2, K17, u_ref_g2);
            std::vector<float> uout_g2;
            uint32_t fb_g2 = 0;
            runner.solve(unom_g2, umin_g, umax_g, G_g2, h_g2, K17, uout_g2, fb_g2);
            float max_err_g2 = std::fabs(uout_g2[0] - 10.0f);
            for (int j = 1; j < N; ++j) {
                max_err_g2 = std::max(max_err_g2, std::fabs(uout_g2[j] - 40.0f));
            }
            double viol_g2 = check_max_violation(G_g2, h_g2, K17, uout_g2);

            // Note: Stage 3 intentionally applies a 1.5e-6 * |h| conservative FP32-to-FP64
            // feasibility slack (hn_solve = hn - 1.5e-6 * |hn|), which shifts u*[0] by
            // -(1.5e-6 * h_g) / G_g[0] = -0.0762 uA on sub1 (vs -23.8 uA stall under the
            // old 128x slope bug) and -0.00764 uA on sub2. Verify both exact match to the
            // slacked root (< 5e-3 uA) and strict primal feasibility.
            const float u0_slacked_sub1 = 10.0f - (1.5e-6f * h_g[0]) / G_g[0];
            const float u0_slacked_sub2 = 10.0f - (1.5e-6f * h_g2[0]) / G_g2[0];
            const float slack_err_sub1  = std::fabs(uout[0] - u0_slacked_sub1);
            const float slack_err_sub2  = std::fabs(uout_g2[0] - u0_slacked_sub2);

            if (!check_box_and_finite(uout, umin_g, umax_g) || slack_err_sub1 > 5e-3f || max_err_exact > 0.10f ||
                max_err_ref > 0.10f || viol_g > 1e-4 || fb != 0u ||
                !check_box_and_finite(uout_g2, umin_g, umax_g) || slack_err_sub2 > 5e-3f || max_err_g2 > 0.015f ||
                viol_g2 > 1e-4 || fb_g2 != 0u) {
                std::fprintf(stderr,
                             "FAIL Suite 1g (1-active + 127-upper-clipped polish): "
                             "sub1(u0=%.4f err=%.4e slack_err=%.4e viol=%.3e fb=%u) "
                             "sub2(u0=%.4f err=%.4e slack_err=%.4e viol=%.3e fb=%u)\n",
                             uout[0], max_err_exact, slack_err_sub1, viol_g, fb,
                             uout_g2[0], max_err_g2, slack_err_sub2, viol_g2, fb_g2);
                ++failures;
            } else {
                std::printf("[PASS] Suite 1g: 1-active + 127-upper-clipped branch==1 polish "
                            "(sub1 u0=%.4f slack_err=%.2e viol=%.2e fb=%u | sub2 u0=%.4f slack_err=%.2e viol=%.2e fb=%u)\n",
                            uout[0], slack_err_sub1, viol_g, fb, uout_g2[0], slack_err_sub2, viol_g2, fb_g2);
            }
        }

        // 1h. Signed G with negative entries and strictly non-zero feasible polytope (u=0 infeasible)
        {
            constexpr int K = WI_CBF_MAX_CONSTR;
            std::vector<float> umin_h(N, 0.0f), umax_h(N, 40.0f), ufeas_h(N, 0.0f), unom_h(N, 0.0f);
            for (int j = 0; j < N; ++j) {
                ufeas_h[j] = 14.0f + 6.0f * static_cast<float>(j % 4) / 3.0f; // in [14, 20]
                int z = stim_zone(j);
                unom_h[j] = ((z & 1) == 0) ? 4.0f : 34.0f; // violates both negative and positive rows
            }
            std::vector<float> G_h(static_cast<size_t>(K) * N, 0.0f);
            std::vector<float> h_h(K, 0.0f);
            // Row 0: standard positive sum cap
            for (int j = 0; j < N; ++j) G_h[j] = 1.0f;
            // Rows 1..8: mixed-sign differential lower-bound constraints (-0.8 on even zone + 0.5 on odd zone)
            for (int p = 0; p < 8; ++p) {
                for (int j = 0; j < N; ++j) {
                    int z = stim_zone(j);
                    if (z == 2 * p)          G_h[(1 + p) * N + j] = -0.8f;
                    else if (z == 2 * p + 1) G_h[(1 + p) * N + j] =  0.5f;
                }
            }
            // Rows 9..16: opposite mixed-sign constraints (+0.6 on even zone - 0.3 on odd zone)
            for (int p = 0; p < 8; ++p) {
                for (int j = 0; j < N; ++j) {
                    int z = stim_zone(j);
                    if (z == 2 * p)          G_h[(9 + p) * N + j] =  0.6f;
                    else if (z == 2 * p + 1) G_h[(9 + p) * N + j] = -0.3f;
                }
            }
            for (int k = 0; k < K; ++k) {
                double gu_f = 0.0;
                for (int j = 0; j < N; ++j) gu_f += static_cast<double>(G_h[k * N + j]) * static_cast<double>(ufeas_h[j]);
                h_h[k] = static_cast<float>((k == 0) ? (gu_f + 15.0) : (gu_f + 0.2));
            }

            std::vector<float> zeros(N, 0.0f);
            double zero_viol = check_max_violation(G_h, h_h, K, zeros);

            std::vector<double> u_ref_h;
            solve_qp_cpu_ref(unom_h, umin_h, umax_h, G_h, h_h, K, u_ref_h);
            runner.solve(unom_h, umin_h, umax_h, G_h, h_h, K, uout, fb);

            double viol_h = check_max_violation(G_h, h_h, K, uout);
            double obj_g  = objective(uout, unom_h);
            double obj_r  = objective_d(u_ref_h, unom_h);
            double gap_h  = (obj_g - obj_r) / std::max(1.0, obj_r);
            float max_u_diff = 0.0f;
            for (int j = 0; j < N; ++j) {
                max_u_diff = std::max(max_u_diff, static_cast<float>(std::abs(uout[j] - u_ref_h[j])));
            }
            if (zero_viol <= 1.0 || !check_box_and_finite(uout, umin_h, umax_h) ||
                viol_h > 1e-4 || gap_h > 5e-3 || gap_h < -1e-4 || fb != 0u) {
                std::fprintf(stderr,
                             "FAIL Suite 1h (signed G non-zero feasible): zero_viol=%.2f viol=%.4e gap=%.4e max_diff=%.4e fb=%u\n",
                             zero_viol, viol_h, gap_h, max_u_diff, fb);
                ++failures;
            } else {
                std::printf("[PASS] Suite 1h: Signed G with negative entries & non-zero polytope "
                            "(u=0 viol=%.1f, viol=%.2e, rel_gap=%.2e, max_diff=%.2e, fb=%u)\n",
                            zero_viol, viol_h, gap_h, max_u_diff, fb);
            }
        }
    }

    // -------------------------------------------------------------------------
    // Suite 2: 100 Random Feasible Clinical-Like QPs (K = 17, M = 128)
    //          Assertions:
    //            fb_count <= 2 (<= 2%, target 0/100)
    //            worst_viol <= 1e-4
    //            worst_rel_gap <= 5e-3 (checked on all 100 trials)
    //            avg_gpu_ms <= 0.25 ms
    // -------------------------------------------------------------------------
    {
        std::uniform_real_distribution<float> dist_umax(18.0f, 40.0f);
        std::uniform_real_distribution<float> dist_u01(0.0f, 1.0f);
        std::uniform_real_distribution<float> dist_g(0.0f, 1.0f);

        double worst_viol = -1e30;
        double worst_rel_gap = -1e30;
        double min_rel_gap = 1e30;
        int fb_count = 0;

        cudaEvent_t ev0, ev1;
        cudaEventCreate(&ev0);
        cudaEventCreate(&ev1);
        float total_gpu_ms = 0.0f;

        int s2_fail_before = failures;
        constexpr int K = WI_CBF_MAX_CONSTR; // 17
        for (int trial = 0; trial < 100; ++trial) {
            std::vector<float> umin(N, 0.0f), umax(N), unom(N), ufeas(N);
            for (int j = 0; j < N; ++j) {
                // Inject occasional fault-latched zero channels on clinical trials
                if (trial % 5 == 0 && (j == (trial % 64) * 2 || j == (trial % 64) * 2 + 1)) {
                    umax[j]  = 0.0f;
                    ufeas[j] = 0.0f;
                    unom[j]  = 20.0f;
                } else {
                    umax[j]  = dist_umax(rng);
                    ufeas[j] = umax[j] * (0.12f + 0.35f * dist_u01(rng));
                    unom[j]  = umax[j] * (0.60f + 0.65f * dist_u01(rng)); // intentionally above feasible polytope
                }
            }

            std::vector<float> G(static_cast<size_t>(K) * N, 0.0f);
            std::vector<float> h(static_cast<size_t>(K), 0.0f);

            // Row 0: Clinical global net return-current row
            for (int j = 0; j < N; ++j) G[j] = 1.0f;

            // Rows 1..16: Realistic 16 independent regional DT-ISSf-CBF rows (with aligned 0.55/0.15 local
            //             weights + neighbor passing-axon bleed; every 5th trial uses stronger cross-zone bleed)
            const bool dense_bleed = (trial % 5 == 4);
            for (int r = 0; r < WI_N_HEAT_ZONES; ++r) {
                int rx = r & 3;
                int ry = r >> 2;
                int hot_sub = trial & 3;
                for (int j = 0; j < N; ++j) {
                    int m = j >> 1;
                    int z = stim_zone(j);
                    int zx = z & 3;
                    int zy = z >> 2;
                    int dist = std::abs(zx - rx) + std::abs(zy - ry);
                    if (z == r) {
                        int sub = ((m & 1) | (((m >> 3) & 1) << 1));
                        float w = (sub == hot_sub) ? 0.55f : 0.15f;
                        G[(1 + r) * N + j] = w * (0.09f + 0.07f * dist_g(rng));
                    } else if (dist == 1) {
                        G[(1 + r) * N + j] = (dense_bleed ? 0.018f : 0.008f) * (0.4f + 0.6f * dist_g(rng));
                    } else if (dense_bleed && dist == 2) {
                        G[(1 + r) * N + j] = 0.003f * dist_g(rng);
                    }
                }
            }

            // Guarantee feasibility at ufeas (with tight binding active constraints)
            for (int k = 0; k < K; ++k) {
                double gu_feas = 0.0;
                for (int j = 0; j < N; ++j) {
                    gu_feas += static_cast<double>(G[k * N + j]) * static_cast<double>(ufeas[j]);
                }
                // Mix of tightly binding and mildly slack regional ceilings
                double slack_mult = (k == 0) ? (1.0 + 0.02 * dist_u01(rng))
                                             : (1.0 + 0.15 * dist_u01(rng));
                h[k] = static_cast<float>(gu_feas * slack_mult);
            }

            cudaMemcpy(runner.d_unom, unom.data(), N * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(runner.d_umin, umin.data(), N * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(runner.d_umax, umax.data(), N * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(runner.d_G, G.data(), static_cast<size_t>(K) * N * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(runner.d_h, h.data(), static_cast<size_t>(K) * sizeof(float), cudaMemcpyHostToDevice);

            cudaEventRecord(ev0, runner.stream);
            Stage3SafetyShield::solve_cbf_qp_standalone(
                runner.stream, runner.d_unom, runner.d_umin, runner.d_umax,
                runner.d_G, runner.d_h, K, runner.d_uout, runner.d_fb
            );
            cudaEventRecord(ev1, runner.stream);
            cudaStreamSynchronize(runner.stream);

            float ms = 0.0f;
            cudaEventElapsedTime(&ms, ev0, ev1);
            total_gpu_ms += ms;

            std::vector<float> uout(N);
            uint32_t fb = 0;
            cudaMemcpy(uout.data(), runner.d_uout, N * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(&fb, runner.d_fb, sizeof(uint32_t), cudaMemcpyDeviceToHost);
            if (fb != 0u) ++fb_count;

            if (!check_box_and_finite(uout, umin, umax)) {
                std::fprintf(stderr, "FAIL Suite 2 trial %d: box/finite violation\n", trial);
                ++failures;
                break;
            }
            double viol = check_max_violation(G, h, K, uout);
            if (viol > worst_viol) worst_viol = viol;
            if (viol > 1e-4) {
                std::fprintf(stderr, "FAIL Suite 2 trial %d: constraint violation %.6e > 1e-4\n",
                             trial, viol);
                ++failures;
                break;
            }

            // Independent double-precision optimality verification on every trial
            std::vector<double> u_ref;
            solve_qp_cpu_ref(unom, umin, umax, G, h, K, u_ref);
            double obj_gpu = objective(uout, unom);
            double obj_ref = objective_d(u_ref, unom);
            double rel_gap = (obj_gpu - obj_ref) / std::max(1.0, obj_ref);
            if (rel_gap > worst_rel_gap) worst_rel_gap = rel_gap;
            if (rel_gap < min_rel_gap)   min_rel_gap   = rel_gap;
            if (rel_gap > 5e-3 || rel_gap < -1e-4) {
                std::fprintf(stderr, "FAIL Suite 2 trial %d: objective gap out of bounds "
                             "(gpu=%.4f, ref=%.4f, rel_gap=%.6e, fb=%u)\n",
                             trial, obj_gpu, obj_ref, rel_gap, fb);
                ++failures;
                break;
            }
        }

        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
        float avg_ms = total_gpu_ms / 100.0f;
        if (fb_count > 2) {
            std::fprintf(stderr, "FAIL Suite 2: fallback rate too high (%d/100 > 2/100 limit)\n", fb_count);
            ++failures;
        }
        if (avg_ms > 0.25f) {
            std::fprintf(stderr, "FAIL Suite 2: QP solver too slow (avg=%.4f ms > 0.25 ms)\n", avg_ms);
            ++failures;
        }
        if (failures == s2_fail_before) {
            std::printf("[PASS] Suite 2: 100 random feasible clinical QPs (K=17, M=128) "
                        "(worst_viol=%.2e, rel_gap=[%.2e, %.2e], fb=%d/100 <= 2, avg_gpu=%.4f ms)\n",
                        worst_viol, min_rel_gap, worst_rel_gap, fb_count, avg_ms);
        }
    }

    // -------------------------------------------------------------------------
    // Suite 3a: 30 Collinear & Near-Singular 10^4 Multi-Scale Stress QPs (K = 17)
    //           STRICT ASSERTION: worst_viol <= 1e-5
    // -------------------------------------------------------------------------
    {
        std::uniform_real_distribution<float> dist_u01(0.0f, 1.0f);
        int s3a_fail_before = failures;
        double worst_viol = -1e30;
        int s3a_fb = 0;
        constexpr int K = WI_CBF_MAX_CONSTR;
        for (int trial = 0; trial < 30; ++trial) {
            std::vector<float> umin(N, 0.0f), umax(N, 40.0f), unom(N), ufeas(N);
            for (int j = 0; j < N; ++j) {
                ufeas[j] = 5.0f + 10.0f * dist_u01(rng);
                unom[j]  = 30.0f + 15.0f * dist_u01(rng);
            }

            std::vector<float> base_row(N);
            for (int j = 0; j < N; ++j) base_row[j] = 0.5f + dist_u01(rng);

            std::vector<float> G(static_cast<size_t>(K) * N, 0.0f);
            std::vector<float> h(static_cast<size_t>(K), 0.0f);
            for (int k = 0; k < K; ++k) {
                float row_scale = std::pow(10.0f, -2.0f + 4.0f * (static_cast<float>(k) / static_cast<float>(K - 1)));
                double gu_feas = 0.0;
                for (int j = 0; j < N; ++j) {
                    float val = 0.0f;
                    if (trial < 10 && k >= 12) {
                        // Collinear scaled duplicate of row (k - 12)
                        val = row_scale * base_row[j];
                    } else if (trial < 10 && k < 5) {
                        val = row_scale * base_row[j];
                    } else {
                        // 0.94 strongly correlated rows across 4 orders of magnitude
                        val = row_scale * (0.94f * base_row[j] + 0.06f * dist_u01(rng));
                    }
                    G[k * N + j] = val;
                    gu_feas += static_cast<double>(val) * static_cast<double>(ufeas[j]);
                }
                h[k] = static_cast<float>(gu_feas);
            }

            std::vector<float> uout;
            uint32_t fb = 0;
            runner.solve(unom, umin, umax, G, h, K, uout, fb);
            if (fb != 0u) ++s3a_fb;
            double viol = check_max_violation(G, h, K, uout);
            if (viol > worst_viol) worst_viol = viol;
            if (!check_box_and_finite(uout, umin, umax) || viol > 1e-5) {
                std::fprintf(stderr, "FAIL Suite 3a trial %d (collinear/ill-conditioned): viol=%.6e > 1e-5 (fb=%u)\n",
                             trial, viol, fb);
                ++failures;
                break;
            }
        }
        if (failures == s3a_fail_before) {
            std::printf("[PASS] Suite 3a: 30 collinear & 10^4 multi-scale QPs (worst_viol=%.2e <= 1e-5, fb=%d/30)\n",
                        worst_viol, s3a_fb);
        }
    }

    // -------------------------------------------------------------------------
    // Suite 3b: 20 Strictly Infeasible QPs -> Mandatory Clean WCET Fallback
    // -------------------------------------------------------------------------
    {
        std::uniform_real_distribution<float> dist_u01(0.0f, 1.0f);
        int s3b_fail_before = failures;
        int fb_triggered = 0;
        for (int trial = 0; trial < 20; ++trial) {
            const int K = (trial % 2 == 0) ? WI_CBF_MAX_CONSTR : 6;
            std::vector<float> umin(N, (trial >= 10 && trial < 15) ? 5.0f : 0.0f);
            std::vector<float> umax(N, 40.0f);
            std::vector<float> unom(N, 35.0f);
            std::vector<float> G(static_cast<size_t>(K) * N, 0.0f);
            std::vector<float> h(static_cast<size_t>(K), 100.0f);

            for (int k = 0; k < K; ++k) {
                for (int j = 0; j < N; ++j) G[k * N + j] = 0.5f + dist_u01(rng);
            }
            if (trial < 10) {
                // Negative h_k with G >= 0 and u >= 0 -> strictly infeasible, must shrink to u = 0
                h[trial % K] = -2.5f;
            } else if (trial < 15) {
                // Non-zero lower bound u_min = 5 conflicts with h_0 = 1.0 -> must shrink to u_min and flag fallback
                h[0] = 1.0f;
            } else {
                // Degenerate zero-row infeasibility 0 <= -1.0
                for (int j = 0; j < N; ++j) G[2 * N + j] = 0.0f;
                h[2] = -1.0f;
            }

            std::vector<float> uout;
            uint32_t fb = 0;
            runner.solve(unom, umin, umax, G, h, K, uout, fb);
            if (fb != 0u) ++fb_triggered;

            bool ok = (fb == 1u) && check_box_and_finite(uout, umin, umax);
            if (trial < 10 || trial >= 15) {
                for (int j = 0; j < N; ++j) {
                    if (std::fabs(uout[j]) > 1e-6f) ok = false;
                }
            } else {
                for (int j = 0; j < N; ++j) {
                    if (std::fabs(uout[j] - umin[j]) > 1e-5f) ok = false;
                }
            }
            if (!ok) {
                std::fprintf(stderr, "FAIL Suite 3b trial %d (infeasible fallback): fb=%u u[0]=%.6f\n",
                             trial, fb, uout[0]);
                ++failures;
                break;
            }
        }
        if (failures == s3b_fail_before) {
            std::printf("[PASS] Suite 3b: 20 strictly infeasible QPs (fallback=%d/20, safe anchor guaranteed)\n",
                        fb_triggered);
        }
    }

    // -------------------------------------------------------------------------
    // Suite 3c: 10 Ultra-Tight Near-Zero Singular Feasible-at-0 Stress QPs
    //           Guarantees viol <= 1e-5 even under extreme conditioning
    // -------------------------------------------------------------------------
    {
        std::uniform_real_distribution<float> dist_u01(0.0f, 1.0f);
        int s3c_fail_before = failures;
        double worst_viol = -1e30;
        constexpr int K = WI_CBF_MAX_CONSTR;
        for (int trial = 0; trial < 10; ++trial) {
            std::vector<float> umin(N, 0.0f), umax(N, 40.0f), unom(N, 38.0f);
            std::vector<float> G(static_cast<size_t>(K) * N, 0.0f);
            std::vector<float> h(static_cast<size_t>(K), 0.0f);
            for (int k = 0; k < K; ++k) {
                float sc = (k % 2 == 0) ? 100.0f : 0.01f;
                for (int j = 0; j < N; ++j) {
                    G[k * N + j] = sc * (0.99f + 0.01f * dist_u01(rng));
                }
                h[k] = (k == 0) ? 1e-3f : (sc * 0.05f * dist_u01(rng));
            }
            std::vector<float> uout;
            uint32_t fb = 0;
            runner.solve(unom, umin, umax, G, h, K, uout, fb);
            double viol = check_max_violation(G, h, K, uout);
            if (viol > worst_viol) worst_viol = viol;
            if (!check_box_and_finite(uout, umin, umax) || viol > 1e-5) {
                std::fprintf(stderr, "FAIL Suite 3c trial %d (near-zero singular): viol=%.6e > 1e-5 (fb=%u)\n",
                             trial, viol, fb);
                ++failures;
                break;
            }
        }
        if (failures == s3c_fail_before) {
            std::printf("[PASS] Suite 3c: 10 ultra-tight singular feasible-at-0 QPs (worst_viol=%.2e <= 1e-5)\n",
                        worst_viol);
        }
    }

    // -------------------------------------------------------------------------
    // Suite 4: Fail-Closed NaN / Inf / 1e30f Overflow Injection, Zone-Clamp
    //          Accounting (WI_SAFE_CBF_ZONE_CLAMP), & WI_MODE_SIMPLE_RATE_CLAMP
    // -------------------------------------------------------------------------
    {
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        const float pinf = std::numeric_limits<float>::infinity();
        const float ninf = -std::numeric_limits<float>::infinity();
        int s4_fail_before = failures;

        // 4a. Standalone QP fail-closed on NaN, +Inf, and 1e30f row-norm overflow
        {
            std::vector<float> umin(N, 0.0f), umax(N, 40.0f), unom(N, 20.0f);
            std::vector<float> G(N, 1.0f), h = { 600.0f };
            std::vector<float> uout;
            uint32_t fb = 0;

            auto check_all_zero = [&](const std::vector<float>& v) -> bool {
                for (float x : v) {
                    if (!std::isfinite(x) || x != 0.0f) return false;
                }
                return true;
            };

            // Inject NaN into u_nom
            auto unom_nan = unom;
            unom_nan[5] = qnan;
            runner.solve(unom_nan, umin, umax, G, h, 1, uout, fb);
            if (!check_all_zero(uout) || fb == 0u) {
                std::fprintf(stderr, "FAIL Suite 4a (standalone u_nom NaN): u[0]=%.4f fb=%u\n", uout[0], fb);
                ++failures;
            }

            // Inject +Inf into G
            auto G_inf = G;
            G_inf[3] = pinf;
            runner.solve(unom, umin, umax, G_inf, h, 1, uout, fb);
            if (!check_all_zero(uout) || fb == 0u) {
                std::fprintf(stderr, "FAIL Suite 4a (standalone G +Inf): u[0]=%.4f fb=%u\n", uout[0], fb);
                ++failures;
            }

            // Inject NaN into h
            std::vector<float> h_nan = { qnan };
            runner.solve(unom, umin, umax, G, h_nan, 1, uout, fb);
            if (!check_all_zero(uout) || fb == 0u) {
                std::fprintf(stderr, "FAIL Suite 4a (standalone h NaN): u[0]=%.4f fb=%u\n", uout[0], fb);
                ++failures;
            }

            // Inject huge finite 1e30f into G (row norm^2 overflows to +Inf -> must fail closed, no NaN)
            auto G_ovf = G;
            G_ovf[0] = 1.0e30f;
            std::vector<float> h_tight = { 10.0f };
            runner.solve(unom, umin, umax, G_ovf, h_tight, 1, uout, fb);
            if (!check_all_zero(uout) || fb == 0u) {
                std::fprintf(stderr, "FAIL Suite 4a (standalone G 1e30f overflow): u[0]=%.4f fb=%u\n", uout[0], fb);
                ++failures;
            }
        }

        // 4b. Full Stage3SafetyShield fail-closed NaN / Inf / 1e30f injection + flag verification
        {
            wi_engine_config_t def = default_config(WI_MODE_SHIELDED_CBF, 42u);
            Stage3SafetyShield shield;
            shield.init(def.safety, runner.stream);

            float *d_unom = nullptr, *d_modes = nullptr, *d_sync = nullptr, *d_gstats = nullptr;
            float *d_A = nullptr, *d_B = nullptr, *d_bias = nullptr, *d_adapt = nullptr;
            float *d_sig = nullptr, *d_merr = nullptr, *d_vpk = nullptr, *d_z = nullptr, *d_temp = nullptr;
            cudaMalloc(&d_unom,   WI_N_STIM_ACTIVE * sizeof(float));
            cudaMalloc(&d_modes,  WI_N_MODES * sizeof(float));
            cudaMalloc(&d_sync,   WI_N_HEAT_ZONES * sizeof(float));
            cudaMalloc(&d_gstats, 4 * sizeof(float));
            cudaMalloc(&d_A,      WI_N_MODES * WI_N_MODES * sizeof(float));
            cudaMalloc(&d_B,      WI_N_MODES * WI_N_STIM_ACTIVE * sizeof(float));
            cudaMalloc(&d_bias,   WI_N_MODES * sizeof(float));
            cudaMalloc(&d_adapt,  WI_N_MODES * sizeof(float));
            cudaMalloc(&d_sig,    sizeof(float));
            cudaMalloc(&d_merr,   WI_N_MODES * sizeof(float));
            cudaMalloc(&d_vpk,    WI_N_STIM_ACTIVE * sizeof(float));
            cudaMalloc(&d_z,      WI_N_STIM_ACTIVE * sizeof(float));
            cudaMalloc(&d_temp,   WI_N_HEAT_ZONES * sizeof(float));

            std::vector<float> h_unom(WI_N_STIM_ACTIVE, 15.0f);
            std::vector<float> h_modes(WI_N_MODES, 10.0f);
            std::vector<float> h_sync(WI_N_HEAT_ZONES, 0.10f);
            std::vector<float> h_gstats = { 10.0f, 0.10f, 0.0f, 0.0f };
            std::vector<float> h_A(WI_N_MODES * WI_N_MODES, 0.0f);
            for (int m = 0; m < WI_N_MODES; ++m) h_A[m * WI_N_MODES + m] = 0.55f;
            std::vector<float> h_B(WI_N_MODES * WI_N_STIM_ACTIVE, 0.0f);
            for (int j = 0; j < WI_N_STIM_ACTIVE; ++j) h_B[(j >> 1) * WI_N_STIM_ACTIVE + j] = 0.10f;
            std::vector<float> h_bias(WI_N_MODES, 2.0f);
            std::vector<float> h_adapt(WI_N_MODES, 0.0f);
            float h_sig = 0.55f;
            std::vector<float> h_merr(WI_N_MODES, 0.5f);
            std::vector<float> h_vpk(WI_N_STIM_ACTIVE, 0.4f);
            std::vector<float> h_z(WI_N_STIM_ACTIVE, 60000.0f);
            std::vector<float> h_temp(WI_N_HEAT_ZONES, 0.10f);

            auto upload_clean = [&]() {
                shield.update_config(def.safety);
                shield.reset(runner.stream);
                cudaMemcpyAsync(d_unom,   h_unom.data(),   h_unom.size() * sizeof(float),   cudaMemcpyHostToDevice, runner.stream);
                cudaMemcpyAsync(d_modes,  h_modes.data(),  h_modes.size() * sizeof(float),  cudaMemcpyHostToDevice, runner.stream);
                cudaMemcpyAsync(d_sync,   h_sync.data(),   h_sync.size() * sizeof(float),   cudaMemcpyHostToDevice, runner.stream);
                cudaMemcpyAsync(d_gstats, h_gstats.data(), h_gstats.size() * sizeof(float), cudaMemcpyHostToDevice, runner.stream);
                cudaMemcpyAsync(d_A,      h_A.data(),      h_A.size() * sizeof(float),      cudaMemcpyHostToDevice, runner.stream);
                cudaMemcpyAsync(d_B,      h_B.data(),      h_B.size() * sizeof(float),      cudaMemcpyHostToDevice, runner.stream);
                cudaMemcpyAsync(d_bias,   h_bias.data(),   h_bias.size() * sizeof(float),   cudaMemcpyHostToDevice, runner.stream);
                cudaMemcpyAsync(d_adapt,  h_adapt.data(),  h_adapt.size() * sizeof(float),  cudaMemcpyHostToDevice, runner.stream);
                cudaMemcpyAsync(d_sig,    &h_sig,          sizeof(float),                   cudaMemcpyHostToDevice, runner.stream);
                cudaMemcpyAsync(d_merr,   h_merr.data(),   h_merr.size() * sizeof(float),   cudaMemcpyHostToDevice, runner.stream);
                cudaMemcpyAsync(d_vpk,    h_vpk.data(),    h_vpk.size() * sizeof(float),    cudaMemcpyHostToDevice, runner.stream);
                cudaMemcpyAsync(d_z,      h_z.data(),      h_z.size() * sizeof(float),      cudaMemcpyHostToDevice, runner.stream);
                cudaMemcpyAsync(d_temp,   h_temp.data(),   h_temp.size() * sizeof(float),   cudaMemcpyHostToDevice, runner.stream);
            };

            auto run_one_zap = [&](int32_t mode, std::vector<float>& out_u, Stage3TelemetryDev& out_tel) {
                shield.enqueue_step(
                    runner.stream, d_unom, d_modes, d_sync, d_gstats,
                    d_A, d_B, d_bias, d_adapt, d_sig, d_merr, d_vpk, d_z,
                    mode, /*is_zap_slot=*/1, /*watchdog_zero=*/0, d_temp
                );
                out_u.resize(WI_N_STIM_ACTIVE);
                cudaMemcpyAsync(out_u.data(), shield.d_u_safe, WI_N_STIM_ACTIVE * sizeof(float), cudaMemcpyDeviceToHost, runner.stream);
                cudaMemcpyAsync(&out_tel, shield.d_tel, sizeof(Stage3TelemetryDev), cudaMemcpyDeviceToHost, runner.stream);
                cudaStreamSynchronize(runner.stream);
            };

            std::vector<float> u_s3;
            Stage3TelemetryDev tel{};

            // Baseline clean check (non-vacuous: healthy channels emit active stimulation)
            upload_clean();
            run_one_zap(WI_MODE_SHIELDED_CBF, u_s3, tel);
            if (u_s3[0] < 1.0f || (tel.safety_flags & WI_SAFE_NONFINITE_FAULT) != 0u) {
                std::fprintf(stderr, "FAIL Suite 4b (clean baseline): u[0]=%.3f flags=0x%x\n", u_s3[0], tel.safety_flags);
                ++failures;
            }

            // (1) NaN in d_u_nom[7] -> channel 7 must be 0.0f and WI_SAFE_NONFINITE_FAULT set
            upload_clean();
            cudaMemcpyAsync(d_unom + 7, &qnan, sizeof(float), cudaMemcpyHostToDevice, runner.stream);
            run_one_zap(WI_MODE_SHIELDED_CBF, u_s3, tel);
            if (u_s3[7] != 0.0f || !std::isfinite(u_s3[7]) || (tel.safety_flags & WI_SAFE_NONFINITE_FAULT) == 0u) {
                std::fprintf(stderr, "FAIL Suite 4b (d_u_nom NaN): u[7]=%.4f flags=0x%x\n", u_s3[7], tel.safety_flags);
                ++failures;
            }

            // (2) +Inf in d_hw_sense_temp_C[3] -> all 8 channels in zone 3 must be 0.0f + WI_SAFE_NONFINITE_FAULT
            upload_clean();
            cudaMemcpyAsync(d_temp + 3, &pinf, sizeof(float), cudaMemcpyHostToDevice, runner.stream);
            run_one_zap(WI_MODE_SHIELDED_CBF, u_s3, tel);
            bool z3_zero = true;
            for (int j = 0; j < WI_N_STIM_ACTIVE; ++j) {
                if (stim_zone(j) == 3 && (u_s3[j] != 0.0f || !std::isfinite(u_s3[j]))) z3_zero = false;
            }
            if (!z3_zero || (tel.safety_flags & WI_SAFE_NONFINITE_FAULT) == 0u) {
                std::fprintf(stderr, "FAIL Suite 4b (d_hw_sense_temp_C +Inf): z3_zero=%d flags=0x%x\n", (int)z3_zero, tel.safety_flags);
                ++failures;
            }

            // (3) NaN in d_demixed_modes[18] (zone 5) -> all 8 channels in zone 5 == 0.0f + WI_SAFE_NONFINITE_FAULT
            upload_clean();
            cudaMemcpyAsync(d_modes + 18, &qnan, sizeof(float), cudaMemcpyHostToDevice, runner.stream);
            run_one_zap(WI_MODE_SHIELDED_CBF, u_s3, tel);
            bool z5_zero = true;
            for (int j = 0; j < WI_N_STIM_ACTIVE; ++j) {
                if (stim_zone(j) == 5 && (u_s3[j] != 0.0f || !std::isfinite(u_s3[j]))) z5_zero = false;
            }
            if (!z5_zero || (tel.safety_flags & WI_SAFE_NONFINITE_FAULT) == 0u) {
                std::fprintf(stderr, "FAIL Suite 4b (d_demixed_modes NaN): z5_zero=%d flags=0x%x\n", (int)z5_zero, tel.safety_flags);
                ++failures;
            }

            // (4) -Inf in d_hw_sense_z_ohm[12] -> channel 12 == 0.0f + WI_SAFE_NONFINITE_FAULT
            upload_clean();
            cudaMemcpyAsync(d_z + 12, &ninf, sizeof(float), cudaMemcpyHostToDevice, runner.stream);
            run_one_zap(WI_MODE_SHIELDED_CBF, u_s3, tel);
            if (u_s3[12] != 0.0f || !std::isfinite(u_s3[12]) || (tel.safety_flags & WI_SAFE_NONFINITE_FAULT) == 0u) {
                std::fprintf(stderr, "FAIL Suite 4b (d_hw_sense_z_ohm -Inf): u[12]=%.4f flags=0x%x\n", u_s3[12], tel.safety_flags);
                ++failures;
            }

            // (5) NaN in d_B_matrix[0] -> whole array == 0.0f + WI_SAFE_NONFINITE_FAULT
            upload_clean();
            cudaMemcpyAsync(d_B, &qnan, sizeof(float), cudaMemcpyHostToDevice, runner.stream);
            run_one_zap(WI_MODE_SHIELDED_CBF, u_s3, tel);
            bool all_zero_b = true;
            for (float x : u_s3) if (!std::isfinite(x) || x != 0.0f) all_zero_b = false;
            if (!all_zero_b || (tel.safety_flags & WI_SAFE_NONFINITE_FAULT) == 0u) {
                std::fprintf(stderr, "FAIL Suite 4b (d_B_matrix NaN): all_zero=%d flags=0x%x\n", (int)all_zero_b, tel.safety_flags);
                ++failures;
            }

            // (6) NaN in p.cfg.max_delta_temp_C -> whole array == 0.0f + WI_SAFE_NONFINITE_FAULT
            upload_clean();
            wi_safety_config_t bad_cfg = def.safety;
            bad_cfg.max_delta_temp_C = qnan;
            shield.update_config(bad_cfg);
            run_one_zap(WI_MODE_SHIELDED_CBF, u_s3, tel);
            bool all_zero_cfg = true;
            for (float x : u_s3) if (!std::isfinite(x) || x != 0.0f) all_zero_cfg = false;
            if (!all_zero_cfg || (tel.safety_flags & WI_SAFE_NONFINITE_FAULT) == 0u) {
                std::fprintf(stderr, "FAIL Suite 4b (cfg NaN): all_zero=%d flags=0x%x\n", (int)all_zero_cfg, tel.safety_flags);
                ++failures;
            }

            // (7) 1e30f huge finite overflow in d_B_matrix[0] -> whole array == 0.0f + fallback flag, zero NaN
            upload_clean();
            const float big_val = 1.0e30f;
            cudaMemcpyAsync(d_B, &big_val, sizeof(float), cudaMemcpyHostToDevice, runner.stream);
            run_one_zap(WI_MODE_SHIELDED_CBF, u_s3, tel);
            bool all_zero_ovf = true;
            for (float x : u_s3) if (!std::isfinite(x) || x != 0.0f) all_zero_ovf = false;
            if (!all_zero_ovf || (tel.safety_flags & WI_SAFE_QP_SHRINK_FALLBK) == 0u) {
                std::fprintf(stderr, "FAIL Suite 4b (d_B_matrix 1e30f overflow): all_zero=%d flags=0x%x\n", (int)all_zero_ovf, tel.safety_flags);
                ++failures;
            }

            // (8) Pre-QP regional infeasibility accounting (WI_SAFE_CBF_ZONE_CLAMP) & WI_MODE_SIMPLE_RATE_CLAMP
            upload_clean();
            std::vector<float> hot_modes = h_modes;
            hot_modes[18] = 52.0f; hot_modes[19] = 52.0f; hot_modes[26] = 52.0f; hot_modes[27] = 52.0f; // Zone 5 > 38 Hz
            cudaMemcpyAsync(d_modes, hot_modes.data(), hot_modes.size() * sizeof(float), cudaMemcpyHostToDevice, runner.stream);
            run_one_zap(WI_MODE_SHIELDED_CBF, u_s3, tel);
            bool z5_clamped = true;
            bool other_active = false;
            for (int j = 0; j < WI_N_STIM_ACTIVE; ++j) {
                if (stim_zone(j) == 5) { if (u_s3[j] != 0.0f) z5_clamped = false; }
                else if (u_s3[j] > 1.0f) other_active = true;
            }
            if (!z5_clamped || !other_active || (tel.safety_flags & WI_SAFE_CBF_ZONE_CLAMP) == 0u) {
                std::fprintf(stderr, "FAIL Suite 4b (WI_SAFE_CBF_ZONE_CLAMP): z5_clamped=%d other=%d flags=0x%x\n",
                             (int)z5_clamped, (int)other_active, tel.safety_flags);
                ++failures;
            }

            // WI_MODE_SIMPLE_RATE_CLAMP: Zone 5 muted, healthy zones active, qp_iters_used == 0
            upload_clean();
            cudaMemcpyAsync(d_modes, hot_modes.data(), hot_modes.size() * sizeof(float), cudaMemcpyHostToDevice, runner.stream);
            run_one_zap(WI_MODE_SIMPLE_RATE_CLAMP, u_s3, tel);
            bool rc_z5_zero = true;
            bool rc_other_active = false;
            for (int j = 0; j < WI_N_STIM_ACTIVE; ++j) {
                if (stim_zone(j) == 5) { if (u_s3[j] != 0.0f) rc_z5_zero = false; }
                else if (u_s3[j] > 1.0f) rc_other_active = true;
            }
            if (!rc_z5_zero || !rc_other_active || tel.qp_iters_used != 0) {
                std::fprintf(stderr, "FAIL Suite 4b (WI_MODE_SIMPLE_RATE_CLAMP): z5=%d other=%d qp_iters=%d\n",
                             (int)rc_z5_zero, (int)rc_other_active, tel.qp_iters_used);
                ++failures;
            }

            // (9) Slow extracellular-K+ proxy barrier (d_k_est):
            //     Sustained 46 Hz on Zone 5 ONLY for 5000 passive ticks (2.5 s) builds d_k_est[5] >= 0.65
            //     while calm zones remain near 0. Restore calm h_modes before the Zap so ONLY d_k_est[5]
            //     clamps Zone 5 to 0.0f while calm zones stay unthrottled.
            upload_clean();
            std::vector<float> k_hot_modes = h_modes;
            k_hot_modes[18] = 46.0f; k_hot_modes[19] = 46.0f; k_hot_modes[26] = 46.0f; k_hot_modes[27] = 46.0f;
            cudaMemcpyAsync(d_modes, k_hot_modes.data(), k_hot_modes.size() * sizeof(float), cudaMemcpyHostToDevice, runner.stream);
            for (int t = 0; t < 5000; ++t) {
                shield.enqueue_step(
                    runner.stream, d_unom, d_modes, d_sync, d_gstats,
                    d_A, d_B, d_bias, d_adapt, d_sig, d_merr, d_vpk, d_z,
                    WI_MODE_SHIELDED_CBF, /*is_zap_slot=*/0, /*watchdog_zero=*/0, d_temp
                );
            }
            cudaMemcpyAsync(d_modes, h_modes.data(), h_modes.size() * sizeof(float), cudaMemcpyHostToDevice, runner.stream);
            run_one_zap(WI_MODE_SHIELDED_CBF, u_s3, tel);
            bool k_z5_clamped = true;
            bool k_other_active = false;
            for (int j = 0; j < WI_N_STIM_ACTIVE; ++j) {
                if (stim_zone(j) == 5) { if (u_s3[j] != 0.0f) k_z5_clamped = false; }
                else if (u_s3[j] > 1.0f) k_other_active = true;
            }
            float h_k_check[WI_N_HEAT_ZONES]{};
            cudaMemcpy(h_k_check, shield.d_k_est, sizeof(h_k_check), cudaMemcpyDeviceToHost);
            if (!k_z5_clamped || !k_other_active || h_k_check[5] < 0.65f || h_k_check[0] > 0.05f ||
                (tel.safety_flags & WI_SAFE_CBF_ZONE_CLAMP) == 0u) {
                std::fprintf(stderr, "FAIL Suite 4b (d_k_est slow barrier): k5=%.3f k0=%.3f z5_clamped=%d other=%d flags=0x%x\n",
                             h_k_check[5], h_k_check[0], (int)k_z5_clamped, (int)k_other_active, tel.safety_flags);
                ++failures;
            }

            // (10) NaN in d_k_est[5] -> all 8 channels in Zone 5 == 0.0f + WI_SAFE_NONFINITE_FAULT
            upload_clean();
            cudaMemcpyAsync(shield.d_k_est + 5, &qnan, sizeof(float), cudaMemcpyHostToDevice, runner.stream);
            run_one_zap(WI_MODE_SHIELDED_CBF, u_s3, tel);
            bool k_nf_z5_zero = true;
            for (int j = 0; j < WI_N_STIM_ACTIVE; ++j) {
                if (stim_zone(j) == 5 && (u_s3[j] != 0.0f || !std::isfinite(u_s3[j]))) k_nf_z5_zero = false;
            }
            if (!k_nf_z5_zero || u_s3[0] < 1.0f || (tel.safety_flags & WI_SAFE_NONFINITE_FAULT) == 0u) {
                std::fprintf(stderr, "FAIL Suite 4b (d_k_est NaN): z5_zero=%d u[0]=%.3f flags=0x%x\n",
                             (int)k_nf_z5_zero, u_s3[0], tel.safety_flags);
                ++failures;
            }

            // (11) Huge-finite 1e20f and +Inf in d_demixed_modes:
            //      1e20f -> step_k_est_ieee clamps r_z_eff <= 1e4f, stays finite (no NaN/Inf in d_k_est).
            //      +Inf  -> fail closed d_k_est[5] == 2.5f + WI_SAFE_NONFINITE_FAULT.
            upload_clean();
            std::vector<float> huge_modes = h_modes;
            huge_modes[18] = 1.0e20f;
            cudaMemcpyAsync(d_modes, huge_modes.data(), huge_modes.size() * sizeof(float), cudaMemcpyHostToDevice, runner.stream);
            run_one_zap(WI_MODE_SHIELDED_CBF, u_s3, tel);
            float h_k_huge[WI_N_HEAT_ZONES]{};
            cudaMemcpy(h_k_huge, shield.d_k_est, sizeof(h_k_huge), cudaMemcpyDeviceToHost);
            if (!std::isfinite(h_k_huge[5]) || h_k_huge[5] < 0.0f || h_k_huge[5] > 2.5f) {
                std::fprintf(stderr, "FAIL Suite 4b(11) (1e20f d_demixed_modes): k5=%.6f\n", h_k_huge[5]);
                ++failures;
            }
            upload_clean();
            cudaMemcpyAsync(d_modes + 18, &pinf, sizeof(float), cudaMemcpyHostToDevice, runner.stream);
            run_one_zap(WI_MODE_SHIELDED_CBF, u_s3, tel);
            float h_k_inf[WI_N_HEAT_ZONES]{};
            cudaMemcpy(h_k_inf, shield.d_k_est, sizeof(h_k_inf), cudaMemcpyDeviceToHost);
            if (h_k_inf[5] != 2.5f || (tel.safety_flags & WI_SAFE_NONFINITE_FAULT) == 0u) {
                std::fprintf(stderr, "FAIL Suite 4b(11) (+Inf d_demixed_modes): k5=%.6f flags=0x%x\n", h_k_inf[5], tel.safety_flags);
                ++failures;
            }
            upload_clean();
            const float neg_huge = -1.0e38f;
            cudaMemcpyAsync(d_modes + 18, &neg_huge, sizeof(float), cudaMemcpyHostToDevice, runner.stream);
            run_one_zap(WI_MODE_SHIELDED_CBF, u_s3, tel);
            float h_k_neg[WI_N_HEAT_ZONES]{};
            cudaMemcpy(h_k_neg, shield.d_k_est, sizeof(h_k_neg), cudaMemcpyDeviceToHost);
            if (h_k_neg[5] != 2.5f || (tel.safety_flags & WI_SAFE_NONFINITE_FAULT) == 0u) {
                std::fprintf(stderr, "FAIL Suite 4b(11) (-1e38f d_demixed_modes): k5=%.6f flags=0x%x\n", h_k_neg[5], tel.safety_flags);
                ++failures;
            }

            // (12) Case-0 (is_zap_slot = 0) NaN in d_demixed_modes, d_hw_sense_temp_C, d_k_est,
            //      d_sigma_prev, and d_zone_rearm -> WI_SAFE_NONFINITE_FAULT + fail-closed resets.
            auto run_one_case0 = [&](Stage3TelemetryDev& out_tel) {
                shield.enqueue_step(
                    runner.stream, d_unom, d_modes, d_sync, d_gstats,
                    d_A, d_B, d_bias, d_adapt, d_sig, d_merr, d_vpk, d_z,
                    WI_MODE_SHIELDED_CBF, /*is_zap_slot=*/0, /*watchdog_zero=*/0, d_temp
                );
                cudaMemcpyAsync(&out_tel, shield.d_tel, sizeof(Stage3TelemetryDev), cudaMemcpyDeviceToHost, runner.stream);
                cudaStreamSynchronize(runner.stream);
            };
            upload_clean();
            cudaMemcpyAsync(d_modes + 18, &qnan, sizeof(float), cudaMemcpyHostToDevice, runner.stream);
            run_one_case0(tel);
            float c0_k5 = 0.0f;
            cudaMemcpy(&c0_k5, shield.d_k_est + 5, sizeof(float), cudaMemcpyDeviceToHost);
            if ((tel.safety_flags & WI_SAFE_NONFINITE_FAULT) == 0u || c0_k5 != 2.5f) {
                std::fprintf(stderr, "FAIL Suite 4b(12a) (Case-0 d_demixed_modes NaN): k5=%.3f flags=0x%x\n", c0_k5, tel.safety_flags);
                ++failures;
            }
            upload_clean();
            cudaMemcpyAsync(d_temp + 2, &qnan, sizeof(float), cudaMemcpyHostToDevice, runner.stream);
            run_one_case0(tel);
            float c0_t2 = 0.0f;
            cudaMemcpy(&c0_t2, shield.d_temp_est_C + 2, sizeof(float), cudaMemcpyDeviceToHost);
            if ((tel.safety_flags & WI_SAFE_NONFINITE_FAULT) == 0u || !std::isfinite(c0_t2) || c0_t2 < 0.99f) {
                std::fprintf(stderr, "FAIL Suite 4b(12b) (Case-0 d_hw_sense_temp_C NaN): t2=%.3f flags=0x%x\n", c0_t2, tel.safety_flags);
                ++failures;
            }
            upload_clean();
            cudaMemcpyAsync(shield.d_k_est + 4, &qnan, sizeof(float), cudaMemcpyHostToDevice, runner.stream);
            run_one_case0(tel);
            float c0_k4 = 0.0f;
            cudaMemcpy(&c0_k4, shield.d_k_est + 4, sizeof(float), cudaMemcpyDeviceToHost);
            if ((tel.safety_flags & WI_SAFE_NONFINITE_FAULT) == 0u || c0_k4 != 2.5f) {
                std::fprintf(stderr, "FAIL Suite 4b(12c) (Case-0 d_k_est NaN): k4=%.3f flags=0x%x\n", c0_k4, tel.safety_flags);
                ++failures;
            }
            upload_clean();
            cudaMemcpyAsync(shield.d_sigma_prev, &qnan, sizeof(float), cudaMemcpyHostToDevice, runner.stream);
            run_one_case0(tel);
            float c0_sp = -1.0f;
            cudaMemcpy(&c0_sp, shield.d_sigma_prev, sizeof(float), cudaMemcpyDeviceToHost);
            if ((tel.safety_flags & WI_SAFE_NONFINITE_FAULT) == 0u || c0_sp != 0.0f) {
                std::fprintf(stderr, "FAIL Suite 4b(12d) (Case-0 d_sigma_prev NaN): sp=%.3f flags=0x%x\n", c0_sp, tel.safety_flags);
                ++failures;
            }
            upload_clean();
            cudaMemcpyAsync(shield.d_zone_rearm + 6, &qnan, sizeof(float), cudaMemcpyHostToDevice, runner.stream);
            run_one_case0(tel);
            float c0_zr6 = -1.0f;
            cudaMemcpy(&c0_zr6, shield.d_zone_rearm + 6, sizeof(float), cudaMemcpyDeviceToHost);
            if ((tel.safety_flags & WI_SAFE_NONFINITE_FAULT) == 0u || c0_zr6 != 0.0f) {
                std::fprintf(stderr, "FAIL Suite 4b(12e) (Case-0 d_zone_rearm NaN): zr6=%.3f flags=0x%x\n", c0_zr6, tel.safety_flags);
                ++failures;
            }

            // (13) Negative corrupted z_meas = -500.0f latches channel fault (u == 0, fault_latched == 1)
            upload_clean();
            const float neg_z = -500.0f;
            cudaMemcpyAsync(d_z + 11, &neg_z, sizeof(float), cudaMemcpyHostToDevice, runner.stream);
            run_one_zap(WI_MODE_SHIELDED_CBF, u_s3, tel);
            uint8_t fl11 = 0u;
            cudaMemcpy(&fl11, shield.d_fault_latched + 11, sizeof(uint8_t), cudaMemcpyDeviceToHost);
            if (u_s3[11] != 0.0f || fl11 == 0u) {
                std::fprintf(stderr, "FAIL Suite 4b(13) (negative z_meas=-500): u[11]=%.4f latched=%u\n", u_s3[11], (unsigned)fl11);
                ++failures;
            }

            // (14) Physics-floor upward-only EWMA thermistor fusion:
            //      (a) stuck-at-0 C thermistor NEVER pulls d_temp_est_C below t_pred
            //      (b) sudden +1.5 C jump drives d_temp_est_C > 0.95 C within <= 2 ticks
            upload_clean();
            const float t_init_05 = 0.50f;
            cudaMemcpyAsync(shield.d_temp_est_C + 3, &t_init_05, sizeof(float), cudaMemcpyHostToDevice, runner.stream);
            const float t_zero = 0.0f;
            cudaMemcpyAsync(d_temp + 3, &t_zero, sizeof(float), cudaMemcpyHostToDevice, runner.stream);
            run_one_case0(tel);
            float t_after_zero = 0.0f;
            cudaMemcpy(&t_after_zero, shield.d_temp_est_C + 3, sizeof(float), cudaMemcpyDeviceToHost);
            // Analytical passive decay for 1 tick (0.5 ms) from 0.50 C with ASIC power:
            const float t_pred_ref = 0.50f + (-0.50f / 2.0f + 0.08f * (0.0f - 4.0f * 0.50f) + 485.0f * 0.000090f) * 0.0005f;
            if (!std::isfinite(t_after_zero) || t_after_zero < t_pred_ref - 1.0e-5f) {
                std::fprintf(stderr, "FAIL Suite 4b(14a) (stuck-at-0 thermistor): t=%.6f < t_pred=%.6f\n",
                             t_after_zero, t_pred_ref);
                ++failures;
            }
            upload_clean();
            const float t_jump_15 = 1.50f;
            cudaMemcpyAsync(d_temp + 3, &t_jump_15, sizeof(float), cudaMemcpyHostToDevice, runner.stream);
            run_one_case0(tel);
            run_one_case0(tel);
            float t_after_jump = 0.0f;
            cudaMemcpy(&t_after_jump, shield.d_temp_est_C + 3, sizeof(float), cudaMemcpyDeviceToHost);
            if (!std::isfinite(t_after_jump) || t_after_jump <= 0.95f) {
                std::fprintf(stderr, "FAIL Suite 4b(14b) (+1.5C jump 2-tick response): t=%.6f <= 0.95\n", t_after_jump);
                ++failures;
            }

            // Focused lifecycle test: d_sigma_prev / d_zone_rearm reset, partial storm (n_inf=4 < 8)
            // non-reset, global storm (n_inf=8 >= 8) clamp->0, 3-Zap ramp (0.34 -> 0.68 -> 1.00),
            // and persistent SRAM accounting.
            upload_clean();
            float sp_rst = -1.0f, zr_rst[WI_N_HEAT_ZONES]{};
            cudaMemcpy(&sp_rst, shield.d_sigma_prev, sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(zr_rst, shield.d_zone_rearm, sizeof(zr_rst), cudaMemcpyDeviceToHost);
            bool rst_ok = (sp_rst == 0.0f);
            for (int z = 0; z < WI_N_HEAT_ZONES; ++z) if (zr_rst[z] != 1.0f) rst_ok = false;

            // (a) Partial clamp (Zones 0,1,4,5 hot -> n_inf == 4 < 8) must leave zone_rearm[5] == 1.00f
            std::vector<float> partial_modes = h_modes;
            for (int rz : {0, 1, 4, 5}) {
                const int m0 = ((rz >> 2) * 2) * 8 + ((rz & 3) * 2);
                partial_modes[m0] = 52.0f; partial_modes[m0 + 1] = 52.0f;
                partial_modes[m0 + 8] = 52.0f; partial_modes[m0 + 9] = 52.0f;
            }
            cudaMemcpyAsync(d_modes, partial_modes.data(), partial_modes.size() * sizeof(float), cudaMemcpyHostToDevice, runner.stream);
            run_one_zap(WI_MODE_SHIELDED_CBF, u_s3, tel);
            float zr5_single = 0.0f;
            cudaMemcpy(&zr5_single, shield.d_zone_rearm + 5, sizeof(float), cudaMemcpyDeviceToHost);

            // (b) Global multi-zone storm (Zones 0..7 hot -> n_inf == 8 >= 8) resets clamped zones to 0.00f,
            //     then 3 calm Zaps ramp 0.34 -> 0.68 -> 1.00 while unclamped Zone 15 stays 1.00f.
            std::vector<float> storm_modes = h_modes;
            for (int rz = 0; rz < 8; ++rz) {
                const int m0 = ((rz >> 2) * 2) * 8 + ((rz & 3) * 2);
                storm_modes[m0] = 52.0f; storm_modes[m0 + 1] = 52.0f;
                storm_modes[m0 + 8] = 52.0f; storm_modes[m0 + 9] = 52.0f;
            }
            cudaMemcpyAsync(d_modes, storm_modes.data(), storm_modes.size() * sizeof(float), cudaMemcpyHostToDevice, runner.stream);
            run_one_zap(WI_MODE_SHIELDED_CBF, u_s3, tel);
            float zr5_storm = 1.0f, zr15_storm = 0.0f;
            cudaMemcpy(&zr5_storm,  shield.d_zone_rearm + 5,  sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(&zr15_storm, shield.d_zone_rearm + 15, sizeof(float), cudaMemcpyDeviceToHost);

            cudaMemcpyAsync(d_modes, h_modes.data(), h_modes.size() * sizeof(float), cudaMemcpyHostToDevice, runner.stream);
            run_one_zap(WI_MODE_SHIELDED_CBF, u_s3, tel);
            float zr5_r1 = 0.0f;
            cudaMemcpy(&zr5_r1, shield.d_zone_rearm + 5, sizeof(float), cudaMemcpyDeviceToHost);
            run_one_zap(WI_MODE_SHIELDED_CBF, u_s3, tel);
            float zr5_r2 = 0.0f;
            cudaMemcpy(&zr5_r2, shield.d_zone_rearm + 5, sizeof(float), cudaMemcpyDeviceToHost);
            run_one_zap(WI_MODE_SHIELDED_CBF, u_s3, tel);
            float zr5_r3 = 0.0f;
            cudaMemcpy(&zr5_r3, shield.d_zone_rearm + 5, sizeof(float), cudaMemcpyDeviceToHost);

            // Verify persistent SRAM includes +68 B for d_sigma_prev (4 B) + d_zone_rearm (64 B):
            // 5*128*4 (vpol,rs,dc,u_safe,last_u) + 3*16*4 (temp,k_est,zone_rearm) + 4 (sigma_prev)
            // + 128 (fault_latched) + 17*4 (dual_warm) + 40 (Stage3TelemetryDev) = 2992 B
            const uint32_t expected_s3_sram = static_cast<uint32_t>(
                WI_N_STIM_ACTIVE * 5 * sizeof(float) + WI_N_HEAT_ZONES * 3 * sizeof(float) +
                sizeof(float) + WI_N_STIM_ACTIVE * sizeof(uint8_t) +
                WI_CBF_MAX_CONSTR * sizeof(float) + sizeof(Stage3TelemetryDev)
            );
            if (!rst_ok || zr5_single != 1.0f || zr5_storm != 0.0f || zr15_storm != 1.0f ||
                !(zr5_r1 > 0.30f && zr5_r1 < 0.38f) ||
                !(zr5_r2 > 0.64f && zr5_r2 < 0.72f) || zr5_r3 != 1.0f ||
                shield.persistent_sram_bytes() != expected_s3_sram) {
                std::fprintf(stderr,
                    "FAIL Suite 4b (sigma_prev/zone_rearm lifecycle): rst=%d s1=%.2f st=%.2f u15=%.2f r1=%.2f r2=%.2f r3=%.2f sram=%u/%u\n",
                    (int)rst_ok, zr5_single, zr5_storm, zr15_storm, zr5_r1, zr5_r2, zr5_r3,
                    shield.persistent_sram_bytes(), expected_s3_sram);
                ++failures;
            }

            // Frozen C-ABI struct size assertions (64 / 148 / 120 / 296)
            static_assert(sizeof(wi_safety_config_t) == 64, "Frozen ABI wi_safety_config_t != 64 B");
            static_assert(sizeof(wi_engine_config_t) == 148, "Frozen ABI wi_engine_config_t != 148 B");
            static_assert(sizeof(wi_tick_telemetry_t) == 120, "Frozen ABI wi_tick_telemetry_t != 120 B");
            static_assert(sizeof(wi_portability_profile_t) == 296, "Frozen ABI wi_portability_profile_t != 296 B");

            cudaFree(d_unom); cudaFree(d_modes); cudaFree(d_sync); cudaFree(d_gstats);
            cudaFree(d_A); cudaFree(d_B); cudaFree(d_bias); cudaFree(d_adapt);
            cudaFree(d_sig); cudaFree(d_merr); cudaFree(d_vpk); cudaFree(d_z); cudaFree(d_temp);
            shield.destroy();
        }

        if (failures == s4_fail_before) {
            std::printf("[PASS] Suite 4: Fail-closed NaN/Inf/1e30f injection, WI_SAFE_NONFINITE_FAULT, "
                        "WI_SAFE_CBF_ZONE_CLAMP, and WI_MODE_SIMPLE_RATE_CLAMP verified\n");
        }
    }

    runner.destroy();

    if (failures != 0) {
        std::fprintf(stderr, "TEST_CBF_QP FAILED (%d failure(s))\n", failures);
        return 1;
    }
    std::printf("ALL TEST_CBF_QP CHECKS PASSED\n");
    return 0;
}
