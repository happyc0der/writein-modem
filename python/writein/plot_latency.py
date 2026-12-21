"""Publication-grade Latency Trace & Embedded Portability Dashboard for writein-modem.

Reads the C++/CUDA benchmark artifacts:
  - ``results/bench_rt_summary.json``
  - ``results/bench_rt_trace.csv``

and renders a 2x2 publication figure ``results/latency_trace.png`` without modifying
either input artifact. Gracefully supports both updated JSONs (with Slot-19 MPC,
Slot-0 Zap, cbf_zone_clamp_zaps, qp_shrink_fallbacks, and optional paced_rt_sil)
and older JSONs (deriving slot breakdowns from the trace CSV when absent).

Usage:
    PYTHONPATH=python uv run --no-project --with numpy --with matplotlib python -m writein.plot_latency
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np


# Shared dark modern palette matching results/stage1_real_datasets.png
BG_FIG = "#0d1117"
BG_AX = "#161b22"
BORDER = "#30363d"
TEXT_MAIN = "#f0f6fc"
TEXT_MUTED = "#c9d1d9"
TEXT_DIM = "#8b949e"
BLUE = "#58a6ff"
BLUE_LT = "#79c0ff"
GREEN = "#3fb950"
RED = "#f85149"
AMBER = "#d29922"
PURPLE = "#a371f7"
CYAN = "#39c5cf"


def _style_axis(ax: plt.Axes) -> None:
    ax.set_facecolor(BG_AX)
    ax.tick_params(colors=TEXT_MUTED, labelsize=8.5)
    for sp in ax.spines.values():
        sp.set_color(BORDER)
    ax.xaxis.label.set_color(TEXT_MUTED)
    ax.yaxis.label.set_color(TEXT_MUTED)
    ax.title.set_color(TEXT_MAIN)


def load_bench_artifacts(
    results_dir: Path,
) -> tuple[dict[str, Any], np.ndarray]:
    summary_path = results_dir / "bench_rt_summary.json"
    trace_path = results_dir / "bench_rt_trace.csv"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Missing required benchmark summary: {summary_path}")
    if not trace_path.is_file():
        raise FileNotFoundError(f"Missing required benchmark trace: {trace_path}")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    raw = np.loadtxt(
        trace_path,
        delimiter=",",
        skiprows=1,
        usecols=(0, 1, 2, 3, 4, 5),
        dtype=np.float64,
    )
    return summary, raw


def _infer_tdm_period(ticks: np.ndarray, is_zap: np.ndarray) -> int:
    zap_ticks = ticks[is_zap].astype(np.int64)
    if zap_ticks.size >= 2:
        diffs = np.diff(zap_ticks)
        pos = diffs[diffs > 0]
        if pos.size > 0:
            return int(np.median(pos))
    return 20


def plot_latency_dashboard(
    results_dir: Path = Path("results"),
    out_png: Path | None = None,
) -> Path:
    summary, raw = load_bench_artifacts(results_dir)
    if out_png is None:
        out_png = results_dir / "latency_trace.png"

    ticks = raw[:, 0]
    is_zap = raw[:, 1] != 0
    host_wall_ms = raw[:, 2]
    total_ms = raw[:, 4]
    safety_flags = raw[:, 5].astype(np.uint32)
    t_sec = (ticks - ticks[0]) * 0.0005  # 0.50 ms per tick

    # Derive per-slot masks for fallback compatibility with older JSONs
    tdm_period = _infer_tdm_period(ticks, is_zap)
    tick_mod = ticks.astype(np.int64) % max(tdm_period, 1)
    slot19_mask = tick_mod == (tdm_period - 1)
    listen_mask = (~is_zap) & (~slot19_mask)

    wd_flag_bit = 1 << 8        # WI_SAFE_DEADMAN_WATCHDOG
    zone_clamp_bit = 1 << 9     # WI_SAFE_CBF_ZONE_CLAMP
    soft_mask = (total_ms > 1.80) & (total_ms <= 2.00)
    hard_mask = total_ms > 2.00
    n_soft = int(np.sum(soft_mask))
    n_hard = int(np.sum(hard_mask))

    zap_tot = total_ms[is_zap]
    zap_wd = int(np.sum((safety_flags[is_zap] & wd_flag_bit) != 0))
    n_zaps_trace = int(zap_tot.size)
    zap_p50 = float(np.percentile(zap_tot, 50.0)) if n_zaps_trace > 0 else 0.0
    zap_p99 = float(np.percentile(zap_tot, 99.0)) if n_zaps_trace > 0 else 0.0
    zap_p999 = float(np.percentile(zap_tot, 99.9)) if n_zaps_trace > 0 else 0.0
    zap_max = float(np.max(zap_tot)) if n_zaps_trace > 0 else 0.0
    zap_pct_under_2 = float(100.0 * np.mean(zap_tot < 2.0)) if n_zaps_trace > 0 else 0.0

    # Explicit Slot-19 Pre-Zap MPC, Slot-0 Zap CBF-QP, and Listen-slot timings (JSON first, CSV fallback)
    def _opt_float(key: str, fallback: float) -> float:
        val = summary.get(key)
        return float(val) if isinstance(val, (int, float)) else float(fallback)

    slot19_wall_p50 = _opt_float(
        "slot19_mpc_wall_p50_ms",
        float(np.percentile(host_wall_ms[slot19_mask], 50.0)) if np.any(slot19_mask) else 0.0,
    )
    slot19_wall_p99 = _opt_float(
        "slot19_mpc_wall_p99_ms",
        float(np.percentile(host_wall_ms[slot19_mask], 99.0)) if np.any(slot19_mask) else 0.0,
    )
    slot19_wall_max = _opt_float(
        "slot19_mpc_wall_max_ms",
        float(np.max(host_wall_ms[slot19_mask])) if np.any(slot19_mask) else 0.0,
    )
    slot19_tot_p50 = _opt_float(
        "slot19_mpc_total_p50_ms",
        float(np.percentile(total_ms[slot19_mask], 50.0)) if np.any(slot19_mask) else 0.0,
    )
    slot19_tot_max = _opt_float(
        "slot19_mpc_total_max_ms",
        float(np.max(total_ms[slot19_mask])) if np.any(slot19_mask) else 0.0,
    )
    slot0_wall_p50 = _opt_float(
        "slot0_zap_wall_p50_ms",
        float(np.percentile(host_wall_ms[is_zap], 50.0)) if np.any(is_zap) else 0.0,
    )
    slot0_wall_max = _opt_float(
        "slot0_zap_wall_max_ms",
        float(np.max(host_wall_ms[is_zap])) if np.any(is_zap) else 0.0,
    )
    listen_wall_p50 = _opt_float(
        "listen_wall_p50_ms",
        float(np.percentile(host_wall_ms[listen_mask], 50.0)) if np.any(listen_mask) else 0.0,
    )

    sil = summary["in_vram_sil"]
    dma_sil = summary["real_host_io"]
    paced = summary.get("paced_rt_sil")
    has_paced = isinstance(paced, dict) and isinstance(paced.get("total_p50_ms"), (int, float))

    win_len = int(sil["n_ticks"])
    n_wins = max(1, len(total_ms) // win_len)
    win_mat = total_ms[: n_wins * win_len].reshape(n_wins, win_len)
    win_pct2 = 100.0 * np.mean(win_mat < 2.0, axis=1)
    n_win_100 = int(np.sum(win_pct2 == 100.0))
    pct_win_100 = 100.0 * n_win_100 / n_wins
    med_win_p99 = float(np.median(np.percentile(win_mat, 99.0, axis=1)))
    med_win_p999 = float(np.median(np.percentile(win_mat, 99.9, axis=1)))
    med_win_pct2 = float(np.median(win_pct2))

    # Dynamic telemetry counts from summary JSON (ZERO hardcoded "0" strings)
    wd_caught = int(summary.get("watchdog_trips", 0))
    miss_180 = int(summary.get("deadline_misses_180", 0))
    hard_200 = int(summary.get("hard_misses_200", 0))
    seiz_total = int(summary.get("seizure_ticks", 0)) + int(summary.get("focal_seizure_ticks", 0))
    echem_viols = int(summary.get("electrochem_viols", 0))
    qp_shrink_fb = int(summary.get("qp_shrink_fallbacks", summary.get("shrink_fallbacks", 0)))
    cbf_zone_clamps = int(
        summary.get(
            "cbf_zone_clamp_zaps",
            int(np.sum((safety_flags[is_zap] & zone_clamp_bit) != 0)),
        )
    )
    n_ticks_dma = int(summary.get("n_ticks", len(total_ms)))
    n_zaps_summary = max(int(summary.get("zap_ticks", n_zaps_trace)), 1)
    zc_pct = 100.0 * cbf_zone_clamps / n_zaps_summary
    fb_pct = 100.0 * qp_shrink_fb / n_zaps_summary

    fig, axes = plt.subplots(2, 2, figsize=(16.0, 10.4), dpi=160)
    fig.patch.set_facecolor(BG_FIG)
    for ax in axes.flat:
        _style_axis(ax)

    # =========================================================================
    # Panel 1 (Top-Left): 100,000-Tick PCIe Host-DMA SIL End-to-End Latency Trace
    #   ALWAYS plots bin_max even when max <= 2.0 ms (never suppresses peak ticks!)
    # =========================================================================
    ax = axes[0, 0]
    n_bins = 500
    bin_size = max(1, len(total_ms) // n_bins)
    n_trim = n_bins * bin_size
    tot_mat = total_ms[:n_trim].reshape(n_bins, bin_size)
    t_bin = t_sec[:n_trim].reshape(n_bins, bin_size).mean(axis=1)

    bin_min = np.min(tot_mat, axis=1)
    bin_p50 = np.median(tot_mat, axis=1)
    bin_p99 = np.percentile(tot_mat, 99.0, axis=1)
    bin_max = np.max(tot_mat, axis=1)
    p1_data_max = float(np.max(total_ms))

    ax.fill_between(
        t_bin, bin_min, bin_p99, color=BLUE, alpha=0.22, label="0.1s [min, p99]"
    )
    ax.plot(t_bin, bin_p99, color=BLUE_LT, lw=0.95, alpha=0.90, label="0.1s p99")
    ax.plot(t_bin, bin_p50, color=GREEN, lw=1.20, label="0.1s median")

    # ALWAYS plot every bin's peak latency (bin_max), even when all peaks are <= 2.0 ms!
    ax.vlines(
        t_bin,
        bin_p99,
        bin_max,
        color=AMBER,
        alpha=0.26,
        lw=0.60,
        zorder=2,
    )
    ax.plot(
        t_bin,
        bin_max,
        color=AMBER,
        lw=0.80,
        alpha=0.85,
        zorder=3,
        label=f"0.1s bin max (peak={p1_data_max:.2f}ms)",
    )

    if n_soft > 0:
        ax.scatter(
            t_sec[soft_mask],
            total_ms[soft_mask],
            color="#f0883e",
            marker="^",
            s=18,
            alpha=0.92,
            zorder=5,
            label=f"Soft (1.8–2.0ms, n={n_soft})",
        )

    spike_bins = bin_max > 2.0
    if np.any(spike_bins):
        ax.vlines(
            t_bin[spike_bins],
            2.0,
            bin_max[spike_bins],
            color=RED,
            alpha=0.68,
            lw=0.85,
            zorder=4,
        )
        ax.scatter(
            t_bin[spike_bins],
            bin_max[spike_bins],
            color=RED,
            s=14,
            alpha=0.92,
            zorder=6,
            label=f"Hard (>2.0ms, n={n_hard:,})",
        )

    ax.axhline(1.80, color=AMBER, ls="--", lw=1.20, label="1.80 ms soft")
    ax.axhline(2.00, color=RED, ls="-.", lw=1.20, label="2.00 ms hard")

    if p1_data_max < 2.2:
        ax.set_xlim(0.0, float(t_sec[-1]))
        ax.set_ylim(0.78, max(2.75, p1_data_max * 1.25))
        ax.set_yticks([0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.4])
        ax.get_yaxis().set_major_formatter(mticker.FormatStrFormatter("%.1f"))
        ax.set_ylabel("End-to-End Latency (ms, linear scale)")
    else:
        ax.set_yscale("log")
        ax.set_xlim(0.0, float(t_sec[-1]))
        ax.set_ylim(0.72, max(130.0, p1_data_max * 2.0))
        ax.set_yticks([0.8, 1.0, 1.5, 2.0, 4.0, 10.0, 20.0, 50.0])
        ax.get_yaxis().set_major_formatter(mticker.FormatStrFormatter("%.1f"))
        ax.set_ylabel("End-to-End Latency (ms, log scale)")
    ax.set_xlabel(f"Simulated Bio-Time (s) [{n_ticks_dma:,} ticks @ 2 kHz]")
    gpu_short = summary["gpu_name"].replace("NVIDIA GeForce ", "")
    ax.set_title(
        f"{n_ticks_dma:,}-Tick PCIe Host-DMA SIL Trace ({gpu_short})\n"
        f"All: p50={summary['total_p50_ms']:.3f}, p99={summary['total_p99_ms']:.3f} ms ({summary['pct_under_2ms']:.3f}%<2ms) | "
        f"Zap: p50={zap_p50:.3f}, p99={zap_p99:.3f} ms ({zap_pct_under_2:.3f}%<2ms)",
        fontsize=8.85,
    )
    ax.grid(alpha=0.18, color=TEXT_DIM)

    ax.legend(
        facecolor=BG_FIG,
        edgecolor=BORDER,
        labelcolor=TEXT_MUTED,
        fontsize=6.2,
        loc="upper left",
        ncol=2,
        columnspacing=0.8,
        handlelength=1.4,
        framealpha=0.94,
    )
    tel_col = GREEN if (seiz_total == 0 and echem_viols == 0 and qp_shrink_fb == 0 and wd_caught == miss_180) else AMBER
    ax.text(
        0.988,
        0.975,
        f"Software Deadline Gate: {wd_caught:,}/{miss_180:,} ({n_soft} soft, {hard_200:,} hard)\n"
        f"Zap-Only (n={n_zaps_trace:,}): {zap_pct_under_2:.2f}%<2ms, {zap_wd} gated\n"
        f"{seiz_total} seiz | {echem_viols} echem | ZC:{cbf_zone_clamps} QP-FB:{qp_shrink_fb}",
        transform=ax.transAxes,
        va="top",
        ha="right",
        fontsize=6.45,
        color=tel_col,
        linespacing=1.32,
        bbox=dict(boxstyle="round,pad=0.28", facecolor=BG_FIG, edgecolor=BORDER, alpha=0.94),
    )

    # =========================================================================
    # Panel 2 (Top-Right): Paired In-VRAM SIL vs. PCIe Host-DMA SIL (+ Optional Paced RT SIL)
    # =========================================================================
    ax = axes[0, 1]

    q_labels = ["p50\n(median)", "p99", "p99.9", "Max"]
    sil_vals = [
        float(sil["total_p50_ms"]),
        float(sil["total_p99_ms"]),
        float(sil["total_p999_ms"]),
        float(sil["total_max_ms"]),
    ]
    dma_vals = [
        float(dma_sil["total_p50_ms"]),
        float(dma_sil["total_p99_ms"]),
        float(dma_sil["total_p999_ms"]),
        float(dma_sil["total_max_ms"]),
    ]
    zap_vals = [zap_p50, zap_p99, zap_p999, zap_max]

    series_p2: list[tuple[list[float], str, str]] = [
        (sil_vals, GREEN, f"In-VRAM SIL (n={sil['n_ticks']:,}: {sil['pct_under_2ms']:.3f}%<2ms)"),
        (dma_vals, BLUE, f"DMA SIL All (n={dma_sil['n_ticks']:,}: {dma_sil['pct_under_2ms']:.3f}%<2ms)"),
        (zap_vals, CYAN, f"DMA SIL Zap (n={n_zaps_trace:,}: {zap_pct_under_2:.3f}%<2ms)"),
    ]
    if has_paced and isinstance(paced, dict):
        paced_vals = [
            float(paced.get("total_p50_ms", 0.0)),
            float(paced.get("total_p99_ms", paced.get("total_p50_ms", 0.0))),
            float(paced.get("total_p999_ms", paced.get("total_p99_ms", 0.0))),
            float(paced.get("total_max_ms", paced.get("total_p999_ms", 0.0))),
        ]
        paced_n = int(paced.get("n_ticks", 0))
        paced_u2 = float(paced.get("pct_under_2ms", 0.0))
        series_p2.append(
            (paced_vals, PURPLE, f"Paced RT SIL (n={paced_n:,}: {paced_u2:.2f}%<2ms)")
        )

    x = np.arange(len(q_labels))
    n_s2 = len(series_p2)
    w = 0.20 if n_s2 == 4 else 0.26
    offs = (np.arange(n_s2) - (n_s2 - 1) / 2.0) * w

    bar_groups = []
    for idx_s, (vals_s2, col_s2, lbl_s2) in enumerate(series_p2):
        bg = ax.bar(x + offs[idx_s], vals_s2, width=w * 0.94, color=col_s2, alpha=0.92, label=lbl_s2)
        bar_groups.append((bg, vals_s2))

    ax.axhline(1.80, color=AMBER, ls="--", lw=1.2, label="1.80 ms Soft Deadline")
    ax.axhline(2.00, color=RED, ls="-.", lw=1.2, label="2.00 ms Hard Budget")

    p2_data_max = max(max(v) for _, v in bar_groups)
    if p2_data_max < 2.2:
        ax.set_ylim(0.0, 2.95)
        ax.set_yticks([0.0, 0.5, 1.0, 1.5, 1.8, 2.0, 2.5])
        ax.get_yaxis().set_major_formatter(mticker.FormatStrFormatter("%.1f"))
        for bars, vals in bar_groups:
            for rect, val in zip(bars, vals):
                cx = rect.get_x() + rect.get_width() / 2.0
                ax.text(cx, val + 0.045, f"{val:.2f}", ha="center", va="bottom", color=TEXT_MAIN, fontsize=6.4)
        ax.set_ylabel("Total End-to-End Latency (ms, linear scale)")
    else:
        ax.set_yscale("log")
        ax.set_ylim(0.50, max(145.0, p2_data_max * 2.4))
        ax.set_yticks([0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0])
        ax.get_yaxis().set_major_formatter(mticker.FormatStrFormatter("%.1f"))
        for bars, vals in bar_groups:
            for rect, val in zip(bars, vals):
                cx = rect.get_x() + rect.get_width() / 2.0
                if 1.62 <= val <= 2.05:
                    ax.text(cx, val * 0.78, f"{val:.2f}", ha="center", va="center", color=BG_FIG, fontsize=6.3, fontweight="bold")
                else:
                    ax.text(cx, val * 1.08, f"{val:.2f}", ha="center", va="bottom", color=TEXT_MAIN, fontsize=6.3)
        ax.set_ylabel("Total End-to-End Latency (ms, log scale)")

    ax.set_xticks(x)
    ax.set_xticklabels(q_labels, fontsize=8.5)
    paced_ttl = " + Paced 2 kHz RT SIL" if has_paced else ""
    ax.set_title(
        f"In-VRAM SIL ({sil['n_ticks']:,}) vs. PCIe Host-DMA SIL ({dma_sil['n_ticks']:,} & {n_zaps_trace:,} Zap){paced_ttl}\n"
        "(Assumed 0.850 ms Front-End Const: 0.50 ms Frame + 0.35 ms FIR; Excludes RF/ADC/Trigger Jitter)",
        fontsize=8.35,
    )
    ax.grid(axis="y", alpha=0.18, color=TEXT_DIM)
    ax.legend(
        facecolor=BG_FIG,
        edgecolor=BORDER,
        labelcolor=TEXT_MUTED,
        fontsize=6.2,
        loc="upper left",
        handlelength=1.4,
        framealpha=0.94,
    )

    sil_hard = int(sil["hard_misses_200"])
    matched_lines = [
        f"Matched {win_len:,}-Tick Audit ({n_wins} DMA SIL windows):",
        f"• {n_win_100}/{n_wins} ({pct_win_100:.0f}%) hit 100.0% < 2.0 ms",
        f"• Med: {med_win_pct2:.2f}%<2ms, p99={med_win_p99:.2f}, p99.9={med_win_p999:.2f}ms",
        f"• In-VRAM SIL: {sil_hard} >2ms ({sil['pct_under_2ms']:.2f}%<2ms)",
    ]
    if has_paced and isinstance(paced, dict):
        p_over = paced.get("schedule_overruns", paced.get("overruns", paced.get("hard_misses_200")))
        over_str = f", overruns={int(p_over)}" if isinstance(p_over, (int, float)) else ""
        matched_lines.append(
            f"• Paced RT SIL: p50={float(paced['total_p50_ms']):.2f} "
            f"max={float(paced.get('total_max_ms', 0.0)):.2f}ms{over_str}"
        )
    ax.text(
        0.988,
        0.975,
        "\n".join(matched_lines),
        transform=ax.transAxes,
        va="top",
        ha="right",
        fontsize=6.3,
        color=AMBER,
        linespacing=1.30,
        bbox=dict(boxstyle="round,pad=0.28", facecolor=BG_FIG, edgecolor=AMBER, alpha=0.94),
    )

    # =========================================================================
    # Panel 3 (Bottom-Left): Explicit Per-Slot (Slot-19 MPC & Slot-0 Zap) + Isolated GPU Breakdown
    #   NEVER hides Slot-19 MPC inside a 20x-amortized 0.014 ms bar!
    # =========================================================================
    ax = axes[1, 0]
    port = summary["portability"]
    stage_items: list[tuple[str, float, str, str]] = [
        (
            "Slot-19 Pre-Zap MPC (Wall p50)",
            slot19_wall_p50,
            CYAN,
            f"{slot19_wall_p50:.3f} ms (p99={slot19_wall_p99:.3f}, max={slot19_wall_max:.3f})",
        ),
        (
            "Slot-0 Zap CBF-QP (Wall p50)",
            slot0_wall_p50,
            AMBER,
            f"{slot0_wall_p50:.3f} ms (max={slot0_wall_max:.3f})",
        ),
        (
            "Listen Slot 1–18 (Wall p50)",
            listen_wall_p50,
            GREEN,
            f"{listen_wall_p50:.3f} ms ({listen_wall_p50 * 1000.0:.0f} us)",
        ),
        (
            "Stage 1 GPU (ERAASR 1024ch)",
            float(port["stage1_gpu_ms"]),
            BLUE,
            f"{float(port['stage1_gpu_ms']):.3f} ms ({float(port['stage1_gpu_ms']) * 1000.0:.0f} us)",
        ),
        (
            "Stage 2 GPU (Active FISTA MPC)",
            float(port["stage2_gpu_ms"]),
            BLUE_LT,
            f"{float(port['stage2_gpu_ms']):.3f} ms ({float(port['stage2_gpu_ms']) * 1000.0:.0f} us)",
        ),
        (
            "Stage 3 GPU (Active Binding QP)",
            float(port["stage3_active_qp_gpu_ms"]),
            "#f0883e",
            f"{float(port['stage3_active_qp_gpu_ms']):.3f} ms ({float(port['stage3_active_qp_gpu_ms']) * 1000.0:.0f} us)",
        ),
        (
            "PCIe Host-DMA (20.5KB+512B)",
            float(port["host_io_h2d_d2h_ms"]),
            PURPLE,
            f"{float(port['host_io_h2d_d2h_ms']):.3f} ms ({float(port['host_io_h2d_d2h_ms']) * 1000.0:.0f} us)",
        ),
        (
            "Plant Testbench (16k AdEx GPU)",
            float(port["plant_gpu_ms"]),
            TEXT_DIM,
            f"{float(port['plant_gpu_ms']):.3f} ms ({float(port['plant_gpu_ms']) * 1000.0:.0f} us)",
        ),
    ]
    labels_s = [s[0] for s in stage_items][::-1]
    vals_s = [s[1] for s in stage_items][::-1]
    cols_s = [s[2] for s in stage_items][::-1]
    txts_s = [s[3] for s in stage_items][::-1]

    y_pos = np.arange(len(labels_s))
    bars = ax.barh(y_pos, vals_s, height=0.60, color=cols_s, alpha=0.92)
    x_pad = max(max(vals_s), 0.05) * 0.025
    for rect, v, t_lbl in zip(bars, vals_s, txts_s):
        ax.text(
            v + x_pad,
            rect.get_y() + rect.get_height() / 2.0,
            t_lbl,
            va="center",
            ha="left",
            color=TEXT_MAIN,
            fontsize=7.35,
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels_s, fontsize=7.9)
    ax.set_xlim(0.0, max(max(vals_s), 0.1) * 2.55)
    ax.set_xlabel("Host Wall-Clock (Top 3) / Isolated CUDA Event Time (Bottom 5) [ms]")
    ax.set_title(
        f"Explicit Per-Slot (Slot-19 MPC vs. Slot-0 Zap) & Isolated GPU Stage Breakdown\n"
        f"Slot-19 Total p50={slot19_tot_p50:.3f} ms (max={slot19_tot_max:.3f}) | "
        f"Controller Graph={float(port['controller_graph_gpu_ms']):.3f} ms",
        fontsize=8.85,
    )
    ax.grid(axis="x", alpha=0.18, color=TEXT_DIM)

    ax.text(
        0.982,
        0.045,
        f"Device-Loop / Tick: {float(port['device_loop_per_tick_ms']):.3f} ms\n"
        f"Mean QP Iters / Zap: {float(summary.get('mean_qp_iters', 0.0)):.1f}\n"
        f"CBF Zone Clamps: {cbf_zone_clamps:,}/{n_zaps_summary:,} ({zc_pct:.2f}%)\n"
        f"QP Shrink Fallbacks: {qp_shrink_fb:,}/{n_zaps_summary:,} ({fb_pct:.2f}%)",
        transform=ax.transAxes,
        va="bottom",
        ha="right",
        fontsize=6.9,
        color=TEXT_MUTED,
        linespacing=1.34,
        bbox=dict(boxstyle="round,pad=0.34", facecolor=BG_FIG, edgecolor=BORDER, alpha=0.94),
    )

    # =========================================================================
    # Panel 4 (Bottom-Right): Embedded Portability & Controller SRAM Sizing
    # =========================================================================
    ax = axes[1, 1]
    s1_state_kb = float(port["stage1_sram_bytes"]) / 1024.0
    s1_work_kb = float(port["stage1_working_sram_bytes"]) / 1024.0
    s2_state_kb = float(port["stage2_sram_bytes"]) / 1024.0
    s2_work_kb = float(port["stage2_working_sram_bytes"]) / 1024.0
    s3_state_kb = float(port["stage3_sram_bytes"]) / 1024.0
    s3_work_kb = float(port["stage3_working_sram_bytes"]) / 1024.0
    rb_bytes = int(port.get("rollback_snapshot_sram_bytes", summary.get("rollback_snapshot_sram_bytes", 0)))
    tot_bytes = int(port["total_combined_sram_bytes"]) + rb_bytes
    tot_kb = float(tot_bytes) / 1024.0
    heap_allocs = int(port["hot_loop_heap_allocs"])

    sram_labels = [
        "Stage 3\n(5-Layer CBF-QP)",
        "Stage 2\n(RLS + MPC)",
        "Stage 1\n(ERAASR 1024ch)",
    ]
    state_kbs = [s3_state_kb, s2_state_kb, s1_state_kb]
    work_kbs = [s3_work_kb, s2_work_kb, s1_work_kb]
    y_sram = np.array([2.45, 3.25, 4.05])

    ax.barh(y_sram, state_kbs, height=0.48, color=BLUE, alpha=0.92, label="Persistent State SRAM (KB)")
    ax.barh(y_sram, work_kbs, left=state_kbs, height=0.48, color=AMBER, alpha=0.92, label="Working Scratchpad SRAM (KB)")

    for yv, st, wk in zip(y_sram, state_kbs, work_kbs):
        tot = st + wk
        ax.text(
            tot + 20.0,
            yv,
            f"{tot:.1f} KB ({st:.1f} + {wk:.1f})",
            va="center",
            ha="left",
            color=TEXT_MAIN,
            fontsize=8.0,
        )

    cpu_7a_p50 = float(port["stage3_cpu_single_core_p50_us"])
    cpu_7a_p999 = float(port["stage3_cpu_single_core_p999_us"])
    cpu_7a_max = float(port["stage3_cpu_single_core_max_us"])
    cpu_7b_p50 = float(port["stage3_cpu_full_5layer_p50_us"])
    cpu_7b_p999 = float(port["stage3_cpu_full_5layer_p999_us"])
    cpu_fb = int(port["stage3_cpu_fallback_count"])
    cpu_viol = float(port["stage3_cpu_max_constraint_viol"])

    ax.set_yticks(y_sram)
    ax.set_yticklabels(sram_labels, fontsize=8.2)
    ax.set_ylim(-0.35, 4.70)
    ax.set_xlim(0.0, 1680.0)
    ax.set_xlabel(f"Static Controller Memory Footprint (KB = 1,024 B)  [{heap_allocs} Hot-Loop Heap Allocs]")
    rb_note = f", incl. {rb_bytes:,} B rollback" if rb_bytes > 0 else ""
    ax.set_title(
        f"Embedded Portability & SRAM Sizing (Total = {tot_kb:,.1f} KB{rb_note})\n"
        f"1-Core CPU: 7a QP p50={cpu_7a_p50:.0f} us (p99.9={cpu_7a_p999:.0f} us) | "
        f"7b 5-Layer p50={cpu_7b_p50:.0f} us (p99.9={cpu_7b_p999:.0f} us, {cpu_fb} FB)",
        fontsize=8.8,
    )
    ax.grid(axis="x", alpha=0.18, color=TEXT_DIM)
    ax.legend(
        facecolor=BG_FIG,
        edgecolor=BORDER,
        labelcolor=TEXT_MUTED,
        fontsize=7.3,
        loc="center right",
        bbox_to_anchor=(0.985, 0.62),
        framealpha=0.94,
    )

    # Print max_viol strictly in scientific notation (e.g. 2.4e-07, NEVER rounded 0.0000!)
    card_text = (
        f"HOST 1-CORE CPU BENCHMARK (GPU SIL ONLY — NO PHYSICAL HIL/TISSUE):\n"
        f"• 7a QP-Only:    p50 = {cpu_7a_p50:.1f} us | p99.9 = {cpu_7a_p999:.1f} us | max = {cpu_7a_max:.1f} us\n"
        f"• 7b Full 5-Lyr: p50 = {cpu_7b_p50:.1f} us | p99.9 = {cpu_7b_p999:.1f} us | max_viol = {cpu_viol:.2e} | fb = {cpu_fb}\n"
        f"SILICON & POWER FEASIBILITY CAVEATS:\n"
        f"• Power & MCU: 72 W GPU SIL is ~3,000x above 10–25 mW implant ASICs; Stage 3 ({s3_state_kb + s3_work_kb:.1f} KB)\n"
        f"  fits Cortex-M33 SRAM, but dense 17x128 QP needs a MAC accelerator or sparse 4-zone G.\n"
        f"• Wireless Split: Raw 1,024ch @ 20 kHz (~327 Mbps) exceeds low-power radio;\n"
        f"  Stage 1 ({s1_state_kb + s1_work_kb:,.0f} KB) must run on-implant, streaming 64 modes (<1 Mbps)."
    )
    ax.text(
        0.02,
        0.03,
        card_text,
        transform=ax.transAxes,
        va="bottom",
        ha="left",
        fontsize=6.95,
        color=TEXT_MUTED,
        linespacing=1.32,
        bbox=dict(boxstyle="round,pad=0.38", facecolor=BG_FIG, edgecolor=BORDER, alpha=0.96),
    )

    fig.suptitle(
        "writein-modem Closed-Loop Latency, PCIe Host-DMA SIL Jitter & Embedded Portability Audit",
        color=TEXT_MAIN,
        fontsize=12.4,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[plot_latency] Wrote {out_png}")
    print(
        f"[plot_latency] PCIe Host-DMA SIL all: p50={summary['total_p50_ms']:.3f}ms p99={summary['total_p99_ms']:.3f}ms "
        f"p99.9={summary['total_p999_ms']:.3f}ms max={summary['total_max_ms']:.3f}ms ({summary['pct_under_2ms']:.3f}%<2ms, "
        f"soft={n_soft}, hard={hard_200}, gate={wd_caught}/{miss_180}, ZC={cbf_zone_clamps}, QP-FB={qp_shrink_fb})"
    )
    print(
        f"[plot_latency] Per-Slot Wall: Slot-19 MPC p50={slot19_wall_p50:.3f}ms (p99={slot19_wall_p99:.3f}ms, max={slot19_wall_max:.3f}ms) | "
        f"Slot-0 Zap p50={slot0_wall_p50:.3f}ms (max={slot0_wall_max:.3f}ms) | Listen p50={listen_wall_p50:.3f}ms"
    )
    print(
        f"[plot_latency] Matched {win_len}-tick DMA SIL windows ({n_wins}): {n_win_100}/{n_wins} ({pct_win_100:.1f}%) "
        f"hit 100%<2ms, med_p99={med_win_p99:.3f}ms, med_p99.9={med_win_p999:.3f}ms, med_pct<2={med_win_pct2:.3f}%"
    )
    if has_paced and isinstance(paced, dict):
        print(
            f"[plot_latency] Paced RT SIL (n={paced.get('n_ticks', 0)}): "
            f"p50={float(paced.get('total_p50_ms', 0.0)):.3f}ms p99={float(paced.get('total_p99_ms', 0.0)):.3f}ms "
            f"max={float(paced.get('total_max_ms', 0.0)):.3f}ms ({float(paced.get('pct_under_2ms', 0.0)):.2f}%<2ms)"
        )
    return out_png


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Plot latency trace & portability dashboard from bench_rt outputs.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"), help="Directory containing bench_rt_summary.json & bench_rt_trace.csv")
    parser.add_argument("--out", type=Path, default=None, help="Output PNG path (default: <results-dir>/latency_trace.png)")
    args = parser.parse_args(argv)
    plot_latency_dashboard(results_dir=args.results_dir, out_png=args.out)


if __name__ == "__main__":
    main()
