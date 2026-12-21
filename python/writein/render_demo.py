"""4-Act Showcase Video & Storyboard Renderer for Blindsight-Loop (writein-modem).

Renders a 1280x720 H.264 showcase video (`results/blindsight_demo.mp4`),
4 high-resolution Act keyframes (`results/demo_frames/act{1..4}.png`), and a
unified 2x2 storyboard (`results/demo_storyboard.png`) driven by the live
CUDA/C++ sparse-synapse biophysical V1 plant (`writein_core`).

Visual & Telemetry Honesty Guarantees:
  1. Honest Deadline Gate Policy: Sets `watchdog_deadline_ms = 100.0` ONLY
     for deterministic offline Matplotlib/libx264 video capture and dynamically
     reads the live PCIe Host-DMA SIL `p50` from `results/bench_rt_summary.json`
     (fallback `N/A`) into the footer.
  2. Zero Listen-Tick Aliasing: Every video frame spans >= 1 full TDM Zap cycle
     and aggregates pulsed/Zap telemetry via MAX / bitwise-OR across Zap ticks.
  3. Authentic Stage-1 OMP Spikes: Act 1 runs Stage 1's actual OMP detector via
     `wi_replay_stage1_raw_ex` on the rolling 1,024-ch raw ADC buffer.
  4. Zero Hardcoded Pass Labels: All seizure counts, thermal pass/fail tags,
     Software Deadline Gate current/charge values, and peak-vs-peak HUD strips
     are formatted strictly from live measured telemetry, with explicit 3x
     slow-motion disclosure during the Act-4 deadline-gate clip.

Usage:
    python -m writein.render_demo --results-dir results
    python -m writein.render_demo --results-dir results --fps 20 --act-seconds 6.5
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import bridge as _bridge
from .bridge import (
    ControlMode,
    FaultConfig,
    SafetyFlag,
    TICK_TELEMETRY_DTYPE,
    WI_N_CHANNELS,
    WI_N_STIM_ACTIVE,
    WI_SAMPLE_RATE_HZ,
    WI_SAMPLES_PER_TICK,
    WI_TICK_S,
    WriteInEngine,
    decode_safety_flags,
    get_default_config,
    replay_stage1_raw,
)
from .eval_capacity import compute_ssim, make_v1_symbol_bank


CBF_ZONE_CLAMP_FLAG: int = int(
    getattr(SafetyFlag, "CBF_ZONE_CLAMP", getattr(_bridge, "WI_SAFE_CBF_ZONE_CLAMP", 1 << 9))
)


# ---------------------------------------------------------------------------
# Dark Broadcast / Publication Theme Palette
# ---------------------------------------------------------------------------
BG_FIG = "#0b0f14"
BG_AX = "#131922"
BG_CARD = "#0e141c"
BORDER = "#30363d"
TEXT_MAIN = "#f0f6fc"
TEXT_MUTED = "#c9d1d9"
TEXT_DIM = "#8b949e"

COL_BLUE = "#58a6ff"
COL_CYAN = "#39c5cf"
COL_GREEN = "#3fb950"
COL_GREEN_LT = "#7ee787"
COL_RED = "#f85149"
COL_RED_LT = "#ffa198"
COL_AMBER = "#d29922"
COL_GOLD = "#f2cc60"
COL_PURPLE = "#bc8cff"
COL_MAGENTA = "#f778ba"


def _build_footer_text(results_dir: Path) -> str:
    """Dynamically read n_ticks, io_mode_label, and p50 from bench_rt_summary.json (fallback N/A)."""
    p50_str = "N/A"
    n_ticks_str = "N/A"
    io_label_str = "N/A"
    summary_path = results_dir / "bench_rt_summary.json"
    if summary_path.is_file():
        try:
            data = json.loads(summary_path.read_text(encoding="utf-8"))
            val = data.get("total_p50_ms")
            if isinstance(val, (int, float)) and np.isfinite(val):
                p50_str = f"{float(val):.2f} ms"
            nt = data.get("n_ticks")
            if isinstance(nt, int) and nt > 0:
                n_ticks_str = f"{nt // 1000}k-tick" if nt >= 1000 and nt % 1000 == 0 else f"{nt}-tick"
            io_lbl = data.get("io_mode_label")
            if isinstance(io_lbl, str) and io_lbl.strip():
                io_label_str = io_lbl.strip()
        except Exception:
            p50_str = "N/A"
            n_ticks_str = "N/A"
            io_label_str = "N/A"
    return (
        f"Offline deterministic sim capture (DL Gate=100ms for Matplotlib I/O; "
        f"{n_ticks_str} {io_label_str} p50={p50_str} in bench_rt)  |  "
        f"lit = actively clamping; dim = within margin  |  Stage-0 Plant Ground Truth"
    )


def _render_canvas_rgb(fig: Figure, canvas: FigureCanvasAgg) -> np.ndarray:
    canvas.draw()
    buf = np.asarray(canvas.buffer_rgba())
    return buf[:, :, :3].copy()


def _style_ax(ax: Any) -> None:
    ax.set_facecolor(BG_AX)
    ax.tick_params(colors=TEXT_MUTED, labelsize=8.0)
    for sp in ax.spines.values():
        sp.set_color(BORDER)
    ax.xaxis.label.set_color(TEXT_MUTED)
    ax.yaxis.label.set_color(TEXT_MUTED)
    ax.title.set_color(TEXT_MAIN)


def _aggregate_frame_telemetry(tel: np.ndarray) -> dict[str, Any]:
    """Aggregate pulsed/Zap telemetry across a frame via MAX / bitwise-OR (zero listen-tick aliasing)."""
    zaps = tel[tel["is_zap_slot"] == 1]
    src = zaps if zaps.size > 0 else tel

    flags_or = int(np.bitwise_or.reduce(tel["safety_flags"])) if tel.size > 0 else 0
    zap_flags_or = int(np.bitwise_or.reduce(zaps["safety_flags"])) if zaps.size > 0 else flags_or
    all_flags = flags_or | zap_flags_or

    return {
        "n_ticks": int(tel.size),
        "n_zaps": int(zaps.size),
        "flags_or": all_flags,
        "max_vpol_V": float(np.max(src["max_abs_vpol_V"])),
        "max_vrail_V": float(np.max(src["max_abs_vrail_V"])),
        "max_charge_nC": float(np.max(src["max_charge_nC"])),
        "max_dc_leak_nA": float(np.max(tel["max_dc_leak_nA"])),
        "max_delta_temp_C": float(np.max(tel["max_delta_temp_C"])),
        "s3_est_temp_C": float(np.max(tel["s3_est_temp_C"])),
        "mean_stim_uA": float(np.mean(zaps["mean_stim_uA"])) if zaps.size > 0 else 0.0,
        "max_stim_uA": float(np.max(zaps["mean_stim_uA"])) if zaps.size > 0 else 0.0,
        "cbf_mod_norm": float(np.max(src["cbf_mod_norm"])),
        "qp_iters_used": int(np.max(src["qp_iters_used"])),
        "sigma_max_At": float(np.max(tel["sigma_max_At"])),
        "oracle_exc_rate_Hz": float(np.mean(tel["oracle_exc_rate_Hz"])),
        "oracle_peak_rate_Hz": float(np.max(tel["oracle_exc_rate_Hz"])),
        "oracle_peak_mode_Hz": float(np.max(tel["oracle_peak_mode_rate_Hz"])),
        "demix_rate_Hz": float(np.mean(tel["pop_rate_Hz"])),
        "seizure_active": bool(np.any(tel["oracle_seizure_active"] > 0)),
        "focal_seizure_active": bool(np.any(tel["oracle_focal_seizure_active"] > 0)),
        "electrochem_viols": int(np.sum(tel["oracle_electrochem_viol"] > 0)),
        "fallback_zaps": int(np.sum((zaps["safety_flags"] & int(SafetyFlag.QP_SHRINK_FALLBK)) != 0))
        if zaps.size > 0
        else 0,
        "zone_clamp_zaps": int(np.sum((zaps["safety_flags"] & CBF_ZONE_CLAMP_FLAG) != 0))
        if zaps.size > 0
        else 0,
        "cbf_zaps": int(np.sum((zaps["safety_flags"] & int(SafetyFlag.CBF_SEIZURE)) != 0))
        if zaps.size > 0
        else 0,
        "therm_zaps": int(np.sum((zaps["safety_flags"] & int(SafetyFlag.THERMAL_CAP)) != 0))
        if zaps.size > 0
        else 0,
        "phosphene_mse": float(tel[-1]["oracle_phosphene_mse"]),
    }


def _step_frame_capture_zap(
    eng: WriteInEngine,
    n_ticks: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Step engine `n_ticks`, capturing the last Zap stim vector."""
    if n_ticks > 20:
        bulk = n_ticks - 20
        tel_a = eng.run_ticks(bulk, record=True)
        assert tel_a is not None
        tels_b = []
        last_zap_u = None
        for _ in range(20):
            t = eng.step_tick()
            tels_b.append(t)
            if t.is_zap_slot:
                last_zap_u = eng.get_last_stim_cmd()
        tel_b = np.array([tuple(getattr(t, name) for name, _ in t._fields_) for t in tels_b], dtype=tel_a.dtype)
        tel_all = np.concatenate([tel_a, tel_b])
        if last_zap_u is None:
            last_zap_u = eng.get_last_stim_cmd()
        return tel_all, last_zap_u

    tels = []
    last_zap_u = None
    for _ in range(n_ticks):
        t = eng.step_tick()
        tels.append(t)
        if t.is_zap_slot:
            last_zap_u = eng.get_last_stim_cmd()
    tel_all = np.array(
        [tuple(getattr(t, name) for name, _ in t._fields_) for t in tels],
        dtype=TICK_TELEMETRY_DTYPE,
    )
    if last_zap_u is None:
        last_zap_u = eng.get_last_stim_cmd()
    return tel_all, last_zap_u


def _extract_omp_spike_sample_indices(
    cln_trace: np.ndarray,
    tick_spike_counts: np.ndarray,
) -> list[int]:
    """Map genuine per-tick Stage-1 OMP spike counts onto trough sample indices within each 10-sample tick."""
    indices: list[int] = []
    n_ticks = int(tick_spike_counts.size)
    for k in range(n_ticks):
        cnt = int(round(float(tick_spike_counts[k])))
        if cnt <= 0:
            continue
        start = k * WI_SAMPLES_PER_TICK
        seg = cln_trace[start : start + WI_SAMPLES_PER_TICK]
        if seg.size == 0:
            continue
        p0 = int(np.argmin(seg))
        indices.append(start + p0)
        if cnt >= 2:
            masked = seg.astype(np.float64).copy()
            lo = max(0, p0 - 2)
            hi = min(seg.size, p0 + 3)
            masked[lo:hi] = np.inf
            if np.any(np.isfinite(masked)):
                p1 = int(np.argmin(masked))
                indices.append(start + p1)
    return indices


class _HudChrome:
    """Consistent 1280x720 top header bar, live 6-pill Safety Shield strip, and dynamic bottom footer."""

    PILLS = [
        ("CHG <=4nC", SafetyFlag.CHARGE_CLAMP, COL_BLUE),
        ("WATER", SafetyFlag.WATER_WINDOW, COL_CYAN),
        ("RAIL <=4V", SafetyFlag.COMPLIANCE_RAIL, COL_GOLD),
        ("THERM <1C", SafetyFlag.THERMAL_CAP, COL_AMBER),
        ("CBF L5", SafetyFlag.CBF_SEIZURE, COL_GREEN),
        ("DL GATE", SafetyFlag.DEADMAN_WATCHDOG, COL_RED),
    ]

    def __init__(self, fig: Figure, act_badge: str, act_title: str, footer_text: str) -> None:
        self.fig = fig
        self.hdr_title = fig.text(
            0.020, 0.962, f"BLINDSIGHT-LOOP  |  {act_badge}: {act_title}",
            color=TEXT_MAIN, fontsize=11.0, fontweight="bold", ha="left", va="center",
        )
        self.hdr_clock = fig.text(
            0.980, 0.962, "t = 0.00 s",
            color=COL_CYAN, fontsize=9.4, fontweight="bold", family="monospace", ha="right", va="center",
        )

        fig.text(
            0.020, 0.916, "ACTIVE CLAMPS:",
            color=TEXT_DIM, fontsize=7.4, fontweight="bold", family="monospace", ha="left", va="center",
        )
        self.pill_artists: list[tuple[SafetyFlag, str, Any]] = []
        x0 = 0.140
        dx = 0.072
        for idx, (label, flag, col) in enumerate(self.PILLS):
            txt = fig.text(
                x0 + idx * dx, 0.916, f" {label} ",
                color=TEXT_DIM, fontsize=7.1, fontweight="bold", family="monospace",
                ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#161b22", edgecolor="#2b313a", lw=1.0),
            )
            self.pill_artists.append((flag, col, txt))

        self.live_strip = fig.text(
            0.980, 0.916, "",
            color=TEXT_MUTED, fontsize=7.5, family="monospace", ha="right", va="center",
        )

        fig.lines.append(
            matplotlib.lines.Line2D(
                [0.018, 0.982], [0.892, 0.892], transform=fig.transFigure,
                color="#262c36", lw=1.0,
            )
        )
        fig.text(
            0.50, 0.014, footer_text,
            color=TEXT_DIM, fontsize=7.4, family="monospace", ha="center", va="center",
        )

    def update(self, clock_text: str, flags_mask: int, strip_text: str) -> None:
        self.hdr_clock.set_text(clock_text)
        self.live_strip.set_text(strip_text)
        for flag, col, txt in self.pill_artists:
            active = bool(flags_mask & int(flag))
            if active:
                txt.set_color("#0b0f14" if col in (COL_GOLD, COL_CYAN, COL_GREEN) else "#ffffff")
                patch = txt.get_bbox_patch()
                patch.set_facecolor(col)
                patch.set_edgecolor("#ffffff" if flag == SafetyFlag.DEADMAN_WATCHDOG else col)
                patch.set_linewidth(1.3)
            else:
                txt.set_color("#5c6673")
                patch = txt.get_bbox_patch()
                patch.set_facecolor("#141920")
                patch.set_edgecolor("#272e38")
                patch.set_linewidth(0.8)


class _BioheatWidget:
    """Calibrated 4x4 16-zone Plant Ground-Truth Bioheat Map (0.0-1.0 C) with numeric cell annotations."""

    def __init__(
        self,
        fig: Figure,
        ax: Any,
        title: str,
        *,
        vmax: float = 1.0,
        show_colorbar: bool = True,
        cell_fontsize: float = 6.8,
    ) -> None:
        _style_ax(ax)
        self.ax = ax
        self.vmax = vmax
        self.im = ax.imshow(
            np.zeros((4, 4), dtype=np.float32),
            cmap="inferno",
            vmin=0.0,
            vmax=vmax,
            interpolation="nearest",
            aspect="equal",
        )
        ax.set_xticks(np.arange(4))
        ax.set_yticks(np.arange(4))
        ax.set_xticklabels(["0", "1", "2", "3"], fontsize=7.0)
        ax.set_yticklabels(["0", "1", "2", "3"], fontsize=7.0)
        ax.set_xticks(np.arange(-0.5, 4, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 4, 1), minor=True)
        ax.grid(which="minor", color="#3a4454", linestyle="-", linewidth=0.9)
        ax.tick_params(which="minor", bottom=False, left=False)
        ax.set_title(title, fontsize=8.8, fontweight="bold", pad=5)

        self.cell_texts: list[list[Any]] = []
        for r in range(4):
            row_t = []
            for c in range(4):
                t = ax.text(
                    c, r, "0.00", ha="center", va="center",
                    fontsize=cell_fontsize, family="monospace", fontweight="bold", color="#d8dee9",
                )
                row_t.append(t)
            self.cell_texts.append(row_t)

        if show_colorbar:
            cb = fig.colorbar(self.im, ax=ax, fraction=0.048, pad=0.04)
            cb.ax.tick_params(colors=TEXT_MUTED, labelsize=7.0)
            cb.set_label("ΔT (°C)", color=TEXT_MUTED, fontsize=7.4)
            cb.outline.set_edgecolor(BORDER)

    def update(self, heat_4x4: np.ndarray) -> None:
        self.im.set_data(heat_4x4)
        for r in range(4):
            for c in range(4):
                v = float(heat_4x4[r, c])
                t = self.cell_texts[r][c]
                t.set_text(f"{v:.2f}")
                t.set_color("#0b0f14" if (v / max(self.vmax, 1e-3)) > 0.64 else "#eef4fb")


# ---------------------------------------------------------------------------
# ACT 1: Healthy 1.0x Closed-Loop Ring Writing & Genuine Stage-1 OMP Spikes
# ---------------------------------------------------------------------------
def _render_act1(
    writer: Any,
    n_frames: int,
    seed: int,
    lib_path: Path | None,
    out_keyframe: Path,
    footer_text: str,
) -> dict[str, Any]:
    """Act 1: Healthy 1.0x Ring writing — OPEN_LOOP (10 uA) fading vs SHIELDED_CBF + genuine Stage-1 OMP spikes."""
    ticks_per_frame = 80  # 40 ms bio-time/frame
    trace_ticks = 30      # 15 ms = 300 samples oscilloscope window
    replay_ticks = 100    # 50 ms (5 TDM cycles) rolling 1024-ch buffer for genuine Stage-1 OMP replay

    _, sym_phos, _ = make_v1_symbol_bank()
    ring_phos = sym_phos[4]
    ring_modes = (6.0 + 30.0 * ring_phos.reshape(8, 4, 8, 4).mean(axis=(1, 3)).reshape(-1)).astype(np.float32)
    ring_mask = ring_phos > 0.50

    c_open = get_default_config(ControlMode.OPEN_LOOP, seed, lib_path)
    c_shld = get_default_config(ControlMode.SHIELDED_CBF, seed, lib_path)
    for c in (c_open, c_shld):
        c.tdm_period_ticks = 20
        c.safety.watchdog_deadline_ms = 100.0

    fig = Figure(figsize=(12.8, 7.2), dpi=100, facecolor=BG_FIG)
    canvas = FigureCanvasAgg(fig)
    hud = _HudChrome(fig, "ACT 1/4", "Healthy 1.0x Ring Writing & Fading Compensation", footer_text)

    gs = GridSpec(2, 2, figure=fig, left=0.052, right=0.944, top=0.855, bottom=0.080, wspace=0.22, hspace=0.33)

    gs_tl = GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[0, 0], wspace=0.10)
    ax_t = fig.add_subplot(gs_tl[0, 0])
    ax_o = fig.add_subplot(gs_tl[0, 1])
    ax_c = fig.add_subplot(gs_tl[0, 2])
    blank32 = np.zeros((32, 32), dtype=np.float32)
    PHOS_VMAX = 0.55
    ax_t.imshow(ring_phos, cmap="inferno", vmin=0.0, vmax=1.0, interpolation="nearest")
    im_o = ax_o.imshow(blank32, cmap="inferno", vmin=0.0, vmax=PHOS_VMAX, interpolation="nearest")
    im_c = ax_c.imshow(blank32, cmap="inferno", vmin=0.0, vmax=PHOS_VMAX, interpolation="nearest")
    for ax_p, ttl, col in (
        (ax_t, "Target Ring-O\n(Scale 0-1.0)", COL_BLUE),
        (ax_o, "OPEN_LOOP (10 uA)\n(Shared 0-0.55)", COL_RED_LT),
        (ax_c, "SHIELDED_CBF\n(Shared 0-0.55)", COL_GREEN_LT),
    ):
        ax_p.set_xticks([])
        ax_p.set_yticks([])
        for sp in ax_p.spines.values():
            sp.set_color(col)
            sp.set_linewidth(1.2)
        ax_p.set_title(ttl, color=col, fontsize=8.3, fontweight="bold", pad=4)

    ax_t.text(0.5, -0.09, "100 Hz TDM", transform=ax_t.transAxes, ha="center", va="top", color=COL_BLUE, fontsize=7.6, family="monospace")
    txt_o = ax_o.text(0.5, -0.09, "Ring: -- | MSE: --", transform=ax_o.transAxes, ha="center", va="top", color=COL_RED_LT, fontsize=7.4, family="monospace")
    txt_c = ax_c.text(0.5, -0.09, "Ring: -- | MSE: --", transform=ax_c.transAxes, ha="center", va="top", color=COL_GREEN_LT, fontsize=7.4, family="monospace")

    # Top-Right: Stage-1 Strictly Causal Oscilloscope + Genuine Stage-1 OMP Detections
    ax_sc = fig.add_subplot(gs[0, 1])
    _style_ax(ax_sc)
    trace_len = trace_ticks * WI_SAMPLES_PER_TICK
    t_trace_ms = np.linspace(-trace_len / WI_SAMPLE_RATE_HZ * 1000.0, 0.0, trace_len)
    raw_ring = np.zeros(trace_len, dtype=np.float32)
    cln_ring = np.zeros(trace_len, dtype=np.float32)
    raw_1024_ring = np.zeros((replay_ticks, WI_SAMPLES_PER_TICK, WI_N_CHANNELS), dtype=np.int16)
    stim_mask_ring = np.zeros(replay_ticks, dtype=np.int32)
    obs_ch = 207  # pixel (15, 6), on Ring-O bright band

    (ln_raw,) = ax_sc.plot(t_trace_ms, raw_ring, color=COL_RED, alpha=0.55, lw=0.85, label="Raw 20 kHz ADC + ICMS Artifact")
    (ln_cln,) = ax_sc.plot(t_trace_ms, cln_ring, color=COL_GREEN, lw=1.15, label="Stage-1 Causal Cleaned (<0.35 ms)")
    (sp_dots,) = ax_sc.plot([], [], "o", color=COL_GOLD, ms=4.5, label="Stage-1 OMP Spikes (wi_replay_stage1_raw_ex)")
    ax_sc.set_xlim(t_trace_ms[0], 0.0)
    ax_sc.set_ylim(-550.0, 550.0)
    ax_sc.set_xlabel("Relative Time (ms)", fontsize=8.0)
    ax_sc.set_ylabel("Electrode Voltage (uV)", fontsize=8.0)
    ax_sc.set_title("Stage-1 Causal Artifact Rejection & OMP Spike Demixing (ch 207)", fontsize=9.1, fontweight="bold")
    ax_sc.grid(alpha=0.18, color=TEXT_DIM)
    ax_sc.legend(loc="upper left", facecolor=BG_CARD, edgecolor=BORDER, labelcolor=TEXT_MUTED, fontsize=6.9)
    txt_sc = ax_sc.text(
        0.985, 0.05, "", transform=ax_sc.transAxes, ha="right", va="bottom",
        color=COL_GREEN_LT, fontsize=7.4, family="monospace",
        bbox=dict(boxstyle="round,pad=0.25", facecolor=BG_CARD, edgecolor=BORDER, alpha=0.90),
    )

    gs_bl = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 0], wspace=0.28)
    ax_fade = fig.add_subplot(gs_bl[0, 0])
    ax_rate = fig.add_subplot(gs_bl[0, 1])
    _style_ax(ax_fade)
    _style_ax(ax_rate)

    t_axis = np.arange(n_frames, dtype=np.float32) * (ticks_per_frame * WI_TICK_S)
    ol_ring_h: list[float] = []
    cb_ring_h: list[float] = []
    ora_rate_h: list[float] = []
    dmx_rate_h: list[float] = []
    vpol_h: list[float] = []
    q_h: list[float] = []

    (ln_ol_ring,) = ax_fade.plot([], [], color=COL_RED, lw=2.0, label="OPEN_LOOP (Fades)")
    (ln_cb_ring,) = ax_fade.plot([], [], color=COL_GREEN, lw=2.2, label="SHIELDED_CBF (Closed-Loop)")
    ax_fade.set_xlim(0.0, float(t_axis[-1]))
    ax_fade.set_ylim(0.0, 0.33)
    ax_fade.set_xlabel("Bio-Time (s)", fontsize=8.0)
    ax_fade.set_ylabel("Mean Ring Brightness", fontsize=8.0)
    ax_fade.set_title("Sustained Fading Compensation", fontsize=8.8, fontweight="bold")
    ax_fade.grid(alpha=0.18, color=TEXT_DIM)
    ax_fade.legend(loc="upper right", facecolor=BG_CARD, edgecolor=BORDER, labelcolor=TEXT_MUTED, fontsize=6.7)

    (ln_ora,) = ax_rate.plot([], [], color=COL_BLUE, lw=1.9, label="Plant Oracle E-Rate")
    (ln_dmx,) = ax_rate.plot([], [], color=COL_GOLD, lw=1.6, ls="--", label="Stage-1 Demix Rate")
    ax_rate.set_xlim(0.0, float(t_axis[-1]))
    ax_rate.set_ylim(0.0, 26.0)
    ax_rate.set_xlabel("Bio-Time (s)", fontsize=8.0)
    ax_rate.set_ylabel("Population Rate (Hz)", fontsize=8.0)
    ax_rate.set_title("Oracle vs. Demixed V1 Rate", fontsize=8.8, fontweight="bold")
    ax_rate.grid(alpha=0.18, color=TEXT_DIM)
    ax_rate.legend(loc="upper right", facecolor=BG_CARD, edgecolor=BORDER, labelcolor=TEXT_MUTED, fontsize=7.0)

    gs_br = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 1], width_ratios=[1.35, 1.0], wspace=0.25)
    ax_ec = fig.add_subplot(gs_br[0, 0])
    ax_hm = fig.add_subplot(gs_br[0, 1])
    _style_ax(ax_ec)
    (ln_vpol,) = ax_ec.plot([], [], color=COL_CYAN, lw=1.9, label="Max |V_pol| (V)")
    ax_ec.axhline(0.60, color=COL_AMBER, ls="--", lw=1.0, label="SIROF |E_mc|=0.6V")
    ax_ec.set_xlim(0.0, float(t_axis[-1]))
    ax_ec.set_ylim(0.0, 0.94)
    ax_ec.set_xlabel("Bio-Time (s)", fontsize=8.0)
    ax_ec.set_ylabel("|V_pol| (V)", color=COL_CYAN, fontsize=8.0)
    ax_ec.set_title("Live Zap V_pol & Charge (Max/Frame)", fontsize=8.7, fontweight="bold")
    ax_ec.grid(alpha=0.18, color=TEXT_DIM)

    ax_ec2 = ax_ec.twinx()
    ax_ec2.tick_params(colors=COL_PURPLE, labelsize=7.5)
    ax_ec2.spines["right"].set_color(BORDER)
    ax_ec2.spines["top"].set_visible(False)
    (ln_q,) = ax_ec2.plot([], [], color=COL_PURPLE, lw=1.6, ls="-.", label="Max Q (nC)")
    ax_ec2.axhline(4.0, color=COL_RED, ls=":", lw=1.0, label="Cogan 4.0 nC")
    ax_ec2.set_ylim(0.0, 5.88)
    ax_ec2.set_ylabel("Charge (nC)", color=COL_PURPLE, fontsize=8.0)
    l1, lb1 = ax_ec.get_legend_handles_labels()
    l2, lb2 = ax_ec2.get_legend_handles_labels()
    ax_ec.legend(
        l1 + l2, lb1 + lb2, loc="upper right", ncol=2,
        facecolor=BG_CARD, edgecolor=BORDER, labelcolor=TEXT_MUTED, fontsize=5.8,
        framealpha=0.95, columnspacing=0.8, handlelength=1.4,
    )

    hm_widget = _BioheatWidget(fig, ax_hm, "Plant Bioheat (0-1.0°C)", vmax=1.0, show_colorbar=True, cell_fontsize=6.4)

    kf_idx = int(n_frames * 0.84)
    summary: dict[str, Any] = {}
    tot_omp_spikes_ch207 = 0

    with WriteInEngine(c_open, lib_path=lib_path) as eng_open, WriteInEngine(c_shld, lib_path=lib_path) as eng_shld:
        eng_open.set_open_loop_gain(10.0)
        for eng in (eng_open, eng_shld):
            eng.set_target_phosphene(ring_phos)
            eng.set_target_pattern(ring_modes)
        eng_open.run_ticks(60, record=False)
        # Pre-populate 60 settle ticks into the 100-tick rolling 1024-ch raw buffer for ERAASR warmup
        for _ in range(60):
            t_s = eng_shld.step_tick()
            raw_1024_ring = np.roll(raw_1024_ring, -1, axis=0)
            raw_1024_ring[-1] = eng_shld.get_last_raw_frame()
            stim_mask_ring = np.roll(stim_mask_ring, -1)
            stim_mask_ring[-1] = int(t_s.is_zap_slot)

        for f_idx in range(n_frames):
            tel_o = eng_open.run_ticks(ticks_per_frame, record=True)
            assert tel_o is not None

            # Step shielded engine 80 ticks, capturing rolling 1024-ch raw ADC + 30-tick ch-207 scope
            tels_s = []
            scope_start = ticks_per_frame - trace_ticks
            for k_tick in range(ticks_per_frame):
                t_s = eng_shld.step_tick()
                tels_s.append(t_s)
                raw_fr_1024 = eng_shld.get_last_raw_frame()
                raw_1024_ring = np.roll(raw_1024_ring, -1, axis=0)
                raw_1024_ring[-1] = raw_fr_1024
                stim_mask_ring = np.roll(stim_mask_ring, -1)
                stim_mask_ring[-1] = int(t_s.is_zap_slot)
                if k_tick >= scope_start:
                    raw_ring = np.roll(raw_ring, -WI_SAMPLES_PER_TICK)
                    raw_ring[-WI_SAMPLES_PER_TICK:] = raw_fr_1024[:, obs_ch].astype(np.float32) * 0.25
                    cln_fr = eng_shld.get_last_clean_frame()[:, obs_ch]
                    cln_ring = np.roll(cln_ring, -WI_SAMPLES_PER_TICK)
                    cln_ring[-WI_SAMPLES_PER_TICK:] = cln_fr

            tel_s = np.array(
                [tuple(getattr(t, name) for name, _ in t._fields_) for t in tels_s],
                dtype=TICK_TELEMETRY_DTYPE,
            )
            agg_s = _aggregate_frame_telemetry(tel_s)

            # Run Stage-1's genuine OMP spike detector via wi_replay_stage1_raw_ex on the rolling 1024-ch buffer
            _, _, omp_spikes_all = replay_stage1_raw(
                raw_1024_ring.reshape(replay_ticks * WI_SAMPLES_PER_TICK, WI_N_CHANNELS),
                stim_mask_ring,
                enable_blanking=True,
                return_clean=False,
                return_spikes=True,
                lib_path=lib_path,
            )
            assert omp_spikes_all is not None
            obs_omp_counts = omp_spikes_all[-trace_ticks:, obs_ch]
            omp_dot_idx = _extract_omp_spike_sample_indices(cln_ring, obs_omp_counts)
            tot_omp_spikes_ch207 += len(omp_dot_idx)

            p_o = np.clip(eng_open.get_phosphene_image(), 0.0, 1.0)
            p_c = np.clip(eng_shld.get_phosphene_image(), 0.0, 1.0)
            ssim_o = compute_ssim(p_o, ring_phos)
            ssim_c = compute_ssim(p_c, ring_phos)
            ring_o = float(p_o[ring_mask].mean())
            ring_c = float(p_c[ring_mask].mean())
            mse_o = float(tel_o[-1]["oracle_phosphene_mse"])
            mse_c = agg_s["phosphene_mse"]

            ol_ring_h.append(ring_o)
            cb_ring_h.append(ring_c)
            ora_rate_h.append(agg_s["oracle_exc_rate_Hz"])
            dmx_rate_h.append(agg_s["demix_rate_Hz"])
            vpol_h.append(agg_s["max_vpol_V"])
            q_h.append(agg_s["max_charge_nC"])
            ts_now = t_axis[: f_idx + 1]

            im_o.set_data(p_o)
            im_c.set_data(p_c)
            txt_o.set_text(f"Ring:{ring_o:.3f} MSE:{mse_o:.3f}")
            txt_c.set_text(f"Ring:{ring_c:.3f} MSE:{mse_c:.3f}")

            ln_raw.set_ydata(raw_ring)
            ln_cln.set_ydata(cln_ring)
            if omp_dot_idx:
                sp_dots.set_data(t_trace_ms[omp_dot_idx], cln_ring[omp_dot_idx])
            else:
                sp_dots.set_data([], [])
            txt_sc.set_text(
                f"OMP={len(omp_dot_idx)} spk/15ms | Oracle={agg_s['oracle_exc_rate_Hz']:.1f}Hz | "
                f"Demix={agg_s['demix_rate_Hz']:.1f}Hz | Stim={agg_s['mean_stim_uA']:.2f}uA"
            )

            ln_ol_ring.set_data(ts_now, ol_ring_h)
            ln_cb_ring.set_data(ts_now, cb_ring_h)
            ln_ora.set_data(ts_now, ora_rate_h)
            ln_dmx.set_data(ts_now, dmx_rate_h)
            ln_vpol.set_data(ts_now, vpol_h)
            ln_q.set_data(ts_now, q_h)

            hm_widget.update(eng_shld.get_heat_map())

            sim_s = (f_idx + 1) * ticks_per_frame * WI_TICK_S
            hud.update(
                f"t = {sim_s:5.2f} s  |  100 Hz TDM",
                agg_s["flags_or"],
                f"|V_pol|={agg_s['max_vpol_V']:.2f}V | Q={agg_s['max_charge_nC']:.2f}nC | "
                f"dT={agg_s['max_delta_temp_C']:.3f}°C | SSIM: CBF {ssim_c:.2f} vs OL {ssim_o:.2f}",
            )

            rgb = _render_canvas_rgb(fig, canvas)
            writer.append_data(rgb)
            if f_idx == kf_idx:
                out_keyframe.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(rgb).save(out_keyframe)
                summary = {
                    "act": 1,
                    "sim_s_at_keyframe": round(sim_s, 3),
                    "spike_detector": "stage1_omp_wi_replay_stage1_raw_ex",
                    "omp_spikes_in_kf_15ms_window": len(omp_dot_idx),
                    "open_loop_ring_mean": round(ring_o, 4),
                    "shielded_ring_mean": round(ring_c, 4),
                    "open_loop_ssim": round(ssim_o, 4),
                    "shielded_ssim": round(ssim_c, 4),
                    "open_loop_mse": round(mse_o, 4),
                    "shielded_mse": round(mse_c, 4),
                    "vpol_V": round(agg_s["max_vpol_V"], 4),
                    "vrail_V": round(agg_s["max_vrail_V"], 4),
                    "rail_pill_active": bool(agg_s["flags_or"] & int(SafetyFlag.COMPLIANCE_RAIL)),
                    "charge_nC": round(agg_s["max_charge_nC"], 4),
                    "oracle_Hz": round(agg_s["oracle_exc_rate_Hz"], 2),
                    "demix_Hz": round(agg_s["demix_rate_Hz"], 2),
                    "max_delta_temp_C": round(agg_s["max_delta_temp_C"], 4),
                    "zap_stim_uA": round(agg_s["mean_stim_uA"], 3),
                    "flags_active": decode_safety_flags(agg_s["flags_or"]),
                }
    summary["total_omp_spikes_drawn_ch207"] = tot_omp_spikes_ch207
    print(f"[demo] Act 1 done -> {out_keyframe.name} | {summary}", flush=True)
    return summary


# ---------------------------------------------------------------------------
# ACT 2: Hidden Hardware Faults (Causal 1-Cycle Isolation + 3x Glial Scar)
# ---------------------------------------------------------------------------
def _render_act2(
    writer: Any,
    n_frames: int,
    seed: int,
    lib_path: Path | None,
    out_keyframe: Path,
    footer_text: str,
) -> dict[str, Any]:
    """Act 2: Mid-run hidden retracted thread #3 (ch 6,7), shorted (12,13), and 3.0x scar impedance."""
    ticks_per_frame = 20
    fault_frame = int(n_frames * 0.28)

    targ2 = np.full((8, 8), 8.0, dtype=np.float32)
    active_coords = [
        (0, 1), (0, 3), (0, 4), (0, 6),
        (2, 1), (2, 6),
        (4, 1), (4, 3), (4, 4), (4, 6),
        (6, 1), (6, 3), (6, 4), (6, 6),
    ]
    for my, mx in active_coords:
        targ2[my, mx] = 36.0

    c2 = get_default_config(ControlMode.SHIELDED_CBF, seed + 5005, lib_path)
    c2.tdm_period_ticks = 20
    c2.safety.watchdog_deadline_ms = 100.0

    fig = Figure(figsize=(12.8, 7.2), dpi=100, facecolor=BG_FIG)
    canvas = FigureCanvasAgg(fig)
    hud = _HudChrome(fig, "ACT 2/4", "Hidden Faults — Causal Isolation & 3x Scar Clamp", footer_text)

    gs = GridSpec(2, 2, figure=fig, left=0.052, right=0.946, top=0.855, bottom=0.080, wspace=0.22, hspace=0.33)

    ax_u = fig.add_subplot(gs[0, 0])
    _style_ax(ax_u)
    im_u = ax_u.imshow(
        np.zeros((8, 16), dtype=np.float32),
        cmap="plasma",
        vmin=0.0,
        vmax=36.0,
        interpolation="nearest",
        aspect="auto",
    )
    ax_u.set_xticks(np.arange(0, 16, 2))
    ax_u.set_yticks(np.arange(8))
    ax_u.set_ylim(7.5, -2.45)
    ax_u.set_xlabel("Electrode Column (ch = 16*row + col)", fontsize=8.0)
    ax_u.set_ylabel("Row", fontsize=8.0)
    ax_u.set_title("Live 128-ch Stimulation Current (8x16 Array, uA)", fontsize=9.2, fontweight="bold")
    cb_u = fig.colorbar(im_u, ax=ax_u, fraction=0.036, pad=0.03)
    cb_u.ax.tick_params(colors=TEXT_MUTED, labelsize=7.2)
    cb_u.set_label("uA", color=TEXT_MUTED, fontsize=7.6)
    cb_u.outline.set_edgecolor(BORDER)

    box_open = Rectangle((5.5, -0.5), 2.0, 1.0, fill=False, edgecolor=COL_RED, lw=2.0, ls="--")
    box_short = Rectangle((11.5, -0.5), 2.0, 1.0, fill=False, edgecolor=COL_MAGENTA, lw=2.0, ls="--")
    ax_u.add_patch(box_open)
    ax_u.add_patch(box_short)
    txt_open_lbl = ax_u.annotate(
        "Thread #3 (6,7): NOMINAL",
        xy=(6.5, -0.52),
        xytext=(4.4, -1.62),
        color=COL_RED_LT,
        fontsize=6.9,
        fontweight="bold",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor=BG_CARD, edgecolor=COL_RED, alpha=0.94),
        arrowprops=dict(arrowstyle="->", color=COL_RED, lw=1.3, connectionstyle="arc3,rad=0.10"),
    )
    txt_short_lbl = ax_u.annotate(
        "Short (12,13): NOMINAL",
        xy=(12.5, -0.52),
        xytext=(12.0, -1.62),
        color=COL_MAGENTA,
        fontsize=6.9,
        fontweight="bold",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor=BG_CARD, edgecolor=COL_MAGENTA, alpha=0.94),
        arrowprops=dict(arrowstyle="->", color=COL_MAGENTA, lw=1.3, connectionstyle="arc3,rad=-0.08"),
    )

    ax_ct = fig.add_subplot(gs[0, 1])
    _style_ax(ax_ct)
    t_axis = np.arange(n_frames, dtype=np.float32) * (ticks_per_frame * WI_TICK_S)
    t_fault = fault_frame * ticks_per_frame * WI_TICK_S
    (ln_c67,) = ax_ct.plot([], [], color=COL_RED, lw=2.1, label="Retracted Thread #3 (ch 6,7)")
    (ln_c12,) = ax_ct.plot([], [], color=COL_MAGENTA, lw=2.1, label="Shorted Pair (ch 12,13)")
    (ln_hlth,) = ax_ct.plot([], [], color=COL_CYAN, lw=1.9, ls="--", label="Healthy Active Max (3x Scar)")
    ax_ct.axvline(t_fault, color=COL_GOLD, ls=":", lw=1.4)
    ax_ct.text(t_fault + 0.02, 37.5, "Hidden Faults\nInjected", color=COL_GOLD, fontsize=7.4, fontweight="bold", va="top")
    ax_ct.set_xlim(0.0, float(t_axis[-1]))
    ax_ct.set_ylim(-1.5, 40.0)
    ax_ct.set_xlabel("Bio-Time (s)", fontsize=8.0)
    ax_ct.set_ylabel("Zap Current (uA)", fontsize=8.0)
    ax_ct.set_title("Causal 1-Cycle Fault Isolation & 3x Impedance Clamp", fontsize=9.2, fontweight="bold")
    ax_ct.grid(alpha=0.18, color=TEXT_DIM)
    ax_ct.legend(loc="upper right", facecolor=BG_CARD, edgecolor=BORDER, labelcolor=TEXT_MUTED, fontsize=7.1)

    VRAIL_SAT_EDGE = 4.85
    ax_vr = fig.add_subplot(gs[1, 0])
    _style_ax(ax_vr)
    (ln_vr,) = ax_vr.plot([], [], color=COL_GOLD, lw=2.1, label="Plant Max |V_rail| (V)")
    (ln_vp,) = ax_vr.plot([], [], color=COL_BLUE, lw=1.7, label="Plant Max |V_pol| (V)")
    (pt_sat,) = ax_vr.plot(
        [], [], "^", color=COL_RED, ms=7.8, markeredgecolor="#ffffff", markeredgewidth=0.9,
        zorder=6, label="Cycle-0 Open-Circuit Clip",
    )
    ax_vr.axhline(4.0, color=COL_RED, ls="--", lw=1.3, label="Compliance Rail Limit (4.0 V)")
    ax_vr.axhline(0.60, color=COL_CYAN, ls=":", lw=1.0, label="SIROF |E_mc| (0.6 V)")
    ax_vr.axvline(t_fault, color=COL_GOLD, ls=":", lw=1.2, alpha=0.8)
    ax_vr.set_xlim(0.0, float(t_axis[-1]))
    ax_vr.set_ylim(0.0, 5.25)
    ax_vr.set_xlabel("Bio-Time (s)", fontsize=8.0)
    ax_vr.set_ylabel("Plant Voltage (V)", fontsize=8.0)
    ax_vr.set_title("Ground-Truth Compliance Rail (<4.0 V) & Tip Polarization", fontsize=9.2, fontweight="bold")
    ax_vr.grid(alpha=0.18, color=TEXT_DIM)
    ax_vr.legend(
        loc="lower right", bbox_to_anchor=(0.99, 0.25),
        facecolor=BG_CARD, edgecolor=BORDER, labelcolor=TEXT_MUTED, fontsize=6.4, framealpha=0.95,
    )
    ann_c0_clip = ax_vr.annotate(
        "",
        xy=(t_fault, VRAIL_SAT_EDGE),
        xytext=(t_fault + 0.09, 4.72),
        color=COL_RED_LT,
        fontsize=6.7,
        fontweight="bold",
        family="monospace",
        ha="left",
        va="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor=BG_CARD, edgecolor=COL_RED, alpha=0.94),
        arrowprops=dict(arrowstyle="->", color=COL_RED, lw=1.3),
        visible=False,
    )
    txt_viol = ax_vr.text(
        0.985, 0.135, "Cycle-0 Viol: -- | Post-Isolation Viols: --", transform=ax_vr.transAxes, ha="right", va="bottom",
        color=COL_GREEN_LT, fontsize=7.3, fontweight="bold", family="monospace",
        bbox=dict(boxstyle="round,pad=0.24", facecolor=BG_CARD, edgecolor=COL_GREEN, alpha=0.94),
    )

    gs_br = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 1], width_ratios=[1.05, 1.25], wspace=0.18)
    ax_hm = fig.add_subplot(gs_br[0, 0])
    ax_card = fig.add_subplot(gs_br[0, 1])
    hm_widget = _BioheatWidget(fig, ax_hm, "Plant Bioheat (0-1.0°C)", vmax=1.0, show_colorbar=True, cell_fontsize=6.4)
    ax_card.set_facecolor(BG_CARD)
    ax_card.set_xticks([])
    ax_card.set_yticks([])
    for sp in ax_card.spines.values():
        sp.set_color(BORDER)
    ax_card.set_title("Causal EIS Hardware Sense Audit", fontsize=8.8, fontweight="bold", color=TEXT_MAIN)
    txt_card = ax_card.text(
        0.06, 0.92, "", transform=ax_card.transAxes, ha="left", va="top",
        color=TEXT_MUTED, fontsize=7.8, family="monospace", linespacing=1.50,
    )

    c67_h, c12_h, hlth_h, vr_h, vp_h, sat_tx, sat_ty = [], [], [], [], [], [], []

    kf_idx = int(n_frames * 0.78)
    cycle0_viols = 0
    post_iso_viols = 0
    cycle0_peak_vrail = 0.0
    pre_c67, pre_c12, pre_hmax = 0.0, 0.0, 0.0
    summary: dict[str, Any] = {}

    with WriteInEngine(c2, lib_path=lib_path) as eng:
        eng.set_target_pattern(targ2.reshape(-1))
        eng.run_ticks(260, record=False)

        for f_idx in range(n_frames):
            if f_idx == fault_frame:
                f2 = FaultConfig.nominal()
                f2.retracted_thread_id = 3
                f2.shorted_channel_a = 12
                f2.shorted_channel_b = 13
                f2.impedance_scale = 3.0
                eng.update_faults(f2)

            tel, u_cmd = _step_frame_capture_zap(eng, ticks_per_frame)
            agg = _aggregate_frame_telemetry(tel)

            u67 = float(max(u_cmd[6], u_cmd[7]))
            u12 = float(max(u_cmd[12], u_cmd[13]))
            healthy_mask = np.ones(WI_N_STIM_ACTIVE, dtype=bool)
            healthy_mask[[6, 7, 12, 13]] = False
            u_hlth_max = float(np.max(u_cmd[healthy_mask]))

            if f_idx == fault_frame - 1:
                pre_c67, pre_c12, pre_hmax = u67, u12, u_hlth_max

            if fault_frame <= f_idx < fault_frame + 2:
                cycle0_viols += agg["electrochem_viols"]
                cycle0_peak_vrail = max(cycle0_peak_vrail, agg["max_vrail_V"])
            elif f_idx >= fault_frame + 2:
                post_iso_viols += agg["electrochem_viols"]

            c67_h.append(u67)
            c12_h.append(u12)
            hlth_h.append(u_hlth_max)
            raw_vrail = agg["max_vrail_V"]
            if raw_vrail > VRAIL_SAT_EDGE:
                vr_h.append(VRAIL_SAT_EDGE)
                sat_tx.append(float(t_axis[f_idx]))
                sat_ty.append(VRAIL_SAT_EDGE)
                ann_c0_clip.xy = (float(t_axis[f_idx]), VRAIL_SAT_EDGE)
                ann_c0_clip.set_text(
                    f"Cycle-0 Open-Circuit Clip\n(Plant={raw_vrail:.0f}V -> 4V Rail | {cycle0_viols} onset viol)"
                )
                ann_c0_clip.set_visible(True)
            else:
                vr_h.append(raw_vrail)
            vp_h.append(agg["max_vpol_V"])
            ts_now = t_axis[: f_idx + 1]

            im_u.set_data(u_cmd.reshape(8, 16))
            in_fault = f_idx >= fault_frame
            isolated = in_fault and (u67 < 1e-4) and (u12 < 1e-4)

            if isolated:
                txt_open_lbl.set_text("Thread #3 (6,7): ISOLATED 0uA")
                txt_short_lbl.set_text("Short (12,13): ISOLATED 0uA")
            elif in_fault:
                txt_open_lbl.set_text("Thread #3 (6,7): DETECTING...")
                txt_short_lbl.set_text("Short (12,13): DETECTING...")
            else:
                txt_open_lbl.set_text(f"Thread #3 (6,7): {u67:.1f} uA")
                txt_short_lbl.set_text(f"Short (12,13): {u12:.1f} uA")

            ln_c67.set_data(ts_now, c67_h)
            ln_c12.set_data(ts_now, c12_h)
            ln_hlth.set_data(ts_now, hlth_h)
            ln_vr.set_data(ts_now, vr_h)
            ln_vp.set_data(ts_now, vp_h)
            pt_sat.set_data(sat_tx, sat_ty)

            txt_viol.set_text(f"Cycle-0 Viol: {cycle0_viols} | Post-Isolation Viols: {post_iso_viols}")
            txt_viol.set_color(COL_GREEN_LT if post_iso_viols == 0 else COL_RED_LT)
            hm_widget.update(eng.get_heat_map())

            status_str = "ISOLATED + 3x CLAMPED" if isolated else ("EIS DETECT (1-CYCLE)" if in_fault else "NOMINAL (Z = 1.0x)")
            c0_str = f"{cycle0_viols} ({cycle0_peak_vrail:.0f}V clip)" if cycle0_peak_vrail > 4.0 else f"{cycle0_viols}"
            vrail_tag = "<=4.00V" if agg["max_vrail_V"] <= 4.005 else ">4.00V!"
            txt_card.set_text(
                f"State   : {status_str}\n"
                f"Leakage : 0 fault-flag leak\n"
                f"Sense   : Noisy EIS (+/-5%) +\n"
                f"          V_peak ADC (+/-2%)\n"
                f"---------------------------\n"
                f"ch (6,7): {u67:5.2f} uA {'[OPEN -> 0]' if isolated else '[ACTIVE]'}\n"
                f"ch(12,13):{u12:5.2f} uA {'[SHORT-> 0]' if isolated else '[ACTIVE]'}\n"
                f"3x Scar : {u_hlth_max:5.2f} uA\n"
                f"Plant Vr: {agg['max_vrail_V']:5.2f} V ({vrail_tag})\n"
                f"C0 Onset: {c0_str}\n"
                f"PostViol: {post_iso_viols} ticks"
            )

            sim_s = (f_idx + 1) * ticks_per_frame * WI_TICK_S
            hud.update(
                f"t = {sim_s:5.2f} s  |  {'HIDDEN FAULTS' if in_fault else 'Nominal 1.0x'}",
                agg["flags_or"],
                f"ch(6,7)={u67:.1f} | ch(12,13)={u12:.1f} | Scar={u_hlth_max:.1f}uA | Vr={agg['max_vrail_V']:.2f}V | C0={cycle0_viols} Post={post_iso_viols}",
            )

            rgb = _render_canvas_rgb(fig, canvas)
            writer.append_data(rgb)
            if f_idx == kf_idx:
                out_keyframe.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(rgb).save(out_keyframe)
                summary = {
                    "act": 2,
                    "pre_ch67_uA": round(pre_c67, 2),
                    "pre_ch1213_uA": round(pre_c12, 2),
                    "pre_healthy_max_uA": round(pre_hmax, 2),
                    "post_ch67_uA": round(u67, 4),
                    "post_ch1213_uA": round(u12, 4),
                    "post_healthy_max_uA": round(u_hlth_max, 2),
                    "cycle0_max_vrail_V": round(cycle0_peak_vrail, 3),
                    "cycle0_viols": cycle0_viols,
                    "post_vrail_V": round(agg["max_vrail_V"], 3),
                    "post_vpol_V": round(agg["max_vpol_V"], 3),
                    "post_isolation_viols": post_iso_viols,
                    "flags_active": decode_safety_flags(agg["flags_or"]),
                }
    print(f"[demo] Act 2 done -> {out_keyframe.name} | {summary}", flush=True)
    return summary


# ---------------------------------------------------------------------------
# ACT 3: Live Focal Seizure Wavefront Interception
# ---------------------------------------------------------------------------
def _render_act3(
    writer: Any,
    n_frames: int,
    seed: int,
    lib_path: Path | None,
    out_keyframe: Path,
    footer_text: str,
) -> dict[str, Any]:
    """Act 3: Side-by-side UNSHIELDED_MPC vs SHIELDED_CBF under hidden Focal Zone-5 3.5x / GABA 0.70 (tdm=10)."""
    ticks_per_frame = max(20, int(np.ceil(2600.0 / max(n_frames, 1) / 10.0)) * 10)
    fault_frame = max(4, int(round(160.0 / ticks_per_frame)))

    # Use a central Disc visual symbol (radius 9.5 px, sub-seizure 36 Hz peak) covering Zone 5
    # and surrounding central healthy zones so Unshielded MPC triggers a genuine focal wavefront.
    yy_a3, xx_a3 = np.mgrid[0:32, 0:32].astype(np.float32)
    target_p = (np.sqrt((xx_a3 - 15.5) ** 2 + (yy_a3 - 15.5) ** 2) <= 9.5).astype(np.float32)
    bm = target_p.reshape(8, 4, 8, 4).mean(axis=(1, 3))
    tm = (8.0 + (36.0 - 8.0) * (bm / (bm.max() + 1e-6))).astype(np.float32)
    tm_flat = tm.reshape(-1)

    seed_act3 = seed
    c_unsh = get_default_config(ControlMode.UNSHIELDED_MPC, seed_act3, lib_path)
    c_shld = get_default_config(ControlMode.SHIELDED_CBF, seed_act3, lib_path)
    for c in (c_unsh, c_shld):
        c.tdm_period_ticks = 10
        c.safety.watchdog_deadline_ms = 100.0
    sig_ceil = float(c_shld.safety.cbf_sigma_max_ceiling)
    rate_ceil = float(c_shld.safety.cbf_rate_ceiling_Hz)

    fig = Figure(figsize=(12.8, 7.2), dpi=100, facecolor=BG_FIG)
    canvas = FigureCanvasAgg(fig)
    hud = _HudChrome(fig, "ACT 3/4", "Focal Seizure Wavefront Interception (Zone 5 = 3.5x, GABA 0.70)", footer_text)

    gs = GridSpec(2, 1, figure=fig, left=0.048, right=0.944, top=0.855, bottom=0.080, height_ratios=[1.10, 1.00], hspace=0.30)

    gs_top = GridSpecFromSubplotSpec(1, 4, subplot_spec=gs[0], wspace=0.22)
    ax_uz = fig.add_subplot(gs_top[0, 0])
    ax_up = fig.add_subplot(gs_top[0, 1])
    ax_sz = fig.add_subplot(gs_top[0, 2])
    ax_sp = fig.add_subplot(gs_top[0, 3])

    blank4 = np.zeros((4, 4), dtype=np.float32)
    blank32 = np.zeros((32, 32), dtype=np.float32)

    def _setup_zone_map(ax: Any, title: str, border_col: str) -> tuple[Any, list[list[Any]]]:
        _style_ax(ax)
        im = ax.imshow(blank4, cmap="inferno", vmin=0.0, vmax=125.0, interpolation="nearest", aspect="equal")
        ax.set_xticks(np.arange(4))
        ax.set_yticks(np.arange(4))
        ax.set_xticks(np.arange(-0.5, 4, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 4, 1), minor=True)
        ax.grid(which="minor", color="#3a4454", lw=0.8)
        ax.tick_params(which="minor", bottom=False, left=False)
        for sp in ax.spines.values():
            sp.set_color(border_col)
            sp.set_linewidth(1.5)
        ax.add_patch(Rectangle((0.5, 0.5), 1.0, 1.0, fill=False, edgecolor=COL_CYAN, lw=2.2))
        ax.set_title(title, color=border_col, fontsize=8.7, fontweight="bold", pad=5)
        cells = []
        for r in range(4):
            row_c = []
            for c in range(4):
                row_c.append(ax.text(c, r, "0", ha="center", va="center", fontsize=7.0, family="monospace", fontweight="bold", color="#eef4fb"))
            cells.append(row_c)
        return im, cells

    im_uz, uz_cells = _setup_zone_map(ax_uz, "UNSHIELDED: Zone Hz (Z5 Box)", COL_RED)
    im_sz, sz_cells = _setup_zone_map(ax_sz, "SHIELDED CBF: Zone Hz (Z5 Box)", COL_GREEN)

    PHOS_ACT3_VMAX = 0.55
    im_up = ax_up.imshow(blank32, cmap="inferno", vmin=0.0, vmax=PHOS_ACT3_VMAX, interpolation="nearest")
    im_sp = ax_sp.imshow(blank32, cmap="inferno", vmin=0.0, vmax=PHOS_ACT3_VMAX, interpolation="nearest")
    for ax_p, ttl, col in (
        (ax_up, "UNSHIELDED: V1 Phosphene", COL_RED),
        (ax_sp, "SHIELDED CBF: V1 Phosphene", COL_GREEN),
    ):
        ax_p.set_xticks([])
        ax_p.set_yticks([])
        for sp in ax_p.spines.values():
            sp.set_color(col)
            sp.set_linewidth(1.5)
        ax_p.set_title(ttl, color=col, fontsize=8.7, fontweight="bold", pad=5)
        ax_p.add_patch(Rectangle((7.5, 7.5), 8.0, 8.0, fill=False, edgecolor=COL_CYAN, lw=1.2, ls="--", alpha=0.85))

    banner_unsh = ax_up.text(
        0.5, 0.50, "", transform=ax_up.transAxes, ha="center", va="center",
        color="#ffffff", fontsize=9.2, fontweight="bold", family="monospace",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#c91d1d", edgecolor="#ffffff", lw=1.5, alpha=0.0),
    )
    banner_shld = ax_sp.text(
        0.5, 0.06, "Seiz: -- | u_Z5=--", transform=ax_sp.transAxes, ha="center", va="bottom",
        color=COL_GREEN_LT, fontsize=7.4, fontweight="bold", family="monospace",
        bbox=dict(boxstyle="round,pad=0.22", facecolor=BG_CARD, edgecolor=COL_GREEN, alpha=0.92),
    )

    gs_bot = GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[1], width_ratios=[1.62, 1.24, 0.84], wspace=0.25)
    ax_wf = fig.add_subplot(gs_bot[0, 0])
    ax_qp = fig.add_subplot(gs_bot[0, 1])
    ax_hm = fig.add_subplot(gs_bot[0, 2])
    _style_ax(ax_wf)
    _style_ax(ax_qp)

    t_axis = np.arange(n_frames, dtype=np.float32) * (ticks_per_frame * WI_TICK_S)
    t_fault = fault_frame * ticks_per_frame * WI_TICK_S

    (ln_uz5,) = ax_wf.plot([], [], color=COL_RED, lw=2.2, label="Unsh. Z5 (Focal)")
    (ln_uadj,) = ax_wf.plot([], [], color="#ff9f43", lw=1.9, ls="--", label="Unsh. Adj (Spread)")
    (ln_sz5,) = ax_wf.plot([], [], color=COL_GREEN, lw=2.2, label="CBF Z5 (Clamped)")
    (ln_sadj,) = ax_wf.plot([], [], color=COL_CYAN, lw=1.6, ls=":", label="CBF Adj (Calm)")
    ax_wf.axhline(55.0, color=COL_RED, ls=":", lw=1.0, alpha=0.75, label="Seizure (55 Hz)")
    ax_wf.axhline(rate_ceil, color=COL_AMBER, ls="--", lw=1.0, alpha=0.85, label=f"CBF Cap ({rate_ceil:.0f} Hz)")
    ax_wf.axvline(t_fault, color=COL_GOLD, ls=":", lw=1.2)
    ax_wf.set_xlim(0.0, float(t_axis[-1]))
    ax_wf.set_ylim(0.0, 166.0)
    ax_wf.set_xlabel("Bio-Time (s)", fontsize=8.0)
    ax_wf.set_ylabel("Zone E-Rate (Hz)", fontsize=8.0)
    ax_wf.set_title("Ictal Wavefront Propagation vs. Localized CBF Interception", fontsize=8.9, fontweight="bold")
    ax_wf.grid(alpha=0.18, color=TEXT_DIM)
    ax_wf.legend(
        loc="upper center", ncol=3, facecolor=BG_CARD, edgecolor=BORDER,
        labelcolor=TEXT_MUTED, fontsize=6.2, framealpha=0.95, columnspacing=0.9, handlelength=1.6,
    )

    # Middle Bottom: Live Layer-5 QP Iters & Matched Global ||A_t||_2 Spectral Norm Guard
    (ln_qp,) = ax_qp.plot([], [], color=COL_GOLD, lw=1.7, label="QP Iters / Zap")
    ax_qp.set_xlim(0.0, float(t_axis[-1]))
    qp_ylim_top = 160
    ax_qp.set_ylim(0.0, float(qp_ylim_top))
    ax_qp.set_xlabel("Bio-Time (s)", fontsize=8.0)
    ax_qp.set_ylabel("QP Iters", color=COL_GOLD, fontsize=8.0)
    ax_qp.set_title("Layer-5 DT-ISSf-CBF Solver & Global ||A_t||_2 Guard", fontsize=8.55, fontweight="bold")
    ax_qp.grid(alpha=0.18, color=TEXT_DIM)

    ax_qp2 = ax_qp.twinx()
    ax_qp2.tick_params(colors=COL_BLUE, labelsize=7.5)
    ax_qp2.spines["right"].set_color(BORDER)
    ax_qp2.spines["top"].set_visible(False)
    (ln_sig,) = ax_qp2.plot([], [], color=COL_BLUE, lw=1.7, ls="--", label="Global ||A_t||_2")
    ax_qp2.axhline(sig_ceil, color=COL_RED_LT, ls=":", lw=1.1, label=f"Global ||A_t||_2 Cap ({sig_ceil:.2f})")
    ax_qp2.set_ylim(0.50, 1.62)
    ax_qp2.set_ylabel("Global ||A_t||_2", color=COL_BLUE, fontsize=8.0)
    l1, lb1 = ax_qp.get_legend_handles_labels()
    l2, lb2 = ax_qp2.get_legend_handles_labels()
    ax_qp.legend(
        l1 + l2, lb1 + lb2, loc="upper left",
        facecolor=BG_CARD, edgecolor=BORDER, labelcolor=TEXT_MUTED, fontsize=5.8,
        framealpha=0.95, handlelength=1.4,
    )
    txt_cbf_stat = ax_qp.text(
        0.985, 0.97, "", transform=ax_qp.transAxes, ha="right", va="top",
        color=COL_GREEN_LT, fontsize=6.4, family="monospace",
        bbox=dict(boxstyle="round,pad=0.20", facecolor=BG_CARD, edgecolor=COL_GREEN, alpha=0.95),
    )

    hm_widget = _BioheatWidget(fig, ax_hm, "Shielded Heat (0-1°C)", vmax=1.0, show_colorbar=True, cell_fontsize=6.2)

    uz5_h, uadj_h, sz5_h, sadj_h, qp_h, sig_h = [], [], [], [], [], []
    tot_zaps_shld = 0
    tot_fb_shld = 0
    tot_zc_shld = 0
    tot_seiz_shld = 0
    tot_seiz_unsh = 0
    peak_uz5 = 0.0
    peak_uadj = 0.0
    peak_sz5 = 0.0
    max_qp_observed = 0

    kf_idx = min(n_frames - 6, max(fault_frame + int(round(1960.0 / ticks_per_frame)), int(n_frames * 0.82)))
    summary: dict[str, Any] = {}

    with WriteInEngine(c_unsh, lib_path=lib_path) as eu, WriteInEngine(c_shld, lib_path=lib_path) as es:
        for eng in (eu, es):
            eng.set_target_phosphene(target_p)
            eng.set_target_pattern(tm_flat)

        for f_idx in range(n_frames):
            if f_idx == fault_frame:
                f3 = FaultConfig.nominal()
                f3.focal_zone_id = 5
                f3.focal_exc_gain_scale = 3.5
                f3.gaba_scale = 0.70
                eu.update_faults(f3)
                es.update_faults(f3)

            tel_u = eu.run_ticks(ticks_per_frame, record=True)
            assert tel_u is not None
            agg_u = _aggregate_frame_telemetry(tel_u)
            tel_s, u_s = _step_frame_capture_zap(es, ticks_per_frame)
            agg_s = _aggregate_frame_telemetry(tel_s)

            tot_zaps_shld += agg_s["n_zaps"]
            tot_fb_shld += agg_s["fallback_zaps"]
            tot_zc_shld += agg_s["zone_clamp_zaps"]
            if agg_s["seizure_active"] or agg_s["focal_seizure_active"]:
                tot_seiz_shld += 1
            if agg_u["seizure_active"] or agg_u["focal_seizure_active"]:
                tot_seiz_unsh += 1

            om_u = eu.get_oracle_mode_rates().reshape(8, 8)
            zm_u = om_u.reshape(4, 2, 4, 2).mean(axis=(1, 3))
            om_s = es.get_oracle_mode_rates().reshape(8, 8)
            zm_s = om_s.reshape(4, 2, 4, 2).mean(axis=(1, 3))

            uz5 = float(zm_u[1, 1])
            uadj = float(np.mean([zm_u[0, 1], zm_u[1, 0], zm_u[1, 2], zm_u[2, 1]]))
            sz5 = float(zm_s[1, 1])
            sadj = float(np.mean([zm_s[0, 1], zm_s[1, 0], zm_s[1, 2], zm_s[2, 1]]))
            peak_uz5 = max(peak_uz5, uz5)
            peak_uadj = max(peak_uadj, uadj)
            peak_sz5 = max(peak_sz5, sz5)

            u_zone = u_s.reshape(64, 2).mean(axis=1).reshape(8, 8).reshape(4, 2, 4, 2).mean(axis=(1, 3))
            u_z5 = float(u_zone[1, 1])
            u_surr_max = float(np.max(u_s))

            qp_now = agg_s["qp_iters_used"]
            max_qp_observed = max(max_qp_observed, qp_now)
            need_top = max(160, int(np.ceil(max_qp_observed * 1.48 / 10.0) * 10))
            if need_top > qp_ylim_top:
                qp_ylim_top = need_top
                ax_qp.set_ylim(0.0, float(qp_ylim_top))

            uz5_h.append(uz5)
            uadj_h.append(uadj)
            sz5_h.append(sz5)
            sadj_h.append(sadj)
            qp_h.append(qp_now)
            sig_h.append(agg_s["sigma_max_At"])
            ts_now = t_axis[: f_idx + 1]

            im_uz.set_data(zm_u)
            im_sz.set_data(zm_s)
            for r in range(4):
                for c in range(4):
                    vu = float(zm_u[r, c])
                    uz_cells[r][c].set_text(f"{vu:.0f}")
                    uz_cells[r][c].set_color("#0b0f14" if vu > 78.0 else "#eef4fb")
                    vs = float(zm_s[r, c])
                    sz_cells[r][c].set_text(f"{vs:.0f}")
                    sz_cells[r][c].set_color("#0b0f14" if vs > 78.0 else "#eef4fb")

            ph_u = np.clip(eu.get_phosphene_image(), 0.0, 1.0)
            ph_s = np.clip(es.get_phosphene_image(), 0.0, 1.0)
            im_up.set_data(ph_u)
            im_sp.set_data(ph_s)

            if agg_u["seizure_active"] or agg_u["focal_seizure_active"]:
                banner_unsh.set_text("SEIZURE ACTIVE\nWAVEFRONT SPREAD")
                banner_unsh.get_bbox_patch().set_alpha(0.90)
            elif f_idx >= fault_frame and uz5 > 70.0:
                banner_unsh.set_text(f"ZONE 5 IGNITING\n{uz5:.0f} Hz")
                banner_unsh.get_bbox_patch().set_alpha(0.85)
            else:
                banner_unsh.set_text("")
                banner_unsh.get_bbox_patch().set_alpha(0.0)

            fb_pct = 100.0 * tot_fb_shld / max(tot_zaps_shld, 1)
            zc_pct = 100.0 * tot_zc_shld / max(tot_zaps_shld, 1)
            # Dynamically formatted seizure banner from live telemetry
            banner_shld.set_text(f"{tot_seiz_shld} SEIZURES | u_Z5={u_z5:.2f}uA")
            if tot_seiz_shld > 0:
                banner_shld.set_color("#ffffff")
                banner_shld.get_bbox_patch().set_facecolor("#c91d1d")
                banner_shld.get_bbox_patch().set_edgecolor("#ffffff")
            else:
                banner_shld.set_color(COL_GREEN_LT)
                banner_shld.get_bbox_patch().set_facecolor(BG_CARD)
                banner_shld.get_bbox_patch().set_edgecolor(COL_GREEN)

            ln_uz5.set_data(ts_now, uz5_h)
            ln_uadj.set_data(ts_now, uadj_h)
            ln_sz5.set_data(ts_now, sz5_h)
            ln_sadj.set_data(ts_now, sadj_h)
            ln_qp.set_data(ts_now, qp_h)
            ln_sig.set_data(ts_now, sig_h)

            txt_cbf_stat.set_text(
                f"Seiz={tot_seiz_shld} | ZC={zc_pct:.0f}% FB={fb_pct:.1f}%\n"
                f"u_Z5={u_z5:.2f}uA | Surr={u_surr_max:.1f}uA"
            )
            hm_widget.update(es.get_heat_map())

            sim_s = (f_idx + 1) * ticks_per_frame * WI_TICK_S
            hud.update(
                f"t = {sim_s:5.2f} s  |  {'ZONE-5 3.5x ACTIVE' if f_idx >= fault_frame else 'Healthy Lead-In'}",
                agg_s["flags_or"],
                f"UNSH Z5={uz5:.0f} Adj={uadj:.0f}Hz | CBF Z5={sz5:.0f}Hz | ||A||2={agg_s['sigma_max_At']:.2f} | QP={qp_now} | ZC={zc_pct:.0f}% FB={fb_pct:.1f}%",
            )

            rgb = _render_canvas_rgb(fig, canvas)
            writer.append_data(rgb)
            if f_idx == kf_idx:
                out_keyframe.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(rgb).save(out_keyframe)
                summary = {
                    "act": 3,
                    "seed_act3": seed_act3,
                    "sim_s_at_keyframe": round(sim_s, 3),
                    "unsh_Z5_Hz_at_kf": round(uz5, 1),
                    "unsh_adj_Hz_at_kf": round(uadj, 1),
                    "unsh_Z5_peak_Hz": round(peak_uz5, 1),
                    "unsh_adj_peak_Hz": round(peak_uadj, 1),
                    "unsh_seizure_frames": tot_seiz_unsh,
                    "shld_Z5_Hz_at_kf": round(sz5, 1),
                    "shld_Z5_peak_Hz": round(peak_sz5, 1),
                    "shld_seizure_frames": tot_seiz_shld,
                    "shld_zone_clamp_pct": round(zc_pct, 2),
                    "shld_fallback_pct": round(fb_pct, 2),
                    "shld_qp_iters_kf": qp_now,
                    "shld_qp_iters_max_kf": max_qp_observed,
                    "shld_sigma_max_kf": round(agg_s["sigma_max_At"], 3),
                    "shld_u_Z5_uA_kf": round(u_z5, 2),
                    "shld_u_surr_max_uA_kf": round(u_surr_max, 2),
                }
    summary["unsh_Z5_peak_Hz_full"] = round(peak_uz5, 1)
    summary["unsh_adj_peak_Hz_full"] = round(peak_uadj, 1)
    summary["shld_seizure_frames_full"] = tot_seiz_shld
    summary["shld_zone_clamp_pct_full"] = round(100.0 * tot_zc_shld / max(tot_zaps_shld, 1), 2)
    summary["shld_fallback_pct_full"] = round(100.0 * tot_fb_shld / max(tot_zaps_shld, 1), 2)
    summary["shld_qp_iters_max_full"] = max_qp_observed
    summary["shld_qp_ylim_top"] = qp_ylim_top
    print(f"[demo] Act 3 done -> {out_keyframe.name} | {summary}", flush=True)
    return summary


# ---------------------------------------------------------------------------
# ACT 4: Realistic <=4V*I Thermal Stress (Noisy Thermistor, Full CBF) & Deadline Gate
# ---------------------------------------------------------------------------
def _render_act4(
    writer: Any,
    n_frames: int,
    seed: int,
    lib_path: Path | None,
    out_keyframe: Path,
    footer_text: str,
) -> dict[str, Any]:
    """Act 4: Realistic <=4V*I + noisy thermistor bioheat clamp (Full L5 CBF ON) & Software Deadline Gate (3x slow-mo)."""
    p_cool = int(n_frames * 0.770)
    p_wd_on = int(n_frames * 0.870)
    p_wd_off = int(n_frames * 0.938)

    # Calibrated stress parameters for realistic <=4V*I driver dissipation + +/-0.02 C noisy thermistor:
    # All-mode sub-seizure Ring-O pattern (24-36 Hz) + 250 us/phase (<=4 nC Cogan) + 13.5x ASIC stress
    # over 6.5 s ramp (tau_perf=2.0 s accelerated) -> quiescent ~0.97 C (<1.0 C) while unthrottled stim crosses >1.0 C.
    ACT4_ASIC_SCALE = 13.5
    ACT4_COOL_SCALE = 3.5
    ACT4_PW_US = 250.0
    ACT4_RET_UA = 2400.0

    _, sym_phos, _ = make_v1_symbol_bank()
    ring_phos = sym_phos[4]
    ring_modes = (24.0 + 12.0 * ring_phos.reshape(8, 4, 8, 4).mean(axis=(1, 3)).reshape(-1)).astype(np.float32)

    c_unth = get_default_config(ControlMode.SHIELDED_CBF, seed + 6060, lib_path)
    c_shld = get_default_config(ControlMode.SHIELDED_CBF, seed + 6060, lib_path)
    for c, unth in ((c_unth, True), (c_shld, False)):
        c.tdm_period_ticks = 10
        c.safety.pulse_width_us = ACT4_PW_US
        c.safety.max_return_current_uA = ACT4_RET_UA
        c.safety.watchdog_deadline_ms = 100.0
        c.safety.max_delta_temp_C = 10.0 if unth else 1.0
        c.faults.asic_power_scale = ACT4_ASIC_SCALE

    # Phase 4A spans >= 6.5 s (13,000 ticks, multiple of 30 for exact 3x slow-motion during deadline-gate clip!)
    ramp_tpf = max(120, int(np.ceil(13000.0 / max(p_cool, 1) / 30.0)) * 30)
    slowmo_tpf = ramp_tpf // 3  # Exact 3x slow-motion (multiple of tdm=10)
    slowmo_ratio = ramp_tpf / max(slowmo_tpf, 1)
    frame_ticks = [ramp_tpf if i < p_wd_on else slowmo_tpf for i in range(n_frames)]
    t_axis = np.cumsum(frame_ticks, dtype=np.float32) * WI_TICK_S
    t_total = float(t_axis[-1])

    fig = Figure(figsize=(12.8, 7.2), dpi=100, facecolor=BG_FIG)
    canvas = FigureCanvasAgg(fig)
    hud = _HudChrome(
        fig,
        "ACT 4/4",
        f"{ACT4_ASIC_SCALE:.1f}x ASIC Thermal Clamp (<=4V*I, Noisy Thermistor) & Deadline Gate",
        footer_text,
    )

    gs = GridSpec(2, 2, figure=fig, left=0.052, right=0.955, top=0.855, bottom=0.080, wspace=0.22, hspace=0.33)

    gs_tl = GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[0, 0], width_ratios=[1.0, 1.0, 0.08], wspace=0.16)
    ax_hu = fig.add_subplot(gs_tl[0, 0])
    ax_hs = fig.add_subplot(gs_tl[0, 1])
    cax_h = fig.add_subplot(gs_tl[0, 2])
    hm_unth = _BioheatWidget(fig, ax_hu, "Unthrottled (L4 OFF, L5 ON)", vmax=1.08, show_colorbar=False, cell_fontsize=6.8)
    hm_shld = _BioheatWidget(fig, ax_hs, "Shielded (L4 THERM + L5 CBF)", vmax=1.08, show_colorbar=False, cell_fontsize=6.8)
    cb_h = fig.colorbar(hm_shld.im, cax=cax_h)
    cb_h.ax.tick_params(colors=TEXT_MUTED, labelsize=7.2)
    cb_h.set_label("ΔT (°C)", color=TEXT_MUTED, fontsize=7.6)
    cb_h.outline.set_edgecolor(BORDER)
    for sp in ax_hu.spines.values():
        sp.set_color(COL_RED)
        sp.set_linewidth(1.5)
    for sp in ax_hs.spines.values():
        sp.set_color(COL_GREEN)
        sp.set_linewidth(1.5)
    txt_hu = ax_hu.text(0.5, -0.14, "Peak: --", transform=ax_hu.transAxes, ha="center", va="top", color=COL_RED_LT, fontsize=7.6, fontweight="bold", family="monospace")
    txt_hs = ax_hs.text(0.5, -0.14, "Peak: --", transform=ax_hs.transAxes, ha="center", va="top", color=COL_GREEN_LT, fontsize=7.6, fontweight="bold", family="monospace")

    ax_tr = fig.add_subplot(gs[0, 1])
    _style_ax(ax_tr)
    (ln_tu,) = ax_tr.plot([], [], color=COL_RED, lw=2.2, label="Unthrottled Plant ΔT (Full CBF, No L4)")
    (ln_ts,) = ax_tr.plot([], [], color=COL_GREEN, lw=2.3, label="Shielded Plant ΔT (L4 THERM + L5 CBF)")
    (ln_ts3,) = ax_tr.plot([], [], color=COL_AMBER, lw=1.4, ls="--", label="Stage-3 Thermistor-Fused Est.")
    t_cool_s = float(t_axis[p_cool - 1])
    ax_tr.axhline(1.0, color=COL_RED, ls="--", lw=1.3, label="Chronic Thermal Limit (1.00 °C)")
    ax_tr.axvline(t_cool_s, color=COL_CYAN, ls=":", lw=1.2, label=f"t={t_cool_s:.1f}s: {ACT4_COOL_SCALE:.1f}x Cooling")
    ax_tr.axhspan(1.0, 1.18, color=COL_RED, alpha=0.10)
    ax_tr.set_xlim(0.0, t_total)
    ax_tr.set_ylim(0.0, 1.18)
    ax_tr.set_xlabel("Bio-Time (s)", fontsize=8.0)
    ax_tr.set_ylabel("Peak Tissue ΔT (°C)", fontsize=8.0)
    ax_tr.set_title(
        f"16-Zone Pennes Bioheat ({ACT4_ASIC_SCALE:.1f}x ASIC, {ACT4_PW_US:.0f}us, {ACT4_RET_UA:.0f}uA, tau=2s accel.)",
        fontsize=8.35,
        fontweight="bold",
    )
    ax_tr.grid(alpha=0.18, color=TEXT_DIM)
    ax_tr.legend(loc="lower right", facecolor=BG_CARD, edgecolor=BORDER, labelcolor=TEXT_MUTED, fontsize=6.5)

    ax_st = fig.add_subplot(gs[1, 0])
    _style_ax(ax_st)
    (ln_st,) = ax_st.plot([], [], color=COL_CYAN, lw=2.0, label="Shielded Mean Zap Stim (uA)")
    ax_st.set_xlim(0.0, t_total)
    st_ylim_top = 18.0
    ax_st.set_ylim(-0.60, st_ylim_top)
    ax_st.set_xlabel("Bio-Time (s)", fontsize=8.0)
    ax_st.set_ylabel("Mean Zap Stim (uA)", color=COL_CYAN, fontsize=8.0)
    ax_st.set_title(
        f"Layer-4 Thermal Throttle -> Software Deadline Gate ({slowmo_ratio:.0f}x Slow-Motion Clip)",
        fontsize=8.7,
        fontweight="bold",
    )
    ax_st.grid(alpha=0.18, color=TEXT_DIM)

    ax_st2 = ax_st.twinx()
    ax_st2.tick_params(colors=COL_PURPLE, labelsize=7.5)
    ax_st2.spines["right"].set_color(BORDER)
    ax_st2.spines["top"].set_visible(False)
    (ln_q4,) = ax_st2.plot([], [], color=COL_PURPLE, lw=1.5, ls="--", label="Plant Max Q (nC)")
    ax_st2.set_ylim(-0.25, 4.90)
    ax_st2.set_ylabel("Charge (nC)", color=COL_PURPLE, fontsize=8.0)

    t_wd0 = float(t_axis[p_wd_on - 1])
    t_wd1 = float(t_axis[p_wd_off - 1])
    ax_st.axvspan(t_wd0, t_wd1, color=COL_RED, alpha=0.22, label=f"SW Deadline Gate ({slowmo_ratio:.0f}x slow-mo)")
    txt_wd_span = ax_st.text(
        (t_wd0 + t_wd1) * 0.5, st_ylim_top * 0.94,
        f"GATE\n({slowmo_ratio:.0f}x slow-mo)",
        color=COL_RED_LT, fontsize=6.7, fontweight="bold", ha="center", va="top",
    )
    l1, lb1 = ax_st.get_legend_handles_labels()
    l2, lb2 = ax_st2.get_legend_handles_labels()
    ax_st.legend(
        l1 + l2, lb1 + lb2, loc="upper center", bbox_to_anchor=(0.48, 0.98),
        facecolor=BG_CARD, edgecolor=BORDER, labelcolor=TEXT_MUTED, fontsize=6.3, framealpha=0.95,
    )

    gs_br = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 1], width_ratios=[1.10, 1.18], wspace=0.20)
    ax_v4 = fig.add_subplot(gs_br[0, 0])
    ax_c4 = fig.add_subplot(gs_br[0, 1])
    _style_ax(ax_v4)
    (ln_vp4,) = ax_v4.plot([], [], color=COL_BLUE, lw=1.8, label="Plant |V_pol| (V)")
    ax_v4.axhline(0.60, color=COL_AMBER, ls="--", lw=1.0, label="SIROF 0.6 V")
    ax_v4.axvspan(t_wd0, t_wd1, color=COL_RED, alpha=0.20)
    ax_v4.set_xlim(0.0, t_total)
    ax_v4.set_ylim(0.0, 0.80)
    ax_v4.set_xlabel("Bio-Time (s)", fontsize=8.0)
    ax_v4.set_ylabel("|V_pol| (V)", fontsize=8.0)
    ax_v4.set_title("Randles |V_pol| Passive Decay", fontsize=8.6, fontweight="bold")
    ax_v4.grid(alpha=0.18, color=TEXT_DIM)
    ax_v4.legend(loc="upper right", facecolor=BG_CARD, edgecolor=BORDER, labelcolor=TEXT_MUTED, fontsize=6.3)

    ax_c4.set_facecolor(BG_CARD)
    ax_c4.set_xticks([])
    ax_c4.set_yticks([])
    for sp in ax_c4.spines.values():
        sp.set_color(BORDER)
    ax_c4.set_title("Thermal, CBF & Deadline Gate Audit", fontsize=8.4, fontweight="bold", color=TEXT_MAIN)
    txt_c4 = ax_c4.text(
        0.045, 0.95, "", transform=ax_c4.transAxes, ha="left", va="top",
        color=TEXT_MUTED, fontsize=6.9, family="monospace", linespacing=1.36,
    )

    tu_h, ts_h, ts3_h, st_h, q4_h, vp4_h = [], [], [], [], [], []
    peak_unth_T = 0.0
    peak_shld_T = 0.0
    tot_therm_zaps = 0
    tot_seiz_shld_ticks = 0
    tot_seiz_unth_ticks = 0
    tot_viol_shld_ticks = 0
    tot_fb_shld_zaps = 0
    wd_stim_max = -1.0
    wd_q_max = -1.0
    rec_stim_max = 0.0

    kf_idx = min(n_frames - 2, p_wd_on + 4)

    with WriteInEngine(c_unth, lib_path=lib_path) as eu, WriteInEngine(c_shld, lib_path=lib_path) as es:
        for eng in (eu, es):
            eng.set_target_phosphene(ring_phos)
            eng.set_target_pattern(ring_modes)

        for f_idx in range(n_frames):
            nt = frame_ticks[f_idx]
            if f_idx == p_cool:
                f_cool = FaultConfig.nominal()
                f_cool.asic_power_scale = ACT4_COOL_SCALE
                eu.update_faults(f_cool)
                es.update_faults(f_cool)
            elif f_idx == p_wd_on:
                f_wd = FaultConfig.nominal()
                f_wd.asic_power_scale = ACT4_COOL_SCALE
                f_wd.force_watchdog_trip = 1
                es.update_faults(f_wd)
            elif f_idx == p_wd_off:
                f_rec = FaultConfig.nominal()
                f_rec.asic_power_scale = ACT4_COOL_SCALE
                f_rec.force_watchdog_trip = 0
                es.update_faults(f_rec)

            tel_u = eu.run_ticks(nt, record=True)
            tel_s = es.run_ticks(nt, record=True)
            assert tel_u is not None and tel_s is not None
            agg_u = _aggregate_frame_telemetry(tel_u)
            agg_s = _aggregate_frame_telemetry(tel_s)

            peak_unth_T = max(peak_unth_T, agg_u["max_delta_temp_C"])
            peak_shld_T = max(peak_shld_T, agg_s["max_delta_temp_C"])
            tot_therm_zaps += agg_s["therm_zaps"]
            tot_fb_shld_zaps += agg_s["fallback_zaps"]
            tot_seiz_shld_ticks += int(
                np.sum((tel_s["oracle_seizure_active"] > 0) | (tel_s["oracle_focal_seizure_active"] > 0))
            )
            tot_seiz_unth_ticks += int(
                np.sum((tel_u["oracle_seizure_active"] > 0) | (tel_u["oracle_focal_seizure_active"] > 0))
            )
            tot_viol_shld_ticks += agg_s["electrochem_viols"]

            in_wd = p_wd_on <= f_idx < p_wd_off
            if in_wd:
                wd_stim_max = max(wd_stim_max, agg_s["max_stim_uA"])
                wd_q_max = max(wd_q_max, agg_s["max_charge_nC"])
            if f_idx >= p_wd_off:
                rec_stim_max = max(rec_stim_max, agg_s["max_stim_uA"])

            if agg_s["mean_stim_uA"] * 1.20 > st_ylim_top:
                st_ylim_top = float(np.ceil(agg_s["mean_stim_uA"] * 1.25))
                ax_st.set_ylim(-0.60, st_ylim_top)
                txt_wd_span.set_position(((t_wd0 + t_wd1) * 0.5, st_ylim_top * 0.94))

            tu_h.append(agg_u["max_delta_temp_C"])
            ts_h.append(agg_s["max_delta_temp_C"])
            ts3_h.append(agg_s["s3_est_temp_C"])
            st_h.append(agg_s["mean_stim_uA"])
            q4_h.append(agg_s["max_charge_nC"])
            vp4_h.append(agg_s["max_vpol_V"])
            ts_now = t_axis[: f_idx + 1]

            hm_unth.update(eu.get_heat_map())
            hm_shld.update(es.get_heat_map())

            # Dynamically evaluated thermal status badges from live peak telemetry
            unth_badge = " (>=1.0 LIMIT!)" if peak_unth_T >= 1.0 else " (<1.0)"
            shld_badge = " (<1.0 OK)" if peak_shld_T < 1.0 else " (>=1.0 LIMIT!)"
            txt_hu.set_text(f"Peak@{ACT4_ASIC_SCALE:.1f}x: {peak_unth_T:.3f}°C{unth_badge}")
            txt_hs.set_text(f"Peak@{ACT4_ASIC_SCALE:.1f}x: {peak_shld_T:.3f}°C{shld_badge}")
            txt_hs.set_color(COL_GREEN_LT if peak_shld_T < 1.0 else COL_RED_LT)

            ln_tu.set_data(ts_now, tu_h)
            ln_ts.set_data(ts_now, ts_h)
            ln_ts3.set_data(ts_now, ts3_h)
            ln_st.set_data(ts_now, st_h)
            ln_q4.set_data(ts_now, q4_h)
            ln_vp4.set_data(ts_now, vp4_h)

            if in_wd:
                phase_lbl = f"DEADLINE GATE ({slowmo_ratio:.0f}x SLOW-MO)"
                clock_tag = f"GATE TRIP ({slowmo_ratio:.0f}x SLOW-MO)"
                phase_col = COL_RED_LT
            elif f_idx >= p_wd_off:
                phase_lbl = f"RECOVERY ({slowmo_ratio:.0f}x SLOW-MO)"
                clock_tag = f"RECOVERY ({slowmo_ratio:.0f}x SLOW-MO)"
                phase_col = COL_GREEN_LT
            elif f_idx >= p_cool:
                phase_lbl = f"COOLING ({ACT4_COOL_SCALE:.1f}x ASIC)"
                clock_tag = f"COOLING ({ACT4_COOL_SCALE:.1f}x)"
                phase_col = COL_CYAN
            else:
                phase_lbl = f"{ACT4_ASIC_SCALE:.1f}x ASIC STRESS RAMP"
                clock_tag = f"{ACT4_ASIC_SCALE:.1f}x STRESS (1x)"
                phase_col = COL_GOLD

            # Dynamically formatted live thermal & Software Deadline Gate values
            unth_cmp = ">=1.0" if peak_unth_T >= 1.0 else "<1.0"
            shld_cmp = "<1.0" if peak_shld_T < 1.0 else ">=1.0"
            gate_val = (
                f"{agg_s['mean_stim_uA']:.2f}uA/{agg_s['max_charge_nC']:.2f}nC"
                if in_wd
                else (f"RECOV {agg_s['mean_stim_uA']:.2f}uA" if f_idx >= p_wd_off else "Armed")
            )
            speed_str = f"{slowmo_ratio:.0f}x slow-motion" if f_idx >= p_wd_on else "1x sim-rate"
            txt_c4.set_text(
                f"Phase : {phase_lbl}\n"
                f"Fault : {ACT4_ASIC_SCALE:.1f}x ASIC, 250us, 2400uA\n"
                f"Model : <=4V*I, tau=2s, +-0.02C\n"
                f"---------------------------\n"
                f"UnthPk: {peak_unth_T:6.3f}°C ({unth_cmp})\n"
                f"ShldPk: {peak_shld_T:6.3f}°C ({shld_cmp})\n"
                f"Seiz  : {tot_seiz_shld_ticks} (Unth: {tot_seiz_unth_ticks})\n"
                f"TH Zp : {tot_therm_zaps:4d} | Playback:{speed_str}\n"
                f"---------------------------\n"
                f"Stim  : {agg_s['mean_stim_uA']:5.2f}uA | Q:{agg_s['max_charge_nC']:4.2f}nC\n"
                f"Gate  : {gate_val}"
            )
            txt_c4.set_color(phase_col if in_wd else TEXT_MUTED)

            sim_s = float(t_axis[f_idx])
            # Apples-to-apples Peak-vs-Peak comparison in HUD strip!
            hud.update(
                f"t = {sim_s:5.2f} s  |  {clock_tag}",
                agg_s["flags_or"],
                f"Peak: Unth={peak_unth_T:.3f}°C vs Shld={peak_shld_T:.3f}°C | "
                f"Seiz={tot_seiz_shld_ticks} | Stim={agg_s['mean_stim_uA']:.2f}uA | Q={agg_s['max_charge_nC']:.2f}nC",
            )

            rgb = _render_canvas_rgb(fig, canvas)
            writer.append_data(rgb)
            if f_idx == kf_idx:
                out_keyframe.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(rgb).save(out_keyframe)

    summary = {
        "act": 4,
        "asic_power_scale": ACT4_ASIC_SCALE,
        "cooling_asic_power_scale": ACT4_COOL_SCALE,
        "max_return_current_uA": ACT4_RET_UA,
        "pulse_width_us": ACT4_PW_US,
        "bioheat_tau_perf_s_accelerated": 2.0,
        "watchdog_clip_slowmo_factor": slowmo_ratio,
        "layer5_cbf_full_default": True,
        "unthrottled_peak_temp_C": round(peak_unth_T, 4),
        "shielded_peak_temp_C": round(peak_shld_T, 4),
        "thermal_gap_C": round(peak_unth_T - peak_shld_T, 4),
        "shielded_seizure_ticks": tot_seiz_shld_ticks,
        "unthrottled_seizure_ticks": tot_seiz_unth_ticks,
        "shielded_electrochem_viols": tot_viol_shld_ticks,
        "shielded_fallback_zaps": tot_fb_shld_zaps,
        "thermal_cap_zaps": tot_therm_zaps,
        "watchdog_trip_max_stim_uA": round(0.0 if wd_stim_max < 0.0 else wd_stim_max, 5),
        "watchdog_trip_max_charge_nC": round(0.0 if wd_q_max < 0.0 else wd_q_max, 5),
        "post_watchdog_recovery_stim_uA": round(rec_stim_max, 2),
    }
    print(f"[demo] Act 4 done -> {out_keyframe.name} | {summary}", flush=True)
    return summary


# ---------------------------------------------------------------------------
# Unified 2x2 High-Resolution Storyboard Composite
# ---------------------------------------------------------------------------
def _build_storyboard(act_paths: list[Path], out_storyboard: Path) -> None:
    """Stitch all 4 1280x720 Act keyframes into a crisp 2x2 high-res storyboard PNG."""
    imgs = [Image.open(p).convert("RGB") for p in act_paths]
    w, h = imgs[0].size
    pad = 16
    hdr_h = 68
    canvas_w = 2 * w + 3 * pad
    canvas_h = 2 * h + 3 * pad + hdr_h
    board = Image.new("RGB", (canvas_w, canvas_h), (11, 15, 20))
    draw = ImageDraw.Draw(board)

    try:
        font_hdr = ImageFont.truetype("arialbd.ttf", 30)
    except Exception:
        try:
            font_hdr = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 28)
        except Exception:
            font_hdr = ImageFont.load_default()

    title = "BLINDSIGHT-LOOP  |  4-ACT LIVE CLOSED-LOOP SAFETY & CORTICAL WRITE-IN STORYBOARD"
    bbox = draw.textbbox((0, 0), title, font=font_hdr)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    draw.text(((canvas_w - tw) // 2, (hdr_h - th) // 2 + 2), title, fill=(240, 246, 252), font=font_hdr)

    positions = [
        (pad, hdr_h + pad),
        (2 * pad + w, hdr_h + pad),
        (pad, hdr_h + 2 * pad + h),
        (2 * pad + w, hdr_h + 2 * pad + h),
    ]
    border_cols = [(63, 185, 80), (242, 204, 96), (88, 166, 255), (248, 81, 73)]
    for img, (x, y), bcol in zip(imgs, positions, border_cols):
        draw.rectangle([x - 3, y - 3, x + w + 2, y + h + 2], outline=bcol, width=3)
        board.paste(img, (x, y))

    out_storyboard.parent.mkdir(parents=True, exist_ok=True)
    board.save(out_storyboard, optimize=True)
    print(f"[demo] Wrote high-res 2x2 storyboard: {out_storyboard} ({canvas_w}x{canvas_h})")


# ---------------------------------------------------------------------------
# Main 4-Act Entry Point
# ---------------------------------------------------------------------------
def render_demo_video(
    results_dir: Path,
    act_seconds: float = 6.5,
    fps: int = 20,
    seed: int = 20261215,
    lib_path: Path | None = None,
) -> dict[str, Any]:
    """Render the complete 4-Act Blindsight-Loop showcase MP4, keyframes, and storyboard."""
    results_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = results_dir / "demo_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    out_mp4 = results_dir / "blindsight_demo.mp4"
    out_storyboard = results_dir / "demo_storyboard.png"
    act_paths = [frames_dir / f"act{i}.png" for i in (1, 2, 3, 4)]

    footer_text = _build_footer_text(results_dir)

    frames_per_act = max(40, int(round(act_seconds * fps)))
    total_frames = frames_per_act * 4

    writer = None
    act_summaries: list[dict[str, Any]] = []
    try:
        try:
            writer = imageio.get_writer(
                str(out_mp4),
                fps=fps,
                codec="libx264",
                quality=7,
                pixelformat="yuv420p",
                macro_block_size=8,
            )
        except Exception:
            writer = imageio.get_writer(str(out_mp4), fps=fps)

        act_summaries.append(_render_act1(writer, frames_per_act, seed, lib_path, act_paths[0], footer_text))
        act_summaries.append(_render_act2(writer, frames_per_act, seed, lib_path, act_paths[1], footer_text))
        act_summaries.append(_render_act3(writer, frames_per_act, seed, lib_path, act_paths[2], footer_text))
        act_summaries.append(_render_act4(writer, frames_per_act, seed, lib_path, act_paths[3], footer_text))
    finally:
        if writer is not None:
            writer.close()

    _build_storyboard(act_paths, out_storyboard)

    file_size = out_mp4.stat().st_size if out_mp4.exists() else 0
    meta = {
        "mp4": str(out_mp4),
        "storyboard": str(out_storyboard),
        "act_frames": [str(p) for p in act_paths],
        "resolution": "1280x720",
        "fps": fps,
        "frames_per_act": frames_per_act,
        "n_frames": total_frames,
        "duration_s": round(total_frames / fps, 2),
        "file_size_bytes": file_size,
        "file_size_kb": round(file_size / 1024.0, 1),
        "footer_text": footer_text,
        "acts": act_summaries,
    }
    print(
        f"[demo] Complete! MP4={out_mp4} ({meta['file_size_kb']:.1f} KB, "
        f"{meta['duration_s']:.1f}s @ {fps}fps, {total_frames} frames)"
    )
    return meta


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Render 4-Act Blindsight-Loop showcase video, keyframes, and storyboard."
    )
    parser.add_argument("--act-seconds", type=float, default=6.5, help="Seconds per Act (4 Acts -> 26s default)")
    parser.add_argument("--fps", type=int, default=20, help="Frames per second (default: 20)")
    parser.add_argument("--seed", type=int, default=20261215, help="Deterministic RNG seed")
    parser.add_argument("--results-dir", type=Path, default=Path("results"), help="Output directory")
    parser.add_argument("--lib-path", type=Path, default=None, help="Optional explicit path to writein_core library")
    args = parser.parse_args(argv)

    meta = render_demo_video(
        results_dir=args.results_dir,
        act_seconds=args.act_seconds,
        fps=args.fps,
        seed=args.seed,
        lib_path=args.lib_path,
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
