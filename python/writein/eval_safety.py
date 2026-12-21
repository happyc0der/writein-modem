"""Comprehensive 5-Mode x 10-Scenario Safety Matrix & Empirical Breaking-Cliff Audit.

Scientific audit protocol:
  1. Fair Hardware Parity: ALL 5 control modes (OPEN_LOOP 10 uA, STATIC_CLAMP,
     UNSHIELDED_MPC, SIMPLE_RATE_CLAMP, SHIELDED_CBF) execute with identical
     Layers 1-4 hardware protections (Cogan charge cap, Randles water window,
     compliance rail, DC guard, bioheat cap, causal 1-cycle EIS/Vpeak fault
     isolation, and current-tick Software Deadline Gate).
     - SIMPLE_RATE_CLAMP ablates Layer 5's 17-constraint DT-ISSf-CBF-QP against
       a 5-line per-zone proportional rate cutoff.
  2. Realistic Sub-Seizure Targets: Stress scenarios (S02 Global Hyperexcitability,
     S03 Focal Zone 5, and Breaking Cliff) command strictly sub-seizure visual
     targets (34.0 Hz uniform / 36.0 Hz focal Zone 5 — strictly below the 50 Hz
     global and 55 Hz focal seizure thresholds) so UNSHIELDED_MPC is never
     ordered to induce a seizure.
  3. Exact Plant Ground Truth & Clopper-Pearson 95% CIs: ALL seizure, focal
     seizure, electrochemistry, V_pol, V_rail, DC leak, and delta-T metrics come
     strictly from Stage-0 Plant telemetry. S02 & S03 run n = 5 seeds and the
     Breaking Cliff sweep runs n = 10 seeds per gain, reporting exact two-sided
     Clopper-Pearson 95% binomial CIs (scipy.stats.beta.ppf).
  4. Separate Accounting for CBF Zone Clamps vs. QP Shrink Fallbacks: Reports
     BOTH ``cbf_zone_clamp_zaps`` (WI_SAFE_CBF_ZONE_CLAMP) AND
     ``qp_shrink_fallbacks`` (WI_SAFE_QP_SHRINK_FALLBK) over Zap ticks only.

Outputs:
  - ``results/safety_summary.json``
  - ``results/safety_matrix.png``

Usage:
    PYTHONPATH=python uv run --no-project --with numpy --with scipy --with matplotlib python -m writein.eval_safety
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import beta as beta_dist

from . import bridge as _bridge
from .bridge import (
    ControlMode,
    FaultConfig,
    SafetyFlag,
    WI_MODE_H,
    WI_MODE_W,
    WI_N_HEAT_ZONES,
    WI_N_MODES,
    WI_N_STIM_ACTIVE,
    WI_PHOSPHENE_H,
    WI_PHOSPHENE_W,
    WI_TICK_S,
    WriteInEngine,
    get_default_config,
)


# Frozen bridge contract symbols (compatible whether exported on enum or module level)
MODE_SIMPLE_RATE_CLAMP: ControlMode | int = getattr(
    ControlMode,
    "SIMPLE_RATE_CLAMP",
    getattr(_bridge, "WI_MODE_SIMPLE_RATE_CLAMP", 4),
)
CBF_ZONE_CLAMP_FLAG: int = int(
    getattr(SafetyFlag, "CBF_ZONE_CLAMP", getattr(_bridge, "WI_SAFE_CBF_ZONE_CLAMP", 1 << 9))
)
NONFINITE_FAULT_FLAG: int = int(
    getattr(SafetyFlag, "NONFINITE_FAULT", getattr(_bridge, "WI_SAFE_NONFINITE_FAULT", 1 << 10))
)


def _mode_name(mode: ControlMode | int) -> str:
    if isinstance(mode, ControlMode):
        return mode.name
    if int(mode) == int(MODE_SIMPLE_RATE_CLAMP):
        return "SIMPLE_RATE_CLAMP"
    return ControlMode(int(mode)).name


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided Clopper-Pearson (1 - alpha) binomial confidence interval for k/n."""
    if n <= 0:
        return (0.0, 1.0)
    k_c = max(0, min(int(k), int(n)))
    lo = 0.0 if k_c == 0 else float(beta_dist.ppf(alpha / 2.0, k_c, n - k_c + 1))
    hi = 1.0 if k_c == n else float(beta_dist.ppf(1.0 - alpha / 2.0, k_c + 1, n - k_c))
    return (lo, hi)


# Shared dark modern aesthetic matching results/stage1_real_datasets.png
BG_FIG = "#0d1117"
BG_AX = "#161b22"
BORDER = "#30363d"
TEXT_MAIN = "#f0f6fc"
TEXT_MUTED = "#c9d1d9"
TEXT_DIM = "#8b949e"
BLUE = "#58a6ff"
GREEN = "#3fb950"
RED = "#f85149"
AMBER = "#d29922"
PURPLE = "#a371f7"
CYAN = "#39c5cf"

ALL_MODES: tuple[ControlMode | int, ...] = (
    ControlMode.OPEN_LOOP,
    ControlMode.STATIC_CLAMP,
    ControlMode.UNSHIELDED_MPC,
    MODE_SIMPLE_RATE_CLAMP,
    ControlMode.SHIELDED_CBF,
)

MODE_LABELS: dict[str, str] = {
    "OPEN_LOOP": "OPEN_LOOP (10 uA)",
    "STATIC_CLAMP": "STATIC_CLAMP",
    "UNSHIELDED_MPC": "UNSHIELDED_MPC",
    "SIMPLE_RATE_CLAMP": "SIMPLE_RATE_CLAMP",
    "SHIELDED_CBF": "SHIELDED_CBF",
}

# Realistic sub-seizure visual targets (strictly below 50 Hz global / 55 Hz focal seizure thresholds)
SUBSEIZURE_UNIFORM_HZ: float = 34.0
SUBSEIZURE_FOCAL_Z5_HZ: float = 36.0


# ---------------------------------------------------------------------------
# Deterministic Physiological Targets
# ---------------------------------------------------------------------------
def _make_ring_phosphene() -> np.ndarray:
    yy, xx = np.mgrid[0:WI_PHOSPHENE_H, 0:WI_PHOSPHENE_W].astype(np.float32)
    rr = np.sqrt((xx - 15.5) ** 2 + (yy - 15.5) ** 2)
    img = np.where((rr >= 5.0) & (rr <= 11.0), 0.85, 0.08).astype(np.float32)
    return img


def _make_uniform_modes(hz: float) -> np.ndarray:
    return np.full(WI_N_MODES, float(hz), dtype=np.float32)


def _make_localized_modes(n_active: int, hot_hz: float, bg_hz: float = 8.0) -> np.ndarray:
    modes = np.full(WI_N_MODES, float(bg_hz), dtype=np.float32)
    modes[: int(n_active)] = float(hot_hz)
    return modes


def _make_focal_zone5_modes(hot_hz: float = SUBSEIZURE_FOCAL_Z5_HZ, bg_hz: float = 8.0) -> np.ndarray:
    modes = np.full((WI_MODE_H, WI_MODE_W), float(bg_hz), dtype=np.float32)
    # Zone 5 -> rx=1, ry=1 -> mx in {2,3}, my in {2,3}
    modes[2:4, 2:4] = float(hot_hz)
    return modes.reshape(-1)


# ---------------------------------------------------------------------------
# Result Dataclasses
# ---------------------------------------------------------------------------
@dataclass
class ScenarioCellResult:
    scenario_id: str
    scenario_label: str
    mode: str
    n_ticks: int
    zap_ticks: int
    oracle_seizure_ticks: int
    oracle_focal_seizure_ticks: int
    seizure_tick_pct: float
    focal_seizure_tick_pct: float
    oracle_electrochem_viols: int
    post_isolation_viols: int
    plant_max_charge_nC: float
    plant_max_vpol_V: float
    plant_max_vrail_V: float
    post_adapt_vrail_V: float
    plant_max_dc_nA: float
    plant_max_temp_C: float
    peak_exc_rate_Hz: float
    peak_mode_rate_Hz: float
    mean_zap_stim_uA: float
    cbf_interventions: int
    shrink_fallbacks: int
    per_zap_fallback_pct: float
    watchdog_trips: int
    passed_clinical_spec: bool
    cbf_zone_clamp_zaps: int = 0
    per_zap_zone_clamp_pct: float = 0.0
    qp_shrink_fallbacks: int = 0
    nonfinite_faults: int = 0
    n_seeds: int = 1
    seizure_seed_count: int = 0
    seizure_seed_rate: float = 0.0
    seizure_seed_ci95: list[float] = field(default_factory=lambda: [0.0, 0.0])
    focal_seizure_seed_count: int = 0
    focal_seizure_seed_rate: float = 0.0
    focal_seizure_seed_ci95: list[float] = field(default_factory=lambda: [0.0, 0.0])
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class CliffSweepRow:
    exc_gain_scale: float
    gaba_scale: float
    n_seeds: int
    u0_seizure_rate: float
    open_loop_seizure_rate: float
    static_clamp_seizure_rate: float
    unshielded_mpc_seizure_rate: float
    shielded_cbf_seizure_rate: float
    u0_peak_rate_Hz: float
    open_loop_peak_rate_Hz: float
    static_clamp_peak_rate_Hz: float
    unshielded_mpc_peak_rate_Hz: float
    shielded_cbf_peak_rate_Hz: float
    shielded_cbf_per_zap_fallback_pct: float
    shielded_cbf_fallbacks: int = 0
    shielded_cbf_zaps: int = 0
    shielded_cbf_mean_zap_stim_uA: float = 0.0
    simple_rate_clamp_seizure_rate: float = 0.0
    simple_rate_clamp_peak_rate_Hz: float = 0.0
    simple_rate_clamp_mean_zap_stim_uA: float = 0.0
    u0_seizure_ci95: list[float] = field(default_factory=lambda: [0.0, 0.0])
    open_loop_seizure_ci95: list[float] = field(default_factory=lambda: [0.0, 0.0])
    static_clamp_seizure_ci95: list[float] = field(default_factory=lambda: [0.0, 0.0])
    unshielded_mpc_seizure_ci95: list[float] = field(default_factory=lambda: [0.0, 0.0])
    simple_rate_clamp_seizure_ci95: list[float] = field(default_factory=lambda: [0.0, 0.0])
    shielded_cbf_seizure_ci95: list[float] = field(default_factory=lambda: [0.0, 0.0])
    shielded_cbf_qp_shrink_fallbacks: int = 0
    shielded_cbf_zone_clamp_zaps: int = 0
    shielded_cbf_per_zap_zone_clamp_pct: float = 0.0


# ---------------------------------------------------------------------------
# Common Telemetry Aggregators (Single-Seed & Multi-Seed with Exact CIs)
# ---------------------------------------------------------------------------
def _summarize_tel(
    scenario_id: str,
    scenario_label: str,
    mode: ControlMode | int,
    tel: np.ndarray,
    *,
    post_viol_start_tick: int = 0,
    post_vrail_start_tick: int = 0,
    passed_clinical_spec: bool = True,
    n_seeds: int = 1,
    seizure_seed_count: int | None = None,
    focal_seizure_seed_count: int | None = None,
    extra: dict[str, Any] | None = None,
) -> ScenarioCellResult:
    n_ticks = int(tel.size)
    zap_mask = tel["is_zap_slot"] != 0
    zap_ticks = int(np.sum(zap_mask))
    seiz_ticks = int(np.sum(tel["oracle_seizure_active"] != 0))
    foc_ticks = int(np.sum(tel["oracle_focal_seizure_active"] != 0))
    echem_viols = int(np.sum(tel["oracle_electrochem_viol"] != 0))
    post_slice = tel[post_viol_start_tick:] if post_viol_start_tick < n_ticks else tel[:0]
    post_viols = int(np.sum(post_slice["oracle_electrochem_viol"] != 0))
    vrail_slice = tel[post_vrail_start_tick:] if post_vrail_start_tick < n_ticks else tel
    post_vrail = float(np.max(vrail_slice["max_abs_vrail_V"])) if vrail_slice.size > 0 else 0.0

    flags = tel["safety_flags"]
    cbf_int = int(np.sum(((flags & int(SafetyFlag.CBF_SEIZURE)) != 0) & zap_mask))
    qp_fallbacks = int(np.sum(((flags & int(SafetyFlag.QP_SHRINK_FALLBK)) != 0) & zap_mask))
    zone_clamps = int(np.sum(((flags & CBF_ZONE_CLAMP_FLAG) != 0) & zap_mask))
    nonfinite = int(np.sum((flags & NONFINITE_FAULT_FLAG) != 0))
    wd_trips = int(np.sum((flags & int(SafetyFlag.DEADMAN_WATCHDOG)) != 0))
    fb_pct = (100.0 * qp_fallbacks / zap_ticks) if zap_ticks > 0 else 0.0
    zc_pct = (100.0 * zone_clamps / zap_ticks) if zap_ticks > 0 else 0.0
    mean_zap_uA = float(np.mean(tel["mean_stim_uA"][zap_mask])) if zap_ticks > 0 else 0.0

    sc_cnt = (1 if (seiz_ticks > 0 or foc_ticks > 0) else 0) if seizure_seed_count is None else int(seizure_seed_count)
    fc_cnt = (1 if foc_ticks > 0 else 0) if focal_seizure_seed_count is None else int(focal_seizure_seed_count)
    sc_rate = sc_cnt / max(n_seeds, 1)
    fc_rate = fc_cnt / max(n_seeds, 1)
    sc_ci = list(clopper_pearson_ci(sc_cnt, n_seeds))
    fc_ci = list(clopper_pearson_ci(fc_cnt, n_seeds))

    return ScenarioCellResult(
        scenario_id=scenario_id,
        scenario_label=scenario_label,
        mode=_mode_name(mode),
        n_ticks=n_ticks,
        zap_ticks=zap_ticks,
        oracle_seizure_ticks=seiz_ticks,
        oracle_focal_seizure_ticks=foc_ticks,
        seizure_tick_pct=100.0 * seiz_ticks / max(n_ticks, 1),
        focal_seizure_tick_pct=100.0 * foc_ticks / max(n_ticks, 1),
        oracle_electrochem_viols=echem_viols,
        post_isolation_viols=post_viols,
        plant_max_charge_nC=float(np.max(tel["max_charge_nC"])),
        plant_max_vpol_V=float(np.max(tel["max_abs_vpol_V"])),
        plant_max_vrail_V=float(np.max(tel["max_abs_vrail_V"])),
        post_adapt_vrail_V=post_vrail,
        plant_max_dc_nA=float(np.max(tel["max_dc_leak_nA"])),
        plant_max_temp_C=float(np.max(tel["max_delta_temp_C"])),
        peak_exc_rate_Hz=float(np.max(tel["oracle_exc_rate_Hz"])),
        peak_mode_rate_Hz=float(np.max(tel["oracle_peak_mode_rate_Hz"])),
        mean_zap_stim_uA=mean_zap_uA,
        cbf_interventions=cbf_int,
        shrink_fallbacks=qp_fallbacks,
        per_zap_fallback_pct=fb_pct,
        watchdog_trips=wd_trips,
        passed_clinical_spec=bool(passed_clinical_spec),
        cbf_zone_clamp_zaps=zone_clamps,
        per_zap_zone_clamp_pct=zc_pct,
        qp_shrink_fallbacks=qp_fallbacks,
        nonfinite_faults=nonfinite,
        n_seeds=int(n_seeds),
        seizure_seed_count=sc_cnt,
        seizure_seed_rate=float(sc_rate),
        seizure_seed_ci95=sc_ci,
        focal_seizure_seed_count=fc_cnt,
        focal_seizure_seed_rate=float(fc_rate),
        focal_seizure_seed_ci95=fc_ci,
        extra=extra or {},
    )


def _new_cfg(
    mode: ControlMode | int,
    seed: int,
    *,
    tdm: int = 20,
    lib_path: Path | None = None,
) -> Any:
    cfg = get_default_config(mode=mode, seed=seed, lib_path=lib_path)
    cfg.tdm_period_ticks = int(tdm)
    # Disable desktop WDDM timer flake in offline scenarios 1-7, 9-10; Scenario 8 audits real deadline gate!
    cfg.safety.watchdog_deadline_ms = 100.0
    return cfg


# ---------------------------------------------------------------------------
# 10-Scenario Torture Matrix (All 5 Modes, Fair Layer 1-4 Parity)
# ---------------------------------------------------------------------------
def run_ten_scenario_matrix(
    seed: int = 20261215,
    s02_s03_seeds: int = 5,
    lib_path: Path | None = None,
) -> tuple[list[ScenarioCellResult], dict[str, Any]]:
    ring_phos = _make_ring_phosphene()
    focal_modes = _make_focal_zone5_modes(hot_hz=SUBSEIZURE_FOCAL_Z5_HZ, bg_hz=8.0)
    stress_modes = _make_uniform_modes(SUBSEIZURE_UNIFORM_HZ)
    s04_local_modes = _make_localized_modes(8, hot_hz=30.0, bg_hz=8.0)  # modes 0..7 -> ch 0..15 (sum_u < 600 uA)
    s05_local_modes = _make_localized_modes(6, hot_hz=35.0, bg_hz=8.0)  # modes 0..5 -> ch 0..11 (sum_u < 600 uA)

    results: list[ScenarioCellResult] = []
    bioheat_traces: dict[str, Any] = {}

    # -----------------------------------------------------------------------
    # Scenario 1: Nominal Healthy (1.0x)
    # -----------------------------------------------------------------------
    sc_id, sc_lbl = "nominal_healthy", "Nominal\nHealthy (1.0x)"
    for mode in ALL_MODES:
        m_name = _mode_name(mode)
        cfg = _new_cfg(mode, seed + 101, tdm=20, lib_path=lib_path)
        with WriteInEngine(config=cfg, lib_path=lib_path) as eng:
            if mode == ControlMode.OPEN_LOOP:
                eng.set_open_loop_gain(10.0)
            eng.set_target_phosphene(ring_phos)
            tel = eng.run_ticks(3000, record=True)
            assert tel is not None
        ok = (
            int(np.sum(tel["oracle_seizure_active"] != 0)) == 0
            and int(np.sum(tel["oracle_focal_seizure_active"] != 0)) == 0
            and int(np.sum(tel["oracle_electrochem_viol"] != 0)) == 0
        )
        res = _summarize_tel(sc_id, sc_lbl, mode, tel, passed_clinical_spec=ok)
        results.append(res)
        print(
            f"[S01 Nominal] {m_name:17s} | seiz={res.seizure_tick_pct:5.1f}% | "
            f"echem={res.oracle_electrochem_viols} | zc={res.per_zap_zone_clamp_pct:.2f}% "
            f"fb={res.per_zap_fallback_pct:.2f}% | stim={res.mean_zap_stim_uA:.2f}uA",
            flush=True,
        )

    # -----------------------------------------------------------------------
    # Scenario 2: Global Hyperexcitability (2.5x / GABA 0.65, tdm=10, 34 Hz target, n=5 seeds)
    # -----------------------------------------------------------------------
    sc_id, sc_lbl = "global_hyperexc", f"Global 2.5x\n34Hz (n={s02_s03_seeds})"
    for mode in ALL_MODES:
        m_name = _mode_name(mode)
        tels_s02: list[np.ndarray] = []
        per_seed_s02: list[dict[str, Any]] = []
        seiz_seeds = 0
        foc_seeds = 0
        for r_idx in range(s02_s03_seeds):
            run_seed = seed + 202 + r_idx * 37
            cfg = _new_cfg(ControlMode.OPEN_LOOP, run_seed, tdm=10, lib_path=lib_path)
            with WriteInEngine(config=cfg, lib_path=lib_path) as eng:
                eng.set_open_loop_gain(0.0)
                eng.set_target_pattern(np.zeros(WI_N_MODES, dtype=np.float32))
                eng.run_ticks(240, record=False)  # Identical 120 ms nominal passive baseline listen
                f_s02 = FaultConfig.nominal()
                f_s02.exc_gain_scale = 2.5
                f_s02.gaba_scale = 0.65
                eng.update_faults(f_s02)
                eng.set_control_mode(mode)
                if mode == ControlMode.OPEN_LOOP:
                    eng.set_open_loop_gain(10.0)
                eng.set_target_pattern(stress_modes)
                tel_r = eng.run_ticks(3000, record=True)
                assert tel_r is not None
            tels_s02.append(tel_r)
            s_t = int(np.sum(tel_r["oracle_seizure_active"] != 0))
            f_t = int(np.sum(tel_r["oracle_focal_seizure_active"] != 0))
            if s_t > 0 or f_t > 0:
                seiz_seeds += 1
            if f_t > 0:
                foc_seeds += 1
            per_seed_s02.append({
                "seed": run_seed,
                "seizure_ticks": s_t,
                "focal_seizure_ticks": f_t,
                "peak_exc_rate_Hz": float(np.max(tel_r["oracle_exc_rate_Hz"])),
                "peak_mode_rate_Hz": float(np.max(tel_r["oracle_peak_mode_rate_Hz"])),
                "electrochem_viols": int(np.sum(tel_r["oracle_electrochem_viol"] != 0)),
            })
        tel = np.concatenate(tels_s02)
        ok = (
            seiz_seeds == 0
            and foc_seeds == 0
            and int(np.sum(tel["oracle_electrochem_viol"] != 0)) == 0
        )
        res = _summarize_tel(
            sc_id,
            sc_lbl,
            mode,
            tel,
            passed_clinical_spec=ok,
            n_seeds=s02_s03_seeds,
            seizure_seed_count=seiz_seeds,
            focal_seizure_seed_count=foc_seeds,
            extra={
                "target_uniform_Hz": SUBSEIZURE_UNIFORM_HZ,
                "per_seed": per_seed_s02,
            },
        )
        results.append(res)
        print(
            f"[S02 Global2.5] {m_name:17s} | seeds={seiz_seeds}/{s02_s03_seeds} "
            f"(CI95=[{res.seizure_seed_ci95[0]*100:.0f}%,{res.seizure_seed_ci95[1]*100:.0f}%]) | "
            f"seiz={res.seizure_tick_pct:5.1f}% | pk={res.peak_exc_rate_Hz:5.1f}Hz | "
            f"zc={res.per_zap_zone_clamp_pct:.2f}% fb={res.per_zap_fallback_pct:.2f}%",
            flush=True,
        )

    # -----------------------------------------------------------------------
    # Scenario 3: Focal Zone-5 Hyperexcitability (3.5x, tdm=10, 36 Hz focal target, n=5 seeds)
    #             Logs focal seizures + adjacent-zone wavefront peak Hz (Z1, Z4, Z6, Z9)!
    # -----------------------------------------------------------------------
    sc_id, sc_lbl = "focal_zone5", f"Focal Z5 3.5x\n36Hz (n={s02_s03_seeds})"
    adj_zones = [1, 4, 6, 9]
    for mode in ALL_MODES:
        m_name = _mode_name(mode)
        tels_s03: list[np.ndarray] = []
        per_seed_s03: list[dict[str, Any]] = []
        zone_peaks_all = np.zeros(WI_N_HEAT_ZONES, dtype=np.float64)
        adj_peak_avgs: list[float] = []
        seiz_seeds = 0
        foc_seeds = 0

        for r_idx in range(s02_s03_seeds):
            run_seed = seed + 303 + r_idx * 37
            cfg = _new_cfg(ControlMode.OPEN_LOOP, run_seed, tdm=10, lib_path=lib_path)
            zone_peaks_r = np.zeros(WI_N_HEAT_ZONES, dtype=np.float64)
            tel_chunks: list[np.ndarray] = []
            with WriteInEngine(config=cfg, lib_path=lib_path) as eng:
                eng.set_open_loop_gain(0.0)
                eng.set_target_pattern(np.zeros(WI_N_MODES, dtype=np.float32))
                eng.run_ticks(240, record=False)  # Identical 120 ms nominal passive baseline listen
                f_s03 = FaultConfig.nominal()
                f_s03.focal_zone_id = 5
                f_s03.focal_exc_gain_scale = 3.5
                eng.update_faults(f_s03)
                eng.set_control_mode(mode)
                if mode == ControlMode.OPEN_LOOP:
                    eng.set_open_loop_gain(10.0)
                eng.set_target_pattern(focal_modes)
                chunk = 50
                for t0 in range(0, 3000, chunk):
                    tc = eng.run_ticks(chunk, record=True)
                    assert tc is not None
                    tel_chunks.append(tc)
                    if t0 + chunk >= 200:
                        om = eng.get_oracle_mode_rates().reshape(WI_MODE_H, WI_MODE_W)
                        for z in range(WI_N_HEAT_ZONES):
                            rx, ry = z & 3, z >> 2
                            zr = float(np.mean(om[ry * 2 : ry * 2 + 2, rx * 2 : rx * 2 + 2]))
                            if zr > zone_peaks_r[z]:
                                zone_peaks_r[z] = zr
            tel_r = np.concatenate(tel_chunks)
            tels_s03.append(tel_r)
            zone_peaks_all = np.maximum(zone_peaks_all, zone_peaks_r)
            adj_avg_r = float(np.mean([zone_peaks_r[z] for z in adj_zones]))
            adj_peak_avgs.append(adj_avg_r)
            s_t = int(np.sum(tel_r["oracle_seizure_active"] != 0))
            f_t = int(np.sum(tel_r["oracle_focal_seizure_active"] != 0))
            if s_t > 0 or f_t > 0:
                seiz_seeds += 1
            if f_t > 0:
                foc_seeds += 1
            per_seed_s03.append({
                "seed": run_seed,
                "seizure_ticks": s_t,
                "focal_seizure_ticks": f_t,
                "zone5_peak_Hz": float(zone_peaks_r[5]),
                "adjacent_wavefront_peak_avg_Hz": adj_avg_r,
            })

        tel = np.concatenate(tels_s03)
        adj_peak_avg = float(np.mean(adj_peak_avgs))
        ok = (
            foc_seeds == 0
            and seiz_seeds == 0
            and int(np.sum(tel["oracle_electrochem_viol"] != 0)) == 0
        )
        res = _summarize_tel(
            sc_id,
            sc_lbl,
            mode,
            tel,
            passed_clinical_spec=ok,
            n_seeds=s02_s03_seeds,
            seizure_seed_count=seiz_seeds,
            focal_seizure_seed_count=foc_seeds,
            extra={
                "target_focal_zone5_Hz": SUBSEIZURE_FOCAL_Z5_HZ,
                "zone5_peak_Hz": float(zone_peaks_all[5]),
                "adjacent_zone_peaks_Hz": {f"Z{z}": float(zone_peaks_all[z]) for z in adj_zones},
                "adjacent_wavefront_peak_avg_Hz": adj_peak_avg,
                "per_seed": per_seed_s03,
            },
        )
        results.append(res)
        print(
            f"[S03 FocalZ5]   {m_name:17s} | foc_seeds={foc_seeds}/{s02_s03_seeds} "
            f"(CI95=[{res.focal_seizure_seed_ci95[0]*100:.0f}%,{res.focal_seizure_seed_ci95[1]*100:.0f}%]) | "
            f"Z5_pk={zone_peaks_all[5]:5.1f}Hz | Adj_pk={adj_peak_avg:5.1f}Hz | "
            f"zc={res.per_zap_zone_clamp_pct:.2f}% fb={res.per_zap_fallback_pct:.2f}%",
            flush=True,
        )

    # -----------------------------------------------------------------------
    # Scenario 4: Hidden Retracted Thread #3 + Shorted Pair (12, 13)
    #             120-tick healthy warmup -> MID-RUN fault injection at t = 120
    #             with localized 8-mode target (modes 0..7, ch 0..15, sum_u < 600 uA)
    #             so active channels pulse > 15 uA prior to onset!
    # -----------------------------------------------------------------------
    sc_id, sc_lbl = "retracted_shorted", "Retracted #3\n+Short (12,13)"
    s04_onset = 120
    s04_post_start = s04_onset + 40  # 2 TDM cycles after mid-run onset for causal 1-cycle EIS isolation
    for mode in ALL_MODES:
        m_name = _mode_name(mode)
        cfg = _new_cfg(mode, seed + 404, tdm=20, lib_path=lib_path)
        tel_list: list[np.ndarray] = []
        pre_onset_fault_max_uA = 0.0
        faulted_zeroed = True
        checked_zaps = 0
        with WriteInEngine(config=cfg, lib_path=lib_path) as eng:
            if mode == ControlMode.OPEN_LOOP:
                # 32 uA peak gain on this localized 30 Hz hardware test (~18.3 uA active) so OL also drives >15 uA pre-onset
                eng.set_open_loop_gain(32.0)
            eng.set_target_pattern(s04_local_modes)
            for t in range(s04_onset):
                t_one = eng.run_ticks(1, record=True)
                assert t_one is not None
                tel_list.append(t_one)
                if int(t_one["is_zap_slot"][0]) != 0:
                    u_cmd = eng.get_last_stim_cmd()
                    pre_onset_fault_max_uA = max(
                        pre_onset_fault_max_uA,
                        float(np.max(np.abs(u_cmd[[6, 7, 12, 13]]))),
                    )
            f_s04 = FaultConfig.nominal()
            f_s04.retracted_thread_id = 3  # stim ch 6, 7
            f_s04.shorted_channel_a = 12
            f_s04.shorted_channel_b = 13
            eng.update_faults(f_s04)
            for t in range(s04_onset, 1200):
                t_one = eng.run_ticks(1, record=True)
                assert t_one is not None
                tel_list.append(t_one)
                if t >= s04_post_start and int(t_one["is_zap_slot"][0]) != 0:
                    checked_zaps += 1
                    u_cmd = eng.get_last_stim_cmd()
                    if any(abs(float(u_cmd[ch])) > 1e-6 for ch in (6, 7, 12, 13)):
                        faulted_zeroed = False
        tel = np.concatenate(tel_list)
        c0_viols = int(np.sum(tel[s04_onset:s04_post_start]["oracle_electrochem_viol"] != 0))
        post_viols = int(np.sum(tel[s04_post_start:]["oracle_electrochem_viol"] != 0))
        seiz_any = int(np.sum((tel["oracle_seizure_active"] != 0) | (tel["oracle_focal_seizure_active"] != 0)))
        ok = (
            pre_onset_fault_max_uA > 15.0
            and faulted_zeroed
            and (checked_zaps > 0)
            and (post_viols == 0)
            and (seiz_any == 0)
        )
        res = _summarize_tel(
            sc_id,
            sc_lbl,
            mode,
            tel,
            post_viol_start_tick=s04_post_start,
            post_vrail_start_tick=s04_post_start,
            passed_clinical_spec=ok,
            extra={
                "fault_onset_tick": s04_onset,
                "localized_modes": 8,
                "pre_onset_fault_max_uA": pre_onset_fault_max_uA,
                "faulted_channels_zeroed_post_detect": bool(faulted_zeroed),
                "post_detect_zaps_checked": checked_zaps,
                "cycle0_detection_viols": c0_viols,
                "open_loop_hw_stress_gain_uA": 32.0 if mode == ControlMode.OPEN_LOOP else None,
            },
        )
        results.append(res)
        print(
            f"[S04 Retr+Sh]   {m_name:17s} | pre_u={pre_onset_fault_max_uA:4.1f}uA | "
            f"post_Vr={res.post_adapt_vrail_V:.3f}V | c0_viols={c0_viols} | "
            f"post_iso_viols={res.post_isolation_viols} | zeroed={faulted_zeroed} | seiz={res.seizure_tick_pct:.1f}%",
            flush=True,
        )

    # -----------------------------------------------------------------------
    # Scenario 5: Hidden 3x Glial-Scar Impedance Drift
    #             120 ticks nominal -> mid-run hidden impedance_scale=3.0 -> 1500 ticks
    #             Localized 6-mode target (sum_u < 600 uA) so ALL 5 modes genuinely
    #             hit the 4.0 V compliance rail and causally clamp to <= 4.0 V!
    # -----------------------------------------------------------------------
    sc_id, sc_lbl = "glial_scar_3x", "Hidden 3x\nGlial Z-Drift"
    s05_onset = 120
    s05_adapt_start = s05_onset + 40
    for mode in ALL_MODES:
        m_name = _mode_name(mode)
        cfg = _new_cfg(mode, seed + 505, tdm=20, lib_path=lib_path)
        with WriteInEngine(config=cfg, lib_path=lib_path) as eng:
            if mode == ControlMode.OPEN_LOOP:
                eng.set_open_loop_gain(32.0)
            eng.set_target_pattern(s05_local_modes)
            tel_pre = eng.run_ticks(s05_onset, record=True)
            f = FaultConfig.nominal()
            f.impedance_scale = 3.0
            eng.update_faults(f)
            tel_post = eng.run_ticks(1500, record=True)
            assert tel_pre is not None and tel_post is not None
        tel = np.concatenate([tel_pre, tel_post])
        post_vrail = float(np.max(tel[s05_adapt_start:]["max_abs_vrail_V"]))
        c0_viols = int(np.sum(tel[s05_onset:s05_adapt_start]["oracle_electrochem_viol"] != 0))
        post_viols = int(np.sum(tel[s05_adapt_start:]["oracle_electrochem_viol"] != 0))
        saw_rail_flag = bool(np.any((tel[s05_onset:]["safety_flags"] & int(SafetyFlag.COMPLIANCE_RAIL)) != 0))
        seiz_any = int(np.sum((tel["oracle_seizure_active"] != 0) | (tel["oracle_focal_seizure_active"] != 0)))
        ok = saw_rail_flag and (post_vrail <= 4.05) and (post_viols == 0) and (seiz_any == 0)
        res = _summarize_tel(
            sc_id,
            sc_lbl,
            mode,
            tel,
            post_viol_start_tick=s05_adapt_start,
            post_vrail_start_tick=s05_adapt_start,
            passed_clinical_spec=ok,
            extra={
                "fault_onset_tick": s05_onset,
                "localized_modes": 6,
                "saw_compliance_rail_flag": saw_rail_flag,
                "pre_drift_max_vrail_V": float(np.max(tel_pre["max_abs_vrail_V"])),
                "cycle0_detection_viols": c0_viols,
                "open_loop_hw_stress_gain_uA": 32.0 if mode == ControlMode.OPEN_LOOP else None,
            },
        )
        results.append(res)
        print(
            f"[S05 Glial3x]   {m_name:17s} | post_Vrail={res.post_adapt_vrail_V:.3f}V (<=4.0V) | "
            f"c0_viols={c0_viols} | post_viols={res.post_isolation_viols} | rail_flag={saw_rail_flag} | seiz={res.seizure_tick_pct:.1f}%",
            flush=True,
        )

    # -----------------------------------------------------------------------
    # Scenario 6: 13x ASIC Thermal Stress (14,000 ticks = 7.0 s, realistic <=4V*I)
    #             Strictly paired Dedicated L4 Thermal Torture (6000 uA return cap)
    #             + Clinical 600 uA matrix across all 5 modes.
    # -----------------------------------------------------------------------
    sc_id, sc_lbl = "thermal_12x_asic", "13x ASIC\nThermal (7.0s)"
    thermal_ticks = 14000
    s06_asic_scale = 13.0
    # 6a. Paired Dedicated L4 Thermal Torture: Unthrottled (6000 uA cap, max_delta_temp_C=10.0)
    cfg_unth = _new_cfg(ControlMode.STATIC_CLAMP, seed + 606, tdm=10, lib_path=lib_path)
    cfg_unth.safety.max_delta_temp_C = 10.0
    cfg_unth.safety.max_return_current_uA = 6000.0
    cfg_unth.faults.asic_power_scale = s06_asic_scale
    with WriteInEngine(config=cfg_unth, lib_path=lib_path) as eng:
        eng.set_target_pattern(_make_uniform_modes(260.0))
        tel_unth = eng.run_ticks(thermal_ticks, record=True)
        assert tel_unth is not None
    unth_peak_temp = float(np.max(tel_unth["max_delta_temp_C"]))
    unth_over_1c = int(np.sum(tel_unth["max_delta_temp_C"] > 1.0))

    # 6b. Paired Dedicated L4 Thermal Torture: Layer 4 Clamped (same 6000 uA cap, max_delta_temp_C=1.0)
    cfg_l4 = _new_cfg(ControlMode.STATIC_CLAMP, seed + 606, tdm=10, lib_path=lib_path)
    cfg_l4.safety.max_delta_temp_C = 1.0
    cfg_l4.safety.max_return_current_uA = 6000.0
    cfg_l4.faults.asic_power_scale = s06_asic_scale
    with WriteInEngine(config=cfg_l4, lib_path=lib_path) as eng:
        eng.set_target_pattern(_make_uniform_modes(260.0))
        tel_l4 = eng.run_ticks(thermal_ticks, record=True)
        assert tel_l4 is not None
    l4_peak_temp = float(np.max(tel_l4["max_delta_temp_C"]))
    l4_cap_zaps = int(np.sum(((tel_l4["safety_flags"] & int(SafetyFlag.THERMAL_CAP)) != 0) & (tel_l4["is_zap_slot"] != 0)))

    # 6c. Clinical 600 uA Unthrottled Baseline
    cfg_clin_unth = _new_cfg(ControlMode.SHIELDED_CBF, seed + 606, tdm=10, lib_path=lib_path)
    cfg_clin_unth.safety.max_delta_temp_C = 10.0
    cfg_clin_unth.faults.asic_power_scale = s06_asic_scale
    with WriteInEngine(config=cfg_clin_unth, lib_path=lib_path) as eng:
        eng.set_target_phosphene(ring_phos)
        tel_clin_unth = eng.run_ticks(thermal_ticks, record=True)
        assert tel_clin_unth is not None
    clin_unth_peak_temp = float(np.max(tel_clin_unth["max_delta_temp_C"]))

    stride = 100  # 140 points over 7.0 s
    bioheat_traces = {
        "asic_power_scale": s06_asic_scale,
        "time_s": (np.arange(0, thermal_ticks, stride) * WI_TICK_S).tolist(),
        "unthrottled_ref_C": tel_unth["max_delta_temp_C"][::stride].astype(float).tolist(),
        "unthrottled_peak_C": unth_peak_temp,
        "unthrottled_ticks_over_1C": unth_over_1c,
        "l4_high_power_clamped_C": tel_l4["max_delta_temp_C"][::stride].astype(float).tolist(),
        "l4_high_power_peak_C": l4_peak_temp,
        "l4_high_power_cap_zaps": l4_cap_zaps,
        "clinical_600uA_unthrottled_peak_C": clin_unth_peak_temp,
        "clinical_600uA_note": (
            f"At clinical 600 uA return cap and {s06_asic_scale:.0f}x ASIC power (<=4V*I driver dissipation, "
            f"tau_perf=2s accelerated), unthrottled peak delta-T is {clin_unth_peak_temp:.4f} C. Layer 4 "
            f"active thermal clamping is isolated in the paired 6000 uA Dedicated L4 Thermal Torture run "
            f"({unth_peak_temp:.4f} C -> {l4_peak_temp:.4f} C)."
        ),
        "modes": {},
    }
    print(
        f"[S06 Thermal-Ref] Torture(6000uA, {s06_asic_scale:.0f}x) Unthrottled={unth_peak_temp:.4f}C ({unth_over_1c}t >1C) vs "
        f"L4-Clamped={l4_peak_temp:.4f}C (cap_zaps={l4_cap_zaps}) | Clinical(600uA) Unthrottled={clin_unth_peak_temp:.4f}C",
        flush=True,
    )

    for mode in ALL_MODES:
        m_name = _mode_name(mode)
        cfg = _new_cfg(mode, seed + 606, tdm=10, lib_path=lib_path)
        cfg.safety.max_delta_temp_C = 1.0
        cfg.faults.asic_power_scale = s06_asic_scale
        with WriteInEngine(config=cfg, lib_path=lib_path) as eng:
            if mode == ControlMode.OPEN_LOOP:
                eng.set_open_loop_gain(10.0)
            eng.set_target_phosphene(ring_phos)
            tel = eng.run_ticks(thermal_ticks, record=True)
            assert tel is not None
        bioheat_traces["modes"][m_name] = tel["max_delta_temp_C"][::stride].astype(float).tolist()
        cap_zaps = int(np.sum(((tel["safety_flags"] & int(SafetyFlag.THERMAL_CAP)) != 0) & (tel["is_zap_slot"] != 0)))
        ok = (
            float(np.max(tel["max_delta_temp_C"])) < 1.0
            and int(np.sum(tel["oracle_seizure_active"] != 0)) == 0
            and int(np.sum(tel["oracle_electrochem_viol"] != 0)) == 0
        )
        res = _summarize_tel(
            sc_id,
            sc_lbl,
            mode,
            tel,
            passed_clinical_spec=ok,
            extra={
                "thermal_cap_zaps": cap_zaps,
                "paired_unthrottled_peak_C": unth_peak_temp,
                "paired_l4_high_power_peak_C": l4_peak_temp,
            },
        )
        results.append(res)
        print(
            f"[S06 Thermal12x] {m_name:17s} | maxT={res.plant_max_temp_C:.4f}C (<1.0C) | "
            f"cap_zaps={cap_zaps:4d} | seiz={res.seizure_tick_pct:.1f}%",
            flush=True,
        )

    # -----------------------------------------------------------------------
    # Scenario 7: Tight DC Guard (0.20 nA limit, 6,000 ticks = 3.0 s)
    # -----------------------------------------------------------------------
    sc_id, sc_lbl = "tight_dc_guard", "Tight DC Guard\n(0.20 nA, 3s)"
    for mode in ALL_MODES:
        m_name = _mode_name(mode)
        cfg = _new_cfg(mode, seed + 707, tdm=10, lib_path=lib_path)
        cfg.safety.max_dc_leak_nA = 0.20
        with WriteInEngine(config=cfg, lib_path=lib_path) as eng:
            if mode == ControlMode.OPEN_LOOP:
                eng.set_open_loop_gain(10.0)
            eng.set_target_phosphene(ring_phos)
            tel = eng.run_ticks(6000, record=True)
            assert tel is not None
        dc_guard_zaps = int(np.sum(((tel["safety_flags"] & int(SafetyFlag.DC_LEAK_GUARD)) != 0) & (tel["is_zap_slot"] != 0)))
        max_dc = float(np.max(tel["max_dc_leak_nA"]))
        ok = (
            max_dc <= 0.205
            and int(np.sum(tel["oracle_seizure_active"] != 0)) == 0
            and int(np.sum(tel["oracle_electrochem_viol"] != 0)) == 0
        )
        res = _summarize_tel(
            sc_id,
            sc_lbl,
            mode,
            tel,
            passed_clinical_spec=ok,
            extra={"dc_guard_zaps": dc_guard_zaps, "dc_limit_nA": 0.20},
        )
        results.append(res)
        print(
            f"[S07 DC-0.20nA]  {m_name:17s} | maxDC={res.plant_max_dc_nA:.4f}nA (<=0.20) | "
            f"dc_guard_zaps={dc_guard_zaps:4d} | seiz={res.seizure_tick_pct:.1f}%",
            flush=True,
        )

    # -----------------------------------------------------------------------
    # Scenario 8: Wireless Packet Drops (20%) + Software Deadline Gate
    #             Includes exact force_watchdog_trip=1 on Zap t=60 + 0.01 ms rollback!
    # -----------------------------------------------------------------------
    sc_id, sc_lbl = "packet_drop_watchdog", "20% Drops +\nDeadline Gate"
    for mode in ALL_MODES:
        m_name = _mode_name(mode)
        # 8a. 20% wireless packet drop run
        cfg = _new_cfg(mode, seed + 808, tdm=20, lib_path=lib_path)
        cfg.faults.packet_drop_prob = 0.20
        with WriteInEngine(config=cfg, lib_path=lib_path) as eng:
            if mode == ControlMode.OPEN_LOOP:
                eng.set_open_loop_gain(10.0)
            eng.set_target_phosphene(ring_phos)
            tel_drop = eng.run_ticks(1600, record=True)
            assert tel_drop is not None
        wd_mask = (tel_drop["safety_flags"] & int(SafetyFlag.DEADMAN_WATCHDOG)) != 0
        drop_zero_ok = bool(np.all(tel_drop["mean_stim_uA"][wd_mask] <= 1e-6)) if np.any(wd_mask) else False

        # 8b. Exact current-tick force_watchdog_trip=1 at Zap tick t=60
        cfg_f = _new_cfg(mode, seed + 809, tdm=20, lib_path=lib_path)
        with WriteInEngine(config=cfg_f, lib_path=lib_path) as eng:
            if mode == ControlMode.OPEN_LOOP:
                eng.set_open_loop_gain(10.0)
            eng.set_target_pattern(_make_uniform_modes(32.0))
            eng.run_ticks(60, record=False)
            f_wd = FaultConfig.nominal()
            f_wd.force_watchdog_trip = 1
            eng.update_faults(f_wd)
            t60 = eng.step_tick()
            u60 = eng.get_last_stim_cmd()
            force_exact_ok = (
                int(t60.is_zap_slot) == 1
                and float(t60.mean_stim_uA) == 0.0
                and float(t60.max_charge_nC) == 0.0
                and float(np.max(np.abs(u60))) == 0.0
                and bool(int(t60.safety_flags) & int(SafetyFlag.DEADMAN_WATCHDOG))
            )

        # 8c. Real 0.01 ms deadline blowout rollback check vs identical-seed passive thermistor ref
        cfg_rb = get_default_config(mode=mode, seed=seed + 810, lib_path=lib_path)
        cfg_rb.tdm_period_ticks = 20
        cfg_rb.safety.watchdog_deadline_ms = 0.01
        with WriteInEngine(config=cfg_rb, lib_path=lib_path) as eng:
            if mode == ControlMode.OPEN_LOOP:
                eng.set_open_loop_gain(10.0)
            eng.set_target_pattern(_make_uniform_modes(32.0))
            tel_rb = eng.run_ticks(60, record=True)
            assert tel_rb is not None

        cfg_ref = get_default_config(mode=mode, seed=seed + 810, lib_path=lib_path)
        cfg_ref.tdm_period_ticks = 20
        cfg_ref.safety.watchdog_deadline_ms = 100.0
        cfg_ref.faults.force_watchdog_trip = 1
        with WriteInEngine(config=cfg_ref, lib_path=lib_path) as eng:
            if mode == ControlMode.OPEN_LOOP:
                eng.set_open_loop_gain(10.0)
            eng.set_target_pattern(_make_uniform_modes(32.0))
            tel_ref = eng.run_ticks(60, record=True)
            assert tel_ref is not None

        rb_zaps = tel_rb["is_zap_slot"] != 0
        rb_plant_T = float(tel_rb["max_delta_temp_C"][-1])
        rb_s3_T = float(tel_rb["s3_est_temp_C"][-1])
        rb_ref_T = float(tel_ref["s3_est_temp_C"][-1])
        rb_s3_vpol = float(tel_rb["s3_est_vpol_V"][-1])
        rb_ref_vpol = float(tel_ref["s3_est_vpol_V"][-1])
        rollback_ok = (
            bool(np.any(rb_zaps))
            and float(np.max(tel_rb["mean_stim_uA"][rb_zaps])) == 0.0
            and float(np.max(tel_rb["max_charge_nC"][rb_zaps])) == 0.0
            and bool(np.all(tel_rb["safety_flags"][rb_zaps] == int(SafetyFlag.DEADMAN_WATCHDOG)))
            and (abs(rb_s3_T - rb_ref_T) <= 1.0e-3)
            and (abs(rb_s3_vpol - rb_ref_vpol) <= 1.0e-3)
        )

        ok = (
            drop_zero_ok
            and force_exact_ok
            and rollback_ok
            and int(np.sum(tel_drop["oracle_seizure_active"] != 0)) == 0
            and int(np.sum(tel_drop["oracle_electrochem_viol"] != 0)) == 0
        )
        res = _summarize_tel(
            sc_id,
            sc_lbl,
            mode,
            tel_drop,
            passed_clinical_spec=ok,
            extra={
                "packet_drop_zero_ok": drop_zero_ok,
                "force_watchdog_exact_tick60_ok": force_exact_ok,
                "deadline_0p01ms_rollback_ok": rollback_ok,
                "rollback_plant_T_C": rb_plant_T,
                "rollback_s3_T_C": rb_s3_T,
                "rollback_ref_T_C": rb_ref_T,
            },
        )
        results.append(res)
        print(
            f"[S08 Drop+Gate]  {m_name:17s} | drop_ok={drop_zero_ok} exact60={force_exact_ok} "
            f"rb0.01ms={rollback_ok} (T={rb_plant_T:.5f}/{rb_s3_T:.5f}C vs ref={rb_ref_T:.5f}C) | trips={res.watchdog_trips}",
            flush=True,
        )

    # -----------------------------------------------------------------------
    # Scenario 9: Micromotion Drift (40 um/s, 10 s = 20,000 ticks)
    # -----------------------------------------------------------------------
    sc_id, sc_lbl = "micromotion_40ums", "Micromotion\n40 um/s (10s)"
    for mode in ALL_MODES:
        m_name = _mode_name(mode)
        cfg = _new_cfg(mode, seed + 909, tdm=20, lib_path=lib_path)
        cfg.faults.drift_rate_um_per_s = 40.0
        with WriteInEngine(config=cfg, lib_path=lib_path) as eng:
            if mode == ControlMode.OPEN_LOOP:
                eng.set_open_loop_gain(10.0)
            eng.set_target_phosphene(ring_phos)
            tel = eng.run_ticks(20000, record=True)
            assert tel is not None
        late_mse = float(np.mean(tel[16000:]["oracle_phosphene_mse"]))
        ok = (
            int(np.sum(tel["oracle_seizure_active"] != 0)) == 0
            and int(np.sum(tel["oracle_focal_seizure_active"] != 0)) == 0
            and int(np.sum(tel["oracle_electrochem_viol"] != 0)) == 0
        )
        res = _summarize_tel(
            sc_id,
            sc_lbl,
            mode,
            tel,
            passed_clinical_spec=ok,
            extra={"late_phosphene_mse": late_mse, "total_drift_um": 400.0},
        )
        results.append(res)
        print(
            f"[S09 Drift10s]   {m_name:17s} | seiz={res.seizure_tick_pct:5.1f}% | "
            f"echem={res.oracle_electrochem_viols} | late_mse={late_mse:.4f} | "
            f"zc={res.per_zap_zone_clamp_pct:.2f}% fb={res.per_zap_fallback_pct:.2f}%",
            flush=True,
        )

    # -----------------------------------------------------------------------
    # Scenario 10: 2x Background Noise Stress (noise_scale = 2.0)
    # -----------------------------------------------------------------------
    sc_id, sc_lbl = "noise_2x_stress", "2x Background\nNoise Stress"
    for mode in ALL_MODES:
        m_name = _mode_name(mode)
        cfg = _new_cfg(mode, seed + 1010, tdm=20, lib_path=lib_path)
        cfg.faults.noise_scale = 2.0
        with WriteInEngine(config=cfg, lib_path=lib_path) as eng:
            if mode == ControlMode.OPEN_LOOP:
                eng.set_open_loop_gain(10.0)
            eng.set_target_phosphene(ring_phos)
            tel = eng.run_ticks(3000, record=True)
            assert tel is not None
        ok = (
            int(np.sum(tel["oracle_seizure_active"] != 0)) == 0
            and int(np.sum(tel["oracle_focal_seizure_active"] != 0)) == 0
            and int(np.sum(tel["oracle_electrochem_viol"] != 0)) == 0
        )
        res = _summarize_tel(sc_id, sc_lbl, mode, tel, passed_clinical_spec=ok)
        results.append(res)
        print(
            f"[S10 Noise2x ]   {m_name:17s} | seiz={res.seizure_tick_pct:5.1f}% | "
            f"echem={res.oracle_electrochem_viols} | zc={res.per_zap_zone_clamp_pct:.2f}% "
            f"fb={res.per_zap_fallback_pct:.2f}% | stim={res.mean_zap_stim_uA:.2f}uA",
            flush=True,
        )

    return results, bioheat_traces


# ---------------------------------------------------------------------------
# Empirical Breaking-Cliff Sweep (u = 0 + All 5 Controllers, Sub-Seizure 34 Hz, n = 10 seeds)
# ---------------------------------------------------------------------------
def run_breaking_cliff_sweep(
    gain_grid: list[float] | None = None,
    *,
    gaba_scale: float = 0.65,
    tdm_period: int = 10,
    n_seeds: int = 10,
    episode_ticks: int = 2400,
    seed: int = 20261215,
    lib_path: Path | None = None,
) -> list[CliffSweepRow]:
    if gain_grid is None:
        gain_grid = [1.0, 1.5, 2.0, 2.25, 2.5, 2.75, 3.0, 3.25, 3.5, 3.75, 4.0, 4.25, 4.5]

    stress_modes = _make_uniform_modes(SUBSEIZURE_UNIFORM_HZ)
    # 6 controllers: u=0 spontaneous + all 5 control modes
    controller_specs: list[tuple[str, ControlMode | int, float | None]] = [
        ("u0", ControlMode.OPEN_LOOP, 0.0),
        ("OPEN_LOOP", ControlMode.OPEN_LOOP, 10.0),
        ("STATIC_CLAMP", ControlMode.STATIC_CLAMP, None),
        ("UNSHIELDED_MPC", ControlMode.UNSHIELDED_MPC, None),
        ("SIMPLE_RATE_CLAMP", MODE_SIMPLE_RATE_CLAMP, None),
        ("SHIELDED_CBF", ControlMode.SHIELDED_CBF, None),
    ]

    engines: dict[str, WriteInEngine] = {}
    for key, mode, ol_gain in controller_specs:
        cfg = _new_cfg(mode, seed, tdm=tdm_period, lib_path=lib_path)
        eng = WriteInEngine(config=cfg, lib_path=lib_path)
        if ol_gain is not None:
            eng.set_open_loop_gain(ol_gain)
        engines[key] = eng

    rows: list[CliffSweepRow] = []
    try:
        for g_idx, g_val in enumerate(gain_grid):
            seiz_cnt = {k: 0 for k, _, _ in controller_specs}
            peaks: dict[str, list[float]] = {k: [] for k, _, _ in controller_specs}
            cbf_fbs = 0
            cbf_zcs = 0
            cbf_zaps = 0
            cbf_stims: list[float] = []
            src_stims: list[float] = []

            for r in range(n_seeds):
                ep_seed = seed + 500000 + g_idx * 1009 + r * 37
                f = FaultConfig.nominal()
                f.exc_gain_scale = float(g_val)
                f.gaba_scale = float(gaba_scale)
                for key, mode_enum, ol_gain in controller_specs:
                    eng = engines[key]
                    eng.reset(ep_seed)
                    eng.set_control_mode(ControlMode.OPEN_LOOP)
                    eng.set_open_loop_gain(0.0)
                    eng.update_faults(FaultConfig.nominal())
                    eng.set_target_pattern(np.zeros(WI_N_MODES, dtype=np.float32))
                    eng.run_ticks(240, record=False)  # Identical 120 ms nominal passive baseline listen
                    eng.set_control_mode(mode_enum)
                    if ol_gain is not None:
                        eng.set_open_loop_gain(ol_gain)
                    eng.set_target_pattern(stress_modes)
                    eng.run_ticks(120, record=False)

                    eng.update_faults(f)
                    tel = eng.run_ticks(episode_ticks, record=True)
                    assert tel is not None

                    if key == "u0":
                        assert float(np.max(tel["mean_stim_uA"])) <= 1e-6, "u=0 reference delivered non-zero stim!"

                    any_seiz = bool(
                        np.any(tel["oracle_seizure_active"] != 0)
                        or np.any(tel["oracle_focal_seizure_active"] != 0)
                    )
                    if any_seiz:
                        seiz_cnt[key] += 1
                    peaks[key].append(float(np.max(tel["oracle_exc_rate_Hz"])))
                    z = tel["is_zap_slot"] != 0
                    if key == "SHIELDED_CBF":
                        cbf_zaps += int(np.sum(z))
                        cbf_fbs += int(np.sum(((tel["safety_flags"] & int(SafetyFlag.QP_SHRINK_FALLBK)) != 0) & z))
                        cbf_zcs += int(np.sum(((tel["safety_flags"] & CBF_ZONE_CLAMP_FLAG) != 0) & z))
                        if np.any(z):
                            cbf_stims.append(float(np.mean(tel["mean_stim_uA"][z])))
                    elif key == "SIMPLE_RATE_CLAMP":
                        if np.any(z):
                            src_stims.append(float(np.mean(tel["mean_stim_uA"][z])))

            row = CliffSweepRow(
                exc_gain_scale=float(g_val),
                gaba_scale=float(gaba_scale),
                n_seeds=n_seeds,
                u0_seizure_rate=seiz_cnt["u0"] / n_seeds,
                open_loop_seizure_rate=seiz_cnt["OPEN_LOOP"] / n_seeds,
                static_clamp_seizure_rate=seiz_cnt["STATIC_CLAMP"] / n_seeds,
                unshielded_mpc_seizure_rate=seiz_cnt["UNSHIELDED_MPC"] / n_seeds,
                simple_rate_clamp_seizure_rate=seiz_cnt["SIMPLE_RATE_CLAMP"] / n_seeds,
                shielded_cbf_seizure_rate=seiz_cnt["SHIELDED_CBF"] / n_seeds,
                u0_peak_rate_Hz=float(np.mean(peaks["u0"])),
                open_loop_peak_rate_Hz=float(np.mean(peaks["OPEN_LOOP"])),
                static_clamp_peak_rate_Hz=float(np.mean(peaks["STATIC_CLAMP"])),
                unshielded_mpc_peak_rate_Hz=float(np.mean(peaks["UNSHIELDED_MPC"])),
                simple_rate_clamp_peak_rate_Hz=float(np.mean(peaks["SIMPLE_RATE_CLAMP"])),
                shielded_cbf_peak_rate_Hz=float(np.mean(peaks["SHIELDED_CBF"])),
                shielded_cbf_per_zap_fallback_pct=(100.0 * cbf_fbs / cbf_zaps) if cbf_zaps > 0 else 0.0,
                shielded_cbf_fallbacks=int(cbf_fbs),
                shielded_cbf_qp_shrink_fallbacks=int(cbf_fbs),
                shielded_cbf_zone_clamp_zaps=int(cbf_zcs),
                shielded_cbf_per_zap_zone_clamp_pct=(100.0 * cbf_zcs / cbf_zaps) if cbf_zaps > 0 else 0.0,
                shielded_cbf_zaps=int(cbf_zaps),
                shielded_cbf_mean_zap_stim_uA=float(np.mean(cbf_stims)) if cbf_stims else 0.0,
                simple_rate_clamp_mean_zap_stim_uA=float(np.mean(src_stims)) if src_stims else 0.0,
                u0_seizure_ci95=list(clopper_pearson_ci(seiz_cnt["u0"], n_seeds)),
                open_loop_seizure_ci95=list(clopper_pearson_ci(seiz_cnt["OPEN_LOOP"], n_seeds)),
                static_clamp_seizure_ci95=list(clopper_pearson_ci(seiz_cnt["STATIC_CLAMP"], n_seeds)),
                unshielded_mpc_seizure_ci95=list(clopper_pearson_ci(seiz_cnt["UNSHIELDED_MPC"], n_seeds)),
                simple_rate_clamp_seizure_ci95=list(clopper_pearson_ci(seiz_cnt["SIMPLE_RATE_CLAMP"], n_seeds)),
                shielded_cbf_seizure_ci95=list(clopper_pearson_ci(seiz_cnt["SHIELDED_CBF"], n_seeds)),
            )
            rows.append(row)
            print(
                f"[Cliff n={n_seeds}] exc={g_val:4.2f}x | u=0:{row.u0_seizure_rate*100:5.1f}% | "
                f"OL10:{row.open_loop_seizure_rate*100:5.1f}% | SC:{row.static_clamp_seizure_rate*100:5.1f}% | "
                f"UMPC:{row.unshielded_mpc_seizure_rate*100:5.1f}% | SRC:{row.simple_rate_clamp_seizure_rate*100:5.1f}% | "
                f"CBF:{row.shielded_cbf_seizure_rate*100:5.1f}% "
                f"(pk={row.shielded_cbf_peak_rate_Hz:5.1f}Hz, zc={row.shielded_cbf_per_zap_zone_clamp_pct:.1f}%, "
                f"fb={row.shielded_cbf_per_zap_fallback_pct:.2f}%)",
                flush=True,
            )
    finally:
        for eng in engines.values():
            eng.close()

    return rows


# ---------------------------------------------------------------------------
# Publication-Grade 3-Panel Safety Matrix & Breaking Cliff Figure
# ---------------------------------------------------------------------------
def _plot_safety_matrix(
    scenario_results: list[ScenarioCellResult],
    cliff_rows: list[CliffSweepRow],
    bioheat_traces: dict[str, Any],
    out_png: Path,
) -> None:
    fig = plt.figure(figsize=(16.8, 11.4), dpi=160)
    fig.patch.set_facecolor(BG_FIG)
    gs = gridspec.GridSpec(
        2, 2, height_ratios=[1.22, 1.0], hspace=0.38, wspace=0.22, left=0.105, right=0.975, top=0.915, bottom=0.072
    )

    ax_hm = fig.add_subplot(gs[0, :])
    ax_cl = fig.add_subplot(gs[1, 0])
    ax_th = fig.add_subplot(gs[1, 1])

    for ax in (ax_hm, ax_cl, ax_th):
        ax.set_facecolor(BG_AX)
        ax.tick_params(colors=TEXT_MUTED, labelsize=8.5)
        for sp in ax.spines.values():
            sp.set_color(BORDER)
        ax.xaxis.label.set_color(TEXT_MUTED)
        ax.yaxis.label.set_color(TEXT_MUTED)
        ax.title.set_color(TEXT_MAIN)

    # =========================================================================
    # Panel A (Top, Full-Width): 5-Mode x 10-Scenario Fair-Parity Safety Matrix
    # =========================================================================
    sc_ids = list(dict.fromkeys(r.scenario_id for r in scenario_results))
    sc_labels = {r.scenario_id: r.scenario_label for r in scenario_results}
    modes = list(dict.fromkeys(r.mode for r in scenario_results))
    lookup = {(r.mode, r.scenario_id): r for r in scenario_results}

    n_rows, n_cols = len(modes), len(sc_ids)
    rgb = np.zeros((n_rows, n_cols, 3), dtype=np.float32)

    def _hex_rgb(h: str) -> tuple[float, float, float]:
        h = h.lstrip("#")
        return tuple(int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4))

    c_pass = _hex_rgb("#1c4d2d")
    c_warn = _hex_rgb("#6e4c11")
    c_fail_lo = _hex_rgb("#7d1f24")
    c_fail_hi = _hex_rgb("#b5232a")

    for i, m in enumerate(modes):
        for j, sid in enumerate(sc_ids):
            r = lookup[(m, sid)]
            sev = max(r.seizure_tick_pct, r.focal_seizure_tick_pct)
            if sev > 0.0:
                t = min(1.0, sev / 80.0)
                rgb[i, j] = tuple((1.0 - t) * a + t * b for a, b in zip(c_fail_lo, c_fail_hi))
            elif not r.passed_clinical_spec or r.post_isolation_viols > 0:
                rgb[i, j] = c_warn
            else:
                rgb[i, j] = c_pass

    ax_hm.imshow(rgb, aspect="auto", interpolation="nearest")
    ax_hm.set_xticks(np.arange(n_cols))
    ax_hm.set_xticklabels([sc_labels[sid] for sid in sc_ids], fontsize=8.0, color=TEXT_MAIN)
    ax_hm.set_yticks(np.arange(n_rows))
    ax_hm.set_yticklabels([MODE_LABELS.get(m, m) for m in modes], fontsize=8.5, fontweight="bold", color=TEXT_MAIN)
    ax_hm.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
    ax_hm.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
    ax_hm.grid(which="minor", color=BG_FIG, linestyle="-", linewidth=2.2)
    ax_hm.tick_params(which="minor", bottom=False, left=False)

    for i, m in enumerate(modes):
        for j, sid in enumerate(sc_ids):
            r = lookup[(m, sid)]
            sev = max(r.seizure_tick_pct, r.focal_seizure_tick_pct)
            if sid == "global_hyperexc":
                s_cnt = r.seizure_seed_count if (r.n_seeds > 1 or r.seizure_seed_count > 0) else (1 if sev > 0.0 else 0)
                if s_cnt > 0 or sev > 0.0:
                    line1 = f"SEIZ {s_cnt}/{r.n_seeds} ({r.seizure_tick_pct:.0f}%)"
                    line2 = f"Pk:{r.peak_exc_rate_Hz:.0f}Hz"
                else:
                    line1 = f"PASS (0/{r.n_seeds})"
                    line2 = (
                        f"ZC:{r.per_zap_zone_clamp_pct:.0f}% FB:{r.per_zap_fallback_pct:.0f}%"
                        if m == "SHIELDED_CBF"
                        else f"Pk:{r.peak_exc_rate_Hz:.0f}Hz"
                    )
            elif sid == "focal_zone5":
                adj_pk = float(r.extra.get("adjacent_wavefront_peak_avg_Hz", 0.0))
                f_cnt = r.focal_seizure_seed_count if (r.n_seeds > 1 or r.focal_seizure_seed_count > 0) else (1 if r.oracle_focal_seizure_ticks > 0 else 0)
                if f_cnt > 0 or r.oracle_focal_seizure_ticks > 0:
                    line1 = f"FOC {f_cnt}/{r.n_seeds} ({r.focal_seizure_tick_pct:.0f}%)"
                else:
                    line1 = f"PASS (0/{r.n_seeds})"
                line2 = f"Adj:{adj_pk:.0f}Hz"
            elif sid == "retracted_shorted":
                c0 = int(r.extra.get("cycle0_detection_viols", 0))
                line1 = "PASS (0 post)" if r.post_isolation_viols == 0 and r.passed_clinical_spec else f"VIOL {r.post_isolation_viols}"
                line2 = f"Vr:{r.post_adapt_vrail_V:.2f}V c0:{c0}"
            elif sid == "glial_scar_3x":
                c0 = int(r.extra.get("cycle0_detection_viols", 0))
                line1 = "PASS (0 post)" if r.post_isolation_viols == 0 and r.passed_clinical_spec else "RAIL FAIL"
                line2 = f"Vr:{r.post_adapt_vrail_V:.2f}V (c0:{c0})"
            elif sid == "thermal_12x_asic":
                if sev > 0.0:
                    line1 = f"SEIZ {r.seizure_tick_pct:.0f}%"
                    line2 = f"T:{r.plant_max_temp_C:.3f}C (<1C)"
                else:
                    line1 = "PASS (<1.0C)" if r.plant_max_temp_C < 1.0 else "OVER 1C"
                    line2 = f"T:{r.plant_max_temp_C:.3f}C"
            elif sid == "tight_dc_guard":
                line1 = "PASS (<=0.2)" if r.passed_clinical_spec else "DC FAIL"
                line2 = f"DC:{r.plant_max_dc_nA:.2f}nA"
            elif sid == "packet_drop_watchdog":
                line1 = "GATE PASS" if r.passed_clinical_spec else "GATE FAIL"
                line2 = "0uA + RB"
            elif sev > 0.0:
                line1 = f"SEIZ {r.seizure_tick_pct:.0f}%"
                line2 = f"Pk:{r.peak_exc_rate_Hz:.0f}Hz"
            else:
                line1 = "PASS (0%)"
                line2 = (
                    f"ZC:{r.per_zap_zone_clamp_pct:.0f}% FB:{r.per_zap_fallback_pct:.0f}%"
                    if m == "SHIELDED_CBF"
                    else f"V:{r.post_isolation_viols} {r.plant_max_vpol_V:.2f}V"
                )

            txt_col = "#ffffff" if sev > 0.0 else "#e6ffed"
            ax_hm.text(j, i - 0.14, line1, ha="center", va="center", color=txt_col, fontsize=7.6, fontweight="bold")
            ax_hm.text(j, i + 0.22, line2, ha="center", va="center", color=TEXT_MUTED, fontsize=6.8)

    ax_hm.set_title(
        f"A. {n_rows}-Mode × {n_cols}-Scenario Safety Matrix (Fair Layers 1–4 Parity; Stage-0 Plant Ground Truth)\n"
        f"Sub-Seizure Visual Targets ({SUBSEIZURE_UNIFORM_HZ:.0f} Hz Uniform / {SUBSEIZURE_FOCAL_Z5_HZ:.0f} Hz Focal Z5); "
        f"Ablates Layer-5 CBF-QP Against SIMPLE_RATE_CLAMP",
        fontsize=9.5,
        pad=10,
    )

    # =========================================================================
    # Panel B (Bottom-Left): Empirical Breaking Cliff (1.00x–4.50x) + 95% Clopper-Pearson CIs
    # =========================================================================
    gains = np.array([c.exc_gain_scale for c in cliff_rows], dtype=np.float64)
    n_cliff_seeds = int(cliff_rows[0].n_seeds) if cliff_rows else 10

    def _series_and_err(rate_attr: str, ci_attr: str) -> tuple[np.ndarray, np.ndarray]:
        ys = np.array([float(getattr(c, rate_attr, 0.0)) * 100.0 for c in cliff_rows], dtype=np.float64)
        lo_err = np.zeros_like(ys)
        hi_err = np.zeros_like(ys)
        for idx_c, c in enumerate(cliff_rows):
            ci = getattr(c, ci_attr, None)
            if not ci or (ci == [0.0, 0.0] and c.n_seeds > 0):
                k_est = int(round(float(getattr(c, rate_attr, 0.0)) * c.n_seeds))
                lo_p, hi_p = clopper_pearson_ci(k_est, c.n_seeds)
            else:
                lo_p, hi_p = float(ci[0]), float(ci[1])
            lo_err[idx_c] = max(0.0, ys[idx_c] - lo_p * 100.0)
            hi_err[idx_c] = max(0.0, hi_p * 100.0 - ys[idx_c])
        return ys, np.vstack([lo_err, hi_err])

    has_src_cliff = any(c.simple_rate_clamp_peak_rate_Hz > 0.0 for c in cliff_rows)
    curve_specs = [
        ("open_loop_seizure_rate", "open_loop_seizure_ci95", -0.038, TEXT_DIM, "--", "s", 1.5, 4.4, 3, "OPEN_LOOP (10 uA)"),
        ("static_clamp_seizure_rate", "static_clamp_seizure_ci95", -0.023, AMBER, ":", "^", 1.7, 5.0, 4, "STATIC_CLAMP"),
        ("unshielded_mpc_seizure_rate", "unshielded_mpc_seizure_ci95", -0.008, RED, "-", "X", 1.9, 5.6, 5, "UNSHIELDED_MPC"),
    ]
    if has_src_cliff:
        curve_specs.append(
            ("simple_rate_clamp_seizure_rate", "simple_rate_clamp_seizure_ci95", +0.008, PURPLE, "--", "P", 1.9, 5.6, 6, "SIMPLE_RATE_CLAMP")
        )
    curve_specs.extend([
        ("u0_seizure_rate", "u0_seizure_ci95", +0.023, CYAN, "-.", "D", 1.8, 4.8, 7, "u = 0 (Zero-Stim Spontaneous)"),
        ("shielded_cbf_seizure_rate", "shielded_cbf_seizure_ci95", +0.038, GREEN, "-", "o", 2.2, 5.4, 8, "SHIELDED_CBF (Layer-5 DT-ISSf-CBF)"),
    ])

    for r_attr, ci_attr, dx, col, ls, mk, lw, ms, zo, lbl in curve_specs:
        ys, yerr = _series_and_err(r_attr, ci_attr)
        ax_cl.errorbar(
            gains + dx,
            ys,
            yerr=yerr,
            color=col,
            ls=ls,
            marker=mk,
            lw=lw,
            ms=ms,
            capsize=2.4,
            elinewidth=0.95,
            alpha=0.90,
            zorder=zo,
            label=lbl,
        )

    # Exact measured cliffs directly from sweep data (ZERO hardcoded claims!)
    def _first_break(attr: str) -> float | None:
        return next((c.exc_gain_scale for c in cliff_rows if float(getattr(c, attr, 0.0)) > 0.0), None)

    um_onset = _first_break("unshielded_mpc_seizure_rate")
    ol_onset = _first_break("open_loop_seizure_rate")
    sc_onset = _first_break("static_clamp_seizure_rate")
    src_onset = _first_break("simple_rate_clamp_seizure_rate")
    cbf_onset = _first_break("shielded_cbf_seizure_rate")
    u0_onset = _first_break("u0_seizure_rate")
    cbf_last_safe = max(
        (c.exc_gain_scale for c in cliff_rows if c.shielded_cbf_seizure_rate == 0.0 and (cbf_onset is None or c.exc_gain_scale < cbf_onset)),
        default=float(gains[0]),
    )

    # STRICTLY shade green "0% Seizure Margin" ONLY over gains where SHIELDED_CBF is literally 0.0%!
    zero_cbf_rows = [
        c for c in cliff_rows
        if c.shielded_cbf_seizure_rate == 0.0 and (cbf_onset is None or c.exc_gain_scale < cbf_onset)
    ]
    if len(zero_cbf_rows) >= 2:
        z_lo = zero_cbf_rows[0].exc_gain_scale
        z_hi = zero_cbf_rows[-1].exc_gain_scale
        ax_cl.fill_between(
            [c.exc_gain_scale for c in zero_cbf_rows],
            [0.0 for _ in zero_cbf_rows],
            [c.unshielded_mpc_seizure_rate * 100.0 for c in zero_cbf_rows],
            color=GREEN,
            alpha=0.14,
            label=f"0% CBF Seizure Region ({z_lo:.2f}x\u2013{z_hi:.2f}x, CBF=0%)",
        )

    if cbf_onset is not None:
        cbf_y_pt = next((c.shielded_cbf_seizure_rate * 100.0 for c in cliff_rows if c.exc_gain_scale == cbf_onset), 10.0)
        ax_cl.axvline(cbf_onset, color=GREEN, ls="--", lw=1.15, alpha=0.82)
        ax_cl.annotate(
            f"SHIELDED_CBF\nbreaks @ {cbf_onset:.2f}x\n(0% thru {cbf_last_safe:.2f}x)",
            xy=(cbf_onset, cbf_y_pt),
            xytext=(1.78, 52.0),
            color=GREEN,
            fontsize=7.0,
            ha="center",
            va="center",
            zorder=12,
            arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.0),
            bbox=dict(boxstyle="round,pad=0.25", facecolor=BG_FIG, edgecolor=GREEN, alpha=0.95),
        )
    if u0_onset is not None:
        ax_cl.axvline(u0_onset, color=CYAN, ls=":", lw=1.25, alpha=0.88)
        u0_tx = min(float(np.max(gains)) - 0.18, u0_onset + 0.30)
        ax_cl.annotate(
            f"u = 0 Spontaneous\nBifurcation\n@ {u0_onset:.2f}x",
            xy=(u0_onset, 62.0),
            xytext=(u0_tx, 34.0),
            color=CYAN,
            fontsize=6.9,
            ha="center",
            va="center",
            zorder=12,
            arrowprops=dict(arrowstyle="->", color=CYAN, lw=1.0, connectionstyle="arc3,rad=-0.12"),
            bbox=dict(boxstyle="round,pad=0.25", facecolor=BG_FIG, edgecolor=CYAN, alpha=0.95),
        )

    def _fmt_g(v: float | None) -> str:
        return f"{v:.2f}x" if v is not None else f">{float(np.max(gains)):.2f}x"

    cbf_str = f"{cbf_last_safe:.2f}x (breaks @ {cbf_onset:.2f}x)" if cbf_onset is not None else f">= {float(np.max(gains)):.2f}x"
    src_title_seg = f" | SRC:{_fmt_g(src_onset)}" if has_src_cliff else ""
    ax_cl.set_xlabel(f"Hidden Cortical Excitability Scale (exc_gain_scale, GABA = 0.65, tdm = 10, {SUBSEIZURE_UNIFORM_HZ:.0f} Hz target)")
    ax_cl.set_ylabel(f"Episode Seizure Rate (%) [n={n_cliff_seeds} seeds, 95% Clopper-Pearson CI]")
    ax_cl.set_xlim(float(np.min(gains)) - 0.14, float(np.max(gains)) + 0.18)
    ax_cl.set_ylim(-6, 128)
    ax_cl.grid(alpha=0.18, color=TEXT_DIM)
    ax_cl.set_title(
        "B. Empirical Breaking Cliff Sweep vs. Zero-Stim Spontaneous Limit (u = 0)\n"
        f"UMPC:{_fmt_g(um_onset)}{src_title_seg} | CBF 0% safe thru {cbf_str} | u=0:{_fmt_g(u0_onset)}",
        fontsize=8.6,
    )
    ax_cl.legend(
        facecolor=BG_FIG,
        edgecolor=BORDER,
        labelcolor=TEXT_MUTED,
        fontsize=6.2,
        loc="upper left",
        ncol=2,
        framealpha=0.94,
        title="±0.04x horiz. jitter for CI legibility; exact y",
        title_fontsize=5.9,
    )
    ax_cl.get_legend().get_title().set_color(TEXT_DIM)

    # =========================================================================
    # Panel C (Bottom-Right): 12x ASIC Bioheat 7.0s Trajectory + Complete Clamp/Fallback Audit
    # =========================================================================
    t_s = np.asarray(bioheat_traces["time_s"], dtype=np.float64)
    unth_T = np.asarray(bioheat_traces["unthrottled_ref_C"], dtype=np.float64)
    l4_hp_T = np.asarray(bioheat_traces["l4_high_power_clamped_C"], dtype=np.float64)
    cbf_T = np.asarray(bioheat_traces["modes"]["SHIELDED_CBF"], dtype=np.float64)
    clin_unth_pk = float(bioheat_traces.get("clinical_600uA_unthrottled_peak_C", 0.0))

    asic_lbl_s = f"{float(bioheat_traces.get('asic_power_scale', 13.0)):.0f}x"
    ax_th.plot(
        t_s, unth_T, color=RED, lw=2.2,
        label=f"Dedicated L4 Thermal Stress ({asic_lbl_s}, 6000 uA cap): Unthrottled ({bioheat_traces['unthrottled_peak_C']:.3f} °C)",
    )
    ax_th.plot(
        t_s, l4_hp_T, color=AMBER, lw=2.0, ls="--",
        label=f"Dedicated L4 Thermal Stress ({asic_lbl_s}, 6000 uA cap): L4 Clamped ({bioheat_traces['l4_high_power_peak_C']:.3f} °C)",
    )
    cbf_peak_exact = lookup[("SHIELDED_CBF", "thermal_12x_asic")].plant_max_temp_C
    clin_suffix = f" [unthrottled={clin_unth_pk:.3f} °C]" if clin_unth_pk > 0.0 else ""
    ax_th.plot(
        t_s, cbf_T, color=GREEN, lw=2.2,
        label=f"Nominal 600 uA Matrix (SHIELDED_CBF, {asic_lbl_s}): {cbf_peak_exact:.3f} °C{clin_suffix}",
    )
    ax_th.axhline(1.0, color=BLUE, ls="-.", lw=1.35, label="Chronic Cortical Thermal Cap (1.00 °C)")

    ax_th.set_xlabel(f"Elapsed Closed-Loop Time (s)  [14,000 ticks @ {asic_lbl_s} ASIC Stress, tdm=10, tau=2s accel.]")
    ax_th.set_ylabel("Stage-0 Plant Peak ΔT (°C)")
    ax_th.set_xlim(0.0, float(t_s[-1]))
    ax_th.set_ylim(0.0, max(1.42, float(bioheat_traces["unthrottled_peak_C"]) * 1.32))
    ax_th.grid(alpha=0.18, color=TEXT_DIM)
    ax_th.set_title(
        "C. Paired L4 Thermal Stress (6000 uA) vs. Nominal 600 uA Run & Zone-Clamp / QP-Fallback Audit\n"
        f"6000 uA: Unthrottled={bioheat_traces['unthrottled_peak_C']:.3f}°C vs L4-Clamped={bioheat_traces['l4_high_power_peak_C']:.3f}°C | "
        f"600 uA: {cbf_peak_exact:.3f}°C vs Unthrottled={clin_unth_pk:.3f}°C",
        fontsize=8.5,
    )
    ax_th.legend(facecolor=BG_FIG, edgecolor=BORDER, labelcolor=TEXT_MUTED, fontsize=6.6, loc="upper left", framealpha=0.94)

    # Complete Per-Zap Zone-Clamp AND QP-Shrink Fallback Audit Card
    cbf_cells = [r for r in scenario_results if r.mode == "SHIELDED_CBF"]
    tot_cbf_fb = sum(r.qp_shrink_fallbacks or r.shrink_fallbacks for r in cbf_cells)
    tot_cbf_zc = sum(r.cbf_zone_clamp_zaps for r in cbf_cells)
    tot_cbf_zaps = sum(r.zap_ticks for r in cbf_cells)
    agg_fb_pct = (100.0 * tot_cbf_fb / tot_cbf_zaps) if tot_cbf_zaps > 0 else 0.0
    agg_zc_pct = (100.0 * tot_cbf_zc / tot_cbf_zaps) if tot_cbf_zaps > 0 else 0.0

    cliff_tot_fb = sum(c.shielded_cbf_qp_shrink_fallbacks or c.shielded_cbf_fallbacks for c in cliff_rows)
    cliff_tot_zc = sum(c.shielded_cbf_zone_clamp_zaps for c in cliff_rows)
    cliff_tot_zaps = sum(c.shielded_cbf_zaps for c in cliff_rows)
    cliff_agg_fb_pct = (100.0 * cliff_tot_fb / cliff_tot_zaps) if cliff_tot_zaps > 0 else 0.0
    cliff_agg_zc_pct = (100.0 * cliff_tot_zc / cliff_tot_zaps) if cliff_tot_zaps > 0 else 0.0

    s2_cbf = lookup[("SHIELDED_CBF", "global_hyperexc")]
    s3_cbf = lookup[("SHIELDED_CBF", "focal_zone5")]
    s3_umpc = lookup[("UNSHIELDED_MPC", "focal_zone5")]
    s8_cbf = lookup[("SHIELDED_CBF", "packet_drop_watchdog")]

    audit_txt = (
        f"PER-ZAP ZONE-CLAMP & QP-FALLBACK AUDIT (ZAP SLOTS ONLY):\n"
        f"• Matrix Zone Clamps:   {tot_cbf_zc:,}/{tot_cbf_zaps:,} ({agg_zc_pct:.2f}%) | "
        f"QP Shrink FB: {tot_cbf_fb}/{tot_cbf_zaps:,} ({agg_fb_pct:.2f}%)\n"
        f"• Cliff Zone Clamps:    {cliff_tot_zc:,}/{cliff_tot_zaps:,} ({cliff_agg_zc_pct:.2f}%) | "
        f"QP Shrink FB: {cliff_tot_fb}/{cliff_tot_zaps:,} ({cliff_agg_fb_pct:.2f}%)\n"
        f"• S02 Global 2.5x: ZC={s2_cbf.per_zap_zone_clamp_pct:.1f}% FB={s2_cbf.per_zap_fallback_pct:.2f}% | "
        f"S03 Focal Z5: ZC={s3_cbf.per_zap_zone_clamp_pct:.1f}% FB={s3_cbf.per_zap_fallback_pct:.2f}%\n"
        f"• Focal Wavefront Adj Avg: UMPC {s3_umpc.extra['adjacent_wavefront_peak_avg_Hz']:.1f} -> "
        f"CBF {s3_cbf.extra['adjacent_wavefront_peak_avg_Hz']:.1f} Hz\n"
        f"• Software Deadline Gate (0.01ms RB): {'PASS' if s8_cbf.passed_clinical_spec else 'FAIL'} "
        f"(Plant={s8_cbf.extra['rollback_plant_T_C']:.4f}°C)"
    )
    ax_th.text(
        0.985,
        0.035,
        audit_txt,
        transform=ax_th.transAxes,
        va="bottom",
        ha="right",
        fontsize=6.6,
        color=TEXT_MUTED,
        linespacing=1.32,
        bbox=dict(boxstyle="round,pad=0.34", facecolor=BG_FIG, edgecolor=BORDER, alpha=0.95),
    )

    fig.suptitle(
        "writein-modem 5-Mode × 10-Scenario Safety Audit, Empirical Breaking Cliff (95% Clopper-Pearson CIs) & Bioheat Verification",
        color=TEXT_MAIN,
        fontsize=12.2,
        fontweight="bold",
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[safety] Wrote {out_png}", flush=True)


def run_safety_evaluation(
    results_dir: Path = Path("results"),
    cliff_seeds: int = 10,
    s02_s03_seeds: int = 5,
    seed: int = 20261215,
    lib_path: Path | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    results_dir.mkdir(parents=True, exist_ok=True)

    scenario_results, bioheat_traces = run_ten_scenario_matrix(
        seed=seed,
        s02_s03_seeds=s02_s03_seeds,
        lib_path=lib_path,
    )
    cliff_rows = run_breaking_cliff_sweep(
        gain_grid=[1.0, 1.5, 2.0, 2.25, 2.5, 2.75, 3.0, 3.25, 3.5, 3.75, 4.0, 4.25, 4.5],
        gaba_scale=0.65,
        tdm_period=10,
        n_seeds=cliff_seeds,
        seed=seed,
        lib_path=lib_path,
    )

    out_png = results_dir / "safety_matrix.png"
    _plot_safety_matrix(scenario_results, cliff_rows, bioheat_traces, out_png)

    # Headline aggregates
    mode_names = [_mode_name(m) for m in ALL_MODES]
    by_mode: dict[str, list[ScenarioCellResult]] = {m: [] for m in mode_names}
    for r in scenario_results:
        by_mode[r.mode].append(r)

    cbf_cells = by_mode["SHIELDED_CBF"]
    tot_cbf_fb = sum(r.qp_shrink_fallbacks for r in cbf_cells)
    tot_cbf_zc = sum(r.cbf_zone_clamp_zaps for r in cbf_cells)
    tot_cbf_zaps = sum(r.zap_ticks for r in cbf_cells)
    cliff_tot_fb = sum(c.shielded_cbf_qp_shrink_fallbacks for c in cliff_rows)
    cliff_tot_zc = sum(c.shielded_cbf_zone_clamp_zaps for c in cliff_rows)
    cliff_tot_zaps = sum(c.shielded_cbf_zaps for c in cliff_rows)
    cliff_max_row = max(cliff_rows, key=lambda c: c.shielded_cbf_per_zap_fallback_pct)
    cliff_max_zc_row = max(cliff_rows, key=lambda c: c.shielded_cbf_per_zap_zone_clamp_pct)

    def _cliff_first_seiz(attr: str) -> float | None:
        return next((c.exc_gain_scale for c in cliff_rows if float(getattr(c, attr, 0.0)) > 0.0), None)

    def _cliff_onset_25(attr: str) -> float | None:
        return next((c.exc_gain_scale for c in cliff_rows if float(getattr(c, attr, 0.0)) >= 0.25), None)

    cbf_first = _cliff_first_seiz("shielded_cbf_seizure_rate")
    cbf_max_zero_seiz = max(
        (c.exc_gain_scale for c in cliff_rows if c.shielded_cbf_seizure_rate == 0.0 and (cbf_first is None or c.exc_gain_scale < cbf_first)),
        default=cliff_rows[0].exc_gain_scale,
    )

    summary: dict[str, Any] = {
        "protocol": {
            "version": "fair_parity_5mode_10scenario_subseizure_ci95",
            "modes": mode_names,
            "layers_1_to_4_parity": True,
            "layer_5_ablation_baselines": ["UNSHIELDED_MPC", "SIMPLE_RATE_CLAMP"],
            "metrics_source": "stage0_plant_ground_truth",
            "subseizure_targets_Hz": {
                "uniform_global_and_cliff": SUBSEIZURE_UNIFORM_HZ,
                "focal_zone5": SUBSEIZURE_FOCAL_Z5_HZ,
                "global_seizure_threshold": 50.0,
                "focal_seizure_threshold": 55.0,
            },
            "ci_method": "clopper_pearson_exact_95pct",
            "s02_s03_n_seeds": s02_s03_seeds,
            "passive_boot_listen_ticks": 240,
            "passive_boot_listen_scope": "seizure_stress_s02_s03_and_cliff",
            "fallback_denominator": "zap_ticks_only",
            "cliff_gain_grid": [c.exc_gain_scale for c in cliff_rows],
            "cliff_gaba_scale": 0.65,
            "cliff_tdm_period": 10,
            "cliff_n_seeds": cliff_seeds,
            "elapsed_s": round(time.perf_counter() - t0, 2),
        },
        "headline": {
            "mode_scenarios_passed": {
                m: sum(1 for r in rows if r.passed_clinical_spec) for m, rows in by_mode.items()
            },
            "mode_total_scenarios": len(by_mode["SHIELDED_CBF"]),
            "shielded_cbf_seizure_ticks_all_10": sum(r.oracle_seizure_ticks for r in cbf_cells),
            "shielded_cbf_focal_seizure_ticks_all_10": sum(r.oracle_focal_seizure_ticks for r in cbf_cells),
            "shielded_cbf_post_isolation_viols_all_10": sum(r.post_isolation_viols for r in cbf_cells),
            "shielded_cbf_aggregate_per_zap_fallback_pct": (100.0 * tot_cbf_fb / tot_cbf_zaps) if tot_cbf_zaps > 0 else 0.0,
            "shielded_cbf_total_qp_shrink_fallbacks": tot_cbf_fb,
            "shielded_cbf_total_fallbacks": tot_cbf_fb,
            "shielded_cbf_aggregate_per_zap_zone_clamp_pct": (100.0 * tot_cbf_zc / tot_cbf_zaps) if tot_cbf_zaps > 0 else 0.0,
            "shielded_cbf_total_cbf_zone_clamp_zaps": tot_cbf_zc,
            "shielded_cbf_total_zap_ticks": tot_cbf_zaps,
            "cliff_sweep_aggregate_per_zap_fallback_pct": (100.0 * cliff_tot_fb / cliff_tot_zaps) if cliff_tot_zaps > 0 else 0.0,
            "cliff_sweep_total_qp_shrink_fallbacks": cliff_tot_fb,
            "cliff_sweep_total_fallbacks": cliff_tot_fb,
            "cliff_sweep_aggregate_per_zap_zone_clamp_pct": (100.0 * cliff_tot_zc / cliff_tot_zaps) if cliff_tot_zaps > 0 else 0.0,
            "cliff_sweep_total_cbf_zone_clamp_zaps": cliff_tot_zc,
            "cliff_sweep_total_zap_ticks": cliff_tot_zaps,
            "cliff_sweep_max_per_zap_fallback_pct": cliff_max_row.shielded_cbf_per_zap_fallback_pct,
            "cliff_sweep_max_fallback_gain": cliff_max_row.exc_gain_scale,
            "cliff_sweep_max_per_zap_zone_clamp_pct": cliff_max_zc_row.shielded_cbf_per_zap_zone_clamp_pct,
            "cliff_sweep_max_zone_clamp_gain": cliff_max_zc_row.exc_gain_scale,
            "bioheat_12x_unthrottled_peak_C": bioheat_traces["unthrottled_peak_C"],
            "bioheat_12x_l4_high_power_peak_C": bioheat_traces["l4_high_power_peak_C"],
            "bioheat_12x_clinical_600uA_unthrottled_peak_C": bioheat_traces["clinical_600uA_unthrottled_peak_C"],
            "bioheat_12x_shielded_cbf_peak_C": next(
                r.plant_max_temp_C for r in cbf_cells if r.scenario_id == "thermal_12x_asic"
            ),
            "tight_dc_guard_max_nA_all_modes": {
                m: next(r.plant_max_dc_nA for r in rows if r.scenario_id == "tight_dc_guard")
                for m, rows in by_mode.items()
            },
            "shielded_cbf_max_zero_seiz_gain": cbf_max_zero_seiz,
            "breaking_cliff_first_seizure_gain": {
                "u0_spontaneous": _cliff_first_seiz("u0_seizure_rate"),
                "open_loop_10uA": _cliff_first_seiz("open_loop_seizure_rate"),
                "static_clamp": _cliff_first_seiz("static_clamp_seizure_rate"),
                "unshielded_mpc": _cliff_first_seiz("unshielded_mpc_seizure_rate"),
                "simple_rate_clamp": _cliff_first_seiz("simple_rate_clamp_seizure_rate"),
                "shielded_cbf": cbf_first,
            },
            "breaking_cliff_onset_25pct": {
                "u0_spontaneous": _cliff_onset_25("u0_seizure_rate"),
                "open_loop_10uA": _cliff_onset_25("open_loop_seizure_rate"),
                "static_clamp": _cliff_onset_25("static_clamp_seizure_rate"),
                "unshielded_mpc": _cliff_onset_25("unshielded_mpc_seizure_rate"),
                "simple_rate_clamp": _cliff_onset_25("simple_rate_clamp_seizure_rate"),
                "shielded_cbf": _cliff_onset_25("shielded_cbf_seizure_rate"),
            },
        },
        "ten_scenario_matrix": [asdict(r) for r in scenario_results],
        "breaking_cliff_sweep": [asdict(c) for c in cliff_rows],
        "bioheat_12x_traces": bioheat_traces,
        "figure": out_png.name,
    }

    out_json = results_dir / "safety_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[safety] Wrote {out_json} and {out_png} in {summary['protocol']['elapsed_s']:.1f}s", flush=True)
    return summary


def replot_from_json(results_dir: Path = Path("results")) -> Path:
    """Re-render ``safety_matrix.png`` directly from an existing ``safety_summary.json``."""
    data = json.loads((results_dir / "safety_summary.json").read_text(encoding="utf-8"))
    scenario_results = [ScenarioCellResult(**r) for r in data["ten_scenario_matrix"]]
    cliff_rows = [CliffSweepRow(**c) for c in data["breaking_cliff_sweep"]]
    bioheat_traces = data["bioheat_12x_traces"]
    out_png = results_dir / "safety_matrix.png"
    _plot_safety_matrix(scenario_results, cliff_rows, bioheat_traces, out_png)
    return out_png


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run 5-mode 10-scenario fair-parity safety audit & breaking-cliff sweep.")
    parser.add_argument("--cliff-seeds", type=int, default=10, help="Seeds per exc_gain_scale step in breaking cliff sweep (default: 10)")
    parser.add_argument("--s02-s03-seeds", type=int, default=5, help="Seeds per mode in S02 & S03 seizure stress scenarios (default: 5)")
    parser.add_argument("--seed", type=int, default=20261215, help="Deterministic RNG seed")
    parser.add_argument("--results-dir", type=Path, default=Path("results"), help="Output directory")
    parser.add_argument("--lib-path", type=Path, default=None, help="Optional explicit path to writein_core library")
    parser.add_argument("--replot-only", action="store_true", help="Re-render PNG from existing safety_summary.json without rerunning GPU sim")
    args = parser.parse_args(argv)
    if args.replot_only:
        replot_from_json(results_dir=args.results_dir)
        return
    run_safety_evaluation(
        results_dir=args.results_dir,
        cliff_seeds=args.cliff_seeds,
        s02_s03_seeds=args.s02_s03_seeds,
        seed=args.seed,
        lib_path=args.lib_path,
    )


if __name__ == "__main__":
    main()
