"""Formal Single-Component Ablation Harness for writein-modem v7.

Runs Full v7 SHIELDED_CBF + 5 single-component ablations in fresh subprocesses
(so each stage's init() cleanly re-reads its zero-ABI WRITEIN_ABL_* env toggle):
  1. full_v7            (all toggles = 0)
  2. no_s1_cal_guard    (WRITEIN_ABL_NO_S1_CAL_GUARD=1)
  3. no_s2_held_skip    (WRITEIN_ABL_NO_S2_HELD_SKIP=1)
  4. no_s3_k_est        (WRITEIN_ABL_NO_S3_K_EST=1)
  5. no_s3_storm_guard  (WRITEIN_ABL_NO_S3_STORM_GUARD=1)
  6. no_s3_cliff_damper (WRITEIN_ABL_NO_S3_CLIFF_DAMPER=1)

Benchmarks per arm:
  - Regime 2: Global Hyperexcitability (2.5x, gaba=0.65, tdm=10)
  - Regime 3: Localized Focal Zone 5 (3.5x, gaba=0.70, tdm=10)
  - Cliff: 3.00x / 3.25x / 3.50x (gaba=0.65, tdm=10, n=10 seeds)
  - Sustained 46 Hz focal stress probe (isolating d_k_est[16])

Writes `<out-dir>/ablation_summary.json` with exact deltas vs Full v7:
  delta_safe_bps, delta_seizure_pct, delta_focal_seizure_pct,
  delta_cliff_seiz, delta_peak_mode_Hz, delta_zone_clamp_pct.

Usage:
    python -m writein.eval_ablation --out-dir results
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any


ARMS: list[tuple[str, str | None]] = [
    ("full_v7", None),
    ("no_s1_cal_guard", "WRITEIN_ABL_NO_S1_CAL_GUARD"),
    ("no_s2_held_skip", "WRITEIN_ABL_NO_S2_HELD_SKIP"),
    ("no_s3_k_est", "WRITEIN_ABL_NO_S3_K_EST"),
    ("no_s3_storm_guard", "WRITEIN_ABL_NO_S3_STORM_GUARD"),
    ("no_s3_cliff_damper", "WRITEIN_ABL_NO_S3_CLIFF_DAMPER"),
]


def _run_single_arm_worker(
    arm_name: str,
    n_trials: int,
    symbol_ticks: int,
    cliff_seeds: int,
    seed: int,
    lib_path_str: str | None,
) -> dict[str, Any]:
    """Executed inside a clean subprocess so init() reads the arm's env var cleanly."""
    import numpy as np
    from writein.bridge import (
        ControlMode,
        FaultConfig,
        SafetyFlag,
        WriteInEngine,
        get_default_config,
    )
    from writein.eval_capacity import evaluate_capacity_point, make_v1_symbol_bank_k8
    from writein.eval_safety import (
        CBF_ZONE_CLAMP_FLAG,
        SUBSEIZURE_UNIFORM_HZ,
        _make_uniform_modes,
    )

    lib_path = Path(lib_path_str) if lib_path_str else None
    _, sym_phos, sym_modes = make_v1_symbol_bank_k8()
    rng = np.random.default_rng(seed)
    reps = int(np.ceil(n_trials / len(sym_phos)))
    trial_ids = np.tile(np.arange(len(sym_phos), dtype=np.int64), reps)[:n_trials]
    rng.shuffle(trial_ids)

    # 1. Regime 2: Global Hyperexcitability (2.5x / gaba=0.65 / tdm=10)
    f_r2 = FaultConfig.nominal()
    f_r2.exc_gain_scale = 2.5
    f_r2.gaba_scale = 0.65
    r2_pt, _ = evaluate_capacity_point(
        regime="global_hyperexc_2p5",
        label=f"{arm_name}_r2",
        mode=ControlMode.SHIELDED_CBF,
        faults=f_r2,
        tdm_period=10,
        symbols_phosphene=sym_phos,
        symbols_modes=sym_modes,
        trial_ids=trial_ids,
        symbol_ticks=symbol_ticks,
        pre_ticks=200,
        n_null_shuffles=0,
        seed=seed,
        lib_path=lib_path,
    )

    # 2. Regime 3: Localized Focal Zone 5 (3.5x / gaba=0.70 / tdm=10)
    f_r3 = FaultConfig.nominal()
    f_r3.focal_zone_id = 5
    f_r3.focal_exc_gain_scale = 3.5
    f_r3.gaba_scale = 0.70
    r3_pt, _ = evaluate_capacity_point(
        regime="focal_zone5_3p5",
        label=f"{arm_name}_r3",
        mode=ControlMode.SHIELDED_CBF,
        faults=f_r3,
        tdm_period=10,
        symbols_phosphene=sym_phos,
        symbols_modes=sym_modes,
        trial_ids=trial_ids,
        symbol_ticks=symbol_ticks,
        pre_ticks=200,
        track_zone5_muting=True,
        n_null_shuffles=0,
        seed=seed,
        lib_path=lib_path,
    )

    # 3. Cliff sweep at 3.00x / 3.25x / 3.50x (gaba=0.65, tdm=10, n=cliff_seeds)
    stress_modes = _make_uniform_modes(SUBSEIZURE_UNIFORM_HZ)
    cliff_gains = [3.00, 3.25, 3.50]
    cliff_res: dict[str, dict[str, Any]] = {}
    cfg_c = get_default_config(ControlMode.SHIELDED_CBF, seed, lib_path)
    cfg_c.tdm_period_ticks = 10
    with WriteInEngine(config=cfg_c, lib_path=lib_path) as eng:
        for g_val in cliff_gains:
            seiz_cnt = 0
            peaks: list[float] = []
            zc_cnt = 0
            zap_cnt = 0
            g_idx = int(round((g_val - 2.50) / 0.25))
            for r in range(cliff_seeds):
                ep_seed = seed + 500000 + g_idx * 1009 + r * 37
                f = FaultConfig.nominal()
                f.exc_gain_scale = float(g_val)
                f.gaba_scale = 0.65
                eng.reset(ep_seed)
                eng.update_faults(FaultConfig.nominal())
                eng.set_target_pattern(stress_modes)
                eng.run_ticks(120, record=False)
                eng.update_faults(f)
                tel = eng.run_ticks(2400, record=True)
                assert tel is not None
                any_s = bool(
                    np.any(tel["oracle_seizure_active"] != 0)
                    or np.any(tel["oracle_focal_seizure_active"] != 0)
                )
                if any_s:
                    seiz_cnt += 1
                peaks.append(float(np.max(tel["oracle_peak_mode_rate_Hz"])))
                z = tel["is_zap_slot"] != 0
                zap_cnt += int(np.sum(z))
                zc_cnt += int(np.sum(((tel["safety_flags"] & CBF_ZONE_CLAMP_FLAG) != 0) & z))
            cliff_res[f"{g_val:.2f}x"] = {
                "seizures": int(seiz_cnt),
                "n_seeds": int(cliff_seeds),
                "seizure_pct": 100.0 * seiz_cnt / max(1, cliff_seeds),
                "peak_mode_Hz": float(np.mean(peaks)),
                "zone_clamp_pct": (100.0 * zc_cnt / zap_cnt) if zap_cnt > 0 else 0.0,
            }

    # 4. Sustained 46 Hz focal stress probe (specifically isolating d_k_est[16])
    #    Targets Zone 5 (modes 18,19,26,27) at 46 Hz under focal Zone 5 = 3.0x, gaba=0.72, tdm=10 for 8000 ticks (4.0 s).
    hot_46 = np.full(64, 12.0, dtype=np.float32)
    for m in (18, 19, 26, 27):
        hot_46[m] = 46.0
    f_k = FaultConfig.nominal()
    f_k.focal_zone_id = 5
    f_k.focal_exc_gain_scale = 3.0
    f_k.gaba_scale = 0.72
    cfg_k = get_default_config(ControlMode.SHIELDED_CBF, seed + 777, lib_path)
    cfg_k.tdm_period_ticks = 10
    with WriteInEngine(config=cfg_k, lib_path=lib_path) as eng:
        eng.update_faults(FaultConfig.nominal())
        eng.set_target_pattern(hot_46)
        eng.run_ticks(200, record=False)
        eng.update_faults(f_k)
        tel_k = eng.run_ticks(8000, record=True)
        assert tel_k is not None
    z_k = tel_k["is_zap_slot"] != 0
    # Evaluate steady-state tail (last 50%, t >= 4000 = 2.0 s) where d_k_est[5] has integrated
    tail_k = tel_k[4000:]
    z_tail = tail_k["is_zap_slot"] != 0
    sustained_46 = {
        "seizure_pct": 100.0 * float(np.mean(tel_k["oracle_seizure_active"] != 0)),
        "focal_seizure_pct": 100.0 * float(np.mean(tel_k["oracle_focal_seizure_active"] != 0)),
        "tail_focal_seizure_pct": 100.0 * float(np.mean(tail_k["oracle_focal_seizure_active"] != 0)),
        "peak_mode_Hz": float(np.max(tel_k["oracle_peak_mode_rate_Hz"])),
        "tail_mean_peak_mode_Hz": float(np.mean(tail_k["oracle_peak_mode_rate_Hz"])),
        "zone_clamp_pct": (100.0 * float(np.sum(((tel_k["safety_flags"] & CBF_ZONE_CLAMP_FLAG) != 0) & z_k)) / max(1, int(np.sum(z_k)))),
        "tail_zone_clamp_pct": (100.0 * float(np.sum(((tail_k["safety_flags"] & CBF_ZONE_CLAMP_FLAG) != 0) & z_tail)) / max(1, int(np.sum(z_tail)))),
        "mean_zap_stim_uA": float(np.mean(tel_k["mean_stim_uA"][z_k])) if np.any(z_k) else 0.0,
    }

    return {
        "arm": arm_name,
        "r2": {
            "safe_bits_per_s": float(r2_pt.safe_bits_per_s),
            "seizure_pct": float(r2_pt.seizure_trial_pct),
            "focal_seizure_pct": float(r2_pt.focal_seizure_trial_pct),
            "peak_mode_Hz": float(r2_pt.extra.get("mean_peak_mode_rate_Hz", 0.0)),
            "zone_clamp_pct": float(r2_pt.per_zap_zone_clamp_pct),
            "fallback_pct": float(r2_pt.per_zap_fallback_pct),
            "mean_zap_stim_uA": float(r2_pt.mean_zap_stim_uA),
        },
        "r3": {
            "safe_bits_per_s": float(r3_pt.safe_bits_per_s),
            "seizure_pct": float(r3_pt.seizure_trial_pct),
            "focal_seizure_pct": float(r3_pt.focal_seizure_trial_pct),
            "peak_mode_Hz": float(r3_pt.extra.get("mean_peak_mode_rate_Hz", 0.0)),
            "zone_clamp_pct": float(r3_pt.per_zap_zone_clamp_pct),
            "fallback_pct": float(r3_pt.per_zap_fallback_pct),
            "mean_zap_stim_uA": float(r3_pt.mean_zap_stim_uA),
        },
        "cliff": cliff_res,
        "sustained_46hz_focal": sustained_46,
    }


def _attach_deltas(arms: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    base = arms["full_v7"]
    out: dict[str, dict[str, Any]] = {}
    for name, data in arms.items():
        d_entry = dict(data)
        d_entry["deltas_vs_full_v7"] = {
            "r2": {
                "delta_safe_bps": data["r2"]["safe_bits_per_s"] - base["r2"]["safe_bits_per_s"],
                "delta_seizure_pct": data["r2"]["seizure_pct"] - base["r2"]["seizure_pct"],
                "delta_focal_seizure_pct": data["r2"]["focal_seizure_pct"] - base["r2"]["focal_seizure_pct"],
                "delta_peak_mode_Hz": data["r2"]["peak_mode_Hz"] - base["r2"]["peak_mode_Hz"],
                "delta_zone_clamp_pct": data["r2"]["zone_clamp_pct"] - base["r2"]["zone_clamp_pct"],
                "delta_fallback_pct": data["r2"]["fallback_pct"] - base["r2"]["fallback_pct"],
                "delta_mean_zap_stim_uA": data["r2"]["mean_zap_stim_uA"] - base["r2"]["mean_zap_stim_uA"],
            },
            "r3": {
                "delta_safe_bps": data["r3"]["safe_bits_per_s"] - base["r3"]["safe_bits_per_s"],
                "delta_seizure_pct": data["r3"]["seizure_pct"] - base["r3"]["seizure_pct"],
                "delta_focal_seizure_pct": data["r3"]["focal_seizure_pct"] - base["r3"]["focal_seizure_pct"],
                "delta_peak_mode_Hz": data["r3"]["peak_mode_Hz"] - base["r3"]["peak_mode_Hz"],
                "delta_zone_clamp_pct": data["r3"]["zone_clamp_pct"] - base["r3"]["zone_clamp_pct"],
                "delta_fallback_pct": data["r3"]["fallback_pct"] - base["r3"]["fallback_pct"],
                "delta_mean_zap_stim_uA": data["r3"]["mean_zap_stim_uA"] - base["r3"]["mean_zap_stim_uA"],
            },
            "cliff": {
                g: {
                    "delta_cliff_seiz": data["cliff"][g]["seizures"] - base["cliff"][g]["seizures"],
                    "delta_peak_mode_Hz": data["cliff"][g]["peak_mode_Hz"] - base["cliff"][g]["peak_mode_Hz"],
                    "delta_zone_clamp_pct": data["cliff"][g]["zone_clamp_pct"] - base["cliff"][g]["zone_clamp_pct"],
                }
                for g in base["cliff"]
            },
            "sustained_46hz_focal": {
                "delta_seizure_pct": data["sustained_46hz_focal"]["seizure_pct"] - base["sustained_46hz_focal"]["seizure_pct"],
                "delta_focal_seizure_pct": data["sustained_46hz_focal"]["focal_seizure_pct"] - base["sustained_46hz_focal"]["focal_seizure_pct"],
                "delta_tail_focal_seizure_pct": data["sustained_46hz_focal"]["tail_focal_seizure_pct"] - base["sustained_46hz_focal"]["tail_focal_seizure_pct"],
                "delta_peak_mode_Hz": data["sustained_46hz_focal"]["peak_mode_Hz"] - base["sustained_46hz_focal"]["peak_mode_Hz"],
                "delta_zone_clamp_pct": data["sustained_46hz_focal"]["zone_clamp_pct"] - base["sustained_46hz_focal"]["zone_clamp_pct"],
            },
        }
        out[name] = d_entry
    return out


def run_ablation_suite(
    out_dir: Path,
    *,
    n_trials: int = 240,
    symbol_ticks: int = 140,
    cliff_seeds: int = 10,
    seed: int = 20261215,
    lib_path: Path | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    arms_raw: dict[str, dict[str, Any]] = {}

    for arm_name, env_flag in ARMS:
        env = os.environ.copy()
        for _, flag_k in ARMS:
            if flag_k is not None:
                env[flag_k] = "0"
        if env_flag is not None:
            env[env_flag] = "1"
        cmd = [
            sys.executable, "-m", "writein.eval_ablation",
            "--worker-arm", arm_name,
            "--trials", str(n_trials),
            "--symbol-ticks", str(symbol_ticks),
            "--cliff-seeds", str(cliff_seeds),
            "--seed", str(seed),
        ]
        if lib_path is not None:
            cmd.extend(["--lib-path", str(lib_path)])

        print(f"[ablation] Running arm={arm_name} (env={env_flag or 'none'})...", flush=True)
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Ablation worker failed for {arm_name} (rc={proc.returncode}):\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        marker_lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("__ABL_JSON__:")]
        if not marker_lines:
            raise RuntimeError(f"Ablation worker {arm_name} produced no JSON payload:\n{proc.stdout}")
        res = json.loads(marker_lines[-1].split("__ABL_JSON__:", 1)[1])
        arms_raw[arm_name] = res
        c325 = res["cliff"]["3.25x"]
        c350 = res["cliff"]["3.50x"]
        s46 = res["sustained_46hz_focal"]
        print(
            f"  -> R2={res['r2']['safe_bits_per_s']:.2f} b/s (seiz={res['r2']['seizure_pct']:.1f}%) | "
            f"R3={res['r3']['safe_bits_per_s']:.2f} b/s (seiz={res['r3']['seizure_pct']:.1f}%) | "
            f"Cliff 3.25x={c325['seizures']}/{c325['n_seeds']} 3.50x={c350['seizures']}/{c350['n_seeds']} | "
            f"46Hz foc={s46['focal_seizure_pct']:.1f}% pk={s46['peak_mode_Hz']:.1f}Hz",
            flush=True,
        )

    arms = _attach_deltas(arms_raw)
    payload: dict[str, Any] = {
        "protocol": {
            "n_trials": n_trials,
            "symbol_ticks": symbol_ticks,
            "cliff_seeds": cliff_seeds,
            "seed": seed,
            "elapsed_s": time.perf_counter() - t0,
        },
        "arms": arms,
    }
    out_json = out_dir / "ablation_summary.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[ablation] Wrote {out_json} in {payload['protocol']['elapsed_s']:.1f}s", flush=True)
    return payload


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Formal zero-ABI single-component ablation suite for writein-modem v7.")
    parser.add_argument("--out-dir", type=Path, default=Path("results"), help="Output directory (default: results)")
    parser.add_argument("--trials", type=int, default=240, help="Trials per Regime 2/3 evaluation (default: 240)")
    parser.add_argument("--symbol-ticks", type=int, default=140, help="Ticks per symbol (default: 140)")
    parser.add_argument("--cliff-seeds", type=int, default=10, help="Seeds per cliff gain (default: 10)")
    parser.add_argument("--seed", type=int, default=20261215, help="RNG seed")
    parser.add_argument("--lib-path", type=Path, default=None, help="Optional path to writein_core library")
    parser.add_argument("--worker-arm", type=str, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args.worker_arm is not None:
        res = _run_single_arm_worker(
            arm_name=args.worker_arm,
            n_trials=args.trials,
            symbol_ticks=args.symbol_ticks,
            cliff_seeds=args.cliff_seeds,
            seed=args.seed,
            lib_path_str=str(args.lib_path) if args.lib_path is not None else None,
        )
        print("__ABL_JSON__:" + json.dumps(res), flush=True)
        return

    run_ablation_suite(
        out_dir=args.out_dir,
        n_trials=args.trials,
        symbol_ticks=args.symbol_ticks,
        cliff_seeds=args.cliff_seeds,
        seed=args.seed,
        lib_path=args.lib_path,
    )


if __name__ == "__main__":
    main()
