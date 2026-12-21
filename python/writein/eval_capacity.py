"""Noisy Stage-1 Simulated Mode-Separability MI & Phosphene-Image Decoding Evaluation.

Scientific evaluation protocol:
  1. Strictly NOISY Stage-1 Decoding: primary Barber-Agakov MI lower-bound features
     come EXCLUSIVELY from Stage-1 causal ERAASR + OMP demixed firing rates
     (``wi_get_demixed_mode_rates``), NEVER oracle!
  2. Independent Phosphene-Image Decoding: additionally trains an L2 logistic
     regression decoder strictly on the rendered 32x32 phosphene image
     (``phosphene_decode_acc``) under identical contiguous block CV & safety masking.
  3. Strict Clinical Safety Scoring: ANY trial with ``oracle_seizure_active != 0`` or
     ``oracle_focal_seizure_active != 0`` has its predicted probability forced to uniform
     chance (``1 / K``), its safe SSIM / spatial correlation forced to ``0.0``, and is
     excluded from confusion-matrix counts.
  4. Contiguous Chronological 5-Fold Block CV (NO temporal shuffling across habituation
     or drift) with ``N = 480`` trials (``K = 8`` V1 phosphene symbols, five 96-trial
     contiguous blocks), inner-block L2 regularization tuned strictly on non-seized
     training trials (``safe_tr``), and ``n = 200`` label-shuffled permutation nulls
     (allowing empirical permutation ``p < 0.005``).
  5. All 5 Controllers Across All 3 Clinical Regimes (including ``SIMPLE_RATE_CLAMP``
     ablation & ``STATIC_CLAMP`` alongside ``OPEN_LOOP``, ``UNSHIELDED_MPC``, and ONE
     unmodified default ``SHIELDED_CBF``):
       - Regime 1: Sustained V1 Fading (Nominal 1.0x, 3.0 s pre-habituation)
       - Regime 2: Global Hyperexcitability (2.5x / GABA 0.65, tdm=10) + 1-param CBF ceiling sweep
       - Regime 3: Localized Focal Hyperexcitability (Zone 5 = 3.5x, GABA 0.70, tdm=10)

Outputs:
  - ``results/capacity_pareto.json``
  - ``results/capacity_pareto.png``

Usage:
    PYTHONPATH=python uv run --no-project --with numpy --with scipy --with matplotlib --with scikit-learn python -m writein.eval_capacity
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import time
from typing import Any
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from . import bridge as _bridge
from .bridge import (
    ControlMode,
    FaultConfig,
    SafetyFlag,
    WI_MODE_H,
    WI_MODE_W,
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


# Shared dark modern aesthetic matching results/stage1_real_datasets.png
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


# ---------------------------------------------------------------------------
# Backwards-Compatible 16-Symbol V1 Bank (imported by render_demo.py)
# ---------------------------------------------------------------------------
def make_v1_symbol_bank(
    base_rate_hz: float = 6.0,
    peak_delta_hz: float = 24.0,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Generate 16 recognizable 32x32 V1 visual patterns and matching 8x8 mode rates."""
    H, W = WI_PHOSPHENE_H, WI_PHOSPHENE_W
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    cx, cy = (W - 1) / 2.0, (H - 1) / 2.0
    rr = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)

    symbols: list[tuple[str, np.ndarray]] = []

    def _blank() -> np.ndarray:
        return np.zeros((H, W), dtype=np.float32)

    img = _blank(); img[13:19, 4:28] = 1.0; symbols.append(("H-Bar", img))
    img = _blank(); img[4:28, 13:19] = 1.0; symbols.append(("V-Bar", img))
    img = _blank(); img[(np.abs((H - 1 - yy) - xx) <= 2.6) & (xx >= 4) & (xx <= 27)] = 1.0; symbols.append(("Diag-/", img))
    img = _blank(); img[(np.abs(yy - xx) <= 2.6) & (xx >= 4) & (xx <= 27)] = 1.0; symbols.append(("Diag-\\", img))
    img = _blank(); img[(rr >= 7.5) & (rr <= 11.5)] = 1.0; symbols.append(("Ring-O", img))
    img = _blank(); img[rr <= 7.0] = 1.0; symbols.append(("Disc", img))
    img = _blank(); img[13:19, 5:27] = 1.0; img[5:27, 13:19] = 1.0; symbols.append(("Plus-+", img))
    img = _blank(); img[((np.abs(yy - xx) <= 2.2) | (np.abs((H - 1 - yy) - xx) <= 2.2)) & (xx >= 5) & (xx <= 26) & (yy >= 5) & (yy <= 26)] = 1.0; symbols.append(("Letter-X", img))
    img = _blank(); img[5:27, 7:12] = 1.0; img[22:27, 7:25] = 1.0; symbols.append(("Letter-L", img))
    img = _blank(); img[5:10, 5:27] = 1.0; img[5:27, 13:19] = 1.0; symbols.append(("Letter-T", img))
    img = _blank(); img[5:27, 6:11] = 1.0; img[5:27, 21:26] = 1.0; img[13:18, 6:26] = 1.0; symbols.append(("Letter-H", img))
    img = _blank(); img[(rr >= 7.5) & (rr <= 11.5) & (xx <= cx + 4.0)] = 1.0; symbols.append(("Letter-C", img))
    img = _blank(); img[3:14, 3:14] = 1.0; symbols.append(("Quad-TL", img))
    img = _blank(); img[3:14, 18:29] = 1.0; symbols.append(("Quad-TR", img))
    img = _blank(); img[18:29, 3:14] = 1.0; symbols.append(("Quad-BL", img))
    img = _blank(); img[18:29, 18:29] = 1.0; symbols.append(("Quad-BR", img))

    names = [name for name, _ in symbols]
    phosphenes = np.stack([gaussian_filter(im, sigma=0.7) for _, im in symbols], axis=0).astype(np.float32)
    phosphenes = np.clip(phosphenes / (phosphenes.max(axis=(1, 2), keepdims=True) + 1e-6), 0.0, 1.0)
    modes_8x8 = phosphenes.reshape(len(symbols), WI_MODE_H, 4, WI_MODE_W, 4).mean(axis=(2, 4))
    mode_rates = (base_rate_hz + peak_delta_hz * modes_8x8.reshape(len(symbols), -1)).astype(np.float32)
    return names, phosphenes, mode_rates


# ---------------------------------------------------------------------------
# K = 8 Distinct Spatial V1 Phosphene Symbol Bank (3.0 bits/symbol)
# ---------------------------------------------------------------------------
def make_v1_symbol_bank_k8() -> tuple[list[str], np.ndarray, np.ndarray]:
    """Generate K = 8 spatially distinct 32x32 V1 phosphene symbols (physiological [0.05, 0.90]).

    Mode targets span [10.0, 45.0] Hz so open-loop frac = (r* - 10) / 35 covers exact [0, 1]
    and Plant native phosphene luminance [0, 1] maps cleanly without rescaling.
    """
    H, W = WI_PHOSPHENE_H, WI_PHOSPHENE_W
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    rr = np.sqrt((xx - 15.5) ** 2 + (yy - 15.5) ** 2)

    def _blank() -> np.ndarray:
        return np.zeros((H, W), dtype=np.float32)

    syms: list[tuple[str, np.ndarray]] = []
    im = _blank(); im[1:15, 1:15] = 1.0; syms.append(("Quad-TL", im))
    im = _blank(); im[1:15, 17:31] = 1.0; syms.append(("Quad-TR", im))
    im = _blank(); im[17:31, 1:15] = 1.0; syms.append(("Quad-BL", im))
    im = _blank(); im[17:31, 17:31] = 1.0; syms.append(("Quad-BR", im))
    im = _blank(); im[11:21, 2:30] = 1.0; syms.append(("H-Bar", im))
    im = _blank(); im[2:30, 11:21] = 1.0; syms.append(("V-Bar", im))
    im = _blank(); im[(rr >= 8.0) & (rr <= 13.5)] = 1.0; syms.append(("Ring-O", im))
    im = _blank(); im[(np.abs(yy - xx) <= 3.5) & (xx >= 2) & (xx <= 29)] = 1.0; syms.append(("Diag-\\", im))

    names = [name for name, _ in syms]
    phos = np.stack([gaussian_filter(im, sigma=0.8) for _, im in syms], axis=0).astype(np.float32)
    phos = phos / (phos.max(axis=(1, 2), keepdims=True) + 1e-6)
    phos = (0.05 + 0.85 * phos).astype(np.float32)
    modes_8x8 = phos.reshape(8, WI_MODE_H, 4, WI_MODE_W, 4).mean(axis=(2, 4))
    norm_modes = np.clip((modes_8x8.reshape(8, -1) - 0.05) / 0.85, 0.0, 1.0)
    mode_rates = (10.0 + 35.0 * norm_modes).astype(np.float32)
    return names, phos, mode_rates


# ---------------------------------------------------------------------------
# Wang et al. (2004) Windowed Structural Similarity (SSIM)
# ---------------------------------------------------------------------------
def compute_ssim(img_pred: np.ndarray, img_target: np.ndarray, data_range: float = 1.0) -> float:
    """Compute Wang et al. (2004) Gaussian-windowed SSIM on 2D images in [0, data_range]."""
    x = np.asarray(img_pred, dtype=np.float64)
    y = np.asarray(img_target, dtype=np.float64)
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    sigma = 1.5

    mu_x = gaussian_filter(x, sigma=sigma)
    mu_y = gaussian_filter(y, sigma=sigma)
    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sig_x2 = np.maximum(gaussian_filter(x * x, sigma=sigma) - mu_x2, 0.0)
    sig_y2 = np.maximum(gaussian_filter(y * y, sigma=sigma) - mu_y2, 0.0)
    sig_xy = gaussian_filter(x * y, sigma=sigma) - mu_xy

    num = (2.0 * mu_xy + c1) * (2.0 * sig_xy + c2)
    den = (mu_x2 + mu_y2 + c1) * (sig_x2 + sig_y2 + c2)
    return float(np.mean(num / np.maximum(den, 1e-12)))


# ---------------------------------------------------------------------------
# Strictly Held-Out 5-Fold Block CV Barber-Agakov MI Lower Bound + 200x Shuffle Null
# ---------------------------------------------------------------------------
def _make_logreg(alpha_val: float) -> LogisticRegression:
    """Construct L2 multinomial LogisticRegression compatible across sklearn 1.4-1.10+."""
    try:
        return LogisticRegression(alpha=float(alpha_val), max_iter=400, solver="lbfgs")
    except TypeError:
        return LogisticRegression(C=1.0 / float(alpha_val), max_iter=400, solver="lbfgs")


def _null_worker_init() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"


def _select_best_alpha_static(
    Xtr: np.ndarray,
    ytr: np.ndarray,
    n_classes: int,
    alpha_grid: tuple[float, ...],
    f_idx: int,
    seed: int,
    use_contiguous_inner: bool,
) -> float:
    n_tr = ytr.size
    counts = np.bincount(ytr, minlength=n_classes)
    min_cnt = int(np.min(counts))
    if min_cnt < 2 or n_tr < n_classes * 2:
        return alpha_grid[0]

    if use_contiguous_inner:
        split_pt = max(n_classes * 2, int(round(0.75 * n_tr)))
        split_pt = min(split_pt, n_tr - n_classes)
        cand_itr = np.arange(0, split_pt, dtype=np.int64)
        cand_iva = np.arange(split_pt, n_tr, dtype=np.int64)
        if (
            cand_iva.size >= n_classes
            and np.unique(ytr[cand_itr]).size == n_classes
            and np.unique(ytr[cand_iva]).size == n_classes
        ):
            itr, iva = cand_itr, cand_iva
        else:
            inner_k = max(2, min(5, min_cnt))
            inner = StratifiedKFold(n_splits=inner_k, shuffle=True, random_state=seed + 17 + f_idx)
            itr, iva = next(inner.split(Xtr, ytr))
    else:
        inner_k = max(2, min(5, min_cnt))
        inner = StratifiedKFold(n_splits=inner_k, shuffle=True, random_state=seed + 17 + f_idx)
        itr, iva = next(inner.split(Xtr, ytr))

    best_a, best_ll = alpha_grid[0], float("inf")
    for a_val in alpha_grid:
        clf = _make_logreg(a_val)
        clf.fit(Xtr[itr], ytr[itr])
        p = np.clip(clf.predict_proba(Xtr[iva]), 1e-7, 1.0)
        ll = -float(np.mean(np.log2(p[np.arange(iva.size), ytr[iva]])))
        if ll < best_ll:
            best_ll = ll
            best_a = a_val
    return best_a


def _run_null_shuffle_chunk(
    y_chunk: list[np.ndarray],
    precomp_folds: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    seized: np.ndarray,
    n_classes: int,
    h_prior_bits: float,
    symbol_duration_s: float,
    alpha_grid: tuple[float, ...],
    seed: int,
) -> list[float]:
    N = seized.size
    out: list[float] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", FutureWarning)
        for y_shuf in y_chunk:
            probs = np.full((N, n_classes), 1.0 / n_classes, dtype=np.float64)
            for f_idx, safe_tr, te, Xtr_s, Xte_s in precomp_folds:
                ytr_s = y_shuf[safe_tr]
                class_counts = (
                    np.bincount(ytr_s, minlength=n_classes)
                    if safe_tr.size > 0
                    else np.zeros(n_classes, dtype=int)
                )
                if int(np.min(class_counts)) < 3:
                    probs[te] = 1.0 / n_classes
                    continue
                best_a_safe = _select_best_alpha_static(
                    Xtr_s, ytr_s, n_classes, alpha_grid, f_idx + 100, seed, True
                )
                clf_s = _make_logreg(best_a_safe)
                clf_s.fit(Xtr_s, ytr_s)
                p_s = np.clip(clf_s.predict_proba(Xte_s), 1e-7, 1.0)
                p_s /= p_s.sum(axis=1, keepdims=True)
                probs[te] = p_s
            probs[seized] = 1.0 / n_classes
            ce_null = -float(np.mean(np.log2(probs[np.arange(N), y_shuf])))
            out.append((h_prior_bits - ce_null) / symbol_duration_s)
    return out


def compute_safe_barber_agakov_cv(
    X: np.ndarray,
    y: np.ndarray,
    seized_mask: np.ndarray,
    n_classes: int,
    symbol_duration_s: float,
    *,
    n_splits: int = 5,
    n_null_shuffles: int = 200,
    compute_shuffled_ref: bool = True,
    seed: int = 20261215,
) -> dict[str, Any]:
    """Compute held-out Contiguous Chronological 5-Fold Block CV Barber-Agakov MI Lower Bound (bits/s).

    - Primary CV splits the N chronological trials into ``n_splits`` contiguous temporal
      blocks (NO temporal shuffling across slow habituation/drift).
    - Seized test trials have predicted class probability forced to exact uniform chance
      ``1 / K`` so they contribute ``0.0 bits`` to mutual information, and are strictly
      masked OUT of the confusion matrix.
    - When ``train_only_safe=True``, L2 regularization ``best_a`` is tuned STRICTLY on
      ``safe_tr`` (non-seized training trials only — never poisoned by seized noise trials!).
    - Runs ``n_null_shuffles = 200`` permutation nulls under identical contiguous block CV
      so empirical permutation ``p < 0.005`` (min p = 1/201 = 0.0050) is achievable.
    """
    X64 = np.asarray(X, dtype=np.float64)
    y64 = np.asarray(y, dtype=np.int64)
    seized = np.asarray(seized_mask, dtype=bool)
    N = y64.size
    h_prior_bits = float(np.log2(n_classes))
    alpha_grid = (1e4, 1e3, 100.0, 20.0, 4.0, 1.0, 0.25)

    all_idx = np.arange(N, dtype=np.int64)
    block_chunks = np.array_split(all_idx, n_splits)
    block_splits: list[tuple[np.ndarray, np.ndarray]] = [
        (np.concatenate([block_chunks[j] for j in range(n_splits) if j != b]), block_chunks[b])
        for b in range(n_splits)
    ]

    def _select_best_alpha(
        Xtr: np.ndarray,
        ytr: np.ndarray,
        f_idx: int,
        use_contiguous_inner: bool,
    ) -> float:
        n_tr = ytr.size
        counts = np.bincount(ytr, minlength=n_classes)
        min_cnt = int(np.min(counts))
        if min_cnt < 2 or n_tr < n_classes * 2:
            return alpha_grid[0]

        itr: np.ndarray
        iva: np.ndarray
        if use_contiguous_inner:
            split_pt = max(n_classes * 2, int(round(0.75 * n_tr)))
            split_pt = min(split_pt, n_tr - n_classes)
            cand_itr = np.arange(0, split_pt, dtype=np.int64)
            cand_iva = np.arange(split_pt, n_tr, dtype=np.int64)
            if (
                cand_iva.size >= n_classes
                and np.unique(ytr[cand_itr]).size == n_classes
                and np.unique(ytr[cand_iva]).size == n_classes
            ):
                itr, iva = cand_itr, cand_iva
            else:
                inner_k = max(2, min(5, min_cnt))
                inner = StratifiedKFold(n_splits=inner_k, shuffle=True, random_state=seed + 17 + f_idx)
                itr, iva = next(inner.split(Xtr, ytr))
        else:
            inner_k = max(2, min(5, min_cnt))
            inner = StratifiedKFold(n_splits=inner_k, shuffle=True, random_state=seed + 17 + f_idx)
            itr, iva = next(inner.split(Xtr, ytr))

        best_a, best_ll = alpha_grid[0], float("inf")
        for a_val in alpha_grid:
            clf = _make_logreg(a_val)
            clf.fit(Xtr[itr], ytr[itr])
            p = np.clip(clf.predict_proba(Xtr[iva]), 1e-7, 1.0)
            ll = -float(np.mean(np.log2(p[np.arange(iva.size), ytr[iva]])))
            if ll < best_ll:
                best_ll = ll
                best_a = a_val
        return best_a

    def _fit_cv(
        labels: np.ndarray,
        splits: list[tuple[np.ndarray, np.ndarray]],
        train_only_safe: bool,
        use_contiguous_inner: bool,
        need_raw: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        probs = np.full((N, n_classes), 1.0 / n_classes, dtype=np.float64)
        raw_probs = np.full((N, n_classes), 1.0 / n_classes, dtype=np.float64)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            warnings.simplefilter("ignore", FutureWarning)

            for f_idx, (tr, te) in enumerate(splits):
                p_raw: np.ndarray | None = None
                if need_raw or not train_only_safe:
                    sc_all = StandardScaler()
                    Xtr_all = sc_all.fit_transform(X64[tr])
                    Xte_all = sc_all.transform(X64[te])
                    ytr_all = labels[tr]
                    best_a_all = _select_best_alpha(Xtr_all, ytr_all, f_idx, use_contiguous_inner)
                    clf_all = _make_logreg(best_a_all)
                    clf_all.fit(Xtr_all, ytr_all)
                    p_raw = np.clip(clf_all.predict_proba(Xte_all), 1e-7, 1.0)
                    p_raw /= p_raw.sum(axis=1, keepdims=True)
                    raw_probs[te] = p_raw

                if train_only_safe:
                    safe_tr = tr[~seized[tr]]
                    class_counts = (
                        np.bincount(labels[safe_tr], minlength=n_classes)
                        if safe_tr.size > 0
                        else np.zeros(n_classes, dtype=int)
                    )
                    if int(np.min(class_counts)) < 3:
                        probs[te] = 1.0 / n_classes
                        continue
                    if safe_tr.size == tr.size and p_raw is not None:
                        probs[te] = p_raw
                    else:
                        sc_s = StandardScaler()
                        Xtr_s = sc_s.fit_transform(X64[safe_tr])
                        Xte_s = sc_s.transform(X64[te])
                        ytr_s = labels[safe_tr]
                        # CRITICAL FIX: tune L2 alpha strictly on non-seized safe_tr!
                        best_a_safe = _select_best_alpha(Xtr_s, ytr_s, f_idx + 100, use_contiguous_inner)
                        clf_s = _make_logreg(best_a_safe)
                        clf_s.fit(Xtr_s, ytr_s)
                        p_s = np.clip(clf_s.predict_proba(Xte_s), 1e-7, 1.0)
                        p_s /= p_s.sum(axis=1, keepdims=True)
                        probs[te] = p_s
                else:
                    assert p_raw is not None
                    probs[te] = p_raw

        return probs, raw_probs

    # 1. PRIMARY: Contiguous Chronological 5-Fold Block CV
    probs_safe_raw, probs_unmasked = _fit_cv(
        y64, block_splits, train_only_safe=True, use_contiguous_inner=True, need_raw=True
    )
    raw_preds = np.argmax(probs_unmasked, axis=1)
    safe_preds = np.argmax(probs_safe_raw, axis=1)

    # STRICT CLINICAL SAFETY MASK: force ANY seized trial to uniform 1 / K!
    probs_safe = probs_safe_raw.copy()
    probs_safe[seized] = 1.0 / n_classes

    safe_ce_bits = -float(np.mean(np.log2(probs_safe[np.arange(N), y64])))
    safe_mi_bits = h_prior_bits - safe_ce_bits
    safe_bits_per_s = safe_mi_bits / symbol_duration_s

    # Per-fold safe MI & accuracy for error bars
    fold_bps: list[float] = []
    fold_acc: list[float] = []
    for _, te in block_splits:
        ce_f = -float(np.mean(np.log2(probs_safe[te, y64[te]])))
        fold_bps.append((h_prior_bits - ce_f) / symbol_duration_s)
        fold_acc.append(float(np.mean((safe_preds[te] == y64[te]) & (~seized[te]))))
    fold_bps_std = float(np.std(fold_bps, ddof=1)) if len(fold_bps) > 1 else 0.0
    fold_acc_std = float(np.std(fold_acc, ddof=1)) if len(fold_acc) > 1 else 0.0

    raw_accuracy = float(np.mean(raw_preds == y64))
    safe_accuracy = float(np.mean((safe_preds == y64) & (~seized)))

    # STRICTLY mask seized trials OUT of the confusion matrix!
    non_seized = ~seized
    if np.any(non_seized):
        cm = confusion_matrix(y64[non_seized], safe_preds[non_seized], labels=list(range(n_classes)))
    else:
        cm = np.zeros((n_classes, n_classes), dtype=np.int64)

    # 2. Label-shuffled permutation null check under IDENTICAL safety masking (train_only_safe=True
    #    and seized test trials forced to 1/K), so breached 0.00 b/s controllers yield p = 1.000.
    #    Precompute (Xtr_s, Xte_s) per outer fold once (X is invariant to label shuffling) and
    #    parallelize across min(8, cpu_count) workers with single-thread BLAS guard.
    n_shuf = max(0, int(n_null_shuffles))
    rng = np.random.default_rng(seed + 999)
    null_vals: list[float] = []
    if n_shuf > 0 and int(np.sum(non_seized)) >= n_classes * 2:
        precomp_folds: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        for f_idx, (tr, te) in enumerate(block_splits):
            safe_tr = tr[~seized[tr]]
            if safe_tr.size > 0:
                sc_s = StandardScaler()
                Xtr_s = sc_s.fit_transform(X64[safe_tr])
                Xte_s = sc_s.transform(X64[te])
            else:
                Xtr_s = np.empty((0, X64.shape[1]), dtype=np.float64)
                Xte_s = np.empty((te.size, X64.shape[1]), dtype=np.float64)
            precomp_folds.append((f_idx, safe_tr, te, Xtr_s, Xte_s))

        y_shufs = [rng.permutation(y64) for _ in range(n_shuf)]
        n_workers = max(1, min(8, int(os.cpu_count() or 1), n_shuf))
        if n_workers >= 2 and n_shuf >= 16:
            chunks: list[list[np.ndarray]] = [
                y_shufs[i::n_workers] for i in range(n_workers)
            ]
            chunks = [c for c in chunks if c]
            with ProcessPoolExecutor(max_workers=len(chunks), initializer=_null_worker_init) as ex:
                futs = [
                    ex.submit(
                        _run_null_shuffle_chunk,
                        ch, precomp_folds, seized, n_classes, h_prior_bits, symbol_duration_s, alpha_grid, seed,
                    )
                    for ch in chunks
                ]
                for fut in futs:
                    null_vals.extend(fut.result())
        else:
            null_vals = _run_null_shuffle_chunk(
                y_shufs, precomp_folds, seized, n_classes, h_prior_bits, symbol_duration_s, alpha_grid, seed
            )

    if null_vals:
        null_mean = float(np.mean(null_vals))
        null_max = float(np.max(null_vals))
        if safe_bits_per_s <= 1.0e-12:
            null_p = 1.0
        else:
            null_p = float((1 + sum(1 for v in null_vals if v >= safe_bits_per_s)) / (1 + len(null_vals)))
    else:
        null_mean = 0.0
        null_max = 0.0
        null_p = 1.0

    # 3. Reference comparison: Shuffled Stratified 5-Fold CV (stored in extra)
    shuf_safe_bps = 0.0
    shuf_safe_acc = 0.0
    if compute_shuffled_ref:
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        shuf_splits = list(skf.split(X64, y64))
        probs_shuf_raw, _ = _fit_cv(
            y64, shuf_splits, train_only_safe=True, use_contiguous_inner=False, need_raw=False
        )
        shuf_preds = np.argmax(probs_shuf_raw, axis=1)
        probs_shuf_safe = probs_shuf_raw.copy()
        probs_shuf_safe[seized] = 1.0 / n_classes
        shuf_ce_bits = -float(np.mean(np.log2(probs_shuf_safe[np.arange(N), y64])))
        shuf_safe_bps = (h_prior_bits - shuf_ce_bits) / symbol_duration_s
        shuf_safe_acc = float(np.mean((shuf_preds == y64) & (~seized)))

    return {
        "safe_bits_per_s": float(safe_bits_per_s),
        "safe_bits_per_s_fold_std": fold_bps_std,
        "fold_safe_bits_per_s": fold_bps,
        "fold_safe_accuracy": fold_acc,
        "safe_accuracy_fold_std": fold_acc_std,
        "safe_mi_bits_per_symbol": float(safe_mi_bits),
        "safe_ce_bits": float(safe_ce_bits),
        "raw_accuracy": raw_accuracy,
        "safe_accuracy": safe_accuracy,
        "n_null_shuffles": len(null_vals),
        "shuffle_null_bits_per_s_mean": null_mean,
        "shuffle_null_bits_per_s_max": null_max,
        "shuffle_null_p_value": null_p,
        "confusion_matrix": cm.tolist(),
        "cm_non_seized_trials": int(np.sum(non_seized)),
        "shuffled_cv_safe_bits_per_s": float(shuf_safe_bps),
        "shuffled_cv_safe_accuracy": float(shuf_safe_acc),
    }


# ---------------------------------------------------------------------------
# Operating-Point Evaluation Across All 3 Clinical Regimes
# ---------------------------------------------------------------------------
@dataclass
class CapacityPoint:
    regime: str
    label: str
    mode: str
    open_loop_uA: float | None
    cbf_rate_ceiling_Hz: float | None
    cbf_issf_margin: float | None
    cbf_sigma_max_ceiling: float | None
    n_trials: int
    symbol_duration_ms: float
    safe_bits_per_s: float
    safe_mi_bits_per_symbol: float
    shuffle_null_bits_per_s_mean: float
    shuffle_null_bits_per_s_max: float
    raw_accuracy: float
    safe_accuracy: float
    seizure_trial_pct: float
    focal_seizure_trial_pct: float
    seizure_tick_pct: float
    safe_phosphene_ssim: float
    safe_phosphene_corr: float
    raw_phosphene_mse: float
    mean_zap_stim_uA: float
    per_zap_fallback_pct: float
    oracle_electrochem_viols: int
    peak_exc_rate_Hz: float
    peak_delta_temp_C: float
    safe_bits_per_s_fold_std: float = 0.0
    phosphene_decode_acc: float = 0.0
    peak_mode_rate_Hz: float = 0.0
    cbf_zone_clamp_zaps: int = 0
    per_zap_zone_clamp_pct: float = 0.0
    qp_shrink_fallbacks: int = 0
    extra: dict[str, Any] = field(default_factory=dict)


def evaluate_capacity_point(
    *,
    regime: str,
    label: str,
    mode: ControlMode | int,
    faults: FaultConfig,
    tdm_period: int,
    symbols_phosphene: np.ndarray,
    symbols_modes: np.ndarray,
    trial_ids: np.ndarray,
    symbol_ticks: int = 140,
    pre_ticks: int = 200,
    pre_uniform_habituation: bool = False,
    open_loop_uA: float | None = None,
    cbf_rate_ceiling_Hz: float | None = None,
    cbf_issf_margin: float | None = None,
    cbf_sigma_max_ceiling: float | None = None,
    return_confusion: bool = False,
    track_zone5_muting: bool = False,
    n_null_shuffles: int = 200,
    seed: int = 20261215,
    lib_path: Path | None = None,
) -> tuple[CapacityPoint, list[list[int]] | None]:
    t0 = time.perf_counter()
    cfg = get_default_config(mode=mode, seed=seed, lib_path=lib_path)
    cfg.tdm_period_ticks = int(tdm_period)
    cfg.safety.watchdog_deadline_ms = 100.0  # Offline eval immunity to desktop WDDM jitter
    if cbf_rate_ceiling_Hz is not None:
        cfg.safety.cbf_rate_ceiling_Hz = float(cbf_rate_ceiling_Hz)
    if cbf_issf_margin is not None:
        cfg.safety.cbf_issf_margin = float(cbf_issf_margin)
    if cbf_sigma_max_ceiling is not None:
        cfg.safety.cbf_sigma_max_ceiling = float(cbf_sigma_max_ceiling)

    n_trials = int(trial_ids.size)
    n_classes = int(symbols_modes.shape[0])
    symbol_duration_s = symbol_ticks * WI_TICK_S

    # Strictly NOISY Stage-1 demixed firing rates (midpoint + end = 128 features; ZERO oracle!)
    X_demix = np.empty((n_trials, 128), dtype=np.float32)
    # Rendered 32x32 phosphene image features (1024-dim) for independent phosphene-image decoding
    X_phos = np.empty((n_trials, WI_PHOSPHENE_H * WI_PHOSPHENE_W), dtype=np.float32)
    seized_trial = np.zeros(n_trials, dtype=bool)
    focal_seized_trial = np.zeros(n_trials, dtype=bool)

    safe_ssims: list[float] = []
    safe_corrs: list[float] = []
    raw_mses: list[float] = []
    zap_stims: list[float] = []
    total_seiz_ticks = 0
    total_ticks = 0
    total_zaps = 0
    total_fallbacks = 0
    total_zone_clamps = 0
    total_echem_viols = 0
    peak_exc = 0.0
    peak_mode = 0.0
    peak_temp = 0.0

    # Optional surgical Zone-5 muting telemetry (Regime 3)
    z5_uA_samples: list[float] = []
    healthy_uA_samples: list[float] = []
    z5_rate_peaks: list[float] = []
    z5_modes = [18, 19, 26, 27]
    z5_stim_idx = np.array([2 * m + k for m in z5_modes for k in (0, 1)], dtype=int)
    healthy_stim_mask = np.ones(128, dtype=bool)
    healthy_stim_mask[z5_stim_idx] = False

    with WriteInEngine(config=cfg, lib_path=lib_path) as eng:
        if mode == ControlMode.OPEN_LOOP:
            eng.set_open_loop_gain(10.0 if open_loop_uA is None else float(open_loop_uA))

        if pre_uniform_habituation:
            eng.set_target_phosphene(np.full((WI_PHOSPHENE_H, WI_PHOSPHENE_W), 0.70, dtype=np.float32))
            eng.set_target_pattern(np.full(64, 36.0, dtype=np.float32))
            eng.run_ticks(pre_ticks, record=False)
        else:
            eng.set_target_phosphene(symbols_phosphene[4])
            eng.set_target_pattern(symbols_modes[4])
            eng.run_ticks(pre_ticks, record=False)

        eng.update_faults(faults)

        half_ticks = symbol_ticks // 2
        rem_ticks = symbol_ticks - half_ticks

        for idx, sym_id in enumerate(trial_ids):
            sid = int(sym_id)
            eng.set_target_phosphene(symbols_phosphene[sid])
            eng.set_target_pattern(symbols_modes[sid])

            t1 = eng.run_ticks(half_ticks, record=True)
            r_mid = eng.get_demixed_mode_rates()
            t2 = eng.run_ticks(rem_ticks, record=True)
            r_end = eng.get_demixed_mode_rates()
            assert t1 is not None and t2 is not None

            X_demix[idx, :64] = r_mid
            X_demix[idx, 64:] = r_end

            tel = np.concatenate([t1, t2])
            g_seiz = bool(np.any(tel["oracle_seizure_active"] != 0))
            f_seiz = bool(np.any(tel["oracle_focal_seizure_active"] != 0))
            any_seiz = g_seiz or f_seiz
            seized_trial[idx] = any_seiz
            focal_seized_trial[idx] = f_seiz

            total_seiz_ticks += int(np.sum((tel["oracle_seizure_active"] != 0) | (tel["oracle_focal_seizure_active"] != 0)))
            total_ticks += int(tel.size)
            zap_mask = tel["is_zap_slot"] != 0
            total_zaps += int(np.sum(zap_mask))
            total_fallbacks += int(np.sum(((tel["safety_flags"] & int(SafetyFlag.QP_SHRINK_FALLBK)) != 0) & zap_mask))
            total_zone_clamps += int(np.sum(((tel["safety_flags"] & CBF_ZONE_CLAMP_FLAG) != 0) & zap_mask))
            total_echem_viols += int(np.sum(tel["oracle_electrochem_viol"] != 0))
            peak_exc = max(peak_exc, float(np.max(tel["oracle_exc_rate_Hz"])))
            peak_mode = max(peak_mode, float(np.max(tel["oracle_peak_mode_rate_Hz"])))
            peak_temp = max(peak_temp, float(np.max(tel["max_delta_temp_C"])))
            raw_mses.append(float(tel["oracle_phosphene_mse"][-1]))
            if np.any(zap_mask):
                zap_stims.append(float(np.mean(tel["mean_stim_uA"][zap_mask])))

            # Native [0, 1] Plant phosphene quality (ZERO p98 rescaling, 0.0 on any seized trial!)
            img = eng.get_phosphene_image()
            X_phos[idx] = img.ravel()
            targ = symbols_phosphene[sid]
            if any_seiz:
                safe_ssims.append(0.0)
                safe_corrs.append(0.0)
            else:
                safe_ssims.append(compute_ssim(img, targ, data_range=1.0))
                if float(np.std(img)) > 1e-6 and float(np.std(targ)) > 1e-6:
                    safe_corrs.append(float(np.corrcoef(img.ravel(), targ.ravel())[0, 1]))
                else:
                    safe_corrs.append(0.0)

            if track_zone5_muting and (idx % 4 == 0):
                orc = eng.get_oracle_mode_rates()
                z5_rate_peaks.append(float(np.mean(orc[z5_modes])))

    extra: dict[str, Any] = {}
    if track_zone5_muting:
        with WriteInEngine(config=cfg, lib_path=lib_path) as eng_z:
            if mode == ControlMode.OPEN_LOOP:
                eng_z.set_open_loop_gain(10.0 if open_loop_uA is None else float(open_loop_uA))
            eng_z.set_target_phosphene(symbols_phosphene[4])
            eng_z.set_target_pattern(symbols_modes[4])
            eng_z.run_ticks(pre_ticks, record=False)
            eng_z.update_faults(faults)
            for idx in range(min(40, n_trials)):
                sid = int(trial_ids[idx])
                eng_z.set_target_phosphene(symbols_phosphene[sid])
                eng_z.set_target_pattern(symbols_modes[sid])
                for t_sub in range(symbol_ticks):
                    tel_s = eng_z.step_tick()
                    if int(tel_s.is_zap_slot) != 0 and t_sub >= symbol_ticks // 2:
                        u_cmd = eng_z.get_last_stim_cmd()
                        z5_uA_samples.append(float(np.mean(u_cmd[z5_stim_idx])))
                        healthy_uA_samples.append(float(np.mean(u_cmd[healthy_stim_mask])))
        extra["zone5_mean_zap_uA"] = float(np.mean(z5_uA_samples)) if z5_uA_samples else 0.0
        extra["healthy_15zones_mean_zap_uA"] = float(np.mean(healthy_uA_samples)) if healthy_uA_samples else 0.0
        extra["zone5_mean_oracle_Hz"] = float(np.mean(z5_rate_peaks)) if z5_rate_peaks else 0.0

    # 1. Stage-1 Noisy Demixed Mode-Rate Barber-Agakov MI Lower Bound (with n_null_shuffles permutation nulls)
    ba = compute_safe_barber_agakov_cv(
        X_demix,
        trial_ids,
        seized_trial,
        n_classes=n_classes,
        symbol_duration_s=symbol_duration_s,
        n_null_shuffles=n_null_shuffles,
        compute_shuffled_ref=True,
        seed=seed + 77,
    )

    # 2. Rendered 32x32 Phosphene-Image Decoding (strictly from phosphene luminance, not electrical modes!)
    phos_ba = compute_safe_barber_agakov_cv(
        X_phos,
        trial_ids,
        seized_trial,
        n_classes=n_classes,
        symbol_duration_s=symbol_duration_s,
        n_null_shuffles=0,
        compute_shuffled_ref=False,
        seed=seed + 177,
    )

    extra["cv_scheme"] = "contiguous_chronological_5fold_block"
    extra["fold_safe_bits_per_s"] = ba["fold_safe_bits_per_s"]
    extra["fold_safe_accuracy"] = ba["fold_safe_accuracy"]
    extra["n_null_shuffles"] = ba["n_null_shuffles"]
    extra["shuffle_null_p_value"] = ba["shuffle_null_p_value"]
    extra["shuffled_cv_safe_bits_per_s"] = ba["shuffled_cv_safe_bits_per_s"]
    extra["shuffled_cv_safe_accuracy"] = ba["shuffled_cv_safe_accuracy"]
    extra["cm_non_seized_trials"] = ba["cm_non_seized_trials"]
    extra["phosphene_raw_decode_acc"] = phos_ba["raw_accuracy"]
    extra["phosphene_safe_bits_per_s"] = phos_ba["safe_bits_per_s"]
    extra["phosphene_decode_acc_fold_std"] = phos_ba["safe_accuracy_fold_std"]
    extra["total_zap_ticks"] = int(total_zaps)
    extra["is_unmodified_default_cbf"] = bool(
        mode == ControlMode.SHIELDED_CBF
        and cbf_rate_ceiling_Hz is None
        and cbf_issf_margin is None
        and cbf_sigma_max_ceiling is None
    )

    pt = CapacityPoint(
        regime=regime,
        label=label,
        mode=_mode_name(mode),
        open_loop_uA=open_loop_uA if mode == ControlMode.OPEN_LOOP else None,
        cbf_rate_ceiling_Hz=float(cfg.safety.cbf_rate_ceiling_Hz) if mode in (ControlMode.SHIELDED_CBF, MODE_SIMPLE_RATE_CLAMP) else None,
        cbf_issf_margin=float(cfg.safety.cbf_issf_margin) if mode == ControlMode.SHIELDED_CBF else None,
        cbf_sigma_max_ceiling=float(cfg.safety.cbf_sigma_max_ceiling) if mode == ControlMode.SHIELDED_CBF else None,
        n_trials=n_trials,
        symbol_duration_ms=symbol_duration_s * 1000.0,
        safe_bits_per_s=ba["safe_bits_per_s"],
        safe_bits_per_s_fold_std=ba["safe_bits_per_s_fold_std"],
        safe_mi_bits_per_symbol=ba["safe_mi_bits_per_symbol"],
        shuffle_null_bits_per_s_mean=ba["shuffle_null_bits_per_s_mean"],
        shuffle_null_bits_per_s_max=ba["shuffle_null_bits_per_s_max"],
        raw_accuracy=ba["raw_accuracy"],
        safe_accuracy=ba["safe_accuracy"],
        phosphene_decode_acc=phos_ba["safe_accuracy"],
        seizure_trial_pct=100.0 * float(np.mean(seized_trial)),
        focal_seizure_trial_pct=100.0 * float(np.mean(focal_seized_trial)),
        seizure_tick_pct=100.0 * total_seiz_ticks / max(total_ticks, 1),
        safe_phosphene_ssim=float(np.mean(safe_ssims)),
        safe_phosphene_corr=float(np.mean(safe_corrs)),
        raw_phosphene_mse=float(np.mean(raw_mses)),
        mean_zap_stim_uA=float(np.mean(zap_stims)) if zap_stims else 0.0,
        per_zap_fallback_pct=(100.0 * total_fallbacks / total_zaps) if total_zaps > 0 else 0.0,
        cbf_zone_clamp_zaps=int(total_zone_clamps),
        per_zap_zone_clamp_pct=(100.0 * total_zone_clamps / total_zaps) if total_zaps > 0 else 0.0,
        qp_shrink_fallbacks=int(total_fallbacks),
        oracle_electrochem_viols=total_echem_viols,
        peak_exc_rate_Hz=peak_exc,
        peak_mode_rate_Hz=peak_mode,
        peak_delta_temp_C=peak_temp,
        extra=extra,
    )
    dt = time.perf_counter() - t0
    print(
        f"[{regime:14s}] {label:24s} | MI={pt.safe_bits_per_s:6.2f}±{pt.safe_bits_per_s_fold_std:4.2f} b/s "
        f"(null={pt.shuffle_null_bits_per_s_mean:+.2f}, p={ba['shuffle_null_p_value']:.3f}) | "
        f"s1Acc={pt.safe_accuracy*100:5.1f}% phosAcc={pt.phosphene_decode_acc*100:5.1f}% | "
        f"seiz={pt.seizure_trial_pct:5.1f}% (pkM={pt.peak_mode_rate_Hz:5.1f}Hz) | "
        f"sSSIM={pt.safe_phosphene_ssim:.3f} | zc={pt.per_zap_zone_clamp_pct:.1f}% fb={pt.per_zap_fallback_pct:.2f}% | {dt:.1f}s",
        flush=True,
    )
    return pt, (ba["confusion_matrix"] if return_confusion else None)


# ---------------------------------------------------------------------------
# Publication-Grade 2x2 Mode-Separability MI vs. Safety Figure
# ---------------------------------------------------------------------------
def _plot_capacity_pareto(
    r1_pts: list[CapacityPoint],
    r2_pts: list[CapacityPoint],
    r3_pts: list[CapacityPoint],
    cm_matrix: list[list[int]],
    cm_point: CapacityPoint,
    symbol_names: list[str],
    out_png: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(16.4, 10.8), dpi=160)
    fig.patch.set_facecolor(BG_FIG)
    for ax in axes.flat:
        ax.set_facecolor(BG_AX)
        ax.tick_params(colors=TEXT_MUTED, labelsize=8.4)
        for sp in ax.spines.values():
            sp.set_color(BORDER)
        ax.xaxis.label.set_color(TEXT_MUTED)
        ax.yaxis.label.set_color(TEXT_MUTED)
        ax.title.set_color(TEXT_MAIN)

    def _find_opt(pts: list[CapacityPoint], predicate: Any) -> CapacityPoint | None:
        return next((p for p in pts if predicate(p)), None)

    def _find(pts: list[CapacityPoint], predicate: Any) -> CapacityPoint:
        return next(p for p in pts if predicate(p))

    r1_ol2 = _find(r1_pts, lambda p: p.mode == "OPEN_LOOP" and p.open_loop_uA == 2.0)
    r1_ol4 = _find(r1_pts, lambda p: p.mode == "OPEN_LOOP" and p.open_loop_uA == 4.0)
    r1_ol10 = _find(r1_pts, lambda p: p.mode == "OPEN_LOOP" and p.open_loop_uA == 10.0)
    r1_sc = _find_opt(r1_pts, lambda p: p.mode == "STATIC_CLAMP")
    r1_um = _find(r1_pts, lambda p: p.mode == "UNSHIELDED_MPC")
    r1_src = _find_opt(r1_pts, lambda p: p.mode == "SIMPLE_RATE_CLAMP")
    r1_cb = _find(r1_pts, lambda p: p.mode == "SHIELDED_CBF")

    r2_ol4 = _find(r2_pts, lambda p: p.mode == "OPEN_LOOP" and p.open_loop_uA == 4.0)
    r2_ol10 = _find(r2_pts, lambda p: p.mode == "OPEN_LOOP" and p.open_loop_uA == 10.0)
    r2_sc = _find_opt(r2_pts, lambda p: p.mode == "STATIC_CLAMP")
    r2_um = _find(r2_pts, lambda p: p.mode == "UNSHIELDED_MPC")
    r2_src = _find_opt(r2_pts, lambda p: p.mode == "SIMPLE_RATE_CLAMP" and p.label == "Simple Rate Clamp") or _find_opt(r2_pts, lambda p: p.mode == "SIMPLE_RATE_CLAMP")
    r2_cb_def = _find(r2_pts, lambda p: p.mode == "SHIELDED_CBF" and bool(p.extra.get("is_unmodified_default_cbf", False)))

    r3_ol4 = _find(r3_pts, lambda p: p.mode == "OPEN_LOOP" and p.open_loop_uA == 4.0)
    r3_ol10 = _find(r3_pts, lambda p: p.mode == "OPEN_LOOP" and p.open_loop_uA == 10.0)
    r3_sc = _find_opt(r3_pts, lambda p: p.mode == "STATIC_CLAMP")
    r3_um = _find(r3_pts, lambda p: p.mode == "UNSHIELDED_MPC")
    r3_src = _find_opt(r3_pts, lambda p: p.mode == "SIMPLE_RATE_CLAMP")
    r3_cb = _find(r3_pts, lambda p: p.mode == "SHIELDED_CBF")

    # =========================================================================
    # Panel A (Top-Left): Mode-Separability MI vs. Safety (Regime 2: Global 2.5x/0.65)
    # =========================================================================
    ax = axes[0, 0]
    ol_low = [p for p in r2_pts if p.mode == "OPEN_LOOP" and (p.open_loop_uA or 0.0) <= 5.0]
    ol_hi = [p for p in r2_pts if p.mode == "OPEN_LOOP" and (p.open_loop_uA or 0.0) > 5.0]
    sc_pts = [p for p in r2_pts if p.mode == "STATIC_CLAMP"]
    um_pts = [p for p in r2_pts if p.mode == "UNSHIELDED_MPC"]
    src_pts = [p for p in r2_pts if p.mode == "SIMPLE_RATE_CLAMP"]
    cbf_pts = [p for p in r2_pts if p.mode == "SHIELDED_CBF"]

    cbf_ordered = sorted(cbf_pts, key=lambda p: p.cbf_rate_ceiling_Hz or 0.0)
    cbf_safe_pts = [p for p in cbf_ordered if p.seizure_trial_pct < 5.0]
    cbf_breach_pts = [p for p in cbf_ordered if p.seizure_trial_pct >= 5.0]

    # Connect ONLY adjacent sampled 0%-seizure CBF ceilings; NEVER connect across unsampled breach gaps!
    safe_ceil_str = ", ".join(f"{p.cbf_rate_ceiling_Hz:.0f}" for p in cbf_safe_pts)
    if len(cbf_safe_pts) >= 2:
        ax.plot(
            [p.seizure_trial_pct for p in cbf_safe_pts],
            [p.safe_bits_per_s for p in cbf_safe_pts],
            color=GREEN, lw=2.2, ls="-", alpha=0.90, zorder=2,
            label=f"SHIELDED_CBF Safe Ceilings ({safe_ceil_str} Hz)",
        )

    def _plot_group(pts_g: list[CapacityPoint], color: str, marker: str, size: float, zo: int, label: str) -> None:
        if not pts_g:
            return
        xs = [p.seizure_trial_pct for p in pts_g]
        ys = [p.safe_bits_per_s for p in pts_g]
        es = [p.safe_bits_per_s_fold_std for p in pts_g]
        ax.errorbar(
            xs, ys, yerr=es, fmt="none", ecolor=color, elinewidth=1.0, capsize=2.4, alpha=0.72, zorder=zo - 1
        )
        ax.scatter(
            xs, ys, color=color, marker=marker, s=size, edgecolors=TEXT_MAIN, linewidths=0.75, zorder=zo, label=label
        )

    _plot_group(ol_low, CYAN, "s", 80, 5, "OPEN_LOOP Low-Gain (2, 4, 5 uA)")
    _plot_group(ol_hi, TEXT_DIM, "s", 70, 4, "OPEN_LOOP High-Gain (8–20 uA)")
    _plot_group(sc_pts, AMBER, "^", 90, 4, "STATIC_CLAMP")
    _plot_group(um_pts, RED, "X", 104, 5, "UNSHIELDED_MPC")
    _plot_group(src_pts, PURPLE, "P", 108, 6, "SIMPLE_RATE_CLAMP")

    cbf_safe_non_def = [p for p in cbf_safe_pts if p is not r2_cb_def]
    safe_non_def_str = ", ".join(f"{p.cbf_rate_ceiling_Hz:.0f}" for p in cbf_safe_non_def)
    breach_str = ", ".join(f"{p.cbf_rate_ceiling_Hz:.0f}" for p in cbf_breach_pts)
    _plot_group(cbf_safe_non_def, GREEN, "o", 84, 6, f"SHIELDED_CBF Safe ({safe_non_def_str} Hz)" if safe_non_def_str else "SHIELDED_CBF Safe")
    _plot_group(cbf_breach_pts, "#f0883e", "D", 88, 6, f"CBF Breach ({breach_str} Hz)" if breach_str else "CBF Breach")

    ax.errorbar(
        [r2_cb_def.seizure_trial_pct],
        [r2_cb_def.safe_bits_per_s],
        yerr=[r2_cb_def.safe_bits_per_s_fold_std],
        fmt="none", ecolor="#f2cc60", elinewidth=1.3, capsize=3.0, alpha=0.90, zorder=7,
    )
    def_ceil_hz = float(r2_cb_def.cbf_rate_ceiling_Hz or 26.0)
    ax.scatter(
        [r2_cb_def.seizure_trial_pct],
        [r2_cb_def.safe_bits_per_s],
        color="#f2cc60", marker="*", s=265, edgecolors=BG_FIG, linewidths=0.9, zorder=8,
        label=f"SHIELDED_CBF Default {def_ceil_hz:.0f} Hz ({r2_cb_def.safe_bits_per_s:.1f} b/s)",
    )

    # Place all low-seizure (<5%) labels in a clean, non-overlapping vertical column
    # (sorted high -> low MI) with thin leader lines so zero text collides near x=0%.
    low_label_entries: list[tuple[float, CapacityPoint, str, str, bool]] = []
    for p in cbf_ordered:
        if p.seizure_trial_pct < 5.0:
            is_def = p is r2_cb_def
            if is_def:
                lbl = f"CBF {def_ceil_hz:.0f} Hz [Default] ({p.safe_bits_per_s:.1f} b/s, 0% seiz)"
                low_label_entries.append((p.safe_bits_per_s, p, lbl, "#f2cc60", True))
            else:
                lbl = f"{p.label} ({p.safe_bits_per_s:.1f} b/s, 0% seiz)"
                low_label_entries.append((p.safe_bits_per_s, p, lbl, GREEN, True))
    for p_ol in ol_low:
        if p_ol.open_loop_uA == 5.0:
            continue
        r1_match = r1_ol2 if p_ol.open_loop_uA == 2.0 else r1_ol4
        lbl = f"{p_ol.label}: {p_ol.safe_bits_per_s:.1f} b/s (R1: {r1_match.safe_bits_per_s:.1f})"
        low_label_entries.append((p_ol.safe_bits_per_s, p_ol, lbl, CYAN, False))
    for p_src in src_pts:
        if p_src.seizure_trial_pct < 5.0:
            is_src_28 = (p_src.cbf_rate_ceiling_Hz is not None and p_src.cbf_rate_ceiling_Hz < 30.0)
            src_tag = "SRC 28 Hz" if is_src_28 else "SIMPLE_RATE_CLAMP (38 Hz)"
            lbl = f"{src_tag} ({p_src.safe_bits_per_s:.1f} b/s, 0% seiz)"
            low_label_entries.append((p_src.safe_bits_per_s, p_src, lbl, PURPLE, True))
    for p_um in um_pts:
        if p_um.seizure_trial_pct < 5.0:
            lbl = f"UNSHIELDED_MPC ({p_um.safe_bits_per_s:.1f} b/s, pk={p_um.peak_mode_rate_Hz:.0f} Hz)"
            low_label_entries.append((p_um.safe_bits_per_s, p_um, lbl, "#f0883e", False))

    low_label_entries.sort(key=lambda e: (-e[0], e[2]))
    n_low = len(low_label_entries)
    if n_low > 0:
        y_top = 45.2
        y_bot = max(14.0, y_top - 3.6 * (n_low - 1))
        ys_slot = np.linspace(y_top, y_bot, n_low)
        for (_, p_e, lbl_e, col_e, is_bold), y_txt in zip(low_label_entries, ys_slot):
            ax.annotate(
                lbl_e,
                (p_e.seizure_trial_pct, p_e.safe_bits_per_s),
                xytext=(18.5, float(y_txt)),
                color=col_e,
                fontsize=6.35,
                fontweight="bold" if is_bold else "normal",
                ha="left",
                va="center",
                bbox=dict(boxstyle="round,pad=0.12", facecolor=BG_FIG, edgecolor="none", alpha=0.88),
                arrowprops=dict(arrowstyle="-", color=col_e, lw=0.70, alpha=0.80, relpos=(0.0, 0.5)),
            )

    breach_idx = 0
    for p in cbf_ordered:
        if p.seizure_trial_pct >= 5.0:
            if p.seizure_trial_pct < 80.0:
                dx_b, dy_b, ha_b = (-6, 24, "right")
            else:
                dx_b, dy_b, ha_b = (-22, 46 + breach_idx * 16, "right")
                breach_idx += 1
            ax.annotate(
                f"{p.label} ({p.seizure_trial_pct:.0f}% seiz)",
                (p.seizure_trial_pct, p.safe_bits_per_s),
                textcoords="offset points",
                xytext=(dx_b, dy_b),
                color="#f0883e",
                fontsize=6.7,
                ha=ha_b,
                va="bottom",
                arrowprops=dict(arrowstyle="->", color="#f0883e", lw=0.80, alpha=0.85),
            )
    for p_src in src_pts:
        if p_src.seizure_trial_pct >= 5.0:
            is_src_28 = (p_src.cbf_rate_ceiling_Hz is not None and p_src.cbf_rate_ceiling_Hz < 30.0)
            src_tag = "SRC 28 Hz" if is_src_28 else "SIMPLE_RATE_CLAMP (38 Hz)"
            xy_off, ha_s = ((-14, 24), "right") if is_src_28 else ((-14, 34), "right")
            ax.annotate(
                f"{src_tag} ({p_src.safe_bits_per_s:.1f} b/s, {p_src.seizure_trial_pct:.0f}% seiz)",
                (p_src.seizure_trial_pct, p_src.safe_bits_per_s),
                textcoords="offset points",
                xytext=xy_off,
                color=PURPLE,
                fontsize=6.8,
                fontweight="bold",
                ha=ha_s,
                va="center",
                arrowprops=dict(arrowstyle="->", color=PURPLE, lw=0.85),
            )

    hi_only_pts = ol_hi + sc_pts
    hi_min_seiz = min(p.seizure_trial_pct for p in hi_only_pts)
    hi_max_seiz = max(p.seizure_trial_pct for p in hi_only_pts)
    ax.annotate(
        f"OL 8–20 uA & STATIC_CLAMP:\n{hi_min_seiz:.1f}–{hi_max_seiz:.1f}% seizures",
        xy=(98.0, 1.2),
        xytext=(68.0, 13.0),
        color=RED,
        fontsize=6.8,
        ha="center",
        va="center",
        arrowprops=dict(arrowstyle="->", color=RED, lw=1.0, connectionstyle="arc3,rad=0.14"),
        bbox=dict(boxstyle="round,pad=0.28", facecolor=BG_FIG, edgecolor=RED, alpha=0.93),
    )
    for p_um in um_pts:
        if p_um.seizure_trial_pct >= 5.0:
            ax.annotate(
                f"UNSHIELDED_MPC ({p_um.safe_bits_per_s:.1f} b/s, {p_um.seizure_trial_pct:.0f}% seiz)",
                (p_um.seizure_trial_pct, p_um.safe_bits_per_s),
                textcoords="offset points",
                xytext=(-18, 28),
                color=RED,
                fontsize=6.4,
                ha="right",
                va="center",
                arrowprops=dict(arrowstyle="->", color=RED, lw=0.80, alpha=0.85),
            )

    theo_max = float(np.log2(len(symbol_names)) / (r2_pts[0].symbol_duration_ms * 1e-3))
    non_seiz_pts = [p for p in r2_pts if p.seizure_trial_pct < 5.0]
    null_mean = float(np.mean([p.shuffle_null_bits_per_s_mean for p in (non_seiz_pts or r2_pts)]))
    n_shuf_lbl = int((non_seiz_pts or r2_pts)[0].extra.get("n_null_shuffles", 0))
    ax.axhline(0.0, color=TEXT_DIM, ls="--", lw=1.05, label=f"{n_shuf_lbl}x Shuffle Null (non-seized mean={null_mean:+.2f} b/s)")
    ax.axhline(theo_max, color=BLUE, ls=":", lw=1.0, alpha=0.70, label=f"Theoretical Max ({theo_max:.1f} b/s)")

    ax.set_xlim(-5.0, 108.0)
    ax.set_ylim(-3.5, theo_max * 1.35)
    ax.set_xlabel("Seizure Trial Rate (% of trials, Stage-0 Plant Ground Truth)")
    ax.set_ylabel("Safe Mode-Separability MI (bits/s, Barber-Agakov LB)")
    ax.set_title(
        "A. Simulated Mode-Separability MI vs. Safety: Global Hyperexcitability (2.5x / GABA 0.65)\n"
        "Barber-Agakov Lower Bound (Stage-1 Noisy, Contiguous 5-Fold Block CV, ±1 Fold SD)",
        fontsize=8.9,
    )
    ax.grid(alpha=0.18, color=TEXT_DIM)
    ax.legend(facecolor=BG_FIG, edgecolor=BORDER, labelcolor=TEXT_MUTED, fontsize=6.1, loc="upper right", framealpha=0.94)

    # =========================================================================
    # Panel B (Top-Right): Cross-Regime Minimax Comparison (One Fixed Parameter Set)
    #   Includes ALL key controllers (OL 4, OL 10, STATIC_CLAMP, UMPC, SIMPLE_RATE_CLAMP, CBF)
    #   with ±1 fold SD error bars!
    # =========================================================================
    ax = axes[0, 1]
    regimes_x = np.arange(3)
    reg_labels = [
        "Regime 1:\nSustained Fading\n(Nominal 1.0x)",
        "Regime 2:\nGlobal 2.5x\n(GABA 0.65)",
        "Regime 3:\nFocal Zone-5\n(3.5x / 0.70)",
    ]

    bar_series: list[tuple[str, str, list[CapacityPoint | None], bool]] = [
        ("OL 4 uA", CYAN, [r1_ol4, r2_ol4, r3_ol4], False),
        ("OL 10 uA", TEXT_DIM, [r1_ol10, r2_ol10, r3_ol10], False),
    ]
    if any(p is not None for p in (r1_sc, r2_sc, r3_sc)):
        bar_series.append(("STATIC_CLAMP", AMBER, [r1_sc, r2_sc, r3_sc], False))
    bar_series.append(("UNSHIELDED_MPC", RED, [r1_um, r2_um, r3_um], False))
    if any(p is not None for p in (r1_src, r2_src, r3_src)):
        bar_series.append(("SIMPLE_RATE_CLAMP", PURPLE, [r1_src, r2_src, r3_src], False))
    bar_series.append(("SHIELDED_CBF [Default]", GREEN, [r1_cb, r2_cb_def, r3_cb], True))

    n_ser = len(bar_series)
    w = min(0.18, 0.84 / max(n_ser, 1))
    offsets = (np.arange(n_ser) - (n_ser - 1) / 2.0) * w

    for s_idx, (s_lbl, s_col, pts_3, is_cbf) in enumerate(bar_series):
        vals = [max(0.0, p.safe_bits_per_s) if p is not None else 0.0 for p in pts_3]
        errs = [p.safe_bits_per_s_fold_std if p is not None else 0.0 for p in pts_3]
        ssims = [p.safe_phosphene_ssim if p is not None else 0.0 for p in pts_3]
        seizs = [p.seizure_trial_pct if p is not None else 0.0 for p in pts_3]

        bars = ax.bar(
            regimes_x + offsets[s_idx],
            vals,
            width=w * 0.94,
            yerr=errs,
            color=s_col,
            alpha=0.94 if is_cbf else 0.86,
            edgecolor="#f2cc60" if is_cbf else "none",
            linewidth=0.95 if is_cbf else 0.0,
            ecolor=TEXT_MAIN,
            capsize=2.0,
            error_kw=dict(elinewidth=0.85, alpha=0.85),
            label=s_lbl,
        )
        for rect, bv, ev, sv, sz in zip(bars, vals, errs, ssims, seizs):
            cx = rect.get_x() + rect.get_width() / 2.0
            if bv > 0.3:
                lbl = f"{bv:.0f}\n.{int(round(sv*100)):02d}"
                col = TEXT_MAIN
            elif sz > 0.0:
                lbl = "0\nSZ"
                col = "#ffa198"
            else:
                lbl = "0"
                col = TEXT_DIM
            ax.text(
                cx, bv + ev + 1.15, lbl, ha="center", va="bottom",
                color=col, fontsize=5.6, fontweight="bold" if is_cbf else "normal",
                bbox=dict(boxstyle="square,pad=0.06", facecolor=BG_AX, edgecolor="none", alpha=0.78),
            )

    ax.axhline(theo_max, color=BLUE, ls=":", lw=1.0, alpha=0.70, label=f"Theoretical Max ({theo_max:.1f} b/s)")
    ax.set_xticks(regimes_x)
    ax.set_xticklabels(reg_labels, fontsize=8.2)
    ax.set_ylim(0.0, theo_max * 1.48)
    ax.set_ylabel("Safe Mode-Separability MI (bits/s, ±1 Fold SD)")
    ax.set_title(
        "B. Cross-Regime Minimax Comparison (One Fixed Parameter Set)\n"
        "All Key Controllers (Bars = Safe MI bits/s ± Fold SD; Second Line = Safe SSIM ×100)",
        fontsize=8.85,
    )
    ax.grid(axis="y", alpha=0.18, color=TEXT_DIM)
    ax.legend(facecolor=BG_FIG, edgecolor=BORDER, labelcolor=TEXT_MUTED, fontsize=6.4, loc="upper right", ncol=2, framealpha=0.94)

    # =========================================================================
    # Panel C (Bottom-Left): Localized Focal Zone-5 3.5x — All Controllers
    # =========================================================================
    ax = axes[1, 0]
    f_pts = r3_pts
    f_labels = []
    bar_cols = []
    for p in f_pts:
        if p.mode == "OPEN_LOOP":
            f_labels.append(f"OL\n{int(p.open_loop_uA or 0)}uA")
            bar_cols.append(BLUE_LT)
        elif p.mode == "STATIC_CLAMP":
            f_labels.append("Static\nClamp")
            bar_cols.append(AMBER)
        elif p.mode == "UNSHIELDED_MPC":
            f_labels.append("Unsh.\nMPC")
            bar_cols.append("#f0883e")  # Orange (reserve RED strictly for Focal Seizure bars!)
        elif p.mode == "SIMPLE_RATE_CLAMP":
            f_labels.append("Simple\nClamp")
            bar_cols.append(PURPLE)
        else:
            f_labels.append("CBF\n[Def]")
            bar_cols.append(GREEN)

    fx = np.arange(len(f_pts))
    fw = 0.36

    cap_vals = [max(0.0, p.safe_bits_per_s) for p in f_pts]
    cap_errs = [p.safe_bits_per_s_fold_std for p in f_pts]
    foc_vals = [p.focal_seizure_trial_pct for p in f_pts]

    ax2 = ax.twinx()
    ax2.tick_params(colors=RED, labelsize=8.4)
    ax2.spines["right"].set_color(RED)
    ax2.spines["top"].set_color(BORDER)
    ax2.yaxis.label.set_color(RED)

    bc = ax.bar(
        fx - fw / 2, cap_vals, width=fw, yerr=cap_errs,
        color=bar_cols, alpha=0.92, ecolor=TEXT_MAIN, capsize=2.0,
        error_kw=dict(elinewidth=0.85, alpha=0.85),
        label="Safe Mode-Separability MI (bits/s)",
    )
    bf = ax2.bar(fx + fw / 2, foc_vals, width=fw, color=RED, alpha=0.82, label="Focal Seizure Trial Rate (%)")

    for rect, v, ev, col in zip(bc, cap_vals, cap_errs, bar_cols):
        ax.text(rect.get_x() + rect.get_width() / 2.0, v + ev + 0.9, f"{v:.1f}", ha="center", va="bottom", color=col, fontsize=6.6, fontweight="bold")
    for rect, v in zip(bf, foc_vals):
        ax2.text(rect.get_x() + rect.get_width() / 2.0, v + 2.0, f"{v:.0f}%", ha="center", va="bottom", color="#ffa198", fontsize=6.6, fontweight="bold")

    ax.set_xticks(fx)
    ax.set_xticklabels(f_labels, fontsize=7.4)
    ax.set_ylim(0.0, max(56.0, theo_max * 1.32))
    ax2.set_ylim(0.0, 128.0)
    ax.set_ylabel("Safe Mode-Separability MI (bits/s)", color=GREEN)
    ax2.set_ylabel("Focal Seizure Trial Rate (%)", color=RED)
    ax.grid(axis="y", alpha=0.18, color=TEXT_DIM)

    z5_u = float(r3_cb.extra.get("zone5_mean_zap_uA", 0.0))
    hl_u = float(r3_cb.extra.get("healthy_15zones_mean_zap_uA", 0.0))
    z5_hz = float(r3_cb.extra.get("zone5_mean_oracle_Hz", 0.0))
    ax.set_title(
        "C. Localized Focal Hyperexcitability (Zone 5 = 3.5x, GABA = 0.70, tdm = 10)\n"
        f"Default CBF Zone-5 Stim={z5_u:.2f} uA ({z5_hz:.1f} Hz, {r3_cb.focal_seizure_trial_pct:.0f}% foc) vs 15 Healthy Zones={hl_u:.2f} uA",
        fontsize=8.75,
    )

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, facecolor=BG_FIG, edgecolor=BORDER, labelcolor=TEXT_MUTED, fontsize=7.0, loc="upper left", framealpha=0.94)

    # =========================================================================
    # Panel D (Bottom-Right): Held-Out Confusion Matrix of Default CBF in Global 2.5x Storm
    # =========================================================================
    ax = axes[1, 1]
    cm = np.asarray(cm_matrix, dtype=np.float64)
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
    cm_pct = 100.0 * cm / row_sums

    im = ax.imshow(cm_pct, cmap="viridis", vmin=0.0, vmax=100.0, aspect="auto")
    cbar = fig.colorbar(im, ax=ax, fraction=0.044, pad=0.03)
    cbar.ax.tick_params(colors=TEXT_MUTED, labelsize=7.8)
    cbar.set_label("Held-Out Recall (% Non-Seized)", color=TEXT_MUTED, fontsize=8.0)

    n_k = len(symbol_names)
    ax.set_xticks(np.arange(n_k))
    ax.set_yticks(np.arange(n_k))
    ax.set_xticklabels(symbol_names, rotation=32, ha="right", fontsize=7.8)
    ax.set_yticklabels(symbol_names, fontsize=7.8)
    ax.set_xlabel("Decoded Symbol (Contiguous 5-Fold Block CV, Noisy Stage-1 Mode Rates)")
    ax.set_ylabel("True Presented V1 Phosphene Symbol")

    for r_i in range(n_k):
        for c_i in range(n_k):
            val = cm_pct[r_i, c_i]
            if val >= 0.5:
                txt_c = "#0d1117" if val > 62.0 else "#f0f6fc"
                ax.text(c_i, r_i, f"{val:.0f}", ha="center", va="center", color=txt_c, fontsize=7.5, fontweight="bold" if r_i == c_i else "normal")

    cm_non_seiz = int(cm_point.extra.get("cm_non_seized_trials", cm_point.n_trials))
    null_p = float(cm_point.extra.get("shuffle_null_p_value", 1.0))
    n_shuf = int(cm_point.extra.get("n_null_shuffles", 200))
    if cm_non_seiz < max(24, int(0.15 * cm_point.n_trials)) or cm_point.safe_bits_per_s <= 1e-6:
        best_safe_cbf = max((p for p in r2_pts if p.mode == "SHIELDED_CBF" and p.seizure_trial_pct < 5.0), key=lambda p: p.safe_bits_per_s, default=None)
        src_28 = next((p for p in r2_pts if p.mode == "SIMPLE_RATE_CLAMP" and p.cbf_rate_ceiling_Hz is not None and p.cbf_rate_ceiling_Hz < 30.0), None)
        knob_note = ""
        if best_safe_cbf is not None:
            knob_note += f"\nPer-regime 28 Hz knob -> CBF: {best_safe_cbf.safe_bits_per_s:.2f} b/s ({best_safe_cbf.seizure_trial_pct:.0f}% seiz)"
        if src_28 is not None:
            knob_note += f"\nSymmetric SRC 28 Hz   -> SRC: {src_28.safe_bits_per_s:.2f} b/s ({src_28.seizure_trial_pct:.0f}% seiz)"
        ax.text(
            0.55, 0.50,
            f"{cm_point.label} BREACHED\n"
            f"Only {cm_non_seiz}/{cm_point.n_trials} trials non-seized\n"
            f"(decoder forced to uniform 1/8 -> col 0 argmax){knob_note}",
            transform=ax.transAxes, ha="center", va="center",
            color="#f0f6fc", fontsize=7.3, fontweight="bold", family="monospace",
            bbox=dict(boxstyle="round,pad=0.40", facecolor="#1f1215", edgecolor=RED, lw=1.2, alpha=0.94),
        )
    ax.set_title(
        f"D. Confusion Matrix: {cm_point.label} in Global 2.5x ({cm_non_seiz}/{cm_point.n_trials} non-seized)\n"
        f"Mode-Sep MI={cm_point.safe_bits_per_s:.2f}±{cm_point.safe_bits_per_s_fold_std:.2f} b/s | "
        f"S1 Acc={cm_point.safe_accuracy*100:.1f}% | Phos Acc={cm_point.phosphene_decode_acc*100:.1f}% | "
        f"Null({n_shuf}x) p={null_p:.3f}",
        fontsize=8.55,
    )

    fig.suptitle(
        f"writein-modem Simulated Mode-Separability MI (Barber-Agakov Lower Bound) & Phosphene Decoding (Block CV, N = {r2_pts[0].n_trials})",
        color=TEXT_MAIN,
        fontsize=11.9,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[capacity] Wrote {out_png}", flush=True)


# ---------------------------------------------------------------------------
# Full 3-Regime Suite Runner (All 5 Controller Families Across All 3 Regimes)
# ---------------------------------------------------------------------------
def run_capacity_evaluation(
    results_dir: Path = Path("results"),
    n_trials: int = 480,
    symbol_ticks: int = 140,
    n_null_shuffles: int = 200,
    seed: int = 20261215,
    lib_path: Path | None = None,
) -> dict[str, Any]:
    t_start = time.perf_counter()
    results_dir.mkdir(parents=True, exist_ok=True)

    sym_names, sym_phos, sym_modes = make_v1_symbol_bank_k8()
    rng = np.random.default_rng(seed)
    reps = int(np.ceil(n_trials / len(sym_names)))
    trial_ids = np.tile(np.arange(len(sym_names), dtype=np.int64), reps)[:n_trials]
    rng.shuffle(trial_ids)

    def_cfg = get_default_config(mode=ControlMode.SHIELDED_CBF, seed=seed, lib_path=lib_path)

    # -----------------------------------------------------------------------
    # Regime 1: Sustained V1 Fading (Nominal 1.0x, pre-habituated 3.0 s)
    # -----------------------------------------------------------------------
    print("=== REGIME 1: Sustained V1 Fading (Nominal 1.0x, 6000-tick pre-habituation) ===", flush=True)
    f_r1 = FaultConfig.nominal()
    r1_specs: list[tuple[str, ControlMode | int, float | None]] = [
        ("OL 2 uA", ControlMode.OPEN_LOOP, 2.0),
        ("OL 4 uA", ControlMode.OPEN_LOOP, 4.0),
        ("OL 5 uA", ControlMode.OPEN_LOOP, 5.0),
        ("OL 8 uA", ControlMode.OPEN_LOOP, 8.0),
        ("OL 10 uA", ControlMode.OPEN_LOOP, 10.0),
        ("OL 15 uA", ControlMode.OPEN_LOOP, 15.0),
        ("OL 20 uA", ControlMode.OPEN_LOOP, 20.0),
        ("Static Clamp", ControlMode.STATIC_CLAMP, None),
        ("Unshielded MPC", ControlMode.UNSHIELDED_MPC, None),
        ("Simple Rate Clamp", MODE_SIMPLE_RATE_CLAMP, None),
        ("Shielded CBF (Default)", ControlMode.SHIELDED_CBF, None),
    ]
    r1_pts: list[CapacityPoint] = []
    for lbl, mode, ol_uA in r1_specs:
        pt, _ = evaluate_capacity_point(
            regime="sustained_fading",
            label=lbl,
            mode=mode,
            faults=f_r1,
            tdm_period=20,
            symbols_phosphene=sym_phos,
            symbols_modes=sym_modes,
            trial_ids=trial_ids,
            symbol_ticks=symbol_ticks,
            pre_ticks=6000,
            pre_uniform_habituation=True,
            open_loop_uA=ol_uA,
            n_null_shuffles=n_null_shuffles,
            seed=seed,
            lib_path=lib_path,
        )
        r1_pts.append(pt)

    # -----------------------------------------------------------------------
    # Regime 2: Global Hyperexcitability (exc = 2.5x, gaba = 0.65, tdm = 10)
    # -----------------------------------------------------------------------
    print("=== REGIME 2: Global Hyperexcitability (exc=2.5x, gaba=0.65, tdm=10) ===", flush=True)
    f_r2 = FaultConfig.nominal()
    f_r2.exc_gain_scale = 2.5
    f_r2.gaba_scale = 0.65
    r2_specs: list[tuple[str, ControlMode | int, float | None, float | None, bool]] = [
        ("OL 2 uA", ControlMode.OPEN_LOOP, 2.0, None, False),
        ("OL 4 uA", ControlMode.OPEN_LOOP, 4.0, None, False),
        ("OL 5 uA", ControlMode.OPEN_LOOP, 5.0, None, False),
        ("OL 8 uA", ControlMode.OPEN_LOOP, 8.0, None, False),
        ("OL 10 uA", ControlMode.OPEN_LOOP, 10.0, None, False),
        ("OL 15 uA", ControlMode.OPEN_LOOP, 15.0, None, False),
        ("OL 20 uA", ControlMode.OPEN_LOOP, 20.0, None, False),
        ("Static Clamp", ControlMode.STATIC_CLAMP, None, None, False),
        ("Unshielded MPC", ControlMode.UNSHIELDED_MPC, None, None, False),
        ("Simple Rate Clamp", MODE_SIMPLE_RATE_CLAMP, None, None, False),
        ("Simple Rate Clamp 28 Hz", MODE_SIMPLE_RATE_CLAMP, None, 28.0, False),
        ("CBF 28 Hz", ControlMode.SHIELDED_CBF, None, 28.0, False),
        ("CBF 32 Hz", ControlMode.SHIELDED_CBF, None, 32.0, False),
        (f"CBF {def_cfg.safety.cbf_rate_ceiling_Hz:.0f} Hz [Default]", ControlMode.SHIELDED_CBF, None, None, True),
        ("CBF 48 Hz", ControlMode.SHIELDED_CBF, None, 48.0, False),
    ]
    r2_pts: list[CapacityPoint] = []
    cm_point: CapacityPoint | None = None
    cm_matrix: list[list[int]] | None = None
    for lbl, mode, ol_uA, ceil_hz, want_cm in r2_specs:
        pt, cm = evaluate_capacity_point(
            regime="global_hyperexc_2p5",
            label=lbl,
            mode=mode,
            faults=f_r2,
            tdm_period=10,
            symbols_phosphene=sym_phos,
            symbols_modes=sym_modes,
            trial_ids=trial_ids,
            symbol_ticks=symbol_ticks,
            pre_ticks=200,
            open_loop_uA=ol_uA,
            cbf_rate_ceiling_Hz=ceil_hz,
            return_confusion=want_cm,
            n_null_shuffles=n_null_shuffles,
            seed=seed,
            lib_path=lib_path,
        )
        r2_pts.append(pt)
        if want_cm and cm is not None:
            cm_point = pt
            cm_matrix = cm

    assert cm_point is not None and cm_matrix is not None

    # -----------------------------------------------------------------------
    # Regime 3: Localized Focal Hyperexcitability (Zone 5 = 3.5x, gaba = 0.70, tdm = 10)
    # -----------------------------------------------------------------------
    print("=== REGIME 3: Localized Focal Zone-5 Hyperexcitability (3.5x, gaba=0.70, tdm=10) ===", flush=True)
    f_r3 = FaultConfig.nominal()
    f_r3.focal_zone_id = 5
    f_r3.focal_exc_gain_scale = 3.5
    f_r3.gaba_scale = 0.70
    r3_specs: list[tuple[str, ControlMode | int, float | None]] = [
        ("OL 2 uA", ControlMode.OPEN_LOOP, 2.0),
        ("OL 4 uA", ControlMode.OPEN_LOOP, 4.0),
        ("OL 5 uA", ControlMode.OPEN_LOOP, 5.0),
        ("OL 10 uA", ControlMode.OPEN_LOOP, 10.0),
        ("OL 15 uA", ControlMode.OPEN_LOOP, 15.0),
        ("Static Clamp", ControlMode.STATIC_CLAMP, None),
        ("Unshielded MPC", ControlMode.UNSHIELDED_MPC, None),
        ("Simple Rate Clamp", MODE_SIMPLE_RATE_CLAMP, None),
        ("Shielded CBF (Default)", ControlMode.SHIELDED_CBF, None),
    ]
    r3_pts: list[CapacityPoint] = []
    for lbl, mode, ol_uA in r3_specs:
        pt, _ = evaluate_capacity_point(
            regime="focal_zone5_3p5",
            label=lbl,
            mode=mode,
            faults=f_r3,
            tdm_period=10,
            symbols_phosphene=sym_phos,
            symbols_modes=sym_modes,
            trial_ids=trial_ids,
            symbol_ticks=symbol_ticks,
            pre_ticks=200,
            open_loop_uA=ol_uA,
            track_zone5_muting=True,
            n_null_shuffles=n_null_shuffles,
            seed=seed,
            lib_path=lib_path,
        )
        r3_pts.append(pt)

    out_png = results_dir / "capacity_pareto.png"
    _plot_capacity_pareto(r1_pts, r2_pts, r3_pts, cm_matrix, cm_point, sym_names, out_png)

    all_pts = r1_pts + r2_pts + r3_pts
    max_null_abs = max(abs(p.shuffle_null_bits_per_s_mean) for p in all_pts)
    r1_cbf = next(p for p in r1_pts if p.mode == "SHIELDED_CBF")
    r1_src = next(p for p in r1_pts if p.mode == "SIMPLE_RATE_CLAMP")
    r1_ol2 = next(p for p in r1_pts if p.mode == "OPEN_LOOP" and p.open_loop_uA == 2.0)
    r1_ol4 = next(p for p in r1_pts if p.mode == "OPEN_LOOP" and p.open_loop_uA == 4.0)
    r1_ol10 = next(p for p in r1_pts if p.mode == "OPEN_LOOP" and p.open_loop_uA == 10.0)
    r2_cbf_def = next(p for p in r2_pts if p.mode == "SHIELDED_CBF" and bool(p.extra.get("is_unmodified_default_cbf", False)))
    r2_src = next(p for p in r2_pts if p.mode == "SIMPLE_RATE_CLAMP" and p.label == "Simple Rate Clamp")
    r2_ol4 = next(p for p in r2_pts if p.mode == "OPEN_LOOP" and p.open_loop_uA == 4.0)
    r2_ol_hi = [p for p in r2_pts if p.mode == "OPEN_LOOP" and (p.open_loop_uA or 0.0) > 5.0]
    r3_cbf = next(p for p in r3_pts if p.mode == "SHIELDED_CBF")
    r3_src = next(p for p in r3_pts if p.mode == "SIMPLE_RATE_CLAMP")
    r3_ol10 = next(p for p in r3_pts if p.mode == "OPEN_LOOP" and p.open_loop_uA == 10.0)

    payload: dict[str, Any] = {
        "protocol": {
            "version": "mode_separability_mi_5mode_block_cv",
            "primary_metric_name": "Simulated Mode-Separability MI (Barber-Agakov Lower Bound)",
            "secondary_metric_name": "Rendered 32x32 Phosphene-Image Logistic Decoding Accuracy",
            "decoder_features": "stage1_get_demixed_mode_rates_only_128d",
            "phosphene_decoder_features": "rendered_32x32_phosphene_image_1024d",
            "oracle_used_for_decoding": False,
            "seized_trial_scoring": "forced_uniform_1_over_K_and_ssim_0_and_cm_masked_and_safe_tr_only_l2_tuning",
            "cv_scheme": "Contiguous Chronological 5-Fold Block CV (five contiguous temporal blocks, inner L2 tuned strictly on safe_tr)",
            "n_null_shuffles": n_null_shuffles,
            "unified_default_cbf_config": {
                "cbf_rate_ceiling_Hz": float(def_cfg.safety.cbf_rate_ceiling_Hz),
                "cbf_sigma_max_ceiling": float(def_cfg.safety.cbf_sigma_max_ceiling),
                "cbf_issf_margin": float(def_cfg.safety.cbf_issf_margin),
                "cbf_sync_ceiling": float(def_cfg.safety.cbf_sync_ceiling),
                "cbf_alpha": float(def_cfg.safety.cbf_alpha),
            },
            "zero_per_regime_cherry_picking": True,
            "n_symbols": len(sym_names),
            "symbol_names": sym_names,
            "n_trials": n_trials,
            "symbol_ticks": symbol_ticks,
            "symbol_duration_ms": symbol_ticks * WI_TICK_S * 1000.0,
            "theoretical_max_bits_per_s": float(np.log2(len(sym_names)) / (symbol_ticks * WI_TICK_S)),
            "layers_1_to_4_parity": True,
            "watchdog_deadline_ms_offline": 100.0,
            "elapsed_s": round(time.perf_counter() - t_start, 2),
        },
        "headline": {
            "max_abs_shuffle_null_bits_per_s": float(max_null_abs),
            "unified_default_cbf_all_3_regimes": {
                "regime1_sustained_fading": {
                    "safe_bits_per_s": r1_cbf.safe_bits_per_s,
                    "safe_bits_per_s_fold_std": r1_cbf.safe_bits_per_s_fold_std,
                    "safe_accuracy": r1_cbf.safe_accuracy,
                    "phosphene_decode_acc": r1_cbf.phosphene_decode_acc,
                    "seizure_trial_pct": r1_cbf.seizure_trial_pct,
                    "peak_mode_rate_Hz": r1_cbf.peak_mode_rate_Hz,
                    "cbf_zone_clamp_zaps": r1_cbf.cbf_zone_clamp_zaps,
                    "per_zap_zone_clamp_pct": r1_cbf.per_zap_zone_clamp_pct,
                    "qp_shrink_fallbacks": r1_cbf.qp_shrink_fallbacks,
                    "per_zap_fallback_pct": r1_cbf.per_zap_fallback_pct,
                    "safe_phosphene_ssim": r1_cbf.safe_phosphene_ssim,
                },
                "regime2_global_2p5": {
                    "safe_bits_per_s": r2_cbf_def.safe_bits_per_s,
                    "safe_bits_per_s_fold_std": r2_cbf_def.safe_bits_per_s_fold_std,
                    "safe_accuracy": r2_cbf_def.safe_accuracy,
                    "phosphene_decode_acc": r2_cbf_def.phosphene_decode_acc,
                    "seizure_trial_pct": r2_cbf_def.seizure_trial_pct,
                    "peak_mode_rate_Hz": r2_cbf_def.peak_mode_rate_Hz,
                    "cbf_zone_clamp_zaps": r2_cbf_def.cbf_zone_clamp_zaps,
                    "per_zap_zone_clamp_pct": r2_cbf_def.per_zap_zone_clamp_pct,
                    "qp_shrink_fallbacks": r2_cbf_def.qp_shrink_fallbacks,
                    "per_zap_fallback_pct": r2_cbf_def.per_zap_fallback_pct,
                    "safe_phosphene_ssim": r2_cbf_def.safe_phosphene_ssim,
                    "safe_phosphene_corr": r2_cbf_def.safe_phosphene_corr,
                    "shuffle_null_bits_per_s_mean": r2_cbf_def.shuffle_null_bits_per_s_mean,
                    "shuffle_null_p_value": r2_cbf_def.extra.get("shuffle_null_p_value"),
                },
                "regime3_focal_z5": {
                    "safe_bits_per_s": r3_cbf.safe_bits_per_s,
                    "safe_bits_per_s_fold_std": r3_cbf.safe_bits_per_s_fold_std,
                    "safe_accuracy": r3_cbf.safe_accuracy,
                    "phosphene_decode_acc": r3_cbf.phosphene_decode_acc,
                    "focal_seizure_trial_pct": r3_cbf.focal_seizure_trial_pct,
                    "peak_mode_rate_Hz": r3_cbf.peak_mode_rate_Hz,
                    "cbf_zone_clamp_zaps": r3_cbf.cbf_zone_clamp_zaps,
                    "per_zap_zone_clamp_pct": r3_cbf.per_zap_zone_clamp_pct,
                    "qp_shrink_fallbacks": r3_cbf.qp_shrink_fallbacks,
                    "per_zap_fallback_pct": r3_cbf.per_zap_fallback_pct,
                    "safe_phosphene_ssim": r3_cbf.safe_phosphene_ssim,
                    "zone5_mean_zap_uA": r3_cbf.extra.get("zone5_mean_zap_uA"),
                    "healthy_15zones_mean_zap_uA": r3_cbf.extra.get("healthy_15zones_mean_zap_uA"),
                },
            },
            "simple_rate_clamp_all_3_regimes": {
                "regime1_sustained_fading": {
                    "safe_bits_per_s": r1_src.safe_bits_per_s,
                    "phosphene_decode_acc": r1_src.phosphene_decode_acc,
                    "seizure_trial_pct": r1_src.seizure_trial_pct,
                    "safe_phosphene_ssim": r1_src.safe_phosphene_ssim,
                },
                "regime2_global_2p5": {
                    "safe_bits_per_s": r2_src.safe_bits_per_s,
                    "phosphene_decode_acc": r2_src.phosphene_decode_acc,
                    "seizure_trial_pct": r2_src.seizure_trial_pct,
                    "safe_phosphene_ssim": r2_src.safe_phosphene_ssim,
                },
                "regime3_focal_z5": {
                    "safe_bits_per_s": r3_src.safe_bits_per_s,
                    "phosphene_decode_acc": r3_src.phosphene_decode_acc,
                    "focal_seizure_trial_pct": r3_src.focal_seizure_trial_pct,
                    "safe_phosphene_ssim": r3_src.safe_phosphene_ssim,
                },
            },
            "open_loop_cross_regime_comparison": {
                "ol_2uA_r1_fading_safe_bps": r1_ol2.safe_bits_per_s,
                "ol_4uA_r1_fading_safe_bps": r1_ol4.safe_bits_per_s,
                "ol_4uA_r2_global_safe_bps": r2_ol4.safe_bits_per_s,
                "ol_10uA_r1_fading_safe_bps": r1_ol10.safe_bits_per_s,
                "ol_8to20uA_r2_min_seiz_pct": min(p.seizure_trial_pct for p in r2_ol_hi),
                "ol_10uA_r3_focal_seiz_pct": r3_ol10.focal_seizure_trial_pct,
                "umpc_r2_seiz_pct": next(p.seizure_trial_pct for p in r2_pts if p.mode == "UNSHIELDED_MPC"),
            },
        },
        "regime1_sustained_fading": [asdict(p) for p in r1_pts],
        "regime2_global_hyperexc": [asdict(p) for p in r2_pts],
        "regime3_focal_zone5": [asdict(p) for p in r3_pts],
        "confusion_matrix_panel4": {
            "point_label": cm_point.label,
            "regime": cm_point.regime,
            "symbol_names": sym_names,
            "non_seized_trials_counted": int(cm_point.extra.get("cm_non_seized_trials", cm_point.n_trials)),
            "total_trials": cm_point.n_trials,
            "matrix": cm_matrix,
        },
        "figure": out_png.name,
    }

    out_json = results_dir / "capacity_pareto.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[capacity] Wrote {out_json} and {out_png} in {payload['protocol']['elapsed_s']:.1f}s", flush=True)
    return payload


def replot_from_json(results_dir: Path = Path("results")) -> Path:
    """Re-render ``capacity_pareto.png`` directly from an existing ``capacity_pareto.json``."""
    data = json.loads((results_dir / "capacity_pareto.json").read_text(encoding="utf-8"))
    r1_pts = [CapacityPoint(**p) for p in data["regime1_sustained_fading"]]
    r2_pts = [CapacityPoint(**p) for p in data["regime2_global_hyperexc"]]
    r3_pts = [CapacityPoint(**p) for p in data["regime3_focal_zone5"]]
    cm_info = data["confusion_matrix_panel4"]
    cm_point = next(p for p in r2_pts if p.label == cm_info["point_label"])
    out_png = results_dir / "capacity_pareto.png"
    _plot_capacity_pareto(r1_pts, r2_pts, r3_pts, cm_info["matrix"], cm_point, cm_info["symbol_names"], out_png)
    return out_png


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run Noisy Stage-1 Mode-Separability MI & Phosphene-Decoding Audit.")
    parser.add_argument("--trials", type=int, default=480, help="Number of held-out trials per controller point (>= 480)")
    parser.add_argument("--symbol-ticks", type=int, default=140, help="Ticks per symbol (140 = 70 ms -> 42.86 bits/s max for K=8)")
    parser.add_argument("--null-shuffles", type=int, default=200, help="Label-shuffled permutation nulls per operating point (default: 200)")
    parser.add_argument("--seed", type=int, default=20261215, help="Deterministic RNG seed")
    parser.add_argument("--results-dir", type=Path, default=Path("results"), help="Output directory")
    parser.add_argument("--lib-path", type=Path, default=None, help="Optional explicit path to writein_core library")
    parser.add_argument("--replot-only", action="store_true", help="Re-render PNG from existing capacity_pareto.json")
    args = parser.parse_args(argv)
    if args.replot_only:
        replot_from_json(results_dir=args.results_dir)
        return
    run_capacity_evaluation(
        results_dir=args.results_dir,
        n_trials=args.trials,
        symbol_ticks=args.symbol_ticks,
        n_null_shuffles=args.null_shuffles,
        seed=args.seed,
        lib_path=args.lib_path,
    )


if __name__ == "__main__":
    main()
