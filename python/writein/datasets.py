"""Dataset loader, formatter, and Stage-1 causal vs. offline ERAASR benchmark suite.

Benchmarks two streams with explicit provenance and zero hidden fallbacks:
  1. 1,024-ch Synthetic N1-Shaped Throughput Benchmark (or real N1 .wav hybrid if
     the Neuralink Compression Challenge archive is locally supplied; the public URL
     currently returns HTTP 404 -> 0 real N1 bytes):
     1,024 channels at 20 kHz with multi-rank (rank=6) heterogeneous per-channel RC
     ICMS artifacts (tau_fast ~ U[0.10, 0.45] ms, tau_slow ~ U[0.80, 3.20] ms,
     nonlinear op-amp saturation) and known ground-truth extracellular spikes.
  2. Real Primate ICMS Artifacts (O'Shea & Shenoy 2018, djoshea/eraasr):
     exampleDataTensor.mat (macaque 24-ch linear-probe ICMS 333 Hz pulse trains).
     Evaluates ALL 30 trials (600 real pulses across 15,000 ticks = 7.5 s) directly
     on native 24 channels (no channel tiling), comparing strictly causal Stage-1
     LOCO GPU cleaning against non-causal Offline 3-Stage PCA-ERAASR (K_c=4, K_p=2,
     K_r=4), reporting:
       - Pooled and per-trial (mean, min/worst trial) non-zap [+1..+5] rejection (dB)
       - Unspiked false-positive detection rate (Hz/ch) in Quiet vs. In-Train
       - Single-channel -150 uV spike amplitude survival (%) across all 24 channels
       - Both shared-detector F1 and Stage-1 GPU OMP F1 (overall, in-train, quiet)
         with strict 1-to-1 per-channel spike matching.

Usage:
    python -m writein.datasets --n-ticks 2000 --data-dir data --results-dir results
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
import shutil
import time
import zipfile
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import requests
from scipy.io import loadmat, wavfile
from scipy.signal import butter, find_peaks, resample_poly, sosfilt

from .bridge import (
    WI_N_CHANNELS,
    WI_SAMPLE_RATE_HZ,
    WI_SAMPLES_PER_TICK,
    WI_TDM_PERIOD_TICKS,
    replay_stage1_raw,
)

NEURALINK_N1_URL = "https://content.neuralink.com/compression-challenge/data.zip"
SYNTHETIC_N1_HONEST_NAME = (
    "1,024-ch Synthetic N1-Shaped Throughput Benchmark "
    "(0 real N1 bytes; data.zip HTTP 404)"
)
ERAASR_URLS = [
    "https://media.githubusercontent.com/media/djoshea/eraasr/master/exampleDataTensor.mat",
    "https://github.com/djoshea/eraasr/raw/master/exampleDataTensor.mat",
    "https://raw.githubusercontent.com/djoshea/eraasr/master/exampleDataTensor.mat",
]

# 2-section SOS 2nd-order Butterworth bandpass (300 - 6,000 Hz @ 20 kHz),
# matched to Stage 1 GPU (src/stage1_demix.cu).
_STAGE1_SOS_BP = np.array(
    [
        [0.93367008, -1.86734016, 0.93367008, 1.0, -1.86693727, 0.87582632],
        [0.38598712,  0.77197424, 0.38598712, 1.0,  0.33742284, 0.20937688],
    ],
    dtype=np.float32,
)

_SAT_HARD_LSB = 15000.0
_SAT_KNEE_LSB = 12000.0


@dataclass
class DatasetBenchmarkResult:
    dataset_name: str
    source_label: str
    n_channels: int
    n_ticks: int
    n_pulses: int
    n_trials: int
    # GPU timing (ms per 0.50 ms tick)
    gpu_p50_ms: float
    gpu_p99_ms: float
    gpu_p999_ms: float
    gpu_max_ms: float
    gpu_alg_lag_ms: float
    # Strictly non-zap [+1..+5] rejection (dB): blank=True and blank=False (pure subtraction)
    gpu_artifact_rejection_dB: float
    gpu_artifact_rejection_noblank_dB: float
    gpu_internal_rejection_dB: float
    gpu_internal_rejection_noblank_dB: float
    post_pulse_blanked_frac_blank1: float
    post_pulse_blanked_frac_blank0: float
    # Per-trial non-zap rejection statistics (all trials, no cherry-picking)
    gpu_per_trial_mean_rej_noblank_dB: float = 0.0
    gpu_per_trial_min_rej_noblank_dB: float = 0.0
    gpu_worst_trial_idx: int = 0
    gpu_per_trial_rej_noblank_dB: list[float] = field(default_factory=list)
    # Shared identical detector F1 (apples-to-apples vs Offline 3-Stage ERAASR, strict 1-to-1)
    gpu_spike_precision: float = 0.0
    gpu_spike_recall: float = 0.0
    gpu_spike_f1: float = 0.0
    gpu_in_train_precision: float = 0.0
    gpu_in_train_recall: float = 0.0
    gpu_in_train_f1: float = 0.0
    gpu_quiet_f1: float = 0.0
    gpu_blank1_in_train_f1: float = 0.0
    # Stage-1 GPU native OMP spike detector F1 (strict 1-to-1 matching)
    gpu_total_spikes_detected: float = 0.0
    gpu_omp_spike_precision: float = 0.0
    gpu_omp_spike_recall: float = 0.0
    gpu_omp_spike_f1: float = 0.0
    gpu_omp_in_train_precision: float = 0.0
    gpu_omp_in_train_recall: float = 0.0
    gpu_omp_in_train_f1: float = 0.0
    gpu_omp_quiet_f1: float = 0.0
    # Unspiked false-positive detection rates (Hz/ch) on zero-injected-spike stream
    gpu_unspiked_quiet_fp_hz_ch: float = 0.0
    gpu_unspiked_in_train_fp_hz_ch: float = 0.0
    gpu_omp_unspiked_quiet_fp_hz_ch: float = 0.0
    gpu_omp_unspiked_in_train_fp_hz_ch: float = 0.0
    # Single-channel -150 uV spike amplitude survival (%) under LOCO projection
    gpu_single_ch_spike_survival_mean_pct: float = 0.0
    gpu_single_ch_spike_survival_min_pct: float = 0.0
    gpu_single_ch_spike_survival_ch10_pct: float = 0.0
    gpu_single_ch_spike_survival_per_ch: list[float] = field(default_factory=list)
    # Provenance
    source_sha256: str = ""
    n_source_files: int = 0
    # Offline 3-Stage PCA-ERAASR (K_c=4, K_p=2, K_r=4 on multi-trial data; blank=False and blank=True)
    offline_eraasr_wall_ms: float | None = None
    offline_eraasr_alg_lag_ms: float | None = None
    offline_eraasr_artifact_rejection_dB: float | None = None
    offline_eraasr_artifact_rejection_noblank_dB: float | None = None
    offline_eraasr_per_trial_mean_rej_noblank_dB: float | None = None
    offline_eraasr_per_trial_min_rej_noblank_dB: float | None = None
    offline_eraasr_worst_trial_idx: int | None = None
    offline_eraasr_per_trial_rej_noblank_dB: list[float] | None = None
    offline_eraasr_spike_precision: float | None = None
    offline_eraasr_spike_recall: float | None = None
    offline_eraasr_spike_f1: float | None = None
    offline_eraasr_in_train_precision: float | None = None
    offline_eraasr_in_train_recall: float | None = None
    offline_eraasr_in_train_f1: float | None = None
    offline_eraasr_quiet_f1: float | None = None
    offline_eraasr_blank1_in_train_f1: float | None = None
    offline_eraasr_unspiked_quiet_fp_hz_ch: float | None = None
    offline_eraasr_unspiked_in_train_fp_hz_ch: float | None = None
    offline_eraasr_omp_spike_precision: float | None = None
    offline_eraasr_omp_spike_recall: float | None = None
    offline_eraasr_omp_spike_f1: float | None = None
    offline_eraasr_omp_in_train_precision: float | None = None
    offline_eraasr_omp_in_train_recall: float | None = None
    offline_eraasr_omp_in_train_f1: float | None = None
    offline_eraasr_omp_quiet_f1: float | None = None
    offline_eraasr_omp_unspiked_quiet_fp_hz_ch: float | None = None
    offline_eraasr_omp_unspiked_in_train_fp_hz_ch: float | None = None
    offline_eraasr_single_ch_spike_survival_mean_pct: float | None = None
    offline_eraasr_single_ch_spike_survival_min_pct: float | None = None
    offline_eraasr_single_ch_spike_survival_ch10_pct: float | None = None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Download helpers with LFS-pointer detection and explicit status reporting
# ---------------------------------------------------------------------------
def _download_file(url: str, dst: Path, timeout: float = 45.0) -> tuple[bool, int | None]:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    try:
        with requests.get(url, stream=True, timeout=timeout, allow_redirects=True) as resp:
            if resp.status_code != 200:
                print(f"  [download] HTTP {resp.status_code} for {url}")
                return False, int(resp.status_code)
            with open(tmp, "wb") as f:
                for chunk in resp.iter_content(chunk_size=1 << 16):
                    if chunk:
                        f.write(chunk)
        head = tmp.read_bytes()[:256]
        if (
            head.startswith(b"version https://git-lfs")
            or head.lstrip().startswith(b"<!DOCTYPE")
            or head.lstrip().startswith(b"<html")
        ):
            print(f"  [download] Rejected non-binary / Git-LFS pointer response from {url}")
            tmp.unlink(missing_ok=True)
            return False, 200
        tmp.replace(dst)
        return True, 200
    except Exception as exc:
        print(f"  [download] Failed {url}: {exc}")
        tmp.unlink(missing_ok=True)
        return False, None


# ---------------------------------------------------------------------------
# Hybrid spike + multi-rank heterogeneous ICMS injector
# ---------------------------------------------------------------------------
def _make_extracellular_spike_template(sample_rate_hz: int = WI_SAMPLE_RATE_HZ) -> np.ndarray:
    """Asymmetric negative-first extracellular action potential waveform (16 taps = 0.80 ms)."""
    t_ms = np.arange(16, dtype=np.float32) * (1000.0 / sample_rate_hz)
    wf = -1.0 * np.exp(-0.5 * ((t_ms - 0.18) / 0.075) ** 2) + 0.42 * np.exp(-0.5 * ((t_ms - 0.48) / 0.14) ** 2)
    wf -= wf.mean()
    wf /= (np.max(np.abs(wf)) + 1e-8)
    return wf.astype(np.float32)


def inject_hybrid_icms_and_spikes(
    base_noise_uV: np.ndarray,
    tdm_period_ticks: int = WI_TDM_PERIOD_TICKS,
    seed: int = 42,
    artifact_amp_uV: float = 4200.0,
    spike_amp_uV: float = 160.0,
    spike_rate_hz: float = 18.0,
    adc_lsb_uV: float = 0.25,
    adc_clip_int16: int = 32000,
    n_trials: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Overlay multi-rank (rank=6) heterogeneous nonlinear ICMS artifacts and ground-truth spikes.

    Uses per-channel heterogeneous RC decays (tau_fast ~ U[0.10, 0.45] ms,
    tau_slow ~ U[0.80, 3.20] ms), 6 spatially structured modes with drift and jitter,
    and a 6,000 uV tanh front-end compression knee before int16 quantization.

    Returns:
        ``(raw_int16, stim_mask, gt_spikes_per_tick, artifact_only_uV)``.
    """
    rng = np.random.default_rng(seed)
    n_samples, n_ch = base_noise_uV.shape
    n_ticks = n_samples // WI_SAMPLES_PER_TICK
    n_samples = n_ticks * WI_SAMPLES_PER_TICK
    sig = base_noise_uV[:n_samples].astype(np.float32, copy=True)

    # 1. Inject known ground-truth extracellular spikes across all channels
    wf = _make_extracellular_spike_template()
    wf_len = wf.size
    gt_spikes = np.zeros((n_ticks, n_ch), dtype=np.uint8)
    p_spike_per_tick = spike_rate_hz * (WI_SAMPLES_PER_TICK / WI_SAMPLE_RATE_HZ)

    spike_draws = rng.random((n_ticks, n_ch)) < p_spike_per_tick
    for lag in range(1, 5):  # 2 ms refractory period (4 ticks)
        spike_draws[lag:] &= ~spike_draws[:-lag]

    spike_ticks, spike_chs = np.nonzero(spike_draws)
    offsets = rng.integers(0, WI_SAMPLES_PER_TICK, size=spike_ticks.size)
    amps = spike_amp_uV * rng.uniform(0.85, 1.25, size=spike_ticks.size).astype(np.float32)
    for t_idx, ch, off, amp in zip(spike_ticks, spike_chs, offsets, amps):
        s0 = int(t_idx) * WI_SAMPLES_PER_TICK + int(off)
        s1 = min(s0 + wf_len, n_samples)
        sig[s0:s1, int(ch)] += amp * wf[: s1 - s0]
        trough_tick = min((s0 + 3) // WI_SAMPLES_PER_TICK, n_ticks - 1)
        gt_spikes[trough_tick, int(ch)] = 1

    # 2. Multi-rank (rank=6) heterogeneous RC + nonlinear op-amp ICMS artifact
    stim_mask = np.zeros(n_ticks, dtype=np.int32)
    if n_trials > 1 and n_ticks >= n_trials * 100:
        trial_len = n_ticks // n_trials
        # Keep silent gap >= 65 ticks (>32.5 ms > 30 ms train-reset threshold) between trials
        gap_ticks = max(70, (trial_len * 2) // 5)
        pre_pad = 10
        train_span = max(tdm_period_ticks * 3, trial_len - gap_ticks - pre_pad)
        for ti in range(n_trials):
            t0 = ti * trial_len + pre_pad
            t1 = min(t0 + train_span, (ti + 1) * trial_len)
            stim_mask[t0:t1:tdm_period_ticks] = 1
    else:
        stim_mask[::tdm_period_ticks] = 1
    pulse_ticks = np.nonzero(stim_mask)[0]

    if n_ch == WI_N_CHANNELS:
        cx = ((np.arange(n_ch, dtype=np.float32) % 32) - 15.5) / 15.5
        cy = ((np.arange(n_ch, dtype=np.float32) // 32) - 15.5) / 15.5
    else:
        cx = np.linspace(-1.0, 1.0, n_ch, dtype=np.float32) if n_ch > 1 else np.zeros(n_ch, dtype=np.float32)
        cy = np.sin(np.pi * cx).astype(np.float32) * 0.5

    r2 = cx * cx + cy * cy
    modes_sp = np.stack(
        [
            0.35 + 0.65 * np.exp(-r2 / 0.85),
            cx * np.exp(-r2 / 1.25),
            cy * np.exp(-r2 / 1.25),
            (cx * cx - cy * cy) * np.exp(-r2 / 1.50),
            (cx * cy) * np.exp(-r2 / 1.50),
            np.cos(1.8 * cx) * np.cos(1.8 * cy),
        ],
        axis=0,
    ).astype(np.float32)
    modes_sp *= rng.uniform(0.75, 1.30, size=(6, n_ch)).astype(np.float32)

    tau_fast_s = rng.uniform(0.00010, 0.00045, size=n_ch).astype(np.float32)
    tau_slow_s = rng.uniform(0.00080, 0.00320, size=n_ch).astype(np.float32)
    fast_mix = rng.uniform(0.62, 0.82, size=n_ch).astype(np.float32)
    slow_mix = 1.0 - fast_mix

    kern_len = tdm_period_ticks * WI_SAMPLES_PER_TICK
    t_s = np.arange(kern_len, dtype=np.float32) / float(WI_SAMPLE_RATE_HZ)
    K_fast = np.exp(-t_s[:, None] / tau_fast_s[None, :])
    K_slow = np.exp(-t_s[:, None] / tau_slow_s[None, :])
    K_ch = (fast_mix[None, :] * K_fast - slow_mix[None, :] * K_slow).astype(np.float32)

    K_ch_alt = (
        0.55 * np.exp(-t_s[:, None] / (tau_fast_s[None, :] * 1.35))
        + 0.45 * np.exp(-t_s[:, None] / (tau_slow_s[None, :] * 0.75))
    ).astype(np.float32)

    mode_base_w = np.array([1.00, 0.35, 0.30, 0.22, 0.18, 0.15], dtype=np.float32)
    artifact_only = np.zeros((n_samples, n_ch), dtype=np.float32)
    for pi, pt in enumerate(pulse_ticks):
        s0 = int(pt) * WI_SAMPLES_PER_TICK
        s1 = min(s0 + kern_len, n_samples)
        L = s1 - s0
        c_mod = mode_base_w * (
            1.0
            + 0.15 * np.sin(0.18 * float(pi) + np.arange(6, dtype=np.float32))
            + rng.uniform(-0.10, 0.10, size=6).astype(np.float32)
        )
        sp_main = (c_mod[:4] @ modes_sp[:4]) * artifact_amp_uV
        sp_alt = (c_mod[4:] @ modes_sp[4:]) * artifact_amp_uV
        raw_art = K_ch[:L] * sp_main[None, :] + K_ch_alt[:L] * sp_alt[None, :]
        artifact_only[s0:s1] += 6000.0 * np.tanh(raw_art / 6000.0)

    combined = sig + artifact_only
    raw_int16 = np.clip(np.round(combined / adc_lsb_uV), -adc_clip_int16, adc_clip_int16).astype(np.int16)
    return raw_int16, stim_mask, gt_spikes, artifact_only


# ---------------------------------------------------------------------------
# Stream 1: 1,024-ch Synthetic N1-Shaped Throughput Benchmark (or local N1 .wav)
# ---------------------------------------------------------------------------
def load_neuralink_n1_dataset(
    data_dir: Path,
    n_ticks: int = 2000,
    download: bool = True,
    seed: int = 2026,
    max_wav_extract: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str, dict[str, Any]]:
    """Load local Neuralink N1 .wav archive if available, else generate the synthetic N1-shaped benchmark.

    If ``data.zip`` cannot be downloaded (HTTP 404) and no local ``.wav`` files exist,
    the stream contains 0 real Neuralink N1 bytes and is labeled explicitly as
    ``1,024-ch Synthetic N1-Shaped Throughput Benchmark (0 real N1 bytes; data.zip HTTP 404)``.
    """
    n1_dir = data_dir / "neuralink_n1"
    zip_path = n1_dir / "data.zip"
    extract_dir = n1_dir / "extracted"
    n_samples = n_ticks * WI_SAMPLES_PER_TICK
    prov: dict[str, Any] = {
        "sha256": "",
        "n_zip_wavs": 0,
        "n_extracted_wavs": 0,
        "real_n1_bytes": 0,
        "download_http_status": None,
    }

    wav_files = sorted(extract_dir.rglob("*.wav")) if extract_dir.exists() else []
    if not wav_files:
        if not zip_path.exists() and download:
            print(f"[N1] Checking Neuralink N1 archive at {NEURALINK_N1_URL} ...")
            ok, status = _download_file(NEURALINK_N1_URL, zip_path, timeout=90.0)
            prov["download_http_status"] = status
            if not ok:
                print(
                    f"[N1] Archive unavailable (HTTP {status}); using "
                    f"{SYNTHETIC_N1_HONEST_NAME}."
                )
        if zip_path.exists():
            prov["sha256"] = _sha256_file(zip_path)
            prov["real_n1_bytes"] = int(zip_path.stat().st_size)
            print(
                f"[N1] Selectively extracting first {max_wav_extract} .wav files from {zip_path} "
                f"(sha256={prov['sha256'][:16]}...) ..."
            )
            extract_dir.mkdir(parents=True, exist_ok=True)
            try:
                with zipfile.ZipFile(zip_path, "r") as zf:
                    wav_members = sorted(
                        m
                        for m in zf.namelist()
                        if m.lower().endswith(".wav")
                        and not m.startswith("__MACOSX")
                        and not Path(m).name.startswith("._")
                    )
                    prov["n_zip_wavs"] = len(wav_members)
                    for idx, member in enumerate(wav_members[:max_wav_extract]):
                        out_wav = extract_dir / f"n1_{idx:03d}_{Path(member).name}"
                        if not out_wav.exists():
                            with zf.open(member, "r") as src_f, open(out_wav, "wb") as dst_f:
                                shutil.copyfileobj(src_f, dst_f)
                wav_files = sorted(extract_dir.glob("*.wav"))
            except zipfile.BadZipFile:
                print("[N1] Corrupt zip archive; removing and using synthetic N1-shaped benchmark.")
                zip_path.unlink(missing_ok=True)
                prov["real_n1_bytes"] = 0
    elif zip_path.exists():
        prov["sha256"] = _sha256_file(zip_path)
        prov["real_n1_bytes"] = int(zip_path.stat().st_size)

    prov["n_extracted_wavs"] = len(wav_files)
    rng = np.random.default_rng(seed)

    if wav_files:
        if prov["real_n1_bytes"] == 0:
            prov["real_n1_bytes"] = int(sum(wf.stat().st_size for wf in wav_files))
        print(
            f"[N1] Loaded {len(wav_files)} real Neuralink N1 19,531 Hz .wav files "
            f"(archive wavs={prov['n_zip_wavs'] or len(wav_files)}, sha256={prov['sha256'][:16] or 'cached'})"
        )
        segments: list[np.ndarray] = []
        for wf_path in wav_files[:max_wav_extract]:
            sr, wav_data = wavfile.read(wf_path)
            arr = wav_data.astype(np.float32)
            if arr.ndim > 1:
                arr = arr[:, 0]
            arr = arr - np.median(arr)
            rms = float(np.std(arr)) + 1e-6
            arr_uV = arr * (16.0 / rms)
            if abs(int(sr) - WI_SAMPLE_RATE_HZ) > 50:
                arr_uV = resample_poly(arr_uV, 128, 125).astype(np.float32)
            segments.append(arr_uV)

        base_noise = np.empty((n_samples, WI_N_CHANNELS), dtype=np.float32)
        for ch in range(WI_N_CHANNELS):
            src = segments[ch % len(segments)]
            if src.size < n_samples:
                reps = int(np.ceil(n_samples / src.size)) + 1
                src = np.tile(src, reps)
            max_off = max(1, src.size - n_samples)
            off = int((ch * 9973 + rng.integers(0, max_off)) % max_off)
            gain = float(rng.uniform(0.85, 1.18))
            base_noise[:, ch] = src[off : off + n_samples] * gain
        source_label = "real_neuralink_n1_wav_hybrid"
    else:
        print(f"[N1] Active stream: {SYNTHETIC_N1_HONEST_NAME}")
        white = rng.standard_normal((n_samples, WI_N_CHANNELS)).astype(np.float32)
        sos_pink = butter(2, [300.0, 6000.0], btype="bandpass", fs=WI_SAMPLE_RATE_HZ, output="sos")
        base_noise = sosfilt(sos_pink, white, axis=0).astype(np.float32)
        base_noise *= 16.0 / (np.std(base_noise) + 1e-6)
        source_label = "synthetic_1024ch_n1_shaped_0_real_bytes_http_404"

    n_trials_gen = 10 if n_ticks >= 1000 else max(1, n_ticks // 200)
    raw_int16, stim_mask, gt_spikes, artifact_only = inject_hybrid_icms_and_spikes(
        base_noise,
        tdm_period_ticks=WI_TDM_PERIOD_TICKS,
        seed=seed + 1,
        n_trials=n_trials_gen,
    )
    unspiked_int16 = np.clip(np.round((base_noise + artifact_only) / 0.25), -32000, 32000).astype(np.int16)
    prov["unspiked_raw_int16"] = unspiked_int16
    prov["trial_len_ticks"] = (n_ticks // n_trials_gen) if n_trials_gen > 1 else n_ticks
    prov["n_trials_loaded"] = n_trials_gen
    prov["pulse_onsets_samples"] = [int(pt * WI_SAMPLES_PER_TICK) for pt in np.nonzero(stim_mask > 0)[0]]
    return raw_int16, stim_mask, gt_spikes, artifact_only, source_label, prov


# ---------------------------------------------------------------------------
# Stream 2: Real Primate ICMS Artifacts (djoshea/eraasr, ALL 30 trials, 24ch)
# ---------------------------------------------------------------------------
def _extract_eraasr_tensor_from_mat(mat_path: Path) -> tuple[np.ndarray, str] | None:
    """Load real macaque ICMS tensor and variable name from ERAASR exampleDataTensor.mat."""
    try:
        md = loadmat(mat_path)
    except NotImplementedError:
        try:
            import h5py  # type: ignore

            with h5py.File(mat_path, "r") as hf:
                for k in hf.keys():
                    arr = np.asarray(hf[k])
                    if arr.ndim >= 2 and arr.size > 10000:
                        return arr.astype(np.float32), str(k)
        except Exception as exc:
            print(f"[ERAASR] HDF5 .mat load failed: {exc}")
        return None
    except Exception as exc:
        print(f"[ERAASR] scipy.io.loadmat failed: {exc}")
        return None

    best_k = ""
    best: np.ndarray | None = None
    for k, v in md.items():
        if k.startswith("__"):
            continue
        if isinstance(v, np.ndarray) and np.issubdtype(v.dtype, np.number) and v.ndim >= 2:
            if best is None or v.size > best.size:
                best = v
                best_k = k
    if best is None:
        return None
    return best.astype(np.float32), best_k


def detect_icms_pulse_onsets(
    stream_uV: np.ndarray,
    *,
    min_distance_samples: int = 45,
) -> tuple[np.ndarray, np.ndarray]:
    """Detect ICMS pulse onset samples and tick mask via smoothed envelope peak finding.

    Computes the cross-channel mean absolute voltage envelope smoothed over 12 samples
    (0.60 ms), locates peaks separated by >= min_distance_samples, and refines each
    peak back to its rising onset (first crossing of 18% local peak in [pk-14, pk+2]).
    On the 30-trial (150,000-sample / 15,000-tick) real macaque exampleDataTensor.mat
    stream, this recovers all 600 pulses (20 pulses/trial across all 30 trials).
    """
    n_samples = stream_uV.shape[0]
    n_ticks = n_samples // WI_SAMPLES_PER_TICK
    env = np.mean(np.abs(stream_uV), axis=1).astype(np.float32)
    kernel = np.ones(12, dtype=np.float32) / 12.0
    env_sm = np.convolve(env, kernel, mode="same")
    med_env = float(np.median(env_sm))
    max_env = float(np.max(env_sm))
    height = max(med_env * 10.0, max_env * 0.25, 150.0)

    peaks, _ = find_peaks(env_sm, distance=min_distance_samples, height=height)
    onsets: list[int] = []
    for pk in peaks:
        lo = max(0, int(pk) - 14)
        hi = min(n_samples, int(pk) + 8)
        local_max = float(np.max(env[lo:hi]))
        above = np.nonzero(env[lo : min(n_samples, int(pk) + 2)] > 0.18 * local_max)[0]
        onset = lo + int(above[0]) if above.size > 0 else int(pk)
        onsets.append(onset)

    onset_arr = np.asarray(onsets, dtype=np.int64)
    stim_mask = np.zeros(n_ticks, dtype=np.int32)
    for s in onset_arr:
        tk = int(s) // WI_SAMPLES_PER_TICK
        if 0 <= tk < n_ticks:
            stim_mask[tk] = 1
    return onset_arr, stim_mask


def load_eraasr_dataset(
    data_dir: Path,
    n_ticks: int = 2000,
    local_mat_path: Path | None = None,
    download: bool = True,
    seed: int = 2027,
    all_trials: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str, dict[str, Any]]:
    """Load djoshea/eraasr macaque ICMS tensor on its native 24 channels.

    When ``all_trials=True`` (default) and the real 3D ``exampleDataTensor.mat`` is
    present, ALL 30 trials (15,000 ticks = 7.5 s, 600 pulses) are evaluated rather than
    truncating to the first 4 trials.
    """
    eraasr_dir = data_dir / "eraasr"
    mat_path = local_mat_path if local_mat_path is not None else (eraasr_dir / "exampleDataTensor.mat")
    prov: dict[str, Any] = {
        "sha256": "",
        "tensor_shape": None,
        "n_channels_native": 0,
        "n_trials_loaded": 0,
        "trial_len_ticks": 500,
    }

    if not mat_path.exists() and download and local_mat_path is None:
        print("[ERAASR] Attempting to fetch djoshea/eraasr exampleDataTensor.mat ...")
        for url in ERAASR_URLS:
            ok, _ = _download_file(url, mat_path, timeout=45.0)
            if ok:
                print(f"[ERAASR] Downloaded real macaque ICMS tensor from {url}")
                break

    tensor: np.ndarray | None = None
    tensor_key = ""
    if mat_path.exists():
        prov["sha256"] = _sha256_file(mat_path)
        extracted = _extract_eraasr_tensor_from_mat(mat_path)
        if extracted is not None:
            tensor, tensor_key = extracted
            prov["tensor_shape"] = list(tensor.shape)
            prov["tensor_key"] = tensor_key

    rng = np.random.default_rng(seed)
    adc_lsb_uV = 0.25

    if tensor is not None:
        print(f"[ERAASR] Loaded real macaque ICMS tensor '{tensor_key}' shape={tensor.shape} from {mat_path}")
        if tensor.ndim == 3:
            key_lo = tensor_key.lower()
            if "trials_by_time_by_channels" in key_lo:
                t_perm = tensor  # (30 trials, 7501 samples @ 30 kHz, 24 channels)
            elif "time_by_channels_by_trials" in key_lo:
                t_perm = np.transpose(tensor, (2, 0, 1))
            elif "trials_by_channels_by_time" in key_lo:
                t_perm = np.transpose(tensor, (0, 2, 1))
            else:
                time_axis = int(np.argmax(tensor.shape))
                if time_axis == 1:
                    t_perm = tensor
                elif time_axis == 0:
                    t_perm = np.transpose(tensor, (2, 0, 1))
                else:
                    t_perm = np.transpose(tensor, (0, 2, 1))

            n_avail_trials, _, n_ch_native = t_perm.shape
            trial_samples_20k = 5000  # 250 ms = 500 ticks per trial @ 20 kHz
            trials_needed = n_avail_trials if all_trials else int(np.ceil((n_ticks * WI_SAMPLES_PER_TICK) / float(trial_samples_20k)))
            n_samples = trials_needed * trial_samples_20k if all_trials else (n_ticks * WI_SAMPLES_PER_TICK)
            n_ticks_eff = n_samples // WI_SAMPLES_PER_TICK

            # Resample each trial individually 30 kHz -> 20 kHz and baseline-subtract pre-stim quiet [:800]
            resampled_trials: list[np.ndarray] = []
            for ti in range(trials_needed):
                tr_raw = t_perm[ti % n_avail_trials]
                tr_20k = resample_poly(tr_raw, 2, 3, axis=0)[:trial_samples_20k].astype(np.float32)
                tr_20k -= np.median(tr_20k[: min(800, tr_20k.shape[0])], axis=0, keepdims=True)
                resampled_trials.append(tr_20k)
            stream_uV = np.concatenate(resampled_trials, axis=0)[:n_samples].copy()
            prov["n_trials_loaded"] = int(trials_needed)
            prov["trial_len_ticks"] = trial_samples_20k // WI_SAMPLES_PER_TICK
        else:
            n_samples = n_ticks * WI_SAMPLES_PER_TICK
            n_ticks_eff = n_ticks
            flat_tc = tensor if tensor.shape[0] >= tensor.shape[1] else tensor.T
            flat_tc = resample_poly(flat_tc, 2, 3, axis=0).astype(np.float32)
            flat_tc -= np.median(flat_tc, axis=0, keepdims=True)
            n_ch_native = flat_tc.shape[1]
            if flat_tc.shape[0] < n_samples:
                reps = int(np.ceil(n_samples / flat_tc.shape[0])) + 1
                flat_tc = np.tile(flat_tc, (reps, 1))
            stream_uV = flat_tc[:n_samples].copy()
            prov["n_trials_loaded"] = 1
            prov["trial_len_ticks"] = n_ticks_eff

        # Scale so peak ICMS artifacts sit cleanly near 4,200 uV within +/- 8,192 uV int16 range
        p995 = float(np.percentile(np.abs(stream_uV), 99.5)) + 1e-6
        scale_factor = 4200.0 / p995
        stream_uV *= scale_factor
        prov["n_channels_native"] = int(n_ch_native)
        prov["scale_factor"] = float(scale_factor)

        # Peak-based pulse onset detection BEFORE overlaying synthetic ground-truth spikes
        onsets, stim_mask = detect_icms_pulse_onsets(stream_uV, min_distance_samples=45)
        if int(stim_mask.sum()) < 5:
            stim_mask[::WI_TDM_PERIOD_TICKS] = 1
            onsets = np.nonzero(stim_mask)[0] * WI_SAMPLES_PER_TICK

        pulse_ticks = np.nonzero(stim_mask > 0)[0]
        trial_groups: list[list[int]] = []
        if pulse_ticks.size > 0:
            cur = [int(pulse_ticks[0])]
            for pt in pulse_ticks[1:]:
                if int(pt) - cur[-1] > 25:
                    trial_groups.append(cur)
                    cur = [int(pt)]
                else:
                    cur.append(int(pt))
            trial_groups.append(cur)
        within_ipis = [g[i + 1] - g[i] for g in trial_groups for i in range(len(g) - 1)]
        prov["n_trials_detected"] = len(trial_groups)
        prov["pulses_per_trial"] = [len(g) for g in trial_groups]
        prov["within_trial_ipi_ticks"] = sorted(set(within_ipis))
        prov["pulse_onsets_samples"] = [int(s) for s in onsets]
        print(
            f"[ERAASR] Native {n_ch_native}-ch macaque stream ({prov['n_trials_loaded']} trials, "
            f"{n_ticks_eff} ticks): detected {int(stim_mask.sum())} pulses across {len(trial_groups)} trials "
            f"(within_trial_ipi_ticks={prov['within_trial_ipi_ticks']})"
        )
        if all_trials and tensor.ndim == 3 and tensor.shape[0] == 30:
            assert int(stim_mask.sum()) == 600, (
                f"Expected 600 macaque ICMS pulses across all 30 trials, got {int(stim_mask.sum())}"
            )
            assert prov["pulses_per_trial"] == [20] * 30, (
                f"Expected 20 pulses/trial across all 30 trials, got {prov['pulses_per_trial']}"
            )
            assert all(5 <= ipi <= 7 for ipi in prov["within_trial_ipi_ticks"]), (
                f"Expected within-trial IPI in [5..7] ticks (~3.00 ms), got {prov['within_trial_ipi_ticks']}"
            )

        # Preserve real unspiked macaque stream for unspiked false-positive and spike-survival audits
        artifact_only = stream_uV.copy()
        prov["unspiked_raw_int16"] = np.clip(np.round(artifact_only / adc_lsb_uV), -32000, 32000).astype(np.int16)

        # Overlay known ground-truth extracellular spikes for spike-recovery F1 audit
        wf = _make_extracellular_spike_template()
        gt_spikes = np.zeros((n_ticks_eff, n_ch_native), dtype=np.uint8)
        spike_draws = rng.random((n_ticks_eff, n_ch_native)) < (18.0 * WI_SAMPLES_PER_TICK / WI_SAMPLE_RATE_HZ)
        for lag in range(1, 5):
            spike_draws[lag:] &= ~spike_draws[:-lag]
        st, sc = np.nonzero(spike_draws)
        offs = rng.integers(0, WI_SAMPLES_PER_TICK, size=st.size)
        for t_idx, ch, off in zip(st, sc, offs):
            s0 = int(t_idx) * WI_SAMPLES_PER_TICK + int(off)
            s1 = min(s0 + wf.size, n_samples)
            stream_uV[s0:s1, int(ch)] += 175.0 * wf[: s1 - s0]
            gt_spikes[min((s0 + 3) // WI_SAMPLES_PER_TICK, n_ticks_eff - 1), int(ch)] = 1

        raw_int16 = np.clip(np.round(stream_uV / adc_lsb_uV), -32000, 32000).astype(np.int16)
        source_label = f"real_eraasr_macaque_mat_{n_ch_native}ch_{prov['n_trials_loaded']}trials"
    else:
        print(
            "[ERAASR] SYNTHETIC FALLBACK ACTIVE: synthetic_macaque_icms_fallback_24ch "
            "(supply --eraasr-mat <path> for local exampleDataTensor.mat)"
        )
        n_samples = n_ticks * WI_SAMPLES_PER_TICK
        n_ch_fb = 24
        white = rng.standard_normal((n_samples, n_ch_fb)).astype(np.float32)
        sos_bp = butter(2, [250.0, 6000.0], btype="bandpass", fs=WI_SAMPLE_RATE_HZ, output="sos")
        base_noise = sosfilt(sos_bp, white, axis=0).astype(np.float32)
        base_noise *= 18.0 / (np.std(base_noise) + 1e-6)
        raw_int16, stim_mask, gt_spikes, artifact_only = inject_hybrid_icms_and_spikes(
            base_noise,
            tdm_period_ticks=6,
            seed=seed + 7,
            artifact_amp_uV=4500.0,
            spike_amp_uV=175.0,
        )
        prov["n_channels_native"] = n_ch_fb
        prov["n_trials_loaded"] = 1
        prov["trial_len_ticks"] = n_ticks
        prov["unspiked_raw_int16"] = np.clip(np.round((base_noise + artifact_only) / adc_lsb_uV), -32000, 32000).astype(np.int16)
        source_label = "synthetic_macaque_icms_fallback_24ch"

    return raw_int16, stim_mask, gt_spikes, artifact_only, source_label, prov


# ---------------------------------------------------------------------------
# Non-Causal Offline 3-Stage PCA-ERAASR Reference (O'Shea & Shenoy 2018)
# ---------------------------------------------------------------------------
def _apply_identical_clinical_blanking(
    cleaned_uV: np.ndarray,
    raw_int16: np.ndarray,
    stim_mask: np.ndarray,
) -> np.ndarray:
    """Apply the identical clinical blanking mask as Stage 1 GPU (enable_blanking=1)."""
    out = cleaned_uV.copy()
    n_samples = out.shape[0]
    abs_lsb = np.abs(raw_int16.astype(np.float32))
    bw = np.ones_like(out, dtype=np.float32)
    knee = (abs_lsb > _SAT_KNEE_LSB) & (abs_lsb <= _SAT_HARD_LSB)
    bw[knee] = (_SAT_HARD_LSB - abs_lsb[knee]) / (_SAT_HARD_LSB - _SAT_KNEE_LSB)
    bw[abs_lsb > _SAT_HARD_LSB] = 0.0
    for pt in np.nonzero(stim_mask > 0)[0]:
        s0 = int(pt) * WI_SAMPLES_PER_TICK
        bw[s0 : min(s0 + 4, n_samples)] = 0.0
        for s in range(4, 7):
            if s0 + s < n_samples:
                bw[s0 + s] *= float(s - 3) * 0.25
    out *= bw
    return out


def run_offline_pca_eraasr(
    raw_int16: np.ndarray,
    stim_mask: np.ndarray,
    *,
    n_pcs_ch: int = 4,
    n_pcs_pulse: int = 2,
    n_pcs_trial: int = 4,
    enable_blanking: bool = False,
    pulse_onsets_samples: list[int] | np.ndarray | None = None,
    adc_lsb_uV: float = 0.25,
) -> tuple[np.ndarray, float, float]:
    """Offline non-causal 3-stage PCA-ERAASR reference (O'Shea & Shenoy 2018).

    Buffers the entire multi-trial recording before running 3-stage PCA (lookahead equals
    the full recording duration). Uses matched DOF K_c=4, K_p=2, K_r=4 on multi-trial
    recordings (and k_r=0 on single-train synthetic streams).

    Returns ``(clean_uV, wall_ms, algorithmic_lookahead_ms)``.
    """
    t0 = time.perf_counter()
    raw_uV = raw_int16.astype(np.float32) * adc_lsb_uV
    n_samples, n_ch = raw_uV.shape
    n_ticks = stim_mask.size

    if pulse_onsets_samples is not None and len(pulse_onsets_samples) >= 4:
        onset_samples = np.asarray(pulse_onsets_samples, dtype=np.int64)
        onset_ticks = onset_samples // WI_SAMPLES_PER_TICK
    else:
        onset_ticks = np.nonzero(stim_mask > 0)[0].astype(np.int64)
        onset_samples = onset_ticks * WI_SAMPLES_PER_TICK

    cleaned = raw_uV.copy()
    if onset_samples.size >= 4:
        # Group pulses into trials separated by inter-train gaps > 25 ticks (12.5 ms)
        trials: list[list[int]] = []
        cur = [int(onset_samples[0])]
        for s_pos, tk_prev, tk_cur in zip(onset_samples[1:], onset_ticks[:-1], onset_ticks[1:]):
            if int(tk_cur) - int(tk_prev) > 25:
                trials.append(cur)
                cur = [int(s_pos)]
            else:
                cur.append(int(s_pos))
        trials.append(cur)

        is_single_train = len(trials) == 1
        if is_single_train and len(trials[0]) >= 40:
            all_p = trials[0]
            blk = 20
            trials = [all_p[i : i + blk] for i in range(0, len(all_p) - blk + 1, blk)]

        n_tr = len(trials)
        n_p = min(len(tr) for tr in trials)
        inner_diffs = [tr[i + 1] - tr[i] for tr in trials for i in range(len(tr) - 1)]
        med_ipi_s = int(np.median(inner_diffs)) if inner_diffs else 60
        pulse_len = min(max(med_ipi_s, 20), 60)

        if n_p >= 3:
            # 4D pulse-aligned tensor: (n_tr, n_p, pulse_len, n_ch)
            T_orig = np.zeros((n_tr, n_p, pulse_len, n_ch), dtype=np.float32)
            for ti in range(n_tr):
                for pi in range(n_p):
                    s0 = trials[ti][pi]
                    s1 = min(s0 + pulse_len, n_samples)
                    T_orig[ti, pi, : s1 - s0, :] = cleaned[s0:s1, :]
            T = T_orig.copy()

            # Stage A: Across-channel Leave-One-Channel-Out PCR (K_c = n_pcs_ch = 4)
            # Matches O'Shea & Shenoy (2018) ERAASR leave-out regression so single-channel
            # spikes on channel c are never projected onto eigenvectors containing channel c.
            k_c = min(n_pcs_ch, max(0, n_ch - 2))
            loo_ch_models: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
            V_ch_global: np.ndarray | None = None
            beta_global: np.ndarray | None = None
            if k_c > 0:
                X_ch = T.reshape(-1, n_ch).astype(np.float64, copy=False)
                G_ch = X_ch.T @ X_ch
                X_ch_out = X_ch.copy()
                if n_ch <= 32:
                    all_c = np.arange(n_ch)
                    for c in range(n_ch):
                        mask = all_c != c
                        eigvals, eigvecs = np.linalg.eigh(G_ch[np.ix_(mask, mask)])
                        ev = eigvals[-k_c:]
                        V_other = eigvecs[:, -k_c:]
                        Z_c = X_ch[:, mask] @ V_other
                        y_c = X_ch[:, c]
                        valid = ev > 1.0e-8
                        if np.any(valid):
                            beta = (Z_c[:, valid].T @ y_c) / ev[valid]
                            X_ch_out[:, c] = y_c - Z_c[:, valid] @ beta
                            loo_ch_models.append((mask, V_other[:, valid], beta))
                        else:
                            loo_ch_models.append((mask, V_other[:, :0], np.zeros(0, dtype=np.float64)))
                else:
                    # Fast vectorized leave-channel-out PCR for 1,024-ch arrays:
                    # Z_{-c} = Z_full - X_{:,c} V_{c,:} strictly excludes channel c.
                    _, eigvecs = np.linalg.eigh(G_ch)
                    V_ch = eigvecs[:, -k_c:]  # (n_ch, k_c)
                    Z_full = X_ch @ V_ch      # (N, k_c)
                    ZtZ_full = Z_full.T @ Z_full  # (k_c, k_c)
                    Zty_all = Z_full.T @ X_ch     # (k_c, n_ch)
                    x2_all = np.sum(X_ch * X_ch, axis=0)  # (n_ch,)
                    eye_k = 1.0e-6 * np.eye(k_c, dtype=np.float64)
                    # Build (n_ch, k_c, k_c) Gram and (n_ch, k_c) RHS strictly excluding c
                    v_z = V_ch[:, :, None] * Zty_all.T[:, None, :]  # (n_ch, k_c, k_c)
                    vv = V_ch[:, :, None] * V_ch[:, None, :]        # (n_ch, k_c, k_c)
                    A_loo = ZtZ_full[None, :, :] - v_z - np.swapaxes(v_z, 1, 2) + x2_all[:, None, None] * vv + eye_k[None, :, :]
                    b_loo = Zty_all.T - x2_all[:, None] * V_ch      # (n_ch, k_c)
                    beta_all = np.linalg.solve(A_loo, b_loo[:, :, None])[:, :, 0]  # (n_ch, k_c)
                    # X_hat_{:,c} = (Z_full - X_{:,c} V_{c,:}) @ beta_c
                    proj_c = Z_full @ beta_all.T - X_ch * np.sum(V_ch * beta_all, axis=1)[None, :]
                    X_ch_out = X_ch - proj_c
                    V_ch_global = V_ch
                    beta_global = beta_all
                T = X_ch_out.astype(np.float32).reshape(n_tr, n_p, pulse_len, n_ch)

            # Stage B: Across-pulse Leave-One-Pulse-Out PCR per channel (K_p = n_pcs_pulse = 2)
            # Excludes target pulse p when computing pulse PCs so isolated spikes on pulse p survive.
            k_p = min(n_pcs_pulse, max(0, n_p - 2))
            if k_p > 0:
                Xp = np.ascontiguousarray(np.transpose(T, (3, 1, 0, 2)).reshape(n_ch, n_p, -1)).astype(np.float64)
                G_p = Xp @ np.swapaxes(Xp, 1, 2)  # (n_ch, n_p, n_p)
                Xp_out = Xp.copy()
                all_p = np.arange(n_p)
                for p_idx in range(n_p):
                    mask = all_p != p_idx
                    G_sub = G_p[:, mask, :][:, :, mask]  # (n_ch, n_p-1, n_p-1)
                    ev_p, vec_p = np.linalg.eigh(G_sub)
                    ev_top = ev_p[:, -k_p:]         # (n_ch, k_p)
                    B_top = vec_p[:, :, -k_p:]      # (n_ch, n_p-1, k_p)
                    Z_p = np.swapaxes(B_top, 1, 2) @ Xp[:, mask, :]  # (n_ch, k_p, M)
                    y_p = Xp[:, p_idx : p_idx + 1, :]                 # (n_ch, 1, M)
                    num = np.sum(Z_p * y_p, axis=2)                   # (n_ch, k_p)
                    coef = np.where(ev_top > 1.0e-8, num / np.maximum(ev_top, 1.0e-8), 0.0)
                    Xp_out[:, p_idx, :] = Xp[:, p_idx, :] - np.einsum("ck,ckm->cm", coef, Z_p)
                T = np.transpose(Xp_out.astype(np.float32).reshape(n_ch, n_p, n_tr, pulse_len), (2, 1, 3, 0))

            # Stage C: Across-trial Leave-One-Trial-Out PCR (K_r = 4 on 30 macaque trials; 0 on single-train)
            k_r = 0 if is_single_train else min(n_pcs_trial, max(0, n_tr - 3))
            if n_tr >= 4 and k_r > 0:
                X_tr = T.reshape(n_tr, -1).astype(np.float64)
                G_r = X_tr @ X_tr.T  # (n_tr, n_tr)
                X_tr_out = X_tr.copy()
                all_tr = np.arange(n_tr)
                for ti in range(n_tr):
                    mask = all_tr != ti
                    ev_r, vec_r = np.linalg.eigh(G_r[np.ix_(mask, mask)])
                    ev_top = ev_r[-k_r:]
                    B_top = vec_r[:, -k_r:]
                    Z_r = B_top.T @ X_tr[mask]  # (k_r, M)
                    y_r = X_tr[ti]
                    valid = ev_top > 1.0e-8
                    if np.any(valid):
                        coef = (Z_r[valid] @ y_r) / ev_top[valid]
                        X_tr_out[ti] = y_r - coef @ Z_r[valid]
                T = X_tr_out.astype(np.float32).reshape(n_tr, n_p, pulse_len, n_ch)

            # Write cleaned pulse windows back + smooth inter-pulse tail continuation
            for ti in range(n_tr):
                for pi in range(n_p):
                    s0 = trials[ti][pi]
                    s1 = min(s0 + pulse_len, n_samples)
                    seg_len = s1 - s0
                    cleaned[s0:s1, :] = T[ti, pi, :seg_len, :]
                    if med_ipi_s > pulse_len and s1 < n_samples and seg_len >= 16:
                        if pi + 1 < n_p:
                            next_s = trials[ti][pi + 1]
                        elif ti + 1 < n_tr:
                            next_s = trials[ti + 1][0]
                        else:
                            next_s = n_samples
                        tail_end = min(next_s, n_samples)
                        if tail_end > s1:
                            art_end = T_orig[ti, pi, seg_len - 1, :] - T[ti, pi, seg_len - 1, :]
                            art_prev = T_orig[ti, pi, seg_len - 16, :] - T[ti, pi, seg_len - 16, :]
                            valid = (np.abs(art_prev) > 20.0) & ((art_prev * art_end) > 0.0)
                            ratio = np.where(
                                valid,
                                np.clip(art_end / np.where(valid, art_prev, 1.0), 0.15, 0.96),
                                0.66,
                            )
                            alpha_t = np.power(ratio, 1.0 / 15.0).astype(np.float32)
                            tail_n = tail_end - s1
                            exps = np.arange(1, tail_n + 1, dtype=np.float32)[:, None]
                            cleaned[s1:tail_end, :] -= art_end[None, :] * np.power(alpha_t[None, :], exps)

            # Clean post-train tail after each trial's final pulse (multi-trial recordings)
            if not is_single_train:
                tail_len = pulse_len
                tail_starts = [
                    trials[ti][n_p - 1] + pulse_len
                    for ti in range(n_tr)
                    if trials[ti][n_p - 1] + pulse_len + tail_len <= n_samples
                ]
                if len(tail_starts) >= 2 and k_c > 0:
                    tail_T = np.stack([cleaned[s : s + tail_len, :] for s in tail_starts], axis=0)
                    tail_X = tail_T.reshape(-1, n_ch).astype(np.float64, copy=False)
                    tail_X_out = tail_X.copy()
                    if loo_ch_models:
                        for c, (mask, V_other, beta) in enumerate(loo_ch_models):
                            if beta.size > 0:
                                tail_X_out[:, c] = tail_X[:, c] - (tail_X[:, mask] @ V_other) @ beta
                    elif V_ch_global is not None and beta_global is not None:
                        Z_t = tail_X @ V_ch_global
                        proj_t = Z_t @ beta_global.T - tail_X * np.sum(V_ch_global * beta_global, axis=1)[None, :]
                        tail_X_out = tail_X - proj_t
                    tail_T = tail_X_out.astype(np.float32).reshape(len(tail_starts), tail_len, n_ch)
                    if len(tail_starts) >= 4:
                        # Leave-one-trial-out mean subtraction on post-train tail
                        tail_sum = np.sum(tail_T, axis=0, keepdims=True)
                        tail_loo_mean = (tail_sum - tail_T) / float(len(tail_starts) - 1)
                        tail_T = tail_T - tail_loo_mean
                    for idx, s in enumerate(tail_starts):
                        cleaned[s : s + tail_len, :] = tail_T[idx]

    if enable_blanking:
        cleaned = _apply_identical_clinical_blanking(cleaned, raw_int16, stim_mask)

    bp = sosfilt(_STAGE1_SOS_BP, cleaned, axis=0).astype(np.float32)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    alg_lookahead_ms = n_ticks * (WI_SAMPLES_PER_TICK / WI_SAMPLE_RATE_HZ) * 1000.0
    return bp, wall_ms, alg_lookahead_ms


# ---------------------------------------------------------------------------
# Metrics: Non-Zap Rejection, Per-Trial Breakdown, Unspiked FP, Spike Survival, 1-to-1 F1
# ---------------------------------------------------------------------------
def build_post_pulse_eval_mask(stim_mask: np.ndarray) -> np.ndarray:
    """Boolean mask of strictly non-zap post-pulse ticks [+1..+5] after each pulse."""
    n_ticks = stim_mask.size
    post_mask = np.zeros(n_ticks, dtype=bool)
    for pt in np.nonzero(stim_mask > 0)[0]:
        for d in range(1, 6):
            t = int(pt) + d
            if t < n_ticks and stim_mask[t] == 0:
                post_mask[t] = True
    return post_mask


def compute_artifact_rejection_db(
    raw_int16: np.ndarray,
    clean_uV: np.ndarray,
    stim_mask: np.ndarray,
    adc_lsb_uV: float = 0.25,
) -> float:
    """Compute post-pulse artifact power rejection (dB) strictly on non-zap ticks [+1..+5]."""
    raw_uV = raw_int16.astype(np.float32) * adc_lsb_uV
    n_ticks = stim_mask.size
    n_ch = raw_int16.shape[1]
    post_mask = build_post_pulse_eval_mask(stim_mask)
    if not np.any(post_mask):
        post_mask = stim_mask == 0

    raw_t = raw_uV.reshape(n_ticks, WI_SAMPLES_PER_TICK, n_ch)[post_mask]
    cln_t = clean_uV.reshape(n_ticks, WI_SAMPLES_PER_TICK, n_ch)[post_mask]
    p_raw = float(np.mean(raw_t.astype(np.float64) ** 2)) + 1e-9
    p_cln = float(np.mean(cln_t.astype(np.float64) ** 2)) + 1e-9
    return float(10.0 * np.log10(p_raw / p_cln))


def compute_per_trial_rejection_db(
    raw_int16: np.ndarray,
    clean_uV: np.ndarray,
    stim_mask: np.ndarray,
    trial_len_ticks: int,
    adc_lsb_uV: float = 0.25,
) -> tuple[float, float, int, list[float]]:
    """Compute strictly non-zap post-pulse [+1..+5] rejection (dB) for every individual trial."""
    n_ticks = int(stim_mask.size)
    if trial_len_ticks <= 0 or trial_len_ticks >= n_ticks:
        db = compute_artifact_rejection_db(raw_int16, clean_uV, stim_mask, adc_lsb_uV=adc_lsb_uV)
        return db, db, 0, [db]

    n_trials = n_ticks // trial_len_ticks
    per_trial: list[float] = []
    for ti in range(n_trials):
        t0 = ti * trial_len_ticks
        t1 = t0 + trial_len_ticks
        s0 = t0 * WI_SAMPLES_PER_TICK
        s1 = t1 * WI_SAMPLES_PER_TICK
        db = compute_artifact_rejection_db(
            raw_int16[s0:s1], clean_uV[s0:s1], stim_mask[t0:t1], adc_lsb_uV=adc_lsb_uV
        )
        per_trial.append(float(db))

    arr = np.asarray(per_trial, dtype=np.float64)
    worst_idx = int(np.argmin(arr))
    return float(np.mean(arr)), float(arr[worst_idx]), worst_idx, per_trial


def compute_blanked_fraction_post_pulse(
    raw_int16: np.ndarray,
    stim_mask: np.ndarray,
    enable_blanking: bool,
) -> float:
    """Fraction of post-pulse [+1..+5] samples touched by saturation blanking."""
    if not enable_blanking:
        return 0.0
    n_ticks = stim_mask.size
    n_ch = raw_int16.shape[1]
    post_mask = build_post_pulse_eval_mask(stim_mask)
    if not np.any(post_mask):
        return 0.0
    abs_lsb = np.abs(raw_int16.reshape(n_ticks, WI_SAMPLES_PER_TICK, n_ch)[post_mask].astype(np.float32))
    return float(np.mean(abs_lsb > _SAT_KNEE_LSB))


def _init_omp_templates_mirror(n_channels: int, seed: int = 20261215) -> np.ndarray:
    """Replicate stage1_init_templates_kernel (16-tap asymmetric unit-norm templates) exactly."""
    base = np.array(
        [
            0.00,  0.00,  0.00,  0.00,
            0.00,  0.01,  0.02,  0.04,
            0.08,  0.14, -0.08, -0.58,
            -1.00, -0.34,  0.42,  0.29,
        ],
        dtype=np.float32,
    )
    ch = np.arange(n_channels, dtype=np.uint32)
    rng = (np.uint32(seed) ^ ((ch + np.uint32(1)) * np.uint32(2654435761))).astype(np.uint32)
    rng = np.where(rng == 0, np.uint32(1), rng)

    def _xs32(s: np.ndarray) -> np.ndarray:
        x = s.copy()
        x ^= (x << np.uint32(13))
        x ^= (x >> np.uint32(17))
        x ^= (x << np.uint32(5))
        return x

    rng = _xs32(rng)
    j_ahp = ((rng & np.uint32(0xFFFF)).astype(np.float32) / 65535.0 - 0.5) * 0.10
    rng = _xs32(rng)
    j_pre = ((rng & np.uint32(0xFFFF)).astype(np.float32) / 65535.0 - 0.5) * 0.06

    tpl = np.broadcast_to(base, (n_channels, 16)).copy()
    tpl[:, 14] += j_ahp
    tpl[:, 15] += j_ahp
    tpl[:, 10] += j_pre
    tpl[:, 11] += j_pre
    tpl -= tpl.mean(axis=1, keepdims=True)
    tpl /= np.maximum(np.linalg.norm(tpl, axis=1, keepdims=True), 1e-4)
    return tpl.astype(np.float32)


def detect_spikes_omp_mirror(
    clean_uV: np.ndarray,
    stim_mask: np.ndarray,
    *,
    seed: int = 20261215,
) -> np.ndarray:
    """Vectorized mirror of stage1_tiled_omp_demix_kernel (2-pass 4-subgroup 16-tap OMP).

    Applies the exact same tile geometry (4x4 spatial tiles on 1,024-ch; linear 16-ch slices
    otherwise), lag-1..3 autocovariance sigma_MF noise floor, 10-shift matched filter (p=3..12),
    and bounded neighbor-bleed subtraction so Offline ERAASR can be compared head-to-head
    under the native Stage-1 OMP detector as well as the shared matched-filter detector.
    """
    n_samples, n_ch = clean_uV.shape
    n_ticks = int(stim_mask.size)
    tpl_all = _init_omp_templates_mirror(n_ch, seed=seed)
    det = np.zeros((n_ticks, n_ch), dtype=np.float32)
    full_grid = (n_ch == WI_N_CHANNELS)
    k_ac1, k_ac2, k_ac3 = 0.51355, -0.25888, -0.46883

    tiles: list[np.ndarray] = []
    if full_grid:
        for ty in range(8):
            for tx in range(8):
                gchs = [((ty * 4 + (c >> 2)) * 32 + (tx * 4 + (c & 3))) for c in range(16)]
                tiles.append(np.asarray(gchs, dtype=np.int32))
    else:
        for base_ch in range(0, n_ch, 16):
            end_ch = min(base_ch + 16, n_ch)
            tiles.append(np.arange(base_ch, end_ch, dtype=np.int32))

    # Pad 6 leading zeros matching d_ring_hist initialization at tick 0
    padded = np.zeros((6 + n_ticks * WI_SAMPLES_PER_TICK, n_ch), dtype=np.float32)
    copy_len = min(n_samples, n_ticks * WI_SAMPLES_PER_TICK)
    padded[6 : 6 + copy_len, :] = clean_uV[:copy_len, :]

    from numpy.lib.stride_tricks import sliding_window_view
    win_all = sliding_window_view(padded, window_shape=16, axis=0)[::WI_SAMPLES_PER_TICK][:n_ticks]

    shifts = np.arange(3, 13, dtype=np.int32)
    is_zap = stim_mask > 0
    noise_clip = np.where(is_zap, 60.0, 45.0).astype(np.float32)
    max_sig = np.where(is_zap, 65.0, 32.0).astype(np.float32)
    mult = np.where(is_zap, 6.5, 5.2).astype(np.float32)

    for gchs in tiles:
        m = int(gchs.size)
        sig = win_all[:, gchs, :].copy()      # (T, m, 16)
        tpl = tpl_all[gchs, :]                # (m, 16)

        sc = np.clip(sig, -noise_clip[:, None, None], noise_clip[:, None, None])
        mean_abs = np.mean(np.abs(sc), axis=(1, 2))
        r0 = np.mean(sc * sc, axis=(1, 2))
        r1 = np.mean(sc[:, :, :13] * sc[:, :, 1:14], axis=(1, 2))
        r2 = np.mean(sc[:, :, :13] * sc[:, :, 2:15], axis=(1, 2))
        r3 = np.mean(sc[:, :, :13] * sc[:, :, 3:16], axis=(1, 2))
        corr_sq = np.maximum(1.0 + 2.0 * (k_ac1 * r1 + k_ac2 * r2 + k_ac3 * r3) / np.maximum(r0, 1e-4), 0.5)
        sigma_mf = np.clip(mean_abs * 1.25331414 * np.sqrt(corr_sq), 6.5, max_sig)
        thresh = mult * sigma_mf  # (T,)

        subgroups: list[list[int]] = []
        if full_grid:
            for q in range(4):
                qx, qy = q & 1, q >> 1
                subgroups.append([(qy * 2 + dy) * 4 + (qx * 2 + dx) for dy in range(2) for dx in range(2)])
        else:
            for q in range(4):
                subgroups.append([q * 4 + k for k in range(4) if q * 4 + k < m])

        if full_grid:
            idx = np.arange(m)
            lx, ly = idx & 3, idx >> 2
            d2_mat = (lx[:, None] - lx[None, :]) ** 2 + (ly[:, None] - ly[None, :]) ** 2
            d2_lim = 6
            bleed_c = 0.35
        else:
            idx = np.arange(m)
            d2_mat = (idx[:, None] - idx[None, :]) ** 2
            d2_lim = 1
            bleed_c = 0.25

        shift_info = []
        for p in shifts:
            ks = max(0, 12 - int(p))
            s0 = int(p) - 12 + ks
            s1 = int(p) - 12 + 16
            t_seg = tpl[:, ks:]
            e_seg = np.sum(t_seg * t_seg, axis=1)
            valid = e_seg > 0.25
            inv_e = np.where(valid, 1.0 / np.maximum(e_seg, 1e-8), 0.0)
            shift_info.append((int(p), ks, s0, s1, t_seg, inv_e, np.sqrt(inv_e)))

        tile_cnt = np.zeros((n_ticks, m), dtype=np.float32)

        for pass_idx in range(2):
            best_sc = np.zeros((n_ticks, m), dtype=np.float32)
            best_am = np.zeros((n_ticks, m), dtype=np.float32)
            best_p = np.full((n_ticks, m), 3, dtype=np.int32)
            for p, ks, s0, s1, t_seg, inv_e, sqrt_inv_e in shift_info:
                dot = np.einsum("tmk,mk->tm", sig[:, :, s0:s1], t_seg)
                sc_p = dot * sqrt_inv_e[None, :]
                better = sc_p > best_sc
                best_sc = np.where(better, sc_p, best_sc)
                best_am = np.where(better, dot * inv_e[None, :], best_am)
                best_p = np.where(better, p, best_p)

            for sg in subgroups:
                if not sg:
                    continue
                sg_arr = np.asarray(sg, dtype=np.int32)
                sg_sc = best_sc[:, sg_arr]
                local_best = np.argmax(sg_sc, axis=1)
                max_sc = sg_sc[np.arange(n_ticks), local_best]
                wc = np.where(max_sc > thresh, sg_arr[local_best], -1)
                active_t = np.nonzero(wc >= 0)[0]
                if active_t.size == 0:
                    continue
                w_ch = wc[active_t]
                tile_cnt[active_t, w_ch] += 1.0
                if pass_idx == 0:
                    w_am = best_am[active_t, w_ch]
                    w_p = best_p[active_t, w_ch]
                    for ti, wci, wam, wp in zip(active_t, w_ch, w_am, w_p):
                        ks = max(0, 12 - int(wp))
                        s0 = int(wp) - 12 + ks
                        s1 = int(wp) - 12 + 16
                        tv = tpl[wci, ks:]
                        ne = float(np.sum(tv * tv))
                        sig[ti, wci, s0:s1] -= wam * tv
                        if ne > 0.25:
                            d2_row = d2_mat[wci]
                            nbrs = np.nonzero((d2_row > 0) & (d2_row <= d2_lim))[0]
                            if nbrs.size > 0:
                                ndot = sig[ti, nbrs, s0:s1] @ tv
                                max_bleed = wam * (bleed_c / np.sqrt(d2_row[nbrs].astype(np.float32)))
                                sub_amp = np.clip(ndot / ne, 0.0, max_bleed)
                                sig[ti, nbrs, s0:s1] -= sub_amp[:, None] * tv[None, :]

        det[:, gchs] = tile_cnt

    return det


def detect_spikes_shared(
    clean_uV: np.ndarray,
    stim_mask: np.ndarray,
    *,
    sigma_mult: float = 6.0,
    quiet_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Shared trough-aligned matched-filter spike detector applied identically to every cleaner.

    Slices ``full[12 : 12 + n_samples]`` so a 16-tap spike starting at ``s0`` (trough at
    ``s0 + 3``) peaks at ``s0 + 3``, and estimates median/MAD strictly on ``quiet_mask``
    samples so post-pulse residuals never bias the detection threshold.
    """
    n_samples, n_ch = clean_uV.shape
    n_ticks = stim_mask.size
    wf = _make_extracellular_spike_template()
    wf = wf / (float(np.linalg.norm(wf)) + 1e-8)
    kern = wf[::-1]

    scores = np.empty((n_samples, n_ch), dtype=np.float32)
    for ch in range(n_ch):
        full = np.convolve(clean_uV[:, ch], kern, mode="full")
        scores[:, ch] = full[12 : 12 + n_samples]

    if quiet_mask is None:
        in_tr = build_post_pulse_eval_mask(stim_mask)
        q_mask = np.ones(n_ticks, dtype=bool)
        q_mask[: min(20, n_ticks)] = False
        q_mask[stim_mask > 0] = False
        q_mask &= ~in_tr
    else:
        q_mask = np.asarray(quiet_mask, dtype=bool)

    ref_scores = scores[np.repeat(q_mask, WI_SAMPLES_PER_TICK)] if np.any(q_mask) else scores
    med = np.median(ref_scores, axis=0, keepdims=True)
    mad = np.median(np.abs(ref_scores - med), axis=0) / 0.6745 + 1e-3
    thresh = sigma_mult * mad[None, :]

    sc_ticks = scores.reshape(n_ticks, WI_SAMPLES_PER_TICK, n_ch).max(axis=1)
    det = (sc_ticks > thresh).astype(np.float32)

    # 2-tick refractory non-maximum suppression
    for t in range(1, n_ticks):
        both = (det[t] > 0.5) & (det[t - 1] > 0.5)
        if np.any(both):
            keep_cur = sc_ticks[t] > sc_ticks[t - 1]
            det[t - 1, both & keep_cur] = 0.0
            det[t, both & (~keep_cur)] = 0.0

    det[stim_mask > 0] = 0.0
    return det


def compute_detection_rate_hz_ch(
    det_per_tick: np.ndarray,
    eval_mask: np.ndarray,
) -> float:
    """Mean event detection rate (Hz per channel) over ticks where ``eval_mask`` is True."""
    mask = np.asarray(eval_mask, dtype=bool)
    n_valid_ticks = int(np.sum(mask))
    n_ch = int(det_per_tick.shape[1])
    if n_valid_ticks == 0 or n_ch == 0:
        return 0.0
    sec = n_valid_ticks * (WI_SAMPLES_PER_TICK / float(WI_SAMPLE_RATE_HZ))
    n_det = float(np.sum(det_per_tick[mask] > 0.5))
    return float(n_det / (sec * n_ch))


def compute_spike_recovery_f1(
    gt_spikes: np.ndarray,
    pred_spike_counts: np.ndarray,
    stim_mask: np.ndarray,
    tol_ticks: int = 1,
    eval_mask: np.ndarray | None = None,
) -> tuple[float, float, float]:
    """Compute (precision, recall, F1) with strict 1-to-1 per-channel greedy matching."""
    n_ticks, n_ch = gt_spikes.shape
    if eval_mask is None:
        valid = np.ones(n_ticks, dtype=bool)
        valid[: min(20, valid.size)] = False
        valid[stim_mask > 0] = False
    else:
        valid = np.asarray(eval_mask, dtype=bool).copy()
        valid[stim_mask > 0] = False

    gt = (gt_spikes > 0) & valid[:, None]
    pred = (pred_spike_counts > 0.5) & valid[:, None]

    tp = 0
    total_gt = int(np.sum(gt))
    total_pred = int(np.sum(pred))

    for ch in range(n_ch):
        g_idx = np.nonzero(gt[:, ch])[0]
        p_idx = np.nonzero(pred[:, ch])[0]
        if g_idx.size == 0 or p_idx.size == 0:
            continue
        i = 0
        j = 0
        while i < g_idx.size and j < p_idx.size:
            diff = int(p_idx[j]) - int(g_idx[i])
            if abs(diff) <= tol_ticks:
                tp += 1
                i += 1
                j += 1
            elif diff < -tol_ticks:
                j += 1
            else:
                i += 1

    assert tp <= min(total_pred, total_gt), f"1-to-1 matching violated: tp={tp} > min({total_pred}, {total_gt})"
    recall = tp / max(total_gt, 1)
    precision = tp / max(total_pred, 1)
    f1 = (2.0 * precision * recall) / max(precision + recall, 1e-9)
    return float(precision), float(recall), float(f1)


def measure_single_channel_spike_survival(
    raw_unspiked_int16: np.ndarray,
    stim_mask: np.ndarray,
    *,
    pulse_onsets_samples: list[int] | np.ndarray | None,
    trial_len_ticks: int,
    run_gpu: bool,
    lib_path: Path | None,
    spike_amp_uV: float = 150.0,
    adc_lsb_uV: float = 0.25,
) -> dict[str, Any]:
    """Measure single-channel -150 uV spike amplitude survival (%) during post-pulse recovery.

    Tests EVERY channel on <=32-ch probes (all 24 macaque channels, explicitly reporting Ch 10)
    or 8 representative channels on 1,024-ch arrays. Because Stage 1 is strictly causal, GPU
    perturbation runs on the first trial slice (500 ticks) produce bit-exact identical waveforms
    to running the full 30-trial stream; Offline 3-Stage ERAASR is evaluated across all trials.
    """
    n_samples, n_ch = raw_unspiked_int16.shape
    wf = _make_extracellular_spike_template()
    ref_bp = sosfilt(_STAGE1_SOS_BP, np.concatenate([spike_amp_uV * wf, np.zeros(8, dtype=np.float32)]))
    ref_trough = float(np.min(ref_bp))  # Negative uV

    if pulse_onsets_samples is not None and len(pulse_onsets_samples) >= 13:
        s_inj = int(pulse_onsets_samples[12]) + 25  # Steady-state pulse #12, k=25 (1.25 ms post-pulse)
    else:
        pts = np.nonzero(stim_mask > 0)[0]
        p_pick = int(pts[min(12, pts.size - 1)]) if pts.size > 0 else 100
        s_inj = p_pick * WI_SAMPLES_PER_TICK + 25
    s_inj = min(s_inj, n_samples - wf.size - 8)

    if n_ch <= 32:
        test_chs = list(range(n_ch))
        off_raw = raw_unspiked_int16
        off_mask = stim_mask
        off_onsets = pulse_onsets_samples
    else:
        test_chs = [0, 10, 512, n_ch - 1]
        off_ticks = min(int(stim_mask.size), max(400, (s_inj // WI_SAMPLES_PER_TICK) + 20))
        off_raw = np.ascontiguousarray(raw_unspiked_int16[: off_ticks * WI_SAMPLES_PER_TICK])
        off_mask = np.ascontiguousarray(stim_mask[:off_ticks])
        off_onsets = None

    delta_lsb = np.round((spike_amp_uV * wf) / adc_lsb_uV).astype(np.int32)

    # 1. Offline 3-Stage ERAASR single-channel spike survival
    off_base, _, _ = run_offline_pca_eraasr(
        off_raw, off_mask, enable_blanking=False, pulse_onsets_samples=off_onsets
    )
    off_survs: list[float] = []
    off_ch10 = 0.0
    for ch in test_chs:
        raw_p = off_raw.copy()
        seg = raw_p[s_inj : s_inj + wf.size, ch].astype(np.int32) + delta_lsb
        raw_p[s_inj : s_inj + wf.size, ch] = np.clip(seg, -32000, 32000).astype(np.int16)
        off_p, _, _ = run_offline_pca_eraasr(
            raw_p, off_mask, enable_blanking=False, pulse_onsets_samples=off_onsets
        )
        diff = off_p[s_inj : s_inj + wf.size + 6, ch] - off_base[s_inj : s_inj + wf.size + 6, ch]
        surv = float((np.min(diff) / ref_trough) * 100.0) if ref_trough < -1.0 else 0.0
        off_survs.append(surv)
        if ch == 10:
            off_ch10 = surv

    # 2. Causal Stage-1 GPU single-channel spike survival (bit-exact on prefix covering s_inj)
    gpu_survs: list[float] = []
    gpu_ch10 = 0.0
    if run_gpu:
        base_prefix = trial_len_ticks if n_ch <= 32 else min(400, trial_len_ticks)
        prefix_ticks = min(int(stim_mask.size), max(base_prefix, (s_inj // WI_SAMPLES_PER_TICK) + 20))
        prefix_samples = prefix_ticks * WI_SAMPLES_PER_TICK
        raw_pref = np.ascontiguousarray(raw_unspiked_int16[:prefix_samples])
        mask_pref = np.ascontiguousarray(stim_mask[:prefix_ticks])
        _, gpu_base, _ = replay_stage1_raw(
            raw_pref, mask_pref, enable_blanking=False, return_clean=True, return_spikes=False, lib_path=lib_path
        )
        assert gpu_base is not None
        for ch in test_chs:
            raw_p = raw_pref.copy()
            seg = raw_p[s_inj : s_inj + wf.size, ch].astype(np.int32) + delta_lsb
            raw_p[s_inj : s_inj + wf.size, ch] = np.clip(seg, -32000, 32000).astype(np.int16)
            _, gpu_p, _ = replay_stage1_raw(
                raw_p, mask_pref, enable_blanking=False, return_clean=True, return_spikes=False, lib_path=lib_path
            )
            assert gpu_p is not None
            diff = gpu_p[s_inj : s_inj + wf.size + 6, ch] - gpu_base[s_inj : s_inj + wf.size + 6, ch]
            surv = float((np.min(diff) / ref_trough) * 100.0) if ref_trough < -1.0 else 0.0
            gpu_survs.append(surv)
            if ch == 10:
                gpu_ch10 = surv

    return {
        "test_channels": test_chs,
        "gpu_mean_pct": float(np.mean(gpu_survs)) if gpu_survs else 0.0,
        "gpu_min_pct": float(np.min(gpu_survs)) if gpu_survs else 0.0,
        "gpu_ch10_pct": float(gpu_ch10),
        "gpu_per_ch": [round(x, 2) for x in gpu_survs],
        "off_mean_pct": float(np.mean(off_survs)) if off_survs else 0.0,
        "off_min_pct": float(np.min(off_survs)) if off_survs else 0.0,
        "off_ch10_pct": float(off_ch10),
    }


# ---------------------------------------------------------------------------
# Plotting and Benchmark Runner
# ---------------------------------------------------------------------------
def _latency_bar_color(val_ms: float) -> str:
    """Color latency bars green ONLY if <= 2.0 ms; amber for > 2.0 ms; red for > 10.0 ms."""
    if val_ms <= 2.0:
        return "#3fb950"
    if val_ms <= 10.0:
        return "#d29922"
    return "#f85149"


def _plot_real_dataset_comparison(
    n1_raw: np.ndarray,
    n1_clean_gpu_nb: np.ndarray | None,
    n1_clean_pca_nb: np.ndarray,
    n1_res: DatasetBenchmarkResult,
    er_raw: np.ndarray,
    er_clean_gpu_nb: np.ndarray | None,
    er_clean_pca_nb: np.ndarray,
    er_res: DatasetBenchmarkResult,
    out_png: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.0), dpi=150)
    fig.patch.set_facecolor("#0d1117")
    for ax in axes.flat:
        ax.set_facecolor("#161b22")
        ax.tick_params(colors="#c9d1d9", labelsize=8.5)
        for sp in ax.spines.values():
            sp.set_color("#30363d")
        ax.xaxis.label.set_color("#c9d1d9")
        ax.yaxis.label.set_color("#c9d1d9")
        ax.title.set_color("#f0f6fc")

    # Panel 1: 1,024-ch Synthetic N1-Shaped Throughput Benchmark (or real N1 .wav if locally supplied)
    s0_n1, s1_n1 = 400, min(1100, n1_raw.shape[0])
    t_n1_ms = (np.arange(s0_n1, s1_n1) / float(WI_SAMPLE_RATE_HZ)) * 1000.0
    ch_n1 = min(128, n1_raw.shape[1] - 1)
    is_real_n1 = "real_neuralink" in n1_res.source_label
    n1_header = (
        "Real Neuralink N1 1,024ch Hybrid"
        if is_real_n1
        else "1,024-ch Synthetic N1-Shaped Throughput Benchmark (0 real N1 bytes; data.zip HTTP 404)"
    )

    ax = axes[0, 0]
    ax.plot(t_n1_ms, n1_raw[s0_n1:s1_n1, ch_n1] * 0.25, color="#ff7b72", alpha=0.50, lw=0.75, label="Raw + Rank-6 ICMS (uV)")
    ax.plot(t_n1_ms, n1_clean_pca_nb[s0_n1:s1_n1, ch_n1], color="#d2a8ff", alpha=0.80, lw=0.85, label="Offline 3-Stage ERAASR (blank=0)")
    if n1_clean_gpu_nb is not None:
        ax.plot(t_n1_ms, n1_clean_gpu_nb[s0_n1:s1_n1, ch_n1], color="#3fb950", lw=0.95, label="Stage-1 Causal LOCO GPU (blank=0)")
    ax.set_title(
        f"{n1_header}\n"
        f"NB Rej: GPU={n1_res.gpu_artifact_rejection_noblank_dB:.1f} vs Offline={n1_res.offline_eraasr_artifact_rejection_noblank_dB or 0.0:.1f} dB | "
        f"In-Train F1: Shared MF={n1_res.gpu_in_train_f1:.2f}, GPU OMP={n1_res.gpu_omp_in_train_f1:.2f}",
        fontsize=8.3,
    )
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Amplitude (uV)")
    ax.set_ylim(-600, 600)
    ax.legend(facecolor="#0d1117", edgecolor="#30363d", labelcolor="#c9d1d9", fontsize=7.5, loc="upper right")
    ax.grid(alpha=0.18, color="#8b949e")

    # Panel 2: Real Macaque ICMS (Native 24ch, ALL 30 Trials / 600 Pulses)
    s0_er = min(1020, max(0, er_raw.shape[0] - 700))
    s1_er = min(s0_er + 700, er_raw.shape[0])
    t_er_ms = (np.arange(s0_er, s1_er) / float(WI_SAMPLE_RATE_HZ)) * 1000.0
    ch_er = min(10, er_raw.shape[1] - 1)
    er_badge = (
        f"Real Macaque .mat (Native {er_res.n_channels}ch, All {er_res.n_trials} Trials / {er_res.n_pulses} Pulses)"
        if "real_eraasr" in er_res.source_label
        else f"Synthetic Fallback ({er_res.n_channels}ch)"
    )

    ax = axes[0, 1]
    ax.plot(t_er_ms, er_raw[s0_er:s1_er, ch_er] * 0.25, color="#ff7b72", alpha=0.45, lw=0.70, label="Raw Macaque 333 Hz ICMS Ch 10 (uV)")
    ax.plot(t_er_ms, er_clean_pca_nb[s0_er:s1_er, ch_er], color="#d2a8ff", alpha=0.85, lw=0.85, label="Offline 3-Stage ERAASR (K=4,2,4; blank=0)")
    if er_clean_gpu_nb is not None:
        ax.plot(t_er_ms, er_clean_gpu_nb[s0_er:s1_er, ch_er], color="#58a6ff", lw=0.95, label="Stage-1 Causal LOCO GPU (K=4; blank=0)")
    er_raw_pk_mv = float(np.max(np.abs(er_raw[s0_er:s1_er, ch_er])) * 0.25) / 1000.0
    ax.set_title(
        f"{er_badge}\n"
        f"30-Tr Mean/Min NB: GPU={er_res.gpu_per_trial_mean_rej_noblank_dB:.1f}/{er_res.gpu_per_trial_min_rej_noblank_dB:.1f} vs "
        f"Off={er_res.offline_eraasr_per_trial_mean_rej_noblank_dB or 0.0:.1f}/{er_res.offline_eraasr_per_trial_min_rej_noblank_dB or 0.0:.1f} dB | "
        f"1ch Surv: GPU={er_res.gpu_single_ch_spike_survival_mean_pct:.0f}% vs LOO-Off={er_res.offline_eraasr_single_ch_spike_survival_mean_pct:.0f}%\n"
        f"In-Train F1: Shared MF={er_res.gpu_in_train_f1:.2f} (Off={er_res.offline_eraasr_in_train_f1 or 0.0:.2f}), "
        f"GPU OMP={er_res.gpu_omp_in_train_f1:.2f} | 0-Inj In-Tr Rate: GPU={er_res.gpu_unspiked_in_train_fp_hz_ch:.0f} vs Off={er_res.offline_eraasr_unspiked_in_train_fp_hz_ch or 0.0:.0f} Hz/ch",
        fontsize=7.8,
    )
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Amplitude (uV, clipped ±600)")
    ax.set_ylim(-600, 600)
    ax.text(
        0.015, 0.035,
        f"raw pk ±{er_raw_pk_mv:.1f} mV clipped",
        transform=ax.transAxes,
        color="#ff7b72",
        alpha=0.85,
        fontsize=7.2,
        va="bottom",
        ha="left",
    )
    ax.legend(facecolor="#0d1117", edgecolor="#30363d", labelcolor="#c9d1d9", fontsize=7.3, loc="upper right")
    ax.grid(alpha=0.18, color="#8b949e")

    # Panel 3: Non-Zap [+1..+5] Artifact Rejection (Blank=0 vs Blank=1)
    ax = axes[1, 0]
    n1_short = "Real N1 1024ch" if is_real_n1 else "Synth N1-Shaped\n1024ch (0 real B)"
    labels = [
        f"{n1_short}\nCausal GPU",
        f"{n1_short}\nOffline 3-Stg",
        f"Real Macaque {er_res.n_channels}ch\nCausal ({er_res.n_trials} tr)",
        f"Real Macaque {er_res.n_channels}ch\nOffline ({er_res.n_trials} tr)",
    ]
    nb_vals = [
        n1_res.gpu_artifact_rejection_noblank_dB,
        n1_res.offline_eraasr_artifact_rejection_noblank_dB or 0.0,
        er_res.gpu_artifact_rejection_noblank_dB,
        er_res.offline_eraasr_artifact_rejection_noblank_dB or 0.0,
    ]
    b1_vals = [
        n1_res.gpu_artifact_rejection_dB,
        n1_res.offline_eraasr_artifact_rejection_dB or 0.0,
        er_res.gpu_artifact_rejection_dB,
        er_res.offline_eraasr_artifact_rejection_dB or 0.0,
    ]
    x = np.arange(len(labels))
    w = 0.35
    bars_nb = ax.bar(x - w / 2, nb_vals, width=w, color="#58a6ff", label="Zero Blanking (Pure Subtraction)")
    bars_b1 = ax.bar(x + w / 2, b1_vals, width=w, color="#3fb950", label="Matched Post-Pulse Blanking")
    for rect, val in zip(bars_nb, nb_vals):
        ax.text(rect.get_x() + rect.get_width() / 2, val + 0.6, f"{val:.1f}", ha="center", color="#c9d1d9", fontsize=7.8)
    for rect, val in zip(bars_b1, b1_vals):
        ax.text(rect.get_x() + rect.get_width() / 2, val + 0.6, f"{val:.1f}", ha="center", color="#c9d1d9", fontsize=7.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.6)
    ax.set_ylabel("Strict Non-Zap [+1..+5] Rejection (dB)")
    ax.set_ylim(0, max(max(nb_vals + b1_vals) + 6.0, 44.0))
    ax.set_title("Non-Zap Post-Pulse Artifact Rejection: Pure Subtraction vs. Matched Blanking", fontsize=9.2)
    ax.legend(facecolor="#0d1117", edgecolor="#30363d", labelcolor="#c9d1d9", fontsize=8)
    ax.grid(axis="y", alpha=0.18, color="#8b949e")

    # Panel 4: Causal vs Non-Causal Total Latency (green ONLY if <= 2.0 ms; amber/red if > 2.0 ms)
    ax = axes[1, 1]
    lat_labels = [
        f"Stage-1 GPU\nMacaque {er_res.n_channels}ch p99.9",
        "Stage-1 GPU\n1024ch Synth p50",
        "Stage-1 GPU\n1024ch Synth p99.9",
        f"Offline 3-Stage\n({er_res.n_trials}-trial lookahead)",
    ]
    lat_vals = [
        max(er_res.gpu_p999_ms + er_res.gpu_alg_lag_ms, 0.01),
        max(n1_res.gpu_p50_ms + n1_res.gpu_alg_lag_ms, 0.01),
        max(n1_res.gpu_p999_ms + n1_res.gpu_alg_lag_ms, 0.01),
        max((er_res.offline_eraasr_alg_lag_ms or 7500.0) + (er_res.offline_eraasr_wall_ms or 0.0), 1.0),
    ]
    colors = [_latency_bar_color(v) for v in lat_vals]
    bars = ax.bar(lat_labels, lat_vals, color=colors, width=0.52)
    budget_line = ax.axhline(2.0, color="#d29922", ls="--", lw=1.2, label="2.0 ms Closed-Loop Budget")
    ax.set_yscale("log")
    ax.set_ylim(0.1, max(max(lat_vals) * 6.0, 20000.0))
    ax.set_ylabel("Total Algorithmic + Compute Latency (ms, log)")
    ax.set_title("Closed-Loop Latency Audit (Green <= 2.0 ms; Amber/Red > 2.0 ms)", fontsize=9.2)
    for rect, val in zip(bars, lat_vals):
        cx_bar = rect.get_x() + rect.get_width() / 2
        if 1.00 <= val <= 2.8:
            ax.text(cx_bar, val * 0.36, f"{val:.2f} ms", ha="center", va="center", color="#0d1117", fontweight="bold", fontsize=8.0)
        elif val < 1.00:
            ax.text(cx_bar, val * 1.12, f"{val:.2f} ms", ha="center", va="bottom", color="#c9d1d9", fontsize=8.0)
        else:
            ax.text(cx_bar, val * 1.25, f"{val:.1f} ms", ha="center", va="bottom", color="#c9d1d9", fontsize=8.0)
    active_colors = set(colors)
    legend_handles = [budget_line]
    if "#3fb950" in active_colors:
        legend_handles.append(Patch(facecolor="#3fb950", label="<= 2.0 ms (Meets Budget)"))
    if "#d29922" in active_colors:
        legend_handles.append(Patch(facecolor="#d29922", label="> 2.0 ms (Exceeds Budget)"))
    if "#f85149" in active_colors:
        legend_handles.append(Patch(facecolor="#f85149", label=">> 2.0 ms (Non-Causal Offline)"))
    ax.legend(handles=legend_handles, facecolor="#0d1117", edgecolor="#30363d", labelcolor="#c9d1d9", fontsize=7.5, loc="upper left")
    ax.grid(axis="y", alpha=0.18, color="#8b949e")

    fig.suptitle(
        "Stage-1 Causal LOCO Artifact Cleaning (GPU) vs. Offline 3-Stage PCA-ERAASR (All 30 Macaque Trials + 1,024-ch Synthetic Throughput)",
        color="#f0f6fc",
        fontsize=10.8,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)


def _evaluate_dataset(
    *,
    dataset_name: str,
    source_label: str,
    raw_int16: np.ndarray,
    stim_mask: np.ndarray,
    gt_spikes: np.ndarray,
    prov: dict[str, Any],
    n_source_files: int,
    run_gpu: bool,
    lib_path: Path | None,
    omp_seed: int = 20261215,
) -> tuple[DatasetBenchmarkResult, np.ndarray | None, np.ndarray]:
    """Run Offline 3-Stage PCA-ERAASR (K=4,2,4) and Stage-1 Causal LOCO GPU apples-to-apples."""
    n_ticks = int(stim_mask.size)
    n_channels = int(raw_int16.shape[1])
    n_trials = int(prov.get("n_trials_loaded", 1))
    trial_len_ticks = int(prov.get("trial_len_ticks", n_ticks))
    pulse_onsets = prov.get("pulse_onsets_samples")
    raw_unspiked_int16: np.ndarray = prov["unspiked_raw_int16"]

    in_train_mask = build_post_pulse_eval_mask(stim_mask)
    all_valid_mask = np.ones(n_ticks, dtype=bool)
    all_valid_mask[: min(20, n_ticks)] = False
    all_valid_mask[stim_mask > 0] = False
    in_train_mask &= all_valid_mask
    quiet_mask = all_valid_mask & (~in_train_mask)

    blank_frac_b1 = compute_blanked_fraction_post_pulse(raw_int16, stim_mask, enable_blanking=True)
    blank_frac_b0 = compute_blanked_fraction_post_pulse(raw_int16, stim_mask, enable_blanking=False)

    # 1. Offline 3-Stage PCA-ERAASR (K_c=4, K_p=2, K_r=4 on multi-trial data; blank=0 & blank=1)
    print(f"[{dataset_name}] Running Offline 3-Stage PCA-ERAASR ({n_channels} ch, {n_trials} trials, K=4,2,4) ...")
    off_clean_nb, off_wall_nb, off_lag_ms = run_offline_pca_eraasr(
        raw_int16, stim_mask, n_pcs_ch=4, n_pcs_pulse=2, n_pcs_trial=4,
        enable_blanking=False, pulse_onsets_samples=pulse_onsets,
    )
    off_clean_b1, _, _ = run_offline_pca_eraasr(
        raw_int16, stim_mask, n_pcs_ch=4, n_pcs_pulse=2, n_pcs_trial=4,
        enable_blanking=True, pulse_onsets_samples=pulse_onsets,
    )

    off_rej_nb = compute_artifact_rejection_db(raw_int16, off_clean_nb, stim_mask)
    off_rej_b1 = compute_artifact_rejection_db(raw_int16, off_clean_b1, stim_mask)
    off_tr_mean, off_tr_min, off_tr_worst, off_tr_list = compute_per_trial_rejection_db(
        raw_int16, off_clean_nb, stim_mask, trial_len_ticks=trial_len_ticks
    )

    off_det_nb = detect_spikes_shared(off_clean_nb, stim_mask, quiet_mask=quiet_mask)
    off_det_b1 = detect_spikes_shared(off_clean_b1, stim_mask, quiet_mask=quiet_mask)
    off_p, off_r, off_f1 = compute_spike_recovery_f1(gt_spikes, off_det_nb, stim_mask, eval_mask=all_valid_mask)
    off_pt, off_rt, off_f1t = compute_spike_recovery_f1(gt_spikes, off_det_nb, stim_mask, eval_mask=in_train_mask)
    _, _, off_f1q = compute_spike_recovery_f1(gt_spikes, off_det_nb, stim_mask, eval_mask=quiet_mask)
    _, _, off_b1_f1t = compute_spike_recovery_f1(gt_spikes, off_det_b1, stim_mask, eval_mask=in_train_mask)

    # Unspiked false-positive audit for Offline 3-Stage ERAASR (zero injected spikes)
    off_unsp_clean, _, _ = run_offline_pca_eraasr(
        raw_unspiked_int16, stim_mask, n_pcs_ch=4, n_pcs_pulse=2, n_pcs_trial=4,
        enable_blanking=False, pulse_onsets_samples=pulse_onsets,
    )
    off_unsp_det = detect_spikes_shared(off_unsp_clean, stim_mask, quiet_mask=quiet_mask)
    off_unsp_q_fp = compute_detection_rate_hz_ch(off_unsp_det, quiet_mask)
    off_unsp_t_fp = compute_detection_rate_hz_ch(off_unsp_det, in_train_mask)

    # Mirrored Stage-1 OMP detector on Offline True LOO ERAASR output (eliminates apples-to-oranges gaps)
    off_omp_nb = detect_spikes_omp_mirror(off_clean_nb, stim_mask, seed=omp_seed)
    off_omp_p, off_omp_r, off_omp_f1 = compute_spike_recovery_f1(gt_spikes, off_omp_nb, stim_mask, eval_mask=all_valid_mask)
    off_omp_pt, off_omp_rt, off_omp_f1t = compute_spike_recovery_f1(gt_spikes, off_omp_nb, stim_mask, eval_mask=in_train_mask)
    _, _, off_omp_f1q = compute_spike_recovery_f1(gt_spikes, off_omp_nb, stim_mask, eval_mask=quiet_mask)
    off_omp_unsp = detect_spikes_omp_mirror(off_unsp_clean, stim_mask, seed=omp_seed)
    off_omp_unsp_q_fp = compute_detection_rate_hz_ch(off_omp_unsp, quiet_mask)
    off_omp_unsp_t_fp = compute_detection_rate_hz_ch(off_omp_unsp, in_train_mask)

    print(
        f"  [Offline 3-Stage {n_channels}ch, {n_trials} tr] NB rej={off_rej_nb:.2f} dB "
        f"(trial mean={off_tr_mean:.2f}, min={off_tr_min:.2f} @ tr{off_tr_worst}), B1={off_rej_b1:.2f} dB | "
        f"Shared MF F1: all={off_f1:.3f}, in-train={off_f1t:.3f} (P={off_pt:.3f} R={off_rt:.3f}), quiet={off_f1q:.3f} | "
        f"OMP Mirror F1: all={off_omp_f1:.3f}, in-train={off_omp_f1t:.3f}, quiet={off_omp_f1q:.3f} | "
        f"Unspiked FP (Hz/ch): Shared q={off_unsp_q_fp:.2f} t={off_unsp_t_fp:.2f}, OMP q={off_omp_unsp_q_fp:.2f} t={off_omp_unsp_t_fp:.2f} | "
        f"wall={off_wall_nb:.1f} ms, lookahead={off_lag_ms:.1f} ms"
    )

    # 2. Single-channel -150 uV spike survival audit (LOCO verification on real/synthetic stream)
    print(f"[{dataset_name}] Measuring single-channel -150 uV spike amplitude survival ...")
    surv_info = measure_single_channel_spike_survival(
        raw_unspiked_int16,
        stim_mask,
        pulse_onsets_samples=pulse_onsets,
        trial_len_ticks=trial_len_ticks,
        run_gpu=run_gpu,
        lib_path=lib_path,
    )

    # 3. Strictly Causal LOCO Stage-1 GPU (blank=0 & blank=1 + unspiked FP pass)
    gpu_clean_nb: np.ndarray | None = None
    if run_gpu:
        print(f"[{dataset_name}] Running Stage-1 Causal LOCO GPU ({n_channels} ch, {n_trials} trials, blank=0 & blank=1) ...")
        bench_nb, gpu_clean_nb, gpu_omp_nb = replay_stage1_raw(
            raw_int16, stim_mask, enable_blanking=False, return_clean=True, return_spikes=True, lib_path=lib_path
        )
        bench_b1, gpu_clean_b1, _ = replay_stage1_raw(
            raw_int16, stim_mask, enable_blanking=True, return_clean=True, return_spikes=False, lib_path=lib_path
        )
        assert gpu_clean_nb is not None and gpu_omp_nb is not None and gpu_clean_b1 is not None

        gpu_rej_nb = compute_artifact_rejection_db(raw_int16, gpu_clean_nb, stim_mask)
        gpu_rej_b1 = compute_artifact_rejection_db(raw_int16, gpu_clean_b1, stim_mask)
        gpu_tr_mean, gpu_tr_min, gpu_tr_worst, gpu_tr_list = compute_per_trial_rejection_db(
            raw_int16, gpu_clean_nb, stim_mask, trial_len_ticks=trial_len_ticks
        )

        gpu_det_nb = detect_spikes_shared(gpu_clean_nb, stim_mask, quiet_mask=quiet_mask)
        gpu_det_b1 = detect_spikes_shared(gpu_clean_b1, stim_mask, quiet_mask=quiet_mask)
        g_p, g_r, g_f1 = compute_spike_recovery_f1(gt_spikes, gpu_det_nb, stim_mask, eval_mask=all_valid_mask)
        g_pt, g_rt, g_f1t = compute_spike_recovery_f1(gt_spikes, gpu_det_nb, stim_mask, eval_mask=in_train_mask)
        _, _, g_f1q = compute_spike_recovery_f1(gt_spikes, gpu_det_nb, stim_mask, eval_mask=quiet_mask)
        _, _, g_b1_f1t = compute_spike_recovery_f1(gt_spikes, gpu_det_b1, stim_mask, eval_mask=in_train_mask)

        omp_p, omp_r, omp_f1 = compute_spike_recovery_f1(gt_spikes, gpu_omp_nb, stim_mask, eval_mask=all_valid_mask)
        omp_pt, omp_rt, omp_f1t = compute_spike_recovery_f1(gt_spikes, gpu_omp_nb, stim_mask, eval_mask=in_train_mask)
        _, _, omp_f1q = compute_spike_recovery_f1(gt_spikes, gpu_omp_nb, stim_mask, eval_mask=quiet_mask)

        # Unspiked false-positive audit for Causal Stage-1 GPU (zero injected spikes)
        _, gpu_unsp_clean, gpu_unsp_omp = replay_stage1_raw(
            raw_unspiked_int16, stim_mask, enable_blanking=False, return_clean=True, return_spikes=True, lib_path=lib_path
        )
        assert gpu_unsp_clean is not None and gpu_unsp_omp is not None
        gpu_unsp_det = detect_spikes_shared(gpu_unsp_clean, stim_mask, quiet_mask=quiet_mask)
        gpu_unsp_q_fp = compute_detection_rate_hz_ch(gpu_unsp_det, quiet_mask)
        gpu_unsp_t_fp = compute_detection_rate_hz_ch(gpu_unsp_det, in_train_mask)
        gpu_omp_unsp_q_fp = compute_detection_rate_hz_ch(gpu_unsp_omp, quiet_mask)
        gpu_omp_unsp_t_fp = compute_detection_rate_hz_ch(gpu_unsp_omp, in_train_mask)

        print(
            f"  [Causal GPU {n_channels}ch, {n_trials} tr]      NB rej={gpu_rej_nb:.2f} dB "
            f"(trial mean={gpu_tr_mean:.2f}, min={gpu_tr_min:.2f} @ tr{gpu_tr_worst}, int={bench_nb.artifact_rejection_dB:.2f}), "
            f"B1={gpu_rej_b1:.2f} dB | p50={bench_nb.p50_ms:.3f} ms, p99.9={bench_nb.p999_ms:.3f} ms\n"
            f"    Shared F1 : all={g_f1:.3f}, in-train={g_f1t:.3f} (P={g_pt:.3f} R={g_rt:.3f}), quiet={g_f1q:.3f}\n"
            f"    GPU OMP F1: all={omp_f1:.3f} (P={omp_p:.3f} R={omp_r:.3f}), in-train={omp_f1t:.3f} (P={omp_pt:.3f} R={omp_rt:.3f}), quiet={omp_f1q:.3f}\n"
            f"    Unspiked FP (Hz/ch): Shared quiet={gpu_unsp_q_fp:.2f}, in-train={gpu_unsp_t_fp:.2f} | "
            f"OMP quiet={gpu_omp_unsp_q_fp:.2f}, in-train={gpu_omp_unsp_t_fp:.2f}\n"
            f"    1-ch -150 uV Spike Survival: GPU mean={surv_info['gpu_mean_pct']:.1f}% min={surv_info['gpu_min_pct']:.1f}% "
            f"(Ch10={surv_info['gpu_ch10_pct']:.1f}%) vs Offline mean={surv_info['off_mean_pct']:.1f}% min={surv_info['off_min_pct']:.1f}%"
        )

        res = DatasetBenchmarkResult(
            dataset_name=dataset_name,
            source_label=source_label,
            n_channels=n_channels,
            n_ticks=n_ticks,
            n_pulses=int(stim_mask.sum()),
            n_trials=n_trials,
            gpu_p50_ms=float(bench_nb.p50_ms),
            gpu_p99_ms=float(bench_nb.p99_ms),
            gpu_p999_ms=float(bench_nb.p999_ms),
            gpu_max_ms=float(bench_nb.max_ms),
            gpu_alg_lag_ms=0.85,
            gpu_artifact_rejection_dB=float(gpu_rej_b1),
            gpu_artifact_rejection_noblank_dB=float(gpu_rej_nb),
            gpu_internal_rejection_dB=float(bench_b1.artifact_rejection_dB),
            gpu_internal_rejection_noblank_dB=float(bench_nb.artifact_rejection_dB),
            post_pulse_blanked_frac_blank1=float(blank_frac_b1),
            post_pulse_blanked_frac_blank0=float(blank_frac_b0),
            gpu_per_trial_mean_rej_noblank_dB=float(gpu_tr_mean),
            gpu_per_trial_min_rej_noblank_dB=float(gpu_tr_min),
            gpu_worst_trial_idx=int(gpu_tr_worst),
            gpu_per_trial_rej_noblank_dB=[round(v, 3) for v in gpu_tr_list],
            gpu_spike_precision=g_p,
            gpu_spike_recall=g_r,
            gpu_spike_f1=g_f1,
            gpu_in_train_precision=g_pt,
            gpu_in_train_recall=g_rt,
            gpu_in_train_f1=g_f1t,
            gpu_quiet_f1=g_f1q,
            gpu_blank1_in_train_f1=g_b1_f1t,
            gpu_total_spikes_detected=float(bench_nb.total_spikes_detected),
            gpu_omp_spike_precision=omp_p,
            gpu_omp_spike_recall=omp_r,
            gpu_omp_spike_f1=omp_f1,
            gpu_omp_in_train_precision=omp_pt,
            gpu_omp_in_train_recall=omp_rt,
            gpu_omp_in_train_f1=omp_f1t,
            gpu_omp_quiet_f1=omp_f1q,
            gpu_unspiked_quiet_fp_hz_ch=float(gpu_unsp_q_fp),
            gpu_unspiked_in_train_fp_hz_ch=float(gpu_unsp_t_fp),
            gpu_omp_unspiked_quiet_fp_hz_ch=float(gpu_omp_unsp_q_fp),
            gpu_omp_unspiked_in_train_fp_hz_ch=float(gpu_omp_unsp_t_fp),
            gpu_single_ch_spike_survival_mean_pct=float(surv_info["gpu_mean_pct"]),
            gpu_single_ch_spike_survival_min_pct=float(surv_info["gpu_min_pct"]),
            gpu_single_ch_spike_survival_ch10_pct=float(surv_info["gpu_ch10_pct"]),
            gpu_single_ch_spike_survival_per_ch=list(surv_info["gpu_per_ch"]),
            source_sha256=str(prov.get("sha256", "")),
            n_source_files=n_source_files,
            offline_eraasr_wall_ms=float(off_wall_nb),
            offline_eraasr_alg_lag_ms=float(off_lag_ms),
            offline_eraasr_artifact_rejection_dB=float(off_rej_b1),
            offline_eraasr_artifact_rejection_noblank_dB=float(off_rej_nb),
            offline_eraasr_per_trial_mean_rej_noblank_dB=float(off_tr_mean),
            offline_eraasr_per_trial_min_rej_noblank_dB=float(off_tr_min),
            offline_eraasr_worst_trial_idx=int(off_tr_worst),
            offline_eraasr_per_trial_rej_noblank_dB=[round(v, 3) for v in off_tr_list],
            offline_eraasr_spike_precision=off_p,
            offline_eraasr_spike_recall=off_r,
            offline_eraasr_spike_f1=off_f1,
            offline_eraasr_in_train_precision=off_pt,
            offline_eraasr_in_train_recall=off_rt,
            offline_eraasr_in_train_f1=off_f1t,
            offline_eraasr_quiet_f1=off_f1q,
            offline_eraasr_blank1_in_train_f1=off_b1_f1t,
            offline_eraasr_unspiked_quiet_fp_hz_ch=float(off_unsp_q_fp),
            offline_eraasr_unspiked_in_train_fp_hz_ch=float(off_unsp_t_fp),
            offline_eraasr_omp_spike_precision=off_omp_p,
            offline_eraasr_omp_spike_recall=off_omp_r,
            offline_eraasr_omp_spike_f1=off_omp_f1,
            offline_eraasr_omp_in_train_precision=off_omp_pt,
            offline_eraasr_omp_in_train_recall=off_omp_rt,
            offline_eraasr_omp_in_train_f1=off_omp_f1t,
            offline_eraasr_omp_quiet_f1=off_omp_f1q,
            offline_eraasr_omp_unspiked_quiet_fp_hz_ch=float(off_omp_unsp_q_fp),
            offline_eraasr_omp_unspiked_in_train_fp_hz_ch=float(off_omp_unsp_t_fp),
            offline_eraasr_single_ch_spike_survival_mean_pct=float(surv_info["off_mean_pct"]),
            offline_eraasr_single_ch_spike_survival_min_pct=float(surv_info["off_min_pct"]),
            offline_eraasr_single_ch_spike_survival_ch10_pct=float(surv_info["off_ch10_pct"]),
        )
    else:
        res = DatasetBenchmarkResult(
            dataset_name=dataset_name,
            source_label=source_label,
            n_channels=n_channels,
            n_ticks=n_ticks,
            n_pulses=int(stim_mask.sum()),
            n_trials=n_trials,
            gpu_p50_ms=0.0,
            gpu_p99_ms=0.0,
            gpu_p999_ms=0.0,
            gpu_max_ms=0.0,
            gpu_alg_lag_ms=0.85,
            gpu_artifact_rejection_dB=0.0,
            gpu_artifact_rejection_noblank_dB=0.0,
            gpu_internal_rejection_dB=0.0,
            gpu_internal_rejection_noblank_dB=0.0,
            post_pulse_blanked_frac_blank1=float(blank_frac_b1),
            post_pulse_blanked_frac_blank0=float(blank_frac_b0),
            source_sha256=str(prov.get("sha256", "")),
            n_source_files=n_source_files,
            offline_eraasr_wall_ms=float(off_wall_nb),
            offline_eraasr_alg_lag_ms=float(off_lag_ms),
            offline_eraasr_artifact_rejection_dB=float(off_rej_b1),
            offline_eraasr_artifact_rejection_noblank_dB=float(off_rej_nb),
            offline_eraasr_per_trial_mean_rej_noblank_dB=float(off_tr_mean),
            offline_eraasr_per_trial_min_rej_noblank_dB=float(off_tr_min),
            offline_eraasr_worst_trial_idx=int(off_tr_worst),
            offline_eraasr_per_trial_rej_noblank_dB=[round(v, 3) for v in off_tr_list],
            offline_eraasr_spike_precision=off_p,
            offline_eraasr_spike_recall=off_r,
            offline_eraasr_spike_f1=off_f1,
            offline_eraasr_in_train_precision=off_pt,
            offline_eraasr_in_train_recall=off_rt,
            offline_eraasr_in_train_f1=off_f1t,
            offline_eraasr_quiet_f1=off_f1q,
            offline_eraasr_blank1_in_train_f1=off_b1_f1t,
            offline_eraasr_unspiked_quiet_fp_hz_ch=float(off_unsp_q_fp),
            offline_eraasr_unspiked_in_train_fp_hz_ch=float(off_unsp_t_fp),
            offline_eraasr_omp_spike_precision=off_omp_p,
            offline_eraasr_omp_spike_recall=off_omp_r,
            offline_eraasr_omp_spike_f1=off_omp_f1,
            offline_eraasr_omp_in_train_precision=off_omp_pt,
            offline_eraasr_omp_in_train_recall=off_omp_rt,
            offline_eraasr_omp_in_train_f1=off_omp_f1t,
            offline_eraasr_omp_quiet_f1=off_omp_f1q,
            offline_eraasr_omp_unspiked_quiet_fp_hz_ch=float(off_omp_unsp_q_fp),
            offline_eraasr_omp_unspiked_in_train_fp_hz_ch=float(off_omp_unsp_t_fp),
            offline_eraasr_single_ch_spike_survival_mean_pct=float(surv_info["off_mean_pct"]),
            offline_eraasr_single_ch_spike_survival_min_pct=float(surv_info["off_min_pct"]),
            offline_eraasr_single_ch_spike_survival_ch10_pct=float(surv_info["off_ch10_pct"]),
        )

    return res, gpu_clean_nb, off_clean_nb


def run_all_dataset_benchmarks(
    data_dir: Path,
    results_dir: Path,
    n_ticks: int = 2000,
    download: bool = True,
    eraasr_mat: Path | None = None,
    run_gpu: bool = True,
    save_binary_streams: bool = True,
    lib_path: Path | None = None,
) -> dict[str, Any]:
    data_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    # 1. 1,024-ch Synthetic N1-Shaped Throughput Benchmark (or real N1 .wav if locally present)
    n1_raw, n1_mask, n1_gt, _, n1_src, n1_prov = load_neuralink_n1_dataset(
        data_dir, n_ticks=n_ticks, download=download
    )
    if save_binary_streams:
        bin_dir = data_dir / "prepared"
        bin_dir.mkdir(parents=True, exist_ok=True)
        n1_raw.tofile(bin_dir / "n1_1024ch_raw.bin")
        n1_mask.tofile(bin_dir / "n1_stim_mask.bin")

    # 2. Real Primate ICMS (djoshea/eraasr, ALL 30 trials, native 24 channels)
    er_raw, er_mask, er_gt, _, er_src, er_prov = load_eraasr_dataset(
        data_dir, n_ticks=n_ticks, local_mat_path=eraasr_mat, download=download, all_trials=True
    )
    if save_binary_streams:
        bin_dir = data_dir / "prepared"
        bin_dir.mkdir(parents=True, exist_ok=True)
        er_raw.tofile(bin_dir / f"eraasr_{er_raw.shape[1]}ch_raw.bin")
        er_mask.tofile(bin_dir / "eraasr_stim_mask.bin")

    n1_ds_name = (
        "Neuralink N1 Compression Challenge (1,024ch Hybrid: Real N1 Noise + Rank-6 Heterogeneous ICMS)"
        if "real_neuralink" in n1_src
        else SYNTHETIC_N1_HONEST_NAME
    )
    n1_res, n1_clean_gpu_nb, n1_clean_pca_nb = _evaluate_dataset(
        dataset_name=n1_ds_name,
        source_label=n1_src,
        raw_int16=n1_raw,
        stim_mask=n1_mask,
        gt_spikes=n1_gt,
        prov=n1_prov,
        n_source_files=int(n1_prov.get("n_extracted_wavs", 0)),
        run_gpu=run_gpu,
        lib_path=lib_path,
    )

    er_ds_name = (
        f"Primate ICMS Artifacts (djoshea/eraasr — Native {er_raw.shape[1]}ch Real Macaque, "
        f"All {er_prov.get('n_trials_loaded', 1)} Trials)"
    )
    er_res, er_clean_gpu_nb, er_clean_pca_nb = _evaluate_dataset(
        dataset_name=er_ds_name,
        source_label=er_src,
        raw_int16=er_raw,
        stim_mask=er_mask,
        gt_spikes=er_gt,
        prov=er_prov,
        n_source_files=1 if er_prov.get("tensor_shape") else 0,
        run_gpu=run_gpu,
        lib_path=lib_path,
    )

    scaling_1024ch: dict[str, Any] = {
        "label": "synthetic_1024ch_n1_shaped_throughput_benchmark",
        "description": SYNTHETIC_N1_HONEST_NAME if "real_neuralink" not in n1_src else n1_ds_name,
        "real_n1_bytes": int(n1_prov.get("real_n1_bytes", 0)),
        "note": (
            "1,024-ch Stage-1 GPU compute throughput measurement on synthetic N1-shaped noise "
            "+ rank-6 ICMS (0 real N1 bytes when data.zip returns HTTP 404)."
        ),
        "n_channels": WI_N_CHANNELS,
        "n_ticks": n_ticks,
        "p50_ms": n1_res.gpu_p50_ms,
        "p99_ms": n1_res.gpu_p99_ms,
        "p999_ms": n1_res.gpu_p999_ms,
        "max_ms": n1_res.gpu_max_ms,
        "budget_ms": 2.0,
        "passes_2ms_budget": bool(run_gpu and (n1_res.gpu_p999_ms + n1_res.gpu_alg_lag_ms <= 2.0)),
    }

    out_png = results_dir / "stage1_real_datasets.png"
    _plot_real_dataset_comparison(
        n1_raw,
        n1_clean_gpu_nb,
        n1_clean_pca_nb,
        n1_res,
        er_raw,
        er_clean_gpu_nb,
        er_clean_pca_nb,
        er_res,
        out_png,
    )

    summary = {
        "neuralink_n1": asdict(n1_res),
        "eraasr_macaque": asdict(er_res),
        "eraasr_pulse_audit": {
            "n_channels_native": er_prov.get("n_channels_native", int(er_raw.shape[1])),
            "n_trials_loaded": er_prov.get("n_trials_loaded", 0),
            "n_pulses_detected": int(er_mask.sum()),
            "n_trials_detected": er_prov.get("n_trials_detected", 0),
            "pulses_per_trial": er_prov.get("pulses_per_trial", []),
            "within_trial_ipi_ticks": er_prov.get("within_trial_ipi_ticks", []),
            "offline_eraasr_dof": {"K_c": 4, "K_p": 2, "K_r": 4},
        },
        "scaling_1024ch_throughput": scaling_1024ch,
        "figure": out_png.name,
    }
    out_json = results_dir / "stage1_real_datasets.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[datasets] Wrote {out_json} and {out_png}")
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark Stage-1 causal LOCO cleaning vs. Offline 3-Stage PCA-ERAASR on "
            "all 30 trials of real 24-ch macaque ICMS (djoshea/eraasr) and the 1,024-ch "
            "synthetic N1-shaped throughput benchmark."
        )
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Directory to cache datasets")
    parser.add_argument("--results-dir", type=Path, default=Path("results"), help="Directory for output plots and JSON")
    parser.add_argument("--n-ticks", type=int, default=2000, help="Ticks for 1,024-ch throughput benchmark (macaque always runs all 30 trials)")
    parser.add_argument("--eraasr-mat", type=Path, default=None, help="Optional local path to exampleDataTensor.mat")
    parser.add_argument("--skip-download", action="store_true", help="Do not hit network; use cached files or synthetic N1 benchmark")
    parser.add_argument("--no-gpu", action="store_true", help="Skip GPU wi_replay_stage1_raw_ex (offline PCA + prep only)")
    parser.add_argument("--lib-path", type=Path, default=None, help="Optional explicit path to writein_core library")
    args = parser.parse_args(argv)

    run_all_dataset_benchmarks(
        data_dir=args.data_dir,
        results_dir=args.results_dir,
        n_ticks=args.n_ticks,
        download=not args.skip_download,
        eraasr_mat=args.eraasr_mat,
        run_gpu=not args.no_gpu,
        lib_path=args.lib_path,
    )


if __name__ == "__main__":
    main()
