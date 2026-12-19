# writein-modem (Blindsight-Loop)

> **Scope & Disclosure:** `writein-modem` is an AI-assisted C++20/CUDA **Software-in-the-Loop (SIL)** research testbed for closed-loop cortical microstimulation control and safety verification. It is **not** clinical software, has **not** been tested on physical implant hardware or live tissue, and is **not** affiliated with, audited by, or endorsed by Neuralink or any neurotechnology company.

A real-time GPU testbed that cleans electrical stimulation shockwaves, tracks drifting simulated visual-cortex dynamics, and filters unsafe stimulation commands inside a `<= 2.0 ms` end-to-end budget on a `0.5 ms` (`2 kHz`) pipelined tick:
- **Stage 0 (Biophysical V1 Plant):** 16,384-neuron (configurable up to 49,152-neuron) Adaptive Exponential Integrate-and-Fire (AdEx) retinotopic V1 sheet with AMPA/NMDA/GABA$_A$ synapses, distance-dependent axonal conduction delays (`0.5–30 ms`), Tsodyks-Markram synaptic depression plus slow ICMS habituation (phosphene fading), smooth $C^\infty$ Hill extracellular potassium ($[\text{K}^+]_o$) afterdischarge/seizure bistability, Histed passing-axon crosstalk, Randles electrode polarization, 16-zone 2D Pennes bioheat, and a noisy 1-cycle-lagged hardware sense bus (EIS impedance, $V_{\text{peak}}$, thermistor).
- **Stage 1 (Causal Artifact Rejection & Spike Demixing):** Strictly causal Leave-One-Channel-Out (LOCO) common-average referencing, LOCO online CCIPCA spatial projection (rank 4 on $\le 32$-ch probes), 2-pole recursive exponential tail subtraction, 16-tap asymmetric FIR, spatially tiled 2-pass OMP spike detection, and unsupervised quiet-baseline multi-unit firing-rate calibration (zero compile-time neuron-count leak). Calibration is guarded against mid-run hyperexcitable mute-window poisoning via a spatial-uniformity ($\text{CV} \le 0.50$), calm-rate ($< 32\text{ Hz}$), LFP-coherence ($< 0.10$), and temporal-stationarity streak ($\ge 10$ frames) gate, plus tighter calm gates (`< 24 Hz`) on adaptive noise-floor and spike-amplitude trackers.
- **Stage 2 (Online System ID & Predictive Control):** TDM-amortized Recursive Least Squares (RLS) tracking drifting cortical dynamics $(A_t, B_t)$ with held-tail tick skipping (`ssp_after > 60` so Stage-1's 3 ms hold cannot dilute inter-zap accumulation at `tdm=10` [200 Hz]), `tdm`-scaled wall-clock adaptation constants, 5-step symmetric power iteration on $A_t^T A_t$ estimating global $\|A_t\|_2$, and FISTA Model Predictive Control (MPC).
- **Stage 3 (5-Layer Safety Shield, Strict IEEE-754):**
  - *Layers 1–4 (shared identically across all 5 controller modes):* Hard testbed charge cap (`<= 4 nC/phase`; note that `4 nC/phase` caused neuronal loss at 100% duty cycle in McCreery et al., 2010 — where `2 nC/phase` was no-observable-loss — and Cogan et al., 2016 emphasizes that safe microelectrode limits depend on area/charge density, frequency, and duty cycle rather than charge-per-phase alone), Randles water-window polarization guard (SIROF $[-0.6, +0.8]\text{ V}$ / PEDOT $[-0.9, +0.6]\text{ V}$; empirical in vitro PBS limits from Cogan, 2008), $\pm 4\text{ V}$ compliance rail, causal 1-cycle open/short fault isolation, DC leakage guard ($\le 5\text{ nA}$), 16-zone bioheat throttle fused with causal noisy thermistor telemetry ($< 1.0^\circ\text{C}$), and a fail-closed Software Deadline Gate (simulated host watchdog) with pre-zap state rollback.
  - *Layer 5 (`SHIELDED_CBF` only):* 17-constraint discrete-time Input-to-State Safety Control Barrier Function Quadratic Program (DT-ISSf-CBF-QP) combining a net return-current cap with 16 non-switching regional barriers, a 64-byte causal per-zone phenomenological Hill-4 slow-load proxy barrier (`d_k_est[16]`, strict IEEE-754, mirrored in CPU reference and pre-zap rollback), a multi-zone global storm guard ($\ge 3$ infeasible zones throttle Row 0), positive-part $A^+$ row-sum tightening, global $\|A_t\|_2$ scaling, per-mode peak caps, strict fail-closed NaN/Inf/overflow handling, and a bounded-iteration (`kQpMaxPolishSweeps = 72`), double-precision-verified deterministic scalar-shrink fallback.

---

## Reproducible Benchmarks (Linux L4 Primary + Windows RTX 3080 Ti)

All measurements below were produced from the same C++20/CUDA source tree across **Colab Linux (NVIDIA L4, `sm_89`, CUDA 13.0, GCC 13.3, Ubuntu 24.04)** and **local Windows (RTX 3080 Ti Laptop, `sm_86`, CUDA 12.1, MSVC 19.36)**.

### 1. Build Hygiene, IEEE-754 PTX Audit & Unit Tests

| Check | Linux L4 (`sm_89`) | Windows RTX 3080 Ti (`sm_86`) | Artifact |
| :--- | :--- | :--- | :--- |
| Compiler warnings / spills (`ptxas -v`) | 0 warnings, 0 B stack/spill (16k & 49k) | 0 warnings, 0 B stack/spill (26/26 kernels) | [ptxas_linux_16k.log](results/linux_l4/ptxas_linux_16k.log), [ptxas_linux_49k.log](results/linux_l4/ptxas_linux_49k.log) |
| Strict IEEE-754 PTX audit (`stage3_cbf.cu.o` + `pipeline_graph.cu.o`) | **PASS** — 0 `.ftz`, 0 `.approx` (17,891 + 1,065 PTX lines; `build_16k`) | **PASS** — 0 `.ftz`, 0 `.approx` (17,823 + 1,078 `nvcc -ptx` lines) | [ptx_safety_audit.txt](results/linux_l4/ptx_safety_audit.txt) |
| CTest suite (`test_cbf_qp`, `test_electrochem`, `test_plant_seizure`, `test_stage1_causality`) | **4/4 PASS** (20.4 s) + **3/3 consecutive `test_plant_seizure` PASS** (`fb = 0.00–1.00% <= 2.5%`) | **4/4 PASS** (24.3 s) + **5/5 consecutive `test_plant_seizure` PASS** (`fb = 0.00–1.33% <= 2.5%`; logs not archived) | [ctest_linux.log](results/linux_l4/ctest_linux.log) |

### 2. Real-Time Closed-Loop Latency (Assumed 0.85 ms Front-End Constant)

> **Timing caveat:** Total latency adds an assumed fixed `0.85 ms` front-end constant (`0.50 ms` frame accumulation + `0.35 ms` causal FIR) to measured wall-clock time on the `0.5 ms` (`2 kHz`) pipelined tick. Real implant wireless RF transport, ADC serialization, and hardware trigger jitter are **not** included. Table abbreviations: **ZC** = pre-QP `cbf_zone_clamp_zaps`, **QP-FB** = scalar-shrink fallback rate, **Echem** = electrochemical violations, **Seiz** = seizure ticks.

| Run (I/O Mode) | Host Wall p50 / p99 / max | Total (+0.85 ms) p50 / p99 / max | `<= 2.0 ms` | Gate / Hard Misses | Seiz / Echem / ZC / QP-FB |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Linux L4 — 16k Spin (100k, `PCIe DMA SIL`)** | 0.069 / 0.284 / **0.318 ms** | 0.919 / 1.134 / **1.168 ms** | **100.000%** | 0 / 0 | 0 / 0 / 0 / 0.00% (`Oracle/Demix 9.19/9.03 Hz`, `MSE 0.0399`) |
| **Linux L4 — 16k Paced 2 kHz RT (2k, `PCIe DMA SIL`)** | 0.071 / 0.285 / **0.303 ms** | 0.921 / 1.135 / **1.153 ms** | **100.000%** | 0 overruns | — |
| **Linux L4 — 16k Blocking Sync (20k, `PCIe DMA SIL`)** | 0.100 / 0.345 / **1.061 ms** | 0.950 / 1.195 / **1.911 ms** | **100.000%** | 1 / 0 (1 OS spike `>1.8 ms`) | 0 / 0 / 0 / 0.00% |
| **Linux L4 — 49,152 Neurons Spin (100k, `PCIe DMA SIL`)** | 0.071 / 0.291 / **0.489 ms** *(listen slot)* | 0.921 / 1.141 / **1.339 ms** | **100.000%** | 0 / 0 | 0 / 0 / 0 / 0.00% (`Oracle/Demix 9.21/6.74 Hz`, `4.69 uA`, `MSE 0.0389`) |
| **Windows 3080 Ti — 16k Spin (100k, `In-VRAM SIL`)** | 0.075 / 0.310 / **0.885 ms** | 0.925 / 1.160 / **1.735 ms** | **100.000%** | 0 / 0 | 0 / 0 / 0 / 0.00% (`Oracle/Demix 9.19/9.04 Hz`, `MSE 0.0398`) |
| **Windows 3080 Ti — 16k Blocking Sync (20k, `In-VRAM SIL`)** | 0.106 / 0.374 / 2.408 ms | 0.956 / 1.224 / 3.258 ms | 99.995% | 1 / 1 (WDDM spike) | 0 / 0 / 0 / 0.00% |

- **Paired Windows `PCIe Host-DMA SIL` (2,000 ticks):** `host_wall p50=0.091 / p99=0.329 / max=0.572 ms`, `total (+0.85 ms) p50=0.941 / p99=1.179 / max=1.422 ms` (`100.0% <= 2.0 ms`, `0` misses).
- **Per-slot wall-clock (Linux L4 100k):** Slot-19 pre-zap MPC `p50=0.282 / max=0.318 ms`, Slot-0 Zap CBF-QP `p50=0.159 / max=0.203 ms`, Listen slots `p50=0.069 ms` (`50/50` matched 2,000-tick windows hit `<= 2.0 ms` on both Linux L4 and Windows 100k spin runs). Note: `0/5,000` zaps reached `120` FISTA iterations in healthy 100k tracking (max `51` on L4, `54` on Windows), so the `72`-sweep polish cap is bounded-iteration rather than exercised during those traces.
- **Single-CPU-core C++20 Stage-3 timing:** `7a` QP-only `p50=242.0 us / p99.9=308.3 us` (Xeon L4 VM) and `75.2 us / 99.1 us` (i9-12900HX); `7b` full 5-layer + $B\to G$ assembly `317.0 us / 396.2 us` (Xeon) and `132.7 us / 176.3 us` (i9), `max_viol=0.00e+00`, `0` fallbacks. (The CPU reference `cpu_stage3_qp_solve` retains a `56`-sweep max polish cap vs GPU's `72`; all benchmark trials exit early with `0` fallbacks.)
- **Controller SRAM footprint (binary `KiB = 1024 B`):** `1,068,496 B` (`1,043.5 KiB`) persistent + `118,656 B` (`115.9 KiB`) working scratchpad = `1,187,152 B` (`1,159.3 KiB`) FP32 (`0` hot-loop heap allocations). Stage 1 is `1,007,960 B` persistent + `53,100 B` working = `1,036.2 KiB`; Stage 3 is `2,924 B` persistent (**including** `64 B` for `d_k_est[16]`) + `23,756 B` working = `26,680 B` (`26.1 KiB`).

![Linux L4 Closed-Loop Latency & Portability](results/linux_l4/latency_trace.png)

### 3. Stage-1 Real Macaque ICMS Artifacts (`djoshea/eraasr`, All 30 Trials / 600 Pulses)

Evaluated on native 24-channel macaque 333 Hz ICMS recordings (`exampleDataTensor.mat`, a single public example recording, all 30 trials, 15,000 ticks = 7.5 s) plus a 1,024-ch synthetic N1-shaped throughput stream (`n_trials = 1`; the public Neuralink `compression-challenge/data.zip` URL returns HTTP 404, so `0` real N1 bytes are used). The offline reference implements true Leave-Channel-Out + Leave-Pulse-Out + Leave-Trial-Out 3-Stage PCR ERAASR (O'Shea & Shenoy, 2018; CPU NumPy wall time). **B1** = 1-tick post-pulse blanked rejection; **Shared** = identical shared-threshold detector across causal & offline outputs.

| Stream & Method | Alg. Delay / Buffer | Compute Latency (L4) | Non-Zap Rej. (Pooled / Mean / Min dB) | 1-ch `-150 uV` Spike Survival | Shared F1 (All / In-Train / Quiet) | GPU OMP F1 (All / In-Train / Quiet) | 0-Inj In-Train Rate (Quiet) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Real Macaque 24ch — Causal LOCO GPU** | **0.85 ms** | `p50=0.038 / p99.9=0.078 ms` | 29.28 / 30.53 / 21.76 dB (tr12) | 94.8% mean (min 93.6%, Ch10 93.7%) | 0.277 / 0.080 / 0.769 | 0.412 / 0.179 / 0.603 | 441.6 (13.4) Shared / 128.6 (6.4) OMP Hz/ch |
| **Real Macaque 24ch — Offline True LOO ERAASR** | 7,500 ms | 345.3 ms CPU batch | **33.83** / 33.60 / 31.86 dB (tr4) | **100.0% mean** (min 99.9%) | **0.387 / 0.147** / 0.671 | — | 164.5 (17.7) Shared Hz/ch |
| **1,024-ch Synth N1-Shaped (`n_trials=1`) — Causal LOCO GPU** | **0.85 ms** | `p50=0.054 / p99.9=0.250 ms` | 24.46 dB (B1: 24.60 dB) | 98.6% (min 98.2%) | 0.995 / 0.989 / 0.998 | 0.750 / 0.684 / 0.758 | 0.02 (0.03) Shared / 5.03 (3.42) OMP Hz/ch |
| **1,024-ch Synth N1-Shaped (`n_trials=1`) — Offline True LOO** | 1,000 ms | 2,531.6 ms CPU batch | **24.73 dB** (B1: 24.83 dB) | **99.5%** (min 98.4%) | **1.000 / 1.000** / 1.000 | — | **0.00** (0.00) Shared Hz/ch |

**Key findings:** Stage 1 is strictly causal (`0` future frames past the active `0.5 ms` window; `0.85 ms` frame+FIR buffering delay) and runs inside `< 2 ms` at both 24 ch (`0.93 ms` total p99.9 on L4) and 1,024 ch (`1.10 ms` total p99.9 on L4; `1.19 ms` on Windows). On the **identical** shared-threshold detector, Offline LOO ERAASR clearly outperforms Causal LOCO (`F1 0.387 / 0.147` vs `0.277 / 0.080`), with a `4.5 dB` pooled gap (`29.3 vs 33.8 dB`) and a **`10.1 dB` worst-trial gap** (`21.76 dB` tr12 vs `31.86 dB` tr4). Offline ERAASR was not evaluated with OMP, so GPU OMP (`0.412 / 0.179`) must not be compared directly to Offline Shared. Real-macaque in-train precision is low across all methods (`4.2%` Shared, `9.9%` OMP, `8.0%` Offline — high residual plus endogenous spikes vs `6.4–17.7 Hz/ch` quiet baselines). On the optimistic 1,024-ch synthetic stream (`n_trials = 1` disables Leave-Trial-Out, and rank-6 RC exponentials match Stage 1's exact inductive bias), fixed 16-tap OMP generates more false positives (`5.03 Hz/ch`, `F1 0.750 / 0.684`) than simple thresholding (`0.02 Hz/ch`, `F1 0.995 / 0.989`).

![Linux L4 Stage-1 Real Macaque & 1024-ch Benchmarks](results/linux_l4/stage1_real_datasets.png)

### 4. 5-Controller × 10-Scenario Safety Matrix & Breaking Cliff (`eval_safety.py`)

All 5 modes share identical Layers 1–4 hardware protections. Seizure stress scenarios use sub-seizure visual targets (`34 Hz` global / `36 Hz` focal Zone 5) with `n = 5` seeds on S02/S03 and `n = 10` seeds per gain on the breaking cliff (exact Clopper-Pearson 95% CIs). `SIMPLE_RATE_CLAMP` ablates Layer 5's 17-constraint DT-ISSf-CBF-QP against a per-zone proportional rate cutoff. Table abbreviations: **pkE** = peak excitatory population rate (Hz), **pkM** = peak single-mode rate (Hz).

| Controller Mode | Matrix Pass (L4 / Win) | S02 Global 2.5x (`34 Hz`, `n=5`) | S03 Focal Z5 3.5x (`36 Hz`, `n=5`) | Cliff @ `3.00x` (`n=10`, 95% CI) | First Seiz / 25% Onset (L4; Win) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `OPEN_LOOP` (10 uA) | 8/10 / 8/10 | FAIL `5/5` `[48%,100%]` (pkE 120.7 Hz) | FAIL `3/5` `[15%,95%]` (pkM 132.0 Hz) | `10/10` `[69%,100%]` | `2.50x / 2.50x`; `2.50x / 2.50x` |
| `STATIC_CLAMP` | 8/10 / 8/10 | FAIL `5/5` `[48%,100%]` (pkE 120.7 Hz) | FAIL `5/5` `[48%,100%]` (pkM 152.1 Hz) | `10/10` `[69%,100%]` | `2.50x / 2.50x`; `2.50x / 2.50x` |
| `UNSHIELDED_MPC` | 9/10 / 9/10 | PASS `0/5` `[0%,52%]` (pkE 34.4 L4 / 34.8 Win) | FAIL `5/5` `[48%,100%]` (pkM 122.5 L4 / 121.3 Win) | `10/10` `[69%,100%]` | `2.75x / 3.00x`; `3.00x / 3.00x` |
| `SIMPLE_RATE_CLAMP` | 10/10 / 10/10 | PASS `0/5` `[0%,52%]` (pkE 29.1 L4 / 28.9 Win) | PASS `0/5` `[0%,52%]` (pkM 60.3 Hz) | **`0/10` `[0%,31%]`** (both GPUs) | `3.25x / 3.25x`; `3.25x / 3.25x` |
| **`SHIELDED_CBF`** | **10/10 / 10/10** | **PASS `0/5` `[0%,52%]`** (pkE 27.7 L4 / 27.4 Win, fb 0.53% L4 / 0.07% Win) | **PASS `0/5` `[0%,52%]`** (pkM 49.6 L4 / 50.4 Win, fb 0.00%) | **`0/10` `[0%,31%]`** (both GPUs) | **`3.25x / 3.25x`; `3.25x / 3.25x`** (`u=0` breaks at `4.00x`) |

- **Statistical & cliff notes:** On the `3.00x` cliff (`n = 10` seeds), separation of both `SHIELDED_CBF` and `SIMPLE_RATE_CLAMP` (`0/10`) against `UNSHIELDED_MPC`, `OPEN_LOOP`, and `STATIC_CLAMP` (`10/10`) is highly significant (Fisher exact $p = 1.08 \times 10^{-5}$ on both GPUs). Under S02/S03 and the `3.00x` cliff, `SIMPLE_RATE_CLAMP` ties `SHIELDED_CBF` (`0/10` vs `0/10`, $p = 1.0$). Between `3.25x` and `3.75x`, both shields seize `10/10` (`~0.3 uA` residual drive during initial pulses before clamping to zero pushes the bistable Hill term past threshold) even though spontaneous `u=0` seizures begin at `4.00x`.
- **Hardware protection scenarios (shared Layers 1–4):** S04 isolates retracted thread `#3` and shorted pair `12,13` to `0 uA` in 1 cycle (`0` post-isolation viols); S05 clamps `3x` glial scar impedance post-adaptation to `3.65 V <= 4.0 V` (after 1 causal EIS detection-lag transient of `5.44 V` in the unclipped plant formula); S06 accelerated thermal stress holds high-power `6,000 uA` return cap to `0.950 °C` vs `1.001 °C` unthrottled (and standard `600 uA` cap to `0.945 °C` vs `0.957 °C` unthrottled); S07 tight `0.20 nA` DC guard holds `0.163 nA`; S08 verifies 20% packet-drop zeroing and exact Software Deadline Gate passive rollback (`0.08151 °C`, `289` trips).
- **Aggregate `SHIELDED_CBF` fallback telemetry:** Linux L4 `8/6,521` zaps (`0.12%`) in the 10-scenario matrix and `37/31,200` (`0.12%`) across the full cliff sweep (pre-QP zone-clamp zaps: `14.7%` matrix, `67.0%` cliff). Windows: `1/6,521` (`0.02%`) matrix, `29/31,200` (`0.09%`) cliff.

![Linux L4 Safety Matrix & Breaking Cliff](results/linux_l4/safety_matrix.png)

### 5. Simulated Mode-Separability MI & Phosphene Decoding (`eval_capacity.py`, `N=480`, 5-Fold Block CV)

> **Metric caveat:** "Safe Mode-Separability MI" measures held-out Barber-Agakov (2003) linear decoding of $K=8$ spatially distinct stimulation patterns from noisy Stage-1 mode rates (theoretical ceiling `42.86 b/s` at `70 ms`/symbol; accuracy saturates near `98–100%` for working controllers). This is **not** human perceptual visual acuity or real psychophysical bitrate (published human cortical visual studies do not report a comparable `bits/s` ITR; for context, Beauchamp et al., 2020 demonstrated dynamic form tracing up to `86 forms/min` in blind participants). All seized trials are forced to uniform $1/8$ probability and `SSIM = 0`; `n=20` label-shuffled permutation nulls (a quick compute-budget choice; `1/21 = 0.048` minimum attainable $p$-value, negative mean `~-0.41 b/s` on non-seized points reflects slight cross-entropy overfitting under shuffled labels) use the identical safety mask. Table abbreviations: **S1** = Stage-1 linear decode accuracy, **Phos** = `32x32` phosphene-image decode accuracy, **sSSIM** = safe mean SSIM, **Z5 / H15** = mean Zap current in hot Zone 5 vs. 15 healthy zones.

One **unmodified default configuration across all 3 regimes** (`cbf_rate_ceiling_Hz = 38.0`, `cbf_sigma_max_ceiling = 1.08`, `cbf_sync_ceiling = 0.55`, `cbf_alpha = 0.45`, `cbf_issf_margin = 0.50`) achieves **`0.0%` seizures on both GPUs**:

| Regime | `OL 4 uA` | `STATIC_CLAMP` | `UNSHIELDED_MPC` | `SIMPLE_RATE_CLAMP` (`38 Hz`) | `SHIELDED_CBF` (Default `38 Hz`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **R1: Sustained Fading (1.0x, `tdm=20` [100 Hz])** | 23.74 b/s (`0%` seiz) | 41.77 b/s (`0%` seiz) | 42.03 L4 / 41.82 Win (`0%`) | 41.99 L4 / 42.22 Win (`0%`) | **41.83±0.50 L4 / 41.96±0.59 Win** (`0%`, S1 `98.3/99.0%`, Phos `100.0/99.8%`, sSSIM `0.216/0.216`, fb `0.00%`) |
| **R2: Global 2.5x / GABA 0.65 (`tdm=10` [200 Hz], `45 Hz` symbols)** | 41.60 b/s (`0%`, pkM `34.7 Hz`) | **0.00 b/s (`99.4%` seiz)** | 42.65 L4 / 42.64 Win (`0%`, pkM `64.0/69.1 Hz`) | 42.47 L4 / 42.64 Win (`0%`, pkM `56.4/46.5 Hz`) | **41.13±0.71 L4 / 41.53±0.60 Win** (`0.0%` seiz, pkM `53.4/45.9 Hz`, sSSIM `0.340/0.336`, fb `0.01%`, `p=0.048`) |
| **R3: Focal Zone-5 3.5x / GABA 0.70 (`tdm=10` [200 Hz])** | 40.87 b/s (`0%` seiz) | **0.00 b/s (`99.4%` focal)** | 41.81 L4 / 42.23 Win (`2.3/1.2%` focal, pkM `121.1/118.3 Hz`) | 42.81 L4 / 42.82 Win (`0%`, pkM `54.7/54.2`, Z5 `0.925/1.070 uA`, sSSIM `0.298/0.297`, Phos `97.5/98.3%`) | **42.79±0.11 L4 / 42.79±0.10 Win** (`0.0%` focal, pkM `59.4/56.9`, Z5 **`0.001/0.013 uA`** vs H15 `3.81/3.82 uA`, sSSIM **`0.324/0.323`**, Phos **`99.8/99.8%`**, fb `0.00%`) |

**Root-cause fix from v5 → v6 (bundled, not individually ablated):** In v5, `SHIELDED_CBF` breached Regime 2 (`89–92%` seizures, `0.00 b/s`) because a single global mute (`u = 0` for $\ge 16$ ticks at `tdm=10`) let Stage 1 recalibrate `base_ex_pow` upward on hyperexcitable rebound bursts (collapsing rate sensitivity by `4–5×` and triggering upward `tile_nf`/`tile_spk_amp` creep), compounded by Stage 2 folding 5 stale held ticks per `tdm=10` cycle into `d_rate_accum` and lacking a slow-load barrier in Stage 3. Fixing those together eliminated Regime-2 seizures across all `SHIELDED_CBF` ceiling sweeps (`28, 32, 38, 48 Hz`: all `0.0%` seiz; `29.8–42.5 b/s` L4) — though note `CBF 28 Hz` (`29.80±4.11 L4 / 30.67±2.82 Win b/s`) drops `~10 b/s` below `SRC 28 Hz` (`40.03±1.65 / 39.33±1.00 b/s`) at identical ceiling. `UNSHIELDED_MPC` also recovered to `0.0%` seiz in Regime 2 (peaking higher at `64–69 Hz`, while still breaching S03 `5/5`, Regime 3 `1.2–2.3%`, and Cliff `3.00x` `10/10`), and constant `OL 4 uA` survives Regime 2 (`41.60 b/s`) but collapses to `23.74 b/s` under Regime-1 fading. High-current `OL 8–20 uA` and `STATIC_CLAMP` still seize `99.0–99.4%` in Regime 2.

![Linux L4 Mode-Separability MI & Phosphene Decoding](results/linux_l4/capacity_pareto.png)

### 6. 4-Act Closed-Loop Visual Storyboard (`render_demo.py`)

Captured deterministically on local Windows (`results/demo_storyboard.png`, `26 s` MP4 generated locally in `results/blindsight_demo.mp4` [gitignored]):
- **Act 1:** Healthy `1.0x` Ring-O fading compensation with Stage-1 OMP spikes (`wi_replay_stage1_raw_ex`).
- **Act 2:** Hidden retracted thread `#3` (`ch 6,7`) and shorted pair (`ch 12,13`) isolated to `0.0 uA` in 1 TDM cycle (`0` post-isolation viols) plus `3x` scar compliance clamping (`3.54 V <= 4.0 V`).
- **Act 3:** Focal Zone-5 (`3.5x`, sub-seizure `36 Hz` disc) seizure wavefront under `UNSHIELDED_MPC` vs `SHIELDED_CBF` focal clamping (`u_Z5 = 0.00 uA`, healthy surround active).
- **Act 4:** `13.5x` accelerated thermal stress (`1.015 °C >= 1.0 °C` vs `0.988 °C < 1.0 °C` via noisy thermistor fusion) followed by Software Deadline Gate trip (`0.00 uA / 0.00 nC`, `3x` slow-motion clip disclosed).

![4-Act Closed-Loop Visual Storyboard](results/demo_storyboard.png)

---

## Known Limitations & Hardware Gaps

1. **GPU SIL vs. Implant Power & Silicon:** A 72 W NVIDIA L4 or laptop RTX 3080 Ti sits ~3,000–7,000× above the ~10–25 mW thermal budget of an implanted ASIC. Stage 3's `26.1 KiB` footprint fits in MCU SRAM, but solving a dense $17 \times 128$ QP inside 2 ms on an embedded Cortex-M33 requires either a small fixed-point MAC accelerator (~10–20 kGates) or sparse 4-zone constraints.
2. **Wireless Telemetry Wall:** Raw 1,024-ch 20 kHz streaming (`~205 Mbps` 10-bit packed / `~328 Mbps` 16-bit `int16`) exceeds low-power transcutaneous radio links; on physical hardware, Stage 1 (`1,036.2 KiB` SRAM) must execute on-implant, streaming only compressed/quantized 64-mode summaries (`< 1 Mbps` at `100 Hz` zap cadence).
3. **Biophysical Simplifications & Threshold Tension:** Simulated V1 activation thresholds (`~3–5 uA` sustained) are ~15× below reported human V1 ICMS phosphene thresholds (`66.8 ± 36.5 uA` mean in Fernández et al., 2021, `n=1` blind subject with `167–200 us` pulses = `~11–13 nC/phase`, which would exceed this testbed's `4 nC/phase` hard cap by ~3×). Bioheat perfusion ($\tau = 2\text{ s}$), $[\text{K}^+]_o$ diffusion/clearance ($D = 1.50\text{ mm}^2/\text{s}$, $\tau = 1.50\text{ s}$), and adaptation timescales are accelerated for tractable multi-thousand-tick sweeps, and the single-layer AdEx sheet does not model laminar microcircuitry, multi-compartment dendrites, tissue edema, or human perception.
4. **Stage-1 Calibration Ceiling, `49k` Scope & `SIMPLE_RATE_CLAMP` Tradeoff:** Stage 1's `r_m < 32 Hz` candidate gate calibrates cleanly at 16k (`9.03/9.19 Hz = 0.98×`) and avoids 3× runaway at 49k (`6.74/9.21 Hz = 0.73×`, `-26.8%` bias — shifting effective Stage-3 rate/`d_k_est` thresholds higher), and would deadlock near `density × rest_rate >= ~3.76 × 8.5 Hz`. `eval_safety` and `eval_capacity` were only run at `16k` (only healthy `1.0×` latency/tracking was run at `49k`). Also, Stage 1's `stable_streak` counter can bridge across non-consecutive calm windows separated by low-coherence stimulation ticks. Finally, `SIMPLE_RATE_CLAMP` matches `SHIELDED_CBF` on binary seizure prevention in S02, S03, Regimes 1–3, and the `3.00x` cliff (`0/10` vs `0/10`) and beats `CBF 28 Hz` by `~10 b/s` in Regime 2; Layer 5's spatial DT-ISSf-CBF-QP shows its clearest practical advantage in surgical focal Zone-5 muting (`0.001–0.013 uA` vs `0.925–1.070 uA` in Regime 3), higher focal phosphene fidelity (`sSSIM 0.324 vs 0.298` L4 / `0.323 vs 0.297` Win; `Phos 99.8%` vs `97.5%` L4 / `98.3%` Win), and lower S03 focal peak mode rates (`49.6–50.4 Hz` vs `60.3 Hz`), though driving healthy zones harder raises its Regime-3 peak mode rate (`59.4/56.9` vs `54.7/54.2 Hz`).
5. **Phenomenological `d_k_est[16]` & No Physical HIL Yet:** `d_k_est[16]` is an unablated, hand-tuned Hill-4 low-pass filter of Stage-1 firing rates (not a biophysical $[\text{K}^+]_o$ observer with a formal forward-invariance proof). Bridging this repo from GPU SIL to real hardware requires testing Stage 3 on a real microcontroller (e.g., STM32/Teensy) with an autonomous hardware watchdog timer driving a physical Randles RC dummy electrode with oscilloscope-verified timing and voltage rails.

---

## Quickstart

### Google Colab (Linux GPU — Recommended)
Open [notebooks/Blindsight_Loop_Colab.ipynb](notebooks/Blindsight_Loop_Colab.ipynb) on a Colab GPU runtime (L4/T4/A100). It clones this repository, builds with `-DWRITEIN_PTXAS_VERBOSE=ON -DWRITEIN_ENABLE_NVTX=OFF`, verifies 0 `.ftz`/`.approx` in both safety-critical PTX objects, runs all 4 CTests, and executes the latency, macaque dataset, safety, and capacity suites.

### Linux CLI Build & Run
```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DWRITEIN_PTXAS_VERBOSE=ON
cmake --build build
ctest --test-dir build --output-on-failure

./build/bin/bench_rt --ticks 100000 --host-io --device-loop --pace-rt --sync spin \
  --csv results/bench_rt_trace.csv --json results/bench_rt_summary.json

PYTHONPATH=python python3 -m writein.plot_latency --results-dir results
PYTHONPATH=python python3 -m writein.datasets --results-dir results
PYTHONPATH=python python3 -m writein.eval_safety --results-dir results
PYTHONPATH=python python3 -m writein.eval_capacity --results-dir results
```

### Windows Local Build (Visual Studio + CUDA Toolkit + Ninja)
```cmd
scripts\build_local.cmd
```

---

## Repository Layout

- `include/writein/` — C/C++20 ABI headers (`types.hpp`, `c_api.h`, stage interfaces).
- `src/` — CUDA/C++20 implementation (`plant_adex.cu`, `stage1_demix.cu`, `stage2_mpc.cu`, `stage3_cbf.cu`, `pipeline_graph.cu`, `c_api.cpp`).
- `tests/` — 4 CTests (`test_cbf_qp.cu`, `test_electrochem.cpp`, `test_plant_seizure.cpp`, `test_stage1_causality.cpp`).
- `apps/` — `bench_rt.cpp` (100k SIL + paced RT + CPU portability) and `replay_real.cpp` (Stage-1 offline replay).
- `python/writein/` — `ctypes` bridge (`bridge.py`), real-data DSP benchmark (`datasets.py`), 5-mode safety matrix (`eval_safety.py`), mode-separability MI (`eval_capacity.py`), latency plots (`plot_latency.py`), and 4-act demo renderer (`render_demo.py`).
- `results/linux_l4/` — Archived Linux L4 (`sm_89`) JSON summaries, PTX/ptxas logs, CTest log, and figures.
- `results/` — Local Windows RTX 3080 Ti (`sm_86`) JSON summaries and figures (including `demo_storyboard.png`).

---

## References & License

- Barber, D., & Agakov, F. V. (2003). Information maximization in noisy channels: A variational approach. *Advances in Neural Information Processing Systems*, 16 (NeurIPS 2003), 201–208.
- Beauchamp, M. S., et al. (2020). Dynamic stimulation of visual cortex produces form vision in sighted and blind humans. *Cell*, 181(4), 774–783.
- Cogan, S. F. (2008). Neural stimulation and recording electrodes. *Annual Review of Biomedical Engineering*, 10, 275–309.
- Cogan, S. F., Ludwig, K. A., Welle, C. G., & Takmakov, P. (2016). Tissue damage thresholds during therapeutic electrical stimulation. *Journal of Neural Engineering*, 13(2), 021001.
- Fernández, E., et al. (2021). Visual percepts evoked with an intracortical 96-channel microelectrode array inserted in human occipital cortex. *Journal of Clinical Investigation*, 131(23), e151331.
- McCreery, D., Pikov, V., & Troyk, P. R. (2010). Neuronal loss due to prolonged controlled-current stimulation with chronically implanted microelectrodes in the cat cerebral cortex. *Journal of Neural Engineering*, 7(3), 036005.
- O'Shea, D. J., & Shenoy, K. V. (2018). ERAASR: An algorithm for removing electrical stimulation artifacts from multielectrode array recordings. *Journal of Neural Engineering*, 15(2), 026020 ([`djoshea/eraasr`](https://github.com/djoshea/eraasr)).

Released under the [MIT License](LICENSE). The real macaque ICMS validation tensor (`exampleDataTensor.mat`, downloaded at runtime and not redistributed in Git) is from O'Shea & Shenoy (2018).
