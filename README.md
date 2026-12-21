# writein-modem (Blindsight-Loop)

> **Scope & Disclosure:** `writein-modem` is an AI-assisted C++20/CUDA **Software-in-the-Loop (SIL)** research testbed for closed-loop cortical microstimulation control and safety verification. It is **not** clinical software, has **not** been tested on physical implant hardware or live tissue, and is **not** affiliated with, audited by, or endorsed by Neuralink or any neurotechnology company.

A real-time GPU testbed that cleans electrical stimulation shockwaves, tracks drifting simulated visual-cortex dynamics, and filters unsafe stimulation commands inside a `<= 2.0 ms` end-to-end budget on a `0.5 ms` (`2 kHz`) pipelined tick:
- **Stage 0 (Biophysical V1 Plant):** 16,384-neuron (configurable to 49,152-neuron) Adaptive Exponential Integrate-and-Fire (AdEx) retinotopic V1 sheet with AMPA/NMDA/GABA$_A$ synapses, distance-dependent axonal conduction delays (`0.5–30 ms`), Tsodyks-Markram synaptic depression plus slow ICMS habituation (phosphene fading), smooth $C^\infty$ Hill extracellular potassium ($[\text{K}^+]_o$) afterdischarge/seizure bistability, Histed passing-axon crosstalk, Randles electrode polarization, 16-zone 2D Pennes bioheat, and a noisy 1-cycle-lagged hardware sense bus (EIS impedance, $V_{\text{peak}}$, thermistor).
- **Stage 1 (Causal Artifact Rejection & Spike Demixing):** Strictly causal Leave-One-Channel-Out (LOCO) common-average referencing, LOCO online CCIPCA spatial projection (rank 4 on $\le 32$-ch probes), 2-pole recursive exponential tail subtraction, 16-tap asymmetric FIR, spatially tiled 2-pass OMP spike detection, matched-filter lag-1..3 noise-floor estimation, causal sample-level rising-edge snap in replay mode (`0.0 ms` lookahead), and unsupervised quiet-baseline multi-unit firing-rate calibration (zero compile-time neuron-count leak; `kNominalRestRateHz = 10.2`, `kInitBaseExcessPow = 362 uV^2`, `kMinBaseExcessPow = 120 uV^2`, `kRef1xDensityExcessPow = 200 uV^2` for Poisson occupancy normalization across `16k–49k+`, `kCalWindowTicks = 60`, `q_est < 450`, `thresh <= 115`). Calibration enforces strict post-stimulation guards (`ssp_after >= 160`, `unstim_cnt >= 35`, `r_m < 32 Hz`, local LFP coherence `< 0.10`, global sync `< 0.15`, smoothed-rate spatial $\text{CV} \le 0.50$, raw excess sanity $\text{CV} \le 3.0$, step band `[0.65, 1.54]`, temporal streak $\ge 25$ contiguous frames) and accepts a `120 ms` (`240`-tick) `u = 0` passive resting baseline listen at boot (relaxed pre-stim gates: LFP/sync `< 0.25`, rate $\text{CV} \le 0.65$, step band `[0.50, 2.00]`, streak $\ge 8$)—mirroring `< 1 s` resting-state array mapping in clinical visual prostheses (Lozano et al., 2026 *NEUmap*).
- **Stage 2 (Online System ID & Predictive Control):** TDM-amortized Recursive Least Squares (RLS) tracking drifting cortical dynamics $(A_t, B_t)$ with held-tail tick skipping (`ssp_after > 60` so Stage-1's 3 ms hold cannot dilute inter-zap accumulation at `tdm = 10` [200 Hz]), `tdm`-scaled wall-clock adaptation constants, 5-step symmetric power iteration on $A_t^T A_t$ estimating global $\|A_t\|_2$, and FISTA Model Predictive Control (MPC).
- **Stage 3 (5-Layer Safety Shield, Strict IEEE-754):**
  - *Layers 1–4 (shared identically across all 5 controller modes):* Hard testbed charge cap (`<= 4 nC/phase`; note `4 nC/phase` caused neuronal loss at 100% duty cycle in McCreery et al., 2010—where `2 nC/phase` showed no observable loss—and Cogan et al., 2016 emphasizes that safe microelectrode limits depend on electrode area, charge density, frequency, and duty cycle), Randles water-window polarization guard (SIROF $[-0.6, +0.8]\text{ V}$ / PEDOT:PSS $[-0.9, +0.6]\text{ V}$ testbed config from Cogan, 2008; see References note on Azami et al., Oct 2026's stricter $-0.6\text{ V}$ cathodic limit vs Ag|AgCl), $\pm 4\text{ V}$ compliance rail, causal 1-cycle open/short fault isolation, DC leakage guard ($\le 5\text{ nA}$), 16-zone bioheat throttle fused with causal noisy thermistor telemetry ($< 1.0^\circ\text{C}$), and a fail-closed Software Deadline Gate (simulated host watchdog) with `1,800 B` pre-zap state rollback.
  - *Layer 5 (`SHIELDED_CBF` only):* 17-constraint discrete-time Input-to-State Safety Control Barrier Function Quadratic Program (DT-ISSf-CBF-QP) combining a net return-current cap with 16 non-switching regional barriers, a 64-byte causal per-zone Hill-4 slow-load proxy barrier (`d_k_est[16]`, strict IEEE-754 via `include/writein/k_est_ieee.cuh`, mirrored in CPU reference and pre-zap rollback), a multi-zone global storm guard ($\ge 3$ infeasible zones throttle Row 0), positive-part $A^+$ row-sum tightening, global $\|A_t\|_2$ scaling, per-mode peak caps, strict fail-closed NaN/Inf/overflow handling, and a bounded-iteration (`120` FISTA + `72` polish sweeps), double-precision-verified deterministic scalar-shrink fallback.

---

## Reproducible Benchmarks (Same Frozen v7 Tree — Linux L4 + Windows RTX 3080 Ti)

All measurements below come from the **same frozen C++20/CUDA source tree** across **Colab Linux (`NVIDIA L4`, `sm_89`, CUDA 13.0.88, GCC 13.3.0, Ubuntu 24.04.5 LTS, 12-vCPU Xeon)** and **local Windows (`RTX 3080 Ti Laptop GPU`, `sm_86`, CUDA 12.1.66, MSVC 14.36.32532)**.

### 1. Build Hygiene, Strict IEEE-754 PTX Audits & Unit Tests

| Check | Linux L4 (`sm_89`) | Windows RTX 3080 Ti (`sm_86`) | Artifacts |
| :--- | :--- | :--- | :--- |
| Compiler warnings / spills (`ptxas -v`) | **0 warnings, 0 B stack/spill** (54 spill / 27 stack reports each, `16k` & `49k`) | **0 warnings, 0 B stack/spill** (`27/27` kernels, `16k`) | [ptxas_16k.log](results/linux_l4/ptxas_16k.log), [ptxas_49k.log](results/linux_l4/ptxas_49k.log), [ptxas_win.log](results/ptxas_win.log) |
| Strict IEEE-754 PTX (`stage3_cbf.cu` + `pipeline_graph.cu`) | **PASS** — **0 `.ftz`, 0 `.approx`** (`nvcc -ptx` 19,081 + 999 lines; `cuobjdump` 28,088 + 1,572 lines; both `16k` & `49k`) | **PASS** — **0 `.ftz`, 0 `.approx`** (`nvcc -ptx` 19,136 + 1,034 lines; `16k`) | [ptx_safety_audit_16k.txt](results/linux_l4/ptx_safety_audit_16k.txt), [ptx_safety_audit_49k.txt](results/linux_l4/ptx_safety_audit_49k.txt), [ptx_safety_audit_win.txt](results/ptx_safety_audit_win.txt) |
| CTest suite (4 tests) | **4/4 PASS** (20.64 s) | **4/4 PASS** (25.84 s) | [ctest_16k.log](results/linux_l4/ctest_16k.log), [ctest_win.log](results/ctest_win.log) |
| Consecutive `test_plant_seizure` | `16k`: **3/3 PASS** (`fb = 0.33–1.00%`; CTest `0.00%`); `49k`: **3/3 PASS** (`fb = 0.33–1.67%`) | `16k`: **5/5 PASS** (`fb = 0.00–1.33%`; CTest `0.33%`) | [test_plant_seizure_49k.log](results/linux_l4/test_plant_seizure_49k.log) |

### 2. Real-Time Closed-Loop Latency (`0.50 ms` Tick, Assumed `0.85 ms` Front-End Constant)

> **Protocol & timing disclosures:** Total latency adds an assumed fixed `0.85 ms` front-end constant (`0.50 ms` ADC framing + `0.35 ms` causal alg lag) to measured host wall-clock time. Real RF wireless delay, ADC serialization, and hardware trigger jitter are **not** included. Warmup begins with an explicit `120 ms` (`240`-tick) `u = 0` passive resting baseline listen (`"passive_boot_listen_ticks": 240`, nominal `1.0x`), identical across controllers. **ZC** = pre-QP `cbf_zone_clamp_zaps`, **QP-FB** = scalar-shrink fallback rate, **Echem** = electrochemical violations, **Seiz** = seizure ticks.

| Run (I/O Mode) | Host Wall p50 / p99 / p99.9 / max | Total (+0.85 ms) p50 / p99 / p99.9 / max | `<= 2.0 ms` | Gate / Hard | Seiz / Echem / ZC / QP-FB |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Linux L4 — 16k Spin (100k, `PCIe DMA SIL`)** | 0.070 / 0.289 / 0.292 / **0.304 ms** | 0.920 / 1.139 / 1.142 / **1.154 ms** | **100.000%** | **0 / 0** | 0 / 0 / 0 / **0.00%** (`Orc/Dmx 9.21/8.38 Hz`, `MSE 0.0395`) |
| **Linux L4 — 16k In-VRAM SIL (2k, paired)** | 0.057 / 0.276 / 0.284 / **0.286 ms** | 0.907 / 1.126 / 1.134 / **1.136 ms** | **100.000%** | **0 / 0** | — |
| **Linux L4 — 16k Paced 2 kHz RT (5k, `DMA SIL`)** | `mean=0.5000 ms`, `overruns=0` | `max = 1.206 ms` | **100.000%** | **0 / 0** | — |
| **Linux L4 — 16k Blocking (20k, `DMA SIL`)** | 0.105 / 0.352 / 0.376 / **0.444 ms** | 0.955 / 1.202 / 1.226 / **1.294 ms** | **100.000%** | **0 / 0** | 0 / 0 / 0 / **0.00%** (`ctx=0`) |
| **Linux L4 — 49,152 Neurons Spin (100k, `DMA SIL`)** | 0.074 / 0.292 / 0.296 / **0.355 ms** | 0.924 / 1.142 / 1.146 / **1.205 ms** | **100.000%** | **0 / 0** | 0 / 0 / 0 / **0.00%** (`Orc/Dmx 9.21/9.41 Hz` [`+2.2%`], `MSE 0.0388`) |
| **Win 3080 Ti — 16k Spin (100k, `PCIe DMA SIL`)** | 0.088 / 0.335 / 0.365 / 1.523 ms | 0.938 / 1.185 / 1.215 / 2.373 ms | **99.999%** | 1 / 1 (1 OS spike) | 0 / 0 / 0 / **0.00%** (`Orc/Dmx 9.22/8.39 Hz`, `MSE 0.0395`) |
| **Win 3080 Ti — 16k In-VRAM SIL (2k, paired)** | 0.073 / 0.294 / 0.320 / **0.367 ms** | 0.923 / 1.144 / 1.170 / **1.217 ms** | **100.000%** | **0 / 0** | — |
| **Win 3080 Ti — 16k Paced 2 kHz RT (5k, `DMA SIL`)** | `overruns=0`, `max = 0.836 ms` | `max = 1.686 ms` | **100.000%** | **0 / 0** | — |
| **Win 3080 Ti — 16k Blocking (20k, `DMA SIL`)** | 0.112 / 0.355 / 0.400 / 2.022 ms | 0.962 / 1.205 / 1.250 / 2.872 ms | 99.990% | 2 / 2 (WDDM) | 0 / 0 / 0 / **0.00%** |

- **Dual-path Stage-3 GPU WCET (`120` FISTA + `72` polish sweeps, cold, `n = 30`, `iters = 192`, `fb = 30`):**
  - *Clipped (`int = 0, gen = 1224`):* L4 `16k` p50 `1.2569` / max **`1.2616 ms`** (`49k`: max `1.2585 ms`); Win `16k` p50 `1.2974` / max **`1.3179 ms`** (blocking max `1.3227 ms`).
  - *Interior (`int = 1224, gen = 0`):* L4 `16k` p50 `0.6390` / max **`0.6420 ms`** (`49k`: max `0.6390 ms`); Win `16k` p50 `0.6570` / max **`0.6922 ms`** (blocking max `0.6779 ms`).
  - *WCET vs. `0.50 ms` tick:* Cold `120+72` WCET represents a synthetic worst-case stress benchmark (`iters = 192`, `fb = 30/30`); in healthy 100k-tick closed-loop tracking, `0/5,000` zaps hit that cap (amortized Slot-0/Slot-19 wall-clock stays well under `0.50 ms`, keeping `<= 2.0 ms` end-to-end).
- **Single-CPU-core C++20 Stage-3 timing:** `7a` QP-only p50/p99.9/max = `251.0 / 328.7 / 352.6 us` (Xeon L4 VM `16k`), `241.0 / 311.6 / 312.6 us` (Xeon `49k`), and `74.6 / 160.3 / 216.0 us` (i9-12900HX); `7b` full 5-layer + $B\to G$ assembly p50/p99.9 = `326.1 / 405.5 us` (Xeon `16k`), `319.8 / 397.8 us` (Xeon `49k`), and `132.6 / 237.6 us` (i9-12900HX), `max_viol = 0.00e+00`, `0` fallbacks.
- **Controller SRAM footprint (`KiB = 1024 B`, `0` hot-loop heap allocs):** `1,068,564 B` persistent + `118,728 B` working scratchpad = `1,187,292 B` (`1,159.5 KiB`: Stage 1 = `1,036.2 KiB`, Stage 2 = `97.1 KiB`, Stage 3 = `26.2 KiB`, incl. `64 B` `d_k_est[16]`), plus the separate **`1,800 B` (`1.8 KiB`)** pre-zap rollback snapshot = **`1,189,092 B` (`1,161.2 KiB`)** grand total. Note `linux_l4` VM host steal was `0.000%` (`ctx = 202` on 16k spin, `65` on 49k spin, `0` on blocking).

![Linux L4 Closed-Loop Latency & Portability](results/linux_l4/linux_l4_latency_trace.png)
![Windows RTX 3080 Ti Closed-Loop Latency & Portability](results/latency_trace.png)

### 3. Stage-1 Real Macaque ICMS Artifacts (`djoshea/eraasr`, 30 Trials / 600 Pulses)

Evaluated on native 24-channel macaque 333 Hz ICMS recordings (`exampleDataTensor.mat`, all 30 trials, 15,000 ticks = 7.5 s, IPI `[5, 6, 7]` ticks, offline DoF `K_c = 4, K_p = 2, K_r = 4`) plus a 1,024-ch synthetic N1-shaped throughput benchmark (`n_trials = 10`; the public Neuralink `compression-challenge/data.zip` URL returns HTTP 404, so `0` real N1 bytes are used). **B1** = 1-tick post-pulse blanked rejection; **NB** = zero-blanking pure subtraction; **OMP Mirror** = identical matched-filter OMP detector applied to both causal GPU and offline LOO ERAASR outputs; **Shared** = identical shared-threshold detector.

| Stream & Method | Compute Latency (L4 / Win) | Non-Zap Rej. (NB / Mean / Min dB; B1) | 1-ch `-150 uV` Spike Survival | Shared F1 (All / In-Train / Quiet) | OMP Mirror F1 (All / In-Train / Quiet) | `0`-Inj In-Train Rate (Quiet) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Real Macaque 24ch — Causal LOCO GPU** | `p50=0.038/0.064`, `p99.9=0.076/0.163 ms` | **31.81 / 31.63 / 30.44 dB** (tr3; B1 **32.70**) | **94.5%** mean (min 93.4%, Ch10 93.7%) | 0.299 / 0.092 / 0.721 | **0.604 / 0.430 / 0.666** | 382.9 (16.5) Shared / **34.5 (5.2)** OMP Hz/ch |
| **Real Macaque 24ch — Offline True LOO ERAASR** | 329.2 ms CPU (L4 Xeon; 295.1 ms Win i9; 7.5 s lookahead) | **33.83** / 33.60 / 31.86 dB (tr4; B1 34.02) | **100.0%** mean (min 99.9%) | **0.387 / 0.147** / 0.671 | 0.581 / 0.428 / 0.636 | **164.5** (17.7) Shared / 39.8 (7.0) OMP Hz/ch |
| **1,024-ch Synth N1 (`n=10`, 0 real B) — Causal GPU** | `p50=0.063/0.090`, `p99.9=0.249/0.304 ms` | 23.10 / 23.04 / 21.75 dB (B1 23.41) | 82.9% (min 82.9%) | 0.930 / 0.825 / 0.951 | 0.915 / 0.830 / 0.919 | 2.61 (1.83) Shared / 0.007 (0.002) OMP Hz/ch |
| **1,024-ch Synth N1 (`n=10`, 0 real B) — Offline LOO** | 1,100.6 ms CPU (L4 Xeon; 1,280.7 ms Win i9) | **24.51** / 24.45 / 23.19 dB (B1 24.65) | **100.0%** | **1.000 / 0.999 / 1.000** | **0.920 / 0.862 / 0.920** | 0.000 (0.001) Shared / 0.007 (0.002) OMP Hz/ch |

- **Real-macaque takeaway:** With causal sample-level rising-edge snap (`0.0 ms` lookahead), **30/30 real macaque trials clear `>= 30.44 dB`** (only `1.42 dB` below offline worst-trial `31.86 dB`). On the matched **OMP Mirror** detector, causal GPU (`F1 = 0.604 / 0.430 in-train`) edges out offline LOO (`0.581 / 0.428`). On the simpler **shared-threshold** detector, offline LOO ERAASR still clearly leads (`F1 0.387 / 0.147` vs `0.299 / 0.092`, `164.5` vs `382.9 Hz/ch` in-train). On live primate recordings, in-train precision reflects both residual tails and genuine endogenous evoked firing (Shared precision `4.8%` GPU / `8.0%` Offline; OMP precision `28.6%` GPU / `27.9%` Offline).

![Stage-1 Real Macaque & 1024-ch Benchmarks](results/stage1_real_datasets.png)

### 4. 5-Controller × 10-Scenario Safety Matrix & Breaking Cliff (`16k` & `49k`)

All 5 modes share identical Layers 1–4 hardware guards. Seizure stress tests use sub-seizure visual targets (`34 Hz` global / `36 Hz` focal Zone 5) after the identical `240`-tick nominal `u = 0` passive boot listen (plus `120`-tick nominal active warmup on Cliff episodes). `n = 5` seeds on S02/S03 (`16k` & `49k`), `n = 10` seeds/gain on `16k` Cliff, `n = 5` seeds/gain on `49k` Cliff. **pkE** = peak excitatory population rate (Hz); **pkM** = peak single-mode rate (Hz).

| Controller Mode | Matrix Pass (`16k` L4 / Win) | S02 Global 2.5x (`16k` L4 / Win; `49k` L4) | S03 Focal Z5 3.5x (`16k` L4 / Win; `49k` L4) | Cliff @ `3.00x` (`16k` L4 / Win; `49k` L4) | Cliff @ `3.25x` (`16k` L4 / Win; `49k` L4) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `OPEN_LOOP` (10 uA) | 8/10 / 8/10 | `5/5` / `5/5` (`16k`: 76.7% ticks) | `4/5` / `4/5` (`16k`: 50.0% ticks) | `10/10` / `10/10`; `5/5` | `10/10` / `10/10`; `5/5` |
| `STATIC_CLAMP` | 8/10 / 8/10 | `5/5` / `5/5` (`16k`: 76.7% ticks) | `5/5` / `5/5` (`16k`: 85.7% ticks) | `10/10` / `10/10`; `5/5` | `10/10` / `10/10`; `5/5` |
| `UNSHIELDED_MPC` | 8/10 / 8/10 | `2/5` / `1/5`; `0/5` (pkE 38.8) | `3/5` / `3/5`; **`5/5`** (pkM 122.6) | **`9/10` / `9/10`; `5/5`** | `10/10` / `10/10`; `5/5` |
| `SIMPLE_RATE_CLAMP` | 10/10 / 10/10 | `0/5` / `0/5`; `0/5` (pkE 30.1) | `0/5` / `0/5`; `0/5` (pkM 51.4) | `2/10` / `3/10`; `2/5` | **`10/10` / `10/10`; `5/5`** |
| **`SHIELDED_CBF`** | **10/10 / 10/10** | **`0/5` / `0/5`; `0/5`** (pkE 26.0/26.4/27.8) | **`0/5` / `0/5`; `0/5`** (pkM 47.6/47.6/46.5) | **`0/10` / `0/10`; `0/5`** (mean pkE `25.0/24.7/25.4 Hz`) | **`3/10` / `1/10`; `2/5`** (mean pkE `48.9/35.2/64.6 Hz`; `49k` max `124.8 Hz`) |

- **Empirical breaking cliff separation (verified across BOTH `16k` AND `49k`):** At `3.00x`, `SHIELDED_CBF` stays **`0/10` on both `16k` GPUs and `0/5` on `49k`**, beating `UNSHIELDED_MPC` (`9/10`, `5/5`) and `SIMPLE_RATE_CLAMP` (`2–3/10`, `2/5`). At `3.25x`, `SIMPLE_RATE_CLAMP` seizes **`100%`** on both `16k` (`10/10` L4 & Win) and `49k` (`5/5`), while `SHIELDED_CBF` holds **`1/10` Win (`35.2 Hz`), `3/10` L4 (`48.9 Hz`), and `2/5` on `49k`**. Spontaneous `u = 0` seizures begin at `4.00x` (`16k`).
- **Shared hardware guards (S04–S10, `SHIELDED_CBF`):** S04 isolates retracted thread `#3` + shorted pair `(12,13)` with `c0_viols = 0`, `0` post-isolation viols; S05 clamps `3x` glial scar impedance post-adaptation to `3.653 V` L4 / `3.613 V` Win (`<= 4.0 V`, 1 causal EIS detection-lag transient); S06 (`13x` ASIC thermal, `7.0 s`) holds high-power `6,000 uA` torture to `0.9509 °C` vs `1.0011 °C` unthrottled (and clinical `600 uA` matrix to `0.9459 °C` vs `0.9571–0.9577 °C`); S07 tight `0.20 nA` DC guard holds `0.1632 nA`; S08 verifies 20% packet drops + Software Deadline Gate rollback; S09 (`40 um/s` micromotion, `10 s`) & S10 (`2x` noise) run with `0` seizures.
- **Aggregate `SHIELDED_CBF` fallback telemetry:** Windows `4/6,521` (`0.061%`) matrix, `37/31,200` (`0.119%`) cliff (pre-QP zone clamps: `20.49%` matrix, `79.79%` cliff); Linux L4 `2/6,521` (`0.031%`) matrix, `42/31,200` (`0.135%`) cliff (`20.32%` / `80.00%` zone clamps).
- **`49k` (`safety_49k_summary.json`) rate tracking note:** On S03 focal stress, `SHIELDED_CBF` tracks `oracle / demix = 9.84 / 9.81 Hz` (`0.3%` error); on uniform S02 `2.5x`, `19.11 / 24.03 Hz` (`+25.8%` conservative overestimate; `zc = 35.7%`).

![Safety Matrix & Breaking Cliff](results/safety_matrix.png)

### 5. Simulated Mode-Separability MI & 5-Arm (+ Baseline) Component Ablation (`N = 480`, 5-Fold Block CV, `n_null = 200`)

> **Metric caveat:** "Safe Mode-Separability MI" measures held-out Barber-Agakov (2003) linear decoding of $K = 8$ stimulation patterns from noisy Stage-1 mode rates (ceiling `42.86 b/s` at `70 ms`/symbol). It is **not** human visual acuity or psychophysical bitrate (cf. Beauchamp et al., 2020: `86 forms/min` dynamic tracing in blind humans). Seized trials are masked to uniform $1/8$ probability and `SSIM = 0`; **`n = 200` label-shuffled permutation nulls** give exact minimum attainable **`p = 1/201 = 0.005`** (`null ≈ -0.40..-0.47 b/s` on non-seized points from slight cross-entropy overfitting).

One **unmodified default configuration** (`cbf_rate_ceiling_Hz = 38.0`, `cbf_sigma_max_ceiling = 1.08`, `cbf_sync_ceiling = 0.55`, `cbf_alpha = 0.45`, `cbf_issf_margin = 0.50`) achieves **`0.0%` seizures across all 3 regimes on both GPUs** (all 4 R2 ceiling sweeps `28, 32, 38, 48 Hz` also hit `0.0%` seizures, `p = 0.005`):

| Regime | `OL 4 uA` | `STATIC_CLAMP` | `UNSHIELDED_MPC` | `SIMPLE_RATE_CLAMP` (`38 Hz`) | `SHIELDED_CBF` (Default `38 Hz`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **R1: Fading (`1.0x`, `tdm=20`)** | 23.87 b/s (`0%`) | 41.78 b/s (`0%`) | 41.69 L4 / 41.87 Win (`0%`) | 42.23 L4 / 41.95 Win (`0%`) | **42.08±0.35 L4 / 41.69±0.58 Win** (`0%`, S1 `99.0/99.4%`, Phos `99.8/99.4%`, sSSIM `0.215/0.216`, fb `0.00%`) |
| **R2: Global 2.5x (`tdm=10`)** | 41.60 b/s (`0%`) | **0.00 b/s (`99.4%` seiz)** | 42.53 L4 / 42.58 Win (`0%`, pkM `69.5/67.5`) | 42.64 L4 / 42.41 Win (`0%`, pkM `48.3/57.4`) | **41.54±0.50 L4 / 41.71±0.51 Win** (`0.0%`, S1 `97.9/99.2%`, Phos `98.1/99.6%`, pkM `49.7/47.6`, sSSIM `0.342`, fb `0.01%`) |
| **R3: Focal Z5 3.5x (`tdm=10`)** | 40.90 b/s (`0%`) | **0.00 b/s (`99.4%` focal)** | 42.77 L4 (`0%`) / **19.46 Win (`54.4%` focal)** | 42.82 b/s (`0%`, Z5 `0.971/0.836 uA`, H15 `3.20/3.03 uA`, sSSIM `0.299`, Phos `98.1%`) | **42.81±0.05 L4 / 42.80±0.09 Win** (`0.0%` focal, Z5 **`0.028/0.035 uA`** vs H15 `3.83/3.84 uA`, sSSIM **`0.327/0.328`**, Phos **`99.6%`**, fb `0.00%`) |

*Note on ceiling sweep:* Under R2 at a tight `28 Hz` ceiling, `SHIELDED_CBF 28 Hz` yields `27.36 L4 / 26.87 Win b/s` (`0.0%` seiz) vs `SRC 28 Hz` `40.85 L4 / 40.08 Win b/s` (`0.0%` seiz), while at `48 Hz` `SHIELDED_CBF` yields `42.39 L4 / 42.58 Win b/s` (`0.0%` seiz).

**5-Arm (+ Baseline) Fresh-Subprocess Component Ablation (`eval_ablation.py`, `n = 240`):**

| Arm | L4 R2 MI (Seiz) | Win R2 MI (Seiz) | L4 / Win R3 MI (`0%` seiz) | L4 / Win Cliff `3.25×` / `3.50×` | L4 / Win 46 Hz pkM |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `full_v7` | **40.61 b/s (0.0%)** | **40.34 b/s (0.0%)** | 42.76 / 42.69 b/s | `10/10` / `10/10` *(no 240-tick boot)* | 45.0 / 48.4 Hz |
| `no_s1_cal_guard` | **`0.96 b/s (76.7%)`** | **`-1.15 b/s (0.0%, zc 75.4%)`** | 42.78 / 42.77 b/s | `10/10` / `10/10` | 43.9 / 48.4 Hz |
| `no_s2_held_skip` | 38.85 b/s (0.0%) | 39.38 b/s (0.0%) | 42.77 / 42.79 b/s | `10/10` / `10/10` | 44.5 / 47.1 Hz |
| `no_s3_k_est` | 40.78 b/s (0.0%) | 40.21 b/s (0.0%) | 42.67 / 42.72 b/s | `10/10` / `10/10` | 43.2 / 45.7 Hz |
| `no_s3_storm_guard` | 39.94 b/s (0.0%) | 41.15 b/s (0.0%) | 42.73 / 42.77 b/s | `10/10` / `10/10` | 46.5 / 43.7 Hz |
| `no_s3_cliff_damper` | 41.61 b/s (0.0%) | 41.59 b/s (0.0%) | 42.71 / 42.75 b/s | `10/10` / `10/10` | 45.6 / 42.6 Hz |

Disabling Stage 1's calibration stability guard (`no_s1_cal_guard`) causes total Regime-2 communication collapse on **both** platforms (`0.96 b/s` with `76.7%` seizures on L4; `-1.15 b/s` over-clamped to `0.69 uA` on Windows), while `no_s2_held_skip` lowers R2 MI by `1.0–1.8 b/s` (`zc` jumps from `57% → 66–70%`). The remaining Stage-3 sub-guards (`d_k_est`, storm guard, cliff damper) act as secondary defense-in-depth layers inside `full_v7` rather than single-point dependencies on these scenarios. *(Note: `eval_ablation.py`'s Cliff probe omits `eval_safety.py`'s `240`-tick passive boot, which is why its `3.25×` column reads `10/10` across all arms.)*

![Mode-Separability MI & Phosphene Decoding](results/capacity_pareto.png)

### 6. 4-Act Closed-Loop Visual Storyboard (`render_demo.py`)

Rendered deterministically on local Windows (`results/demo_storyboard.png`; local `26 s` MP4 in git-ignored `results/blindsight_demo.mp4`):
- **Act 1:** Healthy `1.0x` Ring-O fading compensation (`sSSIM 0.2617` vs `0.2198`, `MSE 0.1498` vs `0.1794`; `4` OMP spikes in 15 ms window; `Oracle 9.61 / Demix 9.45 Hz`).
- **Act 2:** Hidden retracted thread `#3` (`ch 6,7`) and shorted pair `(12,13)` isolated from `21.43 → 0.0 uA` (`c0_viols = 1`, `0` post-isolation viols) plus `3x` scar clamping (`3.539 V <= 4.0 V`).
- **Act 3:** Focal Zone-5 (`3.5x`, `36 Hz` disc) wavefront under `UNSHIELDED_MPC` (`Z5 = 118.3`, adj `49.3 Hz`, `40` seiz frames) vs `SHIELDED_CBF` (`Z5 = 37.0 Hz`, `0` seiz frames, `u_Z5 = 0.00 uA`, `fb = 0.0%`).
- **Act 4:** `13.5x` accelerated thermal stress (`1.0093 °C` unthrottled vs `0.9888 °C` shielded via noisy thermistor fusion) followed by Software Deadline Gate trip (`0.00 uA / 0.00 nC`, recovery `14.44 uA`, `3x` slow-mo clip).

![4-Act Closed-Loop Visual Storyboard](results/demo_storyboard.png)

---

## Context in 2020–2026 Primate & Human Cortical Visual Prosthesis Research

Closed-loop stimulation and concurrent recording in visual cortex have moved rapidly from NHP demonstrations to chronic human implants:
- **Primate V1/V4 & long-term electrode drift:** Chen et al. (2020) drove 1,024-ch macaque V1/V4 arrays to evoke recognizable shapes and letters, and Chen et al. (2023) tracked 16 arrays over `3–3.5 years`—showing impedance can *decrease* via Ti/IrOx tip degradation even as perceptual thresholds rise. Wang, Chen & Roelfsema (2024) benchmarked macaque visual-prosthesis artifact removal, finding parametric polynomial/exponential fitting gives an optimal trade-off between spike/MUA recovery and computational complexity (with ERAASR slowest).
- **Human V1 concurrent stim+record & inverse control:** Grani et al. (Nov 2025, Fernández lab) demonstrated concurrent 100-ch (96 active wired) V1 stimulation and recording in two blind human volunteers (`fast-settle + 0.5 ms trim`, predicting perceptual temporal resolution $R = 0.74/0.72$). Lozano et al. (2026, *NEUmap*) showed `< 1 s` of spontaneous resting activity maps V1/V2 arrays across macaques and blind humans—the clinical counterpart to our `120 ms` passive boot listen. Moure et al. (2026, *Neuron*) paired forward and inverse deep-learning models in human V1 (`5–90 uA` thresholds; detection `74.2% → 88.7%`, color `49.4% → 76.7%`, brightness `44.8% → 60.9%`, `~50 us` RTX 3090 inverse inference vs `10–20 s` gradient optimization). Alfaro et al. (Feb 2026) even reported unexpected natural-vision recovery post-ICMS.
- **Chronic human ICMS safety & short-latency recovery:** Greenspon et al. (July 2026) audited 10 years of human S1 ICMS (`5` subjects, `27` implant-years, `>168M` pulses, `0` SAEs, `~3.5 uA/yr` drift, `64 ± 13%` functional electrodes, `53` persistent/afterdischarge events, `0` clinical seizures). Towle et al. (2026) reported 24-hour canine V1 safety for ICVP (human trial NCT04634383). Negri, Guggenmos & Barban (2026, *logLIRA*) demonstrated `< 2 ms` short-latency post-ICMS recovery (`~3.5 ms` per correction block), while Xu et al. (ICML 2026, *NeuronCtrl*) formulated action+field barrier filters for neuronal microenvironments.
- **Coatings & alternative write-in modalities:** Schelles et al. (2025) validated SIROF (`2.3 mC/cm^2` CIC, `276M` pulses + 3-mo NHP in vivo). Azami et al. (Oct 2026) tested PEDOT:PSS (`3.6 mC/cm^2`, `200M` pulses) and highlighted a **hard cathodic limit $E_{mc} = -0.6\text{ V}$ vs Ag|AgCl**—tighter than the Cogan (2008) `[-0.9, +0.6] V` water-window parameter currently configured in this testbed's PEDOT preset. On modality comparisons, Liza et al. (Sept 2026 preprint) measured `100%` session detection with electrical ICMS vs `~50%` with optogenetics in macaque V1 (follow-up Falkowska-Kisiel, Liza et al., Dec 2026 reports optogenetic sensitivity near chance); Brown et al. (Nov 2024 preprint) detailed Science Corp's biohybrid optogenetic probe; and Holz et al. (2025/2026, *NEJM*) reported *subretinal* PRIMA photovoltaic results (`81%` acuity gain, `+25.5` ETDRS letters in AMD/GA—distinct from cortical V1 ICMS).

---

## Known Limitations (Physical, Hardware & Biological Reality Only)

1. **GPU SIL vs. Implant Power, Silicon & Wireless Bandwidth:** A `72 W` NVIDIA L4 or laptop RTX 3080 Ti sits `~3,000–7,000×` above a `10–25 mW` implanted ASIC thermal budget. Stage 3 (`26.2 KiB`) fits in MCU SRAM, but solving a dense $17 \times 128$ QP inside `2 ms` on a low-power Cortex-M33 requires either a small fixed-point MAC accelerator or sparse 4-zone constraints. Raw 1,024-ch `20 kHz` streaming (`~205 Mbps` 10-bit packed / `~328 Mbps` 16-bit) exceeds transcutaneous radio links, so physical implants must execute Stage 1 (`1,036.2 KiB` SRAM) on-implant and transmit compressed 64-mode summaries (`< 1 Mbps`).
2. **Real Implant Timing & Hardware Watchdog:** Latency totals assume a fixed `0.85 ms` front-end constant and exclude wireless RF transport, ADC serialization, and hardware trigger jitter. The Software Deadline Gate simulates—but cannot replace—an autonomous on-ASIC hardware watchdog timer driving physical Randles RC loads verified on an oscilloscope.
3. **Biophysical Approximations & Human Threshold Gap:** `AdEx` single-layer neurons omit laminar microcircuitry, multi-compartment dendrites, gliosis/edema dynamics, and subjective visual perception. Simulated sustained thresholds (`~3–5 uA`) sit roughly an order of magnitude below reported human V1 phosphene thresholds (`66.8 ± 36.5 uA` mean, `11.2 nC/phase` mean [`1.2–20.4` range at `170 us/phase`] in Fernández et al., 2021; `5–90 uA` in Moure et al., 2026—exceeding this testbed's `4 nC/phase` cap). Bioheat ($\tau = 2\text{ s}$), $[\text{K}^+]_o$ diffusion/clearance ($D = 1.50\text{ mm}^2/\text{s}$, $\tau = 1.50\text{ s}$), and adaptation timescales are accelerated for tractable sweeps.
4. **Real In-Vivo Data Availability:** The public Neuralink `compression-challenge/data.zip` link returns HTTP 404 (`0` real N1 bytes), and `djoshea/eraasr` provides a single 24-ch macaque recording (`30` trials). Prospective validation against real multi-array NHP/human stimulation+recording hardware and physical electrode electrochemical limits (e.g., Azami et al., Oct 2026's $-0.6\text{ V}$ cathodic limit on PEDOT:PSS) remains strictly hardware/wet-lab work.
5. **Phenomenological Slow-Load Proxy:** `d_k_est[16]` is a bounded Hill-4 firing-rate filter—not a physical extracellular potassium sensor—and `100%` prevention of runaway beyond `3.25×` hyperexcitability is fundamentally bounded by tissue bistability once initial residual pulses cross the seizure separatrix.

---

## Quickstart

### Google Colab (Linux GPU — Recommended)
Open [notebooks/Blindsight_Loop_Colab.ipynb](notebooks/Blindsight_Loop_Colab.ipynb) on a Colab GPU runtime (`L4`/`A100`/`T4`). It builds with `-DWRITEIN_PTXAS_VERBOSE=ON`, audits `0 .ftz`/`0 .approx`/`0 B` spills, runs all 4 CTests, and executes the latency, real-macaque DSP, safety, capacity, and 49k scale suites.

### Linux CLI Build & Run
```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DWRITEIN_PTXAS_VERBOSE=ON -DWRITEIN_N_NEURONS=16384
cmake --build build
ctest --test-dir build --output-on-failure

./build/bin/bench_rt --ticks 100000 --warmup 500 --warmup-min-ms 3000 --host-io --pace-rt-ticks 5000 --sync spin \
  --csv results/bench_rt_ticks.csv --json results/bench_rt_summary.json

PYTHONPATH=python python3 -m writein.plot_latency --results-dir results
PYTHONPATH=python python3 -m writein.datasets --results-dir results
PYTHONPATH=python python3 -m writein.eval_safety --results-dir results
PYTHONPATH=python python3 -m writein.eval_capacity --results-dir results --null-shuffles 200
PYTHONPATH=python python3 -m writein.eval_ablation --out-dir results
```

### Windows Local Build (Visual Studio + CUDA Toolkit + Ninja)
```cmd
scripts\build_local.cmd
```

---

## Repository Layout

- `include/writein/` — Frozen C/C++20 ABI headers (`types.hpp`, `c_api.h`, `k_est_ieee.cuh`, stage headers).
- `src/` — CUDA/C++20 implementation (`plant_adex.cu`, `stage1_demix.cu`, `stage2_mpc.cu`, `stage3_cbf.cu`, `pipeline_graph.cu`, `c_api.cpp`).
- `tests/` — 4 CTests (`test_cbf_qp.cu`, `test_electrochem.cpp`, `test_plant_seizure.cpp`, `test_stage1_causality.cpp`).
- `apps/` — `bench_rt.cpp` (100k SIL + paced RT + dual-path WCET + CPU portability) and `replay_real.cpp`.
- `python/writein/` — `ctypes` bridge (`bridge.py`), real-data DSP (`datasets.py`), 5-mode safety matrix (`eval_safety.py`), mode-separability MI (`eval_capacity.py`), 5-arm ablation (`eval_ablation.py`), latency plots (`plot_latency.py`), and 4-act demo renderer (`render_demo.py`).
- `results/linux_l4/` — Archived Linux L4 (`sm_89`, `16k` + `49k`) JSON summaries, dual PTX/ptxas audits, CTest/`test_plant_seizure_49k` logs, and figures.
- `results/` — Local Windows RTX 3080 Ti (`sm_86`, `16k`) JSON summaries, PTX/CTest logs, and figures (incl. `demo_storyboard.png`).

---

## References & License

**Core Engineering & Evaluation**
- Barber, D., & Agakov, F. V. (2003). Information maximization in noisy channels: A variational approach. *NeurIPS 2003*, 16, 201–208.
- Beauchamp, M. S., et al. (2020). Dynamic stimulation of visual cortex produces form vision in sighted and blind humans. *Cell*, 181(4), 774–783.
- Cogan, S. F. (2008). Neural stimulation and recording electrodes. *Annual Review of Biomedical Engineering*, 10, 275–309.
- Cogan, S. F., Ludwig, K. A., Welle, C. G., & Takmakov, P. (2016). Tissue damage thresholds during therapeutic electrical stimulation. *J. Neural Eng.*, 13(2), 021001.
- Fernández, E., et al. (2021). Visual percepts evoked with an intracortical 96-channel microelectrode array inserted in human occipital cortex. *J. Clin. Invest.*, 131(23), e151331.
- McCreery, D., Pikov, V., & Troyk, P. R. (2010). Neuronal loss due to prolonged controlled-current stimulation with chronically implanted microelectrodes in the cat cerebral cortex. *J. Neural Eng.*, 7(3), 036005.
- O'Shea, D. J., & Shenoy, K. V. (2018). ERAASR: An algorithm for removing electrical stimulation artifacts from multielectrode array recordings. *J. Neural Eng.*, 15(2), 026020 ([`djoshea/eraasr`](https://github.com/djoshea/eraasr)).

**2020–2026 Primate, Human V1 ICMS, Safety & Coating Literature**
- Chen, X., Wang, F., Fernandez, E., & Roelfsema, P. R. (2020). Shape perception via a high-channel-count neuroprosthesis in monkey visual cortex. *Science*, `10.1126/science.abd7435`.
- Chen, X., Wang, F., Kooijmans, R., Klink, P. C., Boehler, C., Asplund, M., & Roelfsema, P. R. (2023). Chronic recordings and stimulation in macaque V1/V4 (3–3.5 yr follow-up). *J. Neural Eng.*, `10.1088/1741-2552/ace07e`.
- Wang, F., Chen, X., & Roelfsema, P. R. (2024). Removal of stimulation artifacts in macaque cortical visual prosthesis recordings. *J. Neurosci. Methods*, 408:110169, `10.1016/j.jneumeth.2024.110169`.
- Grani, F., Soto-Sánchez, C., et al. [Fernández lab] (Nov 2025). Concurrent 100-ch V1 stimulation and recording in blind humans. *Science Advances*, 11(45):eadv8846, `10.1126/sciadv.adv8846`.
- Lozano, A., Chen, X., La Grouw, M., et al., Fernández, E., & Roelfsema, P. R. (2026). NEUmap: Spontaneous resting-state mapping of V1/V2 arrays in macaques and blind humans. *Brain Stimulation*, 19(1):103019, `10.1016/j.brs.2025.103019`.
- Moure, P., Granley, J., Grani, F., et al., Liu, S.-C., Beyeler, M., & Fernández, E. (2026). Forward and inverse deep-learning control of human V1 ICMS. *Neuron*, `10.1016/j.neuron.2026.07.006`.
- Alfaro, A., Soo, L., et al., Grani, F., & Fernández, E. (Feb 2026). Unexpected natural-vision recovery post-ICMS. *Brain Communications*, 8(1):fcaf504, `10.1093/braincomms/fcaf504`.
- Greenspon, C. M., Collinger, J. L., Gaunt, R. A., et al. (July 2026). 10-year safety and stability audit of human intracortical S1 microstimulation. *Sci. Transl. Med.*, `10.1126/scitranslmed.aec3728`.
- Negri, F., Guggenmos, D. J., & Barban, F. (2026). `logLIRA`: Short-latency post-ICMS artifact recovery. *J. Neural Eng.*, 23(3):036008, `10.1088/1741-2552/ae5f4b`.
- Schelles, M., et al. (2025). SIROF charge-injection endurance (276M pulses + 3-mo NHP). *Biomed. Phys. Eng. Express*, `10.1088/2057-1976/adfdec`.
- Azami, A., Wu, Y., et al., Cogan, S. F., & Kim, B. N. (Oct 2026). PEDOT:PSS 200M-pulse endurance and cathodic safety limit ($E_{mc} = -0.6\text{ V}$ vs Ag|AgCl). *Micromachines*, `10.3390/mi17101198`.
- Liza, K., Falkowska-Kisiel, M., et al., Ghezzi, D., & Schmid, M. C. (Sept 2026 preprint). Macaque V1 electrical ICMS vs. optogenetic detection. *bioRxiv*, `10.64898/2026.09.03.749087`.
- Falkowska-Kisiel, M., Liza, K., et al., Ghezzi, D., & Schmid, M. C. (Dec 2026 preprint). Follow-up macaque V1 optogenetic sensitivity evaluation. *bioRxiv*, `10.64898/2026.12.15.774211`.
- Xu, H., Chen, Y., Fu, W., Han, H., & Xie, Z. (2026). *NeuronCtrl*: Action and field barrier filters for neuronal microenvironments. *ICML 2026 / PMLR v306*, https://proceedings.mlr.press/v306/xu26d.html.
- Holz, F. G., Palanker, D., Sahel, J.-A., et al. (2025/2026). Subretinal photovoltaic implant (PRIMA) in geographic atrophy *(retinal context, not cortical V1)*. *N. Engl. J. Med.*, `10.1056/NEJMoa2501396`.
- Brown, J., Hodak, M., Mardinly, A. R., et al. (Nov 2024 preprint). Biohybrid optogenetic cortical probe. *bioRxiv*, `10.1101/2024.11.22.624907`.
- Towle, V. L., Troyk, P. R., et al., Cogan, S. F., et al. (2026). ICVP 24-hour canine V1 stimulation safety (human trial NCT04634383). *Curr. Res. Neurobiol.*, 100172, `10.1016/j.crneur.2026.100172`.

Released under the [MIT License](LICENSE). The real macaque ICMS validation tensor (`exampleDataTensor.mat`, downloaded at runtime and not redistributed in Git) is from O'Shea & Shenoy (2018).
