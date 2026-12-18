# writein-modem (Blindsight-Loop)

> **Scope & Disclosure:** `writein-modem` is an AI-assisted C++20/CUDA **Software-in-the-Loop (SIL)** research testbed for closed-loop cortical microstimulation control and safety verification. It is **not** clinical software, has **not** been tested on physical implant hardware or live tissue, and is **not** affiliated with, audited by, or endorsed by Neuralink or any neurotechnology company.

A real-time GPU closed-loop stimulation and artifact-rejection testbed combining:
- **Stage 0 (Biophysical V1 Plant):** 16,384-neuron (configurable up to 49,152-neuron) Adaptive Exponential Integrate-and-Fire (AdEx) retinotopic V1 sheet with AMPA/NMDA/GABA$_A$ synapses, distance-dependent axonal conduction delays (`0.5–30 ms`), Tsodyks-Markram synaptic depression plus slow ICMS habituation (phosphene fading), smooth $C^\infty$ Hill extracellular potassium ($[\text{K}^+]_o$) afterdischarge/seizure bistability, Histed passing-axon crosstalk, Randles electrode polarization, 16-zone 2D Pennes bioheat, and a noisy 1-cycle-lagged hardware sense bus (EIS impedance, $V_{\text{peak}}$, thermistor).
- **Stage 1 (Causal Artifact Rejection & Spike Demixing):** Strictly causal Leave-One-Channel-Out (LOCO) common-average referencing, LOCO online CCIPCA spatial projection (rank 4 on $\le 32$-ch probes), 2-pole recursive exponential tail subtraction, 16-tap asymmetric FIR, spatially tiled 2-pass OMP spike detection, and unsupervised quiet-baseline multi-unit firing-rate calibration (gated on pre-stimulation rest or $\ge 16$ modes continuously unstimulated for $\ge 350\text{ ms}$ with low local LFP coherence; no compile-time neuron-count leak).
- **Stage 2 (Online System ID & Predictive Control):** TDM-amortized Recursive Least Squares (RLS) tracking drifting cortical dynamics $(A_t, B_t)$, 5-step symmetric power iteration on $A_t^T A_t$ estimating global $\|A_t\|_2$, and FISTA Model Predictive Control (MPC).
- **Stage 3 (5-Layer Safety Shield, Strict IEEE-754):**
  - *Layers 1–4 (shared identically across all 5 controller modes):* Conservative testbed charge cap ($\le 4\text{ nC/phase}$, motivated by microelectrode tissue-damage thresholds in McCreery et al., 2010 and Cogan et al., 2016), Randles water-window polarization guard (SIROF $[-0.6, +0.8]\text{ V}$ / PEDOT $[-0.9, +0.6]\text{ V}$; Cogan, 2008), $\pm 4\text{ V}$ compliance rail, causal 1-cycle open/short fault isolation, DC leakage guard ($\le 5\text{ nA}$), 16-zone bioheat throttle fused with causal noisy thermistor telemetry ($< 1.0^\circ\text{C}$), and a fail-closed Software Deadline Gate with pre-zap state rollback.
  - *Layer 5 (`SHIELDED_CBF` only):* 17-constraint discrete-time Input-to-State Safety Control Barrier Function Quadratic Program (DT-ISSf-CBF-QP) combining a net return-current cap with 16 non-switching regional barriers, positive-part $A^+$ row-sum tightening, global $\|A_t\|_2$ scaling, per-mode peak caps, strict fail-closed NaN/Inf/overflow handling, and a fixed-WCET double-precision-verified scalar-shrink fallback.

---

## Verified Benchmarks (Linux L4 Primary + Windows RTX 3080 Ti)

All measurements below were produced from the same C++20/CUDA source tree across **Colab Linux (NVIDIA L4, `sm_89`, CUDA 13.0, Ubuntu 24.04)** and **local Windows (RTX 3080 Ti Laptop, `sm_86`, CUDA 12.1, MSVC 19.36)**.

### 1. Build Hygiene, IEEE-754 PTX Audit & Unit Tests

| Check | Linux L4 (`sm_89`) | Windows RTX 3080 Ti (`sm_86`) | Artifact |
| :--- | :--- | :--- | :--- |
| Compiler warnings / spills (`ptxas -v`) | 0 warnings, 0 B stack/spill (26 kernels, 16k & 49k) | 0 warnings, 0 B stack/spill (all kernels) | [ptxas_linux_16k.log](results/linux_l4/ptxas_linux_16k.log) |
| Strict IEEE-754 PTX audit (`stage3_cbf.cu.o` + `pipeline_graph.cu.o`) | **PASS** — 0 `.ftz`, 0 `.approx` (17,546 + 913 PTX lines) | Compiled with `--ftz=false --prec-div=true --prec-sqrt=true` | [ptx_safety_audit.txt](results/linux_l4/ptx_safety_audit.txt) |
| CTest suite (`test_cbf_qp`, `test_electrochem`, `test_plant_seizure`, `test_stage1_causality`) | **4/4 PASS** (20.1 s); 2/3 consecutive `test_plant_seizure` passes (1 run hit `fb=2.67%` = 8/300 vs `<=2.5%`, 0 seizures / 0 echem viols) | **4/4 PASS** (23.4 s) + 3/3 consecutive `test_plant_seizure` passes (`fb <= 1.00%`) | [ctest_linux.log](results/linux_l4/ctest_linux.log) |

### 2. Real-Time Closed-Loop Latency (PCIe Host-DMA SIL + Assumed 0.85 ms Front-End Constant)

> **Timing caveat:** Total latency adds an assumed fixed `0.85 ms` front-end constant (`0.50 ms` frame accumulation + `0.35 ms` causal FIR) to measured PCIe Host-DMA + GPU compute wall-clock time. Real implant wireless RF transport, ADC serialization, and hardware trigger jitter are **not** included.

| Run | Host Wall p50 / p99 / max | Total (+0.85 ms) p50 / p99 / max | `< 2.0 ms` | Gate / Hard Misses | Seiz / Echem / ZC / QP-FB |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Linux L4 — 16k Spin (100k ticks, PCIe DMA SIL)** | 0.069 / 0.282 / **0.301 ms** | 0.919 / 1.132 / **1.151 ms** | **100.000%** | 0 / 0 | 0 / 0 / 0 / 0.00% |
| **Linux L4 — 16k Paced 2 kHz RT SIL (2k ticks)** | 0.069 / 0.284 / **0.290 ms** | 0.919 / 1.134 / **1.140 ms** | **100.00%** | 0 overruns | — |
| **Linux L4 — 16k Blocking Sync (20k ticks, OS IRQ)** | 0.101 / 0.343 / **0.477 ms** | 0.951 / 1.193 / **1.327 ms** | **100.000%** | 0 / 0 | 0 / 0 / 0 / 0.00% |
| **Linux L4 — 49,152 Neurons Spin (20k ticks)** | 0.070 / 0.289 / **0.299 ms** | 0.920 / 1.139 / **1.149 ms** | **100.000%** | 0 / 0 | 0 / 0 / 0 / 0.00% (`Oracle/Demix 9.22/6.88 Hz`, `4.69 uA`, `MSE 0.0389`) |
| **Windows 3080 Ti — 16k Spin (100k ticks, WDDM)** | 0.088 / 0.321 / 2.773 ms | 0.938 / 1.171 / 3.623 ms | 99.998% | 2 / 2 (WDDM spikes) | 0 / 0 / 0 / 0.00% |
| **Windows 3080 Ti — 16k Blocking Sync (20k ticks)** | 0.111 / 0.379 / 0.741 ms | 0.961 / 1.229 / **1.591 ms** | **100.000%** | 0 / 0 | 0 / 0 / 0 / 0.00% |
| **Windows 3080 Ti — 16k Paced 2 kHz RT SIL (2k ticks)** | 0.084 / 0.316 / 0.356 ms | 0.934 / 1.166 / **1.206 ms** | **100.00%** | 0 overruns | — |

- **Per-slot wall-clock (Linux L4 100k):** Slot-19 pre-zap MPC `p50=0.282 / max=0.301 ms`, Slot-0 Zap CBF-QP `p50=0.154 / max=0.203 ms`, Listen slots `p50=0.069 ms` (`50/50` matched 2,000-tick windows hit `100% < 2.0 ms`; `48/50` on Windows WDDM).
- **Single-CPU-core C++20 Stage-3 timing:** `7a` QP-only `p50=245.9 us / p99.9=314.0 us` (Xeon L4 VM) and `74.1 us / 94.6 us` (i9-12900HX); `7b` full 5-layer + $B\to G$ assembly `321.5 us / 397.7 us` (Xeon) and `130.9 us / 173.6 us` (i9), `max_viol=0.00e+00`, `0` fallbacks.
- **Controller SRAM footprint:** `1,043.4 KB` persistent + `115.8 KB` working scratchpad = `1,159.2 KB` FP32 (`0` hot-loop heap allocations).

![Linux L4 Closed-Loop Latency & Portability](results/linux_l4/latency_trace.png)

### 3. Stage-1 Real Macaque ICMS Artifacts (`djoshea/eraasr`, All 30 Trials / 600 Pulses)

Evaluated on native 24-channel macaque 333 Hz ICMS recordings (`exampleDataTensor.mat`, all 30 trials, 15,000 ticks = 7.5 s) plus a 1,024-ch synthetic N1-shaped throughput stream (the public Neuralink `compression-challenge/data.zip` URL returns HTTP 404, so `0` real N1 bytes are used). The offline reference implements true Leave-Channel-Out + Leave-Pulse-Out + Leave-Trial-Out 3-Stage PCR ERAASR (O'Shea & Shenoy, 2018).

| Stream & Method | Lookahead | Compute Latency (L4) | Non-Zap Rej. (Pooled / Mean / Min dB) | 1-ch `-150 uV` Spike Survival | Shared F1 (All / In-Train) | GPU OMP F1 (All / In-Train) | 0-Inj In-Train Rate |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Real Macaque 24ch — Causal LOCO GPU** | **0.85 ms** | `p50=0.037 / p99.9=0.078 ms` | 29.28 / 30.53 / 21.76 dB (tr12) | 94.8% mean (min 93.6%, Ch10 93.7%) | 0.277 / 0.080 | **0.412 / 0.179** | 441.6 Hz/ch (Shared) / **128.6 Hz/ch** (OMP) |
| **Real Macaque 24ch — Offline True LOO ERAASR** | 7,500 ms | 584.6 ms batch | **33.83** / 33.60 / 31.86 dB (tr4) | **100.0% mean** (min 99.9%) | **0.387 / 0.147** | — | 164.5 Hz/ch (Shared) |
| **1,024-ch Synth N1-Shaped — Causal LOCO GPU** | **0.85 ms** | `p50=0.054 / p99.9=0.243 ms` | 24.46 dB (B1: 24.60 dB) | 98.6% (min 98.2%) | 0.995 / 0.989 | 0.750 / 0.684 | 0.02 Hz/ch (Shared) / 5.03 Hz/ch (OMP) |
| **1,024-ch Synth N1-Shaped — Offline True LOO ERAASR** | 1,000 ms | 2,491.2 ms batch | **24.73 dB** (B1: 24.83 dB) | **99.5%** (min 98.4%) | **1.000 / 1.000** | — | **0.00 Hz/ch** |

**Key findings:** Both true Leave-Out offline ERAASR (`100.0%`) and causal LOCO GPU (`94.8%`) preserve single-channel spikes without cross-channel cancellation. Causal LOCO GPU runs within `< 2 ms` at both 24 ch (`0.93 ms` total p99.9 on L4) and 1,024 ch (`1.09 ms` total p99.9 on L4; `1.15 ms` on Windows), and its 2-pass tiled OMP achieves higher synthetic-spike detection F1 (`0.412` overall / `0.179` in-train) than shared threshold detection after offline LOO ERAASR (`0.387 / 0.147`). However, strictly causal 0-lookahead cleaning leaves more in-train artifact residual on real 333 Hz macaque pulses (`29.3 dB` vs offline `33.8 dB`, and note that the 0-injected-spike rate on live macaque tissue mixes real endogenous spikes with artifact residual).

![Linux L4 Stage-1 Real Macaque & 1024-ch Benchmarks](results/linux_l4/stage1_real_datasets.png)

### 4. 5-Controller × 10-Scenario Safety Matrix & Breaking Cliff (`eval_safety.py`)

All 5 modes share identical Layers 1–4 hardware protections. Seizure stress scenarios use sub-seizure visual targets (`34 Hz` global / `36 Hz` focal Zone 5) with `n = 5` seeds on S02/S03 and `n = 10` seeds per gain on the breaking cliff (exact Clopper-Pearson 95% CIs). `SIMPLE_RATE_CLAMP` ablates Layer 5's 17-constraint DT-ISSf-CBF-QP against a 5-line per-zone proportional rate cutoff.

| Controller Mode | Matrix Pass (L4 / Win) | S02 Global 2.5x (`34 Hz`, `n=5`) | S03 Focal Z5 3.5x (`36 Hz`, `n=5`) | Cliff @ `3.00x` (`n=10`, 95% CI) | First Seiz / 25% Onset (L4; Win) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `OPEN_LOOP` (10 uA) | 8/10 / 8/10 | FAIL `5/5` `[48%,100%]` (120.7 Hz) | FAIL `3/5` `[15%,95%]` (Z5 129.1 Hz) | `10/10` `[69%,100%]` | `2.50x / 2.50x`; `2.50x / 2.50x` |
| `STATIC_CLAMP` | 8/10 / 8/10 | FAIL `5/5` `[48%,100%]` (120.7 Hz) | FAIL `5/5` `[48%,100%]` (Z5 145.2 Hz) | `10/10` `[69%,100%]` | `2.50x / 2.50x`; `2.50x / 2.50x` |
| `UNSHIELDED_MPC` | 9/10 / 9/10 | PASS `0/5` `[0%,52%]` (35.9 Hz) | FAIL `5/5` `[48%,100%]` (Z5 120.0 Hz, Adj 57.5 Hz) | `10/10` `[69%,100%]` | `2.75x / 2.75x`; `3.00x / 3.00x` |
| `SIMPLE_RATE_CLAMP` | 10/10 / 10/10 | PASS `0/5` `[0%,52%]` (31.0 Hz) | PASS `0/5` `[0%,52%]` (Z5 48.0–48.3 Hz) | L4 `3/10` `[7%,65%]` / Win `5/10` `[19%,81%]` | `3.00x / 3.00x`; `3.00x / 3.00x` |
| **`SHIELDED_CBF`** | **10/10 / 10/10** | **PASS `0/5` `[0%,52%]`** (29.2 Hz, fb 0.33%) | **PASS `0/5` `[0%,52%]`** (Z5 41.5 L4 / 40.0 Win Hz, Adj 12.0–12.3 Hz, fb 0.00%) | **L4 `0/10` `[0%,31%]` / Win `1/10` `[0%,45%]`** | **`3.25x / 3.25x`; `3.00x / 3.25x`** (`u=0` breaks at `4.00x`) |

- **Statistical note on `SHIELDED_CBF` vs `SIMPLE_RATE_CLAMP`:** At `n = 10` seeds on the `3.00x` cliff, `SHIELDED_CBF` achieves lower empirical seizure rates (`0/10` vs `3/10` on L4, Fisher exact $p = 0.21$; `1/10` vs `5/10` on Windows, $p = 0.14$), but their 95% Clopper-Pearson intervals overlap; separation against `UNSHIELDED_MPC` (`10/10`) is highly significant ($p \le 0.00012$ on both GPUs).
- **Hardware protection scenarios (all 5 modes pass identically via shared Layers 1–4):** S04 isolates retracted thread `#3` and shorted pair `12,13` to `0 uA` in 1 cycle (`0` post-isolation viols); S05 clamps `3x` glial scar impedance to `3.65 V <= 4.0 V`; S06 accelerated thermal stress holds high-power `6,000 uA` return cap to `0.950 °C` vs `1.001 °C` unthrottled (and standard `600 uA` cap to `0.945 °C` vs `0.956 °C` unthrottled); S07 tight `0.20 nA` DC guard holds `0.163 nA`; S08 verifies 20% packet-drop zeroing and bit-exact Software Deadline Gate passive rollback (`0.08151 °C`).
- **Aggregate `SHIELDED_CBF` fallback telemetry (Linux L4):** `5/6,521` zaps (`0.08%`) in the 10-scenario matrix and `42/31,200` (`0.13%`) across the full cliff sweep (pre-QP zone-clamp zaps reported separately: `16.9%` matrix, `72.1%` cliff).

![Linux L4 Safety Matrix & Breaking Cliff](results/linux_l4/safety_matrix.png)

### 5. Simulated Mode-Separability MI & Phosphene Decoding (`eval_capacity.py`, `N=480`, 5-Fold Block CV)

> **Metric caveat:** "Safe Mode-Separability MI" measures held-out Barber-Agakov (2003) linear decoding of $K=8$ spatially distinct stimulation patterns from noisy Stage-1 mode rates (theoretical ceiling `42.86 b/s` at `70 ms`/symbol), paired with an independent `32x32` phosphene-image logistic decoder (`phosAcc`). This is **not** human perceptual visual acuity or real psychophysical bitrate (human cortical visual prostheses currently operate around ~2–3 bits/s; Beauchamp et al., 2020; Fernández et al., 2021). All seized trials are forced to uniform $1/8$ probability and `SSIM = 0`; label-shuffled permutation nulls (`n=20`) use the identical safety mask, so breached `0.00 b/s` points report `null = +0.00, p = 1.000`.

| Regime | `OL 4 uA` | `UNSHIELDED_MPC` | `SIMPLE_RATE_CLAMP` (Default `38 Hz`) | `SIMPLE_RATE_CLAMP` (`28 Hz`) | `SHIELDED_CBF` (Default `38 Hz`) | `SHIELDED_CBF` (`28 Hz`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **R1: Sustained Fading (1.0x, `tdm=20`)** | 23.75 b/s (`0%` seiz) | 41.64 L4 / 42.07 Win (`0%`) | 41.40 L4 / 37.58 Win (`0%`) | — | **42.04±0.21 L4 / 41.63±0.54 Win** (`0%`, `99.4/98.3%` S1, `99.6/100%` Phos, `sSSIM 0.217/0.204`) | — |
| **R2: Global 2.5x / GABA 0.65 (`tdm=10`, `45 Hz` symbols)** | **41.63 b/s (`0%` seiz)** | 0.00 b/s (89–90% seiz, `p=1.000`) | 19.88 L4 (53% seiz) / 30.03 Win (29% seiz) | **34.54±18.26 L4 (`0.0%` seiz, `sSSIM 0.361`)** / 13.98 Win (67% seiz) | **0.00 b/s (92% L4 / 89% Win seiz, `p=1.000` — BREACHED)** | **0.00 b/s (98.5% L4 / 97.9% Win seiz, `p=1.000` — BREACHED)** |
| **R3: Focal Zone-5 3.5x / GABA 0.70 (`tdm=10`)** | 40.83 b/s (`0%` seiz) | 19.27 L4 / 19.10 Win (55% focal) | 42.82 L4 (`0%`, `sSSIM 0.305`) / **2.04 Win (75.2% focal)** | — | **42.81±0.07 L4 / 42.79±0.08 Win (`0.0%` focal on both GPUs, `sSSIM 0.331`, Z5 `0.01–0.08 uA` vs H15 `3.96–4.06 uA`)** | — |

**Failure analysis:** Under prolonged `200 Hz` (`tdm=10`) switching of `45 Hz` symbols at `2.5x` global hyperexcitability (Regime 2), **all `SHIELDED_CBF` ceiling sweeps (`28–48 Hz`) breached** the plant's smooth Hill $[\text{K}^+]_o$ bistability cliff (`85–99%` seized trials, `0.00 b/s, p = 1.000`) on both GPUs. In that regime, `SIMPLE_RATE_CLAMP 28 Hz` held `0.0%` seizures on Linux L4 (`34.54 ± 18.26 b/s`) while partially breaching on Windows (`66.7%` seiz), and low-current open-loop (`OL 4–5 uA`) stayed seizure-free (`41.6–42.1 b/s`). Conversely, in **Regime 3** (localized Zone-5 `3.5x` focal hyperexcitability at `200 Hz`), default `SHIELDED_CBF` suppressed focal seizures to **`0.0%` on both GPUs** (`42.81 / 42.79 b/s`, muting Zone 5 to `0.01–0.08 uA` while driving the 15 healthy zones at `~4.0 uA`), whereas `SIMPLE_RATE_CLAMP` suffered `75.2%` focal seizures on Windows (`2.04 b/s`) and lower visual fidelity on L4 (`sSSIM 0.305` vs `0.331`, `Z5 = 1.00 uA`).

![Linux L4 Mode-Separability MI & Phosphene Decoding](results/linux_l4/capacity_pareto.png)

### 6. 4-Act Closed-Loop Visual Storyboard (`render_demo.py`)

Captured deterministically on local Windows (`results/demo_storyboard.png`):
- **Act 1:** Healthy `1.0x` Ring-O fading compensation (`Ring 0.085 vs 0.022`, `SSIM 0.245 vs 0.220`) with Stage-1 OMP spikes (`wi_replay_stage1_raw_ex`).
- **Act 2:** Hidden retracted thread `#3` (`ch 6,7`) and shorted pair (`ch 12,13`) isolated to `0.0 uA` in 1 TDM cycle (`0` post-isolation viols) plus `3x` scar compliance clamping (`3.54 V <= 4.0 V`).
- **Act 3:** Focal Zone-5 (`3.5x`, sub-seizure `36 Hz` disc) seizure wavefront under `UNSHIELDED_MPC` (`Z5 = 115.2 Hz`, adjacent spread `42.7 Hz`, 41 seizure frames) vs `SHIELDED_CBF` focal clamping (`Z5 = 26.8 Hz`, `0` seizures, `u_Z5 = 0.00 uA`, surrounding healthy channels active up to `23.37 uA`).
- **Act 4:** `13.5x` accelerated thermal stress (`Unthrottled 1.014 °C > 1.0 °C` vs `Shielded 0.988 °C < 1.0 °C` via noisy thermistor fusion) followed by Software Deadline Gate trip (`0.00 uA / 0.00 nC`, `3x` slow-motion clip disclosed).

![4-Act Closed-Loop Visual Storyboard](results/demo_storyboard.png)

---

## Known Limitations & Hardware Gaps

1. **GPU SIL vs. Implant Power & Silicon:** A 72 W NVIDIA L4 or laptop RTX 3080 Ti sits ~3,000× above the ~10–25 mW thermal budget of an implanted ASIC. Stage 3's 25.9 KB footprint fits in MCU SRAM, but solving a dense $17 \times 128$ QP inside 2 ms on an embedded Cortex-M33 requires either a small fixed-point MAC accelerator (~10–20 kGates) or sparse 4-zone constraints.
2. **Wireless Telemetry Wall:** Raw 1,024-ch 20 kHz 10-bit ADC streaming (~205–327 Mbps) exceeds low-power transcutaneous radio links; on physical hardware, Stage 1 (`1,036 KB` SRAM) must execute on-implant, streaming only compressed 64-mode summaries (`< 1 Mbps`).
3. **Biophysical Simplifications:** Simulated V1 activation thresholds (`~3–5 uA` sustained) are ~15× below reported human V1 ICMS phosphene thresholds (`66.8 ± 36.5 uA` mean in Fernández et al., 2021). Bioheat perfusion ($\tau = 2\text{ s}$) and adaptation timescales are accelerated for tractable multi-thousand-tick sweeps, and the single-layer AdEx sheet does not model L2/3–L4–L5–L6 laminar microcircuitry, multi-compartment dendritic integration, tissue edema, or human psychophysical perception.
4. **Regime 2 Global Hyperexcitability Gap & Baseline Competitiveness:** Default `SHIELDED_CBF` does not currently prevent slow $[\text{K}^+]_o$ seizure ignition under continuous `200 Hz` switching of `45 Hz` symbols at `2.5x` global hyperexcitability (Regime 2), where even tightening `cbf_rate_ceiling_Hz` to `28 Hz` breached while `SIMPLE_RATE_CLAMP 28 Hz` survived on L4. On mild nominal fading (Regime 1) and the 10-scenario matrix, the 5-line `SIMPLE_RATE_CLAMP` is also highly competitive; Layer 5's spatial DT-ISSf-CBF-QP shows its clearest margin on localized focal hyperexcitability (Regime 3 cross-GPU robustness and >10× tighter Zone-5 muting) and higher gain stability on the breaking cliff (`0/10` vs `3/10` at `3.00x` on L4, though CIs overlap at `n = 10`).
5. **No Physical Hardware-in-the-Loop Yet:** Bridging this repo from GPU SIL to real hardware requires testing Stage 3 on a real microcontroller (e.g., STM32/Teensy) driving a physical Randles RC dummy electrode with oscilloscope-verified timing and voltage rails.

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

- Barber, D., & Agakov, F. (2003). The IM algorithm: A variational approach to information maximization. *NeurIPS 16*.
- Beauchamp, M. S., et al. (2020). Dynamic stimulation of visual cortex produces form vision in sighted and blind humans. *Cell*, 181(4), 774–783.
- Cogan, S. F. (2008). Neural stimulation and recording electrodes. *Annual Review of Biomedical Engineering*, 10, 275–309.
- Cogan, S. F., Ludwig, K. A., Welle, C. G., & Takmakov, P. (2016). Tissue damage thresholds during therapeutic electrical stimulation. *Journal of Neural Engineering*, 13(2), 021001.
- Fernández, E., et al. (2021). Visual percepts evoked with an intracortical 96-channel microelectrode array inserted in human occipital cortex. *Journal of Clinical Investigation*, 131(23), e151331.
- McCreery, D., Pikov, V., & Troyk, P. R. (2010). Neuronal loss due to prolonged controlled-current stimulation with chronically implanted microelectrodes in the cat cerebral cortex. *Journal of Neural Engineering*, 7(3), 036005.
- O'Shea, D. J., & Shenoy, K. V. (2018). ERAASR: An algorithm for removing electrical stimulation artifacts from multielectrode array recordings. *Journal of Neural Engineering*, 15(2), 026020 ([`djoshea/eraasr`](https://github.com/djoshea/eraasr)).

Released under the [MIT License](LICENSE). The real macaque ICMS validation tensor (`exampleDataTensor.mat`, downloaded at runtime and not redistributed in Git) is from O'Shea & Shenoy (2018).
