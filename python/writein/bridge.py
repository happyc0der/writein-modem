"""Cross-platform ctypes ABI bridge to the CUDA/C++ writein_core shared library.

Every constant, enum, struct field, padding byte, and function signature in this
module matches ``include/writein/types.hpp`` and ``include/writein/c_api.h``
byte-for-byte on both Windows x64 (MSVC + CUDA) and Linux x64 (GCC + CUDA).

Zero Python executes inside the real-time < 2.0 ms closed-loop tick; Python only
orchestrates offline benchmarks, real-dataset replay, fault sweeps, and plots.
"""

from __future__ import annotations

import ctypes
from ctypes import (
    CDLL,
    POINTER,
    Structure,
    byref,
    c_char,
    c_double,
    c_float,
    c_int16,
    c_int32,
    c_uint32,
    c_uint64,
    c_void_p,
)
from enum import IntEnum, IntFlag
import glob
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Frozen Array & Timing Constants (mirrors enum in include/writein/types.hpp)
# ---------------------------------------------------------------------------
WI_N_CHANNELS: int = 1024
WI_GRID_W: int = 32
WI_GRID_H: int = 32
WI_SAMPLE_RATE_HZ: int = 20000
WI_SAMPLES_PER_TICK: int = 10
WI_TICK_US: int = 500
WI_TDM_PERIOD_TICKS: int = 20
WI_N_MODES: int = 64
WI_MODE_W: int = 8
WI_MODE_H: int = 8
WI_N_STIM_ACTIVE: int = 128
WI_N_HEAT_ZONES: int = 16
WI_HEAT_W: int = 4
WI_HEAT_H: int = 4
WI_ABI_VERSION: int = 3
WI_N_NEURONS: int = 16384  # Compile-time default; call get_compiled_n_neurons() for the loaded library
WI_N_EXCITATORY: int = 13107
WI_N_INHIBITORY: int = 3277
WI_SYNAPSES_PER_NEURON: int = 128
WI_PHOSPHENE_W: int = 32
WI_PHOSPHENE_H: int = 32
WI_TEMPLATE_TAPS: int = 16
WI_CAUSAL_ERAASR_LEN: int = 60
WI_MPC_HORIZON: int = 10
WI_CBF_MAX_CONSTR: int = 17

WI_TICK_S: float = WI_TICK_US * 1e-6


# ---------------------------------------------------------------------------
# Enums & Bitmasks (mirrors wi_coating_t, wi_control_mode_t, wi_safety_flag_t)
# ---------------------------------------------------------------------------
class Coating(IntEnum):
    SIROF_IROX = 0  # Water window [-0.6 V, +0.8 V] vs Ag/AgCl
    PEDOT_PSS = 1   # Water window [-0.9 V, +0.6 V] vs Ag/AgCl


class ControlMode(IntEnum):
    OPEN_LOOP = 0
    STATIC_CLAMP = 1
    UNSHIELDED_MPC = 2
    SHIELDED_CBF = 3
    SIMPLE_RATE_CLAMP = 4


WI_MODE_OPEN_LOOP: int = int(ControlMode.OPEN_LOOP)
WI_MODE_STATIC_CLAMP: int = int(ControlMode.STATIC_CLAMP)
WI_MODE_UNSHIELDED_MPC: int = int(ControlMode.UNSHIELDED_MPC)
WI_MODE_SHIELDED_CBF: int = int(ControlMode.SHIELDED_CBF)
WI_MODE_SIMPLE_RATE_CLAMP: int = int(ControlMode.SIMPLE_RATE_CLAMP)


class SafetyFlag(IntFlag):
    OK = 0
    CHARGE_CLAMP = 1 << 0
    WATER_WINDOW = 1 << 1
    COMPLIANCE_RAIL = 1 << 2
    DC_LEAK_GUARD = 1 << 3
    THERMAL_CAP = 1 << 4
    RETURN_CURRENT = 1 << 5
    CBF_SEIZURE = 1 << 6
    QP_SHRINK_FALLBK = 1 << 7
    DEADMAN_WATCHDOG = 1 << 8
    CBF_ZONE_CLAMP = 1 << 9
    NONFINITE_FAULT = 1 << 10


WI_SAFE_CBF_ZONE_CLAMP: int = int(SafetyFlag.CBF_ZONE_CLAMP)
WI_SAFE_NONFINITE_FAULT: int = int(SafetyFlag.NONFINITE_FAULT)


def decode_safety_flags(mask: int) -> list[str]:
    """Return human-readable names of active safety intervention flags."""
    if mask == 0:
        return ["OK"]
    names: list[str] = []
    for flag in SafetyFlag:
        if flag != SafetyFlag.OK and (mask & int(flag)):
            names.append(flag.name or str(int(flag)))
    return names


# ---------------------------------------------------------------------------
# Exact POD Structs (mirrors include/writein/types.hpp byte-for-byte)
# NOTE: Do NOT set _pack_ = 1; native C ABI alignment is required so that
# double host_wall_ms aligns on an 8-byte boundary (offset 16 in telemetry).
# ---------------------------------------------------------------------------
class FaultConfig(Structure):
    """Mirrors ``wi_fault_config_t`` (52 bytes)."""

    _fields_ = [
        ("exc_gain_scale", c_float),
        ("gaba_scale", c_float),
        ("impedance_scale", c_float),
        ("retracted_thread_id", c_int32),
        ("shorted_channel_a", c_int32),
        ("shorted_channel_b", c_int32),
        ("packet_drop_prob", c_float),
        ("force_watchdog_trip", c_int32),
        ("drift_rate_um_per_s", c_float),
        ("noise_scale", c_float),
        ("asic_power_scale", c_float),
        ("focal_exc_gain_scale", c_float),
        ("focal_zone_id", c_int32),
    ]

    @classmethod
    def nominal(cls) -> "FaultConfig":
        return cls(
            exc_gain_scale=1.0,
            gaba_scale=1.0,
            impedance_scale=1.0,
            retracted_thread_id=-1,
            shorted_channel_a=-1,
            shorted_channel_b=-1,
            packet_drop_prob=0.0,
            force_watchdog_trip=0,
            drift_rate_um_per_s=0.0,
            noise_scale=1.0,
            asic_power_scale=1.0,
            focal_exc_gain_scale=1.0,
            focal_zone_id=-1,
        )


class SafetyConfig(Structure):
    """Mirrors ``wi_safety_config_t`` (64 bytes)."""

    _fields_ = [
        ("coating", c_int32),  # wi_coating_t
        ("pulse_width_us", c_float),
        ("max_charge_nC", c_float),
        ("max_current_uA", c_float),
        ("e_mc_min_V", c_float),
        ("e_ma_max_V", c_float),
        ("compliance_rail_V", c_float),
        ("max_dc_leak_nA", c_float),
        ("max_delta_temp_C", c_float),
        ("max_return_current_uA", c_float),
        ("cbf_alpha", c_float),
        ("cbf_rate_ceiling_Hz", c_float),
        ("cbf_sync_ceiling", c_float),
        ("cbf_sigma_max_ceiling", c_float),
        ("cbf_issf_margin", c_float),
        ("watchdog_deadline_ms", c_float),
    ]

    @classmethod
    def clinical_default(cls, coating: Coating = Coating.SIROF_IROX) -> "SafetyConfig":
        if coating == Coating.PEDOT_PSS:
            e_mc, e_ma = -0.9, 0.6
        else:
            e_mc, e_ma = -0.6, 0.8
        return cls(
            coating=int(coating),
            pulse_width_us=100.0,
            max_charge_nC=4.0,
            max_current_uA=40.0,
            e_mc_min_V=e_mc,
            e_ma_max_V=e_ma,
            compliance_rail_V=4.0,
            max_dc_leak_nA=5.0,
            max_delta_temp_C=1.0,
            max_return_current_uA=600.0,
            cbf_alpha=0.45,
            cbf_rate_ceiling_Hz=38.0,
            cbf_sync_ceiling=0.55,
            cbf_sigma_max_ceiling=1.08,
            cbf_issf_margin=0.50,
            watchdog_deadline_ms=1.80,
        )


class EngineConfig(Structure):
    """Mirrors ``wi_engine_config_t`` (148 bytes)."""

    _fields_ = [
        ("seed", c_uint32),
        ("mode", c_int32),  # wi_control_mode_t
        ("tdm_period_ticks", c_int32),
        ("rls_forgetting", c_float),
        ("mpc_q_weight", c_float),
        ("mpc_r_weight", c_float),
        ("mpc_smooth_weight", c_float),
        ("mpc_iters", c_int32),
        ("safety", SafetyConfig),
        ("faults", FaultConfig),
    ]

    @classmethod
    def default(
        cls,
        mode: ControlMode = ControlMode.SHIELDED_CBF,
        seed: int = 20261215,
    ) -> "EngineConfig":
        return cls(
            seed=int(seed),
            mode=int(mode),
            tdm_period_ticks=WI_TDM_PERIOD_TICKS,
            rls_forgetting=0.985,
            mpc_q_weight=1.0,
            mpc_r_weight=0.0005,
            mpc_smooth_weight=0.0005,
            mpc_iters=10,
            safety=SafetyConfig.clinical_default(),
            faults=FaultConfig.nominal(),
        )


class TickTelemetry(Structure):
    """Mirrors ``wi_tick_telemetry_t`` (120 bytes on 64-bit Windows/Linux)."""

    _fields_ = [
        ("tick_idx", c_uint64),
        ("is_zap_slot", c_int32),
        ("host_wall_ms", c_double),
        ("gpu_compute_ms", c_float),
        ("total_latency_ms", c_float),
        ("safety_flags", c_uint32),
        ("max_charge_nC", c_float),
        ("max_abs_vpol_V", c_float),
        ("max_abs_vrail_V", c_float),
        ("max_dc_leak_nA", c_float),
        ("max_delta_temp_C", c_float),
        ("net_return_current_uA", c_float),
        ("sigma_max_At", c_float),
        ("pop_rate_Hz", c_float),
        ("lfp_sync_index", c_float),
        ("mean_stim_uA", c_float),
        ("cbf_mod_norm", c_float),
        ("oracle_exc_rate_Hz", c_float),
        ("oracle_sync_index", c_float),
        ("oracle_seizure_active", c_int32),
        ("oracle_electrochem_viol", c_int32),
        ("oracle_phosphene_mse", c_float),
        ("oracle_peak_mode_rate_Hz", c_float),
        ("oracle_focal_seizure_active", c_int32),
        ("s3_est_vpol_V", c_float),
        ("s3_est_temp_C", c_float),
        ("qp_iters_used", c_int32),
    ]

    def to_dict(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name, _ in self._fields_}


class Stage1Bench(Structure):
    """Mirrors ``wi_stage1_bench_t`` (48 bytes)."""

    _fields_ = [
        ("n_channels", c_int32),
        ("n_ticks", c_int32),
        ("p50_ms", c_double),
        ("p99_ms", c_double),
        ("p999_ms", c_double),
        ("max_ms", c_double),
        ("artifact_rejection_dB", c_float),
        ("total_spikes_detected", c_float),
    ]

    def to_dict(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name, _ in self._fields_}


class PortabilityProfile(Structure):
    """Mirrors ``wi_portability_profile_t`` (296 bytes on 64-bit Windows/Linux)."""

    _fields_ = [
        ("n_neurons", c_int32),
        ("sync_mode_used", c_int32),
        ("hot_loop_heap_allocs", c_int32),
        ("sm_major", c_int32),
        ("sm_minor", c_int32),
        ("gpu_name", c_char * 128),
        ("plant_gpu_ms", c_double),
        ("stage1_gpu_ms", c_double),
        ("stage2_gpu_ms", c_double),
        ("stage3_gpu_ms", c_double),
        ("controller_graph_gpu_ms", c_double),
        ("device_loop_per_tick_ms", c_double),
        ("stage1_sram_bytes", c_uint32),
        ("stage2_sram_bytes", c_uint32),
        ("stage3_sram_bytes", c_uint32),
        ("total_controller_sram_bytes", c_uint32),
        ("stage3_cpu_single_core_p50_us", c_double),
        ("stage3_cpu_single_core_p999_us", c_double),
        ("stage3_cpu_single_core_max_us", c_double),
        ("stage3_cpu_max_constraint_viol", c_float),
        ("host_io_h2d_d2h_ms", c_double),
        ("stage3_active_qp_gpu_ms", c_double),
        ("stage1_working_sram_bytes", c_uint32),
        ("stage2_working_sram_bytes", c_uint32),
        ("stage3_working_sram_bytes", c_uint32),
        ("stage3_cpu_fallback_count", c_int32),
        ("stage3_cpu_full_5layer_p50_us", c_double),
        ("stage3_cpu_full_5layer_p999_us", c_double),
    ]

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for name, _ in self._fields_:
            val = getattr(self, name)
            if name == "gpu_name" and isinstance(val, (bytes, bytearray)):
                out[name] = val.decode("utf-8", errors="replace")
            else:
                out[name] = val
        return out


# ---------------------------------------------------------------------------
# Compile-time-equivalent ABI layout verification (fails loudly on mismatch)
# ---------------------------------------------------------------------------
def _verify_abi_layout() -> None:
    assert ctypes.sizeof(FaultConfig) == 52, f"FaultConfig size={ctypes.sizeof(FaultConfig)} != 52"
    assert ctypes.sizeof(SafetyConfig) == 64, f"SafetyConfig size={ctypes.sizeof(SafetyConfig)} != 64"
    assert ctypes.sizeof(EngineConfig) == 148, f"EngineConfig size={ctypes.sizeof(EngineConfig)} != 148"
    assert EngineConfig.safety.offset == 32, f"EngineConfig.safety offset={EngineConfig.safety.offset} != 32"
    assert EngineConfig.faults.offset == 96, f"EngineConfig.faults offset={EngineConfig.faults.offset} != 96"
    assert ctypes.sizeof(TickTelemetry) == 120, f"TickTelemetry size={ctypes.sizeof(TickTelemetry)} != 120"
    assert TickTelemetry.is_zap_slot.offset == 8
    assert TickTelemetry.host_wall_ms.offset == 16
    assert TickTelemetry.gpu_compute_ms.offset == 24
    assert TickTelemetry.safety_flags.offset == 32
    assert TickTelemetry.oracle_exc_rate_Hz.offset == 80
    assert TickTelemetry.oracle_seizure_active.offset == 88
    assert TickTelemetry.oracle_phosphene_mse.offset == 96
    assert TickTelemetry.oracle_peak_mode_rate_Hz.offset == 100
    assert TickTelemetry.qp_iters_used.offset == 116
    assert ctypes.sizeof(Stage1Bench) == 48, f"Stage1Bench size={ctypes.sizeof(Stage1Bench)} != 48"
    assert Stage1Bench.p50_ms.offset == 8
    assert Stage1Bench.artifact_rejection_dB.offset == 40
    assert ctypes.sizeof(PortabilityProfile) == 296, (
        f"PortabilityProfile size={ctypes.sizeof(PortabilityProfile)} != 296"
    )
    assert PortabilityProfile.gpu_name.offset == 20
    assert PortabilityProfile.plant_gpu_ms.offset == 152
    assert PortabilityProfile.stage1_sram_bytes.offset == 200
    assert PortabilityProfile.stage3_cpu_single_core_p50_us.offset == 216
    assert PortabilityProfile.stage3_cpu_max_constraint_viol.offset == 240
    assert PortabilityProfile.host_io_h2d_d2h_ms.offset == 248
    assert PortabilityProfile.stage1_working_sram_bytes.offset == 264
    assert PortabilityProfile.stage3_cpu_fallback_count.offset == 276
    assert PortabilityProfile.stage3_cpu_full_5layer_p50_us.offset == 280


_verify_abi_layout()

# NumPy structured dtype matching TickTelemetry byte-for-byte for zero-overhead telemetry analysis
_CTYPE_TO_NP: dict[Any, Any] = {
    c_uint64: np.uint64,
    c_uint32: np.uint32,
    c_int32: np.int32,
    c_float: np.float32,
    c_double: np.float64,
}

TICK_TELEMETRY_DTYPE = np.dtype(
    {
        "names": [name for name, _ in TickTelemetry._fields_],
        "formats": [_CTYPE_TO_NP[ctype] for _, ctype in TickTelemetry._fields_],
        "offsets": [getattr(TickTelemetry, name).offset for name, _ in TickTelemetry._fields_],
        "itemsize": ctypes.sizeof(TickTelemetry),
    }
)


# ---------------------------------------------------------------------------
# Cross-platform shared library loader & symbol binder
# ---------------------------------------------------------------------------
_DLL_DIR_HANDLES: list[Any] = []
_CACHED_LIB: CDLL | None = None
_CACHED_LIB_PATH: Path | None = None


def _register_windows_dll_dirs(lib_path: Path) -> None:
    """Register CUDA and build directories on Windows (Python 3.8+ DLL search rules)."""
    if os.name != "nt" or not hasattr(os, "add_dll_directory"):
        return
    candidates: list[Path] = [lib_path.parent]
    cuda_path = os.environ.get("CUDA_PATH")
    if cuda_path:
        candidates.append(Path(cuda_path) / "bin")
    for p in sorted(
        glob.glob(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v*\bin"),
        reverse=True,
    ):
        candidates.append(Path(p))
    seen: set[str] = set()
    for d in candidates:
        key = str(d.resolve()) if d.exists() else ""
        if key and key not in seen:
            seen.add(key)
            try:
                _DLL_DIR_HANDLES.append(os.add_dll_directory(key))
            except OSError:
                pass


def find_library(lib_path: str | Path | None = None) -> Path:
    """Locate ``writein_core.dll`` (Windows) or ``libwritein_core.so`` (Linux/Colab)."""
    if lib_path is not None:
        p = Path(lib_path).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Explicit writein_core library not found: {p}")
        return p

    env_path = os.environ.get("WRITEIN_LIB_PATH")
    if env_path:
        p = Path(env_path).expanduser().resolve()
        if p.is_file():
            return p

    repo_root = Path(__file__).resolve().parents[2]
    search_roots = [repo_root, Path.cwd()]

    if sys.platform.startswith("win"):
        rel_candidates = [
            "build/bin/writein_core.dll",
            "build/bin/Release/writein_core.dll",
            "build/bin/RelWithDebInfo/writein_core.dll",
            "build/bin/Debug/writein_core.dll",
            "build/Release/writein_core.dll",
            "build/writein_core.dll",
            "writein_core.dll",
        ]
    elif sys.platform == "darwin":
        rel_candidates = [
            "build/lib/libwritein_core.dylib",
            "build/libwritein_core.dylib",
        ]
    else:
        rel_candidates = [
            "build/lib/libwritein_core.so",
            "build/lib64/libwritein_core.so",
            "build/bin/libwritein_core.so",
            "build/libwritein_core.so",
            "libwritein_core.so",
        ]

    tried: list[str] = []
    for root in search_roots:
        for rel in rel_candidates:
            cand = (root / rel).resolve()
            tried.append(str(cand))
            if cand.is_file():
                return cand

    raise FileNotFoundError(
        "Could not locate compiled writein_core shared library.\n"
        "Build it first with CMake (e.g. `cmake -B build && cmake --build build --config Release`) "
        "or set WRITEIN_LIB_PATH.\n"
        "Searched paths:\n  - " + "\n  - ".join(dict.fromkeys(tried))
    )


def _bind_c_api(lib: CDLL) -> CDLL:
    """Attach exact ctypes argtypes and restypes matching include/writein/c_api.h."""
    # ABI and compile-time configuration queries
    lib.wi_get_abi_version.argtypes = []
    lib.wi_get_abi_version.restype = c_int32

    lib.wi_get_compiled_n_neurons.argtypes = []
    lib.wi_get_compiled_n_neurons.restype = c_int32

    abi_version = int(lib.wi_get_abi_version())
    if abi_version != WI_ABI_VERSION:
        raise RuntimeError(
            f"writein_core ABI version mismatch: loaded library reports ABI v{abi_version}, "
            f"expected ABI v{WI_ABI_VERSION}. Rebuild writein_core."
        )

    # Optional synchronization mode selector (call before wi_create)
    lib.wi_set_sync_mode.argtypes = [c_int32]
    lib.wi_set_sync_mode.restype = None

    # Lifecycle
    lib.wi_default_config.argtypes = [POINTER(EngineConfig), c_int32, c_uint32]
    lib.wi_default_config.restype = None

    lib.wi_create.argtypes = [POINTER(EngineConfig)]
    lib.wi_create.restype = c_void_p

    lib.wi_destroy.argtypes = [c_void_p]
    lib.wi_destroy.restype = None

    lib.wi_reset.argtypes = [c_void_p, c_uint32]
    lib.wi_reset.restype = None

    # Live runtime target & fault controls
    lib.wi_set_target_pattern.argtypes = [c_void_p, POINTER(c_float)]
    lib.wi_set_target_pattern.restype = None

    lib.wi_set_target_phosphene.argtypes = [c_void_p, POINTER(c_float)]
    lib.wi_set_target_phosphene.restype = None

    lib.wi_update_faults.argtypes = [c_void_p, POINTER(FaultConfig)]
    lib.wi_update_faults.restype = None

    lib.wi_set_control_mode.argtypes = [c_void_p, c_int32]
    lib.wi_set_control_mode.restype = None

    lib.wi_set_safety_margin.argtypes = [c_void_p, c_float, c_float]
    lib.wi_set_safety_margin.restype = None

    lib.wi_set_enable_host_io_sim.argtypes = [c_void_p, c_int32]
    lib.wi_set_enable_host_io_sim.restype = None

    lib.wi_set_open_loop_gain.argtypes = [c_void_p, c_float]
    lib.wi_set_open_loop_gain.restype = None

    # Closed-loop stepping
    lib.wi_step_tick.argtypes = [c_void_p, POINTER(TickTelemetry)]
    lib.wi_step_tick.restype = c_int32

    lib.wi_run_ticks.argtypes = [c_void_p, c_int32, POINTER(TickTelemetry)]
    lib.wi_run_ticks.restype = c_int32

    # Snapshot readouts
    lib.wi_get_phosphene_image.argtypes = [c_void_p, POINTER(c_float)]
    lib.wi_get_phosphene_image.restype = None

    lib.wi_get_oracle_mode_rates.argtypes = [c_void_p, POINTER(c_float)]
    lib.wi_get_oracle_mode_rates.restype = None

    lib.wi_get_demixed_mode_rates.argtypes = [c_void_p, POINTER(c_float)]
    lib.wi_get_demixed_mode_rates.restype = None

    lib.wi_get_last_raw_frame.argtypes = [c_void_p, POINTER(c_int16)]
    lib.wi_get_last_raw_frame.restype = None

    lib.wi_get_last_clean_frame.argtypes = [c_void_p, POINTER(c_float)]
    lib.wi_get_last_clean_frame.restype = None

    lib.wi_get_last_stim_cmd.argtypes = [c_void_p, POINTER(c_float)]
    lib.wi_get_last_stim_cmd.restype = None

    lib.wi_get_heat_map.argtypes = [c_void_p, POINTER(c_float)]
    lib.wi_get_heat_map.restype = None

    # Standalone Stage-1 real-dataset replay
    lib.wi_replay_stage1_raw.argtypes = [
        POINTER(c_int16),
        POINTER(c_int32),
        c_int32,
        POINTER(c_float),
        POINTER(c_float),
        POINTER(Stage1Bench),
    ]
    lib.wi_replay_stage1_raw.restype = c_int32

    lib.wi_replay_stage1_raw_ex.argtypes = [
        POINTER(c_int16),
        POINTER(c_int32),
        c_int32,
        c_int32,
        c_int32,
        POINTER(c_float),
        POINTER(c_float),
        POINTER(Stage1Bench),
    ]
    lib.wi_replay_stage1_raw_ex.restype = c_int32

    # Hardware portability & embedded feasibility profiler
    lib.wi_measure_portability_profile.argtypes = [
        c_void_p,
        c_int32,
        POINTER(PortabilityProfile),
    ]
    lib.wi_measure_portability_profile.restype = c_int32
    return lib


def load_library(lib_path: str | Path | None = None) -> CDLL:
    """Load and bind the writein_core shared library (cached per resolved path)."""
    global _CACHED_LIB, _CACHED_LIB_PATH
    resolved = find_library(lib_path)
    if _CACHED_LIB is not None and _CACHED_LIB_PATH == resolved:
        return _CACHED_LIB

    _register_windows_dll_dirs(resolved)
    lib = CDLL(str(resolved))
    _bind_c_api(lib)
    _CACHED_LIB = lib
    _CACHED_LIB_PATH = resolved
    return lib


def get_abi_version(lib_path: str | Path | None = None) -> int:
    """Return the C ABI version reported by the loaded ``writein_core`` library."""
    lib = load_library(lib_path)
    return int(lib.wi_get_abi_version())


def get_compiled_n_neurons(lib_path: str | Path | None = None) -> int:
    """Return the compiled ``WI_N_NEURONS`` count of the loaded ``writein_core`` library."""
    lib = load_library(lib_path)
    return int(lib.wi_get_compiled_n_neurons())


def set_sync_mode(
    sync_mode: int | str,
    lib_path: str | Path | None = None,
) -> None:
    """Configure CUDA host synchronization mode before creating an engine.

    Accepts ``-1``/``"auto"``, ``0``/``"spin"``, ``1``/``"yield"``, or ``2``/``"blocking"``.
    """
    mode_map = {"auto": -1, "spin": 0, "yield": 1, "blocking": 2}
    if isinstance(sync_mode, str):
        key = sync_mode.strip().lower()
        if key not in mode_map:
            raise ValueError(f"Unknown sync_mode {sync_mode!r}; expected auto|spin|yield|blocking or -1..2")
        code = mode_map[key]
    else:
        code = int(sync_mode)
    lib = load_library(lib_path)
    lib.wi_set_sync_mode(c_int32(code))


def get_default_config(
    mode: ControlMode = ControlMode.SHIELDED_CBF,
    seed: int = 20261215,
    lib_path: str | Path | None = None,
) -> EngineConfig:
    """Query C ABI ``wi_default_config`` to obtain the authoritative default config."""
    lib = load_library(lib_path)
    cfg = EngineConfig()
    lib.wi_default_config(byref(cfg), int(mode), int(seed))
    return cfg


# ---------------------------------------------------------------------------
# High-Level Safe Python Wrapper over wi_engine_handle_t
# ---------------------------------------------------------------------------
class WriteInEngine:
    """RAII context-managed wrapper around ``wi_engine_handle_t``."""

    def __init__(
        self,
        config: EngineConfig | None = None,
        mode: ControlMode = ControlMode.SHIELDED_CBF,
        seed: int = 20261215,
        lib_path: str | Path | None = None,
    ) -> None:
        self._lib = load_library(lib_path)
        if config is None:
            cfg = EngineConfig()
            self._lib.wi_default_config(byref(cfg), int(mode), int(seed))
        else:
            cfg = config
        self._cfg = cfg
        self._handle: int | None = self._lib.wi_create(byref(self._cfg))
        if not self._handle:
            raise RuntimeError("wi_create returned NULL (CUDA init or allocation failed)")

    @property
    def handle(self) -> int:
        if not self._handle:
            raise RuntimeError("WriteInEngine handle has already been destroyed")
        return self._handle

    def get_compiled_n_neurons(self) -> int:
        """Return the compiled ``WI_N_NEURONS`` count of this engine's ``writein_core`` binary."""
        return int(self._lib.wi_get_compiled_n_neurons())

    def close(self) -> None:
        if self._handle:
            self._lib.wi_destroy(self._handle)
            self._handle = None

    def __enter__(self) -> "WriteInEngine":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def reset(self, seed: int) -> None:
        self._lib.wi_reset(self.handle, int(seed))

    def set_target_pattern(self, target_modes_64: np.ndarray) -> None:
        arr = np.ascontiguousarray(target_modes_64, dtype=np.float32).reshape(-1)
        if arr.size != WI_N_MODES:
            raise ValueError(f"Expected {WI_N_MODES} mode targets, got shape {target_modes_64.shape}")
        self._lib.wi_set_target_pattern(self.handle, arr.ctypes.data_as(POINTER(c_float)))

    def set_target_phosphene(self, target_32x32: np.ndarray) -> None:
        arr = np.ascontiguousarray(target_32x32, dtype=np.float32).reshape(-1)
        if arr.size != WI_PHOSPHENE_W * WI_PHOSPHENE_H:
            raise ValueError(
                f"Expected {WI_PHOSPHENE_W}x{WI_PHOSPHENE_H} phosphene target, got shape {target_32x32.shape}"
            )
        self._lib.wi_set_target_phosphene(self.handle, arr.ctypes.data_as(POINTER(c_float)))

    def update_faults(self, faults: FaultConfig) -> None:
        self._lib.wi_update_faults(self.handle, byref(faults))

    def set_control_mode(self, mode: ControlMode | int) -> None:
        self._lib.wi_set_control_mode(self.handle, int(mode))

    def set_safety_margin(self, cbf_rate_ceiling_Hz: float, cbf_issf_margin: float) -> None:
        self._lib.wi_set_safety_margin(self.handle, float(cbf_rate_ceiling_Hz), float(cbf_issf_margin))

    def set_enable_host_io_sim(self, enable: bool) -> None:
        self._lib.wi_set_enable_host_io_sim(self.handle, 1 if enable else 0)

    def set_open_loop_gain(self, peak_uA: float) -> None:
        self._lib.wi_set_open_loop_gain(self.handle, float(peak_uA))

    def step_tick(self) -> TickTelemetry:
        tel = TickTelemetry()
        rc = self._lib.wi_step_tick(self.handle, byref(tel))
        if rc != 0:
            raise RuntimeError(f"wi_step_tick failed with error code {rc}")
        return tel

    def run_ticks(self, n_ticks: int, record: bool = True) -> np.ndarray | None:
        """Run ``n_ticks`` closed-loop ticks tightly inside C++/CUDA.

        When ``record=True``, returns a 1D NumPy structured array of dtype
        ``TICK_TELEMETRY_DTYPE`` with length ``n_ticks``.
        """
        n = int(n_ticks)
        if n <= 0:
            return np.empty(0, dtype=TICK_TELEMETRY_DTYPE) if record else None
        if record:
            buf = (TickTelemetry * n)()
            rc = self._lib.wi_run_ticks(self.handle, n, buf)
            if rc != 0:
                raise RuntimeError(f"wi_run_ticks({n}) failed with error code {rc}")
            return np.frombuffer(buf, dtype=TICK_TELEMETRY_DTYPE).copy()
        rc = self._lib.wi_run_ticks(self.handle, n, None)
        if rc != 0:
            raise RuntimeError(f"wi_run_ticks({n}) failed with error code {rc}")
        return None

    def get_phosphene_image(self) -> np.ndarray:
        out = np.empty((WI_PHOSPHENE_H, WI_PHOSPHENE_W), dtype=np.float32)
        self._lib.wi_get_phosphene_image(self.handle, out.ctypes.data_as(POINTER(c_float)))
        return out

    def get_oracle_mode_rates(self) -> np.ndarray:
        out = np.empty(WI_N_MODES, dtype=np.float32)
        self._lib.wi_get_oracle_mode_rates(self.handle, out.ctypes.data_as(POINTER(c_float)))
        return out

    def get_demixed_mode_rates(self) -> np.ndarray:
        out = np.empty(WI_N_MODES, dtype=np.float32)
        self._lib.wi_get_demixed_mode_rates(self.handle, out.ctypes.data_as(POINTER(c_float)))
        return out

    def get_last_raw_frame(self) -> np.ndarray:
        out = np.empty((WI_SAMPLES_PER_TICK, WI_N_CHANNELS), dtype=np.int16)
        self._lib.wi_get_last_raw_frame(self.handle, out.ctypes.data_as(POINTER(c_int16)))
        return out

    def get_last_clean_frame(self) -> np.ndarray:
        out = np.empty((WI_SAMPLES_PER_TICK, WI_N_CHANNELS), dtype=np.float32)
        self._lib.wi_get_last_clean_frame(self.handle, out.ctypes.data_as(POINTER(c_float)))
        return out

    def get_last_stim_cmd(self) -> np.ndarray:
        out = np.empty(WI_N_STIM_ACTIVE, dtype=np.float32)
        self._lib.wi_get_last_stim_cmd(self.handle, out.ctypes.data_as(POINTER(c_float)))
        return out

    def get_heat_map(self) -> np.ndarray:
        out = np.empty((WI_HEAT_H, WI_HEAT_W), dtype=np.float32)
        self._lib.wi_get_heat_map(self.handle, out.ctypes.data_as(POINTER(c_float)))
        return out

    @staticmethod
    def set_sync_mode(
        sync_mode: int | str,
        lib_path: str | Path | None = None,
    ) -> None:
        """Set CUDA host synchronization mode (call before instantiating WriteInEngine)."""
        set_sync_mode(sync_mode, lib_path=lib_path)

    def measure_portability_profile(self, profile_ticks: int = 1000) -> PortabilityProfile:
        """Run ``wi_measure_portability_profile`` and return the 296-byte hardware audit struct."""
        prof = PortabilityProfile()
        rc = self._lib.wi_measure_portability_profile(
            self.handle,
            c_int32(int(profile_ticks)),
            byref(prof),
        )
        if rc != 0:
            raise RuntimeError(f"wi_measure_portability_profile({profile_ticks}) failed with error code {rc}")
        return prof


# ---------------------------------------------------------------------------
# Standalone Stage-1 Real-Dataset Replay Wrapper
# ---------------------------------------------------------------------------
def replay_stage1_raw(
    raw_frames: np.ndarray,
    stim_mask: np.ndarray,
    *,
    enable_blanking: bool = True,
    return_clean: bool = False,
    return_spikes: bool = False,
    lib_path: str | Path | None = None,
) -> tuple[Stage1Bench, np.ndarray | None, np.ndarray | None]:
    """Run ``wi_replay_stage1_raw_ex`` on a (n_ticks*10, n_channels) int16 recording.

    Supports native multi-channel arrays (e.g. 24-channel macaque recordings without channel
    tiling) and 1,024-channel arrays, plus ``enable_blanking=False`` for subtraction-only ablations.
    """
    raw = np.ascontiguousarray(raw_frames, dtype=np.int16)
    mask = np.ascontiguousarray(stim_mask, dtype=np.int32).reshape(-1)
    n_ticks = int(mask.size)
    if raw.ndim != 2 or raw.shape[0] != n_ticks * WI_SAMPLES_PER_TICK or not (1 <= raw.shape[1] <= WI_N_CHANNELS):
        raise ValueError(
            f"raw_frames shape {raw.shape} must match (n_ticks*10, 1..{WI_N_CHANNELS})"
        )
    n_channels = int(raw.shape[1])

    clean_arr: np.ndarray | None = None
    clean_ptr = None
    if return_clean:
        clean_arr = np.empty((n_ticks * WI_SAMPLES_PER_TICK, n_channels), dtype=np.float32)
        clean_ptr = clean_arr.ctypes.data_as(POINTER(c_float))

    spikes_arr: np.ndarray | None = None
    spikes_ptr = None
    if return_spikes:
        spikes_arr = np.empty((n_ticks, n_channels), dtype=np.float32)
        spikes_ptr = spikes_arr.ctypes.data_as(POINTER(c_float))

    lib = load_library(lib_path)
    bench = Stage1Bench()
    rc = lib.wi_replay_stage1_raw_ex(
        raw.ctypes.data_as(POINTER(c_int16)),
        mask.ctypes.data_as(POINTER(c_int32)),
        c_int32(n_channels),
        c_int32(n_ticks),
        c_int32(1 if enable_blanking else 0),
        clean_ptr,
        spikes_ptr,
        byref(bench),
    )
    if rc != 0:
        raise RuntimeError(f"wi_replay_stage1_raw_ex failed with error code {rc}")
    return bench, clean_arr, spikes_arr
