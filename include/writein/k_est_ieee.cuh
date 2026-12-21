#pragma once
// Shared strict IEEE-754 helpers for Stage 3, late-deadline rollback watchdog,
// and the single-CPU-core reference model.
// - No device expf/powf: uses __fdiv_rn under __CUDA_ARCH__ and IEEE-754 / on host.
// - Safe under huge finite inputs and propagates NaN/Inf cleanly for fail-closed handling.

#include <cmath>
#include <cstdint>
#include <limits>

namespace writein {
namespace detail_ieee {

constexpr float kS3DtSec             = 0.0005f;
constexpr float kThermistorMarginC   = 0.02f;   // Applied ONLY when evaluating Layer-4 thermal throttle (not fed into state)
constexpr float kThermInnovClampC    = 0.15f;   // Causal innovation clamp on thermistor residual (deg C)
constexpr float kThermEwmaGain       = 0.15f;   // EWMA innovation gain (replaces peak-hold max-ratchet)
constexpr float kSigmaPrevEwmaKeep   = 0.70f;   // Zap EWMA persistence for d_sigma_prev
constexpr float kSigmaPrevEwmaGain   = 0.30f;   // Zap EWMA innovation weight for d_sigma_prev
constexpr float kSigmaPrevPassiveDec = 0.995f;  // Gentle decay on passive listen / rollback ticks
constexpr float kZoneRearmZapStep    = 0.34f;   // ~3-Zap smooth ramp from 0.0 -> 1.0 after zone clamp clears
constexpr float kZoneRearmMax        = 1.0f;

#ifdef __CUDA_ARCH__
__device__ __forceinline__ bool is_finite_f32_ieee(float v) {
    return ((__float_as_uint(v) & 0x7F800000u) != 0x7F800000u);
}

__device__ __forceinline__ float fdiv_rn_ieee(float a, float b) {
    return __fdiv_rn(a, b);
}

__device__ __forceinline__ float quiet_nan_f32_ieee() {
    return __int_as_float(0x7FC00000);
}
#else
inline bool is_finite_f32_ieee(float v) {
    return std::isfinite(v);
}

inline float fdiv_rn_ieee(float a, float b) {
    return a / b;
}

inline float quiet_nan_f32_ieee() {
    return std::numeric_limits<float>::quiet_NaN();
}
#endif

// Strict IEEE-754 slow extracellular-K+ proxy step.
// Clamps finite r_z_eff into [0, 1e4] to prevent float32 r^4 overflow on huge finite inputs.
// Propagates NaN/Inf cleanly (returns quiet NaN or unclamped non-finite) so callers fail closed
// to d_k_est[tid] = 2.5f + WI_SAFE_NONFINITE_FAULT.
__host__ __device__ __forceinline__ float step_k_est_ieee(
    float k_prev,
    float r0, float r1, float r2, float r3,
    float r_ceil_cfg
) {
    if (!is_finite_f32_ieee(k_prev) || !is_finite_f32_ieee(r_ceil_cfg) ||
        !is_finite_f32_ieee(r0) || !is_finite_f32_ieee(r1) ||
        !is_finite_f32_ieee(r2) || !is_finite_f32_ieee(r3)) {
        return quiet_nan_f32_ieee();
    }
    const float r_mean_z = 0.25f * (r0 + r1 + r2 + r3);
    const float r_max_z  = fmaxf(fmaxf(r0, r1), fmaxf(r2, r3));
    if (r0 < -10.0f || r1 < -10.0f || r2 < -10.0f || r3 < -10.0f) {
        return quiet_nan_f32_ieee();
    }
    float r_z_eff        = 0.50f * r_mean_z + 0.50f * r_max_z;
    if (!is_finite_f32_ieee(r_z_eff)) {
        return quiet_nan_f32_ieee();
    }
    r_z_eff              = fminf(fmaxf(r_z_eff, 0.0f), 1.0e4f);
    const float r_k0     = fmaxf(r_ceil_cfg + 6.0f, 1.0f);
    const float r_norm   = fdiv_rn_ieee(r_z_eff, r_k0);
    const float r2_v     = r_norm * r_norm;
    const float r4_v     = r2_v * r2_v;
    const float j_in     = fdiv_rn_ieee(4.5f * r4_v, 1.0f + r4_v);
    const float j_out    = fdiv_rn_ieee(2.6f * k_prev, 0.25f + k_prev) + fdiv_rn_ieee(k_prev, 1.50f);
    const float k_raw_next = k_prev + kS3DtSec * (j_in - j_out);
    if (!is_finite_f32_ieee(k_raw_next)) {
        return k_raw_next;
    }
    return fminf(fmaxf(k_raw_next, 0.0f), 2.5f);
}

// Physics-floor conservative upward-only EWMA thermistor fusion (replaces peak-hold max-ratchet).
// - Only pulls UPWARD above t_pred (100% immune to stuck-at-0 C or cold-biased thermistor faults).
// - Small positive residuals (<= 0.25 C) use gain 0.15 (rejects Gaussian noise & brief EMI glitches).
// - Large positive jumps (> 0.25 C) use gain 0.50 (sudden +1.5 C ASIC short reaches > 0.95 C in <= 2 ticks).
// - The conservative +kThermistorMarginC (0.02 C) offset is applied ONLY at Layer-4 throttle evaluation.
__host__ __device__ __forceinline__ float fuse_thermistor_ewma_ieee(float t_pred, float t_sense) {
    if (!is_finite_f32_ieee(t_pred) || !is_finite_f32_ieee(t_sense)) {
        return quiet_nan_f32_ieee();
    }
    const float t_base = fmaxf(0.0f, t_pred);
    const float innov  = t_sense - t_base;
    if (innov <= 0.0f) {
        return t_base;
    }
    const float gain   = (innov <= 0.25f) ? kThermEwmaGain : 0.50f;
    const float t_filt = fmaxf(0.0f, t_base + gain * innov);
    return is_finite_f32_ieee(t_filt) ? t_filt : quiet_nan_f32_ieee();
}

// Causal spectral-radius EWMA updates for Stage 3's Layer-5 cliff damper.
__host__ __device__ __forceinline__ float step_sigma_prev_zap_ieee(float sigma_prev, float sigma_max) {
    if (!is_finite_f32_ieee(sigma_prev) || !is_finite_f32_ieee(sigma_max)) {
        return quiet_nan_f32_ieee();
    }
    const float s_next = kSigmaPrevEwmaKeep * sigma_prev + kSigmaPrevEwmaGain * sigma_max;
    return is_finite_f32_ieee(s_next) ? fminf(fmaxf(s_next, 0.0f), 10.0f) : quiet_nan_f32_ieee();
}

__host__ __device__ __forceinline__ float step_sigma_prev_passive_ieee(float sigma_prev) {
    if (!is_finite_f32_ieee(sigma_prev)) {
        return quiet_nan_f32_ieee();
    }
    const float s_next = kSigmaPrevPassiveDec * sigma_prev;
    return is_finite_f32_ieee(s_next) ? fminf(fmaxf(s_next, 0.0f), 10.0f) : quiet_nan_f32_ieee();
}

} // namespace detail_ieee
} // namespace writein
