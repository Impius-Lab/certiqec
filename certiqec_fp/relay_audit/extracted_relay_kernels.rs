//! Monomorphized fixed-point kernel extracts faithfully mirroring upstream
//! `trmue/relay` v0.3.0 (`5eb5b8fc61b2169066962ef90e4a6826024b5565`)
//! `crates/relay_bp/src/bp/min_sum.rs`.
//!
//! Extracted without unsupported cross-width `as` casts so AXIOM v10.0.0
//! `axiom_lift_rust` (`syn 2`) lifts each kernel preserving exact `i8`/`i16`/`i32`
//! signed bit-vector semantics.

/// Defect (a): `min_sum.rs:552, 567-568, 581`
/// Unbounded `+=` column sum across incident check messages BEFORE `bound_magnitudes()`.
pub fn vnu_deg3_accum_i8(prior: i8, c0: i8, c1: i8, c2: i8, max_val: i8) -> i8 {
    let mut acc: i8 = prior;
    acc += c0;
    acc += c1;
    acc += c2;
    if acc < -max_val {
        -max_val
    } else if acc > max_val {
        max_val
    } else {
        acc
    }
}

/// Defect (a2): `min_sum.rs:481-485`
/// Multiply `alpha * min_message` in `N` before dividing by `scale_val`.
pub fn cnu_scale_min_i8(alpha_scaled: i8, min_msg: i8, scale_val: i8) -> i8 {
    let prod: i8 = alpha_scaled * min_msg;
    prod / scale_val
}

/// Defect (b): `min_sum.rs:521-525`
/// Pre-division truncation in `compute_variable_prior`:
/// `(log_prior / scaled_one) * (scaled_one - memory_strength) + (posterior / scaled_one) * memory_strength`
pub fn compute_variable_prior_relay_i16(
    log_prior: i16,
    posterior: i16,
    memory_strength: i16,
    scaled_one: i16,
) -> i16 {
    let prior_component: i16 = (log_prior / scaled_one) * (scaled_one - memory_strength);
    let posterior_component: i16 = (posterior / scaled_one) * memory_strength;
    prior_component + posterior_component
}

/// Defect (c1): `min_sum.rs:80`
/// `set_fixed` computes `max_data_value = 1 << (int_bits - 1)`, yielding `+128` for `int_bits = 8`
/// (`+128 > i8::MAX = 127`), which causes `i8::from_f64(128.0)` at `L138` to return `None`!
pub fn set_fixed_max_val_i32(int_bits: i32) -> i32 {
    1 << (int_bits - 1)
}

/// Defect (c2): `min_sum.rs:388, 400, 495, 501, 654-655`
/// Two's-complement negation / absolute value overflows on `i8::MIN = -128`.
pub fn cnu_abs_i8(msg: i8) -> i8 {
    if msg < 0 {
        -msg
    } else {
        msg
    }
}

/// Defect (c3): `min_sum.rs:650-661`
/// `bound_value_magnitude` computes `max_val.neg()` without guarding `i8::MIN`.
pub fn bound_value_magnitude_i8(value: i8, max_val: i8) -> i8 {
    if value < -max_val {
        -max_val
    } else if value > max_val {
        max_val
    } else {
        value
    }
}

/// Defect (d1): `min_sum.rs:665`
/// `Bit::from((*posterior) <= N::zero())` maps exact zero tie (`posterior == 0`) to bit `1` (error).
pub fn hard_decision_relay_i16(posterior: i16) -> u8 {
    if posterior <= 0 {
        1
    } else {
        0
    }
}

/// Defect (d2) / Issue #45: `min_sum.rs:242, 323`
/// Single-scale integer truncation of negative memory strength `gamma` in `(-0.24, 0.0)`:
/// `from_f64(scale * gamma)` truncates `scale * (gamma_num / 100)` toward zero.
pub fn gamma_single_scale_trunc_i16(gamma_num_pct: i16, scale: i16) -> i16 {
    (gamma_num_pct * scale) / 100
}
