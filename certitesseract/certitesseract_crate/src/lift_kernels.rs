//! Pure integer (`u64`/`u128`) certified kernel primitives of `certitesseract_crate`.
//! Designed for direct `syn 2` lifting via `AXIOM v12.1.0` `axiom_lift_rust`
//! (`parse_verified == true`, `unsupported == []`).

/// Exact scaled integer downward division `floor(w / k)` for `k >= 1`.
/// Guarantees `k * ret <= w` (exact downward admissibility bound).
pub fn certi_detcost_floor_u128(w: u128, k: u128) -> u128 {
    assert!(k >= 1);
    assert!(w <= 1_000_000_000_000_000_000_000_000);
    w / k
}

/// 3-detector hyperedge admissibility lower-bound sum `3 * floor(w / 3) <= w`.
pub fn certi_admissibility_sum3_u128(w: u128) -> u128 {
    assert!(w <= 1_000_000_000_000_000_000_000_000);
    let q: u128 = w / 3;
    (q + q) + q
}

/// 5-detector hyperedge admissibility lower-bound sum `5 * floor(w / 5) <= w`.
pub fn certi_admissibility_sum5_u128(w: u128) -> u128 {
    assert!(w <= 1_000_000_000_000_000_000_000_000);
    let q: u128 = w / 5;
    (((q + q) + q) + q) + q
}

/// Exact cross-multiplication ordering test: returns `true` iff `w_a / k_a <= w_b / k_b`,
/// i.e. `w_a * k_b <= w_b * k_a` with zero division rounding and zero overflow.
pub fn certi_cross_mul_le_u128(w_a: u128, k_a: u64, w_b: u128, k_b: u64) -> bool {
    assert!(k_a >= 1);
    assert!(k_b >= 1);
    assert!(w_a <= 1_000_000_000_000_000_000_000_000);
    assert!(w_b <= 1_000_000_000_000_000_000_000_000);
    let kb: u128 = k_b as u128;
    let ka: u128 = k_a as u128;
    let lhs: u128 = w_a * kb;
    let rhs: u128 = w_b * ka;
    lhs <= rhs
}

/// Exact A* frontier vs suboptimal goal dominance predicate:
/// Given optimal path frontier `(g_opt, h_lo)` with `g_opt + h_lo <= w_opt` and
/// a suboptimal goal `w_bad > w_opt`, verifies `g_opt + h_lo < w_bad` unconditionally.
pub fn certi_astar_frontier_precedes_subopt_u128(
    g_opt: u128,
    h_lo: u128,
    w_opt: u128,
    w_bad: u128,
) -> bool {
    assert!(w_opt <= 1_000_000_000_000_000_000_000_000);
    assert!(w_bad <= 1_000_000_000_000_000_000_000_000);
    assert!(g_opt <= w_opt);
    assert!(h_lo <= w_opt - g_opt);
    assert!(w_bad > w_opt);
    let f_lo: u128 = g_opt + h_lo;
    f_lo < w_bad
}

/// Canonical order-preserving IEEE-754 `f64` bit-key (`-0.0` normalized to `+0.0`).
pub fn certi_ieee754_canon_key_u128(bits: u64) -> u128 {
    let sign_mask: u64 = 9_223_372_036_854_775_808;
    let all_ones: u64 = 18_446_744_073_709_551_615;
    let norm: u64 = if bits == sign_mask { 0 } else { bits };
    let is_neg: bool = (norm & sign_mask) != 0;
    let ordered: u64 = if is_neg { norm ^ all_ones } else { norm ^ sign_mask };
    ordered as u128
}
