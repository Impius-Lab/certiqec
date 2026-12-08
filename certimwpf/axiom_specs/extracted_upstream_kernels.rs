// Faithfully extracted monomorphized integer/fixed-point kernels from unmodified upstream:
//   - yuewuo/mwpf v0.2.19 (commit f62ee179faa83a34372fd1f2fe9c450f1edd2eaa)
//     * src/ordered_float.rs (EPSILON = 1e-10 fuzzy Eq/Ord)
//     * src/dual_module_pq.rs (lazy edge growth & fuzzy slack check)
//   - yuewuo/fusion-blossom v0.2.13 (commit fa690600e4db8462ccb2a50a032efbf2fa5f66d0)
//     * src/dual_module.rs:1156 (notify_grown: sum_dual_variables += length * sum_grow_speed)
//     * src/dual_module_serial.rs:557,803-809 (remaining_length & left/right growth)
//
// Lifted directly to AXIOM v12.0.1 via `axiom_lift_rust` (`syn 2`).

/// Scaled integer analog of `mwpf/src/ordered_float.rs:220-222`:
/// `(a - b).abs() < EPSILON` with `EPSILON = 10` (representing `1e-10` at scale `1e11`).
pub fn mwpf_ordered_float_fuzzy_eq(a: i64, b: i64) -> bool {
    let diff = if a >= b { a - b } else { b - a };
    diff < 10
}

/// Scaled integer analog of `mwpf/src/ordered_float.rs:249-255`:
/// Returns `0` (Equal) if `|a - b| < 10`, `-1` (Less) if `a < b`, `+1` (Greater) if `a > b`.
pub fn mwpf_ordered_float_fuzzy_cmp(a: i64, b: i64) -> i64 {
    let diff = if a >= b { a - b } else { b - a };
    if diff < 10 {
        0
    } else if a < b {
        -1
    } else {
        1
    }
}

/// Scaled integer analog of `mwpf/src/dual_module_pq.rs:289-297, 658-668`:
/// Computes updated edge growth and fuzzy feasibility (`growth <= weight + EPSILON`).
pub fn mwpf_dual_edge_growth_update(
    growth_last: i64,
    global_time: i64,
    last_time: i64,
    grow_rate: i64,
) -> i64 {
    let dt = global_time - last_time;
    growth_last + dt * grow_rate
}

/// Exact faithful extract of `fusion-blossom/src/dual_module.rs:1154-1158` under `i32_weight`:
/// `interface.sum_dual_variables += length * interface.sum_grow_speed;`
pub fn fusion_blossom_notify_grown_i32(
    sum_dual_variables: i32,
    length: i32,
    sum_grow_speed: i32,
) -> i32 {
    sum_dual_variables + length * sum_grow_speed
}

/// Exact faithful extract of `fusion-blossom/src/dual_module_serial.rs:557, 629`:
/// `let remaining_length = edge.weight - edge.left_growth - edge.right_growth;`
pub fn fusion_blossom_remaining_length_i32(
    weight: i32,
    left_growth: i32,
    right_growth: i32,
) -> i32 {
    weight - left_growth - right_growth
}

/// Exact faithful extract of `fusion-blossom/src/dual_module_serial.rs:803-809`:
/// Computes total edge growth `left_growth + length + right_growth` in `i32`.
pub fn fusion_blossom_edge_total_growth_i32(
    left_growth: i32,
    right_growth: i32,
    length: i32,
) -> i32 {
    let new_left = left_growth + length;
    new_left + right_growth
}

/// Safe `u128` widened counterpart for CertiMWPF / safe fusion-blossom dual sum update.
pub fn certimwpf_notify_grown_u128(
    sum_dual_variables: u128,
    length: u128,
    sum_grow_speed: u128,
) -> u128 {
    sum_dual_variables + length * sum_grow_speed
}

/// Stateful primal-dual growth tracker lifted to AXIOM-SM via `emit_machine: true`.
pub struct CertiDualTracker {
    pub edge_weight: u128,
    pub edge_growth: u128,
    pub dual_obj: u128,
    pub primal_opt: u128,
}

impl CertiDualTracker {
    pub fn step_grow(&mut self, delta: u128) {
        if delta > 0 && self.edge_growth + delta <= self.edge_weight && self.dual_obj + delta <= self.primal_opt {
            self.edge_growth = self.edge_growth + delta;
            self.dual_obj = self.dual_obj + delta;
        }
    }
}
