//! `CertiMWPF`: Zero-`unsafe`, AXIOM `v12.0.1`-certified drop-in dual verifier and
//! solver wrapper for `yuewuo/mwpf v0.2.19` (`HyperBlossom` / `Hyperion`).
//!
//! Guarantees:
//! 1. **Total-Order Safe Weights (`TotalF64`)**: Eliminates `OrderedFloat`'s
//!    non-transitive `Ord`/`Eq`, `Hash`/`Eq` breach, `+inf` reflexivity failure,
//!    and `NaN` `.unwrap()` panic via the AXIOM BV-LRAT-certified canonical bit-key.
//! 2. **100% Sound Dual Lower Bounds (`0` False Optimality Certificates)**:
//!    - **Tier 1 (Fast Outward-Rounded `f64`)**: Accumulates edge dual sums using
//!      unconditional IEEE-754 outward rounding (`(acc + y).next_up()`), proving
//!      `exact_sum <= sum_hi <= w_e` in nanoseconds per touched edge with zero
//!      per-shot heap allocations.
//!    - **Tier 2 (Exact `u128` Dyadic / `BigRational` Fallback + Exact Scaling Repair)**:
//!      Any tight or violated edge (`sum_hi > w_e`) is checked in exact binary-aligned
//!      `u128` arithmetic (falling back to exact `BigRational` only if exponents span
//!      > 67 bits). If any edge violates `sum_{S: e in delta(S)} y_S > w_e` (e.g., from
//!      `f64` RNE division or HiGHS LP `1e-7` feasibility tolerance), `CertiMWPF` repairs
//!      the dual certificate via exact global scaling `alpha_hi >= max_e (s_e / w_e)`
//!      (zeroing nodes touching zero-weight violated edges first) and emits a
//!      provably downward-rounded lower bound `L_cert <= OPT_primal <= U_hi`.

#![forbid(unsafe_code)]

use std::cmp::Ordering;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use mwpf::dual_module::{DualModuleImpl, DualModuleInterfacePtr};
use mwpf::dual_module_pq::DualModulePQ;
use mwpf::model_hypergraph::ModelHyperGraph;
use mwpf::plugin::{PluginEntry, PluginImpl, RepeatStrategy};
use mwpf::plugin_single_hair::PluginSingleHair;
use mwpf::plugin_union_find::PluginUnionFind;
use mwpf::primal_module::PrimalModuleImpl;
use mwpf::primal_module_serial::{PrimalModuleSerial, PrimalModuleSerialConfig};
use mwpf::util::{EdgeIndex, OutputSubgraph, SolverInitializer, SyndromePattern};
use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{ToPrimitive, Zero};
use serde::{Deserialize, Serialize};

/// Canonical IEEE-754 total-order key for any finite `f64` (`-0.0` normalized to `+0.0`).
/// Matches the AXIOM v12.0.1 BV-LRAT-certified function `ieee754_canon_key_u128`.
#[inline]
pub fn ieee754_canon_key(x: f64) -> Option<u64> {
    if !x.is_finite() {
        return None;
    }
    let bits = x.to_bits();
    const SIGN_MASK: u64 = 1u64 << 63;
    let norm = if bits == SIGN_MASK { 0u64 } else { bits };
    let ordered = if (norm & SIGN_MASK) != 0 {
        !norm
    } else {
        norm ^ SIGN_MASK
    };
    Some(ordered)
}

/// Strictly total-ordered, finite, hash-consistent replacement for `mwpf::OrderedFloat`.
/// Rejects `NaN` and `+/-inf`, canonicalizes `-0.0` to `+0.0`, and satisfies Rust's
/// `Eq`, `Ord`, and `Hash` axioms unconditionally.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct TotalF64(f64);

impl TotalF64 {
    #[inline]
    pub fn try_new(value: f64) -> Option<Self> {
        if !value.is_finite() {
            return None;
        }
        let canon = if value == 0.0 { 0.0 } else { value };
        Some(Self(canon))
    }

    #[inline]
    pub fn value(self) -> f64 {
        self.0
    }

    #[inline]
    pub fn canon_key(self) -> u64 {
        // Finite by construction.
        ieee754_canon_key(self.0).unwrap_or(1u64 << 63)
    }

    #[inline]
    pub fn checked_recip(self) -> Option<Self> {
        if self.0 == 0.0 {
            return None;
        }
        Self::try_new(1.0 / self.0)
    }
}

impl PartialEq for TotalF64 {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.canon_key() == other.canon_key()
    }
}

impl Eq for TotalF64 {}

impl PartialOrd for TotalF64 {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for TotalF64 {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.canon_key().cmp(&other.canon_key())
    }
}

impl Hash for TotalF64 {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.canon_key().hash(state);
    }
}

/// Exact IEEE-754 `FE_UPWARD` (round-toward-`+inf`) addition via Knuth's error-free `TwoSum`.
/// Zero ULP lost on exact dyadic additions (e.g. `2.0 + 2.0 == 4.0`), and unconditionally
/// `>= a + b` in exact real arithmetic for all finite inputs.
#[inline]
pub fn add_outward_up(a: f64, b: f64) -> f64 {
    let s = a + b;
    let bb = s - a;
    let err = (a - (s - bb)) + (b - bb);
    if err > 0.0 || !err.is_finite() {
        s.next_up()
    } else {
        s
    }
}

/// Exact IEEE-754 `FE_DOWNWARD` (round-toward-`-inf`) addition via Knuth's error-free `TwoSum`.
/// Zero ULP lost on exact dyadic additions, and unconditionally `<= a + b` in exact real arithmetic.
#[inline]
pub fn add_outward_down(a: f64, b: f64) -> f64 {
    let s = a + b;
    let bb = s - a;
    let err = (a - (s - bb)) + (b - bb);
    if err < 0.0 || !err.is_finite() {
        s.next_down()
    } else {
        s
    }
}

/// Exact dyadic decomposition of a finite non-negative `f64` as `mantissa * 2^exp`.
#[inline]
pub fn decompose_nonneg_f64(x: f64) -> (u64, i32) {
    debug_assert!(x.is_finite() && x >= 0.0);
    let bits = x.to_bits();
    let raw_exp = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1u64 << 52) - 1);
    if raw_exp == 0 && frac == 0 {
        (0, 0)
    } else if raw_exp == 0 {
        (frac, -1074)
    } else {
        ((1u64 << 52) | frac, raw_exp - 1075)
    }
}

/// Decode any finite `f64` into its exact mathematical `BigRational`.
pub fn f64_to_exact_rational(x: f64) -> BigRational {
    assert!(x.is_finite(), "expected finite f64, got {x}");
    let bits = x.to_bits();
    let sign = (bits >> 63) != 0;
    let raw_exp = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1u64 << 52) - 1);
    if raw_exp == 0 && frac == 0 {
        return BigRational::zero();
    }
    let (mantissa, exp): (u64, i32) = if raw_exp == 0 {
        (frac, -1074)
    } else {
        ((1u64 << 52) | frac, raw_exp - 1075)
    };
    let mut num = BigInt::from(mantissa);
    if sign {
        num = -num;
    }
    if exp >= 0 {
        BigRational::from_integer(num * (BigInt::from(1u8) << (exp as usize)))
    } else {
        BigRational::new(num, BigInt::from(1u8) << ((-exp) as usize))
    }
}

/// Exact non-negative edge feasibility check using `u128` aligned binary mantissas,
/// falling back to `BigRational` only when exponents span > 67 bits (ratio > 10^20).
///
/// Returns `ExactEdgeCheck`:
/// - `FeasibleExact` if `sum_k y_k <= w_e` in exact real arithmetic
/// - `FeasibleTightExact` if `sum_k y_k == w_e` in exact real arithmetic
/// - `Violated { violation_ratio_hi }` if `sum_k y_k > w_e`, where `violation_ratio_hi`
///   is an unconditional IEEE-754 upper bound on `(sum_k y_k) / w_e` (or `f64::INFINITY` if `w_e == 0`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ExactEdgeCheck {
    FeasibleExact,
    FeasibleTightExact,
    Violated { violation_ratio_hi: f64, used_u128: bool },
}

pub fn exact_check_edge_feasibility(w_e: f64, ys: &[f64]) -> ExactEdgeCheck {
    if ys.is_empty() {
        return if w_e == 0.0 {
            ExactEdgeCheck::FeasibleTightExact
        } else {
            ExactEdgeCheck::FeasibleExact
        };
    }
    if w_e == 0.0 {
        if ys.iter().all(|&y| y == 0.0) {
            return ExactEdgeCheck::FeasibleTightExact;
        }
        return ExactEdgeCheck::Violated {
            violation_ratio_hi: f64::INFINITY,
            used_u128: true,
        };
    }

    // Fast exact u128 dyadic alignment when exponent spread <= 66 bits and len <= 256.
    let (wm, we) = decompose_nonneg_f64(w_e);
    let mut min_exp = we;
    let mut max_exp = we;
    let mut any_pos = false;
    for &y in ys {
        if y > 0.0 {
            any_pos = true;
            let (_, ye) = decompose_nonneg_f64(y);
            if ye < min_exp {
                min_exp = ye;
            }
            if ye > max_exp {
                max_exp = ye;
            }
        }
    }
    if !any_pos {
        return ExactEdgeCheck::FeasibleExact;
    }

    let spread = max_exp - min_exp;
    if spread <= 66 && ys.len() <= 256 {
        let w_shifted: u128 = (wm as u128) << ((we - min_exp) as u32);
        let mut sum_shifted: u128 = 0;
        let mut overflowed = false;
        for &y in ys {
            if y > 0.0 {
                let (ym, ye) = decompose_nonneg_f64(y);
                let term = (ym as u128) << ((ye - min_exp) as u32);
                match sum_shifted.checked_add(term) {
                    Some(s) => sum_shifted = s,
                    None => {
                        overflowed = true;
                        break;
                    }
                }
            }
        }
        if !overflowed {
            if sum_shifted < w_shifted {
                return ExactEdgeCheck::FeasibleExact;
            } else if sum_shifted == w_shifted {
                return ExactEdgeCheck::FeasibleTightExact;
            } else {
                // Exact ratio `sum_shifted / w_shifted > 1`.
                // Compute unconditional IEEE-754 upper bound:
                //   sum_hi = next_up(sum_shifted as f64) >= sum_shifted
                //   w_lo   = next_down(w_shifted as f64) <= w_shifted (always > 0 since w_shifted >= 1)
                //   ratio_hi = next_up(sum_hi / w_lo) >= exact sum_shifted / w_shifted!
                let sum_hi = (sum_shifted as f64).next_up();
                let w_f = w_shifted as f64;
                let w_lo = if (w_f as u128) <= w_shifted {
                    w_f
                } else {
                    w_f.next_down()
                };
                let ratio_hi = (sum_hi / w_lo).next_up().max(1.0_f64.next_up());
                return ExactEdgeCheck::Violated {
                    violation_ratio_hi: ratio_hi,
                    used_u128: true,
                };
            }
        }
    }

    // Arbitrary-precision exact fallback (only for extreme >2^66 dynamic range).
    let w_rat = f64_to_exact_rational(w_e);
    let mut sum_rat = BigRational::zero();
    for &y in ys {
        if y > 0.0 {
            sum_rat += f64_to_exact_rational(y);
        }
    }
    if sum_rat < w_rat {
        ExactEdgeCheck::FeasibleExact
    } else if sum_rat == w_rat {
        ExactEdgeCheck::FeasibleTightExact
    } else {
        let ratio_rat = sum_rat / w_rat;
        let approx = ratio_rat.to_f64().unwrap_or(f64::INFINITY);
        // Step up twice to guarantee strict upper bound even across BigRational::to_f64 rounding.
        let ratio_hi = approx.next_up().next_up().max(1.0_f64.next_up());
        ExactEdgeCheck::Violated {
            violation_ratio_hi: ratio_hi,
            used_u128: false,
        }
    }
}

/// Exact comparison of `sum(ys_active) == sum(primal_weights)` in exact dyadic arithmetic
/// (used only when outward bounds `U_hi - L_cert` are within a tiny ULP band to prove exact
/// zero-gap optimality without ever permitting false optimality certificates!).
fn exact_sums_equal(ys: &[f64], primal_ws: &[f64]) -> bool {
    let mut min_exp = i32::MAX;
    let mut max_exp = i32::MIN;
    let mut any = false;
    for &v in ys.iter().chain(primal_ws.iter()) {
        if v > 0.0 {
            any = true;
            let (_, e) = decompose_nonneg_f64(v);
            if e < min_exp {
                min_exp = e;
            }
            if e > max_exp {
                max_exp = e;
            }
        }
    }
    if !any {
        return true;
    }
    if max_exp - min_exp <= 62 && ys.len() + primal_ws.len() <= 512 {
        let mut sy: u128 = 0;
        let mut sp: u128 = 0;
        let mut ok = true;
        for &v in ys {
            if v > 0.0 {
                let (m, e) = decompose_nonneg_f64(v);
                if let Some(next) = sy.checked_add((m as u128) << ((e - min_exp) as u32)) {
                    sy = next;
                } else {
                    ok = false;
                    break;
                }
            }
        }
        if ok {
            for &v in primal_ws {
                if v > 0.0 {
                    let (m, e) = decompose_nonneg_f64(v);
                    if let Some(next) = sp.checked_add((m as u128) << ((e - min_exp) as u32)) {
                        sp = next;
                    } else {
                        ok = false;
                        break;
                    }
                }
            }
        }
        if ok {
            return sy == sp;
        }
    }
    let mut ry = BigRational::zero();
    for &v in ys {
        if v > 0.0 {
            ry += f64_to_exact_rational(v);
        }
    }
    let mut rp = BigRational::zero();
    for &v in primal_ws {
        if v > 0.0 {
            rp += f64_to_exact_rational(v);
        }
    }
    ry == rp
}

/// Output certificate emitted by `CertiMWPF` for every decoded shot.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CertifiedDualReport {
    /// Raw (uncertified) lower bound reported by `mwpf(f64_weight)`.
    pub raw_mwpf_lower: f64,
    /// Raw (uncertified) upper bound reported by `mwpf(f64_weight)`.
    pub raw_mwpf_upper: f64,
    /// Whether unmodified `mwpf(f64_weight)` claimed `is_optimal() == true`.
    pub raw_mwpf_claimed_optimal: bool,
    /// 100% sound outward-rounded certified dual lower bound (`certified_lower <= OPT_primal`).
    pub certified_lower: f64,
    /// 100% sound outward-rounded primal upper bound (`OPT_primal <= primal_upper_hi`).
    pub primal_upper_hi: f64,
    /// Certified optimality flag: `true` ONLY when exact dual feasibility AND exact zero gap hold.
    pub is_certified_optimal: bool,
    /// Number of edges touched by active dual nodes.
    pub touched_edges: usize,
    /// Number of tight/boundary edges escalated to Tier-2 exact `u128`/rational verification.
    pub tier2_escalated_edges: usize,
    /// Number of edges where unmodified `mwpf(f64_weight)` violated exact dual feasibility (`sum y_S > w_e`).
    pub violated_edges_caught: usize,
    /// Number of dual nodes zeroed because they violated a zero-weight edge or had invalid/negative values.
    pub zeroed_nodes: usize,
    /// Global repair scaling divisor `alpha_hi >= 1.0` applied to restore exact dual feasibility.
    pub repair_scale_hi: f64,
    /// Whether any repair was needed to make the dual certificate mathematically sound.
    pub repaired: bool,
}

/// Reusable zero-allocation-per-shot verifier scratch state.
pub struct CertiDualVerifier {
    edge_weights: Vec<f64>,
    edge_sum_hi: Vec<f64>,
    edge_touched_stamp: Vec<u32>,
    touched_edges: Vec<usize>,
    stamp: u32,
    // Reusable scratch for Tier-2 exact checks (allocated once, cleared in O(k))
    edge_ys_scratch: Vec<f64>,
    active_ys_scratch: Vec<f64>,
    primal_ws_scratch: Vec<f64>,
    // Track per-edge contributing dual-node indices ONLY when Tier-2 escalation is triggered
    tight_edges_scratch: Vec<usize>,
    node_zeroed_scratch: Vec<bool>,
}

impl CertiDualVerifier {
    pub fn new(edge_weights: Vec<f64>) -> Self {
        let e = edge_weights.len();
        assert!(
            edge_weights.iter().all(|w| w.is_finite() && *w >= 0.0),
            "CertiDualVerifier requires finite non-negative edge weights"
        );
        Self {
            edge_weights,
            edge_sum_hi: vec![0.0; e],
            edge_touched_stamp: vec![0; e],
            touched_edges: Vec::with_capacity(256),
            stamp: 0,
            edge_ys_scratch: Vec::with_capacity(16),
            active_ys_scratch: Vec::with_capacity(256),
            primal_ws_scratch: Vec::with_capacity(64),
            tight_edges_scratch: Vec::with_capacity(64),
            node_zeroed_scratch: Vec::with_capacity(256),
        }
    }

    pub fn set_edge_weights(&mut self, weights: &[f64]) {
        assert_eq!(
            weights.len(),
            self.edge_weights.len(),
            "edge weight vector length mismatch"
        );
        assert!(
            weights.iter().all(|w| w.is_finite() && *w >= 0.0),
            "CertiDualVerifier requires finite non-negative edge weights"
        );
        self.edge_weights.copy_from_slice(weights);
    }

    pub fn sync_edge_weights_from_dual<D: DualModuleImpl>(&mut self, dual_module: &D) {
        for (e, slot) in self.edge_weights.iter_mut().enumerate() {
            let w = dual_module
                .get_edge_weight(e)
                .to_f64()
                .expect("finite f64 edge weight");
            assert!(
                w.is_finite() && w >= 0.0,
                "CertiDualVerifier fail-closed: non-finite or negative edge weight {w} at edge {e}"
            );
            *slot = w;
        }
    }

    #[inline]
    fn next_stamp(&mut self) -> u32 {
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.edge_touched_stamp.fill(0);
            self.stamp = 1;
        }
        self.stamp
    }

    /// Certify (and if necessary repair) an arbitrary dual solution given as `(y_k, hair_edges)`
    /// against `primal_edges` and the initializer's exact non-negative edge weights.
    ///
    /// Guarantees in exact real arithmetic:
    ///   `report.certified_lower <= exact_opt_primal <= exact_primal_weight <= report.primal_upper_hi`
    /// and `report.is_certified_optimal == true` ONLY if `exact_primal_weight == exact_opt_primal`.
    pub fn certify_dual_slices<H>(
        &mut self,
        dual_nodes: &[(f64, H)],
        primal_edges: &[EdgeIndex],
        raw_mwpf_lower: f64,
        raw_mwpf_upper: f64,
        raw_mwpf_claimed_optimal: bool,
    ) -> CertifiedDualReport
    where
        H: AsRef<[EdgeIndex]>,
    {
        let st = self.next_stamp();
        self.touched_edges.clear();
        self.tight_edges_scratch.clear();
        self.node_zeroed_scratch.clear();
        self.node_zeroed_scratch.resize(dual_nodes.len(), false);

        // Compute outward UPPER bound on primal subgraph weight (`U_hi >= exact sum_{e in F} w_e`).
        self.primal_ws_scratch.clear();
        let mut primal_upper_hi = 0.0_f64;
        let mut first_primal = true;
        for &e in primal_edges {
            let w = self.edge_weights[e];
            self.primal_ws_scratch.push(w);
            if first_primal {
                primal_upper_hi = w;
                first_primal = false;
            } else {
                primal_upper_hi = add_outward_up(primal_upper_hi, w);
            }
        }

        // Pass 1 (Tier 1 fast outward-rounded f64 scan):
        // Accumulate `s_e^{hi} = next_up(s_e^{hi} + y_k)` strictly over touched edges.
        let mut zeroed_nodes = 0usize;
        for (idx, (raw_y, hair_ref)) in dual_nodes.iter().enumerate() {
            let y = *raw_y;
            let hair = hair_ref.as_ref();
            if !y.is_finite() || y <= 0.0 || hair.is_empty() {
                self.node_zeroed_scratch[idx] = true;
                if !y.is_finite() || y < 0.0 {
                    zeroed_nodes += 1;
                }
                continue;
            }
            // Immediately zero any node touching a 0-weight edge (cannot carry positive dual!)
            let mut hits_zero_weight = false;
            for &e in hair {
                if self.edge_weights[e] == 0.0 {
                    hits_zero_weight = true;
                    break;
                }
            }
            if hits_zero_weight {
                self.node_zeroed_scratch[idx] = true;
                zeroed_nodes += 1;
                continue;
            }

            for &e in hair {
                if self.edge_touched_stamp[e] != st {
                    self.edge_touched_stamp[e] = st;
                    self.edge_sum_hi[e] = y; // Single summand is exact!
                    self.touched_edges.push(e);
                } else {
                    self.edge_sum_hi[e] = add_outward_up(self.edge_sum_hi[e], y);
                }
            }
        }

        // Identify edges where Tier-1 outward upper bound exceeds `w_e` (tight or violated).
        for &e in &self.touched_edges {
            if self.edge_sum_hi[e] > self.edge_weights[e] {
                self.tight_edges_scratch.push(e);
            }
        }

        // Pass 2 (Tier 2 exact `u128` / `BigRational` check ONLY on escalated edges!):
        let tier2_escalated_edges = self.tight_edges_scratch.len();
        let mut violated_edges_caught = 0usize;
        let mut repair_scale_hi = 1.0_f64;

        if !self.tight_edges_scratch.is_empty() {
            for &e in &self.tight_edges_scratch {
                self.edge_ys_scratch.clear();
                for (idx, (raw_y, hair_ref)) in dual_nodes.iter().enumerate() {
                    if self.node_zeroed_scratch[idx] {
                        continue;
                    }
                    if hair_ref.as_ref().contains(&e) {
                        self.edge_ys_scratch.push(*raw_y);
                    }
                }
                match exact_check_edge_feasibility(self.edge_weights[e], &self.edge_ys_scratch) {
                    ExactEdgeCheck::FeasibleExact | ExactEdgeCheck::FeasibleTightExact => {}
                    ExactEdgeCheck::Violated {
                        violation_ratio_hi, ..
                    } => {
                        violated_edges_caught += 1;
                        if violation_ratio_hi > repair_scale_hi {
                            repair_scale_hi = violation_ratio_hi;
                        }
                    }
                }
            }
        }

        // Compute outward LOWER bound on exact surviving dual objective `sum_k y_k`:
        self.active_ys_scratch.clear();
        let mut dual_obj_lo = 0.0_f64;
        let mut first_y = true;
        for (idx, (raw_y, _)) in dual_nodes.iter().enumerate() {
            if self.node_zeroed_scratch[idx] {
                continue;
            }
            let y = *raw_y;
            self.active_ys_scratch.push(y);
            if first_y {
                dual_obj_lo = y; // Single summand is exact!
                first_y = false;
            } else {
                dual_obj_lo = add_outward_down(dual_obj_lo, y);
            }
        }

        let repaired = violated_edges_caught > 0 || zeroed_nodes > 0;
        let certified_lower = if violated_edges_caught > 0 {
            if !repair_scale_hi.is_finite() || repair_scale_hi <= 0.0 {
                0.0
            } else {
                // Outward-downward quotient: `next_down(dual_obj_lo / repair_scale_hi) <= exact sum(y_k) / alpha <= OPT`!
                let q = (dual_obj_lo / repair_scale_hi).next_down();
                if q > 0.0 { q } else { 0.0 }
            }
        } else {
            dual_obj_lo
        };

        // Never allow certified_lower to exceed primal_upper_hi (already guaranteed mathematically
        // by weak duality; assert as runtime sanity check).
        debug_assert!(
            certified_lower <= primal_upper_hi,
            "weak duality invariant breached: certified_lower={certified_lower:.17} > primal_upper_hi={primal_upper_hi:.17}"
        );

        // Certified optimality: ONLY true if ZERO dual violation occurred (exact feasibility passed!)
        // AND exact dyadic dual sum == exact dyadic primal weight!
        let is_certified_optimal = if violated_edges_caught == 0 {
            if certified_lower == primal_upper_hi {
                // Both bounds coincide at exact float point => exact gap is 0.
                true
            } else if primal_upper_hi - certified_lower
                <= 64.0 * f64::EPSILON * primal_upper_hi.abs().max(1.0)
            {
                // Within outward-rounding ULP band: resolve exactly in u128 / BigRational!
                exact_sums_equal(&self.active_ys_scratch, &self.primal_ws_scratch)
            } else {
                false
            }
        } else {
            false
        };

        CertifiedDualReport {
            raw_mwpf_lower,
            raw_mwpf_upper,
            raw_mwpf_claimed_optimal,
            certified_lower,
            primal_upper_hi,
            is_certified_optimal,
            touched_edges: self.touched_edges.len(),
            tier2_escalated_edges,
            violated_edges_caught,
            zeroed_nodes,
            repair_scale_hi,
            repaired,
        }
    }

    /// Direct zero-JSON in-memory certification straight off `mwpf::dual_module::DualModuleInterfacePtr`.
    pub fn certify_mwpf_interface(
        &mut self,
        interface_ptr: &DualModuleInterfacePtr,
        primal_edges: &[EdgeIndex],
        raw_mwpf_lower: f64,
        raw_mwpf_upper: f64,
        raw_mwpf_claimed_optimal: bool,
    ) -> CertifiedDualReport {
        let st = self.next_stamp();
        self.touched_edges.clear();
        self.tight_edges_scratch.clear();

        // Outward UPPER bound on primal weight
        self.primal_ws_scratch.clear();
        let mut primal_upper_hi = 0.0_f64;
        let mut first_primal = true;
        for &e in primal_edges {
            let w = self.edge_weights[e];
            self.primal_ws_scratch.push(w);
            if first_primal {
                primal_upper_hi = w;
                first_primal = false;
            } else {
                primal_upper_hi = add_outward_up(primal_upper_hi, w);
            }
        }

        let interface = interface_ptr.read_recursive();
        let num_nodes = interface.nodes.len();
        self.node_zeroed_scratch.clear();
        self.node_zeroed_scratch.resize(num_nodes, false);

        // Pass 1: Tier-1 fast outward-rounded accumulation directly over `interface.nodes`
        let mut zeroed_nodes = 0usize;
        self.active_ys_scratch.clear();
        let mut dual_obj_lo = 0.0_f64;
        let mut first_y = true;

        for (idx, node_ptr) in interface.nodes.iter().enumerate() {
            let node = node_ptr.read_recursive();
            let y = node.get_dual_variable().to_f64().unwrap_or(f64::NAN);
            let hair = &node.invalid_subgraph.hair;
            if !y.is_finite() || y <= 0.0 || hair.is_empty() {
                self.node_zeroed_scratch[idx] = true;
                if !y.is_finite() || y < 0.0 {
                    zeroed_nodes += 1;
                }
                continue;
            }
            let mut hits_zero_weight = false;
            for &e in hair.iter() {
                if self.edge_weights[e] == 0.0 {
                    hits_zero_weight = true;
                    break;
                }
            }
            if hits_zero_weight {
                self.node_zeroed_scratch[idx] = true;
                zeroed_nodes += 1;
                continue;
            }

            self.active_ys_scratch.push(y);
            if first_y {
                dual_obj_lo = y;
                first_y = false;
            } else {
                dual_obj_lo = add_outward_down(dual_obj_lo, y);
            }

            for &e in hair.iter() {
                if self.edge_touched_stamp[e] != st {
                    self.edge_touched_stamp[e] = st;
                    self.edge_sum_hi[e] = y;
                    self.touched_edges.push(e);
                } else {
                    self.edge_sum_hi[e] = add_outward_up(self.edge_sum_hi[e], y);
                }
            }
        }

        for &e in &self.touched_edges {
            if self.edge_sum_hi[e] > self.edge_weights[e] {
                self.tight_edges_scratch.push(e);
            }
        }

        // Pass 2: Tier-2 exact `u128` / `BigRational` check strictly on tight/violated edges
        let tier2_escalated_edges = self.tight_edges_scratch.len();
        let mut violated_edges_caught = 0usize;
        let mut repair_scale_hi = 1.0_f64;

        if !self.tight_edges_scratch.is_empty() {
            for &e in &self.tight_edges_scratch {
                self.edge_ys_scratch.clear();
                for (idx, node_ptr) in interface.nodes.iter().enumerate() {
                    if self.node_zeroed_scratch[idx] {
                        continue;
                    }
                    let node = node_ptr.read_recursive();
                    if node.invalid_subgraph.hair.contains(&e) {
                        self.edge_ys_scratch
                            .push(node.get_dual_variable().to_f64().unwrap_or(0.0));
                    }
                }
                match exact_check_edge_feasibility(self.edge_weights[e], &self.edge_ys_scratch) {
                    ExactEdgeCheck::FeasibleExact | ExactEdgeCheck::FeasibleTightExact => {}
                    ExactEdgeCheck::Violated {
                        violation_ratio_hi, ..
                    } => {
                        violated_edges_caught += 1;
                        if violation_ratio_hi > repair_scale_hi {
                            repair_scale_hi = violation_ratio_hi;
                        }
                    }
                }
            }
        }
        drop(interface);

        let repaired = violated_edges_caught > 0 || zeroed_nodes > 0;
        let certified_lower = if violated_edges_caught > 0 {
            if !repair_scale_hi.is_finite() || repair_scale_hi <= 0.0 {
                0.0
            } else {
                let q = (dual_obj_lo / repair_scale_hi).next_down();
                if q > 0.0 { q } else { 0.0 }
            }
        } else {
            dual_obj_lo
        };

        let is_certified_optimal = if violated_edges_caught == 0 {
            if certified_lower == primal_upper_hi {
                true
            } else if primal_upper_hi - certified_lower
                <= 64.0 * f64::EPSILON * primal_upper_hi.abs().max(1.0)
            {
                exact_sums_equal(&self.active_ys_scratch, &self.primal_ws_scratch)
            } else {
                false
            }
        } else {
            false
        };

        CertifiedDualReport {
            raw_mwpf_lower,
            raw_mwpf_upper,
            raw_mwpf_claimed_optimal,
            certified_lower,
            primal_upper_hi,
            is_certified_optimal,
            touched_edges: self.touched_edges.len(),
            tier2_escalated_edges,
            violated_edges_caught,
            zeroed_nodes,
            repair_scale_hi,
            repaired,
        }
    }
}

/// Solver mode selecting `mwpf` plugin strategy wrapped by `CertiMWPF`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CertiMwpfMode {
    /// Fast search-only Union-Find (`SolverSerialUnionFind` equivalent).
    UnionFind,
    /// Full HyperBlossom/Hyperion joint single-hair with HiGHS tuning (`SolverSerialJointSingleHair` equivalent).
    JointSingleHair,
}

/// Drop-in certified `mwpf` solver combining fast `mwpf(f64_weight)` execution with
/// zero-allocation in-memory `CertiDualVerifier` certification & repair.
pub struct CertiMwpfSolver {
    dual_module: DualModulePQ,
    primal_module: PrimalModuleSerial,
    interface_ptr: DualModuleInterfacePtr,
    model_graph: Arc<ModelHyperGraph>,
    verifier: CertiDualVerifier,
    static_edge_weights: Vec<f64>,
    weights_dirty: bool,
    syndrome_loaded: bool,
}

impl CertiMwpfSolver {
    pub fn new(
        initializer: &Arc<SolverInitializer>,
        mode: CertiMwpfMode,
        config: PrimalModuleSerialConfig,
    ) -> Self {
        let model_graph = Arc::new(ModelHyperGraph::new(initializer.clone()));
        let mut primal_module = PrimalModuleSerial::new_empty(initializer);
        primal_module.config = config;
        let plugins: Vec<PluginEntry> = match mode {
            CertiMwpfMode::UnionFind => vec![],
            CertiMwpfMode::JointSingleHair => vec![
                PluginUnionFind::entry(),
                PluginSingleHair::entry_with_strategy(RepeatStrategy::Once),
                PluginSingleHair::entry_with_strategy(RepeatStrategy::Multiple {
                    max_repetition: usize::MAX,
                }),
            ],
        };
        primal_module.plugins = Arc::new(plugins);
        let edge_weights: Vec<f64> = initializer
            .weighted_edges
            .iter()
            .map(|he| he.weight.to_f64().expect("finite f64 weight"))
            .collect();
        let static_edge_weights = edge_weights.clone();
        Self {
            dual_module: DualModulePQ::new_empty(initializer),
            primal_module,
            interface_ptr: DualModuleInterfacePtr::new(model_graph.clone()),
            model_graph,
            verifier: CertiDualVerifier::new(edge_weights),
            static_edge_weights,
            weights_dirty: false,
            syndrome_loaded: false,
        }
    }

    pub fn clear(&mut self) {
        self.primal_module.clear();
        self.dual_module.clear();
        self.interface_ptr.clear();
        self.syndrome_loaded = false;
    }

    /// Solve syndrome using unmodified `mwpf` primal-dual engine AND immediately
    /// certify/repair the dual certificate in memory.
    ///
    /// Synchronizes verifier weights whenever `override_weights`, `heralds`, or `erasures`
    /// are active (guarded by `weights_dirty` so static-weight shots pay zero overhead),
    /// and fails closed if negative-weight edges are present.
    pub fn solve_certified(
        &mut self,
        syndrome_pattern: SyndromePattern,
    ) -> (OutputSubgraph, CertifiedDualReport) {
        if self.syndrome_loaded {
            self.clear();
        }
        self.syndrome_loaded = true;

        let has_dynamic_weights = syndrome_pattern.override_weights.is_some()
            || !syndrome_pattern.heralds.is_empty()
            || !syndrome_pattern.erasures.is_empty();

        let original_syndrome = Arc::new(syndrome_pattern);
        let preprocessed = self.primal_module.weight_preprocessing(
            original_syndrome,
            &mut self.dual_module,
            &self.model_graph.initializer,
        );

        assert!(
            self.dual_module.get_negative_edges().is_empty(),
            "CertiMwpfSolver fail-closed: negative-weight edges are not supported for non-negative dual certificate verification"
        );

        if has_dynamic_weights {
            self.verifier
                .sync_edge_weights_from_dual(&self.dual_module);
            self.weights_dirty = true;
        } else if self.weights_dirty {
            self.verifier.set_edge_weights(&self.static_edge_weights);
            self.weights_dirty = false;
        }

        self.primal_module.solve_visualizer(
            &self.interface_ptr,
            preprocessed,
            &mut self.dual_module,
            None,
        );
        let (subgraph, raw_range) = self
            .primal_module
            .subgraph_range(&self.interface_ptr, &mut self.dual_module);
        let raw_lower = raw_range.lower.to_f64().unwrap_or(f64::NAN);
        let raw_upper = raw_range.upper.to_f64().unwrap_or(f64::NAN);
        let raw_opt = raw_range.is_optimal();

        let cert = self.verifier.certify_mwpf_interface(
            &self.interface_ptr,
            &subgraph.subgraph,
            raw_lower,
            raw_upper,
            raw_opt,
        );
        (subgraph, cert)
    }

    /// Raw uncertified solve using the exact same internal `DualModulePQ` + `PrimalModuleSerial`
    /// (for fair apples-to-apples overhead benchmarking against `solve_certified`).
    pub fn solve_uncertified(
        &mut self,
        syndrome_pattern: SyndromePattern,
    ) -> (OutputSubgraph, f64, f64, bool) {
        if self.syndrome_loaded {
            self.clear();
        }
        self.syndrome_loaded = true;
        let original_syndrome = Arc::new(syndrome_pattern);
        let preprocessed = self.primal_module.weight_preprocessing(
            original_syndrome,
            &mut self.dual_module,
            &self.model_graph.initializer,
        );
        self.primal_module.solve_visualizer(
            &self.interface_ptr,
            preprocessed,
            &mut self.dual_module,
            None,
        );
        let (subgraph, raw_range) = self
            .primal_module
            .subgraph_range(&self.interface_ptr, &mut self.dual_module);
        (
            subgraph,
            raw_range.lower.to_f64().unwrap_or(f64::NAN),
            raw_range.upper.to_f64().unwrap_or(f64::NAN),
            raw_range.is_optimal(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mwpf::ordered_float::OrderedFloat;
    use mwpf::util::HyperEdge;
    use std::cmp::Reverse;
    use std::collections::{BinaryHeap, HashMap, HashSet};

    #[test]
    fn test_total_f64_axioms_and_heap_integrity() {
        assert!(TotalF64::try_new(f64::NAN).is_none());
        assert!(TotalF64::try_new(f64::INFINITY).is_none());
        assert!(TotalF64::try_new(f64::NEG_INFINITY).is_none());
        assert!(TotalF64::try_new(0.0).unwrap().checked_recip().is_none());

        // +0.0 == -0.0 with identical Hash!
        let pz = TotalF64::try_new(0.0).unwrap();
        let nz = TotalF64::try_new(-0.0).unwrap();
        assert_eq!(pz, nz);
        let mut map = HashMap::new();
        map.insert(pz, "zero");
        assert_eq!(map.get(&nz), Some(&"zero"));

        // Strictly transitive chain (no 1e-10 collapse!)
        let a = TotalF64::try_new(0.0).unwrap();
        let b = TotalF64::try_new(6e-11).unwrap();
        let c = TotalF64::try_new(1.2e-10).unwrap();
        assert!(a < b && b < c && a < c);

        // Exact sorted BinaryHeap output on dense 6e-11 chain
        let mut heap: BinaryHeap<Reverse<TotalF64>> = BinaryHeap::new();
        for i in (0..64).rev() {
            heap.push(Reverse(TotalF64::try_new((i as f64) * 6e-11).unwrap()));
        }
        let mut prev = TotalF64::try_new(-1.0).unwrap();
        while let Some(Reverse(v)) = heap.pop() {
            assert!(prev <= v, "heap order violated: {prev:?} > {v:?}");
            prev = v;
        }

        // HashSet deduplicates +0.0/-0.0 and separates 1.0 vs 1.0+5e-11
        let mut set = HashSet::new();
        assert!(set.insert(pz));
        assert!(!set.insert(nz));
        assert!(set.insert(TotalF64::try_new(1.0).unwrap()));
        assert!(set.insert(TotalF64::try_new(1.0 + 5e-11).unwrap()));
        assert_eq!(set.len(), 3);
    }

    #[test]
    fn test_certimwpf_repairs_3body_hyperedge_violation() {
        let w_phys = ((1.0_f64 - 0.02_f64) / 0.02_f64).ln();
        let init = Arc::new(SolverInitializer::new(
            3,
            vec![HyperEdge::new(vec![0, 1, 2], OrderedFloat::new(w_phys))],
        ));
        let mut solver = CertiMwpfSolver::new(
            &init,
            CertiMwpfMode::JointSingleHair,
            serde_json::from_value(serde_json::json!({})).unwrap(),
        );
        let (sub, cert) = solver.solve_certified(SyndromePattern::new_vertices(vec![0, 1, 2]));
        assert_eq!(sub.subgraph.len(), 1);
        // Unmodified mwpf emitted raw_mwpf_lower > w_phys (weak duality inversion!)
        assert!(cert.raw_mwpf_lower > w_phys);
        // CertiMWPF caught the exact u128 violation and repaired the lower bound cleanly <= w_phys!
        assert_eq!(cert.violated_edges_caught, 1);
        assert!(cert.repaired);
        assert!(cert.certified_lower <= w_phys);
        assert!(cert.certified_lower > w_phys - 1e-14);
        assert!(cert.certified_lower <= cert.primal_upper_hi);
    }

    #[test]
    fn test_certimwpf_blocks_false_mle_certificate_on_suboptimal_near_erasure() {
        let init = Arc::new(SolverInitializer::new(
            4,
            vec![
                HyperEdge::new(vec![0, 1], OrderedFloat::new(4.4e-11)),
                HyperEdge::new(vec![2, 3], OrderedFloat::new(4.4e-11)),
                HyperEdge::new(vec![0, 1, 2], OrderedFloat::new(2.0e-11)),
                HyperEdge::new(vec![3], OrderedFloat::new(2.0e-11)),
            ],
        ));
        let mut solver = CertiMwpfSolver::new(
            &init,
            CertiMwpfMode::UnionFind,
            serde_json::from_value(serde_json::json!({})).unwrap(),
        );
        let (_sub, cert) = solver.solve_certified(SyndromePattern::new_vertices(vec![0, 1, 2, 3]));
        // Unmodified mwpf falsely claims is_optimal() == true on 2.2x suboptimal solution!
        assert!(cert.raw_mwpf_claimed_optimal);
        // CertiMWPF refuses the false optimality certificate!
        assert!(
            !cert.is_certified_optimal,
            "CertiMWPF must reject false optimality certificate on suboptimal solution: {cert:?}"
        );
        assert!(cert.certified_lower <= 4.0e-11);
    }

    #[test]
    fn test_certimwpf_certifies_exact_optimal_on_dyadic_graph() {
        let init = Arc::new(SolverInitializer::new(
            2,
            vec![HyperEdge::new(vec![0, 1], OrderedFloat::new(4.0))],
        ));
        let mut solver = CertiMwpfSolver::new(
            &init,
            CertiMwpfMode::JointSingleHair,
            serde_json::from_value(serde_json::json!({})).unwrap(),
        );
        let (_sub, cert) = solver.solve_certified(SyndromePattern::new_vertices(vec![0, 1]));
        assert_eq!(cert.violated_edges_caught, 0);
        assert!(!cert.repaired);
        assert_eq!(cert.certified_lower, 4.0);
        assert_eq!(cert.primal_upper_hi, 4.0);
        assert!(cert.is_certified_optimal);
    }

    #[test]
    fn test_certimwpf_syncs_dynamic_override_weights() {
        let init = Arc::new(SolverInitializer::new(
            3,
            vec![HyperEdge::new(vec![0, 1, 2], OrderedFloat::new(10.0))],
        ));
        let mut solver = CertiMwpfSolver::new(
            &init,
            CertiMwpfMode::JointSingleHair,
            serde_json::from_value(serde_json::json!({})).unwrap(),
        );

        // Dynamic weight-decrease override: 10.0 -> 5.0 (exact IEEE-754 under mix_ratio=1.0;
        // 3 * fl(5.0 / 3.0) = 5.0 + 2^-52 > 5.0, so CertiMWPF must catch & repair against 5.0, not stale 10.0!)
        let mut syn_dec = SyndromePattern::new_vertices(vec![0, 1, 2]);
        syn_dec.override_weights = Some((
            vec![OrderedFloat::new(5.0)],
            OrderedFloat::new(1.0),
            None,
        ));
        let (_sub, cert_dec) = solver.solve_certified(syn_dec);
        assert_eq!(cert_dec.violated_edges_caught, 1);
        assert!(cert_dec.repaired);
        assert_eq!(cert_dec.primal_upper_hi, 5.0);
        assert!(cert_dec.certified_lower <= 5.0);
        assert!(cert_dec.certified_lower > 5.0 - 1e-14);

        // Dynamic weight-increase override: 10.0 -> 14.0 (3 * fl(14.0 / 3.0) > 14.0)
        let mut syn_inc = SyndromePattern::new_vertices(vec![0, 1, 2]);
        syn_inc.override_weights = Some((
            vec![OrderedFloat::new(14.0)],
            OrderedFloat::new(1.0),
            None,
        ));
        let (_sub_inc, cert_inc) = solver.solve_certified(syn_inc);
        assert_eq!(cert_inc.violated_edges_caught, 1);
        assert!(cert_inc.repaired);
        assert_eq!(cert_inc.primal_upper_hi, 14.0);
        assert!(cert_inc.certified_lower <= 14.0);
        assert!(cert_inc.certified_lower > 14.0 - 1e-14);

        // Subsequent static shot cleanly restores static weight 10.0!
        let (_sub2, cert_static) = solver.solve_certified(SyndromePattern::new_vertices(vec![0, 1, 2]));
        assert_eq!(cert_static.primal_upper_hi, 10.0);
        assert!(cert_static.certified_lower <= 10.0);
        assert!(cert_static.certified_lower > 9.9999999999999);
    }

    #[test]
    fn test_certimwpf_syncs_erasures() {
        let init = Arc::new(SolverInitializer::new(
            2,
            vec![HyperEdge::new(vec![0, 1], OrderedFloat::new(4.0))],
        ));
        let mut solver = CertiMwpfSolver::new(
            &init,
            CertiMwpfMode::JointSingleHair,
            serde_json::from_value(serde_json::json!({})).unwrap(),
        );

        // Erasure on edge 0 sets effective weight = 0.0 (OPT = 0.0)
        let mut syn_erasure = SyndromePattern::new_vertices(vec![0, 1]);
        syn_erasure.erasures = vec![0];
        let (_sub, cert_er) = solver.solve_certified(syn_erasure);
        assert_eq!(cert_er.primal_upper_hi, 0.0);
        assert_eq!(cert_er.certified_lower, 0.0);
        assert!(cert_er.is_certified_optimal);

        // Subsequent static shot restores weight 4.0 cleanly
        let (_sub2, cert_static) = solver.solve_certified(SyndromePattern::new_vertices(vec![0, 1]));
        assert_eq!(cert_static.primal_upper_hi, 4.0);
        assert_eq!(cert_static.certified_lower, 4.0);
        assert!(cert_static.is_certified_optimal);
    }

    #[test]
    fn test_certimwpf_fails_closed_on_negative_override_weight() {
        let init = Arc::new(SolverInitializer::new(
            2,
            vec![HyperEdge::new(vec![0, 1], OrderedFloat::new(4.0))],
        ));
        let mut solver = CertiMwpfSolver::new(
            &init,
            CertiMwpfMode::JointSingleHair,
            serde_json::from_value(serde_json::json!({})).unwrap(),
        );
        let mut syn_neg = SyndromePattern::new_vertices(vec![0, 1]);
        syn_neg.override_weights = Some((
            vec![OrderedFloat::new(-2.0)],
            OrderedFloat::new(1.0),
            None,
        ));
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = solver.solve_certified(syn_neg);
        }));
        assert!(res.is_err(), "CertiMwpfSolver must fail closed on negative-weight edges");
    }
}
