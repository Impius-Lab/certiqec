#![forbid(unsafe_code)]

//! `certitesseract_crate`: Certified `#![forbid(unsafe_code)]` Rust kernel for
//! Google Quantum AI's `quantumlib/tesseract-decoder` A* heuristic admissibility
//! and exact cross-multiplication priority-queue ordering.
//!
//! Matches `repro_cpp/certi_detcost.h` bit-for-bit (`f64::to_bits()`) without
//! modifying the global CPU FPU rounding mode.

pub mod lift_kernels;

use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashSet};

/// Rump's subnormal floor constant for unconditional IEEE-754 soundness.
pub const CERTI_ETA: f64 = 1.0e-300;
pub const CERTI_SUBNORMAL_GUARD: f64 = 1.0e-290;

/// Canonical non-overlapping double-double pair `(hi, lo)` representing `hi + lo` in R.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TwoVal {
    pub hi: f64,
    pub lo: f64,
}

/// Knuth error-free `TwoSum`: for finite `a, b` without overflow, `a + b == hi + lo` in R.
#[inline]
pub fn two_sum(a: f64, b: f64) -> TwoVal {
    let s = a + b;
    let v = s - a;
    let e = (a - (s - v)) + (b - v);
    TwoVal { hi: s, lo: e }
}

/// Dekker/Veltkamp `QuickTwoSum` (requires `|a| >= |b|`).
#[inline]
pub fn quick_two_sum(a: f64, b: f64) -> TwoVal {
    let s = a + b;
    let e = b - (s - a);
    TwoVal { hi: s, lo: e }
}

/// Error-free `TwoProd` via IEEE-754 `f64::mul_add` (single exact rounding):
/// for finite normal `a, b` without overflow/underflow, `a * b == hi + lo` in R.
#[inline]
pub fn two_prod(a: f64, b: f64) -> TwoVal {
    let p = a * b;
    let e = a.mul_add(b, -p);
    TwoVal { hi: p, lo: e }
}

/// Compensated 106-bit double-double accumulation: `(hi, lo) + x`.
#[inline]
pub fn dd_add_scalar(acc: TwoVal, x: f64) -> TwoVal {
    let s = two_sum(acc.hi, x);
    let t = acc.lo + s.lo;
    quick_two_sum(s.hi, t)
}

/// Exact total-order comparison of two canonical double-double pairs.
#[inline]
pub fn dd_cmp(a: TwoVal, b: TwoVal) -> Ordering {
    match a.hi.total_cmp(&b.hi) {
        Ordering::Equal => a.lo.total_cmp(&b.lo),
        ord => ord,
    }
}

/// Portable downward-rounded (`RTN`) IEEE-754 addition: `add_down(a, b) <= a + b` in R.
/// Matches `certitesseract::add_down` in `certi_detcost.h` bit-for-bit.
#[inline]
pub fn add_down(a: f64, b: f64) -> f64 {
    if !a.is_finite() || !b.is_finite() {
        return a + b;
    }
    let ts = two_sum(a, b);
    if !ts.hi.is_finite() {
        return if ts.hi > 0.0 { f64::MAX } else { ts.hi };
    }
    let mut res = ts.hi;
    if !ts.lo.is_finite() || ts.lo < 0.0 {
        res = res.next_down();
    }
    if res.abs() < CERTI_SUBNORMAL_GUARD && a != 0.0 && b != 0.0 {
        res -= CERTI_ETA;
    }
    res
}

/// Downward-rounded addition clamped at `0.0` for non-negative costs.
#[inline]
pub fn add_down_nonneg(a: f64, b: f64) -> f64 {
    if !a.is_finite() || !b.is_finite() {
        return a + b;
    }
    let r = add_down(a, b);
    if r < 0.0 {
        0.0
    } else {
        r
    }
}

/// Portable downward-rounded (`RTN`) subtraction: `sub_down(a, b) <= a - b` in R.
#[inline]
pub fn sub_down(a: f64, b: f64) -> f64 {
    add_down(a, -b)
}

/// Downward-rounded subtraction clamped at `0.0` for non-negative heuristic totals.
#[inline]
pub fn sub_down_nonneg(a: f64, b: f64) -> f64 {
    if !a.is_finite() || !b.is_finite() {
        return a - b;
    }
    let r = sub_down(a, b);
    if r < 0.0 {
        0.0
    } else {
        r
    }
}

/// Portable downward-rounded (`RTN`) division: `div_down(a, k) <= a / k` in R,
/// for finite `a` and positive integer `k >= 1` (`u32`, exact in `f64`).
/// Matches `certitesseract::div_down` in `certi_detcost.h` bit-for-bit.
#[inline]
pub fn div_down(a: f64, k: u32) -> f64 {
    if k == 0 {
        return f64::INFINITY;
    }
    if !a.is_finite() {
        return a;
    }
    if a == 0.0 {
        return 0.0;
    }
    if k == 1 {
        return a;
    }
    let kd = f64::from(k);
    let mut q = a / kd;
    if !q.is_finite() {
        return if q > 0.0 { f64::MAX } else { q };
    }
    if a.abs() < CERTI_SUBNORMAL_GUARD {
        let lo = q.next_down() - CERTI_ETA;
        if a > 0.0 && lo < 0.0 {
            return 0.0;
        }
        return lo;
    }
    let rem = (-q).mul_add(kd, a);
    if !rem.is_finite() || rem < 0.0 {
        q = q.next_down();
    }
    if a > 0.0 && q < 0.0 {
        return 0.0;
    }
    q
}

#[cold]
#[inline(never)]
fn exact_ratio_cmp_tie_cold(
    mut wa: f64,
    ka: f64,
    mut wb: f64,
    kb: f64,
    mut p_lhs: f64,
    mut p_rhs: f64,
) -> Ordering {
    if !p_lhs.is_finite() || !p_rhs.is_finite() {
        const SCALE_DOWN: f64 = f64::from_bits(0x3df0_0000_0000_0000); // exact 2^-32
        wa *= SCALE_DOWN;
        wb *= SCALE_DOWN;
        p_lhs = wa * kb;
        p_rhs = wb * ka;
        if p_lhs < p_rhs {
            return Ordering::Less;
        }
        if p_lhs > p_rhs {
            return Ordering::Greater;
        }
    } else if (wa != 0.0 || wb != 0.0)
        && (wa.abs() < CERTI_SUBNORMAL_GUARD || wb.abs() < CERTI_SUBNORMAL_GUARD)
    {
        const SCALE_UP: f64 = f64::from_bits(0x43f0_0000_0000_0000); // exact 2^+64
        wa *= SCALE_UP;
        wb *= SCALE_UP;
        p_lhs = wa * kb;
        p_rhs = wb * ka;
        if p_lhs < p_rhs {
            return Ordering::Less;
        }
        if p_lhs > p_rhs {
            return Ordering::Greater;
        }
    }
    let e_lhs = wa.mul_add(kb, -p_lhs);
    let e_rhs = wb.mul_add(ka, -p_rhs);
    e_lhs.total_cmp(&e_rhs)
}

/// Exact cross-multiplication comparison of `w_a / k_a` vs `w_b / k_b` in R.
/// Matches `certitesseract::exact_ratio_cmp` in `certi_detcost.h` bit-for-bit.
/// By monotonicity of IEEE-754 RN (including single-sided overflow to `±INF`),
/// `p_lhs < p_rhs` and `p_lhs > p_rhs` are exact; both-overflow, subnormal,
/// and 106-bit FMA residuals run strictly on ties in `exact_ratio_cmp_tie_cold`.
#[inline]
pub fn exact_ratio_cmp(w_a: f64, k_a: u32, w_b: f64, k_b: u32) -> Ordering {
    let a_inf = w_a.is_infinite();
    let b_inf = w_b.is_infinite();
    if a_inf || b_inf {
        if a_inf && b_inf {
            return w_a.total_cmp(&w_b);
        }
        return if a_inf {
            if w_a > 0.0 {
                Ordering::Greater
            } else {
                Ordering::Less
            }
        } else if w_b > 0.0 {
            Ordering::Less
        } else {
            Ordering::Greater
        };
    }
    let kb = f64::from(k_b);
    let ka = f64::from(k_a);
    let p_lhs = w_a * kb;
    let p_rhs = w_b * ka;
    if p_lhs < p_rhs {
        return Ordering::Less;
    }
    if p_lhs > p_rhs {
        return Ordering::Greater;
    }
    exact_ratio_cmp_tie_cold(w_a, ka, w_b, kb, p_lhs, p_rhs)
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DetectorCostTuple {
    pub error_blocked: bool,
    pub detectors_count: u32,
}

#[derive(Debug, Clone)]
pub struct DemError {
    pub likelihood_cost: f64,
    pub detectors: Vec<usize>,
    pub observables: Vec<usize>,
}

/// Certified A* Priority-Queue Node separating exact 106-bit `g` from downward-rounded `h_lo`.
#[derive(Debug, Clone, Copy)]
pub struct CertiAStarNode {
    pub cost_hi: f64,
    pub cost_lo: f64,
    pub g_hi: f64,
    pub g_lo: f64,
    pub g_lo_bound: f64,
    pub h_lo: f64,
    pub num_dets: usize,
    pub depth: usize,
    pub error_chain_idx: Option<usize>,
}

impl CertiAStarNode {
    /// Strict ordering matching `certitesseract::CertiAStarNode::operator>` in `certi_detcost.h`.
    /// Note: in a min-heap (`BinaryHeap<Reverse<CertiAStarNode>>`), smaller `Ord` is popped first.
    /// On exact `(cost_hi, cost_lo)` ties, larger `num_dets` is popped BEFORE `num_dets == 0`
    /// (preserving Tesseract's non-goal-first tie-breaking).
    #[inline]
    pub fn cmp_priority(&self, other: &Self) -> Ordering {
        match self.cost_hi.total_cmp(&other.cost_hi) {
            Ordering::Equal => match self.cost_lo.total_cmp(&other.cost_lo) {
                Ordering::Equal => other.num_dets.cmp(&self.num_dets),
                ord => ord,
            },
            ord => ord,
        }
    }
}

impl PartialEq for CertiAStarNode {
    fn eq(&self, other: &Self) -> bool {
        self.cmp_priority(other) == Ordering::Equal
    }
}

impl Eq for CertiAStarNode {}

impl PartialOrd for CertiAStarNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for CertiAStarNode {
    fn cmp(&self, other: &Self) -> Ordering {
        self.cmp_priority(other)
    }
}

#[derive(Debug, Clone)]
struct ErrorChainNode {
    error_index: usize,
    min_detector: usize,
    parent_idx: Option<usize>,
}

#[derive(Debug, Clone)]
pub struct CertiDecodeResult {
    pub predicted_errors: Vec<usize>,
    pub observables: Vec<usize>,
    pub exact_cost: TwoVal,
    pub low_confidence: bool,
    pub num_pq_pushed: usize,
}

/// Certified drop-in `CertiDetCost` & A* search engine in pure `#![forbid(unsafe_code)]` Rust.
#[derive(Debug, Clone)]
pub struct CertiDetCost {
    pub num_detectors: usize,
    pub errors: Vec<DemError>,
    pub error_costs: Vec<f64>,
    pub error_degrees: Vec<u32>,
    pub d2e: Vec<Vec<usize>>,
    pub eneighbors: Vec<Vec<usize>>,
    pub det_penalty: f64,
    pub all_nonneg_costs: bool,
}

impl CertiDetCost {
    pub fn new(num_detectors: usize, errors: Vec<DemError>, det_penalty: f64) -> Self {
        let ne = errors.len();
        let mut d2e = vec![Vec::new(); num_detectors];
        let mut error_costs = Vec::with_capacity(ne);
        let mut error_degrees = Vec::with_capacity(ne);
        let mut all_nonneg_costs = det_penalty >= 0.0;

        for (ei, err) in errors.iter().enumerate() {
            if err.likelihood_cost < 0.0 {
                all_nonneg_costs = false;
            }
            error_costs.push(err.likelihood_cost);
            error_degrees.push(err.detectors.len().max(1) as u32);
            for &d in &err.detectors {
                d2e[d].push(ei);
            }
        }

        // Exact cross-multiplication sorting of `d2e[d]` (zero division-sort discrepancy!).
        for list in &mut d2e {
            list.sort_by(|&a, &b| {
                exact_ratio_cmp(
                    error_costs[a],
                    error_degrees[a],
                    error_costs[b],
                    error_degrees[b],
                )
                .then_with(|| a.cmp(&b))
            });
        }

        // Precompute `eneighbors[ei]` matching `tesseract.cc:358-373`.
        let mut eneighbors = vec![Vec::new(); ne];
        for (ei, err) in errors.iter().enumerate() {
            let mut own = vec![false; num_detectors];
            for &d in &err.detectors {
                own[d] = true;
            }
            let mut seen = vec![false; num_detectors];
            for &d in &err.detectors {
                for &oei in &d2e[d] {
                    for &od in &errors[oei].detectors {
                        if !own[od] && !seen[od] {
                            seen[od] = true;
                            eneighbors[ei].push(od);
                        }
                    }
                }
            }
            eneighbors[ei].sort_unstable();
        }

        Self {
            num_detectors,
            errors,
            error_costs,
            error_degrees,
            d2e,
            eneighbors,
            det_penalty,
            all_nonneg_costs,
        }
    }

    /// Certified downward-rounded per-detector lower bound (`RTN`),
    /// exact mirror of `certitesseract::certi_get_detcost`.
    pub fn get_detcost(&self, d: usize, tuples: &[DetectorCostTuple]) -> f64 {
        let mut min_cost = f64::INFINITY;
        let mut min_det_count = u32::MAX;

        for &ei in &self.d2e[d] {
            let w = self.error_costs[ei];
            let deg = self.error_degrees[ei];
            if !min_cost.is_infinite()
                && exact_ratio_cmp(w, deg, min_cost, min_det_count) != Ordering::Less
            {
                break;
            }
            let dct = tuples[ei];
            if !dct.error_blocked && dct.detectors_count > 0 {
                if min_cost.is_infinite()
                    || exact_ratio_cmp(w, dct.detectors_count, min_cost, min_det_count)
                        == Ordering::Less
                {
                    min_cost = w;
                    min_det_count = dct.detectors_count;
                }
            }
        }

        if min_cost.is_infinite() {
            return f64::INFINITY;
        }
        let q_lo = div_down(min_cost, min_det_count);
        if self.det_penalty != 0.0 {
            add_down(q_lo, self.det_penalty)
        } else {
            q_lo
        }
    }

    /// Certified initial heuristic lower bound `h_lo(S) <= h*(S)`.
    pub fn initial_heuristic(&self, detections: &[usize]) -> f64 {
        let mut tuples = vec![DetectorCostTuple::default(); self.errors.len()];
        for &d in detections {
            for &ei in &self.d2e[d] {
                tuples[ei].detectors_count += 1;
            }
        }
        let mut h_lo = 0.0;
        for &d in detections {
            let dc = self.get_detcost(d, &tuples);
            if dc.is_infinite() {
                return f64::INFINITY;
            }
            h_lo = add_down_nonneg(h_lo, dc);
        }
        h_lo
    }

    /// Certified A* decoder matching `CertiTesseractDecoder::decode_to_errors_with_graph`.
    pub fn decode_astar(
        &self,
        detections: &[usize],
        det_beam: usize,
        pqlimit: usize,
        no_revisit_dets: bool,
    ) -> CertiDecodeResult {
        if detections.is_empty() {
            return CertiDecodeResult {
                predicted_errors: Vec::new(),
                observables: Vec::new(),
                exact_cost: TwoVal { hi: 0.0, lo: 0.0 },
                low_confidence: false,
                num_pq_pushed: 0,
            };
        }

        let mut initial_detectors = vec![false; self.num_detectors];
        let mut initial_tuples = vec![DetectorCostTuple::default(); self.errors.len()];
        for &d in detections {
            initial_detectors[d] = true;
            for &ei in &self.d2e[d] {
                initial_tuples[ei].detectors_count += 1;
            }
        }

        let mut initial_h_lo = 0.0;
        for &d in detections {
            let dc = self.get_detcost(d, &initial_tuples);
            if dc.is_infinite() {
                return CertiDecodeResult {
                    predicted_errors: Vec::new(),
                    observables: Vec::new(),
                    exact_cost: TwoVal { hi: 0.0, lo: 0.0 },
                    low_confidence: true,
                    num_pq_pushed: 0,
                };
            }
            initial_h_lo = add_down_nonneg(initial_h_lo, dc);
        }

        let mut arena: Vec<ErrorChainNode> = Vec::new();
        let mut pq: BinaryHeap<Reverse<CertiAStarNode>> = BinaryHeap::new();
        let mut visited: HashSet<Vec<bool>> = HashSet::new();

        let mut min_num_dets = detections.len();
        let mut max_num_dets = min_num_dets.saturating_add(det_beam);

        pq.push(Reverse(CertiAStarNode {
            cost_hi: initial_h_lo,
            cost_lo: 0.0,
            g_hi: 0.0,
            g_lo: 0.0,
            g_lo_bound: 0.0,
            h_lo: initial_h_lo,
            num_dets: min_num_dets,
            depth: 0,
            error_chain_idx: None,
        }));
        let mut num_pq_pushed = 1usize;

        while let Some(Reverse(node)) = pq.pop() {
            if node.num_dets > max_num_dets {
                continue;
            }

            let mut detectors = initial_detectors.clone();
            let mut tuples = vec![DetectorCostTuple::default(); self.errors.len()];
            let mut walker = node.error_chain_idx;
            while let Some(idx) = walker {
                let cn = &arena[idx];
                for &oei in &self.d2e[cn.min_detector] {
                    tuples[oei].error_blocked = true;
                    if oei == cn.error_index {
                        break;
                    }
                }
                for &d in &self.errors[cn.error_index].detectors {
                    detectors[d] = !detectors[d];
                }
                walker = cn.parent_idx;
            }

            if node.num_dets == 0 {
                let mut predicted_errors = vec![0usize; node.depth];
                let mut w = node.error_chain_idx;
                for i in 0..node.depth {
                    let idx = w.expect("chain depth consistent");
                    predicted_errors[node.depth - 1 - i] = arena[idx].error_index;
                    w = arena[idx].parent_idx;
                }
                let mut obs_set = HashSet::new();
                for &ei in &predicted_errors {
                    for &o in &self.errors[ei].observables {
                        if !obs_set.insert(o) {
                            obs_set.remove(&o);
                        }
                    }
                }
                let mut observables: Vec<usize> = obs_set.into_iter().collect();
                observables.sort_unstable();
                return CertiDecodeResult {
                    predicted_errors,
                    observables,
                    exact_cost: TwoVal {
                        hi: node.g_hi,
                        lo: node.g_lo,
                    },
                    low_confidence: false,
                    num_pq_pushed,
                };
            }

            if no_revisit_dets && !visited.insert(detectors.clone()) {
                continue;
            }

            if node.num_dets < min_num_dets {
                min_num_dets = node.num_dets;
                max_num_dets = max_num_dets.min(min_num_dets.saturating_add(det_beam));
            }

            for (d, &active) in detectors.iter().enumerate() {
                if !active {
                    continue;
                }
                for &ei in &self.d2e[d] {
                    tuples[ei].detectors_count += 1;
                }
            }

            let min_detector = detectors
                .iter()
                .position(|&a| a)
                .expect("non-goal has >= 1 active detector");

            let mut next_tuples = tuples.clone();
            let mut prev_ei: Option<usize> = None;
            let mut det_cost_cache = vec![-1.0_f64; self.num_detectors];

            for &ei in &self.d2e[min_detector] {
                if tuples[ei].error_blocked {
                    continue;
                }
                if let Some(pei) = prev_ei {
                    for &d in &self.errors[pei].detectors {
                        let fired: i32 = if detectors[d] { 1 } else { -1 };
                        for &oei in &self.d2e[d] {
                            next_tuples[oei].detectors_count =
                                (next_tuples[oei].detectors_count as i32 + fired) as u32;
                        }
                    }
                }
                prev_ei = Some(ei);

                let mut next_detectors = detectors.clone();
                next_tuples[ei].error_blocked = true;
                let mut next_num_dets = node.num_dets as isize;
                for &d in &self.errors[ei].detectors {
                    next_detectors[d] = !next_detectors[d];
                    let fired: i32 = if next_detectors[d] { 1 } else { -1 };
                    next_num_dets += fired as isize;
                    for &oei in &self.d2e[d] {
                        next_tuples[oei].detectors_count =
                            (next_tuples[oei].detectors_count as i32 + fired) as u32;
                    }
                }
                let next_num_dets = next_num_dets as usize;
                if next_num_dets > max_num_dets {
                    continue;
                }
                if no_revisit_dets && visited.contains(&next_detectors) {
                    continue;
                }

                let w_ei = self.error_costs[ei];
                let next_g = dd_add_scalar(
                    TwoVal {
                        hi: node.g_hi,
                        lo: node.g_lo,
                    },
                    w_ei,
                );
                let next_g_lo_bound = add_down(node.g_lo_bound, w_ei);

                let (next_h_lo, next_cost_hi, next_cost_lo) = if next_num_dets == 0 {
                    (0.0, next_g.hi, next_g.lo)
                } else {
                    let mut h = node.h_lo;
                    let mut dead_end = false;
                    for &d in &self.errors[ei].detectors {
                        if detectors[d] {
                            if det_cost_cache[d] < 0.0 {
                                det_cost_cache[d] = self.get_detcost(d, &tuples);
                            }
                            h = sub_down(h, det_cost_cache[d]);
                        } else {
                            let dc_new = self.get_detcost(d, &next_tuples);
                            if dc_new.is_infinite() {
                                dead_end = true;
                                break;
                            }
                            h = add_down(h, dc_new);
                        }
                    }
                    if !dead_end {
                        for &od in &self.eneighbors[ei] {
                            if !detectors[od] || !next_detectors[od] {
                                continue;
                            }
                            if det_cost_cache[od] < 0.0 {
                                det_cost_cache[od] = self.get_detcost(od, &tuples);
                            }
                            let dc_new = self.get_detcost(od, &next_tuples);
                            if dc_new.is_infinite() {
                                dead_end = true;
                                break;
                            }
                            h = sub_down(h, det_cost_cache[od]);
                            h = add_down(h, dc_new);
                        }
                    }
                    if dead_end {
                        continue;
                    }
                    if self.all_nonneg_costs && h < 0.0 {
                        h = 0.0;
                    }
                    (h, add_down(next_g_lo_bound, h), 0.0)
                };

                let new_idx = arena.len();
                arena.push(ErrorChainNode {
                    error_index: ei,
                    min_detector,
                    parent_idx: node.error_chain_idx,
                });
                pq.push(Reverse(CertiAStarNode {
                    cost_hi: next_cost_hi,
                    cost_lo: next_cost_lo,
                    g_hi: next_g.hi,
                    g_lo: next_g.lo,
                    g_lo_bound: next_g_lo_bound,
                    h_lo: next_h_lo,
                    num_dets: next_num_dets,
                    depth: node.depth + 1,
                    error_chain_idx: Some(new_idx),
                }));
                num_pq_pushed += 1;
                if num_pq_pushed > pqlimit {
                    return CertiDecodeResult {
                        predicted_errors: Vec::new(),
                        observables: Vec::new(),
                        exact_cost: TwoVal { hi: 0.0, lo: 0.0 },
                        low_confidence: true,
                        num_pq_pushed,
                    };
                }
            }
        }

        CertiDecodeResult {
            predicted_errors: Vec::new(),
            observables: Vec::new(),
            exact_cost: TwoVal { hi: 0.0, lo: 0.0 },
            low_confidence: true,
            num_pq_pushed,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn test_admissibility_k3_5_6_7_no_violation() {
        let cases = [
            (3usize, 0.02_f64),
            (5usize, 0.0025_f64),
            (6usize, 0.002_f64),
            (7usize, 0.0005_f64),
        ];
        for (k, p) in cases {
            let w = -(p / (1.0 - p)).ln();
            let dets: Vec<usize> = (0..k).collect();
            let dec = CertiDetCost::new(
                k,
                vec![DemError {
                    likelihood_cost: w,
                    detectors: dets.clone(),
                    observables: vec![],
                }],
                0.0,
            );
            let h_lo = dec.initial_heuristic(&dets);
            assert!(
                h_lo <= w,
                "k={k} p={p}: h_lo={h_lo:.17e} exceeded w={w:.17e}"
            );
            // Also confirm raw RN sum WOULD have violated admissibility!
            let q_rn = w / (k as f64);
            let mut sum_rn = 0.0;
            for _ in 0..k {
                sum_rn += q_rn;
            }
            assert!(
                sum_rn > w,
                "expected RN witness k={k} p={p} to violate admissibility"
            );
        }
    }

    #[test]
    fn test_suboptimal_astar_witness_fixed_by_certi() {
        // Minimal 4-detector / 3-error witness (k_rem = 3)
        let p1 = 0.01_f64;
        let p2 = 0.002_f64;
        let w1 = -(p1 / (1.0 - p1)).ln();
        let w2 = -(p2 / (1.0 - p2)).ln();
        let w_opt = dd_add_scalar(TwoVal { hi: w1, lo: 0.0 }, w2);
        let w_bad = w_opt.hi.next_up().next_up();

        let dec = CertiDetCost::new(
            4,
            vec![
                DemError {
                    likelihood_cost: w_bad,
                    detectors: vec![0, 1, 2, 3],
                    observables: vec![0],
                },
                DemError {
                    likelihood_cost: w1,
                    detectors: vec![0],
                    observables: vec![],
                },
                DemError {
                    likelihood_cost: w2,
                    detectors: vec![1, 2, 3],
                    observables: vec![],
                },
            ],
            0.0,
        );
        let res = dec.decode_astar(&[0, 1, 2, 3], usize::MAX / 2, 200_000, true);
        assert!(!res.low_confidence);
        assert_eq!(res.predicted_errors, vec![1, 2]);
        assert!(res.observables.is_empty());
        assert_eq!(dd_cmp(res.exact_cost, w_opt), Ordering::Equal);
    }

    #[test]
    fn test_d2e_exact_cross_mul_eliminates_early_break_bug() {
        let w2 = 6.2126060957515188_f64;
        let w0 = 6.2126060957515197_f64;
        let w1 = 10.354343492919199_f64;
        let dec = CertiDetCost::new(
            10,
            vec![
                DemError {
                    likelihood_cost: w0,
                    detectors: vec![0, 1, 2, 3],
                    observables: vec![],
                },
                DemError {
                    likelihood_cost: w1,
                    detectors: vec![0, 4, 5, 6, 7],
                    observables: vec![],
                },
                DemError {
                    likelihood_cost: w2,
                    detectors: vec![0, 8, 9],
                    observables: vec![],
                },
            ],
            0.0,
        );
        // Exact cross-mul order MUST put e2 (w2/3) STRICTLY BEFORE e1 (w1/5)!
        assert_eq!(dec.d2e[0], vec![0, 2, 1]);
        let tuples = vec![
            DetectorCostTuple {
                error_blocked: false,
                detectors_count: 3,
            },
            DetectorCostTuple {
                error_blocked: true,
                detectors_count: 1,
            },
            DetectorCostTuple {
                error_blocked: false,
                detectors_count: 3,
            },
        ];
        let dc = dec.get_detcost(0, &tuples);
        assert!(dc <= w2 / 3.0);
        assert_eq!(dc, div_down(w2, 3));
    }

    #[test]
    fn test_randomized_50000_admissibility_stress() {
        // Deterministic xorshift64* PRNG: zero external crates required.
        let mut state: u64 = 0x5EED_C0DE_2026_5B01;
        let mut next_u64 = || -> u64 {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            state.wrapping_mul(0x2545_F491_4F6C_DD1D)
        };
        let ks = [1u32, 2, 3, 4, 5, 6, 7, 9, 11, 13, 17, 23];
        for trial in 0..50_000usize {
            let r = next_u64();
            let k = ks[trial % ks.len()];
            // Mix QEC log-likelihood scales, extreme normals, and subnormal regime.
            let w = match trial % 10 {
                0 => f64::from_bits((r & 0x000F_FFFF_FFFF_FFFF) | 0x0000_0000_0000_0001), // subnormal
                1 => (r as f64 / u64::MAX as f64) * 1.0e-295, // near-subnormal
                _ => {
                    let p = 1.0e-9 + (r as f64 / u64::MAX as f64) * 0.49;
                    -(p / (1.0 - p)).ln()
                }
            };
            let q_lo = div_down(w, k);
            let mut sum_lo = 0.0_f64;
            for _ in 0..k {
                sum_lo = add_down_nonneg(sum_lo, q_lo);
            }
            assert!(
                sum_lo <= w,
                "trial {trial}: sum_lo={sum_lo:.17e} > w={w:.17e} for k={k}"
            );
            // Also verify `q_lo * k <= w` in exact 106-bit arithmetic for normal w >= 1e-290
            if w >= CERTI_SUBNORMAL_GUARD {
                let prod = two_prod(q_lo, f64::from(k));
                assert!(
                    dd_cmp(prod, TwoVal { hi: w, lo: 0.0 }) != Ordering::Greater,
                    "trial {trial}: exact prod ({:.17e}, {:.17e}) > w={w:.17e}",
                    prod.hi,
                    prod.lo
                );
            }
        }
    }

    #[test]
    fn test_bit_exact_parity_with_cpp_certi_detcost_header() {
        let parity_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("repro_cpp")
            .join("cpp_parity_vectors.json");
        let text = std::fs::read_to_string(&parity_path)
            .expect("cpp_parity_vectors.json must exist (generated by repro_O3)");

        // Minimal zero-dependency parser for the flat JSON integer/object arrays produced by C++.
        let parse_u64_field = |obj: &str, key: &str| -> u64 {
            let pat = format!("\"{key}\":");
            let idx = obj.find(&pat).expect("missing key") + pat.len();
            let rest = obj[idx..].trim_start();
            let end = rest
                .find(|c: char| !c.is_ascii_digit() && c != '-')
                .unwrap_or(rest.len());
            rest[..end].parse::<u64>().expect("parse u64")
        };
        let parse_i32_field = |obj: &str, key: &str| -> i32 {
            let pat = format!("\"{key}\":");
            let idx = obj.find(&pat).expect("missing key") + pat.len();
            let rest = obj[idx..].trim_start();
            let end = rest
                .find(|c: char| !c.is_ascii_digit() && c != '-')
                .unwrap_or(rest.len());
            rest[..end].parse::<i32>().expect("parse i32")
        };
        let extract_section_objects = |section: &str| -> Vec<String> {
            let pat = format!("\"{section}\":");
            let start = text.find(&pat).expect("missing section") + pat.len();
            let arr_start = text[start..].find('[').expect("[") + start + 1;
            let arr_end = text[arr_start..].find(']').expect("]") + arr_start;
            let body = &text[arr_start..arr_end];
            let mut objs = Vec::new();
            let mut cur = 0;
            while let Some(o) = body[cur..].find('{') {
                let abs_o = cur + o;
                let c = body[abs_o..].find('}').expect("}");
                objs.push(body[abs_o..=abs_o + c].to_string());
                cur = abs_o + c + 1;
            }
            objs
        };

        let div_objs = extract_section_objects("div_down_cases");
        assert!(div_objs.len() >= 100);
        for obj in &div_objs {
            let w = f64::from_bits(parse_u64_field(obj, "w_bits"));
            let k = parse_u64_field(obj, "k") as u32;
            let expected = parse_u64_field(obj, "div_down_bits");
            let got = div_down(w, k).to_bits();
            assert_eq!(got, expected, "div_down mismatch on w={w:.17e}, k={k}");
        }

        let add_objs = extract_section_objects("add_sub_cases");
        assert!(add_objs.len() >= 10);
        for obj in &add_objs {
            let a = f64::from_bits(parse_u64_field(obj, "a_bits"));
            let b = f64::from_bits(parse_u64_field(obj, "b_bits"));
            let ts = two_sum(a, b);
            assert_eq!(ts.hi.to_bits(), parse_u64_field(obj, "two_sum_hi_bits"));
            assert_eq!(ts.lo.to_bits(), parse_u64_field(obj, "two_sum_lo_bits"));
            assert_eq!(
                add_down(a, b).to_bits(),
                parse_u64_field(obj, "add_down_bits")
            );
            assert_eq!(
                sub_down(a, b).to_bits(),
                parse_u64_field(obj, "sub_down_bits")
            );
        }

        let ratio_objs = extract_section_objects("ratio_cmp_cases");
        assert!(ratio_objs.len() >= 8);
        for obj in &ratio_objs {
            let wa = f64::from_bits(parse_u64_field(obj, "wa_bits"));
            let ka = parse_u64_field(obj, "ka") as u32;
            let wb = f64::from_bits(parse_u64_field(obj, "wb_bits"));
            let kb = parse_u64_field(obj, "kb") as u32;
            let expected = parse_i32_field(obj, "cmp");
            let got = match exact_ratio_cmp(wa, ka, wb, kb) {
                Ordering::Less => -1,
                Ordering::Equal => 0,
                Ordering::Greater => 1,
            };
            assert_eq!(got, expected, "exact_ratio_cmp mismatch");
        }
    }

    #[test]
    fn test_lift_kernels_invariants() {
        use lift_kernels::*;
        assert_eq!(certi_detcost_floor_u128(100, 3), 33);
        assert!(certi_admissibility_sum3_u128(100) <= 100);
        assert!(certi_admissibility_sum5_u128(104) <= 104);
        assert!(certi_cross_mul_le_u128(10, 3, 17, 5));
        assert!(!certi_cross_mul_le_u128(17, 5, 10, 3));
        assert!(certi_astar_frontier_precedes_subopt_u128(10, 20, 30, 31));
        assert_eq!(
            certi_ieee754_canon_key_u128(0),
            certi_ieee754_canon_key_u128(1u64 << 63)
        );
    }

    #[test]
    fn test_r1_regression_exact_ratio_cmp_overflow_and_subnormal_and_add_down_max() {
        // R1 repro: (1e308, 3) vs (1.5e308, 5) -> 1e308/3 = 3.333e307 > 1.5e308/5 = 3.0e307!
        assert_eq!(exact_ratio_cmp(1.0e308, 3, 1.5e308, 5), Ordering::Greater);
        assert_eq!(exact_ratio_cmp(1.5e308, 5, 1.0e308, 3), Ordering::Less);
        assert_eq!(exact_ratio_cmp(-1.0e308, 3, -1.5e308, 5), Ordering::Less);
        assert_eq!(exact_ratio_cmp(1.0e308, 3, 1.0e-308, 5), Ordering::Greater);
        assert_eq!(exact_ratio_cmp(1.0e308, u32::MAX, 1.0e308, u32::MAX), Ordering::Equal);
        assert_eq!(
            exact_ratio_cmp(1.0e308, u32::MAX - 1, 1.0e308, u32::MAX),
            Ordering::Greater
        );
        // Subnormal exact tie & inequality
        let tiny = f64::from_bits(1);
        assert_eq!(exact_ratio_cmp(tiny, 3, 2.0 * tiny, 6), Ordering::Equal);
        assert_eq!(exact_ratio_cmp(tiny, 3, 2.0 * tiny, 5), Ordering::Less);
        // Strict weak ordering check on large weights near f64::MAX
        let mut items = vec![
            (1.0e308_f64, 3u32),
            (1.5e308_f64, 5u32),
            (1.2e308_f64, 4u32),
            (1.0e308_f64, 2u32),
        ];
        items.sort_by(|&(wa, ka), &(wb, kb)| exact_ratio_cmp(wa, ka, wb, kb));
        for pair in items.windows(2) {
            assert_ne!(
                exact_ratio_cmp(pair[0].0, pair[0].1, pair[1].0, pair[1].1),
                Ordering::Greater
            );
        }
        // `add_down` near f64::MAX must stay <= exact sum (never overshoot to +inf)
        let s = add_down(1.0e308, 5.0e307);
        assert!(s.is_finite() && s <= 1.5e308);
    }
}
