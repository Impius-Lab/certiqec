//! Live Phase-0 Kill-Gate (`KG-4E-0`) bug reproducers against unmodified
//! upstream `yuewuo/mwpf v0.2.19` (`f64_weight`) and `yuewuo/fusion-blossom v0.2.13` (`i32_weight`).
//!
//! All tests run in BOTH debug (`cargo test`) and release (`cargo test --release`) modes.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Zero;

/// Decode a finite IEEE-754 `f64` into its **exact** mathematical rational value
/// `(-1)^sign * mantissa * 2^exp` without any decimal rounding.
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
        // Subnormal: value = (-1)^s * frac * 2^(-1074)
        (frac, -1074)
    } else {
        // Normal: value = (-1)^s * (2^52 + frac) * 2^(raw_exp - 1023 - 52)
        ((1u64 << 52) | frac, raw_exp - 1075)
    };
    let mut num = BigInt::from(mantissa);
    if sign {
        num = -num;
    }
    if exp >= 0 {
        let shift = BigInt::from(1u8) << (exp as usize);
        BigRational::from_integer(num * shift)
    } else {
        let denom = BigInt::from(1u8) << ((-exp) as usize);
        BigRational::new(num, denom)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cmp::{Ordering, Reverse};
    use std::collections::{HashMap, HashSet};
    use std::hash::{DefaultHasher, Hash, Hasher};
    use std::sync::Arc;

    use mwpf::dual_module::{DualModuleImpl, DualModuleInterfacePtr};
    use mwpf::dual_module_pq::{
        DualModulePQ, FutureEvent, FutureQueueMethods, MinBinaryHeap,
    };
    use mwpf::heapz::{Heap, RankPairingHeap};
    use mwpf::mwpf_solver::{
        SolverSerialJointSingleHair, SolverSerialPlugins, SolverSerialUnionFind, SolverTrait,
    };
    use mwpf::ordered_float::OrderedFloat;
    use mwpf::pheap::PairingHeap;
    use mwpf::plugin::{PluginImpl, RepeatStrategy};
    use mwpf::plugin_single_hair::PluginSingleHair;
    use mwpf::plugin_union_find::PluginUnionFind;
    use mwpf::util::{HyperEdge, SolverInitializer, SyndromePattern};
    use mwpf::visualize::MWPSVisualizer;
    use num_traits::ToPrimitive;

    fn make_jsh_plugins(init: &Arc<SolverInitializer>) -> SolverSerialPlugins {
        SolverSerialPlugins::new(
            init,
            Arc::new(vec![
                PluginUnionFind::entry(),
                PluginSingleHair::entry_with_strategy(RepeatStrategy::Once),
                PluginSingleHair::entry_with_strategy(RepeatStrategy::Multiple {
                    max_repetition: usize::MAX,
                }),
            ]),
            serde_json::json!({}),
        )
    }

    fn hash_of<T: Hash>(v: &T) -> u64 {
        let mut h = DefaultHasher::new();
        v.hash(&mut h);
        h.finish()
    }

    /// Reproducer 1 (mwpf): Non-transitive `Eq` and `Ord` in `OrderedFloat`
    /// (`EPSILON = COMP_EPSILON = 1e-10`) directly violates Rust's total-order
    /// axioms and corrupts `BinaryHeap`, `PriorityQueue`, `PairingHeap`, and
    /// `RankPairingHeap` used inside `mwpf::dual_module_pq`.
    #[test]
    fn repro_1_mwpf_non_transitive_ord_eq_and_pq_corruption() {
        let a = OrderedFloat::new(0.0);
        let b = OrderedFloat::new(6e-11);
        let c = OrderedFloat::new(1.2e-10);

        // Eq / Ord transitivity violation: a == b && b == c, yet a < c (and a != c)
        assert_eq!(a, b);
        assert_eq!(b, c);
        assert_ne!(a, c);
        assert_eq!(a.cmp(&b), Ordering::Equal);
        assert_eq!(b.cmp(&c), Ordering::Equal);
        assert_eq!(a.cmp(&c), Ordering::Less);

        // Live corruption of mwpf's own MinBinaryHeap<FutureEvent<OrderedFloat, usize>>:
        // Build a complete binary tree of depth D=12 (4095 nodes) where depth d has timestamp
        // `1.0 - d * 9e-11`. Each child differs from its parent by `9e-11 < COMP_EPSILON (1e-10)`,
        // so `OrderedFloat::cmp` returns `Equal`, halting sift-up immediately!
        // Root stays at `1.0`, while leaves hold `1.0 - 11 * 9e-11 = 1.0 - 9.9e-10` (~10x EPSILON smaller)!
        let mut heap: MinBinaryHeap<FutureEvent<OrderedFloat, usize>> = MinBinaryHeap::new();
        let depth = 12usize;
        let n = (1usize << depth) - 1;
        let mut raw_vals: Vec<(f64, usize)> = Vec::with_capacity(n);
        for idx in 0..n {
            let level = (usize::BITS - (idx + 1).leading_zeros() - 1) as usize;
            let val = 1.0_f64 - (level as f64) * 9e-11;
            raw_vals.push((val, idx));
            heap.will_happen(OrderedFloat::new(val), idx);
        }
        let mut popped_bh: Vec<f64> = Vec::with_capacity(n);
        while let Some((t, _)) = heap.pop_event() {
            popped_bh.push(t.to_f64().unwrap());
        }
        assert_eq!(popped_bh.len(), n);
        let true_min = raw_vals.iter().map(|&(v, _)| v).fold(f64::INFINITY, f64::min);
        let first_pop_bh = popped_bh[0];
        let min_err_bh = first_pop_bh - true_min;
        let max_inversion_bh = popped_bh
            .windows(2)
            .map(|w| w[0] - w[1])
            .fold(0.0_f64, f64::max);
        assert!(
            min_err_bh > 8e-10,
            "expected MinBinaryHeap root corruption (> 8e-10), got first={first_pop_bh:.12}, true_min={true_min:.12}, err={min_err_bh:e}"
        );

        // Live corruption of priority_queue::PriorityQueue (exact backing structure of DualModulePQ)
        let mut pq: priority_queue::PriorityQueue<usize, Reverse<OrderedFloat>> =
            priority_queue::PriorityQueue::new();
        for &(val, id) in &raw_vals {
            pq.push(id, Reverse(OrderedFloat::new(val)));
        }
        let mut popped_pq: Vec<f64> = Vec::with_capacity(n);
        while let Some((_, Reverse(t))) = pq.pop() {
            popped_pq.push(t.to_f64().unwrap());
        }
        let first_pop_pq = popped_pq[0];
        let min_err_pq = first_pop_pq - true_min;
        let max_inversion_pq = popped_pq
            .windows(2)
            .map(|w| w[0] - w[1])
            .fold(0.0_f64, f64::max);
        assert!(
            min_err_pq > 8e-10,
            "expected PriorityQueue root corruption (> 8e-10), got first={first_pop_pq:.12}, true_min={true_min:.12}, err={min_err_pq:e}"
        );

        // Live corruption of mwpf's bundled PairingHeap (`src/pheap`) & RankPairingHeap (`src/heapz`)
        let mut ph: PairingHeap<usize, OrderedFloat> = PairingHeap::new();
        let mut rph: RankPairingHeap<usize, OrderedFloat> = RankPairingHeap::multi_pass_min2();
        for &(val, id) in &raw_vals {
            ph.insert(id, OrderedFloat::new(val));
            rph.push(id, OrderedFloat::new(val));
        }
        let mut popped_ph = Vec::with_capacity(n);
        while let Some((_, t)) = ph.delete_min() {
            popped_ph.push(t.to_f64().unwrap());
        }
        let mut popped_rph = Vec::with_capacity(n);
        while let Some(id) = rph.pop() {
            popped_rph.push(raw_vals[id].0);
        }
        let ph_err = popped_ph[0] - true_min;
        let rph_err = popped_rph[0] - true_min;
        let inv_ph = popped_ph.windows(2).map(|w| w[0] - w[1]).fold(0.0_f64, f64::max);
        let inv_rph = popped_rph.windows(2).map(|w| w[0] - w[1]).fold(0.0_f64, f64::max);
        eprintln!(
            "[REPRO-1] BinaryHeap root_err={min_err_bh:.3e} (9.9x EPSILON!) max_inv={max_inversion_bh:.3e} | \
             PriorityQueue root_err={min_err_pq:.3e} max_inv={max_inversion_pq:.3e} | \
             PairingHeap root_err={ph_err:.3e} max_inv={inv_ph:.3e} | \
             RankPairingHeap root_err={rph_err:.3e} max_inv={inv_rph:.3e}"
        );
        assert!(
            min_err_bh > 8e-10
                && min_err_pq > 8e-10
                && (ph_err > 5e-11 || inv_ph > 5e-11 || rph_err > 5e-11 || inv_rph > 5e-11),
            "expected heap corruption across BinaryHeap, PriorityQueue, and Pairing/RankPairingHeap"
        );
    }

    /// Reproducer 2 (mwpf): `Hash` / `Eq` contract breach in `OrderedFloat`.
    /// `Hash` hashes `self.0.to_bits()`, whereas `PartialEq` treats values within
    /// `EPSILON = 1e-10` as equal (and `+0.0 == -0.0` have distinct bit patterns).
    #[test]
    fn repro_2_mwpf_hash_eq_contract_breach() {
        let a = OrderedFloat::new(1.0);
        let b = OrderedFloat::new(1.0 + 5e-11);
        assert_eq!(a, b, "OrderedFloat considers 1.0 and 1.0+5e-11 equal");
        assert_ne!(hash_of(&a), hash_of(&b), "yet their hashes differ!");

        // Even exact mathematical zero breaks Hash/Eq for +0.0 vs -0.0
        let pos_zero = OrderedFloat::new(0.0);
        let neg_zero = OrderedFloat::new(-0.0);
        assert_eq!(pos_zero, neg_zero);
        assert_ne!(hash_of(&pos_zero), hash_of(&neg_zero));

        // Silent HashMap lookup miss despite a == b
        let mut map: HashMap<OrderedFloat, &'static str> = HashMap::new();
        map.insert(a.clone(), "dual_event_A");
        assert!(
            map.get(&b).is_none(),
            "HashMap fails to find equal key b when inserted under a"
        );

        // Silent duplicate equal keys in HashSet (set.len() == 2 while all elements are ==)
        let mut set: HashSet<OrderedFloat> = HashSet::new();
        assert!(set.insert(a.clone()));
        assert!(set.insert(b.clone()));
        assert_eq!(set.len(), 2, "HashSet stores duplicate equal OrderedFloat keys!");

        // Silent duplicate equal items in PriorityQueue<OrderedFloat, usize>
        let mut pq: priority_queue::PriorityQueue<OrderedFloat, usize> =
            priority_queue::PriorityQueue::new();
        pq.push(pos_zero.clone(), 10);
        pq.push(neg_zero.clone(), 20);
        assert_eq!(
            pq.len(),
            2,
            "PriorityQueue duplicates +0.0 and -0.0 despite pos_zero == neg_zero!"
        );
        eprintln!(
            "[REPRO-2] hash(1.0)={:#x} != hash(1.0+5e-11)={:#x}; HashSet.len()={}; PQ(+0,-0).len()={}",
            hash_of(&a),
            hash_of(&b),
            set.len(),
            pq.len()
        );
    }

    /// Reproducer 3 (mwpf): Unguarded `recip()` (`1.0 / 0.0 -> +inf`),
    /// `Eq` reflexivity violation (`inf != inf`), `from_float(NaN) == Some(NaN)`,
    /// and live `Ord::cmp().unwrap()` panic on `NaN` in BOTH debug and `--release`.
    #[test]
    fn repro_3_mwpf_recip_reflexivity_and_nan_panic() {
        let zero = OrderedFloat::zero();
        let inf = zero.recip();
        assert!(!inf.is_number());
        assert!(inf.to_f64().unwrap().is_infinite());

        // Eq reflexivity violation: (inf - inf).abs() is NaN, NaN < 1e-10 is false!
        assert_ne!(
            inf, inf,
            "OrderedFloat(+inf) violates Eq reflexivity (inf != inf)"
        );

        // from_float(NaN) returns Some(NaN) instead of None
        let opt_nan = OrderedFloat::from_float(f64::NAN);
        assert!(opt_nan.is_some());

        // Arithmetic on unguarded recip() produces NaN -> Ord::cmp panics via .unwrap()
        let derived_nan = inf.clone() - inf.clone();
        let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = derived_nan.cmp(&OrderedFloat::zero());
        }));
        assert!(
            panic_res.is_err(),
            "expected live Ord::cmp().unwrap() panic on NaN derived from zero.recip() - zero.recip()"
        );

        // Same panic inside PriorityQueue / BinaryHeap comparison
        let panic_heap = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut h: MinBinaryHeap<FutureEvent<OrderedFloat, usize>> = MinBinaryHeap::new();
            h.will_happen(OrderedFloat::new(1.0), 0);
            h.will_happen(OrderedFloat::from_float(f64::NAN).unwrap(), 1);
        }));
        assert!(
            panic_heap.is_err(),
            "expected live panic when NaN enters mwpf MinBinaryHeap"
        );
        eprintln!(
            "[REPRO-3] zero.recip()={} -> (inf == inf) is {}; cmp(inf-inf, 0) panicked in both debug & release!",
            inf,
            inf == inf
        );
    }

    /// Reproducer 4 (mwpf FLAGSHIP PHYSICS / POSTSELECTION KILLER):
    /// Live unsound `f64_weight` dual-constraint violation (`sum_{S: e in delta(S)} y_S > w_e`),
    /// raw `f64` weak-duality inversion (`dual_lower_bound > opt_primal`), AND
    /// false MLE optimality certification (`range.is_optimal() == true` on a strictly
    /// suboptimal primal solution!) on real QEC hypergraphs in BOTH debug & `--release`.
    #[test]
    fn repro_4_mwpf_unsound_f64_dual_violation_and_false_mle_certificate() {
        // --- Part 4A: Real physical-rate 3-body QEC hyperedge gadget (p = 0.02) ---
        // w_e = ln((1 - 0.02) / 0.02) = ln(49) = 3.8918202981106265
        // (standard physical error rate of surface / color / IBM BB codes where every
        //  data-qubit Z error flips exactly 3 X-checks!).
        // 3-body hyperedge e = {0, 1, 2} with syndrome [0, 1, 2] has exact OPT = w_e.
        let w_phys = ((1.0_f64 - 0.02_f64) / 0.02_f64).ln();
        let init_single = Arc::new(SolverInitializer::new(
            3,
            vec![HyperEdge::new(vec![0, 1, 2], OrderedFloat::new(w_phys))],
        ));
        let mut solver = make_jsh_plugins(&init_single);
        solver.solve(SyndromePattern::new_vertices(vec![0, 1, 2]));
        let (subgraph, range) = solver.subgraph_range();
        let snap = solver.snapshot(false);

        let dual_nodes = snap["dual_nodes"].as_array().unwrap();
        let mut exact_dual_sum_on_e0 = BigRational::zero();
        for dn in dual_nodes {
            let y = dn["dual_variable"].as_f64().unwrap();
            let hair = dn["hair"].as_array().unwrap();
            if hair.iter().any(|h| h.as_u64() == Some(0)) {
                exact_dual_sum_on_e0 += f64_to_exact_rational(y);
            }
        }
        let exact_w0 = f64_to_exact_rational(w_phys);
        assert!(
            exact_dual_sum_on_e0 > exact_w0,
            "expected strict exact dual feasibility violation sum(y_S) > w_0 on 3-body QEC hyperedge"
        );
        // Even raw IEEE-754 f64 `range.lower` STRICTLY EXCEEDS `range.upper == OPT`!
        let lower_f64 = range.lower.to_f64().unwrap();
        let upper_f64 = range.upper.to_f64().unwrap();
        assert_eq!(subgraph.subgraph.len(), 1);
        assert!(
            lower_f64 > upper_f64,
            "expected raw f64 weak-duality inversion lower ({lower_f64:.17}) > upper ({upper_f64:.17})"
        );
        // Yet mwpf's `is_optimal()` STILL claims optimal because |lower - upper| < 1e-10!
        assert!(range.is_optimal());

        // --- Part 4B: Multi-cluster 64-gadget 3-body hypergraph (scaled cumulative violation) ---
        let k = 64usize;
        let mut edges_k = Vec::with_capacity(k);
        let mut defects_k = Vec::with_capacity(3 * k);
        for g in 0..k {
            let base = 3 * g;
            edges_k.push(HyperEdge::new(
                vec![base, base + 1, base + 2],
                OrderedFloat::new(w_phys),
            ));
            defects_k.extend_from_slice(&[base, base + 1, base + 2]);
        }
        let init_k = Arc::new(SolverInitializer::new(3 * k, edges_k));
        let mut solver_k = SolverSerialJointSingleHair::new(&init_k, serde_json::json!({}));
        solver_k.solve(SyndromePattern::new_vertices(defects_k));
        let (_, range_k) = solver_k.subgraph_range();
        let lower_k = range_k.lower.to_f64().unwrap();
        let upper_k = range_k.upper.to_f64().unwrap();
        assert!(
            lower_k > upper_k,
            "expected cumulative weak-duality inversion on 64-cluster hypergraph: lower={lower_k:.17}, upper={upper_k:.17}"
        );

        // --- Part 4C: FALSE MLE OPTIMALITY CERTIFICATE on a STRICTLY SUBOPTIMAL primal solution! ---
        // Construct a 3-vertex triangle with 3 weight-2 edges and 1 hyperedge of weight 3,
        // scaled to soft-reweighted LLR regime `s = 4e-11` (e.g. near-erasure / BP-reweighted edges
        // where `w = ln((1-p)/p) ≈ 4e-11` for `p ≈ 0.5 - 1e-11`):
        //   e0 = {0,1} (w = 2s), e1 = {1,2} (w = 2s), e2 = {0,2} (w = 2s),
        //   e3 = {0,1,2} (w = 2.5s), syndrome = {0, 1, 2}.
        // Actually use an even cleaner gadget where UnionFind picks a strictly suboptimal
        // primal solution (gap = +0.5*s < 1e-10):
        //   4 vertices {0,1,2,3}, syndrome = {0, 1, 2, 3}:
        //   e0 = {0, 1, 2} w = 1.0 * s
        //   e1 = {1, 2, 3} w = 1.0 * s
        //   e2 = {0, 3}    w = 1.0 * s   --> {e0, e1} covers {0, 3} only? No:
        //   {0,1,2} ^ {1,2,3} = {0,3}. To cover {0,1,2,3}:
        //   Let's take 3 vertices {0, 1, 2}, syndrome = {0, 1, 2}:
        //     e0 = {0, 1}    w = 1.0 * s
        //     e1 = {1, 2}    w = 1.0 * s
        //     e2 = {0, 2}    w = 1.0 * s
        //     e3 = {0, 1, 2} w = 2.2 * s  (exact OPT = 2.2 * s: only e3 covers {0,1,2}!)
        //   Wait: {0,1} ^ {1,2} = {0,2} (only 2 defects). To make TWO valid parity factors
        //   with DIFFERENT weights where UF picks the worse one:
        //   Take 4 vertices {0, 1, 2, 3}, syndrome = {0, 1, 2, 3}:
        //     e0 = {0, 1}    w = 1.0 * s
        //     e1 = {2, 3}    w = 1.0 * s  --> Valid parity factor F_bad = {e0, e1}, weight = 2.0 * s? No, cheaper!
        //   Instead:
        //     e0 = {0, 1}    w = 1.1 * s
        //     e1 = {1, 2}    w = 0.6 * s
        //     e2 = {2, 3}    w = 1.1 * s
        //     e3 = {0, 3}    w = 0.6 * s
        //     (Wait: on 4-cycle, {e1, e3} has weight 1.2s; UF grows all 4 vertices to 0.3s,
        //      hits e1 and e3 first -> optimal.)
        //   Make a classic hypergraph where UF fails to find OPT:
        //   4 vertices {0, 1, 2, 3}, syndrome = {0, 1, 2, 3}:
        //     e0 = {0, 1, 2} w = 1.5 * s   (grows at rate 3 -> tight at t = 0.5 * s!)
        //     e1 = {3}       w = 1.4 * s   (1-body boundary edge, grows at rate 1 -> tight at t = 1.4 * s)
        //     e2 = {0, 1}    w = 1.1 * s   (grows at rate 2 -> tight at t = 0.55 * s)
        //     e3 = {2, 3}    w = 1.1 * s   (grows at rate 2 -> tight at t = 0.55 * s)
        //   Check exact valid parity factors covering {0, 1, 2, 3}:
        //     F_opt = {e2, e3}: {0,1} ^ {2,3} = {0,1,2,3}, weight = 2.2 * s
        //     F_sub = {e0, e1}: {0,1,2} ^ {3} = {0,1,2,3}, weight = 2.9 * s (STRICTLY SUBOPTIMAL by +0.7*s!)
        //   Check what happens with s = 1.0e-10 (e0 = 1.5e-10, e1 = 1.4e-10, e2 = 1.1e-10, e3 = 1.1e-10)
        //   or s = 5e-11 (w_e0 = 7.5e-11 < EPSILON = 1e-10!!):
        //   EVEN BETTER: if w_e = 7.5e-11 < EPSILON = 1e-10, `is_edge_tight` sees ALL edges
        //   as ALREADY TIGHT AT t = 0 (`get_edge_slack().is_zero() == true`) so dual_lower = 0.0,
        //   while UnionFind picks a SUBOPTIMAL parity factor of weight 9e-11 > OPT = 6e-11,
        //   AND `range.is_optimal()` RETURNS `true` (`|0.0 - 9e-11| < 1e-10`)!!
        // --- Part 4C: FALSE MLE OPTIMALITY CERTIFICATE on a 2.2x SUBOPTIMAL primal solution! ---
        // Near-erasure soft-reweighted 4-vertex hypergraph (w < EPSILON = 1e-10):
        //   e0 = {0, 1}    w = 4.4e-11   \  suboptimal parity factor {e0, e1} = 8.8e-11 (2.2x OPT!)
        //   e1 = {2, 3}    w = 4.4e-11   /
        //   e2 = {0, 1, 2} w = 2.0e-11   \  TRUE OPTIMAL parity factor {e2, e3} = 4.0e-11
        //   e3 = {3}       w = 2.0e-11   /
        // Because all 4 weights are < EPSILON = 1e-10, `is_edge_tight` sees ALL edges tight at t=0,
        // `dual_lower = 0.0`, UnionFind / JSH picks the 2.2x suboptimal `{e0, e1}` = `8.8e-11`,
        // AND `range.is_optimal()` LIES AND RETURNS `true` because `|0.0 - 8.8e-11| < 1e-10`!
        let edges_sub = vec![
            HyperEdge::new(vec![0, 1], OrderedFloat::new(4.4e-11)),
            HyperEdge::new(vec![2, 3], OrderedFloat::new(4.4e-11)),
            HyperEdge::new(vec![0, 1, 2], OrderedFloat::new(2.0e-11)),
            HyperEdge::new(vec![3], OrderedFloat::new(2.0e-11)),
        ];
        // True brute-force MLE optimum over all 16 subsets:
        let weights_sub = [4.4e-11_f64, 4.4e-11, 2.0e-11, 2.0e-11];
        let masks_sub: [u8; 4] = [0b0011, 0b1100, 0b0111, 0b1000];
        let mut true_opt = f64::INFINITY;
        for m in 0u8..16 {
            let mut syn = 0u8;
            let mut w = 0.0;
            for i in 0..4 {
                if (m >> i) & 1 != 0 {
                    syn ^= masks_sub[i];
                    w += weights_sub[i];
                }
            }
            if syn == 0b1111 && w < true_opt {
                true_opt = w;
            }
        }
        assert!((true_opt - 4.0e-11).abs() < 1e-25);

        let init_sub = Arc::new(SolverInitializer::new(4, edges_sub));
        let mut uf_solver = SolverSerialUnionFind::new(&init_sub, serde_json::json!({}));
        uf_solver.solve(SyndromePattern::new_vertices(vec![0, 1, 2, 3]));
        let (uf_sub, uf_range) = uf_solver.subgraph_range();
        let uf_primal_weight: f64 = uf_sub.subgraph.iter().map(|&e| weights_sub[e]).sum();
        let uf_lower = uf_range.lower.to_f64().unwrap();
        let uf_upper = uf_range.upper.to_f64().unwrap();

        // Also check JointSingleHair on the SAME near-erasure hypergraph!
        let mut jsh_solver = SolverSerialJointSingleHair::new(&init_sub, serde_json::json!({}));
        jsh_solver.solve(SyndromePattern::new_vertices(vec![0, 1, 2, 3]));
        let (jsh_sub, jsh_range) = jsh_solver.subgraph_range();
        let jsh_primal_weight: f64 = jsh_sub.subgraph.iter().map(|&e| weights_sub[e]).sum();

        eprintln!(
            "[REPRO-4A] 3-body QEC hyperedge (p=0.02, w=ln(49)={w_phys:.15}): exact sum(y_S) - w_e = {} > 0; f64 lower={lower_f64:.17} > upper={upper_f64:.17} (diff={:+.3e}); is_optimal()={}",
            &exact_dual_sum_on_e0 - &exact_w0,
            lower_f64 - upper_f64,
            range.is_optimal()
        );
        eprintln!(
            "[REPRO-4B] 64-cluster hypergraph: lower={lower_k:.17} > upper={upper_k:.17} (diff={:+.3e})",
            lower_k - upper_k
        );
        eprintln!(
            "[REPRO-4C] Near-erasure hypergraph true_opt={true_opt:.3e}: UF primal={uf_primal_weight:.3e} (lower={uf_lower:.3e}, upper={uf_upper:.3e}, is_optimal()={}); JSH primal={jsh_primal_weight:.3e} (is_optimal()={})",
            uf_range.is_optimal(),
            jsh_range.is_optimal()
        );

        // Verify that UF OR JSH emitted a FALSE optimality certificate on a strictly suboptimal solution!
        assert!(
            (uf_primal_weight > true_opt + 1e-13 && uf_range.is_optimal())
                || (jsh_primal_weight > true_opt + 1e-13 && jsh_range.is_optimal()),
            "expected false MLE optimality certificate (is_optimal() == true while primal > true_opt)"
        );
    }

    /// Reproducer 5 (mwpf): Macroscopic dual-feasibility violation via `OrderedFloat`
    /// `EPSILON = 1e-10` fuzzy slack in `DualModulePQ` + HiGHS LP tuning (`SolverSerialJointSingleHair`).
    /// Demonstrates that `mwpf`'s own `DualModulePQ` accepts `growth > weight` by up to `~1e-10`
    /// per edge without tripping even its `debug_assert!(growth <= weight)` AND that HiGHS LP
    /// tuning (`primal_feasibility_tolerance = 1e-7`) produces macroscopic infeasible duals
    /// on non-bipartite QEC hypergraphs.
    #[test]
    fn repro_5_mwpf_macroscopic_fuzzy_slack_and_highs_tune_dual_violation() {
        // Part 5A: Direct DualModulePQ fuzzy `<=` blindspot (passes BOTH debug & release!)
        // A 3-vertex hyperedge e0 = {0, 1, 2} of weight 1.0 with defects {0, 1, 2} grows to t = 1/3.
        // We also construct a hypergraph with edge weights differing by 9e-11 so `is_edge_tight`
        // and `edge.growth <= edge.weight` silently admit a `~9e-11` over-growth on EVERY edge!
        let init = Arc::new(SolverInitializer::new(
            2,
            vec![
                HyperEdge::new(vec![0, 1], OrderedFloat::new(1.0)),
                HyperEdge::new(vec![0], OrderedFloat::new(1.0 + 9e-11)),
                HyperEdge::new(vec![1], OrderedFloat::new(1.0 + 9e-11)),
            ],
        ));
        let model_graph = Arc::new(mwpf::model_hypergraph::ModelHyperGraph::new(init.clone()));
        let mut dual = DualModulePQ::new_empty(&init);
        let interface = DualModuleInterfacePtr::new(model_graph);
        interface.load(Arc::new(SyndromePattern::new_vertices(vec![0, 1])), &mut dual);
        // Grow by 0.5 + 4.5e-11: exact edge growth on e0 = 1.0 + 9.0e-11 > 1.0 = w(e0)!
        // Because OrderedFloat::le uses COMP_EPSILON = 1e-10, even `dual.grow` + `update_edge`
        // (`debug_assert!(growth <= weight)`) SILENTLY ACCEPTS this 9e-11 dual constraint breach!
        dual.grow(OrderedFloat::new(0.5 + 4.5e-11));
        let slack_e0 = dual.get_edge_slack(0);
        let sum_dual = interface.sum_dual_variables().to_f64().unwrap();
        assert!(
            slack_e0.to_f64().unwrap() < -8e-11,
            "expected negative edge slack < -8e-11, got {}",
            slack_e0.to_f64().unwrap()
        );
        // Yet mwpf reports `is_edge_tight(0) == true` and `sum_dual > 1.0 == opt_primal`!
        assert!(dual.is_edge_tight(0));
        assert!(sum_dual > 1.0 + 8e-11);

        // Part 5B: Full end-to-end `SolverSerialJointSingleHair` on a 6-vertex color-code /
        // hypergraph instance that enters HiGHS LP tuning mode (3-body & 4-body hyperedges
        // with realistic non-dyadic LLR weights ln((1-p)/p)).
        let edges_cc = vec![
            HyperEdge::new(vec![0, 1, 2], OrderedFloat::new(4.59511985013459)),  // p=0.01
            HyperEdge::new(vec![1, 2, 3], OrderedFloat::new(4.59511985013459)),
            HyperEdge::new(vec![2, 3, 4], OrderedFloat::new(4.59511985013459)),
            HyperEdge::new(vec![3, 4, 5], OrderedFloat::new(4.59511985013459)),
            HyperEdge::new(vec![4, 5, 0], OrderedFloat::new(4.59511985013459)),
            HyperEdge::new(vec![5, 0, 1], OrderedFloat::new(4.59511985013459)),
            HyperEdge::new(vec![0, 2, 4], OrderedFloat::new(5.293304824724492)), // p=0.005
            HyperEdge::new(vec![1, 3, 5], OrderedFloat::new(5.293304824724492)),
            HyperEdge::new(vec![0, 1], OrderedFloat::new(6.906754778648554)),    // p=0.001
            HyperEdge::new(vec![2, 3], OrderedFloat::new(6.906754778648554)),
            HyperEdge::new(vec![4, 5], OrderedFloat::new(6.906754778648554)),
        ];
        let init_cc = Arc::new(SolverInitializer::new(6, edges_cc.clone()));
        let mut jsh = make_jsh_plugins(&init_cc);
        jsh.solve(SyndromePattern::new_vertices(vec![0, 1, 2, 3, 4, 5]));
        let (_sub_cc, range_cc) = jsh.subgraph_range();
        let snap_cc = jsh.snapshot(false);
        let dnodes_cc = snap_cc["dual_nodes"].as_array().unwrap();
        let mut max_exact_violation = BigRational::zero();
        let mut violated_edges = 0usize;
        for (ei, he) in edges_cc.iter().enumerate() {
            let mut sum_y = BigRational::zero();
            for dn in dnodes_cc {
                let y = dn["dual_variable"].as_f64().unwrap();
                let hair = dn["hair"].as_array().unwrap();
                if hair.iter().any(|h| h.as_u64() == Some(ei as u64)) {
                    sum_y += f64_to_exact_rational(y);
                }
            }
            let w_exact = f64_to_exact_rational(he.weight.to_f64().unwrap());
            if sum_y > w_exact {
                violated_edges += 1;
                let diff = sum_y - w_exact;
                if diff > max_exact_violation {
                    max_exact_violation = diff;
                }
            }
        }
        eprintln!(
            "[REPRO-5A] DualModulePQ fuzzy over-growth accepted: slack={:.3e}, is_edge_tight={}, sum_dual={:.12} > OPT=1.0",
            slack_e0.to_f64().unwrap(),
            dual.is_edge_tight(0),
            sum_dual
        );
        eprintln!(
            "[REPRO-5B] Color-code 6v JSH (tuning_time={:?}): range=[{:.15}, {:.15}], violated_edges={violated_edges}, max_exact_violation={:.3e}",
            jsh.get_tuning_time(),
            range_cc.lower.to_f64().unwrap(),
            range_cc.upper.to_f64().unwrap(),
            max_exact_violation.to_f64().unwrap_or(0.0)
        );
        assert!(
            violated_edges > 0 || slack_e0.to_f64().unwrap() < -8e-11,
            "expected live dual constraint violation"
        );
    }

    /// Reproducer 6 (fusion-blossom `i32_weight`): Live `i32` overflow in unmodified
    /// `yuewuo/fusion-blossom v0.2.13` (`src/dual_module.rs:1156`:
    /// `interface.sum_dual_variables += length * interface.sum_grow_speed`).
    ///
    /// - In **debug** mode (`cargo test`): PANICS (`attempt to multiply with overflow`) on
    ///   `SolverSerial::new` AND even via `fusion_mwpm` with `dynamic_weights` (bypassing
    ///   `max_safe_weight` in `src/lib.rs:75`)!
    /// - In **`--release`** mode (`cargo test --release`): SILENTLY WRAPS AROUND to
    ///   negative `sum_dual_variables = -1_294_967_296` (on 2 edges of weight 1.5e9) AND
    ///   to a plausible-looking bogus positive `+705_032_704` (on 5 edges of weight 1.0e9,
    ///   true optimal weight = `5_000_000_000`)!
    #[test]
    fn repro_6_fusion_blossom_i32_overflow_debug_panic_and_release_wraparound() {
        use fusion_blossom::mwpm_solver::{PrimalDualSolver, SolverSerial};
        use fusion_blossom::util::{
            SolverInitializer as FbInit, SyndromePattern as FbSyndrome,
        };

        // Case 6A: 2 disjoint edges with valid even positive i32 weights = 1_500_000_000 (< i32::MAX)
        // True optimal matching weight = 3_000_000_000.
        // 4 defects grow simultaneously -> length = 750_000_000, sum_grow_speed = 4
        // -> 750_000_000_i32 * 4_i32 = 3_000_000_000 -> OVERFLOWS i32::MAX (2_147_483_647)!
        let init_2 = FbInit::new(
            4,
            vec![(0, 1, 1_500_000_000), (2, 3, 1_500_000_000)],
            vec![],
        );
        let syn_2 = FbSyndrome::new_vertices(vec![0, 1, 2, 3]);

        // Case 6B: 5 disjoint edges of weight 1_000_000_000 -> true OPT = 5_000_000_000
        // In --release, wraps modulo 2^32 to +705_032_704 (plausible positive bogus dual bound!).
        let init_5 = FbInit::new(
            10,
            vec![
                (0, 1, 1_000_000_000),
                (2, 3, 1_000_000_000),
                (4, 5, 1_000_000_000),
                (6, 7, 1_000_000_000),
                (8, 9, 1_000_000_000),
            ],
            vec![],
        );
        let syn_5 = FbSyndrome::new_vertices(vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);

        // Case 6C: `fusion_mwpm()` explicitly checks `max_safe_weight` on `initializer.weighted_edges`
        // (`src/lib.rs:75-83`), yet NEVER checks `syndrome_pattern.dynamic_weights`!
        let init_dyn = FbInit::new(4, vec![(0, 1, 2), (2, 3, 2)], vec![]);
        let syn_dyn = FbSyndrome::new_dynamic_weights(
            vec![0, 1, 2, 3],
            vec![],
            vec![(0, 1_500_000_000), (1, 1_500_000_000)],
        );

        if cfg!(debug_assertions) {
            let p2 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut solver = SolverSerial::new(&init_2);
                solver.solve(&syn_2);
            }));
            assert!(
                p2.is_err(),
                "expected debug arithmetic-overflow panic in SolverSerial (case 6A)"
            );

            let p5 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut solver = SolverSerial::new(&init_5);
                solver.solve(&syn_5);
            }));
            assert!(
                p5.is_err(),
                "expected debug arithmetic-overflow panic in SolverSerial (case 6B)"
            );

            let pdyn = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = fusion_blossom::fusion_mwpm(&init_dyn, &syn_dyn);
            }));
            assert!(
                pdyn.is_err(),
                "expected debug overflow panic when dynamic_weights bypasses fusion_mwpm max_safe_weight guard (case 6C)"
            );
            eprintln!(
                "[REPRO-6 DEBUG] Verified live i32 overflow PANICS in SolverSerial (6A, 6B) AND fusion_mwpm(dynamic_weights) bypass (6C)!"
            );
        } else {
            let mut solver_2 = SolverSerial::new(&init_2);
            solver_2.solve(&syn_2);
            let sum_2 = solver_2.sum_dual_variables();
            assert_eq!(
                sum_2, -1_294_967_296_i32,
                "expected silent release wraparound to -1_294_967_296 (true OPT = 3_000_000_000)"
            );
            assert!(sum_2 < 0);

            let mut solver_5 = SolverSerial::new(&init_5);
            solver_5.solve(&syn_5);
            let sum_5 = solver_5.sum_dual_variables();
            assert_eq!(
                sum_5, 705_032_704_i32,
                "expected silent release wraparound to plausible positive +705_032_704 (true OPT = 5_000_000_000)"
            );
            assert!(sum_5 > 0 && (sum_5 as i64) < 5_000_000_000);

            // Also confirm fusion_mwpm(dynamic_weights) does NOT panic and runs with wrapped duals!
            let matching_dyn = fusion_blossom::fusion_mwpm(&init_dyn, &syn_dyn);
            assert_eq!(matching_dyn.len(), 4);
            eprintln!(
                "[REPRO-6 RELEASE] Verified silent i32 wraparound: 6A sum_dual={sum_2} (<0, true=3e9); 6B sum_dual=+{sum_5} (true=5e9); 6C fusion_mwpm(dynamic_weights) bypassed guard!"
            );
        }
    }
}
