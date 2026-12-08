// CertiTesseract: Portable, Zero-Global-Rounding-Mode Certified A* Heuristic
// & Priority-Queue Ordering for Google Quantum AI's `quantumlib/tesseract-decoder`.
//
// Properties guaranteed without modifying the CPU FPU rounding mode (no fesetround):
//   1. Exact 106-bit cross-multiplication ratio ordering via `TwoProd` (`std::fma`),
//      eliminating division-sort vs early-break discrepancies (`tesseract.cc:149-162`
//      vs `tesseract.cc:267-277, 335-345`).
//   2. Strictly downward-rounded (`RTN`) per-detector lower bounds (`div_down` +
//      `add_down` + `sub_down`) via Knuth `TwoSum`, `std::fma` residual, `std::nextafter`,
//      and Rump's subnormal floor `CERTI_ETA = 1.0e-300`, ensuring `h_lo(S) <= h*(S)`
//      inductively across both initial and incremental A* updates.
//   3. Exact 106-bit compensated path cost `(g_hi, g_lo)` separated from `h_lo`,
//      eliminating incremental cancellation drift at goal nodes (`num_dets == 0`)
//      and preserving A* goal optimality (`f_lo(n) <= W* < W_bad == g_exact(G_bad)`).

#ifndef CERTITESSERACT_CERTI_DETCOST_H
#define CERTITESSERACT_CERTI_DETCOST_H

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "tesseract.h"

namespace certitesseract {

// Rump's subnormal floor constant for unconditional IEEE-754 soundness
// (also verified by AXIOM v12.1.0 A13-v2 `--mode interval-soundness`).
constexpr double CERTI_ETA = 1.0e-300;
constexpr double CERTI_SUBNORMAL_GUARD = 1.0e-290;
constexpr double CERTI_INF = std::numeric_limits<double>::infinity();

struct TwoVal {
  double hi;
  double lo;
};

// Knuth error-free TwoSum: for finite a, b without overflow, a + b == hi + lo in R.
inline TwoVal two_sum(double a, double b) noexcept {
  const double s = a + b;
  const double v = s - a;
  const double e = (a - (s - v)) + (b - v);
  return {s, e};
}

// Dekker/Veltkamp QuickTwoSum (requires |a| >= |b|).
inline TwoVal quick_two_sum(double a, double b) noexcept {
  const double s = a + b;
  const double e = b - (s - a);
  return {s, e};
}

// Error-free TwoProd via IEEE-754 fused multiply-add:
// for finite normal a, b without overflow/underflow, a * b == hi + lo in R.
inline TwoVal two_prod(double a, double b) noexcept {
  const double p = a * b;
  const double e = std::fma(a, b, -p);
  return {p, e};
}

// Compensated 106-bit double-double accumulation: (hi, lo) + x.
// Produces a canonical non-overlapping pair (|out.lo| <= 0.5 ulp(out.hi)).
inline TwoVal dd_add_scalar(TwoVal acc, double x) noexcept {
  const TwoVal s = two_sum(acc.hi, x);
  const double t = acc.lo + s.lo;
  return quick_two_sum(s.hi, t);
}

// Exact lexicographic comparison of two canonical non-overlapping double-double pairs.
// Since hi = RN(hi + lo) and RN is monotone, hi_a < hi_b => a < b strictly in R.
inline int dd_cmp(TwoVal a, TwoVal b) noexcept {
  if (a.hi < b.hi) return -1;
  if (a.hi > b.hi) return 1;
  if (a.lo < b.lo) return -1;
  if (a.lo > b.lo) return 1;
  return 0;
}

// Fast bit-exact IEEE-754 next_down(x) == std::nextafter(x, -INF) for finite x,
// avoiding libm PLT call overhead on hot paths.
inline double fast_next_down(double x) noexcept {
  if (!std::isfinite(x)) {
    return (x > 0.0) ? std::numeric_limits<double>::max() : x;
  }
  if (x == 0.0) {
    return -std::numeric_limits<double>::denorm_min();
  }
  uint64_t u = std::bit_cast<uint64_t>(x);
  u = (x > 0.0) ? (u - 1ULL) : (u + 1ULL);
  return std::bit_cast<double>(u);
}

// Portable downward-rounded (`RTN`) IEEE-754 addition: add_down(a, b) <= a + b in R.
// Does NOT modify the CPU FPU rounding mode.
inline double add_down(double a, double b) noexcept {
  if (!std::isfinite(a) || !std::isfinite(b)) return a + b;
  const TwoVal ts = two_sum(a, b);
  if (!std::isfinite(ts.hi)) {
    return (ts.hi > 0.0) ? std::numeric_limits<double>::max() : ts.hi;
  }
  double res = ts.hi;
  if (!std::isfinite(ts.lo) || ts.lo < 0.0) {
    res = fast_next_down(res);
  }
  if (std::abs(res) < CERTI_SUBNORMAL_GUARD && a != 0.0 && b != 0.0) {
    res = res - CERTI_ETA;
  }
  return res;
}

// Downward-rounded addition for non-negative costs (clamped at 0.0 since a+b >= 0).
inline double add_down_nonneg(double a, double b) noexcept {
  if (!std::isfinite(a) || !std::isfinite(b)) return a + b;
  const double r = add_down(a, b);
  return (r < 0.0) ? 0.0 : r;
}

// Portable downward-rounded (`RTN`) subtraction: sub_down(a, b) <= a - b in R.
// Exact negation `-b` is bit-exact in IEEE-754.
inline double sub_down(double a, double b) noexcept {
  return add_down(a, -b);
}

// Downward-rounded subtraction clamped at 0.0 for non-negative heuristic totals.
inline double sub_down_nonneg(double a, double b) noexcept {
  if (!std::isfinite(a) || !std::isfinite(b)) return a - b;
  const double r = sub_down(a, b);
  return (r < 0.0) ? 0.0 : r;
}

// Portable downward-rounded (`RTN`) division: div_down(a, k) <= a / k in R,
// for finite `a` and positive integer count `k >= 1` (`uint32_t`, exact in f64).
// Uses `std::fma(-q, kd, a)` exact residual + `std::nextafter` + Rump `CERTI_ETA` subnormal floor.
inline double div_down(double a, uint32_t k) noexcept {
  if (k == 0) return CERTI_INF;
  if (!std::isfinite(a)) return a;
  if (a == 0.0) return 0.0;
  if (k == 1) return a;
  const double kd = static_cast<double>(k);
  double q = a / kd;
  if (!std::isfinite(q)) {
    return (q > 0.0) ? std::numeric_limits<double>::max() : q;
  }
  if (std::abs(a) < CERTI_SUBNORMAL_GUARD) {
    // Near subnormal zone: step down conservatively with Rump floor.
    double lo = fast_next_down(q) - CERTI_ETA;
    if (a > 0.0 && lo < 0.0) return 0.0;
    return lo;
  }
  const double rem = std::fma(-q, kd, a);
  if (!std::isfinite(rem) || rem < 0.0) {
    q = fast_next_down(q);
  }
  if (a > 0.0 && q < 0.0) return 0.0;
  return q;
}

// Cold exact tie-breaker helper for `exact_ratio_cmp` (called ONLY when `p_lhs == p_rhs`,
// including both-overflow `+-INF` and subnormal ties, keeping the hot loop branchless/minimal).
[[gnu::noinline]] inline int exact_ratio_cmp_tie_cold(double wa, double ka, double wb,
                                                      double kb, double p_lhs,
                                                      double p_rhs) noexcept {
  if (!std::isfinite(p_lhs) || !std::isfinite(p_rhs)) {
    constexpr double SCALE_DOWN = 0x1p-32;
    wa *= SCALE_DOWN;
    wb *= SCALE_DOWN;
    p_lhs = wa * kb;
    p_rhs = wb * ka;
    if (p_lhs < p_rhs) return -1;
    if (p_lhs > p_rhs) return 1;
  } else if ((wa != 0.0 || wb != 0.0) &&
             (std::abs(wa) < CERTI_SUBNORMAL_GUARD || std::abs(wb) < CERTI_SUBNORMAL_GUARD)) {
    constexpr double SCALE_UP = 0x1p64;
    wa *= SCALE_UP;
    wb *= SCALE_UP;
    p_lhs = wa * kb;
    p_rhs = wb * ka;
    if (p_lhs < p_rhs) return -1;
    if (p_lhs > p_rhs) return 1;
  }
  const double e_lhs = std::fma(wa, kb, -p_lhs);
  const double e_rhs = std::fma(wb, ka, -p_rhs);
  if (e_lhs < e_rhs) return -1;
  if (e_lhs > e_rhs) return 1;
  return 0;
}

// Exact cross-multiplication comparison of w_a / k_a vs w_b / k_b in R.
// Returns -1 if w_a/k_a < w_b/k_b, 0 if equal, +1 if >.
// By monotonicity of IEEE-754 RN (including single-sided overflow to +-INF!),
// `p_lhs < p_rhs => w_a * k_b < w_b * k_a` and `p_lhs > p_rhs => w_a * k_b > w_b * k_a`
// strictly in R; both-overflow, subnormal, and 106-bit FMA residuals run ONLY on ties.
inline int exact_ratio_cmp(double w_a, uint32_t k_a, double w_b, uint32_t k_b) noexcept {
  const bool a_inf = std::isinf(w_a);
  const bool b_inf = std::isinf(w_b);
  if (a_inf || b_inf) [[unlikely]] {
    if (a_inf && b_inf) return (w_a < w_b) ? -1 : ((w_a > w_b) ? 1 : 0);
    return a_inf ? (w_a > 0.0 ? 1 : -1) : (w_b > 0.0 ? -1 : 1);
  }
  const double kb = static_cast<double>(k_b);
  const double ka = static_cast<double>(k_a);
  const double p_lhs = w_a * kb;
  const double p_rhs = w_b * ka;
  if (p_lhs < p_rhs) return -1;
  if (p_lhs > p_rhs) return 1;
  return exact_ratio_cmp_tie_cold(w_a, ka, w_b, kb, p_lhs, p_rhs);
}

// Exact cross-multiplication sorting of `d2e[d]` so its order is 100% consistent
// with the early-break condition in `certi_get_detcost`.
inline void certi_sort_d2e_for_detector(
    std::vector<int>& edge_list,
    const std::vector<tesseract_decoder::common::Error>& errors) {
  std::sort(edge_list.begin(), edge_list.end(), [&errors](int idx_a, int idx_b) {
    const uint32_t deg_a =
        std::max<uint32_t>(1u, static_cast<uint32_t>(errors[idx_a].symptom.detectors.size()));
    const uint32_t deg_b =
        std::max<uint32_t>(1u, static_cast<uint32_t>(errors[idx_b].symptom.detectors.size()));
    const int cmp = exact_ratio_cmp(errors[idx_a].likelihood_cost, deg_a,
                                    errors[idx_b].likelihood_cost, deg_b);
    if (cmp != 0) return cmp < 0;
    return idx_a < idx_b;
  });
}

// Certified downward-rounded per-detector cost lower bound (`RTN`),
// drop-in replacement for `TesseractDecoder::get_detcost` (`tesseract.cc:140-166`).
// Requires `active_d2e[d]` to be sorted by `certi_sort_d2e_for_detector`.
inline double certi_get_detcost(
    size_t d,
    const std::vector<tesseract_decoder::DetectorCostTuple>& detector_cost_tuples,
    const std::vector<std::vector<int>>& active_d2e,
    const std::vector<double>& error_likelihood_costs,
    const std::vector<uint32_t>& error_degrees,
    double det_penalty) noexcept {
  double min_cost = CERTI_INF;
  uint32_t min_det_count = std::numeric_limits<uint32_t>::max();

  for (int ei : active_d2e[d]) {
    const double w = error_likelihood_costs[ei];
    const uint32_t deg = error_degrees[ei];
    // Exact early-break: if w / deg >= min_cost / min_det_count, no later edge
    // in exact-ratio-sorted `active_d2e[d]` can strictly improve the incumbent.
    if (!std::isinf(min_cost)) {
      if (exact_ratio_cmp(w, deg, min_cost, min_det_count) >= 0) {
        break;
      }
    }

    const auto& dct = detector_cost_tuples[ei];
    if (!dct.error_blocked && dct.detectors_count > 0) {
      if (std::isinf(min_cost) ||
          exact_ratio_cmp(w, dct.detectors_count, min_cost, min_det_count) < 0) {
        min_cost = w;
        min_det_count = dct.detectors_count;
      }
    }
  }

  if (std::isinf(min_cost)) {
    return CERTI_INF;
  }
  const double q_lo = div_down(min_cost, min_det_count);
  if (det_penalty != 0.0) {
    return add_down(q_lo, det_penalty);
  }
  return q_lo;
}

// Certified A* Priority-Queue Node separating exact 106-bit `g` from downward-rounded `h_lo`.
// - Non-goal nodes (`num_dets > 0`): priority key is `(f_lo, 0.0)` where `f_lo <= g_exact + h*(s)`.
// - Goal nodes (`num_dets == 0`): priority key is exact 106-bit `(g_hi, g_lo)` with `h_lo == 0.0`.
// Because `f_lo(n) <= W* < W_bad == g_exact(G_bad)`, every optimal frontier node is popped
// strictly before any suboptimal goal node.
struct CertiAStarNode {
  double cost_hi;       // Primary priority key (`f_lo` for non-goal; `g_hi` for goal)
  double cost_lo;       // Secondary 106-bit priority key (`0.0` for non-goal; `g_lo` for goal)
  double g_hi;          // Compensated 106-bit path cost (high)
  double g_lo;          // Compensated 106-bit path cost (low)
  double g_lo_bound;    // Proven downward-rounded lower bound on exact g
  double h_lo;          // Proven downward-rounded lower bound on h*(S)
  size_t num_dets;
  size_t depth;
  int64_t error_chain_idx = -1;

  bool operator>(const CertiAStarNode& other) const noexcept {
    if (cost_hi != other.cost_hi) return cost_hi > other.cost_hi;
    if (cost_lo != other.cost_lo) return cost_lo > other.cost_lo;
    return num_dets < other.num_dets;
  }
};

// Certified Drop-In A* Decoder using upstream `TesseractDecoder` DEM preprocessing
// and replacing `d2e` sorting, `get_detcost`, incremental heuristic update, and PQ ordering.
struct CertiTesseractDecoder {
  tesseract_decoder::TesseractDecoder base;
  std::vector<std::vector<int>> certi_d2e;
  std::vector<double> error_likelihood_costs;
  std::vector<uint32_t> error_degrees;
  bool all_nonneg_costs = true;
  std::vector<size_t> predicted_errors_buffer;
  bool low_confidence_flag = false;
  double last_goal_node_cost_hi = 0.0;
  double last_goal_node_cost_lo = 0.0;
  double last_initial_h_lo = 0.0;
  size_t last_num_pq_pushed = 0;
  // Reusable scratch buffers matching upstream `TesseractDecoder::error_chain_arena`
  // to avoid per-shot heap allocation overhead on small syndromes.
  std::vector<tesseract_decoder::common::ErrorChainNode> arena_buf;
  std::vector<tesseract_decoder::DetectorCostTuple> tuples_buf;
  std::vector<tesseract_decoder::DetectorCostTuple> next_tuples_buf;
  std::vector<double> det_cost_cache_buf;
  std::vector<int> touched_cache_dets_buf;

  explicit CertiTesseractDecoder(tesseract_decoder::TesseractConfig config)
      : base(std::move(config)) {
    const size_t ne = base.errors.size();
    error_likelihood_costs.resize(ne);
    error_degrees.resize(ne);
    for (size_t ei = 0; ei < ne; ++ei) {
      error_likelihood_costs[ei] = base.errors[ei].likelihood_cost;
      if (error_likelihood_costs[ei] < 0.0) all_nonneg_costs = false;
      error_degrees[ei] =
          std::max<uint32_t>(1u, static_cast<uint32_t>(base.errors[ei].symptom.detectors.size()));
    }
    if (base.config.det_penalty < 0.0) all_nonneg_costs = false;
    certi_d2e = base.d2e;
    for (size_t d = 0; d < base.num_detectors; ++d) {
      certi_sort_d2e_for_detector(certi_d2e[d], base.errors);
    }
    tuples_buf.resize(base.num_errors);
    next_tuples_buf.resize(base.num_errors);
    det_cost_cache_buf.assign(base.num_detectors, -1.0);
    touched_cache_dets_buf.reserve(64);
  }

  double get_detcost_certified(
      size_t d,
      const std::vector<tesseract_decoder::DetectorCostTuple>& detector_cost_tuples) const noexcept {
    return certi_get_detcost(d, detector_cost_tuples, certi_d2e, error_likelihood_costs,
                             error_degrees, base.config.det_penalty);
  }

  double initial_heuristic_certified(const std::vector<uint64_t>& detections) const {
    std::vector<tesseract_decoder::DetectorCostTuple> tuples(base.num_errors);
    for (size_t d : detections) {
      for (int ei : certi_d2e[d]) {
        ++tuples[ei].detectors_count;
      }
    }
    double h_lo = 0.0;
    for (size_t d : detections) {
      const double dc = get_detcost_certified(d, tuples);
      if (std::isinf(dc)) return CERTI_INF;
      h_lo = add_down_nonneg(h_lo, dc);
    }
    return h_lo;
  }

  void flip_detectors_and_block_errors(
      int64_t error_chain_idx,
      const std::vector<tesseract_decoder::common::ErrorChainNode>& arena,
      boost::dynamic_bitset<>& detectors,
      std::vector<tesseract_decoder::DetectorCostTuple>& detector_cost_tuples,
      const std::vector<std::vector<int>>& active_d2e) const {
    int64_t walker_idx = error_chain_idx;
    while (walker_idx != -1) {
      const auto& node = arena[walker_idx];
      const size_t ei = node.error_index;
      const size_t min_detector = node.min_detector;
      for (int oei : active_d2e[min_detector]) {
        detector_cost_tuples[oei].error_blocked = 1;
        if (static_cast<size_t>(oei) == ei) break;
      }
      for (int d : base.edets[ei]) {
        detectors[d] = !detectors[d];
      }
      walker_idx = node.parent_idx;
    }
  }

  void decode_to_errors_with_graph(const std::vector<uint64_t>& detections,
                                   size_t detector_order_index, size_t detector_beam,
                                   const std::vector<std::vector<int>>& active_d2e) {
    const std::vector<size_t>& detector_at_position =
        base.config.detector_orders.at(detector_order_index).get_order();

    predicted_errors_buffer.clear();
    low_confidence_flag = false;
    last_goal_node_cost_hi = 0.0;
    last_goal_node_cost_lo = 0.0;
    last_initial_h_lo = 0.0;
    last_num_pq_pushed = 0;

    auto& arena = arena_buf;
    arena.clear();

    std::priority_queue<CertiAStarNode, std::vector<CertiAStarNode>, std::greater<CertiAStarNode>> pq;
    std::unordered_map<size_t, std::unordered_set<boost::dynamic_bitset<>>> visited_detectors;

    boost::dynamic_bitset<> initial_detectors(base.num_detectors, false);
    auto& initial_tuples = next_tuples_buf;
    std::fill(initial_tuples.begin(), initial_tuples.end(),
              tesseract_decoder::DetectorCostTuple{0, 0});

    for (size_t d : detections) {
      if (d >= base.num_detectors) {
        throw std::runtime_error("Symptom references detector >= num_detectors.");
      }
      initial_detectors[d] = true;
      for (int ei : active_d2e[d]) {
        ++initial_tuples[ei].detectors_count;
      }
    }

    double initial_h_lo = 0.0;
    for (size_t d : detections) {
      const double dc = certi_get_detcost(d, initial_tuples, active_d2e, error_likelihood_costs,
                                          error_degrees, base.config.det_penalty);
      if (std::isinf(dc)) {
        low_confidence_flag = true;
        return;
      }
      initial_h_lo = add_down_nonneg(initial_h_lo, dc);
    }
    last_initial_h_lo = initial_h_lo;

    size_t min_num_dets = detections.size();
    size_t max_num_dets = min_num_dets + detector_beam;

    boost::dynamic_bitset<> next_detectors;
    auto& next_tuples = next_tuples_buf;
    auto& tuples = tuples_buf;
    auto& detector_cost_cache = det_cost_cache_buf;
    auto& touched_cache_dets = touched_cache_dets_buf;
    for (int td : touched_cache_dets) detector_cost_cache[td] = -1.0;
    touched_cache_dets.clear();

    pq.push({initial_h_lo, 0.0, 0.0, 0.0, 0.0, initial_h_lo, min_num_dets, 0, -1});
    size_t num_pq_pushed = 1;

    while (!pq.empty()) {
      const CertiAStarNode node = pq.top();
      pq.pop();

      if (node.num_dets > max_num_dets) continue;

      boost::dynamic_bitset<> detectors = initial_detectors;
      std::fill(tuples.begin(), tuples.end(), tesseract_decoder::DetectorCostTuple{0, 0});
      flip_detectors_and_block_errors(node.error_chain_idx, arena, detectors, tuples, active_d2e);

      if (node.num_dets == 0) {
        last_goal_node_cost_hi = node.g_hi;
        last_goal_node_cost_lo = node.g_lo;
        last_num_pq_pushed = num_pq_pushed;
        predicted_errors_buffer.resize(node.depth);
        int64_t walker_idx = node.error_chain_idx;
        for (size_t i = 0; i < node.depth; ++i) {
          predicted_errors_buffer[node.depth - 1 - i] =
              base.error_to_dem_error[arena[walker_idx].error_index];
          walker_idx = arena[walker_idx].parent_idx;
        }
        return;
      }

      if (base.config.no_revisit_dets &&
          !visited_detectors[node.num_dets].insert(detectors).second) {
        continue;
      }

      if (node.num_dets < min_num_dets) {
        min_num_dets = node.num_dets;
        if (base.config.no_revisit_dets) {
          for (size_t i = min_num_dets + detector_beam + 1; i <= max_num_dets; ++i) {
            visited_detectors[i].clear();
          }
        }
        max_num_dets = std::min(max_num_dets, min_num_dets + detector_beam);
      }

      for (size_t d = 0; d < base.num_detectors; ++d) {
        if (!detectors[d]) continue;
        for (int ei : active_d2e[d]) {
          ++tuples[ei].detectors_count;
        }
      }

      next_tuples = tuples;

      size_t min_detector = std::numeric_limits<size_t>::max();
      for (size_t position = 0; position < base.num_detectors; ++position) {
        const size_t detector = detector_at_position[position];
        if (detectors[detector]) {
          min_detector = detector;
          break;
        }
      }

      size_t prev_ei = std::numeric_limits<size_t>::max();
      for (int td : touched_cache_dets) detector_cost_cache[td] = -1.0;
      touched_cache_dets.clear();

      for (int ei : active_d2e[min_detector]) {
        if (tuples[ei].error_blocked) continue;

        if (prev_ei != std::numeric_limits<size_t>::max()) {
          for (int d : base.edets[prev_ei]) {
            const int fired = detectors[d] ? 1 : -1;
            for (int oei : active_d2e[d]) {
              next_tuples[oei].detectors_count += fired;
            }
          }
        }
        prev_ei = static_cast<size_t>(ei);

        next_detectors = detectors;
        next_tuples[ei].error_blocked = 1;

        size_t next_num_dets = node.num_dets;
        for (int d : base.edets[ei]) {
          next_detectors[d] = !next_detectors[d];
          const int fired = next_detectors[d] ? 1 : -1;
          next_num_dets += fired;
          for (int oei : active_d2e[d]) {
            next_tuples[oei].detectors_count += fired;
          }
        }

        if (next_num_dets > max_num_dets) continue;

        if (base.config.no_revisit_dets &&
            visited_detectors[next_num_dets].find(next_detectors) !=
                visited_detectors[next_num_dets].end()) {
          continue;
        }

        // Exact 106-bit path cost accumulation & certified g_lo_bound.
        const double w_ei = error_likelihood_costs[ei];
        const TwoVal next_g = dd_add_scalar({node.g_hi, node.g_lo}, w_ei);
        const double next_g_lo_bound = add_down(node.g_lo_bound, w_ei);

        double next_h_lo = 0.0;
        double next_cost_hi = 0.0;
        double next_cost_lo = 0.0;

        if (next_num_dets == 0) {
          // Goal node: exact h_lo == 0.0, priority key is exact 106-bit (g_hi, g_lo).
          next_h_lo = 0.0;
          next_cost_hi = next_g.hi;
          next_cost_lo = next_g.lo;
        } else {
          // Certified incremental RTN heuristic update:
          // Apply all subtractions/additions with unclamped `sub_down`/`add_down`, then clamp
          // once at 0.0 when all weights >= 0, inductively preserving `next_h_lo <= H(S') <= h*(S')`.
          next_h_lo = node.h_lo;
          bool blocked_dead_end = false;

          for (int d : base.edets[ei]) {
            if (detectors[d]) {
              if (detector_cost_cache[d] < 0.0) {
                detector_cost_cache[d] =
                    certi_get_detcost(d, tuples, active_d2e, error_likelihood_costs,
                                      error_degrees, base.config.det_penalty);
                touched_cache_dets.push_back(d);
              }
              next_h_lo = sub_down(next_h_lo, detector_cost_cache[d]);
            } else {
              const double dc_new =
                  certi_get_detcost(d, next_tuples, active_d2e, error_likelihood_costs,
                                    error_degrees, base.config.det_penalty);
              if (std::isinf(dc_new)) {
                blocked_dead_end = true;
                break;
              }
              next_h_lo = add_down(next_h_lo, dc_new);
            }
          }

          if (!blocked_dead_end) {
            for (int od : base.eneighbors[ei]) {
              if (!detectors[od] || !next_detectors[od]) continue;
              if (detector_cost_cache[od] < 0.0) {
                detector_cost_cache[od] =
                    certi_get_detcost(od, tuples, active_d2e, error_likelihood_costs,
                                      error_degrees, base.config.det_penalty);
                touched_cache_dets.push_back(od);
              }
              const double dc_new =
                  certi_get_detcost(od, next_tuples, active_d2e, error_likelihood_costs,
                                    error_degrees, base.config.det_penalty);
              if (std::isinf(dc_new)) {
                blocked_dead_end = true;
                break;
              }
              next_h_lo = sub_down(next_h_lo, detector_cost_cache[od]);
              next_h_lo = add_down(next_h_lo, dc_new);
            }
          }

          if (blocked_dead_end) continue;
          if (all_nonneg_costs && next_h_lo < 0.0) next_h_lo = 0.0;

          // Non-goal PQ key: proven downward-rounded lower bound `f_lo <= g_exact + h*(S')`.
          next_cost_hi = add_down(next_g_lo_bound, next_h_lo);
          next_cost_lo = 0.0;
        }

        arena.emplace_back();
        auto& next_chain = arena.back();
        next_chain.error_index = static_cast<size_t>(ei);
        next_chain.min_detector = min_detector;
        next_chain.parent_idx = node.error_chain_idx;

        pq.push({next_cost_hi, next_cost_lo, next_g.hi, next_g.lo, next_g_lo_bound, next_h_lo,
                 next_num_dets, node.depth + 1, static_cast<int64_t>(arena.size() - 1)});
        ++num_pq_pushed;

        if (num_pq_pushed > base.config.pqlimit) {
          low_confidence_flag = true;
          last_num_pq_pushed = num_pq_pushed;
          return;
        }
      }
    }

    low_confidence_flag = true;
    last_num_pq_pushed = num_pq_pushed;
  }

  void decode_to_errors(const std::vector<uint64_t>& detections) {
    predicted_errors_buffer.clear();
    low_confidence_flag = false;
    if (detections.empty()) return;

    std::vector<size_t> best_errors;
    TwoVal best_cost = {std::numeric_limits<double>::max(), 0.0};
    bool found_any = false;

    for (size_t order_index = 0; order_index < base.config.detector_orders.size(); ++order_index) {
      decode_to_errors_with_graph(detections, order_index, base.config.det_beam, certi_d2e);
      if (!low_confidence_flag) {
        TwoVal local_cost = {last_goal_node_cost_hi, last_goal_node_cost_lo};
        if (!found_any || dd_cmp(local_cost, best_cost) < 0) {
          best_errors = predicted_errors_buffer;
          best_cost = local_cost;
          found_any = true;
        }
      }
    }
    predicted_errors_buffer = std::move(best_errors);
    low_confidence_flag = !found_any;
  }

  tesseract_decoder::DecodeResult decode_result(const std::vector<uint64_t>& detections) {
    decode_to_errors(detections);
    tesseract_decoder::DecodeResult result;
    result.predictions = base.get_flipped_observables(predicted_errors_buffer);
    result.predicted_errors = predicted_errors_buffer;
    result.predicted_errors_populated = true;
    result.low_confidence = low_confidence_flag;
    result.total_cost = base.cost_from_errors(predicted_errors_buffer);
    return result;
  }
};

}  // namespace certitesseract

#endif  // CERTITESSERACT_CERTI_DETCOST_H
