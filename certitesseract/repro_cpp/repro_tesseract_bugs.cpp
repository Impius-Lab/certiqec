// Live C++20 Reproducer & 2,500-Shot Real QLDPC/Surface DEM Benchmark for CertiTesseract.
// Links directly against UNMODIFIED `upstream_readonly/tesseract-decoder` (commit e93559ae8c...).
// Compiled & verified at BOTH `-O0` (debug) and `-O3` (release) via WSL2 g++ 13.3.0.

#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "certi_detcost.h"
#include "stim.h"
#include "tesseract.h"

using json = nlohmann::json;
using namespace tesseract_decoder;
using namespace certitesseract;

namespace {

int64_t ulp_diff(double a, double b) {
  auto to_ordered = [](double x) -> int64_t {
    uint64_t u = std::bit_cast<uint64_t>(x);
    if (u & (1ULL << 63)) {
      return -static_cast<int64_t>(u & ~(1ULL << 63));
    }
    return static_cast<int64_t>(u);
  };
  return to_ordered(a) - to_ordered(b);
}

uint64_t f64_bits(double x) {
  return std::bit_cast<uint64_t>(x);
}

std::string bits_hex(double x) {
  std::ostringstream oss;
  oss << "0x" << std::hex << std::setw(16) << std::setfill('0') << f64_bits(x);
  return oss.str();
}

// Compute exact 106-bit (TwoSum) cost of a predicted error list (used as exact oracle).
TwoVal exact_chain_cost_dd(const TesseractDecoder& dec,
                           const std::vector<size_t>& dem_error_indices) {
  TwoVal acc = {0.0, 0.0};
  for (size_t dem_ei : dem_error_indices) {
    size_t ei = dec.dem_error_to_error.at(dem_ei);
    acc = dd_add_scalar(acc, dec.errors[ei].likelihood_cost);
  }
  return acc;
}

// Build a DetectorErrorModel directly from a Wave 4E JSON dataset (e.g. IBM BB-72/144).
stim::DetectorErrorModel load_dem_from_wave4e_json(const std::string& path,
                                                   std::vector<std::vector<uint64_t>>& shots_out,
                                                   size_t max_shots) {
  std::ifstream ifs(path);
  if (!ifs.is_open()) {
    throw std::runtime_error("Failed to open JSON DEM file: " + path);
  }
  json j = json::parse(ifs);
  stim::DetectorErrorModel dem;
  const size_t num_dets = j.at("vertex_num").get<size_t>();
  for (const auto& edge : j.at("edges")) {
    const double w = edge.at("weight").get<double>();
    const double p = 1.0 / (1.0 + std::exp(w));
    std::vector<stim::DemTarget> targets;
    for (int v : edge.at("vertices")) {
      targets.push_back(stim::DemTarget::relative_detector_id(v));
    }
    const uint64_t obs_mask = edge.value("obs_mask", 0ULL);
    for (uint64_t bit = 0; bit < 64; ++bit) {
      if ((obs_mask >> bit) & 1ULL) {
        targets.push_back(stim::DemTarget::observable_id(bit));
      }
    }
    dem.append_error_instruction(p, targets, "");
  }
  if (dem.count_detectors() < num_dets) {
    std::vector<double> no_coords;
    dem.append_detector_instruction(no_coords,
                                    stim::DemTarget::relative_detector_id(num_dets - 1), "");
  }

  shots_out.clear();
  if (j.contains("shots") && j["shots"].is_array() && !j["shots"].empty()) {
    for (const auto& s : j["shots"]) {
      if (shots_out.size() >= max_shots) break;
      std::vector<uint64_t> hits;
      if (s.is_object() && s.contains("defect_vertices")) {
        for (uint64_t v : s["defect_vertices"]) hits.push_back(v);
      } else if (s.is_array()) {
        for (uint64_t v : s) hits.push_back(v);
      }
      if (!hits.empty()) shots_out.push_back(std::move(hits));
    }
  }
  return dem;
}

// Sample deterministic non-empty shots directly from a Stim DetectorErrorModel.
std::vector<std::vector<uint64_t>> sample_nonempty_dem_shots(
    const stim::DetectorErrorModel& dem, size_t target_shots, uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::vector<std::vector<uint64_t>> out;
  out.reserve(target_shots);
  const size_t n_dets = dem.count_detectors();
  std::vector<double> probs;
  std::vector<std::vector<uint64_t>> edge_dets;
  for (const auto& inst : common::flatten(dem).instructions) {
    if (inst.type == stim::DemInstructionType::DEM_ERROR && inst.arg_data[0] > 0.0) {
      probs.push_back(inst.arg_data[0]);
      std::vector<uint64_t> ds;
      for (const auto& t : inst.target_data) {
        if (t.is_relative_detector_id()) ds.push_back(t.val());
      }
      edge_dets.push_back(std::move(ds));
    }
  }
  std::uniform_real_distribution<double> u01(0.0, 1.0);
  std::vector<uint8_t> parity(n_dets, 0);
  size_t attempts = 0;
  const size_t max_attempts = target_shots * 200 + 10000;
  while (out.size() < target_shots && attempts < max_attempts) {
    ++attempts;
    std::fill(parity.begin(), parity.end(), 0);
    for (size_t ei = 0; ei < probs.size(); ++ei) {
      if (u01(rng) < probs[ei]) {
        for (uint64_t d : edge_dets[ei]) parity[d] ^= 1;
      }
    }
    std::vector<uint64_t> hits;
    for (size_t d = 0; d < n_dets; ++d) {
      if (parity[d]) hits.push_back(d);
    }
    if (!hits.empty()) {
      out.push_back(std::move(hits));
    }
  }
  return out;
}

// Load a real .stim circuit file, compile its exact DEM, and sample deterministic shots via Stim.
stim::DetectorErrorModel load_stim_circuit_and_sample(
    const std::string& stim_path, size_t target_shots, uint64_t seed,
    std::vector<std::vector<uint64_t>>& shots_out) {
  FILE* f = std::fopen(stim_path.c_str(), "r");
  if (!f) {
    throw std::runtime_error("Failed to open .stim circuit file: " + stim_path);
  }
  stim::Circuit circuit = stim::Circuit::from_file(f);
  std::fclose(f);
  stim::DetectorErrorModel dem = stim::ErrorAnalyzer::circuit_to_detector_error_model(
      circuit, /*decompose_errors=*/false, /*fold_loops=*/false,
      /*allow_gauge_detectors=*/false, /*approximate_disjoint_errors_threshold=*/1.0,
      /*ignore_decomposition_failures=*/false, /*block_decomposition_from_introducing_remnant_errors=*/false);

  // Sample in batches until we collect `target_shots` non-empty syndrome shots.
  shots_out.clear();
  shots_out.reserve(target_shots);
  std::mt19937_64 rng(seed);
  const size_t n_dets = circuit.count_detectors();
  const size_t batch = std::max<size_t>(target_shots * 2, 1024);
  for (int round = 0; round < 32 && shots_out.size() < target_shots; ++round) {
    const auto [dets, obs] = stim::sample_batch_detection_events<64>(circuit, batch, rng);
    for (size_t s = 0; s < batch && shots_out.size() < target_shots; ++s) {
      std::vector<uint64_t> hits;
      for (size_t d = 0; d < n_dets; ++d) {
        if (dets[d][s]) hits.push_back(d);
      }
      if (!hits.empty()) {
        shots_out.push_back(std::move(hits));
      }
    }
  }
  return dem;
}

// =========================================================================
// PART A1: Direct +1/+2 ULP `get_detcost` Admissibility Violations (k=3,5,6,7)
// =========================================================================
json run_bug1_direct_admissibility() {
  struct Case {
    int k;
    double p;
  };
  const std::vector<Case> cases = {
      {3, 0.02},
      {5, 0.0025},
      {6, 0.002},
      {7, 0.0005},
  };

  json arr = json::array();
  for (const auto& c : cases) {
    stim::DetectorErrorModel dem;
    std::vector<stim::DemTarget> targets;
    std::vector<uint64_t> detections;
    for (int d = 0; d < c.k; ++d) {
      targets.push_back(stim::DemTarget::relative_detector_id(d));
      detections.push_back(static_cast<uint64_t>(d));
    }
    dem.append_error_instruction(c.p, targets, "");

    TesseractConfig cfg;
    cfg.dem = dem;
    cfg.det_beam = static_cast<int>(INF_DET_BEAM);
    cfg.det_penalty = 0.0;
    cfg.merge_errors = false;

    TesseractDecoder raw_dec(cfg);
    CertiTesseractDecoder certi_dec(cfg);

    const double w = raw_dec.errors[0].likelihood_cost;
    std::vector<DetectorCostTuple> tuples(raw_dec.num_errors);
    tuples[0].detectors_count = static_cast<uint32_t>(c.k);

    double raw_sum = 0.0;
    double raw_dc = 0.0;
    for (int d = 0; d < c.k; ++d) {
      raw_dc = raw_dec.get_detcost(static_cast<size_t>(d), tuples);
      raw_sum += raw_dc;
    }

    double certi_sum = 0.0;
    double certi_dc = 0.0;
    for (int d = 0; d < c.k; ++d) {
      certi_dc = certi_dec.get_detcost_certified(static_cast<size_t>(d), tuples);
      certi_sum = add_down_nonneg(certi_sum, certi_dc);
    }

    const bool raw_violated = (raw_sum > w);
    const bool certi_violated = (certi_sum > w);

    arr.push_back({
        {"k", c.k},
        {"p", c.p},
        {"w_exact_f64", w},
        {"w_hex", bits_hex(w)},
        {"raw_get_detcost", raw_dc},
        {"raw_h_hat", raw_sum},
        {"raw_h_hat_hex", bits_hex(raw_sum)},
        {"raw_ulp_overshoot", ulp_diff(raw_sum, w)},
        {"raw_admissibility_violated", raw_violated},
        {"certi_get_detcost", certi_dc},
        {"certi_h_lo", certi_sum},
        {"certi_h_lo_hex", bits_hex(certi_sum)},
        {"certi_ulp_margin", ulp_diff(w, certi_sum)},
        {"certi_admissibility_violated", certi_violated},
    });
  }
  return arr;
}

// =========================================================================
// PART A2: End-to-End A* Suboptimal Decode & Wrong Logical Observable Witness
// =========================================================================
json run_bug2_suboptimal_astar() {
  struct WitnessSpec {
    std::string name;
    int k_rem;
    int num_blocks;
    double p1;
    double p2;
    int extra_ulps;
  };
  const std::vector<WitnessSpec> specs = {
      {"minimal_4det_k3", 3, 1, 0.01, 0.002, 2},
      {"minimal_6det_k5", 5, 1, 0.01, 0.001, 1},
      {"minimal_7det_k6", 6, 1, 0.02, 0.002, 1},
      {"minimal_8det_k7", 7, 1, 0.10, 0.0005, 1},
      {"amplified_22det_3xk7", 7, 3, 0.05, 0.0005, 1},
  };

  json arr = json::array();
  for (const auto& sp : specs) {
    const int n_dets = 1 + sp.num_blocks * sp.k_rem;
    const double w1 = -std::log(sp.p1 / (1.0 - sp.p1));
    const double w2 = -std::log(sp.p2 / (1.0 - sp.p2));

    // Exact 106-bit optimal weight w1 + num_blocks * w2.
    TwoVal w_opt_dd = {w1, 0.0};
    for (int b = 0; b < sp.num_blocks; ++b) {
      w_opt_dd = dd_add_scalar(w_opt_dd, w2);
    }

    // Calibrate p_bad directly against Linux glibc `std::log` so that
    // exact w_bad = -std::log(p_bad/(1-p_bad)) is strictly > w_opt_dd by `extra_ulps`.
    double w_target = w_opt_dd.hi;
    for (int u = 0; u < sp.extra_ulps; ++u) {
      w_target = std::nextafter(w_target, CERTI_INF);
    }
    double p_bad = 1.0 / (1.0 + std::exp(w_target));
    double w_bad = -std::log(p_bad / (1.0 - p_bad));
    for (int step = 0; step < 8 && dd_cmp({w_bad, 0.0}, w_opt_dd) <= 0; ++step) {
      p_bad = std::nextafter(p_bad, 0.0);
      w_bad = -std::log(p_bad / (1.0 - p_bad));
    }

    // Build real Stim DEM:
    //   e0 (e_bad): {D0..D_{n-1}, L0} with p_bad (suboptimal single-step path!)
    //   e1 (e_a1):  {D0}              with p1
    //   e2..:       {D_{1+b*k}..D_{(b+1)*k}} with p2 (optimal multi-step path, flips NO obs!)
    stim::DetectorErrorModel dem;
    {
      std::vector<stim::DemTarget> t_bad;
      for (int d = 0; d < n_dets; ++d) t_bad.push_back(stim::DemTarget::relative_detector_id(d));
      t_bad.push_back(stim::DemTarget::observable_id(0));
      dem.append_error_instruction(p_bad, t_bad, "");
    }
    {
      std::vector<stim::DemTarget> t_a1 = {stim::DemTarget::relative_detector_id(0)};
      dem.append_error_instruction(sp.p1, t_a1, "");
    }
    for (int b = 0; b < sp.num_blocks; ++b) {
      std::vector<stim::DemTarget> t_blk;
      for (int j = 0; j < sp.k_rem; ++j) {
        t_blk.push_back(stim::DemTarget::relative_detector_id(1 + b * sp.k_rem + j));
      }
      dem.append_error_instruction(sp.p2, t_blk, "");
    }

    std::vector<uint64_t> syndrome;
    for (int d = 0; d < n_dets; ++d) syndrome.push_back(static_cast<uint64_t>(d));

    TesseractConfig cfg;
    cfg.dem = dem;
    cfg.det_beam = static_cast<int>(INF_DET_BEAM);
    cfg.det_penalty = 0.0;
    cfg.merge_errors = false;
    cfg.no_revisit_dets = true;
    cfg.detector_orders = {DetectorOrder(std::vector<size_t>(syndrome.begin(), syndrome.end()))};

    TesseractDecoder raw_dec(cfg);
    CertiTesseractDecoder certi_dec(cfg);

    DecodeResult raw_res = raw_dec.decode_result(syndrome);
    DecodeResult certi_res = certi_dec.decode_result(syndrome);

    TwoVal raw_exact = exact_chain_cost_dd(raw_dec, raw_res.predicted_errors);
    TwoVal certi_exact = exact_chain_cost_dd(raw_dec, certi_res.predicted_errors);

    const bool raw_returned_suboptimal = (dd_cmp(raw_exact, w_opt_dd) > 0);
    const bool raw_wrong_observable = (!raw_res.predictions.empty());
    const bool certi_returned_optimal = (dd_cmp(certi_exact, w_opt_dd) == 0);
    const bool certi_correct_observable = certi_res.predictions.empty();

    // Also verify `no_revisit_dets = false` reproduces the exact same suboptimal decode!
    TesseractConfig cfg_norev = cfg;
    cfg_norev.no_revisit_dets = false;
    TesseractDecoder raw_dec_norev(cfg_norev);
    DecodeResult raw_res_norev = raw_dec_norev.decode_result(syndrome);
    TwoVal raw_norev_exact = exact_chain_cost_dd(raw_dec_norev, raw_res_norev.predicted_errors);

    arr.push_back({
        {"name", sp.name},
        {"num_detectors", n_dets},
        {"k_rem", sp.k_rem},
        {"num_blocks", sp.num_blocks},
        {"p1", sp.p1},
        {"p2", sp.p2},
        {"p_bad", p_bad},
        {"w_opt_hi", w_opt_dd.hi},
        {"w_opt_lo", w_opt_dd.lo},
        {"w_bad", w_bad},
        {"exact_cost_gap_f64", (w_bad - w_opt_dd.hi) - w_opt_dd.lo},
        {"raw_predicted_errors", raw_res.predicted_errors},
        {"raw_predictions", raw_res.predictions},
        {"raw_total_cost", raw_res.total_cost},
        {"raw_returned_suboptimal", raw_returned_suboptimal},
        {"raw_wrong_observable", raw_wrong_observable},
        {"raw_norevisit_false_also_suboptimal", dd_cmp(raw_norev_exact, w_opt_dd) > 0},
        {"certi_predicted_errors", certi_res.predicted_errors},
        {"certi_predictions", certi_res.predictions},
        {"certi_total_cost", certi_res.total_cost},
        {"certi_returned_optimal", certi_returned_optimal},
        {"certi_correct_observable", certi_correct_observable},
        {"certi_goal_cost_hi", certi_dec.last_goal_node_cost_hi},
        {"certi_goal_cost_lo", certi_dec.last_goal_node_cost_lo},
    });
  }
  return arr;
}

// =========================================================================
// PART A3: Division-Sorted `d2e[d]` vs Cross-Multiplied Early-Break Bug
//          (`tesseract.cc:149-162` vs `267-277, 335-345`)
// =========================================================================
json run_bug3_d2e_sort_vs_early_break() {
  // Construct 3 errors touching D0 calibrated for Linux glibc `std::log`:
  //   e0 (deg=4, active c0=3): w0 = nextup(w_base) -> min_cost = w0/4 (FIRST in d2e[0]!), incumbent ratio w0/3
  //   e1 (deg=5, BLOCKED):     w1 such that fl_RN(w1/5) == q, fl_RN(w1*3) >= fl_RN(w0*5) -> triggers early `break;`!
  //   e2 (deg=3, UNBLOCKED, active c2=3): w2 = w_base -> fl_RN(w2/3) == q < w0/3 AND w2*3 < w0*3!
  // Because `d2e[0]` sorts by rounded `min_cost = w/deg` (tie-break idx_1 < idx_2),
  // unmodified Tesseract places `e1` BEFORE `e2`, breaks at `e1`, skips `e2`, and returns `w0/3` (+1 ULP overestimate!).
  const double p2 = 0.002;
  const double w2 = -std::log(p2 / (1.0 - p2));  // 6.2126060957515188
  const double q = w2 / 3.0;                     // 2.0708686985838396

  // Find p0 so w0 = nextafter(w2, +inf) (w0 / 3 > q by +1 ULP)
  double p0 = 1.0 / (1.0 + std::exp(std::nextafter(w2, CERTI_INF)));
  double w0 = -std::log(p0 / (1.0 - p0));
  for (int i = 0; i < 8 && (w0 / 3.0) <= q; ++i) {
    p0 = std::nextafter(p0, 0.0);
    w0 = -std::log(p0 / (1.0 - p0));
  }

  // Find p1 so w1 / 5 == q AND w1 * 3 >= w0 * 5 (in RN double!)
  double w1_target = 5.0 * q;
  while (std::nextafter(w1_target, CERTI_INF) / 5.0 == q) {
    w1_target = std::nextafter(w1_target, CERTI_INF);
  }
  double p1 = 1.0 / (1.0 + std::exp(w1_target));
  for (int step = -10; step <= 10; ++step) {
    double cand = p1;
    for (int s = 0; s < std::abs(step); ++s) {
      cand = std::nextafter(cand, step > 0 ? 1.0 : 0.0);
    }
    double wc = -std::log(cand / (1.0 - cand));
    if ((wc / 5.0) == q && (wc * 3.0) >= (w0 * 5.0)) {
      p1 = cand;
      break;
    }
  }

  // DEM:
  //   e0: {D0, D1, D2, D3} (deg 4; we activate D0, D1, D2 so c0 = 3, D3 inactive!)
  //   e1: {D0, D4, D5, D6, D7} (deg 5; BLOCKED!)
  //   e2: {D0, D8, D9} (deg 3; UNBLOCKED, all 3 active!)
  stim::DetectorErrorModel dem;
  std::vector<stim::DemTarget> t0 = {
      stim::DemTarget::relative_detector_id(0), stim::DemTarget::relative_detector_id(1),
      stim::DemTarget::relative_detector_id(2), stim::DemTarget::relative_detector_id(3)};
  std::vector<stim::DemTarget> t1 = {
      stim::DemTarget::relative_detector_id(0), stim::DemTarget::relative_detector_id(4),
      stim::DemTarget::relative_detector_id(5), stim::DemTarget::relative_detector_id(6),
      stim::DemTarget::relative_detector_id(7)};
  std::vector<stim::DemTarget> t2 = {
      stim::DemTarget::relative_detector_id(0), stim::DemTarget::relative_detector_id(8),
      stim::DemTarget::relative_detector_id(9)};
  dem.append_error_instruction(p0, t0, "");
  dem.append_error_instruction(p1, t1, "");
  dem.append_error_instruction(p2, t2, "");

  TesseractConfig cfg;
  cfg.dem = dem;
  cfg.merge_errors = false;
  cfg.det_penalty = 0.0;

  TesseractDecoder raw_dec(cfg);
  CertiTesseractDecoder certi_dec(cfg);

  // Active detectors: {0, 1, 2, 8, 9} -> e0 has c0=3, e1 is blocked, e2 has c2=3.
  std::vector<DetectorCostTuple> tuples(raw_dec.num_errors);
  tuples[0] = {0, 3};  // unblocked, 3 of 4 dets active
  tuples[1] = {1, 1};  // blocked
  tuples[2] = {0, 3};  // unblocked, 3 of 3 dets active

  const double raw_dc = raw_dec.get_detcost(0, tuples);
  const double certi_dc = certi_dec.get_detcost_certified(0, tuples);
  const double true_best_rn = raw_dec.errors[2].likelihood_cost / 3.0;
  const double stale_incumbent_rn = raw_dec.errors[0].likelihood_cost / 3.0;

  // Check exact ratio ordering: e2 (w2/3) vs e1 (w1/5) vs e0 (w0/3)
  const int exact_e2_vs_e1 = exact_ratio_cmp(raw_dec.errors[2].likelihood_cost, 3,
                                             raw_dec.errors[1].likelihood_cost, 5);
  const int exact_e1_vs_e0_c3 = exact_ratio_cmp(raw_dec.errors[1].likelihood_cost, 5,
                                                raw_dec.errors[0].likelihood_cost, 3);
  const int exact_e2_vs_e0_c3 = exact_ratio_cmp(raw_dec.errors[2].likelihood_cost, 3,
                                                raw_dec.errors[0].likelihood_cost, 3);

  return {
      {"p0", p0},
      {"p1", p1},
      {"p2", p2},
      {"w0", raw_dec.errors[0].likelihood_cost},
      {"w1", raw_dec.errors[1].likelihood_cost},
      {"w2", raw_dec.errors[2].likelihood_cost},
      {"raw_d2e_0_order", raw_dec.d2e[0]},
      {"certi_d2e_0_order", certi_dec.certi_d2e[0]},
      {"raw_min_cost_e1_eq_e2", raw_dec.error_costs[1].min_cost == raw_dec.error_costs[2].min_cost},
      {"raw_inexact_early_break_fired",
       (raw_dec.errors[1].likelihood_cost * 3.0) >= (raw_dec.errors[0].likelihood_cost * 5.0)},
      {"exact_e2_lt_e1", exact_e2_vs_e1 < 0},
      {"exact_e1_lt_e0_c3", exact_e1_vs_e0_c3 < 0},
      {"exact_e2_lt_e0_c3", exact_e2_vs_e0_c3 < 0},
      {"raw_get_detcost", raw_dc},
      {"raw_get_detcost_hex", bits_hex(raw_dc)},
      {"stale_incumbent_w0_div_3", stale_incumbent_rn},
      {"true_best_w2_div_3", true_best_rn},
      {"raw_skipped_e2_overestimate", raw_dc > true_best_rn},
      {"raw_overestimate_ulps", ulp_diff(raw_dc, true_best_rn)},
      {"certi_get_detcost", certi_dc},
      {"certi_get_detcost_hex", bits_hex(certi_dc)},
      {"certi_sound_le_true_best", certi_dc <= true_best_rn},
  };
}

// =========================================================================
// PART A4: Incremental Cost Subtraction Drift at Goal (`tesseract.cc:677-713`)
// =========================================================================
json run_bug4_incremental_goal_drift() {
  // Single degree-7 error e0 (p = 0.0005) + 1-det error e1 (p = 0.02):
  // Simulate upstream incremental `next_cost = init_cost + w - sum(h_d)` vs exact cost.
  const double p0 = 0.0005;
  const double w0 = -std::log(p0 / (1.0 - p0));
  const double q0 = w0 / 7.0;
  double init_cost = 0.0;
  for (int i = 0; i < 7; ++i) init_cost += q0;
  double raw_goal_node_cost = init_cost + w0;
  for (int i = 0; i < 7; ++i) raw_goal_node_cost -= q0;

  // Certified goal node separates exact (g_hi, g_lo) and sets h_lo == 0.0 at num_dets == 0!
  TwoVal certi_g = dd_add_scalar({0.0, 0.0}, w0);
  return {
      {"p0", p0},
      {"w0", w0},
      {"w0_hex", bits_hex(w0)},
      {"raw_init_cost", init_cost},
      {"raw_goal_node_cost", raw_goal_node_cost},
      {"raw_goal_node_cost_hex", bits_hex(raw_goal_node_cost)},
      {"raw_goal_drift_ulps", ulp_diff(raw_goal_node_cost, w0)},
      {"certi_goal_cost_hi", certi_g.hi},
      {"certi_goal_cost_lo", certi_g.lo},
      {"certi_goal_drift_ulps", ulp_diff(certi_g.hi, w0)},
  };
}

// =========================================================================
// PART B: 2,500-Shot Real QLDPC, Color & Surface Code DEM Benchmark (5 x 500)
//         (Warm-up strictly isolated OUTSIDE steady_clock timers!)
// =========================================================================
struct BenchDataset {
  std::string name;
  std::string kind;  // "stim_circuit" or "wave4e_json"
  std::string path;
  size_t num_shots;
  int det_beam;
  uint64_t seed;
};

json run_real_qec_benchmarks(const std::string& repo_root, const std::string& wave4e_root) {
  const std::vector<BenchDataset> datasets = {
      {"ibm_bb_72_12_6_p002", "wave4e_json", wave4e_root + "/stim_datasets/ibm_bb_72_12_6.json",
       500, DEFAULT_DET_BEAM, 5001},
      {"ibm_bb_144_12_12_p002_qldpc", "wave4e_json",
       wave4e_root + "/stim_datasets/ibm_bb_144_12_12.json", 500, DEFAULT_DET_BEAM, 5002},
      {"color_code_d11_p010_mpp", "stim_circuit",
       repo_root +
           "/testdata/colorcodes/"
           "r=1,d=11,p=0.01,noise=data_qubit_X,c=color_code_mpp,q=91,gates=mpp.stim",
       500, DEFAULT_DET_BEAM, 5004},
      {"surface_code_d5_p002_si1000", "stim_circuit",
       repo_root +
           "/testdata/surfacecodes/r=5,d=5,p=0.002,noise=si1000,c=surface_code_Z,q=49,gates=cz.stim",
       500, DEFAULT_DET_BEAM, 5005},
      {"surface_code_d7_p002_si1000", "stim_circuit",
       repo_root +
           "/testdata/surfacecodes/r=7,d=7,p=0.002,noise=si1000,c=surface_code_Z,q=97,gates=cz.stim",
       500, DEFAULT_DET_BEAM, 5006},
  };

  json per_dataset = json::array();
  size_t total_shots = 0;
  size_t total_raw_shot_admiss_viols = 0;
  size_t total_certi_shot_admiss_viols = 0;
  size_t total_raw_edge_admiss_viols = 0;
  size_t total_certi_edge_admiss_viols = 0;
  size_t total_certi_strictly_better_cost = 0;
  size_t total_raw_strictly_better_cost = 0;
  double total_raw_ms = 0.0;
  double total_certi_ms = 0.0;

  for (const auto& ds : datasets) {
    std::vector<std::vector<uint64_t>> shots;
    stim::DetectorErrorModel dem;
    if (ds.kind == "wave4e_json") {
      dem = load_dem_from_wave4e_json(ds.path, shots, ds.num_shots);
      if (shots.size() < ds.num_shots) {
        auto extra = sample_nonempty_dem_shots(dem, ds.num_shots - shots.size(), ds.seed);
        for (auto& s : extra) shots.push_back(std::move(s));
      }
    } else {
      dem = load_stim_circuit_and_sample(ds.path, ds.num_shots, ds.seed, shots);
    }

    TesseractConfig cfg;
    cfg.dem = dem;
    cfg.det_beam = ds.det_beam;
    cfg.det_penalty = 0.0;
    cfg.merge_errors = true;
    cfg.no_revisit_dets = true;
    cfg.pqlimit = 200000;

    TesseractDecoder raw_dec(cfg);
    CertiTesseractDecoder certi_dec(cfg);

    // 1. Direct per-hyperedge admissibility check across ALL retained DEM errors:
    //    For each error e with syndrome S = edets[e] (k >= 1), h*(S) <= w_e,
    //    so any valid admissible heuristic MUST satisfy sum_{d in S} get_detcost(d, S) <= w_e!
    size_t raw_edge_viols = 0;
    size_t certi_edge_viols = 0;
    size_t num_deg_ge3 = 0;
    std::vector<DetectorCostTuple> edge_tuples(raw_dec.num_errors);
    for (size_t ei = 0; ei < raw_dec.num_errors; ++ei) {
      const auto& dets = raw_dec.edets[ei];
      if (dets.empty()) continue;
      if (dets.size() >= 3) ++num_deg_ge3;

      for (int d : dets) {
        for (int oei : raw_dec.d2e[d]) ++edge_tuples[oei].detectors_count;
      }

      double raw_h = 0.0;
      double certi_h = 0.0;
      for (int d : dets) {
        raw_h += raw_dec.get_detcost(static_cast<size_t>(d), edge_tuples);
        const double cdc = certi_dec.get_detcost_certified(static_cast<size_t>(d), edge_tuples);
        certi_h = add_down_nonneg(certi_h, cdc);
      }

      const double w_e = raw_dec.errors[ei].likelihood_cost;
      if (raw_h > w_e) ++raw_edge_viols;
      if (certi_h > w_e) ++certi_edge_viols;

      for (int d : dets) {
        for (int oei : raw_dec.d2e[d]) edge_tuples[oei].detectors_count = 0;
      }
    }

    // 2. Per-shot admissibility audit (outside timing loop!) comparing initial heuristic
    //    against the actual decoded optimal explanation cost h*(S) <= cost(solution).
    size_t raw_shot_viols = 0;
    size_t certi_shot_viols = 0;
    size_t raw_low_conf = 0;
    size_t certi_low_conf = 0;
    size_t certi_better = 0;
    size_t raw_better = 0;
    size_t obs_match = 0;
    std::vector<DetectorCostTuple> shot_tuples(raw_dec.num_errors);

    for (const auto& hits : shots) {
      for (uint64_t d : hits) {
        for (int ei : raw_dec.d2e[d]) ++shot_tuples[ei].detectors_count;
      }
      double raw_h0 = 0.0;
      double certi_h0 = 0.0;
      for (uint64_t d : hits) {
        raw_h0 += raw_dec.get_detcost(d, shot_tuples);
        certi_h0 = add_down_nonneg(certi_h0, certi_dec.get_detcost_certified(d, shot_tuples));
      }
      for (uint64_t d : hits) {
        for (int ei : raw_dec.d2e[d]) shot_tuples[ei].detectors_count = 0;
      }

      DecodeResult r_raw = raw_dec.decode_result(hits);
      DecodeResult r_certi = certi_dec.decode_result(hits);
      if (r_raw.low_confidence) ++raw_low_conf;
      if (r_certi.low_confidence) ++certi_low_conf;

      if (!r_raw.low_confidence && !r_certi.low_confidence) {
        TwoVal c_raw = exact_chain_cost_dd(raw_dec, r_raw.predicted_errors);
        TwoVal c_certi = exact_chain_cost_dd(raw_dec, r_certi.predicted_errors);
        // True h*(S) <= min(c_raw, c_certi)!
        TwoVal upper_h_star = (dd_cmp(c_raw, c_certi) <= 0) ? c_raw : c_certi;
        if (dd_cmp({raw_h0, 0.0}, upper_h_star) > 0) ++raw_shot_viols;
        if (dd_cmp({certi_h0, 0.0}, upper_h_star) > 0) ++certi_shot_viols;
        int cmp_sol = dd_cmp(c_certi, c_raw);
        if (cmp_sol < 0) ++certi_better;
        if (cmp_sol > 0) ++raw_better;
        if (r_raw.predictions == r_certi.predictions) ++obs_match;
      }
    }

    // 3. Timed Runtime Comparison with WARM-UP STRICTLY ISOLATED OUTSIDE steady_clock!
    //    Use median of 3 interleaved passes (raw, certi) to prevent CPU frequency/cache bias.
    const size_t warmup_n = std::min<size_t>(50, shots.size());
    volatile size_t sink = 0;
    for (size_t i = 0; i < warmup_n; ++i) {
      raw_dec.decode_to_errors(shots[i]);
      sink += raw_dec.predicted_errors_buffer.size();
      certi_dec.decode_to_errors(shots[i]);
      sink += certi_dec.predicted_errors_buffer.size();
    }

    std::vector<double> raw_times_ms;
    std::vector<double> certi_times_ms;
    for (int rep = 0; rep < 3; ++rep) {
      auto t0 = std::chrono::steady_clock::now();
      for (const auto& hits : shots) {
        raw_dec.decode_to_errors(hits);
        sink += raw_dec.predicted_errors_buffer.size();
      }
      auto t1 = std::chrono::steady_clock::now();

      auto t2 = std::chrono::steady_clock::now();
      for (const auto& hits : shots) {
        certi_dec.decode_to_errors(hits);
        sink += certi_dec.predicted_errors_buffer.size();
      }
      auto t3 = std::chrono::steady_clock::now();

      raw_times_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
      certi_times_ms.push_back(std::chrono::duration<double, std::milli>(t3 - t2).count());
    }
    (void)sink;
    std::sort(raw_times_ms.begin(), raw_times_ms.end());
    std::sort(certi_times_ms.begin(), certi_times_ms.end());
    const double raw_ms = raw_times_ms[1];
    const double certi_ms = certi_times_ms[1];
    const double ratio = (raw_ms > 0.0) ? (certi_ms / raw_ms) : 1.0;

    total_shots += shots.size();
    total_raw_shot_admiss_viols += raw_shot_viols;
    total_certi_shot_admiss_viols += certi_shot_viols;
    total_raw_edge_admiss_viols += raw_edge_viols;
    total_certi_edge_admiss_viols += certi_edge_viols;
    total_certi_strictly_better_cost += certi_better;
    total_raw_strictly_better_cost += raw_better;
    total_raw_ms += raw_ms;
    total_certi_ms += certi_ms;
    std::cerr << "[bench] " << ds.name << " (" << shots.size() << " shots): edge_viols raw="
              << raw_edge_viols << " certi=" << certi_edge_viols << " | shot_viols raw="
              << raw_shot_viols << " certi=" << certi_shot_viols << " | raw=" << std::fixed
              << std::setprecision(2) << raw_ms << "ms certi=" << certi_ms
              << "ms ratio=" << std::setprecision(4) << ratio << "x\n";

    per_dataset.push_back({
        {"name", ds.name},
        {"num_detectors", raw_dec.num_detectors},
        {"num_errors", raw_dec.num_errors},
        {"num_errors_deg_ge3", num_deg_ge3},
        {"det_beam", ds.det_beam},
        {"num_shots", shots.size()},
        {"raw_edge_admissibility_violations", raw_edge_viols},
        {"certi_edge_admissibility_violations", certi_edge_viols},
        {"raw_shot_admissibility_violations", raw_shot_viols},
        {"certi_shot_admissibility_violations", certi_shot_viols},
        {"raw_low_confidence", raw_low_conf},
        {"certi_low_confidence", certi_low_conf},
        {"certi_strictly_lower_cost_shots", certi_better},
        {"raw_strictly_lower_cost_shots", raw_better},
        {"observable_match_shots", obs_match},
        {"raw_median_ms", raw_ms},
        {"certi_median_ms", certi_ms},
        {"runtime_ratio_certi_over_raw", ratio},
    });
  }

  return {
      {"total_shots", total_shots},
      {"total_raw_edge_admissibility_violations", total_raw_edge_admiss_viols},
      {"total_certi_edge_admissibility_violations", total_certi_edge_admiss_viols},
      {"total_raw_shot_admissibility_violations", total_raw_shot_admiss_viols},
      {"total_certi_shot_admissibility_violations", total_certi_shot_admiss_viols},
      {"total_certi_strictly_lower_cost_shots", total_certi_strictly_better_cost},
      {"total_raw_strictly_lower_cost_shots", total_raw_strictly_better_cost},
      {"total_raw_median_ms", total_raw_ms},
      {"total_certi_median_ms", total_certi_ms},
      {"overall_runtime_ratio", (total_raw_ms > 0.0) ? (total_certi_ms / total_raw_ms) : 1.0},
      {"datasets", per_dataset},
  };
}

// =========================================================================
// PART C: Bit-Exact C++ Reference Vectors for Rust `certitesseract_crate` Parity
// =========================================================================
json build_cpp_rust_parity_vectors() {
  json div_cases = json::array();
  const std::vector<double> ws = {
      0.0, 1.0, 3.8918202981106265, 4.5951198501345898, 5.9889614168898637,
      6.2126060957515188, 6.9067547786485539, 7.6004023345003997,
      10.354343492919199, 1.0e-295, 1.0e-310, 1.0e-320, 1e12,
  };
  const std::vector<uint32_t> ks = {1, 2, 3, 5, 6, 7, 11, 13, 17};
  for (double w : ws) {
    for (uint32_t k : ks) {
      const double q = div_down(w, k);
      div_cases.push_back({
          {"w_bits", f64_bits(w)},
          {"k", k},
          {"div_down_bits", f64_bits(q)},
      });
    }
  }

  json add_cases = json::array();
  const std::vector<std::pair<double, double>> pairs = {
      {1.2972734327035422, 1.2972734327035422},
      {2.5945468654070844, 1.2972734327035422},
      {1.0354343492919198, 5.177171746459599},
      {1.0857717620714857, 6.514630572428914},
      {4.5951198501345898, 6.2126060957515188},
      {1.0, 1.1102230246251565e-16},
      {1.0, 1.6653345369377348e-16},
      {1.0e-295, 1.0e-295},
      {1.0e-310, 2.0e-310},
      {10.0, -3.8918202981106265},
      {1.0e308, 5.0e307},
  };
  for (const auto& [a, b] : pairs) {
    const TwoVal ts = two_sum(a, b);
    add_cases.push_back({
        {"a_bits", f64_bits(a)},
        {"b_bits", f64_bits(b)},
        {"two_sum_hi_bits", f64_bits(ts.hi)},
        {"two_sum_lo_bits", f64_bits(ts.lo)},
        {"add_down_bits", f64_bits(add_down(a, b))},
        {"sub_down_bits", f64_bits(sub_down(a, b))},
    });
  }

  json ratio_cases = json::array();
  const std::vector<std::tuple<double, uint32_t, double, uint32_t>> rcases = {
      {6.2126060957515188, 3, 10.354343492919199, 5},
      {10.354343492919199, 5, 6.2126060957515197, 3},
      {6.2126060957515188, 3, 6.2126060957515197, 3},
      {6.2126060957515188, 3, 12.425212191503038, 6},
      {3.8918202981106265, 3, 3.8918202981106265, 3},
      {4.5951198501345898, 7, 6.2126060957515188, 6},
      {CERTI_INF, 1, 6.2126060957515188, 3},
      {6.2126060957515188, 3, CERTI_INF, 1},
      {1.0e308, 3, 1.5e308, 5},
      {-1.0e308, 3, -1.5e308, 5},
      {1.0e308, 3, 1.0e-308, 5},
      {std::numeric_limits<double>::denorm_min(), 3,
       2.0 * std::numeric_limits<double>::denorm_min(), 6},
      {std::numeric_limits<double>::denorm_min(), 3,
       2.0 * std::numeric_limits<double>::denorm_min(), 5},
  };
  for (const auto& [wa, ka, wb, kb] : rcases) {
    ratio_cases.push_back({
        {"wa_bits", f64_bits(wa)},
        {"ka", ka},
        {"wb_bits", f64_bits(wb)},
        {"kb", kb},
        {"cmp", exact_ratio_cmp(wa, ka, wb, kb)},
    });
  }

  return {
      {"div_down_cases", div_cases},
      {"add_sub_cases", add_cases},
      {"ratio_cmp_cases", ratio_cases},
  };
}

}  // namespace

int main(int argc, char** argv) {
  std::string build_mode = "unknown";
  std::string out_json_path;
  std::string parity_json_path;
  bool run_bench = true;

  std::string repo_root =
      std::getenv("TESSERACT_REPO_ROOT") ? std::getenv("TESSERACT_REPO_ROOT") : "third_party/tesseract-decoder";
  std::string wave4e_root =
      std::getenv("CERTIMWPF_DATA_ROOT") ? std::getenv("CERTIMWPF_DATA_ROOT") : "../certimwpf";

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--mode" && i + 1 < argc) {
      build_mode = argv[++i];
    } else if (arg == "--out" && i + 1 < argc) {
      out_json_path = argv[++i];
    } else if (arg == "--parity-out" && i + 1 < argc) {
      parity_json_path = argv[++i];
    } else if (arg == "--repo-root" && i + 1 < argc) {
      repo_root = argv[++i];
    } else if (arg == "--data-root" && i + 1 < argc) {
      wave4e_root = argv[++i];
    } else if (arg == "--repro-only") {
      run_bench = false;
    }
  }

  json report;
  report["build_mode"] = build_mode;
  report["upstream_commit"] = "e93559ae8cd6d1679acc9812805ab4f8ed564a9b";
  report["bug1_direct_admissibility"] = run_bug1_direct_admissibility();
  report["bug2_suboptimal_astar"] = run_bug2_suboptimal_astar();
  report["bug3_d2e_sort_vs_early_break"] = run_bug3_d2e_sort_vs_early_break();
  report["bug4_incremental_goal_drift"] = run_bug4_incremental_goal_drift();
  if (run_bench) {
    report["qec_benchmarks"] = run_real_qec_benchmarks(repo_root, wave4e_root);
  }

  if (!out_json_path.empty()) {
    std::ofstream ofs(out_json_path, std::ios::binary);
    ofs << report.dump(2) << "\n";
  }
  if (!parity_json_path.empty()) {
    json parity = build_cpp_rust_parity_vectors();
    std::ofstream ofs(parity_json_path, std::ios::binary);
    ofs << parity.dump(2) << "\n";
  }

  // Concise human-readable stdout summary
  std::cout << "=== CertiTesseract Live C++ Reproducer [" << build_mode << "] ===\n";
  size_t b1_raw = 0, b1_certi = 0;
  for (const auto& x : report["bug1_direct_admissibility"]) {
    if (x["raw_admissibility_violated"].get<bool>()) ++b1_raw;
    if (x["certi_admissibility_violated"].get<bool>()) ++b1_certi;
  }
  std::cout << "[Bug 1] Direct get_detcost admissibility violations (k=3,5,6,7): raw=" << b1_raw
            << "/4, certi=" << b1_certi << "/4\n";

  size_t b2_raw_sub = 0, b2_raw_obs = 0, b2_certi_opt = 0;
  for (const auto& x : report["bug2_suboptimal_astar"]) {
    if (x["raw_returned_suboptimal"].get<bool>()) ++b2_raw_sub;
    if (x["raw_wrong_observable"].get<bool>()) ++b2_raw_obs;
    if (x["certi_returned_optimal"].get<bool>()) ++b2_certi_opt;
  }
  std::cout << "[Bug 2] End-to-End A* suboptimal decodes (INF_DET_BEAM, det_penalty=0): raw_subopt="
            << b2_raw_sub << "/5 (wrong_L0=" << b2_raw_obs << "/5), certi_opt=" << b2_certi_opt
            << "/5\n";

  const auto& b3 = report["bug3_d2e_sort_vs_early_break"];
  std::cout << "[Bug 3] d2e division-sort vs early-break skip: raw_skipped_overestimate="
            << b3["raw_skipped_e2_overestimate"].get<bool>()
            << " (+" << b3["raw_overestimate_ulps"].get<int64_t>()
            << " ULP), certi_sound=" << b3["certi_sound_le_true_best"].get<bool>() << "\n";

  const auto& b4 = report["bug4_incremental_goal_drift"];
  std::cout << "[Bug 4] Incremental goal cost drift: raw_drift="
            << b4["raw_goal_drift_ulps"].get<int64_t>()
            << " ULP, certi_drift=" << b4["certi_goal_drift_ulps"].get<int64_t>() << " ULP\n";

  if (run_bench) {
    const auto& qb = report["qec_benchmarks"];
    std::cout << "[Bench] Real QEC DEMs (" << qb["total_shots"].get<size_t>()
              << " shots): edge_admiss_viols raw="
              << qb["total_raw_edge_admissibility_violations"].get<size_t>()
              << " vs certi=" << qb["total_certi_edge_admissibility_violations"].get<size_t>()
              << " | shot_admiss_viols raw="
              << qb["total_raw_shot_admissibility_violations"].get<size_t>()
              << " vs certi=" << qb["total_certi_shot_admissibility_violations"].get<size_t>()
              << " | overall runtime ratio=" << std::fixed << std::setprecision(4)
              << qb["overall_runtime_ratio"].get<double>() << "x\n";
  }

  return 0;
}
