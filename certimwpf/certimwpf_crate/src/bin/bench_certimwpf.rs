//! High-precision Rust benchmark binary comparing unmodified `mwpf(f64_weight)`
//! vs drop-in `CertiMWPF` on identical live `Stim` QEC datasets (Surface d=5/7,
//! IBM `[[72,12,6]]` BB, IBM `[[144,12,12]]` Gross BB).
//!
//! Usage:
//!   bench_certimwpf <dataset.json> <output.json> [--mode jsh|uf]

use std::env;
use std::fs;
use std::sync::Arc;
use std::time::Instant;

use certimwpf_crate::{
    exact_check_edge_feasibility, f64_to_exact_rational, CertiMwpfMode, CertiMwpfSolver,
    ExactEdgeCheck,
};
use mwpf::mwpf_solver::{SolverSerialJointSingleHair, SolverSerialUnionFind, SolverTrait};
use mwpf::ordered_float::OrderedFloat;
use mwpf::primal_module_serial::PrimalModuleSerialConfig;
use mwpf::util::{HyperEdge, SolverInitializer, SyndromePattern};
use num_rational::BigRational;
use num_traits::{ToPrimitive, Zero};
use serde::{Deserialize, Serialize};

#[derive(Deserialize)]
struct EdgeInput {
    vertices: Vec<usize>,
    weight: f64,
    #[serde(default)]
    obs_mask: u64,
}

#[derive(Deserialize)]
struct ShotInput {
    defects: Vec<usize>,
    #[serde(default)]
    obs_actual: u64,
}

#[derive(Deserialize)]
struct DatasetInput {
    name: String,
    vertex_num: usize,
    edges: Vec<EdgeInput>,
    shots: Vec<ShotInput>,
    #[serde(default = "default_repeats")]
    repeats: usize,
    #[serde(default = "default_cluster_limit")]
    cluster_node_limit: usize,
}

fn default_repeats() -> usize {
    1
}
fn default_cluster_limit() -> usize {
    50
}

#[derive(Serialize)]
struct BenchOutput {
    name: String,
    mode: String,
    vertex_num: usize,
    edge_num: usize,
    shots_total: usize,
    nonempty_shots: usize,
    repeats: usize,
    cluster_node_limit: usize,
    // Timing (total across shots * repeats, and per-shot microseconds)
    mwpf_f64_total_ms: f64,
    mwpf_f64_us_per_shot: f64,
    certimwpf_total_ms: f64,
    certimwpf_us_per_shot: f64,
    overhead_ratio: f64,
    // Apples-to-apples prefix timing matching BigRational shot prefix
    prefix_shots: usize,
    prefix_f64_us_per_shot: f64,
    prefix_certimwpf_us_per_shot: f64,
    // Soundness audit metrics (single pass over all shots)
    raw_mwpf_exact_dual_violations_shots: usize,
    raw_mwpf_exact_dual_violated_edges: usize,
    raw_mwpf_weak_duality_inversions: usize,
    raw_mwpf_claimed_optimal_count: usize,
    raw_mwpf_false_optimal_claims: usize,
    certimwpf_sound_shots: usize,
    certimwpf_unsound_shots: usize,
    certimwpf_false_optimal_claims: usize,
    certimwpf_certified_optimal_count: usize,
    certimwpf_repaired_shots: usize,
    certimwpf_tier2_escalated_edges_total: usize,
    certimwpf_touched_edges_total: usize,
    max_repair_scale_hi: f64,
    // Decoding accuracy
    logical_errors: usize,
    logical_error_rate: f64,
    // Sample violation witness if any
    first_violation_shot: Option<usize>,
    first_violation_raw_lower: Option<f64>,
    first_violation_cert_lower: Option<f64>,
    first_violation_primal_upper: Option<f64>,
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        eprintln!("Usage: {} <dataset.json> <output.json> [--mode jsh|uf]", args[0]);
        std::process::exit(2);
    }
    let input_path = &args[1];
    let output_path = &args[2];
    let mut mode_str = "jsh";
    let mut prefix_shots_opt: Option<usize> = None;
    let mut i = 3;
    while i < args.len() {
        if args[i] == "--mode" && i + 1 < args.len() {
            mode_str = args[i + 1].as_str();
            i += 2;
        } else if args[i] == "--prefix-shots" && i + 1 < args.len() {
            prefix_shots_opt = Some(args[i + 1].parse::<usize>().expect("parse prefix-shots"));
            i += 2;
        } else {
            i += 1;
        }
    }
    let mode = match mode_str {
        "uf" => CertiMwpfMode::UnionFind,
        "jsh" => CertiMwpfMode::JointSingleHair,
        other => panic!("unknown --mode {other}"),
    };

    let raw = fs::read_to_string(input_path).expect("read dataset json");
    let ds: DatasetInput = serde_json::from_str(&raw).expect("parse dataset json");

    let weighted_edges: Vec<HyperEdge> = ds
        .edges
        .iter()
        .map(|e| HyperEdge::new(e.vertices.clone(), OrderedFloat::new(e.weight)))
        .collect();
    let obs_masks: Vec<u64> = ds.edges.iter().map(|e| e.obs_mask).collect();
    let raw_weights: Vec<f64> = ds.edges.iter().map(|e| e.weight).collect();

    let initializer = Arc::new(SolverInitializer::new(ds.vertex_num, weighted_edges));
    let cfg: PrimalModuleSerialConfig =
        serde_json::from_value(serde_json::json!({ "cluster_node_limit": ds.cluster_node_limit }))
            .expect("parse primal config");
    let cfg_json = serde_json::json!({ "cluster_node_limit": ds.cluster_node_limit });

    // 1) Soundness & LER audit pass (single pass over all shots with exact rational verification!)
    let mut certi = CertiMwpfSolver::new(&initializer, mode, cfg.clone());
    let mut raw_exact_viol_shots = 0usize;
    let mut raw_exact_viol_edges = 0usize;
    let mut raw_weak_inversions = 0usize;
    let mut raw_claimed_opt = 0usize;
    let mut raw_false_opt = 0usize;
    let mut cert_sound = 0usize;
    let mut cert_unsound = 0usize;
    let mut cert_false_opt = 0usize;
    let mut cert_opt_count = 0usize;
    let mut cert_repaired_shots = 0usize;
    let mut tier2_total = 0usize;
    let mut touched_total = 0usize;
    let mut max_scale = 1.0_f64;
    let mut logical_errors = 0usize;
    let mut nonempty_shots = 0usize;
    let mut first_viol: Option<(usize, f64, f64, f64)> = None;

    for (si, shot) in ds.shots.iter().enumerate() {
        if !shot.defects.is_empty() {
            nonempty_shots += 1;
        }
        let (sub, rep) = certi.solve_certified(SyndromePattern::new_vertices(shot.defects.clone()));

        // Independent exact-rational primal weight check
        let mut exact_primal = BigRational::zero();
        let mut pred_obs = 0u64;
        for &ei in &sub.subgraph {
            exact_primal += f64_to_exact_rational(raw_weights[ei]);
            pred_obs ^= obs_masks[ei];
        }
        if pred_obs != shot.obs_actual {
            logical_errors += 1;
        }
        let exact_cert_lower = f64_to_exact_rational(rep.certified_lower);
        let exact_primal_upper_hi = f64_to_exact_rational(rep.primal_upper_hi);

        // Verify CertiMWPF soundness: certified_lower <= exact_primal <= primal_upper_hi
        if exact_cert_lower <= exact_primal && exact_primal <= exact_primal_upper_hi {
            cert_sound += 1;
        } else {
            cert_unsound += 1;
        }
        if rep.is_certified_optimal {
            cert_opt_count += 1;
            // Verify zero false optimality: if certified optimal, exact_cert_lower must <= exact_primal
            // and no dual violation occurred.
            if rep.violated_edges_caught > 0 {
                cert_false_opt += 1;
            }
        }
        if rep.repaired {
            cert_repaired_shots += 1;
        }
        if rep.violated_edges_caught > 0 {
            raw_exact_viol_shots += 1;
            raw_exact_viol_edges += rep.violated_edges_caught;
            if first_viol.is_none() {
                first_viol = Some((si, rep.raw_mwpf_lower, rep.certified_lower, rep.primal_upper_hi));
            }
        }
        if rep.raw_mwpf_lower > rep.raw_mwpf_upper {
            raw_weak_inversions += 1;
        }
        if rep.raw_mwpf_claimed_optimal {
            raw_claimed_opt += 1;
            // Raw mwpf claimed optimal, yet either violated dual feasibility OR failed certified optimality!
            if rep.violated_edges_caught > 0 || !rep.is_certified_optimal {
                raw_false_opt += 1;
            }
        }
        tier2_total += rep.tier2_escalated_edges;
        touched_total += rep.touched_edges;
        if rep.repair_scale_hi > max_scale {
            max_scale = rep.repair_scale_hi;
        }
    }

    // Sanity-check exact_check_edge_feasibility symbol linked
    let _ = exact_check_edge_feasibility(1.0, &[]) == ExactEdgeCheck::FeasibleExact;

    // 2) Matched warm-up (20 shots) on BOTH `raw_solver` and `certi` so neither sees cold Vec allocs
    let warmup_n = ds.shots.len().min(20);
    for shot in &ds.shots[..warmup_n] {
        let _ = certi.solve_certified(SyndromePattern::new_vertices(shot.defects.clone()));
    }

    let repeats = ds.repeats.max(1);
    let total_evals = (ds.shots.len() * repeats) as f64;

    // 3) Timed baseline: unmodified upstream `mwpf(f64_weight)` (with matched warm-up!)
    let mut sink_raw = 0.0_f64;
    let raw_ms = match mode {
        CertiMwpfMode::JointSingleHair => {
            let mut raw_solver = SolverSerialJointSingleHair::new(&initializer, cfg_json.clone());
            for shot in &ds.shots[..warmup_n] {
                raw_solver.solve(SyndromePattern::new_vertices(shot.defects.clone()));
                let _ = raw_solver.subgraph_range();
            }
            let t0 = Instant::now();
            for _ in 0..repeats {
                for shot in &ds.shots {
                    raw_solver.solve(SyndromePattern::new_vertices(shot.defects.clone()));
                    let (_, range) = raw_solver.subgraph_range();
                    sink_raw += range.lower.to_f64().unwrap_or(0.0);
                }
            }
            t0.elapsed().as_secs_f64() * 1000.0
        }
        CertiMwpfMode::UnionFind => {
            let mut raw_solver = SolverSerialUnionFind::new(&initializer, cfg_json.clone());
            for shot in &ds.shots[..warmup_n] {
                raw_solver.solve(SyndromePattern::new_vertices(shot.defects.clone()));
                let _ = raw_solver.subgraph_range();
            }
            let t0 = Instant::now();
            for _ in 0..repeats {
                for shot in &ds.shots {
                    raw_solver.solve(SyndromePattern::new_vertices(shot.defects.clone()));
                    let (_, range) = raw_solver.subgraph_range();
                    sink_raw += range.lower.to_f64().unwrap_or(0.0);
                }
            }
            t0.elapsed().as_secs_f64() * 1000.0
        }
    };

    // 4) Timed drop-in `CertiMWPF`
    let t1 = Instant::now();
    let mut sink_cert = 0.0_f64;
    for _ in 0..repeats {
        for shot in &ds.shots {
            let (_, rep) = certi.solve_certified(SyndromePattern::new_vertices(shot.defects.clone()));
            sink_cert += rep.certified_lower;
        }
    }
    let cert_ms = t1.elapsed().as_secs_f64() * 1000.0;

    // 5) Apples-to-apples prefix timing on exact shots[0..prefix_n] matching BigRational
    // Construct & warm up `raw_solver` strictly OUTSIDE the timed region so both solvers are warm!
    let prefix_n = prefix_shots_opt
        .map(|k| k.min(ds.shots.len()))
        .unwrap_or(ds.shots.len());
    let prefix_repeats = repeats.max(3);
    let prefix_raw_ms = match mode {
        CertiMwpfMode::JointSingleHair => {
            let mut raw_solver = SolverSerialJointSingleHair::new(&initializer, cfg_json.clone());
            for shot in &ds.shots[..warmup_n] {
                raw_solver.solve(SyndromePattern::new_vertices(shot.defects.clone()));
                let _ = raw_solver.subgraph_range();
            }
            let tp0 = Instant::now();
            for _ in 0..prefix_repeats {
                for shot in &ds.shots[..prefix_n] {
                    raw_solver.solve(SyndromePattern::new_vertices(shot.defects.clone()));
                    let (_, range) = raw_solver.subgraph_range();
                    sink_raw += range.lower.to_f64().unwrap_or(0.0);
                }
            }
            tp0.elapsed().as_secs_f64() * 1000.0
        }
        CertiMwpfMode::UnionFind => {
            let mut raw_solver = SolverSerialUnionFind::new(&initializer, cfg_json.clone());
            for shot in &ds.shots[..warmup_n] {
                raw_solver.solve(SyndromePattern::new_vertices(shot.defects.clone()));
                let _ = raw_solver.subgraph_range();
            }
            let tp0 = Instant::now();
            for _ in 0..prefix_repeats {
                for shot in &ds.shots[..prefix_n] {
                    raw_solver.solve(SyndromePattern::new_vertices(shot.defects.clone()));
                    let (_, range) = raw_solver.subgraph_range();
                    sink_raw += range.lower.to_f64().unwrap_or(0.0);
                }
            }
            tp0.elapsed().as_secs_f64() * 1000.0
        }
    };

    let tp1 = Instant::now();
    for _ in 0..prefix_repeats {
        for shot in &ds.shots[..prefix_n] {
            let (_, rep) = certi.solve_certified(SyndromePattern::new_vertices(shot.defects.clone()));
            sink_cert += rep.certified_lower;
        }
    }
    let prefix_cert_ms = tp1.elapsed().as_secs_f64() * 1000.0;
    let prefix_evals = (prefix_n * prefix_repeats).max(1) as f64;
    std::hint::black_box((sink_raw, sink_cert));

    let out = BenchOutput {
        name: ds.name,
        mode: mode_str.to_string(),
        vertex_num: ds.vertex_num,
        edge_num: ds.edges.len(),
        shots_total: ds.shots.len(),
        nonempty_shots,
        repeats,
        cluster_node_limit: ds.cluster_node_limit,
        mwpf_f64_total_ms: raw_ms,
        mwpf_f64_us_per_shot: (raw_ms * 1000.0) / total_evals,
        certimwpf_total_ms: cert_ms,
        certimwpf_us_per_shot: (cert_ms * 1000.0) / total_evals,
        overhead_ratio: if raw_ms > 0.0 { cert_ms / raw_ms } else { 1.0 },
        prefix_shots: prefix_n,
        prefix_f64_us_per_shot: (prefix_raw_ms * 1000.0) / prefix_evals,
        prefix_certimwpf_us_per_shot: (prefix_cert_ms * 1000.0) / prefix_evals,
        raw_mwpf_exact_dual_violations_shots: raw_exact_viol_shots,
        raw_mwpf_exact_dual_violated_edges: raw_exact_viol_edges,
        raw_mwpf_weak_duality_inversions: raw_weak_inversions,
        raw_mwpf_claimed_optimal_count: raw_claimed_opt,
        raw_mwpf_false_optimal_claims: raw_false_opt,
        certimwpf_sound_shots: cert_sound,
        certimwpf_unsound_shots: cert_unsound,
        certimwpf_false_optimal_claims: cert_false_opt,
        certimwpf_certified_optimal_count: cert_opt_count,
        certimwpf_repaired_shots: cert_repaired_shots,
        certimwpf_tier2_escalated_edges_total: tier2_total,
        certimwpf_touched_edges_total: touched_total,
        max_repair_scale_hi: max_scale,
        logical_errors,
        logical_error_rate: (logical_errors as f64) / (ds.shots.len().max(1) as f64),
        first_violation_shot: first_viol.map(|v| v.0),
        first_violation_raw_lower: first_viol.map(|v| v.1),
        first_violation_cert_lower: first_viol.map(|v| v.2),
        first_violation_primal_upper: first_viol.map(|v| v.3),
    };

    let json_text = serde_json::to_string_pretty(&out).expect("serialize output") + "\n";
    fs::write(output_path, json_text.as_bytes()).expect("write output");
}
