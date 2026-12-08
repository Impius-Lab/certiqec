//! Live head-to-head Bivariate Bicycle qLDPC benchmark comparing:
//! 1. Unmodified upstream `trmue/relay v0.3.0` `MinSumBPDecoder<i8>` (release wraparound)
//! 2. Unmodified upstream `trmue/relay v0.3.0` `RelayDecoder<isize>` (S=4, max=127 integer mode)
//! 3. Coarse `int4.2.8` naive fixed-point ([-7, +7], S=4, <=0 tie-break, single-scale gamma)
//! 4. `CertiQEC-FP` BV-LRAT-certified `int6.S.M` Relay-BP ([-63, +63], S=8, M=16, exact DMem-BP,
//!    saturating VNU, unbiased zero-tie break — bit-identical to AXIOM CUDA PTX / WASI / Cranelift!)
//! 5. `CertiQEC-FP` BV-LRAT-certified 1-bit Stochastic `FTFM` (arXiv:2612.06457v1 — bit-identical
//!    to AXIOM `ftfm_vnu_step.ptx` on deg-6 CSS BB codes!)
//! 6. Unmodified upstream `trmue/relay v0.3.0` `RelayDecoder<f64>` (float64 reference)
//!
//! Input file format (plain ASCII emitted by `gpu_bench/stim_bb_benchmark.py`):
//!   Line 1: `<num_checks> <num_vars> <num_obs> <num_shots> <max_iter_pre> <num_relay_sets> <set_max_iter> <run_ftfm>`
//!   Line 2: `<num_vars> space-separated f64 error_priors`
//!   Next <num_checks> lines: `<deg> <v0> <v1> ...` (check-to-var adjacency)
//!   Next <num_obs> lines: `<deg> <v0> <v1> ...` (observable-to-var adjacency)
//!   Next <num_shots> lines: `<det_bits_01_str> <obs_bits_01_str>`

use ndarray::{Array1, Array2};
use rayon::prelude::*;
use relay_bp::bipartite_graph::SparseBipartiteGraph;
use relay_bp::bp::min_sum::{MinSumBPDecoder, MinSumDecoderConfig};
use relay_bp::bp::relay::{RelayDecoder, RelayDecoderConfig, StoppingCriterion};
use relay_bp::decoder::{Bit, Decoder};
use std::env;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::sync::Arc;
use std::time::Instant;

#[derive(Clone)]
struct CsrGraph {
    num_checks: usize,
    num_vars: usize,
    check_adj: Vec<Vec<usize>>,
    var_adj: Vec<Vec<(usize, usize)>>, // (check_idx, pos_in_check)
    obs_adj: Vec<Vec<usize>>,
    priors: Vec<f64>,
}

impl CsrGraph {
    fn to_relay_sparse(&self) -> Arc<SparseBipartiteGraph<Bit>> {
        let mut indptr = Vec::with_capacity(self.num_checks + 1);
        let mut indices = Vec::new();
        indptr.push(0usize);
        for row in &self.check_adj {
            let mut sorted = row.clone();
            sorted.sort_unstable();
            indices.extend_from_slice(&sorted);
            indptr.push(indices.len());
        }
        let data = vec![1u8; indices.len()];
        Arc::new(SparseBipartiteGraph::new(
            (self.num_checks, self.num_vars),
            indptr,
            indices,
            data,
        ))
    }

    fn check_syndrome(&self, bits: &[u8], det: &[u8]) -> bool {
        for (c, adj) in self.check_adj.iter().enumerate() {
            let mut par = 0u8;
            for &v in adj {
                par ^= bits[v];
            }
            if par != det[c] {
                return false;
            }
        }
        true
    }

    fn check_logical_error(&self, bits: &[u8], true_obs: &[u8]) -> bool {
        for (o, adj) in self.obs_adj.iter().enumerate() {
            let mut par = 0u8;
            for &v in adj {
                par ^= bits[v];
            }
            if par != true_obs[o] {
                return true;
            }
        }
        false
    }
}

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn clamp_i64(x: i64, lim: i64) -> i64 {
    if x < -lim {
        -lim
    } else if x > lim {
        lim
    } else {
        x
    }
}

/// Bit-exact certified `dmem_bp_exact_step` (matches `certified_nodes/dmem_bp_exact.axiom` & PTX!)
#[inline]
fn certified_dmem_step(log_prior: i64, posterior: i64, gamma_m: i64) -> i64 {
    let num = (log_prior << 4) + (posterior - log_prior) * gamma_m;
    let abs_num = num.abs();
    let mag = (abs_num + 8) >> 4;
    let signed_res = if num < 0 { -mag } else { mag };
    clamp_i64(signed_res, 63)
}

/// Bit-exact certified `hard_decision_unbiased` (matches `certified_nodes/unbiased_tie_break.axiom` & PTX!)
#[inline]
fn certified_hard_decision(posterior: i64, log_prior: i64) -> u8 {
    if posterior < 0 {
        1
    } else if posterior > 0 {
        0
    } else if log_prior < 0 {
        1
    } else {
        0
    }
}

/// Bit-exact certified `ftfm_vnu_step` (matches `certified_nodes/ftfm_stochastic_vnu.axiom` & PTX!)
#[inline]
fn certified_ftfm_vnu_step(
    c_bits: &[u8],
    p_ch: i64,
    mem_p: i64,
    prev_bit: u8,
    rng_u8: i64,
) -> (u8, i64) {
    let deg = c_bits.len();
    let sum_c: usize = c_bits.iter().map(|&b| b as usize).sum();
    let half = deg / 2;
    let hold = deg % 2 == 0 && sum_c == half;
    let maj_one = if sum_c > half {
        1u8
    } else if sum_c < half {
        0u8
    } else {
        prev_bit
    };
    let step_up = ((255 - mem_p) + 8) >> 4;
    let step_dn = (mem_p + 8) >> 4;
    let mem_next = if hold {
        mem_p
    } else if maj_one == 1 {
        mem_p + step_up
    } else {
        mem_p - step_dn
    };
    let eff_p = (mem_next + p_ch) >> 1;
    let out_bit = if eff_p > rng_u8 { 1u8 } else { 0u8 };
    (out_bit, mem_next)
}

/// Decode one shot with `CertiQEC-FP` certified `int6.S.M` Relay-BP (S=8, M=16, [-63, 63], alpha=6/8=0.75).
fn decode_certified_int6_sm(
    g: &CsrGraph,
    det: &[u8],
    pre_iter: usize,
    num_sets: usize,
    set_max_iter: usize,
    seed: u64,
) -> (Vec<u8>, bool, usize) {
    let n = g.num_vars;
    let m = g.num_checks;
    let priors_q: Vec<i64> = g
        .priors
        .iter()
        .map(|&p| {
            let llr = ((1.0 - p) / p).ln();
            clamp_i64((llr * 8.0).round() as i64, 63)
        })
        .collect();

    let mut v2c: Vec<Vec<i64>> = g
        .check_adj
        .iter()
        .map(|row| row.iter().map(|&v| priors_q[v]).collect())
        .collect();
    let mut c2v: Vec<Vec<i64>> = g.check_adj.iter().map(|row| vec![0i64; row.len()]).collect();
    let mut post: Vec<i64> = priors_q.clone();
    let mut gamma_m: Vec<i64> = vec![2i64; n]; // gamma0 = 0.125 (2/16)
    let mut bits = vec![0u8; n];
    let mut total_iters = 0usize;
    let mut rng_state = seed ^ 0xA5A5_1234_5678_9ABC;

    let run_leg = |max_it: usize,
                   v2c: &mut Vec<Vec<i64>>,
                   c2v: &mut Vec<Vec<i64>>,
                   post: &mut Vec<i64>,
                   gamma_m: &[i64],
                   bits: &mut Vec<u8>,
                   total_iters: &mut usize|
     -> bool {
        for _ in 0..max_it {
            *total_iters += 1;
            // CNU step (bit-exact match to `cnu_int6_sm_step`, alpha_num = 6 -> 0.75)
            for c in 0..m {
                let row = &v2c[c];
                let mut total_neg = det[c] as i64;
                let mut min1 = 63i64;
                let mut min2 = 63i64;
                for &val in row {
                    if val < 0 {
                        total_neg += 1;
                    }
                    let a = val.abs();
                    if a < min1 {
                        min2 = min1;
                        min1 = a;
                    } else if a < min2 {
                        min2 = a;
                    }
                }
                let out_min1 = (min1 * 6 + 4) >> 3;
                let out_min2 = (min2 * 6 + 4) >> 3;
                for j in 0..row.len() {
                    let cur = row[j];
                    let cur_neg = if cur < 0 { 1i64 } else { 0i64 };
                    let sign = (total_neg - cur_neg) & 1;
                    let mag = if cur.abs() == min1 { out_min2 } else { out_min1 };
                    c2v[c][j] = if sign == 1 { -mag } else { mag };
                }
            }
            // VNU + DMem-BP step (bit-exact match to `dmem_bp_exact_step` + `vnu_deg6_exact_sat` + `hard_decision_unbiased`)
            for v in 0..n {
                let pe = certified_dmem_step(priors_q[v], post[v], gamma_m[v]);
                let mut sum = pe;
                for &(c, pos) in &g.var_adj[v] {
                    sum += c2v[c][pos];
                }
                let p_sat = clamp_i64(sum, 63);
                post[v] = p_sat;
                bits[v] = certified_hard_decision(p_sat, priors_q[v]);
                for &(c, pos) in &g.var_adj[v] {
                    v2c[c][pos] = clamp_i64(sum - c2v[c][pos], 63);
                }
            }
            if g.check_syndrome(bits, det) {
                return true;
            }
        }
        false
    };

    if run_leg(
        pre_iter,
        &mut v2c,
        &mut c2v,
        &mut post,
        &gamma_m,
        &mut bits,
        &mut total_iters,
    ) {
        return (bits, true, total_iters);
    }

    for _set in 0..num_sets {
        // Sample disordered memory strength gamma_m in [-4, +10] (covering [-0.25, +0.625], M=16!)
        for v in 0..n {
            let r = (splitmix64(&mut rng_state) % 15) as i64;
            gamma_m[v] = r - 4; // uniform integer in [-4, +10]
        }
        // Relay resets v2c to prior while relaying posteriors!
        for c in 0..m {
            for (j, &v) in g.check_adj[c].iter().enumerate() {
                v2c[c][j] = priors_q[v];
                c2v[c][j] = 0;
            }
        }
        if run_leg(
            set_max_iter,
            &mut v2c,
            &mut c2v,
            &mut post,
            &gamma_m,
            &mut bits,
            &mut total_iters,
        ) {
            return (bits, true, total_iters);
        }
    }
    (bits, false, total_iters)
}

/// Decode one shot with coarse naive `int4.2.8` ([-7, +7], S=4, floor alpha=3/4, <=0 tie-break, single-scale gamma).
fn decode_int4_2_8_naive(
    g: &CsrGraph,
    det: &[u8],
    pre_iter: usize,
    num_sets: usize,
    set_max_iter: usize,
    seed: u64,
) -> (Vec<u8>, bool, usize) {
    let n = g.num_vars;
    let m = g.num_checks;
    let priors_q: Vec<i64> = g
        .priors
        .iter()
        .map(|&p| {
            let llr = ((1.0 - p) / p).ln();
            clamp_i64((llr * 4.0) as i64, 7)
        })
        .collect();

    let mut v2c: Vec<Vec<i64>> = g
        .check_adj
        .iter()
        .map(|row| row.iter().map(|&v| priors_q[v]).collect())
        .collect();
    let mut c2v: Vec<Vec<i64>> = g.check_adj.iter().map(|row| vec![0i64; row.len()]).collect();
    let mut post: Vec<i64> = priors_q.clone();
    let mut gamma_s: Vec<i64> = vec![0i64; n]; // trunc(4 * 0.125) = 0 (single-scale!)
    let mut bits = vec![0u8; n];
    let mut total_iters = 0usize;
    let mut rng_state = seed ^ 0x5A5A_4321_8765_CBA9;

    let run_leg = |max_it: usize,
                   v2c: &mut Vec<Vec<i64>>,
                   c2v: &mut Vec<Vec<i64>>,
                   post: &mut Vec<i64>,
                   gamma_s: &[i64],
                   bits: &mut Vec<u8>,
                   total_iters: &mut usize|
     -> bool {
        for _ in 0..max_it {
            *total_iters += 1;
            for c in 0..m {
                let row = &v2c[c];
                let mut total_neg = det[c] as i64;
                let mut min1 = 7i64;
                let mut min2 = 7i64;
                for &val in row {
                    if val < 0 {
                        total_neg += 1;
                    }
                    let a = val.abs();
                    if a < min1 {
                        min2 = min1;
                        min1 = a;
                    } else if a < min2 {
                        min2 = a;
                    }
                }
                let out_min1 = (min1 * 3) >> 2;
                let out_min2 = (min2 * 3) >> 2;
                for j in 0..row.len() {
                    let cur = row[j];
                    let cur_neg = if cur < 0 { 1i64 } else { 0i64 };
                    let sign = (total_neg - cur_neg) & 1;
                    let mag = if cur.abs() == min1 { out_min2 } else { out_min1 };
                    c2v[c][j] = if sign == 1 { -mag } else { mag };
                }
            }
            for v in 0..n {
                // Single-scale S=4 DMem-BP with relay_bp pre-division truncation & <=0 tie-break
                let pe = (priors_q[v] / 4) * (4 - gamma_s[v]) + (post[v] / 4) * gamma_s[v];
                let mut sum = pe;
                for &(c, pos) in &g.var_adj[v] {
                    sum += c2v[c][pos];
                }
                let p_sat = clamp_i64(sum, 7);
                post[v] = p_sat;
                bits[v] = if p_sat <= 0 { 1 } else { 0 };
                for &(c, pos) in &g.var_adj[v] {
                    v2c[c][pos] = clamp_i64(sum - c2v[c][pos], 7);
                }
            }
            if g.check_syndrome(bits, det) {
                return true;
            }
        }
        false
    };

    if run_leg(
        pre_iter,
        &mut v2c,
        &mut c2v,
        &mut post,
        &gamma_s,
        &mut bits,
        &mut total_iters,
    ) {
        return (bits, true, total_iters);
    }

    for _set in 0..num_sets {
        for v in 0..n {
            // Sample gamma in [-0.24, 0.66], scaled by S=4 and truncated -> negative gammas collapse to 0!
            let u = (splitmix64(&mut rng_state) as f64) / (u64::MAX as f64);
            let gf = -0.24 + 0.90 * u;
            gamma_s[v] = (4.0 * gf) as i64;
        }
        for c in 0..m {
            for (j, &v) in g.check_adj[c].iter().enumerate() {
                v2c[c][j] = priors_q[v];
                c2v[c][j] = 0;
            }
        }
        if run_leg(
            set_max_iter,
            &mut v2c,
            &mut c2v,
            &mut post,
            &gamma_s,
            &mut bits,
            &mut total_iters,
        ) {
            return (bits, true, total_iters);
        }
    }
    (bits, false, total_iters)
}

/// Decode one shot with `CertiQEC-FP` certified 1-bit Stochastic `FTFM` (arXiv:2612.06457v1).
/// Passes 1-bit stochastic messages (`out_bit`) on edges to break trapping sets while evaluating
/// syndrome convergence on the denoised tracking forecast memory hard decision (`mem_p >= 128`).
fn decode_certified_ftfm_1bit(
    g: &CsrGraph,
    det: &[u8],
    max_iters: usize,
    seed: u64,
) -> (Vec<u8>, bool, usize) {
    let n = g.num_vars;
    let m = g.num_checks;
    let p_ch: Vec<i64> = g
        .priors
        .iter()
        .map(|&p| ((p * 255.0).round() as i64).clamp(1, 254))
        .collect();
    let mut mem_p: Vec<i64> = p_ch.clone();
    let mut edge_bits: Vec<u8> = vec![0u8; n];
    let mut hard_bits: Vec<u8> = vec![0u8; n];
    let mut c2v_bit: Vec<Vec<u8>> = g.check_adj.iter().map(|row| vec![0u8; row.len()]).collect();
    let mut rng_state = seed ^ 0xF7F7_0123_4567_89AB;
    let mut local_c = Vec::with_capacity(8);

    // Check zero-error fast path
    if g.check_syndrome(&hard_bits, det) {
        return (hard_bits, true, 1);
    }

    for it in 1..=max_iters {
        // 1-bit XOR check node: outgoing bit = det[c] ^ XOR_{j != i} edge_bits[v_j]
        for c in 0..m {
            let row = &g.check_adj[c];
            let mut par = det[c];
            for &v in row {
                par ^= edge_bits[v];
            }
            for (j, &v) in row.iter().enumerate() {
                c2v_bit[c][j] = par ^ edge_bits[v];
            }
        }
        // Certified FTFM VNU step (exact match to `certified_nodes/ftfm_stochastic_vnu.axiom`)
        for v in 0..n {
            local_c.clear();
            for &(c, pos) in &g.var_adj[v] {
                local_c.push(c2v_bit[c][pos]);
            }
            let r_u8 = (splitmix64(&mut rng_state) & 255) as i64;
            let (out_b, next_m) =
                certified_ftfm_vnu_step(&local_c, p_ch[v], mem_p[v], edge_bits[v], r_u8);
            edge_bits[v] = out_b;
            mem_p[v] = next_m;
            hard_bits[v] = if next_m >= 128 { 1u8 } else { 0u8 };
        }
        if g.check_syndrome(&hard_bits, det) {
            return (hard_bits, true, it);
        }
        if g.check_syndrome(&edge_bits, det) {
            return (edge_bits, true, it);
        }
    }
    (hard_bits, false, max_iters)
}

fn percentiles(iters: &[usize]) -> (usize, usize, usize, usize, f64) {
    let mut s = iters.to_vec();
    s.sort_unstable();
    let n = s.len();
    let at = |q: f64| -> usize {
        let idx = ((q * (n as f64)).ceil() as usize).saturating_sub(1).min(n - 1);
        s[idx]
    };
    let mean = (s.iter().sum::<usize>() as f64) / (n as f64);
    (at(0.50), at(0.99), at(0.999), s[n - 1], mean)
}

fn summarize(
    name: &str,
    results: &[(bool, bool, usize)],
    elapsed_ms: f64,
) {
    let n = results.len();
    let conv = results.iter().filter(|r| r.0).count();
    let lerr = results.iter().filter(|r| r.1).count();
    let iters: Vec<usize> = results.iter().map(|r| r.2).collect();
    let (p50, p99, p999, max_it, mean_it) = percentiles(&iters);
    println!(
        "{{\"decoder\":\"{}\",\"shots\":{},\"converged\":{},\"conv_rate\":{:.6},\"logical_errors\":{},\"ler\":{:.6},\"iter_mean\":{:.2},\"iter_p50\":{},\"iter_p99\":{},\"iter_p999\":{},\"iter_max\":{},\"wall_ms\":{:.2}}}",
        name,
        n,
        conv,
        (conv as f64) / (n as f64),
        lerr,
        (lerr as f64) / (n as f64),
        mean_it,
        p50,
        p99,
        p999,
        max_it,
        elapsed_ms
    );
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let input_path = args.get(1).expect("usage: bench_bb_decoders <input.txt>");
    let file = File::open(input_path).expect("open input");
    let mut lines = BufReader::new(file).lines().map(|l| l.unwrap());

    let hdr: Vec<usize> = lines
        .next()
        .unwrap()
        .split_whitespace()
        .map(|s| s.parse().unwrap())
        .collect();
    let (num_checks, num_vars, num_obs, num_shots, pre_iter, num_sets, set_max_iter, run_ftfm) = (
        hdr[0], hdr[1], hdr[2], hdr[3], hdr[4], hdr[5], hdr[6], hdr[7],
    );

    let priors: Vec<f64> = lines
        .next()
        .unwrap()
        .split_whitespace()
        .map(|s| s.parse().unwrap())
        .collect();
    assert_eq!(priors.len(), num_vars);

    let mut check_adj = Vec::with_capacity(num_checks);
    let mut var_adj = vec![Vec::new(); num_vars];
    for c in 0..num_checks {
        let toks: Vec<usize> = lines
            .next()
            .unwrap()
            .split_whitespace()
            .map(|s| s.parse().unwrap())
            .collect();
        let deg = toks[0];
        let row = toks[1..=deg].to_vec();
        for (pos, &v) in row.iter().enumerate() {
            var_adj[v].push((c, pos));
        }
        check_adj.push(row);
    }

    let mut obs_adj = Vec::with_capacity(num_obs);
    for _ in 0..num_obs {
        let toks: Vec<usize> = lines
            .next()
            .unwrap()
            .split_whitespace()
            .map(|s| s.parse().unwrap())
            .collect();
        let deg = toks[0];
        obs_adj.push(toks[1..=deg].to_vec());
    }

    let mut shots_det = Vec::with_capacity(num_shots);
    let mut shots_obs = Vec::with_capacity(num_shots);
    for _ in 0..num_shots {
        let line = lines.next().unwrap();
        let mut parts = line.split_whitespace();
        let d_str = parts.next().unwrap();
        let o_str = parts.next().unwrap();
        shots_det.push(d_str.bytes().map(|b| b - b'0').collect::<Vec<u8>>());
        shots_obs.push(o_str.bytes().map(|b| b - b'0').collect::<Vec<u8>>());
    }

    let graph = CsrGraph {
        num_checks,
        num_vars,
        check_adj,
        var_adj,
        obs_adj,
        priors,
    };
    let sparse_h = graph.to_relay_sparse();
    let error_priors_arr = Array1::from_vec(graph.priors.clone());

    // 1. LIVE Upstream `trmue/relay v0.3.0` MinSumBPDecoder<i8> (release wraparound!)
    {
        let t0 = Instant::now();
        let cfg = Arc::new(MinSumDecoderConfig {
            error_priors: error_priors_arr.clone(),
            max_iter: pre_iter,
            alpha: Some(0.75),
            data_scale_value: Some(8.0),
            max_data_value: Some(63.0),
            ..Default::default()
        });
        let proto: MinSumBPDecoder<i8> = MinSumBPDecoder::new(sparse_h.clone(), cfg);
        let res: Vec<(bool, bool, usize)> = (0..num_shots)
            .into_par_iter()
            .map_init(
                || proto.clone(),
                |dec, idx| {
                    let det_arr = Array1::from_vec(shots_det[idx].clone());
                    let r = dec.decode_detailed(det_arr.view());
                    let bits = r.decoding.as_slice().unwrap();
                    let lerr = (!r.success) || graph.check_logical_error(bits, &shots_obs[idx]);
                    (r.success, lerr, r.iterations)
                },
            )
            .collect();
        summarize("relay_bp_v030_i8_release", &res, t0.elapsed().as_secs_f64() * 1e3);
    }

    // 2. LIVE Upstream `trmue/relay v0.3.0` RelayDecoder<isize> (S=4, max=127 integer mode)
    {
        let t0 = Instant::now();
        let bp_cfg = Arc::new(MinSumDecoderConfig {
            error_priors: error_priors_arr.clone(),
            max_iter: pre_iter,
            alpha: Some(0.75),
            gamma0: Some(0.125),
            data_scale_value: Some(4.0),
            max_data_value: Some(127.0),
            ..Default::default()
        });
        let relay_cfg = Arc::new(RelayDecoderConfig {
            pre_iter,
            num_sets,
            set_max_iter,
            gamma_dist_interval: (-0.24, 0.66),
            stopping_criterion: StoppingCriterion::NConv { stop_after: 1 },
            seed: 42,
            ..Default::default()
        });
        let proto: RelayDecoder<isize> =
            RelayDecoder::new(sparse_h.clone(), bp_cfg, relay_cfg);
        let res: Vec<(bool, bool, usize)> = (0..num_shots)
            .into_par_iter()
            .map_init(
                || proto.clone(),
                |dec, idx| {
                    let det_arr = Array1::from_vec(shots_det[idx].clone());
                    let r = dec.decode_detailed(det_arr.view());
                    let bits = r.decoding.as_slice().unwrap();
                    let lerr = (!r.success) || graph.check_logical_error(bits, &shots_obs[idx]);
                    (r.success, lerr, r.iterations)
                },
            )
            .collect();
        summarize("relay_bp_v030_int_s4", &res, t0.elapsed().as_secs_f64() * 1e3);
    }

    // 3. Coarse `int4.2.8` naive fixed-point ([-7, +7], S=4, <=0 tie-break, single-scale gamma)
    {
        let t0 = Instant::now();
        let res: Vec<(bool, bool, usize)> = (0..num_shots)
            .into_par_iter()
            .map(|idx| {
                let (bits, ok, iters) = decode_int4_2_8_naive(
                    &graph,
                    &shots_det[idx],
                    pre_iter,
                    num_sets,
                    set_max_iter,
                    42 + idx as u64,
                );
                let lerr = (!ok) || graph.check_logical_error(&bits, &shots_obs[idx]);
                (ok, lerr, iters)
            })
            .collect();
        summarize("int4_2_8_naive", &res, t0.elapsed().as_secs_f64() * 1e3);
    }

    // 4. `CertiQEC-FP` BV-LRAT-certified `int6.S.M` Relay-BP (S=8, M=16, [-63, 63], unbiased tie-break)
    {
        let t0 = Instant::now();
        let res: Vec<(bool, bool, usize)> = (0..num_shots)
            .into_par_iter()
            .map(|idx| {
                let (bits, ok, iters) = decode_certified_int6_sm(
                    &graph,
                    &shots_det[idx],
                    pre_iter,
                    num_sets,
                    set_max_iter,
                    42 + idx as u64,
                );
                let lerr = (!ok) || graph.check_logical_error(&bits, &shots_obs[idx]);
                (ok, lerr, iters)
            })
            .collect();
        summarize("certiqec_int6_sm_relay", &res, t0.elapsed().as_secs_f64() * 1e3);
    }

    // 5. Optional: `CertiQEC-FP` BV-LRAT-certified 1-bit Stochastic `FTFM` (arXiv:2612.06457v1)
    if run_ftfm != 0 {
        let t0 = Instant::now();
        let ftfm_max_iter = pre_iter + num_sets * set_max_iter;
        let res: Vec<(bool, bool, usize)> = (0..num_shots)
            .into_par_iter()
            .map(|idx| {
                let (bits, ok, iters) = decode_certified_ftfm_1bit(
                    &graph,
                    &shots_det[idx],
                    ftfm_max_iter,
                    1000 + idx as u64,
                );
                let lerr = (!ok) || graph.check_logical_error(&bits, &shots_obs[idx]);
                (ok, lerr, iters)
            })
            .collect();
        summarize("certiqec_ftfm_1bit", &res, t0.elapsed().as_secs_f64() * 1e3);
    }

    // 6. LIVE Upstream `trmue/relay v0.3.0` RelayDecoder<f64> (float64 reference)
    {
        let t0 = Instant::now();
        let bp_cfg = Arc::new(MinSumDecoderConfig {
            error_priors: error_priors_arr,
            max_iter: pre_iter,
            alpha: Some(0.75),
            gamma0: Some(0.125),
            ..Default::default()
        });
        let relay_cfg = Arc::new(RelayDecoderConfig {
            pre_iter,
            num_sets,
            set_max_iter,
            gamma_dist_interval: (-0.24, 0.66),
            stopping_criterion: StoppingCriterion::NConv { stop_after: 1 },
            seed: 42,
            ..Default::default()
        });
        let proto: RelayDecoder<f64> = RelayDecoder::new(sparse_h, bp_cfg, relay_cfg);
        let res: Vec<(bool, bool, usize)> = (0..num_shots)
            .into_par_iter()
            .map_init(
                || proto.clone(),
                |dec, idx| {
                    let det_arr = Array1::from_vec(shots_det[idx].clone());
                    let r = dec.decode_detailed(det_arr.view());
                    let bits = r.decoding.as_slice().unwrap();
                    let lerr = (!r.success) || graph.check_logical_error(bits, &shots_obs[idx]);
                    (r.success, lerr, r.iterations)
                },
            )
            .collect();
        summarize("relay_bp_v030_f64_ref", &res, t0.elapsed().as_secs_f64() * 1e3);
    }
    let _ = Array2::<f64>::zeros((0, 0));
}
