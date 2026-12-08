//! KG-P1 Live Reproduction Test Suite against unmodified upstream
//! `trmue/relay` v0.3.0 (`5eb5b8fc61b2169066962ef90e4a6826024b5565`).
//!
//! Each test feeds concrete Z3/Clover-synthesized witnesses from
//! `relay_audit/audit_report.json` directly into upstream `MinSumBPDecoder<N>`
//! and `RelayDecoder<N>`.
//!
//! Run BOTH:
//!   cargo test -- --nocapture          (proves live debug panics + logic defects)
//!   cargo test --release -- --nocapture (proves silent two's-complement wraparound corruption)

#[cfg(test)]
mod kg_p1_live_reproductions {
    use ndarray::{array, Array1, Array2};
    use num_traits::FromPrimitive;
    use relay_bp::bipartite_graph::{BipartiteGraph, SparseBipartiteGraph};
    use relay_bp::bp::min_sum::{MinSumBPDecoder, MinSumDecoderConfig};
    use relay_bp::bp::relay::{RelayDecoder, RelayDecoderConfig, StoppingCriterion};
    use relay_bp::decoder::{Bit, Decoder};
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use std::sync::Arc;

    /// Defect (a1): Unbounded `+=` column sum in `compute_variable_to_check`
    /// (`min_sum.rs:552, 567-568, 581`) BEFORE `bound_magnitudes()`.
    ///
    /// Z3 witness: `{prior: 24, c0: 48, c1: 61, c2: 59}` on `i8` with `max_data_value = 63`.
    /// All four inputs are strictly positive and within `[-63, +63]`, and the syndrome is all-zero.
    /// Exact sum is `24 + 48 + 61 + 59 = 192 > i8::MAX (127)`.
    /// - Debug: PANICS with `attempt to add with overflow`.
    /// - Release: SILENTLY WRAPS `192i8 -> -64i8`, clamped to `-63`, flipping bit 0 to `1`
    ///   and causing `success == false` on the all-zero codeword!
    #[test]
    fn test_defect_a1_unbounded_vnu_sum_i8_z3_witness() {
        let h = SparseBipartiteGraph::from_dense(array![
            [1, 1, 0, 0],
            [1, 0, 1, 0],
            [1, 0, 0, 1],
        ]);
        let cfg = MinSumDecoderConfig {
            error_priors: array![0.01, 0.01, 0.01, 0.01],
            max_iter: 1,
            max_data_value: Some(63.0),
            data_scale_value: None,
            ..Default::default()
        };
        let mut dec: MinSumBPDecoder<i8> = MinSumBPDecoder::new(Arc::new(h), Arc::new(cfg));
        // Inject exact Z3-synthesized positive witness (all strictly within [0, 63])
        dec.set_log_prior_ratio(array![24i8, 48i8, 61i8, 59i8]);
        let zero_syndrome: Array1<Bit> = array![0, 0, 0];

        let outcome = catch_unwind(AssertUnwindSafe(|| dec.decode_detailed(zero_syndrome.view())));

        if cfg!(debug_assertions) {
            let err = outcome.expect_err(
                "Expected debug arithmetic overflow panic in relay_bp::compute_variable_to_check",
            );
            let msg = err
                .downcast_ref::<&str>()
                .copied()
                .or_else(|| err.downcast_ref::<String>().map(|s| s.as_str()))
                .unwrap_or("");
            println!("[KG-P1 Defect a1 DEBUG] Caught live upstream panic: {msg}");
            assert!(
                msg.contains("overflow"),
                "Expected overflow panic, got: {msg}"
            );
        } else {
            let res = outcome.expect("Release build wraps silently instead of panicking");
            println!(
                "[KG-P1 Defect a1 RELEASE] Silent wraparound on zero syndrome! decoding={:?}, posteriors={:?}, success={}",
                res.decoding, res.posterior_ratios, res.success
            );
            assert!(
                !res.success,
                "Expected silent wraparound to corrupt convergence on zero syndrome"
            );
            assert_eq!(
                res.decoding[0], 1,
                "Expected +192i8 wraparound (-64 -> clamped -63) to flip bit 0 to spurious error 1"
            );
            assert!(
                res.posterior_ratios[0] < 0.0,
                "Expected negative wrapped posterior, got {}",
                res.posterior_ratios[0]
            );
        }
    }

    /// Defect (a1-i16): Gross-code degree-6 VNU unbounded `+=` on `MinSumBPDecoder<i16>`.
    /// Every incident message is bounded by `max_data_value = 16383` (`< i16::MAX/2`),
    /// yet summing 6 checks + prior (`7 * 7000 = 49000 > 32767`) overflows `i16` before clamping.
    #[test]
    fn test_defect_a1_deg6_gross_code_vnu_sum_i16() {
        // Column 0 has degree 6 (matching IBM Gross code [[144,12,12]] column weight 6)
        let h = SparseBipartiteGraph::from_dense(array![
            [1, 1, 0, 0, 0, 0, 0],
            [1, 0, 1, 0, 0, 0, 0],
            [1, 0, 0, 1, 0, 0, 0],
            [1, 0, 0, 0, 1, 0, 0],
            [1, 0, 0, 0, 0, 1, 0],
            [1, 0, 0, 0, 0, 0, 1],
        ]);
        let cfg = MinSumDecoderConfig {
            error_priors: array![0.001, 0.001, 0.001, 0.001, 0.001, 0.001, 0.001],
            max_iter: 1,
            max_data_value: Some(16383.0),
            data_scale_value: None,
            ..Default::default()
        };
        let mut dec: MinSumBPDecoder<i16> = MinSumBPDecoder::new(Arc::new(h), Arc::new(cfg));
        dec.set_log_prior_ratio(array![7000i16, 7000, 7000, 7000, 7000, 7000, 7000]);
        let zero_syndrome: Array1<Bit> = array![0, 0, 0, 0, 0, 0];

        let outcome = catch_unwind(AssertUnwindSafe(|| dec.decode_detailed(zero_syndrome.view())));
        if cfg!(debug_assertions) {
            let err = outcome.expect_err("Expected i16 deg-6 VNU overflow panic in debug mode");
            let msg = err
                .downcast_ref::<&str>()
                .copied()
                .or_else(|| err.downcast_ref::<String>().map(|s| s.as_str()))
                .unwrap_or("");
            println!("[KG-P1 Defect a1-i16 DEBUG] Caught live deg-6 panic: {msg}");
            assert!(msg.contains("overflow"));
        } else {
            let res = outcome.expect("Release build wraps silently");
            println!(
                "[KG-P1 Defect a1-i16 RELEASE] Silent i16 wraparound! decoding={:?}, posterior[0]={}, success={}",
                res.decoding, res.posterior_ratios[0], res.success
            );
            assert!(!res.success);
            assert_eq!(res.decoding[0], 1);
            assert!(res.posterior_ratios[0] < 0.0);
        }
    }

    /// Defect (a2): CNU `alpha * min_message / scale` overflows `i8` BEFORE dividing by `scale`
    /// (`min_sum.rs:481-485`).
    /// Z3 witness: `alpha_scaled = 4` (`alpha = 0.5, scale = 8`), `min_msg = 62` -> `4 * 62 = 248`.
    #[test]
    fn test_defect_a2_cnu_alpha_mul_overflow_i8_z3_witness() {
        let h = SparseBipartiteGraph::from_dense(array![[1, 1]]);
        let cfg = MinSumDecoderConfig {
            error_priors: array![0.001, 0.001],
            max_iter: 1,
            alpha: Some(0.5),
            data_scale_value: Some(8.0),
            max_data_value: Some(63.0),
            ..Default::default()
        };
        let mut dec: MinSumBPDecoder<i8> = MinSumBPDecoder::new(Arc::new(h), Arc::new(cfg));
        // Bypass scale multiplication inside set_log_prior_ratio by setting via f64 prior:
        // 8.0 * 7.75 = 62 -> p = 1 / (1 + exp(7.75)) = 0.00043055
        let p = 1.0 / (1.0 + 7.75f64.exp());
        let cfg2 = MinSumDecoderConfig {
            error_priors: array![p, p],
            max_iter: 1,
            alpha: Some(0.5),
            data_scale_value: Some(8.0),
            max_data_value: Some(63.0),
            ..Default::default()
        };
        let h2 = SparseBipartiteGraph::from_dense(array![[1, 1]]);
        let mut dec2: MinSumBPDecoder<i8> = MinSumBPDecoder::new(Arc::new(h2), Arc::new(cfg2));
        let _ = &mut dec;
        let zero_syndrome: Array1<Bit> = array![0];

        let outcome = catch_unwind(AssertUnwindSafe(|| dec2.decode_detailed(zero_syndrome.view())));
        if cfg!(debug_assertions) {
            let err = outcome.expect_err("Expected CNU alpha * min_message overflow panic in debug");
            let msg = err
                .downcast_ref::<&str>()
                .copied()
                .or_else(|| err.downcast_ref::<String>().map(|s| s.as_str()))
                .unwrap_or("");
            println!("[KG-P1 Defect a2 DEBUG] Caught live CNU mul overflow panic: {msg}");
            assert!(msg.contains("overflow"));
        } else {
            let res = outcome.expect("Release wraps silently");
            // In release: 4i8 * 62i8 = 248 -> -8i8; -8i8 / 8i8 = -1i8 (sign-flipped!)
            // So posterior = 62 + (-1) = 61 -> 61/8 = 7.625 instead of (62 + 31)/8 = 11.625 (clamped 63/8 = 7.875)!
            println!(
                "[KG-P1 Defect a2 RELEASE] CNU wraparound corrupted posterior[0]={} (expected clamped 63/8=7.875; got (62-1)/8=7.625)",
                res.posterior_ratios[0]
            );
            assert!(
                (res.posterior_ratios[0] - 61.0 / 8.0).abs() < 1e-9,
                "Expected exact wraparound posterior 61/8=7.625, got {}",
                res.posterior_ratios[0]
            );
        }
    }

    /// Defect (b): Pre-division truncation collapse in `compute_variable_prior` (`min_sum.rs:521-525`).
    /// `(log_prior / scaled_one) * (scaled_one - gamma) + (posterior / scaled_one) * gamma`
    /// annihilates EVERY prior with `0 < |raw_prior| < scaled_one` (e.g. `p = 0.35`, `scale = 8` -> `raw = 4`)
    /// to exact `0` on Mem-BP iteration 1. On the 3-qubit repetition code with single-bit error `det = [1, 0]`,
    /// `MinSumBPDecoder<f64>` decodes `[1, 0, 0]` (`success = true`) in 1 iteration, while
    /// `MinSumBPDecoder<isize>` collapses ALL priors & posteriors to `0.0`, outputs `[1, 1, 1]`, and FAILS!
    #[test]
    fn test_defect_b_pre_division_truncation_collapse_membp() {
        let h = Arc::new(SparseBipartiteGraph::from_dense(array![
            [1, 1, 0],
            [0, 1, 1],
        ]));
        let cfg = Arc::new(MinSumDecoderConfig {
            // ln(0.65 / 0.35) = 0.61904; scaled by 8.0 -> raw integer prior = 4 < 8!
            error_priors: array![0.35, 0.35, 0.35],
            max_iter: 10,
            gamma0: Some(0.25), // memory_strength = 2
            data_scale_value: Some(8.0),
            max_data_value: Some(127.0),
            ..Default::default()
        });
        let single_bit_syndrome: Array1<Bit> = array![1, 0];

        // Float reference converges immediately on iteration 1 to [1, 0, 0]
        let cfg_f64 = Arc::new(MinSumDecoderConfig {
            error_priors: array![0.35, 0.35, 0.35],
            max_iter: 10,
            gamma0: Some(0.25),
            ..Default::default()
        });
        let mut dec_f64: MinSumBPDecoder<f64> = MinSumBPDecoder::new(h.clone(), cfg_f64);
        let res_f64 = dec_f64.decode_detailed(single_bit_syndrome.view());
        assert!(res_f64.success, "f64 Mem-BP must decode single-bit error");
        assert_eq!(res_f64.decoding, array![1, 0, 0]);

        // Upstream integer Mem-BP collapses (4 / 8) == 0 -> loses channel prior -> collapses to 0.0 -> FAIL!
        let mut dec_int: MinSumBPDecoder<isize> = MinSumBPDecoder::new(h, cfg);
        let res_int = dec_int.decode_detailed(single_bit_syndrome.view());
        println!(
            "[KG-P1 Defect b] f64: success={} decoding={:?} | isize(scale=8): success={} decoding={:?} posteriors={:?}",
            res_f64.success, res_f64.decoding, res_int.success, res_int.decoding, res_int.posterior_ratios
        );
        assert!(
            !res_int.success,
            "Expected integer pre-division truncation collapse to fail convergence"
        );
        assert_eq!(res_int.decoding, array![1, 1, 1]);
        assert_eq!(res_int.posterior_ratios, array![0.0, 0.0, 0.0]);
    }

    /// Defect (c): Two's-complement `set_fixed(8, 0)` sets `max_data_value = 128.0 > i8::MAX (127)`
    /// (`min_sum.rs:80, 138`), silently turning `self.max_data_value` into `None`, AND
    /// signed `i8::MIN (-128).abs()` overflows in `min_two_magnitudes` (`min_sum.rs:388, 400, 495`).
    #[test]
    fn test_defect_c_set_fixed_max_value_and_i8_min_abs_overflow() {
        // Part 1: set_fixed(8, 0) yields 128.0 which fails i8::from_f64 -> None!
        let mut cfg = MinSumDecoderConfig {
            error_priors: array![0.01, 0.01],
            max_iter: 1,
            ..Default::default()
        };
        cfg.set_fixed(8, 0);
        assert_eq!(cfg.max_data_value, Some(128.0));
        assert_eq!(
            i8::from_f64(cfg.max_data_value.unwrap()),
            None,
            "Upstream set_fixed(8, 0) computes 128.0 which fails i8::from_f64 and silently disables clamping!"
        );
        println!(
            "[KG-P1 Defect c1] set_fixed(8, 0) => max_data_value={:?}, i8::from_f64 => {:?} (clamping silently disabled!)",
            cfg.max_data_value,
            i8::from_f64(cfg.max_data_value.unwrap())
        );

        // Part 2: Z3 witness msg = i8::MIN (-128) triggers .abs() panic (debug) / negative min_message (release)
        let h = Arc::new(SparseBipartiteGraph::from_dense(array![[1, 1]]));
        let mut dec: MinSumBPDecoder<i8> = MinSumBPDecoder::new(h, Arc::new(cfg));
        dec.set_log_prior_ratio(array![i8::MIN, 10i8]);
        let detectors: Array1<Bit> = array![0];

        let outcome = catch_unwind(AssertUnwindSafe(|| dec.decode_detailed(detectors.view())));
        if cfg!(debug_assertions) {
            let err = outcome.expect_err("Expected i8::MIN.abs() overflow panic in debug mode");
            let msg = err
                .downcast_ref::<&str>()
                .copied()
                .or_else(|| err.downcast_ref::<String>().map(|s| s.as_str()))
                .unwrap_or("");
            println!("[KG-P1 Defect c2 DEBUG] Caught live i8::MIN.abs() panic: {msg}");
            assert!(msg.contains("overflow"));
        } else {
            let res = outcome.expect("Release wraps (-128i8).abs() silently to -128i8");
            // In release: min_two_magnitudes([-128, 10]) yields min1 = -128, min2 = 10!
            // Variable 1 receives check_to_var with sign(v0)=neg => neg(-128) = -128!
            // Then posterior[1] = 10 + (-128) = -118 (corrupted negative!) instead of 10 + (-127) or 10 + (-10)!
            println!(
                "[KG-P1 Defect c2 RELEASE] Silent i8::MIN.abs() corruption: posteriors={:?}, decoding={:?}",
                res.posterior_ratios, res.decoding
            );
            assert_eq!(res.posterior_ratios[1], -118.0);
        }
    }

    /// Defect (d1): Zero-posterior tie-break bias `(*posterior) <= N::zero()` (`min_sum.rs:665`)
    /// forces exact-zero ties (`posterior == 0`) to hard-decision bit `1` (error), even on a
    /// positive physical prior `p < 0.5` when balanced check messages cancel to `0`!
    #[test]
    fn test_defect_d1_zero_posterior_tie_break_bias() {
        // Variable 0 has strictly positive prior (+4, i.e. p < 0.5) and is connected to 2 checks:
        // Check 0 (syndrome 0) sends +4, Check 1 (syndrome 1) sends -8? Even simpler:
        // H = [[1, 1, 1]] with prior = 0.5 (exact LLR 0) and zero syndrome [0]:
        let h = Arc::new(SparseBipartiteGraph::from_dense(array![[1, 1, 1]]));
        let cfg = Arc::new(MinSumDecoderConfig {
            error_priors: array![0.5, 0.5, 0.5],
            max_iter: 10,
            ..Default::default()
        });
        let mut dec: MinSumBPDecoder<i16> = MinSumBPDecoder::new(h, cfg);
        let res = dec.decode_detailed(array![0].view());
        println!(
            "[KG-P1 Defect d1] Zero-posterior tie-break on zero syndrome [0]: posteriors={:?}, decoding={:?}, success={}",
            res.posterior_ratios, res.decoding, res.success
        );
        assert_eq!(res.posterior_ratios, array![0.0, 0.0, 0.0]);
        assert_eq!(res.decoding, array![1, 1, 1]);
        assert!(!res.success);

        // ALSO demonstrate positive-prior cancellation tie: H = [[1, 1]], prior = [+5, +10], syndrome = [1]
        // Check 0 sends: to v0 -> -10? No: min1 = 5 (at v0), min2 = 10 -> v0 gets -10 (posterior = -5),
        // Wait: if prior = [+5, +5], syndrome = [1]: v0 gets -5 => posterior[0] = 5 + (-5) = 0,
        // v1 gets -5 => posterior[1] = 5 + (-5) = 0!
        // Both variables hit EXACT ZERO posterior despite p < 0.5!
        // Relay outputs [1, 1] -> syndrome 1^1 = 0 != 1 (FAILS to converge on a single-bit error!)
        let h_pair = Arc::new(SparseBipartiteGraph::from_dense(array![[1, 1]]));
        let cfg_pair = Arc::new(MinSumDecoderConfig {
            error_priors: array![0.0067, 0.0067], // ln((1-p)/p) = 5.0
            max_iter: 10,
            ..Default::default()
        });
        let mut dec_pair: MinSumBPDecoder<i16> = MinSumBPDecoder::new(h_pair, cfg_pair);
        dec_pair.set_log_prior_ratio(array![5i16, 5i16]);
        let res_pair = dec_pair.decode_detailed(array![1].view());
        println!(
            "[KG-P1 Defect d1-cancel] Balanced cancellation on p=0.0067: posteriors={:?}, decoding={:?}, success={}",
            res_pair.posterior_ratios, res_pair.decoding, res_pair.success
        );
        assert_eq!(res_pair.posterior_ratios, array![0.0, 0.0]);
        assert_eq!(res_pair.decoding, array![1, 1]);
        assert!(!res_pair.success);
    }

    /// Defect (d2) / Issue #45: Single-scale integer truncation annihilates the entire negative
    /// `gamma` interval `(-0.24, 0.0)` of `RelayDecoderConfig::default()` when `data_scale_value <= 4.0`
    /// (`min_sum.rs:242, 323`), turning negative Relay memory legs into identical `gamma = 0` no-ops.
    #[test]
    fn test_defect_d2_issue45_single_scale_negative_gamma_collapse() {
        // 3-cycle H (every row weight 2, sum of rows = 0 mod 2) with odd-parity syndrome [1, 1, 1]:
        // every variable receives two negative check messages on iter 1, so posterior != prior on iter 2..5.
        let h = Arc::new(SparseBipartiteGraph::from_dense(array![
            [1, 1, 0],
            [0, 1, 1],
            [1, 0, 1],
        ]));
        let det: Array1<Bit> = array![1, 1, 1];

        let cfg_int_neg = Arc::new(MinSumDecoderConfig {
            error_priors: array![0.05, 0.08, 0.12],
            max_iter: 4,
            gamma0: Some(-0.20), // Z3 witness: -20% * 4 / 100 == 0!
            data_scale_value: Some(4.0),
            max_data_value: Some(127.0),
            ..Default::default()
        });
        let cfg_int_zero = Arc::new(MinSumDecoderConfig {
            error_priors: array![0.05, 0.08, 0.12],
            max_iter: 4,
            gamma0: Some(0.0),
            data_scale_value: Some(4.0),
            max_data_value: Some(127.0),
            ..Default::default()
        });
        let mut d_neg_int: MinSumBPDecoder<isize> = MinSumBPDecoder::new(h.clone(), cfg_int_neg);
        let mut d_zero_int: MinSumBPDecoder<isize> = MinSumBPDecoder::new(h.clone(), cfg_int_zero);
        let out_neg_int = d_neg_int.decode_detailed(det.view());
        let out_zero_int = d_zero_int.decode_detailed(det.view());

        // Compare against f64 where gamma0 = -0.20 materially changes posteriors vs gamma0 = 0.0!
        let cfg_f64_neg = Arc::new(MinSumDecoderConfig {
            error_priors: array![0.05, 0.08, 0.12],
            max_iter: 4,
            gamma0: Some(-0.20),
            ..Default::default()
        });
        let cfg_f64_zero = Arc::new(MinSumDecoderConfig {
            error_priors: array![0.05, 0.08, 0.12],
            max_iter: 4,
            gamma0: Some(0.0),
            ..Default::default()
        });
        let mut d_neg_f64: MinSumBPDecoder<f64> = MinSumBPDecoder::new(h.clone(), cfg_f64_neg);
        let mut d_zero_f64: MinSumBPDecoder<f64> = MinSumBPDecoder::new(h.clone(), cfg_f64_zero);
        let out_neg_f64 = d_neg_f64.decode_detailed(det.view());
        let out_zero_f64 = d_zero_f64.decode_detailed(det.view());

        // Also check RelayDecoderConfig::default() negative interval (-0.24, 0.0) under scale=4.0:
        let relay_default = RelayDecoderConfig::default();
        assert!(relay_default.gamma_dist_interval.0 < 0.0);
        for pct in -24..=-1 {
            let g = (pct as f64) / 100.0;
            assert_eq!(
                isize::from_f64(4.0 * g).unwrap(),
                0,
                "Every negative default Relay gamma in (-0.24, 0) truncates to 0 at scale=4.0"
            );
        }
        // Exercise RelayDecoder<isize> directly with negative explicit_gammas vs zero explicit_gammas
        let neg_gammas: Array2<f64> = array![[-0.20, -0.24, -0.15]];
        let zero_gammas: Array2<f64> = array![[0.0, 0.0, 0.0]];
        let mut r_neg: RelayDecoder<isize> = RelayDecoder::new(
            h.clone(),
            Arc::new(MinSumDecoderConfig {
                error_priors: array![0.05, 0.08, 0.12],
                max_iter: 4,
                gamma0: Some(-0.20),
                data_scale_value: Some(4.0),
                max_data_value: Some(127.0),
                ..Default::default()
            }),
            Arc::new(RelayDecoderConfig {
                pre_iter: 4,
                num_sets: 1,
                set_max_iter: 4,
                explicit_gammas: Some(neg_gammas),
                stopping_criterion: StoppingCriterion::All,
                ..Default::default()
            }),
        );
        let mut r_zero: RelayDecoder<isize> = RelayDecoder::new(
            h,
            Arc::new(MinSumDecoderConfig {
                error_priors: array![0.05, 0.08, 0.12],
                max_iter: 4,
                gamma0: Some(0.0),
                data_scale_value: Some(4.0),
                max_data_value: Some(127.0),
                ..Default::default()
            }),
            Arc::new(RelayDecoderConfig {
                pre_iter: 4,
                num_sets: 1,
                set_max_iter: 4,
                explicit_gammas: Some(zero_gammas),
                stopping_criterion: StoppingCriterion::All,
                ..Default::default()
            }),
        );
        assert_eq!(
            r_neg.decode_detailed(det.view()).posterior_ratios,
            r_zero.decode_detailed(det.view()).posterior_ratios
        );

        println!(
            "[KG-P1 Issue #45] isize(S=4) gamma=-0.20 posteriors={:?} == gamma=0.0 posteriors={:?} | f64 differs: {:?} vs {:?}",
            out_neg_int.posterior_ratios,
            out_zero_int.posterior_ratios,
            out_neg_f64.posterior_ratios,
            out_zero_f64.posterior_ratios
        );
        assert_eq!(out_neg_int.posterior_ratios, out_zero_int.posterior_ratios);
        assert_ne!(out_neg_f64.posterior_ratios, out_zero_f64.posterior_ratios);
    }
}
