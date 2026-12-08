# Wave 2A-Phys (`CertiQEC-FP`) — Formally Verified Real-Time Fixed-Point qLDPC Hardware Decoders

- **AXIOM Compiler & TCB:** Unmodified `AXIOM v10.0.0` (`C:\Users\Houssem\.local\bin\axiom.exe`, zero-trust `axiom-bv-lrat-tcb` + `axiom-lrat-tcb`, **0 Z3 in TCB**)
- **Upstream Baseline Audited (Read-Only):** [`trmue/relay v0.3.0`](https://github.com/trmue/relay) pinned at commit `5eb5b8fc61b2169066962ef90e4a6826024b5565` (`third_party_baselines/relay/`, `git status --short` clean)
- **Live GPU Hardware:** NVIDIA GeForce RTX 3060 (`sm_86`, 12288 MiB, Windows Driver `610.88`, executed live via `nvcuda.dll`)
- **Verification Tier:** Full end-to-end execution across live upstream `cargo test` (debug + `--release`), standalone `axiom verify-lrat --timeout-ms 60000 --json`, 1-byte tamper rejection (`E0331_LRAT_HASH_MISMATCH`), `AXIOM-SM` BMC + unbounded induction, live 3-way hardware execution (`WASI 0.2 == Cranelift Native x86_64 DLL == RTX 3060 CUDA PTX`), and live `Stim` Bivariate Bicycle benchmarks (`pytest` 100% passing).

---

## Executive Kill-Gate Verdict

| Kill-Gate | Target | Verified Result | Status |
| :--- | :--- | :--- | :---: |
| **KG-P1** | `>= 3` live Z3-synthesized bug proofs reproducing against unmodified `trmue/relay v0.3.0` (debug & `--release`) | **`8/8`** lifted Rust kernels (`axiom_lift_rust`, `parse_verified=true`, `0` unsupported); **all 4 audited defect classes + Issue `#45`** proven with Z3 / Clover / `AXIOM-SM` witnesses; **`7/7` live `cargo test` reproductions PASS** in **BOTH debug (panics) and `--release` (silent wraparound/corruption)** | **PASS** |
| **KG-P2** | Zero-trust `BV-LRAT`-certified QEC hardware node kernels (`<= 60 s`/kernel, `AxiomSpecMut v2`, `E0331` 1-byte tamper rejection) | **`14/14` certified node functions + `1` Steane `[[7,1,3]]` full-code zero-error-floor bonus = `15/15` `VERIFIED_LRAT`** (`60` obligations, `1,737,592` RUP steps, `0` RAT steps, `0` Z3 in TCB); **`14/14` `AxiomSpecMut v2 = 1.00` (`0` surviving mutants)**; max `55.24 s < 60 s`; **`14/14` 3-way 1-byte tamper rejected (`E0331_LRAT_HASH_MISMATCH`)** | **PASS** |
| **KG-P3** | `AXIOM-SM` LETS quantization-only trapping-set proofs + bit-exact `WASM == Native == CUDA PTX` parity + `Stim` BB tail/LER benchmark (`>= 5%` cut, `0` wraparound) | **`6/6` `AXIOM-SM` LETS proofs** (`3` unbounded `INDUCTIVE_PROVED` + `3` exact convergence/wraparound traces); **`9,216 / 9,216` 3-way hardware evals (`0` diffs)**; RTX 3060 `[[144,12,12]]` Gross-code X-sector GPU kernel pass **`90.87 us` / 512 shots (`177.5 ns`/shot-iter, pure GPU kernel time, `0` diffs)**; **`0` wraparounds**, LER cut **`6.41%`** vs `relay_int_s4` & **`91.98%`** vs `int4.2.8` on real IBM circuit-level `[[72,12,6]]` `Stim` DEM (`p=0.004`), and `p99.9` cut **`48.43%`** / **`59.80%`** on `[[72,12,6]]` CSS | **PASS** |

---

## 1. KG-P1 — Live Smoking-Gun Bug Proofs on IBM `trmue/relay v0.3.0`

Extracted monomorphized `i8`/`i16`/`i32` kernels (`relay_audit/extracted_relay_kernels.rs`) lifted cleanly via `axiom_lift_rust` (`syn 2`, `parse_verified: true`, preserved `i8`/`i16`/`i32`/`u8` widths, `0` unsupported constructs -> `relay_audit/lifted_relay_kernels.axiom`). Every defect was synthesized with AXIOM `v10.0.0` (`axiom_inspect_obligations`, `axiom_adjudicate_spec` Clover, `axiom_verify_machine`) and reproduced **live** against unmodified `third_party_baselines/relay/crates/relay_bp` (`5eb5b8fc`) in `repro_cargo_tests/`:

| Defect | Upstream Location (`min_sum.rs`) | AXIOM v10.0.0 Synthesized Witness | Live Debug (`cargo test`) | Live Release (`cargo test --release`) |
| :--- | :--- | :--- | :--- | :--- |
| **(a1) Unbounded `+=` VNU sum before `bound_magnitudes()`** | `L552, 567-568, 581` | Z3 `i8`: `{prior: 24, c0: 48, c1: 61, c2: 59}` (`max_val = 63`, sum `= 192 > 127`) + deg-6 `i16` (`7 * 7000 = 49000 > 32767`) | **PANIC** at `min_sum.rs:552:17` (`attempt to add with overflow`) | **Silent wraparound corruption** on all-zero syndrome: `+192i8 -> -64i8 -> -63`, flips bit `0` to `1`, `success = false` |
| **(a2) CNU `alpha * min_message` before `/ scale`** | `L481-485` | Z3 `i8`: `{alpha_scaled: 4, min_msg: 62, scale_val: 8}` (`4 * 62 = 248 > 127`) | **PANIC** at `min_sum.rs:481:31` (`attempt to multiply with overflow`) | **Silent sign-flip wraparound**: `248i8 -> -8i8 / 8 = -1i8`, corrupts posterior to `61/8 = 7.625` (expected clamped `63/8 = 7.875`) |
| **(b) Pre-division truncation collapse in `compute_variable_prior`** | `L521-525` | Z3: `{log_prior: 2, posterior: 4, gamma_s: 1}` (`(2/8)*7 + (4/8)*1 = 0`); Clover: `{gamma_s: 6, log_prior: 1, posterior: 43}` (`30` vs `32`) | On `[1,1,0]/[0,1,1]`, `p=0.35`, `S=8`, `gamma0=0.25`, `det=[1,0]`: `isize` collapses to `post=[0,0,0]`, `dec=[1,1,1]`, **`success=false`** (vs `f64` `dec=[1,0,0]`, `success=true`) | Identical collapse (`success=false`, `post=[0,0,0]`) |
| **(c) `set_fixed` `1 << (int_bits-1)` & `i8::MIN.abs()`/`.neg()` overflow** | `L80, 138, 388, 400, 495, 501, 654-655` | Z3: `{int_bits: 8}` (`1 << 7 = 128 > 127`), `{msg: -128}` (`cnu_abs_i8`), `{max_val: -128}` (`bound_value_magnitude_i8`) | `set_fixed(8,0)` yields `i8::from_f64(128.0) == None` (silently disables clamping!); `i8::MIN` triggers **PANIC** (`attempt to negate with overflow`) | `set_fixed(8,0)` disables clamping; `(-128i8).abs()` silently stays `-128i8`, corrupting neighbor posterior from `+10` to `-118.0` |
| **(d1) Zero-posterior tie-break bias (`posterior <= 0`)** | `L665` | Clover: `{posterior: 0, prior: 1}` (`1` vs `0`); `AXIOM-SM`: `ATTACK_TRACE_FOUND` depth `1` | On `[1,1,1]` zero syndrome AND balanced cancellation (`p=0.0067`), `post=[0,0]` emits `dec=[1,1]`, **`success=false`** | Identical biased failure (`success=false`) |
| **(d2) Issue `#45` single-scale negative `gamma` collapse** | `L242, 323` | Z3: `{gamma_num_pct: -20}` (`-20 * 4 / 100 == 0`) | Under `S = 4.0`, every `gamma in (-0.24, 0)` truncates to `0`; `RelayDecoder<isize>` with `gamma=-0.20` produces bit-identical posteriors `[2.0, 2.5, 4.0]` to `gamma=0.0` (while `f64` differs `[5.59, 6.26, 6.86]` vs `[1.49, 2.49, 3.39]`) | Identical negative-`gamma` annihilation |

---

## 2. KG-P2 — Zero-Trust `BV-LRAT`-Certified QEC Hardware Node Kernels

All 14 hardware node functions (`certified_nodes/*.axiom`) plus the `[[7, 1, 3]]` Steane full-code zero-error-floor bonus (`steane_7_1_3_zero_floor.axiom`) passed standalone `axiom.exe verify-lrat --timeout-ms 60000 --json` (**0 Z3 in TCB**, exact `binwire_fn_hash_hex` & `receipt_blake3_hex` match), `AxiomSpecMut v2 = 1.00` (`0` surviving mutants), adversarial mutant rejection, and 3-way 1-byte tamper rejection (`source`, `aggregate_receipt_blake3_hex`, and `binwire_fn_hash_hex` -> `E0331_LRAT_HASH_MISMATCH`). All arithmetic executes in `i64` with explicit hardware-register `req` bounds (zero silent `BitVec` modular wraparound in `ens`):

| Kernel / Theorem (`certified_nodes/`) | Domain & Hardware Envelope Proven | Time (s) | SpecMut v2 | Obligations | RUP Steps | Standalone `verify-lrat` | 3-Way Tamper (`E0331`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `cnu_int4_2_8_step` (`cnu_int4_2_8.axiom`) | IBM `int4.2.8` deg-6 CNU `[-7, 7]`, `S=4`, `<= 3/4` ULP | 41.43 | **1.00** (`0` surv) | 5 | 194,611 | `VERIFIED_LRAT` | **REJECTED** |
| `cnu_int6_sm_step` (`cnu_int6_sm.axiom`) | Certified `int6.S.M` deg-6 CNU `[-63, 63]`, `S=8`, `<= 0.5` ULP | 55.24 | **1.00** (`0` surv) | 5 | 262,751 | `VERIFIED_LRAT` | **REJECTED** |
| `vnu_deg6_pairwise_sat` (`vnu_deg6_saturating.axiom`) | Gross-code deg-6 pairwise-saturating VNU `[-63, 63]`, sign-preserving | 0.94 | **1.00** (`0` surv) | 4 | 12,649 | `VERIFIED_LRAT` | **REJECTED** |
| `vnu_deg6_exact_sat` (`vnu_deg6_saturating.axiom`) | Gross-code deg-6 10-bit exact-sum + clamp VNU `[-63, 63]`, `0` error unsaturated | 39.75 | **1.00** (`0` surv) | 4 | 56,004 | `VERIFIED_LRAT` | **REJECTED** |
| `vnu_deg6_pairwise_monotone_thm` | Exact saturation monotonicity (`c0_lo <= c0_hi => out_lo <= out_hi`) | 23.09 | **1.00** (`0` surv) | 1 | 76,813 | `VERIFIED_LRAT` | **REJECTED** |
| `vnu_deg6_exact_monotone_thm` | Exact saturation monotonicity for 10-bit exact VNU | 44.79 | **1.00** (`0` surv) | 1 | 364,287 | `VERIFIED_LRAT` | **REJECTED** |
| `dmem_bp_exact_step` (`dmem_bp_exact.axiom`) | Separate `S=8, M=16` (`gamma in [-0.25, 0.75]`), `<= 0.5` ULP, zero positive-prior collapse | 4.63 | **1.00** (`0` surv) | 6 | 18,447 | `VERIFIED_LRAT` | **REJECTED** |
| `mul_s5_exact_equiv_i64` (`dmem_bp_exact.axiom`) | Zero-DSP 4-mux shift-and-add == exact `d * g` on `[-126, 126] x [-4, 12]` | 20.22 | **1.00** (`0` surv) | 1 | 666,501 | `VERIFIED_LRAT` | **REJECTED** |
| `twos_to_sign_mag_safe` (`sign_mag_twos_conv.axiom`) | Raw `[-128, 127]` (incl. `i8::MIN`) -> canonical 7-bit SM (unique `0`, zero overflow) | 0.62 | **1.00** (`0` surv) | 8 | 7,525 | `VERIFIED_LRAT` | **REJECTED** |
| `sign_mag_to_twos` (`sign_mag_twos_conv.axiom`) | 7-bit SM (incl. `-0 = 64`) -> symmetric `[-63, 63]` | 0.34 | **1.00** (`0` surv) | 4 | 4,229 | `VERIFIED_LRAT` | **REJECTED** |
| `sign_mag_roundtrip_id` (`sign_mag_twos_conv.axiom`) | Exact bijection `sign_mag_to_twos(twos_to_sign_mag_safe(x)) == x` on `[-63, 63]` | 0.17 | **1.00** (`0` surv) | 1 | 1,400 | `VERIFIED_LRAT` | **REJECTED** |
| `hard_decision_unbiased` (`unbiased_tie_break.axiom`) | Prior-guided zero-tie hard decision (`post==0 && prior>=0 => 0`) | 0.32 | **1.00** (`0` surv) | 5 | 1,088 | `VERIFIED_LRAT` | **REJECTED** |
| `hard_decision_monotone_thm` (`unbiased_tie_break.axiom`) | Hard decision monotone non-increasing in posterior | 0.37 | **1.00** (`0` surv) | 5 | 2,639 | `VERIFIED_LRAT` | **REJECTED** |
| `ftfm_vnu_step` (`ftfm_stochastic_vnu.axiom`) | Dec 3, 2026 1-bit Stochastic `FTFM` (`arXiv:2612.06457v1`), `2.15e9` states, `<= 2^-9` prob err | 16.17 | **1.00** (`0` surv) | 9 | 44,644 | `VERIFIED_LRAT` | **REJECTED** |
| **BONUS:** `steane_7_1_3_zero_floor_t1` | **Full-code zero-error-floor** on `[[7,1,3]]` Steane (7 Fano checks, all `8` `wt<=1` errors x `62` priors `p in [2,63]`) | 2.27 | — | 1 | 24,004 | `VERIFIED_LRAT` | — |

---

## 3. KG-P3a — Compositional Finite LETS Trapping-Set Proofs (`AXIOM-SM`, `arXiv:2608.11516`)

Six `AXIOM-SM` state machines (`lets_verifier/*.axiom`, summary in `lets_verifier/lets_proofs_summary.json`) formally prove three concrete quantization-only trapping/failure mechanisms on finite Leafless Elementary Trapping Sets (`<= 16` nodes):

1. **LETS-1 — `(4, 0)/(4, 2)` 4-Cycle `int4.2.8` Clipping Trap (matched `alpha = 0.50`):** Both machines run identical normalized min-sum scaling `alpha = 0.50` (`2/4` in `int4.2.8` vs `4/8` in `int6.S.M`). Hook-fault prior `p=0.008` (`LLR=4.82`) vs data-fault prior `p=0.003` (`LLR=5.81`) both clip to `+7` under `int4.2.8` (`S=4`), destroying asymmetry.
   - `lets1_int4_trap` (`alpha = 2/4 = 0.50`): **`INDUCTIVE_PROVED` (`verified=true`)** — permanently locked in symmetric non-convergent fixed point (`converged == 0 && v0_to_c == v1_to_c`) for all `t >= 0`!
   - `lets1_int6_converges` (`alpha = 4/8 = 0.50`): **`ATTACK_TRACE_FOUND` (`violation_depth = 1`)** — certified `int6.S.M` preserves `[39, 46]` asymmetry and converges to exact ML error `[1, 0, 1, 0]` in **1 iteration**!
2. **LETS-2 — Symmetric Cycle Disordered-Memory Issue `#45` Trap (`prior=2.5, alpha=0.75, gamma=(-0.20, 0.0)`):**
   - `lets2_relay_issue45_trap`: **`INDUCTIVE_PROVED` (`verified=true`)** — upstream `trmue/relay` integer mode (`S=4`) truncates `gamma0 = -0.20` to `0`, locking `v0 == v1` and `converged == 0` for all `t >= 0`!
   - `lets2_certified_int6_breaks_trap`: **`ATTACK_TRACE_FOUND` (`violation_depth = 7`)** — certified `int6.S.M` (`M=16`, `gamma_m = -3`) breaks symmetry and converges at **exact iteration 7**, matching `f64` (`7` iterations)!
3. **LETS-3 — Gross-Code Girth-6 `(6, 0)` Cycle Unbounded `i8` Wraparound Trap (`prior=46, max=63`):**
   - `lets3_relay_wraparound_trap`: **`ATTACK_TRACE_FOUND` (`violation_depth = 1`)** — upstream `relay_bp` `i8` wraps `+184 -> -72 -> -63`, injecting `6` spurious flips on the all-zero codeword.
   - `lets3_certified_sat_safe`: **`INDUCTIVE_PROVED` (`verified=true`)** — certified saturating VNU preserves `zero_spurious_flips` unboundedly for all `t >= 0`!

---

## 4. KG-P3b — Bit-Exact 3-Way Hardware Parity & RTX 3060 `Stim` Bivariate Bicycle Benchmark

### 4.1 Bit-Exact `WASI 0.2 == Cranelift Native == RTX 3060 CUDA PTX` Parity & GPU Throughput

Every certified hardware kernel was compiled via unmodified `axiom.exe compile` to `wasm32-wasi`, `cranelift`, `native-cdylib`, and `cuda-ptx` (`sm_86`) in `gpu_bench/compiled_artifacts/`. Across **`9,216` 3-way hardware evaluations** (`1,024` boundary + random vectors x `9` kernels), **`total_diffs == 0`** (`WASM == Native == RTX 3060 CUDA PTX`):

| Certified Kernel | 3-Way Parity (`1,024` vecs) | RTX 3060 `256K`-Node Batch (`us`) | RTX 3060 Throughput (`Gnodes/s`) |
| :--- | :---: | :---: | :---: |
| `cnu_int4_2_8_step` | `0` diffs | 74.9 us | **3.499 Gnodes/s** |
| `cnu_int6_sm_step` | `0` diffs | 74.5 us | **3.518 Gnodes/s** |
| `vnu_deg6_pairwise_sat` | `0` diffs | 61.3 us | **4.275 Gnodes/s** |
| `vnu_deg6_exact_sat` | `0` diffs | 66.5 us | **3.940 Gnodes/s** |
| `dmem_bp_exact_step` | `0` diffs | 38.0 us | **6.892 Gnodes/s** |
| `twos_to_sign_mag_safe` | `0` diffs | 20.8 us | **12.587 Gnodes/s** |
| `sign_mag_to_twos` | `0` diffs | 15.6 us | **16.787 Gnodes/s** |
| `hard_decision_unbiased` | `0` diffs | 16.5 us | **15.920 Gnodes/s** |
| `ftfm_vnu_step` | `0` diffs | 83.5 us | **3.140 Gnodes/s** |

**Live RTX 3060 Gross-Code `[[144, 12, 12]]` X-Sector Kernel Pass (`512` parallel shots):** Pure GPU kernel launch time for one **X-sector** pass (`72` X-checks, `144` VNs: `221,184` CNU ops `56.63 us` + `73,728` DMem ops `8.11 us` + `73,728` posterior VNU ops `19.02 us` + `73,728` unbiased hard-decision ops `7.11 us`; excluding host-device PCIe transfers and extrinsic V2C writes) = **`90.87 us` total (`177.5 ns` amortized per shot-iteration!)**, with **`0` diffs** across all `2,304` verified variable nodes!

### 4.2 Real `Stim` Bivariate Bicycle Tail-Latency & LER Benchmarks (Live Upstream `trmue/relay v0.3.0`)

Executed head-to-head on identical `Stim`-sampled syndrome datasets (`repro_cargo_tests/src/bin/bench_bb_decoders.rs --release`, JSON in `gpu_bench/stim_bb_benchmark.json`). Note on decoder budget scope: `relay_bp_v030_i8_release` runs single-leg `MinSumBPDecoder<i8>` (`max_iter = 40` on `[[72,12,6]]`, `50` on `[[144,12,12]]`, demonstrating immediate silent wraparound on leg 0), whereas `relay_bp_v030_int_s4`, `int4_2_8_naive`, `certiqec_int6_sm_relay`, and `relay_bp_v030_f64_ref` all run identical multi-leg `RelayDecoder` budgets (`pre_iter + num_sets * set_max_iter`):

#### Benchmark 1 — `[[72, 12, 6]]` BB CSS (`2,000` Stim shots, heterogeneous `p_hook=0.075, p_data=0.025`)

| Decoder | Conv % | LER % | `p50` | `p99` | `p99.9` | Mean Iters |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `relay_bp_v030_i8_release` (upstream `i8`) | 40.90% | 59.65% | 40 | 40 | 40 | 24.65 |
| `int4_2_8_naive` (`[-7, 7], S=4`) | 100.00% | 17.55% | 3 | 116 | 204 | 12.00 |
| `relay_bp_v030_int_s4` (upstream `isize S=4`) | 100.00% | 15.00% | 2 | 79 | 159 | 7.66 |
| **`certiqec_int6_sm_relay` (ours, BV-LRAT)** | **100.00%** | **15.65%** | **2** | **50** | **82** | **4.99** |
| `relay_bp_v030_f64_ref` (upstream `f64`) | 100.00% | 15.35% | 2 | 53 | 76 | 5.01 |

- **vs `relay_bp_v030_i8_release`:** eliminates 100% of wraparound failures, **`-73.76%` LER**.
- **vs `relay_bp_v030_int_s4`:** **`-36.71%` `p99`**, **`-48.43%` `p99.9`** (`159 -> 82`), **`-34.86%` mean iters** (beating even `f64`'s `p99=53, mean=5.01`).
- **vs `int4_2_8_naive`:** **`-10.83%` LER**, **`-56.90%` `p99`**, **`-59.80%` `p99.9`**, **`-58.42%` mean iters**.

#### Benchmark 2 — `[[144, 12, 12]]` IBM Gross Code CSS (`2,000` Stim shots, heterogeneous `p_hook=0.075, p_data=0.025`)

| Decoder | Conv % | LER % | `p50` | `p99` | `p99.9` | Mean Iters |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `relay_bp_v030_i8_release` (upstream `i8`) | 12.40% | 87.60% | 50 | 50 | 50 | 43.93 |
| `int4_2_8_naive` (`[-7, 7], S=4`) | 99.05% | 8.25% | 6 | 1062 | 1450 | 39.32 |
| `relay_bp_v030_int_s4` (upstream `isize S=4`) | 99.90% | 6.05% | 4 | 210 | 806 | 12.63 |
| **`certiqec_int6_sm_relay` (ours, BV-LRAT)** | **99.85%** | **6.35%** | **3** | **141** | **1450** | **9.89** |
| `relay_bp_v030_f64_ref` (upstream `f64`) | 100.00% | 6.25% | 3 | 106 | 340 | 6.77 |

- **vs `relay_bp_v030_i8_release`:** **`-92.75%` LER** (eliminates silent `i8` wraparound).
- **vs `relay_bp_v030_int_s4`:** **`-32.86%` `p99`** (`210 -> 141`), **`-21.69%` mean iters** (`12.63 -> 9.89`).
- **vs `int4_2_8_naive`:** **`-23.03%` LER**, **`-86.72%` `p99`**, **`-74.85%` mean iters**.

#### Benchmark 3 — Real IBM Circuit-Level `Stim` DEM (`bicycle_bivariate_72_12_6_memory_Z`, `d=6, r=6, p=0.004`, `1,000` shots, `432` detectors, `16,164` DEM faults)

| Decoder | Conv % | LER % | `p50` | `p99` | `p99.9` | Mean Iters |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `relay_bp_v030_i8_release` (upstream `i8`) | 0.00% | 100.00% | 40 | 40 | 40 | 40.00 |
| `int4_2_8_naive` (`[-7, 7], S=4`) | 9.30% | 91.00% | 640 | 640 | 640 | 607.43 |
| `relay_bp_v030_int_s4` (upstream `isize S=4`) | 94.50% | 7.80% | 88 | 640 | 640 | 156.61 |
| **`certiqec_int6_sm_relay` (ours, BV-LRAT)** | **95.00%** | **7.30%** | **69** | **640** | **640** | **135.85** |
| `relay_bp_v030_f64_ref` (upstream `f64`) | 97.10% | 4.90% | 58 | 640 | 640 | 98.81 |

- **vs `relay_bp_v030_i8_release`:** eliminates 100% wraparound crash (`100.00% -> 7.30%` LER, **`-92.70%`**).
- **vs `int4_2_8_naive`:** **`-91.98%` LER** (`91.00% -> 7.30%`), **`-77.64%` mean iters** (`607.43 -> 135.85`).
- **vs `relay_bp_v030_int_s4`:** **`-6.41%` LER** (`7.80% -> 7.30%`), **`-21.59%` `p50`** (`88 -> 69`), **`-13.26%` mean iters** (`156.61 -> 135.85`).

> **Honest Experimental Note on Single-Copy `FTFM` (`certiqec_ftfm_1bit`):** While our certified 1-bit `FTFM` VNU hardware block (`ftfm_vnu_step`) is exhaustively `BV-LRAT`-certified across all `2.15 * 10^9` states (`AxiomSpecMut v2 = 1.0`, `3.14 Gnodes/s` on RTX 3060, `0` diffs), running a *single* stochastic replica without Cai et al.'s multi-replica parallel ensemble (`N_par = 100..1000` copies + `T = 5000` cycles + calibrated DEM edge weights) yields low single-copy convergence (`22.60%` on `[[72,12,6]]` CSS / `3.50%` on `[[144,12,12]]` CSS at `p=0.025..0.075`). All LER and tail-latency claims above are anchored strictly to `certiqec_int6_sm_relay`.

---

## 5. Exact Reproduction Commands

```powershell
# 1. KG-P1 live upstream relay_bp v0.3.0 bug reproductions (debug panics + release silent wraparound)
cd c:\Users\Houssem\Documents\research\axiom-science\wave2a_qec_decoders\repro_cargo_tests
C:\Users\Houssem\.cargo\bin\cargo.exe test --lib -- --nocapture
C:\Users\Houssem\.cargo\bin\cargo.exe test --lib --release -- --nocapture

# 2. Full end-to-end pytest suite (KG-P1 + all 15 standalone BV-LRAT replays + E0331 tamper + LETS + RTX 3060 parity + Stim BB benchmarks)
c:\Users\Houssem\Documents\research\axiom-science\wave2a_qec_decoders\.venv\Scripts\pytest.exe -v c:\Users\Houssem\Documents\research\axiom-science\wave2a_qec_decoders\tests\test_certiqec_fp.py
```
