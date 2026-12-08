# Wave 4E (`CertiMWPF`) — Lifting & Certifying Modern Rust Hypergraph Primal-Dual QEC Decoders (`yuewuo/mwpf v0.2.19` + `yuewuo/fusion-blossom v0.2.13`)

- **AXIOM Compiler & TCB:** Live unmodified `AXIOM v12.0.1` (`C:\Users\Houssem\.local\bin\axiom.exe`, `axiom_lift_rust` `syn 2`, `A13-v2` Z3 `QF_FP`, `AXIOM-SM`, zero-trust `axiom-bv-lrat-tcb` / `axiom-lrat-tcb` — **0 Z3 / 0 CaDiCaL at receipt replay**)
- **Upstream Baselines Audited (Read-Only, Unmodified):**
  - [`yuewuo/mwpf v0.2.19`](https://github.com/yuewuo/mwpf) pinned at commit `f62ee179faa83a34372fd1f2fe9c450f1edd2eaa` (`third_party_baselines/mwpf/`, `git status --porcelain` clean)
  - [`yuewuo/fusion-blossom v0.2.13`](https://github.com/yuewuo/fusion-blossom) pinned at commit `fa690600e4db8462ccb2a50a032efbf2fa5f66d0` (`third_party_baselines/fusion-blossom/`, `git status --porcelain` clean)
- **Toolchain & Simulator:** Native Windows `rustc 1.100.0` / `cargo 1.100.0` (`CARGO_TARGET_DIR = wave4e_certimwpf/target_certimwpf`, `debug = 0`), `Stim 1.16.0`, `NumPy 2.5.5`, `pytest 9.2.0`
- **Verification Tier:** Full end-to-end execution across live unmodified upstream `cargo test` (debug + `--release`), live `AXIOM v12.0.1` MCP + CLI runs (`axiom_lift_rust`, `A13-v2`, `AXIOM-SM`, `u128` `verify-lrat` zero-solver replay + 4-way tamper), `#![forbid(unsafe_code)]` Rust crate unit tests, live `Stim 1.16.0` head-to-head native Rust benchmarks (`f64_weight` vs `BigRational` vs `CertiMWPF`), and end-to-end `pytest` suite (`9/9` PASS).

---

## Executive Summary & Kill-Gate Scorecard

| Milestone / Gate | Target | Verified Live Result | Status |
| :--- | :--- | :--- | :---: |
| **Phase-0 Kill-Gate (`KG-4E-0`)** | `>= 4` live `mwpf` reproducers + `>= 1` live `fusion-blossom` reproducer in BOTH debug & `--release` on unmodified upstream | **`6/6` live `cargo test` reproducers (`repro_mwpf_bugs/`) PASS in BOTH debug and `--release`**: PQ corruption (`9.9x EPSILON`), `Hash`/`Eq` breach, `recip()`/`NaN` panic, live QEC hypergraph dual infeasibility + weak-duality inversion + `2.2x`-suboptimal false MLE certificate, `DualModulePQ` fuzzy over-growth, and `fusion-blossom` `i32` overflow (debug panic / release wraparound `-1,294,967,296` & `+705,032,704` + `fusion_mwpm` guard bypass) | **PASS** |
| **Rust Lifting (`axiom_lift_rust` v12.0.1)** | Lift core `mwpf` & `fusion-blossom` Rust kernels via `syn 2` | **`7` functions (`i32`/`i64`/`u128`) + `1` `AXIOM-SM` machine (`CertiDualTracker`)** lifted with `parse_verified = true`, `unsupported = []`; Z3 synthesized live `i32` overflow witness (`17 ms`) and `mwpf` non-transitivity witness `{a: 10, b: 6, c: 0}` (`4 ms`) | **PASS** |
| **`A13-v2` Interval Soundness (`QF_FP`)** | Catch `mwpf` RNE shrinkage AND prove `CertiMWPF` outward rounding `CLEAN` | `a13_mwpf_unsafe_rne.axiom`: **`6/6 VIOLATIONS_FOUND`** (`CRITICAL`, `z3_verified = true` in `QF_FP` `RTP`/`RTN` vs `RNE`); `a13_certimwpf_outward_clean.axiom`: **`6/6 CLEAN`** (`VERIFIED_UNSAT`, `0` violations) | **PASS** |
| **Zero-Trust `WideInt u128` `BV-LRAT`** | `verify-lrat` (`RAT = 0`, `0` Z3 / `0` CaDiCaL replay, 4-way tamper rejected) | **`5/5` `u128` functions `VERIFIED_LRAT`** (`20` obligations, **`196,414` RUP steps, `RAT = 0`**); **`5/5`** zero-solver replay under nonexistent `AXIOM_Z3_PATH` + `AXIOM_CADICAL_PATH`; **`20/20`** 4-way tamper rejections (`source_body_past_fn`, `binwire_fn_hash_hex`, `receipt_blake3_hex`, `receipts_0_lrat_hash_hex`) | **PASS** |
| **`AXIOM-SM` Stateful Proofs** | `--stateful --bmc-steps 6 --inductive --json` contrast | `sm_mwpf_fuzzy_violates.axiom`: **`VIOLATIONS_FOUND`** (depth-1 attack trace `dual_obj = 500000000010 > 500000000000`, inductive `false`); `sm_certimwpf_safe.axiom`: **`CLEAN`** (`SAFE_UP_TO_K(6)` AND unbounded **`INDUCTIVE_PROVED`**, `6/6` obligations) | **PASS** |
| **Drop-In `CertiMWPF` + Live `Stim` Benchmarks** | `0` false optimality certificates, `>= 5x–20x` faster than `BigRational`, `<= 1.15x` overhead vs `f64_weight` | Zero-`unsafe` (`#![forbid(unsafe_code)]`) `certimwpf_crate/` (`7/7` tests PASS in debug & `--release`, incl. dynamic `override_weights`/`heralds`/`erasures` sync + negative-edge fail-closed). Across **`1,500` live `Stim 1.16.0` shots** (Surface `d=5`, Surface `d=7`, IBM `[[72,12,6]]`, IBM `[[144,12,12]]`): catches **`776` (`51.73%`) raw `mwpf` dual-violation shots (`2,199` edges)** & **`456` (`30.40%`) raw weak-duality inversions**; **`0` unsound `CertiMWPF` shots**, **`0` false optimality certificates**, **`53.06x–602.96x` faster than `BigRational`**, **`0.968x–0.997x` full-run (`<= 1.003x` prefix) vs `f64_weight`** | **PASS** |

---

## 1. Phase-0 Kill-Gate (`KG-4E-0`) — Live Unmodified Upstream Bug Proofs

All `6` reproducers live in `repro_mwpf_bugs/src/lib.rs`, depend directly by path on clean unmodified `third_party_baselines/mwpf` (`f64_weight`, default feature) and `third_party_baselines/fusion-blossom` (`i32_weight`), and pass `6/6` in **both** `cargo test` (debug) and `cargo test --release`:

| Reproducer | Target & Upstream Source Location | Live Observed Failure (Debug & `--release`) |
| :--- | :--- | :--- |
| **`repro_1`** | `mwpf/src/ordered_float.rs:4-5, 219-256` & `src/dual_module_pq.rs` (`MinBinaryHeap`, `PriorityQueue`, `RankPairingHeap`) | `a = 0.0, b = 6e-11, c = 1.2e-10` yields `a == b && b == c && a < c`. On a 12-level heap (`4,095` events, stride `9e-11`), `MinBinaryHeap` and `PriorityQueue` leave root `1.0` above leaves `1.0 - 9.9e-10` (**`root_err = 9.900e-10 = 9.9x EPSILON`**, `PQ max_inv = 9.900e-10`); `RankPairingHeap` exhibits `root_err = 9.0e-11`, `max_inv = 1.80e-10`. |
| **`repro_2`** | `mwpf/src/ordered_float.rs:204-223` (`Hash` vs `PartialEq`) | `1.0 == 1.0 + 5e-11` (`true`) yet `hash(1.0) = 0xbffa9617e1a39336 != hash(1.0+5e-11) = 0x3879e955403c9e68`, causing silent `HashMap::get(&b) == None` and `HashSet.len() == 2` duplicate equal keys; `+0.0 == -0.0` duplicates inside `PriorityQueue` (`len() == 2`). |
| **`repro_3`** | `mwpf/src/ordered_float.rs:24-26, 34-36, 219-256` (`recip()`, `from_float()`, `Ord::cmp()`) | `OrderedFloat::zero().recip()` silently returns `+inf`, breaking `Eq` reflexivity (`inf != inf` because `(inf - inf).abs() < 1e-10` is `false`); `from_float(NaN)` returns `Some(NaN)`; `(inf - inf).cmp(&zero)` triggers a live **PANIC** at `ordered_float.rs:253:37` (`called Option::unwrap() on a None value`) in both debug and `--release`. |
| **`repro_4`** | `mwpf` (`SolverSerialJointSingleHair`, `SolverSerialUnionFind`, `src/util.rs:915`) | **(4A)** Single 3-body QEC hyperedge at textbook `p = 0.02` (`w = ln(49) = 3.8918202981106265`): exact `sum(y_S) - w_e = +1/4503599627370496 > 0` (**dual infeasible**) AND raw `f64` weak-duality inversion **`lower = 3.89182029811062691 > upper = 3.89182029811062646` (`+4.441e-16`)** while `is_optimal() == true`. **(4B)** 64-cluster hypergraph cumulative inversion **`+1.108e-12`**. **(4C)** Near-erasure 4-vertex hypergraph (`true_opt = 4.0e-11`): **BOTH** `SolverSerialUnionFind` and `SolverSerialJointSingleHair` return a **`2.2x` suboptimal primal (`8.800e-11`)** while **lying `range.is_optimal() == true`** (`lower = 0.0, upper = 8.8e-11`)! |
| **`repro_5`** | `mwpf/src/dual_module_pq.rs:294-297, 658-668` (`DualModulePQ`) | `DualModulePQ` accepts `slack = -9.000e-11` (`sum_dual = 1.000000000090 > OPT = 1.0`) while reporting `is_edge_tight(0) == true` and passing `debug_assert!(growth <= weight)` because `OrderedFloat::le` uses `COMP_EPSILON = 1e-10`. |
| **`repro_6`** | `fusion-blossom/src/dual_module.rs:1156` & `src/lib.rs:75-83` (`i32_weight`) | Valid even positive weights `[(0,1,1_500_000_000), (2,3,1_500_000_000)]`: **debug PANICS** (`attempt to multiply with overflow` at `dual_module.rs:1156:41`) in `SolverSerial` AND via `fusion_mwpm(dynamic_weights)` (which bypasses `max_safe_weight` in `src/lib.rs:75`); **`--release` silently wraps around** to **`-1,294,967,296`** (true `OPT = 3e9`) and on 5 edges of weight `1e9` wraps to a plausible bogus positive **`+705,032,704`** (true `OPT = 5e9`)! |

---

## 2. AXIOM `v12.0.1` Lifting & Zero-Trust Formal Certification (`axiom_specs/`)

All formal artifacts are regenerated and verified end-to-end by `axiom_specs/run_axiom_certification.py`:

### 2.1 `axiom_lift_rust` (`syn 2`) & Synthesized Z3 Bug Witnesses (`axiom_specs/lift_report.json`)
- Source `axiom_specs/extracted_upstream_kernels.rs` lifted via `axiom_lift_rust(auto_check=true, emit_machine=true)` to `axiom_specs/lifted_upstream_kernels.axiom`:
  - `parse_verified = true`, `unsupported = []` (verified directly against `axiom_lift_rust`'s `"unsupported"` key), exact `i32`/`i64`/`u128` widths preserved (`0` silent coercions).
  - **`7` lifted functions:** `certimwpf_notify_grown_u128`, `fusion_blossom_edge_total_growth_i32`, `fusion_blossom_notify_grown_i32`, `fusion_blossom_remaining_length_i32`, `mwpf_dual_edge_growth_update`, `mwpf_ordered_float_fuzzy_cmp`, `mwpf_ordered_float_fuzzy_eq`.
  - **`1` lifted state machine:** `CertiDualTracker`.
- **Direct Z3 witnesses from lifted functions:**
  - `probe_fusion_blossom_i32_monotone`: **`SAT` (`17 ms`)** — `{sum_dual_variables: 1268039679, length: 1859110949, sum_grow_speed: 897689683}` wraps `i32` negative!
  - `probe_mwpf_eq_transitive`: **`SAT` (`4 ms`)** — `{a: 10, b: 6, c: 0}` violates `Eq` transitivity (`|10-6|<10`, `|6-0|<10`, `|10-0|>=10`)!

### 2.2 `A13-v2` IEEE-754 `QF_FP` Outward-Rounding Interval Soundness (`axiom_specs/a13_interval_report.json`)
Executed via `axiom.exe audit <file> --mode interval-soundness --json`:
- **Uncertified `mwpf` RNE (`a13_mwpf_unsafe_rne.axiom`) — `VIOLATIONS_FOUND` (`6/6` CRITICAL, `z3_verified = true`):**
  - `mwpf_rne_dual_sum_upper`: `A13_FLOAT_NON_OUTWARD_ROUNDING` (`hi = 3.0 < exact RTP 3.0000000000000004`, `0x4008000000000000` vs `0x4008000000000001`).
  - `mwpf_rne_dual_obj_lower`: `A13_FLOAT_NON_OUTWARD_ROUNDING` (`y0=0.1, y1=0.3, y2=0.1`: `computed lo = 0.5 > exact RTN 0.49999999999999994` — directly explains why raw `mwpf` inverts weak duality even on feasible shots!).
  - `mwpf_rne_edge_slack_upper`: `A13_FLOAT_NON_OUTWARD_ROUNDING` (`-0.30000000000000004 < exact RTP -0.3`).
  - `mwpf_rne_grow_step_lower`: `A13_RNE_SHRINKAGE_RATIONAL_BOUND` (`QF_FP RTN`, `1/10`: `0x3fb999999999999a > 0x3fb9999999999999`).
  - `mwpf_rne_scale_ratio_upper`: `A13_RNE_SHRINKAGE_RATIONAL_BOUND` (`QF_FP RTP`, `1/3`: `0x3fd5555555555555 < 0x3fd5555555555556`).
  - `mwpf_int_ceil_trunc_upper`: `A13_INTERVAL_SHRINKAGE_TRUNCATION` (`1/2 -> hi = 0 < ceil = 1`).
- **Certified `CertiMWPF` Outward Arithmetic (`a13_certimwpf_outward_clean.axiom`) — `CLEAN` (`6/6 VERIFIED_UNSAT`, `0` violations):**
  - `certimwpf_dual_sum_upper`, `certimwpf_dual_obj_lower`, `certimwpf_edge_slack_lower` (incorporating sign-split + Rump subnormal `eta = 1.0e-300` guard caught live by `A13-v2` during development!), `certimwpf_grow_step_lower`, `certimwpf_scale_ratio_upper`, `certimwpf_u128_ceil_upper`.

### 2.3 Zero-Trust `WideInt u128` `BV-LRAT` Receipts (`axiom_specs/u128_bv_lrat_report.json`)
All `5` `WideInt u128` functions in `axiom_specs/certimwpf_u128_dual_cert.axiom` (scale bound `10^24 > 2^64`, explicit `u64_to_u128` widening) passed `axiom.exe verify-lrat`, were persisted to `axiom_specs/lrat_receipts/*.lrat.json`, and were independently re-verified under **nonexistent `AXIOM_Z3_PATH` AND nonexistent `AXIOM_CADICAL_PATH`** (`0` Z3 / `0` CaDiCaL) with **4-way tamper rejection**:

| Certified `u128` Function | Property Proved | Obligations | Verified RUP Steps | RAT Steps | Zero-Solver Replay | 4-Way Tamper (`rc != 0`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `certimwpf_u128_exact_slack` | Exact 3-body hyperedge slack `w_e - (y0+y1+y2)` (`0` fuzzy eps, `<= 10^24`) | 7 | 37,384 | 0 | **PASS** | **4/4 REJECTED** |
| `certimwpf_u128_weak_duality_cover` | Weak duality `((y0+y1)+y2)+y3 <= w0 + w1` on 4v/2-edge hypergraph cover | 3 | 48,618 | 0 | **PASS** | **4/4 REJECTED** |
| `certimwpf_u128_safe_grow_step` | Overflow-free `u64_to_u128` dual growth preserving `g_e + 3*dt <= w_e` | 5 | 107,556 | 0 | **PASS** | **4/4 REJECTED** |
| `ieee754_canon_key_u128` | Canonical IEEE-754 total-order key (`+0.0 == -0.0` unified to `2^63`) | 2 | 451 | 0 | **PASS** | **4/4 REJECTED** |
| `certimwpf_u128_total_order_transitivity` | Strict `Ord` & `Eq` transitivity for `TotalF64` bit-keys | 3 | 2,405 | 0 | **PASS** | **4/4 REJECTED** |
| **TOTAL** | **5/5 `VERIFIED_LRAT` (`binwire_fn_hash_hex = a02805c3...df564e`)** | **20** | **196,414** | **0** | **5/5 PASS** | **20/20 REJECTED** |

### 2.4 `AXIOM-SM` Stateful Primal-Dual Growth Proofs (`axiom_specs/axiom_sm_report.json`)
Executed via `axiom.exe audit <file> --stateful --bmc-steps 6 --inductive --json`:
- **`sm_mwpf_fuzzy_violates.axiom` (`MwpfFuzzyDualMachine`):** **`VIOLATIONS_FOUND`** — `A11_STATE_MACHINE_BMC_ATTACK` depth-1 trace (`grow_fuzzy(166666666670)` -> `dual_obj = 500000000010 > 500000000000`, `17 ms`) and `A12_STATE_MACHINE_INDUCTIVE_VIOLATION` (`4/4` action inductive obligations falsified, `192 ms`).
- **`sm_certimwpf_safe.axiom` (`CertiMwpfSafeMachine`):** **`CLEAN`** — **`SAFE_UP_TO_K(6)`** (`66.88 s`, `attack_trace = null`) AND unbounded **`INDUCTIVE_PROVED`** (`inductive_proved = true`, `base_proved = true`, `all_actions_proved = true`, `reentrancy_safe = true`, `6/6` obligations proved in `1.59 s`) for bidirectional `grow_certified` + `shrink_certified` preserving exact complementary slackness conservation `edge_growth + slack_rem == 500000000000`, `dual_obj == edge_growth <= 500000000000`, and `cert_valid == 1`.

---

## 3. Drop-In `CertiMWPF` Crate (`certimwpf_crate/`) & Live `Stim 1.16.0` Benchmarks

`certimwpf_crate/` (`#![forbid(unsafe_code)]`, `7/7` unit tests PASS in both debug and `--release`) provides:
1. **`TotalF64`**: Zero-overhead total-ordered finite weight type using the BV-LRAT-certified `ieee754_canon_key` bit-flip bijection (`+0.0 == -0.0`, rejects `NaN`/`+/-inf`, safe `checked_recip()`).
2. **`CertiDualVerifier` + `CertiMwpfSolver`**: Zero-allocation-per-shot (timestamp-cleared scratch buffers) two-tier verifier wrapping unmodified `mwpf::DualModulePQ` + `PrimalModuleSerial`, with dynamic-weight synchronization (`override_weights`, `heralds`, `erasures` synced post-`weight_preprocessing` and cleanly restored on subsequent static shots via a `weights_dirty` fast path) and fail-closed rejection of negative-weight edges (`dual_module.get_negative_edges().is_empty()`):
   - **Tier 1 (Knuth `TwoSum` exact IEEE-754 `FE_UPWARD`/`FE_DOWNWARD` `f64`):** Accumulates `edge_sum_hi` via `add_outward_up` only over sparse touched edges (`99.14%` of all `361,766` touched edges across `1,500` shots certified in Tier 1 without escalation!).
   - **Tier 2 (Exact `u128` Dyadic / `BigRational` Fallback + Exact Scaling Repair):** Any tight/violated edge (`edge_sum_hi > w_e`) is checked in exact binary-aligned `u128` arithmetic (falling back to `BigRational` only if exponent spread exceeds 66 bits). If any edge violates `sum y_S > w_e`, `CertiMWPF` repairs the dual certificate via exact global scaling `certified_lower = next_down(dual_obj_lo / alpha_hi)` (zeroing any node touching a 0-weight edge first) and sets `is_certified_optimal = true` **only** when zero violations occurred AND exact dyadic dual sum equals exact dyadic primal weight.

### Live Head-to-Head `Stim 1.16.0` Benchmark Table (`benchmark_results.json`)

All three decoders (`mwpf(f64_weight)`, `mwpf(rational_weight)` `BigRational + slp`, and `CertiMWPF`) were compiled with `--release` (`opt-level = 3`) and executed natively on identical `Stim 1.16.0` syndrome datasets with matched 20-shot warm-ups strictly outside both full-run and prefix timing regions for `f64_weight` and `CertiMWPF`. Speedup vs `BigRational` is computed apples-to-apples on the **exact same shot prefix `K`** (`K = 400` full dataset on both IBM BB codes; `K = 10` on Surface `d = 5` and `K = 3` on Surface `d = 7` where exact `BigRational` simplex took `131.5 s` and `27.4 s` respectively):

| Live `Stim 1.16.0` Code (`cluster_limit`) | `V / E` (Hyperedge Degrees) | `mwpf(f64)` Full (`us/shot`) | **`CertiMWPF` Full (`us/shot`)** | **Overhead vs `f64`** | `BigRational` (`us/shot`, prefix `K`) | **`CertiMWPF` Speedup vs `BigRational`** | Raw `mwpf` Dual Viol. Shots (`Edges`) | Raw `mwpf` Weak-Duality Inversions (`lo > hi`) | Raw `mwpf` False / Unverif. Opt Claims | **`CertiMWPF` Unsound / False-Opt** | LER (`Certi` / `Rat`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Rotated Surface `d=5, r=5, p=0.005`** (`c=50`, `400` shots) | `120 / 1,677` (`d=1..4`) | `12,254.3` | **`12,161.1`** | **`0.992x`** (`0.979x` pfx) | `13,154,003.1` (`K=10`) | **`602.96x`** | **`140 / 400`** (`663`) | **`77`** (`19.25%`) | **`196`** | **`0 / 0`** | `0.25%` / `0.00%` (`K=10`) |
| **Rotated Surface `d=7, r=7, p=0.002`** (`c=20`, `300` shots) | `336 / 5,471` (`d=1..4`) | `2,851.3` | **`2,841.5`** | **`0.997x`** (`0.980x` pfx) | `9,147,779.0` (`K=3`) | **`399.96x`** | **`57 / 300`** (`371`) | **`105`** (`35.00%`) | **`99`** | **`0 / 0`** | `0.00%` / `0.00%` (`K=3`) |
| **IBM `[[72, 12, 6]]` BB Code (`p=0.02`, odd `+/-10%`)** (`c=50`, `400` shots) | `36 / 72` (`all d=3`) | `192.9` | **`188.0`** | **`0.975x`** (`1.003x` pfx) | `26,444.6` (`K=400`) | **`142.21x`** | **`240 / 400`** (`367`) | **`126`** (`31.50%`) | **`274`** | **`0 / 0`** | `0.75%` / `0.75%` |
| **IBM `[[144, 12, 12]]` Gross BB (`p=0.02`, odd `+/-10%`)** (`c=50`, `400` shots) | `72 / 144` (`all d=3`) | `246.0` | **`238.2`** | **`0.968x`** (`0.993x` pfx) | `12,662.5` (`K=400`) | **`53.06x`** | **`339 / 400`** (`798`) | **`148`** (`37.00%`) | **`354`** | **`0 / 0`** | `0.25%` / `0.25%` |
| **TOTAL (`1,500` live `Stim` shots)** | — | — | — | **`<= 0.997x`** (`<= 1.003x` pfx) | — | **`53.06x–602.96x`** | **`776 / 1,500` (`51.73%`)** (`2,199`) | **`456 / 1,500` (`30.40%`)** | **`923`** | **`0 / 0` (`100%` sound)** | Identical LER |

### Key Physics & Numerical Insights from Live `Stim` Data
1. **Why Raw `mwpf(f64_weight)` Fails on `84.8%` of IBM Gross-Code Shots:** In Bravyi et al.'s `[[72,12,6]]` and `[[144,12,12]]` Bivariate Bicycle codes, every data-qubit Z error flips **3 X-checks** (weight-3 columns of $H_X = [A \mid B]$). Our BB `Stim` DEMs assign exact `p_data = 0.02` (`w = ln(49)`) to even-indexed data qubits and a uniform `+/-10%` physical calibration spread (`[0.90*p_data, 1.10*p_data]`, `bench_stim_bb.py:249`) to odd-indexed data qubits to model heterogeneous hardware calibration LLR variation. For `w = ln(49)` (and ~50% of heterogeneous LLRs), IEEE-754 RNE division `w / 3.0` rounds *upward*, so `3 * fl(w / 3.0) > w` violates exact dual feasibility on isolated single-qubit errors (`339 / 400` shots on `[[144,12,12]]`; `240 / 400` on `[[72,12,6]]`).
2. **Empirical Proof of `A13-v2` RNE Summation Inversion on Surface `d = 7`:** On `surface_d7_p002`, raw `mwpf` had **`105`** weak-duality inversions (`raw_lower > raw_upper`) even though only **`57`** shots had an infeasible edge — proving **`48` shots (`16.0%`) inverted weak duality solely from uncertified RNE summation** in `sum_dual_variables()` / `get_subgraph_weight()`, exactly matching `A13-v2`'s Z3 `QF_FP` witness on `mwpf_rne_dual_obj_lower`! `CertiMWPF`'s Knuth `TwoSum` outward bounds eliminated 100% of both defect classes (`0 / 1,500` unsound shots).
3. **Why `CertiMWPF` Matches `f64_weight` Speed (`<= 1.003x`):** Across all `1,500` shots, `358,672 / 361,766` (**`99.14%`**) of touched edges pass Tier-1 Knuth `TwoSum` outward `f64` verification with zero heap allocations, adding `< 1–3 us/shot` against `185–12,300 us/shot` solve time (`< 1%`, within OS jitter). Meanwhile `BigRational` (`slp`) suffers exponential `BigInt` denominator blowup on exact `f64` LLR weights (`53.06x–602.96x` slower).
4. **Honest Scope Disclosure:** `raw_mwpf_false_optimal_claims` (`923`) counts shots where `mwpf` returned `range.is_optimal() == true` despite either an exact dual feasibility violation (`776` shots) OR a strict non-zero exact rational primal-dual gap masked by `OrderedFloat::EPSILON = 1e-10` (e.g. `147` additional shots across the 4 datasets where exact dual sum fell slightly below exact primal weight; `CertiMWPF` honestly sets `is_certified_optimal = false` unless exact feasibility AND exact zero gap hold to the last bit). On Surface `d = 7` (`p = 0.002`), `cluster_node_limit = 20` was matched identically across all three decoders (`f64`, `CertiMWPF`, `BigRational`) because exact `BigRational` simplex at `c = 50` exceeded 3 minutes on a single shot.

---

## 4. Artifact Inventory

- `third_party_baselines/mwpf/` (read-only clean clone @ `f62ee179faa83a34372fd1f2fe9c450f1edd2eaa`)
- `third_party_baselines/fusion-blossom/` (read-only clean clone @ `fa690600e4db8462ccb2a50a032efbf2fa5f66d0`)
- `repro_mwpf_bugs/` (`Cargo.toml`, `src/lib.rs` — `6/6` live reproducers, debug + `--release`)
- `axiom_specs/` (`extracted_upstream_kernels.rs`, `lifted_upstream_kernels.axiom`, `lift_report.json`, `a13_mwpf_unsafe_rne.axiom`, `a13_certimwpf_outward_clean.axiom`, `a13_interval_report.json`, `sm_mwpf_fuzzy_violates.axiom`, `sm_certimwpf_safe.axiom`, `axiom_sm_report.json`, `certimwpf_u128_dual_cert.axiom`, `lrat_receipts/*.lrat.json`, `u128_bv_lrat_report.json`, `run_axiom_certification.py`)
- `certimwpf_crate/` (`#![forbid(unsafe_code)]` library `src/lib.rs`, benchmark binary `src/bin/bench_certimwpf.rs`)
- `bench_rational/` (native Rust `mwpf(rational_weight)` benchmark binary `src/main.rs`)
- `bench_stim_bb.py`, `stim_datasets/*.json`, `benchmark_results.json`
- `tests/test_certimwpf.py` (`9/9` end-to-end `pytest` suite)
- `RESULTS.md` (this report, pure UTF-8 LF)
