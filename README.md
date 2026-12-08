# CertiQEC — Formally Verified Numerical Soundness Suite for Open-Source QEC Decoders

**Apache-2.0 open-source numerical verification, live bug reproducers, and zero-`unsafe` drop-in certified kernels for three widely used quantum error correction decoders:**

1. **`CertiMWPF`** ([`certimwpf/`](./certimwpf/)) — targeting [`yuewuo/mwpf v0.2.19`](https://github.com/yuewuo/mwpf) (`f62ee179`) & [`yuewuo/fusion-blossom v0.2.13`](https://github.com/yuewuo/fusion-blossom) (`fa690600`)
2. **`CertiTesseract`** ([`certitesseract/`](./certitesseract/)) — targeting Google Quantum AI's [`quantumlib/tesseract-decoder`](https://github.com/quantumlib/tesseract-decoder) (`e93559ae`)
3. **`CertiQEC-FP`** ([`certiqec_fp/`](./certiqec_fp/)) — targeting IBM's [`trmue/relay v0.3.0`](https://github.com/trmue/relay) (`5eb5b8fc`)

Every numerical finding below is backed by standalone reproducers against pinned unmodified upstream commits, zero-`unsafe` (`#![forbid(unsafe_code)]`) drop-in Rust/C++20 kernels, and independently replayable zero-solver LRAT proof receipts (`RAT = 0`).

---

## Verified Results Summary

| Module | Upstream Target | Live Reproduced Defects | Certified Drop-In Result | Formal Proof Artifacts |
| :--- | :--- | :--- | :--- | :--- |
| **`CertiMWPF`** | `yuewuo/mwpf` (`f62ee179`) + `fusion-blossom` (`fa690600`) | `6/6` debug & `--release` repros: non-transitive `1e-10` `OrderedFloat` PQ corruption (`9.9x EPSILON`), `Hash`/`Eq` breach, `NaN`/`.recip()` panic, live hypergraph dual infeasibility & `2.2x`-suboptimal false MLE certificate, `DualModulePQ` fuzzy over-growth, `fusion-blossom` `i32` wraparound (`-1,294,967,296`). Across `1,500` live `Stim` shots (Surface `d=5, 7`, IBM `BB-72`, `BB-144`): **`776/1,500` (`51.73%`)** dual-violation shots & **`456/1,500` (`30.40%`)** weak-duality inversions. | **`0/1,500`** unsound shots, **`0`** false optimality certificates, **`53.06x–602.96x`** faster than `BigRational`, **`0.968x–0.997x`** vs. `f64_weight` (`99.14%` of touched edges certified in Tier-1 Knuth `TwoSum`, `#![forbid(unsafe_code)]`, dynamic `override_weights`/`heralds`/`erasures` synced). | `A13-v2` `QF_FP` (`6/6` vs. `6/6`), `5/5` `u128` `BV-LRAT` (`196,414` RUP, `0` RAT), `AXIOM-SM` unbounded induction. |
| **`CertiTesseract`** | `quantumlib/tesseract-decoder` (`e93559ae`) | `4/4` direct `get_detcost` `+1/+2 ULP` A\* admissibility violations (`k = 3, 5, 6, 7`), **`5/5` live exact-mode (`INF_DET_BEAM`) suboptimal decodes & wrong logical observable flips (`L0`)**, division-sorted vs. cross-mul early-break skip (`+1 ULP`), `-2 ULP` incremental goal drift. Across `2,500` real DEM shots (IBM `BB-72/144`, Color `d=11`, Surface `d=5/7` SI1000): **`471/2,500` (`18.84%`)** shot & `120` edge admissibility violations. | **`0/2,500`** shot & `0` edge violations, **`5/5`** optimal decodes & correct observables restored, **`1.0116x`** overall native C++20 speed (`surface_d5`: `1.0002x`, `surface_d7`: `1.0029x`), bit-exact (`f64::to_bits()`) C++20 ↔ `#![forbid(unsafe_code)]` Rust parity (`0` external deps). | `A13-v2` `QF_FP` (`6/6` vs. `6/6`), `5/5` `u128` `BV-LRAT` (`320,524` RUP, `0` RAT), `AXIOM-SM` non-vacuous induction. |
| **`CertiQEC-FP`** | `trmue/relay v0.3.0` (`5eb5b8fc`) | `7/7` debug & `--release` repros: unbounded `i8`/`i16` VNU overflow, CNU `alpha * min_msg` sign-flip wraparound, `compute_variable_prior` truncation collapse, `i8::MIN` negation overflow, zero-posterior tie-break bias, and Issue `#45` single-scale negative `gamma` annihilation. | `14` certified fixed-point node kernels + `[[7,1,3]]` Steane zero-error-floor theorem; **`9,216/9,216`** bit-exact `WASM == Native == CUDA PTX` parity (`0` diffs); **`6.41%`** LER cut vs. `relay_int_s4` & **`91.98%`** vs. `int4.2.8` on IBM `[[72,12,6]]` `Stim` DEM (`0` wraparounds). | `15/15` `BV-LRAT` (`1,737,592` RUP, `0` RAT, `1.00` spec mutation kill ratio), `6/6` `AXIOM-SM` LETS trapping-set proofs. |

---

## Quick Reproduction

Every Rust crate pins the exact upstream commit so tests run directly from a fresh clone *(note: `certimwpf/` compiles upstream `mwpf` / `highs-sys`, which requires `cmake` and `libclang` / `LIBCLANG_PATH` on Windows)*:

```bash
# 1. CertiTesseract standalone Rust kernel (zero external dependencies; includes 50k stress + C++ bit-exact parity)
cargo test --manifest-path certitesseract/certitesseract_crate/Cargo.toml --release

# 2. CertiMWPF drop-in certified dual verifier & dynamic-weight tests
cargo test --manifest-path certimwpf/certimwpf_crate/Cargo.toml --release

# 3. Live mwpf & fusion-blossom bug reproducers (run in both debug and --release)
cargo test --manifest-path certimwpf/repro_mwpf_bugs/Cargo.toml
cargo test --manifest-path certimwpf/repro_mwpf_bugs/Cargo.toml --release

# 4. Live trmue/relay v0.3.0 bug reproducers (run in both debug and --release)
cargo test --manifest-path certiqec_fp/repro_cargo_tests/Cargo.toml
cargo test --manifest-path certiqec_fp/repro_cargo_tests/Cargo.toml --release
```

Full C++20 `CertiTesseract` compilation instructions (against clean `quantumlib/tesseract-decoder @ e93559ae`), per-dataset tables, and formal verification logs live in:
- [`certimwpf/RESULTS.md`](./certimwpf/RESULTS.md)
- [`certitesseract/RESULTS.md`](./certitesseract/RESULTS.md)
- [`certiqec_fp/RESULTS.md`](./certiqec_fp/RESULTS.md)

## License

Apache License 2.0 ([`LICENSE`](./LICENSE)).
