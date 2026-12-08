"""KG-P1 Formal Audit of IBM trmue/relay v0.3.0 (5eb5b8fc) using AXIOM v10.0.0 MCP.

Runs:
1. `axiom_lift_rust` (`syn 2`) on extracted monomorphized `min_sum.rs` fixed-point kernels.
2. `axiom_inspect_obligations` (Z3 SMT) to synthesize concrete witnesses for Defects (a)-(d) + Issue #45.
3. `axiom_adjudicate_spec` (Clover) to partition buggy vs fixed DMem-BP and hard-decision specs.
4. `axiom_verify_machine` (AXIOM-SM) to prove the zero-posterior `[1,1,1]` stopping-set trap.

Writes:
- `lifted_relay_kernels.axiom`
- `audit_report.json`
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from relay_audit.axiom_mcp_client import AxiomMcpClient

RELAY_COMMIT = "5eb5b8fc61b2169066962ef90e4a6826024b5565"


def run_audit() -> dict:
    rs_src = (ROOT / "extracted_relay_kernels.rs").read_text(encoding="utf-8")
    report: dict = {
        "upstream_repo": "https://github.com/trmue/relay",
        "upstream_version": "v0.3.0",
        "upstream_commit": RELAY_COMMIT,
        "lift_rust": {},
        "defects": {},
    }

    with AxiomMcpClient(cwd=ROOT) as cli:
        # 1. Lift extracted monomorphized Rust kernels via syn 2
        lift_res = cli.call_tool(
            "axiom_lift_rust",
            {
                "rust_source": rs_src,
                "module_name": "relay_bp_v030_lifted",
                "auto_check": True,
            },
        )
        report["lift_rust"] = {
            "ok": lift_res.get("ok"),
            "parse_verified": lift_res.get("parse_verified"),
            "lifted_functions": lift_res.get("lifted_functions", []),
            "preserved_int_widths": lift_res.get("preserved_int_widths", []),
            "unsupported_count": len(lift_res.get("unsupported", [])),
        }
        lifted_src = lift_res.get("axiom_source") or lift_res.get("source") or ""
        if lifted_src:
            (ROOT / "lifted_relay_kernels.axiom").write_text(lifted_src, encoding="utf-8")

        # 2. Defect (a): Unbounded += VNU column sum overflow/sign-flip on i8 BEFORE bound_magnitudes()
        mod_a = """mod defect_a_vnu_overflow

fn vnu_deg3_accum_i8(prior: i8, c0: i8, c1: i8, c2: i8) -> i8 with [pure]
  req prior >= 0 && prior <= 63
  req c0 >= 0 && c0 <= 63
  req c1 >= 0 && c1 <= 63
  req c2 >= 0 && c2 <= 63
  ens ret >= 0 && ret <= 63 {
  let acc1: i8 = prior + c0;
  let acc2: i8 = acc1 + c1;
  let acc3: i8 = acc2 + c2;
  if acc3 < -63 then { -63 } else { if acc3 > 63 then { 63 } else { acc3 } }
}

fn cnu_scale_min_i8(alpha_scaled: i8, min_msg: i8, scale_val: i8) -> i8 with [div]
  req alpha_scaled >= 1 && alpha_scaled <= 8
  req min_msg >= 0 && min_msg <= 63
  req scale_val == 8
  ens ret >= 0 && ret <= 63 {
  let prod: i8 = alpha_scaled * min_msg;
  prod / scale_val
}
"""
        obs_a1 = cli.call_tool(
            "axiom_inspect_obligations",
            {"source": mod_a, "function": "vnu_deg3_accum_i8", "check_z3": True},
        )
        obs_a2 = cli.call_tool(
            "axiom_inspect_obligations",
            {"source": mod_a, "function": "cnu_scale_min_i8", "check_z3": True},
        )
        report["defects"]["defect_a_unbounded_vnu_sum"] = {
            "upstream_lines": "crates/relay_bp/src/bp/min_sum.rs:552, 567-568, 581 (and 481-485)",
            "vnu_deg3_obligations": obs_a1,
            "cnu_mul_before_div_obligations": obs_a2,
        }

        # 3. Defect (b): Pre-division truncation collapse in compute_variable_prior (min_sum.rs:521-525)
        mod_b = """mod defect_b_pre_div_truncation

fn compute_variable_prior_check(log_prior: i16, posterior: i16, gamma_s: i16) -> i16 with [div]
  req log_prior >= 1 && log_prior <= 127
  req posterior >= 1 && posterior <= 127
  req gamma_s >= 1 && gamma_s <= 7
  ens ret >= 1 {
  let scaled_one: i16 = 8;
  let prior_comp: i16 = (log_prior / scaled_one) * (scaled_one - gamma_s);
  let post_comp: i16 = (posterior / scaled_one) * gamma_s;
  prior_comp + post_comp
}
"""
        obs_b = cli.call_tool(
            "axiom_inspect_obligations",
            {"source": mod_b, "function": "compute_variable_prior_check", "check_z3": True},
        )

        # Clover differential adjudication: buggy pre-division vs exact multiply-before-divide
        mod_b_clover = """mod defect_b_clover

fn dmem_update(log_prior: i16, posterior: i16, gamma_s: i16) -> i16 with [div]
  req log_prior >= 0 && log_prior <= 127
  req posterior >= 0 && posterior <= 127
  req gamma_s >= 0 && gamma_s <= 8
  ens ret >= 0 && ret <= 127 {
  let scaled_one: i16 = 8;
  (log_prior * (scaled_one - gamma_s) + posterior * gamma_s) / scaled_one
}
"""
        clover_b = cli.call_tool(
            "axiom_adjudicate_spec",
            {
                "source": mod_b_clover,
                "function": "dmem_update",
                "candidates": [
                    "(log_prior / 8) * (8 - gamma_s) + (posterior / 8) * gamma_s",
                    "(log_prior * (8 - gamma_s) + posterior * gamma_s) / 8",
                ],
            },
        )
        report["defects"]["defect_b_pre_div_truncation"] = {
            "upstream_lines": "crates/relay_bp/src/bp/min_sum.rs:521-525",
            "obligations": obs_b,
            "clover_adjudication": clover_b,
        }

        # 4. Defect (c): set_fixed max_data_value = 1 << (int_bits - 1) > i8::MAX & i8::MIN .abs()/.neg() overflow
        mod_c = """mod defect_c_twos_complement

fn set_fixed_fits_i8(int_bits: i32) -> i32 with [pure]
  req int_bits >= 2 && int_bits <= 8
  ens ret <= 127 {
  1 << (int_bits - 1)
}

fn cnu_abs_i8(msg: i8) -> i8 with [pure]
  ens ret >= 0 {
  if msg < 0 then { 0 - msg } else { msg }
}

fn bound_value_magnitude_i8(value: i8, max_val: i8) -> i8 with [pure]
  req max_val != 0
  ens (0 - max_val) != max_val {
  let neg_max: i8 = 0 - max_val;
  if value < neg_max then { neg_max } else { if value > max_val then { max_val } else { value } }
}
"""
        obs_c1 = cli.call_tool(
            "axiom_inspect_obligations",
            {"source": mod_c, "function": "set_fixed_fits_i8", "check_z3": True},
        )
        obs_c2 = cli.call_tool(
            "axiom_inspect_obligations",
            {"source": mod_c, "function": "cnu_abs_i8", "check_z3": True},
        )
        obs_c3 = cli.call_tool(
            "axiom_inspect_obligations",
            {"source": mod_c, "function": "bound_value_magnitude_i8", "check_z3": True},
        )
        report["defects"]["defect_c_twos_complement_min_overflow"] = {
            "upstream_lines": "crates/relay_bp/src/bp/min_sum.rs:80, 138, 388, 400, 495, 501, 654-655",
            "set_fixed_fits_i8": obs_c1,
            "cnu_abs_i8": obs_c2,
            "bound_value_magnitude_i8": obs_c3,
        }

        # 5. Defect (d) + Issue #45: Zero-posterior tie-break bias + single-scale negative gamma collapse
        mod_d_clover = """mod defect_d_tie_break

fn hard_decision_tie(posterior: i16, prior: i16) -> u8 with [pure]
  req prior > 0 && prior <= 127
  req posterior >= -127 && posterior <= 127
  ens ret <= 1 {
  if posterior < 0 then { 1 } else { 0 }
}
"""
        clover_d = cli.call_tool(
            "axiom_adjudicate_spec",
            {
                "source": mod_d_clover,
                "function": "hard_decision_tie",
                "candidates": [
                    "if posterior <= 0 then { 1 } else { 0 }",
                    "if posterior < 0 then { 1 } else { 0 }",
                ],
            },
        )

        mod_d_issue45 = """mod defect_d_issue45_gamma

fn gamma_single_scale_nonzero(gamma_num_pct: i16) -> i16 with [div]
  req gamma_num_pct >= -24 && gamma_num_pct <= -1
  ens ret < 0 {
  let scale: i16 = 4;
  (gamma_num_pct * scale) / 100
}
"""
        obs_d_45 = cli.call_tool(
            "axiom_inspect_obligations",
            {"source": mod_d_issue45, "function": "gamma_single_scale_nonzero", "check_z3": True},
        )

        # AXIOM-SM state machine proving zero-posterior tie-break violates zero-syndrome convergence
        # on the 3-variable check [1, 1, 1] with zero syndrome (min_sum.rs:665)
        mod_d_sm = """mod defect_d_stopping_set_sm

machine ZeroTieTrap {
  state {
    p0: i16,
    p1: i16,
    p2: i16,
    b0: u64,
    b1: u64,
    b2: u64,
    converged: u64
  }
  init() {
    p0 = 0;
    p1 = 0;
    p2 = 0;
    b0 = 0;
    b1 = 0;
    b2 = 0;
    converged = 1
  }
  action relay_hard_decision_step()
    ens converged <= 1 {
    b0 = if p0 <= 0 then { 1 } else { 0 };
    b1 = if p1 <= 0 then { 1 } else { 0 };
    b2 = if p2 <= 0 then { 1 } else { 0 };
    let syn: u64 = (b0 + b1 + b2) & 1;
    converged = if syn == 0 then { 1 } else { 0 }
  }
  inv zero_syndrome_preserved { converged == 1 }
}
"""
        sm_d = cli.call_tool(
            "axiom_verify_machine",
            {"source": mod_d_sm, "bmc_steps": 3, "inductive": True},
        )
        report["defects"]["defect_d_tie_break_and_issue45"] = {
            "upstream_lines": "crates/relay_bp/src/bp/min_sum.rs:665, 242, 323 (Issue #45)",
            "clover_tie_break": clover_d,
            "issue45_negative_gamma_obligations": obs_d_45,
            "axiom_sm_zero_tie_trap": sm_d,
        }

    out_path = ROOT / "audit_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")
    print("LIFT STATUS:", report["lift_rust"])
    for k, v in report["defects"].items():
        print(f"=== {k} ===")
        for sk, sv in v.items():
            if sk == "upstream_lines":
                continue
            if isinstance(sv, dict):
                summary = {
                    kk: sv.get(kk)
                    for kk in (
                        "status",
                        "verdict",
                        "verified",
                        "error_code",
                        "obligations_failed",
                        "equivalence_classes",
                        "distinguishing_witnesses",
                        "bmc_verdict",
                        "inductive_verdict",
                    )
                    if kk in sv
                }
                print(f"  {sk}: {json.dumps(summary)[:400]}")
    return report


if __name__ == "__main__":
    run_audit()
