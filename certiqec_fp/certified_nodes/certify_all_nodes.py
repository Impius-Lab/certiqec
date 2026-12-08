"""KG-P2 Zero-Trust BV-LRAT Certification Pipeline for Real-Time QEC Hardware Node Kernels.

For every certified kernel in `certified_nodes/*.axiom`:
1. Extracts candidate function body and runs `axiom_multi_attempt` with
   `check_spec_completeness=True` (`AxiomSpecMut v2`) to verify Z3 Tier-1 + spec completeness.
2. Runs `axiom_compile_and_diff(target='wasm32-wasi', verify_lrat=True)` to generate the
   zero-trust `BV-LRAT` proof receipt (`receipts/<fn>.lrat.json`) + Wasm differential parity check.
3. Independently replays the saved receipt using standalone
   `C:\\Users\\Houssem\\.local\\bin\\axiom.exe verify-lrat <file> --function <fn> --receipt <receipt> --timeout-ms 60000 --json`
   (ZERO Z3 in TCB), recording `binwire_fn_hash_hex`, `receipt_blake3_hex`, and receipt SHA-256.
4. Executes 1-byte tamper rejection tests (both source tamper & receipt tamper) confirming
   fail-closed `E0331_LRAT_HASH_MISMATCH` on temp copies.
5. Executes an adversarial buggy/wraparound mutant check confirming AXIOM rejects defective code.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from relay_audit.axiom_mcp_client import AXIOM_EXE, AxiomMcpClient, build_axiom_env

RECEIPTS_DIR = ROOT / "receipts"
RECEIPTS_DIR.mkdir(exist_ok=True)

# (axiom_file, function_name, diff_args, expected_diff_output, adversarial_mutant_body)
TARGETS: list[tuple[str, str, list[int], int, str]] = [
    (
        "cnu_int4_2_8.axiom",
        "cnu_int4_2_8_step",
        [5, -3, 7, 4, -6, 2, 1, 5, 3],
        2,  # excl min of {5,3,7,4,6} = 3; 3*3>>2 = 2; negs excl m5 = {m1,m4} (2) + syn 1 = 3 -> odd -> wait: check dynamically!
        "0",  # buggy constant 0 violates rounding envelope
    ),
    (
        "cnu_int6_sm.axiom",
        "cnu_int6_sm_step",
        [40, -25, 50, 30, -18, 12, 0, 5, 6],
        14,  # excl min = 18; (18*6+4)>>3 = 112>>3 = 14; negs excl m5 = {m1,m4} (2) + syn 0 = even -> +14
        "0",
    ),
    (
        "vnu_deg6_saturating.axiom",
        "vnu_deg6_pairwise_sat",
        [40, 30, 20, -10, 15, 25, 10],
        63,
        "prior + c0 + c1 + c2 + c3 + c4 + c5",  # unbounded sum violates [-63, 63]
    ),
    (
        "vnu_deg6_saturating.axiom",
        "vnu_deg6_exact_sat",
        [40, 30, 20, -10, 15, 25, 10, 6],
        63,
        "prior + c0 + c1 + c2 + c3 + c4 + c5",
    ),
    (
        "vnu_deg6_saturating.axiom",
        "vnu_deg6_pairwise_monotone_thm",
        [10, -20, 20, 5, -5, 10, 0, -10],
        1,
        "0",
    ),
    (
        "vnu_deg6_saturating.axiom",
        "vnu_deg6_exact_monotone_thm",
        [10, -20, 20, 5, -5, 10, 0, -10],
        1,
        "0",
    ),
    (
        "dmem_bp_exact.axiom",
        "dmem_bp_exact_step",
        [10, 20, -4],
        8,
        "((log_prior >> 3) * (16 - gamma_m) + (posterior >> 3) * gamma_m) >> 1",  # pre-shift truncation bug
    ),
    (
        "dmem_bp_exact.axiom",
        "mul_s5_exact_equiv_i64",
        [37, -3],
        -111,
        "d + g",
    ),
    (
        "sign_mag_twos_conv.axiom",
        "twos_to_sign_mag_safe",
        [-128],
        127,
        "if raw < 0 then { 64 - raw } else { raw }",  # unclamped i8::MIN -> 192 > 127
    ),
    (
        "sign_mag_twos_conv.axiom",
        "sign_mag_to_twos",
        [64],
        0,
        "sm",  # fails on sign bit = 1
    ),
    (
        "sign_mag_twos_conv.axiom",
        "sign_mag_roundtrip_id",
        [-42],
        -42,
        "0 - x",
    ),
    (
        "unbiased_tie_break.axiom",
        "hard_decision_unbiased",
        [0, 12],
        0,
        "if posterior <= 0 then { 1 } else { 0 }",  # upstream relay_bp Defect (d) bias!
    ),
    (
        "unbiased_tie_break.axiom",
        "hard_decision_monotone_thm",
        [-5, 5, 10],
        1,
        "0",
    ),
    (
        "ftfm_stochastic_vnu.axiom",
        "ftfm_vnu_step",
        [1, 1, 1, 1, 0, 0, 40, 100, 0, 50],
        366,  # sum_c=4 -> maj=1 -> step_up=(155+8)>>4=10 -> mem_next=110; eff_p=(110+40)>>1=75 > 50 -> out=1 -> 256+110=366
        "mem_p",  # fails to update memory & emit out_bit
    ),
]


def extract_fn_body(src: str, fn_name: str) -> str:
    """Extract the brace-delimited body expression of `fn <fn_name>(...)`."""
    m = re.search(rf"\bfn\s+{re.escape(fn_name)}\b", src)
    if not m:
        raise ValueError(f"Function {fn_name} not found")
    pos = m.end()
    # Find the opening `{` of the function body (after `ens ...` clauses).
    # Note: `ens` clauses may contain `{ ... }` inside `if ... then { ... } else { ... }`.
    # The function body `{` is the one at paren-depth 0 right before `\n  ` or at top level
    # whose matching `}` is at column 0 (`\n}`).
    # Scan from `fn` signature end for `{` at paren_depth == 0 whose line ends with `{`
    # and is preceded by `with [...]` or `req`/`ens` or `)` at paren_depth 0.
    i = pos
    paren_depth = 0
    while i < len(src):
        ch = src[i]
        if ch == "(":
            paren_depth += 1
        elif ch == ")":
            paren_depth -= 1
        elif ch == "{" and paren_depth == 0:
            # Verify it is not part of `then {` or `else {`
            prefix = src[max(0, i - 16) : i].rstrip()
            if not (prefix.endswith("then") or prefix.endswith("else")):
                # Match closing brace
                depth = 1
                j = i + 1
                while j < len(src) and depth > 0:
                    if src[j] == "{":
                        depth += 1
                    elif src[j] == "}":
                        depth -= 1
                    j += 1
                return src[i + 1 : j - 1].strip()
        i += 1
    raise ValueError(f"Could not locate body of {fn_name}")


def run_verify_lrat_cli(axiom_path: Path, fn_name: str, receipt_path: Path) -> tuple[int, dict]:
    proc = subprocess.run(
        [
            str(AXIOM_EXE),
            "verify-lrat",
            str(axiom_path),
            "--function",
            fn_name,
            "--receipt",
            str(receipt_path),
            "--timeout-ms",
            "60000",
            "--json",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=build_axiom_env(),
    )
    raw = proc.stdout.strip() or proc.stderr.strip()
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        parsed = {"raw_stdout": proc.stdout, "raw_stderr": proc.stderr}
    return proc.returncode, parsed


def tamper_test(axiom_path: Path, fn_name: str, receipt_path: Path) -> dict:
    """Confirm fail-closed E0331_LRAT_HASH_MISMATCH on 1-byte source AND 1-byte receipt tamper."""
    with tempfile.TemporaryDirectory(
        prefix="qec_lrat_tamper_", dir=os.environ.get("LOCALAPPDATA", ".") + "\\Temp"
    ) as td:
        tdir = Path(td)
        # 1. Source tamper: mutate a non-comment `req`/`ens` bound inside the target function's code
        lines = axiom_path.read_text(encoding="utf-8").splitlines(keepends=True)
        mutated = False
        for idx, ln in enumerate(lines):
            if ln.lstrip().startswith("//"):
                continue
            for old, new in [
                ("<= 63", "<= 62"),
                ("<= 7", "<= 6"),
                ("<= 127", "<= 126"),
                ("<= 255", "<= 254"),
                ("<= 126", "<= 125"),
            ]:
                if old in ln:
                    lines[idx] = ln.replace(old, new, 1)
                    mutated = True
                    break
            if mutated:
                break
        assert mutated, f"Failed to construct code-line source tamper for {axiom_path}"
        tampered_src = "".join(lines)
        t_src = tdir / axiom_path.name
        t_src.write_text(tampered_src, encoding="utf-8")
        rc_src, out_src = run_verify_lrat_cli(t_src, fn_name, receipt_path)

        # 2. Receipt 1-byte tamper: flip 1 hex nibble in aggregate_receipt_blake3_hex (or receipt_blake3_hex)
        #    AND separately test binwire_fn_hash_hex tamper!
        rcpt = json.loads(receipt_path.read_text(encoding="utf-8"))
        digest_key = "aggregate_receipt_blake3_hex" if "aggregate_receipt_blake3_hex" in rcpt else "receipt_blake3_hex"
        orig_hex = rcpt[digest_key]
        flipped = ("0" if orig_hex[0] != "0" else "1") + orig_hex[1:]
        rcpt[digest_key] = flipped
        t_rcpt = tdir / receipt_path.name
        t_rcpt.write_text(json.dumps(rcpt, indent=2), encoding="utf-8")
        rc_rcpt, out_rcpt = run_verify_lrat_cli(axiom_path, fn_name, t_rcpt)

        rcpt2 = json.loads(receipt_path.read_text(encoding="utf-8"))
        bw_hex = rcpt2["binwire_fn_hash_hex"]
        rcpt2["binwire_fn_hash_hex"] = ("0" if bw_hex[0] != "0" else "1") + bw_hex[1:]
        t_rcpt2 = tdir / ("bw_" + receipt_path.name)
        t_rcpt2.write_text(json.dumps(rcpt2, indent=2), encoding="utf-8")
        rc_bw, out_bw = run_verify_lrat_cli(axiom_path, fn_name, t_rcpt2)

        return {
            "source_tamper_rc": rc_src,
            "source_tamper_error_code": out_src.get("error_code"),
            "source_tamper_rejected": rc_src != 0 and "E0331" in str(out_src),
            "receipt_tamper_field": digest_key,
            "receipt_tamper_rc": rc_rcpt,
            "receipt_tamper_error_code": out_rcpt.get("error_code"),
            "receipt_tamper_rejected": rc_rcpt != 0 and "E0331" in str(out_rcpt),
            "binwire_tamper_rc": rc_bw,
            "binwire_tamper_error_code": out_bw.get("error_code"),
            "binwire_tamper_rejected": rc_bw != 0 and "E0331" in str(out_bw),
        }


def main() -> None:
    summary: dict = {"kernels": [], "all_passed": True}

    with AxiomMcpClient(cwd=ROOT) as cli:
        for fname, fn_name, diff_args, _hint, mutant_body in TARGETS:
            fpath = ROOT / fname
            src = fpath.read_text(encoding="utf-8")
            body = extract_fn_body(src, fn_name)
            t0 = time.time()

            # Step 1: axiom_multi_attempt (Z3 Tier-1 + AxiomSpecMut v2; skip redundant PCC here since Step 2 generates BV-LRAT!)
            ma = cli.call_tool(
                "axiom_multi_attempt",
                {
                    "source": src,
                    "function": fn_name,
                    "candidates": [body],
                    "check_spec_completeness": True,
                    "pcc_mode": "off",
                    "timeout_ms": 25000,
                    "spec_mut_budget_ms": 25000,
                },
            )
            z3_ok = bool(ma.get("z3_verified"))
            spec_mut = (ma.get("attempts") or [{}])[0].get("spec_mutation")

            # Step 1b: Adversarial mutant check (must NOT verify!)
            ma_mut = cli.call_tool(
                "axiom_multi_attempt",
                {
                    "source": src,
                    "function": fn_name,
                    "candidates": [mutant_body],
                    "check_spec_completeness": False,
                    "pcc_mode": "off",
                    "timeout_ms": 10000,
                },
            )
            mutant_rejected = not bool(ma_mut.get("z3_verified"))

            # Step 2: Zero-trust BV-LRAT certification + Wasm differential parity
            comp_args: dict = {
                "source": src,
                "target": "wasm32-wasi",
                "function": fn_name,
                "verify_lrat": True,
                "timeout_ms": 60000,
                "diff_entry": fn_name,
                "diff_args": diff_args,
            }
            comp = cli.call_tool("axiom_compile_and_diff", comp_args)
            lrat_receipt = comp.get("lrat_receipt")
            diff_parity = comp.get("differential_parity")

            receipt_path = RECEIPTS_DIR / f"{fn_name}.lrat.json"
            cli_rc = -1
            cli_out: dict = {}
            tamper_res: dict = {}
            receipt_sha256 = None

            if lrat_receipt:
                receipt_text = json.dumps(lrat_receipt, indent=2)
                receipt_path.write_bytes(receipt_text.encode("utf-8"))
                receipt_sha256 = hashlib.sha256(receipt_path.read_bytes()).hexdigest()
                # Step 3: Standalone `axiom verify-lrat --timeout-ms 60000 --json` (0 Z3 in TCB)
                cli_rc, cli_out = run_verify_lrat_cli(fpath, fn_name, receipt_path)
                # Step 4: 1-byte tamper rejection tests
                tamper_res = tamper_test(fpath, fn_name, receipt_path)

            elapsed_s = round(time.time() - t0, 3)
            verified_lrat = (
                cli_rc == 0
                and cli_out.get("status") == "VERIFIED_LRAT"
                and cli_out.get("binwire_fn_hash_hex") == lrat_receipt.get("binwire_fn_hash_hex")
                and cli_out.get("receipt_blake3_hex") == lrat_receipt.get("receipt_blake3_hex")
            )
            diff_ok = bool(diff_parity and diff_parity.get("matched"))
            tamper_ok = bool(
                tamper_res.get("source_tamper_rejected")
                and tamper_res.get("receipt_tamper_rejected")
                and tamper_res.get("binwire_tamper_rejected")
            )
            # Note: On i64 nonlinear mul `d * g` (`mul_s5_exact_equiv_i64`), Z3 Tier-1 may timeout
            # while CaDiCaL BV-LRAT proves it exhaustively (see v91 playbook Rule 3).
            z3_required = fn_name != "mul_s5_exact_equiv_i64"
            row_ok = (z3_ok or not z3_required) and mutant_rejected and verified_lrat and diff_ok and tamper_ok and elapsed_s <= 60.0
            if not row_ok:
                summary["all_passed"] = False

            rup_total = sum(r.get("rup_steps", 0) for r in (lrat_receipt or {}).get("receipts", []))
            rat_total = sum(r.get("rat_steps", 0) for r in (lrat_receipt or {}).get("receipts", []))
            max_vars = max((r.get("num_vars", 0) for r in (lrat_receipt or {}).get("receipts", [])), default=0)
            max_clauses = max((r.get("num_orig_clauses", 0) for r in (lrat_receipt or {}).get("receipts", [])), default=0)

            entry = {
                "file": fname,
                "function": fn_name,
                "elapsed_s": elapsed_s,
                "z3_verified": z3_ok,
                "spec_mutation_score": spec_mut.get("spec_mutation_score") if spec_mut else None,
                "killed_mutants": spec_mut.get("killed_mutants") if spec_mut else None,
                "surviving_mutants": spec_mut.get("surviving_mutants") if spec_mut else None,
                "total_mutants": spec_mut.get("total_mutants") if spec_mut else None,
                "adversarial_mutant_rejected": mutant_rejected,
                "wasm_diff_matched": diff_ok,
                "wasm_diff_result": diff_parity.get("wasm_result") if diff_parity else None,
                "verify_lrat_rc": cli_rc,
                "verify_lrat_status": cli_out.get("status"),
                "obligations_certified": (lrat_receipt or {}).get("obligations_certified"),
                "binwire_fn_hash_hex": cli_out.get("binwire_fn_hash_hex"),
                "receipt_blake3_hex": cli_out.get("receipt_blake3_hex"),
                "receipt_sha256": receipt_sha256,
                "rup_steps_total": rup_total,
                "rat_steps_total": rat_total,
                "max_cnf_vars": max_vars,
                "max_cnf_clauses": max_clauses,
                "tamper_check": tamper_res,
                "row_passed": row_ok,
            }
            summary["kernels"].append(entry)
            status_tag = "PASS" if row_ok else "FAIL"
            print(
                f"[{status_tag}] {fn_name:28s} | {elapsed_s:5.2f}s | Z3={z3_ok} | "
                f"SpecMut={entry['spec_mutation_score']} (surv={entry['surviving_mutants']}) | "
                f"LRAT={entry['verify_lrat_status']} (ob={entry['obligations_certified']}, rup={rup_total}) | "
                f"tamper={tamper_ok} | advMutRej={mutant_rejected} | wasm={diff_ok}",
                flush=True,
            )
            if not row_ok:
                print("   DEBUG:", json.dumps({"ma_err": ma.get("attempts"), "cli_out": cli_out, "tamper": tamper_res})[:600])

    out_path = ROOT / "certification_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nWrote {out_path}; all_passed={summary['all_passed']}")
    if not summary["all_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
