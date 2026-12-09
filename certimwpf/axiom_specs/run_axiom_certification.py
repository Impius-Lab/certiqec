#!/usr/bin/env python3
"""Run all AXIOM v12.0.1 certification proofs for Wave 4E (CertiMWPF):
  1. `axiom_lift_rust` (syn 2) lift of upstream `mwpf` & `fusion-blossom` Rust kernels + Z3 overflow witness
  2. `A13-v2` (`axiom.exe audit --mode interval-soundness --json`) catching `mwpf` RNE vs proving `CertiMWPF` CLEAN
  3. `AXIOM-SM` (`axiom.exe audit --stateful --bmc-steps 6 --inductive --json`) `VIOLATIONS_FOUND` vs `INDUCTIVE_PROVED`
  4. `WideInt u128` zero-trust `BV-LRAT` (`axiom.exe verify-lrat`) + zero-solver replay (nonexistent Z3 & CaDiCaL) + 4-way tamper rejection.
"""
from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import shutil

AXIOM_EXE = Path(os.environ.get("AXIOM_BIN") or shutil.which("axiom") or "axiom")
Z3_EXE = Path(os.environ.get("AXIOM_Z3_PATH") or shutil.which("z3") or "z3")
CADICAL_EXE = Path(os.environ.get("AXIOM_CADICAL_PATH") or shutil.which("cadical") or "cadical")

ROOT = Path(__file__).resolve().parent


def write_lf(path: Path, text: str) -> None:
    path.write_bytes(text.replace("\r\n", "\n").encode("utf-8"))


def normalize_lf(path: Path) -> None:
    raw = path.read_bytes()
    clean = raw.replace(b"\r\n", b"\n")
    if clean != raw:
        path.write_bytes(clean)


def live_env() -> dict[str, str]:
    env = os.environ.copy()
    env["AXIOM_Z3_PATH"] = str(Z3_EXE)
    env["AXIOM_CADICAL_PATH"] = str(CADICAL_EXE)
    return env


def zero_solver_env() -> dict[str, str]:
    env = os.environ.copy()
    env["AXIOM_Z3_PATH"] = r"C:\nonexistent_z3_zero_trust_tcb\z3.exe"
    env["AXIOM_CADICAL_PATH"] = r"C:\nonexistent_cadical_zero_trust_tcb\cadical.exe"
    return env


def run_cli(args: list[str], env: dict[str, str], timeout: int = 120) -> tuple[int, str, str]:
    p = subprocess.run(
        [str(AXIOM_EXE), *args],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=timeout,
    )
    return p.returncode, p.stdout, p.stderr


class McpClient:
    def __init__(self, env: dict[str, str]):
        self.proc = subprocess.Popen(
            [str(AXIOM_EXE), "mcp-compiler"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            env=env,
        )
        self._id = 0
        init = self._rpc(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "certimwpf-cert", "version": "1.0"},
            },
        )
        self.server_version = init["result"]["serverInfo"]["version"]
        self.proc.stdin.write(
            json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n"
        )
        self.proc.stdin.flush()

    def _rpc(self, method: str, params: dict) -> dict:
        self._id += 1
        req = {"jsonrpc": "2.0", "id": self._id, "method": method, "params": params}
        self.proc.stdin.write(json.dumps(req) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"MCP EOF; stderr={self.proc.stderr.read()}")
        return json.loads(line)

    def call_tool(self, name: str, arguments: dict) -> dict:
        resp = self._rpc("tools/call", {"name": name, "arguments": arguments})
        if "error" in resp:
            raise RuntimeError(f"MCP error in {name}: {resp['error']}")
        text = resp["result"]["content"][0]["text"]
        return json.loads(text)

    def close(self) -> None:
        if self.proc.stdin:
            self.proc.stdin.close()
        self.proc.wait(timeout=10)


def step1_lift_rust(mcp: McpClient) -> dict:
    rs_path = ROOT / "extracted_upstream_kernels.rs"
    normalize_lf(rs_path)
    rs_src = rs_path.read_text(encoding="utf-8")
    lifted = mcp.call_tool(
        "axiom_lift_rust",
        {
            "rust_source": rs_src,
            "module_name": "lifted_upstream_kernels",
            "emit_machine": True,
            "auto_check": True,
        },
    )
    assert lifted.get("parse_verified") is True, f"lift parse_verified failed: {lifted}"
    assert "unsupported" in lifted, f"missing 'unsupported' key in lift response: {list(lifted.keys())}"
    assert len(lifted["unsupported"]) == 0, f"unsupported: {lifted['unsupported']}"
    axiom_src = lifted["axiom_source"]
    write_lf(ROOT / "lifted_upstream_kernels.axiom", axiom_src)

    # Synthesize exact Z3 bug witnesses directly from the lifted Rust functions:
    # 1) fusion-blossom `i32` overflow witness on lifted `fusion_blossom_notify_grown_i32`
    # 2) mwpf non-transitivity witness on lifted `mwpf_ordered_float_fuzzy_eq`
    probe_src = (
        axiom_src
        + "\n\nfn probe_fusion_blossom_i32_monotone(sum_dual_variables: i32, length: i32, sum_grow_speed: i32) -> i32 with [pure]\n"
        + "  req sum_dual_variables >= 0\n"
        + "  req length > 0\n"
        + "  req sum_grow_speed > 0\n"
        + "  ens ret >= sum_dual_variables {\n"
        + "  fusion_blossom_notify_grown_i32(sum_dual_variables, length, sum_grow_speed)\n"
        + "}\n\n"
        + "fn probe_mwpf_eq_transitive(a: i64, b: i64, c: i64) -> bool with [pure]\n"
        + "  req a >= 0 && a <= 1000\n"
        + "  req b >= 0 && b <= 1000\n"
        + "  req c >= 0 && c <= 1000\n"
        + "  req mwpf_ordered_float_fuzzy_eq(a, b)\n"
        + "  req mwpf_ordered_float_fuzzy_eq(b, c)\n"
        + "  ens ret == true {\n"
        + "  mwpf_ordered_float_fuzzy_eq(a, c)\n"
        + "}\n"
    )
    obls_fb = mcp.call_tool(
        "axiom_inspect_obligations",
        {
            "source": probe_src,
            "function": "probe_fusion_blossom_i32_monotone",
            "check_z3": True,
        },
    )
    obls_mwpf = mcp.call_tool(
        "axiom_inspect_obligations",
        {
            "source": probe_src,
            "function": "probe_mwpf_eq_transitive",
            "check_z3": True,
        },
    )
    assert obls_fb.get("all_unsat") is False, f"expected Z3 i32 overflow counterexample: {obls_fb}"
    assert obls_mwpf.get("all_unsat") is False, f"expected Z3 non-transitivity counterexample: {obls_mwpf}"
    report = {
        "server_version": mcp.server_version,
        "parse_verified": lifted["parse_verified"],
        "lift_raw_keys": sorted(list(lifted.keys())),
        "lifted_functions": lifted["lifted_functions"],
        "lifted_machines": lifted["lifted_machines"],
        "unsupported": lifted["unsupported"],
        "z3_witness_fusion_blossom_i32_overflow": obls_fb,
        "z3_witness_mwpf_non_transitive_eq": obls_mwpf,
    }
    write_lf(ROOT / "lift_report.json", json.dumps(report, indent=2) + "\n")
    return report


def step2_a13_interval_soundness() -> dict:
    bad_path = ROOT / "a13_mwpf_unsafe_rne.axiom"
    good_path = ROOT / "a13_certimwpf_outward_clean.axiom"
    normalize_lf(bad_path)
    normalize_lf(good_path)

    rc_bad, out_bad, err_bad = run_cli(
        [
            "audit",
            str(bad_path),
            "--mode",
            "interval-soundness",
            "--allow-findings",
            "--json",
        ],
        live_env(),
    )
    assert rc_bad == 0, f"A13 bad CLI failed rc={rc_bad}: {err_bad}\n{out_bad}"
    bad_json = json.loads(out_bad)
    assert bad_json["status"] == "VIOLATIONS_FOUND", f"expected VIOLATIONS_FOUND: {bad_json}"
    assert bad_json["violations_found"] >= 6, f"expected >= 6 findings: {bad_json}"

    rc_good, out_good, err_good = run_cli(
        [
            "audit",
            str(good_path),
            "--mode",
            "interval-soundness",
            "--json",
        ],
        live_env(),
    )
    assert rc_good == 0, f"A13 good CLI failed rc={rc_good}: {err_good}\n{out_good}"
    good_json = json.loads(out_good)
    assert good_json["status"] == "CLEAN", f"expected CLEAN: {good_json}"
    assert good_json["violations_found"] == 0
    assert good_json["clean_count"] == 6

    report = {
        "mwpf_unsafe_rne": bad_json,
        "certimwpf_outward_clean": good_json,
    }
    write_lf(ROOT / "a13_interval_report.json", json.dumps(report, indent=2) + "\n")
    return report


def step3_axiom_sm() -> dict:
    bad_sm = ROOT / "sm_mwpf_fuzzy_violates.axiom"
    good_sm = ROOT / "sm_certimwpf_safe.axiom"
    normalize_lf(bad_sm)
    normalize_lf(good_sm)

    rc_bad, out_bad, err_bad = run_cli(
        [
            "audit",
            str(bad_sm),
            "--stateful",
            "--bmc-steps",
            "6",
            "--inductive",
            "--allow-findings",
            "--json",
        ],
        live_env(),
    )
    assert rc_bad == 0, f"SM bad CLI failed rc={rc_bad}: {err_bad}\n{out_bad}"
    bad_json = json.loads(out_bad)
    assert bad_json["status"] == "VIOLATIONS_FOUND", f"expected VIOLATIONS_FOUND: {bad_json}"

    rc_good, out_good, err_good = run_cli(
        [
            "audit",
            str(good_sm),
            "--stateful",
            "--bmc-steps",
            "6",
            "--inductive",
            "--json",
        ],
        live_env(),
    )
    assert rc_good == 0, f"SM good CLI failed rc={rc_good}: {err_good}\n{out_good}"
    good_json = json.loads(out_good)
    assert good_json["status"] == "CLEAN", f"expected CLEAN/INDUCTIVE_PROVED: {good_json}"

    report = {
        "sm_mwpf_fuzzy_violates": bad_json,
        "sm_certimwpf_safe": good_json,
    }
    write_lf(ROOT / "axiom_sm_report.json", json.dumps(report, indent=2) + "\n")
    return report


def flip_hex_byte(h: str) -> str:
    first = "1" if h[0] != "1" else "2"
    return first + h[1:]


def tamper_source_body(src: str, fn_name: str) -> str:
    marker = f"fn {fn_name}("
    idx = src.index(marker)
    brace = src.index("{", idx)
    # Flip a digit or add "+ 0u128" / "+ 1u128" inside the function body past `fn <name>(`
    body_start = brace + 1
    return src[:body_start] + "\n  let _tamper_probe: u128 = 1u128;" + src[body_start:]


def step4_u128_bv_lrat(mcp: McpClient) -> dict:
    src_path = ROOT / "certimwpf_u128_dual_cert.axiom"
    normalize_lf(src_path)
    src_text = src_path.read_text(encoding="utf-8")

    # Certify directly via zero-trust CaDiCaL BV-LRAT (`axiom verify-lrat`, bypassing Z3 E0320 wall on u128!)

    functions = [
        "certimwpf_u128_exact_slack",
        "certimwpf_u128_weak_duality_cover",
        "certimwpf_u128_safe_grow_step",
        "ieee754_canon_key_u128",
        "certimwpf_u128_total_order_transitivity",
    ]
    receipts_dir = ROOT / "lrat_receipts"
    receipts_dir.mkdir(exist_ok=True)

    results = {}
    total_rup = 0
    total_rat = 0

    for fn in functions:
        # 1) Generate zero-trust BV-LRAT receipt via `axiom verify-lrat` (with CaDiCaL)
        rc_gen, out_gen, err_gen = run_cli(
            [
                "verify-lrat",
                str(src_path),
                "--function",
                fn,
                "--timeout-ms",
                "60000",
                "--json",
            ],
            live_env(),
        )
        assert rc_gen == 0, f"verify-lrat generation failed for {fn}: rc={rc_gen}\n{err_gen}\n{out_gen}"
        cert_json = json.loads(out_gen)
        receipt_path = receipts_dir / f"{fn}.lrat.json"
        write_lf(receipt_path, json.dumps(cert_json, indent=2) + "\n")

        # 2) Replay receipt under NONEXISTENT Z3 + NONEXISTENT CaDiCaL!
        rc_rep, out_rep, err_rep = run_cli(
            [
                "verify-lrat",
                str(src_path),
                "--function",
                fn,
                "--receipt",
                str(receipt_path),
                "--timeout-ms",
                "60000",
                "--json",
            ],
            zero_solver_env(),
        )
        assert rc_rep == 0, f"zero-solver replay failed for {fn}: rc={rc_rep}\n{err_rep}\n{out_rep}"
        rep_json = json.loads(out_rep)

        # Extract RUP/RAT counts
        obls = rep_json.get("receipts") or cert_json.get("receipts") or []
        fn_rup = sum(int(r.get("rup_steps", r.get("checked_rup_steps", 0))) for r in obls)
        fn_rat = sum(int(r.get("rat_steps", r.get("checked_rat_steps", 0))) for r in obls)
        if fn_rup == 0:
            fn_rup = int(rep_json.get("total_rup_steps", cert_json.get("total_rup_steps", 0)))
        if fn_rat == 0:
            fn_rat = int(rep_json.get("total_rat_steps", cert_json.get("total_rat_steps", 0)))
        assert fn_rat == 0, f"expected RAT == 0 for {fn}, got {fn_rat}"
        total_rup += fn_rup
        total_rat += fn_rat

        # 3) 4-way tamper rejection under zero_solver_env()
        tamper_checks = {}
        with tempfile.TemporaryDirectory(dir=Path(os.environ["LOCALAPPDATA"]) / "Temp") as td:
            tdir = Path(td)

            # Tamper 1: 1-byte/statement mutation in source body past `fn <fn>(`
            t_src = tdir / "tampered.axiom"
            write_lf(t_src, tamper_source_body(src_text, fn))
            rc_t1, out_t1, err_t1 = run_cli(
                ["verify-lrat", str(t_src), "--function", fn, "--receipt", str(receipt_path), "--json"],
                zero_solver_env(),
            )
            assert rc_t1 != 0, f"Tamper 1 (source body) was NOT rejected for {fn}: {out_t1}"
            tamper_checks["source_body_past_fn"] = {"rc": rc_t1, "rejected": True}

            # Tamper 2: binwire_fn_hash_hex
            r2 = copy.deepcopy(cert_json)
            assert "binwire_fn_hash_hex" in r2, f"missing binwire_fn_hash_hex keys={list(r2.keys())}"
            r2["binwire_fn_hash_hex"] = flip_hex_byte(r2["binwire_fn_hash_hex"])
            p2 = tdir / "tamper_binwire.lrat.json"
            write_lf(p2, json.dumps(r2, indent=2) + "\n")
            rc_t2, out_t2, _ = run_cli(
                ["verify-lrat", str(src_path), "--function", fn, "--receipt", str(p2), "--json"],
                zero_solver_env(),
            )
            assert rc_t2 != 0, f"Tamper 2 (binwire_fn_hash_hex) was NOT rejected for {fn}: {out_t2}"
            tamper_checks["binwire_fn_hash_hex"] = {"rc": rc_t2, "rejected": True}

            # Tamper 3: aggregate_receipt_blake3_hex (or receipt_blake3_hex)
            r3 = copy.deepcopy(cert_json)
            agg_key = "aggregate_receipt_blake3_hex" if "aggregate_receipt_blake3_hex" in r3 else "receipt_blake3_hex"
            assert agg_key in r3, f"missing agg digest key in {list(r3.keys())}"
            r3[agg_key] = flip_hex_byte(r3[agg_key])
            p3 = tdir / "tamper_agg.lrat.json"
            write_lf(p3, json.dumps(r3, indent=2) + "\n")
            rc_t3, out_t3, _ = run_cli(
                ["verify-lrat", str(src_path), "--function", fn, "--receipt", str(p3), "--json"],
                zero_solver_env(),
            )
            assert rc_t3 != 0, f"Tamper 3 ({agg_key}) was NOT rejected for {fn}: {out_t3}"
            tamper_checks[agg_key] = {"rc": rc_t3, "rejected": True}

            # Tamper 4: receipts[0]["lrat_hash_hex"] (inner proof digest)
            r4 = copy.deepcopy(cert_json)
            if r4.get("receipts") and isinstance(r4["receipts"], list) and "lrat_hash_hex" in r4["receipts"][0]:
                r4["receipts"][0]["lrat_hash_hex"] = flip_hex_byte(r4["receipts"][0]["lrat_hash_hex"])
                p4 = tdir / "tamper_inner.lrat.json"
                write_lf(p4, json.dumps(r4, indent=2) + "\n")
                rc_t4, out_t4, _ = run_cli(
                    ["verify-lrat", str(src_path), "--function", fn, "--receipt", str(p4), "--json"],
                    zero_solver_env(),
                )
                assert rc_t4 != 0, f"Tamper 4 (receipts[0].lrat_hash_hex) was NOT rejected for {fn}: {out_t4}"
                tamper_checks["receipts_0_lrat_hash_hex"] = {"rc": rc_t4, "rejected": True}
            else:
                # Fallback tamper: expected-binwire-hash CLI mismatch
                rc_t4, out_t4, _ = run_cli(
                    [
                        "verify-lrat",
                        str(src_path),
                        "--function",
                        fn,
                        "--receipt",
                        str(receipt_path),
                        "--expected-binwire-hash",
                        flip_hex_byte(cert_json["binwire_fn_hash_hex"]),
                        "--json",
                    ],
                    zero_solver_env(),
                )
                assert rc_t4 != 0, f"Tamper 4 (expected-binwire-hash) was NOT rejected for {fn}: {out_t4}"
                tamper_checks["expected_binwire_hash_cli"] = {"rc": rc_t4, "rejected": True}

        results[fn] = {
            "status": rep_json.get("status", cert_json.get("status")),
            "binwire_fn_hash_hex": cert_json.get("binwire_fn_hash_hex"),
            "receipt_file": str(receipt_path.name),
            "obligations": len(obls),
            "rup_steps": fn_rup,
            "rat_steps": fn_rat,
            "zero_solver_replay_ok": True,
            "tamper_checks": tamper_checks,
        }

    summary = {
        "module": "certimwpf_u128_dual_cert",
        "functions_certified": len(functions),
        "total_rup_steps": total_rup,
        "total_rat_steps": total_rat,
        "zero_z3_zero_cadical_replay": True,
        "tamper_checks_passed": sum(len(v["tamper_checks"]) for v in results.values()),
        "functions": results,
    }
    write_lf(ROOT / "u128_bv_lrat_report.json", json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    mcp = McpClient(live_env())
    try:
        print(f"=== AXIOM MCP SERVER v{mcp.server_version} ===")
        r1 = step1_lift_rust(mcp)
        print(
            f"[1/4] axiom_lift_rust: parse_verified={r1['parse_verified']}, "
            f"fns={len(r1['lifted_functions'])}, machines={len(r1['lifted_machines'])}, "
            f"z3_fb_sat={not r1['z3_witness_fusion_blossom_i32_overflow']['all_unsat']}, "
            f"z3_mwpf_sat={not r1['z3_witness_mwpf_non_transitive_eq']['all_unsat']}"
        )
        r2 = step2_a13_interval_soundness()
        print(
            f"[2/4] A13-v2: bad={r2['mwpf_unsafe_rne']['status']} ({r2['mwpf_unsafe_rne']['violations_found']} findings), "
            f"good={r2['certimwpf_outward_clean']['status']} ({r2['certimwpf_outward_clean']['clean_count']} clean)"
        )
        r3 = step3_axiom_sm()
        print(
            f"[3/4] AXIOM-SM: bad={r3['sm_mwpf_fuzzy_violates']['status']}, "
            f"good={r3['sm_certimwpf_safe']['status']}"
        )
        r4 = step4_u128_bv_lrat(mcp)
        print(
            f"[4/4] u128 BV-LRAT: {r4['functions_certified']}/5 verified, "
            f"RUP={r4['total_rup_steps']}, RAT={r4['total_rat_steps']}, "
            f"tamper={r4['tamper_checks_passed']} rejected"
        )
    finally:
        mcp.close()


if __name__ == "__main__":
    main()
