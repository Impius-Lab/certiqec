"""Minimal deterministic stdio JSON-RPC 2.0 client for AXIOM v10.0.0 mcp-compiler.

Invokes C:\\Users\\Houssem\\.local\\bin\\axiom.exe mcp-compiler --transport stdio
with AXIOM_Z3_PATH and AXIOM_CADICAL_PATH configured explicitly so swarm worker
subshells can call all 14 AXIOM v10.0.0 MCP tools reliably.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

AXIOM_EXE = Path(r"C:\Users\Houssem\.local\bin\axiom.exe")
AXIOM_Z3_PATH = Path(
    r"C:\Users\Houssem\Documents\AI_PROGRAMMING_LANGUAGE\experiments\.venv\bin\z3.exe"
)
AXIOM_CADICAL_PATH = Path(r"C:\Users\Houssem\.local\bin\cadical.exe")
CARGO_BIN = Path(r"C:\Users\Houssem\.cargo\bin")


def build_axiom_env() -> dict[str, str]:
    env = os.environ.copy()
    env["AXIOM_Z3_PATH"] = str(AXIOM_Z3_PATH)
    env["AXIOM_CADICAL_PATH"] = str(AXIOM_CADICAL_PATH)
    path_parts = [str(AXIOM_EXE.parent), str(CARGO_BIN), env.get("PATH", "")]
    env["PATH"] = ";".join(p for p in path_parts if p)
    return env


class AxiomMcpClient:
    """Persistent stdio JSON-RPC 2.0 session to `axiom mcp-compiler`."""

    def __init__(self, cwd: Path | None = None) -> None:
        self._id = 0
        self._proc = subprocess.Popen(
            [str(AXIOM_EXE), "mcp-compiler", "--transport", "stdio"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=build_axiom_env(),
            cwd=str(cwd) if cwd else None,
        )
        self._initialize()

    def _next_id(self) -> int:
        self._id += 1
        return self._id

    def _send(self, payload: dict[str, Any]) -> None:
        assert self._proc.stdin is not None
        self._proc.stdin.write(json.dumps(payload) + "\n")
        self._proc.stdin.flush()

    def _recv_for_id(self, expected_id: int) -> dict[str, Any]:
        assert self._proc.stdout is not None
        while True:
            line = self._proc.stdout.readline()
            if not line:
                err = self._proc.stderr.read() if self._proc.stderr else ""
                raise RuntimeError(f"axiom mcp-compiler EOF before id={expected_id}; stderr={err}")
            line = line.strip()
            if not line:
                continue
            msg = json.loads(line)
            if msg.get("id") == expected_id:
                return msg

    def _initialize(self) -> dict[str, Any]:
        req_id = self._next_id()
        self._send(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "wave2a-qec-decoders", "version": "1.0.0"},
                },
            }
        )
        resp = self._recv_for_id(req_id)
        self._send({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}})
        return resp

    def list_tools(self) -> list[str]:
        req_id = self._next_id()
        self._send({"jsonrpc": "2.0", "id": req_id, "method": "tools/list", "params": {}})
        resp = self._recv_for_id(req_id)
        return [t["name"] for t in resp.get("result", {}).get("tools", [])]

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        req_id = self._next_id()
        self._send(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "method": "tools/call",
                "params": {"name": name, "arguments": arguments},
            }
        )
        resp = self._recv_for_id(req_id)
        if "error" in resp:
            return {"_rpc_error": resp["error"]}
        result = resp.get("result", {})
        content = result.get("content", [])
        if content and isinstance(content[0], dict) and content[0].get("type") == "text":
            text = content[0]["text"]
            try:
                parsed = json.loads(text)
                if isinstance(parsed, dict):
                    parsed["_is_error"] = bool(result.get("isError", False))
                return parsed
            except json.JSONDecodeError:
                return {"raw_text": text, "_is_error": bool(result.get("isError", False))}
        return result

    def close(self) -> None:
        try:
            if self._proc.stdin:
                self._proc.stdin.close()
        except OSError:
            pass
        try:
            self._proc.terminate()
            self._proc.wait(timeout=5)
        except Exception:
            self._proc.kill()

    def __enter__(self) -> "AxiomMcpClient":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


if __name__ == "__main__":
    with AxiomMcpClient() as cli:
        tools = cli.list_tools()
        print(json.dumps({"tool_count": len(tools), "tools": tools}, indent=2))
