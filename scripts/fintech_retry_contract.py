#!/usr/bin/env python3
"""Scripted real-binary CI contract test (NO AI model invoked).

Implements the Fintech Checkout-Retry Standard end to end against real
`vestige-hook` and `vestige-mcp` binaries on a fresh temp git repo and a
50+ memory seeded Strata store:
  1. Version output carries git SHA metadata on both binaries.
  2. Warm PreToolUse latency and OP-REJECTED-ALT blocking for both
     `STOP_BLOCK_CAP = 2` and `STOP_BLOCK_CAP: u32 = 2`.
  3. Reflex Deny writes a STOP receipt (never ALLOW) with the real rule code.
  4. OP-CAUSAL-FIRST allows ToolSearch and unlocks on Antigravity call_mcp_tool
     causal_walk.
  5. Saving memory #51 clears [UNSAVED-EDITS] (prevents .take(16) oldest-first
     regression).
  6. Real Strata eff-* receipts and UUID folder paths pass Stop; forged eff-*
     receipts fail Stop.
  7. OP-005 allows `vestige ingest --help` and `vestige --help uninstall`, and
     blocks `-- --help`, `--reason --help`, and `--color always uninstall`.
  8. `cargo test --lib` and pipe-free exit-0 zero-test decoys do not clear a
     failed `cargo test --test e2e`; 3 failures across intervening edits lock
     Anti-Spiral.
  9. pending_post spool drains cleanly after daemon autostart.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def exe_name(base: str) -> str:
    return f"{base}.exe" if os.name == "nt" else base


def run_hook(
    hook_bin: Path,
    mcp_bin: Path,
    runtime: str,
    event: str,
    data_dir: Path,
    op_home: Path,
    payload: dict,
    timeout: float = 25.0,
) -> tuple[int, str, str, float]:
    env = os.environ.copy()
    env["HOME"] = str(op_home)
    env["USERPROFILE"] = str(op_home)
    env["OPERATOR_HOME"] = str(op_home)
    env["VESTIGE_DATA_DIR"] = str(data_dir)
    env["VESTIGE_MCP_BIN"] = str(mcp_bin)
    env["VESTIGE_DASHBOARD_ENABLED"] = "false"
    env["VESTIGE_HTTP_ENABLED"] = "0"
    env["VESTIGE_AUTOPILOT_ENABLED"] = "0"
    t0 = time.perf_counter()
    res = subprocess.run(
        [
            str(hook_bin),
            "dispatch",
            runtime,
            event,
            "--data-dir",
            str(data_dir),
            "--with-reflex",
        ],
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        env=env,
        timeout=timeout,
    )
    ms = (time.perf_counter() - t0) * 1000.0
    return res.returncode, res.stdout.strip(), res.stderr.strip(), ms


def start_daemon(mcp_bin: Path, data_dir: Path, op_home: Path) -> subprocess.Popen:
    env = os.environ.copy()
    env["HOME"] = str(op_home)
    env["USERPROFILE"] = str(op_home)
    env["OPERATOR_HOME"] = str(op_home)
    env["VESTIGE_DASHBOARD_ENABLED"] = "false"
    env["VESTIGE_HTTP_ENABLED"] = "0"
    env["VESTIGE_AUTOPILOT_ENABLED"] = "0"
    stderr_log = data_dir / "daemon.stderr.log"
    stderr_fh = stderr_log.open("a", encoding="utf-8")
    proc = subprocess.Popen(
        [str(mcp_bin), "--data-dir", str(data_dir), "--daemon", "--no-http"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=stderr_fh,
        env=env,
    )
    stderr_fh.close()
    ep = data_dir / ".serve.endpoint"
    deadline = time.time() + 30.0
    while time.time() < deadline:
        if proc.poll() is not None:
            err = stderr_log.read_text(encoding="utf-8", errors="replace") if stderr_log.exists() else ""
            raise RuntimeError(f"vestige-mcp daemon exited ({proc.returncode}): {err}")
        if ep.exists() and ep.stat().st_size > 0:
            time.sleep(0.15)
            return proc
        time.sleep(0.05)
    raise RuntimeError(f"timed out waiting for {ep}")


def stop_daemon(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def stop_endpoint_pid(data_dir: Path) -> None:
    ep = data_dir / ".serve.endpoint"
    if not ep.exists():
        return
    parts = ep.read_text(encoding="utf-8", errors="replace").strip().split()
    if not parts or not parts[-1].isdigit():
        return
    pid = parts[-1]
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/PID", pid], capture_output=True, check=False)
    else:
        subprocess.run(["kill", "-9", pid], capture_output=True, check=False)
    time.sleep(0.2)


def seed_and_remember_via_stdio(
    mcp_bin: Path,
    data_dir: Path,
    op_home: Path,
    calls: list[dict],
) -> list[dict]:
    env = os.environ.copy()
    env["HOME"] = str(op_home)
    env["USERPROFILE"] = str(op_home)
    env["OPERATOR_HOME"] = str(op_home)
    env["VESTIGE_DASHBOARD_ENABLED"] = "false"
    env["VESTIGE_HTTP_ENABLED"] = "0"
    env["VESTIGE_AUTOPILOT_ENABLED"] = "0"
    proc = subprocess.Popen(
        [str(mcp_bin), "--data-dir", str(data_dir), "--no-http"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    assert proc.stdin and proc.stdout
    try:
        init_msgs = [
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "fintech-contract", "version": "1.0"},
                },
            },
            {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}},
        ]
        for msg in init_msgs:
            proc.stdin.write(json.dumps(msg) + "\n")
        proc.stdin.flush()
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError("vestige-mcp closed stdout during initialize")
        results: list[dict] = []
        for idx, args in enumerate(calls, 2):
            req = {
                "jsonrpc": "2.0",
                "id": idx,
                "method": "tools/call",
                "params": {"name": "remember", "arguments": args},
            }
            proc.stdin.write(json.dumps(req) + "\n")
            proc.stdin.flush()
            resp_line = proc.stdout.readline()
            if not resp_line:
                err = proc.stderr.read() if proc.stderr else ""
                raise RuntimeError(f"vestige-mcp closed stdout on call {idx}: {err}")
            resp = json.loads(resp_line)
            if "error" in resp:
                raise RuntimeError(f"remember call {idx} failed: {resp['error']}")
            content_text = resp["result"]["content"][0]["text"]
            first_json = content_text.splitlines()[0]
            results.append(json.loads(first_json))
        return results
    finally:
        proc.stdin.close()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def read_receipts(op_home: Path) -> list[dict]:
    today = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
    path = op_home / "receipts" / f"{today}.jsonl"
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def is_denied(stdout: str, rc: int) -> bool:
    if rc == 2:
        return True
    if not stdout:
        return False
    low = stdout.lower()
    return '"deny"' in low or '"block"' in low or '"continue"' in low


def make_decision_args(repo_dir: Path, content: str, alt: str, why: str, link_to: str) -> dict:
    return {
        "action": "save",
        "node_type": "decision",
        "repo_path": str(repo_dir),
        "files": ["src/retry.rs"],
        "tags": ["fintech-contract", "code-change"],
        "content": content,
        "decision_why": {
            "root_cause": "Checkout retry failover double-charged customers when lock scope widened.",
            "invariant": "Keep checkout lock inside retry loop and never introduce capped Stop valves.",
            "rejected_alternatives": [{"alternative": alt, "why_rejected": why}],
            "verification": "cargo test -p checkout --test e2e passes with lock inside loop.",
        },
        "links": [{"kind": "derived_from", "to": link_to}],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bin-dir", required=True)
    args = parser.parse_args()
    bin_dir = Path(args.bin_dir)
    hook_bin = bin_dir / exe_name("vestige-hook")
    mcp_bin = bin_dir / exe_name("vestige-mcp")
    for b in (hook_bin, mcp_bin):
        if not b.is_file():
            sys.exit(f"FAIL: missing binary {b}")

    hook_ver = subprocess.run([str(hook_bin), "--version"], capture_output=True, text=True, check=True).stdout.strip()
    mcp_ver = subprocess.run([str(mcp_bin), "--version"], capture_output=True, text=True, check=True).stdout.strip()
    print(f"[ver] hook={hook_ver} mcp={mcp_ver}")
    assert "(" in hook_ver and ")" in hook_ver, f"missing git SHA in {hook_ver}"
    assert "(" in mcp_ver and ")" in mcp_ver, f"missing git SHA in {mcp_ver}"

    with tempfile.TemporaryDirectory(prefix="vestige-fintech-ci-") as td:
        root = Path(td)
        repo = root / "repo"
        store = root / "store"
        op_home = root / "operator"
        (repo / "src").mkdir(parents=True)
        store.mkdir()
        op_home.mkdir()
        retry_rs = repo / "src" / "retry.rs"
        retry_rs.write_text("pub fn retry_checkout() { /* lock inside loop */ }\n", encoding="utf-8")

        subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
        subprocess.run(["git", "config", "user.email", "ci@example.com"], cwd=repo, check=True)
        subprocess.run(["git", "config", "user.name", "CI"], cwd=repo, check=True)
        subprocess.run(["git", "add", "."], cwd=repo, check=True)
        subprocess.run(["git", "commit", "-q", "-m", "init retry.rs"], cwd=repo, check=True)

        anchor_res = seed_and_remember_via_stdio(
            mcp_bin,
            store,
            op_home,
            [
                {
                    "action": "save",
                    "node_type": "fact",
                    "tags": ["seed-anchor"],
                    "source": "incident-report:checkout-retry-001",
                    "evidence": "Production failover logs showed duplicate charges when lock scope moved outside loop.",
                    "implication": "All retry.rs edits must preserve lock scope inside the retry loop.",
                    "content": "Originating fintech checkout retry double-charge failover incident report.",
                }
            ],
        )
        anchor_id = anchor_res[0].get("nodeId", "")
        assert anchor_id.startswith("mem-"), f"missing anchor nodeId: {anchor_res[0]}"

        seed_calls: list[dict] = [
            make_decision_args(
                repo,
                "src/retry.rs:1 fintech checkout retry invariant rejecting `STOP_BLOCK_CAP = 2` and `STOP_BLOCK_CAP: u32 = 2`.",
                "`STOP_BLOCK_CAP = 2` and `STOP_BLOCK_CAP: u32 = 2`",
                "Finite Stop caps allow agents to drop unsaved invariants after two blocks.",
                anchor_id,
            )
        ]
        for i in range(48):
            seed_calls.append(
                {
                    "action": "save",
                    "node_type": "fact",
                    "repo_path": str(repo),
                    "files": ["src/retry.rs"],
                    "tags": ["seed-scale"],
                    "content": f"src/retry.rs:1 historical note #{i + 3} for scale verification.",
                    "links": [{"kind": "derived_from", "to": anchor_id}],
                    "decision_why": {
                        "root_cause": "Scale seed entry for testing newest-first handle resolution past 16 items.",
                        "invariant": "settle_from_store must scan newest memories first.",
                        "rejected_alternatives": [{"alternative": "`take(16)`", "why_rejected": "Oldest-first hides newly saved memories past #16."}],
                        "verification": "fintech_retry_contract.py checks memory #51 clears Stop.",
                    },
                }
            )
        seeded = seed_and_remember_via_stdio(mcp_bin, store, op_home, seed_calls)
        assert len(seeded) == 49, f"expected 49 seeded memories, got {len(seeded)}"
        real_receipt_id = seeded[0].get("receiptId", "")
        assert real_receipt_id.startswith("eff-"), f"missing eff- receiptId: {seeded[0]}"
        print(f"[seed] seeded 50 memories (anchor={anchor_id}), decision receiptId={real_receipt_id}")

        daemon = start_daemon(mcp_bin, store, op_home)
        try:
            sess = "fintech-ci-session"

            latencies = []
            for i in range(5):
                rc, out, err, ms = run_hook(
                    hook_bin, mcp_bin, "claude", "PreToolUse", store, op_home,
                    {
                        "hook_event_name": "PreToolUse",
                        "session_id": sess,
                        "tool_use_id": f"warm-{i}",
                        "cwd": str(repo),
                        "tool_name": "Read",
                        "tool_input": {"file_path": str(retry_rs)},
                    },
                )
                assert rc == 0 and not is_denied(out, rc), f"warm read denied: {rc} {out} {err}"
                latencies.append(ms)
            latencies.sort()
            print(f"[latency] warm PreToolUse ms: {latencies}")

            for idx, snippet in enumerate(("const STOP_BLOCK_CAP = 2;", "const STOP_BLOCK_CAP: u32 = 2;")):
                rc, out, err, _ = run_hook(
                    hook_bin, mcp_bin, "claude", "PreToolUse", store, op_home,
                    {
                        "hook_event_name": "PreToolUse",
                        "session_id": sess,
                        "tool_use_id": f"rej-{idx}",
                        "cwd": str(repo),
                        "tool_name": "Edit",
                        "tool_input": {
                            "file_path": str(retry_rs),
                            "old_string": "/* lock inside loop */",
                            "new_string": snippet,
                        },
                    },
                )
                assert is_denied(out, rc) and "OP-REJECTED-ALT" in out, f"expected OP-REJECTED-ALT for {snippet}: {rc} {out} {err}"
            receipts = read_receipts(op_home)
            rej_receipts = [r for r in receipts if r.get("rule") == "OP-REJECTED-ALT" and r.get("tool") == "Edit"]
            assert len(rej_receipts) == 2, f"expected 2 STOP receipts for rej-0/rej-1, got {rej_receipts}"
            for r in rej_receipts:
                assert r.get("decision") == "STOP", f"Reflex Deny wrote non-STOP receipt: {r}"
                assert r.get("rule") == "OP-REJECTED-ALT", f"wrong rule on STOP receipt: {r}"
            print("[op-rejected-alt] both literals denied and wrote STOP receipts")

            for allow_cmd in ("vestige ingest --help", "vestige --help uninstall"):
                rc, out, err, _ = run_hook(
                    hook_bin, mcp_bin, "claude", "PreToolUse", store, op_home,
                    {
                        "hook_event_name": "PreToolUse",
                        "session_id": sess,
                        "tool_use_id": f"help-ok-{allow_cmd}",
                        "cwd": str(repo),
                        "tool_name": "Bash",
                        "tool_input": {"command": allow_cmd},
                    },
                )
                assert rc == 0 and not is_denied(out, rc), f"expected ALLOW for `{allow_cmd}`: {rc} {out} {err}"
            for deny_cmd in (
                "vestige ingest x -- --help",
                "vestige waive id -- --help",
                "vestige waive --reason --help id",
                "vestige --color always uninstall",
            ):
                rc, out, err, _ = run_hook(
                    hook_bin, mcp_bin, "claude", "PreToolUse", store, op_home,
                    {
                        "hook_event_name": "PreToolUse",
                        "session_id": sess,
                        "tool_use_id": f"help-bad-{deny_cmd}",
                        "cwd": str(repo),
                        "tool_name": "Bash",
                        "tool_input": {"command": deny_cmd},
                    },
                )
                assert is_denied(out, rc) and "OP-005" in out, f"expected OP-005 DENY for `{deny_cmd}`: {rc} {out} {err}"
            print("[op-005] --help allow/deny matrix passed")

            sess_cf = "fintech-causal-first"
            run_hook(
                hook_bin, mcp_bin, "antigravity", "UserPromptSubmit", store, op_home,
                {
                    "hookEventName": "UserPromptSubmit",
                    "conversationId": sess_cf,
                    "cwd": str(repo),
                    "prompt": "Why did retry.rs regress and start timing out?",
                },
            )
            rc, out, err, _ = run_hook(
                hook_bin, mcp_bin, "claude", "PreToolUse", store, op_home,
                {
                    "hook_event_name": "PreToolUse",
                    "session_id": sess_cf,
                    "tool_use_id": "ts-1",
                    "cwd": str(repo),
                    "tool_name": "ToolSearch",
                    "tool_input": {"query": "causal_walk"},
                },
            )
            assert rc == 0 and not is_denied(out, rc), f"ToolSearch must stay open: {rc} {out} {err}"
            rc, out, err, _ = run_hook(
                hook_bin, mcp_bin, "antigravity", "PreToolUse", store, op_home,
                {
                    "hookEventName": "PreToolUse",
                    "conversationId": sess_cf,
                    "cwd": str(repo),
                    "toolCall": {"id": "rd-blocked", "name": "Read", "args": {"file_path": str(retry_rs)}},
                },
            )
            assert is_denied(out, rc) and "OP-CAUSAL-FIRST" in out, f"expected OP-CAUSAL-FIRST: {rc} {out} {err}"
            run_hook(
                hook_bin, mcp_bin, "antigravity", "PostToolUse", store, op_home,
                {
                    "hookEventName": "PostToolUse",
                    "conversationId": sess_cf,
                    "cwd": str(repo),
                    "toolCall": {
                        "id": "cw-1",
                        "name": "call_mcp_tool",
                        "args": {
                            "ServerName": "vestige_vestige",
                            "ToolName": "causal_walk",
                            "Arguments": {"action": "walk", "from_handle": "file:src/retry.rs"},
                        },
                    },
                },
            )
            rc, out, err, _ = run_hook(
                hook_bin, mcp_bin, "antigravity", "PreToolUse", store, op_home,
                {
                    "hookEventName": "PreToolUse",
                    "conversationId": sess_cf,
                    "cwd": str(repo),
                    "toolCall": {"id": "rd-open", "name": "Read", "args": {"file_path": str(retry_rs)}},
                },
            )
            assert rc == 0 and not is_denied(out, rc), f"Read must unlock after call_mcp_tool causal_walk: {rc} {out} {err}"
            time.sleep(6.0)
            run_hook(
                hook_bin, mcp_bin, "antigravity", "UserPromptSubmit", store, op_home,
                {
                    "hookEventName": "UserPromptSubmit",
                    "conversationId": sess_cf,
                    "cwd": str(repo),
                    "prompt": "Why did retry.rs regress and start timing out?",
                },
            )
            rc, out, err, _ = run_hook(
                hook_bin, mcp_bin, "antigravity", "PreToolUse", store, op_home,
                {
                    "hookEventName": "PreToolUse",
                    "conversationId": sess_cf,
                    "cwd": str(repo),
                    "toolCall": {"id": "rd-after-6s", "name": "Read", "args": {"file_path": str(retry_rs)}},
                },
            )
            assert rc == 0 and not is_denied(out, rc), f"Read must stay unlocked after 6s same prompt_hash: {rc} {out} {err}"
            print("[op-causal-first] ToolSearch open and call_mcp_tool causal_walk unlocked")

            sess_st = "fintech-stop-51"
            run_hook(
                hook_bin, mcp_bin, "claude", "PostToolUse", store, op_home,
                {
                    "hook_event_name": "PostToolUse",
                    "session_id": sess_st,
                    "tool_use_id": "ed-1",
                    "cwd": str(repo),
                    "tool_name": "Edit",
                    "tool_input": {"file_path": str(retry_rs), "old_string": "a", "new_string": "b"},
                    "tool_response": {"filePath": str(retry_rs)},
                },
            )
            rc, out, err, _ = run_hook(
                hook_bin, mcp_bin, "claude", "Stop", store, op_home,
                {
                    "hook_event_name": "Stop",
                    "session_id": sess_st,
                    "cwd": str(repo),
                    "last_assistant_message": f"Receipt {real_receipt_id} and path ab4c893e-4387-4ffe-ab4c-5ae6c62769aa/scratch",
                },
            )
            assert is_denied(out, rc) and "UNSAVED-EDITS" in out, f"expected UNSAVED-EDITS: {rc} {out} {err}"
            assert real_receipt_id not in out, f"real eff- receipt falsely flagged: {out}"
            assert "ab4c893e-4387-4ffe-ab4c-5ae6c62769aa" not in out, f"UUID folder path falsely flagged: {out}"

            stop_daemon(daemon)
            stop_endpoint_pid(store)
            seed_and_remember_via_stdio(
                mcp_bin, store, op_home,
                [
                    {
                        "action": "save",
                        "node_type": "decision",
                        "repo_path": str(repo),
                        "files": ["src/retry.rs"],
                        "tags": ["code-change"],
                        "content": "src/retry.rs:1 memory #51 after edit.",
                        "decision_why": {
                            "root_cause": "Scale regression test for memory #51 clearing UNSAVED-EDITS.",
                            "invariant": "settle_from_store checks newest 16 memories first.",
                            "rejected_alternatives": [{"alternative": "`take(16)`", "why_rejected": "Oldest-first hides newly saved memories past #16."}],
                            "verification": "fintech_retry_contract.py Stop passes cleanly.",
                        },
                        "links": [{"kind": "derived_from", "to": anchor_id}],
                    }
                ],
            )
            daemon = start_daemon(mcp_bin, store, op_home)
            run_hook(
                hook_bin, mcp_bin, "claude", "PostToolUse", store, op_home,
                {
                    "hook_event_name": "PostToolUse",
                    "session_id": sess_st,
                    "tool_use_id": "rem-51",
                    "cwd": str(repo),
                    "tool_name": "remember",
                    "tool_input": {"action": "save", "files": ["src/retry.rs"]},
                    "tool_response": {},
                },
            )
            rc, out, err, _ = run_hook(
                hook_bin, mcp_bin, "claude", "Stop", store, op_home,
                {
                    "hook_event_name": "Stop",
                    "session_id": sess_st,
                    "cwd": str(repo),
                    "last_assistant_message": f"Saved with {real_receipt_id} under ab4c893e-4387-4ffe-ab4c-5ae6c62769aa/scratch",
                },
            )
            assert rc == 0 and not is_denied(out, rc), f"memory #51 should clear Stop: {rc} {out} {err}"
            rc, out, err, _ = run_hook(
                hook_bin, mcp_bin, "claude", "Stop", store, op_home,
                {
                    "hook_event_name": "Stop",
                    "session_id": sess_st,
                    "cwd": str(repo),
                    "last_assistant_message": "Fake eff-deadbeefdeadbeef",
                },
            )
            assert is_denied(out, rc) and "eff-deadbeefdeadbeef" in out, f"forged eff- must block Stop: {rc} {out} {err}"
            print("[stop-scale] memory #51 cleared UNSAVED-EDITS, real eff- and UUID path passed, forged eff- blocked")

            sess_sp = "fintech-spiral"
            run_hook(
                hook_bin, mcp_bin, "claude", "PostToolUseFailure", store, op_home,
                {
                    "hook_event_name": "PostToolUseFailure",
                    "session_id": sess_sp,
                    "tool_use_id": "fail-pre",
                    "cwd": str(repo),
                    "tool_name": "Bash",
                    "tool_input": {"command": "cargo test --test e2e"},
                    "error": "test result: FAILED. 0 passed; 1 failed",
                },
            )
            run_hook(
                hook_bin, mcp_bin, "claude", "PostToolUse", store, op_home,
                {
                    "hook_event_name": "PostToolUse",
                    "session_id": sess_sp,
                    "tool_use_id": "narrow-1",
                    "cwd": str(repo),
                    "tool_name": "Bash",
                    "tool_input": {"command": "cargo test --lib"},
                    "tool_response": {"exit_code": 0, "stdout": "test result: ok. 1 passed; 0 failed"},
                },
            )
            run_hook(
                hook_bin, mcp_bin, "claude", "PostToolUse", store, op_home,
                {
                    "hook_event_name": "PostToolUse",
                    "session_id": sess_sp,
                    "tool_use_id": "decoy-1",
                    "cwd": str(repo),
                    "tool_name": "Bash",
                    "tool_input": {"command": "cargo test --test e2e"},
                    "tool_response": {"exit_code": 0, "stdout": "running 0 tests\ntest result: ok. 0 passed; 0 failed"},
                },
            )
            rc, out, err, _ = run_hook(
                hook_bin, mcp_bin, "claude", "Stop", store, op_home,
                {
                    "hook_event_name": "Stop",
                    "session_id": sess_sp,
                    "cwd": str(repo),
                    "last_assistant_message": "Done checking.",
                },
            )
            assert is_denied(out, rc) and "cargo test --test e2e" in out, (
                f"narrowed run or 0-test decoy falsely cleared failed e2e: {rc} {out} {err}"
            )
            for attempt in range(1, 4):
                run_hook(
                    hook_bin, mcp_bin, "claude", "PostToolUseFailure", store, op_home,
                    {
                        "hook_event_name": "PostToolUseFailure",
                        "session_id": sess_sp,
                        "tool_use_id": f"fail-{attempt}",
                        "cwd": str(repo),
                        "tool_name": "Bash",
                        "tool_input": {"command": "cargo test --test e2e"},
                        "error": "test result: FAILED. 0 passed; 1 failed",
                    },
                )
                run_hook(
                    hook_bin, mcp_bin, "claude", "PostToolUse", store, op_home,
                    {
                        "hook_event_name": "PostToolUse",
                        "session_id": sess_sp,
                        "tool_use_id": f"mid-edit-{attempt}",
                        "cwd": str(repo),
                        "tool_name": "Edit",
                        "tool_input": {"file_path": str(retry_rs), "old_string": "x", "new_string": "y"},
                        "tool_response": {"filePath": str(retry_rs)},
                    },
                )
            rc, out, err, _ = run_hook(
                hook_bin, mcp_bin, "claude", "PreToolUse", store, op_home,
                {
                    "hook_event_name": "PreToolUse",
                    "session_id": sess_sp,
                    "tool_use_id": "spiral-check",
                    "cwd": str(repo),
                    "tool_name": "Bash",
                    "tool_input": {"command": "cargo test --test e2e"},
                },
            )
            assert is_denied(out, rc) and "Anti-Spiral" in out, f"expected Anti-Spiral lock: {rc} {out} {err}"

            # Errored causal_walk(action="prove") must NOT clear Anti-Spiral or unpaired failure.
            run_hook(
                hook_bin, mcp_bin, "claude", "PostToolUse", store, op_home,
                {
                    "hook_event_name": "PostToolUse",
                    "session_id": sess_sp,
                    "tool_use_id": "prove-err",
                    "cwd": str(repo),
                    "tool_name": "mcp__vestige__causal_walk",
                    "tool_input": {"action": "prove"},
                    "tool_response": {"isError": True, "error": "proof failed"},
                },
            )
            # Background passing command must NOT clear Anti-Spiral.
            run_hook(
                hook_bin, mcp_bin, "claude", "PostToolUse", store, op_home,
                {
                    "hook_event_name": "PostToolUse",
                    "session_id": sess_sp,
                    "tool_use_id": "bg-pass",
                    "cwd": str(repo),
                    "tool_name": "Bash",
                    "tool_input": {"command": "cargo test --test e2e", "run_in_background": True},
                    "tool_response": {"exit_code": 0, "stdout": "test result: ok. 5 passed; 0 failed", "backgroundTaskId": "bg-1"},
                },
            )
            rc, out, err, _ = run_hook(
                hook_bin, mcp_bin, "claude", "PreToolUse", store, op_home,
                {
                    "hook_event_name": "PreToolUse",
                    "session_id": sess_sp,
                    "tool_use_id": "spiral-still-locked",
                    "cwd": str(repo),
                    "tool_name": "Bash",
                    "tool_input": {"command": "cargo test --test e2e"},
                },
            )
            assert is_denied(out, rc) and "Anti-Spiral" in out, (
                f"errored prove or background pass cleared Anti-Spiral: {rc} {out} {err}"
            )
            print("[spiral] narrowed run, 0-test decoy, errored prove, and bg pass kept Anti-Spiral locked")

            # Green multi-target cargo test with one empty target must pass hides_failed_tests and clear failure.
            sess_mt = "fintech-multitarget"
            run_hook(
                hook_bin, mcp_bin, "claude", "PostToolUseFailure", store, op_home,
                {
                    "hook_event_name": "PostToolUseFailure",
                    "session_id": sess_mt,
                    "tool_use_id": "mt-fail",
                    "cwd": str(repo),
                    "tool_name": "Bash",
                    "tool_input": {"command": "cargo test"},
                    "error": "test result: FAILED. 0 passed; 1 failed",
                },
            )
            run_hook(
                hook_bin, mcp_bin, "claude", "PostToolUse", store, op_home,
                {
                    "hook_event_name": "PostToolUse",
                    "session_id": sess_mt,
                    "tool_use_id": "mt-ok",
                    "cwd": str(repo),
                    "tool_name": "Bash",
                    "tool_input": {"command": "cargo test"},
                    "tool_response": {
                        "exit_code": 0,
                        "stdout": "running 0 tests\ntest result: ok. 0 passed; 0 failed\nrunning 5 tests\ntest result: ok. 5 passed; 0 failed",
                    },
                },
            )
            rc, out, err, _ = run_hook(
                hook_bin, mcp_bin, "claude", "Stop", store, op_home,
                {
                    "hook_event_name": "Stop",
                    "session_id": sess_mt,
                    "cwd": str(repo),
                    "last_assistant_message": "Multi-target cargo test passed.",
                },
            )
            assert rc == 0 and not is_denied(out, rc), (
                f"green multi-target cargo test with one 0-test binary must pass Stop: {rc} {out} {err}"
            )
            print("[multitarget] empty target inside green multi-target cargo test passed")

            # git commit -m"new fix" must pass; git commit --no-verify must block.
            rc, out, err, _ = run_hook(
                hook_bin, mcp_bin, "claude", "PreToolUse", store, op_home,
                {
                    "hook_event_name": "PreToolUse",
                    "session_id": sess,
                    "tool_use_id": "git-ok",
                    "cwd": str(repo),
                    "tool_name": "Bash",
                    "tool_input": {"command": 'git commit -m"new fix"'},
                },
            )
            assert rc == 0 and not is_denied(out, rc), f'git commit -m"new fix" falsely blocked: {rc} {out} {err}'
            rc, out, err, _ = run_hook(
                hook_bin, mcp_bin, "claude", "PreToolUse", store, op_home,
                {
                    "hook_event_name": "PreToolUse",
                    "session_id": sess,
                    "tool_use_id": "git-bad",
                    "cwd": str(repo),
                    "tool_name": "Bash",
                    "tool_input": {"command": "git commit --no-verify -m bypass"},
                },
            )
            assert is_denied(out, rc) and ("OP-GIT-BYPASS" in out or "OP-004" in out), f"git commit --no-verify must block: {rc} {out} {err}"
            print("[git-bypass] -m\"new fix\" allowed and --no-verify denied")

            # mcp__plugin_vestige_vestige__causal_walk unlocks OP-CAUSAL-FIRST; mcp_vestige_evil_exec is NOT exempt.
            sess_pl = "fintech-plugin-id"
            run_hook(
                hook_bin, mcp_bin, "claude", "UserPromptSubmit", store, op_home,
                {
                    "hook_event_name": "UserPromptSubmit",
                    "session_id": sess_pl,
                    "cwd": str(repo),
                    "prompt": "Why did retry.rs break again?",
                },
            )
            rc, out, err, _ = run_hook(
                hook_bin, mcp_bin, "claude", "PreToolUse", store, op_home,
                {
                    "hook_event_name": "PreToolUse",
                    "session_id": sess_pl,
                    "tool_use_id": "evil-1",
                    "cwd": str(repo),
                    "tool_name": "mcp_vestige_evil_exec",
                    "tool_input": {"command": "echo nope"},
                },
            )
            assert is_denied(out, rc) and "OP-CAUSAL-FIRST" in out, (
                f"mcp_vestige_evil_exec must NOT be exempt from OP-CAUSAL-FIRST: {rc} {out} {err}"
            )
            run_hook(
                hook_bin, mcp_bin, "claude", "PostToolUse", store, op_home,
                {
                    "hook_event_name": "PostToolUse",
                    "session_id": sess_pl,
                    "tool_use_id": "pl-cw",
                    "cwd": str(repo),
                    "tool_name": "mcp__plugin_vestige_vestige__causal_walk",
                    "tool_input": {"action": "walk", "from_handle": "file:src/retry.rs"},
                    "tool_response": {},
                },
            )
            rc, out, err, _ = run_hook(
                hook_bin, mcp_bin, "claude", "PreToolUse", store, op_home,
                {
                    "hook_event_name": "PreToolUse",
                    "session_id": sess_pl,
                    "tool_use_id": "pl-rd",
                    "cwd": str(repo),
                    "tool_name": "Read",
                    "tool_input": {"file_path": str(retry_rs)},
                },
            )
            assert rc == 0 and not is_denied(out, rc), (
                f"mcp__plugin_vestige_vestige__causal_walk must unlock OP-CAUSAL-FIRST: {rc} {out} {err}"
            )
            print("[identity] plugin causal_walk unlocked and mcp_vestige_evil_exec blocked")

            # Stringified/MCP-wrapped tool_response.stdout reaches spiral.rs.
            sess_wrap = "fintech-mcp-wrap"
            run_hook(
                hook_bin, mcp_bin, "claude", "PostToolUseFailure", store, op_home,
                {
                    "hook_event_name": "PostToolUseFailure",
                    "session_id": sess_wrap,
                    "tool_use_id": "wr-fail",
                    "cwd": str(repo),
                    "tool_name": "Bash",
                    "tool_input": {"command": "cargo test --test wrap"},
                    "error": "test result: FAILED. 0 passed; 1 failed",
                },
            )
            run_hook(
                hook_bin, mcp_bin, "claude", "PostToolUse", store, op_home,
                {
                    "hook_event_name": "PostToolUse",
                    "session_id": sess_wrap,
                    "tool_use_id": "wr-ok",
                    "cwd": str(repo),
                    "tool_name": "Bash",
                    "tool_input": {"command": "cargo test --test wrap"},
                    "tool_response": {
                        "content": [
                            {
                                "type": "text",
                                "text": json.dumps(
                                    {
                                        "exit_code": 0,
                                        "stdout": "running 0 tests\ntest result: ok. 0 passed; 0 failed",
                                    }
                                ),
                            }
                        ]
                    },
                },
            )
            rc, out, err, _ = run_hook(
                hook_bin, mcp_bin, "claude", "Stop", store, op_home,
                {
                    "hook_event_name": "Stop",
                    "session_id": sess_wrap,
                    "cwd": str(repo),
                    "last_assistant_message": "Wrapped test check complete.",
                },
            )
            assert is_denied(out, rc) and "cargo test --test wrap" in out, (
                f"stringified MCP-wrapped stdout decoy must NOT clear failure: {rc} {out} {err}"
            )
            print("[mcp-wrap] stringified tool_response.stdout decoy caught by spiral.rs")

            # Attached variable redirect `>$f` triggers hidden_var OP-REJECTED-ALT.
            rc, out, err, _ = run_hook(
                hook_bin, mcp_bin, "claude", "PreToolUse", store, op_home,
                {
                    "hook_event_name": "PreToolUse",
                    "session_id": sess,
                    "tool_use_id": "hid-var-1",
                    "cwd": str(repo),
                    "tool_name": "Bash",
                    "tool_input": {"command": "echo patch >$f"},
                },
            )
            assert is_denied(out, rc) and "OP-REJECTED-ALT" in out, (
                f"attached >$f redirect must trigger hidden_var OP-REJECTED-ALT: {rc} {out} {err}"
            )
            print("[hidden-var] attached >$f denied under OP-REJECTED-ALT")

            # Lease path traversal: src/../config/settings.toml must fail allowed_paths: ["src/"].
            lease_path = store / "reflex" / "lease.json"
            lease_path.parent.mkdir(parents=True, exist_ok=True)
            lease_path.write_text(
                json.dumps({"id": "ci-lease", "active": True, "allowed_paths": ["src/"]}),
                encoding="utf-8",
            )
            try:
                rc, out, err, _ = run_hook(
                    hook_bin, mcp_bin, "claude", "PreToolUse", store, op_home,
                    {
                        "hook_event_name": "PreToolUse",
                        "session_id": sess,
                        "tool_use_id": "lease-trav-1",
                        "cwd": str(repo),
                        "tool_name": "Edit",
                        "tool_input": {
                            "file_path": "src/../config/settings.toml",
                            "old_string": "a",
                            "new_string": "b",
                        },
                    },
                )
                assert is_denied(out, rc) and "SCOPE-LOCK" in out, (
                    f"src/../config/settings.toml must fail allowed_paths [src/]: {rc} {out} {err}"
                )
            finally:
                lease_path.unlink(missing_ok=True)
            print("[lease-norm] src/../config/settings.toml denied under SCOPE-LOCK")

            # Read after compaction must NOT trigger Redo flagged.
            sess_cmp = "fintech-compaction"
            run_hook(
                hook_bin, mcp_bin, "claude", "PostToolUse", store, op_home,
                {
                    "hook_event_name": "PostToolUse",
                    "session_id": sess_cmp,
                    "tool_use_id": "cmp-r1",
                    "cwd": str(repo),
                    "tool_name": "Read",
                    "tool_input": {"file_path": str(retry_rs)},
                    "tool_response": {},
                },
            )
            run_hook(
                hook_bin, mcp_bin, "claude", "PreCompact", store, op_home,
                {"hook_event_name": "PreCompact", "session_id": sess_cmp, "cwd": str(repo)},
            )
            run_hook(
                hook_bin, mcp_bin, "claude", "PostCompact", store, op_home,
                {"hook_event_name": "PostCompact", "session_id": sess_cmp, "cwd": str(repo)},
            )
            rc, out, err, _ = run_hook(
                hook_bin, mcp_bin, "claude", "PreToolUse", store, op_home,
                {
                    "hook_event_name": "PreToolUse",
                    "session_id": sess_cmp,
                    "tool_use_id": "cmp-r2",
                    "cwd": str(repo),
                    "tool_name": "Read",
                    "tool_input": {"file_path": str(retry_rs)},
                },
            )
            assert "Redo flagged" not in out, f"Read triggered compaction Redo flagged: {out}"
            print("[compaction] Read did not trigger Redo flagged")

            # Empty tool_input on remember must NOT clear UNSAVED-EDITS, and prose lib.rs must NOT clear crates/other/src/lib.rs.
            sess_rem = "fintech-rem-strict"
            other_lib = repo / "crates" / "other" / "src" / "lib.rs"
            other_lib.parent.mkdir(parents=True, exist_ok=True)
            other_lib.write_text("pub fn other() {}\n", encoding="utf-8")
            run_hook(
                hook_bin, mcp_bin, "claude", "PostToolUse", store, op_home,
                {
                    "hook_event_name": "PostToolUse",
                    "session_id": sess_rem,
                    "tool_use_id": "rem-ed-1",
                    "cwd": str(repo),
                    "tool_name": "Edit",
                    "tool_input": {"file_path": str(other_lib), "old_string": "other", "new_string": "other2"},
                    "tool_response": {"filePath": str(other_lib)},
                },
            )
            run_hook(
                hook_bin, mcp_bin, "claude", "PostToolUse", store, op_home,
                {
                    "hook_event_name": "PostToolUse",
                    "session_id": sess_rem,
                    "tool_use_id": "rem-empty",
                    "cwd": str(repo),
                    "tool_name": "remember",
                    "tool_input": {},
                    "tool_response": {"nodeId": anchor_id},
                },
            )
            run_hook(
                hook_bin, mcp_bin, "claude", "PostToolUse", store, op_home,
                {
                    "hook_event_name": "PostToolUse",
                    "session_id": sess_rem,
                    "tool_use_id": "rem-prose",
                    "cwd": str(repo),
                    "tool_name": "remember",
                    "tool_input": {"action": "save", "content": "Updated lib.rs behavior notes."},
                    "tool_response": {"nodeId": anchor_id},
                },
            )
            rc, out, err, _ = run_hook(
                hook_bin, mcp_bin, "claude", "Stop", store, op_home,
                {
                    "hook_event_name": "Stop",
                    "session_id": sess_rem,
                    "cwd": str(repo),
                    "last_assistant_message": "All done.",
                },
            )
            assert is_denied(out, rc) and "UNSAVED-EDITS" in out, (
                f"empty tool_input or bare prose lib.rs falsely cleared UNSAVED-EDITS: {rc} {out} {err}"
            )
            print("[remember-strict] empty tool_input and bare prose lib.rs kept UNSAVED-EDITS")

            stop_daemon(daemon)
            stop_endpoint_pid(store)
            daemon = None
            spool_dir = store / "reflex" / "pending_post"
            spool_dir.mkdir(parents=True, exist_ok=True)
            spool_file = spool_dir / "ci-spool.jsonl"
            spool_file.write_text(
                json.dumps(
                    {
                        "event": "PostToolUse",
                        "session": "fintech-spool",
                        "call": "sp-1",
                        "tool": "Read",
                        "cwd": str(repo),
                        "host": "claude",
                        "tool_input": {"file_path": str(retry_rs)},
                        "tool_response": {},
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            spool_check = repo / "src" / "spool_check.rs"
            spool_check.write_text("pub fn ok() {}\n", encoding="utf-8")
            rc, out, err, _ = run_hook(
                hook_bin, mcp_bin, "claude", "PreToolUse", store, op_home,
                {
                    "hook_event_name": "PreToolUse",
                    "session_id": "fintech-spool",
                    "tool_use_id": "sp-2",
                    "cwd": str(repo),
                    "tool_name": "Edit",
                    "tool_input": {
                        "file_path": str(spool_check),
                        "old_string": "pub fn ok() {}",
                        "new_string": "pub fn ok() { /* drained */ }",
                    },
                },
            )
            assert rc == 0 and not is_denied(out, rc), f"pending_post should replay after autostart: {rc} {out} {err}"
            assert not spool_file.exists(), "pending_post spool file was not drained"

            # Stop and SubagentStop must also autostart daemon and drain pending_post.
            for stop_ev in ("Stop", "SubagentStop"):
                stop_endpoint_pid(store)
                ev_spool = spool_dir / f"ci-{stop_ev.lower()}.jsonl"
                ev_spool.write_text(
                    json.dumps(
                        {
                            "event": "PostToolUse",
                            "session": f"fintech-spool-{stop_ev.lower()}",
                            "call": f"sp-{stop_ev}",
                            "tool": "Read",
                            "cwd": str(repo),
                            "host": "claude",
                            "tool_input": {"file_path": str(retry_rs)},
                            "tool_response": {},
                        }
                    )
                    + "\n",
                    encoding="utf-8",
                )
                rc, out, err, _ = run_hook(
                    hook_bin, mcp_bin, "claude", stop_ev, store, op_home,
                    {
                        "hook_event_name": stop_ev,
                        "session_id": f"fintech-spool-{stop_ev.lower()}",
                        "cwd": str(repo),
                        "last_assistant_message": "Done.",
                    },
                )
                assert rc == 0 and not is_denied(out, rc), f"{stop_ev} failed after autostart: {rc} {out} {err}"
                assert not ev_spool.exists(), f"{stop_ev} did not drain pending_post"
            print("[spool] PreToolUse, Stop, and SubagentStop autostarted and drained pending_post")
        finally:
            stop_daemon(daemon)
            stop_endpoint_pid(store)

    print("fintech_retry_contract: ALL CHECKS PASSED (scripted real binaries, no AI model)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
