#!/usr/bin/env python3
"""Stdio contracts and full admission sweep for the Strata-backed vestige-mcp binary."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import select
import subprocess
import tempfile

FORBIDDEN = ("pending_strata", "not implemented", "not admitted")
ARG_MARKERS = (
    "Invalid arguments", "Invalid memory ID format", "Missing arguments", "Missing '",
    "is required", "are required", "must not be empty", "cannot be empty",
    "does not support '", "Unknown recall mode", "Unknown receipt action",
    "Unknown maintain action", "Unknown dedup action", "Invalid action",
    "This action requires", "Pass confirm=true", "ids array cannot be empty",
)
DECISION_WHY_FIXTURE = {
    "root_cause": "Incremental line reads observed torn partial writes during atomic rename.",
    "invariant": "Read full config file buffer atomically before parsing.",
    "rejected_alternatives": [{"option": "BufReader::lines()", "why_rejected": "Splits configuration across concurrent rename boundaries."}],
    "verification": "cargo test -- load_config",
}
SQLITE_EXTS = (".sqlite", ".sqlite3", ".db", ".db-wal", ".db-shm")


def child_env(extra=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("VESTIGE_", "REDMINE_", "GITHUB_"))}
    env.update(VESTIGE_DASHBOARD_ENABLED="false", VESTIGE_HTTP_ENABLED="false", RUST_LOG="error")
    if extra:
        env.update(extra)
    return env


def excerpt(text, needle=None, limit=160):
    flat = " ".join(str(text).split())
    start = max(0, flat.find(needle) - 48) if needle and needle in flat else 0
    return flat[start : start + limit]


def error_text(response):
    if not isinstance(response, dict):
        return ""
    if "error" in response:
        return json.dumps(response["error"])
    result = response.get("result")
    if not isinstance(result, dict) or not result.get("isError"):
        return ""
    structured = result.get("structuredContent")
    if isinstance(structured, dict) and "error" in structured:
        err = structured["error"]
        return err if isinstance(err, str) else json.dumps(err)
    content = result.get("content") or []
    return (content[0].get("text") or "") if content and isinstance(content[0], dict) else json.dumps(result)


def visible_error(response):
    text = error_text(response)
    for prefix in ("Initialization error: ", "Suppress failed: ", "sync failed: "):
        text = text.replace(prefix, "")
    return " ".join(text.split())


def classify(response):
    err = visible_error(response)
    full = json.dumps(response)
    if hits := [n for n in FORBIDDEN if n in full]:
        return "FAIL", hits, excerpt(err or full, hits[0])
    if err and any(m in err for m in ARG_MARKERS):
        return "ARGS", [], excerpt(err)
    return "PASS", [], (f"admitted error: {excerpt(err)}" if err else "ok")


def resolve_refs(schema, root):
    if not isinstance(schema, dict) or not isinstance(ref := schema.get("$ref"), str) or not ref.startswith("#/"):
        return schema
    node = root
    for part in ref[2:].split("/"):
        if not isinstance(node, dict) or part not in node:
            return schema
        node = node[part]
    return {**node, **{k: v for k, v in schema.items() if k != "$ref"}} if isinstance(node, dict) else schema


def string_for(name, schema, ctx):
    pat = schema.get("pattern")
    if pat == "^evidence_[1-9][0-9]*$":
        return "evidence_1"
    if pat == "^[a-f0-9]{64}$":
        return "0" * 64
    if schema.get("format") == "date-time":
        return "2020-01-01T00:00:00Z"
    key = name or ""
    if key in ("id", "memory_id", "memoryId", "failure_id", "receipt_id", "old_id", "survivor_id", "center_id", "from", "node_id"):
        return ctx["mem_id"]
    if key in ("new_id", "to"):
        return ctx["mem_id_2"]
    if key in ("path", "repoPath", "root"):
        return ctx["repo"]
    fixed = {
        "event_id": "evt-fixture", "plan_id": "plan-fixture", "operation_id": "plan-fixture",
        "repo": "fixture-owner/fixture-repo", "source_key": "fixture-source", "frame": "src/fixture.rs:1",
    }
    if key in fixed:
        return fixed[key]
    value = "fixture".ljust(schema.get("minLength") or 0, "x")
    maximum = schema.get("maxLength")
    return (value[:maximum] or "x") if isinstance(maximum, int) and maximum >= 0 else value


def instantiate(schema, ctx, name=None, root=None):
    root = schema if root is None else root
    schema = resolve_refs(schema if isinstance(schema, dict) else {}, root)
    if "const" in schema:
        return schema["const"]
    if isinstance(enum := schema.get("enum"), list) and enum:
        return enum[0]
    for key in ("oneOf", "anyOf"):
        if isinstance(opts := schema.get(key), list) and opts:
            return instantiate(opts[0], ctx, name, root)
    typ = schema.get("type")
    if isinstance(typ, list):
        typ = next((i for i in typ if i != "null"), "string")
    if typ == "object" or "properties" in schema:
        return instantiate_object(schema, ctx, root)
    if typ == "array":
        return [instantiate(schema.get("items") or {"type": "string"}, ctx, name, root) for _ in range(schema.get("minItems") or 1)]
    if typ == "integer":
        return int(schema["minimum"]) if "minimum" in schema else int(schema.get("default", 1))
    if typ == "number":
        return schema["minimum"] if "minimum" in schema else schema.get("default", 0)
    if typ == "boolean":
        return True if name == "confirm" else schema.get("default", False)
    return string_for(name, schema, ctx)


def instantiate_object(schema, ctx, root):
    props = schema.get("properties") or {}
    return {req: instantiate(props.get(req, {"type": "string"}), ctx, req, root) for req in (schema.get("required") or [])}


def selector_of(schema):
    props = schema.get("properties") or {}
    for key in ("action", "mode", "view"):
        if isinstance(enum := (props.get(key) or {}).get("enum"), list) and enum:
            return key, [v for v in enum if isinstance(v, str)]
    if not ({"action", "mode", "view"} & props.keys()):
        if isinstance(enum := (props.get("source") or {}).get("enum"), list) and enum:
            return "source", [v for v in enum if isinstance(v, str)]
    return None, [None]


def matching_branch(schema, key, value):
    if key is None:
        return None
    return next(
        (opt for opt in (schema.get("oneOf") or []) if isinstance(opt, dict) and ((opt.get("properties") or {}).get(key) or {}).get("const") == value),
        None,
    )


def handler_extras(tool, action, ctx):
    mem, mem2, repo, restore = ctx["mem_id"], ctx["mem_id_2"], ctx["repo"], ctx["restore_file"]
    table = {
        ("memory", "get"): {"id": mem}, ("memory", "get_batch"): {"ids": [mem, mem2]},
        ("memory", "delete"): {"id": mem, "confirm": True}, ("memory", "purge"): {"id": mem, "confirm": True},
        ("memory", "state"): {"id": mem}, ("memory", "promote"): {"id": mem, "reason": "fixture"},
        ("memory", "demote"): {"id": mem, "reason": "fixture"}, ("memory", "edit"): {"id": mem, "content": "edited fixture content"},
        ("codebase", "remember_pattern"): {"name": "FixturePattern", "description": "A synthetic pattern.", "decision_why": DECISION_WHY_FIXTURE},
        ("codebase", "remember_decision"): {"decision": "Use the fixture.", "rationale": "The sweep needs a decision.", "decision_why": DECISION_WHY_FIXTURE},
        ("codebase", "get_context"): {"codebase": "fixture", "repoPath": repo},
        ("codebase", "verify"): {"repoPath": repo},
        ("codebase", "reanchor"): {"memoryId": mem, "repoPath": repo, "anchors": [{"path": "src/fixture.rs"}]},
        ("recall", "lookup"): {"query": "fixture-query"}, ("recall", "reason"): {"query": "fixture-query", "depth": 5},
        ("recall", "contradictions"): {"topic": "fixture"},
        ("project", "preview"): {"root": repo}, ("project", "write"): {"path": "CLAUDE.md", "root": repo, "confirm": True},
        ("intention", "set"): {"description": "Synthetic reminder", "trigger": {"type": "time", "at": "2020-01-01T00:00:00Z"}},
        ("intention", "check"): {"context": {"current_time": "2020-01-01T00:00:00Z"}},
        ("intention", "update"): {"id": "intention-fixture", "status": "complete"}, ("intention", "list"): {"limit": 1},
        ("smart_ingest", "default"): {"content": "ADMISSION_FIXTURE_ROW", "forceCreate": True, "tags": ["fixture-old"]},
        ("remember", "save"): {"content": "ADMISSION_FIXTURE_ROW", "tags": ["fixture-old"]},
        ("source_sync", "github"): {"repo": "fixture-owner/fixture-repo", "max_pages": 1},
        ("source_sync", "redmine"): {"project": "fixture", "max_pages": 1},
        ("maintain", "consolidate"): {"phase": "lifecycle", "batchSize": 2},
        ("maintain", "importance_score"): {"id": mem}, ("maintain", "gc"): {"dry_run": True},
        ("maintain", "restore"): {"path": restore, "allowAnyPath": True},
        ("dedup", "plan_merge"): {"member_ids": [mem, mem2]}, ("dedup", "plan_supersede"): {"old_id": mem, "new_id": mem2},
        ("dedup", "apply"): {"plan_id": "plan-fixture", "confirm": True},
        ("dedup", "verdict"): {"plan_id": "plan-fixture", "verdict": "reject"},
        ("dedup", "tag_rename"): {"source_tag": "fixture-old", "target_tag": "fixture-new"},
        ("dedup", "tag_merge"): {"source_tags": ["fixture-a", "fixture-b"], "target_tag": "fixture-c"},
        ("dedup", "protect"): {"id": mem},
        ("graph", "chain"): {"from": mem, "to": mem2}, ("graph", "associations"): {"from": mem},
        ("graph", "bridges"): {"from": mem, "to": mem2}, ("graph", "predict"): {"context": {"codebase": "fixture"}},
        ("graph", "memory_graph"): {"center_id": mem}, ("graph", "get"): {"event_id": "evt-fixture"},
        ("graph", "memory"): {"memory_id": mem}, ("graph", "neighbors"): {"memory_id": mem},
        ("graph", "never_composed"): {"scope": "user", "limit": 5},
        ("graph", "label"): {"event_id": "evt-fixture", "outcome_type": "helpful"},
        ("ghostlink", "weave"): {"first_id": mem, "second_id": mem2, "outcome_type": "helpful"},
        ("ghostlink", "inspect"): {"view": "recent"}, ("ghostlink", "explore"): {"kind": "associations", "from": mem},
        ("session_start", "default"): {"queries": ["fixture"], "include_predictions": False, "include_intentions": False},
        ("suppress", "default"): {"id": mem},
        ("causal_walk", "default"): {"scope": "user", "start_points": [{"kind": "failing_test", "name": "fixture_test"}]},
        ("causal_walk", "fence"): {"repoPath": repo}, ("causal_walk", "ablate"): {"repoPath": repo},
        ("backfill", "run"): {"trigger_id": mem, "dry_run": True}, ("backfill", "receipts"): {"trigger_id": mem},
        ("backfill", "undo"): {"receipt_id": "backfill-fixture-missing"},
        ("forgotten_lesson", "default"): {"failure_id": mem, "scope": "user"},
        ("purge", "default"): {"id": mem, "confirm": True},
    }
    return dict(table.get((tool, action), {}))


def minimal_args(tool, schema, key, value, ctx):
    args = {key: value} if key is not None else {}
    branch = matching_branch(schema, key, value)
    required = [*(schema.get("required") or []), *((branch.get("required") or []) if branch else [])]
    props = {**(schema.get("properties") or {}), **((branch.get("properties") or {}) if branch else {})}
    for name in required:
        if name not in args:
            args[name] = instantiate(props.get(name, {"type": "string"}), ctx, name, schema)
    args.update(handler_extras(tool, value if isinstance(value, str) else "default", ctx))
    return args


def command_variants(schema, ctx):
    command = (schema.get("properties") or {}).get("command") or {}
    variants = command.get("oneOf") if isinstance(command, dict) else None
    return [
        (const, instantiate_object(v, ctx, schema))
        for v in (variants or [])
        if isinstance(v, dict) and isinstance(const := ((v.get("properties") or {}).get("action") or {}).get("const"), str)
    ]


def cases_for(tool, schema, ctx):
    key, values = selector_of(schema)
    rows = []
    for value in values:
        args = minimal_args(tool, schema, key, value, ctx)
        if key == "action" and value == "graph":
            for cmd, body in command_variants(schema, ctx) or [("evaluate", {"action": "evaluate"})]:
                rows.append((f"graph/{cmd}", {**args, "command": body}))
        else:
            rows.append((value if isinstance(value, str) else "(default)", args))
    return rows


def tool_body(response):
    result = response.get("result") if isinstance(response, dict) else None
    if not isinstance(result, dict):
        return {}
    if isinstance(structured := result.get("structuredContent"), dict):
        return structured
    content = result.get("content") or []
    if content and isinstance(content[0], dict):
        try:
            parsed = json.loads(content[0].get("text") or "")
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


def print_admission_table(rows):
    tw = max([4, *(len(r["tool"]) for r in rows)])
    aw = max([6, *(len(r["action"]) for r in rows)])
    print(f"{'tool':<{tw}}  {'action':<{aw}}  status  detail", flush=True)
    print(f"{'-' * tw}  {'-' * aw}  ------  ------", flush=True)
    for r in rows:
        print(f"{r['tool']:<{tw}}  {r['action']:<{aw}}  {r['status']:<6}  {r['detail']}", flush=True)
    failed = [r for r in rows if r["status"] != "PASS"]
    counts = {s: sum(r["status"] == s for r in rows) for s in ("FAIL", "ARGS", "ERROR")}
    print(
        f"admission {len(rows)} calls, {len(failed)} failed "
        f"({counts['FAIL']} refused, {counts['ARGS']} invalid-args, {counts['ERROR']} transport)",
        flush=True,
    )
    for r in failed:
        print(f"  {r['tool']} {r['action']} — {','.join(r['needles']) or r['status']}: {r['detail']}", flush=True)


def prepare_ctx(root, mem_id=None, mem_id_2=None):
    repo = root / "repo"
    (repo / "src").mkdir(parents=True, exist_ok=True)
    (repo / "src" / "fixture.rs").write_text("fn fixture() {}\n")
    (repo / "CLAUDE.md").write_text("# fixture\n")
    restore = root / "restore.json"
    restore.write_text('{"memories":[]}\n')
    return {
        "mem_id": mem_id or ("mem-" + "a" * 16),
        "mem_id_2": mem_id_2 or ("mem-" + "b" * 16),
        "repo": str(repo),
        "restore_file": str(restore),
    }


class StdioMcp:
    def __init__(self, binary, store, env=None):
        self.binary = Path(binary)
        self.store = Path(store)
        self.env = env or child_env()
        self.proc = None
        self.seq = 0
        self.transcript = []

    def spawn(self):
        self.proc = subprocess.Popen(
            [str(self.binary.resolve()), "--control-plane", "--no-http", "--data-dir", str(self.store)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, env=self.env, text=True, bufsize=1,
        )

    def close(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            self.proc.wait(timeout=10)

    def rpc(self, method, params, timeout=90):
        self.seq += 1
        request = {"jsonrpc": "2.0", "id": self.seq, "method": method, "params": params}
        if self.proc.poll() is not None:
            raise RuntimeError("MCP process exited")
        self.proc.stdin.write(json.dumps(request) + "\n")
        self.proc.stdin.flush()
        while True:
            if not select.select([self.proc.stdout], [], [], timeout)[0]:
                raise TimeoutError(method)
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("MCP process exited")
            response = json.loads(line)
            if response.get("id") == self.seq:
                self.transcript.append({"request": request, "response": response})
                return response

    def handshake(self):
        response = self.rpc("initialize", {
            "protocolVersion": "2025-11-25", "capabilities": {},
            "clientInfo": {"name": "tool-frontier-fixture", "version": "1"},
        })
        if "error" in response:
            raise RuntimeError(response["error"])
        self.proc.stdin.write('{"jsonrpc":"2.0","method":"notifications/initialized"}\n')
        self.proc.stdin.flush()


def full_schema(mcp, name, compact):
    body = tool_body(mcp.rpc("tools/call", {"name": "memory_status", "arguments": {"view": "tools", "tool": name}}))
    tools = body.get("tools") if isinstance(body, dict) else None
    return tools[0]["inputSchema"] if isinstance(tools, list) and tools and isinstance(tools[0].get("inputSchema"), dict) else compact


def seed_ids(mcp, ctx):
    for key, content in (("mem_id", "ADMISSION_FIXTURE_A"), ("mem_id_2", "ADMISSION_FIXTURE_B")):
        try:
            resp = mcp.rpc("tools/call", {"name": "smart_ingest", "arguments": {"content": content, "forceCreate": True, "tags": ["fixture-old"]}})
        except (TimeoutError, RuntimeError, json.JSONDecodeError):
            return
        body = tool_body(resp)
        node = body.get("nodeId")
        if isinstance(node, str) and node.startswith("mem-") and body.get("success") is True:
            ctx[key] = node


def admission_rows(mcp, ctx):
    catalog_response = mcp.rpc("tools/list", {})
    if "error" in catalog_response:
        raise RuntimeError(catalog_response["error"])
    catalog = catalog_response["result"]["tools"]
    rows, seen = [], set()
    for definition in catalog:
        name = definition["name"]
        try:
            schema = full_schema(mcp, name, definition.get("inputSchema") or {})
        except (TimeoutError, RuntimeError, json.JSONDecodeError) as exc:
            rows.append({"tool": name, "action": "(schema)", "status": "ERROR", "needles": [], "detail": excerpt(exc), "arguments": {}})
            if mcp.proc.poll() is not None:
                break
            schema = definition.get("inputSchema") or {}
        dead = False
        for action, args in cases_for(name, schema, ctx):
            seen.add(name)
            try:
                response = mcp.rpc("tools/call", {"name": name, "arguments": args})
            except (TimeoutError, RuntimeError, json.JSONDecodeError) as exc:
                rows.append({"tool": name, "action": action, "status": "ERROR", "needles": [], "detail": excerpt(exc), "arguments": args})
                if mcp.proc.poll() is not None:
                    dead = True
                    break
                continue
            status, needles, detail = classify(response)
            rows.append({"tool": name, "action": action, "status": status, "needles": needles, "detail": detail, "arguments": args})
        if dead:
            break
    return rows, [t["name"] for t in catalog if t["name"] not in seen]


def finish_admission(rows, missing):
    print_admission_table(rows)
    if missing:
        print("admission missing tools with no call:", ", ".join(missing), flush=True)
    if any(r["status"] != "PASS" for r in rows) or missing:
        raise SystemExit(1)


def run(binary, output):
    coverage, admission, catalog = [], [], []
    with tempfile.TemporaryDirectory(prefix="vestige-tool-frontier-") as temp:
        root = Path(temp)
        store = root / "store"
        operator_home = root / "operator"
        (operator_home / "receipts").mkdir(parents=True)
        now = datetime.now(timezone.utc)
        (operator_home / "receipts" / f"{now:%Y-%m-%d}.jsonl").write_text(json.dumps({
            "v": 1, "ts": f"{now:%Y-%m-%dT%H:%M:%SZ}", "decision": "STOP", "source": "claude",
            "session": "fixture", "cwd": "/fixture", "tool": "Bash",
            "action_preview": 'curl -H "Authorization: Bearer abc…" https://example.test',
            "commitment": "OP-011", "rule": "no-unrestorable-loss", "detail": "fixture stop",
            "digest": "d" * 64, "action_digest": "a" * 24,
        }) + "\n")
        mcp = StdioMcp(binary, store, env=child_env({"OPERATOR_HOME": str(operator_home)}))

        def rpc(method, params):
            response = mcp.rpc(method, params, timeout=60)
            assert "error" not in response, response
            return response["result"]

        def tool(name, args, error=False):
            result = rpc("tools/call", {"name": name, "arguments": args})
            assert bool(result.get("isError")) == error, result
            coverage.append({
                "tool": name,
                "selector": args.get("action", args.get("mode", args.get("view", "default"))),
                "outcome": "expected_error" if error else "success",
            })
            return result.get("structuredContent") or json.loads(result["content"][0]["text"])

        def typed(name, args, needle):
            body = tool(name, args, error=True)
            assert needle in body["error"], body
            return body

        def passed(name):
            print("PASS", name, flush=True)

        def assert_no_sqlite():
            bad = [str(p) for p in store.rglob("*") if p.is_file() and p.name.lower().endswith(SQLITE_EXTS)] if store.exists() else []
            assert not bad, bad

        mcp.spawn()
        try:
            mcp.handshake()
            catalog = rpc("tools/list", {})["tools"]
            names = [x["name"] for x in catalog]
            assert names == ["causal_walk", "curate", "precedent", "recall", "remember", "session"], names
            assert not ({"backfill", "gather", "source_sync", "purge", "maintain", "memory", "suppress"} & set(names)), names
            guide = tool("memory_status", {"view": "tools"})["tools"]
            assert [x["name"] for x in guide] == names
            for entry, definition in zip(guide, catalog):
                props = definition["inputSchema"].get("properties", {})
                for sel in ("action", "mode", "view"):
                    if (vals := props.get(sel, {}).get("enum")) is not None:
                        assert entry["selectors"][sel]["values"] == vals
                full = tool("memory_status", {"view": "tools", "tool": entry["name"]})["tools"][0]["inputSchema"]
                assert full.get("type") == definition["inputSchema"].get("type")
                assert len(json.dumps(full)) >= len(json.dumps(definition["inputSchema"]))
                for sel in ("action", "mode", "view"):
                    if (c_enum := props.get(sel, {}).get("enum")) is not None:
                        assert full.get("properties", {}).get(sel, {}).get("enum") == c_enum, f"{entry['name']}: {sel} enum drifted"
            for invalid in ("search", "", 12):
                tool("memory_status", {"view": "tools", "tool": invalid}, error=True)
            annotations = {x["name"]: x["annotations"] for x in catalog}
            assert annotations["recall"]["readOnlyHint"] is True and annotations["recall"]["idempotentHint"] is True
            passed("all installed tool and action definitions match progressive discovery")

            assert "maintain" not in names and "consolidate" not in names, names
            for args in (
                {"action": "consolidate", "batchSize": 2},
                {"action": "consolidate", "phase": "embeddings", "batchSize": 2},
                {"action": "consolidate", "phase": "lifecycle", "batchSize": 2},
                {"action": "consolidate", "phase": "logs", "after": "invalid"},
            ):
                refused = typed("maintain", args, "unavailable_in_4_0")
                assert "selected" not in refused and "nodesProcessed" not in refused, refused
            passed("consolidate is withheld on a Strata log; no phase returns a zero-count success")

            marker = "STRATA_FIXTURE_EXACT_HANDLE"
            created = tool("smart_ingest", {"content": marker, "forceCreate": True, "tags": ["fixture-old"]})
            node_id = created["nodeId"]
            assert node_id.startswith("mem-") and created["success"] is True
            assert marker in json.dumps(tool("memory", {"action": "get", "id": node_id}))
            tool("memory", {"action": "get_batch", "ids": [node_id]})
            tool("memory", {"action": "state", "id": node_id})
            assert "receipt" in tool("receipt", {"action": "get", "receipt_id": node_id})
            for query in (marker, "which fixture handle did we store"):
                refused_q = tool("recall", {"query": query})
                assert refused_q.get("error") == "handle_required", refused_q
            handle = tool("recall", {"handle": node_id})
            assert marker in json.dumps(handle) and handle["exact"] is True
            passed("ingest, exact get, write receipt, and handle recall; query recall is refused")

            created_int = tool("intention", {"action": "set", "description": "Synthetic reminder", "trigger": {"type": "time", "at": "2020-01-01T00:00:00Z"}})
            intention_id = created_int["intentionId"]
            assert created_int["success"] is True and created_int["receiptId"].startswith("eff-")
            assert intention_id in created_int["receipt"]["retrieved"]
            assert any(r["id"] == intention_id for r in tool("intention", {"action": "list"})["intentions"])
            passed("intention set admits a receipt and lists the row")

            mcp.close()
            assert_no_sqlite()
            mcp.spawn()
            mcp.handshake()
            assert marker in json.dumps(tool("memory", {"action": "get", "id": node_id}))
            assert any(r["id"] == intention_id and r["description"] == "Synthetic reminder" for r in tool("intention", {"action": "list"})["intentions"])
            assert_no_sqlite()
            passed("empty-dir restart keeps the node and creates no sqlite file")

            assert tool("recall", {"mode": "reason", "query": marker}).get("error") == "handle_required"
            typed("recall", {"mode": "contradictions"}, "similarity_disabled")
            replay_args = {"action": "replay", "receipt_id": node_id, "withheld_slots": []}
            replayed = tool("receipt", replay_args)
            assert tool("receipt", replay_args) == replayed
            assert replayed["kind"] == "strata" and replayed["matched"] is True and replayed["mismatches"] == [] and replayed["readOnly"] is True
            assert replayed["nodeId"] == node_id and replayed["stateDigest"] == replayed["replayedDigest"]
            passed("receipt replay matches the log and repeats")

            promoted = tool("memory", {"action": "promote", "id": node_id, "reason": "fixture"})
            assert promoted["action"] == "promoted" and promoted["success"] is True and promoted["receiptId"].startswith("eff-")
            proved = tool("receipt", {"action": "get", "receipt_id": promoted["receiptId"]})
            assert proved["attestation"]["verification"]["locallyVerified"] is True
            assert proved["receipt"]["mutations"][0]["kind"] == "promoted" and node_id in proved["receipt"]["retrieved"]
            demoted = tool("memory", {"action": "demote", "id": node_id, "reason": "fixture"})
            assert demoted["action"] == "demoted" and "not deleted" in demoted["note"]
            assert demoted["receiptId"].startswith("eff-") and demoted["receiptId"] != promoted["receiptId"]

            edited = tool("memory", {"action": "edit", "id": node_id, "content": "edited fixture"})
            successor = edited["nodeId"]
            assert edited["action"] == "edit" and edited["embeddingStatus"] == "refused"
            assert successor != node_id and edited["rule"] == "edit" and edited["supersedes"] == node_id
            edit_rcpt = tool("receipt", {"action": "get", "receipt_id": edited["receiptId"]})
            assert edit_rcpt["attestation"]["verification"]["locallyVerified"] is True
            assert edit_rcpt["receipt"]["mutations"][0]["kind"] == "edited" and "rule=edit" in edit_rcpt["receipt"]["mutations"][0]["note"]
            assert "edited fixture" in json.dumps(tool("memory", {"action": "get", "id": successor}))
            assert tool("memory", {"action": "get", "id": node_id})["message"] == "retired, can't be retrieved"
            assert node_id not in json.dumps(tool("recall", {"handle": node_id}).get("nodes", []))
            assert "edited fixture" in json.dumps(tool("recall", {"handle": successor}))
            typed("memory", {"action": "promote", "id": "not-a-handle"}, "Invalid memory ID")
            typed("memory", {"action": "edit", "id": "mem-ffffffffffffffff", "content": "nope"}, "not found")

            doomed_id = tool("smart_ingest", {"content": "STRATA_PURGE_DOOMED", "forceCreate": True})["nodeId"]
            for t_name, t_args in (
                ("purge", {"id": doomed_id, "confirm": True}),
                ("memory", {"action": "purge", "id": doomed_id, "confirm": True}),
                ("memory", {"action": "delete", "id": doomed_id, "confirm": True}),
                ("delete_knowledge", {"id": doomed_id, "confirm": True}),
            ):
                typed(t_name, t_args, "unavailable_in_4_0")
            assert "STRATA_PURGE_DOOMED" in json.dumps(tool("memory", {"action": "get", "id": doomed_id}))
            assert marker not in json.dumps(tool("codebase", {"action": "get_context", "codebase": "fixture"}))

            project_preview = tool("project", {"action": "preview"})
            assert tool("project", {}) == project_preview == tool("project", {"action": "preview"})
            assert project_preview["action"] == "preview" and project_preview["scope"] == "user"
            assert project_preview["itemCount"] == 0 and marker not in json.dumps(project_preview["region"])
            target_root = root / "projection"
            target_root.mkdir()
            write_args = {"action": "write", "path": "CLAUDE.md", "root": str(target_root), "confirm": True}
            written = tool("project", write_args)
            assert written["action"] == "write" and written["written"] is True and written.get("refused") is not True
            assert written["receipt"]["receiptId"].startswith("eff-") and written["receipt"]["hash"]
            target = target_root / "CLAUDE.md"
            first_bytes = target.read_bytes()
            assert b"vestige:projection:begin" in first_bytes and marker.encode() not in first_bytes
            second = tool("project", write_args)
            assert second["written"] is False and second["receipt"]["hash"] == written["receipt"]["hash"] and target.read_bytes() == first_bytes
            after = tool("project", {})
            assert after["region"] == project_preview["region"] and after["itemCount"] == 0
            passed("project {}, preview, and write complete; an untagged fact is not projected")

            checked = tool("intention", {"action": "check", "context": {"current_time": "2020-01-02T00:00:00Z"}})
            assert any(r["id"] == intention_id for r in checked["triggered"]) and checked["receiptId"].startswith("eff-")
            updated = tool("intention", {"action": "update", "id": intention_id, "status": "complete"})
            assert updated["success"] is True and updated["receiptId"].startswith("eff-")
            assert any(r["id"] == intention_id for r in tool("intention", {"action": "list", "filter_status": "fulfilled"})["intentions"])

            planned = tool("intention", {
                "action": "graph", "scope": "user", "at": "2026-10-01T09:00:00Z",
                "command": {"action": "plan", "id": "fixture-plan", "description": "Synthetic graph plan", "requirements": [], "conflict_keys": []},
            })
            assert isinstance(planned.get("journal_seq"), int) and planned["journal_seq"] >= 1
            graph_replay = tool("intention", {"action": "graph", "scope": "user", "command": {"action": "replay"}})
            assert graph_replay["matched"] is True and graph_replay["commands"] == 1
            explained = tool("intention", {"action": "graph", "scope": "user", "at": "2026-10-01T09:00:00Z", "command": {"action": "explain", "id": "fixture-plan"}})
            assert "Synthetic graph plan" in json.dumps(explained)
            passed("intention graph replays the recorded plan")

            typed("intention", {"action": "set", "description": "  "}, "empty")
            sync_resp = mcp.rpc("tools/call", {"name": "source_sync", "arguments": {"source": "gitlab", "repo": "a/b"}}, timeout=60)
            assert "result" not in sync_resp and sync_resp["error"]["code"] == -32602, sync_resp
            assert "Unknown tool" in sync_resp["error"]["message"] and "source_sync" in sync_resp["error"]["message"], sync_resp

            for view in ("health", "retention", "timeline", "changelog", "stats", "coverage"):
                tool("memory_status", {"view": view})
            typed("maintain", {"action": "importance_score", "content": "Synthetic fixture design decision"}, "unavailable_in_4_0")
            score = tool("maintain", {"action": "importance_score", "id": successor})
            assert score["basis"] == "recorded_structure" and score["formula"] == "edges.total + reviews.count - reviews.lapses"
            assert isinstance(score.get("score"), int) and score["computedFrom"]["edges"]["total"] >= 0
            assert tool("maintain", {"action": "importance_score", "id": successor}) == score
            gc = tool("maintain", {"action": "gc"})
            assert gc.get("dryRun", gc.get("dry_run")) is True
            assert gc.get("deleted", gc.get("candidateCount", 0)) == 0 or gc.get("candidateCount") == 0
            assert tool("dedup", {"action": "tag_rename", "source_tag": "fixture-old", "target_tag": "fixture-new"}).get("wouldWrite") is False
            recent = tool("graph", {"action": "recent", "limit": 5})
            assert recent.get("events", recent.get("compositions", [])) == [] or recent.get("count", 0) == 0 or "events" in recent
            never = tool("graph", {"action": "never_composed", "limit": 5})
            assert never["scope"] == "user" and never["globalNoveltyVerified"] is False
            bridge = tool("ghostlink", {"mode": "propose", "limit": 5})
            assert bridge["lens"] == "bridge" and bridge["globalNoveltyVerified"] is False and "admission" in bridge
            divergent = tool("ghostlink", {"mode": "propose", "lens": "divergent", "limit": 5})
            assert all(c["proof"]["noEdgeVerified"] is True for c in divergent["candidates"])
            started = tool("session_start", {"queries": [marker], "include_predictions": False, "include_intentions": False})
            assert started["notices"][0].startswith("queries ignored (1)") and marker not in started["context"]
            capsule = tool("session_start", {"format": "capsule", "source": "startup", "scope": "user"})
            assert capsule["format"] == "capsule" and "vst:" in capsule["body"] and isinstance(capsule["handles"], list)
            passed("session_start format=capsule is admitted")

            suppress_id = tool("smart_ingest", {"content": "STRATA_SUPPRESS_DOOMED", "forceCreate": True})["nodeId"]
            typed("blast_radius", {"action": "retire", "ids": [suppress_id], "reason": "fixture"}, "unavailable_in_4_0")
            passed("purge and delete are withheld on Strata and change nothing")
            assert "suppress" not in annotations
            suppressed = tool("suppress", {"id": suppress_id, "reason": "fixture"})
            assert suppressed["success"] is True and suppressed["rule"] == "suppress" and str(suppressed["receiptId"]).startswith("eff-")
            assert "STRATA_SUPPRESS_DOOMED" not in json.dumps(suppressed)
            hidden_sup = tool("memory", {"action": "get", "id": suppress_id})
            assert hidden_sup["message"] == "retired, can't be retrieved" and "STRATA_SUPPRESS_DOOMED" not in json.dumps(hidden_sup)
            assert "STRATA_SUPPRESS_DOOMED" not in json.dumps(tool("recall", {"handle": suppress_id}))
            typed("suppress", {"id": suppress_id, "reverse": True}, "unavailable_in_4_0")
            passed("suppress hides a memory from every read; reverse is refused on Strata")

            anchored_repo = root / "anchored-repo"
            (anchored_repo / "src").mkdir(parents=True)
            anchored_src = anchored_repo / "src" / "state.rs"
            anchored_src.write_text("use std::fs;\n\npub fn load_config(path: &str) -> Config {\n    let raw = fs::read_to_string(path).unwrap();\n    parse(&raw)\n}\n")
            anchored_files = ["src/state.rs#load_config"]
            saved_pat = tool("codebase", {
                "action": "remember_pattern", "name": "Eager config read",
                "description": "load_config reads the whole file eagerly",
                "files": anchored_files, "repoPath": str(anchored_repo), "codebase": "anchored",
                "decision_why": DECISION_WHY_FIXTURE,
            })
            sa = saved_pat["anchors"]
            assert sa["count"] == 1 and sa["verifiable"] == 1 and sa["recorded"] == 1 and sa.get("error") is None
            pattern_id = saved_pat["nodeId"]
            verify_args = {"action": "verify", "codebase": "anchored", "repoPath": str(anchored_repo)}
            context_args = {"action": "get_context", "codebase": "anchored", "repoPath": str(anchored_repo)}
            fresh = tool("codebase", verify_args)
            assert fresh["checked"] == 1 and fresh["fresh"] == 1 and fresh["stale"] == 0
            current = tool("codebase", context_args)
            assert current["patterns"]["items"][0]["anchorStatus"] == "verified" and current["staleMemories"] == []
            anchored_src.write_text("pub fn load_config(path: &str) -> Config {\n    Config::from_env()\n}\n")
            drift = tool("codebase", verify_args)
            assert drift["stale"] == 1 and drift["fresh"] == 0 and drift["staleMemories"][0]["id"] == pattern_id and drift["staleMemories"][0]["status"] == "drifted"
            stale_ctx = tool("codebase", context_args)
            assert stale_ctx["staleMemories"] == [pattern_id] and stale_ctx["patterns"]["items"][0]["stale"] is True
            reanchored = tool("codebase", {"action": "reanchor", "memoryId": pattern_id, "repoPath": str(anchored_repo), "files": anchored_files})
            assert reanchored["anchorsReplaced"] == 1 and reanchored["memoryContentChanged"] is False
            re_rep = tool("codebase", verify_args)
            assert re_rep["fresh"] == 1 and re_rep["stale"] == 0
            assert tool("receipt", {"action": "get", "receipt_id": pattern_id})["receipt"]["mutations"][0]["kind"] == "created"
            mcp.close()
            mcp.spawn()
            mcp.handshake()
            replayed_rep = tool("codebase", verify_args)
            assert replayed_rep["fresh"] == 1 and replayed_rep["stale"] == 0
            assert_no_sqlite()
            passed("codebase anchors record, verify fresh, flag drift, reanchor, and replay after restart")

            unanchored = tool("causal_walk", {"scope": "user"})
            assert unanchored["status"] in ("completed", "needs_report") and unanchored["causes"] == [] and unanchored["needs_report"]["missing"] == ["node_id"]
            walked = tool("causal_walk", {"node_id": successor})
            assert walked["start"] == successor and walked["direction"] == "backward" and walked["truncated"] is False and walked["needs_report"] is None
            selftest = tool("selftest", {})
            assert selftest["all_passed"] is True and selftest["deterministic"] is True and selftest["checks_passed"] == selftest["checks_total"] > 0
            lessons = tool("forgotten_lesson", {"failure_id": successor})
            assert lessons["failure_id"] == successor and isinstance(lessons["forgotten_lessons"], list)
            passed("causal_walk, selftest and forgotten_lesson answer from recorded edges only")

            assert tool("backfill", {"trigger_id": successor, "dry_run": True})["dry_run"] is True
            passed("backfill previews explicit-entity salience revisions separately from causal_walk")

            ruling = tool("precedent", {"since": "24h"})
            assert ruling["summary"] == "1 stop in the last 24h" and ruling["items"][0]["rule"] == "no-unrestorable-loss"
            assert ruling["items"][0]["action_preview"] == 'curl -H "Authorization: [REDACTED] https://example.test'
            typed("precedent", {"since": "yesterday"}, "invalid since")
            passed("precedent reads Operator receipts read-only and masks secrets")

            typed("gather", {"url": "https://example.test/not-an-issue"}, "url must be a GitHub issue URL")
            passed("gather refuses a URL that names no GitHub issue")

            called = {r["tool"] for r in coverage}
            if called & {"memory_status", "session_start", "intention", "codebase", "project"}:
                called.add("session")
            if "smart_ingest" in called:
                called.add("remember")
            if called & {"memory", "maintain", "graph", "ghostlink", "suppress", "dedup"}:
                called.add("curate")
            missing = [n for n in names if n not in called]
            assert not missing, missing
            assert_no_sqlite()
            passed(f"all {len(names)} tools answered on Strata: real writes, or a typed error")

            ctx = prepare_ctx(root, mem_id=successor)
            ctx["mem_id_2"] = tool("smart_ingest", {"content": "ADMISSION_FIXTURE_B", "forceCreate": True}).get("nodeId") or ctx["mem_id_2"]
            rows, missing = admission_rows(mcp, ctx)
            admission.extend(rows)
            assert_no_sqlite()
            finish_admission(rows, missing)
            passed("every advertised tool action is admitted on this binary")
        finally:
            mcp.close()
            if output:
                output.write_text(json.dumps({
                    "catalog": catalog,
                    "coverage": coverage,
                    "admission": admission,
                    "transcript": mcp.transcript,
                }, indent=2) + "\n")
    print(f"PASS {len(coverage)} contract calls; admission sweep admitted every advertised action")


def admit_only(binary, output):
    with tempfile.TemporaryDirectory(prefix="vestige-tool-frontier-") as temp:
        root = Path(temp)
        ctx = prepare_ctx(root)
        mcp = StdioMcp(binary, root / "store")
        rows, missing = [], []
        mcp.spawn()
        try:
            mcp.handshake()
            seed_ids(mcp, ctx)
            rows, missing = admission_rows(mcp, ctx)
        finally:
            mcp.close()
            if output:
                output.write_text(json.dumps({"admission": rows, "transcript": mcp.transcript}, indent=2) + "\n")
        finish_admission(rows, missing)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("target/debug/vestige-mcp"))
    parser.add_argument("--admit-only", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.binary.is_file():
        raise SystemExit(f"binary not found: {args.binary}")
    if args.admit_only:
        admit_only(args.binary, args.output)
    else:
        run(args.binary, args.output)
