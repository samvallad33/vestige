"""Tests for vestige-client Python SDK (3-tool agent surface) and all 4 framework adapters."""

from __future__ import annotations

import asyncio
import json
import os
import socket
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vestige_client import AsyncVestigeClient, VestigeClient, VestigeError
from vestige_client.adapters import (
    VestigeCausalMemory,
    VestigeMemory,
    VestigeRetriever,
    VestigeStore,
)


class FakeKernel:
    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []
        self.superseded: set[str] = set()
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def __call__(self, tool: str, args: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((tool, args))
        if tool == "remember":
            for old_id in args.get("supersedes") or []:
                self.superseded.add(old_id)
            nid = f"mem-{len(self.records) + 1:016x}"
            rid = f"eff-{len(self.records) + 1:016x}"
            rec = {
                "id": nid,
                "nodeId": nid,
                "receiptId": rid,
                "canonicalHash": "ab" * 32,
                "content": args["content"],
                "tags": args.get("tags", []),
                "links": args.get("links", []),
                "supersedes": args.get("supersedes", []),
            }
            self.records.append(rec)
            return rec
        if tool == "recall":
            handle = args.get("handle")
            query = (args.get("query") or "").lower()
            matched = []
            for r in self.records:
                if r["id"] in self.superseded:
                    continue
                if handle and (r["id"] == handle or handle in r["tags"]):
                    matched.append(r)
                elif query and query in r["content"].lower():
                    matched.append(r)
            return {"nodes": matched[: args.get("limit", 10)]}
        if tool == "causal_walk":
            return {"from": args.get("from_handle"), "edges": [{"to": "mem-root"}]}
        return {"ok": True}


class TestVestigePythonSDK(unittest.TestCase):
    def setUp(self) -> None:
        self.kernel = FakeKernel()
        self.client = VestigeClient(transport=self.kernel)

    def test_non_agent_tools_rejected(self) -> None:
        with self.assertRaises(VestigeError):
            self.client.call_tool("smart_ingest", {"content": "bypass"})
        with self.assertRaises(VestigeError):
            self.client.call_tool("curate", {"action": "suppress", "id": "mem-1"})

    def test_langchain_store_put_get_delete(self) -> None:
        store = VestigeStore(self.client)
        store.mset([("k1", {"role": "admin", "ttl": 900})])
        self.assertEqual(store.mget(["k1"]), [{"role": "admin", "ttl": 900}])
        store.mdelete(["k1"])
        self.assertEqual(store.mget(["k1"]), [None])

    def test_crewai_memory_save_and_search(self) -> None:
        mem = VestigeMemory(self.client, crew_tag="crew-alpha")
        receipt = mem.save("Deploy gateway with strict mTLS", agent="sec-lead")
        self.assertTrue(receipt.node_id.startswith("mem-"))
        hits = mem.search("mtls")
        self.assertEqual(len(hits), 1)
        mem.reset()
        self.assertEqual(len(mem.search("mtls")), 0)

    def test_llamaindex_retriever_proof_backed(self) -> None:
        self.client.remember(
            "Strata uses BLAKE3 hash chains",
            tags=["arch"],
            source="docs/STORAGE.md",
            evidence="Each frame hashes its predecessor via BLAKE3",
            implication="Tampering any historical frame breaks chain verification",
        )
        retriever = VestigeRetriever(self.client, similarity_top_k=3)
        nodes = retriever.retrieve("blake3")
        self.assertEqual(len(nodes), 1)
        self.assertTrue(nodes[0].metadata["proof_backed"])
        self.assertIsNotNone(nodes[0].metadata["receipt_id"])

    def test_autogen_causal_memory_and_walk(self) -> None:
        mem = VestigeCausalMemory(self.client, swarm_name="core")
        r1 = mem.add("Fix race in lockfile", sender="coder", links=["mem-bug-1"])
        self.assertIsNotNone(r1.receipt_id)
        walk = mem.trace_cause(r1.node_id)
        self.assertEqual(walk["edges"][0]["to"], "mem-root")

    def test_async_client(self) -> None:
        async def run() -> None:
            ac = AsyncVestigeClient(transport=self.kernel)
            rec = await ac.remember(
                "async decision",
                tags=["async"],
                source="sdk-test",
                evidence="Verified asyncio.to_thread delegation",
                implication="Non-blocking event loop access to Strata",
            )
            found = await ac.recall(handle="async")
            self.assertEqual(found["nodes"][0]["id"], rec.node_id)
            await ac.close()

        asyncio.run(run())

    def test_direct_attach_endpoint_handshake_and_passport(self) -> None:
        token = "ab" * 32
        pid = os.getpid()
        captured_meta: dict[str, Any] = {}

        with tempfile.TemporaryDirectory() as tmp:
            srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv.bind(("127.0.0.1", 0))
            srv.listen(1)
            port = srv.getsockname()[1]

            def handle() -> None:
                conn, _ = srv.accept()
                with conn:
                    rfile = conn.makefile("r", encoding="utf-8", newline="\n")
                    hello = rfile.readline().rstrip("\r\n")
                    assert hello == f"vestige-attach/1 {token}"
                    conn.sendall(f"vestige-attached/1 {pid}\n".encode("utf-8"))
                    while True:
                        line = rfile.readline()
                        if not line:
                            break
                        msg = json.loads(line)
                        if msg.get("method") == "initialize":
                            resp = {
                                "jsonrpc": "2.0",
                                "id": msg["id"],
                                "result": {"protocolVersion": "2025-06-18", "capabilities": {}},
                            }
                            conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))
                        elif msg.get("method") == "tools/call":
                            captured_meta.update(msg.get("params", {}).get("_meta", {}))
                            resp = {
                                "jsonrpc": "2.0",
                                "id": msg["id"],
                                "result": {
                                    "structuredContent": {
                                        "nodes": [
                                            {"id": "mem-0000000000000001", "content": "Direct attach"}
                                        ]
                                    }
                                },
                            }
                            conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))
                            break

            t = threading.Thread(target=handle, daemon=True)
            t.start()
            try:
                ep = Path(tmp) / ".serve.endpoint"
                ep.write_text(f"{port} {token} {pid}\n", encoding="utf-8")
                c = VestigeClient(
                    data_dir=Path(tmp),
                    passport_token="vp1:pytest-token",
                    mcp_bin="/nonexistent/vestige-mcp",
                )
                out = c.recall(query="attach")
                self.assertEqual(out["nodes"][0]["id"], "mem-0000000000000001")
                self.assertEqual(captured_meta.get("passportToken"), "vp1:pytest-token")
            finally:
                srv.close()


    def test_live_wire_vestige_mcp_binary(self) -> None:
        import subprocess

        repo_root = Path(__file__).resolve().parents[3]
        exe_name = "vestige-mcp.exe" if sys.platform == "win32" else "vestige-mcp"
        mcp_bin = repo_root / "target" / "debug" / exe_name
        if not mcp_bin.is_file():
            return

        with tempfile.TemporaryDirectory() as tmp:
            store_dir = Path(tmp) / "store"
            git_repo = Path(tmp) / "repo"
            (git_repo / "src" / "net").mkdir(parents=True)
            store_dir.mkdir(parents=True)
            (git_repo / "src" / "net" / "pool.rs").write_text("pub fn max_idle() -> usize { 64 }\n", encoding="utf-8")
            subprocess.run(["git", "init", "-q"], cwd=git_repo, check=True)
            subprocess.run(["git", "add", "."], cwd=git_repo, check=True)
            subprocess.run(
                ["git", "-c", "user.name=T", "-c", "user.email=t@e.invalid", "-c", "commit.gpgsign=false", "commit", "-q", "-m", "Add pool"],
                cwd=git_repo,
                check=True,
            )

            with VestigeClient(mcp_bin=str(mcp_bin), data_dir=store_dir) as live:
                mem = VestigeCausalMemory(live, swarm_name="live-swarm")
                rec = mem.add("RFC 9112 recommends bounding idle keep-alive pools under burst load", sender="planner")
                self.assertIsNotNone(rec.node_id)

                file_rec = live.remember(
                    "Cap src/net/pool.rs:1 (`max_idle`) socket pool at 64 descriptors.",
                    node_type="decision",
                    repo_path=str(git_repo),
                    files=["src/net/pool.rs:1-1"],
                    links=[{"kind": "derived_from", "to": rec.node_id}],
                    tags=["pool-cap"],
                    decision_why={
                        "root_cause": "Unbounded keep-alive pools exhausted worker FD ulimits.",
                        "invariant": "max_idle never exceeds 64 per worker.",
                        "rejected_alternatives": [{"alternative": "unbounded `VecDeque` pool", "why_rejected": "Triggers EMFILE under burst traffic."}],
                        "verification": "cargo test -- max_idle",
                    },
                )
                self.assertIsNotNone(file_rec.node_id)
                by_file = live.recall(file="./src/net/pool.rs")
                ids = [n.get("id") for n in (by_file.get("nodes") or [])]
                self.assertIn(file_rec.node_id, ids)

                fence_res = live.causal_walk(action="fence", targets=["src/net/pool.rs"], repo_path=str(git_repo))
                self.assertIsInstance(fence_res, dict)
                with self.assertRaises(VestigeError) as ctx:
                    live.causal_walk("HEAD", action="prove", repo_path=str(git_repo))
                self.assertIn("PROVE_SEAL_REFUSED", str(ctx.exception))
                self.assertNotIn("unknown field", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
