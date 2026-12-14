import assert from "node:assert/strict";
import fs from "node:fs";
import net from "node:net";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { VestigeClient, VestigeError } from "../index.js";
import { createVestigeTools } from "../adapters/vercel-ai.js";
import { VestigeLettaAdapter } from "../adapters/letta.js";

function createFakeTransport() {
  const store = [];
  const superseded = new Set();
  return async (tool, args) => {
    if (tool === "remember") {
      if (Array.isArray(args.supersedes)) {
        for (const id of args.supersedes) superseded.add(id);
      }
      const id = `mem-${String(store.length + 1).padStart(16, "0")}`;
      const rec = {
        id,
        nodeId: id,
        receiptId: `eff-${String(store.length + 1).padStart(16, "0")}`,
        canonicalHash: "cd".repeat(32),
        content: args.content,
        tags: args.tags || [],
        supersedes: args.supersedes || [],
        decision_why: args.decision_why || null,
      };
      store.push(rec);
      return rec;
    }
    if (tool === "recall") {
      const q = (args.query || "").toLowerCase();
      const results = store.filter((r) => {
        if (suppressedOrSuperseded(r, superseded)) return false;
        if (args.handle) return r.id === args.handle || r.tags.includes(args.handle);
        return q && r.content.toLowerCase().includes(q);
      });
      return { nodes: results.slice(0, args.limit || 10) };
    }
    if (tool === "causal_walk") {
      return { action: args.action || "walk", causes: [] };
    }
    return { ok: true };
  };
}

function suppressedOrSuperseded(rec, superseded) {
  return superseded.has(rec.id);
}

test("@vestige/client strictly enforces 3-tool agent surface + Vercel AI SDK + Letta adapters", async () => {
  const client = new VestigeClient({ transport: createFakeTransport() });

  // Non-agent tools are blocked client-side before even touching IPC
  await assert.rejects(
    () => client.callTool("smart_ingest", { content: "bypass" }),
    (err) => err instanceof VestigeError && err.message.includes("TOOL_NOT_EXPOSED_TO_AGENT")
  );
  await assert.rejects(
    () => client.callTool("curate", { action: "suppress", id: "mem-1" }),
    (err) => err instanceof VestigeError && err.message.includes("TOOL_NOT_EXPOSED_TO_AGENT")
  );

  // Vercel AI SDK tools (3 tools: vestigeRemember, vestigeRecall, vestigeCausalWalk)
  const tools = createVestigeTools(client);
  assert.deepEqual(Object.keys(tools).sort(), [
    "vestigeCausalWalk",
    "vestigeRecall",
    "vestigeRemember",
  ]);
  const saved = await tools.vestigeRemember.execute({
    content: "Use Ed25519 receipts on every gate decision",
    nodeType: "decision",
    tags: ["crypto"],
    decisionWhy: {
      root_cause: "Unsigned receipts allow forged bypass claims",
      invariant: "Every gate verdict is signed by actor key",
      rejected_alternatives: [{ alternative: "`unsigned_json`", why_rejected: "Allows trivial spoofing" }],
      verification: "cargo test --test prove_stdio",
    },
  });
  assert.ok(saved.nodeId.startsWith("mem-"));
  const recalled = await tools.vestigeRecall.execute({ handle: "crypto" });
  assert.equal(recalled.nodes.length, 1);

  // Letta / MemGPT adapter supersedes instead of calling removed curate
  const letta = new VestigeLettaAdapter(client, { agentId: "agent-01" });
  const r2 = await letta.archivalMemoryInsert("Strata never erases bytes");
  const hits = await letta.archivalMemorySearch("erases");
  assert.equal(hits.length, 1);
  await letta.archivalMemoryDelete(r2.nodeId);
  const afterSupersede = await letta.archivalMemorySearch("erases");
  assert.equal(afterSupersede.length, 0);
});

test("@vestige/client attaches directly via .serve.endpoint vestige-attach/1 handshake and forwards VESTIGE_PASSPORT", async (t) => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "vestige-sdk-attach-"));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  const token = "0123456789abcdef".repeat(4);
  const pid = process.pid;
  let sawPassport = "";

  const srv = net.createServer((sock) => {
    let stage = "hello";
    let buf = "";
    sock.on("data", (chunk) => {
      buf += chunk.toString("utf8");
      while (true) {
        const nl = buf.indexOf("\n");
        if (nl < 0) break;
        const line = buf.slice(0, nl).trimEnd();
        buf = buf.slice(nl + 1);
        if (stage === "hello") {
          assert.equal(line, `vestige-attach/1 ${token}`);
          stage = "rpc";
          sock.write(`vestige-attached/1 ${pid}\n`);
          continue;
        }
        if (!line) continue;
        const msg = JSON.parse(line);
        if (msg.method === "initialize") {
          sock.write(JSON.stringify({ jsonrpc: "2.0", id: msg.id, result: { protocolVersion: "2025-06-18", capabilities: {} } }) + "\n");
        } else if (msg.method === "tools/call") {
          sawPassport = msg.params?._meta?.passportToken || "";
          sock.write(JSON.stringify({
            jsonrpc: "2.0",
            id: msg.id,
            result: { structuredContent: { nodes: [{ id: "mem-0000000000000001", content: "Direct attach Strata node" }] } },
          }) + "\n");
        }
      }
    });
  });
  await new Promise((r) => srv.listen(0, "127.0.0.1", r));
  t.after(() => srv.close());
  const { port } = srv.address();
  fs.writeFileSync(path.join(dir, ".serve.endpoint"), `${port} ${token} ${pid}\n`);

  const client = new VestigeClient({ dataDir: dir, passportToken: "vp1:testtoken", mcpBin: "/nonexistent/vestige-mcp" });
  const letta = new VestigeLettaAdapter(client);
  const hits = await letta.archivalMemorySearch("strata");
  assert.equal(hits.length, 1);
  assert.equal(hits[0].id, "mem-0000000000000001");
  assert.equal(sawPassport, "vp1:testtoken");
});

test("@vestige/client live-wire vestige-mcp binary roundtrip: remember, recall(file), causalWalk(prove), and awaited close", async (t) => {
  const { execFileSync } = await import("node:child_process");
  const repoRoot = path.resolve(path.dirname(new URL(import.meta.url).pathname), "..", "..", "..");
  const mcpBin = path.join(repoRoot, "target", "debug", process.platform === "win32" ? "vestige-mcp.exe" : "vestige-mcp");
  if (!fs.existsSync(mcpBin)) return;

  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "vestige-js-livewire-"));
  t.after(() => fs.rmSync(tmp, { recursive: true, force: true }));
  const dataDir = path.join(tmp, "store");
  const gitRepo = path.join(tmp, "repo");
  fs.mkdirSync(dataDir, { recursive: true });
  fs.mkdirSync(path.join(gitRepo, "src", "tls"), { recursive: true });
  fs.writeFileSync(path.join(gitRepo, "src", "tls", "config.rs"), "pub fn min_tls() -> &'static str { \"1.3\" }\n");
  execFileSync("git", ["init", "-q"], { cwd: gitRepo });
  execFileSync("git", ["add", "."], { cwd: gitRepo });
  execFileSync("git", ["-c", "user.name=T", "-c", "user.email=t@e.invalid", "-c", "commit.gpgsign=false", "commit", "-q", "-m", "Add tls config"], { cwd: gitRepo });

  const client = new VestigeClient({ mcpBin, dataDir });
  try {
    const root = await client.remember("RFC 8446 mandates removal of static RSA and CBC cipher suites", {
      nodeType: "fact",
      tags: ["tls-rfc8446"],
      source: "https://www.rfc-editor.org/rfc/rfc8446",
      evidence: "RFC 8446 Section 1.2 deprecates legacy handshake modes.",
      implication: "Pin internal listeners to TLSv1.3 minimum.",
    });
    assert.ok(root.nodeId, "live research remember returned nodeId");

    const codeSaved = await client.remember("Pin src/tls/config.rs:1 (`min_tls`) minimum version to TLSv1.3.", {
      nodeType: "decision",
      repoPath: gitRepo,
      files: ["src/tls/config.rs:1-1"],
      links: [{ kind: "derived_from", to: root.nodeId }],
      tags: ["tls-policy"],
      decisionWhy: {
        root_cause: "Legacy TLSv1.2 handshakes allowed downgrade negotiation.",
        invariant: "min_tls must return 1.3 for all internal listeners.",
        rejected_alternatives: [{ alternative: "allow `tls_v1_2_compat` flag", why_rejected: "Re-opens CBC padding oracle surface." }],
        verification: "cargo test -- min_tls",
      },
    });
    assert.ok(codeSaved.nodeId, "live code decision remember returned nodeId");

    const byFile = await client.recall({ file: "./src/tls/config.rs" });
    assert.ok(Array.isArray(byFile.nodes) && byFile.nodes.some((n) => n.id === codeSaved.nodeId), "recall(file) resolved file:src/tls/config.rs");

    const fenceOut = await client.causalWalk(undefined, { action: "fence", targets: ["src/tls/config.rs"], repoPath: gitRepo });
    assert.ok(fenceOut && typeof fenceOut === "object", "causalWalk(action='fence') succeeded");
    await assert.rejects(
      () => client.causalWalk("HEAD", { action: "prove", repoPath: gitRepo }),
      (err) => err instanceof VestigeError && err.message.includes("PROVE_SEAL_REFUSED") && !err.message.includes("unknown field"),
      "causalWalk(action='prove') reaches real prove handler without deny_unknown_fields and fails closed on 0 witnesses"
    );
  } finally {
    await client.close();
  }
});
