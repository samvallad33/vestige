import assert from "node:assert/strict";
import test from "node:test";
import { VestigeClient } from "../index.js";
import { createVestigeTools } from "../adapters/vercel-ai.js";
import { VestigeLettaAdapter } from "../adapters/letta.js";

function createFakeTransport() {
  const store = [];
  const suppressed = new Set();
  return async (tool, args) => {
    if (tool === "remember") {
      const id = `mem-${String(store.length + 1).padStart(16, "0")}`;
      const rec = {
        id,
        nodeId: id,
        receiptId: `eff-${String(store.length + 1).padStart(16, "0")}`,
        canonicalHash: "cd".repeat(32),
        content: args.content,
        tags: args.tags || [],
      };
      store.push(rec);
      return rec;
    }
    if (tool === "recall") {
      const q = (args.query || "").toLowerCase();
      const results = store.filter((r) => {
        if (suppressed.has(r.id)) return false;
        if (args.handle) return r.id === args.handle || r.tags.includes(args.handle);
        return q && r.content.toLowerCase().includes(q);
      });
      return { nodes: results.slice(0, args.limit || 10) };
    }
    if (tool === "curate" && args.action === "suppress") {
      suppressed.add(args.handle);
      return { suppressed: args.handle };
    }
    return { ok: true };
  };
}

test("@vestige/client core + Vercel AI SDK + Letta adapters", async () => {
  const client = new VestigeClient({ transport: createFakeTransport() });

  // Vercel AI SDK tools
  const tools = createVestigeTools(client);
  const saved = await tools.vestigeRemember.execute({
    content: "Use Ed25519 receipts on every gate decision",
    nodeType: "decision",
    tags: ["crypto"],
  });
  assert.ok(saved.nodeId.startsWith("mem-"));
  const recalled = await tools.vestigeRecall.execute({ handle: "crypto" });
  assert.equal(recalled.nodes.length, 1);

  // Letta / MemGPT adapter
  const letta = new VestigeLettaAdapter(client, { agentId: "agent-01" });
  const r2 = await letta.archivalMemoryInsert("Strata never erases bytes");
  const hits = await letta.archivalMemorySearch("erases");
  assert.equal(hits.length, 1);
  await letta.archivalMemoryDelete(r2.nodeId);
  const afterSuppress = await letta.archivalMemorySearch("erases");
  assert.equal(afterSuppress.length, 0);
});

import fs from "node:fs";
import net from "node:net";
import os from "node:os";
import path from "node:path";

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
