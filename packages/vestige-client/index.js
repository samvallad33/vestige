import { spawn } from "node:child_process";
import { existsSync, readFileSync } from "node:fs";
import net from "node:net";
import os from "node:os";
import path from "node:path";
import readline from "node:readline";

const ALLOWED_AGENT_TOOLS = new Set(["exhume", "retrotrace", "fossilize"]);
const INIT_PARAMS = {
  protocolVersion: "2025-06-18",
  capabilities: {},
  clientInfo: { name: "@vestige/client", version: "7.2.1" },
};
const INIT_NOTIF = JSON.stringify({ jsonrpc: "2.0", method: "notifications/initialized" });
const REMEMBER_OPT_MAP = [
  ["tags", "tags"], ["repo_path", "repoPath"], ["files", "files"], ["symbols", "symbols"],
  ["links", "links"], ["supersedes", "supersedes"], ["closes", "closes"], ["source", "source"],
  ["source_url", "sourceUrl"], ["evidence", "evidence"], ["implication", "implication"],
  ["decision_why", "decisionWhy"], ["root_cause", "rootCause"], ["invariant", "invariant"],
  ["rejected_alternatives", "rejectedAlternatives"], ["verification", "verification"],
];

export class VestigeError extends Error {
  constructor(message, code = null) {
    super(message);
    this.name = "VestigeError";
    this.code = code;
  }
}

export function extractRecallRows(res, { excludeTombstones = true } = {}) {
  const rows = res?.nodes || res?.results || res?.memories || [];
  return excludeTombstones ? rows.filter((r) => !(Array.isArray(r.tags) && r.tags.includes("tombstone"))) : rows;
}

export function defaultDataDir(env = process.env) {
  const home = env.HOME || env.USERPROFILE || os.homedir();
  const raw = String(env.VESTIGE_DATA_DIR || "").trim();
  if (raw) return path.resolve(raw === "~" ? home : raw.replace(/^~(?=[\\/])/, home));
  const primary = process.platform === "win32"
    ? path.join(env.APPDATA || path.join(home, "AppData", "Roaming"), "vestige", "core", "data")
    : process.platform === "darwin"
      ? path.join(home, "Library", "Application Support", "com.vestige.core")
      : path.join(env.XDG_DATA_HOME || path.join(home, ".local", "share"), "vestige");
  const legacy = path.join(home, ".vestige", "store");
  return !existsSync(primary) && existsSync(legacy) ? legacy : primary;
}

export function defaultReflexSocket(dataDir = defaultDataDir()) {
  if (process.platform === "win32") return "\\\\.\\pipe\\vestige-reflex";
  const serveSock = path.join(dataDir, ".serve.sock");
  return existsSync(serveSock) ? serveSock : path.join(os.homedir(), ".vestige", "reflex.sock");
}

function unwrapMcpToolResult(res) {
  if (!res || typeof res !== "object") return {};
  if (res.isError) {
    throw new VestigeError((Array.isArray(res.content) && res.content[0]?.text) || res.message || "Vestige MCP tool call returned isError");
  }
  if (res.structuredContent && typeof res.structuredContent === "object") return res.structuredContent;
  const text = Array.isArray(res.content) ? res.content[0]?.text : "";
  if (text) {
    try { return JSON.parse(text); } catch { return { text }; }
  }
  return res;
}

export class VestigeClient {
  constructor(options = {}) {
    this.mcpBin = options.mcpBin || process.env.VESTIGE_MCP_PATH || "vestige-mcp";
    this.dataDir = options.dataDir ? path.resolve(options.dataDir) : defaultDataDir();
    this._explicitSocketPath = Boolean(options.socketPath);
    this.socketPath = options.socketPath || defaultReflexSocket(this.dataDir);
    this.passportToken = options.passportToken || process.env.VESTIGE_PASSPORT || "";
    this.transport = options.transport || null;
    this._proc = null;
    this._rl = null;
    this._pending = new Map();
    this._reqId = 0;
    this._initialized = false;
  }

  _nextId() {
    return (this._reqId += 1);
  }

  _decorateParams(name, args) {
    const token = this.passportToken || process.env.VESTIGE_PASSPORT || "";
    return token ? { name, arguments: args, _meta: { passportToken: token } } : { name, arguments: args };
  }

  _readEndpoint() {
    const epFile = path.join(this.dataDir, ".serve.endpoint");
    if (!existsSync(epFile)) return null;
    try {
      const parts = readFileSync(epFile, "utf8").trim().split(/\s+/);
      if (parts.length !== 3) return null;
      const [addr, token, pidStr] = parts;
      const pid = Number(pidStr);
      if (!token || !Number.isInteger(pid) || pid <= 0) return null;
      if (addr === "unix") {
        const sockPath = path.join(this.dataDir, ".serve.sock");
        return existsSync(sockPath) ? { target: { path: sockPath }, token, pid } : null;
      }
      if (addr.startsWith("pipe:") && addr.length > 5) {
        return process.platform === "win32" ? { target: { path: addr.slice(5) }, token, pid } : null;
      }
      const port = Number(addr);
      return Number.isInteger(port) && port > 0 && port <= 65535 ? { target: { host: "127.0.0.1", port }, token, pid } : null;
    } catch {
      return null;
    }
  }

  _tryAttachCall(tool, args) {
    const ep = this._readEndpoint();
    if (!ep) return Promise.reject(new Error("no-endpoint"));
    return new Promise((resolve, reject) => {
      const sock = net.createConnection(ep.target);
      if (!ep.target.path && typeof sock.setNoDelay === "function") sock.setNoDelay(true);
      let settled = false, stage = "welcome", buf = "";
      const initId = this._nextId(), callId = this._nextId();
      const finish = (err, val) => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        try { sock.destroy(); } catch {}
        err ? reject(err) : resolve(val);
      };
      const timer = setTimeout(() => finish(new Error("attach-timeout")), 5000);
      sock.on("connect", () => sock.write(`vestige-attach/1 ${ep.token}\n`));
      sock.on("data", (chunk) => {
        buf += chunk.toString("utf8");
        for (let nl; (nl = buf.indexOf("\n")) >= 0; ) {
          const line = buf.slice(0, nl).trimEnd();
          buf = buf.slice(nl + 1);
          if (stage === "welcome") {
            if (line !== `vestige-attached/1 ${ep.pid}`) return finish(new Error("attach-bad-welcome"));
            stage = "rpc";
            const initReq = JSON.stringify({ jsonrpc: "2.0", id: initId, method: "initialize", params: INIT_PARAMS });
            const callReq = JSON.stringify({ jsonrpc: "2.0", id: callId, method: "tools/call", params: this._decorateParams(tool, args) });
            sock.write(`${initReq}\n${INIT_NOTIF}\n${callReq}\n`);
            continue;
          }
          if (!line) continue;
          let msg;
          try { msg = JSON.parse(line); } catch { continue; }
          if (msg.id === callId) {
            if (msg.error) return finish(new VestigeError(msg.error.message || "MCP error", msg.error.code));
            try { finish(null, unwrapMcpToolResult(msg.result || {})); } catch (err) { finish(err); }
            return;
          }
        }
      });
      sock.on("error", (err) => finish(err));
      sock.on("close", () => finish(new Error("attach-closed")));
    });
  }

  _tryLegacySocket(tool, args) {
    return new Promise((resolve, reject) => {
      if (!this._explicitSocketPath) return reject(new Error("no-explicit-socket"));
      if (process.platform !== "win32" && !existsSync(this.socketPath)) return reject(new Error("no-socket"));
      const sock = net.createConnection(this.socketPath);
      let buf = "";
      sock.on("connect", () => sock.write(JSON.stringify({ tool, arguments: args }) + "\n"));
      sock.on("data", (chunk) => {
        buf += chunk.toString("utf8");
        if (buf.includes("\n")) {
          sock.end();
          try { resolve(JSON.parse(buf.trim())); } catch (err) { reject(err); }
        }
      });
      sock.on("error", reject);
    });
  }

  async _ensureStdio() {
    if (!this._proc || this._proc.exitCode !== null) {
      const env = this.passportToken ? { ...process.env, VESTIGE_PASSPORT: this.passportToken } : { ...process.env };
      this._stderrTail = [];
      this._proc = spawn(this.mcpBin, this.dataDir ? ["--data-dir", this.dataDir] : [], { stdio: ["pipe", "pipe", "pipe"], env });
      if (this._proc.stderr) {
        this._proc.stderr.on("data", (chunk) => {
          const text = chunk.toString("utf8").trim();
          if (text) {
            this._stderrTail.push(text);
            if (this._stderrTail.length > 20) this._stderrTail.shift();
          }
        });
      }
      const failPending = (reason) => {
        const tail = this._stderrTail.length ? ` | stderr: ${this._stderrTail.slice(-3).join(" / ")}` : "";
        for (const [, entry] of this._pending) entry.reject(new VestigeError(`${reason}${tail}`));
        this._pending.clear();
      };
      this._proc.on("error", (err) => failPending(`vestige-mcp spawn error: ${err.message}`));
      this._proc.on("exit", (code, sig) => {
        if (this._pending.size > 0) failPending(`vestige-mcp exited unexpectedly (code=${code}, signal=${sig})`);
      });
      this._rl = readline.createInterface({ input: this._proc.stdout });
      this._rl.on("line", (line) => {
        try {
          const msg = JSON.parse(line);
          if (msg.id !== undefined && this._pending.has(msg.id)) {
            const { resolve, reject } = this._pending.get(msg.id);
            this._pending.delete(msg.id);
            msg.error ? reject(new VestigeError(msg.error.message || "MCP error", msg.error.code)) : resolve(msg.result || {});
          }
        } catch (err) {
          console.error(`vestige-client: malformed JSON-RPC stdout line: ${err.message}`);
        }
      });
      this._initialized = false;
    }
    if (!this._initialized) {
      await this._rpcStdio("initialize", INIT_PARAMS);
      this._proc.stdin.write(`${INIT_NOTIF}\n`);
      this._initialized = true;
    }
  }

  _rpcStdio(method, params) {
    return new Promise((resolve, reject) => {
      const id = this._nextId();
      this._pending.set(id, { resolve, reject });
      this._proc.stdin.write(JSON.stringify({ jsonrpc: "2.0", id, method, params }) + "\n");
    });
  }

  async callTool(tool, args = {}) {
    if (!ALLOWED_AGENT_TOOLS.has(tool)) {
      throw new VestigeError(
        `TOOL_NOT_EXPOSED_TO_AGENT: '${tool}' is disabled; Vestige exposes strictly 'exhume', 'retrotrace', and 'fossilize'.`,
        "TOOL_NOT_EXPOSED_TO_AGENT"
      );
    }
    if (this.transport) return await this.transport(tool, args);
    try {
      return await this._tryAttachCall(tool, args);
    } catch (err) {
      if (err instanceof VestigeError) throw err;
      if (tool === "fossilize" && err?.message === "attach-timeout") {
        throw new VestigeError("attach-timeout during mutating fossilize call; refusing duplicate retry", "ATTACH_TIMEOUT");
      }
    }
    if (this._explicitSocketPath) {
      return await this._tryLegacySocket(tool, args);
    }
    await this._ensureStdio();
    return unwrapMcpToolResult(await this._rpcStdio("tools/call", this._decorateParams(tool, args)));
  }

  async remember(content, options = {}) {
    const args = {
      action: "save",
      content,
      node_type: options.nodeType || options.node_type || "note",
      scope: options.scope || "user",
    };
    for (const [snake, camel] of REMEMBER_OPT_MAP) {
      const val = options[camel] || options[snake];
      if (val) args[snake] = val;
    }
    const raw = await this.callTool("fossilize", args);
    return { nodeId: raw.nodeId || raw.id || null, receiptId: raw.receiptId || null, canonicalHash: raw.canonicalHash || null, raw };
  }

  async recall({ handle, id, query, file, limit = 10, scope = "user", detailLevel } = {}) {
    const args = { limit, scope };
    if (handle !== undefined) args.handle = handle;
    else if (file !== undefined && id === undefined && query === undefined) {
      args.handle = `file:${String(file).replace(/^file:/, "").replace(/\\/g, "/").replace(/^\.\//, "")}`;
      args.file = file;
    }
    if (id !== undefined) args.id = id;
    if (query !== undefined) args.query = query;
    if (file !== undefined && args.file === undefined) args.file = file;
    if (detailLevel !== undefined) args.detail_level = detailLevel;
    return this.callTool("exhume", args);
  }

  async causalWalk(fromHandle, { action = "walk", targets, repoPath, commit, receiptId, out, direction = "backward", depth = 5 } = {}) {
    const args = { action };
    if (action === "prove") {
      if (repoPath !== undefined) args.repo_path = repoPath;
      if (commit !== undefined) args.commit = commit;
      if (receiptId !== undefined) args.receipt_id = receiptId;
      if (out !== undefined) args.out = out;
      if (fromHandle !== undefined && commit === undefined && receiptId === undefined) {
        args[/^(?:eff|rcpt)-/.test(String(fromHandle)) ? "receipt_id" : "commit"] = fromHandle;
      }
      return this.callTool("retrotrace", args);
    }
    if (action === "walk") Object.assign(args, { direction, depth });
    if (fromHandle !== undefined) args.from_handle = fromHandle;
    if (targets !== undefined) args.targets = targets;
    if (repoPath !== undefined) args.repoPath = repoPath;
    if (commit !== undefined) args.commit = commit;
    return this.callTool("retrotrace", args);
  }

  async close() {
    this._rl?.close();
    this._rl = null;
    const proc = this._proc;
    this._proc = null;
    if (!proc) return;
    try { proc.stdin?.end(); } catch {}
    if (proc.exitCode === null) {
      await new Promise((resolve) => {
        const timer = setTimeout(() => { try { proc.kill("SIGKILL"); } catch {} resolve(); }, 1500);
        timer.unref?.();
        proc.once("exit", () => { clearTimeout(timer); resolve(); });
        try { proc.kill("SIGTERM"); } catch { clearTimeout(timer); resolve(); }
      });
    }
  }
}
