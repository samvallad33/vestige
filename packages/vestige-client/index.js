import { spawn } from "node:child_process";
import { existsSync, readFileSync } from "node:fs";
import net from "node:net";
import os from "node:os";
import path from "node:path";
import readline from "node:readline";

const ALLOWED_AGENT_TOOLS = new Set(["recall", "causal_walk", "remember"]);

export class VestigeError extends Error {
  constructor(message, code = null) {
    super(message);
    this.name = "VestigeError";
    this.code = code;
  }
}

export function defaultDataDir(env = process.env) {
  if (env.VESTIGE_DATA_DIR && String(env.VESTIGE_DATA_DIR).trim()) {
    const raw = String(env.VESTIGE_DATA_DIR).trim();
    const home = env.HOME || env.USERPROFILE || os.homedir();
    return path.resolve(raw === "~" ? home : raw.replace(/^~(?=[\\/])/, home));
  }
  const home = env.HOME || env.USERPROFILE || os.homedir();
  let primary;
  if (process.platform === "win32") {
    const roaming = env.APPDATA || path.join(home, "AppData", "Roaming");
    primary = path.join(roaming, "vestige", "core", "data");
  } else if (process.platform === "darwin") {
    primary = path.join(home, "Library", "Application Support", "com.vestige.core");
  } else {
    const xdg = env.XDG_DATA_HOME || path.join(home, ".local", "share");
    primary = path.join(xdg, "vestige");
  }
  const legacy = path.join(home, ".vestige", "store");
  if (!existsSync(primary) && existsSync(legacy)) return legacy;
  return primary;
}

export function defaultReflexSocket(dataDir = defaultDataDir()) {
  if (process.platform === "win32") {
    return "\\\\.\\pipe\\vestige-reflex";
  }
  const serveSock = path.join(dataDir, ".serve.sock");
  if (existsSync(serveSock)) return serveSock;
  return path.join(os.homedir(), ".vestige", "reflex.sock");
}

function unwrapMcpToolResult(res) {
  if (!res || typeof res !== "object") return {};
  if (res.isError) {
    const msg =
      (Array.isArray(res.content) && res.content[0]?.text) ||
      res.message ||
      "Vestige MCP tool call returned isError";
    throw new VestigeError(msg);
  }
  if (res.structuredContent && typeof res.structuredContent === "object") {
    return res.structuredContent;
  }
  if (Array.isArray(res.content) && res.content[0]?.text) {
    try {
      return JSON.parse(res.content[0].text);
    } catch {
      return { text: res.content[0].text };
    }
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
    this._reqId += 1;
    return this._reqId;
  }

  _decorateParams(name, args) {
    const token = this.passportToken || process.env.VESTIGE_PASSPORT || "";
    if (!token) return { name, arguments: args };
    return { name, arguments: args, _meta: { passportToken: token } };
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
      let target;
      if (addr === "unix") {
        const sockPath = path.join(this.dataDir, ".serve.sock");
        if (!existsSync(sockPath)) return null;
        target = { path: sockPath };
      } else if (addr.startsWith("pipe:") && addr.length > 5) {
        if (process.platform !== "win32") return null;
        target = { path: addr.slice(5) };
      } else {
        const port = Number(addr);
        if (!Number.isInteger(port) || port <= 0 || port > 65535) return null;
        target = { host: "127.0.0.1", port };
      }
      return { target, token, pid };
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
      let settled = false;
      let stage = "welcome";
      let buf = "";
      const initId = this._nextId();
      const callId = this._nextId();
      const finish = (err, val) => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        try {
          sock.destroy();
        } catch {}
        if (err) reject(err);
        else resolve(val);
      };
      const timer = setTimeout(() => finish(new Error("attach-timeout")), 5000);
      sock.on("connect", () => {
        sock.write(`vestige-attach/1 ${ep.token}\n`);
      });
      sock.on("data", (chunk) => {
        buf += chunk.toString("utf8");
        while (true) {
          const nl = buf.indexOf("\n");
          if (nl < 0) break;
          const line = buf.slice(0, nl).trimEnd();
          buf = buf.slice(nl + 1);
          if (stage === "welcome") {
            if (line !== `vestige-attached/1 ${ep.pid}`) {
              finish(new Error("attach-bad-welcome"));
              return;
            }
            stage = "rpc";
            const initReq = {
              jsonrpc: "2.0",
              id: initId,
              method: "initialize",
              params: {
                protocolVersion: "2025-06-18",
                capabilities: {},
                clientInfo: { name: "@vestige/client", version: "7.2.1" },
              },
            };
            const notif = { jsonrpc: "2.0", method: "notifications/initialized" };
            const callReq = {
              jsonrpc: "2.0",
              id: callId,
              method: "tools/call",
              params: this._decorateParams(tool, args),
            };
            sock.write(`${JSON.stringify(initReq)}\n${JSON.stringify(notif)}\n${JSON.stringify(callReq)}\n`);
            continue;
          }
          if (!line) continue;
          let msg;
          try {
            msg = JSON.parse(line);
          } catch {
            continue;
          }
          if (msg.id === callId) {
            if (msg.error) {
              finish(new VestigeError(msg.error.message || "MCP error", msg.error.code));
            } else {
              try {
                finish(null, unwrapMcpToolResult(msg.result || {}));
              } catch (err) {
                finish(err);
              }
            }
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
      if (!this._explicitSocketPath) {
        reject(new Error("no-explicit-socket"));
        return;
      }
      if (process.platform !== "win32" && !existsSync(this.socketPath)) {
        reject(new Error("no-socket"));
        return;
      }
      const sock = net.createConnection(this.socketPath);
      let buf = "";
      sock.on("connect", () => {
        sock.write(JSON.stringify({ tool, arguments: args }) + "\n");
      });
      sock.on("data", (chunk) => {
        buf += chunk.toString("utf8");
        if (buf.includes("\n")) {
          sock.end();
          try {
            resolve(JSON.parse(buf.trim()));
          } catch (err) {
            reject(err);
          }
        }
      });
      sock.on("error", reject);
    });
  }

  async _ensureStdio() {
    if (!this._proc || this._proc.exitCode !== null) {
      const spawnArgs = this.dataDir ? ["--data-dir", this.dataDir] : [];
      const env = { ...process.env };
      if (this.passportToken) env.VESTIGE_PASSPORT = this.passportToken;
      this._proc = spawn(this.mcpBin, spawnArgs, {
        stdio: ["pipe", "pipe", "ignore"],
        env,
      });
      const procRef = this._proc;
      const failPending = (reason) => {
        for (const [, entry] of this._pending) {
          entry.reject(new VestigeError(reason));
        }
        this._pending.clear();
      };
      procRef.on("error", (err) => failPending(`vestige-mcp spawn error: ${err.message}`));
      procRef.on("exit", (code, sig) => {
        if (this._pending.size > 0) {
          failPending(`vestige-mcp exited unexpectedly (code=${code}, signal=${sig})`);
        }
      });
      this._rl = readline.createInterface({ input: this._proc.stdout });
      this._rl.on("line", (line) => {
        try {
          const msg = JSON.parse(line);
          if (msg.id !== undefined && this._pending.has(msg.id)) {
            const { resolve, reject } = this._pending.get(msg.id);
            this._pending.delete(msg.id);
            if (msg.error) {
              reject(new VestigeError(msg.error.message || "MCP error", msg.error.code));
            } else {
              resolve(msg.result || {});
            }
          }
        } catch {
          // ignore non-JSON diagnostic lines
        }
      });
      this._initialized = false;
    }
    if (!this._initialized) {
      await this._rpcStdio("initialize", {
        protocolVersion: "2025-06-18",
        capabilities: {},
        clientInfo: { name: "@vestige/client", version: "7.2.1" },
      });
      this._proc.stdin.write(JSON.stringify({ jsonrpc: "2.0", method: "notifications/initialized" }) + "\n");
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
        `TOOL_NOT_EXPOSED_TO_AGENT: '${tool}' is disabled; Vestige exposes strictly 'recall', 'causal_walk', and 'remember'.`,
        "TOOL_NOT_EXPOSED_TO_AGENT"
      );
    }
    if (this.transport) {
      return await this.transport(tool, args);
    }
    try {
      return await this._tryAttachCall(tool, args);
    } catch (err) {
      if (err instanceof VestigeError) throw err;
      if (tool === "remember" && err && err.message === "attach-timeout") {
        throw new VestigeError("attach-timeout during mutating remember call; refusing duplicate retry", "ATTACH_TIMEOUT");
      }
    }
    try {
      return await this._tryLegacySocket(tool, args);
    } catch {
      // Fallback to auto-spawned vestige-mcp stdio
    }
    await this._ensureStdio();
    const res = await this._rpcStdio("tools/call", this._decorateParams(tool, args));
    return unwrapMcpToolResult(res);
  }

  async remember(content, options = {}) {
    const args = {
      action: "save",
      content,
      node_type: options.nodeType || options.node_type || "note",
      scope: options.scope || "user",
    };
    if (options.tags) args.tags = options.tags;
    if (options.repoPath || options.repo_path) args.repo_path = options.repoPath || options.repo_path;
    if (options.files) args.files = options.files;
    if (options.symbols) args.symbols = options.symbols;
    if (options.links) args.links = options.links;
    if (options.supersedes) args.supersedes = options.supersedes;
    if (options.closes) args.closes = options.closes;
    if (options.source) args.source = options.source;
    if (options.sourceUrl || options.source_url) args.source_url = options.sourceUrl || options.source_url;
    if (options.evidence) args.evidence = options.evidence;
    if (options.implication) args.implication = options.implication;
    if (options.decisionWhy || options.decision_why) args.decision_why = options.decisionWhy || options.decision_why;
    if (options.rootCause || options.root_cause) args.root_cause = options.rootCause || options.root_cause;
    if (options.invariant) args.invariant = options.invariant;
    if (options.rejectedAlternatives || options.rejected_alternatives) {
      args.rejected_alternatives = options.rejectedAlternatives || options.rejected_alternatives;
    }
    if (options.verification) args.verification = options.verification;
    const raw = await this.callTool("remember", args);
    return {
      nodeId: raw.nodeId || raw.id || null,
      receiptId: raw.receiptId || null,
      canonicalHash: raw.canonicalHash || null,
      raw,
    };
  }

  async recall({ handle, id, query, file, limit = 10, scope = "user", detailLevel } = {}) {
    const args = { limit, scope };
    if (handle !== undefined) args.handle = handle;
    else if (file !== undefined && id === undefined && query === undefined) {
      const clean = String(file).replace(/^file:/, "").replace(/\\/g, "/").replace(/^\.\//, "");
      args.handle = `file:${clean}`;
      args.file = file;
    }
    if (id !== undefined) args.id = id;
    if (query !== undefined) args.query = query;
    if (file !== undefined && args.file === undefined) args.file = file;
    if (detailLevel !== undefined) args.detail_level = detailLevel;
    return this.callTool("recall", args);
  }

  async causalWalk(fromHandle, { action = "walk", targets, repoPath, commit, receiptId, out, direction = "backward", depth = 5 } = {}) {
    const args = { action };
    if (action === "prove") {
      if (repoPath !== undefined) args.repo_path = repoPath;
      if (commit !== undefined) args.commit = commit;
      if (receiptId !== undefined) args.receipt_id = receiptId;
      if (out !== undefined) args.out = out;
      if (fromHandle !== undefined && commit === undefined && receiptId === undefined) {
        if (/^(?:eff|rcpt)-/.test(String(fromHandle))) args.receipt_id = fromHandle;
        else args.commit = fromHandle;
      }
      return this.callTool("causal_walk", args);
    }
    if (action === "walk") {
      args.direction = direction;
      args.depth = depth;
    }
    if (fromHandle !== undefined) args.from_handle = fromHandle;
    if (targets !== undefined) args.targets = targets;
    if (repoPath !== undefined) args.repoPath = repoPath;
    if (commit !== undefined) args.commit = commit;
    return this.callTool("causal_walk", args);
  }

  async close() {
    if (this._rl) {
      this._rl.close();
      this._rl = null;
    }
    const proc = this._proc;
    this._proc = null;
    if (proc) {
      try { proc.stdin?.end(); } catch {}
      if (proc.exitCode === null) {
        await new Promise((resolve) => {
          const timer = setTimeout(() => {
            try { proc.kill("SIGKILL"); } catch {}
            resolve();
          }, 1500);
          if (typeof timer.unref === "function") timer.unref();
          proc.once("exit", () => {
            clearTimeout(timer);
            resolve();
          });
          try { proc.kill("SIGTERM"); } catch { clearTimeout(timer); resolve(); }
        });
      }
    }
  }
}
