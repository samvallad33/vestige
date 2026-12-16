// Vestige Universal Hook Plugin for OpenCode (V1 + V2 compatible).
// OpenCode's loader calls every named export as a plugin function, so export only VestigePlugin.
import { spawnSync } from "node:child_process";
import { existsSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

function resolveBridge() {
  if (process.env.VESTIGE_BRIDGE_PATH && existsSync(process.env.VESTIGE_BRIDGE_PATH)) return process.env.VESTIGE_BRIDGE_PATH;
  const installed = join(homedir(), ".vestige", "memory", "hooks", "vestige-bridge.cjs");
  if (existsSync(installed)) return installed;
  const repoLocal = fileURLToPath(new URL("../../vestige-bridge.cjs", import.meta.url));
  return existsSync(repoLocal) ? repoLocal : installed;
}

function resolveNativeHook() {
  if (process.env.VESTIGE_HOOK_BIN && existsSync(process.env.VESTIGE_HOOK_BIN)) return process.env.VESTIGE_HOOK_BIN;
  const binName = process.platform === "win32" ? "vestige-hook.exe" : "vestige-hook";
  const installed = join(homedir(), ".vestige", "bin", binName);
  return existsSync(installed) ? installed : null;
}

function callBridge(event, payload, directory) {
  const isFailClosed = event === "PreToolUse" || event === "Stop" || event === "SubagentStop";
  const fail = (reason) => (isFailClosed ? { deny: true, block: true, reason } : {});
  const nativeHook = resolveNativeHook();
  const bridge = nativeHook ? null : resolveBridge();
  if (!nativeHook && !existsSync(bridge)) return fail("Vestige bridge missing. Fail-closed.");
  const cwd = directory || process.cwd();
  const cmd = nativeHook || process.execPath;
  const args = nativeHook ? ["dispatch", "opencode", event, "--with-reflex"] : [bridge, "--runtime", "opencode", "--event", event];
  const res = spawnSync(cmd, args, {
    cwd,
    input: JSON.stringify({ ...payload, hook_event_name: event, cwd: payload.cwd || cwd }),
    encoding: "utf8",
    timeout: 12000,
    maxBuffer: 1024 * 1024,
    windowsHide: true,
  });
  if (res.error || (res.status !== 0 && res.status !== 2)) {
    const errText = String(res.stderr || (res.error && res.error.message) || "").trim();
    return fail(errText || `Vestige bridge blocked execution (exit ${res.status}). Fail-closed.`);
  }
  const out = String(res.stdout || "").trim();
  if (!out) return fail(`Vestige bridge produced empty stdout on ${event}. Fail-closed.`);
  try {
    return JSON.parse(out.split(/\r?\n/).pop() || "");
  } catch {
    return fail(`Vestige bridge returned malformed JSON on ${event}. Fail-closed.`);
  }
}

const sidOf = (input) => String(input?.sessionID || input?.sessionId || "opencode-default");

export const VestigePlugin = async ({ directory, worktree }) => {
  const cwd = worktree || directory || process.cwd();
  const seenSessions = new Set();
  const callArgsById = new Map();
  const lastPromptBySession = new Map();

  return {
    "chat.message": async (input, output) => {
      const text = typeof output?.message?.content === "string"
        ? output.message.content
        : (Array.isArray(output?.parts) ? output.parts.map((p) => (p && typeof p.text === "string" ? p.text : "")).filter(Boolean).join("\n") : "");
      if (text) lastPromptBySession.set(sidOf(input), text);
    },

    "experimental.chat.system.transform": async (input, output) => {
      const sid = sidOf(input);
      const ev = seenSessions.has(sid) ? "UserPromptSubmit" : "SessionStart";
      seenSessions.add(sid);
      const prompt = lastPromptBySession.get(sid) || "";
      const ans = callBridge(ev, { session_id: sid, cwd, ...(prompt ? { prompt } : {}) }, cwd);
      if (ans && typeof ans.additionalContext === "string" && ans.additionalContext.trim() && Array.isArray(output?.system)) {
        output.system.push(ans.additionalContext);
      }
    },

    "tool.execute.before": async (input, output) => {
      const sid = sidOf(input);
      const cid = String(input?.callID || input?.callId || "");
      const initialArgs = (output && output.args) || {};
      if (cid) {
        callArgsById.set(cid, initialArgs);
        if (callArgsById.size > 256) callArgsById.delete(callArgsById.keys().next().value);
      }
      const ans = callBridge("PreToolUse", { session_id: sid, tool_use_id: cid, tool_name: input?.tool || "", tool_input: initialArgs, cwd }, cwd);
      if (ans && (ans.deny || ans.permission === "deny" || ans.permissionDecision === "deny")) {
        if (cid) callArgsById.delete(cid);
        throw new Error(ans.reason || "Vestige blocked this tool execution.");
      }
      if (ans && ans.updatedInput && typeof ans.updatedInput === "object" && output) {
        output.args = ans.updatedInput;
        if (cid) callArgsById.set(cid, ans.updatedInput);
      }
    },

    "tool.execute.after": async (input, output) => {
      const cid = String(input?.callID || input?.callId || "");
      const cachedArgs = cid ? callArgsById.get(cid) : undefined;
      if (cid) callArgsById.delete(cid);
      const hasErr = Boolean(output?.metadata?.error || (typeof output?.metadata?.exit === "number" && output.metadata.exit !== 0));
      callBridge(hasErr ? "PostToolUseFailure" : "PostToolUse", {
        session_id: sidOf(input),
        tool_use_id: cid,
        tool_name: input?.tool || "",
        tool_input: input?.args || cachedArgs || {},
        tool_response: {
          exit_code: hasErr ? 1 : 0,
          stdout: typeof output?.output === "string" ? output.output : "",
          stderr: hasErr ? String(output?.output || output?.metadata?.error || "") : "",
        },
        cwd,
      }, cwd);
    },

    event: async ({ event }) => {
      if (event && (event.type === "session.idle" || event.type === "session.completed")) {
        const sid = String(event?.properties?.sessionID || event?.sessionID || "opencode-default");
        const lastMsg = String(event?.properties?.lastAssistantMessage || event?.properties?.text || "");
        const ans = callBridge("Stop", { session_id: sid, last_assistant_message: lastMsg, cwd }, cwd);
        if (ans && (ans.decision === "block" || ans.decision === "deny" || ans.deny || ans.followup_message)) {
          throw new Error(ans.reason || ans.followup_message || "Vestige Stop gate blocked completion.");
        }
      }
    },

    "experimental.session.compacting": async (input, output) => {
      const ans = callBridge("PreCompact", { session_id: sidOf(input), cwd, trigger: "auto" }, cwd);
      if (ans && typeof ans.additionalContext === "string" && ans.additionalContext && Array.isArray(output?.context)) {
        output.context.push(ans.additionalContext);
      }
    },
  };
};
