/**
 * Vestige Universal Hook Plugin for OpenClaw.
 * Routes OpenClaw lifecycle & tool calls through vestige-bridge.cjs.
 */
import { spawnSync } from "node:child_process";
import { existsSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

function resolveBridge() {
  const installed = join(homedir(), ".vestige", "memory", "hooks", "vestige-bridge.cjs");
  const repoLocal = fileURLToPath(new URL("../../../packages/vestige-init/hooks/vestige-bridge.cjs", import.meta.url));
  return [process.env.VESTIGE_BRIDGE_PATH, installed, repoLocal].find((p) => p && existsSync(p)) || installed;
}

function callBridge(event, payload) {
  const isPre = event === "PreToolUse";
  const bridge = resolveBridge();
  if (!existsSync(bridge)) return isPre ? { deny: true, reason: "Vestige bridge missing. Fail-closed." } : {};
  const res = spawnSync(process.execPath, [bridge, "--runtime", "openclaw", "--event", event], {
    input: JSON.stringify({ ...payload, hook_event_name: event }),
    encoding: "utf8",
    timeout: 12000,
    maxBuffer: 1024 * 1024,
    windowsHide: true,
  });
  if (res.error || res.status !== 0) {
    const errText = String(res.stderr || (isPre && res.error?.message) || "").trim();
    return { deny: true, reason: errText || `Vestige blocked (${res.status})${isPre ? ". Fail-closed." : ""}` };
  }
  try {
    return JSON.parse(String(res.stdout || "").trim().split(/\r?\n/).pop() || (isPre ? "" : "{}"));
  } catch {
    return isPre ? { deny: true, reason: "Vestige bridge returned malformed JSON on PreToolUse. Fail-closed." } : {};
  }
}

export default {
  id: "vestige-hooks",
  name: "Vestige Full Cognitive & Operator Hook Suite",
  register(api) {
    const seenSessions = new Set();
    const resolveSid = (event) => String(event?.sessionId || event?.sessionKey || "");

    api.on("before_prompt_build", async (event) => {
      const sid = resolveSid(event) || "openclaw-default";
      const cwd = event?.cwd || process.cwd();
      if (!seenSessions.has(sid)) {
        seenSessions.add(sid);
        callBridge("SessionStart", { session_id: sid, cwd });
      }
      const ans = callBridge("UserPromptSubmit", { session_id: sid, prompt: String(event?.prompt || ""), cwd });
      return typeof ans?.additionalContext === "string" && ans.additionalContext ? { prependContext: ans.additionalContext } : undefined;
    });

    api.on("before_tool_call", async (event) => {
      const sid = resolveSid(event);
      if (!sid) return { block: true, blockReason: "Vestige Hard Gate [FAIL-CLOSED]: missing sessionId/sessionKey on before_tool_call." };
      const ans = callBridge("PreToolUse", {
        session_id: sid,
        tool_name: event?.toolName || event?.name || "",
        tool_input: event?.params ?? event?.input ?? event?.arguments ?? {},
        cwd: event?.cwd || process.cwd(),
      });
      if (ans && (ans.deny || ans.permission === "deny" || ans.permissionDecision === "deny" || ans.decision === "deny")) {
        return { block: true, blockReason: ans.reason || ans.permissionDecisionReason || "Vestige blocked this tool call." };
      }
      return ans?.updatedInput && typeof ans.updatedInput === "object" ? { params: ans.updatedInput } : undefined;
    });

    api.on("after_tool_call", async (event) => {
      callBridge(event?.error ? "PostToolUseFailure" : "PostToolUse", {
        session_id: resolveSid(event) || "openclaw-default",
        tool_name: event?.toolName || event?.name || "",
        tool_input: event?.params ?? event?.input ?? {},
        tool_response: {
          exit_code: event?.error ? 1 : 0,
          stderr: event?.error ? String(event.error) : "",
          stdout: typeof event?.result === "string" ? event.result : JSON.stringify(event?.result ?? ""),
        },
        cwd: event?.cwd || process.cwd(),
      });
    });

    api.on("agent_end", async (event) => {
      const ans = callBridge("Stop", {
        session_id: resolveSid(event) || "openclaw-default",
        last_assistant_message: String(event?.finalMessage || event?.message || ""),
        cwd: event?.cwd || process.cwd(),
      });
      if (ans && (ans.decision === "block" || ans.decision === "deny" || ans.deny || ans.followup_message)) {
        return { block: true, blockReason: ans.reason || ans.followup_message || "Vestige Stop gate blocked completion." };
      }
      return undefined;
    });
  },
};
