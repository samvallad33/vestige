#!/usr/bin/env node
/**
 * Vestige Lifecycle Wrapper for Aider.
 * Fires SessionStart -> UserPromptSubmit (optional --message) -> aider -> post-commit receipt (only if HEAD moved) + Stop.
 *
 * Usage:
 *   node aider-vestige.mjs [any aider flags]
 */
import { spawnSync } from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));

const bridge = [
  process.env.VESTIGE_BRIDGE_PATH,
  path.join(os.homedir(), '.vestige', 'memory', 'hooks', 'vestige-bridge.cjs'),
  path.resolve(__dirname, '../../../packages/vestige-init/hooks/vestige-bridge.cjs'),
].find(p => p && fs.existsSync(p));

const sessionId = `aider-${crypto.randomUUID().slice(0, 12)}`;
const cwd = process.cwd();

function gitHead() {
  const r = spawnSync('git', ['rev-parse', 'HEAD'], { cwd, encoding: 'utf8', timeout: 3000, windowsHide: true });
  return r.status === 0 ? String(r.stdout || '').trim() : '';
}

function hook(event, extra = {}) {
  if (!bridge) return {};
  const r = spawnSync(process.execPath, [bridge, '--runtime', 'aider', '--event', event], {
    cwd,
    input: JSON.stringify({ session_id: sessionId, cwd, ...extra }),
    encoding: 'utf8',
    timeout: 10000,
    windowsHide: true,
  });
  let parsed = {};
  const lastLine = String(r.stdout || '{}').trim().split(/\r?\n/).pop() || '{}';
  try {
    parsed = JSON.parse(lastLine);
  } catch (err) {
    process.stderr.write(`[Vestige ${event}] bridge JSON parse warning: ${err.message}\n`);
  }
  return { ...parsed, _exitCode: r.status ?? 0, _stderr: String(r.stderr || '').trim() };
}

const args = process.argv.slice(2);
const startCtx = hook('SessionStart');
if (startCtx.additionalContext) {
  process.stderr.write(`[Vestige SessionStart]\n${startCtx.additionalContext}\n`);
}
const msgIdx = args.findIndex(a => a === '--message' || a === '-m');
const promptText = msgIdx >= 0 && args[msgIdx + 1] ? args[msgIdx + 1] : '';
if (promptText) {
  const promptCtx = hook('UserPromptSubmit', { prompt: promptText });
  if (promptCtx.additionalContext) {
    process.stderr.write(`[Vestige Recall]\n${promptCtx.additionalContext}\n`);
  }
}

const headBefore = gitHead();
const aiderBin = process.env.AIDER_BIN || 'aider';
const run = spawnSync(aiderBin, args, { stdio: 'inherit', cwd });
const headAfter = gitHead();
if ((run.status ?? 0) === 0 && headBefore && headAfter && headBefore !== headAfter) {
  hook('PostToolUse', {
    tool_name: 'Bash',
    tool_input: { command: 'git commit -m aider' },
    tool_response: { exit_code: 0, stdout: headAfter },
  });
}
const stopRes = hook('Stop', { prompt: promptText });
if (stopRes.decision === 'block' || stopRes.continue === false || stopRes._exitCode === 2) {
  const reason = stopRes.reason || stopRes.stopReason || stopRes._stderr || 'Vestige Stop gate blocked session completion.';
  process.stderr.write(`[Vestige Stop Blocked]\n${reason}\n`);
  process.exit(run.status && run.status !== 0 ? run.status : 2);
}
process.exit(run.status ?? 0);
