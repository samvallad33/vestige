#!/usr/bin/env node
'use strict';
// Standalone host output adapter for protected ~/.operator/state/vestige-memory/guard.cjs.
const fs = require('fs');
const path = require('path');
const { spawnSync } = require('child_process');

const args = process.argv.slice(2);
const value = (flag) => { const i = args.indexOf(flag); return i >= 0 ? args[i + 1] : undefined; };
const client = value('--client');
const MESSAGE_CAP = 1200;

function proofText(stderr) {
  const lines = String(stderr || '').split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
  const wanted = lines.filter((l) => /^(OPERATOR: STOPPED|Why:|Proof:|Rule:|Forbids:|Your law:|Observed:|Action ID:|Receipt:|Approve:)/.test(l));
  const chosen = (wanted.length ? wanted : lines).map((l) => l.slice(0, 400));
  let text = '';
  for (const line of chosen) {
    const next = text ? `${text}\n${line}` : line;
    if (next.length > MESSAGE_CAP) break;
    text = next;
  }
  const proof = chosen.find((l) => l.startsWith('Proof:') || l.startsWith('Rule:'));
  if (proof && !text.includes(proof)) text = `${text.slice(0, Math.max(0, MESSAGE_CAP - proof.length - 1))}\n${proof}`.trim();
  if (/\b(?:op-receipt-|Action ID:\s*|Receipt:\s*)([0-9a-f]{16,64})\b/i.test(text) && !/precedent\(/.test(text)) {
    const hint = 'Precedent: call precedent(query="stops") to inspect the local stop receipt';
    if (text.length + hint.length + 1 <= MESSAGE_CAP) text = `${text}\n${hint}`;
  }
  return text;
}

function deny(stderr) {
  const message = proofText(stderr) || 'Operator stopped this tool call. Inspect its local receipt.';
  const line = message.endsWith('\n') ? message : `${message}\n`;
  if (client === 'cursor') {
    process.stdout.write(`${JSON.stringify({ permission: 'deny', agent_message: message, user_message: message })}\n`);
  } else if (client === 'gemini') {
    process.stdout.write(`${JSON.stringify({ decision: 'deny', reason: message })}\n`);
    process.stderr.write(line);
  } else {
    process.stderr.write(line);
    if (!/Operator stopped/i.test(message)) process.stderr.write('Operator stopped this tool call. Inspect its local receipt.\n');
  }
  process.exitCode = 2;
}

function gateObject(stdout) {
  const lines = String(stdout || '').split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
  if (!lines.length) return {};
  if (lines.length !== 1) return undefined;
  try {
    const parsed = JSON.parse(lines[0]);
    return parsed && typeof parsed === 'object' && !Array.isArray(parsed) ? parsed : undefined;
  } catch { return undefined; }
}

try {
  const config = JSON.parse(fs.readFileSync(value('--config'), 'utf8'));
  const input = fs.readFileSync(0, 'utf8');
  let payload;
  try { payload = JSON.parse(input); } catch { deny(''); return; }
  if (!payload || typeof payload !== 'object' || Array.isArray(payload)) { deny(''); return; }

  const useNativeRust = Boolean(config.hookBin || config.vestigeBin) && (!config.gate || config.gate === 'native');
  let bin = config.python;
  let spawnArgs = ['-I', config.gate, 'hook', '--source', client];
  if (useNativeRust) {
    const effDataDir = config.dataDir || process.env.VESTIGE_DATA_DIR || '';
    const dataDirArgs = effDataDir ? ['--data-dir', effDataDir] : [];
    const fastHook = (config.hookBin && fs.existsSync(config.hookBin))
      ? config.hookBin
      : (config.vestigeBin ? path.join(path.dirname(config.vestigeBin), process.platform === 'win32' ? 'vestige-hook.exe' : 'vestige-hook') : '');
    if (fastHook && fs.existsSync(fastHook)) {
      bin = fastHook;
      spawnArgs = ['gate', '--source', client, ...dataDirArgs];
    } else {
      bin = config.vestigeBin;
      spawnArgs = ['gate', 'hook', '--source', client];
    }
  }
  const result = spawnSync(bin, spawnArgs, { input, encoding: 'utf8', timeout: 10000, maxBuffer: 256 * 1024, windowsHide: true });
  if (!result || result.error || result.status !== 0) {
    deny(result && result.stderr);
    return;
  }
  const rewrite = gateObject(result.stdout);
  if (rewrite === undefined) {
    deny('Operator gate printed output the adapter could not read; the call was not run.');
    return;
  }
  process.stdout.write(`${JSON.stringify(client === 'cursor' ? { ...rewrite, permission: 'allow' } : rewrite)}\n`);
} catch {
  deny('');
}
