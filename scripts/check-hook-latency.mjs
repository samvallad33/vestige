#!/usr/bin/env node
// Hook latency regression gate for CI.
// Measures wall-clock p50, p95, and p99 latency across warmup + timed runs
// of the compiled `vestige-hook` binary and `agy-bridge.cjs` inside a temp sandbox.

import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { spawnSync } from 'node:child_process';
import { performance } from 'node:perf_hooks';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const REPO_ROOT = path.resolve(__dirname, '..');
const HOOK_BIN = process.env.VESTIGE_HOOK_BIN
  || path.join(REPO_ROOT, 'target', 'release', process.platform === 'win32' ? 'vestige-hook.exe' : 'vestige-hook');
const RUNS = Math.max(10, Number(process.env.VESTIGE_LATENCY_RUNS || 30));
const WARMUP = Math.max(2, Number(process.env.VESTIGE_LATENCY_WARMUP || 5));

// Calibrated absolute ceilings for shared GitHub Actions runners (OS process-spawn overhead included).
const DEFAULT_P95_MS = process.platform === 'win32' ? 350 : (process.platform === 'darwin' ? 120 : 60);
const DEFAULT_P99_MS = process.platform === 'win32' ? 600 : (process.platform === 'darwin' ? 250 : 120);
const NATIVE_P95_CEILING_MS = Number(process.env.VESTIGE_NATIVE_P95_MS || DEFAULT_P95_MS);
const NATIVE_P99_CEILING_MS = Number(process.env.VESTIGE_NATIVE_P99_MS || DEFAULT_P99_MS);

function percentile(sorted, pct) {
  if (sorted.length === 0) return 0;
  const idx = Math.min(sorted.length - 1, Math.ceil((pct / 100) * sorted.length) - 1);
  return sorted[Math.max(0, idx)];
}

function measureCase(label, bin, args, input, env, expectedExit = 0) {
  const times = [];
  for (let i = 0; i < WARMUP + RUNS; i += 1) {
    const t0 = performance.now();
    const r = spawnSync(bin, args, {
      input,
      env,
      encoding: 'utf8',
      timeout: 15000,
      windowsHide: true,
    });
    const dt = performance.now() - t0;
    if (r.status !== expectedExit) {
      throw new Error(`${label} exited ${r.status} (expected ${expectedExit}): stderr=${r.stderr}`);
    }
    if (i >= WARMUP) times.push(dt);
  }
  times.sort((a, b) => a - b);
  return {
    label,
    runs: RUNS,
    p50: Number(percentile(times, 50).toFixed(2)),
    p95: Number(percentile(times, 95).toFixed(2)),
    p99: Number(percentile(times, 99).toFixed(2)),
    max: Number(times[times.length - 1].toFixed(2)),
  };
}

function main() {
  if (!fs.existsSync(HOOK_BIN)) {
    process.stderr.write(`[check-hook-latency] ERROR: binary not found at ${HOOK_BIN}\n`);
    process.exit(1);
  }
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'vestige-latency-'));
  try {
    const opHome = path.join(tmp, 'operator');
    const dataDir = path.join(tmp, 'store');
    fs.mkdirSync(opHome, { recursive: true });
    fs.mkdirSync(dataDir, { recursive: true });
    fs.writeFileSync(path.join(opHome, 'mode'), 'enforce\n');

    const env = {
      ...process.env,
      HOME: tmp,
      USERPROFILE: tmp,
      OPERATOR_HOME: opHome,
      VESTIGE_DATA_DIR: dataDir,
    };

    const benignPayload = JSON.stringify({
      session_id: 'lat-1',
      tool_name: 'Bash',
      tool_input: { command: 'git status' },
      cwd: tmp,
    });
    const deniedPayload = JSON.stringify({
      session_id: 'lat-2',
      tool_name: 'Bash',
      tool_input: { command: 'cat <(rm -rf /)' },
      cwd: tmp,
    });

    const results = [
      measureCase('vestige-hook gate (benign readonly)', HOOK_BIN, ['gate', '--source', 'claude', '--no-receipt'], benignPayload, env, 0),
      measureCase('vestige-hook gate (denied OP-001)', HOOK_BIN, ['gate', '--source', 'claude', '--no-receipt'], deniedPayload, env, 2),
      measureCase('vestige-hook dispatch (cursor deny)', HOOK_BIN, ['dispatch', 'cursor', 'PreToolUse', '--no-receipt'], deniedPayload, env, 0),
    ];

    const lines = [
      '### Vestige Hook Latency Budget',
      '| Benchmark | Runs | p50 (ms) | p95 (ms) | p99 (ms) | Max (ms) | Ceiling (p95 / p99) |',
      '| :--- | ---: | ---: | ---: | ---: | ---: | :--- |',
    ];
    let failed = false;
    for (const r of results) {
      const ok = r.p95 <= NATIVE_P95_CEILING_MS && r.p99 <= NATIVE_P99_CEILING_MS;
      if (!ok) failed = true;
      lines.push(`| ${r.label} | ${r.runs} | ${r.p50} | ${r.p95} | ${r.p99} | ${r.max} | ${NATIVE_P95_CEILING_MS}ms / ${NATIVE_P99_CEILING_MS}ms (${ok ? 'PASS' : 'FAIL'}) |`);
    }
    const summary = lines.join('\n') + '\n';
    process.stdout.write(summary);
    if (process.env.GITHUB_STEP_SUMMARY) {
      fs.appendFileSync(process.env.GITHUB_STEP_SUMMARY, summary);
    }
    if (failed) {
      process.stderr.write('[check-hook-latency] FAIL: latency exceeded configured ceiling.\n');
      process.exit(1);
    }
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
}

main();
