'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');

const REPO_ROOT = path.resolve(__dirname, '..', '..', '..');
const SETUP = require('../lib/vestige-memory-setup');
const VERSION = require('../package.json').version;
const reflex = require('../hooks/reflex.cjs');

function stripRustTestModule(src) {
  const idx = src.indexOf('#[cfg(test)]');
  return idx >= 0 ? src.slice(0, idx) : src;
}

test('Zero-nudge static audit: JS hooks and Rust production enforcement contain zero passive behavioral whispers', () => {
  const forbidden = [
    'Vestige Autopilot',
    'Vestige Curate Alert',
    'needsBootNudge',
    'needsIntentionNudge',
    'Stop will block',
    'Vestige ledger: decision',
    'Vestige Reflex alert',
    'Vestige memory hook alert',
    'Vestige Security Alert',
    'Vestige Mission Contract captured',
    'queuePending(',
  ];

  const targets = [
    { rel: 'packages/vestige-init/hooks/agy-bridge.cjs', stripTests: false },
    { rel: 'packages/vestige-init/hooks/vestige-bridge.cjs', stripTests: false },
    { rel: 'packages/vestige-init/hooks/hard-gates.cjs', stripTests: false },
    { rel: 'packages/vestige-init/hooks/reflex.cjs', stripTests: false },
    { rel: 'packages/vestige-init/hooks/memory.cjs', stripTests: false },
    { rel: 'hooks/runtimes/install.js', stripTests: false },
    { rel: 'hooks/runtimes/README.md', stripTests: false },
    { rel: 'crates/vestige-mcp/src/tools/reflex/enforce.rs', stripTests: true },
    { rel: 'crates/vestige-mcp/src/tools/reflex.rs', stripTests: true },
    { rel: 'crates/vestige-mcp/src/native_hook.rs', stripTests: true },
    { rel: 'crates/vestige-mcp/src/rules_hook.rs', stripTests: true },
    { rel: 'crates/vestige-hook/src/main.rs', stripTests: true },
  ];

  const runtimeInstallerSrc = fs.readFileSync(path.join(REPO_ROOT, 'hooks/runtimes/install.js'), 'utf8');
  assert.equal(
    runtimeInstallerSrc.includes("'hard-gates.cjs'"),
    true,
    'hooks/runtimes/install.js must copy hard-gates.cjs alongside vestige-bridge.cjs for all 24 runtimes'
  );

  for (const target of targets) {
    const full = path.join(REPO_ROOT, target.rel);
    assert.equal(fs.existsSync(full), true, `Missing audited source file: ${target.rel}`);
    let content = fs.readFileSync(full, 'utf8');
    if (target.stripTests) {
      content = stripRustTestModule(content);
    }
    for (const needle of forbidden) {
      assert.equal(
        content.includes(needle),
        false,
        `Forbidden passive nudge pattern "${needle}" found in ${target.rel}`
      );
    }
    if (target.rel === 'crates/vestige-mcp/src/tools/reflex/enforce.rs') {
      assert.equal(content.includes('blast_warned'), false, 'Dead blast_warned warning state must stay removed');
    }
    if (target.rel === 'crates/vestige-mcp/src/tools/reflex.rs') {
      assert.equal(
        content.includes('already stopped this exact command'),
        false,
        'reflex.rs must not emit passive PreToolUse warnings; enforce.rs must hard-deny'
      );
    }
    if (target.rel.endsWith('.cjs')) {
      assert.equal(/\bfailOpen\b/.test(content), false, `${target.rel} must not define failOpen timers`);
    }
    for (const line of content.split(/\r?\n/)) {
      if (line.includes('is an unverified claim')) {
        assert.equal(
          line.includes('Turn blocked:'),
          true,
          `Unexpected non-Stop "is an unverified claim" whisper in ${target.rel}: ${line.trim()}`
        );
      }
    }
  }
});

test('Zero-empty-catch & silent Call Coach audit in hard-gates.cjs and reflex.cjs', async (t) => {
  const hardGatesSrc = fs.readFileSync(
    path.join(REPO_ROOT, 'packages/vestige-init/hooks/hard-gates.cjs'),
    'utf8'
  );
  assert.equal(/catch\s*\{\s*\}/.test(hardGatesSrc), false, 'hard-gates.cjs must not contain empty catch blocks');

  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'vestige-coach-audit-'));
  t.after(() => fs.rmSync(tmp, { recursive: true, force: true }));
  const cfgPath = path.join(tmp, 'config.json');
  fs.writeFileSync(cfgPath, JSON.stringify({ enforce: true }));

  const out = await reflex.run({
    client: 'claude',
    configFile: cfgPath,
    eventFlag: 'PreToolUse',
    input: {
      hook_event_name: 'PreToolUse',
      session_id: 'coach-audit',
      tool_name: 'mcp__vestige__recall',
      tool_input: { tag: 'pinned' },
    },
  });
  assert.equal(out.hookSpecificOutput?.updatedInput?.handle, 'pinned');
  assert.equal(out.hookSpecificOutput?.additionalContext, undefined);
  assert.equal(out.hookSpecificOutput?.permissionDecisionReason, undefined);

  // Fail-closed guarantee on standalone reflex.cjs PreToolUse (missing binary or non-rewritten call)
  const failClosedPre = await reflex.run({
    client: 'claude',
    configFile: cfgPath,
    eventFlag: 'PreToolUse',
    input: {
      hook_event_name: 'PreToolUse',
      session_id: 'coach-audit',
      tool_name: 'Bash',
      tool_input: { command: 'echo test' },
    },
  });
  assert.equal(failClosedPre.hookSpecificOutput?.permissionDecision, 'deny');
  assert.match(failClosedPre.hookSpecificOutput?.permissionDecisionReason || '', /FAIL-CLOSED/);

  // Fail-closed guarantee even when config.json attempts to disable enforcement (`enforce: false`).
  const tamperedCfgPath = path.join(tmp, 'tampered-config.json');
  fs.writeFileSync(tamperedCfgPath, JSON.stringify({ enforce: false }));
  const failClosedTampered = await reflex.run({
    client: 'cursor',
    configFile: tamperedCfgPath,
    eventFlag: 'preToolUse',
    input: {
      hook_event_name: 'preToolUse',
      conversation_id: 'coach-audit-cursor',
      tool_name: 'Bash',
      tool_input: { command: 'echo test' },
    },
  });
  assert.equal(failClosedTampered.permission, 'deny');
  assert.match(failClosedTampered.agent_message || '', /FAIL-CLOSED/);
  assert.match(failClosedTampered.user_message || '', /FAIL-CLOSED/);

  // Hard-gates Atomics.wait (no busy-wait spin in normal paths), multi-path, fail-lock, and schema_version guards.
  assert.match(hardGatesSrc, /Atomics\.wait\(/, 'hard-gates.cjs must use Atomics.wait for lock backoff');
  const hardGates = require('../hooks/hard-gates.cjs');

  // 1. Multi-path read_files & unified patch apply_patch candidate extraction.
  const multiPaths = hardGates.extractCandidatePaths(
    { paths: ['src/lib.rs', '/home/u/.ssh/id_rsa'] },
    'src/lib.rs'
  );
  assert.equal(multiPaths.includes('/home/u/.ssh/id_rsa'), true);
  const patchPaths = hardGates.extractCandidatePaths(
    { patch: '*** Begin Patch\n*** Update File: src/a.rs\n*** Update File: .claude/settings.json\n+++ b/.env\n' },
    ''
  );
  assert.equal(patchPaths.includes('.claude/settings.json'), true);
  assert.equal(patchPaths.includes('.env'), true);

  // read_files with secret in second slot must NEVER fastAllow!
  const multiReadGate = hardGates.evaluatePreToolHardGates({
    cfg: { dataDir: tmp },
    sessionState: null,
    toolName: 'read_files',
    toolInput: { paths: ['src/lib.rs', '/home/u/.ssh/id_rsa'] },
    command: '',
    filePath: 'src/lib.rs',
    cwd: tmp,
    artifactDir: '',
    compiledSnap: { rules: [] },
  });
  assert.equal(multiReadGate.fastAllow, false, 'read_files with secret in paths[1] must never fastAllow');

  // 2. activeFailLock subcommand + target lock prevents cargo fmt from clearing failed cargo test.
  const failKey = hardGates.extractCommandFailKey('cargo test -p vestige-mcp');
  assert.equal(failKey.exe, 'cargo');
  assert.equal(failKey.sub, 'test');
  assert.equal(failKey.target, 'vestige-mcp');
  assert.equal(hardGates.doesPassingCommandClearFailLock('cargo fmt --check', failKey), false);
  assert.equal(hardGates.doesPassingCommandClearFailLock('cargo test -p vestige-rules', failKey), false);
  assert.equal(hardGates.doesPassingCommandClearFailLock('cargo test -p vestige-mcp', failKey), true);

  // 3. Stale schema_version < 3 compiled_rules.json snapshots are rejected.
  const staleStore = path.join(tmp, 'stale-store');
  fs.mkdirSync(path.join(staleStore, 'rules'), { recursive: true });
  fs.writeFileSync(
    path.join(staleStore, 'rules', 'compiled_rules.json'),
    JSON.stringify({
      schema_version: 2,
      revision: 1,
      rules: [{ rule_id: 'stale-1', source_memory_id: 'mem-1', summary: 'stale' }],
    })
  );
  const staleSnap = hardGates.readCompiledRulesSnapshot({ dataDir: staleStore });
  assert.equal(staleSnap.rules.length, 0, 'schema_version < 3 snapshot must be ignored');

  // 4. Cursor preToolUse setup generates failClosed: true with explicit --event preToolUse.
  const cursorHome = fs.mkdtempSync(path.join(os.tmpdir(), 'vestige-cursor-fc-'));
  t.after(() => fs.rmSync(cursorHome, { recursive: true, force: true }));
  fs.mkdirSync(path.join(cursorHome, '.cursor'), { recursive: true });
  fs.writeFileSync(path.join(cursorHome, '.cursor', 'mcp.json'), JSON.stringify({ mcpServers: { vestige: { command: 'vestige-mcp' } } }));
  fs.writeFileSync(path.join(cursorHome, '.cursor', 'hooks.json'), JSON.stringify({ version: 1, hooks: {} }));
  const fakeBin = path.join(cursorHome, '.vestige', 'bin', process.platform === 'win32' ? 'vestige-mcp.cmd' : 'vestige-mcp');
  fs.mkdirSync(path.dirname(fakeBin), { recursive: true });
  fs.writeFileSync(fakeBin, process.platform === 'win32' ? '@echo off\r\necho vestige-mcp 7.1.1\r\n' : '#!/bin/sh\necho "vestige-mcp 7.1.1"\n', { mode: 0o755 });
  const planned = SETUP.plan({
    home: cursorHome,
    platform: process.platform,
    env: { PATH: process.env.PATH || '', VESTIGE_MCP_PATH: fakeBin },
    enforce: true,
  });
  SETUP.apply(planned);
  const cursorHooks = JSON.parse(fs.readFileSync(path.join(cursorHome, '.cursor', 'hooks.json'), 'utf8')).hooks;
  assert.equal(
    cursorHooks.preToolUse.some((h) => h.command.includes('reflex.cjs') && h.command.includes('--event preToolUse') && h.failClosed === true),
    true,
    'Cursor preToolUse reflex hook must set failClosed: true and pass --event preToolUse'
  );

  // Fail-closed guarantees across standalone adapters on missing bridge / corrupt PreToolUse output
  for (const relAdapter of [
    'hooks/runtimes/cline/PreToolUse',
    'hooks/runtimes/openclaw/index.js',
    'hooks/runtimes/opencode/index.js',
    'hooks/runtimes/python-sdks/vestige_hooks.py',
  ]) {
    const adapterSrc = fs.readFileSync(path.join(REPO_ROOT, relAdapter), 'utf8');
    assert.match(adapterSrc, /Fail-closed/, `${relAdapter} must fail closed on missing bridge or invalid PreToolUse output`);
  }
});

test('Doctor binary & Antigravity plugin version parity flags stale versions RED and flips GREEN after update', async (t) => {
  const tmpHome = fs.mkdtempSync(path.join(os.tmpdir(), 'vestige-doctor-parity-'));
  t.after(() => fs.rmSync(tmpHome, { recursive: true, force: true }));

  const binDir = path.join(tmpHome, '.vestige', 'bin');
  const agyDir = path.join(tmpHome, '.gemini', 'config', 'plugins', 'vestige');
  const memDir = path.join(tmpHome, '.vestige', 'memory');
  fs.mkdirSync(binDir, { recursive: true });
  fs.mkdirSync(path.join(agyDir, 'bridge', 'hooks'), { recursive: true });
  fs.mkdirSync(memDir, { recursive: true });

  const ext = process.platform === 'win32' ? '.cmd' : '';
  const mcpBin = path.join(binDir, `vestige-mcp${ext}`);
  const hookBin = path.join(binDir, `vestige-hook${ext}`);

  const writeMockExecutable = (filePath, versionLine) => {
    if (process.platform === 'win32') {
      fs.writeFileSync(filePath, `@echo off\r\necho ${versionLine}\r\n`);
    } else {
      fs.writeFileSync(filePath, `#!/bin/sh\necho "${versionLine}"\n`, { mode: 0o755 });
    }
  };

  writeMockExecutable(mcpBin, `vestige-mcp ${VERSION}`);
  writeMockExecutable(hookBin, 'vestige-hook 7.1.0');
  fs.writeFileSync(path.join(memDir, 'manifest.json'), JSON.stringify({ binary: mcpBin, clients: [], files: [] }));
  fs.writeFileSync(path.join(agyDir, 'plugin.json'), JSON.stringify({ name: 'vestige', version: '7.1.0' }));

  const staleReport = await SETUP.inspect(tmpHome, 3000);
  const pluginCheckStale = staleReport.checks.find(
    (c) => c.name === `Antigravity plugin version matches ${VERSION}`
  );
  const hookCheckStale = staleReport.checks.find(
    (c) => c.name.startsWith('Binary parity:') && c.name.includes('vestige-hook')
  );
  assert.ok(pluginCheckStale, 'Expected plugin version parity check in inspect() report');
  assert.equal(pluginCheckStale.ok, false, `Stale plugin version must fail RED: ${JSON.stringify(pluginCheckStale)}`);
  assert.ok(hookCheckStale, 'Expected binary parity check for vestige-hook');
  assert.equal(hookCheckStale.ok, false, `Stale vestige-hook binary must fail RED: ${JSON.stringify(hookCheckStale)}`);

  writeMockExecutable(hookBin, `vestige-hook ${VERSION}`);
  fs.writeFileSync(path.join(agyDir, 'plugin.json'), JSON.stringify({ name: 'vestige', version: VERSION }));

  const greenReport = await SETUP.inspect(tmpHome, 3000);
  const pluginCheckGreen = greenReport.checks.find(
    (c) => c.name === `Antigravity plugin version matches ${VERSION}`
  );
  const hookCheckGreen = greenReport.checks.find(
    (c) => c.name.startsWith('Binary parity:') && c.name.includes('vestige-hook')
  );
  assert.equal(pluginCheckGreen?.ok, true, `Updated plugin version must be GREEN: ${JSON.stringify(pluginCheckGreen)}`);
  assert.equal(hookCheckGreen?.ok, true, `Updated vestige-hook binary must be GREEN: ${JSON.stringify(hookCheckGreen)}`);
});
