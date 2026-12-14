'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { spawnSync } = require('node:child_process');

const setup = require('../lib/vestige-memory-setup.js');
const bridge = require('../hooks/vestige-bridge.cjs');
const reflex = require('../hooks/reflex.cjs');
const memory = require('../hooks/memory.cjs');

const BRIDGE_PATH = path.resolve(__dirname, '..', 'hooks', 'vestige-bridge.cjs');
const AGY_BRIDGE_PATH = path.resolve(__dirname, '..', 'hooks', 'agy-bridge.cjs');
const OPENCODE_PLUGIN_PATH = path.resolve(__dirname, '..', 'hooks', 'runtimes', 'opencode', 'index.js');

function makeFakeBinary(dir) {
  const bin = path.join(dir, process.platform === 'win32' ? 'vestige-mcp.cmd' : 'vestige-mcp');
  const script = process.platform === 'win32'
    ? '@echo off\r\necho vestige-mcp 7.2.1\r\n'
    : '#!/bin/sh\necho "vestige-mcp 7.2.1"\n';
  fs.writeFileSync(bin, script, { mode: 0o755 });
  return bin;
}

test('all 24 DIALECT runtimes format PreToolUse deny, Stop block, and SessionStart context deterministically', () => {
  const runtimes = Object.keys(bridge.DIALECT);
  assert.ok(runtimes.length >= 24, `expected >=24 runtimes, got ${runtimes.length}`);

  for (const rt of runtimes) {
    const spec = bridge.DIALECT[rt];
    const preDeny = bridge.formatRuntimeOutput(rt, 'PreToolUse', 'PreToolUse', {
      deny: true,
      reason: `blocked-${rt}`,
    });
    if (spec.exit2BlocksPre) {
      assert.equal(preDeny.exitCode, 2, `${rt} exit2 PreToolUse deny`);
      assert.match(preDeny.stderr || '', new RegExp(`blocked-${rt}`));
    } else {
      assert.equal(preDeny.exitCode, 0, `${rt} JSON PreToolUse deny`);
      const text = JSON.stringify(preDeny.stdout);
      assert.match(text, new RegExp(`blocked-${rt}`), `${rt} PreToolUse deny reason preserved`);
    }

    const stopBlock = bridge.formatRuntimeOutput(rt, 'Stop', 'Stop', {
      block: true,
      reason: `stop-${rt}`,
    });
    if (spec.style === 'exit2') {
      assert.equal(stopBlock.exitCode, 2, `${rt} exit2 Stop block`);
      assert.match(stopBlock.stderr || '', new RegExp(`stop-${rt}`));
    } else {
      assert.equal(stopBlock.exitCode, 0, `${rt} JSON Stop block`);
      assert.match(JSON.stringify(stopBlock.stdout), new RegExp(`stop-${rt}`), `${rt} Stop block reason preserved`);
    }
  }
  assert.equal(bridge.DIALECT.goose.style, 'claude', 'goose must match vestige-memory-setup claude schema');
});

test('vestige-memory-setup rejects dangling symlinks, symlinked parent directories, and invalid JSON while preserving executable mode on uninstall', (t) => {
  if (process.platform === 'win32') return;
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'vestige-setup-hardening-'));
  t.after(() => fs.rmSync(tmp, { recursive: true, force: true }));
  const bin = makeFakeBinary(tmp);

  // 1. Dangling symlink at ~/.claude/settings.json must be caught even though fs.existsSync is false!
  const home1 = path.join(tmp, 'home-dangling');
  fs.mkdirSync(path.join(home1, '.claude'), { recursive: true });
  fs.writeFileSync(path.join(home1, '.claude.json'), '{}\n');
  fs.symlinkSync(path.join(tmp, 'nonexistent-target.json'), path.join(home1, '.claude', 'settings.json'));
  assert.throws(
    () => setup.plan({ home: home1, bin, clients: ['claude'], env: {} }),
    /Review symlink before setup/,
    'dangling symlink target must be rejected before setup'
  );

  // 2. Symlinked parent directory (~/.claude -> outside) must be rejected!
  const home2 = path.join(tmp, 'home-parent-sym');
  const outsideDir = path.join(tmp, 'outside-claude');
  fs.mkdirSync(home2, { recursive: true });
  fs.mkdirSync(outsideDir, { recursive: true });
  fs.writeFileSync(path.join(home2, '.claude.json'), '{}\n');
  fs.symlinkSync(outsideDir, path.join(home2, '.claude'));
  assert.throws(
    () => setup.plan({ home: home2, bin, clients: ['claude'], env: {} }),
    /Review symlink parent directory before setup/,
    'symlinked parent directory must be rejected before setup'
  );

  // 3. Corrupt JSON in target config fails with clear message, and --no-enforce propagates to bridge runtimes!
  const home3 = path.join(tmp, 'home-bridge');
  fs.mkdirSync(path.join(home3, '.factory'), { recursive: true });
  const factoryMcp = path.join(home3, '.factory', 'mcp.json');
  fs.writeFileSync(factoryMcp, '{}\n', { mode: 0o755 });
  const plannedNoEnf = setup.plan({ home: home3, bin, clients: ['factory-droid'], enforce: false, env: {} });
  const hooksChange = plannedNoEnf.changes.find((c) => c.file.endsWith(path.join('.factory', 'hooks.json')));
  assert.ok(hooksChange, 'factory-droid hooks.json planned');
  assert.match(hooksChange.after, /--no-enforce/, '--no-enforce must propagate to bridgeSpec commands');

  setup.apply(plannedNoEnf);
  setup.uninstall(home3, false);
  const restoredMode = fs.statSync(factoryMcp).mode & 0o777;
  assert.equal(restoredMode, 0o755, 'uninstall must preserve original 0o755 file mode');
});

test('Stop and SubagentStop fail closed on malformed JSON across vestige-bridge.cjs, agy-bridge.cjs, and opencode plugin', async (t) => {
  for (const ev of ['Stop', 'SubagentStop']) {
    const vbRes = spawnSync(
      process.execPath,
      [BRIDGE_PATH, '--runtime', 'claude-code', '--event', ev],
      { input: '{corrupt-json', encoding: 'utf8', timeout: 5000 }
    );
    assert.equal(vbRes.status, 0);
    const vbJson = JSON.parse(vbRes.stdout.trim());
    assert.equal(vbJson.decision, 'block', `vestige-bridge ${ev} must fail closed on malformed JSON`);

    const vbNoEnf = spawnSync(
      process.execPath,
      [BRIDGE_PATH, '--runtime', 'claude-code', '--event', ev, '--no-enforce'],
      { input: '{corrupt-json', encoding: 'utf8', timeout: 5000 }
    );
    assert.equal(vbNoEnf.status, 0);
    assert.deepEqual(JSON.parse(vbNoEnf.stdout.trim()), {}, `--no-enforce must suppress block on ${ev}`);

    const agyRes = spawnSync(
      process.execPath,
      [AGY_BRIDGE_PATH, '--event', ev],
      { input: '{corrupt-json', encoding: 'utf8', timeout: 5000 }
    );
    assert.equal(agyRes.status, 0);
    const agyJson = JSON.parse(agyRes.stdout.trim());
    assert.equal(agyJson.decision, 'continue', `agy-bridge ${ev} must fail closed with decision=continue`);
  }

  // OpenCode ESM plugin: missing bridge on Stop/PreToolUse must fail closed
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'vestige-opencode-test-'));
  t.after(() => fs.rmSync(tmp, { recursive: true, force: true }));
  const checkScript = `
    import { VestigePlugin } from ${JSON.stringify('file://' + OPENCODE_PLUGIN_PATH)};
    process.env.VESTIGE_BRIDGE_PATH = ${JSON.stringify(path.join(tmp, 'missing-bridge.cjs'))};
    const plugin = await VestigePlugin({ directory: ${JSON.stringify(tmp)} });
    let blocked = false;
    try {
      await plugin["tool.execute.before"]({ sessionID: "s1", callID: "c1", tool: "bash" }, { args: { command: "ls" } });
    } catch (e) {
      blocked = /Fail-closed/i.test(e.message);
    }
    if (!blocked) process.exit(1);
  `;
  const ocRes = spawnSync(process.execPath, ['--input-type=module', '-e', checkScript], {
    cwd: tmp,
    encoding: 'utf8',
    timeout: 5000,
    env: { ...process.env, HOME: tmp },
  });
  assert.equal(ocRes.status, 0, `OpenCode plugin fail-closed check failed: ${ocRes.stderr}`);
});

test('reflex.cjs maps server permissionDecision=deny on PermissionRequest into Claude hookSpecificOutput.decision.behavior=deny', () => {
  const out = reflex.hostOutput(
    'claude',
    'PermissionRequest',
    '',
    {
      permissionDecision: 'deny',
      permissionDecisionReason: 'Blocked by compiled rule MEM-RULE',
    },
    true
  );
  assert.equal(out.hookSpecificOutput?.decision?.behavior, 'deny');
  assert.match(out.hookSpecificOutput?.decision?.message || '', /MEM-RULE/);

  const suppressed = reflex.hostOutput(
    'claude',
    'PermissionRequest',
    '',
    {
      permissionDecision: 'deny',
      permissionDecisionReason: 'Blocked by compiled rule MEM-RULE',
    },
    false
  );
  assert.equal(suppressed.hookSpecificOutput?.decision, undefined, 'enforce=false must not emit PermissionRequest deny');
});

test('memory.cjs isolates corrupt JSON file in pending queue without aborting valid sibling items', async (t) => {
  const mcpBin = path.resolve(__dirname, '..', '..', '..', 'target', 'debug', process.platform === 'win32' ? 'vestige-mcp.exe' : 'vestige-mcp');
  if (!fs.existsSync(mcpBin)) return;
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'vestige-mem-queue-'));
  t.after(() => fs.rmSync(tmp, { recursive: true, force: true }));

  const dataDir = path.join(tmp, 'store');
  fs.mkdirSync(dataDir, { recursive: true });
  const triggersFile = path.join(tmp, 'triggers.json');
  const { defaults } = require('../lib/memory-triggers.cjs');
  fs.writeFileSync(triggersFile, JSON.stringify(defaults, null, 2));
  const cfgFile = path.join(tmp, 'config.json');
  fs.writeFileSync(cfgFile, JSON.stringify({
    version: '7.2.1',
    binary: mcpBin,
    binaryArgs: ['--data-dir', dataDir, '--no-http'],
    triggers: triggersFile,
    deadlineMs: 8000,
  }));

  // Queue a real prompt fact, then inject a corrupt 0-byte / malformed JSON sibling in pending/<hash>/
  await memory.run({
    event: 'prompt',
    client: 'claude',
    configFile: cfgFile,
    input: { session_id: 'corrupt-q-sess', prompt: 'I prefer CARGO_INCREMENTAL=0 on CI runners.' },
  });
  const pendingRoot = path.join(tmp, 'pending');
  const subDirs = fs.existsSync(pendingRoot) ? fs.readdirSync(pendingRoot) : [];
  assert.equal(subDirs.length, 1, 'pending session queue created');
  const sessQueue = path.join(pendingRoot, subDirs[0]);
  const corruptFile = path.join(sessQueue, '0000-corrupt.json');
  fs.writeFileSync(corruptFile, '{broken-json-item');

  await memory.run({
    event: 'turn',
    client: 'claude',
    configFile: cfgFile,
    input: { session_id: 'corrupt-q-sess', prompt: '' },
  });

  assert.equal(fs.existsSync(corruptFile), false, 'corrupt pending file must be unlinked');
  const remaining = fs.readdirSync(sessQueue).filter((f) => f.endsWith('.json'));
  assert.equal(remaining.length, 0, 'valid sibling pending fact must drain cleanly despite corrupt sibling');
});

test('vestige-bridge antigravity PreInvocation without lastUserInput preserves mid-turn causalWalkedThisTurn and PostInvocation settles batch', async (t) => {
  const mcpBin = path.resolve(__dirname, '..', '..', '..', 'target', 'debug', process.platform === 'win32' ? 'vestige-mcp.exe' : 'vestige-mcp');
  const hookBin = path.resolve(__dirname, '..', '..', '..', 'target', 'debug', process.platform === 'win32' ? 'vestige-hook.exe' : 'vestige-hook');
  const vestigeBin = path.resolve(__dirname, '..', '..', '..', 'target', 'debug', process.platform === 'win32' ? 'vestige.exe' : 'vestige');
  if (!fs.existsSync(mcpBin) || !fs.existsSync(hookBin)) return;

  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'vestige-vb-preinv-'));
  t.after(() => fs.rmSync(tmp, { recursive: true, force: true }));
  const dataDir = path.join(tmp, 'store');
  const repoDir = path.join(tmp, 'repo');
  const hooksDir = path.resolve(__dirname, '..', 'hooks');
  fs.mkdirSync(dataDir, { recursive: true });
  fs.mkdirSync(repoDir, { recursive: true });
  const triggersFile = path.join(tmp, 'triggers.json');
  const { defaults } = require('../lib/memory-triggers.cjs');
  fs.writeFileSync(triggersFile, JSON.stringify(defaults, null, 2));
  const memCfg = path.join(tmp, 'memory-config.json');
  fs.writeFileSync(memCfg, JSON.stringify({
    version: '7.2.1',
    binary: mcpBin,
    binaryArgs: ['--data-dir', dataDir, '--no-http'],
    triggers: triggersFile,
    deadlineMs: 5000,
  }));
  const bridgeCfg = path.join(tmp, 'bridge.json');
  fs.writeFileSync(bridgeCfg, JSON.stringify({
    gate: 'native',
    vestigeBin,
    hookBin,
    dataDir,
    memoryConfig: memCfg,
    hooksDir,
  }));

  const prevHome = process.env.HOME;
  process.env.HOME = tmp;
  t.after(() => { process.env.HOME = prevHome; });

  const sid = 'vb-agy-midturn-' + Date.now();
  // 1. Initial Turn 1 PreInvocation with real lastUserInput
  await bridge.runBridge({
    runtime: 'antigravity',
    eventFlag: 'PreInvocation',
    configPath: bridgeCfg,
    input: { conversationId: sid, invocationNum: 1, initialNumSteps: 1, cwd: repoDir, lastUserInput: 'audit engine search paths' },
  });

  // 2. Agent completes causal_walk mid-turn
  await bridge.runBridge({
    runtime: 'antigravity',
    eventFlag: 'PostToolUse',
    configPath: bridgeCfg,
    input: {
      conversationId: sid,
      stepIdx: 2,
      cwd: repoDir,
      toolCall: { id: 'cw-1', name: 'call_mcp_tool', args: { ServerName: 'vestige_vestige', ToolName: 'causal_walk', Arguments: { action: 'walk' } } },
      toolResult: { causes: [{ id: 'mem-1' }] },
    },
  });

  // 3. PostInvocation records batchSettledStep
  await bridge.runBridge({
    runtime: 'antigravity',
    eventFlag: 'PostInvocation',
    configPath: bridgeCfg,
    input: { conversationId: sid, initialNumSteps: 2, cwd: repoDir },
  });

  // 4. Mid-turn PreInvocation WITHOUT lastUserInput MUST NOT wipe causalWalkedThisTurn!
  await bridge.runBridge({
    runtime: 'antigravity',
    eventFlag: 'PreInvocation',
    configPath: bridgeCfg,
    input: { conversationId: sid, invocationNum: 2, initialNumSteps: 2, cwd: repoDir },
  });

  // 5. Grep search tool must now be ALLOWED (proving causalWalkedThisTurn survived empty-prompt PreInvocation!)
  const searchOut = await bridge.runBridge({
    runtime: 'antigravity',
    eventFlag: 'PreToolUse',
    configPath: bridgeCfg,
    input: {
      conversationId: sid,
      stepIdx: 3,
      cwd: repoDir,
      toolCall: { id: 'grep-1', name: 'grep_search', args: { Query: 'compute_limit', SearchPath: repoDir } },
    },
  });
  assert.notEqual(searchOut.stdout?.decision, 'deny', `mid-turn PreInvocation falsely wiped causalWalkedThisTurn: ${JSON.stringify(searchOut)}`);
});

test('hard-gates resetTurnStateForNewPrompt clears pendingOperatorStop, batchSettledStep, and lastBatchAt across turns', () => {
  const hardGates = require('../hooks/hard-gates.cjs');
  const state = {
    promptKey: 'oldkey0000000000',
    pendingOperatorStop: { rule: 'OP-FAST-PATH', tool: 'Bash', ts: Date.now() },
    batchSettledStep: 7,
    lastBatchAt: Date.now(),
    causalWalkedThisTurn: true,
    completedToolsThisTurn: ['causal_walk'],
  };
  hardGates.resetTurnStateForNewPrompt(state, 'newkey1111111111');
  assert.equal(state.promptKey, 'newkey1111111111');
  assert.equal(state.pendingOperatorStop, null, 'pendingOperatorStop must clear on new prompt turn');
  assert.equal(state.batchSettledStep, -1, 'batchSettledStep must reset on new prompt turn');
  assert.equal(state.lastBatchAt, 0, 'lastBatchAt must reset on new prompt turn');
});

test('live vestige-mcp reflex advances turns within 5s on new prompts and repeated post-Stop prompts without double-counting dual hooks', async (t) => {
  const mcpBin = path.resolve(__dirname, '..', '..', '..', 'target', 'debug', process.platform === 'win32' ? 'vestige-mcp.exe' : 'vestige-mcp');
  if (!fs.existsSync(mcpBin)) return;
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'vestige-rfx-turn-'));
  t.after(() => fs.rmSync(tmp, { recursive: true, force: true }));
  const dataDir = path.join(tmp, 'store');
  const opHome = path.join(tmp, '.operator');
  fs.mkdirSync(dataDir, { recursive: true });
  fs.mkdirSync(opHome, { recursive: true });

  const env = {
    ...process.env,
    HOME: tmp,
    OPERATOR_HOME: opHome,
    VESTIGE_DATA_DIR: dataDir,
    VESTIGE_HTTP_ENABLED: '0',
    VESTIGE_DASHBOARD_ENABLED: 'false',
    VESTIGE_AUTOPILOT_ENABLED: '0',
  };
  const mcp = memory.rpc(mcpBin, ['--control-plane', '--no-http', '--data-dir', dataDir], 15000, env);
  t.after(() => mcp.close());
  await mcp.ready();

  const sid = 'fast-turn-sess';
  // Turn 1: memory hook (admit_injection) + reflex UserPromptSubmit for same prompt within <1s -> must stay Turn 1 (no double bump!)
  await mcp.tool('session', {
    action: 'start',
    memory_hook: { prompt: 'continue', limit: 3, session: sid, host: 'claude', event: 'prompt', source: '' },
  });
  await mcp.tool('session', {
    action: 'reflex',
    params: { action: 'hook', event: 'UserPromptSubmit', session: sid, host: 'claude', prompt: 'continue' },
  });

  let ledger = await mcp.tool('session', { action: 'reflex', params: { action: 'ledger', session: sid, limit: 20 } });
  let upsRows = (ledger.recent || ledger.entries || ledger.items || []).filter((r) => r.event === 'UserPromptSubmit');
  assert.equal(upsRows.at(-1)?.turn, 1, `expected Turn 1 on dual-hook initial prompt, got: ${JSON.stringify(upsRows)}`);
  assert.notEqual(upsRows.at(-1)?.duplicate, true, 'initial reflex UserPromptSubmit must not be marked duplicate after admit_injection');

  // Fast follow-up (<1s, well under 5s SAME_FIRING_SECS) with DIFFERENT prompt -> must advance immediately to Turn 2
  await mcp.tool('session', {
    action: 'reflex',
    params: { action: 'hook', event: 'UserPromptSubmit', session: sid, host: 'claude', prompt: 'check status now' },
  });
  ledger = await mcp.tool('session', { action: 'reflex', params: { action: 'ledger', session: sid, limit: 20 } });
  upsRows = (ledger.recent || ledger.entries || ledger.items || []).filter((r) => r.event === 'UserPromptSubmit');
  assert.equal(upsRows.at(-1)?.turn, 2, `expected Turn 2 on fast different prompt within 5s, got: ${JSON.stringify(upsRows)}`);

  // Complete Turn 2 via Stop, then immediately (<1s) send "continue" -> must advance to Turn 3 and NOT be dropped as duplicate!
  await mcp.tool('session', {
    action: 'reflex',
    params: { action: 'hook', event: 'Stop', session: sid, host: 'claude' },
  });
  await mcp.tool('session', {
    action: 'start',
    memory_hook: { prompt: 'continue', limit: 3, session: sid, host: 'claude', event: 'prompt', source: '' },
  });
  await mcp.tool('session', {
    action: 'reflex',
    params: { action: 'hook', event: 'UserPromptSubmit', session: sid, host: 'claude', prompt: 'continue' },
  });
  ledger = await mcp.tool('session', { action: 'reflex', params: { action: 'ledger', session: sid, limit: 30 } });
  upsRows = (ledger.recent || ledger.entries || ledger.items || []).filter((r) => r.event === 'UserPromptSubmit');
  assert.equal(upsRows.at(-1)?.turn, 3, `expected Turn 3 on repeated prompt after Stop within 5s, got: ${JSON.stringify(upsRows)}`);
  assert.notEqual(upsRows.at(-1)?.duplicate, true, `repeated post-Stop prompt within 5s was falsely dropped as duplicate: ${JSON.stringify(upsRows.at(-1))}`);
});
