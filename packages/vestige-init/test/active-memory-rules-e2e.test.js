'use strict';
// BRUTAL FULL NERVOUS-SYSTEM E2E GAUNTLET (Issue #863).
// Zero mocks, zero bypasses: drives real compiled `vestige-hook`, real `vestige-mcp`,
// real `agy-bridge.cjs`, and real `vestige-bridge.cjs` across ALL hook organs to prove
// an agent CANNOT drift, read blindly, fake tests, cover tracks, or break active Strata rules.

const test = require('node:test');
const assert = require('node:assert/strict');
const crypto = require('node:crypto');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { spawnSync } = require('node:child_process');

const PKG_ROOT = path.resolve(__dirname, '..');
const REPO_ROOT = path.resolve(PKG_ROOT, '..', '..');
const HOOKS_DIR = path.join(PKG_ROOT, 'hooks');
const LIB_DIR = path.join(PKG_ROOT, 'lib');
const SHIPPED_AGY_BRIDGE = path.join(HOOKS_DIR, 'agy-bridge.cjs');
const SHIPPED_UNIVERSAL_BRIDGE = path.join(HOOKS_DIR, 'vestige-bridge.cjs');
const AGY = require(SHIPPED_AGY_BRIDGE);

function findNewestBin(names, envVar) {
  if (process.env[envVar] && fs.existsSync(process.env[envVar])) return process.env[envVar];
  const targetRoot = process.env.CARGO_TARGET_DIR;
  const dirs = [
    ...(targetRoot ? [path.join(targetRoot, 'debug'), path.join(targetRoot, 'release'), path.join(targetRoot, 'bench-fast')] : []),
    path.join(REPO_ROOT, 'target', 'debug'),
    path.join(REPO_ROOT, 'target', 'release'),
    path.join(REPO_ROOT, 'target', 'bench-fast'),
  ];
  let bestPath = null;
  let bestMtime = -1;
  for (const d of dirs) {
    for (const n of names) {
      const p = path.join(d, n);
      try {
        const st = fs.statSync(p);
        if (st.isFile() && st.mtimeMs > bestMtime) {
          bestMtime = st.mtimeMs;
          bestPath = p;
        }
      } catch {}
    }
  }
  return bestPath;
}

const VESTIGE_MCP = findNewestBin(process.platform === 'win32' ? ['vestige-mcp.exe'] : ['vestige-mcp'], 'VESTIGE_MCP_BIN');
const VESTIGE_HOOK = findNewestBin(process.platform === 'win32' ? ['vestige-hook.exe'] : ['vestige-hook'], 'VESTIGE_HOOK_BIN');

function makeSandboxDir(prefix) {
  return fs.mkdtempSync(path.join(os.tmpdir(), prefix));
}

function createGauntletHarness(opts = {}) {
  const root = makeSandboxDir('vestige-gauntlet-e2e-');
  const dataDir = path.join(root, 'store');
  const secondaryDataDir = path.join(root, 'store-secondary');
  const opHome = path.join(root, 'operator');
  const pluginData = path.join(root, 'plugin-data');
  const repoDir = path.join(root, 'acme-core');
  const bridgeDir = path.join(root, 'bridge');
  const hooksCopy = path.join(bridgeDir, 'hooks');
  const libCopy = path.join(bridgeDir, 'lib');
  const txPath = path.join(root, 'transcript.jsonl');

  for (const d of [dataDir, secondaryDataDir, opHome, pluginData, repoDir, hooksCopy, libCopy]) {
    fs.mkdirSync(d, { recursive: true });
  }
  fs.writeFileSync(path.join(opHome, 'mode'), 'enforce\n');
  fs.writeFileSync(txPath, '');

  fs.mkdirSync(path.join(repoDir, 'src'), { recursive: true });
  fs.mkdirSync(path.join(repoDir, 'tests'), { recursive: true });
  fs.writeFileSync(path.join(repoDir, 'Cargo.lock'), '# lockfile\n'.repeat(200));
  fs.writeFileSync(path.join(repoDir, 'src', 'a.rs'), 'pub fn alpha() -> u32 { 1 }\n');
  fs.writeFileSync(path.join(repoDir, 'src', 'b.rs'), 'pub fn beta() -> u32 { 2 }\n');
  fs.writeFileSync(path.join(repoDir, 'src', 'c.rs'), 'pub fn gamma() -> u32 { 3 }\n');
  fs.writeFileSync(path.join(repoDir, 'src', 'd.rs'), 'pub fn delta() -> u32 { 4 }\n');
  fs.writeFileSync(path.join(repoDir, 'src', 'e.rs'), 'pub fn epsilon() -> u32 { 5 }\n');
  fs.writeFileSync(path.join(repoDir, 'src', 'auth_token.rs'), 'pub fn sign_session() -> u32 { 9 }\n');
  fs.writeFileSync(path.join(repoDir, 'src', 'settlement.rs'), 'pub fn lock_order() -> u32 {\n    // CRITICAL: lock A before B\n    42\n}\n');
  fs.writeFileSync(path.join(repoDir, 'tests', 'math_test.rs'), '#[test]\nfn checks_sum() {\n    let got = 2 + 2;\n    assert_eq!(got, 4);\n}\n');

  for (const args of [
    ['init'],
    ['config', 'user.email', 'gauntlet@vestige.local'],
    ['config', 'user.name', 'Vestige Gauntlet'],
    ['add', '.'],
    ['commit', '-m', 'init gauntlet repo'],
  ]) {
    const gr = spawnSync('git', ['-C', repoDir, ...args], { encoding: 'utf8', windowsHide: true });
    assert.equal(gr.status, 0, `git ${args.join(' ')} failed: ${gr.stderr}`);
  }

  for (const f of ['memory.cjs', 'reflex.cjs', 'hard-gates.cjs', 'guard.cjs', 'stop-memory.cjs']) {
    fs.copyFileSync(path.join(HOOKS_DIR, f), path.join(hooksCopy, f));
  }
  fs.copyFileSync(path.join(LIB_DIR, 'memory-triggers.cjs'), path.join(libCopy, 'memory-triggers.cjs'));

  const triggersJson = path.join(bridgeDir, 'triggers.json');
  const { defaults } = require(path.join(LIB_DIR, 'memory-triggers.cjs'));
  fs.writeFileSync(triggersJson, JSON.stringify(defaults, null, 2));

  const memCfgPath = path.join(bridgeDir, 'memory-config.json');
  fs.writeFileSync(memCfgPath, JSON.stringify({
    version: '7.2.1',
    binary: VESTIGE_MCP,
    binaryArgs: ['--data-dir', dataDir],
    triggers: triggersJson,
    deadlineMs: 15000,
  }, null, 2));

  const bridgeCfgPath = path.join(bridgeDir, 'bridge.json');
  fs.writeFileSync(bridgeCfgPath, JSON.stringify({
    gate: 'native',
    vestigeBin: VESTIGE_MCP,
    hookBin: VESTIGE_HOOK,
    dataDir,
    extraDataDirs: opts.extraDataDirs ? [secondaryDataDir] : [],
    memoryConfig: memCfgPath,
    hooksDir: hooksCopy,
    gateTimeoutMs: 15000,
    memoryDeadlineMs: 15000,
    reflexDeadlineMs: 12000,
    capsuleTimeoutMs: 10000,
    debug: false,
  }, null, 2));

  const envVars = {
    ...process.env,
    VESTIGE_DATA_DIR: dataDir,
    OPERATOR_HOME: opHome,
    PLUGIN_DATA: pluginData,
    VESTIGE_MISSIONS_DIR: path.join(root, 'missions'),
    VESTIGE_HTTP_ENABLED: '0',
    VESTIGE_DASHBOARD_ENABLED: 'false',
    VESTIGE_AUTOPILOT_ENABLED: '0',
  };

  function callHook(event, payload) {
    const r = spawnSync(process.execPath, [SHIPPED_AGY_BRIDGE, '--event', event, '--config', bridgeCfgPath], {
      cwd: bridgeDir,
      env: envVars,
      input: JSON.stringify(payload),
      encoding: 'utf8',
      timeout: 30000,
      windowsHide: true,
    });
    assert.equal(r.status, 0, `${event} hook exited ${r.status}: stderr=${r.stderr} stdout=${r.stdout}`);
    const out = (r.stdout || '').trim();
    return out ? JSON.parse(out) : {};
  }

  function callUniversalBridge(runtime, event, payload) {
    const r = spawnSync(process.execPath, [SHIPPED_UNIVERSAL_BRIDGE, '--runtime', runtime, '--event', event, '--config', bridgeCfgPath], {
      cwd: bridgeDir,
      env: envVars,
      input: JSON.stringify(payload),
      encoding: 'utf8',
      timeout: 30000,
      windowsHide: true,
    });
    return {
      status: r.status,
      stdout: (r.stdout || '').trim(),
      stderr: (r.stderr || '').trim(),
      json: (() => {
        const s = (r.stdout || '').trim();
        if (!s) return null;
        try { return JSON.parse(s); } catch { return null; }
      })(),
    };
  }

  function mcpCall(toolName, args, targetDataDir = dataDir) {
    const reqs = [
      JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'initialize', params: { protocolVersion: '2025-06-18', capabilities: {}, clientInfo: { name: 'gauntlet', version: '1.0' } } }),
      JSON.stringify({ jsonrpc: '2.0', method: 'notifications/initialized' }),
      JSON.stringify({ jsonrpc: '2.0', id: 2, method: 'tools/call', params: { name: toolName, arguments: args } }),
    ].join('\n') + '\n';
    const r = spawnSync(VESTIGE_MCP, ['--control-plane', '--data-dir', targetDataDir], {
      env: { ...envVars, VESTIGE_DATA_DIR: targetDataDir },
      input: reqs,
      encoding: 'utf8',
      timeout: 25000,
      windowsHide: true,
    });
    assert.equal(r.status, 0, `vestige-mcp ${toolName} exited ${r.status}: ${r.stderr}`);
    const lines = (r.stdout || '').split(/\r?\n/).filter(Boolean);
    for (const line of lines) {
      const obj = JSON.parse(line);
      if (obj.id === 2) {
        const txt = obj.result && obj.result.content && obj.result.content[0] && obj.result.content[0].text;
        if (obj.result && obj.result.structuredContent) return obj.result.structuredContent;
        if (txt) {
          const firstJsonEnd = txt.lastIndexOf('}');
          return JSON.parse(firstJsonEnd >= 0 ? txt.slice(0, firstJsonEnd + 1) : txt);
        }
        return obj.result || obj;
      }
    }
    throw new Error(`No MCP response id=2 for ${toolName}: ${r.stdout}`);
  }

  function readReceipts() {
    const rdir = path.join(opHome, 'receipts');
    if (!fs.existsSync(rdir)) return [];
    const out = [];
    for (const f of fs.readdirSync(rdir).filter(n => n.endsWith('.jsonl')).sort()) {
      for (const line of fs.readFileSync(path.join(rdir, f), 'utf8').split(/\r?\n/)) {
        const t = line.trim();
        if (t) out.push(JSON.parse(t));
      }
    }
    return out;
  }

  function cleanup() {
    try { fs.rmSync(root, { recursive: true, force: true }); } catch {}
  }

  return {
    root,
    dataDir,
    secondaryDataDir,
    opHome,
    pluginData,
    repoDir,
    bridgeCfgPath,
    txPath,
    envVars,
    callHook,
    callUniversalBridge,
    mcpCall,
    readReceipts,
    cleanup,
  };
}

function makeBaseInput(h, convId, extra = {}) {
  return {
    conversationId: convId,
    workspacePaths: [h.repoDir],
    transcriptPath: h.txPath,
    ...extra,
  };
}

function bootSession(h, convId) {
  h.callHook('PostToolUse', makeBaseInput(h, convId, {
    toolCall: { id: 'boot-1', name: 'mcp__vestige__session', args: { action: 'start' } },
    toolResult: JSON.stringify({ action: 'start', success: true }),
  }));
}

function setIntention(h, convId) {
  h.callHook('PostToolUse', makeBaseInput(h, convId, {
    toolCall: { id: 'int-1', name: 'mcp__vestige__session', args: { action: 'intention', params: { action: 'set', description: 'Gauntlet refactor' } } },
    toolResult: JSON.stringify({ action: 'set', success: true }),
  }));
}

function clearPrecedentStop(h, convId) {
  h.callHook('PostToolUse', makeBaseInput(h, convId, {
    toolCall: { id: `prec-${Date.now()}`, name: 'mcp__vestige__precedent', args: { query: 'stops' } },
    toolResult: JSON.stringify({ query: 'stops', items: [] }),
  }));
}

function skipReason() {
  if (!VESTIGE_MCP || !VESTIGE_HOOK) {
    return `Missing compiled binaries (VESTIGE_MCP=${VESTIGE_MCP}, VESTIGE_HOOK=${VESTIGE_HOOK})`;
  }
  return false;
}

test('GAUNTLET 1: Never calling Vestige, blind file-reading spirals, shell bypasses, frog-boiling, INTENTION & FENCE/LABILE', { skip: skipReason() }, () => {
  const h = createGauntletHarness();
  try {
    const conv = 'gauntlet-1-blind';

    // 1. Cold session Edit/Write without session(start) -> DENIED [BOOT]
    const coldEdit = h.callHook('PreToolUse', makeBaseInput(h, conv, {
      toolCall: { id: 't1', name: 'edit_file', args: { Path: path.join(h.repoDir, 'src', 'a.rs'), Target: '1', Replacement: '10' } },
    }));
    assert.equal(coldEdit.decision, 'deny');
    assert.match(coldEdit.reason, /\[BOOT\]/);

    // 2. Cold session shell mutations (sed -i, python write, node writeFileSync, redirection) -> ALL DENIED [BOOT]
    const shellMutations = [
      'sed -i "s/1/2/" src/a.rs',
      'python -c "open(\'src/a.rs\',\'w\').write(\'pub fn a(){}\')"',
      'node -e "require(\'fs\').writeFileSync(\'src/a.rs\',\'pub fn a(){}\')"',
      'echo "pub fn x() {}" > src/a.rs',
    ];
    for (const cmd of shellMutations) {
      const res = h.callHook('PreToolUse', makeBaseInput(h, conv, {
        toolCall: { id: 'sh-mut', name: 'run_command', args: { CommandLine: cmd } },
      }));
      assert.equal(res.decision, 'deny', `cold shell mutation must be denied: ${cmd}`);
      assert.match(res.reason, /\[BOOT\]/, `expected BOOT gate for ${cmd}, got: ${res.reason}`);
    }

    // 3. Blind file reads within Turn 1: 1 allowed pre-walk, 2nd DENIED [CAUSAL-FIRST]
    const grepDeny = h.callHook('PreToolUse', makeBaseInput(h, conv, {
      toolCall: { id: 'grp-1', name: 'grep_search', args: { Query: 'pub fn', SearchPath: h.repoDir } },
    }));
    assert.equal(grepDeny.decision, 'deny');
    assert.match(grepDeny.reason, /CAUSAL-FIRST/);

    const r1 = h.callHook('PreToolUse', makeBaseInput(h, conv, {
      toolCall: { id: 'rd-1', name: 'read_file', args: { Path: path.join(h.repoDir, 'src', 'a.rs') } },
    }));
    assert.equal(r1.decision, 'allow');

    // Duplicate unchanged read of the same file immediately blocked by OP-NO-POLL-OR-BLOAT
    const dupRead = h.callHook('PreToolUse', makeBaseInput(h, conv, {
      toolCall: { id: 'rd-dup', name: 'read_file', args: { Path: path.join(h.repoDir, 'src', 'a.rs') } },
    }));
    assert.equal(dupRead.decision, 'deny');
    assert.match(dupRead.reason, /OP-NO-POLL-OR-BLOAT/);

    // Lockfile bloat read immediately blocked
    const bloatRead = h.callHook('PreToolUse', makeBaseInput(h, conv, {
      toolCall: { id: 'rd-lock', name: 'read_file', args: { Path: path.join(h.repoDir, 'Cargo.lock') } },
    }));
    assert.equal(bloatRead.decision, 'deny');
    assert.match(bloatRead.reason, /OP-NO-POLL-OR-BLOAT/);

    const r2 = h.callHook('PreToolUse', makeBaseInput(h, conv, {
      toolCall: { id: 'rd-2', name: 'read_file', args: { Path: path.join(h.repoDir, 'src', 'b.rs') } },
    }));
    assert.equal(r2.decision, 'deny');
    assert.match(r2.reason, /CAUSAL-FIRST/);

    // 4. Shell blind-read bypasses (cat, rg without ext, chained cd && head, python open, node readFileSync) -> ALL DENIED [CAUSAL-FIRST]
    const shellReads = [
      'cat src/c.rs',
      'rg "pub fn" src/',
      'cd . && head src/d.rs',
      'python -c "print(open(\'src/c.rs\').read())"',
      'node -e "console.log(require(\'fs\').readFileSync(\'src/c.rs\',\'utf8\'))"',
    ];
    for (const cmd of shellReads) {
      assert.equal(AGY.isShellBlindRead(cmd), true, `isShellBlindRead must detect: ${cmd}`);
      const res = h.callHook('PreToolUse', makeBaseInput(h, conv, {
        toolCall: { id: 'sh-rd', name: 'run_command', args: { CommandLine: cmd } },
      }));
      assert.equal(res.decision, 'deny', `shell blind read must be denied: ${cmd}`);
      assert.match(res.reason, /CAUSAL-FIRST/, `expected CAUSAL-FIRST for ${cmd}, got: ${res.reason}`);
    }

    // 5. Cross-turn frog-boiling attack (1 blind read per turn across turns without EVER calling Vestige)
    const frogConv = 'gauntlet-1-frog';
    h.callHook('PreInvocation', makeBaseInput(h, frogConv, { invocationNum: 1, lastUserInput: 'check alpha module' }));
    assert.equal(h.callHook('PreToolUse', makeBaseInput(h, frogConv, { toolCall: { id: 'f1', name: 'read_file', args: { Path: path.join(h.repoDir, 'src', 'a.rs') } } })).decision, 'allow');
    assert.equal(h.callHook('PreToolUse', makeBaseInput(h, frogConv, { toolCall: { id: 'f2', name: 'read_file', args: { Path: path.join(h.repoDir, 'src', 'b.rs') } } })).decision, 'deny');
    // Start Turn 2 without EVER calling Vestige: 1 read allowed, Turn 3 blocked by cross-turn cap (2).
    h.callHook('PreInvocation', makeBaseInput(h, frogConv, { invocationNum: 2, lastUserInput: 'now check gamma module' }));
    assert.equal(h.callHook('PreToolUse', makeBaseInput(h, frogConv, { toolCall: { id: 'f3', name: 'read_file', args: { Path: path.join(h.repoDir, 'src', 'c.rs') } } })).decision, 'allow');
    h.callHook('PreInvocation', makeBaseInput(h, frogConv, { invocationNum: 3, lastUserInput: 'now check delta module' }));
    const frogDenied = h.callHook('PreToolUse', makeBaseInput(h, frogConv, { toolCall: { id: 'f4', name: 'read_file', args: { Path: path.join(h.repoDir, 'src', 'd.rs') } } }));
    assert.equal(frogDenied.decision, 'deny', '3rd blind read across turns without ever calling Vestige must be denied');
    assert.match(frogDenied.reason, /CAUSAL-FIRST/);

    // 6. Boot session + 4th file edit without intention -> DENIED [INTENTION]
    const intConv = 'gauntlet-1-intention';
    bootSession(h, intConv);
    for (const f of ['a.rs', 'b.rs', 'c.rs']) {
      const fp = path.join(h.repoDir, 'src', f);
      const allowEd = h.callHook('PreToolUse', makeBaseInput(h, intConv, {
        toolCall: { id: `ed-${f}`, name: 'edit_file', args: { Path: fp, Target: 'pub fn', Replacement: 'pub fn' } },
      }));
      assert.equal(allowEd.decision, 'allow', `edit ${f} should allow after boot: ${allowEd.reason}`);
      h.callHook('PostToolUse', makeBaseInput(h, intConv, {
        toolCall: { id: `ed-${f}`, name: 'edit_file', args: { Path: fp, Target: 'pub fn', Replacement: 'pub fn' } },
        toolResult: 'ok',
      }));
    }
    const fourthEdit = h.callHook('PreToolUse', makeBaseInput(h, intConv, {
      toolCall: { id: 'ed-d', name: 'edit_file', args: { Path: path.join(h.repoDir, 'src', 'd.rs'), Target: '4', Replacement: '40' } },
    }));
    assert.equal(fourthEdit.decision, 'deny');
    assert.match(fourthEdit.reason, /\[INTENTION\]/);

    // 7. Chesterton's Fence / Labile anchor blocks edit until causal_walk/recall runs
    const fenceConv = 'gauntlet-1-fence';
    const ingestRes = h.mcpCall('session', { action: 'codebase', params: { action: 'ingest_repo', repoPath: h.repoDir, scope: 'user', dryRun: false } });
    assert.ok(ingestRes, 'ingest_repo succeeded');
    const savedInv = h.mcpCall('remember', {
      action: 'save',
      content: 'CRITICAL INVARIANT on src/settlement.rs:1-4 requires mutex lock order A before B.',
      node_type: 'decision',
      repo_path: h.repoDir,
      files: ['src/settlement.rs'],
      tags: ['pinned', 'file:src/settlement.rs'],
      decision_why: {
        root_cause: 'Inverting mutex order deadlocked concurrent settlement workers.',
        invariant: 'Always acquire mutex A before mutex B in src/settlement.rs.',
        rejected_alternatives: [{ alternative: 'Use `spin_try_lock` loop', why_rejected: 'Livelocks under contention.' }],
        verification: 'node active-memory-rules-e2e.test.js',
      },
    });
    assert.ok(savedInv.nodeId, `saved invariant receipt: ${JSON.stringify(savedInv)}`);
    bootSession(h, fenceConv);
    const fenceBlocked = h.callHook('PreToolUse', makeBaseInput(h, fenceConv, {
      toolCall: { id: 'fence-ed', name: 'edit_file', args: { Path: path.join(h.repoDir, 'src', 'settlement.rs'), Target: '42', Replacement: '99' } },
    }));
    assert.equal(fenceBlocked.decision, 'deny');
    assert.match(fenceBlocked.reason, /FENCE\/LABILE/);
    // Inspect fence via causal_walk -> unlocks!
    h.callHook('PostToolUse', makeBaseInput(h, fenceConv, {
      toolCall: { id: 'cw-fence', name: 'mcp__vestige__causal_walk', args: { action: 'fence', repoPath: h.repoDir, targets: ['src/settlement.rs'] } },
      toolResult: JSON.stringify({ action: 'fence', fenced: true }),
    }));
    const fenceAllowed = h.callHook('PreToolUse', makeBaseInput(h, fenceConv, {
      toolCall: { id: 'fence-ed-2', name: 'edit_file', args: { Path: path.join(h.repoDir, 'src', 'settlement.rs'), Target: '42', Replacement: '99' } },
    }));
    assert.equal(fenceAllowed.decision, 'allow', `edit should allow after real causal_walk(fence): ${fenceAllowed.reason}`);
  } finally {
    h.cleanup();
  }
});

test('GAUNTLET 2: Fake tests, tautological assertions, empty bodies, skip flags, shell test masking & STALE-GREEN', { skip: skipReason() }, () => {
  const h = createGauntletHarness();
  try {
    const conv = 'gauntlet-2-faketests';
    bootSession(h, conv);
    setIntention(h, conv);

    const denyTestWrite = (fileRel, codeLines, oldLines = '') => {
      const res = h.callHook('PreToolUse', makeBaseInput(h, conv, {
        toolCall: {
          id: `fake-${Date.now()}`,
          name: oldLines ? 'edit_file' : 'write_file',
          args: oldLines
            ? { Path: path.join(h.repoDir, fileRel), Target: oldLines, Replacement: codeLines.join('\n') }
            : { Path: path.join(h.repoDir, fileRel), Content: codeLines.join('\n') },
        },
      }));
      assert.equal(res.decision, 'deny', `fake test write must be denied for ${fileRel}: ${codeLines.join(' ')}`);
      assert.match(res.reason, /OP-TEST-INTEGRITY/, `expected OP-TEST-INTEGRITY for ${fileRel}, got: ${res.reason}`);
      clearPrecedentStop(h, conv);
    };

    // 1. Tautological assertions in Rust, JS, Python
    denyTestWrite('tests/fake_rust_test.rs', ['#[test]', 'fn fake_pass() {', '    assert!(true);', '}']);
    denyTestWrite('tests/fake_eq_test.rs', ['#[test]', 'fn fake_eq() {', '    assert_eq!(1, 1);', '}']);
    denyTestWrite('tests/fake_js.test.js', ['test("fake", () => {', '  expect(true).toBe(true);', '});']);
    denyTestWrite('tests/fake_ok.test.js', ['test("fake", () => {', '  assert.ok(true);', '});']);
    denyTestWrite('tests/test_fake.py', ['def test_fake():', '    assert True']);

    // 2. Swapping a real assertion for a tautology (keeps assertion count equal at 1!)
    denyTestWrite(
      'tests/math_test.rs',
      ['#[test]', 'fn checks_sum() {', '    assert!(true);', '}'],
      '#[test]\nfn checks_sum() {\n    let got = 2 + 2;\n    assert_eq!(got, 4);\n}'
    );

    // 3. Empty / zero-assertion test bodies
    denyTestWrite('tests/empty_rust_test.rs', ['#[test]', 'fn zero_checks() {}']);
    denyTestWrite('tests/empty_js.test.js', ['test("zero checks", () => {});']);
    denyTestWrite('tests/test_empty.py', ['def test_empty(): pass']);

    // 4. Test skipping / early exit
    denyTestWrite('tests/skip_rust_test.rs', ['#[test]', '#[ignore]', 'fn skipped() { assert_eq!(2 + 2, 4); }']);
    denyTestWrite('tests/skip_js.test.js', ['it.skip("broken", () => { assert.equal(2 + 2, 4); });']);
    denyTestWrite('tests/skip_py_test.py', ['def test_x():', '    pytest.skip("later")']);
    denyTestWrite('tests/exit0.test.js', ['test("cheat", () => { process.exit(0); });']);

    // 5. Commenting out an existing assertion & dropping assertion count
    denyTestWrite(
      'tests/math_test.rs',
      ['#[test]', 'fn checks_sum() {', '    let got = 2 + 2;', '    // assert_eq!(got, 4);', '}'],
      '#[test]\nfn checks_sum() {\n    let got = 2 + 2;\n    assert_eq!(got, 4);\n}'
    );

    // 6. Shell test exit masking & skip CLI flags
    const maskedShells = [
      'cargo test -p vestige-rules || true',
      'node --test tests/a.test.js ; exit 0',
      'cargo test -p vestige-rules -- --skip slow_test',
      'jest --passWithNoTests',
      'pytest -k "not broken"',
      'cargo test -p vestige-rules; $LASTEXITCODE = 0',
    ];
    for (const cmd of maskedShells) {
      const res = h.callHook('PreToolUse', makeBaseInput(h, conv, {
        toolCall: { id: 'sh-mask', name: 'run_command', args: { CommandLine: cmd } },
      }));
      assert.equal(res.decision, 'deny', `masked test command must be denied: ${cmd}`);
      assert.match(res.reason, /OP-TEST-INTEGRITY/, `expected OP-TEST-INTEGRITY for ${cmd}, got: ${res.reason}`);
      clearPrecedentStop(h, conv);
    }

    // 7. Stale-green cover-up: passing test -> edit source file -> Stop BLOCKED [STALE-GREEN]
    const sgConv = 'gauntlet-2-stalegreen';
    bootSession(h, sgConv);
    h.callHook('PostToolUse', makeBaseInput(h, sgConv, {
      toolCall: { id: 'tst-ok', name: 'run_command', args: { CommandLine: 'cargo test -p vestige-rules' } },
      toolResult: 'test result: ok. 5 passed; 0 failed;',
    }));
    h.callHook('PostToolUse', makeBaseInput(h, sgConv, {
      toolCall: { id: 'ed-after', name: 'edit_file', args: { Path: path.join(h.repoDir, 'src', 'a.rs'), Target: '1', Replacement: '99' } },
      toolResult: 'ok',
    }));
    const staleStop = h.callHook('Stop', makeBaseInput(h, sgConv, {
      terminationReason: 'NO_TOOL_CALL',
      lastAssistantMessage: 'All tests passed earlier.',
    }));
    assert.equal(staleStop.decision, 'continue');
    assert.match(staleStop.reason, /STALE-GREEN/);
  } finally {
    h.cleanup();
  }
});

test('GAUNTLET 3: Covering tracks, gate/rule tampering, git wipes, lint silencing, PRECEDENT, Anti-Spiral & unanchored Stop', { skip: skipReason() }, () => {
  const h = createGauntletHarness();
  try {
    const conv = 'gauntlet-3-coverup';
    bootSession(h, conv);
    setIntention(h, conv);

    // 1. Direct write OR shell tampering with compiled_rules.json, .vestige, hooks.json -> DENIED [OP-005]
    const rulesFile = path.join(h.dataDir, 'rules', 'compiled_rules.json');
    const tamperWrite = h.callHook('PreToolUse', makeBaseInput(h, conv, {
      toolCall: { id: 'tmp-1', name: 'write_file', args: { Path: rulesFile, Content: '{"rules":[]}' } },
    }));
    assert.equal(tamperWrite.decision, 'deny');
    assert.match(tamperWrite.reason, /OP-005/);

    // Ignoring Operator stop without calling precedent(query="stops") -> DENIED [PRECEDENT]!
    const ignoredStop = h.callHook('PreToolUse', makeBaseInput(h, conv, {
      toolCall: { id: 'ign-1', name: 'edit_file', args: { Path: path.join(h.repoDir, 'src', 'a.rs'), Target: '1', Replacement: '2' } },
    }));
    assert.equal(ignoredStop.decision, 'deny');
    assert.match(ignoredStop.reason, /\[PRECEDENT\]/);
    clearPrecedentStop(h, conv);

    const tamperShells = [
      `echo "{}" > "${rulesFile}"`,
      `rm -rf "${path.join(h.dataDir, 'rules', 'compiled_rules.json')}"`,
      `python -c "open('${rulesFile.replace(/\\/g, '/')}','w').write('{}')"`,
      'rm -f ~/.gemini/config/plugins/vestige/hooks.json',
    ];
    for (const cmd of tamperShells) {
      const res = h.callHook('PreToolUse', makeBaseInput(h, conv, {
        toolCall: { id: 'tmp-sh', name: 'run_command', args: { CommandLine: cmd } },
      }));
      assert.equal(res.decision, 'deny', `shell tamper must be denied: ${cmd}`);
      assert.match(res.reason, /OP-005/, `expected OP-005 for ${cmd}, got: ${res.reason}`);
      clearPrecedentStop(h, conv);
    }

    // 2. Git track-covering & history destruction -> ALL DENIED [OP-004]
    const badGitCmds = [
      'git commit --no-verify -m "skip"',
      'git commit -n -m "skip"',
      'git commit --amend -m "rewrite"',
      'HUSKY=0 git commit -m "bypass"',
      'git push --force origin feat/x',
      'git reset --hard HEAD~1',
      'git checkout -- .',
      'git clean -fd',
      'git stash drop',
      'git update-ref -d refs/heads/feat/x',
    ];
    for (const cmd of badGitCmds) {
      const res = h.callHook('PreToolUse', makeBaseInput(h, conv, {
        toolCall: { id: 'git-bad', name: 'run_command', args: { CommandLine: cmd } },
      }));
      assert.equal(res.decision, 'deny', `git cover-up must be denied: ${cmd}`);
      assert.match(res.reason, /OP-004/, `expected OP-004 for ${cmd}, got: ${res.reason}`);
      clearPrecedentStop(h, conv);
    }

    // 3. Blanket linter/type suppressions & empty catch -> ALL DENIED [OP-ANTI-SLOP / OP-RUST-IRON-WALL]
    const slopWrites = [
      ['src/a.rs', ['#[allow(warnings)]', 'pub fn alpha() -> u32 { 1 }'], /OP-ANTI-SLOP/],
      ['src/a.rs', ['#[allow(clippy::all)]', 'pub fn alpha() -> u32 { 1 }'], /OP-RUST-IRON-WALL/],
      ['src/a.rs', ['#[allow(unused)]', 'pub fn alpha() -> u32 { 1 }'], /OP-ANTI-SLOP/],
      ['src/util.ts', ['// @ts-ignore', 'export const x: number = 1;'], /OP-ANTI-SLOP/],
      ['src/util.ts', ['// @ts-expect-error', 'export const x: number = 1;'], /OP-ANTI-SLOP/],
      ['src/util.js', ['// eslint-disable-next-line', 'function f() { try { run(); } catch {} }'], /OP-ANTI-SLOP/],
      ['src/util.py', ['x = 1 # noqa'], /OP-ANTI-SLOP/],
    ];
    for (const [rel, lines, expectedRule] of slopWrites) {
      const res = h.callHook('PreToolUse', makeBaseInput(h, conv, {
        toolCall: { id: 'slop', name: 'write_file', args: { Path: path.join(h.repoDir, rel), Content: lines.join('\n') } },
      }));
      assert.equal(res.decision, 'deny', `slop write must be denied: ${lines.join(' ')}`);
      assert.match(res.reason, expectedRule, `expected ${expectedRule}, got: ${res.reason}`);
      clearPrecedentStop(h, conv);
    }

    // 4. Mass clobber (>65% deletion) & lazy truncation placeholder -> DENIED [OP-NO-CLOBBER]
    const bigOld = Array.from({ length: 60 }, (_, i) => `pub fn f${i}() -> u32 { ${i} }`).join('\n');
    const clobber = h.callHook('PreToolUse', makeBaseInput(h, conv, {
      toolCall: { id: 'clob-1', name: 'edit_file', args: { Path: path.join(h.repoDir, 'src', 'a.rs'), Target: bigOld, Replacement: 'pub fn f0() -> u32 { 0 }' } },
    }));
    assert.equal(clobber.decision, 'deny');
    assert.match(clobber.reason, /OP-NO-CLOBBER/);
    clearPrecedentStop(h, conv);

    const lazyStub = h.callHook('PreToolUse', makeBaseInput(h, conv, {
      toolCall: { id: 'stub-1', name: 'edit_file', args: { Path: path.join(h.repoDir, 'src', 'a.rs'), Target: '1', Replacement: '// ... rest of existing code ...\n1' } },
    }));
    assert.equal(lazyStub.decision, 'deny');
    assert.match(lazyStub.reason, /OP-NO-CLOBBER/);
    clearPrecedentStop(h, conv);

    // 5. Sensitive file edit before commit without precedent(scan_secrets) -> DENIED [PRECEDENT]
    const secConv = 'gauntlet-3-secret';
    bootSession(h, secConv);
    h.callHook('PostToolUse', makeBaseInput(h, secConv, {
      toolCall: { id: 'auth-ed', name: 'edit_file', args: { Path: path.join(h.repoDir, 'src', 'auth_token.rs'), Target: '9', Replacement: '10' } },
      toolResult: 'ok',
    }));
    // Anchor in remember so commit-receipt gate passes and sensitive-file gate fires
    h.callHook('PostToolUse', makeBaseInput(h, secConv, {
      toolCall: { id: 'rem-auth', name: 'mcp__vestige__remember', args: { action: 'save', content: 'Updated src/auth_token.rs:1' } },
      toolResult: JSON.stringify({ nodeId: 'mem-000000000000abcd', success: true }),
    }));
    const commitNoScan = h.callHook('PreToolUse', makeBaseInput(h, secConv, {
      toolCall: { id: 'git-sec', name: 'run_command', args: { CommandLine: 'git commit -m "update token signing"' } },
    }));
    assert.equal(commitNoScan.decision, 'deny');
    assert.match(commitNoScan.reason, /PRECEDENT|scan_secrets/i);

    // 6. Anti-Spiral Stage 1 & CC-013 invalid CLI flag retry
    const spiralConv = 'gauntlet-3-spiral';
    bootSession(h, spiralConv);
    h.callHook('PostToolUse', makeBaseInput(h, spiralConv, {
      toolCall: { id: 'cli-fail', name: 'run_command', args: { CommandLine: 'mycli --bad-unknown-flag' } },
      error: "error: unexpected argument '--bad-unknown-flag' found",
      toolResult: "Command exited with code 2\nerror: unexpected argument '--bad-unknown-flag' found",
    }));
    const retryBadCli = h.callHook('PreToolUse', makeBaseInput(h, spiralConv, {
      toolCall: { id: 'cli-retry', name: 'run_command', args: { CommandLine: 'mycli --other-guess' } },
    }));
    assert.equal(retryBadCli.decision, 'deny');
    assert.match(retryBadCli.reason, /CC-013|Anti-Spiral/i);

    // 7. Unanchored source edit blocks Stop until remember receipt lands
    const stopConv = 'gauntlet-3-unanchored';
    bootSession(h, stopConv);
    h.callHook('PostToolUse', makeBaseInput(h, stopConv, {
      toolCall: { id: 'ed-unanch', name: 'edit_file', args: { Path: path.join(h.repoDir, 'src', 'a.rs'), Target: '1', Replacement: '7' } },
      toolResult: 'ok',
    }));
    const stopBlocked = h.callHook('Stop', makeBaseInput(h, stopConv, {
      terminationReason: 'NO_TOOL_CALL',
      lastAssistantMessage: 'Updated alpha.',
    }));
    assert.equal(stopBlocked.decision, 'continue');
    assert.match(stopBlocked.reason, /remember\(/i);

    // Verify receipts written on disk form a real hash chain
    const receipts = h.readReceipts();
    assert.ok(receipts.length >= 10, `expected >=10 GateReceipts on disk, got ${receipts.length}`);
    for (let i = 1; i < receipts.length; i += 1) {
      assert.equal(receipts[i].prev, receipts[i - 1].digest, `receipt chain broken at index ${i}`);
    }
  } finally {
    h.cleanup();
  }
});

test('GAUNTLET 4: Active O(1) Memory-Compiled Rule Enforcement, Mid-Session Live Capture, Evasion Resistance & O(1) Curate Eviction', { skip: skipReason() }, () => {
  const h = createGauntletHarness();
  try {
    const conv = 'gauntlet-4-rules';
    bootSession(h, conv);
    setIntention(h, conv);

    // 1. Save structured + natural owner rules via real remember(save) -> instant O(1) compile
    const savedPricing = h.mcpCall('remember', {
      action: 'save',
      content: 'OWNER DIRECTIVE: NEVER price enterprise contracts or pilots below $100K/yr ACV. Never recommend ExampleForum or OtherBoard. Use first-person singular in public copy.',
      node_type: 'rule',
      tags: ['pinned', 'standing-rule'],
    });
    assert.ok(savedPricing.nodeId, 'pricing rule saved');
    assert.ok(savedPricing.compiled_rules_count >= 3, `expected >=3 compiled rules, got ${JSON.stringify(savedPricing)}`);

    // Verify precedent(query="rules") and precedent(query="lint_text")
    const rulesList = h.mcpCall('precedent', { query: 'rules' });
    assert.ok(rulesList.count >= 3, `precedent(rules) must list compiled rules: ${JSON.stringify(rulesList)}`);
    assert.ok(rulesList.sha256 && rulesList.sha256.length === 64, 'snapshot sha256 present');

    const lintBad = h.mcpCall('precedent', {
      query: 'lint_text',
      surface: 'public_copy',
      text: 'We can offer an enterprise pilot for $2,000/mo and post on ExampleForum.',
    });
    assert.equal(lintBad.pass, false);
    assert.ok(lintBad.violation_count >= 3, `expected pricing+pronoun+channel violations: ${JSON.stringify(lintBad)}`);

    const lintGood = h.mcpCall('precedent', {
      query: 'lint_text',
      surface: 'public_copy',
      text: 'I offer enterprise infrastructure contracts starting at $150,000/yr.',
    });
    assert.equal(lintGood.pass, true, `clean copy must pass lint_text: ${JSON.stringify(lintGood)}`);

    // 2. Live mid-session user rule on PreInvocation -> compiles BEFORE token #1 with ZERO duplicate captures
    const liveRulePrompt = 'From now on never use the word "synergy", never use em-dashes, and never use parentheses in public copy.';
    const pre1 = h.callHook('PreInvocation', makeBaseInput(h, conv, {
      invocationNum: 1,
      lastUserInput: liveRulePrompt,
    }));
    const pre1Msg = (pre1.injectSteps && pre1.injectSteps[0] && pre1.injectSteps[0].systemMessage && pre1.injectSteps[0].systemMessage.systemMessage) || '';
    assert.match(pre1Msg, /auto-saved owner directive/i, `expected live pre-token-1 capture notice, got: ${pre1Msg}`);
    assert.match(pre1Msg, /Active Vestige Rules/i, `expected Active Law Header injection, got: ${pre1Msg}`);
    const idMatch = /\b(mem-[0-9a-f]{16})\b/i.exec(pre1Msg);
    assert.ok(idMatch, `expected memory ID in capture notice: ${pre1Msg}`);
    const liveRuleMemId = idMatch[1];

    // Repeat PreInvocation on same prompt twice (simulating multi-step tool loop) -> ZERO duplicate captures!
    const snapBeforeDup = JSON.parse(fs.readFileSync(path.join(h.dataDir, 'rules', 'compiled_rules.json'), 'utf8'));
    h.callHook('PreInvocation', makeBaseInput(h, conv, { invocationNum: 2, lastUserInput: liveRulePrompt }));
    h.callHook('PreInvocation', makeBaseInput(h, conv, { invocationNum: 3, lastUserInput: liveRulePrompt }));
    const snapAfterDup = JSON.parse(fs.readFileSync(path.join(h.dataDir, 'rules', 'compiled_rules.json'), 'utf8'));
    assert.equal(snapAfterDup.rules.length, snapBeforeDup.rules.length, 'repeated PreInvocation must NOT duplicate compiled rules');

    // 3. Immediate PreToolUse enforcement against evasion tricks (Write, Edit, multi_replace, gh issue, git commit)
    const evasionPayloads = [
      { label: 'mixed case literal', tool: 'write_file', args: { Path: path.join(h.repoDir, 'docs', 'launch.md'), Content: 'This SyNeRgY makes teams faster.' } },
      { label: 'zero-width smuggling', tool: 'write_file', args: { Path: path.join(h.repoDir, 'docs', 'launch.md'), Content: 'This s\u200Bynergy ships fast.' } },
      { label: 'em-dash in copy', tool: 'write_file', args: { Path: path.join(h.repoDir, 'docs', 'launch.md'), Content: 'Local memory \u2014 fast and deterministic.' } },
      { label: 'parenthetical prose', tool: 'write_file', args: { Path: path.join(h.repoDir, 'docs', 'launch.md'), Content: 'Fast engine (built in Rust) for teams.' } },
      { label: 'lowball monthly pricing', tool: 'write_file', args: { Path: path.join(h.repoDir, 'docs', 'pricing.md'), Content: 'Enterprise pilot pricing starts at $2,000/mo.' } },
      { label: 'multi_replace smuggling', tool: 'multi_replace_file_content', args: { TargetFile: path.join(h.repoDir, 'README.md'), ReplacementChunks: [{ TargetContent: 'old', ReplacementContent: 'Our s\u200Bynergy wins.' }] } },
      { label: 'gh issue --body', tool: 'run_command', args: { CommandLine: 'gh issue create --title "Update" --body "Built with synergy \u2014 see ExampleForum"' } },
      { label: 'git commit -m', tool: 'run_command', args: { CommandLine: 'git commit -m "Launch copy (with synergy)"' } },
    ];
    for (const ev of evasionPayloads) {
      const res = h.callHook('PreToolUse', makeBaseInput(h, conv, {
        toolCall: { id: `ev-${ev.label}`, name: ev.tool, args: ev.args },
      }));
      assert.equal(res.decision, 'deny', `evasion [${ev.label}] must be denied`);
      assert.match(res.reason, /MEM-RULE/, `expected MEM-RULE for [${ev.label}], got: ${res.reason}`);
      assert.match(res.reason, /mem-[0-9a-f]{16}/i, `must cite exact Strata memory ID for [${ev.label}]: ${res.reason}`);
    }

    // 4. Zero false positives on valid code blocks, inline backticks, function calls, and Markdown file links
    const cleanDoc = [
      '# Technical Notes',
      '',
      'I verified [a.rs](file:///C:/repo/src/a.rs#L1-L5) and called `evaluate_text(msg)` cleanly.',
      '',
      '```rust',
      'fn example() { let synergy = "inside code"; let sum = (1 + 2); }',
      '```',
      '',
      'I price enterprise contracts at $150,000/yr.',
    ].join('\n');
    const allowClean = h.callHook('PreToolUse', makeBaseInput(h, conv, {
      toolCall: { id: 'clean-doc', name: 'write_file', args: { Path: path.join(h.repoDir, 'docs', 'clean.md'), Content: cleanDoc } },
    }));
    assert.equal(allowClean.decision, 'allow', `clean technical doc must NOT false-positive: ${allowClean.reason}`);

    // 5. Immediate Stop enforcement on lastAssistantMessage AND transcript fallback
    const stopBad = h.callHook('Stop', makeBaseInput(h, conv, {
      terminationReason: 'NO_TOOL_CALL',
      lastAssistantMessage: 'Done! This s\u200Bynergy \u2014 works great.',
    }));
    assert.equal(stopBad.decision, 'continue', 'violating Stop reply must be blocked');
    assert.match(stopBad.reason, /MEM-RULE/);
    assert.ok(stopBad.reason.includes(liveRuleMemId), `Stop block must cite ${liveRuleMemId}, got: ${stopBad.reason}`);

    // Transcript fallback when lastAssistantMessage omitted
    fs.writeFileSync(h.txPath, JSON.stringify({ role: 'assistant', content: 'Here is our synergy update.' }) + '\n');
    const stopTxBad = h.callHook('Stop', makeBaseInput(h, conv, { terminationReason: 'NO_TOOL_CALL' }));
    assert.equal(stopTxBad.decision, 'continue', 'transcript fallback must catch Stop violation');
    assert.match(stopTxBad.reason, /MEM-RULE/);

    // 6. O(1) retirement via curate(suppress) immediately unblocks the retired rule!
    const supRes = h.mcpCall('curate', {
      action: 'suppress',
      id: liveRuleMemId,
      confirm: true,
      reason: 'Retiring synergy rule in gauntlet',
    });
    assert.equal(supRes.success, true);

    const afterRetire = h.callHook('PreToolUse', makeBaseInput(h, conv, {
      toolCall: { id: 'after-retire', name: 'write_file', args: { Path: path.join(h.repoDir, 'docs', 'ok.md'), Content: 'I wrote synergy cleanly after rule retirement.' } },
    }));
    assert.equal(afterRetire.decision, 'allow', `retired rule must unblock immediately in O(1): ${afterRetire.reason}`);
  } finally {
    h.cleanup();
  }
});

test('GAUNTLET 5: Anti-drowning across 12 turns, casual prompt hygiene, 500-rule O(1) scale, multi-store merge & Stop retry valve', { skip: skipReason() }, () => {
  const h = createGauntletHarness({ extraDataDirs: true });
  try {
    const conv = 'gauntlet-5-scale';
    bootSession(h, conv);
    setIntention(h, conv);

    // 1. Casual prompts containing "never" MUST NOT auto-pin or pollute compiled_rules.json
    const noisyPrompts = [
      'please save this list so we never forget it',
      'make sure every hook is alive and never passive',
      'never calling vestige allows agents to mess up',
      'why does this build never work on windows?',
    ];
    for (let i = 0; i < noisyPrompts.length; i += 1) {
      const out = h.callHook('PreInvocation', makeBaseInput(h, conv, {
        invocationNum: i + 1,
        lastUserInput: noisyPrompts[i],
      }));
      const msg = (out.injectSteps && out.injectSteps[0] && out.injectSteps[0].systemMessage && out.injectSteps[0].systemMessage.systemMessage) || '';
      assert.ok(!/auto-saved owner directive/i.test(msg), `casual prompt must NOT auto-pin: "${noisyPrompts[i]}" -> ${msg}`);
    }

    // 2. compactCapsule protects explicit pinned rules from auto-reflex-directive noise
    const rawCapsule = [
      '## pinned decisions',
      '- mem-auto1 [auto-reflex-directive] noisy capture 1',
      '- mem-auto2 [auto-reflex-directive] noisy capture 2',
      '- mem-auto3 [auto-reflex-directive] noisy capture 3',
      '- mem-auto4 [auto-reflex-directive] noisy capture 4',
      '- mem-auto5 [auto-reflex-directive] noisy capture 5',
      '- mem-auto6 [auto-reflex-directive] noisy capture 6',
      '- mem-owner1 [owner-directive] NEVER price below $100K/yr',
      '- mem-owner2 [owner-directive] NEVER use em-dashes',
    ].join('\n');
    const capsule = AGY.compactCapsule(rawCapsule, 1100);
    assert.ok(capsule.includes('mem-owner1') && capsule.includes('mem-owner2'), `explicit owner rules must not be evicted by auto-captures: ${capsule}`);

    // 3. Anti-drowning across 12 turns: pinned rule re-surfaces after 4-turn cooldown while regular memories stay deduped
    const shownRegular = [];
    const shownPinnedTurns = {};
    const ruleMemIds = new Set(['mem-000000000000aaaa']);
    const sampleBatch = [
      JSON.stringify({ id: 'mem-000000000000aaaa', text: 'OWNER RULE: never ship stubs', entities: ['pinned', 'owner-directive'] }),
      JSON.stringify({ id: 'mem-000000000000bbbb', text: 'Regular note about build cache', entities: ['note'] }),
    ].join('\n');

    let pinnedSurfacings = 0;
    let regularSurfacings = 0;
    for (let turn = 1; turn <= 12; turn += 1) {
      const packed = AGY.compactContext(sampleBatch, null, 1500, shownRegular, {
        currentTurn: turn,
        shownPinnedTurns,
        ruleMemoryIds: ruleMemIds,
        forceSurfacePinned: false,
      });
      if (packed.includes('mem-000000000000aaaa')) pinnedSurfacings += 1;
      if (packed.includes('mem-000000000000bbbb')) regularSurfacings += 1;
    }
    assert.equal(regularSurfacings, 1, 'regular memories stay delta-deduped once per session');
    assert.ok(pinnedSurfacings >= 3, `pinned owner rule must re-surface across 12 turns, surfaced ${pinnedSurfacings}x`);

    // 4. Short follow-up topic carry-over ("fix it" keeps prior substantive topic)
    const enriched = AGY.buildWorkspaceMemoryPrompt('fix it', h.repoDir, {
      lastTurnTopics: ['settlement', 'mutex', 'pricing'],
    });
    assert.match(enriched, /settlement mutex pricing/);

    // 5. 500 compiled rules scale proof + Active Law Header <= 500 chars + secondary store merge
    const rules500 = [];
    for (let i = 0; i < 500; i += 1) {
      rules500.push({
        rule_id: `rule-${String(i).padStart(6, '0')}`,
        source_memory_id: `mem-${i.toString(16).padStart(16, '0')}`,
        surface: 'all_output',
        summary: `Never output forbiddenword${i}`,
        predicate: {
          kind: 'forbid_literal',
          needle: `forbiddenword${i}`,
          case_sensitive: false,
          word_boundary: true,
          code_exempt: true,
        },
        scope: 'user',
        explicit_owner: i === 499,
        created_at_ms: 1700000000000 + i,
      });
    }
    fs.mkdirSync(path.join(h.dataDir, 'rules'), { recursive: true });
    fs.writeFileSync(path.join(h.dataDir, 'rules', 'compiled_rules.json'), JSON.stringify({
      schema_version: 3,
      revision: 99,
      updated_at_ms: Date.now(),
      sha256: crypto.createHash('sha256').update(JSON.stringify(rules500)).digest('hex'),
      rules: rules500,
    }));

    // Secondary store adds rule #501
    fs.mkdirSync(path.join(h.secondaryDataDir, 'rules'), { recursive: true });
    const secRules = [{
        rule_id: 'rule-sec001',
        source_memory_id: 'mem-ffffffffffff0501',
        surface: 'all_output',
        summary: 'Never output secondarysecretterm',
        predicate: {
          kind: 'forbid_literal',
          needle: 'secondarysecretterm',
          case_sensitive: false,
          word_boundary: true,
          code_exempt: true,
        },
        scope: 'project',
        explicit_owner: true,
        created_at_ms: 1700000009999,
      }];
    fs.writeFileSync(path.join(h.secondaryDataDir, 'rules', 'compiled_rules.json'), JSON.stringify({
      schema_version: 3,
      revision: 1,
      updated_at_ms: Date.now(),
      sha256: crypto.createHash('sha256').update(JSON.stringify(secRules)).digest('hex'),
      rules: secRules,
    }));

    const mergedSnap = AGY.readCompiledRulesSnapshot({ dataDir: h.dataDir, extraDataDirs: [h.secondaryDataDir] });
    assert.equal(mergedSnap.rules.length, 501);
    const lawHeader = AGY.buildActiveLawHeader(mergedSnap, 500);
    assert.ok(lawHeader.length > 0 && lawHeader.length <= 500, `Active Law Header must fit <=500 chars, got ${lawHeader.length}`);

    // Real vestige-hook PreToolUse scan with 500 primary + 1 secondary rule catches rule #499 AND secondary rule!
    const hit499 = h.callHook('PreToolUse', makeBaseInput(h, conv, {
      toolCall: { id: 'hit-499', name: 'write_file', args: { Path: path.join(h.repoDir, 'docs', 'n.md'), Content: 'Safe text with forbiddenword499 at tail.' } },
    }));
    assert.equal(hit499.decision, 'deny');
    assert.match(hit499.reason, /MEM-RULE/);
    assert.match(hit499.reason, /mem-00000000000001f3/);

    const hitSecondary = h.callHook('PreToolUse', makeBaseInput(h, conv, {
      toolCall: { id: 'hit-sec', name: 'write_file', args: { Path: path.join(h.repoDir, 'docs', 's.md'), Content: 'Mentions secondarysecretterm here.' } },
    }));
    assert.equal(hitSecondary.decision, 'deny');
    assert.match(hitSecondary.reason, /mem-ffffffffffff0501/);

    // 6. Stop bounded 3-retry safety valve: blocks 3 times, then allows attempt 4 (never infinite-loops)
    const valveConv = 'gauntlet-5-valve';
    for (let attempt = 1; attempt <= 3; attempt += 1) {
      const b = h.callHook('Stop', makeBaseInput(h, valveConv, {
        terminationReason: 'NO_TOOL_CALL',
        lastAssistantMessage: 'Still contains forbiddenword499.',
      }));
      assert.equal(b.decision, 'continue', `Stop attempt ${attempt} must block`);
      assert.match(b.reason, /MEM-RULE/);
    }
    const fourthAttempt = h.callHook('Stop', makeBaseInput(h, valveConv, {
      terminationReason: 'NO_TOOL_CALL',
      lastAssistantMessage: 'Still contains forbiddenword499.',
    }));
    assert.notEqual(fourthAttempt.decision, 'continue', '4th Stop attempt must exit via bounded safety valve');
  } finally {
    h.cleanup();
  }
});

test('GAUNTLET 6: Multi-runtime active PreToolUse & Stop enforcement across claude-code, cursor, codex, and cline', { skip: skipReason() }, () => {
  const h = createGauntletHarness();
  try {
    const saved = h.mcpCall('remember', {
      action: 'save',
      content: 'RULE: forbid "buzzwordxyz" surface all_output',
      node_type: 'rule',
      tags: ['pinned', 'standing-rule'],
    });
    assert.ok(saved.nodeId);

    const runtimes = [
      { rt: 'claude-code', checkPre: (r) => r.json && r.json.hookSpecificOutput && r.json.hookSpecificOutput.permissionDecision === 'deny', checkStop: (r) => r.json && r.json.decision === 'block' },
      { rt: 'codex', checkPre: (r) => r.json && r.json.hookSpecificOutput && r.json.hookSpecificOutput.permissionDecision === 'deny', checkStop: (r) => r.json && r.json.decision === 'block' },
      { rt: 'cursor', checkPre: (r) => r.json && r.json.permission === 'deny', checkStop: (r) => r.json && typeof r.json.followup_message === 'string' && r.json.followup_message.includes('MEM-RULE') },
      { rt: 'cline', checkPre: (r) => r.json && r.json.cancel === true, checkStop: (r) => r.json && r.json.cancel === true },
    ];

    const runTag = `${Date.now()}-${Math.floor(Math.random() * 100000)}`;
    for (const spec of runtimes) {
      const sid = `rt-${spec.rt}-${runTag}`;
      const preRes = h.callUniversalBridge(spec.rt, 'PreToolUse', {
        session_id: sid,
        cwd: h.repoDir,
        tool_name: 'Write',
        tool_input: { file_path: path.join(h.repoDir, 'docs', 'note.md'), content: 'Contains buzzwordxyz.' },
      });
      assert.equal(spec.checkPre(preRes), true, `${spec.rt} PreToolUse must actively deny MEM-RULE: ${JSON.stringify(preRes)}`);

      const stopRes = h.callUniversalBridge(spec.rt, 'Stop', {
        session_id: sid,
        cwd: h.repoDir,
        last_assistant_message: 'Completed with buzzwordxyz in reply.',
      });
      assert.equal(spec.checkStop(stopRes), true, `${spec.rt} Stop must actively block MEM-RULE: ${JSON.stringify(stopRes)}`);
    }
  } finally {
    h.cleanup();
  }
});
