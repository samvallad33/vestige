'use strict';
// Gate #2: 6-Tool Hook-Wrapped MCP Roundtrip Contract Test.
//
// Boots ONE isolated compiled `vestige-mcp` server against a fresh temporary
// Strata store and git checkout, then executes EVERY canonical action across
// ALL 6 advertised MCP tools (`session`, `remember`, `recall`, `causal_walk`,
// `curate`, `precedent`).
//
// For EVERY SINGLE tool call:
//   1. Pass the exact Antigravity `call_mcp_tool` payload through live
//      `agy-bridge.cjs --event PreToolUse` (running Operator gate + Reflex +
//      Call Coach).
//   2. Merge/apply any `updatedInput` (`overwrite.Arguments`) returned by the
//      hook.
//   3. Execute the exact post-hook arguments against the live compiled
//      `vestige-mcp` server over stdio JSON-RPC.
//   4. Assert ZERO `unknown field`, strict-serde, or hook-rewrite breakage.
//
// Also pins the `tools/list` 6-tool exact surface and `< 22 KiB` wire budget,
// and explicitly proves `causal_walk(action="prove")` survives Call Coach
// `[CC-005]` injecting `scan_limit: 500`.

const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { spawn, spawnSync } = require('node:child_process');

const PKG_ROOT = path.resolve(__dirname, '..');
const REPO_ROOT = path.resolve(PKG_ROOT, '..', '..');
const HOOKS_DIR = path.join(PKG_ROOT, 'hooks');
const LIB_DIR = path.join(PKG_ROOT, 'lib');
const AGY_BRIDGE = path.join(HOOKS_DIR, 'agy-bridge.cjs');
const { defaults: defaultTriggers } = require(path.join(LIB_DIR, 'memory-triggers.cjs'));

const SIX_CANONICAL_TOOLS = [
  'causal_walk',
  'curate',
  'precedent',
  'recall',
  'remember',
  'session',
];
const TOOLS_LIST_WIRE_BUDGET_BYTES = 22 * 1024;

function findNewestBin(names, envVars) {
  for (const envVar of envVars) {
    if (process.env[envVar] && fs.existsSync(process.env[envVar])) {
      return process.env[envVar];
    }
  }
  const home = process.env.USERPROFILE || process.env.HOME || os.homedir();
  const targetRoot = process.env.CARGO_TARGET_DIR;
  const dirs = [
    ...(targetRoot
      ? [
          path.join(targetRoot, 'debug'),
          path.join(targetRoot, 'release'),
          path.join(targetRoot, 'bench-fast'),
        ]
      : []),
    path.join(REPO_ROOT, 'target', 'debug'),
    path.join(REPO_ROOT, 'target', 'release'),
    path.join(REPO_ROOT, 'target', 'bench-fast'),
    path.join(home, '.vestige', 'bin'),
    path.join(home, '.local', 'bin'),
    path.join(home, '.cargo', 'bin'),
  ];
  let best = null;
  let bestMtime = -1;
  for (const d of dirs) {
    for (const n of names) {
      const p = path.join(d, n);
      if (!fs.existsSync(p)) continue;
      const st = fs.statSync(p);
      if (st.isFile() && st.mtimeMs > bestMtime) {
        best = p;
        bestMtime = st.mtimeMs;
      }
    }
  }
  return best;
}

const VESTIGE_MCP = findNewestBin(
  process.platform === 'win32' ? ['vestige-mcp.exe'] : ['vestige-mcp'],
  ['VESTIGE_TEST_MCP_BIN', 'VESTIGE_MCP_BIN']
);
const VESTIGE_HOOK = findNewestBin(
  process.platform === 'win32' ? ['vestige-hook.exe'] : ['vestige-hook'],
  ['VESTIGE_HOOK_BIN']
);

function startIsolatedMcpServer(binPath, dataDir, env, cwd) {
  const child = spawn(binPath, ['--no-http', '--data-dir', dataDir], {
    cwd,
    env,
    stdio: ['pipe', 'pipe', 'pipe'],
    windowsHide: true,
  });

  let stdoutBuf = '';
  let stderrBuf = '';
  let seq = 0;
  const pending = new Map();
  const exitPromise = new Promise((resolve) => child.once('exit', resolve));

  child.stderr.on('data', (chunk) => {
    stderrBuf += chunk.toString('utf8');
  });

  child.stdout.on('data', (chunk) => {
    stdoutBuf += chunk.toString('utf8');
    const lines = stdoutBuf.split('\n');
    stdoutBuf = lines.pop();
    for (const rawLine of lines) {
      const line = rawLine.trim();
      if (!line) continue;
      let msg;
      try {
        msg = JSON.parse(line);
      } catch {
        continue;
      }
      if (msg.id === undefined || msg.id === null) continue;
      const entry = pending.get(msg.id);
      if (!entry) continue;
      pending.delete(msg.id);
      entry.resolve(msg);
    }
  });

  const rpcCall = (method, params) =>
    new Promise((resolve, reject) => {
      const id = ++seq;
      const timer = setTimeout(() => {
        pending.delete(id);
        reject(new Error(`JSON-RPC timeout on ${method} (stderr=${stderrBuf.slice(-400)})`));
      }, 20000);
      pending.set(id, {
        resolve: (msg) => {
          clearTimeout(timer);
          resolve(msg);
        },
        reject: (err) => {
          clearTimeout(timer);
          reject(err);
        },
      });
      child.stdin.write(`${JSON.stringify({ jsonrpc: '2.0', id, method, params })}\n`);
    });

  return {
    async ready() {
      const init = await rpcCall('initialize', {
        protocolVersion: '2025-06-18',
        capabilities: {},
        clientInfo: { name: 'six-tool-hook-roundtrip-contract', version: '7.2.0' },
      });
      assert.equal(init.error, undefined, `initialize failed: ${JSON.stringify(init)}`);
      child.stdin.write(`${JSON.stringify({ jsonrpc: '2.0', method: 'notifications/initialized' })}\n`);
    },
    async listTools() {
      const msg = await rpcCall('tools/list', {});
      assert.equal(msg.error, undefined, `tools/list failed: ${JSON.stringify(msg)}`);
      return msg.result;
    },
    async callToolRaw(name, argumentsObj) {
      return rpcCall('tools/call', { name, arguments: argumentsObj });
    },
    async stop() {
      try {
        child.stdin.end();
      } catch {}
      await Promise.race([exitPromise, new Promise((r) => setTimeout(r, 4000))]);
      try {
        if (child.exitCode === null) child.kill();
      } catch {}
    },
  };
}

function parseToolPayload(rpcResponse) {
  const result = rpcResponse && rpcResponse.result;
  if (!result) return null;
  if (result.structuredContent && typeof result.structuredContent === 'object') {
    return result.structuredContent;
  }
  const text =
    Array.isArray(result.content) && result.content[0] && typeof result.content[0].text === 'string'
      ? result.content[0].text
      : '';
  if (!text.trim()) return {};
  try {
    return JSON.parse(text);
  } catch {
    return { rawText: text };
  }
}

function createSandbox() {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'vestige-six-roundtrip-'));
  const dataDir = path.join(root, 'store');
  const opHome = path.join(root, 'operator');
  const pluginData = path.join(root, 'plugin-data');
  const repoDir = path.join(root, 'repo');
  const artifactDir = path.join(root, 'artifacts');
  const bridgeDir = path.join(root, 'bridge');
  const hooksCopy = path.join(bridgeDir, 'hooks');
  const libCopy = path.join(bridgeDir, 'lib');
  const txPath = path.join(root, 'transcript.jsonl');

  for (const d of [
    dataDir,
    opHome,
    path.join(opHome, 'receipts'),
    pluginData,
    repoDir,
    path.join(repoDir, 'src'),
    artifactDir,
    hooksCopy,
    libCopy,
  ]) {
    fs.mkdirSync(d, { recursive: true });
  }
  fs.writeFileSync(path.join(opHome, 'mode'), 'enforce\n', 'utf8');
  fs.writeFileSync(txPath, '', 'utf8');
  fs.writeFileSync(
    path.join(repoDir, 'src', 'lib.rs'),
    'pub fn prove_contract() -> u32 {\n    42\n}\n',
    'utf8'
  );

  for (const args of [
    ['init', '-q'],
    ['config', 'user.email', 'contract@vestige.local'],
    ['config', 'user.name', 'Vestige Contract'],
    ['config', 'commit.gpgsign', 'false'],
    ['add', '.'],
    ['commit', '-q', '-m', 'seed contract repo'],
  ]) {
    const gr = spawnSync('git', ['-C', repoDir, ...args], {
      encoding: 'utf8',
      windowsHide: true,
    });
    assert.equal(gr.status, 0, `git ${args.join(' ')} failed: ${gr.stderr}`);
  }
  const headRes = spawnSync('git', ['-C', repoDir, 'rev-parse', 'HEAD'], {
    encoding: 'utf8',
    windowsHide: true,
  });
  assert.equal(headRes.status, 0, `git rev-parse HEAD failed: ${headRes.stderr}`);
  const headSha = String(headRes.stdout || '').trim();

  for (const f of ['memory.cjs', 'reflex.cjs', 'hard-gates.cjs', 'guard.cjs', 'stop-memory.cjs']) {
    fs.copyFileSync(path.join(HOOKS_DIR, f), path.join(hooksCopy, f));
  }
  fs.copyFileSync(path.join(LIB_DIR, 'memory-triggers.cjs'), path.join(libCopy, 'memory-triggers.cjs'));

  const triggersJson = path.join(bridgeDir, 'triggers.json');
  fs.writeFileSync(triggersJson, JSON.stringify(defaultTriggers, null, 2) + '\n', 'utf8');

  const memCfgPath = path.join(bridgeDir, 'memory-config.json');
  fs.writeFileSync(
    memCfgPath,
    JSON.stringify(
      {
        version: '7.2.0',
        binary: VESTIGE_MCP,
        binaryArgs: ['--no-http', '--data-dir', dataDir],
        triggers: triggersJson,
        enforce: true,
        deadlineMs: 15000,
      },
      null,
      2
    ) + '\n',
    'utf8'
  );

  const bridgeCfgPath = path.join(bridgeDir, 'bridge.json');
  fs.writeFileSync(
    bridgeCfgPath,
    JSON.stringify(
      {
        gate: VESTIGE_HOOK ? 'native' : '',
        vestigeBin: VESTIGE_MCP,
        hookBin: VESTIGE_HOOK || '',
        dataDir,
        memoryConfig: memCfgPath,
        hooksDir: hooksCopy,
        gateTimeoutMs: 15000,
        memoryDeadlineMs: 15000,
        reflexDeadlineMs: 12000,
        capsuleTimeoutMs: 10000,
        debug: false,
      },
      null,
      2
    ) + '\n',
    'utf8'
  );

  const env = {
    ...process.env,
    HOME: root,
    USERPROFILE: root,
    VESTIGE_DATA_DIR: dataDir,
    OPERATOR_HOME: opHome,
    PLUGIN_DATA: pluginData,
    VESTIGE_MISSIONS_DIR: path.join(root, 'missions'),
    VESTIGE_HTTP_ENABLED: '0',
    VESTIGE_DASHBOARD_ENABLED: 'false',
    VESTIGE_AUTOPILOT_ENABLED: '0',
    VESTIGE_BACKFILL_AUTOFIRE: '1',
  };

  function runAgyBridge(event, payload) {
    const r = spawnSync(process.execPath, [AGY_BRIDGE, '--event', event, '--config', bridgeCfgPath], {
      cwd: bridgeDir,
      env,
      input: JSON.stringify(payload),
      encoding: 'utf8',
      timeout: 30000,
      windowsHide: true,
    });
    assert.equal(
      r.status,
      0,
      `agy-bridge ${event} exited ${r.status}: stderr=${r.stderr} stdout=${r.stdout}`
    );
    const out = String(r.stdout || '').trim();
    return out ? JSON.parse(out) : {};
  }

  return {
    root,
    dataDir,
    repoDir,
    headSha,
    artifactDir,
    txPath,
    env,
    runAgyBridge,
    cleanup() {
      try {
        fs.rmSync(root, { recursive: true, force: true });
      } catch {}
    },
  };
}

test.describe('Gate #2: 6-Tool Hook-Wrapped MCP Roundtrip Contract', { timeout: 90000 }, () => {
  let sb;
  let srv;
  let stepIdx = 0;
  const sessionId = 'six-tool-hook-roundtrip-sess';

  test.before(async () => {
    assert.ok(
      VESTIGE_MCP,
      'Compiled vestige-mcp binary is required for Gate #2 contract test (set VESTIGE_MCP_BIN or build vestige-mcp).'
    );
    sb = createSandbox();
    srv = startIsolatedMcpServer(VESTIGE_MCP, sb.dataDir, sb.env, sb.repoDir);
    await srv.ready();
  });

  test.after(async () => {
    if (srv) await srv.stop();
    if (sb) sb.cleanup();
  });

  async function hookWrappedToolCall(toolName, rawArgs, { allowStructuredError = null } = {}) {
    stepIdx += 1;
    const callId = `roundtrip-${stepIdx}`;
    const preOut = sb.runAgyBridge('PreToolUse', {
      conversationId: sessionId,
      workspacePaths: [sb.repoDir],
      cwd: sb.repoDir,
      stepIdx,
      transcriptPath: sb.txPath,
      artifactDirectoryPath: sb.artifactDir,
      toolCall: {
        id: callId,
        name: 'call_mcp_tool',
        args: {
          ServerName: 'vestige_vestige',
          ToolName: toolName,
          Arguments: rawArgs,
        },
      },
    });

    assert.equal(
      preOut.decision,
      'allow',
      `PreToolUse denied ${toolName}(${JSON.stringify(rawArgs)}): ${preOut.reason || JSON.stringify(preOut)}`
    );

    const updatedArgs =
      preOut.overwrite && preOut.overwrite.Arguments && typeof preOut.overwrite.Arguments === 'object'
        ? preOut.overwrite.Arguments
        : preOut.updatedInput && typeof preOut.updatedInput === 'object'
          ? preOut.updatedInput
          : null;
    const effectiveArgs = updatedArgs ? { ...updatedArgs } : { ...rawArgs };

    const rpcResponse = await srv.callToolRaw(toolName, effectiveArgs);
    assert.equal(
      rpcResponse.error,
      undefined,
      `JSON-RPC error on ${toolName}(${JSON.stringify(effectiveArgs)}): ${JSON.stringify(rpcResponse.error)}`
    );
    const rawStr = JSON.stringify(rpcResponse);
    assert.notEqual(
      rpcResponse.result && rpcResponse.result.isError,
      true,
      `MCP tool returned isError=true for ${toolName}(${JSON.stringify(effectiveArgs)}): ${rawStr}`
    );
    const isSchemaCatalogView = toolName === 'session' && rawArgs && rawArgs.view === 'tools';
    if (!isSchemaCatalogView) {
      assert.doesNotMatch(
        rawStr,
        /unknown field|Invalid receipt arguments|Invalid [a-z_]+ arguments|missing field/i,
        `Strict-serde or hook-rewrite breakage on ${toolName}(${JSON.stringify(effectiveArgs)}): ${rawStr}`
      );
    }

    const payload = parseToolPayload(rpcResponse);
    if (payload && typeof payload.error === 'string' && payload.error.trim()) {
      assert.equal(
        payload.error,
        allowStructuredError,
        `Unexpected structured error on ${toolName}(${JSON.stringify(effectiveArgs)}): ${JSON.stringify(payload)}`
      );
    }

    return { preOut, effectiveArgs, payload, rpcResponse };
  }

  test('tools/list exposes only the exact 6 canonical tools under the 22 KiB wire budget', async () => {
    const listed = await srv.listTools();
    assert.ok(Array.isArray(listed.tools), 'tools/list must return a tools array');
    const names = listed.tools.map((t) => t.name).sort();
    assert.deepEqual(
      names,
      SIX_CANONICAL_TOOLS,
      `Expected exact 6 canonical tools, got: ${JSON.stringify(names)}`
    );
    for (const tool of listed.tools) {
      assert.equal(
        tool.inputSchema && tool.inputSchema.type,
        'object',
        `${tool.name} inputSchema.type must be 'object'`
      );
    }
    const wireBytes = Buffer.byteLength(JSON.stringify(listed), 'utf8');
    assert.ok(
      wireBytes < TOOLS_LIST_WIRE_BUDGET_BYTES,
      `tools/list wire size ${wireBytes} bytes exceeded < ${TOOLS_LIST_WIRE_BUDGET_BYTES} bytes (22 KiB) budget`
    );
  });

  test('all 6 MCP tools and every canonical action roundtrip cleanly through live agy-bridge PreToolUse + vestige-mcp', async () => {
    // ------------------------------------------------------------------
    // 1. SESSION: start, status (tools, coverage, focusing), intention (set, list), codebase (ingest_repo)
    // ------------------------------------------------------------------
    const startCall = await hookWrappedToolCall('session', {
      action: 'start',
      cwd: sb.repoDir,
    });
    assert.equal(startCall.payload.action, 'start');

    const statusTools = await hookWrappedToolCall('session', {
      action: 'status',
      view: 'tools',
    });
    assert.ok(statusTools.payload && typeof statusTools.payload === 'object');

    const statusToolsOne = await hookWrappedToolCall('session', {
      action: 'status',
      view: 'tools',
      tool: 'causal_walk',
    });
    assert.ok(statusToolsOne.payload && typeof statusToolsOne.payload === 'object');

    const statusCoverage = await hookWrappedToolCall('session', {
      action: 'status',
      view: 'coverage',
    });
    assert.equal(statusCoverage.payload.view, 'coverage');

    const statusFocusing = await hookWrappedToolCall('session', {
      action: 'status',
      view: 'focusing',
    });
    assert.equal(statusFocusing.payload.view, 'focusing');
    assert.ok(statusFocusing.payload.clearingSpace, 'focusing status must include clearingSpace');

    const intentSet = await hookWrappedToolCall('session', {
      action: 'intention',
      params: {
        action: 'set',
        description: 'Verify Gate #2 6-tool hook-wrapped roundtrip contract',
        priority: 'high',
      },
    });
    assert.ok(intentSet.payload && (intentSet.payload.id || intentSet.payload.intention || intentSet.payload.success !== false));

    const intentList = await hookWrappedToolCall('session', {
      action: 'intention',
      params: {
        action: 'list',
        filter_status: 'active',
        limit: 10,
      },
    });
    assert.ok(Array.isArray(intentList.payload.intentions), `Expected intentions array: ${JSON.stringify(intentList.payload)}`);
    assert.ok(intentList.payload.intentions.length >= 1, 'Expected newly set intention in list');

    const ingestRepo = await hookWrappedToolCall('session', {
      action: 'codebase',
      params: {
        action: 'ingest_repo',
        repoPath: sb.repoDir,
        codebase: 'roundtrip-demo',
        scope: 'user',
        dryRun: false,
        limit: 10,
      },
    });
    assert.ok(ingestRepo.payload && typeof ingestRepo.payload === 'object');

    // ------------------------------------------------------------------
    // 2. REMEMBER: save (decision with valid DecisionWhy + fact + disposable fact)
    // ------------------------------------------------------------------
    const decisionSave = await hookWrappedToolCall('remember', {
      action: 'save',
      node_type: 'decision',
      repo_path: sb.repoDir,
      files: ['src/lib.rs'],
      tags: ['roundtrip-tag', 'roundtrip-decision'],
      entities: ['file:src/lib.rs'],
      content:
        'Decision in src/lib.rs:1 - strip hook-injected walk defaults (scan_limit, detail_level, limit) before forwarding causal_walk prove to receipt::execute.',
      decision_why: {
        root_cause:
          'PreToolUse Call Coach [CC-005] injects scan_limit=500 into causal_walk calls which tripped ReceiptArgs deny_unknown_fields on prove.',
        invariant:
          'causal_walk(action="prove") must strip walk-only defaults while preserving fail-closed rejection of unknown keys.',
        rejected_alternatives: [
          {
            alternative: 'Remove deny_unknown_fields from ReceiptArgs',
            why_rejected: 'Weakens fail-closed argument validation across receipt actions.',
          },
        ],
        verification: 'packages/vestige-init/test/six-tool-hook-roundtrip-contract.test.js',
      },
    });
    const decisionId = decisionSave.payload.nodeId || decisionSave.payload.echoNodeId;
    assert.ok(decisionId, `remember(decision) must return nodeId: ${JSON.stringify(decisionSave.payload)}`);

    const factSave = await hookWrappedToolCall('remember', {
      action: 'save',
      node_type: 'fact',
      tags: ['roundtrip-tag', 'roundtrip-fact'],
      content: 'Roundtrip fact: Call Coach CC-005 injects scan_limit=500 on causal_walk calls.',
    });
    const factId = factSave.payload.nodeId || factSave.payload.echoNodeId;
    assert.ok(factId, `remember(fact) must return nodeId: ${JSON.stringify(factSave.payload)}`);

    const disposableSave = await hookWrappedToolCall('remember', {
      action: 'save',
      node_type: 'fact',
      tags: ['roundtrip-suppress-target'],
      content: 'Disposable roundtrip memory created specifically to verify curate suppress.',
    });
    const disposableId = disposableSave.payload.nodeId || disposableSave.payload.echoNodeId;
    assert.ok(disposableId, `remember(disposable fact) must return nodeId: ${JSON.stringify(disposableSave.payload)}`);

    // ------------------------------------------------------------------
    // 3. CURATE: link, focus (open from cleared space + status), suppress
    // ------------------------------------------------------------------
    const linkCall = await hookWrappedToolCall('curate', {
      action: 'link',
      source_id: factId,
      target_id: decisionId,
      link_type: 'derived_from',
    });
    assert.equal(linkCall.payload.success, true, `curate(link) failed: ${JSON.stringify(linkCall.payload)}`);

    const focusOpen = await hookWrappedToolCall('curate', {
      action: 'focus',
      params: {
        mode: 'open',
        referent_handle: decisionId,
        anchor_instance: 'PreToolUse Call Coach injected scan_limit into causal_walk prove',
        crux_tension: 'Strict receipt serde validation collides with hook-injected walk defaults',
      },
    });
    assert.equal(focusOpen.payload.action, 'focus');
    assert.equal(focusOpen.payload.mode, 'open');

    const focusStatus = await hookWrappedToolCall('curate', {
      action: 'focus',
      params: {
        mode: 'status',
        process_key: decisionId,
      },
    });
    assert.equal(focusStatus.payload.action, 'focus');
    assert.equal(focusStatus.payload.mode, 'status');

    const suppressCall = await hookWrappedToolCall('curate', {
      action: 'suppress',
      id: disposableId,
      reason: 'Gate #2 roundtrip contract test',
      confirm: true,
    });
    assert.ok(suppressCall.payload && typeof suppressCall.payload === 'object');

    // ------------------------------------------------------------------
    // 4. RECALL: exact handle, tag handle, free-text query, detail_level="full"
    // ------------------------------------------------------------------
    const recallExact = await hookWrappedToolCall('recall', {
      handle: decisionId,
    });
    assert.ok(
      JSON.stringify(recallExact.payload).includes(decisionId),
      `recall(exact handle) must return ${decisionId}: ${JSON.stringify(recallExact.payload)}`
    );

    const recallTag = await hookWrappedToolCall('recall', {
      handle: 'roundtrip-tag',
    });
    assert.ok(
      JSON.stringify(recallTag.payload).includes(decisionId),
      `recall(tag handle) must resolve roundtrip-tag: ${JSON.stringify(recallTag.payload)}`
    );

    const recallFreeText = await hookWrappedToolCall(
      'recall',
      { query: 'Call Coach scan_limit receipt' },
      { allowStructuredError: 'handle_required' }
    );
    assert.equal(
      recallFreeText.effectiveArgs.limit,
      10,
      `Expected PreToolUse Call Coach [CC-003] to inject limit=10: ${JSON.stringify(recallFreeText.effectiveArgs)}`
    );
    assert.equal(
      recallFreeText.effectiveArgs.detail_level,
      'summary',
      `Expected PreToolUse Call Coach [CC-003] to inject detail_level="summary": ${JSON.stringify(recallFreeText.effectiveArgs)}`
    );

    const recallFull = await hookWrappedToolCall('recall', {
      handle: decisionId,
      detail_level: 'full',
    });
    assert.equal(recallFull.effectiveArgs.detail_level, 'full');
    assert.ok(
      JSON.stringify(recallFull.payload).includes('strip hook-injected walk defaults'),
      `recall(detail_level="full") must return full memory text: ${JSON.stringify(recallFull.payload)}`
    );

    // ------------------------------------------------------------------
    // 5. CAUSAL_WALK: walk, fence, prove (verifying PreToolUse scan_limit!), why_not
    // ------------------------------------------------------------------
    const walkCall = await hookWrappedToolCall('causal_walk', {
      action: 'walk',
      from_handle: factId,
    });
    assert.equal(
      walkCall.effectiveArgs.scan_limit,
      500,
      `Expected PreToolUse Call Coach [CC-005] to inject scan_limit=500 on walk: ${JSON.stringify(walkCall.effectiveArgs)}`
    );
    assert.ok(
      JSON.stringify(walkCall.payload).includes(decisionId),
      `causal_walk(walk) from ${factId} must reach ${decisionId}: ${JSON.stringify(walkCall.payload)}`
    );

    const fenceCall = await hookWrappedToolCall('causal_walk', {
      action: 'fence',
      repoPath: sb.repoDir,
      targets: ['src/lib.rs'],
    });
    assert.equal(fenceCall.effectiveArgs.scan_limit, 500);
    assert.equal(fenceCall.payload.action, 'fence');

    const proveCall = await hookWrappedToolCall('causal_walk', {
      action: 'prove',
      repoPath: sb.repoDir,
      out: 'none',
    });
    assert.equal(
      proveCall.effectiveArgs.scan_limit,
      500,
      `PreToolUse Call Coach [CC-005] must have injected scan_limit=500 on prove to exercise the regression: ${JSON.stringify(proveCall.effectiveArgs)}`
    );
    assert.equal(
      proveCall.payload.action,
      'prove',
      `causal_walk(prove) must succeed after PreToolUse injected scan_limit: ${JSON.stringify(proveCall.payload)}`
    );
    assert.equal(proveCall.payload.commit, sb.headSha);

    const whyNotCall = await hookWrappedToolCall('causal_walk', {
      action: 'why_not',
      from_handle: decisionId,
      expected_id: factId,
    });
    assert.equal(whyNotCall.effectiveArgs.scan_limit, 500);
    assert.equal(whyNotCall.payload.action, 'why_not');

    // ------------------------------------------------------------------
    // 6. PRECEDENT: stops, scan_secrets, verify_log
    // ------------------------------------------------------------------
    const stopsCall = await hookWrappedToolCall('precedent', {
      query: 'stops',
    });
    assert.equal(stopsCall.payload.tool, 'precedent');
    assert.ok(Array.isArray(stopsCall.payload.items));

    const secretsCall = await hookWrappedToolCall('precedent', {
      query: 'scan_secrets',
    });
    assert.equal(secretsCall.payload.action, 'scan_secrets');
    assert.equal(typeof secretsCall.payload.findings_count, 'number');

    const verifyLogCall = await hookWrappedToolCall('precedent', {
      query: 'verify_log',
    });
    assert.ok(verifyLogCall.payload && typeof verifyLogCall.payload === 'object');

    // ------------------------------------------------------------------
    // 7. SESSION END: memory_hook event="end" + project preview
    // ------------------------------------------------------------------
    const projectCall = await hookWrappedToolCall('session', {
      action: 'project',
      format: 'claude-md',
      root: sb.repoDir,
      write: false,
    });
    assert.ok(projectCall.payload && typeof projectCall.payload === 'object');

    const sessionEndCall = await hookWrappedToolCall('session', {
      action: 'start',
      memory_hook: {
        event: 'end',
        session: sessionId,
        host: 'antigravity',
      },
    });
    assert.ok(sessionEndCall.payload && typeof sessionEndCall.payload === 'object');
  });
});
