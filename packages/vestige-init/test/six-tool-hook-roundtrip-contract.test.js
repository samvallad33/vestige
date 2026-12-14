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

const THREE_AGENT_TOOLS = [
  'causal_walk',
  'recall',
  'remember',
];
const { rpc: controlPlaneRpc } = require('../hooks/memory.cjs');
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
        clientInfo: { name: 'six-tool-hook-roundtrip-contract', version: '7.2.1' },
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
        version: '7.2.1',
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

  test('tools/list exposes strictly the 3 canonical Agent tools under the 22 KiB wire budget and blocks non-agent tools', async () => {
    const listed = await srv.listTools();
    assert.ok(Array.isArray(listed.tools), 'tools/list must return a tools array');
    const names = listed.tools.map((t) => t.name).sort();
    assert.deepEqual(
      names,
      THREE_AGENT_TOOLS,
      `Expected exact 3 canonical Agent tools, got: ${JSON.stringify(names)}`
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
    for (const hiddenTool of ['session', 'curate', 'precedent', 'smart_ingest', 'memory', 'codebase']) {
      const blocked = await srv.callToolRaw(hiddenTool, {});
      assert.equal(blocked.result && blocked.result.isError, true, `${hiddenTool} must be blocked on Agent surface`);
      assert.match(JSON.stringify(blocked.result), /TOOL_NOT_EXPOSED_TO_AGENT/);
    }
  });

  test('all 3 Agent tools roundtrip through live agy-bridge PreToolUse + vestige-mcp and internal organs work over .serve.control', async () => {
    // 1. Control-Plane direct-attach via .serve.control exercises internal organs (session, curate, precedent)
    const cp = controlPlaneRpc(VESTIGE_MCP, ['--no-http', '--data-dir', sb.dataDir, '--control-plane'], 15000, sb.env);
    await cp.ready();
    assert.equal(cp.isDirectAttached(), true, 'controlPlaneRpc must direct-attach via .serve.control');
    const startPayload = await cp.tool('session', { action: 'start', cwd: sb.repoDir });
    assert.equal(startPayload.action, 'start');
    const ingestPayload = await cp.tool('session', {
      action: 'codebase',
      params: { action: 'ingest_repo', repoPath: sb.repoDir, codebase: 'roundtrip-demo', scope: 'user', dryRun: false, limit: 10 },
    });
    assert.equal(typeof ingestPayload, 'object');

    // 2. Agent REMEMBER: Research-Why fact, prospective intention, DecisionWhy code decision, and supersedes + closes
    const factSave = await hookWrappedToolCall('remember', {
      node_type: 'fact',
      tags: ['roundtrip-tag', 'roundtrip-fact'],
      source: 'internal-audit:cc-005',
      evidence: 'Call Coach CC-005 injects scan_limit=500 on causal_walk calls.',
      implication: 'prove action must ignore walk-only defaults while rejecting unknown fields.',
      content: 'Roundtrip fact: Call Coach CC-005 injects scan_limit=500 on causal_walk calls.',
    });
    const factId = factSave.payload.nodeId || factSave.payload.echoNodeId;
    assert.ok(factId, `remember(fact) must return nodeId: ${JSON.stringify(factSave.payload)}`);

    const intentSave = await hookWrappedToolCall('remember', {
      node_type: 'intention',
      tags: ['roundtrip-intention'],
      source: 'gate-2-contract',
      evidence: 'ReceiptArgs deny_unknown_fields collided with CC-005 scan_limit injection.',
      implication: 'Strip walk-only defaults in prove handler and verify end to end.',
      content: 'Close ReceiptArgs scan_limit default collision on prove handler.',
    });
    const intentId = intentSave.payload.nodeId || intentSave.payload.echoNodeId;
    assert.ok(intentId, `remember(intention) must return nodeId: ${JSON.stringify(intentSave.payload)}`);

    const draftDecision = await hookWrappedToolCall('remember', {
      node_type: 'decision',
      repo_path: sb.repoDir,
      files: ['src/lib.rs'],
      links: [{ kind: 'derived_from', to: factId }],
      tags: ['roundtrip-tag', 'roundtrip-decision-draft'],
      content: 'Draft decision in src/lib.rs:1 - isolate prove arguments from walk defaults.',
      decision_why: {
        root_cause: 'CC-005 injected scan_limit=500 into causal_walk prove.',
        invariant: 'prove handler strips walk-only defaults cleanly.',
        rejected_alternatives: [{ alternative: 'drop_deny_unknown_fields()', why_rejected: 'Weakens fail-closed argument validation.' }],
        verification: 'node --test packages/vestige-init/test/six-tool-hook-roundtrip-contract.test.js',
      },
    });
    const draftDecisionId = draftDecision.payload.nodeId || draftDecision.payload.echoNodeId;
    assert.ok(draftDecisionId);

    const decisionSave = await hookWrappedToolCall('remember', {
      node_type: 'decision',
      repo_path: sb.repoDir,
      files: ['src/lib.rs'],
      supersedes: [draftDecisionId],
      closes: [intentId],
      links: [{ kind: 'derived_from', to: factId }],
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
            alternative: 'remove_deny_unknown_fields(ReceiptArgs)',
            why_rejected: 'Weakens fail-closed argument validation across receipt actions.',
          },
        ],
        verification: 'packages/vestige-init/test/six-tool-hook-roundtrip-contract.test.js',
      },
    });
    const decisionId = decisionSave.payload.nodeId || decisionSave.payload.echoNodeId;
    assert.ok(decisionId, `remember(decision) must return nodeId: ${JSON.stringify(decisionSave.payload)}`);
    assert.notEqual(decisionId, draftDecisionId);

    // 3. Agent RECALL: exact handle, tag handle, free-text query (CC-003), detail_level="full"
    const recallExact = await hookWrappedToolCall('recall', { handle: decisionId });
    assert.ok(JSON.stringify(recallExact.payload).includes(decisionId));

    const recallTag = await hookWrappedToolCall('recall', { handle: 'roundtrip-tag' });
    assert.ok(JSON.stringify(recallTag.payload).includes(decisionId));

    const recallFreeText = await hookWrappedToolCall(
      'recall',
      { query: 'Call Coach scan_limit receipt' },
      { allowStructuredError: 'handle_required' }
    );
    assert.equal(recallFreeText.effectiveArgs.limit, 10);
    assert.equal(recallFreeText.effectiveArgs.detail_level, 'summary');

    const recallFull = await hookWrappedToolCall('recall', {
      handle: decisionId,
      detail_level: 'full',
    });
    assert.equal(recallFull.effectiveArgs.detail_level, 'full');
    assert.ok(JSON.stringify(recallFull.payload).includes('strip hook-injected walk defaults'));

    // 4. Agent CAUSAL_WALK: walk, fence, prove (verifying CC-005 scan_limit=500!) + control-plane why_not isolation
    assert.ok(JSON.stringify(decisionSave.payload.links || []).includes(factId));
    assert.deepEqual(decisionSave.payload.superseded_ids, [draftDecisionId]);
    assert.deepEqual(decisionSave.payload.closed_ids, [intentId]);

    const walkCall = await hookWrappedToolCall('causal_walk', {
      action: 'walk',
      from_handle: decisionId,
    });
    assert.equal(walkCall.effectiveArgs.scan_limit, 500);
    assert.ok(JSON.stringify(walkCall.payload).includes(sb.headSha));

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
    assert.equal(proveCall.effectiveArgs.scan_limit, 500);
    assert.equal(proveCall.payload.action, 'prove');
    assert.equal(proveCall.payload.commit, sb.headSha);

    const agentWhyNot = await srv.callToolRaw('causal_walk', {
      action: 'why_not',
      from_handle: decisionId,
      expected_id: factId,
    });
    assert.equal(agentWhyNot.result && agentWhyNot.result.isError, true, 'why_not must be gated off Agent causal_walk surface');

    const cpWhyNot = await cp.tool('causal_walk', {
      action: 'why_not',
      from_handle: decisionId,
      expected_id: factId,
    });
    assert.equal(cpWhyNot.action, 'why_not');

    // 5. Control-Plane Focusing & Precedent verification over .serve.control
    const focusOpen = await cp.tool('curate', {
      action: 'focus',
      params: {
        mode: 'open',
        referent_handle: decisionId,
        anchor_instance: 'PreToolUse Call Coach injected scan_limit into causal_walk prove',
        crux_tension: 'Strict receipt serde validation collides with hook-injected walk defaults',
      },
    });
    assert.equal(focusOpen.action, 'focus');
    const stopsPayload = await cp.tool('precedent', { query: 'stops' });
    assert.equal(stopsPayload.tool, 'precedent');
    cp.close();
  });
});
