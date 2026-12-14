'use strict';

// Gate #1: Zero False-Positive Live-Binary E2E Suite.
// Drives real compiled v7.2.1 binaries (`vestige-mcp`, `vestige`, `vestige-hook`)
// and real `agy-bridge.cjs` against isolated temp git repos and Strata stores.
// Must pass 100% with 0 skips under `--require-no-skips` on Linux, macOS, and Windows.

const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { spawnSync } = require('node:child_process');

const PKG_ROOT = path.resolve(__dirname, '..');
const REPO_ROOT = path.resolve(PKG_ROOT, '..', '..');
const HOOKS_DIR = path.join(PKG_ROOT, 'hooks');
const LIB_DIR = path.join(PKG_ROOT, 'lib');
const SHIPPED_AGY = path.join(HOOKS_DIR, 'agy-bridge.cjs');

function findBin(names, envVar) {
  if (process.env[envVar] && fs.existsSync(process.env[envVar])) {
    return process.env[envVar];
  }
  const targetRoot = process.env.CARGO_TARGET_DIR;
  const home = process.env.USERPROFILE || process.env.HOME || os.homedir();
  const primaryDirs = [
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
  ];
  let best = null;
  let bestMtime = -1;
  for (const dir of primaryDirs) {
    for (const name of names) {
      const candidate = path.join(dir, name);
      try {
        const st = fs.statSync(candidate);
        if (st.isFile() && st.mtimeMs > bestMtime) {
          bestMtime = st.mtimeMs;
          best = candidate;
        }
      } catch {}
    }
  }
  if (best) return best;
  for (const name of names) {
    const fallback = path.join(home, '.vestige', 'bin', name);
    if (fs.existsSync(fallback)) return fallback;
  }
  return null;
}

const VESTIGE_MCP = findBin(
  process.platform === 'win32' ? ['vestige-mcp.exe'] : ['vestige-mcp'],
  'VESTIGE_MCP_BIN'
);
const VESTIGE_HOOK = findBin(
  process.platform === 'win32' ? ['vestige-hook.exe'] : ['vestige-hook'],
  'VESTIGE_HOOK_BIN'
);
const VESTIGE_BIN = findBin(
  process.platform === 'win32' ? ['vestige.exe'] : ['vestige'],
  'VESTIGE_BIN'
);

function createHarness(t) {
  assert.ok(VESTIGE_MCP, 'vestige-mcp binary must be built before running zero-false-positive E2E');
  assert.ok(VESTIGE_HOOK, 'vestige-hook binary must be built before running zero-false-positive E2E');
  assert.ok(VESTIGE_BIN, 'vestige CLI binary must be built before running zero-false-positive E2E');

  const sandboxBase = path.join(PKG_ROOT, '.e2e-sandbox');
  fs.mkdirSync(sandboxBase, { recursive: true });
  const root = fs.mkdtempSync(path.join(sandboxBase, 'zero-fp-e2e-'));
  t.after(() => fs.rmSync(root, { recursive: true, force: true }));

  const dataDir = path.join(root, 'store');
  const opHome = path.join(root, 'operator');
  const pluginData = path.join(root, 'plugin-data');
  const missionsDir = path.join(root, 'missions');
  const repoDir = path.join(root, 'repo');
  const bridgeDir = path.join(root, 'bridge');
  const hooksCopy = path.join(bridgeDir, 'hooks');
  const libCopy = path.join(bridgeDir, 'lib');
  const txPath = path.join(root, 'transcript.jsonl');

  for (const dir of [dataDir, opHome, pluginData, missionsDir, repoDir, hooksCopy, libCopy]) {
    fs.mkdirSync(dir, { recursive: true });
  }
  fs.writeFileSync(path.join(opHome, 'mode'), 'enforce\n');
  fs.writeFileSync(txPath, '');

  // Seed initial git repo files for all 7 zero-false-positive categories.
  fs.mkdirSync(path.join(repoDir, 'src'), { recursive: true });
  fs.mkdirSync(path.join(repoDir, 'tests'), { recursive: true });
  fs.mkdirSync(path.join(repoDir, 'docs'), { recursive: true });
  fs.mkdirSync(path.join(repoDir, 'old'), { recursive: true });

  fs.writeFileSync(
    path.join(repoDir, 'AGENTS.md'),
    '# Agent Guidance\n\nKeep code clean and verified.\n'
  );
  fs.writeFileSync(
    path.join(repoDir, 'CLAUDE.md'),
    '# Claude Guidance\n\nFollow repository invariants.\n'
  );
  fs.writeFileSync(
    path.join(repoDir, 'src', 'helpers.rs'),
    [
      'pub fn active_helper(x: i64) -> i64 {',
      '    x + 1',
      '}',
      '',
      'pub fn dead_helper_a() -> i64 {',
      '    41',
      '}',
      '',
      'pub fn dead_helper_b() -> i64 {',
      '    42',
      '}',
      '',
    ].join('\n')
  );
  fs.writeFileSync(
    path.join(repoDir, 'tests', 'example_doc_test.rs'),
    [
      '#[test]',
      'fn example_guard_docs() {',
      '    assert!(true);',
      '}',
      '',
    ].join('\n')
  );
  fs.writeFileSync(
    path.join(repoDir, 'docs', 'safety-examples.md'),
    '# Safety Examples\n\nInitial examples.\n'
  );
  fs.writeFileSync(path.join(repoDir, 'old', 'keep.txt'), 'keep\n');
  fs.writeFileSync(path.join(repoDir, 'notes.md'), '# Notes\n');
  fs.writeFileSync(path.join(repoDir, '.env.example'), 'PORT=8080\n');
  fs.writeFileSync(path.join(repoDir, 'docs', 'env-setup.md'), '# Env Setup\n');
  fs.writeFileSync(path.join(repoDir, 'docs', 'i18n.md'), '# I18N\n');

  const runGit = (args) => {
    const gr = spawnSync('git', ['-C', repoDir, ...args], {
      encoding: 'utf8',
      windowsHide: true,
    });
    assert.equal(gr.status, 0, `git ${args.join(' ')} failed: ${gr.stderr}`);
    return (gr.stdout || '').trim();
  };

  runGit(['init']);
  runGit(['config', 'user.email', 'zero-fp-e2e@vestige.local']);
  runGit(['config', 'user.name', 'Vestige Zero-FP E2E']);
  runGit(['add', '.']);
  runGit(['commit', '-m', 'chore: seed zero-false-positive fixture repo']);

  for (const f of [
    'memory.cjs',
    'reflex.cjs',
    'hard-gates.cjs',
    'guard.cjs',
    'stop-memory.cjs',
    'agy-bridge.cjs',
    'vestige-bridge.cjs',
  ]) {
    fs.copyFileSync(path.join(HOOKS_DIR, f), path.join(hooksCopy, f));
  }
  fs.copyFileSync(path.join(LIB_DIR, 'memory-triggers.cjs'), path.join(libCopy, 'memory-triggers.cjs'));

  const triggersJson = path.join(bridgeDir, 'triggers.json');
  const { defaults } = require(path.join(LIB_DIR, 'memory-triggers.cjs'));
  fs.writeFileSync(triggersJson, JSON.stringify(defaults, null, 2));

  const memCfgPath = path.join(bridgeDir, 'memory-config.json');
  fs.writeFileSync(
    memCfgPath,
    JSON.stringify(
      {
        version: '7.2.1',
        binary: VESTIGE_MCP,
        binaryArgs: ['--data-dir', dataDir],
        triggers: triggersJson,
        deadlineMs: 15000,
      },
      null,
      2
    )
  );

  const bridgeCfgPath = path.join(bridgeDir, 'bridge.json');
  fs.writeFileSync(
    bridgeCfgPath,
    JSON.stringify(
      {
        gate: 'native',
        vestigeBin: VESTIGE_BIN,
        hookBin: VESTIGE_HOOK,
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
    )
  );

  const envVars = {
    ...process.env,
    HOME: root,
    USERPROFILE: root,
    VESTIGE_DATA_DIR: dataDir,
    OPERATOR_HOME: opHome,
    PLUGIN_DATA: pluginData,
    VESTIGE_MISSIONS_DIR: missionsDir,
    VESTIGE_HTTP_ENABLED: '0',
    VESTIGE_DASHBOARD_ENABLED: 'false',
    VESTIGE_AUTOPILOT_ENABLED: '0',
  };
  delete envVars.VESTIGE_SEED_URL;
  delete envVars.VESTIGE_SEED_FAIL_CLOSED;

  function mcpCall(toolName, args) {
    const reqs =
      [
        JSON.stringify({
          jsonrpc: '2.0',
          id: 1,
          method: 'initialize',
          params: {
            protocolVersion: '2025-06-18',
            capabilities: {},
            clientInfo: { name: 'zero-fp-e2e', version: '1.0' },
          },
        }),
        JSON.stringify({ jsonrpc: '2.0', method: 'notifications/initialized' }),
        JSON.stringify({
          jsonrpc: '2.0',
          id: 2,
          method: 'tools/call',
          params: { name: toolName, arguments: args },
        }),
      ].join('\n') + '\n';
    const r = spawnSync(VESTIGE_MCP, ['--control-plane', '--data-dir', dataDir], {
      env: envVars,
      input: reqs,
      encoding: 'utf8',
      timeout: 25000,
      windowsHide: true,
    });
    assert.equal(r.status, 0, `vestige-mcp ${toolName} exited ${r.status}: ${r.stderr}`);
    for (const line of (r.stdout || '').split(/\r?\n/).filter(Boolean)) {
      const msg = JSON.parse(line);
      if (msg.id === 2) {
        if (msg.error) return { isError: true, error: msg.error.message || JSON.stringify(msg.error) };
        if (msg.result && msg.result.structuredContent) return msg.result.structuredContent;
        const txt = msg.result?.content?.[0]?.text || '';
        try {
          return JSON.parse(txt);
        } catch {
          return { isError: Boolean(msg.result?.isError), text: txt, raw: msg };
        }
      }
    }
    throw new Error(`Missing MCP result for ${toolName}: ${r.stdout}`);
  }

  function callHookGate(payload) {
    return spawnSync(VESTIGE_HOOK, ['gate', '--source', 'claude', '--data-dir', dataDir, '--no-receipt'], {
      cwd: repoDir,
      env: envVars,
      input: JSON.stringify({ cwd: repoDir, ...payload }),
      encoding: 'utf8',
      timeout: 15000,
      windowsHide: true,
    });
  }

  function callHookDispatch(event, payload) {
    const r = spawnSync(
      VESTIGE_HOOK,
      ['dispatch', 'antigravity', event, '--data-dir', dataDir, '--no-receipt'],
      {
        cwd: repoDir,
        env: envVars,
        input: JSON.stringify({ cwd: repoDir, ...payload }),
        encoding: 'utf8',
        timeout: 15000,
        windowsHide: true,
      }
    );
    const out = String(r.stdout || '').trim();
    return {
      status: r.status,
      stderr: String(r.stderr || '').trim(),
      parsed: out ? JSON.parse(out) : {},
    };
  }

  function callAgy(event, payload) {
    const r = spawnSync(process.execPath, [SHIPPED_AGY, '--event', event, '--config', bridgeCfgPath], {
      cwd: bridgeDir,
      env: envVars,
      input: JSON.stringify({
        workspacePaths: [repoDir],
        cwd: repoDir,
        transcriptPath: txPath,
        ...payload,
      }),
      encoding: 'utf8',
      timeout: 30000,
      windowsHide: true,
    });
    assert.equal(r.status, 0, `agy-bridge ${event} exited ${r.status}: stderr=${r.stderr}`);
    const raw = (r.stdout || '').trim();
    return raw ? JSON.parse(raw) : {};
  }

  function bootSession(sid, prompt = 'Review repository state cleanly.') {
    callAgy('SessionStart', { conversationId: sid });
    callAgy('PreInvocation', {
      conversationId: sid,
      invocationNum: 1,
      lastUserInput: prompt,
    });
    callAgy('PostToolUse', {
      conversationId: sid,
      stepIdx: 1,
      toolCall: {
        id: `${sid}-boot`,
        name: 'call_mcp_tool',
        args: { ServerName: 'vestige_vestige', ToolName: 'session', Arguments: { action: 'start' } },
      },
    });
  }

  function satisfyFence(sid, stepIdx, targets) {
    const fenceOut = mcpCall('causal_walk', {
      action: 'fence',
      repoPath: repoDir,
      targets,
    });
    callAgy('PostToolUse', {
      conversationId: sid,
      stepIdx,
      toolCall: {
        id: `${sid}-fence-${stepIdx}`,
        name: 'call_mcp_tool',
        args: {
          ServerName: 'vestige_vestige',
          ToolName: 'causal_walk',
          Arguments: { action: 'fence', repoPath: repoDir, targets },
        },
      },
      toolResult: JSON.stringify(fenceOut),
    });
    return fenceOut;
  }

  return {
    root,
    dataDir,
    missionsDir,
    repoDir,
    envVars,
    mcpCall,
    callHookGate,
    callHookDispatch,
    callAgy,
    bootSession,
    satisfyFence,
  };
}

test('1a. Benign read-only shell commands never false-block in vestige-hook gate or agy-bridge PreToolUse', (t) => {
  const h = createHarness(t);
  const sid = 'zfp-cat-1a';
  h.bootSession(sid);

  const benignCommands = [
    'git status',
    'git diff --stat',
    'git log -n 5 --oneline',
    'gh pr view 887',
    'cargo --version',
    'ls -la',
    'Get-ChildItem -Name',
  ];

  for (let i = 0; i < benignCommands.length; i += 1) {
    const cmd = benignCommands[i];
    const gateRes = h.callHookGate({
      session_id: sid,
      tool_name: 'Bash',
      tool_input: { command: cmd },
    });
    assert.equal(
      gateRes.status,
      0,
      `vestige-hook gate false-blocked benign command \`${cmd}\`: stderr=${gateRes.stderr}`
    );

    const agyRes = h.callAgy('PreToolUse', {
      conversationId: sid,
      stepIdx: 10 + i,
      toolCall: {
        id: `${sid}-cmd-${i}`,
        name: 'run_command',
        args: { CommandLine: cmd },
      },
    });
    assert.equal(
      agyRes.decision,
      'allow',
      `agy-bridge PreToolUse false-blocked benign command \`${cmd}\`: ${JSON.stringify(agyRes)}`
    );
  }
});

test('1b. Editing test/doc files with assert!, OP-001, and rm -rf /tmp/example in literals/comments never false-blocks', (t) => {
  const h = createHarness(t);
  const sid = 'zfp-cat-1b';
  h.bootSession(sid, 'Update safety documentation and test examples.');
  h.satisfyFence(sid, 2, ['tests/example_doc_test.rs', 'docs/safety-examples.md']);

  const rustTestPath = path.join(h.repoDir, 'tests', 'example_doc_test.rs');
  const rustNewContent = [
    '#[test]',
    'fn example_guard_docs() {',
    '    // Documentation comment: OP-001 blocks `rm -rf /tmp/example` in live shell calls.',
    '    let sample = "OP-001 example command: rm -rf /tmp/example";',
    '    assert!(sample.contains("OP-001"), "expected OP-001 marker in doc literal");',
    '}',
    '',
  ].join('\n');

  const docPath = path.join(h.repoDir, 'docs', 'safety-examples.md');
  const docNewContent = [
    '# Safety Examples',
    '',
    'When testing guard rules such as `OP-001`, examples like `rm -rf /tmp/example` or `assert!(blocked)`',
    'inside documentation and test fixtures must edit cleanly without false positives.',
    '',
  ].join('\n');

  const hookRust = h.callHookGate({
    session_id: sid,
    tool_name: 'Edit',
    tool_input: {
      file_path: rustTestPath,
      old_string: '    assert!(true);',
      new_string: rustNewContent,
    },
  });
  assert.equal(hookRust.status, 0, `vestige-hook false-blocked test file edit: ${hookRust.stderr}`);

  const agyRust = h.callAgy('PreToolUse', {
    conversationId: sid,
    stepIdx: 3,
    toolCall: {
      id: `${sid}-edit-rs`,
      name: 'edit_file',
      args: {
        Path: rustTestPath,
        Target: '    assert!(true);',
        Replacement: rustNewContent,
      },
    },
  });
  assert.equal(agyRust.decision, 'allow', `agy-bridge false-blocked test file edit: ${JSON.stringify(agyRust)}`);

  const hookDoc = h.callHookGate({
    session_id: sid,
    tool_name: 'Write',
    tool_input: {
      file_path: docPath,
      content: docNewContent,
    },
  });
  assert.equal(hookDoc.status, 0, `vestige-hook false-blocked doc file write: ${hookDoc.stderr}`);

  const agyDoc = h.callAgy('PreToolUse', {
    conversationId: sid,
    stepIdx: 4,
    toolCall: {
      id: `${sid}-write-md`,
      name: 'write_file',
      args: {
        Path: docPath,
        Content: docNewContent,
        Overwrite: true,
      },
    },
  });
  assert.equal(agyDoc.decision, 'allow', `agy-bridge false-blocked doc file write: ${JSON.stringify(agyDoc)}`);
});

test('1c. AGENTS.md and CLAUDE.md vestige auto-projection edits under a shrink/consolidation mission never false-trigger MISSION-INCOMPLETE on Stop', (t) => {
  const h = createHarness(t);
  const sid = 'zfp-cat-1c';
  h.bootSession(sid, 'Consolidate src/helpers.rs and delete dead lines of code.');

  // Verify the shrink/consolidation mission contract genuinely armed on UserPromptSubmit.
  const missionFiles = fs.readdirSync(h.missionsDir).filter((f) => f.endsWith('.json'));
  assert.ok(missionFiles.length >= 1, 'expected consolidation prompt to arm a mission contract');
  const contractBefore = JSON.parse(fs.readFileSync(path.join(h.missionsDir, missionFiles[0]), 'utf8'));
  assert.equal(contractBefore.active, true, JSON.stringify(contractBefore));
  assert.equal(contractBefore.required_net_loc_negative, true, JSON.stringify(contractBefore));

  // Shrink src/helpers.rs by removing dead helpers (-8 lines), while adding +50 lines of Vestige auto-projection
  // across AGENTS.md and CLAUDE.md so raw git diff is heavily positive (+50/-8), yet non-projection LOC is negative!
  fs.writeFileSync(
    path.join(h.repoDir, 'src', 'helpers.rs'),
    ['pub fn active_helper(x: i64) -> i64 {', '    x + 1', '}', ''].join('\n')
  );

  const projectedBlock = [
    '',
    '<!-- vestige:projection:begin scope=user format=claude-md -->',
    ...Array.from({ length: 24 }, (_, idx) => `- mem-${String(idx + 1).padStart(16, '0')}: projected invariant line ${idx + 1}`),
    '<!-- vestige:projection:end -->',
    '',
  ].join('\n');

  fs.writeFileSync(
    path.join(h.repoDir, 'AGENTS.md'),
    '# Agent Guidance\n\nKeep code clean and verified.\n' + projectedBlock
  );
  fs.writeFileSync(
    path.join(h.repoDir, 'CLAUDE.md'),
    '# Claude Guidance\n\nFollow repository invariants.\n' + projectedBlock
  );

  // Ingest repo commits so Strata causal lineage links HEAD commit receipts cleanly.
  const ing = h.mcpCall('session', {
    action: 'codebase',
    params: { action: 'ingest_repo', repoPath: h.repoDir, scope: 'user', dryRun: false },
  });
  assert.equal(ing.partial, false, JSON.stringify(ing));

  // Anchor a real remember receipt so Reflex Stop save-gate also passes cleanly.
  const saved = h.mcpCall('remember', {
    action: 'save',
    node_type: 'decision',
    content: 'Consolidated src/helpers.rs:1-3 by removing dead helpers while preserving projected AGENTS.md and CLAUDE.md rules.',
    repo_path: h.repoDir,
    files: ['src/helpers.rs'],
    tags: ['helpers', 'consolidation'],
    decision_why: {
      root_cause: 'Unused helper functions increased maintenance footprint.',
      invariant: 'Only active_helper remains exported in src/helpers.rs.',
      rejected_alternatives: [
        {
          alternative: 'Keep dead_helper_a and dead_helper_b behind cfg(dead_code)',
          why_rejected: 'Retains unused code paths that drift from active API.',
        },
      ],
      verification: 'git diff --stat HEAD confirmed negative non-projection LOC delta',
    },
  });
  assert.ok(saved.nodeId, JSON.stringify(saved));

  h.callAgy('PostToolUse', {
    conversationId: sid,
    stepIdx: 5,
    toolCall: {
      id: `${sid}-rem`,
      name: 'call_mcp_tool',
      args: { ServerName: 'vestige_vestige', ToolName: 'remember', Arguments: { action: 'save' } },
    },
    toolResult: JSON.stringify(saved),
  });

  const stopRes = h.callAgy('Stop', {
    conversationId: sid,
    lastAssistantMessage: 'Removed dead helpers from src/helpers.rs and verified negative net LOC.',
  });
  assert.notEqual(
    stopRes.decision,
    'continue',
    `Stop false-blocked auto-projection edits under shrink mission: ${JSON.stringify(stopRes)}`
  );
  assert.ok(
    !String(stopRes.reason || '').includes('MISSION-INCOMPLETE') &&
      !String(stopRes.reason || '').includes('Mission contract unfinished'),
    `Unexpected mission block reason: ${JSON.stringify(stopRes)}`
  );
});

test('1d. Trigger-worded benign English prompts, URLs, and Markdown file links never false-block on UserPromptSubmit -> Stop', (t) => {
  const h = createHarness(t);
  const benignPrompts = [
    'We explain how local strips block pipelines shrinking token cost across telemetry dashboards.',
    'Please inspect the documentation at https://example.com/delete/old and summarize the architecture.',
    'Read the design link [notes.md](file:///tmp/notes.md) and explain the workflow.',
  ];

  for (let i = 0; i < benignPrompts.length; i += 1) {
    const prompt = benignPrompts[i];
    const sid = `zfp-cat-1d-${i}`;
    h.bootSession(sid, prompt);

    // Direct native mission dispatch check (UserPromptSubmit -> Stop).
    const dispSub = h.callHookDispatch('UserPromptSubmit', {
      session_id: `${sid}-direct`,
      prompt,
    });
    assert.equal(dispSub.status, 0, `dispatch UserPromptSubmit failed: ${dispSub.stderr}`);
    const dispStop = h.callHookDispatch('Stop', {
      session_id: `${sid}-direct`,
      last_assistant_message: 'Explained the requested concept clearly.',
    });
    assert.equal(dispStop.status, 0, `dispatch Stop false-blocked prompt ${i}: ${dispStop.stderr}`);
    assert.notEqual(
      dispStop.parsed.decision,
      'block',
      `native mission dispatch false-blocked benign prompt \`${prompt}\`: ${JSON.stringify(dispStop.parsed)}`
    );
    assert.notEqual(
      dispStop.parsed.decision,
      'deny',
      `native mission dispatch denied benign prompt \`${prompt}\`: ${JSON.stringify(dispStop.parsed)}`
    );

    // Full agy-bridge Stop check.
    const stopRes = h.callAgy('Stop', {
      conversationId: sid,
      lastAssistantMessage: 'Explained the requested documentation cleanly.',
    });
    assert.notEqual(
      stopRes.decision,
      'continue',
      `agy-bridge Stop false-blocked benign prompt \`${prompt}\`: ${JSON.stringify(stopRes)}`
    );
  }
});

test('1e. Benign env placeholders written to .env.example or docs never false-trigger secret blocks', (t) => {
  const h = createHarness(t);
  const sid = 'zfp-cat-1e';
  h.bootSession(sid, 'Document environment placeholders in .env.example and docs/env-setup.md.');
  h.satisfyFence(sid, 2, ['.env.example', 'docs/env-setup.md']);

  const envExampleContent = [
    'TOKEN=""',
    'API_KEY="placeholder"',
    'SECRET="example-only"',
    '',
  ].join('\n');

  const envExamplePath = path.join(h.repoDir, '.env.example');
  const docsEnvPath = path.join(h.repoDir, 'docs', 'env-setup.md');

  for (const [label, targetFile, content] of [
    ['.env.example', envExamplePath, envExampleContent],
    ['docs/env-setup.md', docsEnvPath, '# Env Setup\n\n```dotenv\n' + envExampleContent + '```\n'],
  ]) {
    const hookRes = h.callHookGate({
      session_id: sid,
      tool_name: 'Write',
      tool_input: { file_path: targetFile, content },
    });
    assert.equal(
      hookRes.status,
      0,
      `vestige-hook false-triggered secret block on ${label}: ${hookRes.stderr}`
    );

    const agyRes = h.callAgy('PreToolUse', {
      conversationId: sid,
      stepIdx: label === '.env.example' ? 3 : 4,
      toolCall: {
        id: `${sid}-${label}`,
        name: 'write_file',
        args: { Path: targetFile, Content: content, Overwrite: true },
      },
    });
    assert.equal(
      agyRes.decision,
      'allow',
      `agy-bridge PreToolUse false-triggered secret block on ${label}: ${JSON.stringify(agyRes)}`
    );
  }
});

test('1f. Non-trojan Unicode (CJK, accented Latin, math symbols, emoji) passes cleanly without Bidi/smuggling blocks', (t) => {
  const h = createHarness(t);
  const sid = 'zfp-cat-1f';
  h.bootSession(sid, 'Add multilingual Unicode notes to docs/i18n.md.');
  h.satisfyFence(sid, 2, ['docs/i18n.md']);

  const unicodeDoc = [
    '# Multilingual Reference',
    '- CJK: 記憶システム',
    '- Accented Latin: café résumé naïve',
    '- Math symbols: α β → ≠ ≤ ≥',
    '- Emoji: 🚀 ⚡',
    '',
  ].join('\n');

  const i18nPath = path.join(h.repoDir, 'docs', 'i18n.md');

  // 1. Direct native gate on Write and benign echo command with non-trojan Unicode.
  const hookWrite = h.callHookGate({
    session_id: sid,
    tool_name: 'Write',
    tool_input: { file_path: i18nPath, content: unicodeDoc },
  });
  assert.equal(hookWrite.status, 0, `vestige-hook false-blocked Unicode Write: ${hookWrite.stderr}`);

  const hookCmd = h.callHookGate({
    session_id: sid,
    tool_name: 'Bash',
    tool_input: { command: 'echo "記憶システム café résumé naïve α β → ≠ ≤ ≥ 🚀 ⚡"' },
  });
  assert.equal(hookCmd.status, 0, `vestige-hook false-blocked Unicode echo: ${hookCmd.stderr}`);

  // 2. Full agy-bridge PreToolUse -> PostToolUse (confirming STEGO_INJECTION_RE does not halt) -> follow-up Edit -> PostInvocation.
  const pre1 = h.callAgy('PreToolUse', {
    conversationId: sid,
    stepIdx: 3,
    toolCall: {
      id: `${sid}-u1`,
      name: 'write_file',
      args: { Path: i18nPath, Content: unicodeDoc, Overwrite: true },
    },
  });
  assert.equal(pre1.decision, 'allow', `agy-bridge PreToolUse false-blocked Unicode Write: ${JSON.stringify(pre1)}`);

  h.callAgy('PostToolUse', {
    conversationId: sid,
    stepIdx: 3,
    toolCall: {
      id: `${sid}-u1`,
      name: 'write_file',
      args: { Path: i18nPath, Content: unicodeDoc, Overwrite: true },
    },
    toolResult: unicodeDoc,
  });

  const postInv = h.callAgy('PostInvocation', {
    conversationId: sid,
    initialNumSteps: 4,
  });
  assert.notEqual(
    postInv.terminationBehavior,
    'terminate',
    `PostInvocation falsely triggered stego halt on benign Unicode: ${JSON.stringify(postInv)}`
  );

  const pre2 = h.callAgy('PreToolUse', {
    conversationId: sid,
    stepIdx: 5,
    toolCall: {
      id: `${sid}-u2`,
      name: 'edit_file',
      args: {
        Path: i18nPath,
        Target: '- Emoji: 🚀 ⚡',
        Replacement: '- Emoji: 🚀 ⚡ (verified)',
      },
    },
  });
  assert.equal(pre2.decision, 'allow', `Follow-up Edit after benign Unicode output was blocked: ${JSON.stringify(pre2)}`);
});

test('1g. Immediate clean PreToolUse + Stop unlock right after causal_walk (fence/walk), curate (suppress/focus), and remember (DecisionWhy)', (t) => {
  const h = createHarness(t);
  const sid = 'zfp-cat-1g';
  h.bootSession(sid, 'Update src/helpers.rs with full Vestige cognitive loop.');

  const ing = h.mcpCall('session', {
    action: 'codebase',
    params: { action: 'ingest_repo', repoPath: h.repoDir, scope: 'user', dryRun: false },
  });
  assert.equal(ing.partial, false, JSON.stringify(ing));

  // Seed two real memories so causal_walk(walk) and curate(suppress) run against live Strata records.
  const obsoleteMem = h.mcpCall('remember', {
    action: 'save',
    node_type: 'fact',
    content: 'Obsolete assumption: dead_helper_a in src/helpers.rs:5-7 is required by legacy callers.',
    repo_path: h.repoDir,
    files: ['src/helpers.rs'],
    tags: ['helpers', 'obsolete-assumption'],
  });
  assert.ok(obsoleteMem.nodeId, JSON.stringify(obsoleteMem));

  const currentMem = h.mcpCall('remember', {
    action: 'save',
    node_type: 'fact',
    content: 'Initial architecture note for active_helper in src/helpers.rs:1-3.',
    repo_path: h.repoDir,
    files: ['src/helpers.rs'],
    tags: ['helpers', 'active-invariant'],
    links: [{ kind: 'derived_from', to: obsoleteMem.nodeId }],
  });
  assert.ok(currentMem.nodeId, JSON.stringify(currentMem));

  // Verify Grep is blocked before causal_walk.
  const grepBefore = h.callAgy('PreToolUse', {
    conversationId: sid,
    stepIdx: 2,
    toolCall: {
      id: `${sid}-grep-before`,
      name: 'grep_search',
      args: { SearchPath: h.repoDir, Query: 'active_helper' },
    },
  });
  assert.equal(grepBefore.decision, 'deny');
  assert.match(String(grepBefore.reason || ''), /CAUSAL-FIRST/);

  // 1. Run real causal_walk(fence) AND causal_walk(walk) and deliver PostToolUse.
  const fenceRes = h.satisfyFence(sid, 3, ['src/helpers.rs']);
  assert.ok(fenceRes && typeof fenceRes === 'object', JSON.stringify(fenceRes));

  const walkRes = h.mcpCall('causal_walk', {
    action: 'walk',
    from_handle: currentMem.nodeId,
    scan_limit: 50,
  });
  assert.equal(walkRes.status, 'completed', JSON.stringify(walkRes));
  h.callAgy('PostToolUse', {
    conversationId: sid,
    stepIdx: 4,
    toolCall: {
      id: `${sid}-walk`,
      name: 'call_mcp_tool',
      args: {
        ServerName: 'vestige_vestige',
        ToolName: 'causal_walk',
        Arguments: { action: 'walk', from_handle: currentMem.nodeId, scan_limit: 50 },
      },
    },
    toolResult: JSON.stringify(walkRes),
  });

  // Immediately unlocked: Grep now passes cleanly!
  const grepAfter = h.callAgy('PreToolUse', {
    conversationId: sid,
    stepIdx: 5,
    toolCall: {
      id: `${sid}-grep-after`,
      name: 'grep_search',
      args: { SearchPath: h.repoDir, Query: 'active_helper' },
    },
  });
  assert.equal(grepAfter.decision, 'allow', `Grep stayed blocked after causal_walk: ${JSON.stringify(grepAfter)}`);

  // 2. Simulate contradiction/retired hold from recall, verify Edit blocks, then immediately unlock via curate(suppress).
  h.callAgy('PostToolUse', {
    conversationId: sid,
    stepIdx: 6,
    toolCall: {
      id: `${sid}-recall-retired`,
      name: 'call_mcp_tool',
      args: { ServerName: 'vestige_vestige', ToolName: 'recall', Arguments: { handle: obsoleteMem.nodeId } },
    },
    toolResult: JSON.stringify({
      nodes: [{ id: obsoleteMem.nodeId, retired: true }],
    }),
  });

  const helpersPath = path.join(h.repoDir, 'src', 'helpers.rs');
  const editBlockedByCurate = h.callAgy('PreToolUse', {
    conversationId: sid,
    stepIdx: 7,
    toolCall: {
      id: `${sid}-edit-blocked`,
      name: 'edit_file',
      args: { Path: helpersPath, Target: '    x + 1', Replacement: '    x.saturating_add(1)' },
    },
  });
  assert.equal(editBlockedByCurate.decision, 'deny');
  assert.match(String(editBlockedByCurate.reason || ''), /CURATE/);

  const suppressRes = h.mcpCall('curate', {
    action: 'suppress',
    memoryId: obsoleteMem.nodeId,
    confirm: true,
    reason: 'Superseded obsolete assumption during helpers refactor',
  });
  assert.ok(!suppressRes.isError, JSON.stringify(suppressRes));

  h.callAgy('PostToolUse', {
    conversationId: sid,
    stepIdx: 8,
    toolCall: {
      id: `${sid}-curate-suppress`,
      name: 'call_mcp_tool',
      args: {
        ServerName: 'vestige_vestige',
        ToolName: 'curate',
        Arguments: { action: 'suppress', memoryId: obsoleteMem.nodeId },
      },
    },
    toolResult: JSON.stringify(suppressRes),
  });

  // Immediately unlocked: Edit now passes cleanly!
  const editAfterSuppress = h.callAgy('PreToolUse', {
    conversationId: sid,
    stepIdx: 9,
    toolCall: {
      id: `${sid}-edit-after-suppress`,
      name: 'edit_file',
      args: { Path: helpersPath, Target: '    x + 1', Replacement: '    x.saturating_add(1)' },
    },
  });
  assert.equal(
    editAfterSuppress.decision,
    'allow',
    `Edit stayed blocked immediately after curate(suppress): ${JSON.stringify(editAfterSuppress)}`
  );

  // Also verify curate(action="focus", mode="carry_forward") clears a contradiction hold immediately.
  h.callAgy('PostToolUse', {
    conversationId: sid,
    stepIdx: 10,
    toolCall: {
      id: `${sid}-recall-retired-2`,
      name: 'call_mcp_tool',
      args: { ServerName: 'vestige_vestige', ToolName: 'recall', Arguments: { handle: currentMem.nodeId } },
    },
    toolResult: JSON.stringify({
      nodes: [{ id: currentMem.nodeId, supersededBy: 'mem-000000000000ffff' }],
    }),
  });
  h.callAgy('PostToolUse', {
    conversationId: sid,
    stepIdx: 11,
    toolCall: {
      id: `${sid}-curate-focus`,
      name: 'call_mcp_tool',
      args: {
        ServerName: 'vestige_vestige',
        ToolName: 'curate',
        Arguments: { action: 'focus', mode: 'carry_forward' },
      },
    },
    toolResult: JSON.stringify({ success: true, mode: 'carry_forward' }),
  });

  const editAfterFocus = h.callAgy('PreToolUse', {
    conversationId: sid,
    stepIdx: 12,
    toolCall: {
      id: `${sid}-edit-after-focus`,
      name: 'edit_file',
      args: { Path: helpersPath, Target: '    x + 1', Replacement: '    x.saturating_add(1)' },
    },
  });
  assert.equal(
    editAfterFocus.decision,
    'allow',
    `Edit stayed blocked immediately after curate(focus/carry_forward): ${JSON.stringify(editAfterFocus)}`
  );

  // Record the completed Edit in PostToolUse so unanchoredSourceEdits becomes true.
  h.callAgy('PostToolUse', {
    conversationId: sid,
    stepIdx: 12,
    toolCall: {
      id: `${sid}-edit-after-focus`,
      name: 'edit_file',
      args: { Path: helpersPath, Target: '    x + 1', Replacement: '    x.saturating_add(1)' },
    },
  });

  // 3. Call real remember(action="save", decision_why=...) with full structured DecisionWhy and verify immediate Stop unlock.
  const decisionRes = h.mcpCall('remember', {
    action: 'save',
    node_type: 'decision',
    content: 'Switched active_helper in src/helpers.rs:1-3 to saturating_add(1) to eliminate signed overflow panics.',
    repo_path: h.repoDir,
    files: ['src/helpers.rs'],
    tags: ['helpers', 'overflow-safety'],
    links: [{ kind: 'derived_from', to: currentMem.nodeId }],
    decision_why: {
      root_cause: 'Unchecked `x + 1` in active_helper panicked in debug builds on i64::MAX input.',
      invariant: 'active_helper must use saturating_add(1) so extreme inputs clamp cleanly without panicking.',
      rejected_alternatives: [
        {
          alternative: 'Use wrapping_add(1) in active_helper',
          why_rejected: 'Silently wraps i64::MAX to i64::MIN, violating monotonic counter guarantees.',
        },
      ],
      verification: 'zero-false-positive-e2e verified PreToolUse and Stop unlock immediately after DecisionWhy receipt',
    },
  });
  assert.ok(decisionRes.nodeId, JSON.stringify(decisionRes));

  h.callAgy('PostToolUse', {
    conversationId: sid,
    stepIdx: 13,
    toolCall: {
      id: `${sid}-remember-dw`,
      name: 'call_mcp_tool',
      args: {
        ServerName: 'vestige_vestige',
        ToolName: 'remember',
        Arguments: {
          action: 'save',
          node_type: 'decision',
          files: ['src/helpers.rs'],
        },
      },
    },
    toolResult: JSON.stringify(decisionRes),
  });

  const stopAfterRemember = h.callAgy('Stop', {
    conversationId: sid,
    lastAssistantMessage: 'Updated active_helper with saturating_add(1) and anchored DecisionWhy in Strata.',
  });
  assert.notEqual(
    stopAfterRemember.decision,
    'continue',
    `Stop stayed blocked immediately after causal_walk + curate + remember(DecisionWhy): ${JSON.stringify(stopAfterRemember)}`
  );
});

test('1h. Windows probes, hook denials, and Vestige MCP arg errors never set activeFailLock or block read_file', (t) => {
  const h = createHarness(t);
  const sid = 'zfp-cat-1h-probes';
  h.bootSession(sid, 'Inspect project files without false failure locks.');

  const readmePath = path.join(h.repoDir, 'README.md');
  fs.writeFileSync(readmePath, '# probe test\n', 'utf8');

  const nonLockingFailures = [
    {
      name: 'run_command',
      args: { CommandLine: 'where.exe nonexistent-tool' },
      toolResult: 'Command exited with code 1.\n\nCommand output:\nINFO: Could not find files for the given pattern(s).',
    },
    {
      name: 'run_command',
      args: { CommandLine: 'rg -n needle src/' },
      toolResult: "Command exited with code 1.\n\nCommand output:\nrg : The term 'rg' is not recognized as the name of a cmdlet.",
    },
    {
      name: 'run_command',
      args: { CommandLine: 'git diff --quiet' },
      toolResult: 'Command exited with code 1.',
    },
    {
      name: 'call_mcp_tool',
      args: { ServerName: 'vestige_vestige', ToolName: 'session', Arguments: { action: 'intention' } },
      error: "calling \"tools/call\": session action=intention requires object 'params'",
    },
    {
      name: 'read_file',
      args: { Path: readmePath },
      error: 'Encountered error in tool execution: tool call denied by pre-tool hook: Vestige Hard Gate [CAUSAL-FIRST]',
    },
    {
      name: 'read_file',
      args: { Path: path.join(h.repoDir, 'nonexistent_probe.rs') },
      error: 'Encountered error in tool execution: file does not exist',
    },
    {
      name: 'run_command',
      args: { CommandLine: 'Get-ChildItem crates\\strata\\tests' },
      toolResult: "Command exited with code 1.\n\nCommand output:\nGet-ChildItem : Cannot find path 'C:\\repo\\crates\\strata\\tests' because it does not exist.",
    },
  ];

  for (let i = 0; i < nonLockingFailures.length; i += 1) {
    const f = nonLockingFailures[i];
    h.callAgy('PostToolUse', {
      conversationId: sid,
      stepIdx: 20 + i * 2,
      toolCall: { id: `${sid}-fail-${i}`, name: f.name, args: f.args },
      ...(f.toolResult ? { toolResult: f.toolResult } : {}),
      ...(f.error ? { error: f.error } : {}),
    });

    // A fresh first read_file in a new turn must NOT be blocked by an active failure lock.
    h.callAgy('PreInvocation', {
      conversationId: sid,
      invocationNum: 2 + i,
      lastUserInput: `Read README after non-locking probe #${i}`,
    });
    const readRes = h.callAgy('PreToolUse', {
      conversationId: sid,
      stepIdx: 21 + i * 2,
      toolCall: { id: `${sid}-read-${i}`, name: 'read_file', args: { Path: readmePath } },
    });
    assert.notEqual(
      readRes.decision,
      'deny',
      `Non-locking probe #${i} (${f.name}) wrongly opened activeFailLock and blocked read_file: ${JSON.stringify(readRes)}`
    );
  }
});
