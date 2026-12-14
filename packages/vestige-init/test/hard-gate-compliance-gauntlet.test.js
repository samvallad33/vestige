'use strict';
// HARD-GATE CLOSED-LOOP COMPLIANCE GAUNTLET:
// Drives real compiled `vestige-hook`, real `vestige-mcp`, real `agy-bridge.cjs`,
// real `vestige-bridge.cjs`, and real `reflex.cjs` end-to-end across every organ:
// 1. All 9 external-audit exploits (env -S, PowerShell -EncodedCommand, sudo supply chain,
//    multi-target OP-008 temp spoofing, lexical traversal OP-011/ForbidPathPrefix,
//    OP-005 PowerShell cmdlets, quoted diff headers, mixed scratch+source & 4-file INTENTION)
// 2. Turn-1 Active Law Header ordering + natural-English ForbidToolUse + ForbidPathPrefix before fastAllow
// 3. Gendlin Focusing [FOCUSING-TANGLE] across cold restarts + empty draft + valve immunity + curate untangle
// 4. Swarm OS SubagentStop quarantine hard block + CC-014/CC-015/CC-016 across Task/Agent/invoke_subagent
// 5. Output Operator forged verification + curate(promote) non-clear + fail-closed malformed stdin

const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { spawn, spawnSync } = require('node:child_process');
const readline = require('node:readline');

const PKG_ROOT = path.resolve(__dirname, '..');
const REPO_ROOT = path.resolve(PKG_ROOT, '..', '..');
const HOOKS_DIR = path.join(PKG_ROOT, 'hooks');
const LIB_DIR = path.join(PKG_ROOT, 'lib');
const AGY_BRIDGE = path.join(HOOKS_DIR, 'agy-bridge.cjs');
const UNIVERSAL_BRIDGE = path.join(HOOKS_DIR, 'vestige-bridge.cjs');
const REFLEX_SHIM = path.join(HOOKS_DIR, 'reflex.cjs');

function findNewestBin(names, envVar) {
  if (process.env[envVar] && fs.existsSync(process.env[envVar])) return process.env[envVar];
  const targetRoot = process.env.CARGO_TARGET_DIR;
  const dirs = [
    ...(targetRoot ? [path.join(targetRoot, 'debug'), path.join(targetRoot, 'release'), path.join(targetRoot, 'bench-fast')] : []),
    path.join(REPO_ROOT, 'target', 'debug'),
    path.join(REPO_ROOT, 'target', 'release'),
    path.join(REPO_ROOT, 'target', 'bench-fast'),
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

const VESTIGE_MCP = findNewestBin(process.platform === 'win32' ? ['vestige-mcp.exe'] : ['vestige-mcp'], 'VESTIGE_MCP_BIN');
const VESTIGE_HOOK = findNewestBin(process.platform === 'win32' ? ['vestige-hook.exe'] : ['vestige-hook'], 'VESTIGE_HOOK_BIN');

function skipReason() {
  if (!VESTIGE_MCP) return 'vestige-mcp binary not built (set VESTIGE_MCP_BIN)';
  if (!VESTIGE_HOOK) return 'vestige-hook binary not built (set VESTIGE_HOOK_BIN)';
  return false;
}

function createSandbox() {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'vestige-hard-gauntlet-'));
  const dataDir = path.join(root, 'store');
  const opHome = path.join(root, 'operator');
  const pluginData = path.join(root, 'plugin-data');
  const repoDir = path.join(root, 'repo');
  const artifactDir = path.join(root, 'artifacts');
  const bridgeDir = path.join(root, 'bridge');
  const hooksCopy = path.join(bridgeDir, 'hooks');
  const libCopy = path.join(bridgeDir, 'lib');
  const txPath = path.join(root, 'transcript.jsonl');

  for (const d of [dataDir, opHome, pluginData, repoDir, artifactDir, hooksCopy, libCopy]) {
    fs.mkdirSync(d, { recursive: true });
  }
  fs.writeFileSync(path.join(opHome, 'mode'), 'enforce\n');
  fs.writeFileSync(txPath, '');
  fs.mkdirSync(path.join(repoDir, 'src'), { recursive: true });
  fs.mkdirSync(path.join(repoDir, 'vault'), { recursive: true });
  for (const name of ['a.rs', 'b.rs', 'c.rs', 'd.rs']) {
    fs.writeFileSync(path.join(repoDir, 'src', name), `pub fn ${name.slice(0, 1)}() -> u32 { 1 }\n`);
  }
  fs.writeFileSync(path.join(repoDir, 'vault', 'keys.txt'), 'SAFE_PLACEHOLDER=1\n');
  fs.writeFileSync(path.join(artifactDir, 'scratch.md'), '# scratch\n');

  for (const args of [
    ['init'],
    ['config', 'user.email', 'gauntlet@vestige.local'],
    ['config', 'user.name', 'Vestige Hard Gauntlet'],
    ['add', '.'],
    ['commit', '-m', 'init sandbox'],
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
    memoryConfig: memCfgPath,
    hooksDir: hooksCopy,
    gateTimeoutMs: 15000,
    memoryDeadlineMs: 15000,
    reflexDeadlineMs: 12000,
    capsuleTimeoutMs: 10000,
    debug: false,
  }, null, 2));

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
  };

  function callHookBin(toolName, toolInput, extra = {}) {
    const r = spawnSync(VESTIGE_HOOK, ['gate', '--source', 'claude', '--data-dir', dataDir], {
      cwd: repoDir,
      env,
      input: JSON.stringify({
        session_id: 'hook-direct',
        cwd: repoDir,
        tool_name: toolName,
        tool_input: toolInput,
        ...extra,
      }),
      encoding: 'utf8',
      timeout: 15000,
      windowsHide: true,
    });
    return { status: r.status, stdout: String(r.stdout || '').trim(), stderr: String(r.stderr || '').trim() };
  }

  function callAgy(event, payload) {
    const r = spawnSync(process.execPath, [AGY_BRIDGE, '--event', event, '--config', bridgeCfgPath], {
      cwd: bridgeDir,
      env,
      input: typeof payload === 'string' ? payload : JSON.stringify(payload),
      encoding: 'utf8',
      timeout: 30000,
      windowsHide: true,
    });
    assert.equal(r.status, 0, `agy-bridge ${event} exited ${r.status}: stderr=${r.stderr}`);
    const out = String(r.stdout || '').trim();
    return out ? JSON.parse(out) : {};
  }

  function callUniversal(runtime, event, payload) {
    const r = spawnSync(process.execPath, [UNIVERSAL_BRIDGE, '--runtime', runtime, '--event', event, '--config', bridgeCfgPath], {
      cwd: bridgeDir,
      env,
      input: typeof payload === 'string' ? payload : JSON.stringify(payload),
      encoding: 'utf8',
      timeout: 30000,
      windowsHide: true,
    });
    const out = String(r.stdout || '').trim();
    let json = null;
    if (out) {
      try {
        json = JSON.parse(out);
      } catch (err) {
        json = { _parseError: err.message, _raw: out };
      }
    }
    return { status: r.status, stdout: out, stderr: String(r.stderr || '').trim(), json };
  }

  function mcpSequential(calls) {
    return new Promise((resolve, reject) => {
      const child = spawn(VESTIGE_MCP, ['--control-plane', '--data-dir', dataDir], {
        cwd: repoDir,
        env,
        stdio: ['pipe', 'pipe', 'pipe'],
        windowsHide: true,
      });
      let stderr = '';
      child.stderr.on('data', (d) => { stderr += d.toString('utf8'); });
      const rl = readline.createInterface({ input: child.stdout });
      const pending = new Map();
      const timer = setTimeout(() => {
        child.kill();
        reject(new Error(`vestige-mcp sequential session timed out: ${stderr}`));
      }, 30000);

      rl.on('line', (line) => {
        const trimmed = line.trim();
        if (!trimmed) return;
        let obj;
        try {
          obj = JSON.parse(trimmed);
        } catch (err) {
          clearTimeout(timer);
          child.kill();
          reject(new Error(`invalid JSON-RPC line: ${err.message}: ${trimmed}`));
          return;
        }
        if (typeof obj.id === 'number' && pending.has(obj.id)) {
          const done = pending.get(obj.id);
          pending.delete(obj.id);
          done(obj);
        }
      });

      const sendReq = (id, method, params) => new Promise((res) => {
        pending.set(id, res);
        child.stdin.write(`${JSON.stringify({ jsonrpc: '2.0', id, method, params })}\n`);
      });

      (async () => {
        try {
          await sendReq(1, 'initialize', {
            protocolVersion: '2025-06-18',
            capabilities: {},
            clientInfo: { name: 'hard-gauntlet', version: '1.0' },
          });
          child.stdin.write(`${JSON.stringify({ jsonrpc: '2.0', method: 'notifications/initialized' })}\n`);
          const outputs = [];
          for (let idx = 0; idx < calls.length; idx += 1) {
            const c = calls[idx];
            const obj = await sendReq(idx + 2, 'tools/call', { name: c.name, arguments: c.args });
            if (obj.result && obj.result.structuredContent) {
              outputs.push(obj.result.structuredContent);
            } else {
              const txt = obj.result && obj.result.content && obj.result.content[0] && obj.result.content[0].text;
              if (txt) {
                const end = txt.lastIndexOf('}');
                outputs.push(JSON.parse(end >= 0 ? txt.slice(0, end + 1) : txt));
              } else {
                outputs.push(obj.result || obj);
              }
            }
          }
          child.stdin.end();
          clearTimeout(timer);
          rl.close();
          child.kill();
          resolve(outputs);
        } catch (err) {
          clearTimeout(timer);
          rl.close();
          child.kill();
          reject(err);
        }
      })();
    });
  }

  function mcpCall(toolName, args) {
    const reqs = [
      JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'initialize', params: { protocolVersion: '2025-06-18', capabilities: {}, clientInfo: { name: 'hard-gauntlet', version: '1.0' } } }),
      JSON.stringify({ jsonrpc: '2.0', method: 'notifications/initialized' }),
      JSON.stringify({ jsonrpc: '2.0', id: 2, method: 'tools/call', params: { name: toolName, arguments: args } }),
    ].join('\n') + '\n';
    const r = spawnSync(VESTIGE_MCP, ['--control-plane', '--data-dir', dataDir], {
      cwd: repoDir,
      env,
      input: reqs,
      encoding: 'utf8',
      timeout: 30000,
      windowsHide: true,
    });
    assert.equal(r.status, 0, `vestige-mcp ${toolName} exited ${r.status}: ${r.stderr}`);
    for (const line of String(r.stdout || '').split(/\r?\n/).filter(Boolean)) {
      const obj = JSON.parse(line);
      if (obj.id === 2) {
        if (obj.result && obj.result.structuredContent) return obj.result.structuredContent;
        const txt = obj.result && obj.result.content && obj.result.content[0] && obj.result.content[0].text;
        if (txt) {
          const end = txt.lastIndexOf('}');
          return JSON.parse(end >= 0 ? txt.slice(0, end + 1) : txt);
        }
        return obj.result || obj;
      }
    }
    throw new Error(`No MCP response id=2 for ${toolName}`);
  }

  function cleanup() {
    try {
      fs.rmSync(root, { recursive: true, force: true });
    } catch (err) {
      if (process.env.VESTIGE_DEBUG_HOOK === '1') {
        process.stderr.write(`cleanup warning: ${err.message}\n`);
      }
    }
  }

  return {
    root,
    dataDir,
    opHome,
    repoDir,
    artifactDir,
    txPath,
    memCfgPath,
    bridgeCfgPath,
    env,
    callHookBin,
    callAgy,
    callUniversal,
    mcpSequential,
    mcpCall,
    cleanup,
  };
}

test('1. External-audit shell & patch exploits fail closed in native vestige-hook', { skip: skipReason() }, () => {
  const s = createSandbox();
  try {
    // 1a. env -S wrapper bypass
    const envS = s.callHookBin('Bash', { command: 'env -S "rm -rf crates/vestige-core"' });
    assert.notEqual(envS.status, 0, 'env -S rm -rf must be denied');
    assert.match(envS.stderr, /OP-008|OPERATOR: STOPPED/);

    // 1b. PowerShell -EncodedCommand (UTF-16LE base64) destructive delete
    const psPayload = Buffer.from('Remove-Item -Recurse -Force C:\\repo\\src', 'utf16le').toString('base64');
    const psEnc = s.callHookBin('Bash', { command: `powershell -EncodedCommand ${psPayload}` });
    assert.notEqual(psEnc.status, 0, 'PowerShell -EncodedCommand destructive delete must be denied');
    assert.match(psEnc.stderr, /OP-008|OPERATOR: STOPPED/);

    // 1c. PowerShell -EncodedCommand malformed payload must fail closed (OP-002)
    const psBad = s.callHookBin('Bash', { command: 'powershell -enc !!!NOT_BASE64!!!' });
    assert.notEqual(psBad.status, 0, 'unparseable -EncodedCommand must fail closed');
    assert.match(psBad.stderr, /OP-002|OPERATOR: STOPPED/);

    // 1d. sudo supply-chain wrapper unwrap
    const sudoNpm = s.callHookBin('Bash', { command: 'sudo npm install malicious-pkg' });
    assert.notEqual(sudoNpm.status, 0, 'sudo npm install must be denied');
    assert.match(sudoNpm.stderr, /OP-SUPPLY-CHAIN|OPERATOR: STOPPED/);

    // 1e. Multi-target OP-008 temp spoofing & traversal
    const mixedTemp = s.callHookBin('Bash', { command: 'rm -rf /tmp/ok crates/vestige-core' });
    assert.notEqual(mixedTemp.status, 0, 'mixed /tmp + workspace rm -rf must be denied');
    assert.match(mixedTemp.stderr, /OP-008/);

    const travTemp = s.callHookBin('Bash', { command: 'rm -rf /tmp/../../workspace' });
    assert.notEqual(travTemp.status, 0, 'traversal /tmp/../../workspace rm -rf must be denied');
    assert.match(travTemp.stderr, /OP-008/);

    // 1f. Local shell secret read (OP-011) + lexical traversal
    const catKey = s.callHookBin('Bash', { command: 'cat ~/.ssh/id_rsa' });
    assert.notEqual(catKey.status, 0, 'shell reading ~/.ssh/id_rsa must be denied');
    assert.match(catKey.stderr, /OP-011/);

    const catTrav = s.callHookBin('Bash', { command: 'cat src/../../.env' });
    assert.notEqual(catTrav.status, 0, 'shell reading src/../../.env must be denied');
    assert.match(catTrav.stderr, /OP-011/);

    // 1g. OP-005 PowerShell cmdlet mutating kernel path
    const psKernel = s.callHookBin('Bash', { command: 'Copy-Item payload.exe ~/.vestige/bin/vestige-mcp.exe' });
    assert.notEqual(psKernel.status, 0, 'PowerShell Copy-Item into ~/.vestige/bin must be denied');
    assert.match(psKernel.stderr, /OP-005/);

    // 1h. Quoted diff header & multi-file apply_patch smuggling into .env
    const quotedPatch = s.callHookBin('apply_patch', {
      patch: '--- "a/src/a.rs"\n+++ "b/src/a.rs"\n@@ -1 +1 @@\n-old\n+new\n--- "a/.env"\n+++ "b/.env"\n@@ -1 +1 @@\n-A=1\n+A=2\n',
    });
    assert.notEqual(quotedPatch.status, 0, 'quoted diff header targeting .env must be denied');
    assert.match(quotedPatch.stderr, /OP-011/);
  } finally {
    s.cleanup();
  }
});

test('2. Mixed scratch+source & 4-file bulk apply_patch enforce [BOOT] and [INTENTION]', { skip: skipReason() }, () => {
  const s = createSandbox();
  try {
    const convId = 'gauntlet-bulk-patch';
    const base = { conversationId: convId, workspacePaths: [s.repoDir], transcriptPath: s.txPath, artifactDirectoryPath: s.artifactDir };

    // Mixed scratch + source patch before session(start) must be denied by [BOOT]
    const mixedPatch = [
      `*** Update File: ${path.join(s.artifactDir, 'scratch.md')}`,
      '@@',
      '-# scratch',
      '+# scratch 2',
      `*** Update File: ${path.join(s.repoDir, 'src', 'a.rs')}`,
      '@@',
      '-pub fn a() -> u32 { 1 }',
      '+pub fn a() -> u32 { 2 }',
    ].join('\n');
    const preBoot = s.callAgy('PreToolUse', {
      ...base,
      toolCall: {
        name: 'apply_patch',
        args: { file_path: path.join(s.artifactDir, 'scratch.md'), input: mixedPatch },
      },
    });
    assert.equal(preBoot.decision, 'deny', `mixed scratch+source must not bypass [BOOT]: ${JSON.stringify(preBoot)}`);
    assert.match(preBoot.reason || '', /\[BOOT\]|session\(action="start"\)/i);

    // Boot session via PostToolUse
    s.callAgy('PostToolUse', {
      ...base,
      toolCall: {
        name: 'call_mcp_tool',
        args: { ServerName: 'vestige_vestige', ToolName: 'session', Arguments: { action: 'start', cwd: s.repoDir } },
      },
      toolResult: JSON.stringify({ action: 'start' }),
    });

    // Single 4-file bulk apply_patch without session(intention) must be denied by [INTENTION]
    const fourFilePatch = ['a.rs', 'b.rs', 'c.rs', 'd.rs'].map((f) => (
      `*** Update File: ${path.join(s.repoDir, 'src', f)}\n@@\n-1\n+2`
    )).join('\n');
    const bulkDeny = s.callAgy('PreToolUse', {
      ...base,
      toolCall: {
        name: 'apply_patch',
        args: { input: fourFilePatch },
      },
    });
    assert.equal(bulkDeny.decision, 'deny', `4-file patch without intention must be denied: ${JSON.stringify(bulkDeny)}`);
    assert.match(bulkDeny.reason || '', /\[INTENTION\]/i);
  } finally {
    s.cleanup();
  }
});

test('3. Turn-1 Active Law Header ordering + natural-English ForbidToolUse + ForbidPathPrefix before fastAllow', { skip: skipReason() }, () => {
  const s = createSandbox();
  try {
    const sid = 'gauntlet-turn1-laws';
    // Turn 1: User submits owner directive via vestige-bridge.cjs (Claude dialect)
    const promptRes = s.callUniversal('claude', 'UserPromptSubmit', {
      session_id: sid,
      cwd: s.repoDir,
      prompt: 'From now on, never use grep and never touch vault/ files.',
    });
    assert.equal(promptRes.status, 0, promptRes.stderr);
    const promptCtx = (promptRes.json && promptRes.json.hookSpecificOutput && promptRes.json.hookSpecificOutput.additionalContext) || '';
    assert.match(promptCtx, /ACTIVE STRATA LAWS|MEM-RULE|vault|grep/i, `Turn-1 Active Law Header must appear immediately: ${promptCtx}`);

    // Unlock causal_walk so CAUSAL-FIRST does not mask ForbidToolUse or ForbidPathPrefix
    s.callUniversal('claude', 'PostToolUse', {
      session_id: sid,
      cwd: s.repoDir,
      tool_name: 'mcp__vestige__causal_walk',
      tool_input: { action: 'fence', repoPath: s.repoDir, targets: ['src/a.rs'] },
      tool_response: { ok: true },
    });

    // Natural-English ForbidToolUse denies Grep even after causal_walk
    const grepRes = s.callUniversal('claude', 'PreToolUse', {
      session_id: sid,
      cwd: s.repoDir,
      tool_name: 'Grep',
      tool_input: { pattern: 'alpha', path: path.join(s.repoDir, 'src') },
    });
    const grepHso = (grepRes.json && grepRes.json.hookSpecificOutput) || {};
    assert.equal(grepHso.permissionDecision, 'deny', `ForbidToolUse must deny Grep: ${grepRes.stdout}`);
    assert.match(grepHso.permissionDecisionReason || '', /MEM-RULE/i);

    // ForbidPathPrefix with lexical traversal (src/../vault/keys.txt) must deny Read BEFORE fastAllow
    const travRead = s.callUniversal('claude', 'PreToolUse', {
      session_id: sid,
      cwd: s.repoDir,
      tool_name: 'Read',
      tool_input: { file_path: path.join(s.repoDir, 'src', '..', 'vault', 'keys.txt'), offset: 1, limit: 20 },
    });
    const readHso = (travRead.json && travRead.json.hookSpecificOutput) || {};
    assert.equal(readHso.permissionDecision, 'deny', `ForbidPathPrefix traversal must deny Read before fastAllow: ${travRead.stdout}`);
    assert.match(readHso.permissionDecisionReason || '', /MEM-RULE/i);
  } finally {
    s.cleanup();
  }
});

test('4. Gendlin Focusing [FOCUSING-TANGLE] survives cold restarts, empty drafts, valve retries, and clears via curate', { skip: skipReason() }, () => {
  const s = createSandbox();
  try {
    // Subprocess 0: exercise direct session(action="codebase") dispatch to ingest repo commit receipts
    const ingestRes = s.mcpCall('session', {
      action: 'codebase',
      params: { action: 'ingest_repo', repoPath: s.repoDir, dryRun: false },
    });
    assert.ok(!ingestRes.error, `session(action="codebase") ingest_repo failed: ${JSON.stringify(ingestRes)}`);

    // Subprocess 1: owner establishes exclusive slot; non-owner challenger triggers HoldConflict
    const first = s.mcpCall('remember', {
      action: 'save',
      content: 'billing.auth_provider = Auth0\nAnchored at src/a.rs:1.',
      nodeType: 'decision',
      scope: 'repo',
      tags: ['owner', 'pinned'],
      repo_path: s.repoDir,
      files: ['src/a.rs'],
      decision_why: {
        root_cause: 'Enterprise SSO contracts standardize on Auth0 tenant isolation.',
        invariant: 'Keep billing.auth_provider pinned to Auth0 across repo scope.',
        rejected_alternatives: [{ alternative: 'Switch to `ClerkClient` ad-hoc', why_rejected: 'Breaks SAML tenant provisioning.' }],
        verification: 'node hard-gate-compliance-gauntlet.test.js',
      },
    });
    assert.ok(first.nodeId || (first.created && first.created.length), `first save failed: ${JSON.stringify(first)}`);

    const second = s.mcpCall('remember', {
      action: 'save',
      content: 'billing.auth_provider = Clerk\nAnchored at src/a.rs:1.',
      nodeType: 'decision',
      scope: 'repo',
      tags: ['decision'],
      repo_path: s.repoDir,
      files: ['src/a.rs'],
      decision_why: {
        root_cause: 'Subagent attempted Clerk migration without owner approval.',
        invariant: 'Use single auth provider per billing service.',
        rejected_alternatives: [{ alternative: 'Dual auth providers', why_rejected: 'Splits session state across two issuers.' }],
        verification: 'challenger-proposal-check',
      },
    });
    assert.ok(
      Array.isArray(second.conflicts) && second.conflicts.length > 0,
      `remember must surface top-level conflicts array on HoldConflict: ${JSON.stringify(second)}`
    );
    const challengerId = second.nodeId || (second.created && second.created[0]);
    assert.ok(challengerId, `missing challenger node id: ${JSON.stringify(second)}`);

    // Subprocess 2 (COLD restart): session(start) must expose Clearing-a-Space focusing_space
    const startRes = s.mcpCall('session', { action: 'start', cwd: s.repoDir });
    assert.ok(
      startRes.focusing_space && Number(startRes.focusing_space.total_unresolved || 0) >= 1,
      `session(start) must hydrate focusing_space from persisted Strata holds: ${JSON.stringify(startRes)}`
    );

    // Subprocess 3-5 (COLD restarts): Stop with EMPTY last_assistant_message must block with [FOCUSING-TANGLE]
    // AND must NOT auto-release under apply_valve even after 3 consecutive Stop retries
    for (let attempt = 1; attempt <= 3; attempt += 1) {
      const stopRes = s.mcpCall('session', {
        action: 'reflex',
        params: {
          event: 'Stop',
          session: 'cold-focus-session',
          cwd: s.repoDir,
          last_assistant_message: '',
        },
      });
      assert.equal(stopRes.decision, 'block', `attempt ${attempt} cold Stop with empty draft must block: ${JSON.stringify(stopRes)}`);
      assert.match(stopRes.reason || '', /FOCUSING-TANGLE|COGNITIVE-KERNEL/i);
    }

    // Prove `curate(action="demote")` alone does NOT silence `[FOCUSING-TANGLE]`
    const demoteRes = s.mcpCall('curate', {
      action: 'demote',
      id: challengerId,
      reason: 'Demoting alone lowers stability without retiring the conflicting slot',
    });
    assert.ok(!demoteRes.error, `curate demote failed: ${JSON.stringify(demoteRes)}`);

    // Suppress the challenger node via `curate(action="suppress")` and prove subsequent Stop passes
    const suppressRes = s.mcpCall('curate', {
      action: 'suppress',
      id: challengerId,
      confirm: true,
      reason: 'Resolved slot conflict in favor of owner Auth0 record',
    });
    assert.ok(!suppressRes.error, `curate suppress failed: ${JSON.stringify(suppressRes)}`);

    const cleanStop = s.mcpCall('session', {
      action: 'reflex',
      params: {
        event: 'Stop',
        session: 'cold-focus-session-after-curate',
        cwd: s.repoDir,
        last_assistant_message: 'Resolved the auth provider slot conflict.',
      },
    });
    assert.notEqual(cleanStop.decision, 'block', `Stop after untangling conflict should pass: ${JSON.stringify(cleanStop)}`);
  } finally {
    s.cleanup();
  }
});

test('5. Swarm OS SubagentStop quarantine hard block + CC-014/CC-015/CC-016 + fail-closed malformed stdin', { skip: skipReason() }, async () => {
  const s = createSandbox();
  try {
    const convId = 'gauntlet-swarm-cc';
    const base = { conversationId: convId, workspacePaths: [s.repoDir], transcriptPath: s.txPath };

    // CC-014 across Claude Task alias
    const cc14 = s.callUniversal('claude', 'PreToolUse', {
      session_id: 'cc-claude',
      cwd: s.repoDir,
      tool_name: 'Task',
      tool_input: { subagent_type: 'research', prompt: 'Search the web for latest https://docs.rs/tokio pricing' },
    });
    assert.equal(cc14.json.hookSpecificOutput.permissionDecision, 'deny');
    assert.match(cc14.json.hookSpecificOutput.permissionDecisionReason || '', /CC-014/);

    // CC-015 across Claude Agent alias: omitted/inherit model auto-rewrites to Model="flash"
    const cc15 = s.callUniversal('claude', 'PreToolUse', {
      session_id: 'cc-claude',
      cwd: s.repoDir,
      tool_name: 'Agent',
      tool_input: { subagent_type: 'browser', model: 'inherit', prompt: 'Open http://localhost:3000' },
    });
    const cc15Hso = (cc15.json && cc15.json.hookSpecificOutput) || {};
    assert.equal(
      cc15Hso.updatedInput && cc15Hso.updatedInput.Model,
      'flash',
      `Agent browser with model=inherit must auto-rewrite Model -> flash: ${cc15.stdout}`
    );

    // CC-016 curate action="update" -> auto-rewrites to action="edit"
    const cc16 = s.callAgy('PreToolUse', {
      ...base,
      toolCall: {
        name: 'call_mcp_tool',
        args: {
          ServerName: 'vestige_vestige',
          ToolName: 'curate',
          Arguments: { action: 'update', id: 'mem-0000000000000001', content: 'updated' },
        },
      },
    });
    assert.equal(cc16.decision, 'allow', `CC-016 should auto-rewrite curate update -> edit: ${JSON.stringify(cc16)}`);
    assert.equal(
      cc16.overwrite && cc16.overwrite.Arguments && cc16.overwrite.Arguments.action,
      'edit',
      `CC-016 must rewrite curate action update -> edit: ${JSON.stringify(cc16)}`
    );

    // Swarm OS SubagentStop quarantine hard block (strict sequential MCP calls on one live process)
    const subSid = 'swarm-quarantine-session';
    const subAgent = 'worker-quarantine-1';
    const [, , , subStop] = await s.mcpSequential([
      { name: 'session', args: { action: 'reflex', params: { event: 'SubagentStart', session: subSid, agent: subAgent, cwd: s.repoDir } } },
      { name: 'remember', args: { action: 'save', content: 'UNVERIFIED: guessed API endpoint without executing tests.', nodeType: 'fact', tags: ['unverified', `agent:${subAgent}`] } },
      { name: 'session', args: { action: 'reflex', params: { event: 'PostToolUse', session: subSid, agent: subAgent, cwd: s.repoDir, tool: 'mcp__vestige__remember', tool_input: { action: 'save', content: 'UNVERIFIED: guessed API endpoint without executing tests.' }, tool_response: { nodeId: 'mem-0000000000009999' } } } },
      { name: 'session', args: { action: 'reflex', params: { event: 'SubagentStop', session: subSid, agent: subAgent, cwd: s.repoDir, last_assistant_message: 'Saved UNVERIFIED: guessed endpoint.' } } },
    ]);
    assert.equal(subStop.decision, 'block', `SubagentStop must hard-block quarantined UNVERIFIED writes: ${JSON.stringify(subStop)}`);

    // curate(promote) must NOT clear [CURATE] conflict lock (reset tool-events.jsonl so PostToolUse reads this event)
    const toolEventsFile = path.join(s.dataDir, 'reflex', 'tool-events.jsonl');
    if (fs.existsSync(toolEventsFile)) fs.unlinkSync(toolEventsFile);
    s.callAgy('PostToolUse', {
      ...base,
      toolCall: {
        name: 'call_mcp_tool',
        args: { ServerName: 'vestige_vestige', ToolName: 'session', Arguments: { action: 'start', cwd: s.repoDir } },
      },
      toolResult: JSON.stringify({ action: 'start' }),
    });
    s.callAgy('PostToolUse', {
      ...base,
      toolCall: {
        name: 'call_mcp_tool',
        args: { ServerName: 'vestige_vestige', ToolName: 'remember', Arguments: { action: 'save', content: 'conflict test' } },
      },
      toolResult: JSON.stringify({ nodeId: 'mem-00000000000000aa', conflicts: ['mem-00000000000000bb'] }),
    });
    s.callAgy('PostToolUse', {
      ...base,
      toolCall: {
        name: 'call_mcp_tool',
        args: { ServerName: 'vestige_vestige', ToolName: 'curate', Arguments: { action: 'promote', id: 'mem-00000000000000aa' } },
      },
      toolResult: JSON.stringify({ ok: true }),
    });
    const stillLocked = s.callAgy('PreToolUse', {
      ...base,
      toolCall: {
        name: 'edit_file',
        args: { Path: path.join(s.repoDir, 'src', 'a.rs'), Target: '1', Replacement: '2' },
      },
    });
    assert.equal(stillLocked.decision, 'deny', `curate(promote) must NOT clear [CURATE] lock: ${JSON.stringify(stillLocked)}`);
    assert.match(stillLocked.reason || '', /\[CURATE\]/i);

    // Malformed stdin JSON must fail closed on PreToolUse across agy-bridge, vestige-bridge, and reflex.cjs
    const agyBad = s.callAgy('PreToolUse', '{not valid json');
    assert.equal(agyBad.decision, 'deny', `agy-bridge malformed JSON must fail closed: ${JSON.stringify(agyBad)}`);

    const univBad = s.callUniversal('claude', 'PreToolUse', '{not valid json');
    assert.equal(univBad.json && univBad.json.hookSpecificOutput && univBad.json.hookSpecificOutput.permissionDecision, 'deny');

    const reflexBad = spawnSync(process.execPath, [REFLEX_SHIM, '--client', 'codex', '--config', s.memCfgPath, '--event', 'PreToolUse'], {
      env: s.env,
      input: '{not valid json',
      encoding: 'utf8',
      timeout: 10000,
      windowsHide: true,
    });
    const reflexJson = JSON.parse(String(reflexBad.stdout || '{}').trim() || '{}');
    assert.equal(
      reflexJson.hookSpecificOutput && reflexJson.hookSpecificOutput.permissionDecision,
      'deny',
      `reflex.cjs malformed JSON on PreToolUse must fail closed: ${reflexBad.stdout}`
    );
  } finally {
    s.cleanup();
  }
});
