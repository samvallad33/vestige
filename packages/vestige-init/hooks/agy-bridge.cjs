#!/usr/bin/env node
'use strict';
// Vestige <-> Antigravity unified hook bridge & shared runtime kernel helpers.
const fs = require('fs');
const os = require('os');
const path = require('path');
const crypto = require('crypto');
const { spawnSync, spawn } = require('child_process');
const hardGates = require(
  fs.existsSync(path.join(__dirname, 'hard-gates.cjs'))
    ? path.join(__dirname, 'hard-gates.cjs')
    : path.join(__dirname, 'hooks', 'hard-gates.cjs')
);
const {
  resolveHome, parseMaybeJsonObj, isGitCommitCommand, extractGitRepoFromCommand,
  normalizePathForReflex, isScratchOrArtifactEdit, isShellSourceMutation, isShellBlindRead,
  readCompiledRulesSnapshot, SENSITIVE_READ_RE, SENSITIVE_EDIT_RE, STEGO_INJECTION_RE, VERIFY_CMD_RE,
} = hardGates;

const argv = process.argv.slice(2);
const flag = (name, dflt) => { const i = argv.indexOf(name); return i >= 0 && argv[i + 1] ? argv[i + 1] : dflt; };
const EVENT = flag('--event', '');
const HERE = __dirname;
const CONFIG_FILE = flag('--config', path.join(HERE, 'bridge.json'));
const STATE_DIR = process.env.PLUGIN_DATA ? path.join(process.env.PLUGIN_DATA, 'state') : path.join(os.homedir(), '.vestige', 'antigravity');

function loadConfig() {
  const cfg = JSON.parse(fs.readFileSync(CONFIG_FILE, 'utf8'));
  const memCfgPath = resolveHome(cfg.memoryConfig);
  let memCfg = {};
  try { memCfg = JSON.parse(fs.readFileSync(memCfgPath, 'utf8')); } catch {}
  return {
    python: cfg.python || (process.platform === 'win32' ? 'python' : 'python3'),
    gate: cfg.gate ? resolveHome(cfg.gate) : '',
    vestigeBin: resolveHome(cfg.vestigeBin || path.join(os.homedir(), '.vestige', 'bin', process.platform === 'win32' ? 'vestige.exe' : 'vestige')),
    hookBin: cfg.hookBin ? resolveHome(cfg.hookBin) : '',
    dataDir: resolveHome(cfg.dataDir || path.join(os.homedir(), '.vestige', 'store')),
    extraDataDirs: Array.isArray(cfg.extraDataDirs) ? cfg.extraDataDirs.map(resolveHome).filter(Boolean) : [],
    memoryConfig: memCfgPath,
    memCfg,
    hooksDir: cfg.hooksDir ? resolveHome(cfg.hooksDir) : path.join(HERE, 'hooks'),
    gateTimeoutMs: cfg.gateTimeoutMs || 10000,
    memoryDeadlineMs: cfg.memoryDeadlineMs || 12000,
    reflexDeadlineMs: cfg.reflexDeadlineMs || 10000,
    capsuleTimeoutMs: cfg.capsuleTimeoutMs || 6000,
    debug: Boolean(cfg.debug),
  };
}

function log(cfg, record) {
  if (!cfg || !cfg.debug) return;
  try {
    fs.mkdirSync(STATE_DIR, { recursive: true });
    const file = path.join(STATE_DIR, 'bridge.log');
    if (fs.existsSync(file) && fs.statSync(file).size > 2 * 1024 * 1024) fs.renameSync(file, file + '.1');
    fs.appendFileSync(file, JSON.stringify({ t: new Date().toISOString(), event: EVENT, ...record }) + '\n');
  } catch {}
}

function logError(cfg, scope, message) {
  try {
    const errDir = process.env.PLUGIN_DATA || (CONFIG_FILE ? path.dirname(CONFIG_FILE) : STATE_DIR);
    fs.mkdirSync(errDir, { recursive: true });
    const file = path.join(errDir, 'errors.log');
    if (fs.existsSync(file) && fs.statSync(file).size > 256 * 1024) fs.renameSync(file, file + '.1');
    fs.appendFileSync(file, `${new Date().toISOString()} agy-${scope}: ${message}\n`);
  } catch {}
  log(cfg, { errorScope: scope, error: message });
}

function toClaudeTool(call) {
  const name = String((call && call.name) || '');
  const a = (call && call.args && typeof call.args === 'object') ? call.args : {};
  const lname = name.toLowerCase();
  const pathArg = a.Path || a.AbsolutePath || a.TargetFile || a.FilePath || a.File
    || a.SearchPath || a.SearchDirectory || a.DirectoryPath || a.path || a.file_path;

  if (lname === 'call_mcp_tool' && /vestige/i.test(String(a.ServerName || '')) && a.ToolName) {
    return { tool_name: `mcp__vestige__${String(a.ToolName).replace(/^"+|"+$/g, '')}`, tool_input: parseMaybeJsonObj(a.Arguments) };
  }
  const mcpMatch = /^mcp_vestige(?:_vestige)?_(.+)$/i.exec(name);
  if (mcpMatch) return { tool_name: `mcp__vestige__${mcpMatch[1]}`, tool_input: a };

  if (typeof a.CommandLine === 'string'
      || /^(run_command|run_shell_command|run_terminal_cmd|execute_command|exec_command|local_shell|shell|bash|powershell|send_command_input|command)$/.test(lname)
      || (lname === 'manage_task' && String(a.Action || '').toLowerCase() === 'send_input')) {
    const tool_input = { command: String(a.CommandLine || a.Input || a.command || a.cmd || '') };
    if (a.Cwd) tool_input.cwd = a.Cwd;
    if (a.IsDaemon === true || (a.WaitMsBeforeAsync !== undefined && Number(a.WaitMsBeforeAsync) <= 500)) tool_input.run_in_background = true;
    return { tool_name: 'Bash', tool_input };
  }
  if ((typeof a.Target === 'string' && typeof a.Replacement === 'string')
      || Array.isArray(a.ReplacementChunks)
      || /^(edit_file|editfile|replace|replace_file_content|multi_replace_file_content|apply_patch|apply_diff|multiedit|multi_edit|str_replace_editor|replace_in_file|search_and_replace|insert_content|notebookedit|notebook_edit)$/i.test(lname)) {
    let oldStr = typeof a.Target === 'string' ? a.Target : String(a.TargetContent || a.old_string || a.OldText || '');
    let newStr = typeof a.Replacement === 'string' ? a.Replacement : String(a.ReplacementContent || a.new_string || a.NewText || a.patch || a.diff || '');
    if (Array.isArray(a.ReplacementChunks) && a.ReplacementChunks.length > 0) {
      const chunkOld = a.ReplacementChunks.map(c => String((c && (c.TargetContent || c.Target || c.old_string)) || '')).filter(Boolean).join('\n');
      const chunkNew = a.ReplacementChunks.map(c => String((c && (c.ReplacementContent || c.Replacement || c.new_string)) || '')).filter(Boolean).join('\n');
      if (chunkOld) oldStr = oldStr ? `${oldStr}\n${chunkOld}` : chunkOld;
      if (chunkNew) newStr = newStr ? `${newStr}\n${chunkNew}` : chunkNew;
    }
    const candidatePaths = hardGates.extractCandidatePaths(a, pathArg || '');
    return { tool_name: 'Edit', tool_input: { ...a, file_path: pathArg || candidatePaths[0] || '', old_string: oldStr, new_string: newStr } };
  }
  if ((typeof a.Content === 'string' || typeof a.CodeContent === 'string') && pathArg) {
    const content = typeof a.Content === 'string' ? a.Content : a.CodeContent;
    return a.Append === true
      ? { tool_name: 'Edit', tool_input: { file_path: pathArg, old_string: '', new_string: content } }
      : { tool_name: 'Write', tool_input: { file_path: pathArg, content } };
  }
  if (/^(?:write_(?:to_)?file|writefile|create_file)$/i.test(lname) && pathArg) {
    return { tool_name: 'Write', tool_input: { file_path: pathArg, content: String(a.CodeContent || a.Content || a.content || '') } };
  }
  const multiReadCandidates = (Array.isArray(a.paths) || Array.isArray(a.files)) ? hardGates.extractCandidatePaths(a, pathArg || '') : [];
  if (/^(read_file|read_files|view_file|view_file_outline|view_code_item|read_resource|cat)$/i.test(lname) && (pathArg || a.Uri || a.uri || multiReadCandidates.length > 0)) {
    const tool_input = {
      ...(Array.isArray(a.paths) ? { paths: a.paths } : {}),
      ...(Array.isArray(a.files) ? { files: a.files } : {}),
      file_path: pathArg || String(a.Uri || a.uri || multiReadCandidates[0] || ''),
    };
    const startLine = Number(a.StartLine ?? a.offset), endLine = Number(a.EndLine);
    if (Number.isFinite(startLine) && startLine > 0) tool_input.offset = startLine;
    if (Number.isFinite(endLine) && endLine > 0) tool_input.limit = Number.isFinite(startLine) && startLine > 0 ? Math.max(1, endLine - startLine + 1) : endLine;
    else if (Number.isFinite(Number(a.limit)) && Number(a.limit) > 0) tool_input.limit = Number(a.limit);
    if (Number.isFinite(Number(a.ByteOffset)) && Number(a.ByteOffset) > 0) tool_input.byte_offset = Number(a.ByteOffset);
    return { tool_name: 'Read', tool_input };
  }
  if (/^(grep_search|grep|ripgrep|search_files|find_in_files)$/i.test(lname)) return { tool_name: 'Grep', tool_input: { ...a, file_path: pathArg || '' } };
  if (/^(find_by_name|list_dir|list_files|list_resources|glob)$/i.test(lname)) return { tool_name: 'Glob', tool_input: { ...a, file_path: pathArg || '' } };
  if (/^(search_web|web_search)$/i.test(lname)) return { tool_name: 'search_web', tool_input: { query: String(a.query || a.Query || ''), ...a } };
  if (/^(read_url_content|fetch_url)$/i.test(lname)) return { tool_name: 'read_url_content', tool_input: a };
  if (/^(invoke_subagent|agent|task)$/i.test(lname)) return { tool_name: 'invoke_subagent', tool_input: a };
  if (lname === 'manage_task') return { tool_name: 'manage_task', tool_input: { action: String(a.Action || a.action || ''), task_id: String(a.TaskId || a.task_id || ''), ...a } };
  if (/^(swarm|run_workflow|manage_subagents|schedule|send_message)$/i.test(lname) || /^browser_/i.test(lname)) return { tool_name: lname, tool_input: a };
  return { tool_name: name, tool_input: a };
}

function toClaudePayload(input, hookEvent) {
  const session = String(input.conversationId || '');
  const ws = Array.isArray(input.workspacePaths) && input.workspacePaths[0] ? input.workspacePaths[0] : (input.cwd || process.cwd());
  const out = {
    hook_event_name: hookEvent, session_id: session, cwd: ws,
    transcript_path: input.transcriptPath || '', artifact_dir: input.artifactDirectoryPath || '', source: 'antigravity',
  };
  if (input.toolCall) {
    Object.assign(out, toClaudeTool(input.toolCall));
    if (out.tool_input && out.tool_input.cwd) out.cwd = out.tool_input.cwd;
    out.tool_use_id = String(input.toolCall.id || `agy-${session.slice(0, 8)}-${input.stepIdx ?? 'x'}`);
  }
  if (typeof input.lastUserInput === 'string') out.prompt = input.lastUserInput;
  if (typeof input.lastAssistantMessage === 'string') out.last_assistant_message = input.lastAssistantMessage;
  if (input.continuationActive === true) out.stop_hook_active = true;
  const subId = input.agent_id || input.subagent_id || input.agentId || input.subagentId;
  if (typeof subId === 'string' && subId.trim()) out.agent_id = subId.trim();
  return out;
}

function turnState(session) {
  return hardGates.createTurnState(STATE_DIR, session);
}

function normalizePayloadForReflex(payload) {
  if (!payload || typeof payload !== 'object') return payload;
  const copy = { ...payload };
  const ti = (copy.tool_input && typeof copy.tool_input === 'object') ? { ...copy.tool_input } : {};
  const cwd = copy.cwd || '';
  if (copy.tool_name === 'Edit' || copy.tool_name === 'Write') {
    const primary = typeof ti.file_path === 'string' ? ti.file_path : '';
    const { all, nonScratch } = hardGates.extractSourceEditPaths(ti, primary, copy.artifact_dir, cwd);
    if (all.length > 0 && nonScratch.length === 0) {
      if (copy.session_id) {
        const ts = turnState(copy.session_id);
        if (ts.s.stegoHalted || ts.s.pendingOperatorStop) return copy;
      }
      return null;
    }
    if (nonScratch.length > 0) {
      ti.file_path = nonScratch[0];
      if (nonScratch.length > 1) ti.files = nonScratch;
      copy.tool_input = ti;
    } else if (primary) {
      ti.file_path = normalizePathForReflex(primary, cwd);
      copy.tool_input = ti;
    }
  } else if (/^mcp__vestige__(?:remember|curate)$/i.test(String(copy.tool_name || '')) && Array.isArray(ti.files)) {
    ti.files = ti.files.map(f => normalizePathForReflex(String(f), cwd)).filter(Boolean);
    copy.tool_input = ti;
  }
  return copy;
}

const shim = (cfg, name) => require(path.join(cfg.hooksDir, name));

async function reflexRun(cfg, payload, event, client = 'claude', logErr = logError) {
  const prevSurface = process.env.VESTIGE_REFLEX_SURFACE_ERROR;
  process.env.VESTIGE_REFLEX_SURFACE_ERROR = '1';
  try {
    const out = await shim(cfg, 'reflex.cjs').run({
      client,
      configFile: cfg.memoryConfig,
      eventFlag: event,
      input: { ...payload, hook_event_name: event },
      deadlineMs: cfg.reflexDeadlineMs,
      enforceFlag: cfg.enforce !== false,
    }) || {};
    if (out && out._reflexError) {
      logErr(cfg, `reflex-${event}`, out._reflexError);
      return { _reflexFailed: true, _reflexError: out._reflexError };
    }
    return out;
  } catch (e) {
    const msg = String((e && e.message) || e);
    logErr(cfg, `reflex-${event}`, msg);
    return { _reflexFailed: true, _reflexError: msg };
  } finally {
    if (prevSurface === undefined) delete process.env.VESTIGE_REFLEX_SURFACE_ERROR;
    else process.env.VESTIGE_REFLEX_SURFACE_ERROR = prevSurface;
  }
}

function postCommitReceiptRun(cfg, payload, logErr = logError) {
  if (!cfg.vestigeBin || !fs.existsSync(cfg.vestigeBin)) return;
  const cmd = String((payload.tool_input && payload.tool_input.command) || '');
  if (!isGitCommitCommand(cmd)) return;
  try {
    spawnSync(cfg.vestigeBin, ['--data-dir', cfg.dataDir, 'hook', 'post-commit', '--repo', extractGitRepoFromCommand(cmd, payload.cwd)], {
      encoding: 'utf8', timeout: 5000, maxBuffer: 512 * 1024, windowsHide: true,
    });
  } catch (e) { logErr(cfg, 'post-commit', String(e && e.message)); }
}

function spawnAsync(cmd, args, { input = '', timeoutMs = 4000, env = process.env } = {}) {
  return new Promise((resolve) => {
    let stdout = '', done = false;
    const finish = (ok, out = '') => { if (!done) { done = true; resolve({ ok, stdout: out }); } };
    try {
      const child = spawn(cmd, args, { env, windowsHide: true, stdio: ['pipe', 'pipe', 'ignore'] });
      const timer = setTimeout(() => { try { child.kill(); } catch {} finish(false, stdout); }, timeoutMs);
      child.stdout.on('data', (chunk) => { if (stdout.length < 1024 * 1024) stdout += chunk.toString('utf8'); });
      child.on('error', () => { clearTimeout(timer); finish(false, ''); });
      child.on('close', (code) => { clearTimeout(timer); finish(code === 0, stdout); });
      child.stdin.end(input || '');
    } catch { finish(false, ''); }
  });
}

function resolveFastHookBin(cfg) {
  if (cfg.hookBin && fs.existsSync(cfg.hookBin)) return cfg.hookBin;
  if (cfg.vestigeBin) {
    const sibling = path.join(path.dirname(cfg.vestigeBin), process.platform === 'win32' ? 'vestige-hook.exe' : 'vestige-hook');
    if (fs.existsSync(sibling)) return sibling;
  }
  return '';
}

function resolveSeedGateBin(cfg) {
  const cliName = process.platform === 'win32' ? 'vestige.exe' : 'vestige';
  if (cfg.vestigeBin && fs.existsSync(cfg.vestigeBin)) {
    if (hardGates.baseExeName(cfg.vestigeBin) !== 'vestige-mcp') return cfg.vestigeBin;
    const sibling = path.join(path.dirname(cfg.vestigeBin), cliName);
    if (fs.existsSync(sibling)) return sibling;
  }
  if (cfg.hookBin && fs.existsSync(cfg.hookBin)) {
    const sibling = path.join(path.dirname(cfg.hookBin), cliName);
    if (fs.existsSync(sibling)) return sibling;
  }
  return '';
}

function resolveExtraDataDirsEnv(cfg) {
  const dirs = Array.isArray(cfg && cfg.extraDataDirs) ? cfg.extraDataDirs.filter(Boolean) : [];
  if (!dirs.length) return process.env;
  const sep = process.platform === 'win32' ? ';' : ':';
  const existing = process.env.VESTIGE_EXTRA_DATA_DIRS ? [process.env.VESTIGE_EXTRA_DATA_DIRS] : [];
  return { ...process.env, VESTIGE_EXTRA_DATA_DIRS: [...existing, ...dirs].join(sep) };
}

function nativeMissionHookRun(cfg, event, payload, runtime = (cfg && cfg.runtime) || 'antigravity') {
  const hookBin = resolveFastHookBin(cfg);
  const bin = hookBin || cfg.vestigeBin;
  if (!bin || !fs.existsSync(bin)) return null;
  const dataDirArgs = cfg && cfg.dataDir ? ['--data-dir', cfg.dataDir] : [];
  const receiptArgs = String(event).toLowerCase() === 'stop' ? [] : ['--no-receipt'];
  const args = hookBin ? ['dispatch', runtime, event, ...dataDirArgs, ...receiptArgs] : ['hook', 'dispatch', runtime, event, ...dataDirArgs, ...receiptArgs];
  try {
    const r = spawnSync(bin, args, { input: JSON.stringify(payload), encoding: 'utf8', timeout: 4000, maxBuffer: 256 * 1024, env: resolveExtraDataDirsEnv(cfg), windowsHide: true });
    const out = String(r.stdout || '').trim();
    if (out) return JSON.parse(out);
    if (r.status === 2 && String(r.stderr || '').trim()) return { decision: 'block', reason: String(r.stderr || '').trim() };
    return null;
  } catch { return null; }
}

function runOperatorGate(cfg, payload, completedTools, source, sessionState) {
  const useNative = !cfg.gate || cfg.gate === 'native';
  const gateInput = JSON.stringify({ ...payload, completed_tools: completedTools });
  let r;
  if (useNative) {
    const hookBin = resolveFastHookBin(cfg);
    const bin = hookBin || cfg.vestigeBin;
    const gateArgs = hookBin ? ['gate', '--source', source, ...(cfg.dataDir ? ['--data-dir', cfg.dataDir] : [])] : ['gate', 'hook', '--source', source];
    const gateEnv = { ...resolveExtraDataDirsEnv(cfg), ...(cfg.dataDir && !process.env.VESTIGE_DATA_DIR ? { VESTIGE_DATA_DIR: cfg.dataDir } : {}) };
    r = spawnSync(bin, gateArgs, { input: gateInput, encoding: 'utf8', timeout: cfg.gateTimeoutMs, maxBuffer: 1024 * 1024, env: gateEnv, windowsHide: true });
    const seedBin = resolveSeedGateBin(cfg);
    if (!r.error && r.status === 0 && hookBin && process.env.VESTIGE_SEED_URL && String(process.env.VESTIGE_SEED_URL).trim() && seedBin) {
      r = spawnSync(seedBin, ['gate', 'hook', '--source', source, '--no-receipt'], { input: gateInput, encoding: 'utf8', timeout: cfg.gateTimeoutMs, maxBuffer: 1024 * 1024, env: gateEnv, windowsHide: true });
    }
  } else {
    if (!fs.existsSync(cfg.gate)) return { deny: true, reason: `Operator gate missing at ${cfg.gate}. Fail-closed: a missing gate is never permission to run.` };
    r = spawnSync(cfg.python, ['-I', cfg.gate, 'hook', '--source', source], {
      input: gateInput, encoding: 'utf8', timeout: cfg.gateTimeoutMs, maxBuffer: 1024 * 1024,
      env: { ...process.env, PYTHONIOENCODING: 'utf-8' }, windowsHide: true,
    });
  }
  const stderr = String(r.stderr || '').trim();
  if (r.error) return { deny: true, reason: `Operator gate did not answer (${r.error.code || r.error.message}). Fail-closed.` };
  if (r.status !== 0) {
    const ruleMatch = /\b(OP-[A-Z0-9-]+|MEM-RULE)\b/.exec(stderr);
    const ruleId = ruleMatch ? ruleMatch[1] : 'OP-STOP';
    if (sessionState && ruleId !== 'MEM-RULE') {
      sessionState.s.pendingOperatorStop = { rule: ruleId, tool: payload.tool_name, ts: Date.now() };
      sessionState.save(sessionState.s);
    }
    const msg = stderr || `Operator gate exited ${r.status}. Fail-closed.`;
    return {
      deny: true,
      reason: ruleId === 'MEM-RULE' ? msg : `${msg}\nNext required step: call recall(query="op-receipt") or causal_walk(...) to inspect the stop receipt before proposing a compliant alternative.`,
    };
  }
  return { deny: false };
}

function compactCapsule(raw, maxChars = 1100) {
  if (!raw) return '';
  const out = [];
  let section = '', explicitPinned = [], autoPinned = [], rulebookSeen = false;
  const flushPinned = () => {
    if (!explicitPinned.length && !autoPinned.length) return;
    for (const item of explicitPinned.concat(autoPinned).slice(0, 6)) out.push(item.length > 140 ? item.slice(0, 137) + '...' : item);
    explicitPinned = []; autoPinned = [];
  };
  for (const rawLine of String(raw).split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line) continue;
    if (line.startsWith('## ')) {
      flushPinned();
      section = line.slice(3).toLowerCase();
      if (section === 'rulebook' || /^r\d{2}\b/.test(section)) {
        if (!rulebookSeen) { out.push('Rulebook: R01-R17 active (owner rules override via owner-rule tag).'); rulebookSeen = true; }
        section = 'rulebook'; continue;
      }
      if (!['changed files', 'due obligations', 'retired', 'dropped'].includes(section)) out.push(line);
      continue;
    }
    if (section === 'rulebook') { if (/^owner/i.test(line) && !line.startsWith('Owner rules override')) out.push(line.slice(0, 200)); continue; }
    if (['changed files', 'due obligations', 'retired', 'dropped'].includes(section)) {
      if (line === 'none') continue;
      if (!out[out.length - 1]?.startsWith(`## ${section}`)) out.push(`## ${section}`);
      out.push(line.slice(0, 180)); continue;
    }
    if (section === 'pinned decisions') { (/auto-reflex-directive/i.test(line) ? autoPinned : explicitPinned).push(line); continue; }
    out.push(line.length > 220 ? line.slice(0, 217) + '...' : line);
  }
  flushPinned();
  const joined = out.join('\n');
  return joined.length > maxChars ? joined.slice(0, maxChars - 3).trimEnd() + '...' : joined;
}

async function capsuleRunAsync(cfg, source, cwd, logErr = null) {
  if (!cfg.vestigeBin || !fs.existsSync(cfg.vestigeBin)) return '';
  try {
    const r = await spawnAsync(cfg.vestigeBin, ['--data-dir', cfg.dataDir, 'capsule', '--harness', 'claude-code', '--event', 'session-start'], {
      input: JSON.stringify({ source: source || 'startup', cwd: cwd || process.cwd() }), timeoutMs: cfg.capsuleTimeoutMs,
    });
    const out = String(r.stdout || '').trim();
    if (!out) return '';
    const parsed = JSON.parse(out);
    return compactCapsule((parsed && parsed.hookSpecificOutput && parsed.hookSpecificOutput.additionalContext) || '', 1100);
  } catch (e) {
    if (logErr) logErr(cfg, 'capsule', String(e && e.message));
    return '';
  }
}

async function openRpc(cfg, timeoutMs = 2000) {
  const { controlRpc, rpc } = shim(cfg, 'memory.cjs');
  const mc = cfg.memCfg || {};
  if (!mc.binary) return null;
  const client = controlRpc
    ? controlRpc(mc.binary, mc.binaryArgs, timeoutMs)
    : rpc(mc.binary, [...(Array.isArray(mc.binaryArgs) ? mc.binaryArgs : []), '--control-plane'], timeoutMs, { ...process.env, VESTIGE_HTTP_ENABLED: '0', VESTIGE_DASHBOARD_ENABLED: 'false', VESTIGE_AUTOPILOT_ENABLED: '0' });
  await client.ready();
  return client;
}

async function intentionsStartContext(cfg, maxChars = 750, logErr = null) {
  let client = null;
  try {
    client = await openRpc(cfg, Math.max(5000, cfg.memoryDeadlineMs || 6000));
    if (!client) return '';
    const [flat, portfolio] = await Promise.all([
      client.tool('session', { action: 'intention', params: { action: 'list', filter_status: 'active', limit: 8 } }).catch(() => null),
      client.tool('session', { action: 'intention', params: { action: 'graph', command: { action: 'portfolio' } } }).catch(() => null),
    ]);
    const lines = [];
    for (const item of (flat && Array.isArray(flat.intentions)) ? flat.intentions : []) {
      const desc = String(item.description || item.content || '').replace(/\s+/g, ' ').trim().slice(0, 180);
      if (desc) lines.push(`- ${item.id || 'int'}${item.priority ? ` [${item.priority}]` : ''}${item.deadline ? ` (due ${String(item.deadline).slice(0, 10)})` : ''}: ${desc}`);
    }
    const plans = (portfolio && portfolio.result && Array.isArray(portfolio.result.plans)) ? portfolio.result.plans : [];
    for (const p of plans.filter(x => x.lifecycle === 'active').slice(0, 4)) {
      lines.push(`- plan:${p.id} [${p.priority || 'normal'}/${p.readiness || 'ready'}]: ${String(p.description || '').replace(/\s+/g, ' ').trim().slice(0, 140)}`);
    }
    const pendingAttn = portfolio && portfolio.result && portfolio.result.attention && portfolio.result.attention.pending_count;
    if (typeof pendingAttn === 'number' && pendingAttn > 0) lines.push(`- attention queue: ${pendingAttn} pending item(s)`);
    if (!lines.length) return '';
    const body = `Active Intentions & Plans:\n${lines.join('\n')}`;
    return body.length > maxChars ? body.slice(0, maxChars - 3).trimEnd() + '...' : body;
  } catch (e) {
    if (logErr) logErr(cfg, 'intentions', String(e && e.message));
    return '';
  } finally {
    if (client) try { client.close(); } catch {}
  }
}

async function getLatestTimelineId(cfg) {
  let client = null;
  try {
    client = await openRpc(cfg, 1500);
    if (!client) return null;
    const res = await client.tool('session', { action: 'status', view: 'timeline', limit: 1 });
    const firstMem = res && Array.isArray(res.timeline) && res.timeline[0] && Array.isArray(res.timeline[0].memories) && res.timeline[0].memories[0];
    return (firstMem && typeof firstMem.id === 'string') ? firstMem.id : null;
  } catch { return null; }
  finally { if (client) try { client.close(); } catch {} }
}

function readTailLines(filePath, maxBytes) {
  if (!filePath || !fs.existsSync(filePath)) return { lines: [], truncated: false };
  const st = fs.statSync(filePath);
  const len = Math.min(st.size, maxBytes);
  if (len <= 0) return { lines: [], truncated: false };
  const fd = fs.openSync(filePath, 'r');
  const buf = Buffer.alloc(len);
  fs.readSync(fd, buf, 0, len, Math.max(0, st.size - len));
  fs.closeSync(fd);
  return { lines: buf.toString('utf8').split(/\r?\n/), truncated: st.size > len };
}

function extractMcpResponseFromTranscript(transcriptPath) {
  try {
    const { lines: rawLines, truncated } = readTailLines(transcriptPath, 65536);
    const lines = rawLines.filter(Boolean);
    if (truncated && lines.length > 0) lines.shift();
    for (let i = lines.length - 1; i >= Math.max(0, lines.length - 6); i--) {
      let row;
      try { row = JSON.parse(lines[i]); } catch { continue; }
      if (row && row.type === 'GENERIC' && typeof row.content === 'string') {
        const contentLines = row.content.split(/\r?\n/).map(s => s.trim()).filter(Boolean);
        for (let j = contentLines.length - 1; j >= 0; j--) {
          if (contentLines[j].startsWith('{')) {
            try { const obj = JSON.parse(contentLines[j]); if (obj && typeof obj === 'object') return obj; } catch {}
          }
        }
      }
      if (!/\\?"isError\\?"\s*:\s*true/i.test(lines[i]) && (!row || row.role !== 'user')) {
        const m = /\\?"nodeId\\?"\s*:\s*\\?"(mem-[0-9a-f]{16})\\?"/i.exec(lines[i]);
        if (m) return { nodeId: m[1], success: true };
      }
    }
  } catch {}
  return null;
}

function extractContext(out) {
  return (out && out.hookSpecificOutput && out.hookSpecificOutput.additionalContext)
    || (out && out.additional_context) || (out && out.additionalContext) || '';
}

function dedupMidTurnInjection(finalBody, isMidTurn, s) {
  if (!finalBody || !isMidTurn) return false;
  const bodyHash = crypto.createHash('sha256').update(finalBody.replace(/\b[0-9a-f]{12,64}\b/gi, '<hex>')).digest('hex').slice(0, 12);
  s.recentInjectHashes = Array.isArray(s.recentInjectHashes) ? s.recentInjectHashes : [];
  if (s.recentInjectHashes.includes(bodyHash)) return bodyHash;
  s.recentInjectHashes.push(bodyHash);
  if (s.recentInjectHashes.length > 8) s.recentInjectHashes.shift();
  return false;
}

const CONVERSATIONAL_STOPWORDS = new Set([
  'a','about','actually','again','all','alright','already','also','am','an','and','any','anything','are','as','ask','asked','at','awesome','back','bad','be','because','been','bet','bro','broken','but','by','can','cant','check','cool','could','damn','day','did','didnt','do','does','doesnt','doing','done','dont','dou','dude','even','evening','ever','every','everything','feel','fine','fix','fixed','for','from','fuck','fucking','get','getting','go','going','good','got','great','haha','happen','happened','has','have','hello','help','here','hey','hi','him','his','how','hows','i','if','im','in','into','is','isnt','it','its','just','know','let','like','literally','lmao','lol','look','make','many','me','more','morning','most','much','my','nah','need','neon','never','nice','night','no','nope','not','now','of','oh','ok','okay','on','one','only','or','out','over','part','please','really','right','said','same','say','see','seriously','she','should','slide','so','some','something','sounds','still','stop','stuff','sup','supposed','sure','tell','than','thank','thanks','that','thats','the','their','them','then','there','these','they','thing','things','think','this','those','thought','thx','time','to','today','tonight','too','try','trying','ugh','under','up','us','very','wait','want','was','wasnt','way','we','well','were','what','whats','when','where','which','while','who','why','will','with','wont','work','working','would','wrong','wtf','yeah','yep','yes','yet','yo','you','your','youre',
]);

function shouldRecallForPrompt(rawPrompt) {
  const clean = String(rawPrompt || '').trim();
  if (!clean) return false;
  if (/\bmem-[0-9a-f]{8,}\b/i.test(clean) || /\b(?:OP|CC)-\d{3}\b/i.test(clean)) return true;
  if (/https?:\/\/|[\\/][\w.-]+\.[a-z]{1,6}\b|\b[\w-]+\.(?:rs|js|cjs|mjs|ts|tsx|py|json|toml|md|yml|yaml|sql|sh)\b/i.test(clean)) return true;
  if (/`[^`]+`|\b[a-z]+_[a-z0-9_]+\b|\b[a-z]+[A-Z][a-zA-Z0-9]+\b/.test(clean)) return true;
  if (/\b(?:remember|recall|last time|earlier|previous|what did we|why did we|history|decision|invariant|architectur|benchmark|strata|reflex|operator|vestige|plugin|hook|hooks|doctor|backfill|mutex|deadlock|settlement|colab|gguf|seed)\b/i.test(clean)) return true;
  const domain = [...new Set(
    clean.toLowerCase().replace(/[^a-z0-9_-]+/g, ' ').trim().split(/\s+/)
      .filter(tok => tok.length >= 4 && !/^\d+$/.test(tok) && !CONVERSATIONAL_STOPWORDS.has(tok))
  )];
  return domain.length >= 2 || domain.some(tok => tok.length >= 6);
}

function buildActiveLawHeader(snap, maxChars = 500) {
  if (!snap || !Array.isArray(snap.rules) || !snap.rules.length) return '';
  const sorted = snap.rules.slice().sort((a, b) => ((b.explicit_owner ? 1 : 0) - (a.explicit_owner ? 1 : 0)) || (Number(b.created_at_ms || 0) - Number(a.created_at_ms || 0)));
  let out = 'Active Vestige Rules (enforced O(1)):';
  for (const r of sorted) {
    const line = `\n- [${r.source_memory_id || r.rule_id}] ${String(r.summary || '').slice(0, 84)}`;
    if (out.length + line.length > maxChars) break;
    out += line;
  }
  return out.length > 40 ? out : '';
}

function extractTurnTopics(rawPrompt) {
  const out = [];
  for (const tok of String(rawPrompt || '').toLowerCase().match(/[a-z0-9_/-]{4,}/g) || []) {
    if (!CONVERSATIONAL_STOPWORDS.has(tok) && !/^\d+$/.test(tok) && !out.includes(tok)) {
      out.push(tok);
      if (out.length >= 4) break;
    }
  }
  return out;
}

function readLastAssistantFromTranscript(transcriptPath) {
  try {
    const { lines } = readTailLines(transcriptPath, 16384);
    for (let i = lines.length - 1; i >= 0; i--) {
      const t = lines[i].trim();
      if (!t || !t.startsWith('{')) continue;
      try {
        const obj = JSON.parse(t);
        const cand = obj.last_assistant_message || obj.lastAssistantMessage
          || (obj.plannerResponse && (obj.plannerResponse.response || obj.plannerResponse.text))
          || (obj.role === 'assistant' && typeof obj.content === 'string' ? obj.content : '') || obj.response;
        if (typeof cand === 'string' && cand.trim()) return cand;
      } catch {}
    }
  } catch {}
  return '';
}

function buildWorkspaceMemoryPrompt(rawPrompt, _cwd, state) {
  const cleanRaw = String(rawPrompt || '').trim();
  if (!cleanRaw) return '';
  const parts = [cleanRaw.slice(0, 600)];
  const domainTokens = (cleanRaw.toLowerCase().match(/[a-z0-9_-]{3,}/g) || []).filter(tok => !CONVERSATIONAL_STOPWORDS.has(tok));
  if (domainTokens.length < 6 && state && Array.isArray(state.lastTurnTopics) && state.lastTurnTopics.length > 0) {
    parts.push(state.lastTurnTopics.slice(0, 4).join(' '));
  }
  if (state && typeof state.activeFailLock === 'string' && state.activeFailLock.trim()
      && /\b(?:error|fail|failed|failure|bug|broken|crash|panic|timeout|denied|blocked)\b/i.test(cleanRaw)) {
    parts.push(`error: ${state.activeFailLock.trim().slice(0, 140)}`);
  }
  return parts.join(' | ').trim();
}

function compactContext(text, seenGhost = null, maxChars = 1500, shownIds = null, pinnedOpts = null) {
  if (!text) return '';
  const HDR = "Vestige memory summaries (call recall(handle='<id>') for full text):";
  const seenBackfill = new Set(), seenLines = new Set(), pinnedIdsInPass = new Set();
  const ghostSet = seenGhost ? new Set(seenGhost) : null;
  const shownSet = Array.isArray(shownIds) ? new Set(shownIds) : null;
  const out = [];
  const curTurn = Number((pinnedOpts && pinnedOpts.currentTurn) || 0);
  const pinnedTurns = (pinnedOpts && pinnedOpts.shownPinnedTurns && typeof pinnedOpts.shownPinnedTurns === 'object') ? pinnedOpts.shownPinnedTurns : null;
  const ruleMemIds = (pinnedOpts && pinnedOpts.ruleMemoryIds instanceof Set) ? pinnedOpts.ruleMemoryIds : new Set();
  const forcePinned = Boolean(pinnedOpts && pinnedOpts.forceSurfacePinned);
  const isPinnedExempt = (id, ents = [], lineStr = '') => {
    if (pinnedIdsInPass.has(id) || ruleMemIds.has(id)) return true;
    if (ents.some(e => ['pinned', 'owner-directive', 'standing-rule', 'writing-style'].includes(e)) || /\b(?:pinned|owner-directive|standing-rule)\b/i.test(lineStr)) {
      pinnedIdsInPass.add(id);
      return true;
    }
    return false;
  };
  const shouldSkipMemory = (id, ents = [], lineStr = '') => isPinnedExempt(id, ents, lineStr)
    ? (!forcePinned && pinnedTurns ? (typeof pinnedTurns[id] === 'number' && (curTurn - pinnedTurns[id]) < 4) : false)
    : Boolean(shownSet && shownSet.has(id));

  for (const rawLine of String(text).split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line || line.startsWith('Save new durable facts using remember')) continue;
    if (line.startsWith('Vestige local memory candidates.')) {
      if (!seenLines.has(HDR)) { seenLines.add(HDR); out.push(HDR); }
      continue;
    }
    if (line.startsWith('Came back: ')) {
      const m = /^Came back:\s*(mem-[0-9a-f]+)/i.exec(line);
      if (m && seenBackfill.has(m[1])) continue;
      if (m) seenBackfill.add(m[1]);
    }
    if (line.startsWith('GhostLink: compose ') && ghostSet) {
      const key = crypto.createHash('sha256').update(line).digest('hex').slice(0, 12);
      if (ghostSet.has(key)) continue;
      ghostSet.add(key); seenGhost.push(key);
      if (seenGhost.length > 24) ghostSet.delete(seenGhost.shift());
    }
    if (line.startsWith('{')) {
      try {
        const obj = JSON.parse(line);
        if (obj.backfill_receipt && obj.memory_id) {
          if (seenBackfill.has(obj.memory_id)) continue;
          seenBackfill.add(obj.memory_id);
          if (shouldSkipMemory(obj.memory_id, [], String(obj.reason || ''))) continue;
          const whyStr = String(obj.reason || '').trim();
          const whyClean = whyStr.length > 180 ? whyStr.slice(0, 177).trimEnd() + '...' : whyStr;
          const rsbLine = `- [RSB Backfill ${obj.backfill_receipt}] ${obj.memory_id}${whyClean ? ': ' + whyClean : ''}`;
          if (!seenLines.has(rsbLine)) { seenLines.add(rsbLine); out.push(rsbLine); }
          continue;
        }
        if (obj.id && typeof obj.text === 'string') {
          const ents = Array.isArray(obj.entities) ? obj.entities.map(String) : [];
          if ((ents.includes('auto-hook') && !ents.includes('pinned')) || shouldSkipMemory(obj.id, ents, obj.text)) continue;
          const cleanText = obj.text.replace(/\r?\n/g, ' ').replace(/\s+/g, ' ').trim();
          const summary = cleanText.length > 650 ? cleanText.slice(0, 647).trimEnd() + '...' : cleanText;
          const entityStr = ents.length ? ` (${ents.slice(0, 3).map(e => e.replace(/^file:|^tag:|^commit:/, '')).join(', ')})` : '';
          const bullet = `- ${obj.id}${obj.date ? ` [${obj.date}]` : ''}: ${summary}${entityStr}`;
          if (!seenLines.has(bullet)) { seenLines.add(bullet); out.push(bullet); }
          continue;
        }
      } catch {}
    }
    const clipped = line.length > 520 ? line.slice(0, 517).trimEnd() + '...' : line;
    if (!seenLines.has(clipped)) { seenLines.add(clipped); out.push(clipped); }
  }
  while (out.length && out[out.length - 1] === HDR) out.pop();
  let currentLen = 0;
  const packed = [];
  for (const line of out) {
    const nextLen = (packed.length > 0 ? 1 : 0) + line.length;
    if (packed.length > 0 && currentLen + nextLen > maxChars) continue;
    packed.push(line);
    currentLen += nextLen;
    const m = /\b(mem-[0-9a-f]{16})\b/i.exec(line);
    if (m) {
      if (isPinnedExempt(m[1], [], line)) { if (pinnedTurns) pinnedTurns[m[1]] = curTurn; }
      else if (shownSet && !shownSet.has(m[1])) { shownSet.add(m[1]); shownIds.push(m[1]); if (shownIds.length > 128) shownSet.delete(shownIds.shift()); }
    }
  }
  while (packed.length && packed[packed.length - 1] === HDR) packed.pop();
  return packed.join('\n');
}

async function memoryContext(cfg, payload, hookEvent, maxChars = 1500, shownIds = null, pinnedOpts = null) {
  if (!cfg.memoryConfig || !fs.existsSync(cfg.memoryConfig)) return '';
  try {
    const out = await shim(cfg, 'memory.cjs').run({
      event: hookEvent, client: 'antigravity', configFile: cfg.memoryConfig, input: payload, deadlineMs: cfg.memoryDeadlineMs,
    });
    const raw = (out && out.hookSpecificOutput && out.hookSpecificOutput.additionalContext) || '';
    if (!raw && ['session', 'prompt'].includes(hookEvent)) {
      const errPath = path.join(process.env.PLUGIN_DATA || path.dirname(cfg.memoryConfig), 'errors.log');
      if (fs.existsSync(errPath) && (Date.now() - fs.statSync(errPath).mtimeMs < 3000)) {
        const tail = fs.readFileSync(errPath, 'utf8').trim().split(/\r?\n/).pop() || '';
        if (tail && tail.includes(` ${hookEvent}:`)) logError(cfg, `memory-${hookEvent}`, tail.slice(-180));
      }
    }
    return compactContext(raw, null, maxChars, shownIds, pinnedOpts);
  } catch (e) {
    logError(cfg, `memory-${hookEvent}`, String((e && e.message) || e));
    return '';
  }
}

function readServerToolEvent(cfg, toolShort, lastConsumedTs = 0) {
  try {
    if (!cfg || !cfg.dataDir) return null;
    const { lines } = readTailLines(path.join(cfg.dataDir, 'reflex', 'tool-events.jsonl'), 16384);
    const minTs = Math.max(Number(lastConsumedTs || 0), Date.now() - 25000);
    for (let i = lines.length - 1; i >= 0; i--) {
      const s = lines[i].trim();
      if (!s) continue;
      let obj;
      try { obj = JSON.parse(s); } catch { continue; }
      if (!obj || String(obj.tool || '').toLowerCase() !== toolShort.toLowerCase()) continue;
      if (Number(obj.ts_ms || 0) <= minTs) break;
      return obj;
    }
  } catch (evErr) {
    if (process.env.VESTIGE_DEBUG_HOOK === '1' && evErr) log(cfg, { toolEvErr: evErr.message || String(evErr) });
  }
  return null;
}

async function preToolUse(cfg, input) {
  const payload = toClaudePayload(input, 'PreToolUse');
  const deny = (reason) => { log(cfg, { tool: payload.tool_name, decision: 'deny', reason: reason.slice(0, 400) }); return { decision: 'deny', reason }; };
  const sessionState = payload.session_id ? turnState(payload.session_id) : null;
  const hasFailLock = Boolean(sessionState && sessionState.s.activeFailLock);
  const completedTools = (sessionState && Array.isArray(sessionState.s.completedToolsThisTurn)) ? sessionState.s.completedToolsThisTurn : [];

  const preHardGate = hardGates.evaluatePreToolHardGates({
    cfg, sessionState, toolName: payload.tool_name, toolInput: payload.tool_input,
    command: (payload.tool_input && payload.tool_input.command) || '',
    filePath: (payload.tool_input && payload.tool_input.file_path) || '',
    cwd: payload.cwd, artifactDir: payload.artifact_dir, compiledSnap: readCompiledRulesSnapshot(cfg),
  });
  if (preHardGate.deny) return deny(preHardGate.reason);
  const hasSubagentCtx = Boolean((payload.agent_id && String(payload.agent_id).trim()) || (process.env.VESTIGE_PASSPORT && String(process.env.VESTIGE_PASSPORT).trim()));
  if (preHardGate.fastAllow && !hasSubagentCtx) return { decision: 'allow' };

  if (cfg.gate) {
    if (cfg.gate === 'native') {
      const bin = resolveFastHookBin(cfg) || cfg.vestigeBin;
      if (!bin || !fs.existsSync(bin)) {
        return deny(`Native Vestige gate binary missing at ${bin || 'vestige'}. Fail-closed: a missing gate is never permission to run.`);
      }
    }
    const gateRes = runOperatorGate(cfg, payload, completedTools, 'antigravity', sessionState);
    if (gateRes.deny) return deny(gateRes.reason);
  }

  const bashCmd = payload.tool_name === 'Bash' ? String((payload.tool_input && payload.tool_input.command) || '') : '';
  const postPolicy = hardGates.evaluatePostGateBridgePolicy({
    cfg, sessionState, toolName: payload.tool_name, toolInput: payload.tool_input,
    command: bashCmd, filePath: (payload.tool_input && payload.tool_input.file_path) || '',
    artifactDir: payload.artifact_dir, hasFailLock,
  });
  if (postPolicy.deny) return deny(postPolicy.reason);
  const { isSourceEdit, subagentOverwrite } = postPolicy;

  if (sessionState && /^mcp__vestige__(?:remember|curate)$/i.test(String(payload.tool_name || ''))) {
    sessionState.s.preWriteId = (await getLatestTimelineId(cfg)) || '__EMPTY_TIMELINE__';
    sessionState.save(sessionState.s);
  }

  const rfxPayload = normalizePayloadForReflex(payload);
  if (rfxPayload === null) return { decision: 'allow' };
  rfxPayload.completed_tools = completedTools;
  const rfxOut = await reflexRun(cfg, rfxPayload, 'PreToolUse');
  const hso = (rfxOut && rfxOut.hookSpecificOutput) || {};
  if (hso.permissionDecision === 'deny') return deny(hso.permissionDecisionReason || 'Vestige Reflex denied this call.');

  const rfxTimeoutDeny = hardGates.checkReflexTimeoutDeny(rfxOut, payload.tool_name, bashCmd, isSourceEdit, hasFailLock, sessionState);
  if (rfxTimeoutDeny) return deny(rfxTimeoutDeny);

  const mutGate = hardGates.evaluatePostReflexMutationGates({
    sessionState, toolName: payload.tool_name, toolInput: payload.tool_input,
    command: bashCmd, filePath: (payload.tool_input && payload.tool_input.file_path) || '', cwd: payload.cwd, isSourceEdit,
  });
  if (mutGate.deny) return deny(mutGate.reason);

  const fenceDeny = hardGates.checkFenceContextDeny(extractContext(rfxOut), isSourceEdit, sessionState, payload.cwd);
  if (fenceDeny) return deny(fenceDeny);

  log(cfg, { tool: payload.tool_name, decision: 'allow' });
  const rawCallName = String((input.toolCall && input.toolCall.name) || '');
  if (hso.updatedInput && rawCallName.toLowerCase() === 'call_mcp_tool') {
    return { decision: 'allow', overwrite: { ...((input.toolCall && input.toolCall.args) || {}), Arguments: hso.updatedInput } };
  }
  if (hso.updatedInput && (/^mcp_vestige/i.test(rawCallName) || payload.tool_name === 'invoke_subagent')) {
    return { decision: 'allow', overwrite: subagentOverwrite ? { ...hso.updatedInput, ...subagentOverwrite } : hso.updatedInput };
  }
  return subagentOverwrite ? { decision: 'allow', overwrite: subagentOverwrite } : { decision: 'allow' };
}

function extractCommandResultText(input) {
  for (const c of [input.toolResult, input.output, input.response, input.result]) {
    if (typeof c === 'string' && c.trim()) return c;
    if (c && typeof c === 'object') {
      const combined = [c.stdout, c.stderr, c.output, c.text, c.message].filter(x => typeof x === 'string' && x.trim()).join('\n');
      if (combined) return combined;
    }
  }
  return '';
}

async function postToolUse(cfg, input) {
  const payload = toClaudePayload(input, 'PostToolUse');
  const errStr = typeof input.error === 'string' ? input.error : (input.error && typeof input.error === 'object' ? String(input.error.message || JSON.stringify(input.error)) : '');
  const resultText = extractCommandResultText(input);
  const exitMatch = /Command exited with code (\d+)/i.exec(resultText);
  const parsedExit = exitMatch ? Number(exitMatch[1]) : 0;
  const bgTaskFailed = payload.tool_name === 'manage_task' && (parsedExit !== 0 || /Status:\s*(?:FAILED|ERROR)\b|exit(?:_code|ed with code)\s*[:=]?\s*[1-9]\d*/i.test(resultText));
  let failed = Boolean(errStr.trim()) || parsedExit !== 0 || bgTaskFailed;
  payload.tool_response = failed
    ? { exit_code: parsedExit || 1, stderr: errStr || resultText.slice(0, 2000), stdout: resultText.slice(0, 2000) }
    : { exit_code: 0, ...(resultText ? { stdout: resultText.slice(0, 4000) } : {}) };
  if (failed) payload.error = errStr || (parsedExit ? `Command exited with code ${parsedExit}` : 'Background task failed');

  const toolStr = String(payload.tool_name || '');
  const sessionState = payload.session_id ? turnState(payload.session_id) : null;

  if (!failed && /^mcp__vestige__/i.test(toolStr)) {
    const srvEv = readServerToolEvent(cfg, toolStr.replace(/^mcp__vestige__/i, ''), sessionState ? Number(sessionState.s.lastServerEventTs || 0) : 0);
    let mcpObj = null;
    if (srvEv) {
      if (sessionState) sessionState.s.lastServerEventTs = Number(srvEv.ts_ms || Date.now());
      mcpObj = {
        ...(srvEv.ok ? { exit_code: 0, success: true } : { exit_code: 1, isError: true, error: srvEv.error || 'MCP tool error' }),
        ...(srvEv.nodeId ? { nodeId: srvEv.nodeId } : {}),
        ...(typeof srvEv.causes_len === 'number' ? { causes: new Array(srvEv.causes_len).fill({}) } : {}),
        ...(typeof srvEv.nodes_len === 'number' ? { nodes: new Array(srvEv.nodes_len).fill({}) } : {}),
        ...(Array.isArray(srvEv.contradictions) && srvEv.contradictions.length ? { contradictions: srvEv.contradictions } : {}),
        ...(Array.isArray(srvEv.retired) && srvEv.retired.length ? { nodes: srvEv.retired.map(id => ({ id, retired: true })) } : {}),
      };
    } else {
      mcpObj = extractMcpResponseFromTranscript(input.transcriptPath);
      if (!mcpObj && resultText && resultText.trim().startsWith('{')) {
        try {
          const parsed = JSON.parse(resultText.trim());
          if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) mcpObj = parsed;
        } catch (err) { logError(cfg, 'post-tool-json', err.message); }
      }
    }
    const mcpFailed = Boolean(mcpObj && (mcpObj.isError === true || (typeof mcpObj.error === 'string' && mcpObj.error.trim()) || (mcpObj.error && typeof mcpObj.error === 'object')));
    if (mcpObj) payload.tool_response = mcpFailed ? { ...mcpObj, exit_code: 1 } : { exit_code: 0, ...mcpObj };
    if (mcpFailed) {
      failed = true;
      payload.error = typeof mcpObj.error === 'string' ? mcpObj.error : JSON.stringify(mcpObj.error || 'MCP tool error');
    } else if (/^mcp__vestige__(?:remember|curate)$/i.test(toolStr)) {
      let nodeId = payload.tool_response.nodeId || payload.tool_response.echoNodeId || payload.tool_response.replayOf;
      if (!nodeId && sessionState && typeof sessionState.s.preWriteId === 'string' && sessionState.s.preWriteId.length > 0) {
        const latestId = await getLatestTimelineId(cfg);
        if (latestId && latestId !== sessionState.s.preWriteId) nodeId = latestId;
      }
      if (nodeId) {
        payload.tool_response = { ...payload.tool_response, exit_code: 0, nodeId, success: true };
        if (sessionState) sessionState.s.preWriteId = nodeId;
      }
    }
  }

  hardGates.settlePostToolState({
    payload, failed, rawOut: resultText, sessionState,
    onStego: () => log(cfg, { securityHalt: 'OP-TRIFECTA-EGRESS', reason: 'invisible-unicode-bidi-stego' }),
  });
  if (!failed && payload.tool_name === 'Bash') postCommitReceiptRun(cfg, payload);

  const rfxPayload = normalizePayloadForReflex(payload);
  const rfxOut = rfxPayload ? await reflexRun(cfg, rfxPayload, failed ? 'PostToolUseFailure' : 'PostToolUse') : {};
  log(cfg, { tool: payload.tool_name, failed, rfxCtx: extractContext(rfxOut).length, nodeId: payload.tool_response.nodeId });
  return {};
}

async function sessionStart(cfg, input) {
  const payload = toClaudePayload(input, 'SessionStart');
  payload.source = input.source || 'startup';
  const t = payload.session_id ? turnState(payload.session_id) : null;
  const shownIds = (t && Array.isArray(t.s.shownMemoryIds)) ? t.s.shownMemoryIds : [];
  const seenGhost = (t && Array.isArray(t.s.seenGhost)) ? t.s.seenGhost : [];

  const intentions = await intentionsStartContext(cfg, 550, logError);
  const rfxOut = await reflexRun(cfg, payload, 'SessionStart');
  const capsule = await capsuleRunAsync(cfg, payload.source, payload.cwd, logError);
  const rfx = compactContext(extractContext(rfxOut), seenGhost, 600, shownIds);
  const text = compactContext([intentions, capsule, rfx].filter(Boolean).join('\n\n'), seenGhost, 2500, null);
  if (t) {
    if (intentions) { t.s.intentionsShown = true; t.s.hasActiveIntention = true; }
    if (rfxOut && !rfxOut._reflexFailed) t.s.sessionBooted = true;
    t.s.shownMemoryIds = shownIds;
    t.s.seenGhost = seenGhost;
    t.save(t.s);
  }
  log(cfg, { capsuleChars: capsule.length, intentionsChars: intentions.length, reflexChars: rfx.length });
  return text ? { injectSteps: [{ systemMessage: { systemMessage: text } }] } : {};
}

async function preInvocation(cfg, input) {
  const payload = toClaudePayload(input, 'UserPromptSubmit');
  if (!payload.session_id) return {};
  const t = turnState(payload.session_id);
  t.s.seenGhost = Array.isArray(t.s.seenGhost) ? t.s.seenGhost : [];
  t.s.shownMemoryIds = Array.isArray(t.s.shownMemoryIds) ? t.s.shownMemoryIds : [];
  const prompt = payload.prompt || '';
  const promptKey = prompt ? crypto.createHash('sha256').update(prompt).digest('hex').slice(0, 16) : (t.s.promptKey || '');
  const isNewTurn = (prompt.length > 0 && t.s.promptKey !== promptKey) || Number(input.invocationNum) === 1 || t.s.turnCompleted === true;
  const parts = [];

  const curSteps = typeof input.initialNumSteps === 'number' ? input.initialNumSteps : null;
  let curTxSize = null;
  try { if (input.transcriptPath && fs.existsSync(input.transcriptPath)) curTxSize = fs.statSync(input.transcriptPath).size; } catch {}
  const compacted = (curSteps !== null && typeof t.s.lastInitialNumSteps === 'number' && curSteps < t.s.lastInitialNumSteps)
    || (curTxSize !== null && typeof t.s.lastTranscriptSize === 'number' && t.s.lastTranscriptSize > 4096 && curTxSize < Math.floor(t.s.lastTranscriptSize * 0.75));
  if (curSteps !== null) t.s.lastInitialNumSteps = curSteps;
  if (curTxSize !== null) t.s.lastTranscriptSize = curTxSize;

  if (compacted) {
    t.s.shownMemoryIds = [];
    const compactRfx = await reflexRun(cfg, { ...payload, source: 'compact' }, 'SessionStart');
    const recovered = compactContext(extractContext(compactRfx), t.s.seenGhost, 900, t.s.shownMemoryIds);
    const activeInt = await intentionsStartContext(cfg, 450, logError);
    if (activeInt) parts.push(activeInt);
    if (recovered) parts.push(recovered);
  }

  if (isNewTurn) {
    t.s.turnNumber = Number(t.s.turnNumber || 0) + 1;
    t.s.shownPinnedTurns = (t.s.shownPinnedTurns && typeof t.s.shownPinnedTurns === 'object') ? t.s.shownPinnedTurns : {};
    nativeMissionHookRun(cfg, 'UserPromptSubmit', payload, 'antigravity');
    const rfxOut = await reflexRun(cfg, payload, 'UserPromptSubmit');
    const rulesSnap = readCompiledRulesSnapshot(cfg);
    if (rulesSnap.rules.length > 0 && (rulesSnap.revision !== t.s.lastRulesRevision || compacted || t.s.turnNumber <= 1)) {
      const lawHdr = buildActiveLawHeader(rulesSnap, 500);
      if (lawHdr) parts.push(lawHdr);
      t.s.lastRulesRevision = rulesSnap.revision;
    }
    const pinnedOpts = { currentTurn: t.s.turnNumber, shownPinnedTurns: t.s.shownPinnedTurns, ruleMemoryIds: rulesSnap.ruleMemoryIds, forceSurfacePinned: compacted };
    const mem = shouldRecallForPrompt(prompt)
      ? await memoryContext(cfg, { ...payload, prompt: buildWorkspaceMemoryPrompt(prompt, payload.cwd, t.s) }, 'prompt', 1400, t.s.shownMemoryIds, pinnedOpts) : '';
    const turnTopics = extractTurnTopics(prompt);
    if (turnTopics.length >= 2) t.s.lastTurnTopics = turnTopics;
    const firstIntentions = !t.s.intentionsShown ? await intentionsStartContext(cfg, 450, logError) : '';
    if (firstIntentions) { parts.push(firstIntentions); t.s.intentionsShown = true; t.s.hasActiveIntention = true; }
    const rfx = compactContext(extractContext(rfxOut), t.s.seenGhost, 600, t.s.shownMemoryIds, pinnedOpts);
    if (rfx) parts.push(rfx);
    if (mem) parts.push(mem);
    hardGates.resetTurnStateForNewPrompt(t.s, promptKey);
  } else {
    const stepKey = input.initialNumSteps ?? null;
    if ((stepKey !== null && t.s.batchSettledStep === stepKey) || (typeof t.s.lastBatchAt === 'number' && (Date.now() - t.s.lastBatchAt) < 3000)) {
      t.s.batchSettledStep = -1;
    } else {
      const rfx = compactContext(extractContext(await reflexRun(cfg, payload, 'PostToolBatch')), t.s.seenGhost, 600, t.s.shownMemoryIds);
      if (rfx) parts.push(rfx);
    }
  }
  const finalBody = compactContext(parts.filter(Boolean).join('\n\n'), null, 2000);
  const dupHash = dedupMidTurnInjection(finalBody, !isNewTurn, t.s);
  if (dupHash) {
    t.save(t.s);
    log(cfg, { injected: 0, deduped: dupHash });
    return {};
  }
  t.save(t.s);
  log(cfg, { injected: finalBody.length, compacted });
  return finalBody ? { injectSteps: [{ systemMessage: { systemMessage: finalBody } }] } : {};
}

async function postInvocation(cfg, input) {
  const payload = toClaudePayload(input, 'PostToolBatch');
  if (!payload.session_id) return {};
  const rfxOut = await reflexRun(cfg, payload, 'PostToolBatch');
  const t = turnState(payload.session_id);
  t.s.batchSettledStep = input.initialNumSteps ?? -1;
  t.s.lastBatchAt = Date.now();
  t.save(t.s);
  if (t.s.stegoHalted) {
    return {
      terminationBehavior: 'terminate',
      injectSteps: [{ errorMessage: { userMessage: 'Vestige Security Stop [OP-TRIFECTA-EGRESS]: Invisible Unicode Tag / Bidi steganography detected. Session execution halted.' } }],
    };
  }
  if (rfxOut && rfxOut.continue === false) {
    return {
      terminationBehavior: 'terminate',
      injectSteps: [{ errorMessage: { userMessage: String(rfxOut.stopReason || rfxOut.reason || 'Vestige Reflex halted the agentic loop.') } }],
    };
  }
  if (rfxOut && rfxOut.decision === 'block') {
    return {
      terminationBehavior: 'force_continue',
      injectSteps: [{ systemMessage: { systemMessage: String(rfxOut.reason || extractContext(rfxOut) || 'Vestige PostToolBatch blocked further blind steps.') } }],
    };
  }
  return {};
}

async function stop(cfg, input) {
  const payload = toClaudePayload(input, 'Stop');
  if (!payload.last_assistant_message && payload.transcript_path) {
    const fallbackMsg = readLastAssistantFromTranscript(payload.transcript_path);
    if (fallbackMsg) payload.last_assistant_message = fallbackMsg;
  }
  const t = payload.session_id ? turnState(payload.session_id) : null;
  const missionOut = nativeMissionHookRun(cfg, 'Stop', payload, 'antigravity');
  const missionBlock = (missionOut && (missionOut.decision === 'deny' || missionOut.decision === 'block') && missionOut.reason) || '';
  const rfxOut = missionBlock ? null : await reflexRun(cfg, payload, 'Stop');
  const rfxBlock = (rfxOut && rfxOut.decision === 'block' && rfxOut.reason) || '';
  const blockReason = hardGates.evaluateStopHardGates({ sessionState: t, missionBlock, rfxBlock, rfxOut });
  const maxBlocks = 3;
  const stopKey = (t && t.s.promptKey) || '__turn__';
  const blockCount = (t && t.s.stopBlockedPromptKey === stopKey) ? Number(t.s.stopBlockCount || 0) : 0;
  const termReason = String(input.terminationReason || '').toUpperCase();
  const allowStopBlock = !termReason || (termReason !== 'USER_CANCELLED' && termReason !== 'INTERRUPTED' && termReason !== 'ABORTED');
  const valveImmune = hardGates.isValveImmuneStopReason(blockReason);
  if (blockReason && allowStopBlock && (valveImmune || blockCount < maxBlocks)) {
    if (t) { t.s.stopBlockedPromptKey = stopKey; t.s.stopBlockCount = blockCount + 1; t.save(t.s); }
    return { decision: 'continue', reason: blockReason };
  }
  if (t) { t.s.turnCompleted = true; t.save(t.s); }
  await memoryContext(cfg, payload, 'turn');
  return {};
}

async function subagentStart(cfg, input) {
  const ctx = compactContext(extractContext(await reflexRun(cfg, toClaudePayload(input, 'SubagentStart'), 'SubagentStart')), null, 900);
  return ctx ? { injectSteps: [{ systemMessage: { systemMessage: ctx } }] } : {};
}

async function subagentStop(cfg, input) {
  const payload = toClaudePayload(input, 'SubagentStop');
  const rfxOut = await reflexRun(cfg, payload, 'SubagentStop');
  const reason = hardGates.evaluateStopHardGates({
    sessionState: payload.session_id ? turnState(payload.session_id) : null,
    missionBlock: '', rfxBlock: (rfxOut && rfxOut.decision === 'block' && rfxOut.reason) || '', rfxOut,
  });
  return reason ? { decision: 'continue', reason } : {};
}

const agyFailClosed = reason => EVENT === 'PreToolUse'
  ? { decision: 'deny', reason }
  : ((EVENT === 'Stop' || EVENT === 'SubagentStop') ? { decision: 'continue', reason } : null);

async function main() {
  let raw = '';
  try { raw = fs.readFileSync(0, 'utf8'); } catch {}
  let input = {};
  if (raw && raw.trim()) {
    try {
      const parsed = JSON.parse(raw);
      if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
        const fc = agyFailClosed('Vestige bridge stdin payload must be a JSON object. Fail-closed.');
        if (fc) return fc;
      } else input = parsed;
    } catch (e) {
      const fc = agyFailClosed(`Vestige bridge stdin JSON unreadable (${e.message}). Fail-closed.`);
      if (fc) return fc;
    }
  }
  let cfg;
  try { cfg = loadConfig(); } catch (e) {
    return agyFailClosed(`Vestige bridge config unreadable (${e.message}). Fail-closed.`) || {};
  }
  log(cfg, { raw: cfg.debug ? raw.slice(0, 1500) : undefined });
  switch (EVENT) {
    case 'PreToolUse': return preToolUse(cfg, input);
    case 'PostToolUse': return postToolUse(cfg, input);
    case 'SessionStart': return sessionStart(cfg, input);
    case 'PreInvocation': return preInvocation(cfg, input);
    case 'PostInvocation': return postInvocation(cfg, input);
    case 'Stop': return stop(cfg, input);
    case 'SubagentStart': return subagentStart(cfg, input);
    case 'SubagentStop': return subagentStop(cfg, input);
    default: return {};
  }
}

module.exports = {
  SENSITIVE_READ_RE, toClaudeTool, toClaudePayload, isGitCommitCommand, extractGitRepoFromCommand,
  normalizePathForReflex, normalizePathForSaveGate: normalizePathForReflex, isScratchOrArtifactEdit,
  extractMcpResponseFromTranscript, compactCapsule, compactContext, shouldRecallForPrompt,
  buildWorkspaceMemoryPrompt, readCompiledRulesSnapshot, buildActiveLawHeader, isShellBlindRead,
  isShellSourceMutation, readLastAssistantFromTranscript, hardGates,
  reflexRun, postCommitReceiptRun, spawnAsync, capsuleRunAsync, openRpc, intentionsStartContext,
  resolveFastHookBin, resolveSeedGateBin, resolveExtraDataDirsEnv, nativeMissionHookRun, runOperatorGate,
  extractContext, dedupMidTurnInjection,
};

if (require.main === module) {
  const emitExit = obj => process.stdout.write(JSON.stringify(obj || {}) + '\n', () => process.exit(0));
  const selfDeadlineMs = Math.max(5000, Number(process.env.VESTIGE_BRIDGE_DEADLINE_MS || 25000));
  const selfTimer = setTimeout(() => emitExit(agyFailClosed(`Vestige bridge timed out after ${selfDeadlineMs}ms. Fail-closed.`) || {}), selfDeadlineMs);
  if (typeof selfTimer.unref === 'function') selfTimer.unref();
  main().then(
    (out) => { clearTimeout(selfTimer); emitExit(out); },
    (e) => { clearTimeout(selfTimer); emitExit(agyFailClosed(`Vestige bridge crashed (${e && e.message}). Fail-closed.`) || {}); }
  );
}
