#!/usr/bin/env node
'use strict';
// Vestige <-> Antigravity unified hook bridge.
//
// Antigravity speaks camelCase hook JSON ({conversationId, toolCall:{id,name,args}, stepIdx, ...})
// and answers with {decision, reason, overwrite} / {injectSteps}. Vestige's shipped hooks speak
// the Claude Code dialect ({session_id, tool_name, tool_input, ...}). All policy, save-gate,
// anti-spiral escalation, call-coach, blast-radius, anchor-watch, and stop verification live
// inside ONE Operator gate + ONE native Rust Reflex engine inside vestige-mcp:
//
//   SessionStart   -> Operator turnover + `vestige capsule` + active Intention Graph/list +
//                     memory hook (`session` packet) + Reflex `SessionStart`.
//   PreInvocation  -> Step 1: memory hook (`prompt` recall + RSB) + Reflex `UserPromptSubmit`
//                     (+ active intentions); later steps: Reflex `PostToolBatch` + pending alerts.
//   PreToolUse     -> Operator gate (`operator-gate.py`, FAIL-CLOSED when configured) +
//                     Reflex `PreToolUse` (Anti-Spiral Stage 1/2, Commit-Gate, Execution Lease,
//                     Call Coach CC-001..CC-012 + overwrite, Blast-Radius, Chesterton's Fence).
//   PostToolUse    -> Extracts real MCP JSON (`nodeId`, etc.) from transcript, settles git post-commit
//                     receipts, and feeds Rust Reflex `PostToolUse` / `PostToolUseFailure`.
//   PostInvocation -> Reflex `PostToolBatch` (queues batch/spin/spiral notices for PreInvocation).
//   Stop           -> memory hook (`turn` flush) + native MissionContract + Reflex `Stop` (real remember receipt required).
//
// Usage: node agy-bridge.cjs --event <Event> [--config <bridge.json>]
const fs = require('fs');
const os = require('os');
const path = require('path');
const crypto = require('crypto');
const { spawnSync, spawn } = require('child_process');

const argv = process.argv.slice(2);
const flag = (name, dflt) => { const i = argv.indexOf(name); return i >= 0 && argv[i + 1] ? argv[i + 1] : dflt; };
const EVENT = flag('--event', '');
const HERE = __dirname;
const CONFIG_FILE = flag('--config', path.join(HERE, 'bridge.json'));
const STATE_DIR = process.env.PLUGIN_DATA
  ? path.join(process.env.PLUGIN_DATA, 'state')
  : path.join(os.homedir(), '.vestige', 'antigravity');

function resolveHome(p) {
  return typeof p === 'string' ? p.replace(/^~(?=$|[\\/])/, os.homedir()) : p;
}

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
    const errDir = process.env.PLUGIN_DATA ? process.env.PLUGIN_DATA : (CONFIG_FILE ? path.dirname(CONFIG_FILE) : STATE_DIR);
    fs.mkdirSync(errDir, { recursive: true });
    const file = path.join(errDir, 'errors.log');
    if (fs.existsSync(file) && fs.statSync(file).size > 256 * 1024) fs.renameSync(file, file + '.1');
    fs.appendFileSync(file, `${new Date().toISOString()} agy-${scope}: ${message}\n`);
  } catch {}
  log(cfg, { errorScope: scope, error: message });
}

// ---------------------------------------------------------------- translation
function parseArgumentsField(rawArgs) {
  if (rawArgs && typeof rawArgs === 'object' && !Array.isArray(rawArgs)) return rawArgs;
  if (typeof rawArgs === 'string' && rawArgs.trim()) {
    try {
      const parsed = JSON.parse(rawArgs);
      if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) return parsed;
    } catch {}
  }
  return {};
}

function toClaudeTool(call) {
  const name = String((call && call.name) || '');
  const a = (call && call.args && typeof call.args === 'object') ? call.args : {};
  const lname = name.toLowerCase();
  const pathArg = a.Path || a.AbsolutePath || a.TargetFile || a.FilePath || a.File
    || a.SearchPath || a.SearchDirectory || a.DirectoryPath || a.path || a.file_path;

  if (lname === 'call_mcp_tool' && /vestige/i.test(String(a.ServerName || '')) && a.ToolName) {
    const cleanTool = String(a.ToolName).replace(/^"+|"+$/g, '');
    return {
      tool_name: `mcp__vestige__${cleanTool}`,
      tool_input: parseArgumentsField(a.Arguments),
    };
  }
  const mcpMatch = /^mcp_vestige(?:_vestige)?_(.+)$/i.exec(name);
  if (mcpMatch) {
    return { tool_name: `mcp__vestige__${mcpMatch[1]}`, tool_input: a };
  }
  if (
    typeof a.CommandLine === 'string'
    || /^(run_command|run_shell_command|send_command_input|command)$/.test(lname)
    || (lname === 'manage_task' && String(a.Action || '').toLowerCase() === 'send_input')
  ) {
    const tool_input = { command: String(a.CommandLine || a.Input || a.command || '') };
    if (a.Cwd) tool_input.cwd = a.Cwd;
    if (a.IsDaemon === true || (a.WaitMsBeforeAsync !== undefined && Number(a.WaitMsBeforeAsync) <= 500)) {
      tool_input.run_in_background = true;
    }
    return { tool_name: 'Bash', tool_input };
  }
  if (
    typeof a.Target === 'string' && typeof a.Replacement === 'string'
    || Array.isArray(a.ReplacementChunks)
    || /^(edit_file|replace_file_content|multi_replace_file_content)$/.test(lname)
  ) {
    let oldStr = typeof a.Target === 'string' ? a.Target : String(a.TargetContent || a.old_string || a.OldText || '');
    let newStr = typeof a.Replacement === 'string' ? a.Replacement : String(a.ReplacementContent || a.new_string || a.NewText || '');
    if (Array.isArray(a.ReplacementChunks) && a.ReplacementChunks.length > 0) {
      const chunkOld = a.ReplacementChunks.map(c => String((c && (c.TargetContent || c.Target || c.old_string)) || '')).filter(Boolean).join('\n');
      const chunkNew = a.ReplacementChunks.map(c => String((c && (c.ReplacementContent || c.Replacement || c.new_string)) || '')).filter(Boolean).join('\n');
      if (chunkOld) oldStr = oldStr ? `${oldStr}\n${chunkOld}` : chunkOld;
      if (chunkNew) newStr = newStr ? `${newStr}\n${chunkNew}` : chunkNew;
    }
    return { tool_name: 'Edit', tool_input: { file_path: pathArg || '', old_string: oldStr, new_string: newStr } };
  }
  if ((typeof a.Content === 'string' || typeof a.CodeContent === 'string') && pathArg) {
    const content = typeof a.Content === 'string' ? a.Content : a.CodeContent;
    if (a.Append === true) return { tool_name: 'Edit', tool_input: { file_path: pathArg, old_string: '', new_string: content } };
    return { tool_name: 'Write', tool_input: { file_path: pathArg, content } };
  }
  if (/^write_(?:to_)?file$/i.test(lname) && pathArg) {
    return { tool_name: 'Write', tool_input: { file_path: pathArg, content: String(a.CodeContent || a.Content || '') } };
  }
  if (/^(read_file|view_file|view_file_outline|view_code_item|read_resource)$/.test(lname) && (pathArg || a.Uri)) {
    const tool_input = { file_path: pathArg || String(a.Uri || '') };
    const startLine = Number(a.StartLine ?? a.offset);
    const endLine = Number(a.EndLine);
    if (Number.isFinite(startLine) && startLine > 0) tool_input.offset = startLine;
    if (Number.isFinite(endLine) && endLine > 0) {
      tool_input.limit = Number.isFinite(startLine) && startLine > 0 ? Math.max(1, endLine - startLine + 1) : endLine;
    } else if (Number.isFinite(Number(a.limit)) && Number(a.limit) > 0) {
      tool_input.limit = Number(a.limit);
    }
    if (Number.isFinite(Number(a.ByteOffset)) && Number(a.ByteOffset) > 0) {
      tool_input.byte_offset = Number(a.ByteOffset);
    }
    return { tool_name: 'Read', tool_input };
  }
  if (/^(grep_search|grep)$/i.test(lname)) {
    return { tool_name: 'Grep', tool_input: { ...a, file_path: pathArg || '' } };
  }
  if (/^(find_by_name|list_dir|list_resources|glob)$/i.test(lname)) {
    return { tool_name: 'Glob', tool_input: { ...a, file_path: pathArg || '' } };
  }
  if (/^(search_web|web_search)$/i.test(lname)) {
    return { tool_name: 'search_web', tool_input: { query: String(a.query || a.Query || ''), ...a } };
  }
  if (/^(read_url_content|fetch_url)$/i.test(lname)) {
    return { tool_name: 'read_url_content', tool_input: a };
  }
  if (/^(invoke_subagent|agent|task)$/i.test(lname)) {
    return { tool_name: 'invoke_subagent', tool_input: a };
  }
  if (lname === 'manage_task') {
    return { tool_name: 'manage_task', tool_input: { action: String(a.Action || a.action || ''), task_id: String(a.TaskId || a.task_id || ''), ...a } };
  }
  if (/^(swarm|run_workflow|manage_subagents|schedule|send_message)$/i.test(lname)) {
    return { tool_name: lname, tool_input: a };
  }
  if (/^browser_/i.test(lname)) {
    return { tool_name: lname, tool_input: a };
  }
  return { tool_name: name, tool_input: a };
}

function toClaudePayload(input, hookEvent) {
  const session = String(input.conversationId || '');
  const ws = Array.isArray(input.workspacePaths) && input.workspacePaths[0] ? input.workspacePaths[0] : (input.cwd || process.cwd());
  const out = {
    hook_event_name: hookEvent,
    session_id: session,
    cwd: ws,
    transcript_path: input.transcriptPath || '',
    artifact_dir: input.artifactDirectoryPath || '',
    source: 'antigravity',
  };
  if (input.toolCall) {
    Object.assign(out, toClaudeTool(input.toolCall));
    if (out.tool_input && out.tool_input.cwd) out.cwd = out.tool_input.cwd;
    out.tool_use_id = String(input.toolCall.id || `agy-${session.slice(0, 8)}-${input.stepIdx ?? 'x'}`);
  }
  if (typeof input.lastUserInput === 'string') out.prompt = input.lastUserInput;
  if (typeof input.lastAssistantMessage === 'string') out.last_assistant_message = input.lastAssistantMessage;
  if (input.continuationActive === true) out.stop_hook_active = true;
  return out;
}

function findGitRootForPath(absFile) {
  try {
    let dir = path.dirname(absFile);
    for (let depth = 0; depth < 16; depth++) {
      if (fs.existsSync(path.join(dir, '.git'))) return dir;
      const parent = path.dirname(dir);
      if (!parent || parent === dir) break;
      dir = parent;
    }
  } catch {}
  return null;
}

function normalizePathForReflex(rawPath, cwd) {
  if (typeof rawPath !== 'string' || !rawPath.trim()) return '';
  const stripped = rawPath.trim().replace(/#.*$/, '').replace(/:(\d+(?:-\d+)?)$/, '');
  const slash = (p) => p.replace(/\\/g, '/').replace(/^\.\//, '');
  try {
    if (path.isAbsolute(stripped)) {
      const absFile = path.normalize(stripped);
      const gitRoot = findGitRootForPath(absFile);
      if (gitRoot) {
        const cmpFile = process.platform === 'win32' ? absFile.toLowerCase() : absFile;
        const cmpRoot = process.platform === 'win32' ? gitRoot.toLowerCase() : gitRoot;
        const prefix = cmpRoot.endsWith(path.sep) ? cmpRoot : cmpRoot + path.sep;
        if (cmpFile.startsWith(prefix)) {
          return slash(absFile.slice(prefix.length));
        }
      }
    }
    if (cwd) {
      const absFile = path.isAbsolute(stripped) ? path.normalize(stripped) : path.resolve(cwd, stripped);
      const absCwd = path.resolve(cwd);
      const cmpFile = process.platform === 'win32' ? absFile.toLowerCase() : absFile;
      const cmpCwd = process.platform === 'win32' ? absCwd.toLowerCase() : absCwd;
      const prefix = cmpCwd.endsWith(path.sep) ? cmpCwd : cmpCwd + path.sep;
      if (cmpFile.startsWith(prefix)) {
        return slash(absFile.slice(prefix.length));
      }
    }
  } catch {}
  return slash(stripped);
}

function isScratchOrArtifactEdit(filePath, artifactDir) {
  if (!filePath) return false;
  const norm = filePath.replace(/\\/g, '/').toLowerCase();
  if (artifactDir) {
    const normArt = artifactDir.replace(/\\/g, '/').toLowerCase().replace(/\/+$/, '');
    if (normArt && (norm === normArt || norm.startsWith(normArt + '/'))) return true;
  }
  // Never exempt /.gemini/config/plugins/vestige/ or /.vestige/ — those are protected kernel paths!
  if (norm.includes('/.gemini/antigravity/brain/')) return true;
  return false;
}

function normalizePayloadForReflex(payload) {
  if (!payload || typeof payload !== 'object') return payload;
  const copy = { ...payload };
  const ti = (copy.tool_input && typeof copy.tool_input === 'object') ? { ...copy.tool_input } : {};
  const cwd = copy.cwd || '';
  if ((copy.tool_name === 'Edit' || copy.tool_name === 'Write') && typeof ti.file_path === 'string') {
    if (isScratchOrArtifactEdit(ti.file_path, copy.artifact_dir)) {
      return null;
    }
    ti.file_path = normalizePathForReflex(ti.file_path, cwd);
    copy.tool_input = ti;
  } else if (/^mcp__vestige__(?:remember|curate)$/i.test(String(copy.tool_name || '')) && Array.isArray(ti.files)) {
    ti.files = ti.files.map(f => normalizePathForReflex(String(f), cwd)).filter(Boolean);
    copy.tool_input = ti;
  }
  return copy;
}

function readStdin() {
  try { return fs.readFileSync(0, 'utf8'); } catch { return ''; }
}

// ---------------------------------------------------------------- memory + reflex + capsule
function shim(cfg, name) {
  return require(path.join(cfg.hooksDir, name));
}

async function reflexRun(cfg, payload, event) {
  const prevSurface = process.env.VESTIGE_REFLEX_SURFACE_ERROR;
  process.env.VESTIGE_REFLEX_SURFACE_ERROR = '1';
  try {
    const reflex = shim(cfg, 'reflex.cjs');
    const out = await reflex.run({
      client: 'claude',
      configFile: cfg.memoryConfig,
      eventFlag: event,
      input: { ...payload, hook_event_name: event },
      deadlineMs: cfg.reflexDeadlineMs,
    }) || {};
    if (out && out._reflexError) {
      logError(cfg, `reflex-${event}`, out._reflexError);
      if (!['UserPromptSubmit', 'SessionStart', 'PreToolUse'].includes(event)) {
        return { _reflexFailed: true, _reflexError: out._reflexError };
      }
      return {
        _reflexFailed: true,
        _reflexError: out._reflexError,
        hookSpecificOutput: {
          hookEventName: event,
          additionalContext: `Vestige Reflex alert (${event}): ${out._reflexError}.`,
        },
      };
    }
    return out;
  } catch (e) {
    const msg = String((e && e.message) || e);
    logError(cfg, `reflex-${event}`, msg);
    if (!['UserPromptSubmit', 'SessionStart', 'PreToolUse'].includes(event)) {
      return { _reflexFailed: true, _reflexError: msg };
    }
    return {
      _reflexFailed: true,
      _reflexError: msg,
      hookSpecificOutput: {
        hookEventName: event,
        additionalContext: `Vestige Reflex alert (${event}): ${msg}.`,
      },
    };
  } finally {
    if (prevSurface === undefined) delete process.env.VESTIGE_REFLEX_SURFACE_ERROR;
    else process.env.VESTIGE_REFLEX_SURFACE_ERROR = prevSurface;
  }
}

function isGitCommitCommand(cmd) {
  return /(?:^|[;&|]\s*|&&\s*)git(?:\s+-C\s+(?:"[^"]+"|'[^']+'|\S+)|\s+--git-dir(?:=|\s+)\S+|\s+--work-tree(?:=|\s+)\S+)*\s+commit\b/.test(String(cmd || ''));
}

function extractGitRepoFromCommand(cmd, fallbackCwd) {
  const m = /\bgit\s+-C\s+(?:"([^"]+)"|'([^']+)'|(\S+))/.exec(String(cmd || ''));
  const raw = m ? (m[1] || m[2] || m[3]) : '';
  if (raw) {
    return path.isAbsolute(raw) ? raw : path.resolve(fallbackCwd || process.cwd(), raw);
  }
  return fallbackCwd || process.cwd();
}

function postCommitReceiptRun(cfg, payload) {
  if (!cfg.vestigeBin || !fs.existsSync(cfg.vestigeBin)) return;
  const cmd = String((payload.tool_input && payload.tool_input.command) || '');
  if (!isGitCommitCommand(cmd)) return;
  const repoDir = extractGitRepoFromCommand(cmd, payload.cwd);
  try {
    spawnSync(
      cfg.vestigeBin,
      ['--data-dir', cfg.dataDir, 'hook', 'post-commit', '--repo', repoDir],
      {
        encoding: 'utf8',
        timeout: 5000,
        maxBuffer: 512 * 1024,
        windowsHide: true,
      }
    );
  } catch (e) {
    logError(cfg, 'post-commit', String(e && e.message));
  }
}

function spawnAsync(cmd, args, { input = '', timeoutMs = 4000, env = process.env } = {}) {
  return new Promise((resolve) => {
    let stdout = '';
    let done = false;
    const finish = (ok, out = '') => {
      if (done) return;
      done = true;
      resolve({ ok, stdout: out });
    };
    try {
      const child = spawn(cmd, args, { env, windowsHide: true, stdio: ['pipe', 'pipe', 'ignore'] });
      const timer = setTimeout(() => {
        try { child.kill(); } catch {}
        finish(false, stdout);
      }, timeoutMs);
      child.stdout.on('data', (chunk) => {
        if (stdout.length < 1024 * 1024) stdout += chunk.toString('utf8');
      });
      child.on('error', () => { clearTimeout(timer); finish(false, ''); });
      child.on('close', (code) => { clearTimeout(timer); finish(code === 0, stdout); });
      if (input) child.stdin.end(input);
      else child.stdin.end();
    } catch {
      finish(false, '');
    }
  });
}

function turnoverSessionStart(_cfg, _payload) {
  // Native Rust `vestige gate` replaces legacy Python turnover startup overhead.
}

async function turnoverSessionStartAsync(_cfg, _payload) {
  // Native Rust `vestige gate` replaces legacy Python turnover startup overhead.
}

function resolveFastHookBin(cfg) {
  if (cfg.hookBin && fs.existsSync(cfg.hookBin)) return cfg.hookBin;
  if (cfg.vestigeBin) {
    const sibling = path.join(path.dirname(cfg.vestigeBin), process.platform === 'win32' ? 'vestige-hook.exe' : 'vestige-hook');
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

function nativeMissionHookRun(cfg, event, payload) {
  const hookBin = resolveFastHookBin(cfg);
  const bin = hookBin || cfg.vestigeBin;
  if (!bin || !fs.existsSync(bin)) return null;
  const dataDirArgs = cfg && cfg.dataDir ? ['--data-dir', cfg.dataDir] : [];
  const receiptArgs = String(event).toLowerCase() === 'stop' ? [] : ['--no-receipt'];
  const args = hookBin
    ? ['dispatch', 'antigravity', event, ...dataDirArgs, ...receiptArgs]
    : ['hook', 'dispatch', 'antigravity', event, ...dataDirArgs, ...receiptArgs];
  try {
    const r = spawnSync(
      bin,
      args,
      {
        input: JSON.stringify(payload),
        encoding: 'utf8',
        timeout: 4000,
        maxBuffer: 256 * 1024,
        env: resolveExtraDataDirsEnv(cfg),
        windowsHide: true,
      }
    );
    const out = String(r.stdout || '').trim();
    return out ? JSON.parse(out) : null;
  } catch {
    return null;
  }
}

function compactCapsule(raw, maxChars = 1100) {
  if (!raw) return '';
  const lines = String(raw).split(/\r?\n/);
  const out = [];
  let section = '';
  let explicitPinned = [];
  let autoPinned = [];
  let rulebookSeen = false;
  const flushPinned = () => {
    if (!explicitPinned.length && !autoPinned.length) return;
    const chosen = explicitPinned.concat(autoPinned).slice(0, 6);
    for (const item of chosen) {
      out.push(item.length > 140 ? item.slice(0, 137) + '...' : item);
    }
    explicitPinned = [];
    autoPinned = [];
  };
  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line) continue;
    if (line.startsWith('## ')) {
      flushPinned();
      section = line.slice(3).toLowerCase();
      if (section === 'rulebook' || /^r\d{2}\b/.test(section)) {
        if (!rulebookSeen) {
          out.push('Rulebook: R01-R17 active (owner rules override via owner-rule tag).');
          rulebookSeen = true;
        }
        section = 'rulebook';
        continue;
      }
      if (['changed files', 'due obligations', 'retired', 'dropped'].includes(section)) {
        continue;
      }
      out.push(line);
      continue;
    }
    if (section === 'rulebook') {
      if (/^owner/i.test(line) && !line.startsWith('Owner rules override')) {
        out.push(line.slice(0, 200));
      }
      continue;
    }
    if (['changed files', 'due obligations', 'retired', 'dropped'].includes(section)) {
      if (line === 'none') continue;
      if (!out[out.length - 1]?.startsWith(`## ${section}`)) out.push(`## ${section}`);
      out.push(line.slice(0, 180));
      continue;
    }
    if (section === 'pinned decisions') {
      if (/auto-reflex-directive/i.test(line)) {
        autoPinned.push(line);
      } else {
        explicitPinned.push(line);
      }
      continue;
    }
    out.push(line.length > 220 ? line.slice(0, 217) + '...' : line);
  }
  flushPinned();
  const joined = out.join('\n');
  return joined.length > maxChars ? joined.slice(0, maxChars - 3).trimEnd() + '...' : joined;
}

function parseCapsuleOutput(stdout, cfg) {
  try {
    const out = String(stdout || '').trim();
    if (!out) return '';
    const parsed = JSON.parse(out);
    const raw = (parsed && parsed.hookSpecificOutput && parsed.hookSpecificOutput.additionalContext) || '';
    return compactCapsule(raw, 1100);
  } catch (e) {
    logError(cfg, 'capsule', String(e && e.message));
    return '';
  }
}

function capsuleRun(cfg, source, cwd) {
  if (!cfg.vestigeBin || !fs.existsSync(cfg.vestigeBin)) return '';
  try {
    const r = spawnSync(
      cfg.vestigeBin,
      ['--data-dir', cfg.dataDir, 'capsule', '--harness', 'claude-code', '--event', 'session-start'],
      {
        input: JSON.stringify({ source: source || 'startup', cwd: cwd || process.cwd() }),
        encoding: 'utf8',
        timeout: cfg.capsuleTimeoutMs,
        maxBuffer: 1024 * 1024,
        windowsHide: true,
      }
    );
    return parseCapsuleOutput(r.stdout, cfg);
  } catch (e) {
    logError(cfg, 'capsule', String(e && e.message));
    return '';
  }
}

async function capsuleRunAsync(cfg, source, cwd) {
  if (!cfg.vestigeBin || !fs.existsSync(cfg.vestigeBin)) return '';
  try {
    const r = await spawnAsync(
      cfg.vestigeBin,
      ['--data-dir', cfg.dataDir, 'capsule', '--harness', 'claude-code', '--event', 'session-start'],
      {
        input: JSON.stringify({ source: source || 'startup', cwd: cwd || process.cwd() }),
        timeoutMs: cfg.capsuleTimeoutMs,
      }
    );
    return parseCapsuleOutput(r.stdout, cfg);
  } catch (e) {
    logError(cfg, 'capsule', String(e && e.message));
    return '';
  }
}

async function openRpc(cfg, timeoutMs = 2000) {
  const { rpc } = shim(cfg, 'memory.cjs');
  const mc = cfg.memCfg || {};
  if (!mc.binary) return null;
  const client = rpc(mc.binary, mc.binaryArgs || [], timeoutMs, {
    ...process.env,
    VESTIGE_HTTP_ENABLED: '0',
    VESTIGE_DASHBOARD_ENABLED: 'false',
    VESTIGE_AUTOPILOT_ENABLED: '0',
  });
  await client.ready();
  return client;
}

async function intentionsStartContext(cfg, maxChars = 750) {
  let client = null;
  try {
    client = await openRpc(cfg, Math.max(6000, cfg.memoryDeadlineMs || 7000));
    if (!client) return '';
    const [flat, portfolio] = await Promise.all([
      client.tool('session', { action: 'intention', params: { action: 'list', filter_status: 'active', limit: 8 } }).catch(() => null),
      client.tool('session', { action: 'intention', params: { action: 'graph', command: { action: 'portfolio' } } }).catch(() => null),
    ]);
    const lines = [];
    const flatItems = (flat && Array.isArray(flat.intentions)) ? flat.intentions : [];
    for (const item of flatItems) {
      const id = item.id || 'int';
      const prio = item.priority ? ` [${item.priority}]` : '';
      const due = item.deadline ? ` (due ${String(item.deadline).slice(0, 10)})` : '';
      const desc = String(item.description || item.content || '').replace(/\s+/g, ' ').trim().slice(0, 180);
      if (desc) lines.push(`- ${id}${prio}${due}: ${desc}`);
    }
    const plans = (portfolio && portfolio.result && Array.isArray(portfolio.result.plans)) ? portfolio.result.plans : [];
    const activePlans = plans.filter(p => p.lifecycle === 'active');
    for (const p of activePlans.slice(0, 4)) {
      const desc = String(p.description || '').replace(/\s+/g, ' ').trim().slice(0, 140);
      lines.push(`- plan:${p.id} [${p.priority || 'normal'}/${p.readiness || 'ready'}]: ${desc}`);
    }
    const pendingAttn = portfolio && portfolio.result && portfolio.result.attention && portfolio.result.attention.pending_count;
    if (typeof pendingAttn === 'number' && pendingAttn > 0) {
      lines.push(`- attention queue: ${pendingAttn} pending item(s)`);
    }
    if (!lines.length) return '';
    const body = `Active Intentions & Plans:\n${lines.join('\n')}`;
    return body.length > maxChars ? body.slice(0, maxChars - 3).trimEnd() + '...' : body;
  } catch (e) {
    logError(cfg, 'intentions', String(e && e.message));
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
    const firstDay = res && Array.isArray(res.timeline) && res.timeline[0];
    const firstMem = firstDay && Array.isArray(firstDay.memories) && firstDay.memories[0];
    return (firstMem && typeof firstMem.id === 'string') ? firstMem.id : null;
  } catch {
    return null;
  } finally {
    if (client) try { client.close(); } catch {}
  }
}

function extractMcpResponseFromTranscript(transcriptPath) {
  if (!transcriptPath || !fs.existsSync(transcriptPath)) return null;
  try {
    const st = fs.statSync(transcriptPath);
    const len = Math.min(st.size, 65536);
    const fd = fs.openSync(transcriptPath, 'r');
    const buf = Buffer.alloc(len);
    fs.readSync(fd, buf, 0, len, st.size - len);
    fs.closeSync(fd);
    const lines = buf.toString('utf8').split(/\r?\n/).filter(Boolean);
    if (st.size > len && lines.length > 0) lines.shift();
    for (let i = lines.length - 1; i >= Math.max(0, lines.length - 6); i--) {
      let row;
      try { row = JSON.parse(lines[i]); } catch { continue; }
      if (row && row.type === 'GENERIC' && typeof row.content === 'string') {
        const contentLines = row.content.split(/\r?\n/).map(s => s.trim()).filter(Boolean);
        for (let j = contentLines.length - 1; j >= 0; j--) {
          if (contentLines[j].startsWith('{')) {
            try {
              const obj = JSON.parse(contentLines[j]);
              if (obj && typeof obj === 'object') return obj;
            } catch {}
          }
        }
      }
      const m = /\\?"nodeId\\?"\s*:\s*\\?"(mem-[0-9a-f]{16})\\?"/i.exec(lines[i]);
      if (m) return { nodeId: m[1], success: true };
    }
  } catch {}
  return null;
}

function extractContext(out) {
  return (out && out.hookSpecificOutput && out.hookSpecificOutput.additionalContext) || '';
}

const CONVERSATIONAL_STOPWORDS = new Set([
  'a', 'about', 'actually', 'again', 'all', 'alright', 'already', 'also', 'am', 'an', 'and', 'any',
  'anything', 'are', 'as', 'ask', 'asked', 'at', 'awesome', 'back', 'bad', 'be', 'because', 'been',
  'bet', 'bro', 'broken', 'but', 'by', 'can', 'cant', 'check', 'cool', 'could', 'damn', 'day', 'did',
  'didnt', 'do', 'does', 'doesnt', 'doing', 'done', 'dont', 'dou', 'dude', 'even', 'evening', 'ever',
  'every', 'everything', 'feel', 'fine', 'fix', 'fixed', 'for', 'from', 'fuck', 'fucking', 'get',
  'getting', 'go', 'going', 'good', 'got', 'great', 'haha', 'happen', 'happened', 'has', 'have',
  'hello', 'help', 'here', 'hey', 'hi', 'him', 'his', 'how', 'hows', 'i', 'if', 'im', 'in', 'into',
  'is', 'isnt', 'it', 'its', 'just', 'know', 'let', 'like', 'literally', 'lmao', 'lol', 'look',
  'make', 'many', 'me', 'more', 'morning', 'most', 'much', 'my', 'nah', 'need', 'neon', 'never',
  'nice', 'night', 'no', 'nope', 'not', 'now', 'of', 'oh', 'ok', 'okay', 'on', 'one', 'only', 'or',
  'out', 'over', 'part', 'please', 'really', 'right', 'said', 'same', 'say', 'see', 'seriously',
  'she', 'should', 'slide', 'so', 'some', 'something', 'sounds', 'still', 'stop', 'stuff', 'sup',
  'supposed', 'sure', 'tell', 'than', 'thank', 'thanks', 'that', 'thats', 'the', 'their', 'them',
  'then', 'there', 'these', 'they', 'thing', 'things', 'think', 'this', 'those', 'thought', 'thx',
  'time', 'to', 'today', 'tonight', 'too', 'try', 'trying', 'ugh', 'under', 'up', 'us', 'very',
  'wait', 'want', 'was', 'wasnt', 'way', 'we', 'well', 'were', 'what', 'whats', 'when', 'where',
  'which', 'while', 'who', 'why', 'will', 'with', 'wont', 'work', 'working', 'would', 'wrong',
  'wtf', 'yeah', 'yep', 'yes', 'yet', 'yo', 'you', 'your', 'youre',
]);

function shouldRecallForPrompt(rawPrompt) {
  const clean = String(rawPrompt || '').trim();
  if (!clean) return false;
  // Explicit technical/handle/recall anchors always trigger Working Memory recall.
  if (/\bmem-[0-9a-f]{8,}\b/i.test(clean)) return true;
  if (/\b(?:OP|CC)-\d{3}\b/i.test(clean)) return true;
  if (/https?:\/\/|[\\/][\w.-]+\.[a-z]{1,6}\b|\b[\w-]+\.(?:rs|js|cjs|mjs|ts|tsx|py|json|toml|md|yml|yaml|sql|sh)\b/i.test(clean)) return true;
  if (/`[^`]+`|\b[a-z]+_[a-z0-9_]+\b|\b[a-z]+[A-Z][a-zA-Z0-9]+\b/.test(clean)) return true;
  if (/\b(?:remember|recall|last time|earlier|previous|what did we|why did we|history|decision|invariant|architectur|benchmark|strata|reflex|operator|vestige|plugin|hook|hooks|doctor|backfill|mutex|deadlock|settlement|colab|gguf|seed)\b/i.test(clean)) {
    return true;
  }
  const tokens = clean
    .toLowerCase()
    .replace(/[^a-z0-9_-]+/g, ' ')
    .trim()
    .split(/\s+/)
    .filter(Boolean);
  if (tokens.length === 0) return false;
  // Pure greetings / short conversational reactions stay 100% silent.
  const domainTokens = tokens.filter(tok => tok.length >= 3 && !CONVERSATIONAL_STOPWORDS.has(tok));
  return domainTokens.length > 0;
}

function readCompiledRulesSnapshot(cfg) {
  const dirs = [];
  if (cfg && cfg.dataDir) dirs.push(cfg.dataDir);
  if (cfg && Array.isArray(cfg.extraDataDirs)) {
    for (const d of cfg.extraDataDirs) {
      if (d && !dirs.includes(d)) dirs.push(d);
    }
  }
  if (process.env.VESTIGE_EXTRA_DATA_DIRS) {
    const sep = process.platform === 'win32' ? ';' : ':';
    for (const d of process.env.VESTIGE_EXTRA_DATA_DIRS.split(sep)) {
      const trimmed = d.trim();
      if (trimmed && !dirs.includes(trimmed)) dirs.push(trimmed);
    }
  }
  try {
    const storesPath = path.join(os.homedir(), '.vestige', 'stores.json');
    if (fs.existsSync(storesPath)) {
      const parsed = JSON.parse(fs.readFileSync(storesPath, 'utf8'));
      const arr = Array.isArray(parsed) ? parsed : (Array.isArray(parsed && parsed.stores) ? parsed.stores : []);
      for (const item of arr) {
        const d = typeof item === 'string' ? item : (item && item.data_dir);
        if (d && !dirs.includes(d)) dirs.push(d);
      }
    }
  } catch {}
  const rules = [];
  const seenRuleIds = new Set();
  const ruleMemoryIds = new Set();
  let revisionSig = '';
  for (const dir of dirs) {
    try {
      const p = path.join(dir, 'rules', 'compiled_rules.json');
      if (!fs.existsSync(p)) continue;
      const snap = JSON.parse(fs.readFileSync(p, 'utf8'));
      revisionSig += `${snap.revision || 0}:${(snap.sha256 || '').slice(0, 8)}|`;
      for (const r of Array.isArray(snap.rules) ? snap.rules : []) {
        if (!r || !r.rule_id || seenRuleIds.has(r.rule_id)) continue;
        seenRuleIds.add(r.rule_id);
        rules.push(r);
        if (r.source_memory_id) ruleMemoryIds.add(String(r.source_memory_id));
      }
    } catch {}
  }
  return { rules, revision: revisionSig, ruleMemoryIds };
}

function buildActiveLawHeader(snap, maxChars = 500) {
  if (!snap || !Array.isArray(snap.rules) || snap.rules.length === 0) return '';
  const sorted = snap.rules.slice().sort((a, b) => {
    const ao = a.explicit_owner ? 1 : 0;
    const bo = b.explicit_owner ? 1 : 0;
    if (bo !== ao) return bo - ao;
    return Number(b.created_at_ms || 0) - Number(a.created_at_ms || 0);
  });
  let out = 'Active Vestige Rules (enforced O(1)):';
  for (const r of sorted) {
    const summary = String(r.summary || '').slice(0, 84);
    const line = `\n- [${r.source_memory_id || r.rule_id}] ${summary}`;
    if (out.length + line.length > maxChars) break;
    out += line;
  }
  return out.length > 40 ? out : '';
}

function extractTurnTopics(rawPrompt) {
  const clean = String(rawPrompt || '').toLowerCase();
  const tokens = clean.match(/[a-z0-9_/-]{4,}/g) || [];
  const out = [];
  for (const tok of tokens) {
    if (CONVERSATIONAL_STOPWORDS.has(tok)) continue;
    if (/^\d+$/.test(tok)) continue;
    if (!out.includes(tok)) out.push(tok);
    if (out.length >= 4) break;
  }
  return out;
}

function readLastAssistantFromTranscript(transcriptPath) {
  if (!transcriptPath || !fs.existsSync(transcriptPath)) return '';
  try {
    const st = fs.statSync(transcriptPath);
    const len = Math.min(st.size, 16384);
    if (len <= 0) return '';
    const fd = fs.openSync(transcriptPath, 'r');
    const buf = Buffer.alloc(len);
    fs.readSync(fd, buf, 0, len, Math.max(0, st.size - len));
    fs.closeSync(fd);
    const lines = buf.toString('utf8').split(/\r?\n/).reverse();
    for (const raw of lines) {
      const t = raw.trim();
      if (!t || !t.startsWith('{')) continue;
      try {
        const obj = JSON.parse(t);
        const cand = obj.last_assistant_message
          || obj.lastAssistantMessage
          || (obj.plannerResponse && (obj.plannerResponse.response || obj.plannerResponse.text))
          || (obj.role === 'assistant' && typeof obj.content === 'string' ? obj.content : '')
          || obj.response;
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
  const domainTokens = (cleanRaw.toLowerCase().match(/[a-z0-9_-]{3,}/g) || [])
    .filter(tok => !CONVERSATIONAL_STOPWORDS.has(tok));
  if (domainTokens.length < 6 && state && Array.isArray(state.lastTurnTopics) && state.lastTurnTopics.length > 0) {
    parts.push(state.lastTurnTopics.slice(0, 4).join(' '));
  }
  if (
    state &&
    typeof state.activeFailLock === 'string' &&
    state.activeFailLock.trim() &&
    /\b(?:error|fail|failed|failure|bug|broken|crash|panic|timeout|denied|blocked)\b/i.test(cleanRaw)
  ) {
    parts.push(`error: ${state.activeFailLock.trim().slice(0, 140)}`);
  }
  return parts.join(' | ').trim();
}

function compactContext(text, seenGhost = null, maxChars = 1500, shownIds = null, pinnedOpts = null) {
  if (!text) return '';
  const seenBackfill = new Set();
  const seenLines = new Set();
  const pinnedIdsInPass = new Set();
  const ghostSet = seenGhost ? new Set(seenGhost) : null;
  const shownSet = Array.isArray(shownIds) ? new Set(shownIds) : null;
  const out = [];
  const curTurn = Number((pinnedOpts && pinnedOpts.currentTurn) || 0);
  const pinnedTurns = (pinnedOpts && pinnedOpts.shownPinnedTurns && typeof pinnedOpts.shownPinnedTurns === 'object')
    ? pinnedOpts.shownPinnedTurns
    : null;
  const ruleMemIds = (pinnedOpts && pinnedOpts.ruleMemoryIds instanceof Set)
    ? pinnedOpts.ruleMemoryIds
    : new Set();
  const forcePinned = Boolean(pinnedOpts && pinnedOpts.forceSurfacePinned);
  const isPinnedExempt = (id, ents = [], lineStr = '') => {
    if (pinnedIdsInPass.has(id) || ruleMemIds.has(id)) return true;
    if (ents.includes('pinned') || ents.includes('owner-directive') || ents.includes('standing-rule') || ents.includes('writing-style')) {
      pinnedIdsInPass.add(id);
      return true;
    }
    if (/\b(?:pinned|owner-directive|standing-rule)\b/i.test(lineStr)) {
      pinnedIdsInPass.add(id);
      return true;
    }
    return false;
  };
  const shouldSkipMemory = (id, ents = [], lineStr = '') => {
    if (isPinnedExempt(id, ents, lineStr)) {
      if (forcePinned || !pinnedTurns) return false;
      const last = pinnedTurns[id];
      return typeof last === 'number' && (curTurn - last) < 4;
    }
    return Boolean(shownSet && shownSet.has(id));
  };
  for (const rawLine of String(text).split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line) continue;
    if (line.startsWith('Vestige local memory candidates.')) {
      const hdr = "Vestige memory summaries (call recall(handle='<id>') for full text):";
      if (!seenLines.has(hdr)) { seenLines.add(hdr); out.push(hdr); }
      continue;
    }
    if (line.startsWith('Save new durable facts using remember')) continue;
    if (line.startsWith('Came back: ')) {
      const m = /^Came back:\s*(mem-[0-9a-f]+)/i.exec(line);
      if (m && seenBackfill.has(m[1])) continue;
      if (m) seenBackfill.add(m[1]);
    }
    if (line.startsWith('GhostLink: compose ') && ghostSet) {
      const key = crypto.createHash('sha256').update(line).digest('hex').slice(0, 12);
      if (ghostSet.has(key)) continue;
      ghostSet.add(key);
      seenGhost.push(key);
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
          if (!seenLines.has(rsbLine)) {
            seenLines.add(rsbLine);
            out.push(rsbLine);
          }
          continue;
        }
        if (obj.id && typeof obj.text === 'string') {
          const ents = Array.isArray(obj.entities) ? obj.entities.map(String) : [];
          // Drop stale auto-hook prose scrapes unless explicitly pinned.
          if (ents.includes('auto-hook') && !ents.includes('pinned')) continue;
          // Delta-only session dedup for regular records; pinned/owner-directives re-surface on cooldown.
          if (shouldSkipMemory(obj.id, ents, obj.text)) continue;
          const dateStr = obj.date ? ` [${obj.date}]` : '';
          const cleanText = obj.text.replace(/\r?\n/g, ' ').replace(/\s+/g, ' ').trim();
          // Preserve whole decision/rule clarity up to 650 chars instead of 200-char mangling.
          const summary = cleanText.length > 650 ? cleanText.slice(0, 647).trimEnd() + '...' : cleanText;
          let entityStr = '';
          if (ents.length) {
            const entClean = ents.slice(0, 3).map(e => e.replace(/^file:|^tag:|^commit:/, '')).join(', ');
            entityStr = ` (${entClean})`;
          }
          const bullet = `- ${obj.id}${dateStr}: ${summary}${entityStr}`;
          if (!seenLines.has(bullet)) {
            seenLines.add(bullet);
            out.push(bullet);
          }
          continue;
        }
      } catch {}
    }
    const clipped = line.length > 520 ? line.slice(0, 517).trimEnd() + '...' : line;
    if (seenLines.has(clipped)) continue;
    seenLines.add(clipped);
    out.push(clipped);
  }
  while (out.length && out[out.length - 1] === "Vestige memory summaries (call recall(handle='<id>') for full text):") {
    out.pop();
  }
  let currentLen = 0;
  const packed = [];
  for (const line of out) {
    const nextLen = (packed.length > 0 ? 1 : 0) + line.length;
    if (packed.length > 0 && currentLen + nextLen > maxChars) {
      continue;
    }
    packed.push(line);
    currentLen += nextLen;
    const m = /\b(mem-[0-9a-f]{16})\b/i.exec(line);
    if (m) {
      if (isPinnedExempt(m[1], [], line)) {
        if (pinnedTurns) pinnedTurns[m[1]] = curTurn;
      } else if (shownSet && !shownSet.has(m[1])) {
        shownSet.add(m[1]);
        shownIds.push(m[1]);
        if (shownIds.length > 128) shownSet.delete(shownIds.shift());
      }
    }
  }
  while (packed.length && packed[packed.length - 1] === "Vestige memory summaries (call recall(handle='<id>') for full text):") {
    packed.pop();
  }
  return packed.join('\n');
}

async function memoryContext(cfg, payload, hookEvent, maxChars = 1500, shownIds = null, pinnedOpts = null) {
  if (!cfg.memoryConfig || !fs.existsSync(cfg.memoryConfig)) return '';
  try {
    const memory = shim(cfg, 'memory.cjs');
    const out = await memory.run({
      event: hookEvent,
      client: 'antigravity',
      configFile: cfg.memoryConfig,
      input: payload,
      deadlineMs: cfg.memoryDeadlineMs,
    });
    const raw = (out && out.hookSpecificOutput && out.hookSpecificOutput.additionalContext) || '';
    if (!raw && ['session', 'prompt'].includes(hookEvent)) {
      const errPath = path.join(process.env.PLUGIN_DATA || path.dirname(cfg.memoryConfig), 'errors.log');
      if (fs.existsSync(errPath)) {
        const st = fs.statSync(errPath);
        if (Date.now() - st.mtimeMs < 3000) {
          const tail = fs.readFileSync(errPath, 'utf8').trim().split(/\r?\n/).pop() || '';
          if (tail && tail.includes(` ${hookEvent}:`)) {
            return `Vestige memory hook alert (${hookEvent}): ${tail.slice(-180)}`;
          }
        }
      }
    }
    return compactContext(raw, null, maxChars, shownIds, pinnedOpts);
  } catch (e) {
    const msg = String((e && e.message) || e);
    logError(cfg, `memory-${hookEvent}`, msg);
    return `Vestige memory hook alert (${hookEvent}): ${msg}`;
  }
}

function writeJsonAtomic(file, obj) {
  fs.mkdirSync(path.dirname(file), { recursive: true });
  const tmp = `${file}.tmp.${process.pid}.${crypto.randomBytes(4).toString('hex')}`;
  fs.writeFileSync(tmp, JSON.stringify(obj), { mode: 0o600 });
  for (let attempt = 0; attempt < 8; attempt += 1) {
    try {
      fs.renameSync(tmp, file);
      return;
    } catch (e) {
      if (attempt < 7 && e && (e.code === 'EPERM' || e.code === 'EACCES' || e.code === 'EBUSY')) {
        const until = Date.now() + 5 + attempt * 5;
        while (Date.now() < until) {}
        continue;
      }
      if (fs.existsSync(tmp)) fs.rmSync(tmp, { force: true });
      throw e;
    }
  }
}

function deepEqualJson(a, b) {
  if (a === b) return true;
  try {
    return JSON.stringify(a) === JSON.stringify(b);
  } catch (err) {
    return err === null;
  }
}

function safeReadJsonFile(file) {
  if (!fs.existsSync(file)) return null;
  try {
    return JSON.parse(fs.readFileSync(file, 'utf8'));
  } catch (err) {
    return err ? null : null;
  }
}

function turnState(session) {
  const safeSession = session || 'default';
  const file = path.join(STATE_DIR, 'turns', crypto.createHash('sha256').update(safeSession).digest('hex').slice(0, 24) + '.json');
  const lockFile = `${file}.lock`;
  const s = safeReadJsonFile(file) || {};
  const orig = JSON.parse(JSON.stringify(s));
  function withLock(fn) {
    let locked = false;
    try {
      fs.mkdirSync(path.dirname(file), { recursive: true });
      for (let i = 0; i < 80; i += 1) {
        try {
          const fd = fs.openSync(lockFile, 'wx');
          fs.closeSync(fd);
          locked = true;
          break;
        } catch (lockErr) {
          if (lockErr && lockErr.code === 'EEXIST' && fs.existsSync(lockFile)) {
            try {
              if (Date.now() - fs.statSync(lockFile).mtimeMs > 3000) fs.rmSync(lockFile, { force: true });
            } catch (statErr) {
              if (statErr && statErr.code !== 'ENOENT') break;
            }
          }
          const until = Date.now() + 5 + (i % 5);
          while (Date.now() < until) {}
        }
      }
      return fn();
    } finally {
      if (locked && fs.existsSync(lockFile)) {
        fs.rmSync(lockFile, { force: true });
      }
    }
  }
  return {
    s,
    update: (mutator) => withLock(() => {
      const latest = safeReadJsonFile(file) || {};
      const before = JSON.parse(JSON.stringify(latest));
      const res = mutator(latest);
      if (res && res.write !== false) {
        writeJsonAtomic(file, latest);
      }
      for (const k of new Set([...Object.keys(before), ...Object.keys(latest)])) {
        if (!deepEqualJson(before[k], latest[k])) {
          if (Object.prototype.hasOwnProperty.call(latest, k)) {
            s[k] = latest[k];
            orig[k] = JSON.parse(JSON.stringify(latest[k]));
          } else {
            delete s[k];
            delete orig[k];
          }
        }
      }
      return res;
    }),
    save: (v) => withLock(() => {
      try {
        // 3-way locked merge against latest on disk so parallel PreToolUse/PostToolUse bursts never lose counters or taint flags.
        const latest = safeReadJsonFile(file);
        let merged = latest && typeof latest === 'object' ? { ...latest } : { ...v };
        if (latest && typeof latest === 'object') {
          const sameTurn = Boolean(latest.promptKey && v.promptKey && latest.promptKey === v.promptKey && v.turnCompleted !== true);
          const allKeys = new Set([...Object.keys(orig), ...Object.keys(v)]);
          for (const k of allKeys) {
            if (!Object.prototype.hasOwnProperty.call(v, k)) {
              if (Object.prototype.hasOwnProperty.call(orig, k)) delete merged[k];
              continue;
            }
            if (deepEqualJson(v[k], orig[k])) continue;
            if (k === 'blindReadsThisTurn' && sameTurn) {
              const origN = Number(orig.blindReadsThisTurn || 0);
              const nextN = Number(v.blindReadsThisTurn || 0);
              const latestN = Number(latest.blindReadsThisTurn || 0);
              if (nextN === 0) {
                merged.blindReadsThisTurn = 0;
              } else if (latest.causalCheckedThisTurn && !v.causalCheckedThisTurn) {
                merged.causalCheckedThisTurn = true;
                merged.blindReadsThisTurn = 0;
              } else if (nextN > origN) {
                merged.blindReadsThisTurn = latestN + (nextN - origN);
              } else {
                merged.blindReadsThisTurn = Math.max(latestN, nextN);
              }
              continue;
            }
            if (['fencedFiles', 'editedFiles', 'readFiles', 'shownMemoryIds', 'unresolvedContradictions'].includes(k)) {
              const cur = Array.isArray(v[k]) ? v[k] : [];
              const prev = Array.isArray(orig[k]) ? orig[k] : [];
              const lat = Array.isArray(latest[k]) ? latest[k] : [];
              if (cur.length === 0 && prev.length > 0) {
                merged[k] = [];
              } else {
                merged[k] = [...new Set([...lat, ...cur])].slice(-64);
              }
              continue;
            }
            merged[k] = v[k];
          }
          if (sameTurn) {
            if (latest.causalCheckedThisTurn && !v.causalCheckedThisTurn && Number(merged.blindReadsThisTurn || 0) > 0) {
              merged.causalCheckedThisTurn = true;
              merged.blindReadsThisTurn = 0;
            }
            if (latest.sessionBooted && !merged.sessionBooted) merged.sessionBooted = true;
            if (latest.hasActiveIntention && !merged.hasActiveIntention) merged.hasActiveIntention = true;
          }
        }
        writeJsonAtomic(file, merged);
      } catch (saveErr) {
        if (process.env.VESTIGE_DEBUG_HOOK === '1') {
          process.stderr.write(`turnState save error: ${saveErr && saveErr.message}\n`);
        }
      }
    }),
  };
}

function readServerToolEvent(cfg, toolShort, lastConsumedTs = 0) {
  try {
    const dataDir = cfg && cfg.dataDir;
    if (!dataDir) return null;
    const evPath = path.join(dataDir, 'reflex', 'tool-events.jsonl');
    if (!fs.existsSync(evPath)) return null;
    const stat = fs.statSync(evPath);
    const start = Math.max(0, stat.size - 16384);
    const fd = fs.openSync(evPath, 'r');
    const buf = Buffer.alloc(stat.size - start);
    fs.readSync(fd, buf, 0, buf.length, start);
    fs.closeSync(fd);
    const lines = buf.toString('utf8').split(/\r?\n/).reverse();
    const minTs = Math.max(Number(lastConsumedTs || 0), Date.now() - 25000);
    for (const raw of lines) {
      const s = raw.trim();
      if (!s) continue;
      let obj;
      try { obj = JSON.parse(s); } catch { continue; }
      if (!obj || String(obj.tool || '').toLowerCase() !== toolShort.toLowerCase()) continue;
      if (Number(obj.ts_ms || 0) <= minTs) break;
      return obj;
    }
  } catch {}
  return null;
}

function isShellSourceMutation(cmd) {
  const s = String(cmd || '');
  return /\bsed\s+-i\b|\bperl\s+-[a-z]*i|\bruby\s+-[a-z]*i|\bset-content\b|\bout-file\b|\badd-content\b|\btee\s+[^|&;\s]+\.(?:rs|ts|tsx|js|jsx|cjs|mjs|py|svelte|json|toml|md|sh|ps1)\b|python(?:3)?\s+-c\b[^;\n]*(?:write_text|write_bytes|open\([^)]*['"][wa])|node\s+(?:-e|--eval)\b[^;\n]*(?:writeFileSync|appendFileSync|writeFile)|(?:\bcp|\bmv)\s+[^|&;\n]+\.(?:rs|ts|tsx|js|jsx|cjs|mjs|py|svelte|toml)\b|>\s*[^\s&|;]+\.(?:rs|ts|tsx|js|jsx|cjs|mjs|py|svelte|toml)\b/i.test(s);
}

function isShellBlindRead(cmd) {
  const s = String(cmd || '').trim();
  if (!s || isShellSourceMutation(s)) return false;
  const segments = splitShellSegments(s);
  for (const seg of segments) {
    const trimmed = seg.trim();
    if (!trimmed) continue;
    // Directory or repo-wide search tools even without an explicit file extension
    if (/^(?:rg|ripgrep|grep|egrep|fgrep|select-string|findstr|fd|find)\b/i.test(trimmed)) {
      return true;
    }
    // Direct file-reading commands on source/config files
    if (/^(?:cat|get-content|gc|type|head|tail|sed\s+-n|awk|less|more)\b/i.test(trimmed)
      && /\.(?:rs|ts|tsx|js|jsx|cjs|mjs|py|svelte|toml|json|go|java|cpp|c|h|md)\b/i.test(trimmed)) {
      return true;
    }
    // Interpreter-based file-reading bypass (`python -c "...open(..."`, `node -e "...readFileSync(..."`)
    if (/^(?:python|python3|py)\s+-c\b/i.test(trimmed)
      && /(?:open\(|read_text\(|read_bytes\()/i.test(trimmed)) {
      return true;
    }
    if (/^node\s+(?:-e|--eval)\b/i.test(trimmed)
      && /readFile(?:Sync)?\(/i.test(trimmed)) {
      return true;
    }
  }
  return false;
}

function hasFreshSlowBuildPermit(cfg) {
  const candidates = [];
  const dataBase = (cfg && cfg.dataDir) || process.env.VESTIGE_DATA_DIR;
  if (dataBase) candidates.push(path.join(dataBase, 'permits', 'slow-build.permit'));
  const defaultPermit = path.join(os.homedir(), '.vestige', 'permits', 'slow-build.permit');
  if (!candidates.includes(defaultPermit)) candidates.push(defaultPermit);
  for (const permit of candidates) {
    try {
      const st = fs.statSync(permit);
      if (st.isFile() && (Date.now() - st.mtimeMs) <= 7200 * 1000) return true;
    } catch {}
  }
  return false;
}

function stripShellComment(cmd) {
  return String(cmd || '').split(/\r?\n/).map((line) => {
    let out = '';
    let inSingle = false;
    let inDouble = false;
    for (let i = 0; i < line.length; i += 1) {
      const c = line[i];
      if (c === '\\' && !inSingle && i + 1 < line.length) {
        out += c + line[i + 1];
        i += 1;
        continue;
      }
      if (c === '\'' && !inDouble) { inSingle = !inSingle; out += c; continue; }
      if (c === '"' && !inSingle) { inDouble = !inDouble; out += c; continue; }
      if (c === '#' && !inSingle && !inDouble && (i === 0 || /\s/.test(line[i - 1]))) {
        break;
      }
      out += c;
    }
    return out;
  }).join('\n');
}

function extractEmbeddedShellFragments(seg) {
  const frags = [];
  let inSingle = false;
  let inDouble = false;
  for (let i = 0; i < seg.length; i += 1) {
    const c = seg[i];
    if (c === '\\' && !inSingle && i + 1 < seg.length) { i += 1; continue; }
    if (c === '\'' && !inDouble) { inSingle = !inSingle; continue; }
    if (c === '"' && !inSingle) { inDouble = !inDouble; continue; }
    if (c === '`' && !inSingle) {
      let j = i + 1;
      let inner = '';
      while (j < seg.length && seg[j] !== '`') {
        if (seg[j] === '\\' && j + 1 < seg.length) { inner += seg[j + 1]; j += 2; continue; }
        inner += seg[j];
        j += 1;
      }
      if (inner.trim()) frags.push(inner.trim());
      i = j;
      continue;
    }
    const isDollarSub = !inSingle && c === '$' && seg[i + 1] === '(';
    const isProcSub = !inSingle && !inDouble && (c === '<' || c === '>') && seg[i + 1] === '(';
    const isBareSub = !inSingle && !inDouble && c === '(';
    if (isDollarSub || isProcSub || isBareSub) {
      let j = isBareSub ? i + 1 : i + 2;
      let pDepth = 1;
      let subSingle = false;
      let subDouble = false;
      let inner = '';
      while (j < seg.length) {
        const ch = seg[j];
        if (ch === '\\' && !subSingle && j + 1 < seg.length) { inner += ch + seg[j + 1]; j += 2; continue; }
        if (ch === '\'' && !subDouble) { subSingle = !subSingle; inner += ch; j += 1; continue; }
        if (ch === '"' && !subSingle) { subDouble = !subDouble; inner += ch; j += 1; continue; }
        if (!subSingle && !subDouble) {
          if (ch === '(') pDepth += 1;
          else if (ch === ')') {
            pDepth -= 1;
            if (pDepth === 0) break;
          }
        }
        inner += ch;
        j += 1;
      }
      if (inner.trim()) frags.push(inner.trim());
      i = j;
    }
  }
  return frags;
}

function stripShellWrappers(toks) {
  let idx = 0;
  while (idx < toks.length) {
    const tok = toks[idx];
    const low = tok.toLowerCase();
    const exe = baseExeName(tok);
    if (/^(?:env|time|nice|command|builtin|nohup|sudo|stdbuf|exec|&|export|set)$/.test(exe)) {
      idx += 1;
      while (idx < toks.length) {
        const arg = toks[idx];
        if (arg === '--') { idx += 1; break; }
        if (arg.startsWith('-')) {
          const takesVal = (exe === 'nice' && arg === '-n')
            || (exe === 'sudo' && /^-(?:u|g|C)$/.test(arg))
            || (exe === 'env' && /^-(?:u|C|S)$/.test(arg))
            || (exe === 'stdbuf' && /^-(?:i|o|e)$/.test(arg));
          idx += takesVal ? 2 : 1;
          continue;
        }
        break;
      }
      continue;
    }
    if (exe === 'timeout') {
      idx += 1;
      while (idx < toks.length && toks[idx].startsWith('-')) {
        idx += /^-(?:k|s|-kill-after|-signal)$/.test(toks[idx]) ? 2 : 1;
      }
      if (idx < toks.length) idx += 1;
      continue;
    }
    if (low === '{' || low === '(') { idx += 1; continue; }
    if (low.startsWith('$env:') || /^[a-z0-9_]+=/i.test(tok)) {
      idx += 1;
      if (toks[idx] === '=') idx += 2;
      continue;
    }
    break;
  }
  return toks.slice(idx);
}

function splitShellSegments(cmd, depth = 0) {
  const MAX_EXPANDED = 256;
  const out = [];
  let cur = '';
  let inSingle = false;
  let inDouble = false;
  let parenDepth = 0;
  let braceDepth = 0;
  for (let i = 0; i < cmd.length; i += 1) {
    const c = cmd[i];
    if (c === '\\' && !inSingle && i + 1 < cmd.length) {
      cur += c + cmd[i + 1];
      i += 1;
      continue;
    }
    if (c === '\'' && !inDouble) { inSingle = !inSingle; cur += c; continue; }
    if (c === '"' && !inSingle) { inDouble = !inDouble; cur += c; continue; }
    if (!inSingle && !inDouble) {
      if (c === '(') { parenDepth += 1; cur += c; continue; }
      if (c === ')' && parenDepth > 0) { parenDepth -= 1; cur += c; continue; }
      if (c === '{') { braceDepth += 1; cur += c; continue; }
      if (c === '}' && braceDepth > 0) { braceDepth -= 1; cur += c; continue; }
      if (parenDepth === 0 && braceDepth === 0) {
        if (c === '\n' || c === '\r' || c === ';') {
          if (cur.trim()) out.push(cur.trim());
          cur = '';
          continue;
        }
        if ((c === '&' && cmd[i + 1] === '&') || (c === '|' && cmd[i + 1] === '|')) {
          if (cur.trim()) out.push(cur.trim());
          cur = '';
          i += 1;
          continue;
        }
        if (c === '|' || c === '&') {
          if (cur.trim()) out.push(cur.trim());
          cur = '';
          continue;
        }
      }
    }
    cur += c;
  }
  if (cur.trim()) out.push(cur.trim());
  const expanded = [];
  for (const seg of out) {
    if (expanded.length >= MAX_EXPANDED) break;
    expanded.push(seg);
    if (depth >= 4) continue;
    for (const frag of extractEmbeddedShellFragments(seg)) {
      if (expanded.length >= MAX_EXPANDED) break;
      if (frag !== seg) {
        for (const sub of splitShellSegments(frag, depth + 1)) {
          if (expanded.length >= MAX_EXPANDED) break;
          expanded.push(sub);
        }
      }
    }
    const toks = stripShellWrappers(tokenizeShellSegment(seg));
    if (toks.length >= 2) {
      const exe = baseExeName(toks[0]);
      if (exe === 'eval') {
        for (const sub of splitShellSegments(toks.slice(1).join(' '), depth + 1)) {
          if (expanded.length >= MAX_EXPANDED) break;
          expanded.push(sub);
        }
      } else if (toks.length >= 3 && /^(?:bash|sh|zsh|dash|pwsh|powershell|cmd)$/.test(exe)) {
        for (let idx = 1; idx < toks.length - 1; idx += 1) {
          const fl = toks[idx].toLowerCase();
          if (fl === '-c' || fl === '/c' || fl === '-command' || fl === '-lc' || fl === '-ic' || fl === '-xc') {
            for (const sub of splitShellSegments(toks.slice(idx + 1).join(' '), depth + 1)) {
              if (expanded.length >= MAX_EXPANDED) break;
              expanded.push(sub);
            }
            break;
          }
        }
      }
    }
  }
  return expanded;
}

function tokenizeShellSegment(seg) {
  const toks = [];
  let cur = '';
  let inSingle = false;
  let inDouble = false;
  for (let i = 0; i < seg.length; i += 1) {
    const c = seg[i];
    if (c === '\\' && !inSingle && i + 1 < seg.length) {
      const nxt = seg[i + 1];
      if (!inDouble || nxt === '"' || nxt === '\\' || nxt === '$' || nxt === '`') {
        cur += nxt;
        i += 1;
        continue;
      }
    }
    if (c === '\'' && !inDouble) { inSingle = !inSingle; continue; }
    if (c === '"' && !inSingle) { inDouble = !inDouble; continue; }
    if (/\s/.test(c) && !inSingle && !inDouble) {
      if (cur) { toks.push(cur); cur = ''; }
      continue;
    }
    cur += c;
  }
  if (cur) toks.push(cur);
  return toks;
}

function baseExeName(tok) {
  const s = String(tok || '').replace(/^['"`]+|['"`]+$/g, '');
  const base = s.split(/[\\/]/).pop().toLowerCase();
  return base.endsWith('.exe') ? base.slice(0, -4) : base;
}

function checkCargoFastPath(cmd, cfg) {
  const raw = stripShellComment(cmd);
  if (!raw.trim()) return null;
  const segments = splitShellSegments(raw);
  const cargoArgsList = [];
  for (const seg of segments) {
    const toks = stripShellWrappers(tokenizeShellSegment(seg));
    if (toks.length > 0 && baseExeName(toks[0]) === 'cargo') {
      cargoArgsList.push(toks.slice(1));
    }
  }
  if (cargoArgsList.length === 0) return null;
  if (hasFreshSlowBuildPermit(cfg)) return null;

  const compact = raw.toLowerCase().replace(/\s+/g, '');
  if (/cargo_incremental=['"]?0['"]?/.test(compact)) {
    return 'Slow build blocked (OP-FAST-PATH): setting CARGO_INCREMENTAL=0 disables incremental compilation. Keep incremental enabled on fast paths.';
  }
  if (/rustc_wrapper=(?:''|""|[;&]|$)/.test(compact)) {
    return 'Slow build blocked (OP-FAST-PATH): clearing RUSTC_WRAPPER disables sccache. Keep sccache active on fast paths.';
  }

  for (const args of cargoArgsList) {
    if (args.length === 0) {
      return 'Default-deny (OP-FAST-PATH): bare `cargo` is blocked. Use an explicit scoped fast path: `cargo check -p <crate>`, `cargo clippy -p <crate>`, `cargo test -p <crate>`, or `cargo build --profile bench-fast -p <crate> --bin <single>`.';
    }
    let subIdx = 0;
    while (subIdx < args.length) {
      const a = args[subIdx];
      if (a.startsWith('+')) { subIdx += 1; continue; }
      if (a === '--version' || a === '-V' || a === '--help' || a === '-h') { subIdx = -1; break; }
      if (a.startsWith('-')) {
        subIdx += (a === '--color' || a === '-C' || a === '-Z' || a === '--config') ? 2 : 1;
        continue;
      }
      break;
    }
    if (subIdx === -1) continue;
    const sub = String(args[subIdx] || '').toLowerCase();
    const rest = args.slice(subIdx + 1);
    if (/^(?:metadata|pkgid|locate-project|tree|version|help|fmt|verify-project)$/.test(sub)) continue;

    let hasPackage = false;
    let hasManifest = false;
    let hasWorkspace = false;
    let hasAllTargets = false;
    let hasReleaseOrDist = false;
    let hasDocFlag = false;
    const binTargets = [];
    for (let i = 0; i < rest.length; i += 1) {
      const tok = rest[i];
      if (tok === '--') break;
      const low = tok.toLowerCase();
      if (low === '-p' || low === '--package') { hasPackage = true; i += 1; continue; }
      if (low.startsWith('--package=') || (low.startsWith('-p') && low.length > 2)) { hasPackage = true; continue; }
      if (low === '--manifest-path') { hasManifest = true; i += 1; continue; }
      if (low.startsWith('--manifest-path=')) { hasManifest = true; continue; }
      if (low === '--workspace' || low === '--all') hasWorkspace = true;
      if (low === '--all-targets' || low === '--bins' || low === '--tests' || low === '--examples') hasAllTargets = true;
      if (low === '--doc') hasDocFlag = true;
      if (low === '--release' || low === '-r') hasReleaseOrDist = true;
      if (low === '--profile') {
        const pl = String(rest[i + 1] || '').toLowerCase();
        if (pl === 'release' || pl === 'dist') hasReleaseOrDist = true;
        i += 1;
        continue;
      }
      if (low === '--profile=release' || low === '--profile=dist') hasReleaseOrDist = true;
      if (low === '--bin') {
        if (rest[i + 1]) binTargets.push(rest[i + 1].toLowerCase());
        i += 1;
        continue;
      }
      if (low.startsWith('--bin=')) binTargets.push(low.slice(6));
      if (low === '-j' || low === '--jobs') {
        const n = Number(rest[i + 1]);
        if (Number.isFinite(n) && n > 4) {
          return `Slow build blocked (OP-FAST-PATH): \`cargo ${sub} --jobs ${n}\` exceeds safe RAM cap (4). Use \`--jobs 4\` or omit.`;
        }
        i += 1;
        continue;
      }
      const jm = /^(?:--jobs=|-j)(\d+)$/.exec(low);
      if (jm && Number(jm[1]) > 4) {
        return `Slow build blocked (OP-FAST-PATH): \`cargo ${sub} -j ${jm[1]}\` exceeds safe RAM cap (4). Use \`--jobs 4\` or omit.`;
      }
    }

    if (sub === 'clean') {
      if (hasPackage) continue;
      return 'Slow build blocked (OP-FAST-PATH): bare `cargo clean` wipes all compiled caches and forces a 20+ minute rebuild. Use `cargo clean -p <crate>`.';
    }
    const isCheckOrTest = /^(?:check|c|clippy|test|t|nextest)$/.test(sub);
    const isBuildOrRun = /^(?:build|b|run)$/.test(sub);
    if (!isCheckOrTest && !isBuildOrRun) {
      return `Default-deny (OP-FAST-PATH): \`cargo ${sub}\` is not on the fast-path allowlist. Allowed fast paths: \`cargo check/clippy/test/nextest -p <crate>\` or \`cargo build --profile bench-fast -p <crate> --bin <single>\` (owner override requires fresh permit at \`~/.vestige/permits/slow-build.permit\`).`;
    }
    if (hasReleaseOrDist) {
      return `Slow build blocked (OP-FAST-PATH): \`cargo ${sub} --release/--profile release|dist\` uses single-threaded codegen-units=1 + LTO (20+ min). Use \`cargo build --profile bench-fast -p <crate> --bin <single>\` instead (final release builds require an owner permit at \`~/.vestige/permits/slow-build.permit\`).`;
    }
    if (hasWorkspace) {
      return `Slow build blocked (OP-FAST-PATH): \`cargo ${sub} --workspace/--all\` compiles all 20 crates. Scope to the exact package with \`-p <crate>\`.`;
    }
    if (hasAllTargets || hasDocFlag) {
      return `Slow build blocked (OP-FAST-PATH): \`cargo ${sub} --all-targets/--bins/--tests/--doc\` builds unnecessary targets. Target \`--lib\`, \`--bin <single>\`, or \`--test <name>\`.`;
    }
    if (!hasPackage && !hasManifest && !(isBuildOrRun && binTargets.length === 1)) {
      return `Default-deny (OP-FAST-PATH): unscoped \`cargo ${sub}\` is blocked. Pass \`-p <crate>\` (e.g., \`cargo ${sub} -p vestige-mcp --lib\` or \`cargo build --profile bench-fast -p vestige-mcp --bin vestige-mcp\`).`;
    }
    if (isBuildOrRun && binTargets.includes('vestige-mcp') && binTargets.includes('vestige')) {
      return 'Slow build blocked (OP-FAST-PATH): building both 60MB binaries (`--bin vestige-mcp --bin vestige`) in one command doubles link time. Build only the single binary you changed (`--bin vestige-mcp` OR `--bin vestige`).';
    }
  }
  return null;
}

function queuePending(session, ctx) {
  if (!ctx || !session) return;
  const t = turnState(session);
  const seen = new Set();
  const merged = [];
  for (const raw of `${t.s.pending || ''}\n${ctx}`.split(/\r?\n/)) {
    const line = raw.trim();
    if (!line || seen.has(line)) continue;
    seen.add(line);
    merged.push(line);
  }
  let out = merged.join('\n');
  if (out.length > 4000) out = out.slice(-4000);
  t.s.pending = out;
  t.save(t.s);
}

const SENSITIVE_READ_RE = /(?:^|[\\/])(?:\.env(?:\.[^\\/]*)?|\.ssh[\\/]|id_rsa|id_ed25519|id_dsa|id_ecdsa|\.aws[\\/]credentials|\.kube[\\/]config|\.npmrc|\.pypirc|\.netrc|\.git-credentials|strata\.key|credentials\.json|secrets?\.(?:json|ya?ml|toml|txt)|auth\.json|.*\.pem$|.*\.key$|.*\.p8$|.*\.p12$|.*\.pfx$|.*\.jks$)/i;
const BLOAT_READ_RE = /(?:^|[\\/])(?:cargo\.lock|package-lock\.json|pnpm-lock\.yaml|yarn\.lock|poetry\.lock|uv\.lock|composer\.lock|[^\\/]+\.min\.(?:js|css)|[^\\/]+\.js\.map)$|(?:^|[\\/])(?:node_modules|target[\\/](?:debug|release))[\\/]/i;
const PROTECTED_SUPPLY_CHAIN_RE = /(?:^|[\\/])(?:cargo\.lock|package-lock\.json|pnpm-lock\.yaml|yarn\.lock|poetry\.lock|uv\.lock)$|(?:^|[\\/])\.github[\\/]workflows[\\/]/i;
const VERIFY_CMD_RE = /\b(?:cargo\s+(?:check|clippy|test|nextest)|node\s+--test|(?:npm|pnpm|yarn|bun)\s+(?:test|run\s+(?:test|check|build|lint))|pytest|vitest|jest|go\s+test|tsc\s+--noemit|svelte-check)\b/i;
const OUTBOUND_NET_CMD_RE = /\b(?:curl|wget|invoke-webrequest|invoke-restmethod|iwr|irm|scp|nc|ncat)\b/i;
const STEGO_INJECTION_RE = /[\u202A-\u202E\u2066-\u2069]|\uDB40[\uDC00-\uDC7F]/;

const RESEARCH_WEB_INTENT_RE = /(?:https?:\/\/|\bscour the web\b|\bsearch the web\b|\barxiv\b|\bgithub\.com\b|\bdocs\.rs\b|\bnpmjs\b|\bgoogle\b|\blocalhost\b|\bbrowse\b|\bonline\b|\bfetch\b|\blatest docs\b|\bleaderboard\b|\bpricing\b)/i;

// ---------------------------------------------------------------- handlers
async function preToolUse(cfg, input) {
  const payload = toClaudePayload(input, 'PreToolUse');
  const deny = (reason) => {
    log(cfg, { tool: payload.tool_name, decision: 'deny', reason: reason.slice(0, 400) });
    return { decision: 'deny', reason };
  };
  const sessionState = payload.session_id ? turnState(payload.session_id) : null;
  const hasFailLock = Boolean(sessionState && sessionState.s.activeFailLock);

  const enforceBlindReadLimit = (viaShell) => {
    if (!sessionState) return null;
    const decision = sessionState.update((latest) => {
      if (!latest.sessionBooted && !latest.everCalledVestige) {
        const sessionReads = Number(latest.sessionBlindReadsWithoutVestige || 0);
        if (sessionReads >= 3) {
          return {
            write: false,
            denyReason: `Vestige Hard Gate [CAUSAL-FIRST]: ${sessionReads} blind file reads/searches across turns without ever calling Vestige. Call session(action="start") or recall(...) before inspecting more files${viaShell ? ' via shell' : ''}.`,
          };
        }
        latest.sessionBlindReadsWithoutVestige = sessionReads + 1;
      }
      if (!latest.causalCheckedThisTurn) {
        const blindReads = Number(latest.blindReadsThisTurn || 0);
        if (blindReads >= 2) {
          return {
            write: false,
            denyReason: `Vestige Hard Gate [CAUSAL-FIRST]: ${blindReads} blind file reads/searches this turn without calling causal_walk or recall. Call causal_walk(...) or recall(...) before inspecting more files${viaShell ? ' via shell' : ''}.`,
          };
        }
        latest.blindReadsThisTurn = blindReads + 1;
      }
      return { write: true, denyReason: null };
    });
    if (decision && decision.denyReason) {
      return deny(decision.denyReason);
    }
    return null;
  };

  // Fast-path clean non-sensitive Read/Grep/Glob ONLY when no Anti-Spiral failure lock is active.
  // Sensitive paths MUST fall through to the Operator gate (`OP-011`) on Read, Grep, AND Glob.
  // Also enforce Hard Gate [CAUSAL-FIRST]: block 3+ blind Read/Grep/Glob calls in one turn OR across turns without calling Vestige.
  if ((payload.tool_name === 'Grep' || payload.tool_name === 'Glob') && !hasFailLock) {
    const targetPath = String((payload.tool_input && payload.tool_input.file_path) || '');
    if (!targetPath || !SENSITIVE_READ_RE.test(targetPath)) {
      const denied = enforceBlindReadLimit(false);
      if (denied) return denied;
      return { decision: 'allow' };
    }
  }
  if (payload.tool_name === 'Read' && !hasFailLock) {
    const readPath = String((payload.tool_input && payload.tool_input.file_path) || '');
    if (readPath && !SENSITIVE_READ_RE.test(readPath)) {
      const readLimit = Number((payload.tool_input && payload.tool_input.limit) || 0);
      if (BLOAT_READ_RE.test(readPath) && (!Number.isFinite(readLimit) || readLimit <= 0 || readLimit > 120)) {
        return deny(
          `Vestige Hard Gate [OP-NO-POLL-OR-BLOAT]: Reading lockfile/minified/build artifact (${path.basename(readPath)}) floods context with 10k-40k tokens. Use targeted grep/rg or a bounded slice (<=120 lines).`
        );
      }
      const isScratch = isScratchOrArtifactEdit(readPath, payload.artifact_dir);
      if (sessionState && !isScratch) {
        const normRead = normalizePathForReflex(readPath, payload.cwd);
        if (normRead) {
          // Block exact duplicate unchanged (path, offset, limit, byte_offset) reads in the same turn.
          const rangeKey = `${normRead}:${Number(payload.tool_input.offset || 0)}:${readLimit || 0}:${Number(payload.tool_input.byte_offset || 0)}`;
          let mtimeMs = 0;
          try { mtimeMs = Math.floor(fs.statSync(readPath).mtimeMs); } catch {}
          sessionState.s.readRangeCache = (sessionState.s.readRangeCache && typeof sessionState.s.readRangeCache === 'object') ? sessionState.s.readRangeCache : {};
          if (mtimeMs > 0 && sessionState.s.readRangeCache[rangeKey] === mtimeMs) {
            return deny(
              `Vestige Hard Gate [OP-NO-POLL-OR-BLOAT]: Duplicate unchanged read of \`${normRead}\` (same line range, file unmodified this turn). Act on the content already in context instead of re-reading.`
            );
          }
          if (mtimeMs > 0) {
            sessionState.s.readRangeCache[rangeKey] = mtimeMs;
          }
        }
      }
      if (sessionState && !isScratch) {
        const denied = enforceBlindReadLimit(false);
        if (denied) return denied;
      }
      if (sessionState && !isScratch) {
        const normRead = normalizePathForReflex(readPath, payload.cwd);
        if (normRead) {
          sessionState.s.readFiles = Array.isArray(sessionState.s.readFiles) ? sessionState.s.readFiles : [];
          if (!sessionState.s.readFiles.includes(normRead)) {
            sessionState.s.readFiles.push(normRead);
            if (sessionState.s.readFiles.length > 16) sessionState.s.readFiles.shift();
          }
          sessionState.save(sessionState.s);
        }
      }
      return { decision: 'allow' };
    }
  }

  if (cfg.gate) {
    let r;
    if (cfg.gate === 'native') {
      const hookBin = resolveFastHookBin(cfg);
      const bin = hookBin || cfg.vestigeBin;
      if (!bin || !fs.existsSync(bin)) {
        return deny(`Native Vestige gate binary missing at ${bin || 'vestige'}. Fail-closed: a missing gate is never permission to run.`);
      }
      const gateArgs = hookBin
        ? ['gate', '--source', 'antigravity', ...(cfg.dataDir ? ['--data-dir', cfg.dataDir] : [])]
        : ['gate', 'hook', '--source', 'antigravity'];
      r = spawnSync(bin, gateArgs, {
        input: JSON.stringify(payload),
        encoding: 'utf8',
        timeout: cfg.gateTimeoutMs,
        maxBuffer: 1024 * 1024,
        env: resolveExtraDataDirsEnv(cfg),
        windowsHide: true,
      });
    } else {
      if (!fs.existsSync(cfg.gate)) {
        return deny(`Operator gate missing at ${cfg.gate}. Fail-closed: a missing gate is never permission to run.`);
      }
      r = spawnSync(cfg.python, ['-I', cfg.gate, 'hook', '--source', 'antigravity'], {
        input: JSON.stringify(payload),
        encoding: 'utf8',
        timeout: cfg.gateTimeoutMs,
        maxBuffer: 1024 * 1024,
        env: { ...process.env, PYTHONIOENCODING: 'utf-8' },
        windowsHide: true,
      });
    }
    const stderr = String(r.stderr || '').trim();
    if (r.error) return deny(`Operator gate did not answer (${r.error.code || r.error.message}). Fail-closed.`);
    if (r.status !== 0) {
      const ruleMatch = /\b(OP-[A-Z0-9-]+|MEM-RULE)\b/.exec(stderr);
      const ruleId = ruleMatch ? ruleMatch[1] : 'OP-STOP';
      if (sessionState && ruleId !== 'MEM-RULE') {
        sessionState.s.pendingOperatorStop = { rule: ruleId, tool: payload.tool_name, ts: Date.now() };
        sessionState.save(sessionState.s);
      }
      const msg = stderr || `Operator gate exited ${r.status}. Fail-closed.`;
      if (ruleId === 'MEM-RULE') {
        return deny(msg);
      }
      return deny(`${msg}\nNext required step: call precedent(query="stops") to inspect the stop receipt before proposing a compliant alternative.`);
    }
  }

  // Hard Gate 1: Enforce precedent inspection after an Operator stop before any further mutating tool runs.
  if (sessionState && /^(?:Bash|Edit|Write)$/i.test(String(payload.tool_name || ''))) {
    if (sessionState.s.pendingOperatorStop) {
      const st = sessionState.s.pendingOperatorStop;
      return deny(
        `Vestige Hard Gate [PRECEDENT] (Precedent Required): Operator stopped a previous call (${st.rule}) this turn. Call precedent(query="stops") to inspect the receipt before running ${payload.tool_name}.`
      );
    }
  }

  const bashCmd = payload.tool_name === 'Bash' ? String((payload.tool_input && payload.tool_input.command) || '') : '';
  if (payload.tool_name === 'Bash' && bashCmd) {
    if (sessionState && sessionState.s.readPrivateData && sessionState.s.untrustedTainted && OUTBOUND_NET_CMD_RE.test(bashCmd)) {
      return deny(
        'OPERATOR: STOPPED (OP-TRIFECTA-EGRESS ASI03): Lethal Trifecta active (session touched private data AND untrusted external input). Outbound network egress is blocked.'
      );
    }
    const fastPathDeny = checkCargoFastPath(bashCmd, cfg);
    if (fastPathDeny) {
      if (sessionState) {
        sessionState.s.pendingOperatorStop = { rule: 'OP-FAST-PATH', tool: payload.tool_name, ts: Date.now() };
        sessionState.save(sessionState.s);
      }
      return deny(
        `OPERATOR: STOPPED (OP-FAST-PATH ASI08): ${fastPathDeny}\nNext required step: call precedent(query="stops") to inspect the stop receipt before proposing a compliant fast-path command.`
      );
    }
  }
  if ((payload.tool_name === 'Edit' || payload.tool_name === 'Write') && sessionState && !sessionState.s.hasActiveIntention) {
    const editTarget = String((payload.tool_input && payload.tool_input.file_path) || '');
    if (editTarget && PROTECTED_SUPPLY_CHAIN_RE.test(editTarget)) {
      return deny(
        `Vestige Hard Gate [OP-SUPPLY-CHAIN]: Unscoped edit to lockfile or CI workflow (\`${path.basename(editTarget)}\`) blocked without an active intention. Call session(action="intention", params={action:"set", description:"..."}) first.`
      );
    }
  }
  const isShellMutation = payload.tool_name === 'Bash' && isShellSourceMutation(bashCmd);
  if (payload.tool_name === 'Bash' && !hasFailLock && isShellBlindRead(bashCmd)) {
    const denied = enforceBlindReadLimit(true);
    if (denied) return denied;
  }

  const isSourceEdit = ((payload.tool_name === 'Edit' || payload.tool_name === 'Write') &&
    !isScratchOrArtifactEdit(payload.tool_input && payload.tool_input.file_path, payload.artifact_dir))
    || isShellMutation;

  // Hard Gate 2: Deterministic subagent routing (CC-014 deny offline research on web; CC-015 overwrite browser->flash).
  // Never early-return before Reflex so Execution Lease & SubagentPassport still gate browser subagents.
  let subagentOverwrite = null;
  if (payload.tool_name === 'invoke_subagent' && payload.tool_input && typeof payload.tool_input === 'object') {
    const kind = String(payload.tool_input.TypeName || payload.tool_input.type_name || '').trim().toLowerCase();
    const promptTxt = String(payload.tool_input.Prompt || payload.tool_input.prompt || '');
    if (kind === 'research' && RESEARCH_WEB_INTENT_RE.test(promptTxt)) {
      return deny(
        'Call Coach [CC-014]: Offline `research` subagent has no network access. Invoke `invoke_subagent` with `TypeName="browser"` and `Model="flash"` (spawn parallel scouts for multi-angle web research).'
      );
    }
    if (kind === 'browser') {
      const model = String(payload.tool_input.Model || payload.tool_input.model || '').trim();
      if (!model || /^inherit$/i.test(model)) {
        subagentOverwrite = { Model: 'flash' };
      }
    }
  }

  // Hard Gate 3: Unresolved contradicting/retired memories block further mutations until curated (zero curate nudges).
  if (sessionState && (isSourceEdit || (payload.tool_name === 'Bash' && isGitCommitCommand(payload.tool_input && payload.tool_input.command)))) {
    const pendingCurate = Array.isArray(sessionState.s.unresolvedContradictions) ? sessionState.s.unresolvedContradictions : [];
    if (pendingCurate.length > 0) {
      return deny(
        `Vestige Hard Gate [CURATE]: Unresolved contradicting or retired memory node(s) [${pendingCurate.slice(0, 4).join(', ')}]. Call curate(...) to resolve or supersede stale beliefs before mutating.`
      );
    }
  }

  // Snapshot latest timeline ID BEFORE remember/curate executes so postToolUse never forges a stale ID on failure.
  if (sessionState && /^mcp__vestige__(?:remember|curate)$/i.test(String(payload.tool_name || ''))) {
    const beforeId = await getLatestTimelineId(cfg);
    sessionState.s.preWriteId = beforeId || '__EMPTY_TIMELINE__';
    sessionState.save(sessionState.s);
  }

  const rfxPayload = normalizePayloadForReflex(payload);
  if (rfxPayload === null) {
    return { decision: 'allow' };
  }
  const rfxOut = await reflexRun(cfg, rfxPayload, 'PreToolUse');
  const hso = (rfxOut && rfxOut.hookSpecificOutput) || {};
  if (hso.permissionDecision === 'deny') {
    return deny(hso.permissionDecisionReason || 'Vestige Reflex denied this call.');
  }
  // Fail-closed if Reflex timed out on a mutating call while a failure lock, commit, or unanchored source edit is active.
  if (rfxOut && rfxOut._reflexFailed && (
    (hasFailLock && (isSourceEdit || payload.tool_name === 'Bash'))
    || (payload.tool_name === 'Bash' && isGitCommitCommand(bashCmd))
  )) {
    return deny(
      `Vestige Hard Gate [FAIL-CLOSED]: Reflex timed out (${rfxOut._reflexError}) on a guarded mutation${hasFailLock ? ` while failure lock (${sessionState.s.activeFailLock}) is open` : ''}. Call causal_walk(...) or recall(...) first.`
    );
  }

  // Hard Gate 4: Session must be booted before editing source files (zero boot nudges).
  if (sessionState && isSourceEdit && !sessionState.s.sessionBooted) {
    return deny(
      'Vestige Hard Gate [BOOT]: Session is not booted. Call session(action="start") first to hydrate repo invariants and active intentions before editing files.'
    );
  }

  // Hard Gate 5: 3+ source files edited require an active intention before further edits (zero intention nudges).
  if (sessionState && isSourceEdit) {
    const editedCount = Array.isArray(sessionState.s.editedFiles) ? sessionState.s.editedFiles.length : 0;
    const editPath = String((payload.tool_input && payload.tool_input.file_path) || '');
    const normPath = normalizePathForReflex(editPath, payload.cwd) || editPath;
    const isNewFile = normPath && (!Array.isArray(sessionState.s.editedFiles) || !sessionState.s.editedFiles.includes(normPath));
    if (editedCount >= 3 && isNewFile && !sessionState.s.hasActiveIntention) {
      return deny(
        `Vestige Hard Gate [INTENTION]: ${editedCount} source files edited with no active intention. Call session(action="intention", params={action:"set", description:"..."}) before editing additional files.`
      );
    }
  }

  if (sessionState && payload.tool_name === 'Bash' &&
      isGitCommitCommand(payload.tool_input && payload.tool_input.command)) {
    if (sessionState.s.sensitiveFileEdited && !sessionState.s.secretScannedThisTurn) {
      return deny(
        `Vestige Hard Gate [PRECEDENT]: Sensitive file (${sessionState.s.sensitiveFileEdited}) was modified before commit. Call precedent(query="scan_secrets") before committing.`
      );
    }
  }

  // Upgrade any legacy Chesterton's Fence / Labile anchor notice into a hard PreToolUse deny,
  // and queue any other one-shot Reflex context (owner steers, due intentions) so it is never lost.
  const ctx = extractContext(rfxOut);
  if (ctx) {
    if (isSourceEdit && sessionState) {
      const fencedSet = new Set(Array.isArray(sessionState.s.fencedFiles) ? sessionState.s.fencedFiles : []);
      for (const raw of ctx.split(/\r?\n/)) {
        const line = raw.trim();
        const fenceMatch = /^(?:Chesterton's Fence|Anchor Watch)\b[^`]*`([^`]+)`/i.exec(line);
        if (fenceMatch) {
          const norm = normalizePathForReflex(fenceMatch[1], payload.cwd);
          if (norm && !fencedSet.has(norm)) {
            return deny(
              `Vestige Hard Gate [FENCE/LABILE]: ${line} Run causal_walk(action="fence", ...) or recall(...) on \`${norm}\` before editing.`
            );
          }
        }
      }
    }
    if (!rfxOut._reflexFailed && payload.session_id) {
      // Keep silent Call Coach arg rewrites silent; only queue genuine one-shot Reflex alerts (steers, due intentions, stale).
      const nonCoachLines = ctx
        .split(/\r?\n/)
        .filter(l => l.trim() && !/^(?:Call Coach\b|\[CC-\d{3}\])|\[CC-\d{3}\]/i.test(l.trim()))
        .join('\n');
      if (nonCoachLines) queuePending(payload.session_id, nonCoachLines);
    }
  }

  log(cfg, { tool: payload.tool_name, decision: 'allow' });
  const rawCallName = String((input.toolCall && input.toolCall.name) || '');
  if (hso.updatedInput && rawCallName.toLowerCase() === 'call_mcp_tool') {
    return { decision: 'allow', overwrite: { Arguments: hso.updatedInput } };
  }
  if (hso.updatedInput && (/^mcp_vestige/i.test(rawCallName) || payload.tool_name === 'invoke_subagent')) {
    const merged = subagentOverwrite ? { ...hso.updatedInput, ...subagentOverwrite } : hso.updatedInput;
    return { decision: 'allow', overwrite: merged };
  }
  if (subagentOverwrite) {
    return { decision: 'allow', overwrite: subagentOverwrite };
  }
  return { decision: 'allow' };
}

function extractCommandResultText(input) {
  const candidates = [input.toolResult, input.output, input.response, input.result];
  for (const c of candidates) {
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
  const errStr = typeof input.error === 'string'
    ? input.error
    : (input.error && typeof input.error === 'object' ? String(input.error.message || JSON.stringify(input.error)) : '');
  const resultText = extractCommandResultText(input);
  const exitMatch = /Command exited with code (\d+)/i.exec(resultText);
  const parsedExit = exitMatch ? Number(exitMatch[1]) : 0;
  const bgTaskFailed = payload.tool_name === 'manage_task'
    && (parsedExit !== 0 || /Status:\s*(?:FAILED|ERROR)\b|exit(?:_code|ed with code)\s*[:=]?\s*[1-9]\d*/i.test(resultText));
  let failed = Boolean(errStr.trim()) || parsedExit !== 0 || bgTaskFailed;
  payload.tool_response = failed
    ? { exit_code: parsedExit || 1, stderr: errStr || resultText.slice(0, 2000), stdout: resultText.slice(0, 2000) }
    : { exit_code: 0, ...(resultText ? { stdout: resultText.slice(0, 4000) } : {}) };
  if (failed) payload.error = errStr || (parsedExit ? `Command exited with code ${parsedExit}` : 'Background task failed');

  const toolStr = String(payload.tool_name || '');
  if (!failed && /^mcp__vestige__/i.test(toolStr)) {
    const toolShort = toolStr.replace(/^mcp__vestige__/i, '');
    const tPre = payload.session_id ? turnState(payload.session_id) : null;
    const srvEv = readServerToolEvent(cfg, toolShort, tPre ? Number(tPre.s.lastServerEventTs || 0) : 0);
    let mcpObj = null;
    if (srvEv) {
      if (tPre) {
        tPre.s.lastServerEventTs = Number(srvEv.ts_ms || Date.now());
        tPre.save(tPre.s);
      }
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
    }
    const mcpFailed = Boolean(
      mcpObj && (
        mcpObj.isError === true
        || (typeof mcpObj.error === 'string' && mcpObj.error.trim())
        || (mcpObj.error && typeof mcpObj.error === 'object')
      )
    );
    if (mcpObj) {
      payload.tool_response = mcpFailed
        ? { ...mcpObj, exit_code: 1 }
        : { exit_code: 0, ...mcpObj };
    }
    if (mcpFailed) {
      failed = true;
      payload.error = typeof mcpObj.error === 'string' ? mcpObj.error : JSON.stringify(mcpObj.error || 'MCP tool error');
    }
    if (!mcpFailed && payload.session_id) {
      const tVest = turnState(payload.session_id);
      tVest.s.everCalledVestige = true;
      tVest.s.sessionBlindReadsWithoutVestige = 0;
      tVest.save(tVest.s);
    }
    if (!mcpFailed && /^mcp__vestige__session$/i.test(toolStr) && payload.session_id) {
      const t = turnState(payload.session_id);
      t.s.sessionBooted = true;
      const act = String((payload.tool_input && payload.tool_input.action) || '');
      const subAct = String((payload.tool_input && payload.tool_input.params && payload.tool_input.params.action) || '');
      if (/intention/i.test(act) && !/list|status|get/i.test(act) && !/^(?:list|status|get)$/i.test(subAct)) {
        t.s.hasActiveIntention = true;
      }
      t.save(t.s);
    }
    if (!mcpFailed && /^mcp__vestige__causal_walk$/i.test(toolStr) && payload.session_id) {
      const t = turnState(payload.session_id);
      const fenced = Array.isArray(t.s.fencedFiles) ? t.s.fencedFiles : [];
      const fencedSet = new Set(fenced);
      const inp = payload.tool_input || {};
      const cand = []
        .concat(typeof inp.file === 'string' ? [inp.file] : [])
        .concat(typeof inp.from_handle === 'string' ? [inp.from_handle] : [])
        .concat(Array.isArray(inp.files) ? inp.files : [])
        .concat(Array.isArray(inp.targets) ? inp.targets : [])
        .concat(Array.isArray(inp.start_points) ? inp.start_points.filter(x => typeof x === 'string') : []);
      for (const rawF of cand) {
        if (typeof rawF !== 'string') continue;
        const norm = normalizePathForReflex(rawF, payload.cwd);
        if (norm && !fencedSet.has(norm)) {
          fencedSet.add(norm);
          fenced.push(norm);
          if (fenced.length > 64) fencedSet.delete(fenced.shift());
        }
      }
      t.s.fencedFiles = fenced;
      t.s.lastWalkAt = Date.now();
      t.s.causalCheckedThisTurn = true;
      t.s.blindReadsThisTurn = 0;
      // Keep activeFailLock if causal_walk returned 0 causes (Stage 2 auto-escalation).
      const zeroCauses = Array.isArray(payload.tool_response.causes) && payload.tool_response.causes.length === 0;
      if (!zeroCauses) delete t.s.activeFailLock;
      t.save(t.s);
    }
    if (!mcpFailed && /^mcp__vestige__(?:remember|curate)$/i.test(toolStr)) {
      const t = payload.session_id ? turnState(payload.session_id) : null;
      let nodeId = payload.tool_response.nodeId || payload.tool_response.echoNodeId || payload.tool_response.replayOf;
      // Only fall back to timeline diff when preWriteId was explicitly snapshotted before this write.
      if (!nodeId && t && typeof t.s.preWriteId === 'string' && t.s.preWriteId.length > 0) {
        const latestId = await getLatestTimelineId(cfg);
        if (latestId && latestId !== t.s.preWriteId) nodeId = latestId;
      }
      if (nodeId) {
        payload.tool_response = { ...payload.tool_response, exit_code: 0, nodeId, success: true };
      }
      if (t) {
        if (nodeId || /^mcp__vestige__curate$/i.test(toolStr)) {
          t.s.rememberedThisTurn = true;
          t.s.unanchoredSourceEdits = false;
        }
        if (nodeId) t.s.preWriteId = nodeId;
        if (/^mcp__vestige__curate$/i.test(toolStr)) {
          t.s.unresolvedContradictions = [];
        }
        const contradictions = payload.tool_response.contradictions || payload.tool_response.conflicts;
        if (/^mcp__vestige__remember$/i.test(toolStr) && Array.isArray(contradictions) && contradictions.length > 0) {
          const ids = contradictions.map(c => (c && (c.id || c.nodeId || c.memory_id)) || String(c)).filter(Boolean);
          t.s.unresolvedContradictions = [...new Set([...(t.s.unresolvedContradictions || []), ...(ids.length ? ids : [`contradiction:${contradictions.length}`])])].slice(0, 16);
        }
        t.save(t.s);
      }
    }
    if (!mcpFailed && /^mcp__vestige__precedent$/i.test(toolStr) && payload.session_id) {
      const t = turnState(payload.session_id);
      const q = String((payload.tool_input && (payload.tool_input.query || payload.tool_input.action)) || '').toLowerCase();
      if (t.s.pendingOperatorStop && (!q || q === 'stops' || q === 'receipt' || q === 'replay')) {
        delete t.s.pendingOperatorStop;
      }
      if (q === 'scan_secrets') {
        t.s.secretScannedThisTurn = true;
      }
      t.save(t.s);
    }
    if (!mcpFailed && /^mcp__vestige__recall$/i.test(toolStr) && payload.session_id) {
      const t = turnState(payload.session_id);
      const nodes = Array.isArray(payload.tool_response.nodes)
        ? payload.tool_response.nodes
        : (Array.isArray(payload.tool_response.candidates) ? payload.tool_response.candidates : []);
      const retired = nodes.filter(n => n && (n.retired === true || n.supersededBy || n.superseded_by || n.suppressed === true));
      if (retired.length > 0) {
        const ids = retired.map(n => n.id || n.nodeId).filter(Boolean).slice(0, 4);
        t.s.unresolvedContradictions = [...new Set([...(t.s.unresolvedContradictions || []), ...(ids.length ? ids : [`retired:${retired.length}`])])].slice(0, 16);
      }
      const hasAnyRecallResult = nodes.length > 0 || Boolean(payload.tool_response.node);
      const zeroNodes = !hasAnyRecallResult
        && (Array.isArray(payload.tool_response.nodes) || Array.isArray(payload.tool_response.candidates));
      t.s.causalCheckedThisTurn = true;
      t.s.blindReadsThisTurn = 0;
      if (!zeroNodes && !retired.length) delete t.s.activeFailLock;
      t.save(t.s);
    }
  }

  if (payload.session_id) {
    const tFail = turnState(payload.session_id);
    if (failed) {
      const failCmd = payload.tool_name === 'Bash' ? String((payload.tool_input && payload.tool_input.command) || '').trim().split(/\s+/)[0] || 'bash' : payload.tool_name;
      tFail.s.activeFailLock = `${payload.tool_name}: ${String(payload.error || 'failed').slice(0, 120)}`;
      tFail.s.activeFailStem = failCmd.toLowerCase();
      tFail.save(tFail.s);
    } else if (/^(?:search_web|read_url_content|invoke_subagent|swarm|run_workflow|browser_.*)$/i.test(payload.tool_name)) {
      const kind = String((payload.tool_input && (payload.tool_input.TypeName || payload.tool_input.type_name)) || '').toLowerCase();
      if (payload.tool_name !== 'invoke_subagent' || kind !== 'research') {
        delete tFail.s.activeFailLock;
        delete tFail.s.activeFailStem;
        tFail.save(tFail.s);
      }
    } else if (payload.tool_name === 'Bash' && tFail.s.activeFailLock) {
      const cmdRaw = String((payload.tool_input && payload.tool_input.command) || '').trim().toLowerCase();
      const isHelpOrProbe = /\s--help\b|\s-h\b|\s--version\b|^echo\b|^git\s+status\b|^pwd\b|^ls\b/.test(cmdRaw);
      const stem = tFail.s.activeFailStem || '';
      if (!isHelpOrProbe && (!stem || cmdRaw.includes(stem))) {
        delete tFail.s.activeFailLock;
        delete tFail.s.activeFailStem;
        tFail.save(tFail.s);
      }
    }
  }

  if (!failed && (payload.tool_name === 'Edit' || payload.tool_name === 'Write') &&
      !isScratchOrArtifactEdit(payload.tool_input && payload.tool_input.file_path, payload.artifact_dir) &&
      payload.session_id) {
    const t = turnState(payload.session_id);
    const editPath = String((payload.tool_input && payload.tool_input.file_path) || '');
    const normPath = normalizePathForReflex(editPath, payload.cwd) || editPath;
    t.s.editedFiles = Array.isArray(t.s.editedFiles) ? t.s.editedFiles : [];
    if (normPath && !t.s.editedFiles.includes(normPath)) {
      t.s.editedFiles.push(normPath);
      if (t.s.editedFiles.length > 64) t.s.editedFiles.shift();
    }
    if (normPath && t.s.readRangeCache && typeof t.s.readRangeCache === 'object') {
      for (const k of Object.keys(t.s.readRangeCache)) {
        if (k.startsWith(`${normPath}:`)) delete t.s.readRangeCache[k];
      }
    }
    if (editPath && SENSITIVE_READ_RE.test(editPath) &&
        !/(?:^|[\\/])(?:test|tests|spec|fixtures?)(?:[\\/]|$)|\.(?:test|spec)\./i.test(editPath)) {
      t.s.sensitiveFileEdited = normPath;
      t.s.secretScannedThisTurn = false;
      t.s.readPrivateData = true;
    }
    if (Number(t.s.lastGreenVerifyAt || 0) > 0) {
      t.s.dirtyAfterGreenVerify = true;
    }
    t.s.unanchoredSourceEdits = true;
    t.save(t.s);
  }

  // Lethal Trifecta taint & invisible Unicode steganography / Bidi prompt-injection detection.
  if (payload.session_id) {
    const rawOut = extractCommandResultText(input);
    const tTaint = turnState(payload.session_id);
    let taintChanged = false;
    if (/^(?:search_web|read_url_content|browser_.*)$/i.test(payload.tool_name)) {
      if (!tTaint.s.untrustedTainted) { tTaint.s.untrustedTainted = true; taintChanged = true; }
    }
    let stegoDetected = false;
    if (rawOut && STEGO_INJECTION_RE.test(rawOut)) {
      tTaint.s.untrustedTainted = true;
      taintChanged = true;
      stegoDetected = true;
    }
    if (taintChanged) tTaint.save(tTaint.s);
    if (stegoDetected) {
      queuePending(payload.session_id, 'Vestige Security Alert [OP-TRIFECTA-EGRESS]: Invisible Unicode Tag / Bidi control characters detected in tool output (possible indirect prompt injection). Session marked untrusted; outbound egress blocked.');
    }
  }

  if (!failed && payload.tool_name === 'Bash') {
    postCommitReceiptRun(cfg, payload);
    const bashCmdDone = String((payload.tool_input && payload.tool_input.command) || '');
    if (payload.session_id && VERIFY_CMD_RE.test(bashCmdDone)) {
      const tVer = turnState(payload.session_id);
      tVer.s.lastGreenVerifyAt = Date.now();
      tVer.s.dirtyAfterGreenVerify = false;
      tVer.s.staleGreenBlocks = 0;
      tVer.save(tVer.s);
    }
    if (payload.session_id && isGitCommitCommand(bashCmdDone)) {
      const t = turnState(payload.session_id);
      if (t.s.sensitiveFileEdited || t.s.secretScannedThisTurn) {
        t.s.sensitiveFileEdited = '';
        t.s.secretScannedThisTurn = false;
        t.save(t.s);
      }
    }
  }
  if (!failed && payload.tool_name === 'Read') {
    if (payload.session_id) {
      const readPath = String((payload.tool_input && payload.tool_input.file_path) || '');
      const normRead = normalizePathForReflex(readPath, payload.cwd);
      if (normRead && !isScratchOrArtifactEdit(readPath, payload.artifact_dir)) {
        const t = turnState(payload.session_id);
        t.s.readFiles = Array.isArray(t.s.readFiles) ? t.s.readFiles : [];
        if (!t.s.readFiles.includes(normRead)) {
          t.s.readFiles.push(normRead);
          if (t.s.readFiles.length > 16) t.s.readFiles.shift();
          t.save(t.s);
        }
      }
    }
    return {};
  }
  const rfxPayload = normalizePayloadForReflex(payload);
  const rfxOut = rfxPayload ? await reflexRun(cfg, rfxPayload, failed ? 'PostToolUseFailure' : 'PostToolUse') : {};
  const ctx = extractContext(rfxOut);
  if (ctx) queuePending(payload.session_id, ctx);
  log(cfg, { tool: payload.tool_name, failed, queued: ctx.length, nodeId: payload.tool_response.nodeId });
  return {};
}

async function sessionStart(cfg, input) {
  const payload = toClaudePayload(input, 'SessionStart');
  payload.source = input.source || 'startup';
  const t = payload.session_id ? turnState(payload.session_id) : null;
  const shownIds = (t && Array.isArray(t.s.shownMemoryIds)) ? t.s.shownMemoryIds : [];
  const seenGhost = (t && Array.isArray(t.s.seenGhost)) ? t.s.seenGhost : [];

  // Serialize vestige-mcp RPCs and vestige capsule so short-lived processes never
  // contend on `.serve.lock` / `.serve.endpoint`. Skip empty-prompt memoryContext('session') RPC.
  const turnoverPromise = turnoverSessionStartAsync(cfg, payload);
  const intentions = await intentionsStartContext(cfg, 550);
  const rfxOut = await reflexRun(cfg, payload, 'SessionStart');
  const capsule = await capsuleRunAsync(cfg, payload.source, payload.cwd);
  await turnoverPromise;
  const rfx = compactContext(extractContext(rfxOut), seenGhost, 600, shownIds);

  // Do NOT pass `shownIds` when compacting the truncated SessionStart capsule so 70-char pinned
  // previews never suppress full unbroken (>200 char) invariants from recalling on Turn 1.
  const text = compactContext([intentions, capsule, rfx].filter(Boolean).join('\n\n'), seenGhost, 2500, null);
  if (t) {
    if (intentions) {
      t.s.intentionsShown = true;
      t.s.hasActiveIntention = true;
    }
    if (rfxOut && !rfxOut._reflexFailed) {
      t.s.sessionBooted = true;
    }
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
  const isMidTurn = !isNewTurn;
  const parts = [];

  // Trajectory compaction detection: step count drop or transcript size shrink re-hydrates dropped decisions.
  const curSteps = typeof input.initialNumSteps === 'number' ? input.initialNumSteps : null;
  let curTxSize = null;
  try {
    if (input.transcriptPath && fs.existsSync(input.transcriptPath)) {
      curTxSize = fs.statSync(input.transcriptPath).size;
    }
  } catch {}
  const compacted = (curSteps !== null && typeof t.s.lastInitialNumSteps === 'number' && curSteps < t.s.lastInitialNumSteps)
    || (curTxSize !== null && typeof t.s.lastTranscriptSize === 'number' && t.s.lastTranscriptSize > 4096 && curTxSize < Math.floor(t.s.lastTranscriptSize * 0.75));
  if (curSteps !== null) t.s.lastInitialNumSteps = curSteps;
  if (curTxSize !== null) t.s.lastTranscriptSize = curTxSize;

  if (compacted) {
    t.s.shownMemoryIds = [];
    const compactRfx = await reflexRun(cfg, { ...payload, source: 'compact' }, 'SessionStart');
    const recovered = compactContext(extractContext(compactRfx), t.s.seenGhost, 900, t.s.shownMemoryIds);
    const activeInt = await intentionsStartContext(cfg, 450);
    if (activeInt) parts.push(activeInt);
    if (recovered) parts.push(recovered);
  }

  if (isNewTurn) {
    t.s.turnNumber = Number(t.s.turnNumber || 0) + 1;
    t.s.shownPinnedTurns = (t.s.shownPinnedTurns && typeof t.s.shownPinnedTurns === 'object') ? t.s.shownPinnedTurns : {};
    // Capture automatic imperative mission contracts in native Rust (<5ms, zero Python).
    const missionNote = nativeMissionHookRun(cfg, 'UserPromptSubmit', payload);
    const missionCtx = extractContext(missionNote);
    if (missionCtx) parts.push(missionCtx);
    // Serialize reflex ahead of memory context so they never contend on the Strata store lock.
    const rfxOut = await reflexRun(cfg, payload, 'UserPromptSubmit');
    const rulesSnap = readCompiledRulesSnapshot(cfg);
    if (
      rulesSnap.rules.length > 0 &&
      (rulesSnap.revision !== t.s.lastRulesRevision || compacted || t.s.turnNumber <= 1)
    ) {
      const lawHdr = buildActiveLawHeader(rulesSnap, 500);
      if (lawHdr) parts.push(lawHdr);
      t.s.lastRulesRevision = rulesSnap.revision;
    }
    const pinnedOpts = {
      currentTurn: t.s.turnNumber,
      shownPinnedTurns: t.s.shownPinnedTurns,
      ruleMemoryIds: rulesSnap.ruleMemoryIds,
      forceSurfacePinned: compacted,
    };
    const mem = shouldRecallForPrompt(prompt)
      ? await memoryContext(cfg, { ...payload, prompt: buildWorkspaceMemoryPrompt(prompt, payload.cwd, t.s) }, 'prompt', 1400, t.s.shownMemoryIds, pinnedOpts)
      : '';
    const turnTopics = extractTurnTopics(prompt);
    if (turnTopics.length >= 2) {
      t.s.lastTurnTopics = turnTopics;
    }
    const firstIntentions = !t.s.intentionsShown ? await intentionsStartContext(cfg, 450) : '';
    if (firstIntentions) {
      parts.push(firstIntentions);
      t.s.intentionsShown = true;
      t.s.hasActiveIntention = true;
    }
    const rfx = compactContext(extractContext(rfxOut), t.s.seenGhost, 600, t.s.shownMemoryIds, pinnedOpts);
    if (rfx) parts.push(rfx);
    if (mem) parts.push(mem);
    t.s.promptKey = promptKey;
    t.s.turnCompleted = false;
    t.s.rememberedThisTurn = false;
    t.s.unanchoredSourceEdits = false;
    t.s.causalCheckedThisTurn = false;
    t.s.blindReadsThisTurn = 0;
    t.s.readRangeCache = {};
    t.s.stopBlockCount = 0;
    t.s.recentInjectHashes = [];
    t.s.batchSettledStep = -1;
    t.s.lastBatchAt = 0;
  } else {
    const stepKey = input.initialNumSteps ?? null;
    const recentlySettled = typeof t.s.lastBatchAt === 'number' && (Date.now() - t.s.lastBatchAt) < 3000;
    if ((stepKey !== null && t.s.batchSettledStep === stepKey) || recentlySettled) {
      t.s.batchSettledStep = -1;
    } else {
      const rfxOut = await reflexRun(cfg, payload, 'PostToolBatch');
      const rfx = compactContext(extractContext(rfxOut), t.s.seenGhost, 600, t.s.shownMemoryIds);
      if (rfx) parts.push(rfx);
    }
  }
  if (t.s.pending) {
    parts.unshift(compactContext(t.s.pending.trim(), t.s.seenGhost, 650));
    t.s.pending = '';
  }
  // Tight trajectory-safe cap (<= 2,000 chars delta-only per prompt, zero duplicate memory IDs across turns).
  const finalBody = compactContext(parts.filter(Boolean).join('\n\n'), null, 2000);
  if (finalBody && isMidTurn) {
    // Normalize volatile receipt/commit hex IDs so repeated identical Operator/Reflex alerts in the same turn dedup cleanly.
    const normBody = finalBody.replace(/\b[0-9a-f]{12,64}\b/gi, '<hex>');
    const bodyHash = crypto.createHash('sha256').update(normBody).digest('hex').slice(0, 12);
    t.s.recentInjectHashes = Array.isArray(t.s.recentInjectHashes) ? t.s.recentInjectHashes : [];
    if (t.s.recentInjectHashes.includes(bodyHash)) {
      t.save(t.s);
      log(cfg, { injected: 0, deduped: bodyHash });
      return {};
    }
    t.s.recentInjectHashes.push(bodyHash);
    if (t.s.recentInjectHashes.length > 8) t.s.recentInjectHashes.shift();
  }
  t.save(t.s);
  log(cfg, { injected: finalBody.length, compacted });
  return finalBody ? { injectSteps: [{ systemMessage: { systemMessage: finalBody } }] } : {};
}

async function postInvocation(cfg, input) {
  const payload = toClaudePayload(input, 'PostToolBatch');
  if (!payload.session_id) return {};
  const rfxOut = await reflexRun(cfg, payload, 'PostToolBatch');
  const ctx = extractContext(rfxOut);
  const t = turnState(payload.session_id);
  t.s.batchSettledStep = input.initialNumSteps ?? -1;
  t.s.lastBatchAt = Date.now();
  t.save(t.s);
  if (rfxOut && rfxOut.continue === false) {
    const reason = String(rfxOut.stopReason || rfxOut.reason || 'Vestige Reflex halted the agentic loop.');
    return {
      terminationBehavior: 'terminate',
      injectSteps: [{ errorMessage: { userMessage: reason } }],
    };
  }
  if (rfxOut && rfxOut.decision === 'block') {
    const reason = String(rfxOut.reason || ctx || 'Vestige PostToolBatch blocked further blind steps.');
    return {
      terminationBehavior: 'force_continue',
      injectSteps: [{ systemMessage: { systemMessage: reason } }],
    };
  }
  if (ctx) queuePending(payload.session_id, ctx);
  return {};
}

async function stop(cfg, input) {
  const payload = toClaudePayload(input, 'Stop');
  if (!payload.last_assistant_message && payload.transcript_path) {
    const fallbackMsg = readLastAssistantFromTranscript(payload.transcript_path);
    if (fallbackMsg) payload.last_assistant_message = fallbackMsg;
  }
  const t = payload.session_id ? turnState(payload.session_id) : null;

  // Run enforcement FIRST (MissionContract -> Reflex Stop) so Stop gates never starve behind memory turn flush.
  const missionOut = nativeMissionHookRun(cfg, 'Stop', payload);
  const missionBlock = (missionOut && (missionOut.decision === 'deny' || missionOut.decision === 'block') && missionOut.reason) || '';

  let rfxBlock = '';
  if (!missionBlock) {
    const rfxOut = await reflexRun(cfg, payload, 'Stop');
    rfxBlock = (rfxOut && rfxOut.decision === 'block' && rfxOut.reason) || '';
    if (!rfxBlock && rfxOut && rfxOut._reflexFailed && t && t.s.unanchoredSourceEdits) {
      rfxBlock = 'Vestige Stop Gate [FAIL-CLOSED]: Source files were edited this turn without a verified remember(...) receipt (and Reflex timed out). Call remember(action="save", ...) before stopping.';
    }
  }
  const staleGreenBlock = (t && t.s.dirtyAfterGreenVerify === true && Number(t.s.staleGreenBlocks || 0) < 2)
    ? 'Vestige Hard Gate [STALE-GREEN]: Source file(s) were modified AFTER your last passing build/test run. Re-run verification before claiming done.'
    : '';
  const blockReason = missionBlock || staleGreenBlock || rfxBlock;

  const maxBlocks = 3;
  const stopKey = (t && t.s.promptKey) || '__turn__';
  let blockCount = 0;
  if (t && t.s.stopBlockedPromptKey === stopKey) {
    blockCount = Number(t.s.stopBlockCount || 0);
  }
  const allowStopBlock = !input.terminationReason || input.terminationReason === 'NO_TOOL_CALL';
  if (blockReason && allowStopBlock && blockCount < maxBlocks) {
    if (t) {
      t.s.stopBlockedPromptKey = stopKey;
      t.s.stopBlockCount = blockCount + 1;
      if (staleGreenBlock && !missionBlock) {
        t.s.staleGreenBlocks = Number(t.s.staleGreenBlocks || 0) + 1;
      }
      t.save(t.s);
    }
    return { decision: 'continue', reason: blockReason };
  }
  // Mark turn completed so repeated identical prompts ("continue") always trigger a fresh turn.
  if (t) {
    t.s.turnCompleted = true;
    t.save(t.s);
  }
  // Only flush pending memory/backfill queue once Stop is allowed (within remaining time budget).
  await memoryContext(cfg, payload, 'turn');
  return {};
}

async function main() {
  const raw = readStdin();
  let input = {}; try { input = JSON.parse(raw || '{}'); } catch {}
  let cfg = null;
  try { cfg = loadConfig(); } catch (e) {
    if (EVENT === 'PreToolUse') return { decision: 'deny', reason: `Vestige bridge config unreadable (${e.message}). Fail-closed.` };
    return {};
  }
  log(cfg, { raw: cfg.debug ? raw.slice(0, 1500) : undefined });
  switch (EVENT) {
    case 'PreToolUse': return preToolUse(cfg, input);
    case 'PostToolUse': return postToolUse(cfg, input);
    case 'SessionStart': return sessionStart(cfg, input);
    case 'PreInvocation': return preInvocation(cfg, input);
    case 'PostInvocation': return postInvocation(cfg, input);
    case 'Stop': return stop(cfg, input);
    default: return {};
  }
}

module.exports = {
  SENSITIVE_READ_RE,
  toClaudeTool,
  toClaudePayload,
  isGitCommitCommand,
  extractGitRepoFromCommand,
  normalizePathForReflex,
  normalizePathForSaveGate: normalizePathForReflex,
  isScratchOrArtifactEdit,
  extractMcpResponseFromTranscript,
  compactCapsule,
  compactContext,
  shouldRecallForPrompt,
  buildWorkspaceMemoryPrompt,
  readCompiledRulesSnapshot,
  buildActiveLawHeader,
  isShellBlindRead,
  isShellSourceMutation,
  readLastAssistantFromTranscript,
};
if (require.main === module) {
  const selfDeadlineMs = Math.max(5000, Number(process.env.VESTIGE_BRIDGE_DEADLINE_MS || 25000));
  const selfTimer = setTimeout(() => {
    if (EVENT === 'PreToolUse') {
      process.stdout.write(JSON.stringify({ decision: 'deny', reason: `Vestige bridge timed out after ${selfDeadlineMs}ms. Fail-closed.` }) + '\n', () => process.exit(0));
    } else {
      process.stdout.write('{}\n', () => process.exit(0));
    }
  }, selfDeadlineMs);
  if (typeof selfTimer.unref === 'function') selfTimer.unref();
  main().then(
    (out) => {
      clearTimeout(selfTimer);
      process.stdout.write(JSON.stringify(out || {}) + '\n', () => process.exit(0));
    },
    (e) => {
      clearTimeout(selfTimer);
      if (EVENT === 'PreToolUse') {
        process.stdout.write(JSON.stringify({ decision: 'deny', reason: `Vestige bridge crashed (${e && e.message}). Fail-closed.` }) + '\n', () => process.exit(0));
      } else {
        process.stdout.write('{}\n', () => process.exit(0));
      }
    }
  );
}
