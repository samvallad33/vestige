'use strict';
const fs = require('fs');
const path = require('path');
const os = require('os');
const crypto = require('crypto');
const readline = require('readline');
const { spawnSync } = require('child_process');
const { defaults } = require('./memory-triggers.cjs');
const { rpc, resolveSpawn } = require('../hooks/memory.cjs');
const VERSION = require('../package.json').version;
function spawnBinarySync(binaryPath, args, options = {}) {
  const [cmd, cmdArgs] = resolveSpawn(binaryPath, args);
  const env = options.env && process.platform === 'win32'
    ? { ...(process.env.SystemRoot ? { SystemRoot: process.env.SystemRoot } : {}), ...(process.env.COMSPEC ? { COMSPEC: process.env.COMSPEC } : {}), ...options.env }
    : options.env;
  return spawnSync(cmd, cmdArgs, { windowsHide: true, ...options, ...(env ? { env } : {}) });
}
const hash = text => crypto.createHash('sha256').update(text).digest('hex');
const json = value => JSON.stringify(value, null, 2) + '\n';
function supportedVersion(text) {
  const match = /\b(\d+)\.(\d+)\.(\d+)\b/.exec(text || '');
  if (!match) return false;
  const [major, minor] = match.slice(1).map(Number);
  return major > 6 || major === 6 && minor >= 2;
}
// Reflex hooks call the unified session action that ships in 6.2.0. An older binary would
// answer every hook with an unknown-tool error, so they register only when the
// installed server is new enough.
const REFLEX_MIN = [6, 2, 0];
function reflexReady(binaryPath, env) {
  if (!binaryPath) return false;
  let out = '';
  try { out = spawnBinarySync(binaryPath, ['--version'], { timeout: 5000, env, encoding: 'utf8' }).stdout || ''; } catch { return false; }
  const match = /\b(\d+)\.(\d+)\.(\d+)\b/.exec(out);
  if (!match) return false;
  const have = match.slice(1).map(Number);
  for (let i = 0; i < 3; i++) if (have[i] !== REFLEX_MIN[i]) return have[i] > REFLEX_MIN[i];
  return true;
}
// Claude Code calls session(action="reflex") from `mcp_tool` hooks on the agent's own MCP
// connection. SessionStart at launch fires before MCP servers connect, so it, and
// every host without `mcp_tool` hooks, goes through the command shim.
// `agent` is the subagent's id and empty for the main agent, so every Vestige
// read lands in the context of the agent that made it.
// `error` and `interrupt` let Failure Pairing classify a failed call; `file`
// names what an edit tool wrote before the fix. `stdout`, `stderr`,
// `interrupted` and `background` let a witness digest exactly what an
// allowlisted test command printed, and skip a run that was cut short or sent
// to the background.
const REFLEX_INPUT = { event: '${hook_event_name}', session: '${session_id}', tool: '${tool_name}', call: '${tool_use_id}', agent: '${agent_id}', command: '${tool_input.command}', source: '${source}',
  error: '${error}', interrupt: '${is_interrupt}', file: '${tool_input.file_path}', cwd: '${cwd}',
  summary: '${compact_summary}', trigger: '${trigger}',
  // The enforcement inputs: the directive scan reads the prompt, the Stop
  // citation check reads the final message, and the receipt checks read the
  // tool's input and response (sent as JSON text; Reflex decodes it).
  prompt: '${prompt}', last_assistant_message: '${last_assistant_message}', stop_hook_active: '${stop_hook_active}',
  tool_input: '${tool_input}', tool_response: '${tool_response}',
  stdout: '${tool_response.stdout}', stderr: '${tool_response.stderr}', interrupted: '${tool_response.interrupted}', background: '${tool_input.run_in_background}',
  host: 'claude' };
const REFLEX_EVENTS = {
  claude: [['PreToolUse', '*'], ['PostToolUse', '*'], ['PostToolUseFailure', '*'], ['UserPromptSubmit'], ['SubagentStart'], ['SubagentStop'], ['PreCompact'], ['PostCompact'], ['Stop'], ['StopFailure'], ['PostToolBatch']],
  codex: [['SessionStart'], ['UserPromptSubmit'], ['PreToolUse', '*'], ['PostToolUse', '*'], ['SubagentStart'], ['PreCompact'], ['Stop']],
  gemini: [['SessionStart'], ['BeforeAgent'], ['BeforeTool', '*'], ['AfterTool', '*'], ['PreCompress'], ['AfterAgent']],
  cursor: [['sessionStart'], ['beforeSubmitPrompt'], ['preToolUse'], ['postToolUse'], ['postToolUseFailure'], ['subagentStart'], ['preCompact'], ['stop']],
};
// Enforcement is on by default. The events that decide fail closed: Cursor's
// `stop` (failClosed) and Claude Code's one-use PermissionRequest
// (onFailure: "block" denies the request when Vestige cannot answer).
// Recall and injection events stay fail-open so a slow store never blocks
// typing. `--no-enforce` keeps the records and drops every block.
const CURSOR_FAIL_CLOSED = new Set(['preToolUse', 'stop']);
function reflexHooks(dialect, shimCommand, { enforce = true, vestigeCommand = 'vestige' } = {}) {
  const enforceSuffix = enforce ? '' : ' --no-enforce';
  const shimForEvent = (event) => `${shimCommand} --event ${event}${enforceSuffix}`;
  const shim = (event, matcher, extra = {}) => dialect === 'cursor' ? { command: shimForEvent(event), timeout: 12, failClosed: enforce && CURSOR_FAIL_CLOSED.has(event) }
    : { ...(matcher ? { matcher } : {}), hooks: [{ type: 'command', command: shimForEvent(event), timeout: dialect === 'gemini' ? 15000 : 12, ...extra }] };
  const rows = (REFLEX_EVENTS[dialect] || []).map(([event, matcher]) => [event, shim(event, matcher)]);
  if (dialect === 'claude' && enforce) rows.push(['PermissionRequest', shim('PermissionRequest', '*', { onFailure: 'block' })]);
  if (dialect === 'claude') {
    rows.push(['SessionStart', { matcher: 'startup|resume|clear|compact|fork', hooks: [{ type: 'command', command: shimForEvent('SessionStart'), timeout: 12 }] }]);
    rows.push(['SessionStart', { matcher: 'startup|resume|clear|compact|fork', hooks: [{ type: 'command', command: `${vestigeCommand} capsule --harness claude-code --event session-start`, timeout: 8 }] }]);
  }
  return rows;
}
const read = file => fs.existsSync(file) ? fs.readFileSync(file, 'utf8') : null;
function object(file) {
  const raw = read(file); let value = {}; if (raw !== null && raw.trim()) { try { value = JSON.parse(raw); } catch (e) { throw new Error(`${file} contains invalid JSON (${e.message}); nothing changed`); } }
  if (!value || typeof value !== 'object' || Array.isArray(value)) throw new Error(`${file} must contain a JSON object; nothing changed`);
  return value;
}
function executable(name, home, platform, env = process.env) {
  const suffixes = platform === 'win32' ? ['', '.exe', '.cmd', '.bat'] : [''];
  // Prefer canonical ~/.vestige/bin FIRST so stale copies in ~/.cargo/bin or ~/.local/bin
  // never silently downgrade a newer Vestige installation.
  const dirs = [
    path.join(home, '.vestige', 'bin'),
    ...(env.PATH || '').split(platform === 'win32' ? ';' : ':'),
    path.join(home, '.local', 'bin'),
    path.join(home, '.cargo', 'bin'),
  ];
  for (const dir of dirs.filter(Boolean)) for (const suffix of suffixes) {
    const file = path.resolve(dir, name + suffix);
    try { fs.accessSync(file, platform === 'win32' ? fs.constants.F_OK : fs.constants.X_OK); if (fs.statSync(file).isFile()) return file; } catch {}
  }
  return null;
}
function binary(home, platform, env) {
  if (env.VESTIGE_MCP_PATH) return fs.existsSync(env.VESTIGE_MCP_PATH) ? path.resolve(env.VESTIGE_MCP_PATH) : null;
  const suffixes = platform === 'win32' ? ['', '.exe', '.cmd', '.bat'] : [''];
  const dirs = [
    path.join(home, '.vestige', 'bin'),
    ...(env.PATH || '').split(platform === 'win32' ? ';' : ':'),
    path.join(home, '.local', 'bin'),
    path.join(home, '.cargo', 'bin'),
  ];
  const seen = new Set();
  const candidates = [];
  for (const dir of dirs.filter(Boolean)) for (const suffix of suffixes) {
    const file = path.resolve(dir, 'vestige-mcp' + suffix);
    const key = platform === 'win32' ? file.toLowerCase() : file;
    if (seen.has(key)) continue;
    seen.add(key);
    try {
      fs.accessSync(file, platform === 'win32' ? fs.constants.F_OK : fs.constants.X_OK);
      if (!fs.statSync(file).isFile()) continue;
      const verOut = spawnBinarySync(file, ['--version'], { encoding: 'utf8', timeout: 1500 });
      const m = /(\d+)\.(\d+)\.(\d+)/.exec(String((verOut && verOut.stdout) || ''));
      const semver = m ? [Number(m[1]), Number(m[2]), Number(m[3])] : [0, 0, 0];
      candidates.push({ file, semver });
    } catch {}
  }
  if (!candidates.length) return null;
  candidates.sort((a, b) => (b.semver[0] - a.semver[0]) || (b.semver[1] - a.semver[1]) || (b.semver[2] - a.semver[2]));
  return candidates[0].file;
}
// No shell interpolation of paths. POSIX apostrophes are escaped; Windows gets
// double-quoted argv atoms and refuses shell expansion metacharacters in paths.
function quote(text, platform) {
  if (platform === 'win32') {
    if (/["%\r\n]/.test(text)) throw new Error('Windows hook paths must not contain quotes, percent signs, or newlines');
    return `"${text}"`;
  }
  return `'${text.replace(/'/g, `'"'"'`)}'`;
}
function quotePowerShell(text) {
  if (/[\r\n]/.test(text)) throw new Error('Windows PowerShell hook paths must not contain newlines');
  return `'${String(text).replace(/'/g, "''")}'`;
}
function defaultPlatformDataDir(home, platform, env = process.env) {
  if (env && env.VESTIGE_DATA_DIR && String(env.VESTIGE_DATA_DIR).trim()) {
    return String(env.VESTIGE_DATA_DIR).trim().replace(/^~(?=$|[\\/])/, home);
  }
  let primary;
  if (platform === 'win32') {
    const roaming = (env && env.APPDATA) || path.join(home, 'AppData', 'Roaming');
    primary = path.join(roaming, 'vestige', 'core', 'data');
  } else if (platform === 'darwin') {
    primary = path.join(home, 'Library', 'Application Support', 'com.vestige.core');
  } else {
    const xdg = (env && env.XDG_DATA_HOME) || path.join(home, '.local', 'share');
    primary = path.join(xdg, 'vestige');
  }
  const legacy = path.join(home, '.vestige', 'store');
  if (!fs.existsSync(primary) && fs.existsSync(legacy)) return legacy;
  return primary;
}
function catalog(home, platform, env = process.env) {
  const roaming = env.APPDATA || path.join(home, 'AppData', 'Roaming');
  const support = platform === 'darwin' ? path.join(home, 'Library', 'Application Support') : platform === 'win32' ? roaming : path.join(env.XDG_CONFIG_HOME || path.join(home, '.config'));
  const xdgConfig = env.XDG_CONFIG_HOME || path.join(home, '.config');
  const copilotHome = env.COPILOT_HOME || path.join(home, '.copilot');
  const entries = [
    ['claude', 'Claude Code', '.claude', path.join(home, '.claude.json'), ['mcpServers'], path.join(home, '.claude', 'settings.json'), 'claude'],
    ['codex', 'Codex', '.codex', path.join(home, '.codex', 'config.toml'), null, path.join(home, '.codex', 'hooks.json'), 'codex'],
    ['gemini', 'Gemini CLI', '.gemini', path.join(home, '.gemini', 'settings.json'), ['mcpServers'], path.join(home, '.gemini', 'settings.json'), 'gemini'],
    ['cursor', 'Cursor', '.cursor', path.join(home, '.cursor', 'mcp.json'), ['mcpServers'], path.join(home, '.cursor', 'hooks.json'), 'cursor'],
    ['claude-desktop', 'Claude Desktop', null, path.join(support, 'Claude', 'claude_desktop_config.json'), ['mcpServers']],
    ['code', 'VS Code', null, path.join(support, 'Code', 'User', 'mcp.json'), ['servers']],
    ['copilot', 'GitHub Copilot CLI', '.copilot', path.join(copilotHome, 'mcp-config.json'), ['mcpServers'], path.join(copilotHome, 'hooks', 'vestige.json'), 'copilot'],
    ['opencode', 'OpenCode', '.config/opencode', path.join(xdgConfig, 'opencode', 'opencode.json'), ['mcp'], path.join(xdgConfig, 'opencode', 'plugins', 'vestige', 'index.js'), 'opencode'],
    ['windsurf', 'Windsurf', '.codeium/windsurf', path.join(home, '.codeium', 'windsurf', 'mcp_config.json'), ['mcpServers'], path.join(home, '.codeium', 'windsurf', 'hooks.json'), 'windsurf'],
    ['junie', 'JetBrains Junie', '.junie', path.join(home, '.junie', 'mcp', 'mcp.json'), ['mcpServers']],
    ['zed', 'Zed', '.config/zed', path.join(xdgConfig, 'zed', 'settings.json'), ['context_servers'], path.join(xdgConfig, 'zed', 'hooks.json'), 'zed'],
    ['kiro', 'Kiro', '.kiro', path.join(home, '.kiro', 'settings', 'mcp.json'), ['mcpServers'], path.join(home, '.kiro', 'hooks', 'vestige.json'), 'kiro'],
    ['antigravity', 'Antigravity', '.gemini/config', fs.existsSync(path.join(home,'.gemini','antigravity','mcp_config.json')) ? path.join(home,'.gemini','antigravity','mcp_config.json') : path.join(home, '.gemini', 'config', 'mcp_config.json'), ['mcpServers']],
    ['factory-droid', 'Factory Droid', '.factory', path.join(home, '.factory', 'mcp.json'), ['mcpServers'], path.join(home, '.factory', 'hooks.json'), 'factory-droid'],
    ['devin', 'Devin CLI', '.config/devin', path.join(xdgConfig, 'devin', 'config.json'), ['mcpServers'], path.join(xdgConfig, 'devin', 'hooks.v1.json'), 'devin'],
    ['cline', 'Cline', '.cline', path.join(home, '.cline', 'data', 'settings', 'cline_mcp_settings.json'), ['mcpServers'], path.join(home, '.cline', 'hooks', 'PreToolUse'), 'cline'],
    ['roo-code', 'Roo Code', '.roo', path.join(home, '.roo', 'mcp.json'), ['mcpServers'], path.join(home, '.roo', 'hooks.json'), 'roo-code'],
    ['kilo-code', 'Kilo Code', '.kilocode', path.join(home, '.kilocode', 'mcp.json'), ['mcpServers'], path.join(home, '.kilocode', 'hooks.json'), 'kilo-code'],
    ['goose', 'Block Goose', '.config/goose', path.join(xdgConfig, 'goose', 'config.json'), ['mcpServers'], path.join(xdgConfig, 'goose', 'hooks.json'), 'goose'],
    ['crush', 'Charm Crush', '.config/crush', path.join(xdgConfig, 'crush', 'crush.json'), ['mcp'], path.join(xdgConfig, 'crush', 'crush.json'), 'crush'],
    ['openhands', 'OpenHands', '.openhands', path.join(home, '.openhands', 'settings.json'), ['mcpServers'], path.join(home, '.openhands', 'hooks.json'), 'openhands'],
    ['amazon-q', 'Amazon Q CLI', '.aws/amazonq', path.join(home, '.aws', 'amazonq', 'mcp.json'), ['mcpServers'], path.join(home, '.aws', 'amazonq', 'cli-agents', 'q_cli_default.json'), 'amazon-q'],
    ['continue', 'Continue', '.continue', path.join(home, '.continue', 'mcp.json'), ['mcpServers'], path.join(home, '.continue', 'hooks.json'), 'continue'],
    ['amp', 'Sourcegraph Amp', '.config/amp', path.join(xdgConfig, 'amp', 'settings.json'), ['mcpServers'], path.join(xdgConfig, 'amp', 'hooks.json'), 'amp'],
  ];
  if (platform === 'darwin') entries.push(['xcode','Xcode', 'Library/Developer/Xcode', path.join(home,'Library','Developer','Xcode','CodingAssistant','ClaudeAgentConfig','.claude'), ['projects','*','mcpServers']]);
  return entries.map(([id, name, marker, file, keys, hookFile, dialect]) => ({ id, name, file, keys, hookFile, dialect,
    detected: fs.existsSync(file) || Boolean(marker && fs.existsSync(path.join(home, marker))) || Boolean(executable(id, home, platform, env)),
    coverage: id === 'antigravity'
      ? 'SessionStart, PreInvocation, PreToolUse, PostToolUse, PostInvocation, Stop + Reflex + fail-closed bridge'
      : dialect === 'cursor' ? 'session context, prompt capture/recall, post-tool context, turn save, precompact, end; prompt injection awaits a tool result'
      : BRIDGE_DIALECT_EVENTS[dialect] ? 'full lifecycle hooks via vestige-bridge.cjs (recall, call coach, reflex, guard, stop)'
      : dialect ? 'session, prompt, turn, precompact, end (client trust/restart required)'
      : 'MCP tools; lifecycle hooks unavailable in this adapter' }));
}
const EVENTS = {
  claude: { SessionStart: 'session', UserPromptSubmit: 'prompt', Stop: 'turn', PreCompact: 'compact', SessionEnd: 'end' },
  codex: { SessionStart: 'session', UserPromptSubmit: 'prompt', Stop: 'turn', PreCompact: 'compact', SessionEnd: 'end' },
  gemini: { SessionStart: 'session', BeforeAgent: 'prompt', AfterAgent: 'turn', PreCompress: 'compact', SessionEnd: 'end' },
  cursor: { sessionStart: 'session', beforeSubmitPrompt: 'prompt', afterAgentResponse: 'turn', preCompact: 'compact', sessionEnd: 'end', postToolUse: 'tool' },
};
const BRIDGE_DIALECT_EVENTS = {
  copilot: { schema: 'copilot', events: ['sessionStart', 'userPromptSubmitted', 'preToolUse', 'postToolUse', 'errorOccurred', 'preCompact', 'subagentStart', 'subagentStop', 'agentStop', 'sessionEnd'] },
  windsurf: { schema: 'windsurf', events: ['pre_user_prompt', 'pre_read_code', 'pre_write_code', 'pre_run_command', 'pre_mcp_tool_use', 'post_write_code', 'post_run_command', 'post_mcp_tool_use', 'post_cascade_response'] },
  'factory-droid': { schema: 'claude', events: ['SessionStart', 'UserPromptSubmit', 'PreToolUse', 'PostToolUse', 'PreCompact', 'Stop'] },
  devin: { schema: 'claude', events: ['SessionStart', 'UserPromptSubmit', 'PreToolUse', 'PostToolUse', 'PreCompact', 'Stop'] },
  openhands: { schema: 'claude', events: ['SessionStart', 'UserPromptSubmit', 'PreToolUse', 'PostToolUse', 'Stop'] },
  goose: { schema: 'claude', events: ['SessionStart', 'UserPromptSubmit', 'PreToolUse', 'PostToolUse', 'Stop'] },
  'roo-code': { schema: 'cursor', events: ['sessionStart', 'beforeSubmitPrompt', 'preToolUse', 'postToolUse', 'preCompact', 'stop'] },
  'kilo-code': { schema: 'cursor', events: ['sessionStart', 'beforeSubmitPrompt', 'preToolUse', 'postToolUse', 'stop'] },
  continue: { schema: 'cursor', events: ['sessionStart', 'beforeSubmitPrompt', 'preToolUse', 'postToolUse', 'stop'] },
  zed: { schema: 'cursor', events: ['sessionStart', 'preToolUse', 'postToolUse', 'stop'] },
  amp: { schema: 'cursor', events: ['sessionStart', 'beforeSubmitPrompt', 'preToolUse', 'postToolUse', 'stop'] },
  kiro: { schema: 'kiro', events: ['UserPromptSubmit', 'PreToolUse', 'PostToolUse', 'PostFileSave', 'SessionEnd'] },
  crush: { schema: 'crush', events: ['PreToolUse', 'PostToolUse'] },
  'amazon-q': { schema: 'amazon-q', events: ['agentSpawn', 'userPromptSubmit', 'preToolUse', 'postToolUse', 'stop'] },
};
function nativeGuardRegistered(value, gate, dialect) {
  // Recognize native Rust `vestige gate hook --source <dialect>` as well as legacy Python argv.
  const words = text => (text.match(/"[^"]*"|'[^']*'|[^\s]+/g) || []).map(s => s.replace(/^(['"])(.*)\1$/, '$2'));
  return (value || []).some(group => {
    if (group.matcher && !['*', '.*'].includes(group.matcher)) return false;
    return (group.hooks || [group]).some(handler => {
      if (typeof handler.command !== 'string') return false;
      let argv = words(handler.command);
      if (/(?:^vestige(?:-hook)?(?:\.exe)?$)/i.test(path.basename(argv[0] || '')) &&
          (JSON.stringify(argv.slice(1)) === JSON.stringify(['gate', 'hook', '--source', dialect]) ||
           JSON.stringify(argv.slice(1)) === JSON.stringify(['gate', '--source', dialect]))) {
        return true;
      }
      if (argv[0] === '[') {
        if (JSON.stringify(argv.slice(0, 6)) !== JSON.stringify(['[','-f',gate,']','&&','python3'])) return false;
        argv = argv.slice(5);
      }
      if (!/^python(?:3(?:\.\d+)?)?(?:\.exe)?$/i.test(path.basename(argv[0] || ''))) return false;
      argv = argv.slice(1); if (argv[0] === '-I') argv = argv.slice(1);
      if (argv[0] === '-c' && argv.length === 2) {
        const code = /^import os,runpy,sys;g=('(?:\\.|[^'\\])*'|"(?:\\.|[^"\\])*");sys.argv=\[g,'hook','--source','claude'\];os.path.isfile\(g\) and runpy.run_path\(g,run_name='__main__'\)$/.exec(argv[1]);
        return dialect === 'claude' && Boolean(code) && code[1].slice(1,-1).replace(/\\(['"\\])/g,'$1') === gate.replace(/\\/g,'/');
      }
      return JSON.stringify(argv) === JSON.stringify([gate,'hook','--source',dialect]);
    });
  });
}
// Zed and VS Code allow comments and trailing commas in their JSON. Strings are left alone.
function withoutComments(text) {
  let out = ''; let inString = false; let escaped = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i]; const n = text[i + 1];
    if (inString) { out += c; if (escaped) escaped = false; else if (c === '\\') escaped = true; else if (c === '"') inString = false; continue; }
    if (c === '"') { inString = true; out += c; continue; }
    if (c === '/' && n === '/') { while (i < text.length && text[i] !== '\n') i++; out += '\n'; continue; }
    if (c === '/' && n === '*') { i += 2; while (i < text.length && !(text[i] === '*' && text[i + 1] === '/')) i++; i++; continue; }
    out += c;
  }
  return out.replace(/,\s*([}\]])/g, '$1');
}
// A config with comments is never rewritten, because rewriting would drop the owner's comments;
// its client is set aside to be added by hand (#515). A config that does not parse even without
// its comments still refuses setup before any change, as it always has.
function commented(file) {
  let raw; try { raw = read(file); } catch { return false; }
  if (raw === null || !raw.trim()) return false;
  try { JSON.parse(raw); return false; } catch {}
  try { JSON.parse(withoutComments(raw)); return true; } catch { return false; }
}
function plan({ home = os.homedir(), bin, platform = os.platform(), env = process.env, guard = false, clients, node = process.execPath, enforce = true } = {}) {
  const found = env.VESTIGE_MCP_PATH
    ? binary(home, platform, env)
    : (bin ? (fs.existsSync(bin) ? path.resolve(bin) : null) : binary(home, platform, env));
  const handAdd = [];
  const detected = catalog(home, platform, env).filter(c => c.detected && (!clients || clients.includes(c.id))).filter(c => {
    const kept = [c.id === 'codex' ? null : c.file, ['opencode', 'cline'].includes(c.id) ? null : c.hookFile].filter(Boolean).find(commented);
    if (kept) handAdd.push({ id: c.id, name: c.name, file: kept, keys: c.keys });
    return !kept;
  });
  const base = path.join(home, '.vestige', 'memory'); const manifestFile = path.join(base, 'manifest.json');
  if (!found) return { missing: true, detected, handAdd, changes: [], home, base, manifestFile };
  const previous = fs.existsSync(manifestFile) ? object(manifestFile) : { files: [] };
  const reflex = reflexReady(found, env);
  if (!reflex) return { unsupported: true, detected, handAdd, changes: [], home, base, manifestFile, binary: found, previous };
  const changes = new Map();
  const change = (file, description) => {
    if (!changes.has(file)) {
      let st = null;
      try { st = fs.lstatSync(file); } catch {}
      if (st && st.isSymbolicLink()) throw new Error(`Review symlink before setup: ${file}`);
      let curDir = path.dirname(path.resolve(file));
      const rootDir = path.parse(curDir).root;
      const stopDir = path.resolve(home);
      while (curDir && curDir !== rootDir && curDir !== stopDir && curDir.startsWith(stopDir)) {
        let dst = null;
        try { dst = fs.lstatSync(curDir); } catch {}
        if (dst && dst.isSymbolicLink()) throw new Error(`Review symlink parent directory before setup: ${curDir}`);
        const nextDir = path.dirname(curDir);
        if (nextDir === curDir) break;
        curDir = nextDir;
      }
      const before = read(file); changes.set(file, { file, before, after: before, description, patches: [] });
    }
    return changes.get(file);
  };
  const add = (file, keys, value, description, append = false) => {
    const row = change(file, description); const value_ = row.after === null || !row.after.trim() ? {} : JSON.parse(row.after);
    let cursor = value_;
    for (const key of keys.slice(0, -1)) {
      if (cursor[key] === undefined) cursor[key] = {};
      if (!cursor[key] || typeof cursor[key] !== 'object' || Array.isArray(cursor[key])) throw new Error(`Review ${file}: ${key} is not an object`);
      cursor = cursor[key];
    }
    const key = keys.at(-1);
    if (append) {
      if (cursor[key] === undefined) cursor[key] = [];
      if (!Array.isArray(cursor[key])) throw new Error(`Review ${file}: ${key} is not an array`);
      if (!cursor[key].some(v => JSON.stringify(v) === JSON.stringify(value))) { cursor[key].push(value); row.patches.push({ keys, value, append: true }); }
    } else if (cursor[key] === undefined) { cursor[key] = value; row.patches.push({ keys, value }); }
    row.after = json(value_);
  };
  const migrateReflex = (file, shimCommand) => {
    const row = change(file, 'upgrade Vestige Reflex to control-plane command shim');
    const value = row.after === null || !row.after.trim() ? {} : JSON.parse(row.after);
    const enforceSuffix = enforce ? '' : ' --no-enforce';
    for (const [event, groups] of Object.entries(value.hooks || {})) {
      if (!Array.isArray(groups)) continue;
      value.hooks[event] = groups.map(group => {
        if (!Array.isArray(group?.hooks)) return group;
        let changed = false;
        const hooks = group.hooks.map(handler => {
          if (handler.type !== 'mcp_tool' || handler.server !== 'vestige' || !['reflex', 'session'].includes(handler.tool)) return handler;
          changed = true;
          const extra = handler.onFailure ? { onFailure: handler.onFailure } : {};
          return { type: 'command', command: `${shimCommand} --event ${event}${enforceSuffix}`, timeout: 12, ...extra };
        });
        if (!changed) return group;
        const next = { ...group, hooks };
        row.patches.push({ keys: ['hooks', event], value: next, previous: group, replace: true });
        return next;
      });
    }
    row.after = json(value);
  };
  for (const client of detected) {
    if (client.id === 'antigravity') {
      // Antigravity mounts MCP via ~/.gemini/config/plugins/vestige/mcp_config.json with
      // explicit --data-dir; never write a duplicate args:[] server to ~/.gemini/config/mcp_config.json.
    } else if (client.id === 'codex') {
      const row = change(client.file, 'append MCP connection');
      if (!/(?:^|\n)\s*\[mcp_servers\.vestige(?:\]|\.)/.test(row.before || '')) {
        if (/(?:^|\n)\s*mcp_servers\s*=/.test(row.before || '')) throw new Error('Inline Codex MCP config requires manual merge');
        const block = `\n[mcp_servers.vestige]\ncommand = ${JSON.stringify(found)}\nargs = []\n`;
        row.after = (row.before || '') + block; row.block = block;
      }
    } else {
      const entry = client.id === 'opencode' ? { type: 'local', command: [found], enabled: true } :
        ['code','xcode'].includes(client.id) ? { type:'stdio', command:found, args:[] } : { command: found, args: [] };
      add(client.file, [...client.keys, 'vestige'], entry, 'merge MCP connection');
    }
    if (client.hookFile) {
      const bridgeSpec = BRIDGE_DIALECT_EVENTS[client.dialect];
      if (EVENTS[client.dialect]) {
        const clientShimCommand = [node, path.join(base, 'hooks', 'reflex.cjs'), '--config', path.join(base, 'config.json'), '--client', client.dialect].map(p => quote(p, platform)).join(' ');
        migrateReflex(client.hookFile, clientShimCommand);
        if (client.dialect === 'cursor') add(client.hookFile, ['version'], 1, 'merge memory hooks');
        for (const [eventName, event] of Object.entries(EVENTS[client.dialect])) {
          const command = [node, path.join(base, 'hooks', 'memory.cjs'), '--config', path.join(base, 'config.json'), '--client', client.dialect, '--event', event].map(p => quote(p, platform)).join(' ');
          const timeout = client.dialect === 'gemini' ? 15000 : 10;
          const handler = { type: 'command', command, timeout };
          const entry = client.dialect === 'cursor' ? { command, timeout: 10, failClosed: false } : { hooks: [handler] };
          add(client.hookFile, ['hooks', eventName], entry, 'merge memory hooks alongside existing hooks', true);
        }
        if (reflex) {
          const shimCommand = [node, path.join(base, 'hooks', 'reflex.cjs'), '--config', path.join(base, 'config.json'), '--client', client.dialect].map(p => quote(p, platform)).join(' ');
          const siblingVestige = path.join(path.dirname(found), platform === 'win32' ? 'vestige.exe' : 'vestige');
          const vestigeCommand = fs.existsSync(siblingVestige) ? quote(siblingVestige, platform) : 'vestige';
          for (const [eventName, entry] of reflexHooks(client.dialect, shimCommand, { enforce, vestigeCommand })) add(client.hookFile, ['hooks', eventName], entry, 'merge reflex hooks: every hook firing reaches Vestige', true);
        }
      } else if (bridgeSpec) {
        const bridgeScript = path.join(base, 'hooks', 'vestige-bridge.cjs');
        const bridgeCfg = path.join(base, 'bridge.json');
        const bridgeEnfArgs = enforce ? [] : ['--no-enforce'];
        const mkCmd = ev => [node, bridgeScript, '--runtime', client.id, '--event', ev, '--config', bridgeCfg, ...bridgeEnfArgs].map(p => quote(p, platform)).join(' ');
        const mkPsCmd = ev => `& ${[node, bridgeScript, '--runtime', client.id, '--event', ev, '--config', bridgeCfg, ...bridgeEnfArgs].map(quotePowerShell).join(' ')}`;
        if (bridgeSpec.schema === 'copilot' || bridgeSpec.schema === 'cursor') {
          add(client.hookFile, ['version'], 1, `configure ${client.name} Vestige hooks`);
        } else if (bridgeSpec.schema === 'crush') {
          add(client.hookFile, ['$schema'], 'https://charm.land/crush.json', `configure ${client.name} schema`);
        } else if (bridgeSpec.schema === 'kiro') {
          add(client.hookFile, ['version'], 'v1', `configure ${client.name} hooks version`);
        } else if (bridgeSpec.schema === 'amazon-q') {
          add(client.hookFile, ['name'], 'q_cli_default', `configure ${client.name} agent`);
        }
        for (const ev of bridgeSpec.events) {
          const command = mkCmd(ev);
          if (bridgeSpec.schema === 'copilot') {
            add(client.hookFile, ['hooks', ev], { type: 'command', ...(platform === 'win32' ? { powershell: mkPsCmd(ev) } : { bash: command }), timeoutSec: 15 }, `merge ${client.name} Vestige hooks`, true);
          } else if (bridgeSpec.schema === 'cursor') {
            const fc = enforce && ['preToolUse', 'stop'].includes(ev);
            add(client.hookFile, ['hooks', ev], { command, timeout: 12, failClosed: fc, ...(['preToolUse', 'postToolUse'].includes(ev) ? { matcher: '.*' } : {}) }, `merge ${client.name} Vestige hooks`, true);
          } else if (bridgeSpec.schema === 'windsurf') {
            add(client.hookFile, ['hooks', ev], { command, show_output: ev === 'pre_user_prompt' }, `merge ${client.name} Vestige hooks`, true);
          } else if (bridgeSpec.schema === 'crush') {
            add(client.hookFile, ['hooks', ev], { name: `vestige-${ev.toLowerCase()}`, matcher: '.*', command, timeout: 12 }, `merge ${client.name} Vestige hooks`, true);
          } else if (bridgeSpec.schema === 'kiro') {
            add(client.hookFile, ['hooks'], { name: `vestige-${ev.toLowerCase()}`, trigger: ev, ...(['PreToolUse', 'PostToolUse', 'PostFileSave'].includes(ev) ? { matcher: '.*' } : {}), action: { type: 'command', command } }, `merge ${client.name} Vestige hooks`, true);
          } else if (bridgeSpec.schema === 'amazon-q') {
            add(client.hookFile, ['hooks', ev], { ...(['preToolUse', 'postToolUse'].includes(ev) ? { matcher: '*' } : {}), command, timeout_ms: 12000 }, `merge ${client.name} Vestige hooks`, true);
          } else {
            add(client.hookFile, ['hooks', ev], { ...(['PreToolUse', 'PostToolUse'].includes(ev) ? { matcher: '.*' } : {}), hooks: [{ type: 'command', command, timeout: 15 }] }, `merge ${client.name} Vestige hooks`, true);
          }
        }
      } else if (client.id === 'opencode') {
        const bundledOpenCode = path.resolve(__dirname, '..', 'hooks', 'runtimes', 'opencode');
        const pluginSrcDir = fs.existsSync(bundledOpenCode)
          ? bundledOpenCode
          : path.resolve(__dirname, '..', '..', '..', 'hooks', 'runtimes', 'opencode');
        const pluginDstDir = path.dirname(client.hookFile);
        for (const fName of ['index.js', 'package.json']) {
          const srcPath = path.join(pluginSrcDir, fName);
          if (fs.existsSync(srcPath)) {
            const rPlugin = change(path.join(pluginDstDir, fName), `install OpenCode Vestige plugin ${fName}`);
            rPlugin.after = fs.readFileSync(srcPath, 'utf8');
            rPlugin.directWrite = true;
          }
        }
      } else if (client.id === 'cline') {
        const bundledCline = path.resolve(__dirname, '..', 'hooks', 'runtimes', 'cline');
        const clineSrcDir = fs.existsSync(bundledCline)
          ? bundledCline
          : path.resolve(__dirname, '..', '..', '..', 'hooks', 'runtimes', 'cline');
        const clineDstDir = path.dirname(client.hookFile);
        for (const ev of ['TaskStart', 'UserPromptSubmit', 'PreToolUse', 'PostToolUse', 'PreCompact', 'TaskComplete']) {
          const srcPath = path.join(clineSrcDir, ev);
          if (fs.existsSync(srcPath)) {
            const rCline = change(path.join(clineDstDir, ev), `install Cline ${ev} hook`);
            rCline.after = fs.readFileSync(srcPath, 'utf8');
            rCline.directWrite = true;
            rCline.executable = true;
          }
        }
      }
    }
  }
  for (const [relative, source] of [ ['hooks/memory.cjs', '../hooks/memory.cjs'], ['hooks/reflex.cjs', '../hooks/reflex.cjs'], ['hooks/hard-gates.cjs', '../hooks/hard-gates.cjs'], ['hooks/agy-bridge.cjs', '../hooks/agy-bridge.cjs'], ['hooks/vestige-bridge.cjs', '../hooks/vestige-bridge.cjs'], ['lib/memory-triggers.cjs', './memory-triggers.cjs'] ]) {
    const srcAbs = path.resolve(__dirname, source);
    if (fs.existsSync(srcAbs)) {
      const row = change(path.join(base, relative), 'install bounded memory hook'); row.after = fs.readFileSync(srcAbs, 'utf8');
    }
  }
  const mergeDefaultTriggers = (existingRaw) => {
    try {
      const parsed = JSON.parse(existingRaw || '{}');
      const merged = { ...defaults, ...parsed };
      for (const [k, v] of Object.entries(defaults)) {
        if (!Array.isArray(merged[k]) || merged[k].length === 0) merged[k] = v;
      }
      return json(merged);
    } catch {
      return json(defaults);
    }
  };
  const triggers = change(path.join(base, 'triggers.json'), 'user-editable recall trigger phrases');
  triggers.after = triggers.before === null ? json(defaults) : mergeDefaultTriggers(triggers.before);
  const config = change(path.join(base, 'config.json'), 'local memory connection');
  let configValue = {}; if (config.before !== null && config.before.trim()) { try { configValue = JSON.parse(config.before); } catch { configValue = {}; } }
  config.after = json({ ...configValue, version: VERSION, binary: found, triggers: triggers.file, enforce, deadlineMs: Math.max(Number(configValue.deadlineMs || 0), 12000) });
  const sharedBridgeCfg = change(path.join(base, 'bridge.json'), 'shared multi-runtime hook bridge configuration');
  let prevBridgeCfg = {}; if (sharedBridgeCfg.before !== null && sharedBridgeCfg.before.trim()) { try { prevBridgeCfg = JSON.parse(sharedBridgeCfg.before); } catch { prevBridgeCfg = {}; } }
  const siblingVestigeBin = path.join(path.dirname(found), platform === 'win32' ? 'vestige.exe' : 'vestige');
  const resolvedVestigeBin = fs.existsSync(siblingVestigeBin)
    ? siblingVestigeBin
    : (executable('vestige', home, platform, env) || siblingVestigeBin);
  const siblingHookBin = path.join(path.dirname(found), platform === 'win32' ? 'vestige-hook.exe' : 'vestige-hook');
  const resolvedHookBin = fs.existsSync(siblingHookBin)
    ? siblingHookBin
    : (executable('vestige-hook', home, platform, env) || '');
  sharedBridgeCfg.after = json({
    ...prevBridgeCfg,
    gate: guard ? 'native' : (prevBridgeCfg.gate || ''),
    requireGate: Boolean(guard || prevBridgeCfg.requireGate),
    vestigeBin: resolvedVestigeBin,
    ...(resolvedHookBin ? { hookBin: resolvedHookBin } : {}),
    dataDir: (env && env.VESTIGE_DATA_DIR) || prevBridgeCfg.dataDir || defaultPlatformDataDir(home, platform, env),
    memoryConfig: config.file,
    hooksDir: path.join(base, 'hooks'),
    memoryDeadlineMs: prevBridgeCfg.memoryDeadlineMs || 12000,
    reflexDeadlineMs: prevBridgeCfg.reflexDeadlineMs || 10000,
  });
  if (guard) {
    const legacyGate = path.join(home, '.operator', 'gate', 'operator-gate.py');
    const mode = change(path.join(home, '.operator', 'mode'), 'start native Rust guard in enforce mode');
    if (mode.before === null) mode.after = 'enforce\n';
    // Native Rust `vestige-hook` / `vestige gate` replaces Python operator-gate.py with <10ms evaluation
    // and O(1) SHA-256 day-file receipts compatible with precedent(query="stops").
    const guardBase = path.join(home, '.operator', 'state', 'vestige-memory');
    const authority = change(path.join(guardBase, 'config.json'), 'install protected native Rust guard routing');
    authority.after = json({ vestigeBin: resolvedVestigeBin, ...(resolvedHookBin ? { hookBin: resolvedHookBin } : {}), gate: 'native' });
    const adapter = change(path.join(guardBase, 'guard.cjs'), 'install protected fail-closed host adapter');
    adapter.after = fs.readFileSync(path.join(__dirname, '..', 'hooks', 'guard.cjs'), 'utf8');
    for (const client of detected.filter(c => c.hookFile && EVENTS[c.dialect])) {
      const event = client.dialect === 'cursor' ? 'preToolUse' : client.dialect === 'gemini' ? 'BeforeTool' : 'PreToolUse';
      const current = change(client.hookFile, 'merge optional pre-tool guard');
      if (nativeGuardRegistered(JSON.parse(current.after || '{}').hooks?.[event], legacyGate, client.dialect)) continue;
      const command = [node, adapter.file, '--config', authority.file, '--client', client.dialect].map(p => quote(p, platform)).join(' ');
      const entry = client.dialect === 'cursor' ? { command, timeout: 12, failClosed: true } : { matcher: '*', hooks: [{ type: 'command', command, timeout: 12 }] };
      add(client.hookFile, ['hooks', event], entry, 'merge optional pre-tool guard', true);
    }
  }
  const keepRow = r => r.after !== r.before && (r.patches.length || r.block || r.directWrite || !detected.some(c => c.file === r.file || c.hookFile === r.file));
  const rows = [...changes.values()].filter(keepRow);
  // Universal Antigravity plugin bridge wiring: installs 6 lifecycle hooks
  // (SessionStart, PreInvocation, PreToolUse, PostToolUse, PostInvocation, Stop)
  // routed through agy-bridge.cjs -> Operator + native Rust Reflex + memory_packet.
  const agyDetected = detected.find(c => c.id === 'antigravity');
  if (agyDetected) {
    const agyRoot = path.join(home, '.gemini', 'config', 'plugins', 'vestige');
    const agyBridge = path.join(agyRoot, 'bridge');
    const agyDataDir = (env && env.VESTIGE_DATA_DIR) || defaultPlatformDataDir(home, platform, env);
    const agyTriggers = path.join(home, '.vestige', 'antigravity', 'triggers.json');
    const gatePath = guard ? 'native' : '';
    const setRaw = (filePath, contents, description) => {
      const row = change(filePath, description);
      row.after = contents;
    };
    const agyHooksSrc = path.join(__dirname, '..', 'hooks', 'agy-hooks.json');
    const agyBridgeSrc = path.join(__dirname, '..', 'hooks', 'agy-bridge.cjs');
    const agyPluginAssets = path.join(__dirname, '..', 'hooks', 'agy-plugin');
    if (fs.existsSync(agyHooksSrc) && fs.existsSync(agyBridgeSrc)) {
      const agyPluginJson = path.join(agyRoot, 'plugin.json');
      setRaw(agyPluginJson, json({
        name: 'vestige',
        version: VERSION,
        description: 'Deterministic local memory, causal proof, and fail-closed safety nervous system for Antigravity.',
        author: 'Vestige',
        homepage: 'https://github.com/samvallad33/vestige',
        repository: 'https://github.com/samvallad33/vestige',
        logo: 'assets/logo.svg',
        suggestedPrompts: [
          'Check Vestige nervous system health and active repo invariants',
          'Walk the causal history of the latest failing test or commit',
        ],
      }), 'register Antigravity plugin manifest');
      setRaw(path.join(agyRoot, 'hooks.json'), fs.readFileSync(agyHooksSrc, 'utf8'), 'install Antigravity 6-event lifecycle hooks');
      setRaw(path.join(agyRoot, 'mcp_config.json'), json({
        mcpServers: {
          vestige: {
            command: found,
            args: ['--data-dir', agyDataDir],
          },
        },
      }), 'install Antigravity plugin MCP server config');
      for (const relAsset of ['rules/AGENTS.md', 'skills/vestige-protocol/SKILL.md', 'assets/logo.svg']) {
        const assetSrc = path.join(agyPluginAssets, relAsset);
        if (fs.existsSync(assetSrc)) {
          setRaw(path.join(agyRoot, relAsset), fs.readFileSync(assetSrc, 'utf8'), `install Antigravity plugin ${relAsset}`);
        }
      }
      setRaw(path.join(agyBridge, 'agy-bridge.cjs'), fs.readFileSync(agyBridgeSrc, 'utf8'), 'install Antigravity Reflex/Operator bridge');
      for (const [rel, src] of [
        ['hooks/memory.cjs', '../hooks/memory.cjs'],
        ['hooks/reflex.cjs', '../hooks/reflex.cjs'],
        ['hooks/hard-gates.cjs', '../hooks/hard-gates.cjs'],
        ['lib/memory-triggers.cjs', './memory-triggers.cjs'],
      ]) {
        setRaw(path.join(agyBridge, rel), fs.readFileSync(path.resolve(__dirname, src), 'utf8'), `install Antigravity runtime ${rel}`);
      }
      const agyTriggersRow = change(agyTriggers, 'install Antigravity recall triggers');
      agyTriggersRow.after = agyTriggersRow.before === null ? json(defaults) : mergeDefaultTriggers(agyTriggersRow.before);
      const agyMemCfg = path.join(agyBridge, 'memory-config.json');
      setRaw(agyMemCfg, json({ version: VERSION, binary: found, binaryArgs: ['--data-dir', agyDataDir], triggers: agyTriggers, deadlineMs: 12000 }), 'configure Antigravity memory RPC');
      setRaw(path.join(agyBridge, 'bridge.json'), json({
        gate: gatePath || 'native',
        vestigeBin: resolvedVestigeBin,
        ...(resolvedHookBin ? { hookBin: resolvedHookBin } : {}),
        dataDir: agyDataDir,
        memoryConfig: agyMemCfg,
        hooksDir: path.join(agyBridge, 'hooks'),
        gateTimeoutMs: 10000,
        memoryDeadlineMs: 12000,
        reflexDeadlineMs: 10000,
        capsuleTimeoutMs: 6000,
        debug: false,
      }), 'configure Antigravity bridge runtime');
      // Refresh rows list cleanly after Antigravity additions
      const nextRows = [...changes.values()].filter(keepRow);
      return { home, base, manifestFile, previous, binary: found, detected, handAdd, changes: nextRows, guard };
    }
  }
  return { home, base, manifestFile, previous, binary: found, detected, handAdd, changes: rows, guard };
}
function atomic(file, contents, mode = 0o600) {
  fs.mkdirSync(path.dirname(file), { recursive: true, mode: 0o700 });
  const tmp = `${file}.vestige-tmp-${process.pid}-${crypto.randomBytes(4).toString('hex')}`;
  let fd;
  try {
    fd = fs.openSync(tmp, 'w', mode);
    fs.writeFileSync(fd, contents);
    try { fs.fsyncSync(fd); } catch (syncErr) {
      if (process.env.VESTIGE_DEBUG_HOOK === '1') process.stderr.write(`atomic fsync ${tmp}: ${syncErr.message}\n`);
    }
    fs.closeSync(fd);
    fd = undefined;
    try { fs.chmodSync(tmp, mode); } catch (chmodErr) {
      if (process.env.VESTIGE_DEBUG_HOOK === '1') process.stderr.write(`atomic chmod ${tmp}: ${chmodErr.message}\n`);
    }
    for (let attempt = 0; attempt < 6; attempt++) {
      try {
        fs.renameSync(tmp, file);
        return;
      } catch (err) {
        if (attempt < 5 && err && (err.code === 'EPERM' || err.code === 'EBUSY' || err.code === 'EACCES')) {
          const deadline = Date.now() + 25 * (attempt + 1);
          while (Date.now() < deadline) { /* bounded spin for Windows AV/file-index release */ }
          continue;
        }
        throw err;
      }
    }
  } catch (err) {
    if (fd !== undefined) {
      try { fs.closeSync(fd); } catch (closeErr) {
        if (process.env.VESTIGE_DEBUG_HOOK === '1') process.stderr.write(`atomic close ${tmp}: ${closeErr.message}\n`);
      }
    }
    try { fs.unlinkSync(tmp); } catch (unlinkErr) {
      if (process.env.VESTIGE_DEBUG_HOOK === '1') process.stderr.write(`atomic unlink ${tmp}: ${unlinkErr.message}\n`);
    }
    throw err;
  }
}
function apply(plan_) {
  if (!plan_.changes.length) return { written: 0, backups: [] };
  // Freeze the preview: if a client edits any target, recompute before another confirm.
  for (const row of plan_.changes) if (read(row.file) !== row.before) throw new Error(`Changed since preview: ${row.file}; rerun setup`);
  const records = new Map((plan_.previous.files || []).map(r => [r.file, r])); const backups = []; const written = [];
  try {
    for (const row of plan_.changes) {
      let backup = null;
      let existingMode = null;
      if (row.before !== null) {
        try { existingMode = fs.statSync(row.file).mode & 0o777; } catch {}
        backup = `${row.file}.vestige-backup-${Date.now()}-${crypto.randomBytes(3).toString('hex')}`;
        fs.copyFileSync(row.file, backup, fs.constants.COPYFILE_EXCL);
        fs.chmodSync(backup, 0o600);
        backups.push(backup);
      }
      const prior = records.get(row.file);
      const originalMode = prior && prior.originalMode ? prior.originalMode : existingMode;
      const installMode = row.executable ? 0o755 : (originalMode || 0o600);
      atomic(row.file, row.after, installMode); written.push(row);
      records.set(row.file, { file: row.file, backup: prior ? prior.backup : backup, originalMode, originalHash: prior ? prior.originalHash : row.before === null ? null : hash(row.before),
        installedHash: hash(row.after), patches: [...(prior?.patches || []), ...row.patches], block: row.block || prior?.block });
    }
    if (fs.existsSync(plan_.manifestFile)) { const backup = `${plan_.manifestFile}.vestige-backup-${Date.now()}`; fs.copyFileSync(plan_.manifestFile, backup); backups.push(backup); }
    const clients = new Map((plan_.previous.clients || []).map(c => [c.id,c]));
    for (const c of plan_.detected) clients.set(c.id,{id:c.id,name:c.name,hookFile:c.hookFile,coverage:c.coverage});
    atomic(plan_.manifestFile, json({ version: VERSION, binary: plan_.binary, guard: Boolean(plan_.guard || plan_.previous.guard), clients: [...clients.values()], files: [...records.values()] }));
    return { written: written.length, backups };
  } catch (error) {
    for (const row of written.reverse()) { if (row.before === null) fs.unlinkSync(row.file); else atomic(row.file, row.before); }
    throw error;
  }
}
function uninstall(home = os.homedir(), dryRun = false) {
  const file = path.join(home, '.vestige', 'memory', 'manifest.json'); if (!fs.existsSync(file)) return { removed: [], kept: [] };
  const manifest = object(file); const removed = []; const kept = []; const operations = [];
  for (const record of [...manifest.files].reverse()) {
    const current = read(record.file); if (current === null) continue;
    if (hash(current) === record.installedHash) {
      let after = null;
      if (record.backup) { after = fs.readFileSync(record.backup,'utf8'); if (hash(after)!==record.originalHash) throw new Error(`Backup changed: ${record.backup}`); }
      operations.push({ record, current, after }); continue;
    }
    if (!record.patches?.length && !record.block) { kept.push(record.file); continue; }
    let result = current;
    if (record.block && current.includes(record.block)) result = current.replace(record.block, '');
    if (record.patches?.length) {
      let value; try { value = JSON.parse(current); } catch { kept.push(record.file); continue; }
      for (const patch of [...record.patches].reverse()) {
        let cursor = value;
        for (const key of patch.keys.slice(0, -1)) cursor = cursor?.[key];
        if (!cursor) continue; const key = patch.keys.at(-1);
        if (patch.replace && Array.isArray(cursor[key])) cursor[key] = cursor[key].map(v => JSON.stringify(v) === JSON.stringify(patch.value) ? patch.previous : v);
        else if (patch.append && Array.isArray(cursor[key])) cursor[key] = cursor[key].filter(v => JSON.stringify(v) !== JSON.stringify(patch.value));
        else if (JSON.stringify(cursor[key]) === JSON.stringify(patch.value)) delete cursor[key];
      }
      // Remove only empty containers introduced by our patches. A user's
      // pre-existing empty container is part of the original configuration.
      let original = {};
      if (record.backup) { try { original = JSON.parse(fs.readFileSync(record.backup,'utf8')); } catch {} }
      for (const patch of record.patches) for (let count=patch.keys.length;count>0;count--) {
        const keys=patch.keys.slice(0,count); let parent=value; let before=original;
        for (const key of keys.slice(0,-1)) { parent=parent?.[key]; before=before?.[key]; }
        const key=keys.at(-1); const child=parent?.[key];
        if (parent && before?.[key] === undefined && child && typeof child==='object' && Object.keys(child).length===0) delete parent[key];
      }
      result = json(value);
    }
    operations.push({ record, current, after:result });
  }
  const base=path.dirname(file);
  const guardBase=path.join(home,'.operator','state','vestige-memory');
  const agyBase=path.join(home,'.gemini','config','plugins','vestige');
  const hasRuntimeRef=str => str.includes(base) || str.includes(guardBase) || str.includes(agyBase) || str.includes('bridge/agy-bridge.cjs') || str.includes('bridge\\agy-bridge.cjs');
  const referencesRuntime=text => {
    if (!text) return false;
    const visit=value => typeof value==='string' ? hasRuntimeRef(value) : value && typeof value==='object' ? Object.values(value).some(visit) : false;
    try { return visit(JSON.parse(text)); } catch { return hasRuntimeRef(text); }
  };
  const referenced=operations.some(op => (op.record.patches?.length || op.record.block) && referencesRuntime(op.after)) || kept.some(name => referencesRuntime(read(name)));
  // A customized hook is now the user's entry. Keep everything it needs;
  // removing the adapter underneath a fail-closed hook would break tool use.
  for (const op of operations) {
    if (referenced && !op.record.patches?.length && !op.record.block) { kept.push(op.record.file); continue; }
    if (!dryRun && op.after!==op.current) {
      if (read(op.record.file)!==op.current) throw new Error(`Changed during uninstall: ${op.record.file}`);
      fs.copyFileSync(op.record.file, `${op.record.file}.vestige-uninstall-backup-${Date.now()}`);
      if (op.after===null) fs.unlinkSync(op.record.file); else { let origMode = op.record.originalMode || 0; if (!origMode) { try { origMode = fs.statSync(op.record.file).mode & 0o777; } catch {} } atomic(op.record.file, op.after, origMode || 0o600); }
    }
    removed.push(op.record.file);
  }
  if (!dryRun && !kept.length) fs.unlinkSync(file);
  return { removed, kept };
}
async function inspect(home = os.homedir(), timeout = 2000) {
  const file = path.join(home, '.vestige', 'memory', 'manifest.json');
  const manifest = fs.existsSync(file) ? object(file) : null;
  const checks = []; const add = (name, ok, fix = '') => checks.push({ name, ok: Boolean(ok), fix });
  add('installation manifest', manifest, 'Run npx @vestige/init');
  const bin = manifest?.binary || binary(home, os.platform(), process.env);
  const version = bin && spawnBinarySync(bin, ['--version'], { encoding: 'utf8', timeout: 2000 });
  add('vestige-mcp v6.2.0+', version?.status === 0 && supportedVersion(version.stdout), 'Install v6.2.0 or newer from GitHub Releases, then rerun init');
  for (const client of manifest?.clients || []) if (client.hookFile) {
    for (const event of Object.keys(EVENTS[client.id] || {})) {
      let live = false;
      try {
        const value = object(client.hookFile);
        const expected = manifest.files.find(r=>r.file===client.hookFile)?.patches?.filter(p=>p.keys.join('.')===`hooks.${event}` && JSON.stringify(p.value).includes('memory.cjs')) || [];
        live = expected.length > 0 && expected.every(p=>(value.hooks?.[event] || []).some(v=>JSON.stringify(v)===JSON.stringify(p.value)));
      } catch {}
      add(`${client.name}: ${event} registered (client trust/reload required)`, live, 'Rerun init, then trust/reload hooks in this client');
    }
    if (manifest.guard) {
      const dialect=client.id; const event=dialect==='cursor'?'preToolUse':dialect==='gemini'?'BeforeTool':'PreToolUse';
      let live=false;
      try {
        const groups=object(client.hookFile).hooks?.[event] || [];
        const owned=manifest.files.find(r=>r.file===client.hookFile)?.patches?.filter(p=>p.keys.join('.')===`hooks.${event}` && JSON.stringify(p.value).includes('guard.cjs')) || [];
        live=nativeGuardRegistered(groups,path.join(home,'.operator','gate','operator-gate.py'),dialect) || owned.some(p=>groups.some(g=>JSON.stringify(g)===JSON.stringify(p.value)));
      } catch {}
      add(`${client.name}: optional guard registered`,live,'Rerun init --guard in your terminal and trust/reload hooks');
    }
  }
  for (const relative of ['hooks/memory.cjs','lib/memory-triggers.cjs','config.json','triggers.json']) add(`memory runtime: ${relative}`, fs.existsSync(path.join(home,'.vestige','memory',relative)), 'Rerun init to restore missing runtime files');
  if (fs.existsSync(path.join(home, '.gemini', 'config')) || (manifest?.clients || []).some(c => c.id === 'antigravity')) {
    const agyRoot = path.join(home, '.gemini', 'config', 'plugins', 'vestige');
    for (const rel of [
      'plugin.json',
      'hooks.json',
      'mcp_config.json',
      'rules/AGENTS.md',
      'skills/vestige-protocol/SKILL.md',
      'assets/logo.svg',
      'bridge/agy-bridge.cjs',
      'bridge/bridge.json',
      'bridge/memory-config.json',
      'bridge/hooks/memory.cjs',
      'bridge/hooks/reflex.cjs',
      'bridge/hooks/hard-gates.cjs',
    ]) {
      add(`Antigravity plugin: ${rel}`, fs.existsSync(path.join(agyRoot, rel)), 'Rerun npx @vestige/init to install Antigravity plugin bundle');
    }
    try {
      const agyCfg = JSON.parse(fs.readFileSync(path.join(agyRoot, 'bridge', 'bridge.json'), 'utf8'));
      const stalePyGate = typeof agyCfg.gate === 'string' && agyCfg.gate.endsWith('.py');
      add('Antigravity bridge uses native Rust gate (not legacy Python operator-gate.py)', !stalePyGate, 'Set "gate": "native" in ~/.gemini/config/plugins/vestige/bridge/bridge.json');
    } catch (err) {
      if (process.env.VESTIGE_DEBUG_HOOK === '1' && err) process.stderr.write(`inspect bridge.json: ${err.message}\n`);
    }
    const agyPluginJsonPath = path.join(agyRoot, 'plugin.json');
    if (fs.existsSync(agyPluginJsonPath)) {
      let pluginVerOk = false;
      try {
        const pluginObj = JSON.parse(fs.readFileSync(agyPluginJsonPath, 'utf8'));
        pluginVerOk = pluginObj && pluginObj.version === VERSION;
      } catch (err) {
        if (process.env.VESTIGE_DEBUG_HOOK === '1' && err) process.stderr.write(`inspect plugin.json: ${err.message}\n`);
      }
      add(`Antigravity plugin version matches ${VERSION}`, pluginVerOk, 'Rerun npx @vestige/init to refresh plugin manifest');
    }
  }
  const parityBinDirs = [
    path.join(home, '.vestige', 'bin'),
    path.join(home, '.local', 'bin'),
    path.join(home, '.cargo', 'bin'),
  ];
  const parityNames = ['vestige-mcp', 'vestige', 'vestige-hook', 'vestige-restore', 'vestige-upgrade'];
  const parityExts = os.platform() === 'win32' ? ['.exe', '.cmd'] : [''];
  for (const dir of parityBinDirs) {
    if (!fs.existsSync(dir)) continue;
    for (const name of parityNames) {
      for (const ext of parityExts) {
        const binPath = path.join(dir, `${name}${ext}`);
        if (!fs.existsSync(binPath)) continue;
        const out = spawnBinarySync(binPath, ['--version'], { encoding: 'utf8', timeout: 2000 });
        const rawVer = `${(out && out.stdout) || ''} ${(out && out.stderr) || ''}`;
        const verMatch = /\b(\d+\.\d+\.\d+)\b/.exec(rawVer);
        const parsedVer = verMatch ? verMatch[1] : null;
        add(
          `Binary parity: ${binPath} matches ${VERSION}`,
          out?.status === 0 && parsedVer === VERSION,
          'Rebuild and reinstall Vestige binaries into .vestige/bin, .local/bin, and .cargo/bin'
        );
        break;
      }
    }
  }
  if (manifest?.guard) for (const relative of ['guard.cjs','config.json']) add(`protected guard runtime: ${relative}`,fs.existsSync(path.join(home,'.operator','state','vestige-memory',relative)),'Rerun init --guard in your terminal');
  let packet = null; let transport;
  const doctorArgs = (() => {
    for (const cfgPath of [
      path.join(home, '.gemini', 'config', 'plugins', 'vestige', 'bridge', 'memory-config.json'),
      path.join(home, '.vestige', 'memory', 'config.json'),
    ]) {
      try {
        const parsed = JSON.parse(fs.readFileSync(cfgPath, 'utf8'));
        if (Array.isArray(parsed.binaryArgs) && parsed.binaryArgs.length) return parsed.binaryArgs;
      } catch {}
    }
    const defaultStore = defaultPlatformDataDir(home, os.platform(), process.env);
    if (fs.existsSync(defaultStore)) return ['--data-dir', defaultStore];
    return [];
  })();
  try { if (!bin) throw new Error('binary missing'); const docRpcArgs = doctorArgs.includes('--control-plane') ? doctorArgs : [...doctorArgs, '--control-plane']; transport = rpc(bin, docRpcArgs, timeout); await transport.ready(); packet = await transport.tool('session', { action: 'start', memory_hook: { limit: 3 } }); }
  catch { /* doctor renders the explicit failed check */ } finally { transport?.close(); }
  add('Strata responds with memory-hook schema', Array.isArray(packet?.memories), 'Start or repair vestige-mcp; inspect ~/.vestige/memory/errors.log');
  add('Backfill autofire enabled in responding process', packet?.backfill_autofire === true, 'Unset VESTIGE_BACKFILL_AUTOFIRE=off and restart MCP clients');
  return { checks, memory_count: packet?.memory_count ?? null, last_backfill_receipts: packet?.backfill_receipts ?? [], clients: manifest?.clients || [] };
}
async function main(args = process.argv.slice(2)) {
  const home = os.homedir(); const has = flag => args.includes(flag); const machine = has('--json');
  const say = line => { if (!machine) console.log(line); };
  const command = args[0];
  if (has('--help') || has('-h')) { console.log('vestige-init [--yes] [--guard] [--no-enforce] [--dry-run] [--json]\nvestige-init doctor | status | uninstall [--yes] [--dry-run]\nMemory only is the default. --guard requests the optional Operator gate (102 STOP rules).\nReflex enforcement (Stop blocks on unsaved directives, unpaired failures and unreceipted commits) is on by default; --no-enforce records without blocking.\nGit backstop: run `vestige init --git-hooks` in a repository.'); return; }
  if (command === 'doctor' || command === 'status') {
    const result = await inspect(home); if (machine) console.log(json(result)); else { say(`Vestige ${VERSION} · ${command}`); for (const check of result.checks) say(`${check.ok ? 'GREEN' : 'RED  '} ${check.name}${check.ok ? '' : ` — fix: ${check.fix}`}`); say(`Memories: ${result.memory_count ?? 'unavailable'}`); say(`Recent Backfill receipts: ${result.last_backfill_receipts.map(r => r.receipt_id).join(', ') || 'none'}`); }
    if (command === 'doctor' && result.checks.some(c => !c.ok)) process.exitCode = 1; return;
  }
  // One readline stream preserves piped answers instead of losing the second line.
  let terminal; let lines;
  const ask = async (question, final = false) => { say(question); terminal ||= readline.createInterface({ input: process.stdin, crlfDelay: Infinity }); lines ||= terminal[Symbol.asyncIterator](); const answer = await lines.next(); if (final) terminal.close(); return (answer.value || '').trim(); };
  if (command === 'uninstall') {
    const preview = uninstall(home, true); for (const file of preview.removed) say(`RESTORE/REMOVE ${file}`);
    if (!has('--yes') && !has('--dry-run') && !/^y(?:es)?$/i.test(await ask('Remove only Vestige additions and restore unchanged backed-up configs? [y/N]', true))) return;
    const result = has('--dry-run') ? preview : uninstall(home); if (machine) console.log(json(result)); else say(`Removed/restored ${result.removed.length} files; kept ${result.kept.length} edited files. Memory store and backups retained.`); return;
  }
  let guard = has('--guard');
  say(`╭─ VESTIGE ${VERSION} · memory that stays with you ─╮`);
  const initial = plan({ home });
  if (initial.missing) { const instructions = 'Install vestige-mcp from https://github.com/samvallad33/vestige/releases (choose your platform, extract the archive, put vestige-mcp on PATH), then rerun npx @vestige/init.'; say(instructions); if (machine) console.log(json({ status: 'binary-missing', instructions, changed: [] })); return; }
  say(`FOUND ${initial.binary}`);
  const installed = spawnBinarySync(initial.binary, ['--version'], { encoding: 'utf8', timeout: 2000 });
  if (installed.status !== 0 || !supportedVersion(installed.stdout)) {
    const instructions = 'Unified memory hooks require vestige-mcp v6.2.0+. Install it from https://github.com/samvallad33/vestige/releases, then rerun init.';
    say(instructions); if (machine) console.log(json({ status: 'binary-upgrade-required', instructions, changed: [] })); return;
  }
  for (const c of initial.detected) say(`  ${c.name} — ${c.coverage}`);
  if (!has('--yes') && !has('--dry-run') && !guard) guard = /^2$|guard/i.test(await ask('Memory only [1, default] or Memory plus guard [2]?'));
  // Same names the top-level --client help lists (claude-code, vscode, jetbrains) map to catalog ids.
  const ALIAS = { 'claude-code': 'claude', vscode: 'code', 'vs-code': 'code', jetbrains: 'junie' };
  const requests = args.flatMap((a, i) => a === '--client' ? (args[i + 1] || '').split(',') : [])
    .map(r => r.trim().toLowerCase()).filter(Boolean).map(r => ALIAS[r] || r);
  const known = new Set(catalog(home, process.platform).map(c => c.id));
  for (const r of requests) if (!known.has(r)) say(`  Unknown client "${r}" (known: ${[...known].join(', ')}); it is skipped.`);
  const planned = plan({ home, guard, clients: requests.length ? requests : undefined, enforce: !has('--no-enforce') });
  say('Preview — these files will change (existing configs get private backups):');
  for (const c of planned.changes) {
    say(`  ${c.before === null ? 'CREATE' : 'MERGE '} ${c.file} — ${c.description}`);
    for (const patch of c.patches) say(`    + ${patch.keys.join('.')}${patch.append ? ' (append alongside existing entries)' : ''}`);
    if (c.before !== null) say(`    backup: ${c.file}.vestige-backup-<timestamp>-<nonce>`);
  }
  if (planned.changes.length) say(`  WRITE  ${planned.manifestFile} — exact ownership and rollback record`);
  for (const h of planned.handAdd) {
    say(`  SKIP   ${h.file} — it has comments, so it is left exactly as it is.`);
    if (h.keys) say(`    To connect ${h.name}, add this under ${h.keys.join('.')}: "vestige": ${JSON.stringify({ command: planned.binary, args: [] })}`);
  }
  if (has('--dry-run')) { if (machine) console.log(json({ status: 'preview', detected: planned.detected.map(c => c.id), skipped: planned.handAdd.map(h => h.id), files: planned.changes.map(c => ({ file: c.file, description: c.description })) })); return; }
  if (!has('--yes') && !/^y(?:es)?$/i.test(await ask('Apply this preview? [y/N]', true))) { say('Nothing changed.'); return; }
  const result = apply(planned);
  if (machine) { console.log(json({ status: 'installed', ...result, clients: planned.detected.map(c => c.id), skipped: planned.handAdd.map(h => h.id) })); return; }
  say(`✓ Memory ready · ${result.written} files · ${result.backups.length} backups`);
  if (guard) say(`  Operator guard configured; owner permits: vestige gate approve <action-id> (and vestige gate verify-gpu <script> before GPU launches)`);
  say(`  Installed in ${planned.base}`);
  say('  Restart clients; Codex also requires review/trust in /hooks. MCP-only clients use the memory tools.');
  say('  Try: Tell me something about a friend, then ask me about them later.');
  say('  Check: npx @vestige/init doctor');
}
module.exports = { plan, apply, uninstall, inspect, catalog, quote, binary, supportedVersion, reflexReady, reflexHooks, nativeGuardRegistered, EVENTS, main };
