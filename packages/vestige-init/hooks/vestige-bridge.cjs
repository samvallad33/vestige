#!/usr/bin/env node
'use strict';
// Vestige Universal Multi-Runtime Hook Bridge.
const fs = require('fs');
const os = require('os');
const path = require('path');
const crypto = require('crypto');
const hardGates = require(
  fs.existsSync(path.join(__dirname, 'hard-gates.cjs'))
    ? path.join(__dirname, 'hard-gates.cjs')
    : path.join(__dirname, 'hooks', 'hard-gates.cjs')
);
const agy = require('./agy-bridge.cjs');
const { resolveHome, parseMaybeJsonObj } = hardGates;

const argv = process.argv.slice(2);
const flag = (name, dflt = '') => {
  const i = argv.indexOf(name);
  return i >= 0 && argv[i + 1] && !argv[i + 1].startsWith('--') ? argv[i + 1] : dflt;
};
const HAS_EXIT_CODE_FLAG = argv.includes('--exit-code');
const NO_ENFORCE_FLAG = argv.includes('--no-enforce');
const RUNTIME_RAW = flag('--runtime', process.env.VESTIGE_RUNTIME || 'claude-code');
const EVENT_FLAG = flag('--event', '');
const CONFIG_FLAG = flag('--config', '');
const HERE = __dirname;

const RUNTIME_ALIASES = {
  agy: 'antigravity', antigravity: 'antigravity',
  claude: 'claude-code', 'claude-code': 'claude-code', xcode: 'claude-code',
  codex: 'codex', 'codex-cli': 'codex',
  cursor: 'cursor',
  gemini: 'gemini-cli', 'gemini-cli': 'gemini-cli',
  copilot: 'copilot', vscode: 'copilot', 'vs-code': 'copilot', 'copilot-cli': 'copilot',
  windsurf: 'windsurf', devin: 'devin', opencode: 'opencode', cline: 'cline', kiro: 'kiro',
  factory: 'factory-droid', 'factory-droid': 'factory-droid', droid: 'factory-droid',
  'roo-code': 'roo-code', roo: 'roo-code',
  'kilo-code': 'kilo-code', kilo: 'kilo-code',
  goose: 'goose', crush: 'crush', openhands: 'openhands', openclaw: 'openclaw',
  'amazon-q': 'amazon-q', q: 'amazon-q',
  continue: 'continue', zed: 'zed', amp: 'amp', aider: 'aider',
  python: 'python-sdks', 'python-sdks': 'python-sdks', crewai: 'python-sdks', langchain: 'python-sdks', 'openai-agents': 'python-sdks',
};

function normalizeRuntime(raw) {
  const key = String(raw || 'claude-code').trim().toLowerCase();
  return RUNTIME_ALIASES[key] || key;
}

const EVENT_MAP = {
  SessionStart: 'SessionStart', sessionStart: 'SessionStart', session_start: 'SessionStart', TaskStart: 'SessionStart', agentSpawn: 'SessionStart',
  UserPromptSubmit: 'UserPromptSubmit', userPromptSubmitted: 'UserPromptSubmit', userPromptSubmit: 'UserPromptSubmit',
  BeforeAgent: 'UserPromptSubmit', beforeSubmitPrompt: 'UserPromptSubmit', pre_user_prompt: 'UserPromptSubmit',
  PreToolUse: 'PreToolUse', preToolUse: 'PreToolUse', BeforeTool: 'PreToolUse',
  beforeShellExecution: 'PreToolUse', beforeMCPExecution: 'PreToolUse', beforeReadFile: 'PreToolUse',
  pre_read_code: 'PreToolUse', pre_write_code: 'PreToolUse', pre_run_command: 'PreToolUse', pre_mcp_tool_use: 'PreToolUse',
  before_tool_call: 'PreToolUse', 'tool.execute.before': 'PreToolUse',
  PermissionRequest: 'PermissionRequest',
  PostToolUse: 'PostToolUse', postToolUse: 'PostToolUse', AfterTool: 'PostToolUse',
  afterShellExecution: 'PostToolUse', afterMCPExecution: 'PostToolUse', afterFileEdit: 'PostToolUse',
  post_write_code: 'PostToolUse', post_run_command: 'PostToolUse', post_mcp_tool_use: 'PostToolUse',
  PostFileSave: 'PostToolUse', after_tool_call: 'PostToolUse', 'tool.execute.after': 'PostToolUse',
  PostToolUseFailure: 'PostToolUseFailure', postToolUseFailure: 'PostToolUseFailure', errorOccurred: 'PostToolUseFailure', Interrupt: 'PostToolUseFailure',
  PreCompact: 'PreCompact', preCompact: 'PreCompact', PreCompress: 'PreCompact', 'experimental.session.compacting': 'PreCompact',
  PostCompact: 'PostCompact',
  SubagentStart: 'SubagentStart', subagentStart: 'SubagentStart',
  SubagentStop: 'SubagentStop', subagentStop: 'SubagentStop',
  Stop: 'Stop', stop: 'Stop', AfterAgent: 'Stop', agentStop: 'Stop', afterAgentResponse: 'Stop', post_cascade_response: 'Stop', TaskComplete: 'Stop',
  SessionEnd: 'SessionEnd', sessionEnd: 'SessionEnd', TaskCancel: 'SessionEnd',
  PostInvocation: 'PostToolBatch', PostToolBatch: 'PostToolBatch',
};

const REFLEX_CLIENT_FOR_RUNTIME = {
  antigravity: 'claude', 'claude-code': 'claude', codex: 'codex', cursor: 'cursor', 'gemini-cli': 'gemini',
  copilot: 'copilot', windsurf: 'windsurf', devin: 'devin', opencode: 'opencode', cline: 'cline',
  kiro: 'kiro', 'factory-droid': 'factory-droid', 'roo-code': 'roo-code', 'kilo-code': 'kilo-code',
  goose: 'goose', crush: 'crush', openhands: 'openhands', openclaw: 'openclaw', 'amazon-q': 'amazon-q',
  continue: 'continue', zed: 'zed', amp: 'amp', aider: 'aider', 'python-sdks': 'python-sdks',
};

const DIALECT = {
  antigravity: { style: 'antigravity', exit2BlocksPre: false },
  'claude-code': { style: 'claude', exit2BlocksPre: false, allowsContinueOnPre: true },
  codex: { style: 'codex', exit2BlocksPre: false, allowsContinueOnPre: false },
  devin: { style: 'claude', exit2BlocksPre: false },
  'factory-droid': { style: 'claude', exit2BlocksPre: false },
  openhands: { style: 'claude', exit2BlocksPre: false },
  cursor: { style: 'cursor', exit2BlocksPre: false },
  'gemini-cli': { style: 'gemini', exit2BlocksPre: false },
  copilot: { style: 'copilot', exit2BlocksPre: false },
  windsurf: { style: 'exit2', exit2BlocksPre: true },
  kiro: { style: 'exit2', exit2BlocksPre: true },
  'amazon-q': { style: 'exit2', exit2BlocksPre: true },
  goose: { style: 'claude', exit2BlocksPre: false },
  crush: { style: 'exit2', exit2BlocksPre: true },
  cline: { style: 'cline', exit2BlocksPre: false },
  'roo-code': { style: 'cursor', exit2BlocksPre: HAS_EXIT_CODE_FLAG },
  'kilo-code': { style: 'cursor', exit2BlocksPre: HAS_EXIT_CODE_FLAG },
  continue: { style: 'cursor', exit2BlocksPre: HAS_EXIT_CODE_FLAG },
  zed: { style: 'cursor', exit2BlocksPre: HAS_EXIT_CODE_FLAG },
  amp: { style: 'cursor', exit2BlocksPre: HAS_EXIT_CODE_FLAG },
  opencode: { style: 'sdk', exit2BlocksPre: false },
  openclaw: { style: 'sdk', exit2BlocksPre: false },
  aider: { style: 'sdk', exit2BlocksPre: false },
  'python-sdks': { style: 'sdk', exit2BlocksPre: false },
};

const firstExisting = (candidates) => candidates.find((c) => c && fs.existsSync(c)) || '';

function findExecutable(names) {
  const dirs = (process.env.PATH || '').split(path.delimiter).filter(Boolean).concat([
    path.join(os.homedir(), '.vestige', 'bin'),
    path.join(os.homedir(), '.local', 'bin'),
    path.join(os.homedir(), '.cargo', 'bin'),
  ]);
  const suffixes = process.platform === 'win32' ? ['', '.exe', '.cmd', '.bat'] : [''];
  for (const dir of dirs) {
    for (const name of names) {
      for (const sfx of suffixes) {
        const cand = path.join(dir, name + sfx);
        try { if (fs.existsSync(cand) && fs.statSync(cand).isFile()) return cand; } catch {}
      }
    }
  }
  return '';
}

function loadConfig(runtime, explicitConfig) {
  const home = os.homedir();
  const cfgPath = explicitConfig || process.env.VESTIGE_BRIDGE_CONFIG || firstExisting([
    path.join(HERE, 'bridge.json'),
    path.join(home, '.vestige', 'memory', 'bridge.json'),
    path.join(home, '.gemini', 'config', 'plugins', 'vestige', 'bridge', 'bridge.json'),
  ]);
  const cfg = (cfgPath && fs.existsSync(cfgPath)) ? JSON.parse(fs.readFileSync(cfgPath, 'utf8')) : {};

  const memCfgPath = resolveHome(cfg.memoryConfig || process.env.VESTIGE_MEMORY_CONFIG || firstExisting([
    path.join(home, '.vestige', 'memory', 'config.json'),
    path.join(home, '.gemini', 'config', 'plugins', 'vestige', 'bridge', 'memory-config.json'),
  ]));
  let memCfg = {};
  if (memCfgPath && fs.existsSync(memCfgPath)) {
    try { memCfg = JSON.parse(fs.readFileSync(memCfgPath, 'utf8')); } catch {}
  }

  const mcpBinary = memCfg.binary || process.env.VESTIGE_MCP_PATH || findExecutable(['vestige-mcp']);
  const triggersPath = memCfg.triggers || firstExisting([
    path.join(home, '.vestige', 'memory', 'triggers.json'),
    path.join(home, '.vestige', 'antigravity', 'triggers.json'),
  ]);
  const dataDir = resolveHome(cfg.dataDir || process.env.VESTIGE_DATA_DIR || hardGates.defaultPlatformDataDir(home, process.platform, process.env));

  let effectiveMemCfgPath = memCfgPath;
  let effectiveMemCfg = memCfg;
  if (!effectiveMemCfg.binary && mcpBinary) {
    const tmpDir = path.join(home, '.vestige', 'runtimes', runtime);
    fs.mkdirSync(tmpDir, { recursive: true });
    const trigFile = triggersPath || path.join(tmpDir, 'triggers.json');
    if (!triggersPath) {
      const { defaults } = require(firstExisting([path.join(HERE, '..', 'lib', 'memory-triggers.cjs'), path.join(HERE, 'lib', 'memory-triggers.cjs')]));
      fs.writeFileSync(trigFile, JSON.stringify(defaults, null, 2));
    }
    effectiveMemCfg = {
      version: '7.2.1', binary: mcpBinary, binaryArgs: dataDir ? ['--data-dir', dataDir] : [],
      triggers: trigFile, deadlineMs: cfg.memoryDeadlineMs || 6000,
    };
    effectiveMemCfgPath = path.join(tmpDir, 'memory-config.json');
    fs.writeFileSync(effectiveMemCfgPath, JSON.stringify(effectiveMemCfg, null, 2));
  }

  const defaultGate = cfg.gate === 'native'
    ? 'native'
    : firstExisting([process.env.OPERATOR_GATE_PY, cfg.gate ? resolveHome(cfg.gate) : ''])
      || (cfg.gate ? resolveHome(cfg.gate) : (process.env.VESTIGE_GUARD === '1' ? 'native' : ''));
  const enforceGuard = cfg.requireGate !== undefined
    ? Boolean(cfg.requireGate)
    : Boolean(cfg.gate || process.env.OPERATOR_GATE_PY || process.env.VESTIGE_GUARD === '1');
  const pyNames = process.platform === 'win32' ? ['python', 'python3'] : ['python3', 'python'];

  return {
    runtime,
    python: cfg.python || process.env.OPERATOR_PYTHON || findExecutable(pyNames) || pyNames[0],
    gate: defaultGate,
    enforceGuard,
    vestigeBin: resolveHome(cfg.vestigeBin || process.env.VESTIGE_BIN || findExecutable(['vestige']) || (process.platform === 'win32' ? 'vestige.exe' : 'vestige')),
    hookBin: resolveHome(cfg.hookBin || process.env.VESTIGE_HOOK_BIN || findExecutable(['vestige-hook']) || ''),
    dataDir,
    extraDataDirs: Array.isArray(cfg.extraDataDirs) ? cfg.extraDataDirs.map(resolveHome).filter(Boolean) : [],
    memoryConfig: effectiveMemCfgPath,
    memCfg: effectiveMemCfg,
    hooksDir: cfg.hooksDir ? resolveHome(cfg.hooksDir) : (fs.existsSync(path.join(HERE, 'reflex.cjs')) ? HERE : path.join(HERE, 'hooks')),
    gateTimeoutMs: cfg.gateTimeoutMs || 10000,
    memoryDeadlineMs: cfg.memoryDeadlineMs || 12000,
    reflexDeadlineMs: cfg.reflexDeadlineMs || 10000,
    capsuleTimeoutMs: cfg.capsuleTimeoutMs || 6000,
    enforce: !NO_ENFORCE_FLAG && cfg.enforce !== false && effectiveMemCfg.enforce !== false,
    debug: Boolean(cfg.debug || process.env.VESTIGE_HOOK_DEBUG === '1'),
    configPath: cfgPath,
  };
}

const stateRoot = (runtime) => path.join(os.homedir(), '.vestige', 'runtimes', runtime);
const turnState = (runtime, session) => hardGates.createTurnState(stateRoot(runtime), session);

function appendRotLog(dir, name, maxBytes, line) {
  try {
    fs.mkdirSync(dir, { recursive: true });
    const file = path.join(dir, name);
    if (fs.existsSync(file) && fs.statSync(file).size > maxBytes) fs.renameSync(file, `${file}.1`);
    fs.appendFileSync(file, line);
  } catch {}
}

function logDebug(cfg, record) {
  if (cfg && cfg.debug) appendRotLog(stateRoot(cfg.runtime), 'bridge.log', 2 * 1024 * 1024, `${JSON.stringify({ t: new Date().toISOString(), ...record })}\n`);
}

function logError(cfg, scope, message) {
  appendRotLog(stateRoot((cfg && cfg.runtime) || 'generic'), 'errors.log', 256 * 1024, `${new Date().toISOString()} ${scope}: ${message}\n`);
  logDebug(cfg, { errorScope: scope, error: message });
}

function normalizeEvent(runtime, explicitEvent, input) {
  const native = String(explicitEvent || input.hook_event_name || input.hookEventName || input.hookName || input.trigger || input.event || '').trim();
  if (runtime === 'antigravity' && native === 'PreInvocation') return 'PreInvocation';
  if (EVENT_MAP[native]) return EVENT_MAP[native];
  const low = native.toLowerCase();
  for (const [k, v] of Object.entries(EVENT_MAP)) if (k.toLowerCase() === low) return v;
  if (input && (input.toolCall || input.tool_name || input.toolName || input.tool_info || input.tool_call || input.preToolUse)) {
    return (input.tool_response || input.toolResult || input.postToolUse || input.result_json !== undefined) ? 'PostToolUse' : 'PreToolUse';
  }
  return native || 'SessionStart';
}

function normalizeToolCall(_runtime, nativeEvent, input) {
  if (input.toolCall) return agy.toClaudeTool(input.toolCall);

  if (input.tool_info && typeof input.tool_info === 'object') {
    const ti = input.tool_info;
    const ne = String(nativeEvent || '').toLowerCase();
    if (ne.includes('command') || typeof ti.command_line === 'string') {
      return { tool_name: 'Bash', tool_input: { command: String(ti.command_line || ti.command || ''), ...(ti.cwd ? { cwd: ti.cwd } : {}) } };
    }
    if (ne.includes('read')) return { tool_name: 'Read', tool_input: { file_path: String(ti.file_path || '') } };
    if (ne.includes('write')) {
      return { tool_name: Array.isArray(ti.edits) ? 'Edit' : 'Write', tool_input: { file_path: String(ti.file_path || ''), ...(Array.isArray(ti.edits) ? { edits: ti.edits } : {}) } };
    }
    if (ti.mcp_server_name && ti.mcp_tool_name) {
      const cleanArgs = parseMaybeJsonObj(ti.mcp_tool_arguments);
      const srv = /vestige/i.test(String(ti.mcp_server_name)) ? 'vestige' : ti.mcp_server_name;
      return { tool_name: `mcp__${srv}__${ti.mcp_tool_name}`, tool_input: cleanArgs };
    }
  }

  if (input.tool_call || input.preToolUse || input.postToolUse) {
    const tc = input.tool_call || input.preToolUse || input.postToolUse;
    const rawName = String(tc.name || tc.toolName || '');
    const rawArgs = parseMaybeJsonObj(tc.input ?? tc.parameters);
    const lname = rawName.toLowerCase();
    if (lname === 'run_commands' || lname === 'execute_command') {
      const cmd = typeof rawArgs.command === 'string' ? rawArgs.command : (Array.isArray(rawArgs.commands) ? rawArgs.commands.join(' && ') : String(rawArgs.cmd || ''));
      return { tool_name: 'Bash', tool_input: { command: cmd } };
    }
    if (lname === 'write_to_file') return { tool_name: 'Write', tool_input: { file_path: String(rawArgs.path || rawArgs.file_path || ''), content: String(rawArgs.content || '') } };
    if (/^(apply_diff|replace_in_file|search_and_replace|insert_content)$/.test(lname)) {
      return { tool_name: 'Edit', tool_input: { file_path: String(rawArgs.path || rawArgs.file_path || ''), ...rawArgs } };
    }
    if (lname === 'read_file' || lname === 'read_files') {
      const firstFromArr = (arr) => Array.isArray(arr) && arr.length > 0
        ? (typeof arr[0] === 'string' ? arr[0] : (arr[0] && (arr[0].file_path || arr[0].path))) || '' : '';
      const fp = rawArgs.path || rawArgs.file_path || firstFromArr(rawArgs.paths) || firstFromArr(rawArgs.files) || '';
      return { tool_name: 'Read', tool_input: { ...rawArgs, file_path: String(fp) } };
    }
    if (lname === 'use_mcp_tool' && rawArgs.tool_name) {
      const srv = /vestige/i.test(String(rawArgs.server_name || '')) ? 'vestige' : (rawArgs.server_name || 'mcp');
      return { tool_name: `mcp__${srv}__${rawArgs.tool_name}`, tool_input: parseMaybeJsonObj(rawArgs.arguments) };
    }
    return { tool_name: rawName, tool_input: rawArgs };
  }

  const ne = String(nativeEvent || '');
  if (ne === 'beforeShellExecution' || ne === 'afterShellExecution') {
    return { tool_name: 'Bash', tool_input: { command: String(input.command || ''), ...(input.cwd ? { cwd: input.cwd } : {}) } };
  }
  if (ne === 'beforeMCPExecution' || ne === 'afterMCPExecution') {
    const rawTool = String(input.tool_name || '');
    const args = parseMaybeJsonObj(input.tool_input);
    const srv = String(input.mcp_server_name || '');
    if (/vestige/i.test(srv) || /^mcp_vestige|^vestige[:._]/i.test(rawTool)) {
      const leaf = rawTool.replace(/^mcp__[^_]+__/i, '').replace(/^mcp_vestige(?:_vestige)?_/i, '').replace(/^vestige[:._]/i, '');
      return { tool_name: `mcp__vestige__${leaf}`, tool_input: args };
    }
    return { tool_name: srv ? `mcp__${srv}__${rawTool}` : rawTool, tool_input: args };
  }
  if (ne === 'beforeReadFile' || ne === 'beforeTabFileRead') return { tool_name: 'Read', tool_input: { file_path: String(input.file_path || '') } };
  if (ne === 'afterFileEdit' || ne === 'afterTabFileEdit' || ne === 'PostFileSave') return { tool_name: 'Edit', tool_input: { file_path: String(input.file_path || input.path || '') } };

  const rawName = String(input.tool_name || input.toolName || input.tool || '');
  const ti = parseMaybeJsonObj(input.tool_input ?? input.toolArgs ?? input.args ?? input.arguments ?? input.params ?? (typeof input.command === 'string' ? { command: input.command } : {}));
  const srvName = String(input.mcp_context?.server_name || input.mcp_server_name || '');
  const lname = rawName.toLowerCase();

  const mcpDouble = /^mcp__([^_]+(?:_[^_]+)*)__(.+)$/.exec(rawName);
  if (mcpDouble && /vestige/i.test(mcpDouble[1])) return { tool_name: `mcp__vestige__${mcpDouble[2]}`, tool_input: ti };
  const mcpSingle = /^mcp_vestige(?:_vestige)?_(.+)$/i.exec(rawName) || /^vestige[:./](.+)$/i.exec(rawName);
  if (mcpSingle) return { tool_name: `mcp__vestige__${mcpSingle[1]}`, tool_input: ti };
  if (/vestige/i.test(srvName) && rawName) return { tool_name: `mcp__vestige__${rawName.replace(/^mcp__[^_]+__/, '')}`, tool_input: ti };

  if (/^(?:bash|execute|execute_command|execute_bash|exec|exec_command|shell|shell_command|run_shell_command|run_command|run_commands|run_terminal_cmd|local_shell|terminal|powershell)$/i.test(lname)
      || (lname === 'apply_patch' && typeof ti.command === 'string')) {
    return { tool_name: 'Bash', tool_input: { ...ti, command: String(ti.command || ti.cmd || ti.command_line || input.command || '') } };
  }

  if (/^(?:edit|edit_file|editfile|replace|replace_file_content|multi_replace_file_content|str_replace_editor|apply_patch|apply_diff|replace_in_file|search_and_replace|insert_content|multiedit|multi_edit|notebookedit|notebook_edit)$/i.test(lname)) {
    const patchPaths = hardGates.extractCandidatePaths(ti, '');
    const fp = ti.file_path || ti.path || ti.target_file || ti.TargetFile || patchPaths[0] || '';
    const extraNew = [], extraOld = [];
    for (const e of Array.isArray(ti.edits) ? ti.edits : []) {
      if (!e || typeof e !== 'object') continue;
      const n = e.new_string ?? e.new_text ?? e.content ?? e.ReplacementContent;
      const o = e.old_string ?? e.old_text ?? e.TargetContent;
      if (typeof n === 'string' && n) extraNew.push(n);
      if (typeof o === 'string' && o) extraOld.push(o);
    }
    for (const c of Array.isArray(ti.ReplacementChunks) ? ti.ReplacementChunks : []) {
      if (!c || typeof c !== 'object') continue;
      if (typeof c.ReplacementContent === 'string' && c.ReplacementContent) extraNew.push(c.ReplacementContent);
      if (typeof c.TargetContent === 'string' && c.TargetContent) extraOld.push(c.TargetContent);
    }
    return {
      tool_name: 'Edit',
      tool_input: {
        ...ti, file_path: String(fp),
        ...(!ti.new_string && extraNew.length ? { new_string: extraNew.join('\n') } : {}),
        ...(!ti.old_string && extraOld.length ? { old_string: extraOld.join('\n') } : {}),
      },
    };
  }
  if (/^(?:write|write_file|writefile|write_to_file|create|create_file)$/i.test(lname)) {
    return { tool_name: 'Write', tool_input: { ...ti, file_path: String(ti.file_path || ti.path || ti.target_file || ti.TargetFile || '') } };
  }
  if (/^(?:grep|grep_search|ripgrep|search_files|find_in_files)$/i.test(lname)) {
    return { tool_name: 'Grep', tool_input: { ...ti, file_path: String(ti.file_path || ti.path || ti.SearchPath || ti.search_path || ti.SearchDirectory || ti.search_directory || ti.glob || ti.pattern || '') } };
  }
  if (/^(?:glob|find_by_name|list_dir|list_files|list_code_definition_names|list)$/i.test(lname)) {
    return { tool_name: 'Glob', tool_input: { ...ti, file_path: String(ti.file_path || ti.path || ti.SearchDirectory || ti.search_directory || ti.DirectoryPath || ti.directory_path || ti.root || ti.pattern || '') } };
  }
  if (/^(?:read|read_file|read_files|read_many_files|view|view_file|cat)$/i.test(lname)) {
    const readPaths = hardGates.extractCandidatePaths(ti, '');
    return { tool_name: 'Read', tool_input: { ...ti, file_path: String(ti.file_path || ti.path || ti.TargetFile || ti.target_file || readPaths[0] || '') } };
  }
  if (/^(?:invoke_subagent|task|agent)$/i.test(lname)) return { tool_name: 'invoke_subagent', tool_input: ti };
  return rawName ? { tool_name: rawName, tool_input: ti } : null;
}

function normalizeToolResponse(input, failedHint) {
  const failed = Boolean(failedHint || (typeof input.error === 'string' && input.error.length > 0));
  let resp = input.tool_response ?? input.toolResult ?? input.result ?? null;
  if (typeof resp === 'string') { try { resp = JSON.parse(resp); } catch { resp = { stdout: resp }; } }
  if (typeof input.result_json === 'string' && input.result_json.trim()) {
    try {
      const rj = JSON.parse(input.result_json);
      resp = rj && typeof rj === 'object' ? rj : { stdout: input.result_json };
    } catch { resp = { stdout: input.result_json }; }
  }
  if (!resp || typeof resp !== 'object') resp = {};
  if (typeof resp.llmContent === 'string' && resp.llmContent.trim().startsWith('{')) {
    try { resp = { ...resp, ...JSON.parse(resp.llmContent) }; } catch {}
  }
  if (Array.isArray(resp.content)) {
    for (const c of resp.content) {
      if (c && typeof c.text === 'string' && c.text.trim().startsWith('{')) {
        try { resp = { ...resp, ...JSON.parse(c.text) }; break; } catch {}
      }
    }
  }
  if (typeof input.output === 'string' && !resp.stdout) resp.stdout = input.output;
  if (typeof input.error === 'string' && !resp.stderr) resp.stderr = input.error;
  if (typeof resp.exit_code !== 'number') {
    if (typeof input.exitCode === 'number') resp.exit_code = input.exitCode;
    else if (typeof resp.status === 'number') resp.exit_code = resp.status;
    else if (failed || (typeof resp.stderr === 'string' && resp.stderr && !resp.nodeId && !resp.nodes)) resp.exit_code = 1;
    else resp.exit_code = 0;
  }
  return resp;
}

function toCanonicalPayload(runtime, nativeEvent, canonEvent, input) {
  const session = String(
    input.session_id || input.sessionId || input.conversation_id || input.conversationId
    || input.trajectory_id || input.taskId || 'default'
  );
  const ws = input.cwd
    || (Array.isArray(input.workspace_roots) && input.workspace_roots[0])
    || (Array.isArray(input.workspaceRoots) && input.workspaceRoots[0])
    || (Array.isArray(input.workspacePaths) && input.workspacePaths[0])
    || process.cwd();

  const out = {
    hook_event_name: canonEvent,
    session_id: session,
    cwd: ws,
    transcript_path: String(input.transcript_path || input.transcriptPath || ''),
    artifact_dir: String(input.artifactDirectoryPath || input.artifact_dir || ''),
    source: input.source || runtime,
  };

  const tc = normalizeToolCall(runtime, nativeEvent, input);
  if (tc) {
    out.tool_name = tc.tool_name;
    out.tool_input = tc.tool_input;
    if (tc.tool_input && tc.tool_input.cwd) out.cwd = tc.tool_input.cwd;
    out.tool_use_id = String(
      input.tool_use_id || input.toolUseId || input.call_id
      || (input.toolCall && input.toolCall.id) || (input.tool_call && input.tool_call.id)
      || `${runtime}-${session.slice(0, 8)}-${crypto.createHash('sha256').update(JSON.stringify({ t: tc.tool_name, i: tc.tool_input })).digest('hex').slice(0, 10)}`
    );
  }

  const prompt = input.prompt ?? input.userPrompt ?? input.user_prompt ?? input.lastUserInput ?? input.prompt_text ?? input.tool_info?.user_prompt;
  if (typeof prompt === 'string') out.prompt = prompt;

  const lastAsst = input.last_assistant_message ?? input.lastAssistantMessage ?? input.prompt_response ?? input.text ?? input.tool_info?.response ?? input.taskComplete?.result ?? input.taskComplete?.message ?? input.result ?? input.message ?? '';
  if (typeof lastAsst === 'string' && lastAsst) out.last_assistant_message = lastAsst;

  if (input.stop_hook_active === true || input.continuationActive === true || (typeof input.loop_count === 'number' && input.loop_count > 0)) {
    out.stop_hook_active = true;
  }
  if (typeof input.trigger === 'string') out.trigger = input.trigger;
  const subId = input.agent_id || input.subagent_id || input.agentId || input.subagentId;
  if (typeof subId === 'string' && subId.trim()) out.agent_id = subId.trim();
  return out;
}

const reflexRun = (cfg, payload, event) =>
  agy.reflexRun(cfg, payload, event, REFLEX_CLIENT_FOR_RUNTIME[cfg.runtime] || 'claude', logError);

function packLines(text, maxChars = 1600) {
  if (!text) return '';
  const seen = new Set();
  const lines = [];
  let len = 0;
  for (const raw of String(text).split(/\r?\n/)) {
    const line = raw.trim();
    if (!line || seen.has(line)) continue;
    seen.add(line);
    const add = (lines.length ? 1 : 0) + line.length;
    if (lines.length && len + add > maxChars) break;
    lines.push(line);
    len += add;
  }
  return lines.join('\n');
}

function compactMemoryText(text, maxChars = 1400) {
  if (!text) return '';
  const seen = new Set(), out = [];
  const HDR = "Vestige memory summaries (call recall(handle='<id>') for full text):";
  const push = (s) => { if (!seen.has(s)) { seen.add(s); out.push(s); } };
  for (const rawLine of String(text).split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line || line.startsWith('Save new durable facts using remember')) continue;
    if (line.startsWith('Vestige local memory candidates.')) { push(HDR); continue; }
    if (line.startsWith('{')) {
      try {
        const obj = JSON.parse(line);
        if (obj.backfill_receipt && obj.memory_id) {
          const whyClean = String(obj.reason || '').trim().slice(0, 140);
          push(`- [RSB Backfill ${obj.backfill_receipt}] ${obj.memory_id}${whyClean ? ': ' + whyClean : ''}`);
          continue;
        }
        if (obj.id && typeof obj.text === 'string') {
          const clean = obj.text.replace(/\s+/g, ' ').trim();
          const summary = clean.length > 200 ? `${clean.slice(0, 197).trimEnd()}...` : clean;
          push(`- ${obj.id}${obj.date ? ` [${obj.date}]` : ''}: ${summary}`);
          continue;
        }
      } catch {}
    }
    push(line.length > 360 ? `${line.slice(0, 357).trimEnd()}...` : line);
  }
  while (out.length && out[out.length - 1] === HDR) out.pop();
  return packLines(out.join('\n'), maxChars);
}

async function memoryContext(cfg, payload, hookEvent, maxChars = 1400) {
  if (!cfg.memoryConfig || !fs.existsSync(cfg.memoryConfig)) return '';
  try {
    const memory = require(path.join(cfg.hooksDir, 'memory.cjs'));
    const rfxClient = REFLEX_CLIENT_FOR_RUNTIME[cfg.runtime];
    const sourceClient = ['claude', 'codex', 'gemini', 'cursor'].includes(rfxClient) ? rfxClient : 'claude';
    const out = await memory.run({
      event: hookEvent, client: 'claude', configFile: cfg.memoryConfig,
      input: { ...payload, source_client: sourceClient }, deadlineMs: cfg.memoryDeadlineMs,
    });
    return compactMemoryText((out && out.hookSpecificOutput && out.hookSpecificOutput.additionalContext) || '', maxChars);
  } catch (e) {
    logError(cfg, `memory-${hookEvent}`, String((e && e.message) || e));
    return '';
  }
}

function isLiveDaemonEndpoint(dataDir) {
  if (!dataDir) return false;
  try {
    const parts = fs.readFileSync(path.join(dataDir, '.serve.endpoint'), 'utf8').trim().split(/\s+/);
    const pid = parts.length === 3 ? Number(parts[2]) : 0;
    if (!Number.isInteger(pid) || pid <= 0) return false;
    process.kill(pid, 0);
    return true;
  } catch (err) {
    return Boolean(err && err.code === 'EPERM');
  }
}

async function handleSessionStart(cfg, payload) {
  const startSource = ['startup', 'resume', 'clear', 'compact', 'fork'].includes(payload.source) ? payload.source : 'startup';
  const startPayload = { ...payload, source: startSource };
  let capsule, intentions, mem, rfxOut;
  if (isLiveDaemonEndpoint(cfg.dataDir)) {
    [capsule, intentions, mem, rfxOut] = await Promise.all([
      agy.capsuleRunAsync(cfg, startSource, payload.cwd),
      agy.intentionsStartContext(cfg, 750),
      memoryContext(cfg, startPayload, 'session', 800),
      reflexRun(cfg, startPayload, 'SessionStart'),
    ]);
  } else {
    capsule = await agy.capsuleRunAsync(cfg, startSource, payload.cwd);
    rfxOut = await reflexRun(cfg, startPayload, 'SessionStart');
    mem = await memoryContext(cfg, startPayload, 'session', 800);
    intentions = await agy.intentionsStartContext(cfg, 750);
  }
  const rfx = packLines(agy.extractContext(rfxOut), 450);
  const context = packLines([intentions, capsule, rfx, mem].filter(Boolean).join('\n\n'), 2400);
  if (payload.session_id && (intentions || context)) {
    const t = turnState(cfg.runtime, payload.session_id);
    if (intentions) { t.s.intentionsShown = true; t.s.hasActiveIntention = true; }
    if (context) t.s.sessionBooted = true;
    t.save(t.s);
  }
  return { context };
}

async function handlePrompt(cfg, payload, rawInput = {}) {
  const t = turnState(cfg.runtime, payload.session_id);
  const prompt = payload.prompt || '';
  const promptKey = prompt
    ? crypto.createHash('sha256').update(prompt).digest('hex').slice(0, 16)
    : (t.s.promptKey || '');
  const isNewTurn = (prompt.length > 0 && t.s.promptKey !== promptKey)
    || Number(rawInput && rawInput.invocationNum) === 1
    || t.s.turnCompleted === true
    || cfg.runtime !== 'antigravity';
  const parts = [];
  if (isNewTurn) {
    t.s.sessionBooted = true;
    agy.nativeMissionHookRun(cfg, 'UserPromptSubmit', payload, cfg.runtime || 'claude-code');
    const rfxOut = await reflexRun(cfg, payload, 'UserPromptSubmit');
    const rulesSnap = agy.readCompiledRulesSnapshot(cfg);
    if (rulesSnap.rules.length > 0 && (rulesSnap.revision !== t.s.lastRulesRevision || !t.s.turnNumber)) {
      const lawHdr = agy.buildActiveLawHeader(rulesSnap, 500);
      if (lawHdr) parts.push(lawHdr);
      t.s.lastRulesRevision = rulesSnap.revision;
    }
    t.s.turnNumber = Number(t.s.turnNumber || 0) + 1;
    const mem = await memoryContext(cfg, payload, 'prompt', 900);
    const firstIntentions = !t.s.intentionsShown ? await agy.intentionsStartContext(cfg, 550) : '';
    if (firstIntentions) { parts.push(firstIntentions); t.s.intentionsShown = true; t.s.hasActiveIntention = true; }
    const rfx = packLines(agy.extractContext(rfxOut), 550);
    if (rfx) parts.push(rfx);
    if (mem) parts.push(mem);
    hardGates.resetTurnStateForNewPrompt(t.s, promptKey);
  } else {
    const stepKey = (rawInput && rawInput.initialNumSteps !== undefined) ? rawInput.initialNumSteps : null;
    const recentlySettled = typeof t.s.lastBatchAt === 'number' && (Date.now() - t.s.lastBatchAt) < 3000;
    if ((stepKey !== null && t.s.batchSettledStep === stepKey) || recentlySettled) {
      t.s.batchSettledStep = -1;
    } else {
      const rfx = packLines(agy.extractContext(await reflexRun(cfg, payload, 'PostToolBatch')), 550);
      if (rfx) parts.push(rfx);
    }
  }
  const finalCtx = packLines(parts.filter(Boolean).join('\n\n'), 1800);
  if (agy.dedupMidTurnInjection(finalCtx, !isNewTurn, t.s)) {
    t.save(t.s);
    return { context: '' };
  }
  t.save(t.s);
  return { context: finalCtx };
}

async function handlePreToolUse(cfg, payload, nativeEvent) {
  const sessionState = payload.session_id ? turnState(cfg.runtime, payload.session_id) : null;
  const hasFailLock = Boolean(sessionState && sessionState.s.activeFailLock);
  const completedTools = (sessionState && Array.isArray(sessionState.s.completedToolsThisTurn)) ? sessionState.s.completedToolsThisTurn : [];

  const preGate = hardGates.evaluatePreToolHardGates({
    cfg, sessionState, toolName: payload.tool_name, toolInput: payload.tool_input,
    command: (payload.tool_input && payload.tool_input.command) || '',
    filePath: (payload.tool_input && payload.tool_input.file_path) || '',
    cwd: payload.cwd, artifactDir: payload.artifact_dir, compiledSnap: agy.readCompiledRulesSnapshot(cfg),
  });
  if (preGate.deny) return { deny: true, reason: preGate.reason };
  const hasSubagentCtx = Boolean(
    (payload.agent_id && String(payload.agent_id).trim())
    || (process.env.VESTIGE_PASSPORT && String(process.env.VESTIGE_PASSPORT).trim())
  );
  if (preGate.fastAllow && !hasSubagentCtx) return { allow: true };

  if (cfg.gate || cfg.enforceGuard || hasSubagentCtx) {
    if (!cfg.gate || cfg.gate === 'native') {
      const bin = agy.resolveFastHookBin(cfg) || cfg.vestigeBin;
      if (!bin || !fs.existsSync(bin)) {
        return { deny: true, reason: `Native Vestige gate binary missing at ${bin || 'vestige'}. Fail-closed: a missing gate is never permission to run.` };
      }
    }
    const gateRes = agy.runOperatorGate(cfg, payload, completedTools, cfg.runtime, sessionState);
    if (gateRes.deny) return gateRes;
  }

  const bashCmd = payload.tool_name === 'Bash' ? String((payload.tool_input && payload.tool_input.command) || '') : '';
  const postPolicy = hardGates.evaluatePostGateBridgePolicy({
    cfg, sessionState, toolName: payload.tool_name, toolInput: payload.tool_input,
    command: bashCmd, filePath: (payload.tool_input && payload.tool_input.file_path) || '',
    artifactDir: payload.artifact_dir, hasFailLock,
  });
  if (postPolicy.deny) return { deny: true, reason: postPolicy.reason };
  const { isSourceEdit, subagentOverwrite } = postPolicy;

  const rfxOut = await reflexRun(cfg, { ...payload, completed_tools: completedTools }, 'PreToolUse');
  const hso = (rfxOut && rfxOut.hookSpecificOutput) || {};
  if (hso.permissionDecision === 'deny' || rfxOut.permission === 'deny' || rfxOut.decision === 'deny') {
    return { deny: true, reason: hso.permissionDecisionReason || rfxOut.agent_message || rfxOut.reason || 'Vestige Reflex denied this call.' };
  }
  const rfxTimeoutDeny = hardGates.checkReflexTimeoutDeny(rfxOut, payload.tool_name, bashCmd, isSourceEdit, hasFailLock, sessionState);
  if (rfxTimeoutDeny) return { deny: true, reason: rfxTimeoutDeny };

  const mutGate = hardGates.evaluatePostReflexMutationGates({
    sessionState, toolName: payload.tool_name, toolInput: payload.tool_input,
    command: bashCmd, filePath: (payload.tool_input && payload.tool_input.file_path) || '', cwd: payload.cwd, isSourceEdit,
  });
  if (mutGate.deny) return { deny: true, reason: mutGate.reason };

  let updatedInput = hso.updatedInput || rfxOut.updated_input || (rfxOut.hookSpecificOutput && rfxOut.hookSpecificOutput.tool_input) || subagentOverwrite || null;
  if (updatedInput && subagentOverwrite) updatedInput = { ...updatedInput, ...subagentOverwrite };
  if (updatedInput && nativeEvent === 'beforeShellExecution' && typeof updatedInput.command === 'string') {
    updatedInput = { command: updatedInput.command };
  }

  const fenceDeny = hardGates.checkFenceContextDeny(agy.extractContext(rfxOut), isSourceEdit, sessionState, payload.cwd);
  if (fenceDeny) return { deny: true, reason: fenceDeny };

  return { allow: true, updatedInput, context: '', note: '' };
}

async function handlePostToolUse(cfg, payload, canonEvent, input) {
  const failed = canonEvent === 'PostToolUseFailure' || (typeof input.error === 'string' && input.error.length > 0);
  const resp = normalizeToolResponse(input, failed);
  payload.tool_response = resp;
  if (failed && typeof input.error === 'string') payload.error = input.error;
  const respFailed = Boolean(
    failed || resp.isError === true
    || (typeof resp.exit_code === 'number' && resp.exit_code !== 0)
    || (typeof resp.error === 'string' && resp.error.trim())
  );
  const rawOut = [
    resp.stdout, resp.stderr, resp.text, resp.llmContent, resp.file && resp.file.content,
    typeof resp.content === 'string' ? resp.content : (Array.isArray(resp.content) ? resp.content.map((c) => (c && c.text) || '').join('\n') : ''),
    input.output,
  ].filter((x) => typeof x === 'string' && x).join('\n');

  if (payload.session_id) {
    hardGates.settlePostToolState({
      payload, failed: respFailed, rawOut,
      sessionState: turnState(cfg.runtime, payload.session_id),
    });
  }
  if (!respFailed && payload.tool_name === 'Bash') agy.postCommitReceiptRun(cfg, payload, logError);
  await reflexRun(cfg, payload, respFailed ? 'PostToolUseFailure' : 'PostToolUse');
  return {};
}

async function handleStop(cfg, payload) {
  if (!payload.last_assistant_message && payload.transcript_path && typeof agy.readLastAssistantFromTranscript === 'function') {
    const fallbackMsg = agy.readLastAssistantFromTranscript(payload.transcript_path);
    if (fallbackMsg) payload.last_assistant_message = fallbackMsg;
  }
  const missionOut = agy.nativeMissionHookRun(cfg, 'Stop', payload, cfg.runtime || 'claude-code');
  const missionBlock = (missionOut && (
    ((missionOut.decision === 'deny' || missionOut.decision === 'block') && missionOut.reason)
    || (typeof missionOut.followup_message === 'string' && missionOut.followup_message)
    || (missionOut.cancel === true && missionOut.errorMessage)
    || (missionOut.permissionDecision === 'deny' && missionOut.permissionDecisionReason)
  )) || '';
  const rfxOut = missionBlock ? null : await reflexRun(cfg, payload, 'Stop');
  const rfxBlock = (rfxOut && rfxOut.decision === 'block' && rfxOut.reason) || '';
  const t = payload.session_id ? turnState(cfg.runtime, payload.session_id) : null;
  const reason = hardGates.evaluateStopHardGates({ sessionState: t, missionBlock, rfxBlock, rfxOut });
  const stopKey = (t && t.s.promptKey) || '__turn__';
  const blockCount = (t && t.s.stopBlockedPromptKey === stopKey) ? Number(t.s.stopBlockCount || 0) : 0;
  if (reason && (hardGates.isValveImmuneStopReason(reason) || blockCount < 3)) {
    if (t) { t.s.stopBlockedPromptKey = stopKey; t.s.stopBlockCount = blockCount + 1; t.save(t.s); }
    return { block: true, reason };
  }
  if (t) { t.s.turnCompleted = true; t.save(t.s); }
  await memoryContext(cfg, payload, 'turn');
  return {};
}

function formatRuntimeOutput(runtime, nativeEvent, canonEvent, res) {
  const dialect = DIALECT[runtime] || { style: 'claude', exit2BlocksPre: false };
  const eventLabel = nativeEvent || canonEvent;

  if (canonEvent === 'PreToolUse') {
    if (res.deny) {
      const reason = res.reason || 'Vestige denied this tool call.';
      if (dialect.exit2BlocksPre) return { exitCode: 2, stderr: reason, stdout: null };
      if (dialect.style === 'codex' || dialect.style === 'claude') {
        return { exitCode: 0, stdout: { hookSpecificOutput: { hookEventName: 'PreToolUse', permissionDecision: 'deny', permissionDecisionReason: reason } } };
      }
      if (dialect.style === 'cursor') return { exitCode: 0, stdout: { permission: 'deny', user_message: reason, agent_message: reason } };
      if (dialect.style === 'gemini' || dialect.style === 'antigravity') return { exitCode: 0, stdout: { decision: 'deny', reason } };
      if (dialect.style === 'copilot') return { exitCode: 0, stdout: { permissionDecision: 'deny', permissionDecisionReason: reason } };
      if (dialect.style === 'cline') return { exitCode: 0, stdout: { cancel: true, errorMessage: reason } };
      return { exitCode: 0, stdout: { deny: true, permission: 'deny', permissionDecision: 'deny', reason, errorMessage: reason } };
    }
    if (dialect.style === 'exit2' || dialect.style === 'cline') return { exitCode: 0, stdout: {} };
    if (dialect.style === 'codex' || dialect.style === 'claude') {
      return {
        exitCode: 0,
        stdout: res.updatedInput
          ? { hookSpecificOutput: { hookEventName: 'PreToolUse', permissionDecision: 'allow', updatedInput: res.updatedInput } }
          : {},
      };
    }
    if (dialect.style === 'cursor') return { exitCode: 0, stdout: { permission: 'allow', ...(res.updatedInput ? { updated_input: res.updatedInput } : {}) } };
    if (dialect.style === 'gemini') {
      return { exitCode: 0, stdout: res.updatedInput ? { hookSpecificOutput: { hookEventName: eventLabel, tool_input: res.updatedInput } } : {} };
    }
    if (dialect.style === 'copilot') return { exitCode: 0, stdout: res.updatedInput ? { modifiedArgs: res.updatedInput } : {} };
    if (dialect.style === 'antigravity') return { exitCode: 0, stdout: res.updatedInput ? { decision: 'allow', overwrite: res.updatedInput } : { decision: 'allow' } };
    return { exitCode: 0, stdout: { allow: true, permission: 'allow', ...(res.updatedInput ? { updatedInput: res.updatedInput, updated_input: res.updatedInput } : {}) } };
  }

  if (canonEvent === 'PermissionRequest') {
    if (dialect.style === 'codex' || dialect.style === 'claude') {
      return {
        exitCode: 0,
        stdout: { hookSpecificOutput: { hookEventName: 'PermissionRequest', decision: res.deny ? { behavior: 'deny', message: res.reason } : { behavior: 'allow' } } },
      };
    }
    return res.deny ? { exitCode: 2, stderr: res.reason || 'Vestige blocked PermissionRequest.', stdout: null } : { exitCode: 0, stdout: {} };
  }

  if (canonEvent === 'Stop' || canonEvent === 'SubagentStop' || canonEvent === 'PostToolBatch') {
    if (res.block && res.reason) {
      if (dialect.style === 'codex' || dialect.style === 'claude') return { exitCode: 0, stdout: { decision: 'block', reason: res.reason } };
      if (dialect.style === 'cursor') return { exitCode: 0, stdout: { followup_message: res.reason } };
      if (dialect.style === 'gemini') return { exitCode: 0, stdout: { decision: 'deny', reason: res.reason } };
      if (dialect.style === 'copilot') return { exitCode: 0, stdout: { permissionDecision: 'deny', permissionDecisionReason: res.reason } };
      if (dialect.style === 'cline') return { exitCode: 0, stdout: { cancel: true, errorMessage: res.reason } };
      if (dialect.style === 'antigravity') return { exitCode: 0, stdout: { decision: 'continue', reason: res.reason } };
      if (dialect.style === 'exit2') return { exitCode: 2, stderr: res.reason, stdout: null };
      return { exitCode: 0, stdout: { block: true, reason: res.reason, decision: 'block' } };
    }
    return { exitCode: 0, stdout: {} };
  }

  const ctx = res.context || '';
  if (dialect.style === 'cursor') {
    if (eventLabel === 'beforeSubmitPrompt') return { exitCode: 0, stdout: ctx ? { continue: true, additional_context: ctx } : { continue: true } };
    return { exitCode: 0, stdout: (ctx && ['sessionStart', 'postToolUse', 'postToolUseFailure'].includes(eventLabel)) ? { additional_context: ctx } : {} };
  }
  if (dialect.style === 'copilot' || dialect.style === 'sdk') return { exitCode: 0, stdout: ctx ? { additionalContext: ctx } : {} };
  if (dialect.style === 'cline') return { exitCode: 0, stdout: ctx ? { contextModification: ctx } : {} };
  if (dialect.style === 'exit2') return { exitCode: 0, stdout: {} };
  if (dialect.style === 'antigravity') return { exitCode: 0, stdout: ctx ? { injectSteps: [{ systemMessage: { systemMessage: ctx } }] } : {} };
  return { exitCode: 0, stdout: ctx ? { hookSpecificOutput: { hookEventName: eventLabel, additionalContext: ctx } } : {} };
}

async function runBridge({ runtime, eventFlag, configPath, input }) {
  const rt = normalizeRuntime(runtime);
  const cfg = loadConfig(rt, configPath);
  const nativeEvent = String(eventFlag || input.hook_event_name || input.hookEventName || input.hookName || input.trigger || input.event || '').trim();
  const canonEvent = normalizeEvent(rt, nativeEvent, input);
  const payload = toCanonicalPayload(rt, nativeEvent, canonEvent, input);
  logDebug(cfg, { runtime: rt, nativeEvent, canonEvent, tool: payload.tool_name, session: payload.session_id });

  let res = {};
  switch (canonEvent) {
    case 'SessionStart':
      res = await handleSessionStart(cfg, payload);
      break;
    case 'UserPromptSubmit':
    case 'PreInvocation':
      res = await handlePrompt(cfg, payload, input);
      break;
    case 'PreToolUse':
    case 'PermissionRequest':
      res = await handlePreToolUse(cfg, payload, nativeEvent);
      break;
    case 'PostToolUse':
    case 'PostToolUseFailure':
      res = await handlePostToolUse(cfg, payload, canonEvent, input);
      break;
    case 'PreCompact':
      await memoryContext(cfg, payload, 'compact');
      await reflexRun(cfg, payload, 'PreCompact');
      break;
    case 'PostCompact':
    case 'SubagentStart': {
      const batchOut = await reflexRun(cfg, payload, canonEvent);
      if (batchOut && (batchOut.decision === 'block' || batchOut.continue === false)) {
        res = { block: true, reason: String(batchOut.stopReason || batchOut.reason || 'Vestige PostToolBatch blocked further blind steps.') };
      }
      break;
    }
    case 'PostToolBatch': {
      const batchOut = await reflexRun(cfg, payload, 'PostToolBatch');
      if (payload.session_id) {
        const tBatch = turnState(cfg.runtime, payload.session_id);
        tBatch.s.batchSettledStep = (input && input.initialNumSteps !== undefined) ? input.initialNumSteps : -1;
        tBatch.s.lastBatchAt = Date.now();
        tBatch.save(tBatch.s);
      }
      if (batchOut && (batchOut.decision === 'block' || batchOut.continue === false)) {
        res = { block: true, reason: String(batchOut.stopReason || batchOut.reason || 'Vestige PostToolBatch blocked further blind steps.') };
      }
      break;
    }
    case 'SubagentStop': {
      const subStopOut = await reflexRun(cfg, payload, 'SubagentStop');
      const subReason = hardGates.evaluateStopHardGates({
        sessionState: payload.session_id ? turnState(cfg.runtime, payload.session_id) : null,
        missionBlock: '',
        rfxBlock: (subStopOut && subStopOut.decision === 'block' && subStopOut.reason) || '',
        rfxOut: subStopOut,
      });
      if (subReason) res = { block: true, reason: subReason };
      break;
    }
    case 'Stop':
      res = await handleStop(cfg, payload);
      break;
    case 'SessionEnd':
      await memoryContext(cfg, payload, 'end');
      await reflexRun(cfg, payload, 'SessionEnd');
      break;
    default:
      break;
  }
  if (cfg.enforce === false && res && (res.deny || res.block)) {
    res = { allow: true, context: res.context || '' };
  }
  return formatRuntimeOutput(rt, nativeEvent, canonEvent, res);
}

module.exports = {
  RUNTIME_ALIASES,
  DIALECT,
  normalizeRuntime,
  normalizeEvent,
  normalizeToolCall,
  toCanonicalPayload,
  formatRuntimeOutput,
  runBridge,
};

if (require.main === module) {
  const emitAndExit = ({ exitCode = 0, stdout = {}, stderr = '' }) => {
    if (stderr) process.stderr.write(stderr.endsWith('\n') ? stderr : `${stderr}\n`);
    const finish = () => process.exit(exitCode);
    if (stdout !== null && stdout !== undefined) process.stdout.write(`${JSON.stringify(stdout)}\n`, finish);
    else finish();
  };

  let stdinReadErr = '';
  const chunks = [];
  const buf = Buffer.alloc(65536);
  for (let retries = 0; retries < 50; ) {
    try {
      const n = fs.readSync(0, buf, 0, buf.length, null);
      if (n === 0) break;
      chunks.push(Buffer.from(buf.subarray(0, n)));
    } catch (err) {
      if (err && (err.code === 'EAGAIN' || err.code === 'EINTR')) {
        retries += 1;
        hardGates.sleepMsSync(2);
        continue;
      }
      if (err && err.code !== 'EOF') {
        stdinReadErr = err.code || err.message || 'stdin read error';
        if (process.env.VESTIGE_DEBUG_HOOK === '1') process.stderr.write(`[vestige-bridge] stdin read warning: ${stdinReadErr}\n`);
      }
      break;
    }
  }
  const raw = Buffer.concat(chunks).toString('utf8');
  let input = {};
  let parseErr = stdinReadErr && !raw ? stdinReadErr : '';
  if (raw && raw.trim()) {
    try {
      const parsed = JSON.parse(raw);
      if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) parseErr = 'stdin payload must be a JSON object';
      else input = parsed;
    } catch (e) {
      parseErr = (e && e.message) || 'invalid JSON';
    }
  }
  const rt = normalizeRuntime(RUNTIME_RAW);
  const canon = normalizeEvent(rt, EVENT_FLAG, input);
  const isGuardedEvent = !NO_ENFORCE_FLAG && (canon === 'PreToolUse' || canon === 'PermissionRequest' || canon === 'Stop' || canon === 'SubagentStop');
  if (isGuardedEvent && parseErr) {
    emitAndExit(formatRuntimeOutput(rt, EVENT_FLAG, canon, { deny: true, block: true, reason: `Vestige bridge stdin JSON unreadable (${parseErr}). Fail-closed.` }));
    return;
  }
  const selfDeadlineMs = Math.max(5000, Number(process.env.VESTIGE_BRIDGE_DEADLINE_MS || 25000));
  const selfTimer = setTimeout(() => {
    emitAndExit(isGuardedEvent
      ? formatRuntimeOutput(rt, EVENT_FLAG, canon, { deny: true, block: true, reason: `Vestige bridge timed out after ${selfDeadlineMs}ms. Fail-closed.` })
      : { exitCode: 0, stdout: {} });
  }, selfDeadlineMs);
  if (typeof selfTimer.unref === 'function') selfTimer.unref();
  runBridge({ runtime: RUNTIME_RAW, eventFlag: EVENT_FLAG, configPath: CONFIG_FLAG, input })
    .then((out) => { clearTimeout(selfTimer); emitAndExit(out); })
    .catch((e) => {
      clearTimeout(selfTimer);
      emitAndExit(isGuardedEvent
        ? formatRuntimeOutput(rt, EVENT_FLAG, canon, { deny: true, block: true, reason: `Vestige bridge error (${e && e.message}). Fail-closed.` })
        : { exitCode: 0, stdout: {} });
    });
}
