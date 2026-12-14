#!/usr/bin/env node
'use strict';
// Vestige Universal Multi-Runtime Hook Bridge.
//
// Translates native lifecycle & tool-call payloads from 23+ AI agent runtimes into Vestige's
// canonical kernel contract (Operator Gate + Rust Reflex + Zero-Prompt Recall + Call Coach
// CC-001..CC-013 + 6-Tool Cognitive Autopilot + Silent Watcher + Post-Commit Receipt + Auto-Save),
// and formats decisions back into each host's exact schema and exit-code contract.
//
// Usage:
//   node vestige-bridge.cjs --runtime <runtime> [--event <event>] [--config <bridge.json>] [--exit-code]
//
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
const agy = require('./agy-bridge.cjs');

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
  agy: 'antigravity',
  antigravity: 'antigravity',
  claude: 'claude-code',
  'claude-code': 'claude-code',
  xcode: 'claude-code',
  codex: 'codex',
  'codex-cli': 'codex',
  cursor: 'cursor',
  gemini: 'gemini-cli',
  'gemini-cli': 'gemini-cli',
  copilot: 'copilot',
  vscode: 'copilot',
  'vs-code': 'copilot',
  'copilot-cli': 'copilot',
  windsurf: 'windsurf',
  devin: 'devin',
  opencode: 'opencode',
  cline: 'cline',
  kiro: 'kiro',
  factory: 'factory-droid',
  'factory-droid': 'factory-droid',
  droid: 'factory-droid',
  'roo-code': 'roo-code',
  roo: 'roo-code',
  'kilo-code': 'kilo-code',
  kilo: 'kilo-code',
  goose: 'goose',
  crush: 'crush',
  openhands: 'openhands',
  openclaw: 'openclaw',
  'amazon-q': 'amazon-q',
  q: 'amazon-q',
  continue: 'continue',
  zed: 'zed',
  amp: 'amp',
  aider: 'aider',
  python: 'python-sdks',
  'python-sdks': 'python-sdks',
  crewai: 'python-sdks',
  langchain: 'python-sdks',
  'openai-agents': 'python-sdks',
};

function normalizeRuntime(raw) {
  const key = String(raw || 'claude-code').trim().toLowerCase();
  return RUNTIME_ALIASES[key] || key;
}

const EVENT_MAP = {
  // Canonical / Claude / Codex / Devin / Factory / OpenHands / Goose / Crush / Kiro
  SessionStart: 'SessionStart',
  sessionStart: 'SessionStart',
  session_start: 'SessionStart',
  TaskStart: 'SessionStart',
  agentSpawn: 'SessionStart',
  UserPromptSubmit: 'UserPromptSubmit',
  userPromptSubmitted: 'UserPromptSubmit',
  userPromptSubmit: 'UserPromptSubmit',
  BeforeAgent: 'UserPromptSubmit',
  beforeSubmitPrompt: 'UserPromptSubmit',
  pre_user_prompt: 'UserPromptSubmit',
  PreToolUse: 'PreToolUse',
  preToolUse: 'PreToolUse',
  BeforeTool: 'PreToolUse',
  beforeShellExecution: 'PreToolUse',
  beforeMCPExecution: 'PreToolUse',
  beforeReadFile: 'PreToolUse',
  pre_read_code: 'PreToolUse',
  pre_write_code: 'PreToolUse',
  pre_run_command: 'PreToolUse',
  pre_mcp_tool_use: 'PreToolUse',
  before_tool_call: 'PreToolUse',
  'tool.execute.before': 'PreToolUse',
  PermissionRequest: 'PermissionRequest',
  PostToolUse: 'PostToolUse',
  postToolUse: 'PostToolUse',
  AfterTool: 'PostToolUse',
  afterShellExecution: 'PostToolUse',
  afterMCPExecution: 'PostToolUse',
  afterFileEdit: 'PostToolUse',
  post_write_code: 'PostToolUse',
  post_run_command: 'PostToolUse',
  post_mcp_tool_use: 'PostToolUse',
  PostFileSave: 'PostToolUse',
  after_tool_call: 'PostToolUse',
  'tool.execute.after': 'PostToolUse',
  PostToolUseFailure: 'PostToolUseFailure',
  postToolUseFailure: 'PostToolUseFailure',
  errorOccurred: 'PostToolUseFailure',
  Interrupt: 'PostToolUseFailure',
  PreCompact: 'PreCompact',
  preCompact: 'PreCompact',
  PreCompress: 'PreCompact',
  'experimental.session.compacting': 'PreCompact',
  PostCompact: 'PostCompact',
  SubagentStart: 'SubagentStart',
  subagentStart: 'SubagentStart',
  SubagentStop: 'SubagentStop',
  subagentStop: 'SubagentStop',
  Stop: 'Stop',
  stop: 'Stop',
  AfterAgent: 'Stop',
  agentStop: 'Stop',
  afterAgentResponse: 'Stop',
  post_cascade_response: 'Stop',
  TaskComplete: 'Stop',
  SessionEnd: 'SessionEnd',
  sessionEnd: 'SessionEnd',
  TaskCancel: 'SessionEnd',
  PostInvocation: 'PostToolBatch',
  PostToolBatch: 'PostToolBatch',
};

const REFLEX_CLIENT_FOR_RUNTIME = {
  antigravity: 'claude',
  'claude-code': 'claude',
  codex: 'codex',
  cursor: 'cursor',
  'gemini-cli': 'gemini',
  copilot: 'copilot',
  windsurf: 'windsurf',
  devin: 'devin',
  opencode: 'opencode',
  cline: 'cline',
  kiro: 'kiro',
  'factory-droid': 'factory-droid',
  'roo-code': 'roo-code',
  'kilo-code': 'kilo-code',
  goose: 'goose',
  crush: 'crush',
  openhands: 'openhands',
  openclaw: 'openclaw',
  'amazon-q': 'amazon-q',
  continue: 'continue',
  zed: 'zed',
  amp: 'amp',
  aider: 'aider',
  'python-sdks': 'python-sdks',
};

// Runtime capability flags verified against 2026 official docs and repo port specs.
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

function resolveHome(p) {
  return typeof p === 'string' ? p.replace(/^~(?=$|[\\/])/, os.homedir()) : p;
}

function firstExisting(candidates) {
  for (const c of candidates) {
    if (c && fs.existsSync(c)) return c;
  }
  return '';
}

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
        try {
          if (fs.existsSync(cand) && fs.statSync(cand).isFile()) return cand;
        } catch {}
      }
    }
  }
  return '';
}

function loadConfig(runtime, explicitConfig) {
  const home = os.homedir();
  const cfgPath = explicitConfig
    || process.env.VESTIGE_BRIDGE_CONFIG
    || firstExisting([
      path.join(HERE, 'bridge.json'),
      path.join(home, '.vestige', 'memory', 'bridge.json'),
      path.join(home, '.gemini', 'config', 'plugins', 'vestige', 'bridge', 'bridge.json'),
    ]);
  let cfg = {};
  if (cfgPath && fs.existsSync(cfgPath)) {
    cfg = JSON.parse(fs.readFileSync(cfgPath, 'utf8'));
  }

  const memCfgPath = resolveHome(
    cfg.memoryConfig
    || process.env.VESTIGE_MEMORY_CONFIG
    || firstExisting([
      path.join(home, '.vestige', 'memory', 'config.json'),
      path.join(home, '.gemini', 'config', 'plugins', 'vestige', 'bridge', 'memory-config.json'),
    ])
  );
  let memCfg = {};
  if (memCfgPath && fs.existsSync(memCfgPath)) {
    try { memCfg = JSON.parse(fs.readFileSync(memCfgPath, 'utf8')); } catch {}
  }

  const mcpBinary = memCfg.binary
    || process.env.VESTIGE_MCP_PATH
    || findExecutable(['vestige-mcp']);
  const triggersPath = memCfg.triggers
    || firstExisting([
      path.join(home, '.vestige', 'memory', 'triggers.json'),
      path.join(home, '.vestige', 'antigravity', 'triggers.json'),
    ]);
  const dataDir = resolveHome(
    cfg.dataDir
    || process.env.VESTIGE_DATA_DIR
    || hardGates.defaultPlatformDataDir(home, process.platform, process.env)
  );

  // Ephemeral runtime config in case user copied only hooks/runtimes/<host> without running setup.
  let effectiveMemCfgPath = memCfgPath;
  let effectiveMemCfg = memCfg;
  if (!effectiveMemCfg.binary && mcpBinary) {
    const tmpDir = path.join(home, '.vestige', 'runtimes', runtime);
    fs.mkdirSync(tmpDir, { recursive: true });
    const trigFile = triggersPath || path.join(tmpDir, 'triggers.json');
    if (!triggersPath) {
      const { defaults } = require(firstExisting([
        path.join(HERE, '..', 'lib', 'memory-triggers.cjs'),
        path.join(HERE, 'lib', 'memory-triggers.cjs'),
      ]));
      fs.writeFileSync(trigFile, JSON.stringify(defaults, null, 2));
    }
    effectiveMemCfg = {
      version: '7.2.1',
      binary: mcpBinary,
      binaryArgs: dataDir ? ['--data-dir', dataDir] : [],
      triggers: trigFile,
      deadlineMs: cfg.memoryDeadlineMs || 6000,
    };
    effectiveMemCfgPath = path.join(tmpDir, 'memory-config.json');
    fs.writeFileSync(effectiveMemCfgPath, JSON.stringify(effectiveMemCfg, null, 2));
  }

  const defaultGate = cfg.gate === 'native'
    ? 'native'
    : firstExisting([
        process.env.OPERATOR_GATE_PY,
        cfg.gate ? resolveHome(cfg.gate) : '',
      ]) || (cfg.gate ? resolveHome(cfg.gate) : (process.env.VESTIGE_GUARD === '1' ? 'native' : ''));
  const enforceGuard = cfg.requireGate !== undefined
    ? Boolean(cfg.requireGate)
    : Boolean(cfg.gate || process.env.OPERATOR_GATE_PY || process.env.VESTIGE_GUARD === '1');

  const resolvedHooksDir = cfg.hooksDir
    ? resolveHome(cfg.hooksDir)
    : (fs.existsSync(path.join(HERE, 'reflex.cjs')) ? HERE : path.join(HERE, 'hooks'));

  return {
    runtime,
    python: cfg.python || process.env.OPERATOR_PYTHON || (process.platform === 'win32' ? (findExecutable(['python', 'python3']) || 'python') : (findExecutable(['python3', 'python']) || 'python3')),
    gate: defaultGate,
    enforceGuard,
    vestigeBin: resolveHome(cfg.vestigeBin || process.env.VESTIGE_BIN || findExecutable(['vestige']) || (process.platform === 'win32' ? 'vestige.exe' : 'vestige')),
    hookBin: resolveHome(cfg.hookBin || process.env.VESTIGE_HOOK_BIN || findExecutable(['vestige-hook']) || ''),
    dataDir,
    extraDataDirs: Array.isArray(cfg.extraDataDirs) ? cfg.extraDataDirs.map(resolveHome).filter(Boolean) : [],
    memoryConfig: effectiveMemCfgPath,
    memCfg: effectiveMemCfg,
    hooksDir: resolvedHooksDir,
    gateTimeoutMs: cfg.gateTimeoutMs || 10000,
    memoryDeadlineMs: cfg.memoryDeadlineMs || 12000,
    reflexDeadlineMs: cfg.reflexDeadlineMs || 10000,
    capsuleTimeoutMs: cfg.capsuleTimeoutMs || 6000,
    enforce: !NO_ENFORCE_FLAG && cfg.enforce !== false && effectiveMemCfg.enforce !== false,
    debug: Boolean(cfg.debug || process.env.VESTIGE_HOOK_DEBUG === '1'),
    configPath: cfgPath,
  };
}

function stateRoot(runtime) {
  return path.join(os.homedir(), '.vestige', 'runtimes', runtime);
}

function turnState(runtime, session) {
  return hardGates.createTurnState(stateRoot(runtime), session);
}

function logDebug(cfg, record) {
  if (!cfg || !cfg.debug) return;
  try {
    const dir = stateRoot(cfg.runtime);
    fs.mkdirSync(dir, { recursive: true });
    const file = path.join(dir, 'bridge.log');
    if (fs.existsSync(file) && fs.statSync(file).size > 2 * 1024 * 1024) fs.renameSync(file, file + '.1');
    fs.appendFileSync(file, JSON.stringify({ t: new Date().toISOString(), ...record }) + '\n');
  } catch {}
}

function logError(cfg, scope, message) {
  try {
    const dir = stateRoot((cfg && cfg.runtime) || 'generic');
    fs.mkdirSync(dir, { recursive: true });
    const file = path.join(dir, 'errors.log');
    if (fs.existsSync(file) && fs.statSync(file).size > 256 * 1024) fs.renameSync(file, file + '.1');
    fs.appendFileSync(file, `${new Date().toISOString()} ${scope}: ${message}\n`);
  } catch {}
  logDebug(cfg, { errorScope: scope, error: message });
}

function parseMaybeJsonObj(raw) {
  if (raw && typeof raw === 'object' && !Array.isArray(raw)) return raw;
  if (typeof raw === 'string' && raw.trim()) {
    try {
      const parsed = JSON.parse(raw);
      if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) return parsed;
    } catch {}
  }
  return {};
}

function normalizeEvent(runtime, explicitEvent, input) {
  const native = String(explicitEvent || input.hook_event_name || input.hookEventName || input.hookName || input.trigger || input.event || '').trim();
  if (runtime === 'antigravity' && native === 'PreInvocation') return 'PreInvocation';
  if (EVENT_MAP[native]) return EVENT_MAP[native];
  // Case-insensitive lookup fallback
  const low = native.toLowerCase();
  for (const [k, v] of Object.entries(EVENT_MAP)) {
    if (k.toLowerCase() === low) return v;
  }
  if (input && (input.toolCall || input.tool_name || input.toolName || input.tool_info || input.tool_call || input.preToolUse)) {
    return (input.tool_response || input.toolResult || input.postToolUse || input.result_json !== undefined) ? 'PostToolUse' : 'PreToolUse';
  }
  return native || 'SessionStart';
}

function normalizeToolCall(runtime, nativeEvent, input) {
  // 1. Antigravity camelCase toolCall
  if (input.toolCall) {
    return agy.toClaudeTool(input.toolCall);
  }

  // 2. Windsurf `tool_info` payloads (`command_line`, `file_path`, `mcp_server_name`)
  if (input.tool_info && typeof input.tool_info === 'object') {
    const ti = input.tool_info;
    const ne = String(nativeEvent || '').toLowerCase();
    if (ne.includes('command') || typeof ti.command_line === 'string') {
      return { tool_name: 'Bash', tool_input: { command: String(ti.command_line || ti.command || ''), ...(ti.cwd ? { cwd: ti.cwd } : {}) } };
    }
    if (ne.includes('read')) {
      return { tool_name: 'Read', tool_input: { file_path: String(ti.file_path || '') } };
    }
    if (ne.includes('write')) {
      return { tool_name: Array.isArray(ti.edits) ? 'Edit' : 'Write', tool_input: { file_path: String(ti.file_path || ''), ...(Array.isArray(ti.edits) ? { edits: ti.edits } : {}) } };
    }
    if (ti.mcp_server_name && ti.mcp_tool_name) {
      const cleanArgs = parseMaybeJsonObj(ti.mcp_tool_arguments);
      if (/vestige/i.test(String(ti.mcp_server_name))) {
        return { tool_name: `mcp__vestige__${ti.mcp_tool_name}`, tool_input: cleanArgs };
      }
      return { tool_name: `mcp__${ti.mcp_server_name}__${ti.mcp_tool_name}`, tool_input: cleanArgs };
    }
  }

  // 3. Cline (`tool_call: { name, input }` or `preToolUse: { toolName, parameters }`)
  if (input.tool_call || input.preToolUse || input.postToolUse) {
    const tc = input.tool_call || input.preToolUse || input.postToolUse;
    const rawName = String(tc.name || tc.toolName || '');
    const rawArgs = parseMaybeJsonObj(tc.input ?? tc.parameters);
    const lname = rawName.toLowerCase();
    if (lname === 'run_commands' || lname === 'execute_command') {
      const cmd = typeof rawArgs.command === 'string' ? rawArgs.command : (Array.isArray(rawArgs.commands) ? rawArgs.commands.join(' && ') : String(rawArgs.cmd || ''));
      return { tool_name: 'Bash', tool_input: { command: cmd } };
    }
    if (lname === 'write_to_file') {
      return { tool_name: 'Write', tool_input: { file_path: String(rawArgs.path || rawArgs.file_path || ''), content: String(rawArgs.content || '') } };
    }
    if (/^(apply_diff|replace_in_file|search_and_replace|insert_content)$/.test(lname)) {
      return { tool_name: 'Edit', tool_input: { file_path: String(rawArgs.path || rawArgs.file_path || ''), ...rawArgs } };
    }
    if (lname === 'read_file' || lname === 'read_files') {
      const firstFromArr = (arr) => Array.isArray(arr) && arr.length > 0
        ? (typeof arr[0] === 'string' ? arr[0] : (arr[0] && (arr[0].file_path || arr[0].path))) || ''
        : '';
      const fp = rawArgs.path || rawArgs.file_path || firstFromArr(rawArgs.paths) || firstFromArr(rawArgs.files) || '';
      return { tool_name: 'Read', tool_input: { ...rawArgs, file_path: String(fp) } };
    }
    if (lname === 'use_mcp_tool' && rawArgs.tool_name) {
      if (/vestige/i.test(String(rawArgs.server_name || ''))) {
        return { tool_name: `mcp__vestige__${rawArgs.tool_name}`, tool_input: parseMaybeJsonObj(rawArgs.arguments) };
      }
      return { tool_name: `mcp__${rawArgs.server_name || 'mcp'}__${rawArgs.tool_name}`, tool_input: parseMaybeJsonObj(rawArgs.arguments) };
    }
    return { tool_name: rawName, tool_input: rawArgs };
  }

  // 4. Cursor specialized hooks (`beforeShellExecution`, `beforeMCPExecution`, `beforeReadFile`, `afterFileEdit`)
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
  if (ne === 'beforeReadFile' || ne === 'beforeTabFileRead') {
    return { tool_name: 'Read', tool_input: { file_path: String(input.file_path || '') } };
  }
  if (ne === 'afterFileEdit' || ne === 'afterTabFileEdit' || ne === 'PostFileSave') {
    return { tool_name: 'Edit', tool_input: { file_path: String(input.file_path || input.path || '') } };
  }

  // 5. Generic (`Claude`, `Codex`, `Gemini CLI`, `Copilot`, `Factory Droid`, `Devin`, `Goose`, `Crush`, `OpenHands`, `OpenCode`)
  const rawName = String(input.tool_name || input.toolName || input.tool || '');
  const ti = parseMaybeJsonObj(input.tool_input ?? input.toolArgs ?? input.args ?? input.arguments ?? input.params ?? (typeof input.command === 'string' ? { command: input.command } : {}));
  const srvName = String(input.mcp_context?.server_name || input.mcp_server_name || '');
  const lname = rawName.toLowerCase();

  // MCP vestige normalization across underscores/colons/slashes
  const mcpDouble = /^mcp__([^_]+(?:_[^_]+)*)__(.+)$/.exec(rawName);
  if (mcpDouble && /vestige/i.test(mcpDouble[1])) {
    return { tool_name: `mcp__vestige__${mcpDouble[2]}`, tool_input: ti };
  }
  const mcpSingle = /^mcp_vestige(?:_vestige)?_(.+)$/i.exec(rawName) || /^vestige[:./](.+)$/i.exec(rawName);
  if (mcpSingle) {
    return { tool_name: `mcp__vestige__${mcpSingle[1]}`, tool_input: ti };
  }
  if (/vestige/i.test(srvName) && rawName) {
    return { tool_name: `mcp__vestige__${rawName.replace(/^mcp__[^_]+__/, '')}`, tool_input: ti };
  }

  // Canonical shell tools across hosts (Bash, bash, Execute, run_shell_command, shell, run_command, execute_command, exec_command, run_terminal_cmd)
  if (/^(?:bash|execute|execute_command|execute_bash|exec|exec_command|shell|shell_command|run_shell_command|run_command|run_commands|run_terminal_cmd|local_shell|terminal|powershell)$/i.test(lname) ||
      (lname === 'apply_patch' && typeof ti.command === 'string')) {
    return { tool_name: 'Bash', tool_input: { ...ti, command: String(ti.command || ti.cmd || ti.command_line || input.command || '') } };
  }

  // File write/edit tools
  if (/^(?:edit|edit_file|editfile|replace|replace_file_content|multi_replace_file_content|str_replace_editor|apply_patch|apply_diff|replace_in_file|search_and_replace|insert_content|multiedit|multi_edit|notebookedit|notebook_edit)$/i.test(lname)) {
    const patchPaths = hardGates.extractCandidatePaths(ti, '');
    const fp = ti.file_path || ti.path || ti.target_file || ti.TargetFile || patchPaths[0] || '';
    const extraNew = [];
    const extraOld = [];
    if (Array.isArray(ti.edits)) {
      for (const e of ti.edits) {
        if (!e || typeof e !== 'object') continue;
        const n = e.new_string ?? e.new_text ?? e.content ?? e.ReplacementContent;
        const o = e.old_string ?? e.old_text ?? e.TargetContent;
        if (typeof n === 'string' && n) extraNew.push(n);
        if (typeof o === 'string' && o) extraOld.push(o);
      }
    }
    if (Array.isArray(ti.ReplacementChunks)) {
      for (const c of ti.ReplacementChunks) {
        if (!c || typeof c !== 'object') continue;
        if (typeof c.ReplacementContent === 'string' && c.ReplacementContent) extraNew.push(c.ReplacementContent);
        if (typeof c.TargetContent === 'string' && c.TargetContent) extraOld.push(c.TargetContent);
      }
    }
    return {
      tool_name: 'Edit',
      tool_input: {
        ...ti,
        file_path: String(fp),
        ...(!ti.new_string && extraNew.length ? { new_string: extraNew.join('\n') } : {}),
        ...(!ti.old_string && extraOld.length ? { old_string: extraOld.join('\n') } : {}),
      },
    };
  }
  if (/^(?:write|write_file|writefile|write_to_file|create|create_file)$/i.test(lname)) {
    const fp = ti.file_path || ti.path || ti.target_file || ti.TargetFile || '';
    return { tool_name: 'Write', tool_input: { ...ti, file_path: String(fp) } };
  }

  // Search / directory exploration tools
  if (/^(?:grep|grep_search|ripgrep|search_files|find_in_files)$/i.test(lname)) {
    return { tool_name: 'Grep', tool_input: { ...ti, file_path: String(ti.file_path || ti.path || ti.SearchPath || ti.search_path || ti.SearchDirectory || ti.search_directory || ti.glob || ti.pattern || '') } };
  }
  if (/^(?:glob|find_by_name|list_dir|list_files|list_code_definition_names|list)$/i.test(lname)) {
    return { tool_name: 'Glob', tool_input: { ...ti, file_path: String(ti.file_path || ti.path || ti.SearchDirectory || ti.search_directory || ti.DirectoryPath || ti.directory_path || ti.root || ti.pattern || '') } };
  }

  // File read tools
  if (/^(?:read|read_file|read_files|read_many_files|view|view_file|cat)$/i.test(lname)) {
    const readPaths = hardGates.extractCandidatePaths(ti, '');
    const fp = ti.file_path || ti.path || ti.TargetFile || ti.target_file || readPaths[0] || '';
    return { tool_name: 'Read', tool_input: { ...ti, file_path: String(fp) } };
  }

  // Subagent delegation tools (enables CC-014/CC-015 parity across Claude/Codex/Cursor/Gemini)
  if (/^(?:invoke_subagent|task|agent)$/i.test(lname)) {
    return { tool_name: 'invoke_subagent', tool_input: ti };
  }

  if (rawName) return { tool_name: rawName, tool_input: ti };
  return null;
}

function normalizeToolResponse(input, failedHint) {
  const failed = Boolean(failedHint || (typeof input.error === 'string' && input.error.length > 0));
  let resp = input.tool_response ?? input.toolResult ?? input.result ?? null;
  if (typeof resp === 'string') {
    try { resp = JSON.parse(resp); } catch { resp = { stdout: resp }; }
  }
  if (typeof input.result_json === 'string' && input.result_json.trim()) {
    try {
      const rj = JSON.parse(input.result_json);
      resp = rj && typeof rj === 'object' ? rj : { stdout: input.result_json };
    } catch {
      resp = { stdout: input.result_json };
    }
  }
  if (!resp || typeof resp !== 'object') {
    resp = {};
  }
  // Gemini CLI wraps MCP/tool text inside llmContent; unwrap JSON if present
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
    input.session_id || input.sessionId || input.conversation_id || input.conversationId ||
    input.trajectory_id || input.taskId || 'default'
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
      input.tool_use_id || input.toolUseId || input.call_id ||
      (input.toolCall && input.toolCall.id) || (input.tool_call && input.tool_call.id) ||
      `${runtime}-${session.slice(0, 8)}-${crypto.createHash('sha256').update(JSON.stringify({ t: tc.tool_name, i: tc.tool_input })).digest('hex').slice(0, 10)}`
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
  if (typeof subId === 'string' && subId.trim()) {
    out.agent_id = subId.trim();
  }
  return out;
}

function shim(cfg, name) {
  return require(path.join(cfg.hooksDir, name));
}

async function reflexRun(cfg, payload, event) {
  const prevSurface = process.env.VESTIGE_REFLEX_SURFACE_ERROR;
  process.env.VESTIGE_REFLEX_SURFACE_ERROR = '1';
  try {
    const reflex = shim(cfg, 'reflex.cjs');
    const out = await reflex.run({
      client: REFLEX_CLIENT_FOR_RUNTIME[cfg.runtime] || 'claude',
      configFile: cfg.memoryConfig,
      eventFlag: event,
      input: { ...payload, hook_event_name: event },
      deadlineMs: cfg.reflexDeadlineMs,
      enforceFlag: cfg.enforce !== false,
    }) || {};
    if (out && out._reflexError) {
      logError(cfg, `reflex-${event}`, out._reflexError);
      return { _reflexFailed: true, _reflexError: out._reflexError };
    }
    return out;
  } catch (e) {
    const msg = String((e && e.message) || e);
    logError(cfg, `reflex-${event}`, msg);
    return { _reflexFailed: true, _reflexError: msg };
  } finally {
    if (prevSurface === undefined) delete process.env.VESTIGE_REFLEX_SURFACE_ERROR;
    else process.env.VESTIGE_REFLEX_SURFACE_ERROR = prevSurface;
  }
}

function compactMemoryText(text, maxChars = 1400) {
  if (!text) return '';
  const seen = new Set();
  const out = [];
  const HDR = "Vestige memory summaries (call recall(handle='<id>') for full text):";
  for (const rawLine of String(text).split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line || line.startsWith('Save new durable facts using remember')) continue;
    if (line.startsWith('Vestige local memory candidates.')) {
      if (!seen.has(HDR)) { seen.add(HDR); out.push(HDR); }
      continue;
    }
    if (line.startsWith('{')) {
      try {
        const obj = JSON.parse(line);
        if (obj.backfill_receipt && obj.memory_id) {
          const whyClean = String(obj.reason || '').trim().slice(0, 140);
          const rsbLine = `- [RSB Backfill ${obj.backfill_receipt}] ${obj.memory_id}${whyClean ? ': ' + whyClean : ''}`;
          if (!seen.has(rsbLine)) { seen.add(rsbLine); out.push(rsbLine); }
          continue;
        }
        if (obj.id && typeof obj.text === 'string') {
          const clean = obj.text.replace(/\s+/g, ' ').trim();
          const summary = clean.length > 200 ? clean.slice(0, 197).trimEnd() + '...' : clean;
          const bullet = `- ${obj.id}${obj.date ? ` [${obj.date}]` : ''}: ${summary}`;
          if (!seen.has(bullet)) { seen.add(bullet); out.push(bullet); }
          continue;
        }
      } catch {}
    }
    const clipped = line.length > 360 ? line.slice(0, 357).trimEnd() + '...' : line;
    if (!seen.has(clipped)) { seen.add(clipped); out.push(clipped); }
  }
  while (out.length && out[out.length - 1] === HDR) out.pop();
  return packLines(out.join('\n'), maxChars);
}

async function memoryContext(cfg, payload, hookEvent, maxChars = 1400) {
  if (!cfg.memoryConfig || !fs.existsSync(cfg.memoryConfig)) return '';
  try {
    const memory = shim(cfg, 'memory.cjs');
    const client = ['claude', 'codex', 'gemini', 'cursor'].includes(REFLEX_CLIENT_FOR_RUNTIME[cfg.runtime])
      ? REFLEX_CLIENT_FOR_RUNTIME[cfg.runtime]
      : 'claude';
    const out = await memory.run({
      event: hookEvent,
      client: 'claude', // get canonical additionalContext so compactMemoryText works uniformly across all runtimes
      configFile: cfg.memoryConfig,
      input: { ...payload, source_client: client },
      deadlineMs: cfg.memoryDeadlineMs,
    });
    const raw = (out && out.hookSpecificOutput && out.hookSpecificOutput.additionalContext) || '';
    return compactMemoryText(raw, maxChars);
  } catch (e) {
    const msg = String((e && e.message) || e);
    logError(cfg, `memory-${hookEvent}`, msg);
    return '';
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
      const timer = setTimeout(() => { try { child.kill(); } catch {} finish(false, stdout); }, timeoutMs);
      child.stdout.on('data', (chunk) => { if (stdout.length < 1024 * 1024) stdout += chunk.toString('utf8'); });
      child.on('error', () => { clearTimeout(timer); finish(false, ''); });
      child.on('close', (code) => { clearTimeout(timer); finish(code === 0, stdout); });
      child.stdin.end(input || '');
    } catch {
      finish(false, '');
    }
  });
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
    const out = String(r.stdout || '').trim();
    if (!out) return '';
    const parsed = JSON.parse(out);
    const raw = (parsed && parsed.hookSpecificOutput && parsed.hookSpecificOutput.additionalContext) || '';
    return agy.compactCapsule(raw, 1100);
  } catch {
    return '';
  }
}

async function openRpc(cfg, timeoutMs = 2000) {
  const { rpc } = shim(cfg, 'memory.cjs');
  const mc = cfg.memCfg || {};
  if (!mc.binary) return null;
  const baseArgs = Array.isArray(mc.binaryArgs) ? mc.binaryArgs : [];
  const rpcArgs = baseArgs.includes('--control-plane') ? baseArgs : [...baseArgs, '--control-plane'];
  const client = rpc(mc.binary, rpcArgs, timeoutMs, {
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
    if (!lines.length) return '';
    const body = `Active Intentions & Plans:\n${lines.join('\n')}`;
    return body.length > maxChars ? body.slice(0, maxChars - 3).trimEnd() + '...' : body;
  } catch {
    return '';
  } finally {
    if (client) try { client.close(); } catch {}
  }
}

function postCommitReceiptRun(cfg, payload) {
  if (!cfg.vestigeBin || !fs.existsSync(cfg.vestigeBin)) return;
  const cmd = String((payload.tool_input && payload.tool_input.command) || '');
  if (!agy.isGitCommitCommand(cmd)) return;
  const repoDir = agy.extractGitRepoFromCommand(cmd, payload.cwd);
  try {
    spawnSync(cfg.vestigeBin, ['--data-dir', cfg.dataDir, 'hook', 'post-commit', '--repo', repoDir], {
      encoding: 'utf8', timeout: 5000, maxBuffer: 512 * 1024, windowsHide: true,
    });
  } catch (e) {
    logError(cfg, 'post-commit', String(e && e.message));
  }
}

function extractContext(out) {
  return (out && out.hookSpecificOutput && out.hookSpecificOutput.additionalContext)
    || (out && out.additional_context)
    || (out && out.additionalContext)
    || '';
}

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

// ---------------------------------------------------------------- canonical handlers

function isLiveDaemonEndpoint(dataDir) {
  if (!dataDir) return false;
  try {
    const raw = fs.readFileSync(path.join(dataDir, '.serve.endpoint'), 'utf8').trim();
    const parts = raw.split(/\s+/);
    if (parts.length !== 3) return false;
    const pid = Number(parts[2]);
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
  const hasLiveDaemon = isLiveDaemonEndpoint(cfg.dataDir);
  let capsule, intentions, mem, rfxOut;
  if (hasLiveDaemon) {
    [capsule, intentions, mem, rfxOut] = await Promise.all([
      capsuleRunAsync(cfg, startSource, payload.cwd),
      intentionsStartContext(cfg, 750),
      memoryContext(cfg, startPayload, 'session', 800),
      reflexRun(cfg, startPayload, 'SessionStart'),
    ]);
  } else {
    // Cold start without a running daemon: serialize Strata store readers so concurrent
    // child processes never contend on exclusive Windows file locks.
    capsule = await capsuleRunAsync(cfg, startSource, payload.cwd);
    rfxOut = await reflexRun(cfg, startPayload, 'SessionStart');
    mem = await memoryContext(cfg, startPayload, 'session', 800);
    intentions = await intentionsStartContext(cfg, 750);
  }
  const rfx = packLines(extractContext(rfxOut), 450);
  const context = packLines([intentions, capsule, rfx, mem].filter(Boolean).join('\n\n'), 2400);
  if (payload.session_id && (intentions || context)) {
    const t = turnState(cfg.runtime, payload.session_id);
    if (intentions) { t.s.intentionsShown = true; t.s.hasActiveIntention = true; }
    if (context) t.s.sessionBooted = true;
    t.save(t.s);
  }
  return { context };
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

function nativeMissionHookRun(cfg, event, payload) {
  const hookBin = resolveFastHookBin(cfg);
  const bin = hookBin || cfg.vestigeBin;
  if (!bin || !fs.existsSync(bin)) return null;
  const dataDirArgs = cfg && cfg.dataDir ? ['--data-dir', cfg.dataDir] : [];
  const receiptArgs = String(event).toLowerCase() === 'stop' ? [] : ['--no-receipt'];
  const args = hookBin
    ? ['dispatch', cfg.runtime || 'claude-code', event, ...dataDirArgs, ...receiptArgs]
    : ['hook', 'dispatch', cfg.runtime || 'claude-code', event, ...dataDirArgs, ...receiptArgs];
  try {
    const r = spawnSync(bin, args, {
      input: JSON.stringify(payload),
      encoding: 'utf8',
      timeout: 4000,
      maxBuffer: 256 * 1024,
      env: resolveExtraDataDirsEnv(cfg),
      windowsHide: true,
    });
    const out = String(r.stdout || '').trim();
    if (out) return JSON.parse(out);
    if (r.status === 2 && String(r.stderr || '').trim()) {
      return { decision: 'block', reason: String(r.stderr || '').trim() };
    }
    return null;
  } catch {
    return null;
  }
}

async function handlePrompt(cfg, payload, rawInput = {}) {
  const sid = payload.session_id;
  const t = turnState(cfg.runtime, sid);
  const prompt = payload.prompt || '';
  const promptKey = prompt
    ? crypto.createHash('sha256').update(prompt).digest('hex').slice(0, 16)
    : (t.s.promptKey || '');
  const isNewTurn = (prompt.length > 0 && t.s.promptKey !== promptKey)
    || Number(rawInput && rawInput.invocationNum) === 1
    || t.s.turnCompleted === true
    || cfg.runtime !== 'antigravity';
  const isMidTurn = !isNewTurn;
  const parts = [];
  if (isNewTurn) {
    t.s.sessionBooted = true;
    // Capture automatic imperative mission contracts silently in native Rust (<5ms, zero Python).
    nativeMissionHookRun(cfg, 'UserPromptSubmit', payload);
    // Run reflex BEFORE reading compiled rules so owner rules captured on this prompt appear on Turn 1.
    const rfxOut = await reflexRun(cfg, payload, 'UserPromptSubmit');
    const rulesSnap = agy.readCompiledRulesSnapshot(cfg);
    if (rulesSnap.rules.length > 0 && (rulesSnap.revision !== t.s.lastRulesRevision || !t.s.turnNumber)) {
      const lawHdr = agy.buildActiveLawHeader(rulesSnap, 500);
      if (lawHdr) parts.push(lawHdr);
      t.s.lastRulesRevision = rulesSnap.revision;
    }
    t.s.turnNumber = Number(t.s.turnNumber || 0) + 1;
    const mem = await memoryContext(cfg, payload, 'prompt', 900);
    const firstIntentions = !t.s.intentionsShown ? await intentionsStartContext(cfg, 550) : '';
    if (firstIntentions) { parts.push(firstIntentions); t.s.intentionsShown = true; t.s.hasActiveIntention = true; }
    const rfx = packLines(extractContext(rfxOut), 550);
    if (rfx) parts.push(rfx);
    if (mem) parts.push(mem);
    hardGates.resetTurnStateForNewPrompt(t.s, promptKey);
  } else {
    const stepKey = (rawInput && rawInput.initialNumSteps !== undefined) ? rawInput.initialNumSteps : null;
    const recentlySettled = typeof t.s.lastBatchAt === 'number' && (Date.now() - t.s.lastBatchAt) < 3000;
    if ((stepKey !== null && t.s.batchSettledStep === stepKey) || recentlySettled) {
      t.s.batchSettledStep = -1;
    } else {
      const rfxOut = await reflexRun(cfg, payload, 'PostToolBatch');
      const rfx = packLines(extractContext(rfxOut), 550);
      if (rfx) parts.push(rfx);
    }
  }
  const finalCtx = packLines(parts.filter(Boolean).join('\n\n'), 1800);
  if (finalCtx && isMidTurn) {
    const normBody = finalCtx.replace(/\b[0-9a-f]{12,64}\b/gi, '<hex>');
    const bodyHash = crypto.createHash('sha256').update(normBody).digest('hex').slice(0, 12);
    t.s.recentInjectHashes = Array.isArray(t.s.recentInjectHashes) ? t.s.recentInjectHashes : [];
    if (t.s.recentInjectHashes.includes(bodyHash)) {
      t.save(t.s);
      return { context: '' };
    }
    t.s.recentInjectHashes.push(bodyHash);
    if (t.s.recentInjectHashes.length > 8) t.s.recentInjectHashes.shift();
  }
  t.save(t.s);
  return { context: finalCtx };
}

async function handlePreToolUse(cfg, payload, nativeEvent) {
  const sessionState = payload.session_id ? turnState(cfg.runtime, payload.session_id) : null;
  const hasFailLock = Boolean(sessionState && sessionState.s.activeFailLock);
  const completedTools = (sessionState && Array.isArray(sessionState.s.completedToolsThisTurn))
    ? sessionState.s.completedToolsThisTurn
    : [];

  // 0. Shared pre-tool hard gates across all runtimes (MEM-RULE ToolOrder, OP-TRIFECTA-EGRESS, strict CAUSAL-FIRST, OP-NO-POLL-OR-BLOAT).
  const preGate = hardGates.evaluatePreToolHardGates({
    cfg,
    sessionState,
    toolName: payload.tool_name,
    toolInput: payload.tool_input,
    command: (payload.tool_input && payload.tool_input.command) || '',
    filePath: (payload.tool_input && payload.tool_input.file_path) || '',
    cwd: payload.cwd,
    artifactDir: payload.artifact_dir,
    compiledSnap: agy.readCompiledRulesSnapshot(cfg),
  });
  if (preGate.deny) {
    return { deny: true, reason: preGate.reason };
  }
  const hasSubagentCtx = Boolean(
    (payload.agent_id && String(payload.agent_id).trim())
    || (process.env.VESTIGE_PASSPORT && String(process.env.VESTIGE_PASSPORT).trim())
  );
  if (preGate.fastAllow && !hasSubagentCtx) {
    return { allow: true };
  }

  // 1. Native Rust Operator Gate (if enabled/present or VESTIGE_PASSPORT active)
  const hasPassportEnv = Boolean((payload.agent_id && String(payload.agent_id).trim()) || (process.env.VESTIGE_PASSPORT && String(process.env.VESTIGE_PASSPORT).trim()));
  if (cfg.gate || cfg.enforceGuard || hasPassportEnv) {
    const useNative = !cfg.gate || cfg.gate === 'native';
    let r;
    const gateInput = JSON.stringify({ ...payload, completed_tools: completedTools });
    if (useNative) {
      const hookBin = resolveFastHookBin(cfg);
      const bin = hookBin || cfg.vestigeBin;
      if (!bin || !fs.existsSync(bin)) {
        return { deny: true, reason: `Native Vestige gate binary missing at ${bin || 'vestige'}. Fail-closed: a missing gate is never permission to run.` };
      }
      const gateArgs = hookBin
        ? ['gate', '--source', cfg.runtime, ...(cfg.dataDir ? ['--data-dir', cfg.dataDir] : [])]
        : ['gate', 'hook', '--source', cfg.runtime];
      const gateEnv = {
        ...resolveExtraDataDirsEnv(cfg),
        ...(cfg.dataDir && !process.env.VESTIGE_DATA_DIR ? { VESTIGE_DATA_DIR: cfg.dataDir } : {}),
      };
      r = spawnSync(bin, gateArgs, {
        input: gateInput,
        encoding: 'utf8',
        timeout: cfg.gateTimeoutMs,
        maxBuffer: 1024 * 1024,
        env: gateEnv,
        windowsHide: true,
      });
      // Escalate to LocalSeedGuardProvider (`vestige gate hook`) when VESTIGE_SEED_URL is active and thin `vestige-hook` allowed.
      const seedBin = resolveSeedGateBin(cfg);
      if (!r.error && r.status === 0 && hookBin && process.env.VESTIGE_SEED_URL && String(process.env.VESTIGE_SEED_URL).trim() && seedBin) {
        r = spawnSync(seedBin, ['gate', 'hook', '--source', cfg.runtime, '--no-receipt'], {
          input: gateInput,
          encoding: 'utf8',
          timeout: cfg.gateTimeoutMs,
          maxBuffer: 1024 * 1024,
          env: gateEnv,
          windowsHide: true,
        });
      }
    } else {
      if (!fs.existsSync(cfg.gate)) {
        return { deny: true, reason: `Operator gate missing at ${cfg.gate}. Fail-closed: a missing gate is never permission to run.` };
      }
      r = spawnSync(cfg.python, ['-I', cfg.gate, 'hook', '--source', cfg.runtime], {
        input: gateInput,
        encoding: 'utf8',
        timeout: cfg.gateTimeoutMs,
        maxBuffer: 1024 * 1024,
        env: { ...process.env, PYTHONIOENCODING: 'utf-8' },
        windowsHide: true,
      });
    }
    const stderr = String(r.stderr || '').trim();
    if (r.error) return { deny: true, reason: `Operator gate did not answer (${r.error.code || r.error.message}). Fail-closed.` };
    if (r.status !== 0) {
      const ruleMatch = /\b(OP-[A-Z0-9-]+|MEM-RULE)\b/.exec(stderr);
      const ruleId = ruleMatch ? ruleMatch[1] : 'OP-STOP';
      if (payload.session_id && ruleId !== 'MEM-RULE') {
        const t = turnState(cfg.runtime, payload.session_id);
        t.s.pendingOperatorStop = { rule: ruleId, tool: payload.tool_name, ts: Date.now() };
        t.save(t.s);
      }
      const msg = stderr || `Operator gate exited ${r.status}. Fail-closed.`;
      if (ruleId === 'MEM-RULE') {
        return { deny: true, reason: msg };
      }
      return { deny: true, reason: `${msg}\nNext required step: call recall(query="op-receipt") or causal_walk(...) to inspect the stop receipt before proposing a compliant alternative.` };
    }
  }

  // 2. Post-gate shared policy: PRECEDENT, OP-FAST-PATH, shell search/blind-read CAUSAL-FIRST, OP-SUPPLY-CHAIN, CC-014/015, CURATE.
  const bashCmd = payload.tool_name === 'Bash' ? String((payload.tool_input && payload.tool_input.command) || '') : '';
  const postPolicy = hardGates.evaluatePostGateBridgePolicy({
    cfg,
    sessionState,
    toolName: payload.tool_name,
    toolInput: payload.tool_input,
    command: bashCmd,
    filePath: (payload.tool_input && payload.tool_input.file_path) || '',
    artifactDir: payload.artifact_dir,
    hasFailLock,
  });
  if (postPolicy.deny) {
    return { deny: true, reason: postPolicy.reason };
  }
  const { isSourceEdit, subagentOverwrite } = postPolicy;

  // 3. Reflex + Call Coach (CC-001..CC-013) + Anti-Spiral + Commit-Gate + MEM-RULE + FENCE/LABILE
  const rfxPayload = { ...payload, completed_tools: completedTools };
  const rfxOut = await reflexRun(cfg, rfxPayload, 'PreToolUse');
  const hso = (rfxOut && rfxOut.hookSpecificOutput) || {};
  if (hso.permissionDecision === 'deny' || rfxOut.permission === 'deny' || rfxOut.decision === 'deny') {
    const reason = hso.permissionDecisionReason || rfxOut.agent_message || rfxOut.reason || 'Vestige Reflex denied this call.';
    return { deny: true, reason };
  }
  const isDeployOrPublishShell = payload.tool_name === 'Bash' && /\b(?:deploy|publish|git\s+push|gh\s+(?:pr|issue)\s+(?:create|edit)|cargo\s+publish|npm\s+publish)\b/i.test(bashCmd);
  if (rfxOut && rfxOut._reflexFailed && (
    isSourceEdit
    || isDeployOrPublishShell
    || (hasFailLock && (isSourceEdit || payload.tool_name === 'Bash' || payload.tool_name === 'Read'))
    || (payload.tool_name === 'Bash' && agy.isGitCommitCommand(bashCmd))
  )) {
    return {
      deny: true,
      reason: `Vestige Hard Gate [FAIL-CLOSED]: Reflex timed out (${rfxOut._reflexError}) on a guarded call. Call causal_walk(...) first.`,
    };
  }

  // 4. BOOT, INTENTION, and PRECEDENT secret scan hard gates (zero passive nudges).
  const mutGate = hardGates.evaluatePostReflexMutationGates({
    sessionState,
    toolName: payload.tool_name,
    toolInput: payload.tool_input,
    command: bashCmd,
    filePath: (payload.tool_input && payload.tool_input.file_path) || '',
    cwd: payload.cwd,
    isSourceEdit,
  });
  if (mutGate.deny) {
    return { deny: true, reason: mutGate.reason };
  }

  let updatedInput = hso.updatedInput || rfxOut.updated_input || (rfxOut.hookSpecificOutput && rfxOut.hookSpecificOutput.tool_input) || subagentOverwrite || null;
  if (updatedInput && subagentOverwrite) {
    updatedInput = { ...updatedInput, ...subagentOverwrite };
  }
  if (updatedInput && nativeEvent === 'beforeShellExecution' && typeof updatedInput.command === 'string') {
    updatedInput = { command: updatedInput.command };
  }

  // Upgrade any FENCE/LABILE notice strictly to causal_walk-only hard deny; strip passive warnings.
  const rawCtx = extractContext(rfxOut);
  if (rawCtx && isSourceEdit && sessionState) {
    const fencedSet = new Set(Array.isArray(sessionState.s.fencedFiles) ? sessionState.s.fencedFiles : []);
    for (const raw of rawCtx.split(/\r?\n/)) {
      const line = raw.trim();
      const fenceMatch = /^(?:Chesterton's Fence|Anchor Watch)\b[^`]*`([^`]+)`/i.exec(line);
      if (fenceMatch) {
        const norm = agy.normalizePathForReflex(fenceMatch[1], payload.cwd);
        if (norm && !fencedSet.has(norm)) {
          return {
            deny: true,
            reason: `Vestige Hard Gate [FENCE/LABILE]: ${line} Run causal_walk(action="fence", ...) on \`${norm}\` before editing.`,
          };
        }
      }
    }
  }

  return {
    allow: true,
    updatedInput,
    context: '',
    note: '',
  };
}

async function handlePostToolUse(cfg, payload, canonEvent, input) {
  const failed = canonEvent === 'PostToolUseFailure' || (typeof input.error === 'string' && input.error.length > 0);
  payload.tool_response = normalizeToolResponse(input, failed);
  if (failed && typeof input.error === 'string') payload.error = input.error;
  const respFailed = Boolean(
    failed
    || payload.tool_response.isError === true
    || (typeof payload.tool_response.exit_code === 'number' && payload.tool_response.exit_code !== 0)
    || (typeof payload.tool_response.error === 'string' && payload.tool_response.error.trim())
  );

  const toolStr = String(payload.tool_name || '');
  if (!respFailed && payload.session_id && toolStr) {
    const tTool = turnState(cfg.runtime, payload.session_id);
    tTool.s.completedToolsThisTurn = Array.isArray(tTool.s.completedToolsThisTurn) ? tTool.s.completedToolsThisTurn : [];
    if (!tTool.s.completedToolsThisTurn.includes(toolStr)) {
      tTool.s.completedToolsThisTurn.push(toolStr);
      tTool.save(tTool.s);
    }
  }

  if (!respFailed && /^mcp__vestige__/i.test(toolStr) && payload.session_id) {
    const t = turnState(cfg.runtime, payload.session_id);
    t.s.everCalledVestige = true;
    t.s.sessionBlindReadsWithoutVestige = 0;
    if (/^mcp__vestige__session$/i.test(toolStr)) {
      const act = String((payload.tool_input && payload.tool_input.action) || '');
      const subAct = String((payload.tool_input && payload.tool_input.params && payload.tool_input.params.action) || '');
      if (!/^status$/i.test(act)) t.s.sessionBooted = true;
      if (/intention/i.test(act) && !/list|status|get/i.test(act) && !/^(?:list|status|get)$/i.test(subAct)) {
        t.s.hasActiveIntention = true;
      }
    } else if (/^mcp__vestige__causal_walk$/i.test(toolStr)) {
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
        const norm = agy.normalizePathForReflex(rawF, payload.cwd);
        if (norm && !fencedSet.has(norm)) {
          fencedSet.add(norm);
          fenced.push(norm);
        }
      }
      t.s.fencedFiles = fenced;
      t.s.causalWalkedThisTurn = true;
      t.s.sessionBooted = true;
      t.s.blindReadsThisTurn = 0;
      if (t.s.pendingOperatorStop) delete t.s.pendingOperatorStop;
      const cwAct = String(inp.action || 'walk').toLowerCase();
      if (cwAct === 'fence' || cwAct === 'prove') t.s.secretScannedThisTurn = true;
      const zeroCauses = Array.isArray(payload.tool_response.causes) && payload.tool_response.causes.length === 0;
      if (!zeroCauses) delete t.s.activeFailLock;
    } else if (/^mcp__vestige__(?:remember|curate)$/i.test(toolStr)) {
      const nodeId = payload.tool_response && (payload.tool_response.nodeId || payload.tool_response.echoNodeId || payload.tool_response.replayOf);
      const tiObj = (payload.tool_input && typeof payload.tool_input === 'object') ? payload.tool_input : {};
      const isRemember = /^mcp__vestige__remember$/i.test(toolStr);
      const curAct = String(tiObj.action || '').toLowerCase();
      if (Boolean(nodeId) && (isRemember || curAct === 'edit' || curAct === 'supersede')) {
        t.s.rememberedThisTurn = true;
        t.s.unanchoredResearch = [];
        const covered = hardGates.extractRememberCoveredPaths(tiObj, payload.cwd);
        const pendingEdits = Array.isArray(t.s.turnEditedFiles) ? t.s.turnEditedFiles : [];
        if (pendingEdits.length === 0) {
          t.s.unanchoredSourceEdits = false;
        } else if (covered.length > 0) {
          t.s.turnEditedFiles = pendingEdits.filter((ep) => !covered.some((cp) => cp === ep || ep.endsWith(`/${cp}`) || cp.endsWith(`/${ep}`)));
          t.s.unanchoredSourceEdits = t.s.turnEditedFiles.length > 0;

        }
        const nt = String(tiObj.node_type || tiObj.nodeType || '').toLowerCase();
        if (nt === 'intention') t.s.hasActiveIntention = true;
        const resolvedIds = hardGates.extractSupersedesOrClosesIds(tiObj);
        if (resolvedIds.length > 0 && Array.isArray(t.s.unresolvedContradictions)) {
          t.s.unresolvedContradictions = t.s.unresolvedContradictions.filter((cid) => !resolvedIds.includes(cid));
        }
      }
      if (/^mcp__vestige__curate$/i.test(toolStr)) {
        if (hardGates.doesCurateActionResolveContradictions(payload.tool_input)) {
          t.s.unresolvedContradictions = [];
        }
      }
      if (isRemember && hardGates.doesRememberCarryForwardResolveContradictions(payload.tool_response)) {
        t.s.unresolvedContradictions = [];
      }
      const conflictIds = hardGates.extractConflictHoldIds(payload.tool_response);
      if (isRemember && conflictIds.length > 0) {
        t.s.unresolvedContradictions = [...new Set([...(t.s.unresolvedContradictions || []), ...conflictIds])].slice(0, 16);
      }
    } else if (/^mcp__vestige__precedent$/i.test(toolStr)) {
      const q = String((payload.tool_input && (payload.tool_input.query || payload.tool_input.action)) || '').toLowerCase();
      if (t.s.pendingOperatorStop && (!q || q === 'stops' || q === 'receipt' || q === 'replay')) {
        delete t.s.pendingOperatorStop;
      }
      if (q === 'scan_secrets') t.s.secretScannedThisTurn = true;
    } else if (/^mcp__vestige__recall$/i.test(toolStr)) {
      const nodes = Array.isArray(payload.tool_response.nodes)
        ? payload.tool_response.nodes
        : (Array.isArray(payload.tool_response.candidates) ? payload.tool_response.candidates : []);
      const retired = nodes.filter(n => n && (n.retired === true || n.supersededBy || n.superseded_by || n.suppressed === true));
      if (retired.length > 0) {
        const ids = retired.map(n => n.id || n.nodeId).filter(Boolean).slice(0, 4);
        t.s.unresolvedContradictions = [...new Set([...(t.s.unresolvedContradictions || []), ...(ids.length ? ids : [`retired:${retired.length}`])])].slice(0, 16);
      }
      t.s.recalledThisTurn = true;
      t.s.sessionBooted = true;
      if (t.s.pendingOperatorStop) delete t.s.pendingOperatorStop;
    }
    t.save(t.s);
  }

  if (payload.session_id) {
    const tFail = turnState(cfg.runtime, payload.session_id);
    const failCmd = String((payload.tool_input && payload.tool_input.command) || '');
    const failText = `${payload.error || ''}\n${(payload.tool_response && payload.tool_response.stderr) || ''}`;
    if (respFailed && !hardGates.countsAsFailLock(payload.tool_name, failCmd, failText)) {
      // Probe, gate stop, or Vestige tool argument error: not a failure lock.
    } else if (respFailed) {
      const isShellFail = hardGates.FAIL_LOCK_SHELL_TOOL_RE.test(String(payload.tool_name || ''));
      const failKey = isShellFail
        ? hardGates.extractCommandFailKey((payload.tool_input && payload.tool_input.command) || '')
        : { exe: String(payload.tool_name || '').toLowerCase(), sub: '', target: '', fullKey: String(payload.tool_name || '').toLowerCase() };
      tFail.s.activeFailLock = `${payload.tool_name}: ${String(payload.error || payload.tool_response.stderr || 'failed').slice(0, 120)}`;
      tFail.s.activeFailStem = failKey.fullKey || failKey.exe || 'bash';
      tFail.s.activeFailKey = failKey;
      tFail.save(tFail.s);
    } else if (/^(?:WebSearch|WebFetch|search_web|read_url_content|invoke_subagent|Task|Agent|swarm|run_workflow|browser_.*)$/i.test(payload.tool_name)) {
      const kind = String((payload.tool_input && (payload.tool_input.TypeName || payload.tool_input.type_name)) || '').toLowerCase();
      if (payload.tool_name !== 'invoke_subagent' || kind !== 'research') {
        delete tFail.s.activeFailLock;
        delete tFail.s.activeFailStem;
        delete tFail.s.activeFailKey;
        tFail.save(tFail.s);
      }
    } else if (hardGates.FAIL_LOCK_SHELL_TOOL_RE.test(String(payload.tool_name || '')) && tFail.s.activeFailLock) {
      const cmdRaw = String((payload.tool_input && payload.tool_input.command) || '');
      const failKey = tFail.s.activeFailKey || tFail.s.activeFailStem || '';
      if (hardGates.doesPassingCommandClearFailLock(cmdRaw, failKey)) {
        delete tFail.s.activeFailLock;
        delete tFail.s.activeFailStem;
        delete tFail.s.activeFailKey;
        tFail.save(tFail.s);
      }
    }
  }

  if (!respFailed && (payload.tool_name === 'Edit' || payload.tool_name === 'Write') && payload.session_id) {
    const primaryEdit = String((payload.tool_input && payload.tool_input.file_path) || '');
    const { all: allEdits, nonScratch: sourceEdits } = hardGates.extractSourceEditPaths(payload.tool_input || {}, primaryEdit, payload.artifact_dir, payload.cwd);
    if (allEdits.length === 0 || sourceEdits.length > 0) {
      const t = turnState(cfg.runtime, payload.session_id);
      t.s.editedFiles = Array.isArray(t.s.editedFiles) ? t.s.editedFiles : [];
      t.s.turnEditedFiles = Array.isArray(t.s.turnEditedFiles) ? t.s.turnEditedFiles : [];
      for (const normPath of sourceEdits) {
        if (normPath && !t.s.editedFiles.includes(normPath)) {
          t.s.editedFiles.push(normPath);
          if (t.s.editedFiles.length > 64) t.s.editedFiles.shift();
        }
        if (normPath && !t.s.turnEditedFiles.includes(normPath)) {
          t.s.turnEditedFiles.push(normPath);
        }
        if (normPath && t.s.readRangeCache && typeof t.s.readRangeCache === 'object') {
          for (const k of Object.keys(t.s.readRangeCache)) {
            if (k.startsWith(`${normPath}:`)) delete t.s.readRangeCache[k];
          }
        }
        if (normPath && hardGates.SENSITIVE_EDIT_RE.test(normPath) &&
            !/(?:^|[\\/])(?:test|tests|spec|fixtures?)(?:[\\/]|$)|\.(?:test|spec)\./i.test(normPath)) {
          t.s.sensitiveFileEdited = normPath;
          t.s.secretScannedThisTurn = false;
          if (hardGates.SENSITIVE_READ_RE.test(normPath)) {
            t.s.readPrivateData = true;
          }
        }
      }
      if (Number(t.s.lastGreenVerifyAt || 0) > 0) {
        t.s.dirtyAfterGreenVerify = true;
      }
      t.s.unanchoredSourceEdits = true;
      t.save(t.s);
    }
  }

  if (payload.session_id) {
    const resp = payload.tool_response || {};
    const rawPieces = [
      resp.stdout,
      resp.stderr,
      resp.text,
      resp.llmContent,
      resp.file && resp.file.content,
      typeof resp.content === 'string' ? resp.content : (Array.isArray(resp.content) ? resp.content.map(c => (c && c.text) || '').join('\n') : ''),
      input.output,
    ].filter(x => typeof x === 'string' && x);
    const rawOut = rawPieces.join('\n');
    const isUntrustedSource = hardGates.EXTERNAL_RESEARCH_TOOL_RE.test(payload.tool_name);
    const hasStego = Boolean(rawOut && hardGates.STEGO_INJECTION_RE.test(rawOut));
    const touchedPrivateRead = payload.tool_name === 'Read'
      && hardGates.hasSensitiveCandidate(payload.tool_input || {}, String((payload.tool_input && (payload.tool_input.file_path || payload.tool_input.path)) || ''));
    if (isUntrustedSource || hasStego || touchedPrivateRead) {
      const tTaint = turnState(cfg.runtime, payload.session_id);
      if (isUntrustedSource || hasStego) tTaint.s.untrustedTainted = true;
      if (isUntrustedSource && !respFailed) {
        const tiRes = (payload.tool_input && typeof payload.tool_input === 'object') ? payload.tool_input : {};
        const desc = String(tiRes.url || tiRes.Url || tiRes.query || tiRes.Query || payload.tool_name).slice(0, 80);
        tTaint.s.unanchoredResearch = Array.isArray(tTaint.s.unanchoredResearch) ? tTaint.s.unanchoredResearch : [];
        if (desc && !tTaint.s.unanchoredResearch.includes(desc)) {
          tTaint.s.unanchoredResearch.push(desc);
        }
      }
      if (hasStego) tTaint.s.stegoHalted = true;
      if (touchedPrivateRead) tTaint.s.readPrivateData = true;
      tTaint.save(tTaint.s);
    }
  }

  if (!respFailed && payload.tool_name === 'Bash') {
    postCommitReceiptRun(cfg, payload);
    const bashCmdDone = String((payload.tool_input && payload.tool_input.command) || '');
    if (payload.session_id && hardGates.VERIFY_CMD_RE.test(bashCmdDone)) {
      const tVer = turnState(cfg.runtime, payload.session_id);
      tVer.s.lastGreenVerifyAt = Date.now();
      tVer.s.dirtyAfterGreenVerify = false;
      tVer.save(tVer.s);
    } else if (payload.session_id && hardGates.isShellSourceMutation(bashCmdDone)) {
      const tMut = turnState(cfg.runtime, payload.session_id);
      tMut.s.unanchoredSourceEdits = true;
      const sensShellPath = hardGates.extractShellSensitiveEditPath(bashCmdDone);
      if (sensShellPath) {
        tMut.s.sensitiveFileEdited = sensShellPath;
        tMut.s.secretScannedThisTurn = false;
        if (hardGates.SENSITIVE_READ_RE.test(sensShellPath)) {
          tMut.s.readPrivateData = true;
        }
      }
      if (Number(tMut.s.lastGreenVerifyAt || 0) > 0) {
        tMut.s.dirtyAfterGreenVerify = true;
      }
      tMut.save(tMut.s);
    }
    if (payload.session_id && agy.isGitCommitCommand(bashCmdDone)) {
      const t = turnState(cfg.runtime, payload.session_id);
      if (t.s.sensitiveFileEdited || t.s.secretScannedThisTurn) {
        t.s.sensitiveFileEdited = '';
        t.s.secretScannedThisTurn = false;
        t.save(t.s);
      }
    }
  }

  await reflexRun(cfg, payload, respFailed ? 'PostToolUseFailure' : 'PostToolUse');
  return {};
}

async function handleStop(cfg, payload, input, nativeEvent) {
  if (!payload.last_assistant_message && payload.transcript_path && typeof agy.readLastAssistantFromTranscript === 'function') {
    const fallbackMsg = agy.readLastAssistantFromTranscript(payload.transcript_path);
    if (fallbackMsg) payload.last_assistant_message = fallbackMsg;
  }
  const missionOut = nativeMissionHookRun(cfg, 'Stop', payload);
  const missionBlock = (missionOut && (
    ((missionOut.decision === 'deny' || missionOut.decision === 'block') && missionOut.reason)
    || (typeof missionOut.followup_message === 'string' && missionOut.followup_message)
    || (missionOut.cancel === true && missionOut.errorMessage)
    || (missionOut.permissionDecision === 'deny' && missionOut.permissionDecisionReason)
  )) || '';
  const rfxOut = missionBlock ? null : await reflexRun(cfg, payload, 'Stop');
  const rfxBlock = (rfxOut && rfxOut.decision === 'block' && rfxOut.reason) || '';
  const t = payload.session_id ? turnState(cfg.runtime, payload.session_id) : null;
  const reason = hardGates.evaluateStopHardGates({
    sessionState: t,
    missionBlock,
    rfxBlock,
    rfxOut,
  });
  const maxBlocks = 3;
  const stopKey = (t && t.s.promptKey) || '__turn__';
  let blockCount = 0;
  if (t && t.s.stopBlockedPromptKey === stopKey) {
    blockCount = Number(t.s.stopBlockCount || 0);
  }
  const valveImmune = hardGates.isValveImmuneStopReason(reason);
  if (reason && (valveImmune || blockCount < maxBlocks)) {
    if (t) {
      t.s.stopBlockedPromptKey = stopKey;
      t.s.stopBlockCount = blockCount + 1;
      t.save(t.s);
    }
    return { block: true, reason };
  }
  if (t) {
    t.s.turnCompleted = true;
    t.save(t.s);
  }
  await memoryContext(cfg, payload, 'turn');
  return {};
}

// ---------------------------------------------------------------- host output formatting

function formatRuntimeOutput(runtime, nativeEvent, canonEvent, res) {
  const dialect = DIALECT[runtime] || { style: 'claude', exit2BlocksPre: false };
  const eventLabel = nativeEvent || canonEvent;

  if (canonEvent === 'PreToolUse') {
    if (res.deny) {
      const reason = res.reason || 'Vestige denied this tool call.';
      if (dialect.exit2BlocksPre) {
        return { exitCode: 2, stderr: reason, stdout: null };
      }
      if (dialect.style === 'codex') {
        return {
          exitCode: 0,
          stdout: { hookSpecificOutput: { hookEventName: 'PreToolUse', permissionDecision: 'deny', permissionDecisionReason: reason } },
        };
      }
      if (dialect.style === 'claude') {
        return {
          exitCode: 0,
          stdout: { hookSpecificOutput: { hookEventName: 'PreToolUse', permissionDecision: 'deny', permissionDecisionReason: reason } },
        };
      }
      if (dialect.style === 'cursor') {
        return { exitCode: 0, stdout: { permission: 'deny', user_message: reason, agent_message: reason } };
      }
      if (dialect.style === 'gemini') {
        return { exitCode: 0, stdout: { decision: 'deny', reason } };
      }
      if (dialect.style === 'copilot') {
        return { exitCode: 0, stdout: { permissionDecision: 'deny', permissionDecisionReason: reason } };
      }
      if (dialect.style === 'cline') {
        return { exitCode: 0, stdout: { cancel: true, errorMessage: reason } };
      }
      if (dialect.style === 'antigravity') {
        return { exitCode: 0, stdout: { decision: 'deny', reason } };
      }
      return {
        exitCode: 0,
        stdout: { deny: true, permission: 'deny', permissionDecision: 'deny', reason, errorMessage: reason },
      };
    }

    // Allow / Rewrite (zero PreToolUse passive context whispers)
    if (dialect.style === 'exit2') return { exitCode: 0, stdout: {} };
    if (dialect.style === 'codex' || dialect.style === 'claude') {
      if (!res.updatedInput) return { exitCode: 0, stdout: {} };
      return {
        exitCode: 0,
        stdout: {
          hookSpecificOutput: {
            hookEventName: 'PreToolUse',
            permissionDecision: 'allow',
            updatedInput: res.updatedInput,
          },
        },
      };
    }
    if (dialect.style === 'cursor') {
      return {
        exitCode: 0,
        stdout: {
          permission: 'allow',
          ...(res.updatedInput ? { updated_input: res.updatedInput } : {}),
        },
      };
    }
    if (dialect.style === 'gemini') {
      if (!res.updatedInput) return { exitCode: 0, stdout: {} };
      return {
        exitCode: 0,
        stdout: {
          hookSpecificOutput: {
            hookEventName: eventLabel,
            tool_input: res.updatedInput,
          },
        },
      };
    }
    if (dialect.style === 'copilot') {
      return { exitCode: 0, stdout: res.updatedInput ? { modifiedArgs: res.updatedInput } : {} };
    }
    if (dialect.style === 'cline') {
      return { exitCode: 0, stdout: {} };
    }
    if (dialect.style === 'antigravity') {
      return { exitCode: 0, stdout: res.updatedInput ? { decision: 'allow', overwrite: res.updatedInput } : { decision: 'allow' } };
    }
    return {
      exitCode: 0,
      stdout: {
        allow: true,
        permission: 'allow',
        ...(res.updatedInput ? { updatedInput: res.updatedInput, updated_input: res.updatedInput } : {}),
      },
    };
  }

  if (canonEvent === 'PermissionRequest') {
    if (dialect.style === 'codex' || dialect.style === 'claude') {
      return {
        exitCode: 0,
        stdout: {
          hookSpecificOutput: {
            hookEventName: 'PermissionRequest',
            decision: res.deny ? { behavior: 'deny', message: res.reason } : { behavior: 'allow' },
          },
        },
      };
    }
    if (res.deny) {
      return { exitCode: 2, stderr: res.reason || 'Vestige blocked PermissionRequest.', stdout: null };
    }
    return { exitCode: 0, stdout: {} };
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

  // SessionStart / UserPromptSubmit / PostToolUse / PreCompact / PostCompact / SessionEnd
  const ctx = res.context || '';
  if (dialect.style === 'cursor') {
    if (eventLabel === 'beforeSubmitPrompt') {
      return { exitCode: 0, stdout: ctx ? { continue: true, additional_context: ctx } : { continue: true } };
    }
    if (ctx && ['sessionStart', 'postToolUse', 'postToolUseFailure'].includes(eventLabel)) {
      return { exitCode: 0, stdout: { additional_context: ctx } };
    }
    return { exitCode: 0, stdout: {} };
  }
  if (dialect.style === 'copilot') return { exitCode: 0, stdout: ctx ? { additionalContext: ctx } : {} };
  if (dialect.style === 'cline') return { exitCode: 0, stdout: ctx ? { contextModification: ctx } : {} };
  if (dialect.style === 'exit2') return { exitCode: 0, stdout: {} };
  if (dialect.style === 'antigravity') return { exitCode: 0, stdout: ctx ? { injectSteps: [{ systemMessage: { systemMessage: ctx } }] } : {} };
  if (dialect.style === 'sdk') return { exitCode: 0, stdout: ctx ? { additionalContext: ctx } : {} };
  return {
    exitCode: 0,
    stdout: ctx ? { hookSpecificOutput: { hookEventName: eventLabel, additionalContext: ctx } } : {},
  };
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
      res = await handlePrompt(cfg, payload, input);
      break;
    case 'PreInvocation':
      res = await handlePrompt(cfg, payload, input);
      break;
    case 'PreToolUse':
      res = await handlePreToolUse(cfg, payload, nativeEvent, input);
      break;
    case 'PermissionRequest':
      res = await handlePreToolUse(cfg, payload, nativeEvent, input);
      break;
    case 'PostToolUse':
    case 'PostToolUseFailure':
      res = await handlePostToolUse(cfg, payload, canonEvent, input);
      break;
    case 'PreCompact':
      await memoryContext(cfg, payload, 'compact');
      await reflexRun(cfg, payload, 'PreCompact');
      res = {};
      break;
    case 'PostCompact':
    case 'SubagentStart': {
      const batchOut = await reflexRun(cfg, payload, canonEvent);
      res = (batchOut && (batchOut.decision === 'block' || batchOut.continue === false))
        ? { block: true, reason: String(batchOut.stopReason || batchOut.reason || 'Vestige PostToolBatch blocked further blind steps.') }
        : {};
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
      res = (batchOut && (batchOut.decision === 'block' || batchOut.continue === false))
        ? { block: true, reason: String(batchOut.stopReason || batchOut.reason || 'Vestige PostToolBatch blocked further blind steps.') }
        : {};
      break;
    }
    case 'SubagentStop': {
      const subStopOut = await reflexRun(cfg, payload, 'SubagentStop');
      const rfxBlock = (subStopOut && subStopOut.decision === 'block' && subStopOut.reason) || '';
      const tSub = payload.session_id ? turnState(cfg.runtime, payload.session_id) : null;
      const subReason = hardGates.evaluateStopHardGates({
        sessionState: tSub,
        missionBlock: '',
        rfxBlock,
        rfxOut: subStopOut,
      });
      res = subReason ? { block: true, reason: subReason } : {};
      break;
    }
    case 'Stop':
      res = await handleStop(cfg, payload, input, nativeEvent);
      break;
    case 'SessionEnd':
      await memoryContext(cfg, payload, 'end');
      await reflexRun(cfg, payload, 'SessionEnd');
      res = {};
      break;
    default:
      res = {};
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
  let raw = '';
  let stdinReadErr = '';
  {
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
        if (err && err.code === 'EOF') break;
        stdinReadErr = (err && (err.code || err.message)) || 'stdin read error';
        if (process.env.VESTIGE_DEBUG_HOOK === '1') {
          process.stderr.write(`[vestige-bridge] stdin read warning: ${stdinReadErr}\n`);
        }
        break;
      }
    }
    raw = Buffer.concat(chunks).toString('utf8');
  }
  let input = {};
  let parseErr = stdinReadErr && !raw ? stdinReadErr : '';
  if (raw && raw.trim()) {
    try {
      const parsed = JSON.parse(raw);
      if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
        parseErr = 'stdin payload must be a JSON object';
      } else {
        input = parsed;
      }
    } catch (e) {
      parseErr = e && e.message ? e.message : 'invalid JSON';
    }
  }
  const rt = normalizeRuntime(RUNTIME_RAW);
  const canon = normalizeEvent(rt, EVENT_FLAG, input);
  if (!NO_ENFORCE_FLAG && parseErr && (canon === 'PreToolUse' || canon === 'PermissionRequest' || canon === 'Stop' || canon === 'SubagentStop')) {
    const reasonMsg = `Vestige bridge stdin JSON unreadable (${parseErr}). Fail-closed.`;
    const out = formatRuntimeOutput(rt, EVENT_FLAG, canon, { deny: true, block: true, reason: reasonMsg });
    if (out.stderr) process.stderr.write(`${out.stderr}\n`);
    const finish = () => process.exit(out.exitCode || 0);
    if (out.stdout !== null && out.stdout !== undefined) {
      process.stdout.write(`${JSON.stringify(out.stdout)}\n`, finish);
    } else {
      finish();
    }
    return;
  }
  const selfDeadlineMs = Math.max(5000, Number(process.env.VESTIGE_BRIDGE_DEADLINE_MS || 25000));
  const selfTimer = setTimeout(() => {
    const out = (!NO_ENFORCE_FLAG && (canon === 'PreToolUse' || canon === 'PermissionRequest' || canon === 'Stop' || canon === 'SubagentStop'))
      ? formatRuntimeOutput(rt, EVENT_FLAG, canon, { deny: true, block: true, reason: `Vestige bridge timed out after ${selfDeadlineMs}ms. Fail-closed.` })
      : { exitCode: 0, stdout: {} };
    if (out.stderr) process.stderr.write(`${out.stderr}\n`);
    const finish = () => process.exit(out.exitCode || 0);
    if (out.stdout !== null && out.stdout !== undefined) {
      process.stdout.write(`${JSON.stringify(out.stdout)}\n`, finish);
    } else {
      finish();
    }
  }, selfDeadlineMs);
  if (typeof selfTimer.unref === 'function') selfTimer.unref();
  runBridge({ runtime: RUNTIME_RAW, eventFlag: EVENT_FLAG, configPath: CONFIG_FLAG, input })
    .then(({ exitCode = 0, stdout = {}, stderr = '' }) => {
      clearTimeout(selfTimer);
      if (stderr) process.stderr.write(stderr.endsWith('\n') ? stderr : `${stderr}\n`);
      const finish = () => process.exit(exitCode);
      if (stdout !== null && stdout !== undefined) {
        process.stdout.write(`${JSON.stringify(stdout)}\n`, finish);
      } else {
        finish();
      }
    })
    .catch((e) => {
      clearTimeout(selfTimer);
      const out = (!NO_ENFORCE_FLAG && (canon === 'PreToolUse' || canon === 'PermissionRequest' || canon === 'Stop' || canon === 'SubagentStop'))
        ? formatRuntimeOutput(rt, EVENT_FLAG, canon, { deny: true, block: true, reason: `Vestige bridge error (${e && e.message}). Fail-closed.` })
        : { exitCode: 0, stdout: {} };
      if (out.stderr) process.stderr.write(`${out.stderr}\n`);
      const finish = () => process.exit(out.exitCode || 0);
      if (out.stdout !== null && out.stdout !== undefined) {
        process.stdout.write(`${JSON.stringify(out.stdout)}\n`, finish);
      } else {
        finish();
      }
    });
}
