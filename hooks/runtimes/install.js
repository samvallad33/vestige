#!/usr/bin/env node
'use strict';
/**
 * Vestige Multi-Runtime Hook Packager & Installer (24 Runtimes)
 * Flags: --list | --emit | --runtime <id[,id...]> | --all | --project <dir> | --guard | --dry-run
 */
const fs = require('fs');
const os = require('os');
const path = require('path');
const crypto = require('crypto');

const ROOT = __dirname;
const REPO_ROOT = path.resolve(ROOT, '..', '..');
const INIT_HOOKS = path.join(REPO_ROOT, 'packages', 'vestige-init', 'hooks');
const INIT_LIB = path.join(REPO_ROOT, 'packages', 'vestige-init', 'lib');
const PORTABLE_BRIDGE = '$HOME/.vestige/memory/hooks/vestige-bridge.cjs';
const WIN_BRIDGE = '$env:USERPROFILE\\.vestige\\memory\\hooks\\vestige-bridge.cjs';
const SHARED_HOOK_FILES = [
  'vestige-bridge.cjs', 'agy-bridge.cjs', 'agy-hooks.json', 'hard-gates.cjs',
  'reflex.cjs', 'memory.cjs', 'guard.cjs', 'stop-memory.cjs',
];

function quoteCmd(parts, platform = process.platform) {
  return parts.map((p) => {
    const s = String(p);
    if (platform === 'win32') return /[\s()$%]/.test(s) ? `"${s}"` : s;
    if (s.startsWith('$HOME/') || s.startsWith('${HOME}/')) return `"${s}"`;
    return /[^A-Za-z0-9_./:-]/.test(s) ? `'${s.replace(/'/g, `'\"'\"'`)}'` : s;
  }).join(' ');
}

const bridgeCmd = (rt, ev, nodeBin, bridgePath, platform, extra = []) =>
  quoteCmd([nodeBin, bridgePath, '--runtime', rt, '--event', ev, ...extra], platform);

function claudeStyleConfig(rt, specs, cmdFn, timeout = 15) {
  const failClosed = new Set(['PreToolUse', 'PermissionRequest']);
  const hooks = {};
  for (const [ev, matcher] of specs) {
    hooks[ev] = [{
      ...(matcher ? { matcher } : {}),
      hooks: [{ type: 'command', command: cmdFn(rt, ev), timeout, ...(failClosed.has(ev) ? { onFailure: 'block' } : {}) }],
    }];
  }
  return { hooks };
}

function flatHooksConfig(rt, specs, cmdFn, timeout = 15) {
  return Object.fromEntries(specs.map(([ev, matcher]) => [
    ev, [{ ...(matcher ? { matcher } : {}), hooks: [{ type: 'command', command: cmdFn(rt, ev), timeout }] }],
  ]));
}

function cursorStyleConfig(rt, specs, cmdFn, timeout = 12) {
  const failClosed = new Set(['preToolUse', 'beforeShellExecution', 'beforeMCPExecution', 'beforeReadFile', 'stop']);
  const hooks = {};
  for (const [ev, matcher] of specs) {
    hooks[ev] = [{
      command: cmdFn(rt, ev),
      timeout,
      ...(failClosed.has(ev) ? { failClosed: true } : {}),
      ...(matcher ? { matcher } : {}),
    }];
  }
  return { version: 1, hooks };
}

const pathFn = (segs) => (segs ? (root) => path.join(root, ...segs) : null);
const pairs = (events, matchers = {}) => events.map((ev) => [ev, matchers[ev] ?? null]);
const CURSOR_MATCHERS = { preToolUse: '.*', postToolUse: '.*', postToolUseFailure: '.*', beforeShellExecution: '*' };
const STD_6_EVENTS = ['SessionStart', 'UserPromptSubmit', 'PreToolUse', 'PostToolUse', 'PreCompact', 'Stop'];
const CURSOR_5_EVENTS = ['sessionStart', 'beforeSubmitPrompt', 'preToolUse', 'postToolUse', 'stop'];

function defineRt([id, name, gSegs, pSegs, configFileName, events, trustNote, builder, customDirFiles]) {
  return {
    id,
    name,
    globalHookFile: pathFn(gSegs),
    projectHookFile: pathFn(pSegs),
    configFileName,
    ...(customDirFiles ? { customDirFiles } : {}),
    trustNote,
    events,
    buildConfig: builder,
  };
}

const RUNTIMES = [
  ['codex', 'OpenAI Codex CLI', ['.codex', 'hooks.json'], ['.codex', 'hooks.json'], 'hooks.json',
    ['SessionStart', 'UserPromptSubmit', 'PreToolUse', 'PermissionRequest', 'PostToolUse', 'PreCompact', 'PostCompact', 'Stop', 'SubagentStart', 'SubagentStop', 'Interrupt', 'SessionEnd'],
    'Restart Codex or run `/hooks` in Codex CLI to review & approve hook commands.',
    function (cmdFn) { return claudeStyleConfig('codex', pairs(this.events, { SessionStart: 'startup|resume|clear', PreToolUse: '.*', PermissionRequest: '.*', PostToolUse: '.*' }), cmdFn, 12); }],
  ['cursor', 'Cursor Agent', ['.cursor', 'hooks.json'], ['.cursor', 'hooks.json'], 'hooks.json',
    ['sessionStart', 'beforeSubmitPrompt', 'preToolUse', 'beforeShellExecution', 'beforeMCPExecution', 'beforeReadFile', 'postToolUse', 'postToolUseFailure', 'afterShellExecution', 'afterMCPExecution', 'afterFileEdit', 'subagentStart', 'subagentStop', 'preCompact', 'stop', 'sessionEnd'],
    'Reload Cursor window after installing ~/.cursor/hooks.json or .cursor/hooks.json.',
    function (cmdFn) { return cursorStyleConfig('cursor', pairs(this.events, CURSOR_MATCHERS), cmdFn); }],
  ['gemini-cli', 'Gemini CLI', ['.gemini', 'settings.json'], ['.gemini', 'settings.json'], 'settings.json',
    ['SessionStart', 'BeforeAgent', 'BeforeTool', 'AfterTool', 'PreCompress', 'AfterAgent', 'SessionEnd'],
    'Run `/hooks panel` in Gemini CLI to verify active hooks, or link directly with `gemini extensions link hooks/runtimes/gemini-cli`.',
    function (cmdFn) {
      const cfg = claudeStyleConfig('gemini-cli', pairs(this.events, { BeforeTool: '.*', AfterTool: '.*' }), (rt, ev) => cmdFn(rt, ev), 15);
      for (const [ev, groups] of Object.entries(cfg.hooks)) {
        for (const g of groups) for (const h of g.hooks) {
          h.name = `vestige-${ev.replace(/([a-z])([A-Z])/g, '$1-$2').toLowerCase()}`;
          h.timeout = 15000;
        }
      }
      return cfg;
    }],
  ['claude-code', 'Claude Code', ['.claude', 'settings.json'], ['.claude', 'settings.json'], 'settings.json',
    ['SessionStart', 'UserPromptSubmit', 'PreToolUse', 'PermissionRequest', 'PostToolUse', 'PostToolUseFailure', 'PreCompact', 'PostCompact', 'SubagentStart', 'SubagentStop', 'Stop', 'SessionEnd'],
    'Restart Claude Code or open `/hooks` to inspect registered hooks.',
    function (cmdFn) { return claudeStyleConfig('claude-code', pairs(this.events, { SessionStart: 'startup|resume|clear|compact', PreToolUse: '*', PermissionRequest: '*', PostToolUse: '*', PostToolUseFailure: '*' }), cmdFn, 15); }],
  ['antigravity', 'Antigravity', ['.gemini', 'config', 'plugins', 'vestige', 'hooks.json'], null, 'hooks.json',
    ['SessionStart', 'PreInvocation', 'PreToolUse', 'PostToolUse', 'PostInvocation', 'Stop'],
    'Restart Antigravity if plugin hooks changed. Use `npx @vestige/init` for full bridge bundle deployment.',
    () => JSON.parse(fs.readFileSync(path.join(INIT_HOOKS, 'agy-hooks.json'), 'utf8'))],
  ['copilot', 'GitHub Copilot CLI & VS Code', ['.copilot', 'hooks', 'vestige.json'], ['.github', 'hooks', 'vestige.json'], 'vestige.json',
    ['sessionStart', 'userPromptSubmitted', 'preToolUse', 'postToolUse', 'errorOccurred', 'preCompact', 'subagentStart', 'subagentStop', 'agentStop', 'sessionEnd'],
    'Requires a trusted workspace in VS Code (`chat.useHooks` enabled; on Copilot CLI ~/.copilot/hooks/*.json loads automatically).',
    function (_cmdFn, meta = {}) {
      const node = meta.nodeBin || 'node';
      const posix = meta.bridgePosix || PORTABLE_BRIDGE;
      const win = meta.bridgeWin || WIN_BRIDGE;
      return {
        version: 1,
        hooks: Object.fromEntries(this.events.map((ev) => [ev, [{
          type: 'command',
          bash: quoteCmd([node, posix, '--runtime', 'copilot', '--event', ev], 'linux'),
          powershell: `& ${quoteCmd([node, win, '--runtime', 'copilot', '--event', ev], 'win32')}`,
          timeoutSec: 15,
        }]])),
      };
    }],
  ['windsurf', 'Windsurf Cascade', ['.codeium', 'windsurf', 'hooks.json'], ['.windsurf', 'hooks.json'], 'hooks.json',
    ['pre_user_prompt', 'pre_read_code', 'pre_write_code', 'pre_run_command', 'pre_mcp_tool_use', 'post_write_code', 'post_run_command', 'post_mcp_tool_use', 'post_cascade_response'],
    'Restart Windsurf after adding ~/.codeium/windsurf/hooks.json or workspace .windsurf/hooks.json.',
    function (cmdFn) { return { hooks: Object.fromEntries(this.events.map((ev) => [ev, [{ command: cmdFn('windsurf', ev), show_output: ev === 'pre_user_prompt' }]])) }; }],
  ['devin', 'Devin Local & CLI', ['.config', 'devin', 'hooks.v1.json'], ['.devin', 'hooks.v1.json'], 'hooks.v1.json',
    STD_6_EVENTS, 'Place in `.devin/hooks.v1.json` in your repo or merge under `hooks` in `~/.config/devin/config.json`.',
    (cmdFn) => flatHooksConfig('devin', pairs(STD_6_EVENTS, { PreToolUse: '.*', PostToolUse: '.*' }), cmdFn, 15)],
  ['opencode', 'OpenCode', ['.config', 'opencode', 'plugins', 'vestige', 'index.js'], ['.opencode', 'plugins', 'vestige', 'index.js'], 'index.js',
    ['experimental.chat.system.transform', 'tool.execute.before', 'tool.execute.after', 'experimental.session.compacting'],
    'OpenCode auto-loads JS/TS plugins from `.opencode/plugins/` or `~/.config/opencode/plugins/`.', null, ['index.js', 'package.json']],
  ['cline', 'Cline (v3.36+)', ['.cline', 'hooks', 'PreToolUse'], ['.clinerules', 'hooks', 'PreToolUse'], 'PreToolUse',
    ['TaskStart', 'UserPromptSubmit', 'PreToolUse', 'PostToolUse', 'PreCompact', 'TaskComplete'],
    'Copy the 6 executable files (`TaskStart`, `UserPromptSubmit`, `PreToolUse`, `PostToolUse`, `PreCompact`, `TaskComplete`) into `~/.cline/hooks/` (and `~/Documents/Cline/Hooks/`) or `.clinerules/hooks/`.',
    null, ['TaskStart', 'UserPromptSubmit', 'PreToolUse', 'PostToolUse', 'PreCompact', 'TaskComplete']],
  ['kiro', 'AWS Kiro IDE & CLI', ['.kiro', 'hooks', 'vestige.json'], ['.kiro', 'hooks', 'vestige.json'], 'vestige.json',
    ['UserPromptSubmit', 'PreToolUse', 'PostToolUse', 'PostFileSave', 'SessionEnd'],
    'Uses Kiro 1.x `"version": "v1"` schema in `.kiro/hooks/vestige.json` (`exit 2` blocks PreToolUse).',
    (cmdFn) => ({
      version: 'v1',
      hooks: [
        ['vestige-prompt-recall', 'UserPromptSubmit', null],
        ['vestige-pre-tool-guard', 'PreToolUse', '.*'],
        ['vestige-post-tool-reflex', 'PostToolUse', '.*'],
        ['vestige-post-file-save', 'PostFileSave', '.*'],
        ['vestige-session-end', 'SessionEnd', null],
      ].map(([name, trigger, matcher]) => ({ name, trigger, ...(matcher ? { matcher } : {}), action: { type: 'command', command: cmdFn('kiro', trigger) } })),
    })],
  ['factory-droid', 'Factory AI Droid', ['.factory', 'hooks.json'], ['.factory', 'hooks.json'], 'hooks.json',
    STD_6_EVENTS, 'Inspect and enable hooks in Factory Droid via `/hooks`.',
    (cmdFn) => flatHooksConfig('factory-droid', pairs(STD_6_EVENTS, { PreToolUse: '.*', PostToolUse: '.*' }), cmdFn, 15)],
  ['roo-code', 'Roo Code', ['.roo', 'hooks.json'], ['.roo', 'hooks.json'], 'hooks.json',
    ['sessionStart', 'beforeSubmitPrompt', 'preToolUse', 'postToolUse', 'preCompact', 'stop'],
    'Merge into `~/.roo/hooks.json` or repo `.roo/hooks.json`.',
    function (cmdFn) { return cursorStyleConfig('roo-code', pairs(this.events, CURSOR_MATCHERS), cmdFn); }],
  ['kilo-code', 'Kilo Code', ['.kilocode', 'hooks.json'], ['.kilocode', 'hooks.json'], 'hooks.json',
    CURSOR_5_EVENTS, 'Merge into `~/.kilocode/hooks.json` or repo `.kilocode/hooks.json`.',
    (cmdFn) => cursorStyleConfig('kilo-code', pairs(CURSOR_5_EVENTS, CURSOR_MATCHERS), cmdFn)],
  ['goose', 'Block Goose (v1.41+)', ['.config', 'goose', 'hooks.json'], ['.goose', 'hooks.json'], 'hooks.json',
    ['SessionStart', 'UserPromptSubmit', 'PreToolUse', 'PostToolUse', 'Stop'],
    'Enable lifecycle hooks in Goose config (`GOOSE_ENABLE_HOOKS=true`); blocks on exit code 2 + stderr.',
    function (cmdFn) { return claudeStyleConfig('goose', pairs(this.events, { PreToolUse: '.*', PostToolUse: '.*' }), cmdFn, 15); }],
  ['crush', 'Charm Crush', ['.config', 'crush', 'crush.json'], ['crush.json'], 'crush.json',
    ['PreToolUse', 'PostToolUse'], 'Flat `{ name, matcher, command, timeout }` entries inside `crush.json` `hooks`.',
    (cmdFn) => ({
      '$schema': 'https://charm.land/crush.json',
      hooks: {
        PreToolUse: [{ name: 'vestige-pre-tool', matcher: '.*', command: cmdFn('crush', 'PreToolUse'), timeout: 12 }],
        PostToolUse: [{ name: 'vestige-post-tool', matcher: '.*', command: cmdFn('crush', 'PostToolUse'), timeout: 10 }],
      },
    })],
  ['openhands', 'OpenHands', ['.openhands', 'hooks.json'], ['.openhands', 'hooks.json'], 'hooks.json',
    ['SessionStart', 'UserPromptSubmit', 'PreToolUse', 'PostToolUse', 'Stop'],
    'Place `.openhands/hooks.json` in the workspace or `~/.openhands/hooks.json`.',
    function (cmdFn) { return claudeStyleConfig('openhands', pairs(this.events, { PreToolUse: '*', PostToolUse: '*' }), cmdFn, 15); }],
  ['openclaw', 'OpenClaw', ['.openclaw', 'extensions', 'vestige-hooks', 'index.js'], null, 'index.js',
    ['before_prompt_build', 'before_tool_call', 'after_tool_call', 'agent_end'],
    'Install plugin folder into `~/.openclaw/extensions/vestige-hooks/` (`before_tool_call`, `after_tool_call`, `before_prompt_build`, `agent_end`).',
    null, ['index.js', 'openclaw.plugin.json']],
  ['amazon-q', 'Amazon Q Developer CLI', ['.aws', 'amazonq', 'cli-agents', 'q_cli_default.json'], ['.amazonq', 'cli-agents', 'vestige.json'], 'q_cli_default.json',
    ['agentSpawn', 'userPromptSubmit', 'preToolUse', 'postToolUse', 'stop'],
    'Sets `hooks.agentSpawn`, `hooks.userPromptSubmit`, `hooks.preToolUse`, `hooks.postToolUse`, `hooks.stop` in Q CLI default agent.',
    (cmdFn) => ({
      name: 'q_cli_default',
      hooks: Object.fromEntries([
        ['agentSpawn', null, 10000], ['userPromptSubmit', null, 10000], ['preToolUse', '*', 12000], ['postToolUse', '*', 10000], ['stop', null, 10000],
      ].map(([ev, matcher, timeout_ms]) => [ev, [{ ...(matcher ? { matcher } : {}), command: cmdFn('amazon-q', ev), timeout_ms }]])),
    })],
  ['continue', 'Continue', ['.continue', 'hooks.json'], ['.continue', 'hooks.json'], 'hooks.json',
    CURSOR_5_EVENTS, 'Copy into `~/.continue/hooks.json` or repo `.continue/hooks.json`.',
    (cmdFn) => cursorStyleConfig('continue', pairs(CURSOR_5_EVENTS, CURSOR_MATCHERS), cmdFn)],
  ['zed', 'Zed', ['.config', 'zed', 'hooks.json'], ['.zed', 'hooks.json'], 'hooks.json',
    ['sessionStart', 'preToolUse', 'postToolUse', 'stop'],
    'Also add `"context_servers": { "vestige": { "command": "vestige-mcp", "args": [] } }` to `~/.config/zed/settings.json`.',
    function (cmdFn) { return cursorStyleConfig('zed', pairs(this.events, CURSOR_MATCHERS), cmdFn); }],
  ['amp', 'Sourcegraph Amp', ['.config', 'amp', 'hooks.json'], ['.amp', 'hooks.json'], 'hooks.json',
    CURSOR_5_EVENTS, 'Copy into `~/.config/amp/hooks.json` (`XDG_CONFIG_HOME/amp/hooks.json`).',
    (cmdFn) => cursorStyleConfig('amp', pairs(CURSOR_5_EVENTS, CURSOR_MATCHERS), cmdFn)],
  ['aider', 'Aider CLI Wrapper', null, null, 'aider-vestige.mjs',
    ['SessionStart', 'UserPromptSubmit', 'PostToolUse', 'Stop'],
    'Run `node hooks/runtimes/aider/aider-vestige.mjs` instead of bare `aider` to wrap session recall, git receipts, and Stop auto-save.',
    null, ['aider-vestige.mjs']],
  ['python-sdks', 'Python Agent SDKs (CrewAI, OpenAI Agents SDK, LangChain / LangGraph)', null, null, 'vestige_hooks.py',
    ['SessionStart', 'UserPromptSubmit', 'PreToolUse', 'PostToolUse', 'Stop'],
    'Import `register_crewai_hooks`, `langchain_wrap_tool_call`, or `openai_agents_tool_guard` from `vestige_hooks.py`.',
    null, ['vestige_hooks.py']],
].map(defineRt);
const RT_BY_ID = new Map(RUNTIMES.map((r) => [r.id, r]));

function renderReadme(rt) {
  const gPath = rt.globalHookFile ? rt.globalHookFile('~').replace(/\\/g, '/') : 'Wrapper / SDK import (see below)';
  const pPath = rt.projectHookFile ? rt.projectHookFile('<repo>').replace(/\\/g, '/') : 'N/A (global/SDK)';
  return [
    `# Vestige Hooks — ${rt.name}`, '', 'One-command install across OSes:', '', '```sh',
    `node hooks/runtimes/install.js --runtime ${rt.id}`,
    '# Optional: fail-closed Operator Guard (114 STOP rules)',
    `node hooks/runtimes/install.js --runtime ${rt.id} --guard`, '```', '',
    `- **Config / Adapter File**: \`${rt.configFileName}\``,
    `- **User / Global Path**: \`${gPath}\``,
    `- **Project / Repo Path**: \`${pPath}\``,
    `- **Events Wired**: ${rt.events.map((e) => `\`${e}\``).join(', ')}`,
    '- **Capabilities Included**:',
    '  - Zero-Prompt Recall (`SessionStart` / `UserPromptSubmit`)',
    '  - Deterministic Call Coach (CC-001..CC-016 alias + default parameter optimization)',
    '  - Operator Guard + `precedent(query="stops"|"scan_secrets")` enforcement',
    "  - Anti-Spiral escalation, Chesterton's Fence, Prefrontal Blast-Radius",
    '  - Git `post-commit` receipt automation + Stop proof-carrying finish',
    `- **Activation Note**: ${rt.trustNote}`, '',
  ].join('\n');
}

function emitAll() {
  for (const rt of RUNTIMES) {
    const dir = path.join(ROOT, rt.id);
    fs.mkdirSync(dir, { recursive: true });
    if (rt.buildConfig) {
      const data = rt.buildConfig(
        (runtime, ev) => bridgeCmd(runtime, ev, 'node', PORTABLE_BRIDGE, 'linux'),
        { nodeBin: 'node', bridgePosix: PORTABLE_BRIDGE, bridgeWin: WIN_BRIDGE }
      );
      fs.writeFileSync(path.join(dir, rt.configFileName), JSON.stringify(data, null, 2) + '\n', 'utf8');
    }
    fs.writeFileSync(path.join(dir, 'README.md'), renderReadme(rt), 'utf8');
  }
  const rows = RUNTIMES.map((rt) => {
    const loc = rt.globalHookFile ? rt.globalHookFile('~').replace(/\\/g, '/') : rt.projectHookFile ? rt.projectHookFile('<repo>').replace(/\\/g, '/') : rt.configFileName;
    const sample = rt.events.slice(0, 3).map((e) => `\`${e}\``).join(', ') + (rt.events.length > 3 ? ', ...' : '');
    return `| **${rt.name}** | [\`${rt.id}/\`](./${rt.id}/) | \`${loc}\` | ${rt.events.length} events (${sample}) |`;
  }).join('\n');
  fs.writeFileSync(path.join(ROOT, 'README.md'), [
    '# Vestige Multi-Runtime Hook Bundles (24 Runtimes · 2026)', '',
    "Drop-in, schema-verified Vestige hook configurations, native plugins, and SDK adapters for **every major 2026 AI coding runtime**. Every bundle routes through Vestige's single shared engine ([packages/vestige-init/hooks/vestige-bridge.cjs](../../packages/vestige-init/hooks/vestige-bridge.cjs)):", '',
    '- **Zero-Prompt Recall + Capsule + Active Intentions** on session start & prompt submit',
    '- **Call Coach (CC-001..CC-016)** pre-execution alias & token-budget optimization',
    '- **Operator Guard + `precedent()`** fail-closed safety & secret-scan commit gates',
    "- **Anti-Spiral, Chesterton's Fence & Blast-Radius** hard gates across long runs",
    '- **Proof-Carrying Finish** at Stop + git `post-commit` receipt capture', '',
    '## Quick Install', '', '```sh',
    'node hooks/runtimes/install.js --runtime codex',
    'node hooks/runtimes/install.js --runtime copilot --project /path/to/repo',
    'node hooks/runtimes/install.js --all --guard', '```', '',
    'Or use `@vestige/init`: `npx @vestige/init --guard`', '',
    '## Runtime Matrix (24 Runtimes)', '',
    '| Runtime | Folder | Target Config Location | Events |', '|---|---|---|---|', rows, '',
  ].join('\n'), 'utf8');
}

function deepMergeHooks(target, incoming) {
  if (!target || typeof target !== 'object' || Array.isArray(target)) return incoming;
  const out = { ...target };
  for (const k of ['version', '$schema', 'name']) {
    if (incoming[k] !== undefined && out[k] === undefined) out[k] = incoming[k];
  }
  const pushUnique = (dst, items) => {
    const merged = Array.isArray(dst) ? [...dst] : [];
    for (const item of items) {
      if (!merged.some((x) => JSON.stringify(x) === JSON.stringify(item))) merged.push(item);
    }
    return merged;
  };
  if (Array.isArray(incoming.hooks) && Array.isArray(out.hooks || [])) {
    out.hooks = pushUnique(out.hooks, incoming.hooks);
    return out;
  }
  const srcHooks = incoming.hooks && typeof incoming.hooks === 'object' ? incoming.hooks : incoming;
  const dst = incoming.hooks ? (out.hooks && typeof out.hooks === 'object' ? { ...out.hooks } : {}) : out;
  for (const [ev, list] of Object.entries(srcHooks)) {
    if (Array.isArray(list)) dst[ev] = pushUnique(dst[ev], list);
  }
  if (incoming.hooks) out.hooks = dst;
  return out;
}

function defaultPlatformDataDir(home = os.homedir(), platform = process.platform, env = process.env) {
  if (env?.VESTIGE_DATA_DIR && String(env.VESTIGE_DATA_DIR).trim()) {
    return String(env.VESTIGE_DATA_DIR).trim().replace(/^~(?=$|[\\/])/, home);
  }
  const primary = platform === 'win32'
    ? path.join((env && env.APPDATA) || path.join(home, 'AppData', 'Roaming'), 'vestige', 'core', 'data')
    : platform === 'darwin'
      ? path.join(home, 'Library', 'Application Support', 'com.vestige.core')
      : path.join((env && env.XDG_DATA_HOME) || path.join(home, '.local', 'share'), 'vestige');
  const legacy = path.join(home, '.vestige', 'store');
  return !fs.existsSync(primary) && fs.existsSync(legacy) ? legacy : primary;
}

function stripJsoncComments(text) {
  let out = '', inStr = false, esc = false;
  for (let i = 0; i < text.length; i += 1) {
    const c = text[i], n = text[i + 1];
    if (inStr) {
      out += c;
      esc = !esc && c === '\\';
      if (!esc && c === '"') inStr = false;
    } else if (c === '"') {
      inStr = true; out += c;
    } else if (c === '/' && n === '/') {
      while (i < text.length && text[i] !== '\n') i += 1;
      out += '\n';
    } else if (c === '/' && n === '*') {
      for (i += 2; i < text.length && !(text[i] === '*' && text[i + 1] === '/'); i += 1);
      i += 1;
    } else {
      out += c;
    }
  }
  return out.replace(/,\s*([}\]])/g, '$1');
}

function installSharedRuntime(home, { guard = false, dryRun = false } = {}) {
  const baseHooksDir = path.join(home, '.vestige', 'memory', 'hooks');
  const libDir = path.join(home, '.vestige', 'memory', 'lib');
  if (!dryRun) {
    fs.mkdirSync(baseHooksDir, { recursive: true });
    fs.mkdirSync(libDir, { recursive: true });
    for (const file of SHARED_HOOK_FILES) {
      const src = path.join(INIT_HOOKS, file);
      if (fs.existsSync(src)) fs.copyFileSync(src, path.join(baseHooksDir, file));
    }
    fs.copyFileSync(path.join(INIT_LIB, 'memory-triggers.cjs'), path.join(libDir, 'memory-triggers.cjs'));
    const cfgPath = path.join(home, '.vestige', 'memory', 'bridge.json');
    let prev = {};
    try { prev = JSON.parse(fs.readFileSync(cfgPath, 'utf8')); } catch {}
    fs.writeFileSync(cfgPath, JSON.stringify({
      ...prev,
      requireGate: Boolean(guard || prev.requireGate),
      hooksDir: baseHooksDir,
      dataDir: prev.dataDir || defaultPlatformDataDir(home),
    }, null, 2) + '\n', 'utf8');
  }
  return path.join(baseHooksDir, 'vestige-bridge.cjs');
}

function installRuntime(rtId, { home = os.homedir(), projectDir = '', guard = false, dryRun = false, nodeBin = process.execPath, bridgePathOverride = '' } = {}) {
  const rt = RT_BY_ID.get(rtId);
  if (!rt) throw new Error(`Unknown runtime "${rtId}". Known: ${RUNTIMES.map((r) => r.id).join(', ')}`);
  const bridgePath = bridgePathOverride || installSharedRuntime(home, { guard, dryRun });
  const targetFile = projectDir ? rt.projectHookFile?.(projectDir) : rt.globalHookFile?.(home);
  if (!targetFile) return { id: rt.id, status: 'manual', note: rt.trustNote, written: [] };

  if (rt.customDirFiles) {
    const destDir = path.dirname(targetFile), srcDir = path.join(ROOT, rt.id);
    if (!dryRun) fs.mkdirSync(destDir, { recursive: true });
    const written = rt.customDirFiles.map((name) => {
      const dest = path.join(destDir, name);
      if (!dryRun) {
        fs.copyFileSync(path.join(srcDir, name), dest);
        if (process.platform !== 'win32' && !name.endsWith('.json')) try { fs.chmodSync(dest, 0o755); } catch {}
      }
      return dest;
    });
    return { id: rt.id, status: dryRun ? 'preview' : 'installed', written };
  }

  const incoming = rt.buildConfig(
    (runtime, ev) => bridgeCmd(runtime, ev, nodeBin, bridgePath, process.platform),
    { nodeBin, bridgePosix: bridgePath, bridgeWin: bridgePath }
  );
  let next = incoming, backup = null;
  if (fs.existsSync(targetFile)) {
    const raw = fs.readFileSync(targetFile, 'utf8');
    if (raw.trim()) {
      const existing = JSON.parse(stripJsoncComments(raw));
      next = deepMergeHooks(existing, incoming);
      if (!dryRun && JSON.stringify(existing) !== JSON.stringify(next)) {
        backup = `${targetFile}.vestige-backup-${Date.now()}-${crypto.randomBytes(2).toString('hex')}`;
        fs.copyFileSync(targetFile, backup);
      }
    }
  }
  if (!dryRun) {
    fs.mkdirSync(path.dirname(targetFile), { recursive: true });
    fs.writeFileSync(targetFile, JSON.stringify(next, null, 2) + '\n', 'utf8');
  }
  return { id: rt.id, status: dryRun ? 'preview' : 'installed', written: [targetFile], backup };
}

function detectInstalledRuntimes(home = os.homedir()) {
  const genericRoots = new Set(['.', '.config', '.gemini', '.aws'].map((s) => path.resolve(home, s)));
  return RUNTIMES.filter((rt) => {
    if (!rt.globalHookFile) return false;
    const p = path.resolve(rt.globalHookFile(home));
    const d1 = path.dirname(p), d2 = path.dirname(d1);
    return fs.existsSync(p) || (!genericRoots.has(d1) && fs.existsSync(d1)) || (!genericRoots.has(d2) && fs.existsSync(d2));
  });
}

if (require.main === module) {
  const args = process.argv.slice(2);
  if (args.includes('--emit')) {
    emitAll();
    console.log(`Emitted ${RUNTIMES.length} runtime folders under ${ROOT}`);
    process.exit(0);
  }
  if (args.includes('--list')) {
    for (const rt of RUNTIMES) console.log(`${rt.id.padEnd(16)} | ${rt.name.padEnd(36)} | ${rt.events.length} events`);
    process.exit(0);
  }
  const idx = args.indexOf('--runtime'), pIdx = args.indexOf('--project');
  const projectDir = pIdx >= 0 ? path.resolve(args[pIdx + 1]) : '';
  const guard = args.includes('--guard'), dryRun = args.includes('--dry-run');
  const requested = args.includes('--all')
    ? detectInstalledRuntimes().map((r) => r.id)
    : (idx >= 0 ? String(args[idx + 1] || '').split(',').map((s) => s.trim()).filter(Boolean) : []);
  if (!requested.length) {
    console.log('Usage: node install.js --runtime <id[,id2]> [--project <dir>] [--guard] [--dry-run] | --all | --list | --emit');
    process.exit(0);
  }
  console.log(JSON.stringify(requested.map((id) => installRuntime(id, { projectDir, guard, dryRun })), null, 2));
}

module.exports = { RUNTIMES, installRuntime, emitAll, detectInstalledRuntimes, deepMergeHooks };
