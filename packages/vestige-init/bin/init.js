#!/usr/bin/env node

const fs = require('fs');
const path = require('path');
const os = require('os');
const readline = require('readline');
const { execFileSync, execSync, spawn } = require('child_process');

// scripts/setup.sh downloads this file on its own without lib/, falling back to clients-only wizard.
let kernel = null;
try { kernel = require('../lib/vestige-kernel.js'); } catch {}

let PACKAGE_VERSION = process.env.VESTIGE_INIT_VERSION || '0.0.0';
if (!process.env.VESTIGE_INIT_VERSION) {
  try { PACKAGE_VERSION = require('../package.json').version; } catch {}
}
const HOME = os.homedir();
const PLATFORM = os.platform();
const RAW_ARGS = process.argv.slice(2);
const FLAGS = new Set(RAW_ARGS);
const JSON_OUTPUT = FLAGS.has('--json');
const DRY_RUN = FLAGS.has('--dry-run');
const CLIENTS_ONLY = FLAGS.has('--clients-only') || !kernel;
const NO_GATE = FLAGS.has('--no-gate') || CLIENTS_ONLY;
const NO_HOOKS = FLAGS.has('--no-hooks') || CLIENTS_ONLY;

const valuesFor = (flag) => RAW_ARGS.flatMap((a, i) => (a === flag && RAW_ARGS[i + 1] ? [RAW_ARGS[i + 1]] : []));
const print = (...args) => { if (!JSON_OUTPUT) console.log(...args); };

const ANSI = process.stdout.isTTY && !process.env.NO_COLOR && !JSON_OUTPUT && process.env.TERM !== 'dumb';
const wrap = (code) => (v) => (ANSI ? `\x1b[${code}m${v}\x1b[0m` : v);
const tone = {
  cyan: wrap('38;5;51'), violet: wrap('38;5;141'), magenta: wrap('1;38;5;213'),
  electric: wrap('1;38;5;87'), dim: wrap('2'), green: wrap('38;5;84'), amber: wrap('38;5;222'),
};

function banner() {
  print('');
  print(tone.cyan('  ╭──────────────────────────────────────────────╮'));
  print(`${tone.cyan('  │')}  ${tone.violet('VESTIGE')}  ${tone.dim('// LOCAL CONTROL PLANE')}            ${tone.cyan('│')}`);
  print(`${tone.cyan('  │')}  ${tone.dim('memory  →  clients  →  rules  →  gate')}        ${tone.cyan('│')}`);
  print(tone.cyan('  ╰──────────────────────────────────────────────╯'));
  print(tone.dim(`  setup wizard v${PACKAGE_VERSION} · no cloud account · no telemetry`));
  print('');
}

const hasCmd = (cmd) => {
  try { execSync(PLATFORM === 'win32' ? `where ${cmd}` : `which ${cmd}`, { stdio: 'ignore', windowsHide: true }); return true; }
  catch { return false; }
};
const appSupportPath = (...segs) => path.join(
  PLATFORM === 'darwin' ? path.join(HOME, 'Library', 'Application Support')
    : PLATFORM === 'win32' ? (process.env.APPDATA || path.join(HOME, 'AppData', 'Roaming'))
    : path.join(HOME, '.config'),
  ...segs
);

const IDE_CONFIGS = {
  'Claude Code': {
    detect: () => hasCmd('claude'),
    configPath: () => path.join(HOME, '.claude', 'settings.json'),
    format: 'claude-code',
    inject: (binaryPath) => {
      try {
        const result = PLATFORM === 'win32'
          ? execFileSync(process.env.ComSpec || 'cmd.exe', ['/d', '/s', '/c', `"claude.cmd mcp add vestige "${String(binaryPath).replace(/"/g, '""')}" -s user"`], { encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'], windowsVerbatimArguments: true, windowsHide: true })
          : execFileSync('claude', ['mcp', 'add', 'vestige', binaryPath, '-s', 'user'], { encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'], windowsHide: true });
        if (result.includes('already exists')) { print('  [skip] Claude Code — already configured'); return false; }
        return true;
      } catch (err) {
        if ((err.stdout || err.stderr || '').includes('already exists')) print('  [skip] Claude Code — already configured');
        return false;
      }
    },
  },
  'Claude Desktop': {
    detect: () => fs.existsSync(appSupportPath('Claude', 'claude_desktop_config.json')),
    configPath: () => appSupportPath('Claude', 'claude_desktop_config.json'),
    format: 'mcpServers', key: 'mcpServers',
  },
  'Cursor': {
    detect: () => (PLATFORM === 'darwin' ? fs.existsSync('/Applications/Cursor.app') : fs.existsSync(path.join(HOME, '.cursor'))) || fs.existsSync(path.join(HOME, '.cursor', 'mcp.json')),
    configPath: () => path.join(HOME, '.cursor', 'mcp.json'),
    format: 'mcpServers', key: 'mcpServers',
  },
  'VS Code (Copilot)': {
    detect: () => hasCmd('code') || (PLATFORM === 'darwin' && fs.existsSync('/Applications/Visual Studio Code.app')),
    configPath: () => appSupportPath('Code', 'User', 'mcp.json'),
    format: 'vscode', key: 'servers',
    note: 'Tip: For project-level config, create .vscode/mcp.json with {"servers": {"vestige": ...}}',
  },
  'OpenCode': {
    detect: () => hasCmd('opencode') || fs.existsSync(path.join(HOME, '.config', 'opencode')),
    configPath: () => path.join(HOME, '.config', 'opencode', 'opencode.json'),
    format: 'opencode', key: 'mcp',
    note: 'Tip: For project-level memory, add the same mcp.vestige block to an opencode.json in your repo root.',
  },
  'Xcode 26.3': {
    detect: () => PLATFORM === 'darwin' && (fs.existsSync('/Applications/Xcode.app') || fs.existsSync(path.join(HOME, 'Library', 'Developer', 'Xcode'))),
    configPath: () => path.join(HOME, 'Library', 'Developer', 'Xcode', 'CodingAssistant', 'ClaudeAgentConfig', '.claude'),
    format: 'xcode', key: 'projects',
  },
  'JetBrains (Junie)': {
    detect: () => fs.existsSync(PLATFORM === 'darwin' ? path.join(HOME, 'Library', 'Application Support', 'JetBrains') : path.join(HOME, '.config', 'JetBrains')),
    configPath: () => path.join(HOME, '.junie', 'mcp', 'mcp.json'),
    format: 'mcpServers', key: 'mcpServers',
  },
  'Windsurf': {
    detect: () => fs.existsSync(path.join(HOME, '.codeium', 'windsurf', 'mcp_config.json')) || (PLATFORM === 'darwin' && fs.existsSync('/Applications/Windsurf.app')),
    configPath: () => path.join(HOME, '.codeium', 'windsurf', 'mcp_config.json'),
    format: 'mcpServers', key: 'mcpServers',
  },
};

function findBinary() {
  if (process.env.VESTIGE_MCP_PATH && fs.existsSync(process.env.VESTIGE_MCP_PATH)) return process.env.VESTIGE_MCP_PATH;
  const exeSuffix = PLATFORM === 'win32' ? '.exe' : '';
  const candidates = [
    path.join(HOME, '.vestige', 'bin', `vestige-mcp${exeSuffix}`),
    path.join(HOME, '.local', 'bin', `vestige-mcp${exeSuffix}`),
    path.join('/usr', 'local', 'bin', `vestige-mcp${exeSuffix}`),
    path.join(HOME, '.cargo', 'bin', `vestige-mcp${exeSuffix}`),
  ];
  try {
    const npmPrefix = execSync('npm prefix -g', { encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'], windowsHide: true }).trim();
    candidates.push(PLATFORM === 'win32' ? path.join(npmPrefix, `vestige-mcp${exeSuffix}`) : path.join(npmPrefix, 'bin', 'vestige-mcp'));
  } catch {}
  try {
    const firstMatch = execSync(PLATFORM === 'win32' ? 'where vestige-mcp' : 'which vestige-mcp', { encoding: 'utf8', stdio: ['pipe', 'pipe', 'ignore'] })
      .trim().split(/\r?\n/).map((l) => l.trim()).find(Boolean);
    if (firstMatch) candidates.unshift(firstMatch);
  } catch {}
  return candidates.find((c) => c && fs.existsSync(c)) || null;
}

function stripJsonComments(input) {
  let out = '', inString = false, escaped = false;
  for (let i = 0; i < input.length; i++) {
    const c = input[i], n = input[i + 1];
    if (inString) { out += c; if (escaped) escaped = false; else if (c === '\\') escaped = true; else if (c === '"') inString = false; continue; }
    if (c === '"') { inString = true; out += c; continue; }
    if (c === '/' && n === '/') { while (i < input.length && input[i] !== '\n') i++; out += '\n'; continue; }
    if (c === '/' && n === '*') { i += 2; while (i < input.length && !(input[i] === '*' && input[i + 1] === '/')) i++; i++; continue; }
    out += c;
  }
  return out.replace(/,\s*([}\]])/g, '$1');
}

function readJsonSafe(filePath) {
  try {
    return JSON.parse(stripJsonComments(fs.readFileSync(filePath, 'utf8')));
  } catch (err) {
    if (fs.existsSync(filePath)) throw new Error(`Could not parse ${filePath}: ${err.message}`);
    return null;
  }
}

function ensureDir(filePath) {
  const dir = path.dirname(filePath);
  if (dir && dir !== '.') fs.mkdirSync(dir, { recursive: true });
}

function writeJsonAtomic(filePath, value) {
  ensureDir(filePath);
  let backupPath = null;
  if (fs.existsSync(filePath)) {
    backupPath = `${filePath}.bak.${new Date().toISOString().replace(/[:.]/g, '-')}`;
    fs.copyFileSync(filePath, backupPath);
    try { fs.chmodSync(backupPath, 0o600); } catch {}
  }
  const tempPath = `${filePath}.tmp-${process.pid}-${Date.now()}`;
  fs.writeFileSync(tempPath, `${JSON.stringify(value, null, 2)}\n`, { mode: 0o600 });
  for (let attempt = 0; attempt < 6; attempt++) {
    try { fs.renameSync(tempPath, filePath); break; } catch (err) {
      if (attempt < 5 && err && (err.code === 'EPERM' || err.code === 'EBUSY' || err.code === 'EACCES')) {
        const deadline = Date.now() + 25 * (attempt + 1);
        while (Date.now() < deadline) { /* bounded spin for Windows AV lock */ }
        continue;
      }
      try { fs.unlinkSync(tempPath); } catch {}
      throw err;
    }
  }
  try { fs.chmodSync(filePath, 0o600); } catch {}
  return backupPath;
}

function injectConfig(ide, ideName, binaryPath) {
  const configPath = ide.configPath();
  if (!configPath) return false;
  if (ide.format === 'claude-code') return { status: ide.inject(binaryPath) ? 'written' : 'skipped', backupPath: null };

  ensureDir(configPath);
  const config = readJsonSafe(configPath) || {};
  const skip = () => { print(`  [skip] ${ideName} — already configured`); return { status: 'skipped', backupPath: null }; };
  const baseEntry = { command: binaryPath, args: [], env: {} };

  if (ide.format === 'xcode') {
    if (config.projects?.['*']?.mcpServers?.vestige) return skip();
    config.projects ||= {};
    config.projects['*'] ||= {};
    config.projects['*'].mcpServers ||= {};
    config.projects['*'].mcpServers.vestige = { type: 'stdio', command: binaryPath, args: [], env: { PATH: '/usr/local/bin:/usr/bin:/bin' } };
  } else if (ide.format === 'vscode') {
    config.servers ||= {};
    if (config.servers.vestige) return skip();
    config.servers.vestige = { type: 'stdio', ...baseEntry };
  } else if (ide.format === 'opencode') {
    config.$schema ||= 'https://opencode.ai/config.json';
    config.mcp ||= {};
    let migrated = false;
    if (config.mcpServers?.vestige) {
      delete config.mcpServers.vestige;
      migrated = true;
      if (!Object.keys(config.mcpServers).length) delete config.mcpServers;
      print(`  [migrate] ${ideName} — moved vestige from mcpServers to mcp`);
    }
    if (config.mcp.vestige) { if (!migrated) return skip(); }
    else config.mcp.vestige = { type: 'local', command: [binaryPath], enabled: true, timeout: 10000, environment: {} };
  } else {
    const key = ide.key || 'mcpServers';
    config[key] ||= {};
    if (config[key].vestige) return skip();
    config[key].vestige = baseEntry;
  }

  const backupPath = writeJsonAtomic(configPath, config);
  if (backupPath) print(`  [backup] ${path.basename(backupPath)}`);
  return { status: 'written', backupPath };
}

function ask(question) {
  const terminal = readline.createInterface({ input: process.stdin, output: process.stdout });
  return new Promise((resolve) => terminal.question(question, (answer) => { terminal.close(); resolve(answer.trim()); }));
}

const CLIENT_ALIASES = {
  claude: 'Claude Code', 'claude-code': 'Claude Code', 'claude-desktop': 'Claude Desktop',
  cursor: 'Cursor', vscode: 'VS Code (Copilot)', 'vs-code': 'VS Code (Copilot)',
  opencode: 'OpenCode', xcode: 'Xcode 26.3', jetbrains: 'JetBrains (Junie)', junie: 'JetBrains (Junie)', windsurf: 'Windsurf',
};

const requestedClientNames = () => valuesFor('--client')
  .flatMap((v) => v.split(',')).map((v) => v.trim().toLowerCase()).filter(Boolean)
  .map((value) => ({ value, name: CLIENT_ALIASES[value] }));

const usage = () => [
  'Usage: vestige-init [--yes] [--client <name>] [--no-gate] [--no-hooks] [--dry-run] [--json]',
  '',
  'Installs the whole Vestige system on this machine, in order:',
  '  the vestige binaries, the Strata memory store, your MCP clients, the Claude Code',
  '  rules hook, and Operator Lite (the free gate). Run it in your own terminal.',
  '',
  '  --yes               connect every detected client without a prompt',
  '  --interactive       choose detected clients in this terminal',
  '  --client <name>     configure one explicit client (claude-code, cursor, vscode, opencode, xcode, jetbrains, windsurf)',
  '  --no-gate           skip Operator Lite',
  '  --no-hooks          skip the Claude Code rules hook',
  '  --clients-only      only connect clients to an installed vestige-mcp (the setup wizard before 5.0.1)',
  '  --dry-run           show what would change without writing anything',
  '  --json              print a machine-readable result',
  '  --line-menu         use the numbered text selector instead of keyboard control',
  '  --no-animate        keep the keyboard selector still',
].join('\n');

function selectedByName(detected, requests) {
  const unknown = requests.filter(({ name }) => !name);
  if (unknown.length) throw new Error(`unknown client: ${unknown.map(({ value }) => value).join(', ')}`);
  const wanted = new Set(requests.map(({ name }) => name));
  const selected = detected.filter(({ name }) => wanted.has(name));
  if (selected.length !== wanted.size) {
    throw new Error(`requested client not detected: ${[...wanted].filter((n) => !selected.some((c) => c.name === n)).join(', ')}`);
  }
  return selected;
}

const supportsSignalField = () => !JSON_OUTPUT && !process.env.CI && !FLAGS.has('--line-menu')
  && process.env.TERM !== 'dumb' && process.stdin.isTTY && process.stdout.isTTY && typeof process.stdin.setRawMode === 'function';

function signalFieldLines(detected, cursor, selected, phase, notice = '') {
  const aura = ['·  ·  ◌  ·  ·', '·  ◌  ✦  ◌  ·', '◌  ✦  ◉  ✦  ◌', '·  ✦  ◌  ✦  ·'][phase % 4];
  const glyphs = [tone.cyan('◉'), tone.electric('✦'), tone.magenta('◈'), tone.electric('✧')];
  const width = Math.min(process.stdout.columns || 74, 80);
  const lines = [];
  if (width >= 72) {
    const rule = '═'.repeat(width - 4);
    lines.push(`  ${tone.cyan(`╭${rule}╮`)}`);
    lines.push(`  ${tone.cyan('│')}  ${tone.magenta('VESTIGE')} ${tone.dim('// LOCAL CONTROL PLANE')} ${tone.electric(aura)} ${' '.repeat(Math.max(0, width - 49))}${tone.cyan('│')}`);
    lines.push(`  ${tone.cyan(`╰${rule}╯`)}`);
  } else {
    lines.push(`  ${tone.magenta('VESTIGE')} ${tone.dim('// LOCAL CONTROL PLANE')} ${tone.electric(aura)}`);
  }
  lines.push('', `  ${tone.violet('02')}  ${tone.electric('CHOOSE YOUR LOCAL CLIENTS')}  ${tone.dim(`${selected.size} selected`)}`);
  lines.push(`      ${tone.magenta('◉')} ${tone.dim('STRATA')}  ${tone.dim('local evidence source')}`);
  detected.forEach(({ name }, index) => {
    const active = index === cursor, checked = selected.has(index);
    const mark = checked ? glyphs[(phase + index) % 4] : tone.dim('○');
    lines.push(`      ${active ? tone.electric('›') : ' '} ${mark}  ${active ? tone.electric(name.padEnd(24)) : name.padEnd(24)} ${checked ? tone.green('ARMED') : tone.dim('idle')}`);
  });
  lines.push('', `  ${tone.electric('↑↓ / j k')} move   ${tone.electric('space')} toggle   ${tone.electric('A')} all   ${tone.electric('N')} none`);
  lines.push(`  ${tone.electric('enter')} review changes   ${tone.electric('esc / Q')} skip clients`);
  lines.push(tone.dim('  Selection stays local until you approve the review screen.'));
  lines.push(notice ? tone.amber(`  ${notice}`) : tone.dim('  Every selected configuration is backed up before Vestige is added.'));
  return lines;
}

function paintTransient(lines, state) {
  if (state.lineCount > 0) process.stdout.write(`\x1b[${state.lineCount}A`);
  for (let i = 0; i < Math.max(lines.length, state.lineCount); i++) process.stdout.write(`\r\x1b[2K${lines[i] || ''}\n`);
  state.lineCount = lines.length;
}

function reviewSelectedClients(detected, selected) {
  return new Promise((resolve) => {
    print('', tone.cyan('  02  REVIEW LOCAL CHANGES'));
    detected.filter((_, i) => selected.has(i)).forEach(({ name }) => print(`      ${tone.magenta('◉')}  ${name}`));
    print('', tone.dim('  Vestige will add an MCP server entry for these clients.'), tone.dim('  Existing file-based configuration is backed up before modification.'), '');
    print(`  ${tone.electric('enter')} write local configuration   ${tone.electric('esc')} go back   ${tone.electric('Q')} skip clients`);
    const wasRaw = Boolean(process.stdin.isRaw);
    const done = (res) => {
      process.stdin.off('keypress', onKey);
      process.stdin.setRawMode(wasRaw);
      process.stdin.pause();
      print('');
      resolve(res);
    };
    const onKey = (_v, key = {}) => {
      if (key.name === 'return' || key.name === 'enter') done('confirm');
      else if (key.name === 'escape') done('back');
      else if (key.name === 'q' || (key.ctrl && key.name === 'c')) { if (key.ctrl) process.exitCode = 130; done('cancel'); }
    };
    readline.emitKeypressEvents(process.stdin);
    process.stdin.setRawMode(true);
    process.stdin.resume();
    process.stdin.on('keypress', onKey);
  });
}

async function selectClientsWithSignalField(detected) {
  const state = { lineCount: 0 }, selected = new Set(detected.map((_, i) => i));
  let cursor = 0, phase = 0, notice = '';
  const reducedMotion = FLAGS.has('--no-animate') || process.env.VESTIGE_REDUCE_MOTION === '1';
  const redraw = () => paintTransient(signalFieldLines(detected, cursor, selected, phase, notice), state);

  const choose = await new Promise((resolve) => {
    const wasRaw = Boolean(process.stdin.isRaw);
    let timer = null;
    const done = (result) => {
      if (timer) clearInterval(timer);
      process.stdin.off('keypress', onKey);
      if (process.stdout.off) process.stdout.off('resize', redraw);
      process.stdin.setRawMode(wasRaw);
      process.stdin.pause();
      process.stdout.write('\x1b[?25h\n');
      resolve(result);
    };
    const onKey = (_v, key = {}) => {
      notice = '';
      if (key.ctrl && key.name === 'c') { process.exitCode = 130; return done('cancel'); }
      if (key.name === 'escape' || key.name === 'q') return done('cancel');
      if (key.name === 'return' || key.name === 'enter') {
        if (!selected.size) { notice = 'No clients selected — Space toggles, A selects all.'; return redraw(); }
        return done('review');
      }
      if (key.name === 'up' || key.name === 'k') cursor = (cursor + detected.length - 1) % detected.length;
      else if (key.name === 'down' || key.name === 'j') cursor = (cursor + 1) % detected.length;
      else if (key.name === 'space') selected.has(cursor) ? selected.delete(cursor) : selected.add(cursor);
      else if (key.name === 'a') detected.forEach((_, i) => selected.add(i));
      else if (key.name === 'n') selected.clear();
      if (!selected.size) notice = 'No clients selected — Space toggles, A selects all.';
      redraw();
    };
    readline.emitKeypressEvents(process.stdin);
    process.stdout.write('\x1b[?25l');
    process.stdin.setRawMode(true);
    process.stdin.resume();
    process.stdin.on('keypress', onKey);
    if (process.stdout.on) process.stdout.on('resize', redraw);
    if (!reducedMotion) timer = setInterval(() => { phase = (phase + 1) % 4; redraw(); }, 320);
    redraw();
  });

  if (choose === 'cancel') return [];
  if (!selected.size) return selectClientsWithSignalField(detected);
  const review = await reviewSelectedClients(detected, selected);
  return review === 'confirm' ? detected.filter((_, i) => selected.has(i)) : review === 'cancel' ? [] : selectClientsWithSignalField(detected);
}

async function selectClients(detected) {
  const requests = requestedClientNames();
  const interactive = FLAGS.has('--interactive') || (process.stdin.isTTY && !JSON_OUTPUT && !FLAGS.has('--all') && !FLAGS.has('--yes') && !requests.length && !DRY_RUN);
  if (requests.length) return selectedByName(detected, requests);
  if (DRY_RUN || FLAGS.has('--yes')) return detected;
  if (FLAGS.has('--all')) throw new Error('--all changes every detected client; add --yes to confirm');
  if (!interactive) throw new Error('non-interactive mode makes no changes by default; use --dry-run, --client <name>, or --yes');
  if (supportsSignalField()) return selectClientsWithSignalField(detected);

  print(tone.cyan('  02  DETECTED CLIENTS'));
  detected.forEach(({ name }, i) => print(`      ${tone.violet(String(i + 1).padStart(2, '0'))}  ${name}`));
  print(`      ${tone.violet('A ')}  Configure every detected client`);
  print(`      ${tone.violet('Q ')}  Skip client connections`, '', tone.dim('  Each selected configuration is backed up before Vestige is added.'));
  const answer = (await ask(tone.cyan('  Choose clients [A]: '))).toLowerCase();
  if (!answer || answer === 'a' || answer === 'all') return detected;
  if (answer === 'q' || answer === 'quit') return [];
  const selections = new Set(answer.split(/[\s,]+/).map(Number).filter(Number.isInteger));
  const selected = detected.filter((_, i) => selections.has(i + 1));
  if (!selected.length) print(tone.amber('  No valid client selection. Nothing changed.'));
  return selected;
}

const GATE_LINES = {
  installed: (g) => `Operator Lite ${g.version} is guarding your agents`,
  'installed-unwired': (g) => `Operator Lite ${g.version} is installed; Claude Code is not wired yet (see above)`,
  'kept-existing': () => 'your installed gate is newer or paid, so it was kept',
  'agent-shell': () => 'not installed: this shell belongs to an AI agent. Run npx @vestige/init in your own terminal',
  failed: (g) => `not installed (exit ${g.code}); see the gate's message above`,
  missing: (g) => `not installed: ${g.reason}`,
  planned: (g) => `Operator Lite ${g.version} would be installed`,
  skipped: () => 'skipped (--no-gate)',
};

function renderProofPulse({ detected, configured, skipped, backups, store, rules, gate, loop, selfTest }) {
  const ok = (good) => (good ? tone.green('●') : tone.amber('○'));
  print(tone.cyan('  07  PROOF PULSE'));
  if (store) print(`      ${ok(store.ok)}  STRATA       ${store.ok ? `${store.server} ${store.serverVersion || ''} answered with ${store.tools} tools` : `did not answer: ${store.reason}`}`);
  print(`      ${ok(detected > 0)}  CLIENTS      ${configured} connection${configured === 1 ? '' : 's'} written${skipped ? ` · ${skipped} already present` : ''} · ${backups} backup${backups === 1 ? '' : 's'}`);
  if (rules) {
    const good = rules.status === 'written' || rules.status === 'present';
    print(`      ${ok(good)}  RULES        ${good ? 'memories tagged pinned come back at every Claude Code session start' : rules.reason || rules.status}`);
  }
  if (gate) print(`      ${ok(gate.status === 'installed' || gate.status === 'kept-existing')}  GATE         ${(GATE_LINES[gate.status] || GATE_LINES.failed)(gate)}`);
  if (loop) {
    const good = loop.status === 'written' || loop.status === 'present';
    print(`      ${ok(good)}  LOOP         ${good ? 'every stop is saved to memory, linked to its rule, and the agent is told how to recall it' : loop.reason || loop.status}`);
  }
  if (selfTest) print(`      ${ok(selfTest.ok)}  SELF-TEST    ${selfTest.cases ? `${selfTest.passed} of ${selfTest.cases} ${selfTest.corpus} bypass cases caught` : selfTest.reason}`);
  print(`      ${tone.amber('○')}  VERIFY NEXT  restart your clients and confirm the Vestige tools appear`, '');
  print(tone.violet('      CONFIGURED ≠ VERIFIED'));
  print(tone.dim('      The local configuration is written. A live client response is the next proof.'));
}

function dashboardBinary(binaryPath) {
  const sibling = path.join(path.dirname(binaryPath), PLATFORM === 'win32' ? 'vestige.exe' : 'vestige');
  return fs.existsSync(sibling) ? sibling : null;
}

function openDashboard(binaryPath) {
  const binary = dashboardBinary(binaryPath);
  if (!binary) return { started: false, reason: 'the local vestige dashboard binary was not found beside vestige-mcp' };
  try { spawn(binary, ['dashboard'], { detached: true, stdio: 'ignore' }).unref(); return { started: true }; }
  catch (error) { return { started: false, reason: error.message }; }
}

async function offerObservatory(binaryPath) {
  if (JSON_OUTPUT || FLAGS.has('--no-dashboard')) return { offered: false, started: false };
  if (FLAGS.has('--open-dashboard')) return openDashboard(binaryPath);
  if (!process.stdin.isTTY) return { offered: false, started: false };
  print('', tone.cyan('  08  OPTIONAL LOCAL OBSERVATORY'), tone.dim('      Open the local dashboard to inspect real records as your agent creates them.'));
  const answer = (await ask(tone.cyan('  Open it now? [y/N]: '))).toLowerCase();
  return (answer === 'y' || answer === 'yes') ? { offered: true, ...openDashboard(binaryPath) } : { offered: true, started: false };
}

async function main() {
  if (FLAGS.has('--help') || FLAGS.has('-h')) { console.log(usage()); return; }
  banner();
  const report = { version: PACKAGE_VERSION, mode: DRY_RUN ? 'dry-run' : 'install' };
  const planLine = (text) => print(`      ${tone.violet('PLAN')}  ${text}`);

  print(tone.cyan('  00  VESTIGE BINARIES'));
  let binaries;
  if (CLIENTS_ONLY) {
    const found = findBinary();
    if (!found) throw new Error('vestige-mcp was not found; install everything with: npx @vestige/init');
    binaries = { status: 'kept', binaryPath: found, version: null };
  } else {
    binaries = kernel.ensureBinaries({ found: findBinary(), dryRun: DRY_RUN });
  }
  report.binaries = binaries;
  if (binaries.status === 'missing') {
    throw new Error(`${binaries.reason}. Install the binaries with: curl -fsSL https://raw.githubusercontent.com/samvallad33/vestige/main/scripts/install.sh -o vestige-install.sh && sh vestige-install.sh, then run npx @vestige/init again`);
  }
  const binaryPath = binaries.binaryPath;
  if (binaries.status === 'kept') print(`      ${tone.green('FOUND')}  vestige-mcp ${binaries.version || ''}  ${binaryPath}`);
  else if (binaries.status === 'planned') planLine(`install vestige-mcp ${binaries.version} and its tools into ${binaries.dir}`);
  else {
    print(`      ${tone.green('INSTALLED')}  vestige-mcp ${binaries.version} → ${binaries.dir}${binaries.replaced ? `  (was ${binaries.replaced})` : ''}`);
    print(tone.dim(`      ${binaries.copied.join(', ')}`));
    if (binaries.olderElsewhere) print(tone.dim(`      An older vestige-mcp ${binaries.olderElsewhere.version || ''} at ${binaries.olderElsewhere.path} was left as it is; your clients use the new one.`));
    if (!binaries.onPath) print(tone.dim(`      ${binaries.dir} is not on your PATH. Clients use the full path; add it to run vestige yourself.`));
  }
  print('');

  if (!CLIENTS_ONLY) {
    print(tone.cyan('  01  STRATA MEMORY'));
    if (DRY_RUN) planLine(`open the Strata store at ${kernel.dataDir()}`);
    else {
      const store = await kernel.startStore(binaryPath, { clientVersion: PACKAGE_VERSION });
      report.store = store;
      if (store.ok) {
        print(`      ${tone.green('READY')}  ${store.server} ${store.serverVersion || ''} · ${store.tools} tools`);
        if (store.storeExists) print(tone.dim(`      store: ${store.dataDir}`));
      } else print(`      ${tone.amber('NEEDS REVIEW')}  vestige-mcp did not answer: ${store.reason}`);
      print('');
    }
  }

  const detected = Object.entries(IDE_CONFIGS).filter(([, ide]) => ide.detect()).map(([name, ide]) => ({ name, ide }));
  report.detected = detected.map(({ name }) => name);

  let selected = [];
  if (!detected.length) {
    print(tone.cyan('  02  DETECTED CLIENTS'));
    print(`      ${tone.amber('NONE')}  no supported MCP client found (Claude Code, Claude Desktop, Cursor, VS Code, OpenCode, Xcode, JetBrains, Windsurf)`);
    print(tone.dim('      Install one and run npx @vestige/init again to connect it.'), '');
  } else {
    if (FLAGS.has('--yes') || DRY_RUN || requestedClientNames().length > 0) {
      print(tone.cyan('  02  DETECTED CLIENTS'));
      detected.forEach(({ name }) => print(`      ${tone.magenta('◉')}  ${name}`));
    }
    selected = await selectClients(detected);
    if (process.exitCode === 130) {
      print(tone.dim('  Stopped. Steps already done stay done; run npx @vestige/init again to finish.'));
      return;
    }
  }
  report.selected = selected.map(({ name }) => name);

  let configured = 0, skipped = 0;
  const backups = [], reviews = [];
  if (selected.length) {
    print('', tone.cyan(DRY_RUN ? '  03  PROPOSED LOCAL CONNECTIONS' : '  03  WRITE LOCAL CONNECTIONS'));
    for (const { name, ide } of selected) {
      if (DRY_RUN) { planLine(`${name} → ${ide.configPath()}`); continue; }
      try {
        const injected = injectConfig(ide, name, binaryPath);
        if (injected.status === 'written') {
          print(`      ${tone.green('WRITTEN')}  ${name}`);
          configured++;
          if (injected.backupPath) backups.push(injected.backupPath);
          if (ide.note) print(`         ${ide.note}`);
        } else skipped++;
      } catch (err) {
        print(`      ${tone.amber('NEEDS REVIEW')}  ${name} — ${err.message}`);
        reviews.push({ name, reason: err.message });
      }
    }
    print('');
  }
  Object.assign(report, { configured, skipped, backups, reviews });

  if (NO_HOOKS) {
    report.rules = { status: 'skipped', reason: 'skipped (--no-hooks)' };
  } else {
    print(tone.cyan('  04  RULES THAT SURVIVE COMPACTION'));
    let rules;
    try {
      const vestigeBin = binaries.status === 'planned' ? path.join(binaries.dir, kernel.exe('vestige')) : dashboardBinary(binaryPath);
      rules = kernel.wireRulesHook(vestigeBin, { dryRun: DRY_RUN, writeJson: writeJsonAtomic });
    } catch (err) { rules = { status: 'review', reason: err.message }; }
    report.rules = rules;
    if (rules.status === 'written') {
      print(`      ${tone.green('WRITTEN')}  Claude Code SessionStart hook → ${rules.settingsPath}`);
      if (rules.backupPath) print(`  [backup] ${path.basename(rules.backupPath)}`);
    } else if (rules.status === 'present') print(`      ${tone.green('PRESENT')}  Claude Code SessionStart hook already registered`);
    else if (rules.status === 'planned') planLine(`add "${rules.command}" to SessionStart in ${rules.settingsPath}`);
    else print(`      ${tone.amber(rules.status === 'skipped' ? 'SKIPPED' : 'NEEDS REVIEW')}  ${rules.reason}`);
    print(tone.dim('      Save a decision or correction with the tag "pinned" and every new session starts with it.'), '');
  }

  let gate = { status: 'skipped' }, selfTest = null;
  if (!NO_GATE) {
    print(tone.cyan('  05  OPERATOR LITE GATE'));
    gate = await kernel.installGate({ dryRun: DRY_RUN, onLine: (line) => print(tone.dim(`      │ ${line}`)) });
    if (gate.status === 'planned') planLine(`install Operator Lite ${gate.version} and wire every agent host it finds`);
    else if (gate.status === 'installed') print(`      ${tone.green('INSTALLED')}  Operator Lite ${gate.version}`);
    else print(`      ${tone.amber('NOTE')}  ${(GATE_LINES[gate.status] || GATE_LINES.failed)(gate)}`);

    if (NO_HOOKS) report.loop = { status: 'skipped', reason: 'skipped (--no-hooks)' };
    else if (['installed', 'kept-existing', 'planned'].includes(gate.status)) {
      let loop;
      try { loop = kernel.wireStopMemoryHook(binaryPath, { dryRun: DRY_RUN, writeJson: writeJsonAtomic }); }
      catch (err) { loop = { status: 'review', reason: err.message }; }
      report.loop = loop;
      if (loop.status === 'written') {
        print(`      ${tone.green('WIRED')}  every stop is saved to memory, linked to its rule → ${loop.settingsPath}`);
        if (loop.backupPath) print(`  [backup] ${path.basename(loop.backupPath)}`);
      } else if (loop.status === 'present') print(`      ${tone.green('PRESENT')}  stops already become memory`);
      else if (loop.status === 'planned') planLine(`copy the stop-memory hook to ${loop.target} and add it to ${loop.events.join(', ') || 'nothing new'} in ${loop.settingsPath}`);
      else print(`      ${tone.amber(loop.status === 'skipped' ? 'SKIPPED' : 'NEEDS REVIEW')}  stops to memory: ${loop.reason}`);
    } else report.loop = { status: 'skipped', reason: 'no gate is installed yet, so there are no stops to save' };
    print('');
    if (!DRY_RUN && gate.status !== 'missing') {
      print(tone.cyan('  06  GATE SELF-TEST'));
      selfTest = await kernel.gateSelfTest();
      print(selfTest.cases
        ? `      ${selfTest.ok ? tone.green('PASSED') : tone.amber('FAILED')}  ${selfTest.passed} of ${selfTest.cases} ${selfTest.corpus} bypass cases caught; nothing was run`
        : `      ${tone.amber('NEEDS REVIEW')}  ${selfTest.reason}`, '');
    }
  }
  report.gate = gate.output ? { ...gate, output: undefined } : gate;
  report.selfTest = selfTest;

  if (DRY_RUN) {
    if (JSON_OUTPUT) console.log(JSON.stringify(report, null, 2));
    else print(tone.dim('  Dry run only. Nothing on this machine changed.'));
    return;
  }

  report.result = 'installed';
  report.verification = 'pending: restart your clients and confirm the Vestige tools appear';
  if (JSON_OUTPUT) { console.log(JSON.stringify(report, null, 2)); return; }

  if (CLIENTS_ONLY) {
    renderProofPulse({ detected: detected.length, configured, skipped, backups: backups.length });
    print('', tone.dim('  Client connections only. For the store, the rules hook and Operator Lite as well: npx @vestige/init'));
  } else {
    renderProofPulse({ detected: detected.length, configured, skipped, backups: backups.length, store: report.store, rules: report.rules, gate, loop: report.loop, selfTest });
  }
  print('', '  1. Restart your clients.', '  2. Ask your agent: "What Vestige tools do you have?"',
    '  3. Save a memory with an exact tag, then recall that same tag in a new session.',
    '  4. Follow one real stop around the loop:  npx @vestige/init precedent', '',
    tone.violet('  Intelligence can run anywhere. Your records stay here.'));

  const dashboard = await offerObservatory(binaryPath);
  if (dashboard.started) print(tone.green('      LOCAL OBSERVATORY STARTED  Your browser will open on this machine.'));
  if (dashboard.reason) print(tone.amber(`      OBSERVATORY NOT STARTED  ${dashboard.reason}`));
  print('', 'Docs: https://github.com/samvallad33/vestige');
}

const SUBCOMMAND = process.argv[2];
if (SUBCOMMAND === 'precedent' || SUBCOMMAND === 'journey') {
  process.env.VESTIGE_ENTRY ||= 'npx @vestige/init precedent';
  require('../lib/vestige-journey.js').main(process.argv.slice(3))
    .then((code) => process.exit(code || 0))
    .catch((error) => { console.error(`vestige precedent: ${error.message}`); process.exit(1); });
} else if (SUBCOMMAND === 'intro') {
  process.env.VESTIGE_ENTRY ||= 'npx @vestige/init intro';
  require('../lib/vestige-intro.js').standalone(process.argv.slice(3))
    .then((code) => process.exit(code || 0))
    .catch((error) => { process.stdout.write('\x1b[0m\x1b[?25h\x1b[?1049l'); console.error(`vestige intro: ${error.message}`); process.exit(1); });
} else if (SUBCOMMAND === 'play' || SUBCOMMAND === 'episodes') {
  if (SUBCOMMAND === 'episodes') process.argv.splice(2, 1);
  require('../lib/vestige-episodes.js').main()
    .then((code) => process.exit(code || 0))
    .catch((error) => { console.error(`vestige episodes: ${error.message}`); process.exit(1); });
} else {
  const setup = kernel && !CLIENTS_ONLY ? require('../lib/vestige-memory-setup.js').main : main;
  setup().catch((error) => { console.error(`vestige init: ${error.message}`); process.exitCode = 1; });
}
