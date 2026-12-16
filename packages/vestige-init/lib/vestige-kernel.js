'use strict';

const fs = require('fs');
const os = require('os');
const path = require('path');
const readline = require('readline');
const { spawn, spawnSync } = require('child_process');

const BINARIES = ['vestige-mcp', 'vestige', 'vestige-hook', 'vestige-restore', 'vestige-upgrade'];
const RULES_MATCHER = 'startup|resume|clear|compact|fork';
const exe = (name, platform = os.platform()) => (platform === 'win32' ? `${name}.exe` : name);

function isLinuxMusl(platform = os.platform()) {
  if (platform !== 'linux') return false;
  try {
    const header = process.report && typeof process.report.getReport === 'function' ? process.report.getReport().header : null;
    if (header && Object.prototype.hasOwnProperty.call(header, 'glibcVersionRuntime')) return !header.glibcVersionRuntime;
  } catch {}
  return false;
}

function platformPackage(platform = os.platform(), arch = os.arch(), { musl = isLinuxMusl(platform) } = {}) {
  if (!['darwin', 'linux', 'win32'].includes(platform) || !['arm64', 'x64'].includes(arch)) return null;
  return `@vestige/mcp-${platform}-${arch}${platform === 'linux' && musl ? '-musl' : ''}`;
}

function bundledBinDir() {
  if (process.env.VESTIGE_BUNDLED_BIN_DIR) return process.env.VESTIGE_BUNDLED_BIN_DIR;
  const pkg = platformPackage();
  if (!pkg) return null;
  try {
    const dir = path.join(path.dirname(require.resolve(`${pkg}/package.json`)), 'bin');
    return fs.existsSync(path.join(dir, exe('vestige-mcp'))) ? dir : null;
  } catch { return null; }
}

const installDir = (home = os.homedir(), platform = os.platform()) =>
  process.env.VESTIGE_INSTALL_DIR || (platform === 'win32' ? path.join(home, '.vestige', 'bin') : path.join(home, '.local', 'bin'));

function parseVersion(text) {
  const m = /(\d+)\.(\d+)\.(\d+)/.exec(text || '');
  return m ? m.slice(1, 4).map(Number) : null;
}

function compareVersions(a, b) {
  for (let i = 0; i < 3; i++) if (a[i] !== b[i]) return a[i] - b[i];
  return 0;
}

function versionOf(binary) {
  if (!binary || !fs.existsSync(binary)) return null;
  const r = spawnSync(binary, ['--version'], { encoding: 'utf8', timeout: 15000 });
  return r.status === 0 ? parseVersion(r.stdout) : null;
}

function onPath(dir) {
  const wanted = path.resolve(dir);
  return (process.env.PATH || '').split(path.delimiter).some((e) => e && path.resolve(e) === wanted);
}

function placeFile(src, dst) {
  const temp = `${dst}.tmp-${process.pid}-${Date.now()}`;
  fs.copyFileSync(src, temp);
  fs.chmodSync(temp, 0o755);
  try { fs.renameSync(temp, dst); } catch (error) { try { fs.unlinkSync(temp); } catch {} throw error; }
}

function ensureBinaries({ found, dryRun = false } = {}) {
  const bundled = bundledBinDir();
  const bundledVersion = bundled ? versionOf(path.join(bundled, exe('vestige-mcp'))) : null;
  const foundVersion = found ? versionOf(found) : null;

  if (found && foundVersion && (!bundledVersion || compareVersions(foundVersion, bundledVersion) >= 0)) {
    return { status: 'kept', binaryPath: found, version: foundVersion.join('.') };
  }
  if (!bundled || !bundledVersion) {
    return found
      ? { status: 'kept', binaryPath: found, version: foundVersion ? foundVersion.join('.') : null }
      : { status: 'missing', reason: `no Vestige binary for ${os.platform()} ${os.arch()} came with this package` };
  }

  const dir = installDir();
  const binaryPath = path.join(dir, exe('vestige-mcp'));
  const sameFile = found && path.resolve(found) === path.resolve(binaryPath);
  const result = {
    status: dryRun ? 'planned' : 'installed',
    binaryPath,
    version: bundledVersion.join('.'),
    dir,
    replaced: sameFile && foundVersion ? foundVersion.join('.') : null,
    olderElsewhere: found && !sameFile ? { path: found, version: foundVersion ? foundVersion.join('.') : null } : null,
    onPath: onPath(dir),
    copied: [],
  };
  if (dryRun) return result;

  fs.mkdirSync(dir, { recursive: true });
  for (const name of BINARIES) {
    const src = path.join(bundled, exe(name));
    if (fs.existsSync(src)) { placeFile(src, path.join(dir, exe(name))); result.copied.push(exe(name)); }
  }
  return result;
}

function dataDir(home = os.homedir(), platform = os.platform()) {
  const fromEnv = process.env.VESTIGE_DATA_DIR;
  if (fromEnv) return fromEnv.startsWith('~') ? path.join(home, fromEnv.slice(1)) : fromEnv;
  if (platform === 'darwin') return path.join(home, 'Library', 'Application Support', 'com.vestige.core');
  if (platform === 'win32') return path.join(process.env.APPDATA || path.join(home, 'AppData', 'Roaming'), 'vestige', 'core', 'data');
  const base = process.env.XDG_DATA_HOME || path.join(home, '.local', 'share');
  const legacy = path.join(base, 'core'), preferred = path.join(base, 'vestige');
  const holdsStore = (d) => fs.existsSync(path.join(d, 'vestige.db'))
    || (fs.existsSync(path.join(d, 'log')) && ['store.meta', 'actor.key', 'receipt-signing.key'].some((n) => fs.existsSync(path.join(d, n))));
  return !holdsStore(preferred) && holdsStore(legacy) ? legacy : preferred;
}

function startStore(binaryPath, { clientVersion = '0.0.0', timeoutMs = 30000 } = {}) {
  return new Promise((resolve) => {
    let settled = false, serverInfo = null, stderr = '';
    const child = spawn(binaryPath, [], { stdio: ['pipe', 'pipe', 'pipe'] });
    const finish = (value) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      try { child.stdin.end(); } catch {}
      const killer = setTimeout(() => { try { child.kill(); } catch {} }, 5000);
      child.once('exit', () => clearTimeout(killer));
      const dd = dataDir();
      resolve({ ...value, dataDir: dd, storeExists: fs.existsSync(path.join(dd, 'log')) });
    };
    const timer = setTimeout(() => finish({ ok: false, reason: `no answer within ${Math.round(timeoutMs / 1000)} s` }), timeoutMs);
    child.on('error', (error) => finish({ ok: false, reason: error.message }));
    child.on('close', (code) => finish({ ok: false, reason: `vestige-mcp exited with ${code}: ${stderr.trim().split('\n').pop() || 'no message'}` }));
    child.stderr.on('data', (chunk) => { stderr = (stderr + chunk).slice(-4000); });
    const send = (msg) => child.stdin.write(`${JSON.stringify(msg)}\n`);
    readline.createInterface({ input: child.stdout }).on('line', (line) => {
      let msg;
      try { msg = JSON.parse(line); } catch { return; }
      if (msg.id === 1) {
        if (msg.error) return finish({ ok: false, reason: msg.error.message || 'initialize failed' });
        serverInfo = (msg.result && msg.result.serverInfo) || {};
        send({ jsonrpc: '2.0', method: 'notifications/initialized' });
        send({ jsonrpc: '2.0', id: 2, method: 'tools/list' });
      } else if (msg.id === 2) {
        if (msg.error) return finish({ ok: false, reason: msg.error.message || 'tools/list failed' });
        const tools = (msg.result && msg.result.tools) || [];
        const nameSet = new Set(tools.map((t) => t.name));
        const missing = ['session', 'remember', 'recall', 'causal_walk', 'curate', 'precedent'].filter((n) => !nameSet.has(n));
        if (missing.length) return finish({ ok: false, reason: `missing unified tools: ${missing.join(', ')}` });
        finish({ ok: true, server: serverInfo.name || 'vestige', serverVersion: serverInfo.version || null, tools: tools.length });
      }
    });
    send({ jsonrpc: '2.0', id: 1, method: 'initialize', params: { protocolVersion: '2025-11-25', capabilities: {}, clientInfo: { name: 'vestige-init', version: clientVersion } } });
  });
}

const hasClaudeCode = (home = os.homedir()) =>
  fs.existsSync(path.join(home, '.claude')) || spawnSync(os.platform() === 'win32' ? 'where' : 'which', ['claude'], { stdio: 'ignore' }).status === 0;

const shellQuote = (file) => (/^[\w@%+=:,./\\-]+$/.test(file) ? file : JSON.stringify(file));
const isRulesHook = (cmd) => typeof cmd === 'string' && /vestige/.test(cmd) && /\bhook\s+session-start\b/.test(cmd);

function readSettings(settingsPath) {
  if (!fs.existsSync(settingsPath)) return { settings: {} };
  const raw = fs.readFileSync(settingsPath, 'utf8');
  let settings;
  try { settings = raw.trim() ? JSON.parse(raw) : {}; }
  catch (error) { return { review: { status: 'review', settingsPath, reason: `${settingsPath} is not valid JSON (${error.message}); it was left as it is` } }; }
  if (!settings || typeof settings !== 'object' || Array.isArray(settings)) {
    return { review: { status: 'review', settingsPath, reason: `${settingsPath} does not hold a JSON object; it was left as it is` } };
  }
  return { settings };
}

function wireRulesHook(vestigeBin, { home = os.homedir(), dryRun = false, writeJson } = {}) {
  if (!hasClaudeCode(home)) return { status: 'skipped', reason: 'Claude Code is not installed here' };
  if (!vestigeBin || (!dryRun && !fs.existsSync(vestigeBin))) return { status: 'skipped', reason: 'the vestige binary was not found beside vestige-mcp' };
  const settingsPath = path.join(home, '.claude', 'settings.json');
  const { settings, review } = readSettings(settingsPath);
  if (review) return review;
  const hooks = settings.hooks && typeof settings.hooks === 'object' ? settings.hooks : {};
  const groups = Array.isArray(hooks.SessionStart) ? hooks.SessionStart : [];
  if (groups.some((g) => Array.isArray(g && g.hooks) && g.hooks.some((h) => isRulesHook(h && h.command)))) {
    return { status: 'present', settingsPath };
  }
  const command = `${shellQuote(vestigeBin)} hook session-start`;
  if (dryRun) return { status: 'planned', settingsPath, command };
  settings.hooks = hooks;
  hooks.SessionStart = groups;
  groups.push({ matcher: RULES_MATCHER, hooks: [{ type: 'command', command, timeout: 10 }] });
  return { status: 'written', settingsPath, command, backupPath: writeJson(settingsPath, settings) };
}

const STOP_MEMORY_EVENTS = ['PostToolUse', 'UserPromptSubmit', 'Stop', 'SessionStart'];
const STOP_MEMORY_MATCHERS = { PostToolUse: '*', SessionStart: RULES_MATCHER };
const stopMemorySource = () => path.join(__dirname, '..', 'hooks', 'operator-stop-memory.py');
const stopMemoryTarget = (home = os.homedir()) => path.join(home, '.vestige', 'hooks', 'operator-stop-memory.py');
const isStopMemoryHook = (cmd) => typeof cmd === 'string' && (/operator-stop-memory\.py/.test(cmd) || /vestige-hook(?:\.exe)?["']?\s+dispatch\s+claude\b/.test(cmd));
const stopMemoryCommand = (hookPath, mcpBin, platform = os.platform()) => `${platform === 'win32' ? 'python' : 'python3'} ${shellQuote(hookPath)} --mcp ${shellQuote(mcpBin)}`;

function resolveNativeHookForMcp(mcpBin, home = os.homedir(), platform = os.platform()) {
  const name = platform === 'win32' ? 'vestige-hook.exe' : 'vestige-hook';
  const candidates = [
    process.env.VESTIGE_HOOK_BIN,
    mcpBin ? path.join(path.dirname(mcpBin), name) : null,
    path.join(home, '.vestige', 'bin', name),
  ].filter(Boolean);
  return candidates.find((p) => fs.existsSync(p)) || null;
}

function hookVersion(file) {
  try { const m = /^VERSION = "(\d+\.\d+\.\d+)"/m.exec(fs.readFileSync(file, 'utf8')); return m ? parseVersion(m[1]) : null; }
  catch { return null; }
}

function wireStopMemoryHook(mcpBin, { home = os.homedir(), dryRun = false, writeJson, source = stopMemorySource(), platform = os.platform() } = {}) {
  if (!hasClaudeCode(home)) return { status: 'skipped', reason: 'Claude Code is not installed here' };
  if (!mcpBin || (!dryRun && !fs.existsSync(mcpBin))) return { status: 'skipped', reason: 'vestige-mcp was not found' };
  const nativeHook = resolveNativeHookForMcp(mcpBin, home, platform);
  if (!nativeHook && !fs.existsSync(source)) return { status: 'skipped', reason: 'the stop-memory hook did not come with this package' };
  const settingsPath = path.join(home, '.claude', 'settings.json');
  const { settings, review } = readSettings(settingsPath);
  if (review) return review;
  const hooks = settings.hooks && typeof settings.hooks === 'object' ? settings.hooks : {};
  const events = STOP_MEMORY_EVENTS.filter((ev) => !(Array.isArray(hooks[ev]) && hooks[ev].some((g) => Array.isArray(g && g.hooks) && g.hooks.some((h) => isStopMemoryHook(h && h.command)))));

  const target = nativeHook || stopMemoryTarget(home);
  const cmdForEvent = (ev) => nativeHook
    ? `${shellQuote(nativeHook)} dispatch claude ${ev} --with-reflex`
    : stopMemoryCommand(target, mcpBin, platform);
  const command = cmdForEvent('Stop');
  const srcVer = nativeHook ? null : hookVersion(source);
  const tgtVer = nativeHook ? null : hookVersion(target);
  const copy = !nativeHook && (!tgtVer || Boolean(srcVer && compareVersions(srcVer, tgtVer) > 0));
  if (dryRun) return { status: 'planned', settingsPath, command, target, events, copy };

  if (copy) { fs.mkdirSync(path.dirname(target), { recursive: true }); placeFile(source, target); }
  if (!events.length) return { status: 'present', settingsPath, target, copied: copy };
  settings.hooks = hooks;
  for (const ev of events) {
    const groups = Array.isArray(hooks[ev]) ? hooks[ev] : [];
    const entry = { type: 'command', command: cmdForEvent(ev), timeout: nativeHook ? 12 : 30 };
    groups.push(STOP_MEMORY_MATCHERS[ev] ? { matcher: STOP_MEMORY_MATCHERS[ev], hooks: [entry] } : { hooks: [entry] });
    hooks[ev] = groups;
  }
  return { status: 'written', settingsPath, command, target, events, copied: copy, backupPath: writeJson(settingsPath, settings) };
}

function gateLauncher() {
  if (process.env.VESTIGE_BIN && fs.existsSync(process.env.VESTIGE_BIN)) return process.env.VESTIGE_BIN;
  const cand = path.join(installDir(), exe('vestige'));
  if (fs.existsSync(cand)) return cand;
  const bundled = bundledBinDir();
  if (bundled) { const b = path.join(bundled, exe('vestige')); if (fs.existsSync(b)) return b; }
  return null;
}

function gateVersion() {
  const bin = gateLauncher();
  const ver = bin ? versionOf(bin) : null;
  return ver ? ver.join('.') : require('../package.json').version;
}

const GATE_EXIT = { 0: 'installed', 1: 'failed', 3: 'agent-shell', 4: 'kept-existing', 5: 'installed-unwired' };

function runGate(args, { onLine = () => {} } = {}) {
  const launcher = gateLauncher();
  if (!launcher) return Promise.resolve({ code: null, output: '', missing: true });
  return new Promise((resolve) => {
    const child = spawn(launcher, ['gate', ...args], { stdio: ['ignore', 'pipe', 'pipe'], windowsHide: true });
    let output = '';
    const take = (s) => readline.createInterface({ input: s }).on('line', (line) => { output += `${line}\n`; onLine(line); });
    take(child.stdout); take(child.stderr);
    child.on('error', (error) => resolve({ code: null, output: output + error.message }));
    child.on('close', (code) => resolve({ code, output }));
  });
}

async function installGate({ dryRun = false, onLine } = {}) {
  const version = gateVersion();
  if (!gateLauncher()) return { status: 'missing', reason: 'vestige binary was not found for native gate' };
  if (dryRun) return { status: 'planned', version };
  const { code, output } = await runGate(['status'], { onLine });
  return { status: GATE_EXIT[code] || 'failed', code, version, output };
}

async function gateSelfTest() {
  const { code, output } = await runGate(['test']);
  const m = /corpus=(\S+) cases=(\d+) passed=(\d+) failed=(\d+)/.exec(output || '');
  if (!m) return { ok: false, code, reason: (output || '').trim().split('\n').pop() || 'no result' };
  return { ok: code === 0 && Number(m[4]) === 0, corpus: m[1], cases: Number(m[2]), passed: Number(m[3]), failed: Number(m[4]) };
}

module.exports = {
  BINARIES, RULES_MATCHER, GATE_EXIT, exe, platformPackage, bundledBinDir, installDir,
  parseVersion, compareVersions, placeFile, ensureBinaries, dataDir, startStore,
  hasClaudeCode, isRulesHook, wireRulesHook, STOP_MEMORY_EVENTS, stopMemorySource,
  stopMemoryTarget, stopMemoryCommand, isStopMemoryHook, wireStopMemoryHook,
  gateLauncher, gateVersion, installGate, gateSelfTest,
};
