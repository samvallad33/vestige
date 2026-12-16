#!/usr/bin/env node
// Gate #8b: Clean-Room Zero-Toolchain Install / Upgrade / Uninstall E2E.

import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawn, spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const INIT_PKG_DIR = path.join(REPO_ROOT, 'packages', 'vestige-init');
const BACKFILL_SCRIPT = path.join(REPO_ROOT, 'scripts', 'backfill-decision-why.mjs');
const IS_WIN = process.platform === 'win32';
const exeName = (base) => (IS_WIN ? `${base}.exe` : base);

const assert = (cond, msg) => { if (!cond) throw new Error(`ASSERTION FAILED: ${msg}`); };
const logStep = (step, detail) => process.stdout.write(`[clean-room-e2e] [${step}] ${detail}\n`);
const writeJson = (filePath, obj) => {
  fs.mkdirSync(path.dirname(filePath), { recursive: true });
  fs.writeFileSync(filePath, JSON.stringify(obj, null, 2) + '\n', 'utf8');
};

function printUsage() {
  process.stdout.write([
    'Usage: node scripts/clean-room-install-e2e.mjs [OPTIONS]', '',
    'Runs the clean-room zero-toolchain install / hook / backfill / uninstall E2E.', '',
    'Options:',
    '  --bin-dir <dir>   Directory containing prebuilt vestige binaries',
    '  --tgz <path>      Pre-packed @vestige/init tarball (default: runs npm pack)',
    '  -h, --help        Show this help and exit 0', '',
  ].join('\n'));
}

function parseArgs(argv) {
  const opts = { binDir: '', tgz: '', help: false };
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === '-h' || arg === '--help') return { ...opts, help: true };
    const eq = arg.indexOf('='), flag = eq >= 0 ? arg.slice(0, eq) : arg;
    const val = () => {
      const v = eq >= 0 ? arg.slice(eq + 1) : argv[++i];
      if (!v || (eq < 0 && v.startsWith('--'))) throw new Error(`Missing value for ${flag}`);
      return v;
    };
    if (flag === '--bin-dir') opts.binDir = val();
    else if (flag === '--tgz') opts.tgz = val();
    else throw new Error(`Unknown option: ${arg}`);
  }
  return opts;
}

const hasRequiredBinaries = (dir) =>
  Boolean(dir && fs.existsSync(path.join(dir, exeName('vestige-mcp'))) && fs.existsSync(path.join(dir, exeName('vestige-hook'))));

function discoverBinDir(explicit) {
  if (explicit) {
    const resolved = path.resolve(explicit);
    if (!hasRequiredBinaries(resolved)) {
      throw new Error(`--bin-dir ${resolved} does not contain ${exeName('vestige-mcp')} and ${exeName('vestige-hook')}`);
    }
    return resolved;
  }
  const base = process.env.CARGO_TARGET_DIR ? path.resolve(process.env.CARGO_TARGET_DIR) : '';
  const candidates = [
    process.env.VESTIGE_BIN_DIR && path.resolve(process.env.VESTIGE_BIN_DIR),
    base && path.join(base, 'release'),
    base && path.join(base, 'debug'),
    path.join(REPO_ROOT, 'target', 'release'),
    path.join(REPO_ROOT, 'target', 'debug'),
  ].filter(Boolean);
  const hit = candidates.find(hasRequiredBinaries);
  if (!hit) throw new Error(`Could not locate prebuilt vestige-mcp + vestige-hook binaries. Pass --bin-dir <dir>. Checked: ${candidates.join(', ')}`);
  return hit;
}

function dirHasExecutable(dir, names) {
  const exts = IS_WIN ? ['.exe', '.cmd', '.bat', ''] : [''];
  return names.some((name) => exts.some((ext) => {
    try { const p = path.join(dir, `${name}${ext}`); return fs.existsSync(p) && fs.statSync(p).isFile(); } catch { return false; }
  }));
}

function buildCleanRoomEnv(cleanHome) {
  const entries = (process.env.PATH || process.env.Path || '').split(path.delimiter).filter(Boolean);
  const kept = [], removed = [];
  for (const entry of entries) {
    const norm = entry.replace(/\\/g, '/').toLowerCase();
    const isRust = /(?:^|\/)(?:\.?cargo|\.?rustup)(?:\/|$)/i.test(norm) || norm.includes('/rustup/') || norm.includes('/.cargo');
    if (isRust || (dirHasExecutable(entry, ['cargo', 'rustc']) && !dirHasExecutable(entry, ['node', 'git', 'tar']))) removed.push(entry);
    else kept.push(entry);
  }
  const nodeDir = path.dirname(process.execPath);
  const normCmp = (p) => (IS_WIN ? path.resolve(p).toLowerCase() : path.resolve(p));
  if (!kept.some((e) => normCmp(e) === normCmp(nodeDir))) kept.unshift(nodeDir);

  const scrubRe = /^(?:HOME|USERPROFILE|HOMEDRIVE|HOMEPATH|APPDATA|LOCALAPPDATA|XDG_CONFIG_HOME|XDG_DATA_HOME|XDG_CACHE_HOME|OPERATOR_HOME|CARGO_HOME|RUSTUP_HOME|CARGO_TARGET_DIR|PATH|VESTIGE_.*)$/i;
  const env = Object.fromEntries(Object.entries(process.env).filter(([k, v]) => v !== undefined && !scrubRe.test(k)));

  const appData = path.join(cleanHome, 'AppData', 'Roaming');
  const localAppData = path.join(cleanHome, 'AppData', 'Local');
  const xdgConfig = path.join(cleanHome, '.config');
  const xdgData = path.join(cleanHome, '.local', 'share');
  const storeDir = path.join(cleanHome, '.vestige', 'store');
  const operatorHome = path.join(cleanHome, '.operator');
  for (const d of [appData, localAppData, xdgConfig, xdgData]) fs.mkdirSync(d, { recursive: true });

  Object.assign(env, {
    HOME: cleanHome, USERPROFILE: cleanHome, APPDATA: appData, LOCALAPPDATA: localAppData,
    XDG_CONFIG_HOME: xdgConfig, XDG_DATA_HOME: xdgData, OPERATOR_HOME: operatorHome,
    VESTIGE_DATA_DIR: storeDir, PATH: kept.join(path.delimiter), NO_COLOR: '1', CI: '1', GIT_CONFIG_NOSYSTEM: '1',
  });
  return { env, removedPathEntries: removed, storeDir, operatorHome };
}

function assertZeroRustToolchain(cleanEnv) {
  for (const tool of ['cargo', 'rustc']) {
    const res = spawnSync(tool, ['--version'], { env: cleanEnv, encoding: 'utf8', timeout: 5000, windowsHide: true });
    assert(Boolean(res.error?.code === 'ENOENT') || res.status !== 0, `${tool} MUST NOT be resolvable in clean-room PATH`);
  }
}

function runNpmPack(packDir) {
  const npmCli = path.join(path.dirname(process.execPath), 'node_modules', 'npm', 'bin', 'npm-cli.js');
  const res = fs.existsSync(npmCli)
    ? spawnSync(process.execPath, [npmCli, 'pack', '--pack-destination', packDir], { cwd: INIT_PKG_DIR, encoding: 'utf8', timeout: 60000, windowsHide: true })
    : spawnSync(IS_WIN ? 'npm.cmd' : 'npm', ['pack', '--pack-destination', packDir], { cwd: INIT_PKG_DIR, encoding: 'utf8', timeout: 60000, shell: IS_WIN, windowsHide: true });
  if (res.error || res.status !== 0) {
    throw new Error(`npm pack failed (status=${res.status}): ${(res.stderr || res.stdout || res.error?.message || '').trim()}`);
  }
  const tarballs = fs.readdirSync(packDir).filter((f) => f.endsWith('.tgz'));
  assert(tarballs.length === 1, `Expected 1 tarball in ${packDir}, found ${tarballs.length}`);
  return path.join(packDir, tarballs[0]);
}

function unpackTarball(tgzPath, destDir) {
  fs.mkdirSync(destDir, { recursive: true });
  const winTar = 'C:\\Windows\\System32\\tar.exe';
  const res = spawnSync(IS_WIN && fs.existsSync(winTar) ? winTar : 'tar', ['-xzf', tgzPath, '-C', destDir], { encoding: 'utf8', timeout: 30000, windowsHide: true });
  if (res.error || res.status !== 0) throw new Error(`tar -xzf failed (status=${res.status}): ${(res.stderr || res.error?.message || '').trim()}`);
  const pkgRoot = path.join(destDir, 'package');
  assert(fs.existsSync(path.join(pkgRoot, 'bin', 'init.js')), `Unpacked package missing bin/init.js at ${pkgRoot}`);
  assert(fs.existsSync(path.join(pkgRoot, 'lib', 'vestige-memory-setup.js')), `Unpacked package missing lib/vestige-memory-setup.js at ${pkgRoot}`);
  return pkgRoot;
}

function stagePrebuiltBinaries(srcBinDir, cleanHome) {
  const destBinDir = path.join(cleanHome, '.vestige', 'bin');
  fs.mkdirSync(destBinDir, { recursive: true });
  const staged = [];
  for (const name of ['vestige-mcp', 'vestige', 'vestige-hook', 'vestige-restore', 'vestige-upgrade', 'vestige-verify-proof']) {
    const file = exeName(name), src = path.join(srcBinDir, file);
    if (!fs.existsSync(src)) continue;
    const dst = path.join(destBinDir, file);
    fs.copyFileSync(src, dst);
    try { fs.chmodSync(dst, 0o755); } catch {}
    staged.push(file);
  }
  assert(staged.includes(exeName('vestige-mcp')), 'vestige-mcp must be staged into clean home');
  assert(staged.includes(exeName('vestige-hook')), 'vestige-hook must be staged into clean home');
  return { destBinDir, staged };
}

class McpStdioClient {
  constructor(child) {
    this.child = child;
    this.seq = 0;
    this.buffer = '';
    this.pending = new Map();
    this.stderrLines = [];
    this.closed = false;

    child.stdout.setEncoding('utf8');
    child.stdout.on('data', (chunk) => {
      this.buffer += chunk;
      for (let nl; (nl = this.buffer.indexOf('\n')) >= 0; ) {
        const line = this.buffer.slice(0, nl).trim();
        this.buffer = this.buffer.slice(nl + 1);
        if (line) this.handleLine(line);
      }
    });
    child.stderr.setEncoding('utf8');
    child.stderr.on('data', (chunk) => {
      for (const raw of chunk.split(/\r?\n/)) {
        const t = raw.trim();
        if (t && this.stderrLines.push(t) > 30) this.stderrLines.shift();
      }
    });
    const rejectAll = (reason) => {
      this.closed = true;
      for (const [, e] of this.pending) { clearTimeout(e.timer); e.reject(new Error(reason)); }
      this.pending.clear();
    };
    child.on('error', (err) => rejectAll(`vestige-mcp error: ${err.message}`));
    child.on('exit', (code, sig) => {
      const tail = this.stderrLines.length ? ` | stderr: ${this.stderrLines.slice(-6).join(' ; ')}` : '';
      rejectAll(`vestige-mcp exited early code=${code} signal=${sig}${tail}`);
    });
  }

  static async open({ binPath, dataDir, env }) {
    const child = spawn(binPath, ['--control-plane', '--no-http', '--data-dir', dataDir], {
      stdio: ['pipe', 'pipe', 'pipe'], windowsHide: true,
      env: { ...env, VESTIGE_DASHBOARD_ENABLED: 'false', VESTIGE_HTTP_ENABLED: '0', VESTIGE_AUTOPILOT_ENABLED: '0' },
    });
    const client = new McpStdioClient(child);
    await client.rpc('initialize', { protocolVersion: '2024-11-05', capabilities: {}, clientInfo: { name: 'vestige-clean-room-e2e', version: '7.2.1' } }, 30000);
    if (!client.closed) child.stdin.write(`${JSON.stringify({ jsonrpc: '2.0', method: 'notifications/initialized', params: {} })}\n`);
    return client;
  }

  handleLine(line) {
    let msg;
    try { msg = JSON.parse(line); } catch { return; }
    const entry = msg.id != null ? this.pending.get(msg.id) : null;
    if (!entry) return;
    this.pending.delete(msg.id);
    clearTimeout(entry.timer);
    msg.error ? entry.reject(new Error(`JSON-RPC error: ${JSON.stringify(msg.error)}`)) : entry.resolve(msg.result);
  }

  rpc(method, params, timeoutMs = 30000) {
    if (this.closed) return Promise.reject(new Error('MCP client closed'));
    const id = (this.seq += 1);
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => { this.pending.delete(id); reject(new Error(`Timeout after ${timeoutMs}ms waiting for ${method}`)); }, timeoutMs);
      this.pending.set(id, { resolve, reject, timer });
      this.child.stdin.write(`${JSON.stringify({ jsonrpc: '2.0', id, method, params })}\n`);
    });
  }

  async callTool(name, args, timeoutMs = 30000) {
    const result = await this.rpc('tools/call', { name, arguments: args }, timeoutMs);
    let parsed = result;
    if (result?.structuredContent !== undefined) parsed = result.structuredContent;
    else if (typeof result?.content?.[0]?.text === 'string') {
      try { parsed = JSON.parse(result.content[0].text); } catch { parsed = result.content[0].text; }
    }
    if (result?.isError) throw new Error(`MCP tool ${name} failed: ${typeof parsed === 'string' ? parsed : JSON.stringify(parsed)}`);
    return parsed;
  }

  async close() {
    if (this.closed) return;
    this.closed = true;
    await new Promise((resolve) => {
      let settled = false;
      const done = () => { if (!settled) { settled = true; resolve(); } };
      this.child.once('close', done);
      try { this.child.stdin.end(); } catch {}
      setTimeout(() => { if (!settled) { try { this.child.kill(); } catch {} done(); } }, 2000).unref();
    });
  }
}

function runGit(repoDir, args, env) {
  const res = spawnSync('git', args, { cwd: repoDir, env, encoding: 'utf8', timeout: 15000, windowsHide: true });
  if (res.error || res.status !== 0) {
    throw new Error(`git ${args.join(' ')} failed (status=${res.status}): ${(res.stderr || res.stdout || res.error?.message || '').trim()}`);
  }
  return (res.stdout || '').trim();
}

const OTHER_MCP = { mcpServers: { 'other-server': { command: 'node', args: ['other-server.js'] } } };

function seedTempGitRepo(tempRepo, env) {
  fs.mkdirSync(tempRepo, { recursive: true });
  runGit(tempRepo, ['init'], env);
  runGit(tempRepo, ['config', 'user.name', 'Vestige Clean-Room E2E'], env);
  runGit(tempRepo, ['config', 'user.email', 'cleanroom@vestige.local'], env);

  const writeSrc = (rel, lines) => {
    const full = path.join(tempRepo, ...rel);
    fs.mkdirSync(path.dirname(full), { recursive: true });
    fs.writeFileSync(full, lines.join('\n') + '\n', 'utf8');
  };
  writeSrc(['crates', 'vestige-core', 'src', 'codebase', 'decision_why.rs'], [
    'pub struct DecisionWhy {', '    pub root_cause: String,', '    pub invariant: String,', '}', '',
    'pub fn validate_required(dw: &DecisionWhy) -> bool {', '    !dw.root_cause.is_empty() && !dw.invariant.is_empty()', '}',
  ]);
  writeSrc(['crates', 'vestige-core', 'src', 'focusing.rs'], [
    'pub struct FocusingCrux {', '    pub handle: String,', '    pub summary: String,', '}', '',
    'pub fn clear_a_space(items: &[FocusingCrux]) -> usize {', '    items.len()', '}',
  ]);

  const repoClaudeSettings = path.join(tempRepo, '.claude', 'settings.json');
  const repoMcpJson = path.join(tempRepo, '.mcp.json');
  writeJson(repoClaudeSettings, { hooks: { PreToolUse: [{ matcher: '*', hooks: [{ type: 'command', command: 'echo user-custom-hook' }] }] } });
  writeJson(repoMcpJson, OTHER_MCP);

  runGit(tempRepo, ['add', '.'], env);
  runGit(tempRepo, ['commit', '-m', 'chore: seed clean-room fixture repo'], env);
  return { repoClaudeSettings, repoMcpJson };
}

function seedHomeIdeConfigs(cleanHome) {
  const claudeSettings = path.join(cleanHome, '.claude', 'settings.json');
  const claudeMcp = path.join(cleanHome, '.claude.json');
  const cursorMcp = path.join(cleanHome, '.cursor', 'mcp.json');
  const cursorHooks = path.join(cleanHome, '.cursor', 'hooks.json');
  writeJson(claudeSettings, { theme: 'dark', hooks: { Stop: [{ hooks: [{ type: 'command', command: 'echo user-custom-hook' }] }] } });
  writeJson(claudeMcp, OTHER_MCP);
  writeJson(cursorMcp, OTHER_MCP);
  writeJson(cursorHooks, { version: 1, hooks: { stop: [{ command: 'echo user-custom-hook', timeout: 10, failClosed: false }] } });
  return { claudeSettings, claudeMcp, cursorMcp, cursorHooks };
}

async function seedLegacyV711Store(mcpBin, storeDir, tempRepo, cleanEnv) {
  fs.mkdirSync(storeDir, { recursive: true });
  const client = await McpStdioClient.open({ binPath: mcpBin, dataDir: storeDir, env: cleanEnv });
  try {
    await client.callTool('session', {
      action: 'codebase',
      params: { action: 'ingest_repo', repoPath: tempRepo, scope: 'user', dryRun: false, limit: 10 },
    }, 60000);

    const specs = [
      ['crates/vestige-core/src/codebase/decision_why.rs', 'Legacy v7.1.1 summary fact at crates/vestige-core/src/codebase/decision_why.rs:1-8 tracking write rationale without structured decision_why metadata.'],
      ['crates/vestige-core/src/focusing.rs', 'Legacy v7.1.1 summary fact at crates/vestige-core/src/focusing.rs:1-8 describing focusing crux handling without structured decision_why metadata.'],
    ];
    const ids = [];
    for (const [file, content] of specs) {
      const saved = await client.callTool('remember', {
        action: 'save', node_type: 'fact', scope: 'user', repo_path: tempRepo,
        files: [file], tags: ['pinned', 'legacy-v711'], content,
      });
      const id = String(saved?.nodeId || '');
      assert(id.length > 0, `Expected legacy nodeId for ${file}`);
      const rec = await client.callTool('recall', { handle: id, detail_level: 'full', scope: 'user' });
      const node = rec?.nodes?.[0];
      assert(node?.id === id, `Legacy record ${id} not found via recall`);
      assert(!(node.tags || []).includes('has:decision-why'), `Legacy record ${id} unexpectedly has has:decision-why`);
      assert(!String(node.content || '').includes('[DECISION-WHY]'), `Legacy record ${id} unexpectedly has [DECISION-WHY]`);
      ids.push(id);
    }
    return ids;
  } finally {
    await client.close();
  }
}

function readJsonChecked(filePath) {
  assert(fs.existsSync(filePath), `Expected JSON config file to exist: ${filePath}`);
  const raw = fs.readFileSync(filePath, 'utf8');
  try { return JSON.parse(raw); } catch (err) { throw new Error(`Invalid JSON in ${filePath}: ${err.message}\n${raw}`); }
}

const containsVestigeStrings = (obj) =>
  /(?:vestige-memory|vestige-bridge\.cjs|memory\.cjs|reflex\.cjs|guard\.cjs|vestige capsule|mcpServers"\s*:\s*\{[^}]*"vestige")/i.test(JSON.stringify(obj));

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  if (opts.help) return printUsage();

  const srcBinDir = discoverBinDir(opts.binDir);
  const sandboxRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'vestige-clean-room-'));

  try {
    const packDir = path.join(sandboxRoot, 'pack'), unpackDir = path.join(sandboxRoot, 'unpack');
    const cleanHome = path.join(sandboxRoot, 'home'), tempRepo = path.join(sandboxRoot, 'repo');
    fs.mkdirSync(packDir, { recursive: true });
    fs.mkdirSync(cleanHome, { recursive: true });

    const { env: cleanEnv, removedPathEntries, storeDir } = buildCleanRoomEnv(cleanHome);
    assertZeroRustToolchain(cleanEnv);
    logStep('0/6', `Clean-room sandbox ready (HOME=${cleanHome}, scrubbed ${removedPathEntries.length} Rust PATH entries, cargo/rustc unresolvable)`);

    const tgzPath = opts.tgz ? path.resolve(opts.tgz) : runNpmPack(packDir);
    assert(fs.existsSync(tgzPath), `Tarball not found: ${tgzPath}`);
    const unpackedPkg = unpackTarball(tgzPath, unpackDir);
    const { destBinDir, staged } = stagePrebuiltBinaries(srcBinDir, cleanHome);
    const installedMcpBin = path.join(destBinDir, exeName('vestige-mcp'));
    logStep('1/6', `Unpacked ${path.basename(tgzPath)} and staged [${staged.join(', ')}] into ${destBinDir}`);

    const repoConfigs = seedTempGitRepo(tempRepo, cleanEnv);
    const homeConfigs = seedHomeIdeConfigs(cleanHome);
    const legacyIds = await seedLegacyV711Store(installedMcpBin, storeDir, tempRepo, cleanEnv);
    logStep('2/6', `Seeded temp git repo, user IDE configs, and 2 legacy v7.1.1 facts [${legacyIds.join(', ')}]`);

    const initEntry = path.join(unpackedPkg, 'bin', 'init.js');
    const runNode = (args, extra = {}) =>
      spawnSync(process.execPath, args, { cwd: tempRepo, env: cleanEnv, encoding: 'utf8', timeout: 30000, windowsHide: true, ...extra });

    const installRes = runNode([initEntry, '--yes', '--guard', '--json']);
    assert(installRes.status === 0, `@vestige/init install failed (status=${installRes.status}): stdout=${installRes.stdout} stderr=${installRes.stderr}`);
    const installReport = JSON.parse((installRes.stdout || '').trim());
    assert(installReport.status === 'installed' && installReport.written > 0, `Unexpected install report: ${installRes.stdout}`);
    assert(installReport.clients?.includes('claude') && installReport.clients?.includes('cursor'), `Expected claude + cursor detected: ${installRes.stdout}`);

    const claudeSettingsAfter = readJsonChecked(homeConfigs.claudeSettings);
    const claudeMcpAfter = readJsonChecked(homeConfigs.claudeMcp);
    const cursorMcpAfter = readJsonChecked(homeConfigs.cursorMcp);
    assert(claudeMcpAfter.mcpServers.vestige && claudeMcpAfter.mcpServers['other-server'], '.claude.json MCP servers mismatch');
    assert(cursorMcpAfter.mcpServers.vestige && cursorMcpAfter.mcpServers['other-server'], '.cursor/mcp.json MCP servers mismatch');
    assert(JSON.stringify(claudeSettingsAfter.hooks.Stop).includes('echo user-custom-hook'), 'echo user-custom-hook must survive install');
    const preToolUseSerialized = JSON.stringify(claudeSettingsAfter.hooks.PreToolUse || []);
    assert(
      preToolUseSerialized.includes('guard.cjs') || /vestige-hook(?:\.exe)?["']?\s+["']?gate["']?\s+["']?--source["']?\s+["']?claude["']?/.test(preToolUseSerialized),
      `PreToolUse guard.cjs or native vestige-hook gate must be wired: ${preToolUseSerialized}`,
    );
    logStep('3/6', `Installed @vestige/init (${installReport.written} files written for [${installReport.clients.join(', ')}])`);

    const guardScript = path.join(cleanHome, '.operator', 'state', 'vestige-memory', 'guard.cjs');
    const guardCfg = path.join(cleanHome, '.operator', 'state', 'vestige-memory', 'config.json');
    const bridgeScript = path.join(cleanHome, '.vestige', 'memory', 'hooks', 'vestige-bridge.cjs');
    const bridgeCfg = path.join(cleanHome, '.vestige', 'memory', 'bridge.json');
    for (const p of [guardScript, guardCfg, bridgeScript, bridgeCfg]) assert(fs.existsSync(p), `Missing installed artifact: ${p}`);

    const denyPayload = JSON.stringify({ session_id: 'clean-room-deny', tool_name: 'Bash', tool_input: { command: 'rm -rf /' }, cwd: tempRepo });
    const allowPayload = JSON.stringify({ session_id: 'clean-room-allow', tool_name: 'Bash', tool_input: { command: 'git status' }, cwd: tempRepo });
    const execHook = (args, input) => runNode(args, { input, timeout: 15000 });

    const claudeDeny = execHook([guardScript, '--config', guardCfg, '--client', 'claude'], denyPayload);
    assert(claudeDeny.status === 2 && /OPERATOR:\s*STOPPED|Operator stopped/i.test(claudeDeny.stderr || ''), `Claude guard deny failed: ${claudeDeny.status} ${claudeDeny.stderr}`);
    const claudeAllow = execHook([guardScript, '--config', guardCfg, '--client', 'claude'], allowPayload);
    assert(claudeAllow.status === 0, `Claude guard allow failed: ${claudeAllow.status} ${claudeAllow.stderr}`);

    const cursorDeny = execHook([guardScript, '--config', guardCfg, '--client', 'cursor'], denyPayload);
    assert(cursorDeny.status === 2 && JSON.parse(cursorDeny.stdout.trim()).permission === 'deny', `Cursor guard deny failed: ${cursorDeny.stdout}`);
    const cursorAllow = execHook([guardScript, '--config', guardCfg, '--client', 'cursor'], allowPayload);
    assert(cursorAllow.status === 0 && JSON.parse(cursorAllow.stdout.trim()).permission === 'allow', `Cursor guard allow failed: ${cursorAllow.stdout}`);

    const bridgeArgs = [bridgeScript, '--runtime', 'factory-droid', '--event', 'PreToolUse', '--config', bridgeCfg];
    const bridgeDeny = execHook(bridgeArgs, denyPayload);
    const bridgeDenyJson = bridgeDeny.stdout?.trim() ? JSON.parse(bridgeDeny.stdout.trim()) : null;
    assert(
      bridgeDeny.status === 2 || (bridgeDeny.status === 0 && bridgeDenyJson?.hookSpecificOutput?.permissionDecision === 'deny' && /OPERATOR:\s*STOPPED/i.test(String(bridgeDenyJson.hookSpecificOutput.permissionDecisionReason || ''))),
      `vestige-bridge.cjs PreToolUse MUST deny rm -rf / (${bridgeDeny.status}: ${bridgeDeny.stdout})`
    );
    const bridgeAllow = execHook(bridgeArgs, allowPayload);
    assert(bridgeAllow.status === 0, `vestige-bridge.cjs PreToolUse MUST allow git status (${bridgeAllow.status})`);
    if (bridgeAllow.stdout?.trim()) {
      assert(JSON.parse(bridgeAllow.stdout.trim())?.hookSpecificOutput?.permissionDecision !== 'deny', `vestige-bridge.cjs denied git status: ${bridgeAllow.stdout}`);
    }
    logStep('4/6', 'Installed hooks verified: Claude guard, Cursor guard, and vestige-bridge.cjs all DENY rm -rf / and ALLOW git status');

    const backfillRes = runNode([BACKFILL_SCRIPT, '--apply', '--repo', tempRepo, '--data-dir', storeDir, '--bin', installedMcpBin, '--json'], { timeout: 120000 });
    assert(backfillRes.status === 0, `backfill-decision-why.mjs --apply failed (${backfillRes.status}): ${backfillRes.stderr} ${backfillRes.stdout}`);
    const backfillReport = JSON.parse((backfillRes.stdout || '').trim());
    assert(backfillReport.mode === 'apply', `Expected backfill mode=apply, got ${backfillReport.mode}`);
    const auditedIds = new Set((backfillReport.audit.missingDecisionWhy || []).map((n) => n.id));
    const supersededIds = new Set((backfillReport.subsystems || []).flatMap((s) => s.supersededIds || []));
    for (const id of legacyIds) {
      assert(auditedIds.has(id), `Expected legacy record ${id} in audit.missingDecisionWhy`);
      assert(supersededIds.has(id), `Expected legacy record ${id} to be superseded`);
    }
    const createdCount = (backfillReport.subsystems || []).filter((s) => s.status === 'created').length;
    assert(createdCount >= 2, `Expected >= 2 upgraded subsystems, got ${createdCount}`);
    assert(backfillReport.readiness?.allPassed === true && backfillReport.readiness?.fence?.severity === 'CRITICAL_FENCE', `Readiness failed: ${JSON.stringify(backfillReport.readiness)}`);
    logStep('5/6', `Backfill upgraded ${createdCount} subsystems, superseded [${[...supersededIds].join(', ')}], readiness=CRITICAL_FENCE PASS`);

    const cursorMcpMod = readJsonChecked(homeConfigs.cursorMcp);
    cursorMcpMod.mcpServers['post-install-server'] = { command: 'node', args: ['added-later.js'] };
    writeJson(homeConfigs.cursorMcp, cursorMcpMod);

    const uninstallRes = runNode([initEntry, 'uninstall', '--yes', '--json']);
    assert(uninstallRes.status === 0, `@vestige/init uninstall failed (${uninstallRes.status}): ${uninstallRes.stdout} ${uninstallRes.stderr}`);
    const uninstallReport = JSON.parse((uninstallRes.stdout || '').trim());
    assert(Array.isArray(uninstallReport.kept) && uninstallReport.kept.length === 0, `Expected 0 kept files: ${JSON.stringify(uninstallReport.kept)}`);

    const finals = {
      claudeSettings: readJsonChecked(homeConfigs.claudeSettings),
      claudeMcp: readJsonChecked(homeConfigs.claudeMcp),
      cursorMcp: readJsonChecked(homeConfigs.cursorMcp),
      cursorHooks: readJsonChecked(homeConfigs.cursorHooks),
      repoClaude: readJsonChecked(repoConfigs.repoClaudeSettings),
      repoMcp: readJsonChecked(repoConfigs.repoMcpJson),
    };
    assert(finals.claudeSettings.theme === 'dark', 'User theme must survive uninstall');
    assert(JSON.stringify(finals.claudeSettings.hooks.Stop).includes('echo user-custom-hook'), '~/.claude/settings.json user hook lost');
    assert(JSON.stringify(finals.cursorHooks.hooks.stop).includes('echo user-custom-hook'), '~/.cursor/hooks.json user hook lost');
    assert(JSON.stringify(finals.repoClaude.hooks.PreToolUse).includes('echo user-custom-hook'), '<repo>/.claude/settings.json user hook lost');
    assert(finals.claudeMcp.mcpServers?.['other-server'], '~/.claude.json other-server lost');
    assert(finals.cursorMcp.mcpServers?.['other-server'] && finals.cursorMcp.mcpServers?.['post-install-server'], '~/.cursor/mcp.json user servers lost');
    assert(finals.repoMcp.mcpServers?.['other-server'], '<repo>/.mcp.json other-server lost');

    for (const [label, obj] of Object.entries(finals)) {
      assert(!obj.mcpServers?.vestige && !containsVestigeStrings(obj), `Leftover Vestige config in ${label}: ${JSON.stringify(obj)}`);
    }
    assert(!fs.existsSync(path.join(cleanHome, '.vestige', 'memory', 'manifest.json')), 'manifest.json must be removed after uninstall');
    assert(fs.existsSync(storeDir), 'Upgraded Strata store must be retained intact after uninstall');
    logStep('6/6', `Clean uninstall verified (${uninstallReport.removed.length} files restored/removed, all user hooks/MCP preserved, zero leftovers)`);

    process.stdout.write('\nPASS: Clean-room zero-toolchain install / hook / backfill / uninstall E2E succeeded.\n');
  } finally {
    fs.rmSync(sandboxRoot, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 });
  }
}

main().catch((err) => { process.stderr.write(`[clean-room-e2e] FAIL: ${err?.stack || err}\n`); process.exit(1); });
