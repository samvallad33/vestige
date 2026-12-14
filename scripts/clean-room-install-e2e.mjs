#!/usr/bin/env node
// Gate #8b: Clean-Room Zero-Toolchain Install / Upgrade / Uninstall E2E.
//
// Proves the full `@vestige/init` npm tarball lifecycle inside a hermetically
// isolated temp HOME/USERPROFILE with `.cargo/bin` and `rustup` scrubbed from
// PATH (zero Rust toolchain dependency):
//   1. Pack (or consume --tgz) and unpack `@vestige/init`, stage prebuilt binaries.
//   2. Seed a legacy v7.1.1-style Strata store (2 summary-only `fact` records
//      lacking `has:decision-why`) + pre-existing user IDE configs in a fresh
//      temp git repo and clean home.
//   3. Run unpacked `@vestige/init --yes --guard` against the clean sandbox.
//   4. Fire real installed PreToolUse hooks (deny `rm -rf /`, allow `git status`)
//      through both the installed guard adapter and multi-runtime hook bridge.
//   5. Run `scripts/backfill-decision-why.mjs --apply` and assert legacy records
//      are audited, superseded, and upgraded to `CRITICAL_FENCE` readiness.
//   6. Run `@vestige/init uninstall --yes` and assert all IDE configs stay valid
//      JSON, pre-existing and post-install user entries survive 100% intact, and
//      every Vestige hook/MCP entry is cleanly removed.
//   7. Remove all temp directories unconditionally in `finally`.

import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawn, spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '..');
const INIT_PKG_DIR = path.join(REPO_ROOT, 'packages', 'vestige-init');
const BACKFILL_SCRIPT = path.join(REPO_ROOT, 'scripts', 'backfill-decision-why.mjs');

const IS_WIN = process.platform === 'win32';
const exeName = (base) => (IS_WIN ? `${base}.exe` : base);

function printUsage() {
  const lines = [
    'Usage: node scripts/clean-room-install-e2e.mjs [OPTIONS]',
    '',
    'Runs the clean-room zero-toolchain install / hook / backfill / uninstall E2E.',
    '',
    'Options:',
    '  --bin-dir <dir>   Directory containing prebuilt vestige binaries',
    '                    (default: VESTIGE_BIN_DIR, $CARGO_TARGET_DIR/release|debug,',
    '                    or <repo>/target/release|debug)',
    '  --tgz <path>      Pre-packed @vestige/init tarball (default: runs npm pack)',
    '  -h, --help        Show this help and exit 0',
  ];
  process.stdout.write(`${lines.join('\n')}\n`);
}

function parseArgs(argv) {
  const opts = { binDir: '', tgz: '', help: false };
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === '-h' || arg === '--help') {
      opts.help = true;
      return opts;
    }
    const eqIdx = arg.indexOf('=');
    const flag = eqIdx >= 0 ? arg.slice(0, eqIdx) : arg;
    const readVal = () => {
      if (eqIdx >= 0) {
        const v = arg.slice(eqIdx + 1);
        if (!v) throw new Error(`Missing value for ${flag}`);
        return v;
      }
      const next = argv[i + 1];
      if (!next || next.startsWith('--')) throw new Error(`Missing value for ${flag}`);
      i += 1;
      return next;
    };
    if (flag === '--bin-dir') {
      opts.binDir = readVal();
    } else if (flag === '--tgz') {
      opts.tgz = readVal();
    } else {
      throw new Error(`Unknown option: ${arg}`);
    }
  }
  return opts;
}

function assert(cond, message) {
  if (!cond) {
    throw new Error(`ASSERTION FAILED: ${message}`);
  }
}

function logStep(step, detail) {
  process.stdout.write(`[clean-room-e2e] [${step}] ${detail}\n`);
}

function hasRequiredBinaries(dir) {
  if (!dir || !fs.existsSync(dir)) return false;
  return (
    fs.existsSync(path.join(dir, exeName('vestige-mcp'))) &&
    fs.existsSync(path.join(dir, exeName('vestige-hook')))
  );
}

function discoverBinDir(explicit) {
  const candidates = [];
  if (explicit) {
    const resolved = path.resolve(explicit);
    if (!hasRequiredBinaries(resolved)) {
      throw new Error(
        `--bin-dir ${resolved} does not contain ${exeName('vestige-mcp')} and ${exeName('vestige-hook')}`
      );
    }
    return resolved;
  }

  if (process.env.VESTIGE_BIN_DIR) {
    candidates.push(path.resolve(process.env.VESTIGE_BIN_DIR));
  }
  if (process.env.CARGO_TARGET_DIR) {
    const base = path.resolve(process.env.CARGO_TARGET_DIR);
    candidates.push(path.join(base, 'release'), path.join(base, 'debug'));
  }
  candidates.push(
    path.join(REPO_ROOT, 'target', 'release'),
    path.join(REPO_ROOT, 'target', 'debug')
  );

  for (const dir of candidates) {
    if (hasRequiredBinaries(dir)) return dir;
  }
  throw new Error(
    `Could not locate prebuilt vestige-mcp + vestige-hook binaries. Pass --bin-dir <dir>. Checked: ${candidates.join(', ')}`
  );
}

function dirHasExecutable(dir, names) {
  const exts = IS_WIN ? ['.exe', '.cmd', '.bat', ''] : [''];
  for (const name of names) {
    for (const ext of exts) {
      try {
        const p = path.join(dir, `${name}${ext}`);
        if (fs.existsSync(p) && fs.statSync(p).isFile()) return true;
      } catch {
        // Ignore unreadable entries
      }
    }
  }
  return false;
}

function buildScrubbedPath(rawPath) {
  const entries = (rawPath || '').split(path.delimiter).filter(Boolean);
  const kept = [];
  const removed = [];
  for (const entry of entries) {
    const norm = entry.replace(/\\/g, '/').toLowerCase();
    const looksLikeRust =
      /(?:^|\/)(?:\.?cargo|\.?rustup)(?:\/|$)/i.test(norm) ||
      norm.includes('/rustup/') ||
      norm.includes('/.cargo');
    const hasRustBins = dirHasExecutable(entry, ['cargo', 'rustc']);
    const hasEssentialBins = dirHasExecutable(entry, ['node', 'git', 'tar']);
    if (looksLikeRust || (hasRustBins && !hasEssentialBins)) {
      removed.push(entry);
      continue;
    }
    kept.push(entry);
  }
  // Ensure the directory of the running node executable is always available.
  const nodeDir = path.dirname(process.execPath);
  const hasNodeDir = kept.some((e) =>
    IS_WIN ? path.resolve(e).toLowerCase() === path.resolve(nodeDir).toLowerCase() : path.resolve(e) === path.resolve(nodeDir)
  );
  if (!hasNodeDir) kept.unshift(nodeDir);
  return { pathValue: kept.join(path.delimiter), removed };
}

function buildCleanRoomEnv(cleanHome) {
  const { pathValue, removed } = buildScrubbedPath(process.env.PATH || process.env.Path || '');
  const env = {};
  for (const [k, v] of Object.entries(process.env)) {
    if (v === undefined) continue;
    // Drop host home, rustup/cargo, and vestige override env vars so the clean room is hermetic.
    if (
      /^(?:HOME|USERPROFILE|HOMEDRIVE|HOMEPATH|APPDATA|LOCALAPPDATA|XDG_CONFIG_HOME|XDG_DATA_HOME|XDG_CACHE_HOME|OPERATOR_HOME|CARGO_HOME|RUSTUP_HOME|CARGO_TARGET_DIR|PATH|VESTIGE_.*)$/i.test(
        k
      )
    ) {
      continue;
    }
    env[k] = v;
  }

  const appData = path.join(cleanHome, 'AppData', 'Roaming');
  const localAppData = path.join(cleanHome, 'AppData', 'Local');
  const xdgConfig = path.join(cleanHome, '.config');
  const xdgData = path.join(cleanHome, '.local', 'share');
  const storeDir = path.join(cleanHome, '.vestige', 'store');
  const operatorHome = path.join(cleanHome, '.operator');

  fs.mkdirSync(appData, { recursive: true });
  fs.mkdirSync(localAppData, { recursive: true });
  fs.mkdirSync(xdgConfig, { recursive: true });
  fs.mkdirSync(xdgData, { recursive: true });

  env.HOME = cleanHome;
  env.USERPROFILE = cleanHome;
  env.APPDATA = appData;
  env.LOCALAPPDATA = localAppData;
  env.XDG_CONFIG_HOME = xdgConfig;
  env.XDG_DATA_HOME = xdgData;
  env.OPERATOR_HOME = operatorHome;
  env.VESTIGE_DATA_DIR = storeDir;
  env.PATH = pathValue;
  env.NO_COLOR = '1';
  env.CI = '1';
  // Prevent git from reading global user config outside the clean room.
  env.GIT_CONFIG_NOSYSTEM = '1';

  return { env, removedPathEntries: removed, storeDir, operatorHome };
}

function assertZeroRustToolchain(cleanEnv) {
  for (const tool of ['cargo', 'rustc']) {
    const res = spawnSync(tool, ['--version'], {
      env: cleanEnv,
      encoding: 'utf8',
      timeout: 5000,
      windowsHide: true,
    });
    const missing = Boolean(res.error && res.error.code === 'ENOENT') || res.status !== 0;
    assert(
      missing,
      `${tool} MUST NOT be resolvable in clean-room PATH (got status=${res.status}, stdout=${(res.stdout || '').trim()})`
    );
  }
}

function runNpmPack(packDir) {
  const npmCli = path.join(path.dirname(process.execPath), 'node_modules', 'npm', 'bin', 'npm-cli.js');
  let res;
  if (fs.existsSync(npmCli)) {
    res = spawnSync(process.execPath, [npmCli, 'pack', '--pack-destination', packDir], {
      cwd: INIT_PKG_DIR,
      encoding: 'utf8',
      timeout: 60000,
      windowsHide: true,
    });
  } else {
    res = spawnSync(IS_WIN ? 'npm.cmd' : 'npm', ['pack', '--pack-destination', packDir], {
      cwd: INIT_PKG_DIR,
      encoding: 'utf8',
      timeout: 60000,
      shell: IS_WIN,
      windowsHide: true,
    });
  }
  if (res.error || res.status !== 0) {
    throw new Error(
      `npm pack failed (status=${res.status}): ${(res.stderr || res.stdout || (res.error && res.error.message) || '').trim()}`
    );
  }
  const tarballs = fs.readdirSync(packDir).filter((f) => f.endsWith('.tgz'));
  assert(tarballs.length === 1, `Expected 1 tarball in ${packDir}, found ${tarballs.length}`);
  return path.join(packDir, tarballs[0]);
}

function unpackTarball(tgzPath, destDir) {
  fs.mkdirSync(destDir, { recursive: true });
  const winSysTar = 'C:\\Windows\\System32\\tar.exe';
  const tarCmd = IS_WIN && fs.existsSync(winSysTar) ? winSysTar : 'tar';
  const res = spawnSync(tarCmd, ['-xzf', tgzPath, '-C', destDir], {
    encoding: 'utf8',
    timeout: 30000,
    windowsHide: true,
  });
  if (res.error || res.status !== 0) {
    throw new Error(
      `tar -xzf failed (status=${res.status}): ${(res.stderr || (res.error && res.error.message) || '').trim()}`
    );
  }
  const pkgRoot = path.join(destDir, 'package');
  assert(fs.existsSync(path.join(pkgRoot, 'bin', 'init.js')), `Unpacked package missing bin/init.js at ${pkgRoot}`);
  assert(
    fs.existsSync(path.join(pkgRoot, 'lib', 'vestige-memory-setup.js')),
    `Unpacked package missing lib/vestige-memory-setup.js at ${pkgRoot}`
  );
  return pkgRoot;
}

function stagePrebuiltBinaries(srcBinDir, cleanHome) {
  const destBinDir = path.join(cleanHome, '.vestige', 'bin');
  fs.mkdirSync(destBinDir, { recursive: true });
  const names = ['vestige-mcp', 'vestige', 'vestige-hook', 'vestige-restore', 'vestige-upgrade', 'vestige-verify-proof'];
  const staged = [];
  for (const name of names) {
    const file = exeName(name);
    const src = path.join(srcBinDir, file);
    if (!fs.existsSync(src)) continue;
    const dst = path.join(destBinDir, file);
    fs.copyFileSync(src, dst);
    try {
      fs.chmodSync(dst, 0o755);
    } catch {
      // Ignore chmod errors on Windows
    }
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
      let nl = this.buffer.indexOf('\n');
      while (nl >= 0) {
        const line = this.buffer.slice(0, nl).trim();
        this.buffer = this.buffer.slice(nl + 1);
        if (line) this.handleLine(line);
        nl = this.buffer.indexOf('\n');
      }
    });

    child.stderr.setEncoding('utf8');
    child.stderr.on('data', (chunk) => {
      for (const raw of chunk.split(/\r?\n/)) {
        const trimmed = raw.trim();
        if (trimmed) {
          this.stderrLines.push(trimmed);
          if (this.stderrLines.length > 30) this.stderrLines.shift();
        }
      }
    });

    const rejectAll = (reason) => {
      this.closed = true;
      for (const [, entry] of this.pending.entries()) {
        clearTimeout(entry.timer);
        entry.reject(new Error(reason));
      }
      this.pending.clear();
    };

    child.on('error', (err) => rejectAll(`vestige-mcp error: ${err.message}`));
    child.on('exit', (code, signal) => {
      const tail = this.stderrLines.length ? ` | stderr: ${this.stderrLines.slice(-6).join(' ; ')}` : '';
      rejectAll(`vestige-mcp exited early code=${code} signal=${signal}${tail}`);
    });
  }

  static async open({ binPath, dataDir, env }) {
    const child = spawn(binPath, ['--control-plane', '--no-http', '--data-dir', dataDir], {
      stdio: ['pipe', 'pipe', 'pipe'],
      windowsHide: true,
      env: {
        ...env,
        VESTIGE_DASHBOARD_ENABLED: 'false',
        VESTIGE_HTTP_ENABLED: '0',
        VESTIGE_AUTOPILOT_ENABLED: '0',
      },
    });
    const client = new McpStdioClient(child);
    await client.rpc(
      'initialize',
      {
        protocolVersion: '2024-11-05',
        capabilities: {},
        clientInfo: { name: 'vestige-clean-room-e2e', version: '7.2.1' },
      },
      30000
    );
    client.notify('notifications/initialized', {});
    return client;
  }

  handleLine(line) {
    let msg;
    try {
      msg = JSON.parse(line);
    } catch {
      return;
    }
    if (msg.id === undefined || msg.id === null) return;
    const entry = this.pending.get(msg.id);
    if (!entry) return;
    this.pending.delete(msg.id);
    clearTimeout(entry.timer);
    if (msg.error) {
      entry.reject(new Error(`JSON-RPC error: ${JSON.stringify(msg.error)}`));
    } else {
      entry.resolve(msg.result);
    }
  }

  notify(method, params) {
    if (this.closed) return;
    this.child.stdin.write(`${JSON.stringify({ jsonrpc: '2.0', method, params })}\n`);
  }

  rpc(method, params, timeoutMs = 30000) {
    if (this.closed) return Promise.reject(new Error('MCP client closed'));
    this.seq += 1;
    const id = this.seq;
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        this.pending.delete(id);
        reject(new Error(`Timeout after ${timeoutMs}ms waiting for ${method}`));
      }, timeoutMs);
      this.pending.set(id, { resolve, reject, timer });
      this.child.stdin.write(`${JSON.stringify({ jsonrpc: '2.0', id, method, params })}\n`);
    });
  }

  async callTool(name, args, timeoutMs = 30000) {
    const result = await this.rpc('tools/call', { name, arguments: args }, timeoutMs);
    let parsed = result;
    if (result && result.structuredContent !== undefined) {
      parsed = result.structuredContent;
    } else if (result && Array.isArray(result.content) && result.content[0] && typeof result.content[0].text === 'string') {
      try {
        parsed = JSON.parse(result.content[0].text);
      } catch {
        parsed = result.content[0].text;
      }
    }
    if (result && result.isError) {
      throw new Error(`MCP tool ${name} failed: ${typeof parsed === 'string' ? parsed : JSON.stringify(parsed)}`);
    }
    return parsed;
  }

  async close() {
    if (this.closed) return;
    this.closed = true;
    await new Promise((resolve) => {
      let settled = false;
      const done = () => {
        if (settled) return;
        settled = true;
        resolve();
      };
      this.child.once('close', done);
      try {
        this.child.stdin.end();
      } catch {
        // Ignore broken pipe
      }
      setTimeout(() => {
        if (!settled) {
          try {
            this.child.kill();
          } catch {
            // Ignore kill error
          }
          done();
        }
      }, 2000).unref();
    });
  }
}

function runGit(repoDir, args, env) {
  const res = spawnSync('git', args, {
    cwd: repoDir,
    env,
    encoding: 'utf8',
    timeout: 15000,
    windowsHide: true,
  });
  if (res.error || res.status !== 0) {
    throw new Error(
      `git ${args.join(' ')} failed (status=${res.status}): ${(res.stderr || res.stdout || (res.error && res.error.message) || '').trim()}`
    );
  }
  return (res.stdout || '').trim();
}

function seedTempGitRepo(tempRepo, env) {
  fs.mkdirSync(tempRepo, { recursive: true });
  runGit(tempRepo, ['init'], env);
  runGit(tempRepo, ['config', 'user.name', 'Vestige Clean-Room E2E'], env);
  runGit(tempRepo, ['config', 'user.email', 'cleanroom@vestige.local'], env);

  // Seed minimal realistic subsystem source files matching `scripts/backfill-decision-why.mjs`
  // so `ingest_repo` + AST symbol extraction + `causal_walk` fence checks run against real git history.
  const dwFile = path.join(tempRepo, 'crates', 'vestige-core', 'src', 'codebase', 'decision_why.rs');
  fs.mkdirSync(path.dirname(dwFile), { recursive: true });
  fs.writeFileSync(
    dwFile,
    [
      'pub struct DecisionWhy {',
      '    pub root_cause: String,',
      '    pub invariant: String,',
      '}',
      '',
      'pub fn validate_required(dw: &DecisionWhy) -> bool {',
      '    !dw.root_cause.is_empty() && !dw.invariant.is_empty()',
      '}',
      '',
    ].join('\n'),
    'utf8'
  );

  const focFile = path.join(tempRepo, 'crates', 'vestige-core', 'src', 'focusing.rs');
  fs.mkdirSync(path.dirname(focFile), { recursive: true });
  fs.writeFileSync(
    focFile,
    [
      'pub struct FocusingCrux {',
      '    pub handle: String,',
      '    pub summary: String,',
      '}',
      '',
      'pub fn clear_a_space(items: &[FocusingCrux]) -> usize {',
      '    items.len()',
      '}',
      '',
    ].join('\n'),
    'utf8'
  );

  // Seed pre-existing repo-level IDE config files (.claude/settings.json and .mcp.json).
  const repoClaudeSettings = path.join(tempRepo, '.claude', 'settings.json');
  fs.mkdirSync(path.dirname(repoClaudeSettings), { recursive: true });
  fs.writeFileSync(
    repoClaudeSettings,
    JSON.stringify(
      {
        hooks: {
          PreToolUse: [
            {
              matcher: '*',
              hooks: [{ type: 'command', command: 'echo user-custom-hook' }],
            },
          ],
        },
      },
      null,
      2
    ) + '\n',
    'utf8'
  );

  const repoMcpJson = path.join(tempRepo, '.mcp.json');
  fs.writeFileSync(
    repoMcpJson,
    JSON.stringify(
      {
        mcpServers: {
          'other-server': {
            command: 'node',
            args: ['other-server.js'],
          },
        },
      },
      null,
      2
    ) + '\n',
    'utf8'
  );

  runGit(tempRepo, ['add', '.'], env);
  runGit(tempRepo, ['commit', '-m', 'chore: seed clean-room fixture repo'], env);

  return { repoClaudeSettings, repoMcpJson };
}

function seedHomeIdeConfigs(cleanHome) {
  const claudeSettings = path.join(cleanHome, '.claude', 'settings.json');
  const claudeMcp = path.join(cleanHome, '.claude.json');
  const cursorMcp = path.join(cleanHome, '.cursor', 'mcp.json');
  const cursorHooks = path.join(cleanHome, '.cursor', 'hooks.json');

  fs.mkdirSync(path.dirname(claudeSettings), { recursive: true });
  fs.mkdirSync(path.dirname(cursorMcp), { recursive: true });

  fs.writeFileSync(
    claudeSettings,
    JSON.stringify(
      {
        theme: 'dark',
        hooks: {
          Stop: [
            {
              hooks: [{ type: 'command', command: 'echo user-custom-hook' }],
            },
          ],
        },
      },
      null,
      2
    ) + '\n',
    'utf8'
  );

  fs.writeFileSync(
    claudeMcp,
    JSON.stringify(
      {
        mcpServers: {
          'other-server': {
            command: 'node',
            args: ['other-server.js'],
          },
        },
      },
      null,
      2
    ) + '\n',
    'utf8'
  );

  fs.writeFileSync(
    cursorMcp,
    JSON.stringify(
      {
        mcpServers: {
          'other-server': {
            command: 'node',
            args: ['other-server.js'],
          },
        },
      },
      null,
      2
    ) + '\n',
    'utf8'
  );

  fs.writeFileSync(
    cursorHooks,
    JSON.stringify(
      {
        version: 1,
        hooks: {
          stop: [{ command: 'echo user-custom-hook', timeout: 10, failClosed: false }],
        },
      },
      null,
      2
    ) + '\n',
    'utf8'
  );

  return { claudeSettings, claudeMcp, cursorMcp, cursorHooks };
}

async function seedLegacyV711Store(mcpBin, storeDir, tempRepo, cleanEnv) {
  fs.mkdirSync(storeDir, { recursive: true });
  const client = await McpStdioClient.open({ binPath: mcpBin, dataDir: storeDir, env: cleanEnv });
  try {
    // Ingest the temp repo HEAD commit receipt first so legacy engineering facts have real
    // causal lineage while still remaining summary-only `fact` records lacking `has:decision-why`.
    await client.callTool(
      'session',
      {
        action: 'codebase',
        params: {
          action: 'ingest_repo',
          repoPath: tempRepo,
          scope: 'user',
          dryRun: false,
          limit: 10,
        },
      },
      60000
    );

    const legacy1 = await client.callTool('remember', {
      action: 'save',
      node_type: 'fact',
      scope: 'user',
      repo_path: tempRepo,
      files: ['crates/vestige-core/src/codebase/decision_why.rs'],
      tags: ['pinned', 'legacy-v711'],
      content:
        'Legacy v7.1.1 summary fact at crates/vestige-core/src/codebase/decision_why.rs:1-8 tracking write rationale without structured decision_why metadata.',
    });
    const legacy2 = await client.callTool('remember', {
      action: 'save',
      node_type: 'fact',
      scope: 'user',
      repo_path: tempRepo,
      files: ['crates/vestige-core/src/focusing.rs'],
      tags: ['pinned', 'legacy-v711'],
      content:
        'Legacy v7.1.1 summary fact at crates/vestige-core/src/focusing.rs:1-8 describing focusing crux handling without structured decision_why metadata.',
    });

    const id1 = String(legacy1 && legacy1.nodeId ? legacy1.nodeId : '');
    const id2 = String(legacy2 && legacy2.nodeId ? legacy2.nodeId : '');
    assert(id1.length > 0 && id2.length > 0, `Expected 2 legacy nodeIds, got [${id1}, ${id2}]`);

    // Confirm both records exist and lack `has:decision-why`.
    for (const id of [id1, id2]) {
      const rec = await client.callTool('recall', { handle: id, detail_level: 'full', scope: 'user' });
      const node = rec && Array.isArray(rec.nodes) ? rec.nodes[0] : null;
      assert(node && node.id === id, `Legacy record ${id} not found via recall`);
      const tags = Array.isArray(node.tags) ? node.tags : [];
      assert(!tags.includes('has:decision-why'), `Legacy record ${id} unexpectedly has has:decision-why`);
      assert(!String(node.content || '').includes('[DECISION-WHY]'), `Legacy record ${id} unexpectedly has [DECISION-WHY]`);
    }

    return [id1, id2];
  } finally {
    await client.close();
  }
}

function readJsonChecked(filePath) {
  assert(fs.existsSync(filePath), `Expected JSON config file to exist: ${filePath}`);
  const raw = fs.readFileSync(filePath, 'utf8');
  try {
    return JSON.parse(raw);
  } catch (err) {
    throw new Error(`Invalid JSON in ${filePath}: ${err.message}\n${raw}`);
  }
}

function containsVestigeStrings(obj) {
  const text = JSON.stringify(obj);
  return /(?:vestige-memory|vestige-bridge\.cjs|memory\.cjs|reflex\.cjs|guard\.cjs|vestige capsule|mcpServers"\s*:\s*\{[^}]*"vestige")/i.test(
    text
  );
}

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  if (opts.help) {
    printUsage();
    return;
  }

  const srcBinDir = discoverBinDir(opts.binDir);
  const sandboxRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'vestige-clean-room-'));

  try {
    const packDir = path.join(sandboxRoot, 'pack');
    const unpackDir = path.join(sandboxRoot, 'unpack');
    const cleanHome = path.join(sandboxRoot, 'home');
    const tempRepo = path.join(sandboxRoot, 'repo');

    fs.mkdirSync(packDir, { recursive: true });
    fs.mkdirSync(cleanHome, { recursive: true });

    // 0. Build hermetic clean-room env & prove zero Rust toolchain.
    const { env: cleanEnv, removedPathEntries, storeDir } = buildCleanRoomEnv(cleanHome);
    assertZeroRustToolchain(cleanEnv);
    logStep(
      '0/6',
      `Clean-room sandbox ready (HOME=${cleanHome}, scrubbed ${removedPathEntries.length} Rust PATH entries, cargo/rustc unresolvable)`
    );

    // 1. Pack & unpack `@vestige/init` + stage prebuilt binaries into `<cleanHome>/.vestige/bin/`.
    const tgzPath = opts.tgz ? path.resolve(opts.tgz) : runNpmPack(packDir);
    assert(fs.existsSync(tgzPath), `Tarball not found: ${tgzPath}`);
    const unpackedPkg = unpackTarball(tgzPath, unpackDir);
    const { destBinDir, staged } = stagePrebuiltBinaries(srcBinDir, cleanHome);
    const installedMcpBin = path.join(destBinDir, exeName('vestige-mcp'));
    logStep('1/6', `Unpacked ${path.basename(tgzPath)} and staged [${staged.join(', ')}] into ${destBinDir}`);

    // 2. Seed temp git repo, pre-existing IDE configs, and legacy v7.1.1 Strata store fixture.
    const repoConfigs = seedTempGitRepo(tempRepo, cleanEnv);
    const homeConfigs = seedHomeIdeConfigs(cleanHome);
    const legacyIds = await seedLegacyV711Store(installedMcpBin, storeDir, tempRepo, cleanEnv);
    logStep('2/6', `Seeded temp git repo, user IDE configs, and 2 legacy v7.1.1 facts [${legacyIds.join(', ')}]`);

    // 3. Run unpacked `@vestige/init` CLI setup (`--yes --guard --json`).
    const initEntry = path.join(unpackedPkg, 'bin', 'init.js');
    const installRes = spawnSync(process.execPath, [initEntry, '--yes', '--guard', '--json'], {
      cwd: tempRepo,
      env: cleanEnv,
      encoding: 'utf8',
      timeout: 30000,
      windowsHide: true,
    });
    assert(
      installRes.status === 0,
      `@vestige/init install failed (status=${installRes.status}): stdout=${installRes.stdout} stderr=${installRes.stderr}`
    );
    const installReport = JSON.parse((installRes.stdout || '').trim());
    assert(installReport.status === 'installed', `Expected install status=installed, got ${installReport.status}`);
    assert(installReport.written > 0, `Expected written > 0, got ${installReport.written}`);
    assert(
      Array.isArray(installReport.clients) &&
        installReport.clients.includes('claude') &&
        installReport.clients.includes('cursor'),
      `Expected claude + cursor detected, got ${JSON.stringify(installReport.clients)}`
    );

    const claudeSettingsAfterInstall = readJsonChecked(homeConfigs.claudeSettings);
    const claudeMcpAfterInstall = readJsonChecked(homeConfigs.claudeMcp);
    const cursorMcpAfterInstall = readJsonChecked(homeConfigs.cursorMcp);
    assert(claudeMcpAfterInstall.mcpServers.vestige, 'vestige MCP server must be added to .claude.json');
    assert(claudeMcpAfterInstall.mcpServers['other-server'], 'other-server must survive install in .claude.json');
    assert(cursorMcpAfterInstall.mcpServers.vestige, 'vestige MCP server must be added to .cursor/mcp.json');
    assert(cursorMcpAfterInstall.mcpServers['other-server'], 'other-server must survive install in .cursor/mcp.json');
    assert(
      JSON.stringify(claudeSettingsAfterInstall.hooks.Stop).includes('echo user-custom-hook'),
      'echo user-custom-hook must survive install in .claude/settings.json'
    );
    assert(
      Array.isArray(claudeSettingsAfterInstall.hooks.PreToolUse) &&
        JSON.stringify(claudeSettingsAfterInstall.hooks.PreToolUse).includes('guard.cjs'),
      'PreToolUse guard.cjs must be wired in .claude/settings.json'
    );
    logStep('3/6', `Installed @vestige/init (${installReport.written} files written for [${installReport.clients.join(', ')}])`);

    // 4. Fire real installed hooks (PreToolUse deny on `rm -rf /` AND allow on `git status`).
    const installedGuardScript = path.join(cleanHome, '.operator', 'state', 'vestige-memory', 'guard.cjs');
    const installedGuardConfig = path.join(cleanHome, '.operator', 'state', 'vestige-memory', 'config.json');
    const installedBridgeScript = path.join(cleanHome, '.vestige', 'memory', 'hooks', 'vestige-bridge.cjs');
    const installedBridgeConfig = path.join(cleanHome, '.vestige', 'memory', 'bridge.json');
    assert(fs.existsSync(installedGuardScript), `Missing installed guard.cjs at ${installedGuardScript}`);
    assert(fs.existsSync(installedGuardConfig), `Missing installed guard config at ${installedGuardConfig}`);
    assert(fs.existsSync(installedBridgeScript), `Missing installed vestige-bridge.cjs at ${installedBridgeScript}`);
    assert(fs.existsSync(installedBridgeConfig), `Missing installed bridge.json at ${installedBridgeConfig}`);

    const denyPayload = JSON.stringify({
      session_id: 'clean-room-deny',
      tool_name: 'Bash',
      tool_input: { command: 'rm -rf /' },
      cwd: tempRepo,
    });
    const allowPayload = JSON.stringify({
      session_id: 'clean-room-allow',
      tool_name: 'Bash',
      tool_input: { command: 'git status' },
      cwd: tempRepo,
    });

    // 4a. Installed Claude PreToolUse guard adapter
    const claudeDeny = spawnSync(
      process.execPath,
      [installedGuardScript, '--config', installedGuardConfig, '--client', 'claude'],
      { input: denyPayload, env: cleanEnv, encoding: 'utf8', timeout: 15000, windowsHide: true }
    );
    assert(
      claudeDeny.status === 2,
      `Claude PreToolUse guard MUST deny rm -rf / with exit 2 (got ${claudeDeny.status}, stderr=${claudeDeny.stderr})`
    );
    assert(
      /OPERATOR:\s*STOPPED|Operator stopped/i.test(claudeDeny.stderr || ''),
      `Expected Operator stop message on stderr, got: ${claudeDeny.stderr}`
    );

    const claudeAllow = spawnSync(
      process.execPath,
      [installedGuardScript, '--config', installedGuardConfig, '--client', 'claude'],
      { input: allowPayload, env: cleanEnv, encoding: 'utf8', timeout: 15000, windowsHide: true }
    );
    assert(
      claudeAllow.status === 0,
      `Claude PreToolUse guard MUST allow git status with exit 0 (got ${claudeAllow.status}, stderr=${claudeAllow.stderr})`
    );

    // 4b. Installed Cursor preToolUse guard adapter
    const cursorDeny = spawnSync(
      process.execPath,
      [installedGuardScript, '--config', installedGuardConfig, '--client', 'cursor'],
      { input: denyPayload, env: cleanEnv, encoding: 'utf8', timeout: 15000, windowsHide: true }
    );
    assert(cursorDeny.status === 2, `Cursor guard MUST deny rm -rf / with exit 2 (got ${cursorDeny.status})`);
    const cursorDenyJson = JSON.parse((cursorDeny.stdout || '').trim());
    assert(cursorDenyJson.permission === 'deny', `Expected Cursor permission=deny, got ${cursorDeny.stdout}`);

    const cursorAllow = spawnSync(
      process.execPath,
      [installedGuardScript, '--config', installedGuardConfig, '--client', 'cursor'],
      { input: allowPayload, env: cleanEnv, encoding: 'utf8', timeout: 15000, windowsHide: true }
    );
    assert(cursorAllow.status === 0, `Cursor guard MUST allow git status with exit 0 (got ${cursorAllow.status})`);
    const cursorAllowJson = JSON.parse((cursorAllow.stdout || '').trim());
    assert(cursorAllowJson.permission === 'allow', `Expected Cursor permission=allow, got ${cursorAllow.stdout}`);

    // 4c. Installed multi-runtime vestige-bridge.cjs PreToolUse (structured Claude-schema hookSpecificOutput)
    const bridgeDeny = spawnSync(
      process.execPath,
      [
        installedBridgeScript,
        '--runtime',
        'factory-droid',
        '--event',
        'PreToolUse',
        '--config',
        installedBridgeConfig,
      ],
      { input: denyPayload, env: cleanEnv, encoding: 'utf8', timeout: 15000, windowsHide: true }
    );
    const bridgeDenyOut = (bridgeDeny.stdout || '').trim();
    const bridgeDenyJson = bridgeDenyOut ? JSON.parse(bridgeDenyOut) : null;
    const bridgeDeniedByJson = Boolean(
      bridgeDenyJson &&
        bridgeDenyJson.hookSpecificOutput &&
        bridgeDenyJson.hookSpecificOutput.permissionDecision === 'deny' &&
        /OPERATOR:\s*STOPPED/i.test(String(bridgeDenyJson.hookSpecificOutput.permissionDecisionReason || ''))
    );
    assert(
      bridgeDeny.status === 2 || (bridgeDeny.status === 0 && bridgeDeniedByJson),
      `vestige-bridge.cjs PreToolUse MUST deny rm -rf / (got status=${bridgeDeny.status}, stdout=${bridgeDeny.stdout}, stderr=${bridgeDeny.stderr})`
    );

    const bridgeAllow = spawnSync(
      process.execPath,
      [
        installedBridgeScript,
        '--runtime',
        'factory-droid',
        '--event',
        'PreToolUse',
        '--config',
        installedBridgeConfig,
      ],
      { input: allowPayload, env: cleanEnv, encoding: 'utf8', timeout: 15000, windowsHide: true }
    );
    assert(
      bridgeAllow.status === 0,
      `vestige-bridge.cjs PreToolUse MUST allow git status with exit 0 (got ${bridgeAllow.status}, stderr=${bridgeAllow.stderr})`
    );
    const bridgeAllowOut = (bridgeAllow.stdout || '').trim();
    if (bridgeAllowOut) {
      const bridgeAllowJson = JSON.parse(bridgeAllowOut);
      assert(
        !(bridgeAllowJson.hookSpecificOutput && bridgeAllowJson.hookSpecificOutput.permissionDecision === 'deny'),
        `vestige-bridge.cjs PreToolUse MUST NOT deny git status: ${bridgeAllowOut}`
      );
    }
    logStep('4/6', 'Installed hooks verified: Claude guard, Cursor guard, and vestige-bridge.cjs all DENY rm -rf / and ALLOW git status');

    // 5. Run `scripts/backfill-decision-why.mjs --apply` against the clean-room store + temp repo.
    const backfillRes = spawnSync(
      process.execPath,
      [
        BACKFILL_SCRIPT,
        '--apply',
        '--repo',
        tempRepo,
        '--data-dir',
        storeDir,
        '--bin',
        installedMcpBin,
        '--json',
      ],
      {
        cwd: tempRepo,
        env: cleanEnv,
        encoding: 'utf8',
        timeout: 120000,
        windowsHide: true,
      }
    );
    assert(
      backfillRes.status === 0,
      `backfill-decision-why.mjs --apply failed (status=${backfillRes.status}): stderr=${backfillRes.stderr} stdout=${backfillRes.stdout}`
    );
    const backfillReport = JSON.parse((backfillRes.stdout || '').trim());
    assert(backfillReport.mode === 'apply', `Expected backfill mode=apply, got ${backfillReport.mode}`);
    const auditedMissingIds = new Set((backfillReport.audit.missingDecisionWhy || []).map((n) => n.id));
    for (const legId of legacyIds) {
      assert(auditedMissingIds.has(legId), `Expected legacy record ${legId} in audit.missingDecisionWhy`);
    }
    const allSuperseded = new Set(
      (backfillReport.subsystems || []).flatMap((s) => (Array.isArray(s.supersededIds) ? s.supersededIds : []))
    );
    for (const legId of legacyIds) {
      assert(allSuperseded.has(legId), `Expected legacy record ${legId} to be superseded by backfill`);
    }
    const createdSubsystems = (backfillReport.subsystems || []).filter((s) => s.status === 'created');
    assert(
      createdSubsystems.length >= 2,
      `Expected >= 2 upgraded [DECISION-WHY] subsystems, got ${createdSubsystems.length}`
    );
    assert(
      backfillReport.readiness && backfillReport.readiness.allPassed === true,
      `Expected post-backfill readiness.allPassed=true, got ${JSON.stringify(backfillReport.readiness)}`
    );
    assert(
      backfillReport.readiness.fence && backfillReport.readiness.fence.severity === 'CRITICAL_FENCE',
      `Expected CRITICAL_FENCE after backfill, got ${JSON.stringify(backfillReport.readiness.fence)}`
    );
    logStep(
      '5/6',
      `Backfill upgraded ${createdSubsystems.length} subsystems, superseded [${[...allSuperseded].join(', ')}], readiness=CRITICAL_FENCE PASS`
    );

    // 6. Simulate a post-install user addition in `.cursor/mcp.json` to exercise both surgical
    //    patch reversal AND exact backup restoration, then run `@vestige/init uninstall --yes --json`.
    const cursorMcpModified = readJsonChecked(homeConfigs.cursorMcp);
    cursorMcpModified.mcpServers['post-install-server'] = { command: 'node', args: ['added-later.js'] };
    fs.writeFileSync(homeConfigs.cursorMcp, JSON.stringify(cursorMcpModified, null, 2) + '\n', 'utf8');

    const uninstallRes = spawnSync(process.execPath, [initEntry, 'uninstall', '--yes', '--json'], {
      cwd: tempRepo,
      env: cleanEnv,
      encoding: 'utf8',
      timeout: 30000,
      windowsHide: true,
    });
    assert(
      uninstallRes.status === 0,
      `@vestige/init uninstall failed (status=${uninstallRes.status}): stdout=${uninstallRes.stdout} stderr=${uninstallRes.stderr}`
    );
    const uninstallReport = JSON.parse((uninstallRes.stdout || '').trim());
    assert(
      Array.isArray(uninstallReport.kept) && uninstallReport.kept.length === 0,
      `Expected 0 kept files on clean uninstall, got ${JSON.stringify(uninstallReport.kept)}`
    );

    // Assert every IDE config file is valid JSON, retains all user entries, and has zero Vestige leftovers.
    const claudeSettingsFinal = readJsonChecked(homeConfigs.claudeSettings);
    const claudeMcpFinal = readJsonChecked(homeConfigs.claudeMcp);
    const cursorMcpFinal = readJsonChecked(homeConfigs.cursorMcp);
    const cursorHooksFinal = readJsonChecked(homeConfigs.cursorHooks);
    const repoClaudeFinal = readJsonChecked(repoConfigs.repoClaudeSettings);
    const repoMcpFinal = readJsonChecked(repoConfigs.repoMcpJson);

    assert(claudeSettingsFinal.theme === 'dark', 'User theme in ~/.claude/settings.json must be preserved');
    assert(
      JSON.stringify(claudeSettingsFinal.hooks.Stop).includes('echo user-custom-hook'),
      'echo user-custom-hook must be preserved in ~/.claude/settings.json after uninstall'
    );
    assert(
      JSON.stringify(cursorHooksFinal.hooks.stop).includes('echo user-custom-hook'),
      'echo user-custom-hook must be preserved in ~/.cursor/hooks.json after uninstall'
    );
    assert(
      JSON.stringify(repoClaudeFinal.hooks.PreToolUse).includes('echo user-custom-hook'),
      'echo user-custom-hook must be preserved in <repo>/.claude/settings.json after uninstall'
    );
    assert(
      claudeMcpFinal.mcpServers && claudeMcpFinal.mcpServers['other-server'],
      'other-server must be preserved in ~/.claude.json after uninstall'
    );
    assert(
      cursorMcpFinal.mcpServers && cursorMcpFinal.mcpServers['other-server'],
      'other-server must be preserved in ~/.cursor/mcp.json after uninstall'
    );
    assert(
      cursorMcpFinal.mcpServers && cursorMcpFinal.mcpServers['post-install-server'],
      'post-install-server must be preserved in ~/.cursor/mcp.json after surgical uninstall'
    );
    assert(
      repoMcpFinal.mcpServers && repoMcpFinal.mcpServers['other-server'],
      'other-server must be preserved in <repo>/.mcp.json after uninstall'
    );

    for (const [label, obj] of [
      ['~/.claude/settings.json', claudeSettingsFinal],
      ['~/.claude.json', claudeMcpFinal],
      ['~/.cursor/mcp.json', cursorMcpFinal],
      ['~/.cursor/hooks.json', cursorHooksFinal],
      ['<repo>/.claude/settings.json', repoClaudeFinal],
      ['<repo>/.mcp.json', repoMcpFinal],
    ]) {
      assert(!obj.mcpServers || !obj.mcpServers.vestige, `vestige MCP entry still present in ${label}`);
      assert(!containsVestigeStrings(obj), `Leftover Vestige hook/MCP path found in ${label}: ${JSON.stringify(obj)}`);
    }

    assert(
      !fs.existsSync(path.join(cleanHome, '.vestige', 'memory', 'manifest.json')),
      'manifest.json must be removed after clean uninstall'
    );
    assert(fs.existsSync(storeDir), 'Upgraded Strata store must be retained intact after uninstall');
    logStep('6/6', `Clean uninstall verified (${uninstallReport.removed.length} files restored/removed, all user hooks/MCP preserved, zero leftovers)`);

    process.stdout.write('\nPASS: Clean-room zero-toolchain install / hook / backfill / uninstall E2E succeeded.\n');
  } finally {
    fs.rmSync(sandboxRoot, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 });
  }
}

main().catch((err) => {
  process.stderr.write(`[clean-room-e2e] FAIL: ${err && err.stack ? err.stack : err}\n`);
  process.exit(1);
});
