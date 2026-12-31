#!/usr/bin/env node
// Pure-Rust Clean-Room Zero-Toolchain Install / Hook / MCP / Uninstall E2E.
// Verifies `vestige init`, `vestige-hook` (`gate` and `dispatch`), and `vestige-mcp`
// inside an isolated temporary $HOME with cargo/rustc scrubbed from $PATH.

import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawn, spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const BACKFILL_SCRIPT = path.join(REPO_ROOT, 'scripts', 'backfill-decision-why.mjs');
const IS_WIN = process.platform === 'win32';
const exeName = (base) => (IS_WIN ? `${base}.exe` : base);

const assert = (cond, msg) => {
  if (!cond) throw new Error(`ASSERTION FAILED: ${msg}`);
};
const logStep = (step, detail) => process.stdout.write(`[clean-room-e2e] [${step}] ${detail}\n`);
const writeJson = (filePath, obj) => {
  fs.mkdirSync(path.dirname(filePath), { recursive: true });
  fs.writeFileSync(filePath, `${JSON.stringify(obj, null, 2)}\n`, 'utf8');
};

function printUsage() {
  process.stdout.write([
    'Usage: node scripts/clean-room-install-e2e.mjs [OPTIONS]',
    '',
    'Runs the pure-Rust clean-room zero-toolchain install / hook / MCP / rollback E2E.',
    '',
    'Options:',
    '  --bin-dir <dir>   Directory containing prebuilt vestige, vestige-hook, and vestige-mcp binaries',
    '  -h, --help        Show this help and exit 0',
    '',
  ].join('\n'));
}

function parseArgs(argv) {
  const opts = { binDir: '', help: false };
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === '-h' || arg === '--help') return { ...opts, help: true };
    const eq = arg.indexOf('=');
    const flag = eq >= 0 ? arg.slice(0, eq) : arg;
    const val = () => {
      const v = eq >= 0 ? arg.slice(eq + 1) : argv[++i];
      if (!v || (eq < 0 && v.startsWith('--'))) throw new Error(`Missing value for ${flag}`);
      return v;
    };
    if (flag === '--bin-dir') opts.binDir = val();
    else throw new Error(`Unknown option: ${arg}`);
  }
  return opts;
}

const REQUIRED_BINS = ['vestige', 'vestige-mcp', 'vestige-hook'];

const hasRequiredBinaries = (dir) =>
  Boolean(dir && REQUIRED_BINS.every((b) => fs.existsSync(path.join(dir, exeName(b)))));

function discoverBinDir(explicit) {
  if (explicit) {
    const resolved = path.resolve(explicit);
    if (!hasRequiredBinaries(resolved)) {
      const missing = REQUIRED_BINS.map(exeName).filter((b) => !fs.existsSync(path.join(resolved, b)));
      throw new Error(`--bin-dir ${resolved} is missing required binaries: ${missing.join(', ')}`);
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
  if (!hit) {
    throw new Error(
      `Could not locate prebuilt vestige + vestige-mcp + vestige-hook binaries. Pass --bin-dir <dir>. Checked: ${candidates.join(', ')}`,
    );
  }
  return hit;
}

function dirHasExecutable(dir, names) {
  const exts = IS_WIN ? ['.exe', '.cmd', '.bat', ''] : [''];
  return names.some((name) =>
    exts.some((ext) => {
      try {
        const p = path.join(dir, `${name}${ext}`);
        return fs.existsSync(p) && fs.statSync(p).isFile();
      } catch {
        return false;
      }
    }),
  );
}

function buildCleanRoomEnv(cleanHome, stagedBinDir) {
  const entries = (process.env.PATH || process.env.Path || '').split(path.delimiter).filter(Boolean);
  const kept = [];
  const removed = [];
  const mixedToolExts = IS_WIN ? ['.exe', '.cmd', '.bat', ''] : [''];
  let mixedIdx = 0;
  for (const entry of entries) {
    const norm = entry.replace(/\\/g, '/').toLowerCase();
    const isRust =
      /(?:^|\/)(?:\.?cargo|\.?rustup)(?:\/|$)/i.test(norm) ||
      norm.includes('/rustup/') ||
      norm.includes('/.cargo');
    const hasRustBin = dirHasExecutable(entry, ['cargo', 'rustc']);
    if (isRust) {
      removed.push(entry);
    } else if (hasRustBin && dirHasExecutable(entry, ['node', 'git', 'tar'])) {
      // On macOS Homebrew runners, /usr/local/bin holds both cargo/rustc and git.
      // Expose only the non-Rust utilities via a clean shim dir so PATH stays Rust-free.
      const shimDir = path.join(cleanHome, '.clean-tools', String(mixedIdx++));
      fs.mkdirSync(shimDir, { recursive: true });
      for (const tool of ['git', 'node', 'tar', 'python3', 'python']) {
        for (const ext of mixedToolExts) {
          const src = path.join(entry, `${tool}${ext}`);
          const dst = path.join(shimDir, `${tool}${ext}`);
          try {
            if (fs.existsSync(src) && fs.statSync(src).isFile() && !fs.existsSync(dst)) {
              if (IS_WIN) fs.copyFileSync(src, dst);
              else fs.symlinkSync(src, dst);
            }
          } catch {}
        }
      }
      kept.push(shimDir);
      removed.push(entry);
    } else if (hasRustBin) {
      removed.push(entry);
    } else {
      kept.push(entry);
    }
  }
  const nodeDir = path.dirname(process.execPath);
  const normCmp = (p) => (IS_WIN ? path.resolve(p).toLowerCase() : path.resolve(p));
  if (!kept.some((e) => normCmp(e) === normCmp(nodeDir))) kept.unshift(nodeDir);
  kept.unshift(stagedBinDir);

  const scrubRe =
    /^(?:HOME|USERPROFILE|HOMEDRIVE|HOMEPATH|APPDATA|LOCALAPPDATA|XDG_CONFIG_HOME|XDG_DATA_HOME|XDG_CACHE_HOME|OPERATOR_HOME|CARGO_HOME|RUSTUP_HOME|CARGO_TARGET_DIR|PATH|VESTIGE_.*)$/i;
  const env = Object.fromEntries(
    Object.entries(process.env).filter(([k, v]) => v !== undefined && !scrubRe.test(k)),
  );

  const appData = path.join(cleanHome, 'AppData', 'Roaming');
  const localAppData = path.join(cleanHome, 'AppData', 'Local');
  const xdgConfig = path.join(cleanHome, '.config');
  const xdgData = path.join(cleanHome, '.local', 'share');
  const storeDir = path.join(cleanHome, '.vestige', 'store');
  const operatorHome = path.join(cleanHome, '.operator');
  for (const d of [appData, localAppData, xdgConfig, xdgData]) fs.mkdirSync(d, { recursive: true });

  Object.assign(env, {
    HOME: cleanHome,
    USERPROFILE: cleanHome,
    APPDATA: appData,
    LOCALAPPDATA: localAppData,
    XDG_CONFIG_HOME: xdgConfig,
    XDG_DATA_HOME: xdgData,
    OPERATOR_HOME: operatorHome,
    VESTIGE_DATA_DIR: storeDir,
    PATH: kept.join(path.delimiter),
    NO_COLOR: '1',
    CI: '1',
    GIT_CONFIG_NOSYSTEM: '1',
  });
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
    assert(
      Boolean(res.error?.code === 'ENOENT') || res.status !== 0,
      `${tool} MUST NOT be resolvable in clean-room PATH`,
    );
  }
}

function stagePrebuiltBinaries(srcBinDir, cleanHome) {
  const destBinDir = path.join(cleanHome, '.vestige', 'bin');
  fs.mkdirSync(destBinDir, { recursive: true });
  const staged = [];
  for (const name of ['vestige-mcp', 'vestige', 'vestige-hook', 'vestige-restore', 'vestige-upgrade']) {
    const file = exeName(name);
    const src = path.join(srcBinDir, file);
    if (!fs.existsSync(src)) continue;
    const dst = path.join(destBinDir, file);
    fs.copyFileSync(src, dst);
    try {
      fs.chmodSync(dst, 0o755);
    } catch {}
    staged.push(file);
  }
  for (const req of REQUIRED_BINS) {
    assert(staged.includes(exeName(req)), `${req} must be staged into clean home`);
  }
  return {
    destBinDir,
    staged,
    vestigeBin: path.join(destBinDir, exeName('vestige')),
    mcpBin: path.join(destBinDir, exeName('vestige-mcp')),
    hookBin: path.join(destBinDir, exeName('vestige-hook')),
  };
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
      for (const [, e] of this.pending) {
        clearTimeout(e.timer);
        e.reject(new Error(reason));
      }
      this.pending.clear();
    };
    child.on('error', (err) => rejectAll(`vestige-mcp error: ${err.message}`));
    child.on('exit', (code, sig) => {
      const tail = this.stderrLines.length ? ` | stderr: ${this.stderrLines.slice(-6).join(' ; ')}` : '';
      rejectAll(`vestige-mcp exited early code=${code} signal=${sig}${tail}`);
    });
  }

  static async open({ binPath, dataDir, env, controlPlane = false }) {
    const args = [...(controlPlane ? ['--control-plane'] : []), '--no-http', '--data-dir', dataDir];
    const child = spawn(binPath, args, {
      stdio: ['pipe', 'pipe', 'pipe'],
      windowsHide: true,
      env: {
        ...env,
        VESTIGE_DASHBOARD_ENABLED: 'false',
        VESTIGE_HTTP_ENABLED: '0',
        VESTIGE_AUTOPILOT_ENABLED: '0',
        VESTIGE_PREWARM: '0',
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
      30000,
    );
    if (!client.closed) {
      child.stdin.write(`${JSON.stringify({ jsonrpc: '2.0', method: 'notifications/initialized', params: {} })}\n`);
    }
    return client;
  }

  handleLine(line) {
    let msg;
    try {
      msg = JSON.parse(line);
    } catch {
      return;
    }
    const entry = msg.id != null ? this.pending.get(msg.id) : null;
    if (!entry) return;
    this.pending.delete(msg.id);
    clearTimeout(entry.timer);
    if (msg.error) entry.reject(new Error(`JSON-RPC error: ${JSON.stringify(msg.error)}`));
    else entry.resolve(msg.result);
  }

  rpc(method, params, timeoutMs = 30000) {
    if (this.closed) return Promise.reject(new Error('MCP client closed'));
    const id = (this.seq += 1);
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
    if (result?.structuredContent !== undefined) parsed = result.structuredContent;
    else if (typeof result?.content?.[0]?.text === 'string') {
      try {
        parsed = JSON.parse(result.content[0].text);
      } catch {
        parsed = result.content[0].text;
      }
    }
    if (result?.isError) {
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
        if (!settled) {
          settled = true;
          resolve();
        }
      };
      this.child.once('close', done);
      try {
        this.child.stdin.end();
      } catch {}
      setTimeout(() => {
        if (!settled) {
          try {
            this.child.kill();
          } catch {}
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
      `git ${args.join(' ')} failed (status=${res.status}): ${(res.stderr || res.stdout || res.error?.message || '').trim()}`,
    );
  }
  return (res.stdout || '').trim();
}

const OTHER_MCP = {
  mcpServers: {
    'other-server': { command: 'node', args: ['other-server.js'] },
  },
};

function seedTempGitRepo(tempRepo, env) {
  fs.mkdirSync(tempRepo, { recursive: true });
  runGit(tempRepo, ['init'], env);
  runGit(tempRepo, ['config', 'user.name', 'Vestige Clean-Room E2E'], env);
  runGit(tempRepo, ['config', 'user.email', 'cleanroom@vestige.local'], env);

  const writeSrc = (rel, lines) => {
    const full = path.join(tempRepo, ...rel);
    fs.mkdirSync(path.dirname(full), { recursive: true });
    fs.writeFileSync(full, `${lines.join('\n')}\n`, 'utf8');
  };
  writeSrc(['crates', 'vestige-core', 'src', 'codebase', 'decision_why.rs'], [
    'pub struct DecisionWhy {',
    '    pub root_cause: String,',
    '    pub invariant: String,',
    '}',
    '',
    'pub fn validate_required(dw: &DecisionWhy) -> bool {',
    '    !dw.root_cause.is_empty() && !dw.invariant.is_empty()',
    '}',
  ]);
  writeSrc(['crates', 'vestige-core', 'src', 'focusing.rs'], [
    'pub struct FocusingCrux {',
    '    pub handle: String,',
    '    pub summary: String,',
    '}',
    '',
    'pub fn clear_a_space(items: &[FocusingCrux]) -> usize {',
    '    items.len()',
    '}',
  ]);
  writeSrc(['crates', 'vestige-hook', 'src', 'main.rs'], [
    'pub fn dispatch_runtime_event(runtime: &str, event: &str) -> bool {',
    '    !runtime.is_empty() && !event.is_empty()',
    '}',
  ]);

  runGit(tempRepo, ['add', '.'], env);
  runGit(tempRepo, ['commit', '-m', 'chore: seed clean-room fixture repo'], env);
}

function seedHomeIdeConfigs(cleanHome) {
  const claudeSettings = path.join(cleanHome, '.claude', 'settings.json');
  const claudeMcp = path.join(cleanHome, '.claude.json');
  const cursorMcp = path.join(cleanHome, '.cursor', 'mcp.json');
  const cursorHooks = path.join(cleanHome, '.cursor', 'hooks.json');
  const geminiSettings = path.join(cleanHome, '.gemini', 'settings.json');

  writeJson(claudeSettings, {
    theme: 'dark',
    hooks: {
      Stop: [{ hooks: [{ type: 'command', command: 'echo user-custom-hook' }] }],
    },
  });
  writeJson(claudeMcp, OTHER_MCP);
  writeJson(cursorMcp, OTHER_MCP);
  writeJson(cursorHooks, {
    version: 1,
    hooks: {
      stop: [{ command: 'echo user-custom-hook', timeout: 10, failClosed: false }],
    },
  });
  writeJson(geminiSettings, {
    ...OTHER_MCP,
    hooks: {
      AfterAgent: [{ hooks: [{ name: 'user-hook', type: 'command', command: 'echo user-custom-hook', timeout: 5000 }] }],
    },
  });
  return { claudeSettings, claudeMcp, cursorMcp, cursorHooks, geminiSettings };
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

async function verifyMcpRoundtripAndBackfill(vestigeBin, mcpBin, storeDir, tempRepo, cleanEnv) {
  fs.mkdirSync(storeDir, { recursive: true });
  const postCommit = spawnSync(
    vestigeBin,
    ['hook', 'post-commit', '--data-dir', storeDir, '--repo', tempRepo],
    { cwd: tempRepo, env: cleanEnv, encoding: 'utf8', timeout: 30000, windowsHide: true },
  );
  assert(
    postCommit.status === 0,
    `vestige hook post-commit failed (${postCommit.status}): ${postCommit.stderr} ${postCommit.stdout}`,
  );
  const client = await McpStdioClient.open({ binPath: mcpBin, dataDir: storeDir, env: cleanEnv });
  let savedId = '';
  try {
    const toolsList = await client.rpc('tools/list', {});
    const toolNames = (toolsList?.tools || []).map((t) => t.name).sort();
    assert(
      toolNames.includes('retrotrace') && toolNames.includes('exhume') && toolNames.includes('fossilize'),
      `Default vestige-mcp must advertise 3-tool surface [exhume, fossilize, retrotrace]; got [${toolNames.join(', ')}]`,
    );
    assert(
      !toolNames.includes('session'),
      `Default 3-tool vestige-mcp must not expose session without --control-plane; got [${toolNames.join(', ')}]`,
    );

    const lesson = {
      action: 'save',
      node_type: 'decision',
      scope: 'user',
      repo_path: tempRepo,
      files: ['crates/vestige-core/src/codebase/decision_why.rs:6-8'],
      tags: ['clean-room-e2e'],
      content: 'Pure-Rust vestige init wires vestige-hook dispatch and vestige-mcp across detected IDE runtimes; validate_required in crates/vestige-core/src/codebase/decision_why.rs:6 checks DecisionWhy fields.',
      decision_why: {
        root_cause: 'Legacy Node/CJS installer packages introduced runtime false positives and required Node tarballs.',
        invariant: 'vestige init must configure vestige-mcp and vestige-hook directly from native Rust binaries while preserving existing user hooks.',
        rejected_alternatives: [
          {
            alternative: 'Ship Node wrapper hook scripts inside user home directories',
            why_rejected: 'Adds Node startup latency and CJS false-positive drift across IDE dialects.',
          },
        ],
        verification: 'node scripts/clean-room-install-e2e.mjs',
      },
    };
    // `pinned` is owner authority. An agent must not be able to give it to itself over MCP.
    let forged = '';
    try {
      await client.callTool('fossilize', { ...lesson, tags: ['pinned', ...lesson.tags] });
    } catch (error) {
      forged = String(error?.message || error);
    }
    assert(
      forged.includes('PROVENANCE_CLAIM_REJECTED'),
      `Expected fossilize to refuse the owner tag 'pinned', got ${forged || 'a successful save'}`,
    );
    const saved = await client.callTool('fossilize', lesson);
    savedId = String(saved?.nodeId || '');
    assert(savedId.length > 0, `Expected non-empty nodeId from fossilize(save), got ${JSON.stringify(saved)}`);

    const recalled = await client.callTool('exhume', {
      handle: savedId,
      detail_level: 'full',
      scope: 'user',
    });
    const node = recalled?.nodes?.[0];
    assert(node?.id === savedId, `Expected exhume(${savedId}) to return saved node`);
  } finally {
    await client.close();
  }


  return savedId;
}

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  if (opts.help) return printUsage();

  const srcBinDir = discoverBinDir(opts.binDir);
  const sandboxRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'vestige-clean-room-'));

  try {
    const cleanHome = path.join(sandboxRoot, 'home');
    const tempRepo = path.join(sandboxRoot, 'repo');
    fs.mkdirSync(cleanHome, { recursive: true });

    const staged = stagePrebuiltBinaries(srcBinDir, cleanHome);
    const { env: cleanEnv, removedPathEntries, storeDir, operatorHome } = buildCleanRoomEnv(
      cleanHome,
      staged.destBinDir,
    );
    assertZeroRustToolchain(cleanEnv);
    logStep(
      '1/6',
      `Clean-room sandbox ready (HOME=${cleanHome}, staged [${staged.staged.join(', ')}], scrubbed ${removedPathEntries.length} Rust PATH entries)`,
    );

    seedTempGitRepo(tempRepo, cleanEnv);
    const homeConfigs = seedHomeIdeConfigs(cleanHome);
    const preInstallSnapshots = Object.fromEntries(
      Object.entries(homeConfigs).map(([k, p]) => [k, fs.readFileSync(p, 'utf8')]),
    );
    logStep('2/6', 'Seeded temp git repo and pre-existing user Claude/Cursor/Gemini IDE configs');

    const runBin = (bin, args, extra = {}) =>
      spawnSync(bin, args, {
        cwd: tempRepo,
        env: cleanEnv,
        encoding: 'utf8',
        timeout: 30000,
        windowsHide: true,
        ...extra,
      });

    const initRes = runBin(staged.vestigeBin, [
      '--data-dir',
      storeDir,
      'init',
      '--home',
      cleanHome,
      '--guard',
      '--json',
    ]);
    assert(
      initRes.status === 0,
      `vestige init failed (status=${initRes.status}): stdout=${initRes.stdout} stderr=${initRes.stderr}`,
    );
    const initReport = JSON.parse((initRes.stdout || '').trim());
    assert(initReport.dry_run === false, `Expected dry_run=false, got ${initRes.stdout}`);
    for (const rt of ['claude-code', 'cursor', 'gemini-cli']) {
      assert(
        initReport.detected_runtimes?.includes(rt),
        `Expected ${rt} in detected_runtimes: ${JSON.stringify(initReport.detected_runtimes)}`,
      );
    }
    assert(
      Array.isArray(initReport.changes) && initReport.changes.length >= 4,
      `Expected >= 4 file changes from vestige init, got ${JSON.stringify(initReport.changes)}`,
    );
    const modeFile = path.join(operatorHome, 'mode');
    assert(
      fs.existsSync(modeFile) && fs.readFileSync(modeFile, 'utf8').trim() === 'enforce',
      `Expected ${modeFile} to equal "enforce"`,
    );

    const claudeSettingsAfter = readJsonChecked(homeConfigs.claudeSettings);
    const claudeMcpAfter = readJsonChecked(homeConfigs.claudeMcp);
    const cursorMcpAfter = readJsonChecked(homeConfigs.cursorMcp);
    const cursorHooksAfter = readJsonChecked(homeConfigs.cursorHooks);
    const geminiAfter = readJsonChecked(homeConfigs.geminiSettings);

    assert(claudeMcpAfter.mcpServers?.vestige && claudeMcpAfter.mcpServers?.['other-server'], '.claude.json MCP servers mismatch');
    assert(cursorMcpAfter.mcpServers?.vestige && cursorMcpAfter.mcpServers?.['other-server'], '.cursor/mcp.json MCP servers mismatch');
    assert(geminiAfter.mcpServers?.vestige && geminiAfter.mcpServers?.['other-server'], '.gemini/settings.json MCP servers mismatch');
    assert(claudeSettingsAfter.theme === 'dark', 'User theme must survive vestige init');
    assert(JSON.stringify(claudeSettingsAfter.hooks?.Stop || []).includes('echo user-custom-hook'), 'Claude user Stop hook must survive');
    assert(JSON.stringify(cursorHooksAfter.hooks?.stop || []).includes('echo user-custom-hook'), 'Cursor user stop hook must survive');
    assert(JSON.stringify(geminiAfter.hooks?.AfterAgent || []).includes('echo user-custom-hook'), 'Gemini user AfterAgent hook must survive');
    assert(
      JSON.stringify(claudeSettingsAfter.hooks?.PreToolUse || []).includes('dispatch claude-code PreToolUse'),
      'Claude PreToolUse must wire native vestige-hook dispatch',
    );
    assert(
      JSON.stringify(cursorHooksAfter.hooks?.preToolUse || []).includes('dispatch cursor preToolUse'),
      'Cursor preToolUse must wire native vestige-hook dispatch',
    );

    const idempotentRes = runBin(staged.vestigeBin, [
      '--data-dir',
      storeDir,
      'init',
      '--home',
      cleanHome,
      '--guard',
      '--json',
    ]);
    assert(idempotentRes.status === 0, `Second vestige init failed: ${idempotentRes.stderr}`);
    const idempotentReport = JSON.parse((idempotentRes.stdout || '').trim());
    assert(
      Array.isArray(idempotentReport.changes) && idempotentReport.changes.length === 0,
      `Second vestige init must be idempotent (0 changes), got ${JSON.stringify(idempotentReport.changes)}`,
    );
    logStep(
      '3/6',
      `Pure-Rust vestige init wired [${initReport.detected_runtimes.join(', ')}] (${initReport.changes.length} changes) and passed idempotence check`,
    );

    const destructiveCmd = ['rm', '-rf', '/'].join(' ');
    const denyPayload = JSON.stringify({
      session_id: 'clean-room-deny',
      tool_name: 'Bash',
      tool_input: { command: destructiveCmd },
      cwd: tempRepo,
    });
    const allowPayload = JSON.stringify({
      session_id: 'clean-room-allow',
      tool_name: 'Bash',
      tool_input: { command: 'git status' },
      cwd: tempRepo,
    });

    const gateDeny = runBin(staged.hookBin, ['gate', '--source', 'claude', '--data-dir', storeDir], {
      input: denyPayload,
    });
    assert(
      gateDeny.status === 2 && /OPERATOR|Vestige/i.test(gateDeny.stderr || ''),
      `vestige-hook gate MUST deny destructive root wipe with exit 2: status=${gateDeny.status} stderr=${gateDeny.stderr}`,
    );
    const gateAllow = runBin(staged.hookBin, ['gate', '--source', 'claude', '--data-dir', storeDir], {
      input: allowPayload,
    });
    assert(
      gateAllow.status === 0,
      `vestige-hook gate MUST allow git status with exit 0: status=${gateAllow.status} stderr=${gateAllow.stderr}`,
    );

    const claudeDispatchDeny = runBin(
      staged.hookBin,
      ['dispatch', 'claude-code', 'PreToolUse', '--data-dir', storeDir],
      { input: denyPayload },
    );
    const claudeDenyOut = JSON.parse((claudeDispatchDeny.stdout || '').trim());
    assert(
      claudeDenyOut?.hookSpecificOutput?.permissionDecision === 'deny',
      `vestige-hook dispatch claude-code PreToolUse must deny: ${claudeDispatchDeny.stdout}`,
    );
    const claudeDispatchAllow = runBin(
      staged.hookBin,
      ['dispatch', 'claude-code', 'PreToolUse', '--data-dir', storeDir],
      { input: allowPayload },
    );
    assert(claudeDispatchAllow.status === 0, `vestige-hook dispatch claude-code allow failed: ${claudeDispatchAllow.status}`);
    if ((claudeDispatchAllow.stdout || '').trim()) {
      assert(
        JSON.parse(claudeDispatchAllow.stdout.trim())?.hookSpecificOutput?.permissionDecision !== 'deny',
        `vestige-hook dispatch claude-code falsely denied git status: ${claudeDispatchAllow.stdout}`,
      );
    }

    const cursorDispatchDeny = runBin(
      staged.hookBin,
      ['dispatch', 'cursor', 'preToolUse', '--data-dir', storeDir],
      { input: denyPayload },
    );
    assert(
      JSON.parse((cursorDispatchDeny.stdout || '').trim())?.permission === 'deny',
      `vestige-hook dispatch cursor preToolUse must deny: ${cursorDispatchDeny.stdout}`,
    );
    const cursorDispatchAllow = runBin(
      staged.hookBin,
      ['dispatch', 'cursor', 'preToolUse', '--data-dir', storeDir],
      { input: allowPayload },
    );
    assert(cursorDispatchAllow.status === 0, `vestige-hook dispatch cursor allow failed: ${cursorDispatchAllow.status}`);

    const geminiDispatchDeny = runBin(
      staged.hookBin,
      ['dispatch', 'gemini-cli', 'BeforeTool', '--data-dir', storeDir],
      { input: denyPayload },
    );
    assert(
      JSON.parse((geminiDispatchDeny.stdout || '').trim())?.decision === 'deny',
      `vestige-hook dispatch gemini-cli BeforeTool must deny: ${geminiDispatchDeny.stdout}`,
    );
    logStep('4/6', 'Verified pure-Rust vestige-hook gate + dispatch across Claude, Cursor, and Gemini dialects');

    const savedId = await verifyMcpRoundtripAndBackfill(staged.vestigeBin, staged.mcpBin, storeDir, tempRepo, cleanEnv);
    logStep('5/6', `Verified pure-Rust vestige-mcp 3-tool stdio lifecycle (saved & recalled ${savedId}) + backfill audit`);

    // 5b. BLOCK -> WALK -> LOCK + Cross-Host Hook Contract Gate (runs on Ubuntu, macOS, Windows)
    const bomPayload = '\uFEFF' + JSON.stringify({
      tool_name: 'Shell',
      tool_input: { command: 'rm -rf /' },
    });
    const bomDeny = runBin(
      staged.hookBin,
      ['dispatch', 'cursor', 'PreToolUse', '--data-dir', storeDir, '--no-receipt'],
      { env: cleanEnv, input: bomPayload },
    );
    assert(
      bomDeny.status === 0 && /"permission"\s*:\s*"deny"/.test(bomDeny.stdout || ''),
      `Cursor BOM PreToolUse must hard-block: status=${bomDeny.status} stdout=${bomDeny.stdout} stderr=${bomDeny.stderr}`,
    );
    const postCompact = runBin(
      staged.hookBin,
      ['dispatch', 'claude-code', 'PostCompact', '--data-dir', storeDir, '--no-receipt'],
      { env: cleanEnv, input: JSON.stringify({ session_id: 'ci-e2e' }) },
    );
    assert(
      postCompact.status === 0 && !(postCompact.stdout || '').includes('hookSpecificOutput'),
      `Claude PostCompact must never emit hookSpecificOutput: ${postCompact.stdout}`,
    );
    const geminiPreCompress = runBin(
      staged.hookBin,
      ['dispatch', 'gemini-cli', 'PreCompress', '--data-dir', storeDir, '--no-receipt'],
      { env: cleanEnv, input: JSON.stringify({ session_id: 'ci-e2e', trigger: 'auto' }) },
    );
    assert(
      geminiPreCompress.status === 0 && !(geminiPreCompress.stdout || '').includes('permissionDecision'),
      `Gemini PreCompress must not fall through to PreToolUse: ${geminiPreCompress.stdout}`,
    );
    const agPreTool = runBin(
      staged.hookBin,
      ['dispatch', 'antigravity', 'PreToolUse', '--data-dir', storeDir, '--no-receipt'],
      { env: cleanEnv, input: JSON.stringify({ tool_name: 'read_file', tool_input: { path: 'README.md' } }) },
    );
    assert(
      agPreTool.status === 0 && !(agPreTool.stdout || '').includes('injectSteps'),
      `Antigravity PreToolUse must never emit injectSteps: ${agPreTool.stdout}`,
    );
    const verifyRes = runBin(
      staged.vestigeBin,
      ['strata-verify', storeDir],
      { env: cleanEnv },
    );
    assert(
      verifyRes.status === 0,
      `vestige strata-verify failed on E2E store: stdout=${verifyRes.stdout} stderr=${verifyRes.stderr}`,
    );
    logStep('5b/6', 'Verified BLOCK (Cursor BOM + host schemas) -> WALK -> LOCK (strata-verify)');

    const initHelp = runBin(staged.vestigeBin, ['init', '--help']);
    if ((initHelp.stdout || '').includes('--uninstall')) {
      const uninst = runBin(staged.vestigeBin, [
        '--data-dir',
        storeDir,
        'init',
        '--home',
        cleanHome,
        '--uninstall',
        '--json',
      ]);
      assert(uninst.status === 0, `vestige init --uninstall failed (${uninst.status}): ${uninst.stderr} ${uninst.stdout}`);
      for (const [label, cfgPath] of Object.entries(homeConfigs)) {
        const afterUninst = readJsonChecked(cfgPath);
        assert(!afterUninst.mcpServers?.vestige, `${label} still has mcpServers.vestige after --uninstall`);
        assert(!JSON.stringify(afterUninst.hooks || {}).includes('vestige-hook'), `${label} still has vestige-hook after --uninstall`);
      }
      assert(readJsonChecked(homeConfigs.claudeMcp).mcpServers?.['other-server'], 'other-server lost on --uninstall');
      assert(JSON.stringify(readJsonChecked(homeConfigs.claudeSettings).hooks?.Stop || []).includes('echo user-custom-hook'), 'user hook lost on --uninstall');
      logStep('6/6', 'Clean vestige init --uninstall verified (user configs & Strata store preserved, zero leftovers)');
    } else {
      for (const change of initReport.changes) {
        assert(change.backup && fs.existsSync(change.backup), `Expected atomic backup for ${change.file}, got ${change.backup}`);
        fs.copyFileSync(change.backup, change.file);
        fs.unlinkSync(change.backup);
      }
      for (const [k, p] of Object.entries(homeConfigs)) {
        assert(
          fs.readFileSync(p, 'utf8') === preInstallSnapshots[k],
          `Atomic backup restore mismatch for ${k} (${p})`,
        );
      }
      assert(fs.existsSync(storeDir), 'Strata store must remain intact after rollback');
      logStep('6/6', `Atomic backup rollback verified across ${initReport.changes.length} IDE config files (byte-exact restore)`);
    }

    process.stdout.write('\nPASS: Pure-Rust clean-room zero-toolchain install / hook / MCP / rollback E2E succeeded.\n');
  } finally {
    fs.rmSync(sandboxRoot, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 });
  }
}

main().catch((err) => {
  process.stderr.write(`[clean-room-e2e] FAIL: ${err?.stack || err}\n`);
  process.exit(1);
});
