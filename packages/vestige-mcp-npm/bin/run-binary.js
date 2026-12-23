const { spawn, spawnSync } = require('child_process');
const fs = require('fs');
const os = require('os');
const path = require('path');

function platformPackageName() {
  const key = `${os.platform()}-${os.arch()}`;
  return {
    'darwin-arm64': '@vestige/mcp-darwin-arm64',
    'darwin-x64': '@vestige/mcp-darwin-x64',
    'linux-arm64': '@vestige/mcp-linux-arm64',
    'linux-x64': '@vestige/mcp-linux-x64',
    'win32-x64': '@vestige/mcp-win32-x64',
  }[key] || null;
}

function resolveFromPlatformPackage(name) {
  const pkg = platformPackageName();
  if (!pkg) return null;
  try {
    const base = path.dirname(require.resolve(`${pkg}/package.json`));
    for (const suffix of ['bin', '.']) {
      const candidate = path.join(base, suffix, name);
      if (fs.existsSync(candidate)) return candidate;
    }
  } catch (err) {
    if (err && err.code !== 'MODULE_NOT_FOUND') {
      console.error(`vestige-mcp-server: failed resolving ${pkg}: ${err.message}`);
    }
  }
  return null;
}

function installBinary() {
  const result = spawnSync(process.execPath, [path.join(__dirname, '..', 'scripts', 'postinstall.js')], { encoding: 'utf8' });
  if (result.stdout) process.stderr.write(result.stdout);
  if (result.stderr) process.stderr.write(result.stderr);
  if (result.error) throw new Error(`Failed to install Vestige binary: ${result.error.message}`);
  if (result.status !== 0) throw new Error(`Vestige binary installation exited with status ${result.status}`);
}

function ensureExecutable(binaryPath) {
  if (os.platform() === 'win32') return;
  try {
    const mode = fs.statSync(binaryPath).mode;
    if ((mode & 0o111) === 0) {
      fs.chmodSync(binaryPath, 0o755);
    }
  } catch (err) {
    console.error(`vestige-mcp-server: failed to ensure executable bit on ${binaryPath}: ${err.message}`);
  }
}

function readExpectedVersion() {
  try {
    const pkg = JSON.parse(fs.readFileSync(path.join(__dirname, '..', 'package.json'), 'utf8'));
    return pkg.version || null;
  } catch {
    return null;
  }
}

function binaryMatchesVersion(binaryPath, expectedVersion) {
  if (!expectedVersion || !fs.existsSync(binaryPath)) return false;
  try {
    const res = spawnSync(binaryPath, ['--version'], { encoding: 'utf8', timeout: 2000 });
    if (res.status !== 0) return false;
    const out = `${res.stdout || ''}${res.stderr || ''}`;
    return out.includes(expectedVersion);
  } catch {
    return false;
  }
}

function runBinary(name, displayName, args) {
  const binaryName = os.platform() === 'win32' ? `${name}.exe` : name;
  const localCandidate = path.join(__dirname, binaryName);
  const pkgCandidate = resolveFromPlatformPackage(binaryName);
  const expectedVersion = readExpectedVersion();
  let binaryPath = null;
  if (localCandidate && fs.existsSync(localCandidate)) {
    if (!pkgCandidate || binaryMatchesVersion(localCandidate, expectedVersion)) {
      binaryPath = localCandidate;
    } else {
      console.error(`vestige-mcp-server: ignoring stale local ${localCandidate}; using platform package binary ${pkgCandidate}`);
      binaryPath = pkgCandidate;
    }
  } else if (pkgCandidate && fs.existsSync(pkgCandidate)) {
    binaryPath = pkgCandidate;
  }

  if (!binaryPath) {
    try { installBinary(); } catch (err) { console.error(`Error: ${err.message}`); process.exit(1); }
    binaryPath = path.join(__dirname, binaryName);
  }
  if (!fs.existsSync(binaryPath)) {
    console.error(`Error: ${displayName} binary not found.\nExpected at: ${binaryPath}\n\nTry reinstalling: npm install -g vestige-mcp-server`);
    process.exit(1);
  }

  ensureExecutable(binaryPath);

  const child = spawn(binaryPath, args, { stdio: 'inherit' });
  child.on('error', (err) => { console.error(`Failed to start ${displayName}:`, err.message); process.exit(1); });
  child.on('exit', (code, signal) => {
    if (signal) {
      console.error(`${displayName} terminated by signal ${signal}`);
      process.exit(1);
    }
    process.exit(code ?? 1);
  });
}

module.exports = { ensureExecutable, runBinary };
