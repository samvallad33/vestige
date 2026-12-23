#!/usr/bin/env node

const https = require('https');
const fs = require('fs');
const path = require('path');
const os = require('os');
const crypto = require('crypto');
const { execFileSync } = require('child_process');

const VERSION = require('../package.json').version;
const PLATFORM = os.platform();
const ARCH = os.arch();
const TARGETS = {
  'darwin-arm64': 'aarch64-apple-darwin',
  'darwin-x64': 'x86_64-apple-darwin',
  'linux-x64': 'x86_64-unknown-linux-gnu',
  'linux-arm64': 'aarch64-unknown-linux-gnu',
  'win32-x64': 'x86_64-pc-windows-msvc',
};
const target = TARGETS[`${PLATFORM}-${ARCH}`];
if (!target) {
  console.error(`Unsupported platform: ${PLATFORM}-${ARCH}\nSupported: macOS x64/arm64, Linux x64/arm64, Windows x64`);
  process.exit(1);
}

const isWindows = PLATFORM === 'win32';
const BINARIES = ['vestige-mcp', 'vestige', 'vestige-hook', 'vestige-restore', 'vestige-upgrade'];
const archiveName = `vestige-mcp-${target}.${isWindows ? 'zip' : 'tar.gz'}`;
const downloadUrl = `https://github.com/samvallad33/vestige/releases/download/v${VERSION}/${archiveName}`;
const targetDir = path.join(__dirname, '..', 'bin');
const archivePath = path.join(targetDir, archiveName);
const checksumPath = `${archivePath}.sha256`;
const allowedMembers = new Set([
  ...BINARIES.map((n) => (isWindows ? `${n}.exe` : n)),
  'INSTALL-INTEL-MAC.md',
]);

const pkgRoot = path.resolve(__dirname, '..');
const isWorkspace =
  path.basename(pkgRoot) === 'vestige-mcp-npm' &&
  path.basename(path.dirname(pkgRoot)) === 'packages' &&
  fs.existsSync(path.join(pkgRoot, '..', '..', 'pnpm-workspace.yaml'));

if (process.env.VESTIGE_SKIP_BINARY_DOWNLOAD === '1' || isWorkspace) {
  console.log('Skipping Vestige binary download in local workspace checkout.');
  process.exit(0);
}

fs.mkdirSync(targetDir, { recursive: true });
const psQuote = (v) => `'${String(v).replace(/'/g, "''")}'`;

function download(url, dest) {
  return new Promise((resolve, reject) => {
    const file = fs.createWriteStream(dest);
    const fail = (err) => { file.close(() => { fs.unlink(dest, (uErr) => { if (uErr && uErr.code !== 'ENOENT') console.error(`Cleanup failed for ${dest}: ${uErr.message}`); }); reject(err); }); };
    const req = (u) => {
      https.get(u, (res) => {
        if (res.statusCode === 301 || res.statusCode === 302) {
          res.resume();
          return res.headers.location ? req(res.headers.location) : fail(new Error('Redirect without location header'));
        }
        if (res.statusCode !== 200) {
          res.resume();
          return fail(new Error(`Download failed: HTTP ${res.statusCode}`));
        }
        res.pipe(file);
        file.on('error', fail);
        file.on('finish', () => { file.close((closeErr) => closeErr ? fail(closeErr) : resolve()); });
      }).on('error', fail);
    };
    req(url);
  });
}

function validateAndExtract(archPath, destDir) {
  const rawList = isWindows
    ? execFileSync('powershell', ['-NoProfile', '-Command', `Add-Type -AssemblyName System.IO.Compression.FileSystem; $z = [System.IO.Compression.ZipFile]::OpenRead(${psQuote(archPath)}); try { $z.Entries | ForEach-Object { $_.FullName } } finally { $z.Dispose() }`], { encoding: 'utf8' })
    : execFileSync('tar', ['-tzf', archPath], { encoding: 'utf8' });

  for (const entry of rawList.split(/\r?\n/).map((e) => e.trim()).filter(Boolean)) {
    const norm = entry.replace(/\\/g, '/').replace(/^\.\//, '');
    if (!norm || norm.startsWith('/') || /^[A-Za-z]:/.test(norm) || norm.split('/').some((p) => !p || p === '..')) {
      throw new Error(`Unsafe archive entry: ${entry}`);
    }
    if (!allowedMembers.has(norm)) throw new Error(`Unexpected archive entry: ${entry}`);
  }

  if (isWindows) {
    execFileSync('powershell', ['-NoProfile', '-Command', `Expand-Archive -LiteralPath ${psQuote(archPath)} -DestinationPath ${psQuote(destDir)} -Force`], { stdio: 'inherit' });
  } else {
    execFileSync('tar', ['-xzf', archPath, '-C', destDir], { stdio: 'inherit' });
  }
}

function verifyChecksum(archPath, sumPath) {
  const expected = fs.readFileSync(sumPath, 'utf8').trim().split(/\s+/)[0]?.toLowerCase();
  if (!expected || !/^[a-f0-9]{64}$/.test(expected)) throw new Error(`Invalid checksum file for ${archiveName}`);
  const actual = crypto.createHash('sha256').update(fs.readFileSync(archPath)).digest('hex');
  if (actual !== expected) throw new Error(`Checksum mismatch for ${archiveName}`);
}

(async () => {
  try {
    console.log(`Installing Vestige MCP v${VERSION} for ${target} from ${downloadUrl}...`);
    await download(downloadUrl, archivePath);
    await download(`${downloadUrl}.sha256`, checksumPath);
    verifyChecksum(archivePath, checksumPath);
    validateAndExtract(archivePath, targetDir);
    fs.unlinkSync(archivePath);
    fs.unlinkSync(checksumPath);
    if (!isWindows) {
      for (const bin of BINARIES) {
        const p = path.join(targetDir, bin);
        if (fs.existsSync(p)) fs.chmodSync(p, 0o755);
      }
    }
    for (const bin of BINARIES) {
      const binFile = path.join(targetDir, isWindows ? `${bin}.exe` : bin);
      if (!fs.existsSync(binFile)) {
        throw new Error(`Expected binary missing after extraction: ${binFile}`);
      }
    }
    const mcpBinary = path.join(targetDir, isWindows ? 'vestige-mcp.exe' : 'vestige-mcp');
    console.log(`Vestige MCP installed successfully at ${mcpBinary}`);
  } catch (err) {
    console.error(`Installation failed: ${err.message}\nManual download: ${downloadUrl} -> ${targetDir}`);
    process.exit(1);
  }
})();
