'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');

const bridge = require('../hooks/agy-bridge.cjs');

test('resolveAllDataDirs merges primary, extraDataDirs, stores.json, and repo-local Strata stores while deduping and skipping missing paths', () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'agy-ms-disc-'));
  try {
    const primary = path.join(tmp, 'primary-store');
    const extra = path.join(tmp, 'stara-strata-store');
    const regStore = path.join(tmp, 'bounty-store');
    const missing = path.join(tmp, 'does-not-exist');
    const repoRoot = path.join(tmp, 'my-repo');
    const repoLocal = path.join(repoRoot, '.vestige', 'store');

    fs.mkdirSync(primary, { recursive: true });
    fs.mkdirSync(extra, { recursive: true });
    fs.mkdirSync(regStore, { recursive: true });
    fs.mkdirSync(path.join(repoLocal, 'log'), { recursive: true });
    fs.mkdirSync(path.join(repoRoot, '.git'), { recursive: true });

    const registryFile = path.join(tmp, 'stores.json');
    fs.writeFileSync(
      registryFile,
      JSON.stringify({
        version: 1,
        stores: [
          { path: regStore, name: 'bounty-store', repoPath: path.join(tmp, 'bounty-repo') },
          extra, // duplicate of extraDataDirs should dedupe cleanly
          missing, // missing dir should be skipped
        ],
      }),
      'utf8'
    );

    const cfg = {
      dataDir: primary,
      extraDataDirs: [extra, missing],
      storesRegistry: registryFile,
    };

    const resolved = bridge.resolveAllDataDirs(cfg, repoRoot);
    assert.equal(resolved.length, 4);
    assert.equal(resolved[0].isPrimary, true);
    assert.equal(bridge.normalizeStoreKey(resolved[0].dir), bridge.normalizeStoreKey(primary));
    assert.deepEqual(
      resolved.map((s) => s.name),
      ['primary-store', 'stara-strata-store', 'bounty-store', 'my-repo']
    );
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test('resolveWriteStoreDir keeps writes strictly isolated to the owning repo store or primary fallback', () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'agy-ms-write-'));
  try {
    const primary = path.join(tmp, 'default-store');
    const staraStore = path.join(tmp, 'stara-strata-store');
    const staraRepo = path.join(tmp, 'repos', 'stara');
    const staraSubdir = path.join(staraRepo, 'app', 'src');
    const localRepo = path.join(tmp, 'repos', 'local-proj');
    const localStore = path.join(localRepo, '.vestige', 'store');
    const unrelatedDir = path.join(tmp, 'repos', 'other');

    fs.mkdirSync(primary, { recursive: true });
    fs.mkdirSync(staraStore, { recursive: true });
    fs.mkdirSync(staraSubdir, { recursive: true });
    fs.mkdirSync(path.join(localStore, 'log'), { recursive: true });
    fs.mkdirSync(path.join(localRepo, '.git'), { recursive: true });
    fs.mkdirSync(unrelatedDir, { recursive: true });

    const registryFile = path.join(tmp, 'stores.json');
    fs.writeFileSync(
      registryFile,
      JSON.stringify({
        version: 1,
        stores: [{ path: staraStore, name: 'stara-strata-store', repoPath: staraRepo }],
      }),
      'utf8'
    );

    const cfg = { dataDir: primary, extraDataDirs: [], storesRegistry: registryFile };

    // Nested subdir inside staraRepo routes writes strictly to stara-strata-store
    assert.equal(
      bridge.normalizeStoreKey(bridge.resolveWriteStoreDir(cfg, staraSubdir)),
      bridge.normalizeStoreKey(staraStore)
    );
    // Repo with local .vestige/store routes writes strictly to its repo-local store
    assert.equal(
      bridge.normalizeStoreKey(bridge.resolveWriteStoreDir(cfg, localRepo)),
      bridge.normalizeStoreKey(localStore)
    );
    // Unrelated repo falls back strictly to primary store
    assert.equal(
      bridge.normalizeStoreKey(bridge.resolveWriteStoreDir(cfg, unrelatedDir)),
      bridge.normalizeStoreKey(primary)
    );
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test('binaryArgsForStore replaces or appends --data-dir cleanly', () => {
  assert.deepEqual(
    bridge.binaryArgsForStore(['--data-dir', '/old/store', '--flag'], '/new/store'),
    ['--data-dir', '/new/store', '--flag']
  );
  assert.deepEqual(
    bridge.binaryArgsForStore(['--data-dir=/old/store'], '/new/store'),
    ['--data-dir', '/new/store']
  );
  assert.deepEqual(
    bridge.binaryArgsForStore(['--flag'], '/new/store'),
    ['--flag', '--data-dir', '/new/store']
  );
});

test('tagAndDedupeStoreLines tags every hit with [store-name] and dedupes by (store, nodeId) without collapsing across stores', () => {
  const merged = bridge.tagAndDedupeStoreLines([
    {
      storeName: 'stara-strata-store',
      isPrimary: false,
      text: [
        '- mem-000000000000aaaa: Never ship WebGPU black background',
        '- mem-000000000000aaaa: Duplicate of same node in same store',
        '- mem-000000000000bbbb: Pin Stara companion tone',
      ].join('\n'),
    },
    {
      storeName: 'bounty-store',
      isPrimary: false,
      text: [
        '- mem-000000000000aaaa: Same nodeId in a DIFFERENT store must survive',
      ].join('\n'),
    },
  ]);

  const lines = merged.split('\n');
  assert.equal(lines.length, 3);
  assert.match(lines[0], /^- \[stara-strata-store\] mem-000000000000aaaa:/);
  assert.match(lines[1], /^- \[stara-strata-store\] mem-000000000000bbbb:/);
  assert.match(lines[2], /^- \[bounty-store\] mem-000000000000aaaa:/);
});

test('fanOutStoresRead queries secondary stores in parallel, tags hits, and survives a failing store cleanly', async () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'agy-ms-fanout-'));
  try {
    const primary = path.join(tmp, 'default-store');
    const stara = path.join(tmp, 'stara-strata-store');
    const broken = path.join(tmp, 'broken-store');
    const hooksDir = path.join(tmp, 'hooks');
    fs.mkdirSync(primary, { recursive: true });
    fs.mkdirSync(stara, { recursive: true });
    fs.mkdirSync(broken, { recursive: true });
    fs.mkdirSync(hooksDir, { recursive: true });

    // Minimal mock memory.cjs implementing rpc() to verify real parallel fan-out + error isolation
    fs.writeFileSync(
      path.join(hooksDir, 'memory.cjs'),
      `'use strict';
module.exports = {
  rpc(binary, args) {
    const idx = args.indexOf('--data-dir');
    const dir = idx >= 0 ? args[idx + 1] : '';
    return {
      async ready() {
        if (dir.includes('broken-store')) throw new Error('simulated timeout');
      },
      async tool(name, params) {
        if (dir.includes('stara-strata-store')) {
          return {
            memories: [
              { id: 'mem-000000000000c0de', text: 'Stara rule: always keep translucent 3D arboretum' }
            ]
          };
        }
        return { memories: [] };
      },
      close() {}
    };
  }
};
`,
      'utf8'
    );

    const cfg = {
      dataDir: primary,
      extraDataDirs: [stara, broken],
      storesRegistry: path.join(tmp, 'missing-registry.json'),
      extraStoreTimeoutMs: 1000,
      hooksDir,
      memCfg: { binary: 'mock-vestige-mcp', binaryArgs: ['--data-dir', primary] },
    };

    const out = await bridge.fanOutStoresRead(cfg, 'prompt', {
      prompt: 'arboretum background',
      cwd: tmp,
      session_id: 'test-sess',
    });

    assert.match(out, /\[stara-strata-store\] mem-000000000000c0de:/);
    assert.doesNotMatch(out, /broken-store/);
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});
