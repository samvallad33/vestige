#!/usr/bin/env node
// Strict Node test runner that prevents silent skips in CI.
// Usage:
//   node scripts/ci-node-test.mjs [--require-no-skips] [--allow-skip-pattern <regex>] <test-files...>

import path from 'node:path';
import { run } from 'node:test';
import { spec } from 'node:test/reporters';

function parseArgs(argv) {
  let requireNoSkips = false;
  const allowSkipPatterns = [];
  const files = [];
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === '--require-no-skips') {
      requireNoSkips = true;
    } else if (arg === '--allow-skip-pattern' && i + 1 < argv.length) {
      allowSkipPatterns.push(new RegExp(argv[i + 1]));
      i += 1;
    } else if (!arg.startsWith('--')) {
      files.push(path.resolve(arg));
    }
  }
  return { requireNoSkips, allowSkipPatterns, files };
}

async function main() {
  const { requireNoSkips, allowSkipPatterns, files } = parseArgs(process.argv.slice(2));
  if (files.length === 0) {
    process.stderr.write('Usage: node scripts/ci-node-test.mjs [--require-no-skips] [--allow-skip-pattern <regex>] <files...>\n');
    process.exit(2);
  }

  let passed = 0;
  let failed = 0;
  const unexpectedSkips = [];
  const allowedSkips = [];

  const stream = run({ files, concurrency: false });
  stream.on('test:pass', (ev) => {
    if (ev.skip !== undefined && ev.skip !== false) {
      const name = String(ev.name || '');
      const allowed = allowSkipPatterns.some((re) => re.test(name));
      if (allowed) {
        allowedSkips.push({ name, reason: String(ev.skip) });
      } else {
        unexpectedSkips.push({ name, reason: String(ev.skip) });
      }
      return;
    }
    passed += 1;
  });
  stream.on('test:fail', () => {
    failed += 1;
  });

  const reporter = stream.compose(new spec());
  reporter.pipe(process.stdout);

  await new Promise((resolve, reject) => {
    reporter.on('end', resolve);
    reporter.on('error', reject);
  });

  process.stdout.write(
    `\n[ci-node-test] passed=${passed} failed=${failed} allowed_skips=${allowedSkips.length} unexpected_skips=${unexpectedSkips.length}\n`
  );
  if (unexpectedSkips.length > 0) {
    for (const s of unexpectedSkips) {
      process.stderr.write(`[ci-node-test] UNEXPECTED SKIP: ${s.name} (reason: ${s.reason})\n`);
    }
  }
  if (failed > 0 || passed === 0) {
    process.exit(1);
  }
  if (requireNoSkips && unexpectedSkips.length > 0) {
    process.stderr.write('[ci-node-test] FAILING CI because --require-no-skips caught skipped tests.\n');
    process.exit(1);
  }
}

main().catch((err) => {
  process.stderr.write(`[ci-node-test] fatal: ${err && err.stack ? err.stack : err}\n`);
  process.exit(1);
});
