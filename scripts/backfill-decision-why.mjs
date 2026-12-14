#!/usr/bin/env node
// Vestige v7.2.1 Decision-Why & AST Symbol Backfill CLI.
//
// Dry-run by default: audits active pinned/decision records lacking structured
// [DECISION-WHY] rationale, checks AST symbol coverage via dry-run repo ingest,
// and prints the exact upgrade manifest without mutating Strata.
//
// Pass --apply to ingest repo commit/AST symbol handles, idempotently anchor
// the 5 core v7.2.1 subsystem Decision-Why records, supersede matching legacy
// summary-only records via curate without erasing history, and run post-backfill
// causal_walk fence and walk readiness gates.

import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const SCRIPT_DIR = path.dirname(fileURLToPath(import.meta.url));
const DECISION_WHY_HEADER = '[DECISION-WHY]';
const HAS_DECISION_WHY_TAG = 'has:decision-why';
const BACKFILL_KEY_PREFIX = 'backfill-key:';

const MACHINE_TAGS = new Set([
  'commit-receipt',
  'commit-receipt-auto',
  'git-commit',
  'reflex-compaction',
  'operator-stop',
]);

const CORE_SUBSYSTEMS = [
  {
    slug: 'v720-decision-why-op-rejected-alt',
    title: 'Issue #874 Decision-Why Schema and OP-REJECTED-ALT Counterfactual Guard',
    extraTags: ['issue-874', 'op-rejected-alt'],
    anchors: [
      { path: 'crates/vestige-core/src/codebase/decision_why.rs', ranges: [[13, 445]] },
      { path: 'crates/vestige-mcp/src/tools/remember_unified.rs', ranges: [[242, 338], [911, 947]] },
      { path: 'crates/vestige-mcp/src/tools/reflex/enforce.rs', ranges: [[1921, 1935], [2718, 2761]] },
      { path: 'crates/vestige-mcp/src/native_gate.rs', ranges: [[1603, 1728]] },
    ],
    summary:
      'Structured Decision-Why completeness gate and offline counterfactual OP-REJECTED-ALT guard across Vestige core, MCP remember writes, Reflex PreToolUse, and native_gate.',
    decision_why: {
      root_cause:
        'Summary-only engineering decisions dropped rejected alternatives and failure reasons at write time and during 240-char hook sanitization, allowing agents to re-introduce previously failed mechanisms.',
      invariant:
        'Every engineering decision or pattern write must pass DecisionWhy::validate_required with root_cause, invariant, reason-paired rejected_alternatives, and verification, emit has:decision-why and rejected-alt:<token> tags, and enforce pre-edit OP-REJECTED-ALT checks across Reflex and native_gate.',
      rejected_alternatives: [
        {
          alternative: 'Allow summary-only writes with `detail_level: "summary"` truncation or optional `decision_why`',
          why_rejected:
            'Drops counterfactual failure rationale before PreToolUse and allows agents to repeat reverted bugs.',
        },
        {
          alternative: 'Raw substring matching without `contains_ident_bounded` inside `check_counterfactual_violation`',
          why_rejected:
            'Triggers false-positive OP-REJECTED-ALT denials when a rejected identifier appears inside an unrelated symbol name.',
        },
      ],
      verification:
        'cargo test -p vestige-core decision_why && cargo test -p vestige-mcp remember_unified',
    },
  },
  {
    slug: 'v720-gendlin-focusing-engine',
    title: 'Gendlin Focusing Six-Movement Engine and Clearing-a-Space Titration',
    extraTags: ['gendlin-focusing', 'clearing-a-space'],
    anchors: [
      { path: 'crates/vestige-core/src/focusing.rs', ranges: [[34, 250], [471, 620]] },
      { path: 'crates/vestige-mcp/src/cognitive_kernel.rs', ranges: [[1946, 2040], [2461, 2620]] },
      { path: 'crates/vestige-mcp/src/tools/curate_unified.rs', ranges: [[41, 76], [333, 345]] },
    ],
    summary:
      'Deterministic six-movement Gendlin Focusing protocol, Clearing-a-Space titrated crux inventory, and curate focus dispatch inside cognitive_kernel.',
    decision_why: {
      root_cause:
        'Agents entered structure-bound leafing loops on repeated unresolved failures and rushed premature closure without checking candidate handles against falsifying concrete facets.',
      invariant:
        'Focusing inventories and all six movements must operate strictly over exact Strata handles, concrete EvidenceFacet witnesses, and execution receipts via clear_a_space and execute_focusing_movement without embeddings or closure over unreconciled talk-back.',
      rejected_alternatives: [
        {
          alternative: 'Auto-close candidate handles via `PrematureClosure` text heuristics or embedding similarity',
          why_rejected:
            'Violates Strata determinism and seals ungrounded formulations while counter-facets still fail.',
        },
        {
          alternative: 'Permit reusing rejected phrasings without raising `ReusedRejectedHandle`',
          why_rejected:
            'Permits infinite structure-bound leafing loops over phrasing already proven inadequate against the DirectReferent.',
        },
      ],
      verification:
        'cargo test -p vestige-core focusing && cargo test -p vestige-mcp --test gendlin_focusing_stdio',
    },
  },
  {
    slug: 'v720-pantheon-organs-mission-contract',
    title: 'Pantheon Seven-Organ Chassis, Bartlett Compaction Pins, and Unified MissionContract',
    extraTags: ['pantheon-organs', 'mission-contract'],
    anchors: [
      { path: 'crates/vestige-hook/src/rules/mission.rs', ranges: [[28, 250], [423, 522]] },
      { path: 'crates/vestige-mcp/src/tools/reflex/compaction.rs', ranges: [[24, 126], [218, 250]] },
      { path: 'crates/vestige-mcp/src/tools/reflex/enforce.rs', ranges: [[95, 205], [236, 300]] },
      { path: 'crates/vestige-mcp/src/cognitive_kernel.rs', ranges: [[79, 176], [1484, 1560]] },
    ],
    summary:
      'Unified MissionContract capture and Stop verification in vestige-rules, Bartlett anomaly pins across PreCompact and PostCompact, TurnLedger enforcement, and audit_stop_output.',
    decision_why: {
      root_cause:
        'Duplicated mission parsers across binaries caused false MISSION-INCOMPLETE stop blocks on prose substrings and auto-projected AGENTS.md diffs, while LLM compaction smoothed away rare handles, OP rule codes, and file:line anchors.',
      invariant:
        'All binaries must share vestige-rules MissionContract word-boundary parsing with zero-delta exclusion of auto-projected markdown blocks, preserve exact handles and Bartlett anomaly pins across compaction, and gate Stop output through audit_stop_output.',
      rejected_alternatives: [
        {
          alternative: 'Duplicate regex mission parsers or count raw `git diff --numstat` without stripping `vestige:projection:begin`',
          why_rejected:
            'Triggered false-positive Stop blocks on prose discussions and auto-projected AGENTS.md updates.',
        },
        {
          alternative: 'Rely on prose compaction summaries without `extract_bartlett_anomaly_pins`',
          why_rejected:
            'LLM schema-smoothing silently drops rare memory ids, OP codes, and exact commit SHAs across compaction boundaries.',
        },
      ],
      verification:
        'cargo test -p vestige-rules mission && cargo test -p vestige-mcp --test closed_loop_cognitive_kernel',
    },
  },
  {
    slug: 'v720-frozen-retrieval-pipeline',
    title: 'Frozen Q16.16 Total-Recall Retrieval Pipeline and GhostCurrent MDL Invariant',
    extraTags: ['retrieval-frozen', 'ghostcurrent'],
    anchors: [
      { path: 'crates/vestige-core/src/retrieval/mod.rs', ranges: [[1, 33], [134, 150], [855, 889]] },
      { path: 'crates/vestige-core/src/retrieval/graph/ghostcurrent_mdl_q16.rs', ranges: [[1, 45], [96, 150], [403, 460]] },
    ],
    summary:
      'Frozen deterministic Q16.16 Total-Recall retrieval pipeline with deny_unknown_fields leak guards and GhostCurrent Kirchhoff-MDL multi-hop arithmetic.',
    decision_why: {
      root_cause:
        'Ad-hoc ranking drift, benchmark-label leakage across struct boundaries, or vector/embedding fallbacks destabilize deterministic Q16.16 retrieval scores and break audited benchmarks.',
      invariant:
        'Keep retrieval strictly deterministic and leak-guarded via deny_unknown_fields, Q16.16 fixed-point Kirchhoff-MDL arithmetic in run_ghostcurrent_mdl_q16, and exact-token scoring with zero embeddings, vectors, or benchmark-specific branches.',
      rejected_alternatives: [
        {
          alternative: 'Introduce dense `embedding_cosine` or `vector_search` reranking inside `crates/vestige-core/src/retrieval`',
          why_rejected:
            'Breaks deterministic local arithmetic, introduces model drift, and violates the Strata retrieval contract.',
        },
        {
          alternative: 'Remove `deny_unknown_fields` on `Turn` or `RankRequest` input structs',
          why_rejected:
            'Allows benchmark labels to cross the parse boundary and contaminate retrieval evaluation.',
        },
      ],
      verification:
        'cargo test -p vestige-core retrieval && bash scripts/hardcode_scan.sh',
    },
  },
  {
    slug: 'v720-24-runtime-bridge-hard-gates',
    title: '24-Runtime Bridge Parity and Shared Zero-Nudge Hard-Gate Engine',
    extraTags: ['bridge-parity', 'hard-gates'],
    anchors: [
      { path: 'packages/vestige-init/hooks/hard-gates.cjs', ranges: [[1, 30], [1105, 1200], [1414, 1571]] },
      { path: 'packages/vestige-init/hooks/agy-bridge.cjs', ranges: [[108, 150], [1013, 1050]] },
      { path: 'packages/vestige-init/hooks/vestige-bridge.cjs', ranges: [[36, 160], [1458, 1550]] },
      { path: 'packages/vestige-init/hooks/reflex.cjs', ranges: [[19, 160]] },
      { path: 'packages/vestige-init/lib/vestige-memory-setup.js', ranges: [[1, 60]] },
    ],
    summary:
      'Shared deterministic hard-gate policy engine consumed identically across Antigravity and 23 other IDE/CLI hook bridges with zero PreToolUse passive whispers and strict Call Coach key protection.',
    decision_why: {
      root_cause:
        'Divergent per-runtime hook scripts allowed fail-open blind-read bypasses, passive PreToolUse whispers that bloated prompts, and learned Call Coach alias rules that overwrote valid MCP parameters.',
      invariant:
        'Both agy-bridge.cjs and vestige-bridge.cjs must delegate PreToolUse and Stop enforcement to shared hard-gates.cjs with CAUSAL-FIRST, STALE-GREEN, and OP-TRIFECTA-EGRESS hard gates, zero passive PreToolUse whispers, and strict VALID_TOOL_KEYS protection in reflex.cjs.',
      rejected_alternatives: [
        {
          alternative: 'Emit passive `additionalContext` nudges on every `PreToolUse` allow path',
          why_rejected:
            'Consumes prompt context without enforcing compliance while leaving blind-read and unanchored-edit drift open.',
        },
        {
          alternative: 'Allow `saveLearnedCoachRule` to rewrite canonical fields listed in `VALID_TOOL_KEYS`',
          why_rejected:
            'Corrupts valid MCP arguments such as rewriting precedent.limit into an unrelated action field.',
        },
      ],
      verification:
        'node --test packages/vestige-init/test/hard-gate-compliance-gauntlet.test.js packages/vestige-init/test/agent-compliance-monster-e2e.test.js',
    },
  },
];

function printUsage() {
  const lines = [
    'Usage: node scripts/backfill-decision-why.mjs [OPTIONS]',
    '',
    'Audits and upgrades a Strata store with v7.2.1 [DECISION-WHY] subsystem records',
    'and AST symbol handles. Runs in read-only DRY-RUN mode unless --apply is passed.',
    '',
    'Options:',
    '  --apply             Execute repo ingest, Decision-Why saves, legacy supersession, and readiness checks',
    '  --data-dir <dir>    Target Strata data directory (default: $VESTIGE_DATA_DIR or ~/.vestige/store)',
    '  --repo <dir>        Target git checkout path (default: repo root or cwd)',
    '  --bin <path>        Explicit vestige-mcp binary path',
    '  --scope <scope>     Strata namespace scope (default: user)',
    '  --json              Emit machine-readable JSON summary report on stdout',
    '  -h, --help          Show this usage help and exit 0',
  ];
  process.stdout.write(`${lines.join('\n')}\n`);
}

function expandHome(rawPath) {
  if (!rawPath || typeof rawPath !== 'string') return rawPath;
  if (rawPath === '~') return os.homedir();
  if (rawPath.startsWith('~/') || rawPath.startsWith('~\\')) {
    return path.join(os.homedir(), rawPath.slice(2));
  }
  return rawPath;
}

function defaultRepoDir() {
  const candidate = path.resolve(SCRIPT_DIR, '..');
  if (fs.existsSync(path.join(candidate, '.git'))) {
    return candidate;
  }
  return process.cwd();
}

function defaultDataDir() {
  const envDir = (process.env.VESTIGE_DATA_DIR || '').trim();
  if (envDir) return path.resolve(expandHome(envDir));
  return path.join(os.homedir(), '.vestige', 'store');
}

function parseCliArgs(argv) {
  const opts = {
    apply: false,
    dataDir: '',
    repo: '',
    bin: '',
    scope: 'user',
    json: false,
    help: false,
  };

  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === '--help' || arg === '-h') {
      opts.help = true;
      return opts;
    }
    if (arg === '--apply') {
      opts.apply = true;
      continue;
    }
    if (arg === '--json') {
      opts.json = true;
      continue;
    }

    const eqIdx = arg.indexOf('=');
    const flagName = eqIdx >= 0 ? arg.slice(0, eqIdx) : arg;
    const readValue = () => {
      if (eqIdx >= 0) {
        const inlineVal = arg.slice(eqIdx + 1);
        if (!inlineVal) throw new Error(`Missing value for ${flagName}`);
        return inlineVal;
      }
      const next = argv[i + 1];
      if (!next || next.startsWith('--')) {
        throw new Error(`Missing value for ${flagName}`);
      }
      i += 1;
      return next;
    };

    if (flagName === '--data-dir') {
      opts.dataDir = readValue();
    } else if (flagName === '--repo') {
      opts.repo = readValue();
    } else if (flagName === '--bin') {
      opts.bin = readValue();
    } else if (flagName === '--scope') {
      opts.scope = readValue().trim();
    } else {
      throw new Error(`Unknown option: ${arg}`);
    }
  }

  if (!opts.scope) {
    throw new Error('--scope must be a non-empty string');
  }
  opts.repo = path.resolve(expandHome(opts.repo || defaultRepoDir()));
  opts.dataDir = path.resolve(expandHome(opts.dataDir || defaultDataDir()));
  if (opts.bin) {
    opts.bin = path.resolve(expandHome(opts.bin));
  }
  return opts;
}

function binExeName() {
  return process.platform === 'win32' ? 'vestige-mcp.exe' : 'vestige-mcp';
}

function pickNewestExisting(paths) {
  const existing = [];
  for (const p of paths) {
    if (!p) continue;
    try {
      const st = fs.statSync(p);
      if (st.isFile()) {
        existing.push({ path: p, mtimeMs: st.mtimeMs });
      }
    } catch {
      // Ignore missing candidates
    }
  }
  if (existing.length === 0) return null;
  existing.sort((a, b) => b.mtimeMs - a.mtimeMs);
  return existing[0].path;
}

function discoverVestigeMcpBin(explicitBin, repoDir) {
  const exe = binExeName();
  const checked = [];

  if (explicitBin) {
    checked.push(explicitBin);
    if (fs.existsSync(explicitBin) && fs.statSync(explicitBin).isFile()) {
      return explicitBin;
    }
    throw new Error(`Explicit --bin path does not exist: ${explicitBin}`);
  }

  const envBin = (process.env.VESTIGE_MCP_BIN || '').trim();
  if (envBin) {
    const resolved = path.resolve(expandHome(envBin));
    checked.push(resolved);
    if (fs.existsSync(resolved) && fs.statSync(resolved).isFile()) {
      return resolved;
    }
  }

  const cargoTargetDir = (process.env.CARGO_TARGET_DIR || '').trim();
  if (cargoTargetDir) {
    const base = path.resolve(expandHome(cargoTargetDir));
    const cargoCandidates = [
      path.join(base, 'debug', exe),
      path.join(base, 'release', exe),
    ];
    checked.push(...cargoCandidates);
    const chosen = pickNewestExisting(cargoCandidates);
    if (chosen) return chosen;
  }

  const repoCandidates = [
    path.join(repoDir, 'target', 'debug', exe),
    path.join(repoDir, 'target', 'release', exe),
  ];
  checked.push(...repoCandidates);
  const repoChosen = pickNewestExisting(repoCandidates);
  if (repoChosen) return repoChosen;

  const homeCandidate = path.join(os.homedir(), '.vestige', 'bin', exe);
  checked.push(homeCandidate);
  if (fs.existsSync(homeCandidate) && fs.statSync(homeCandidate).isFile()) {
    return homeCandidate;
  }

  throw new Error(
    `Could not locate ${exe}. Pass --bin <path> or set VESTIGE_MCP_BIN or CARGO_TARGET_DIR. Checked: ${checked.join(', ')}`
  );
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
        if (!trimmed) continue;
        this.stderrLines.push(trimmed);
        if (this.stderrLines.length > 40) this.stderrLines.shift();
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

    child.on('error', (err) => {
      rejectAll(`vestige-mcp process error: ${err.message}`);
    });

    child.on('exit', (code, signal) => {
      const tail = this.stderrLines.length > 0 ? ` | stderr: ${this.stderrLines.slice(-6).join(' ; ')}` : '';
      rejectAll(`vestige-mcp exited early with code=${code} signal=${signal}${tail}`);
    });
  }

  static async open({ binPath, dataDir }) {
    const child = spawn(binPath, ['--control-plane', '--no-http', '--data-dir', dataDir], {
      stdio: ['pipe', 'pipe', 'pipe'],
      env: {
        ...process.env,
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
        clientInfo: { name: 'vestige-backfill-decision-why', version: '7.2.0' },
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
      const detail = typeof msg.error === 'object' ? JSON.stringify(msg.error) : String(msg.error);
      entry.reject(new Error(`JSON-RPC error: ${detail}`));
    } else {
      entry.resolve(msg.result);
    }
  }

  notify(method, params) {
    if (this.closed) return;
    const line = JSON.stringify({ jsonrpc: '2.0', method, params });
    this.child.stdin.write(`${line}\n`);
  }

  rpc(method, params, timeoutMs = 45000) {
    if (this.closed) {
      return Promise.reject(new Error('vestige-mcp stdio connection is closed'));
    }
    this.seq += 1;
    const id = this.seq;
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        this.pending.delete(id);
        reject(new Error(`Timeout after ${timeoutMs}ms waiting for ${method}`));
      }, timeoutMs);
      this.pending.set(id, { resolve, reject, timer });
      const payload = JSON.stringify({ jsonrpc: '2.0', id, method, params });
      this.child.stdin.write(`${payload}\n`, (err) => {
        if (err) {
          clearTimeout(timer);
          this.pending.delete(id);
          reject(err);
        }
      });
    });
  }

  async callTool(name, args, timeoutMs = 45000) {
    const result = await this.rpc('tools/call', { name, arguments: args }, timeoutMs);
    const parsed = extractToolPayload(result);
    if (result && result.isError) {
      const msg = typeof parsed === 'string' ? parsed : JSON.stringify(parsed);
      throw new Error(`MCP tool ${name} failed: ${msg}`);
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
        // Ignore broken pipe on close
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

function extractToolPayload(result) {
  if (!result || typeof result !== 'object') return result;
  if (result.structuredContent !== undefined) return result.structuredContent;
  const text = Array.isArray(result.content) && result.content[0] && typeof result.content[0].text === 'string'
    ? result.content[0].text
    : '';
  if (!text) return result;
  try {
    return JSON.parse(text);
  } catch {
    return text;
  }
}

function nodeTypeOf(node) {
  return String((node && (node.nodeType || node.type)) || '').toLowerCase();
}

function tagsOf(node) {
  return Array.isArray(node && node.tags) ? node.tags.map(String) : [];
}

function hasDecisionWhy(node) {
  if (!node || typeof node !== 'object') return false;
  const tags = tagsOf(node);
  if (tags.includes(HAS_DECISION_WHY_TAG)) return true;
  const content = typeof node.content === 'string' ? node.content : '';
  return content.includes(DECISION_WHY_HEADER);
}

function isMachineRecord(node) {
  const kind = nodeTypeOf(node);
  if (kind === 'event') return true;
  const tags = tagsOf(node);
  return tags.some((t) => MACHINE_TAGS.has(t));
}

function isLegacySummaryCandidate(node) {
  if (!node || typeof node !== 'object' || !node.id) return false;
  if (node.currentlyValid === false) return false;
  if (hasDecisionWhy(node)) return false;
  if (isMachineRecord(node)) return false;
  const tags = tagsOf(node);
  if (tags.some((t) => t.startsWith(BACKFILL_KEY_PREFIX))) return false;
  const kind = nodeTypeOf(node);
  return kind === 'decision' || kind === 'pattern' || tags.includes('pinned');
}

function fileTagsOf(node) {
  return tagsOf(node)
    .filter((t) => t.startsWith('file:'))
    .map((t) => t.slice('file:'.length));
}

function isPathBoundaryChar(ch) {
  if (!ch) return true;
  return !/[A-Za-z0-9_./-]/.test(ch);
}

function contentMentionsExactPath(content, relPath) {
  if (!content || !relPath) return false;
  const hay = String(content).replace(/\\/g, '/');
  let fromIdx = 0;
  while (fromIdx <= hay.length - relPath.length) {
    const idx = hay.indexOf(relPath, fromIdx);
    if (idx < 0) return false;
    const before = idx > 0 ? hay[idx - 1] : '';
    const after = idx + relPath.length < hay.length ? hay[idx + relPath.length] : '';
    if (isPathBoundaryChar(before) && isPathBoundaryChar(after)) {
      return true;
    }
    fromIdx = idx + 1;
  }
  return false;
}

function matchedFilesForNode(node, resolvedFiles) {
  const tagSet = new Set(fileTagsOf(node));
  const content = typeof node.content === 'string' ? node.content : '';
  const hits = [];
  for (const relPath of resolvedFiles) {
    if (tagSet.has(relPath) || contentMentionsExactPath(content, relPath)) {
      hits.push(relPath);
    }
  }
  return hits;
}

function symbolTagsOf(node) {
  return tagsOf(node).filter((t) => t.startsWith('symbol:'));
}

async function recallAllByHandle(client, handle, scope, pageSize = 100) {
  const collected = [];
  const seenIds = new Set();
  let offset = 0;

  for (let page = 0; page < 50; page += 1) {
    const res = await client.callTool('recall', {
      handle,
      detail_level: 'full',
      limit: pageSize,
      offset,
      scope,
    });
    if (!res || res.error === 'handle_required' || !Array.isArray(res.nodes)) {
      break;
    }
    for (const node of res.nodes) {
      if (node && node.id && !seenIds.has(node.id)) {
        seenIds.add(node.id);
        collected.push(node);
      }
    }
    if (!res.next || typeof res.next.offset !== 'number' || res.nodes.length === 0) {
      break;
    }
    offset = res.next.offset;
  }

  return collected;
}

async function queryTimelineDecisions(client) {
  const res = await client.callTool('session', {
    action: 'status',
    view: 'timeline',
    node_type: 'decision',
    detail_level: 'full',
    start: '1970-01-01T00:00:00Z',
    limit: 200,
  });
  const nodes = [];
  const timeline = Array.isArray(res && res.timeline) ? res.timeline : [];
  for (const day of timeline) {
    const memories = Array.isArray(day && day.memories) ? day.memories : [];
    for (const mem of memories) {
      if (mem && mem.id && mem.currentlyValid !== false) {
        nodes.push(mem);
      }
    }
  }
  return {
    nodes,
    truncated: Boolean(res && res.truncated),
  };
}

async function findExistingSupersedingIds(client, targetId, scope) {
  const res = await client.callTool('recall', {
    handle: targetId,
    detail_level: 'brief',
    limit: 1,
    scope,
  });
  const neighbors = Array.isArray(res && res.neighbors) ? res.neighbors : [];
  const superseding = [];
  for (const edge of neighbors) {
    if (edge && edge.link_type === 'supersedes' && edge.to === targetId && edge.from) {
      if (!superseding.includes(edge.from)) superseding.push(edge.from);
    }
  }
  return superseding;
}

function countFileLines(absPath) {
  const raw = fs.readFileSync(absPath, 'utf8');
  if (!raw) return 1;
  const lines = raw.split(/\r?\n/);
  if (lines.length > 1 && lines[lines.length - 1] === '') {
    return lines.length - 1;
  }
  return Math.max(1, lines.length);
}

function resolveSubsystemAnchors(spec, repoDir) {
  const resolvedFiles = [];
  const missingFiles = [];
  const frames = [];

  for (const anchor of spec.anchors) {
    const normRel = anchor.path.replace(/\\/g, '/').replace(/^\.\//, '');
    const abs = path.join(repoDir, normRel);
    let isFile = false;
    try {
      isFile = fs.statSync(abs).isFile();
    } catch {
      isFile = false;
    }
    if (!isFile) {
      missingFiles.push(normRel);
      continue;
    }

    resolvedFiles.push(normRel);
    const totalLines = countFileLines(abs);
    let addedForFile = false;
    for (const [rawStart, rawEnd] of anchor.ranges) {
      let start = rawStart;
      let end = rawEnd;
      if (start > totalLines) {
        start = 1;
        end = totalLines;
      } else {
        end = Math.min(Math.max(end, start), totalLines);
      }
      const frame = start === end ? `${normRel}:${start}` : `${normRel}:${start}-${end}`;
      if (!frames.includes(frame)) {
        frames.push(frame);
        addedForFile = true;
      }
      if (rawStart > totalLines) break;
    }
    if (!addedForFile) {
      frames.push(`${normRel}:1-${totalLines}`);
    }
  }

  return { resolvedFiles, missingFiles, frames };
}

function buildSubsystemContent(spec, frames) {
  const frameList = frames.map((f) => `\`${f}\``).join(', ');
  return `${spec.title}: ${spec.summary} Anchored frames: ${frameList}.`;
}

async function discoverLegacyMatchesForFiles(client, resolvedFiles, scope, knownNodesById) {
  const byId = new Map();

  for (const relPath of resolvedFiles) {
    const fileNodes = await recallAllByHandle(client, `file:${relPath}`, scope, 100);
    for (const node of fileNodes) {
      if (isLegacySummaryCandidate(node)) {
        byId.set(node.id, node);
      }
    }
  }

  for (const node of knownNodesById.values()) {
    if (!isLegacySummaryCandidate(node)) continue;
    if (matchedFilesForNode(node, resolvedFiles).length > 0) {
      byId.set(node.id, node);
    }
  }

  const legacyList = [];
  for (const node of byId.values()) {
    const existingSupersedingIds = await findExistingSupersedingIds(client, node.id, scope);
    legacyList.push({
      id: node.id,
      nodeType: nodeTypeOf(node),
      sharedFiles: matchedFilesForNode(node, resolvedFiles),
      existingSupersedingIds,
    });
  }

  legacyList.sort((a, b) => a.id.localeCompare(b.id));
  return legacyList;
}

async function ensureHeadCommitIngested(client, repoDir, scope, ingestRes) {
  const headSha = ingestRes && ingestRes.repo && typeof ingestRes.repo.head === 'string'
    ? ingestRes.repo.head.trim()
    : '';
  if (!headSha) return { headSha: null, headReceiptId: null, mergeIngested: false };

  const existing = await recallAllByHandle(client, `commit:${headSha}`, scope, 5);
  if (existing.length > 0) {
    return { headSha, headReceiptId: existing[0].id, mergeIngested: false };
  }

  const targeted = await client.callTool(
    'session',
    {
      action: 'codebase',
      params: {
        action: 'ingest_repo',
        repoPath: repoDir,
        scope,
        rev: headSha,
        dryRun: false,
        limit: 1,
      },
    },
    120000
  );
  const after = await recallAllByHandle(client, `commit:${headSha}`, scope, 5);
  const fallbackId = Array.isArray(targeted && targeted.nodeIds) && targeted.nodeIds[0]
    ? targeted.nodeIds[0]
    : null;
  return {
    headSha,
    headReceiptId: after.length > 0 ? after[0].id : fallbackId,
    mergeIngested: true,
  };
}

function collectAutoSupersededIds(saveRes) {
  const ids = new Set();
  const intake = Array.isArray(saveRes && saveRes.intake_compile) ? saveRes.intake_compile : [];
  for (const entry of intake) {
    const autoList = entry && entry.report && Array.isArray(entry.report.auto_superseded_ids)
      ? entry.report.auto_superseded_ids
      : [];
    for (const id of autoList) ids.add(String(id));
  }
  const links = Array.isArray(saveRes && saveRes.links) ? saveRes.links : [];
  for (const link of links) {
    if (link && link.kind === 'supersedes' && link.target) {
      ids.add(String(link.target));
    }
  }
  return ids;
}

async function runPostBackfillReadiness(client, { repoDir, scope, activeSubsystems, hasCommits }) {
  const anchoredTargets = [];
  const activeNodeIds = [];
  const sampleSymbols = [];

  for (const item of activeSubsystems) {
    if (!item.nodeId) continue;
    activeNodeIds.push({ slug: item.slug, nodeId: item.nodeId });
    for (const relPath of item.resolvedFiles) {
      if (!anchoredTargets.includes(relPath)) anchoredTargets.push(relPath);
    }
    for (const sym of item.symbolAnchors) {
      if (sampleSymbols.length < 5 && !sampleSymbols.includes(sym)) {
        sampleSymbols.push(sym);
      }
    }
  }

  const checks = {
    allPassed: true,
    fence: null,
    nodeWalks: [],
    symbolWalks: [],
    failures: [],
  };

  if (anchoredTargets.length === 0) {
    checks.allPassed = false;
    checks.failures.push('No core subsystem files existed in --repo to anchor or verify.');
    return checks;
  }

  const fenceRes = await client.callTool('causal_walk', {
    action: 'fence',
    repoPath: repoDir,
    scope,
    targets: anchoredTargets,
  });

  const fenceList = Array.isArray(fenceRes && fenceRes.fences) ? fenceRes.fences : [];
  const perFileFence = [];
  for (const target of anchoredTargets) {
    const row = fenceList.find((f) => f && f.path === target);
    const guards = Array.isArray(row && row.guarding_records) ? row.guarding_records : [];
    const dwGuards = guards.filter(
      (g) => Boolean(g && g.decision_why) || (Array.isArray(g && g.tags) && g.tags.includes(HAS_DECISION_WHY_TAG))
    );
    const ok = Boolean(row && row.severity === 'CRITICAL_FENCE' && dwGuards.length > 0);
    perFileFence.push({
      path: target,
      severity: row ? row.severity : 'MISSING',
      decisionWhyGuardCount: dwGuards.length,
      passed: ok,
    });
    if (!ok) {
      checks.allPassed = false;
      checks.failures.push(`Fence check failed for ${target}: severity=${row ? row.severity : 'MISSING'} dwGuards=${dwGuards.length}`);
    }
  }

  if (!fenceRes || fenceRes.severity !== 'CRITICAL_FENCE' || fenceRes.blocked_by_zombie) {
    checks.allPassed = false;
    checks.failures.push(
      `Top-level fence check failed: severity=${fenceRes ? fenceRes.severity : 'NONE'} blocked_by_zombie=${Boolean(fenceRes && fenceRes.blocked_by_zombie)}`
    );
  }

  checks.fence = {
    severity: fenceRes ? fenceRes.severity : 'NONE',
    blockedByZombie: Boolean(fenceRes && fenceRes.blocked_by_zombie),
    targetsChecked: anchoredTargets.length,
    perFile: perFileFence,
  };

  for (const item of activeNodeIds) {
    const walkRes = await client.callTool('causal_walk', {
      action: 'walk',
      from_handle: item.nodeId,
      scope,
    });
    const causes = Array.isArray(walkRes && walkRes.causes) ? walkRes.causes : [];
    const needsReport = Boolean(walkRes && walkRes.needs_report);
    const ok = !needsReport && (!hasCommits || causes.length > 0);
    checks.nodeWalks.push({
      slug: item.slug,
      fromHandle: item.nodeId,
      causesCount: causes.length,
      needsReport,
      passed: ok,
    });
    if (!ok) {
      checks.allPassed = false;
      checks.failures.push(
        `Walk check failed for ${item.nodeId} [${item.slug}]: causes=${causes.length} needsReport=${needsReport}`
      );
    }
  }

  for (const symHandle of sampleSymbols) {
    const walkRes = await client.callTool('causal_walk', {
      action: 'walk',
      from_handle: symHandle,
      scope,
    });
    const causes = Array.isArray(walkRes && walkRes.causes) ? walkRes.causes : [];
    const needsReport = Boolean(walkRes && walkRes.needs_report);
    const ok = !needsReport;
    checks.symbolWalks.push({
      fromHandle: symHandle,
      causesCount: causes.length,
      needsReport,
      passed: ok,
    });
    if (!ok) {
      checks.allPassed = false;
      checks.failures.push(`Symbol walk check failed for ${symHandle}: needsReport=${needsReport}`);
    }
  }

  return checks;
}

function formatHumanReport(report) {
  const out = [];
  const modeLabel = report.mode === 'apply' ? 'APPLY' : 'DRY-RUN';
  out.push(`Vestige v7.2.1 Decision-Why Backfill [${modeLabel}]`);
  out.push(`  repo:     ${report.repo}`);
  out.push(`  dataDir:  ${report.dataDir}`);
  out.push(`  scope:    ${report.scope}`);
  out.push(`  binary:   ${report.binary}`);
  out.push('');

  out.push('1. Active Record Audit');
  out.push(`  pinned nodes scanned:            ${report.audit.pinnedCount}`);
  out.push(`  decision timeline nodes scanned: ${report.audit.timelineDecisionCount}`);
  out.push(`  unique active nodes audited:     ${report.audit.uniqueActiveCount}`);
  out.push(`  lacking [DECISION-WHY]:          ${report.audit.missingDecisionWhy.length}`);
  for (const item of report.audit.missingDecisionWhy.slice(0, 20)) {
    out.push(`    - ${item.id} [${item.nodeType}] ${item.preview}`);
  }
  if (report.audit.missingDecisionWhy.length > 20) {
    out.push(`    ... and ${report.audit.missingDecisionWhy.length - 20} more`);
  }
  out.push('');

  out.push('2. AST Symbol & Coverage Status');
  const covBefore = report.coverageBefore;
  out.push(
    `  before: totalNodes=${covBefore.totalNodes} anchoredNodes=${covBefore.anchoredNodes} anchorCoveragePct=${covBefore.anchorCoveragePct}`
  );
  if (report.ingest) {
    const ing = report.ingest;
    const edgeKey = ing.dryRun ? 'wouldRecord' : 'recorded';
    out.push(
      `  ingest_repo dryRun=${ing.dryRun}: seen=${ing.commits.seen} new=${ing.commits.new} created=${ing.commits.created} alreadyIngested=${ing.commits.alreadyIngested} symbolEdges=${ing.edges.symbols} totalEdges=${ing.edges[edgeKey]}`
    );
  }
  if (report.coverageAfter) {
    const covAfter = report.coverageAfter;
    out.push(
      `  after:  totalNodes=${covAfter.totalNodes} anchoredNodes=${covAfter.anchoredNodes} anchorCoveragePct=${covAfter.anchorCoveragePct}`
    );
  }
  out.push('');

  out.push('3. Core v7.2.1 Subsystem Upgrade Manifest');
  for (const sub of report.subsystems) {
    const fileSummary = `${sub.resolvedFiles.length}/${sub.resolvedFiles.length + sub.missingFiles.length} files`;
    const nodePart = sub.nodeId ? ` node=${sub.nodeId}` : '';
    const supPart = sub.supersededIds.length > 0
      ? ` superseded=[${sub.supersededIds.join(',')}]`
      : sub.pendingLegacyIds.length > 0
        ? ` wouldSupersede=[${sub.pendingLegacyIds.join(',')}]`
        : '';
    out.push(`  - [${sub.status}] ${sub.slug} :: ${fileSummary}${nodePart}${supPart}`);
    if (sub.missingFiles.length > 0) {
      out.push(`      absent in --repo: ${sub.missingFiles.join(', ')}`);
    }
  }
  out.push('');

  if (report.mode === 'dry-run') {
    out.push('Dry-run complete: zero mutations written to Strata. Re-run with --apply to execute.');
  } else {
    const r = report.readiness;
    out.push('4. Post-Backfill Readiness Report');
    if (r.fence) {
      out.push(
        `  fence:  severity=${r.fence.severity} blockedByZombie=${r.fence.blockedByZombie} targets=${r.fence.targetsChecked}`
      );
      for (const f of r.fence.perFile) {
        out.push(`    - ${f.passed ? 'PASS' : 'FAIL'} ${f.path} severity=${f.severity} dwGuards=${f.decisionWhyGuardCount}`);
      }
    }
    for (const w of r.nodeWalks) {
      out.push(`  walk:   ${w.passed ? 'PASS' : 'FAIL'} ${w.fromHandle} [${w.slug}] causes=${w.causesCount}`);
    }
    for (const sw of r.symbolWalks) {
      out.push(`  symbol: ${sw.passed ? 'PASS' : 'FAIL'} ${sw.fromHandle} causes=${sw.causesCount}`);
    }
    out.push(`  status: ${r.allPassed ? 'PASS' : 'FAIL'}`);
    if (!r.allPassed) {
      for (const f of r.failures) {
        out.push(`  error:  ${f}`);
      }
    }
  }

  return `${out.join('\n')}\n`;
}

async function main() {
  let opts;
  try {
    opts = parseCliArgs(process.argv.slice(2));
  } catch (err) {
    process.stderr.write(`Error: ${err.message}\n`);
    printUsage();
    process.exit(2);
  }

  if (opts.help) {
    printUsage();
    process.exit(0);
  }

  if (!fs.existsSync(opts.repo) || !fs.statSync(opts.repo).isDirectory()) {
    process.stderr.write(`Error: --repo directory does not exist: ${opts.repo}\n`);
    process.exit(2);
  }

  let binPath;
  try {
    binPath = discoverVestigeMcpBin(opts.bin, opts.repo);
  } catch (err) {
    process.stderr.write(`Error: ${err.message}\n`);
    process.exit(2);
  }

  fs.mkdirSync(opts.dataDir, { recursive: true });
  const client = await McpStdioClient.open({ binPath, dataDir: opts.dataDir });

  try {
    const pinnedNodes = await recallAllByHandle(client, 'pinned', opts.scope, 100);
    const timelineRes = await queryTimelineDecisions(client);

    const activeById = new Map();
    for (const node of [...pinnedNodes, ...timelineRes.nodes]) {
      if (node && node.id && node.currentlyValid !== false) {
        activeById.set(node.id, node);
      }
    }

    const missingDecisionWhy = [];
    for (const node of activeById.values()) {
      if (isMachineRecord(node) || hasDecisionWhy(node)) continue;
      const singleLine = String(node.content || '').replace(/\s+/g, ' ').trim().slice(0, 120);
      missingDecisionWhy.push({
        id: node.id,
        nodeType: nodeTypeOf(node),
        tags: tagsOf(node),
        preview: singleLine,
      });
    }
    missingDecisionWhy.sort((a, b) => a.id.localeCompare(b.id));

    const coverageBefore = await client.callTool('session', {
      action: 'status',
      view: 'coverage',
    });

    const ingestRes = await client.callTool(
      'session',
      {
        action: 'codebase',
        params: {
          action: 'ingest_repo',
          repoPath: opts.repo,
          scope: opts.scope,
          dryRun: !opts.apply,
          limit: 50,
        },
      },
      120000
    );

    let headInfo = null;
    if (opts.apply) {
      headInfo = await ensureHeadCommitIngested(client, opts.repo, opts.scope, ingestRes);
    }

    const subsystemResults = [];
    for (const spec of CORE_SUBSYSTEMS) {
      const { resolvedFiles, missingFiles, frames } = resolveSubsystemAnchors(spec, opts.repo);
      const keyTag = `${BACKFILL_KEY_PREFIX}${spec.slug}`;
      const existingMatches = (await recallAllByHandle(client, keyTag, opts.scope, 20))
        .filter((n) => n && n.currentlyValid !== false && hasDecisionWhy(n));
      const existingNode = existingMatches.length > 0 ? existingMatches[0] : null;

      if (resolvedFiles.length === 0) {
        subsystemResults.push({
          slug: spec.slug,
          title: spec.title,
          status: existingNode ? 'already_present' : 'skipped_no_files',
          nodeId: existingNode ? existingNode.id : null,
          resolvedFiles,
          missingFiles,
          frames,
          symbolAnchors: existingNode ? symbolTagsOf(existingNode) : [],
          pendingLegacyIds: [],
          alreadySupersededLegacyIds: [],
          supersededIds: [],
        });
        continue;
      }

      const legacyMatches = await discoverLegacyMatchesForFiles(
        client,
        resolvedFiles,
        opts.scope,
        activeById
      );

      const pendingLegacyIds = [];
      const alreadySupersededLegacyIds = [];
      for (const leg of legacyMatches) {
        if (existingNode && leg.existingSupersedingIds.includes(existingNode.id)) {
          alreadySupersededLegacyIds.push(leg.id);
        } else {
          pendingLegacyIds.push(leg.id);
        }
      }

      if (!opts.apply) {
        subsystemResults.push({
          slug: spec.slug,
          title: spec.title,
          status: existingNode ? 'already_present' : 'would_create',
          nodeId: existingNode ? existingNode.id : null,
          resolvedFiles,
          missingFiles,
          frames,
          symbolAnchors: existingNode ? symbolTagsOf(existingNode) : [],
          pendingLegacyIds,
          alreadySupersededLegacyIds,
          supersededIds: [],
        });
        continue;
      }

      let nodeId = existingNode ? existingNode.id : null;
      let status = existingNode ? 'already_present' : 'created';
      let autoSuperseded = new Set();
      let symbolAnchors = existingNode ? symbolTagsOf(existingNode) : [];

      if (!existingNode) {
        const tags = ['pinned', 'v7.2.1', keyTag, ...spec.extraTags];
        const saveRes = await client.callTool('remember', {
          action: 'save',
          node_type: 'decision',
          scope: opts.scope,
          repo_path: opts.repo,
          files: resolvedFiles,
          content: buildSubsystemContent(spec, frames),
          tags,
          decision_why: spec.decision_why,
        });
        nodeId = saveRes && saveRes.nodeId ? String(saveRes.nodeId) : null;
        if (!nodeId) {
          throw new Error(`remember(action="save") returned no nodeId for ${spec.slug}`);
        }
        autoSuperseded = collectAutoSupersededIds(saveRes);
        const extractedSyms = saveRes && saveRes.causal_lineage && Array.isArray(saveRes.causal_lineage.extracted_symbol_anchors)
          ? saveRes.causal_lineage.extracted_symbol_anchors
          : [];
        symbolAnchors = extractedSyms.map(String);
      }

      const supersededIds = [...autoSuperseded];
      for (const legacyId of pendingLegacyIds) {
        if (!legacyId || legacyId === nodeId || autoSuperseded.has(legacyId)) continue;
        await client.callTool('curate', {
          action: 'link',
          source_id: nodeId,
          target_id: legacyId,
          link_type: 'supersedes',
          scope: opts.scope,
        });
        supersededIds.push(legacyId);
      }

      subsystemResults.push({
        slug: spec.slug,
        title: spec.title,
        status,
        nodeId,
        resolvedFiles,
        missingFiles,
        frames,
        symbolAnchors,
        pendingLegacyIds,
        alreadySupersededLegacyIds,
        supersededIds,
      });
    }

    let coverageAfter = null;
    let readiness = null;
    if (opts.apply) {
      coverageAfter = await client.callTool('session', {
        action: 'status',
        view: 'coverage',
      });
      const hasCommits = Boolean(
        (ingestRes && ingestRes.commits && ingestRes.commits.seen > 0) ||
          (headInfo && headInfo.headReceiptId)
      );
      readiness = await runPostBackfillReadiness(client, {
        repoDir: opts.repo,
        scope: opts.scope,
        activeSubsystems: subsystemResults,
        hasCommits,
      });
    }

    const report = {
      mode: opts.apply ? 'apply' : 'dry-run',
      repo: opts.repo,
      dataDir: opts.dataDir,
      scope: opts.scope,
      binary: binPath,
      mutated: opts.apply,
      audit: {
        pinnedCount: pinnedNodes.length,
        timelineDecisionCount: timelineRes.nodes.length,
        timelineTruncated: timelineRes.truncated,
        uniqueActiveCount: activeById.size,
        missingDecisionWhy,
      },
      coverageBefore,
      ingest: ingestRes,
      headInfo,
      subsystems: subsystemResults,
      coverageAfter,
      readiness,
    };

    if (opts.json) {
      process.stdout.write(`${JSON.stringify(report, null, 2)}\n`);
    } else {
      process.stdout.write(formatHumanReport(report));
    }

    if (opts.apply && readiness && !readiness.allPassed) {
      process.exitCode = 1;
    }
  } finally {
    await client.close();
  }
}

main().catch((err) => {
  process.stderr.write(`Fatal error: ${err && err.stack ? err.stack : err}\n`);
  process.exit(1);
});
