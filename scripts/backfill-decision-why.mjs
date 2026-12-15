#!/usr/bin/env node
// Vestige v7.2.1 Decision-Why & AST Symbol Backfill CLI (dry-run by default; --apply to mutate Strata).

import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const SCRIPT_DIR = path.dirname(fileURLToPath(import.meta.url));
const DECISION_WHY_HEADER = '[DECISION-WHY]';
const HAS_DECISION_WHY_TAG = 'has:decision-why';
const BACKFILL_KEY_PREFIX = 'backfill-key:';
const MACHINE_TAGS = new Set(['commit-receipt', 'commit-receipt-auto', 'git-commit', 'reflex-compaction', 'operator-stop']);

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
    summary: 'Structured Decision-Why completeness gate and offline counterfactual OP-REJECTED-ALT guard across Vestige core, MCP remember writes, Reflex PreToolUse, and native_gate.',
    decision_why: {
      root_cause: 'Summary-only engineering decisions dropped rejected alternatives and failure reasons at write time and during 240-char hook sanitization, allowing agents to re-introduce previously failed mechanisms.',
      invariant: 'Every engineering decision or pattern write must pass DecisionWhy::validate_required with root_cause, invariant, reason-paired rejected_alternatives, and verification, emit has:decision-why and rejected-alt:<token> tags, and enforce pre-edit OP-REJECTED-ALT checks across Reflex and native_gate.',
      rejected_alternatives: [
        { alternative: 'Allow summary-only writes with `detail_level: "summary"` truncation or optional `decision_why`', why_rejected: 'Drops counterfactual failure rationale before PreToolUse and allows agents to repeat reverted bugs.' },
        { alternative: 'Raw substring matching without `contains_ident_bounded` inside `check_counterfactual_violation`', why_rejected: 'Triggers false-positive OP-REJECTED-ALT denials when a rejected identifier appears inside an unrelated symbol name.' },
      ],
      verification: 'cargo test -p vestige-core decision_why && cargo test -p vestige-mcp remember_unified',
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
    summary: 'Deterministic six-movement Gendlin Focusing protocol, Clearing-a-Space titrated crux inventory, and curate focus dispatch inside cognitive_kernel.',
    decision_why: {
      root_cause: 'Agents entered structure-bound leafing loops on repeated unresolved failures and rushed premature closure without checking candidate handles against falsifying concrete facets.',
      invariant: 'Focusing inventories and all six movements must operate strictly over exact Strata handles, concrete EvidenceFacet witnesses, and execution receipts via clear_a_space and execute_focusing_movement without embeddings or closure over unreconciled talk-back.',
      rejected_alternatives: [
        { alternative: 'Auto-close candidate handles via `PrematureClosure` text heuristics or embedding similarity', why_rejected: 'Violates Strata determinism and seals ungrounded formulations while counter-facets still fail.' },
        { alternative: 'Permit reusing rejected phrasings without raising `ReusedRejectedHandle`', why_rejected: 'Permits infinite structure-bound leafing loops over phrasing already proven inadequate against the DirectReferent.' },
      ],
      verification: 'cargo test -p vestige-core focusing && cargo test -p vestige-mcp --test gendlin_focusing_stdio',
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
    summary: 'Unified MissionContract capture and Stop verification in vestige-rules, Bartlett anomaly pins across PreCompact and PostCompact, TurnLedger enforcement, and audit_stop_output.',
    decision_why: {
      root_cause: 'Duplicated mission parsers across binaries caused false MISSION-INCOMPLETE stop blocks on prose substrings and auto-projected AGENTS.md diffs, while LLM compaction smoothed away rare handles, OP rule codes, and file:line anchors.',
      invariant: 'All binaries must share vestige-rules MissionContract word-boundary parsing with zero-delta exclusion of auto-projected markdown blocks, preserve exact handles and Bartlett anomaly pins across compaction, and gate Stop output through audit_stop_output.',
      rejected_alternatives: [
        { alternative: 'Duplicate regex mission parsers or count raw `git diff --numstat` without stripping `vestige:projection:begin`', why_rejected: 'Triggered false-positive Stop blocks on prose discussions and auto-projected AGENTS.md updates.' },
        { alternative: 'Rely on prose compaction summaries without `extract_bartlett_anomaly_pins`', why_rejected: 'LLM schema-smoothing silently drops rare memory ids, OP codes, and exact commit SHAs across compaction boundaries.' },
      ],
      verification: 'cargo test -p vestige-rules mission && cargo test -p vestige-mcp --test closed_loop_cognitive_kernel',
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
    summary: 'Frozen deterministic Q16.16 Total-Recall retrieval pipeline with deny_unknown_fields leak guards and GhostCurrent Kirchhoff-MDL multi-hop arithmetic.',
    decision_why: {
      root_cause: 'Ad-hoc ranking drift, benchmark-label leakage across struct boundaries, or vector/embedding fallbacks destabilize deterministic Q16.16 retrieval scores and break audited benchmarks.',
      invariant: 'Keep retrieval strictly deterministic and leak-guarded via deny_unknown_fields, Q16.16 fixed-point Kirchhoff-MDL arithmetic in run_ghostcurrent_mdl_q16, and exact-token scoring with zero embeddings, vectors, or benchmark-specific branches.',
      rejected_alternatives: [
        { alternative: 'Introduce dense `embedding_cosine` or `vector_search` reranking inside `crates/vestige-core/src/retrieval`', why_rejected: 'Breaks deterministic local arithmetic, introduces model drift, and violates the Strata retrieval contract.' },
        { alternative: 'Remove `deny_unknown_fields` on `Turn` or `RankRequest` input structs', why_rejected: 'Allows benchmark labels to cross the parse boundary and contaminate retrieval evaluation.' },
      ],
      verification: 'cargo test -p vestige-core retrieval && bash scripts/hardcode_scan.sh',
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
    summary: 'Shared deterministic hard-gate policy engine consumed identically across Antigravity and 23 other IDE/CLI hook bridges with zero PreToolUse passive whispers and strict Call Coach key protection.',
    decision_why: {
      root_cause: 'Divergent per-runtime hook scripts allowed fail-open blind-read bypasses, passive PreToolUse whispers that bloated prompts, and learned Call Coach alias rules that overwrote valid MCP parameters.',
      invariant: 'Both agy-bridge.cjs and vestige-bridge.cjs must delegate PreToolUse and Stop enforcement to shared hard-gates.cjs with CAUSAL-FIRST, STALE-GREEN, and OP-TRIFECTA-EGRESS hard gates, zero passive PreToolUse whispers, and strict VALID_TOOL_KEYS protection in reflex.cjs.',
      rejected_alternatives: [
        { alternative: 'Emit passive `additionalContext` nudges on every `PreToolUse` allow path', why_rejected: 'Consumes prompt context without enforcing compliance while leaving blind-read and unanchored-edit drift open.' },
        { alternative: 'Allow `saveLearnedCoachRule` to rewrite canonical fields listed in `VALID_TOOL_KEYS`', why_rejected: 'Corrupts valid MCP arguments such as rewriting precedent.limit into an unrelated action field.' },
      ],
      verification: 'node --test packages/vestige-init/test/hard-gate-compliance-gauntlet.test.js packages/vestige-init/test/agent-compliance-monster-e2e.test.js',
    },
  },
];

function printUsage() {
  process.stdout.write([
    'Usage: node scripts/backfill-decision-why.mjs [OPTIONS]', '',
    'Audits and upgrades a Strata store with v7.2.1 [DECISION-WHY] subsystem records',
    'and AST symbol handles. Runs in read-only DRY-RUN mode unless --apply is passed.', '',
    'Options:',
    '  --apply             Execute repo ingest, Decision-Why saves, legacy supersession, and readiness checks',
    '  --data-dir <dir>    Target Strata data directory (default: $VESTIGE_DATA_DIR or ~/.vestige/store)',
    '  --repo <dir>        Target git checkout path (default: repo root or cwd)',
    '  --bin <path>        Explicit vestige-mcp binary path',
    '  --scope <scope>     Strata namespace scope (default: user)',
    '  --json              Emit machine-readable JSON summary report on stdout',
    '  -h, --help          Show this usage help and exit 0', '',
  ].join('\n'));
}

const expandHome = (p) => (!p || typeof p !== 'string' ? p : p === '~' ? os.homedir() : /^~[\\/]/.test(p) ? path.join(os.homedir(), p.slice(2)) : p);

function parseCliArgs(argv) {
  const opts = { apply: false, dataDir: '', repo: '', bin: '', scope: 'user', json: false, help: false };
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === '--help' || arg === '-h') return { ...opts, help: true };
    if (arg === '--apply') { opts.apply = true; continue; }
    if (arg === '--json') { opts.json = true; continue; }
    const eq = arg.indexOf('='), flag = eq >= 0 ? arg.slice(0, eq) : arg;
    const val = () => {
      const v = eq >= 0 ? arg.slice(eq + 1) : argv[++i];
      if (!v || (eq < 0 && v.startsWith('--'))) throw new Error(`Missing value for ${flag}`);
      return v;
    };
    if (flag === '--data-dir') opts.dataDir = val();
    else if (flag === '--repo') opts.repo = val();
    else if (flag === '--bin') opts.bin = val();
    else if (flag === '--scope') opts.scope = val().trim();
    else throw new Error(`Unknown option: ${arg}`);
  }
  if (!opts.scope) throw new Error('--scope must be a non-empty string');
  const defaultRepo = fs.existsSync(path.join(SCRIPT_DIR, '..', '.git')) ? path.resolve(SCRIPT_DIR, '..') : process.cwd();
  const envData = (process.env.VESTIGE_DATA_DIR || '').trim();
  opts.repo = path.resolve(expandHome(opts.repo || defaultRepo));
  opts.dataDir = path.resolve(expandHome(opts.dataDir || (envData ? envData : path.join(os.homedir(), '.vestige', 'store'))));
  if (opts.bin) opts.bin = path.resolve(expandHome(opts.bin));
  return opts;
}

function pickNewestExisting(paths) {
  const found = [];
  for (const p of paths) {
    if (!p) continue;
    try { const st = fs.statSync(p); if (st.isFile()) found.push({ p, m: st.mtimeMs }); } catch {}
  }
  return found.sort((a, b) => b.m - a.m)[0]?.p || null;
}

function discoverVestigeMcpBin(explicitBin, repoDir) {
  const exe = process.platform === 'win32' ? 'vestige-mcp.exe' : 'vestige-mcp';
  const isFile = (p) => fs.existsSync(p) && fs.statSync(p).isFile();
  if (explicitBin) {
    if (isFile(explicitBin)) return explicitBin;
    throw new Error(`Explicit --bin path does not exist: ${explicitBin}`);
  }
  const checked = [];
  const envBin = (process.env.VESTIGE_MCP_BIN || '').trim();
  if (envBin) {
    const res = path.resolve(expandHome(envBin));
    checked.push(res);
    if (isFile(res)) return res;
  }
  const cargoDir = (process.env.CARGO_TARGET_DIR || '').trim();
  for (const group of [
    cargoDir ? [path.join(path.resolve(expandHome(cargoDir)), 'debug', exe), path.join(path.resolve(expandHome(cargoDir)), 'release', exe)] : [],
    [path.join(repoDir, 'target', 'debug', exe), path.join(repoDir, 'target', 'release', exe)],
    [path.join(os.homedir(), '.vestige', 'bin', exe)],
  ]) {
    checked.push(...group);
    const hit = pickNewestExisting(group);
    if (hit) return hit;
  }
  throw new Error(`Could not locate ${exe}. Pass --bin <path> or set VESTIGE_MCP_BIN or CARGO_TARGET_DIR. Checked: ${checked.join(', ')}`);
}

function extractToolPayload(result) {
  if (!result || typeof result !== 'object') return result;
  if (result.structuredContent !== undefined) return result.structuredContent;
  const text = Array.isArray(result.content) && typeof result.content[0]?.text === 'string' ? result.content[0].text : '';
  if (!text) return result;
  try { return JSON.parse(text); } catch { return text; }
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
        if (t && this.stderrLines.push(t) > 40) this.stderrLines.shift();
      }
    });
    const rejectAll = (reason) => {
      this.closed = true;
      for (const [, e] of this.pending) { clearTimeout(e.timer); e.reject(new Error(reason)); }
      this.pending.clear();
    };
    child.on('error', (err) => rejectAll(`vestige-mcp process error: ${err.message}`));
    child.on('exit', (code, sig) => {
      const tail = this.stderrLines.length ? ` | stderr: ${this.stderrLines.slice(-6).join(' ; ')}` : '';
      rejectAll(`vestige-mcp exited early with code=${code} signal=${sig}${tail}`);
    });
  }

  static async open({ binPath, dataDir }) {
    const child = spawn(binPath, ['--control-plane', '--no-http', '--data-dir', dataDir], {
      stdio: ['pipe', 'pipe', 'pipe'],
      env: { ...process.env, VESTIGE_DASHBOARD_ENABLED: 'false', VESTIGE_HTTP_ENABLED: '0', VESTIGE_AUTOPILOT_ENABLED: '0' },
    });
    const client = new McpStdioClient(child);
    await client.rpc('initialize', { protocolVersion: '2024-11-05', capabilities: {}, clientInfo: { name: 'vestige-backfill-decision-why', version: '7.2.0' } }, 30000);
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
    msg.error ? entry.reject(new Error(`JSON-RPC error: ${typeof msg.error === 'object' ? JSON.stringify(msg.error) : msg.error}`)) : entry.resolve(msg.result);
  }

  rpc(method, params, timeoutMs = 45000) {
    if (this.closed) return Promise.reject(new Error('vestige-mcp stdio connection is closed'));
    const id = (this.seq += 1);
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => { this.pending.delete(id); reject(new Error(`Timeout after ${timeoutMs}ms waiting for ${method}`)); }, timeoutMs);
      this.pending.set(id, { resolve, reject, timer });
      this.child.stdin.write(`${JSON.stringify({ jsonrpc: '2.0', id, method, params })}\n`, (err) => {
        if (err) { clearTimeout(timer); this.pending.delete(id); reject(err); }
      });
    });
  }

  async callTool(name, args, timeoutMs = 45000) {
    const result = await this.rpc('tools/call', { name, arguments: args }, timeoutMs);
    const parsed = extractToolPayload(result);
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

const nodeTypeOf = (n) => String(n?.nodeType || n?.type || '').toLowerCase();
const tagsOf = (n) => (Array.isArray(n?.tags) ? n.tags.map(String) : []);
const symbolTagsOf = (n) => tagsOf(n).filter((t) => t.startsWith('symbol:'));
const hasDecisionWhy = (n) => Boolean(n && typeof n === 'object' && (tagsOf(n).includes(HAS_DECISION_WHY_TAG) || String(n.content || '').includes(DECISION_WHY_HEADER)));
const isMachineRecord = (n) => nodeTypeOf(n) === 'event' || tagsOf(n).some((t) => MACHINE_TAGS.has(t));

function isLegacySummaryCandidate(node) {
  if (!node?.id || node.currentlyValid === false || hasDecisionWhy(node) || isMachineRecord(node)) return false;
  const tags = tagsOf(node), kind = nodeTypeOf(node);
  return !tags.some((t) => t.startsWith(BACKFILL_KEY_PREFIX)) && (kind === 'decision' || kind === 'pattern' || tags.includes('pinned'));
}

function contentMentionsExactPath(content, relPath) {
  if (!content || !relPath) return false;
  const hay = String(content).replace(/\\/g, '/'), isBnd = (c) => !c || !/[A-Za-z0-9_./-]/.test(c);
  for (let from = 0, idx; (idx = hay.indexOf(relPath, from)) >= 0; from = idx + 1) {
    if (isBnd(hay[idx - 1]) && isBnd(hay[idx + relPath.length])) return true;
  }
  return false;
}

function matchedFilesForNode(node, resolvedFiles) {
  const tagSet = new Set(tagsOf(node).filter((t) => t.startsWith('file:')).map((t) => t.slice(5)));
  const content = typeof node.content === 'string' ? node.content : '';
  return resolvedFiles.filter((p) => tagSet.has(p) || contentMentionsExactPath(content, p));
}

async function recallAllByHandle(client, handle, scope, pageSize = 100) {
  const collected = [], seenIds = new Set();
  for (let page = 0, offset = 0; page < 50; page += 1) {
    const res = await client.callTool('recall', { handle, detail_level: 'full', limit: pageSize, offset, scope });
    if (!res || res.error === 'handle_required' || !Array.isArray(res.nodes)) break;
    for (const n of res.nodes) if (n?.id && !seenIds.has(n.id)) { seenIds.add(n.id); collected.push(n); }
    if (typeof res.next?.offset !== 'number' || !res.nodes.length) break;
    offset = res.next.offset;
  }
  return collected;
}

async function queryTimelineDecisions(client) {
  const res = await client.callTool('session', { action: 'status', view: 'timeline', node_type: 'decision', detail_level: 'full', start: '1970-01-01T00:00:00Z', limit: 200 });
  const nodes = (Array.isArray(res?.timeline) ? res.timeline : [])
    .flatMap((d) => (Array.isArray(d?.memories) ? d.memories : []))
    .filter((m) => m?.id && m.currentlyValid !== false);
  return { nodes, truncated: Boolean(res?.truncated) };
}

async function findExistingSupersedingIds(client, targetId, scope) {
  const res = await client.callTool('recall', { handle: targetId, detail_level: 'brief', limit: 1, scope });
  const ids = (Array.isArray(res?.neighbors) ? res.neighbors : [])
    .filter((e) => e?.link_type === 'supersedes' && e.to === targetId && e.from)
    .map((e) => e.from);
  return [...new Set(ids)];
}

function resolveSubsystemAnchors(spec, repoDir) {
  const resolvedFiles = [], missingFiles = [], frames = [];
  for (const anchor of spec.anchors) {
    const normRel = anchor.path.replace(/\\/g, '/').replace(/^\.\//, '');
    const abs = path.join(repoDir, normRel);
    let isFile = false;
    try { isFile = fs.statSync(abs).isFile(); } catch {}
    if (!isFile) { missingFiles.push(normRel); continue; }
    resolvedFiles.push(normRel);
    const raw = fs.readFileSync(abs, 'utf8');
    const lines = raw ? raw.split(/\r?\n/) : [''];
    const total = Math.max(1, lines.length > 1 && lines[lines.length - 1] === '' ? lines.length - 1 : lines.length);
    let added = false;
    for (const [rawS, rawE] of anchor.ranges) {
      const start = rawS > total ? 1 : rawS;
      const end = rawS > total ? total : Math.min(Math.max(rawE, start), total);
      const frame = start === end ? `${normRel}:${start}` : `${normRel}:${start}-${end}`;
      if (!frames.includes(frame)) { frames.push(frame); added = true; }
      if (rawS > total) break;
    }
    if (!added) frames.push(`${normRel}:1-${total}`);
  }
  return { resolvedFiles, missingFiles, frames };
}

async function discoverLegacyMatchesForFiles(client, resolvedFiles, scope, knownNodesById) {
  const byId = new Map();
  for (const relPath of resolvedFiles) {
    for (const n of await recallAllByHandle(client, `file:${relPath}`, scope, 100)) {
      if (isLegacySummaryCandidate(n)) byId.set(n.id, n);
    }
  }
  for (const n of knownNodesById.values()) {
    if (isLegacySummaryCandidate(n) && matchedFilesForNode(n, resolvedFiles).length) byId.set(n.id, n);
  }
  const list = [];
  for (const n of byId.values()) {
    list.push({
      id: n.id,
      nodeType: nodeTypeOf(n),
      sharedFiles: matchedFilesForNode(n, resolvedFiles),
      existingSupersedingIds: await findExistingSupersedingIds(client, n.id, scope),
    });
  }
  return list.sort((a, b) => a.id.localeCompare(b.id));
}

async function ensureHeadCommitIngested(client, repoDir, scope, ingestRes) {
  const headSha = typeof ingestRes?.repo?.head === 'string' ? ingestRes.repo.head.trim() : '';
  if (!headSha) return { headSha: null, headReceiptId: null, mergeIngested: false };
  const existing = await recallAllByHandle(client, `commit:${headSha}`, scope, 5);
  if (existing.length) return { headSha, headReceiptId: existing[0].id, mergeIngested: false };
  const targeted = await client.callTool('session', {
    action: 'codebase',
    params: { action: 'ingest_repo', repoPath: repoDir, scope, rev: headSha, dryRun: false, limit: 1 },
  }, 120000);
  const after = await recallAllByHandle(client, `commit:${headSha}`, scope, 5);
  return { headSha, headReceiptId: after[0]?.id || targeted?.nodeIds?.[0] || null, mergeIngested: true };
}

function collectAutoSupersededIds(saveRes) {
  const ids = new Set();
  for (const entry of Array.isArray(saveRes?.intake_compile) ? saveRes.intake_compile : []) {
    for (const id of entry?.report?.auto_superseded_ids || []) ids.add(String(id));
  }
  for (const link of Array.isArray(saveRes?.links) ? saveRes.links : []) {
    if (link?.kind === 'supersedes' && link.target) ids.add(String(link.target));
  }
  return ids;
}

async function runPostBackfillReadiness(client, { repoDir, scope, activeSubsystems, hasCommits }) {
  const anchoredTargets = [], activeNodeIds = [], sampleSymbols = [];
  for (const item of activeSubsystems) {
    if (!item.nodeId) continue;
    activeNodeIds.push({ slug: item.slug, nodeId: item.nodeId });
    for (const p of item.resolvedFiles) if (!anchoredTargets.includes(p)) anchoredTargets.push(p);
    for (const s of item.symbolAnchors) if (sampleSymbols.length < 5 && !sampleSymbols.includes(s)) sampleSymbols.push(s);
  }
  const checks = { allPassed: true, fence: null, nodeWalks: [], symbolWalks: [], failures: [] };
  const fail = (msg) => { checks.allPassed = false; checks.failures.push(msg); };
  if (!anchoredTargets.length) { fail('No core subsystem files existed in --repo to anchor or verify.'); return checks; }

  const fenceRes = await client.callTool('causal_walk', { action: 'fence', repoPath: repoDir, scope, targets: anchoredTargets });
  const fenceList = Array.isArray(fenceRes?.fences) ? fenceRes.fences : [];
  const perFile = anchoredTargets.map((target) => {
    const row = fenceList.find((f) => f?.path === target);
    const dwGuards = (Array.isArray(row?.guarding_records) ? row.guarding_records : [])
      .filter((g) => Boolean(g?.decision_why) || (Array.isArray(g?.tags) && g.tags.includes(HAS_DECISION_WHY_TAG)));
    const passed = Boolean(row?.severity === 'CRITICAL_FENCE' && dwGuards.length > 0);
    if (!passed) fail(`Fence check failed for ${target}: severity=${row?.severity || 'MISSING'} dwGuards=${dwGuards.length}`);
    return { path: target, severity: row ? row.severity : 'MISSING', decisionWhyGuardCount: dwGuards.length, passed };
  });
  if (!fenceRes || fenceRes.severity !== 'CRITICAL_FENCE' || fenceRes.blocked_by_zombie) {
    fail(`Top-level fence check failed: severity=${fenceRes?.severity || 'NONE'} blocked_by_zombie=${Boolean(fenceRes?.blocked_by_zombie)}`);
  }
  checks.fence = { severity: fenceRes?.severity || 'NONE', blockedByZombie: Boolean(fenceRes?.blocked_by_zombie), targetsChecked: anchoredTargets.length, perFile };

  for (const { slug, nodeId } of activeNodeIds) {
    const w = await client.callTool('causal_walk', { action: 'walk', from_handle: nodeId, scope });
    const causesCount = Array.isArray(w?.causes) ? w.causes.length : 0, needsReport = Boolean(w?.needs_report);
    const passed = !needsReport && (!hasCommits || causesCount > 0);
    checks.nodeWalks.push({ slug, fromHandle: nodeId, causesCount, needsReport, passed });
    if (!passed) fail(`Walk check failed for ${nodeId} [${slug}]: causes=${causesCount} needsReport=${needsReport}`);
  }
  for (const fromHandle of sampleSymbols) {
    const w = await client.callTool('causal_walk', { action: 'walk', from_handle: fromHandle, scope });
    const causesCount = Array.isArray(w?.causes) ? w.causes.length : 0, needsReport = Boolean(w?.needs_report);
    checks.symbolWalks.push({ fromHandle, causesCount, needsReport, passed: !needsReport });
    if (needsReport) fail(`Symbol walk check failed for ${fromHandle}: needsReport=${needsReport}`);
  }
  return checks;
}

function formatHumanReport(report) {
  const cb = report.coverageBefore, ca = report.coverageAfter, ing = report.ingest;
  const out = [
    `Vestige v7.2.1 Decision-Why Backfill [${report.mode === 'apply' ? 'APPLY' : 'DRY-RUN'}]`,
    `  repo:     ${report.repo}`, `  dataDir:  ${report.dataDir}`, `  scope:    ${report.scope}`, `  binary:   ${report.binary}`, '',
    '1. Active Record Audit',
    `  pinned nodes scanned:            ${report.audit.pinnedCount}`,
    `  decision timeline nodes scanned: ${report.audit.timelineDecisionCount}`,
    `  unique active nodes audited:     ${report.audit.uniqueActiveCount}`,
    `  lacking [DECISION-WHY]:          ${report.audit.missingDecisionWhy.length}`,
    ...report.audit.missingDecisionWhy.slice(0, 20).map((i) => `    - ${i.id} [${i.nodeType}] ${i.preview}`),
    ...(report.audit.missingDecisionWhy.length > 20 ? [`    ... and ${report.audit.missingDecisionWhy.length - 20} more`] : []),
    '', '2. AST Symbol & Coverage Status',
    `  before: totalNodes=${cb.totalNodes} anchoredNodes=${cb.anchoredNodes} anchorCoveragePct=${cb.anchorCoveragePct}`,
    ...(ing ? [`  ingest_repo dryRun=${ing.dryRun}: seen=${ing.commits.seen} new=${ing.commits.new} created=${ing.commits.created} alreadyIngested=${ing.commits.alreadyIngested} symbolEdges=${ing.edges.symbols} totalEdges=${ing.edges[ing.dryRun ? 'wouldRecord' : 'recorded']}`] : []),
    ...(ca ? [`  after:  totalNodes=${ca.totalNodes} anchoredNodes=${ca.anchoredNodes} anchorCoveragePct=${ca.anchorCoveragePct}`] : []),
    '', '3. Core v7.2.1 Subsystem Upgrade Manifest',
  ];
  for (const sub of report.subsystems) {
    const sup = sub.supersededIds.length ? ` superseded=[${sub.supersededIds.join(',')}]` : sub.pendingLegacyIds.length ? ` wouldSupersede=[${sub.pendingLegacyIds.join(',')}]` : '';
    out.push(`  - [${sub.status}] ${sub.slug} :: ${sub.resolvedFiles.length}/${sub.resolvedFiles.length + sub.missingFiles.length} files${sub.nodeId ? ` node=${sub.nodeId}` : ''}${sup}`);
    if (sub.missingFiles.length) out.push(`      absent in --repo: ${sub.missingFiles.join(', ')}`);
  }
  out.push('');
  if (report.mode === 'dry-run') {
    out.push('Dry-run complete: zero mutations written to Strata. Re-run with --apply to execute.');
  } else {
    const r = report.readiness;
    out.push('4. Post-Backfill Readiness Report');
    if (r.fence) {
      out.push(`  fence:  severity=${r.fence.severity} blockedByZombie=${r.fence.blockedByZombie} targets=${r.fence.targetsChecked}`);
      for (const f of r.fence.perFile) out.push(`    - ${f.passed ? 'PASS' : 'FAIL'} ${f.path} severity=${f.severity} dwGuards=${f.decisionWhyGuardCount}`);
    }
    for (const w of r.nodeWalks) out.push(`  walk:   ${w.passed ? 'PASS' : 'FAIL'} ${w.fromHandle} [${w.slug}] causes=${w.causesCount}`);
    for (const s of r.symbolWalks) out.push(`  symbol: ${s.passed ? 'PASS' : 'FAIL'} ${s.fromHandle} causes=${s.causesCount}`);
    out.push(`  status: ${r.allPassed ? 'PASS' : 'FAIL'}`);
    if (!r.allPassed) for (const f of r.failures) out.push(`  error:  ${f}`);
  }
  return `${out.join('\n')}\n`;
}

async function main() {
  let opts;
  try { opts = parseCliArgs(process.argv.slice(2)); } catch (err) {
    process.stderr.write(`Error: ${err.message}\n`); printUsage(); process.exit(2);
  }
  if (opts.help) { printUsage(); process.exit(0); }
  if (!fs.existsSync(opts.repo) || !fs.statSync(opts.repo).isDirectory()) {
    process.stderr.write(`Error: --repo directory does not exist: ${opts.repo}\n`); process.exit(2);
  }
  let binPath;
  try { binPath = discoverVestigeMcpBin(opts.bin, opts.repo); } catch (err) {
    process.stderr.write(`Error: ${err.message}\n`); process.exit(2);
  }

  fs.mkdirSync(opts.dataDir, { recursive: true });
  const client = await McpStdioClient.open({ binPath, dataDir: opts.dataDir });
  try {
    const pinnedNodes = await recallAllByHandle(client, 'pinned', opts.scope, 100);
    const timelineRes = await queryTimelineDecisions(client);
    const activeById = new Map();
    for (const n of [...pinnedNodes, ...timelineRes.nodes]) if (n?.id && n.currentlyValid !== false) activeById.set(n.id, n);

    const missingDecisionWhy = [...activeById.values()]
      .filter((n) => !isMachineRecord(n) && !hasDecisionWhy(n))
      .map((n) => ({ id: n.id, nodeType: nodeTypeOf(n), tags: tagsOf(n), preview: String(n.content || '').replace(/\s+/g, ' ').trim().slice(0, 120) }))
      .sort((a, b) => a.id.localeCompare(b.id));

    const coverageBefore = await client.callTool('session', { action: 'status', view: 'coverage' });
    const ingestRes = await client.callTool('session', {
      action: 'codebase',
      params: { action: 'ingest_repo', repoPath: opts.repo, scope: opts.scope, dryRun: !opts.apply, limit: 50 },
    }, 120000);
    const headInfo = opts.apply ? await ensureHeadCommitIngested(client, opts.repo, opts.scope, ingestRes) : null;

    const subsystemResults = [];
    for (const spec of CORE_SUBSYSTEMS) {
      const { resolvedFiles, missingFiles, frames } = resolveSubsystemAnchors(spec, opts.repo);
      const keyTag = `${BACKFILL_KEY_PREFIX}${spec.slug}`;
      const existingNode = (await recallAllByHandle(client, keyTag, opts.scope, 20)).find((n) => n && n.currentlyValid !== false && hasDecisionWhy(n)) || null;
      const baseEntry = { slug: spec.slug, title: spec.title, resolvedFiles, missingFiles, frames };

      if (!resolvedFiles.length) {
        subsystemResults.push({
          ...baseEntry, status: existingNode ? 'already_present' : 'skipped_no_files', nodeId: existingNode?.id || null,
          symbolAnchors: existingNode ? symbolTagsOf(existingNode) : [], pendingLegacyIds: [], alreadySupersededLegacyIds: [], supersededIds: [],
        });
        continue;
      }

      const legacyMatches = await discoverLegacyMatchesForFiles(client, resolvedFiles, opts.scope, activeById);
      const pendingLegacyIds = [], alreadySupersededLegacyIds = [];
      for (const leg of legacyMatches) {
        (existingNode && leg.existingSupersedingIds.includes(existingNode.id) ? alreadySupersededLegacyIds : pendingLegacyIds).push(leg.id);
      }
      if (!opts.apply) {
        subsystemResults.push({
          ...baseEntry, status: existingNode ? 'already_present' : 'would_create', nodeId: existingNode?.id || null,
          symbolAnchors: existingNode ? symbolTagsOf(existingNode) : [], pendingLegacyIds, alreadySupersededLegacyIds, supersededIds: [],
        });
        continue;
      }

      let nodeId = existingNode?.id || null, status = existingNode ? 'already_present' : 'created';
      let autoSuperseded = new Set(), symbolAnchors = existingNode ? symbolTagsOf(existingNode) : [];
      if (!existingNode) {
        const saveRes = await client.callTool('remember', {
          action: 'save', node_type: 'decision', scope: opts.scope, repo_path: opts.repo, files: resolvedFiles,
          content: `${spec.title}: ${spec.summary} Anchored frames: ${frames.map((f) => `\`${f}\``).join(', ')}.`,
          tags: ['pinned', 'v7.2.1', keyTag, ...spec.extraTags], decision_why: spec.decision_why,
        });
        nodeId = saveRes?.nodeId ? String(saveRes.nodeId) : null;
        if (!nodeId) throw new Error(`remember(action="save") returned no nodeId for ${spec.slug}`);
        autoSuperseded = collectAutoSupersededIds(saveRes);
        symbolAnchors = (saveRes?.causal_lineage?.extracted_symbol_anchors || []).map(String);
      }

      const supersededIds = [...autoSuperseded];
      for (const legacyId of pendingLegacyIds) {
        if (!legacyId || legacyId === nodeId || autoSuperseded.has(legacyId)) continue;
        await client.callTool('curate', { action: 'link', source_id: nodeId, target_id: legacyId, link_type: 'supersedes', scope: opts.scope });
        supersededIds.push(legacyId);
      }
      subsystemResults.push({ ...baseEntry, status, nodeId, symbolAnchors, pendingLegacyIds, alreadySupersededLegacyIds, supersededIds });
    }

    const coverageAfter = opts.apply ? await client.callTool('session', { action: 'status', view: 'coverage' }) : null;
    const readiness = opts.apply
      ? await runPostBackfillReadiness(client, {
          repoDir: opts.repo, scope: opts.scope, activeSubsystems: subsystemResults,
          hasCommits: Boolean(ingestRes?.commits?.seen > 0 || headInfo?.headReceiptId),
        })
      : null;

    const report = {
      mode: opts.apply ? 'apply' : 'dry-run', repo: opts.repo, dataDir: opts.dataDir, scope: opts.scope, binary: binPath, mutated: opts.apply,
      audit: { pinnedCount: pinnedNodes.length, timelineDecisionCount: timelineRes.nodes.length, timelineTruncated: timelineRes.truncated, uniqueActiveCount: activeById.size, missingDecisionWhy },
      coverageBefore, ingest: ingestRes, headInfo, subsystems: subsystemResults, coverageAfter, readiness,
    };
    process.stdout.write(opts.json ? `${JSON.stringify(report, null, 2)}\n` : formatHumanReport(report));
    if (opts.apply && readiness && !readiness.allPassed) process.exitCode = 1;
  } finally {
    await client.close();
  }
}

main().catch((err) => { process.stderr.write(`Fatal error: ${err?.stack || err}\n`); process.exit(1); });
