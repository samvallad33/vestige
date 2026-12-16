#!/usr/bin/env node

const fs = require('fs');
const os = require('os');
const path = require('path');
const crypto = require('crypto');
const http = require('http');
const { spawnSync } = require('child_process');
const story = require('./vestige-story.js');

const PERMIT_NOTE = 'history, not permission. Permits are single-use and cannot be reused or issued through this tool.';
const GENESIS = '0'.repeat(64), DAY_FILE = /^\d{4}-\d{2}-\d{2}\.jsonl$/, DAY_MS = 86400000;
const operatorHome = (env = process.env) => env.OPERATOR_HOME || path.join(os.homedir(), '.operator');

function canonical(value, ascii = true) {
  if (value === null || value === undefined) return 'null';
  if (typeof value === 'string') {
    const text = JSON.stringify(value);
    return ascii ? text.replace(/[\u0080-\uffff]/g, (ch) => `\\u${ch.charCodeAt(0).toString(16).padStart(4, '0')}`) : text;
  }
  if (typeof value === 'number' || typeof value === 'boolean') return String(value);
  if (Array.isArray(value)) return `[${value.map((v) => canonical(v, ascii)).join(',')}]`;
  return `{${Object.keys(value).sort().map((k) => `${canonical(k, ascii)}:${canonical(value[k], ascii)}`).join(',')}}`;
}

const sha256 = (text) => crypto.createHash('sha256').update(text, 'utf8').digest('hex');

function digestOf(record, ascii = true) {
  const body = {};
  for (const key of Object.keys(record)) if (key !== 'digest') body[key] = record[key];
  return sha256(canonical(body, ascii));
}

function rederive(record) {
  if (!record || typeof record.digest !== 'string') return null;
  if (digestOf(record, true) === record.digest) return 'ascii';
  if (/[^\u0000-\u007f]/.test(JSON.stringify(record)) && digestOf(record, false) === record.digest) return 'utf8';
  return null;
}

function readLog(home = operatorHome(), { maxFiles = 400 } = {}) {
  const dir = path.join(home, 'receipts');
  let files;
  try { files = fs.readdirSync(dir).filter((name) => DAY_FILE.test(name)).sort().slice(-maxFiles); } catch { return { dir, files: [], records: [], unreadable: 0, head: '' }; }
  const records = [];
  let unreadable = 0;
  for (const file of files) {
    let text;
    try { text = fs.readFileSync(path.join(dir, file), 'utf8'); } catch { continue; }
    const lines = text.split('\n');
    for (let i = 0; i < lines.length; i++) {
      const line = lines[i].trim();
      if (!line) continue;
      let record;
      try { record = JSON.parse(line); } catch { unreadable++; continue; }
      if (!record || typeof record !== 'object' || Array.isArray(record)) { unreadable++; continue; }
      Object.defineProperty(record, '_file', { value: file, enumerable: false });
      Object.defineProperty(record, '_line', { value: i + 1, enumerable: false });
      records.push(record);
    }
  }
  let head = '';
  try { head = fs.readFileSync(path.join(dir, 'HEAD'), 'utf8').trim(); } catch {}
  return { dir, files, records, unreadable, head };
}

async function verifyChain(log, { slice = 1500, onProgress } = {}) {
  const started = Date.now(), { records } = log, seen = new Map();
  const result = { total: records.length, rederived: 0, notRederived: [], linked: 0, forks: [], breaks: [], genesis: false, headMatches: false, ms: 0 };
  for (let start = 0; start < records.length; start += slice) {
    const end = Math.min(records.length, start + slice);
    for (let i = start; i < end; i++) {
      const r = records[i];
      if (rederive(r)) result.rederived++; else if (result.notRederived.length < 50) result.notRederived.push(i);
      if (i === 0) result.genesis = r.prev === GENESIS;
      else if (r.prev === records[i - 1].digest) result.linked++;
      else if (seen.has(r.prev)) { if (result.forks.length < 50) result.forks.push({ index: i, parent: seen.get(r.prev), ts: r.ts }); }
      else if (result.breaks.length < 50) result.breaks.push({ index: i, ts: r.ts });
      if (typeof r.digest === 'string') seen.set(r.digest, i);
    }
    result.checked = end;
    result.ms = Date.now() - started;
    if (onProgress) onProgress({ ...result });
    if (end < records.length) await new Promise((resolve) => setImmediate(resolve));
  }
  const last = records[records.length - 1];
  result.headMatches = Boolean(last && log.head && log.head === last.digest);
  result.forkCount = records.length - 1 - result.linked - result.breaks.length;
  result.ms = Date.now() - started;
  return result;
}

function forge(log, index, { field = 'decision', value = 'PASS' } = {}) {
  const { records } = log, original = records[index];
  if (!original) return null;
  const edited = { ...original, [field]: value };
  const step1 = { at: index, field, from: original[field], to: value, digestStillMatches: digestOf(edited, true) === original.digest || digestOf(edited, false) === original.digest };
  const resealed = digestOf(edited, true), next = records[index + 1];
  return {
    step1,
    step2: { newDigest: resealed, nextIndex: next ? index + 1 : null, nextStillLinks: next ? next.prev === resealed : null },
    step3: { laterRecords: records.length - 1 - index, headWouldChange: Boolean(log.head) },
  };
}

function ruleCatalog(home = operatorHome(), { python = process.env.OPERATOR_PYTHON || 'python3', timeoutMs = 5000 } = {}) {
  const catalog = new Map();
  const hookBinName = process.platform === 'win32' ? 'vestige-hook.exe' : 'vestige-hook';
  const nativeHook = [process.env.VESTIGE_HOOK_BIN, path.join(os.homedir(), '.vestige', 'bin', hookBinName)].find((p) => p && fs.existsSync(p));
  if (nativeHook) {
    try {
      const run = spawnSync(nativeHook, ['rules'], { encoding: 'utf8', timeout: timeoutMs, env: { ...process.env, OPERATOR_HOME: home }, windowsHide: true });
      if (run.status === 0 && run.stdout) {
        const parsed = JSON.parse(run.stdout);
        for (const r of parsed.rules || []) {
          if (r && typeof r.rule_id === 'string') {
            catalog.set(r.rule_id, { id: r.rule_id, mode: 'STOP', name: r.source_memory_id || r.rule_id, text: String(r.summary || '').trim() });
          }
        }
      }
    } catch {}
  }
  const gate = path.join(home, 'gate', 'operator-gate.py');
  if (catalog.size === 0 && fs.existsSync(gate)) {
    const run = spawnSync(python, [gate, 'status', '--rules'], { encoding: 'utf8', timeout: timeoutMs, env: { ...process.env, OPERATOR_HOME: home } });
    for (const line of String(run.stdout || '').split('\n')) {
      const m = line.match(/^\s+(OP-[A-Z0-9]+)\s+(STOP|SHADOW)\s+(\S+)\s+(.+)$/);
      if (m) catalog.set(m[1], { id: m[1], mode: m[2], name: m[3], text: m[4].trim() });
    }
  }
  try {
    for (const law of JSON.parse(fs.readFileSync(path.join(home, 'commitments.json'), 'utf8')).commitments || []) {
      if (law && typeof law.commitment_id === 'string' && law.state !== 'retired') {
        catalog.set(law.commitment_id, { id: law.commitment_id, mode: 'LAW', name: law.commitment_id, text: String(law.directive || '').trim() });
      }
    }
  } catch {}
  return catalog;
}

const plausible = (v) => typeof v === 'number' && Number.isFinite(v) && v > 1e9 && v < 4.1e9;

function loadPermits(home = operatorHome()) {
  const dir = path.join(home, 'permits');
  let names;
  try { names = fs.readdirSync(dir).sort(); } catch { return []; }
  const permits = [];
  for (const name of names) {
    const m = name.match(/^(.+?)\.json(\.used|\.expired)?$/);
    if (!m) continue;
    let body;
    try { body = JSON.parse(fs.readFileSync(path.join(dir, name), 'utf8')); } catch { continue; }
    if (!body || typeof body !== 'object') continue;
    permits.push({
      action_digest: typeof body.action_digest === 'string' ? body.action_digest : m[1],
      status: m[2] === '.used' ? 'used' : m[2] === '.expired' ? 'expired' : 'active',
      granted: plausible(body.granted) ? body.granted : null,
      expires: plausible(body.expires) ? body.expires : null,
      single_use: body.single_use === true,
      by: typeof body.by === 'string' && /^[\w.@-]{1,24}$/.test(body.by) ? body.by : null,
      stop_receipt: typeof body.stop_receipt === 'string' ? body.stop_receipt : null,
      note: PERMIT_NOTE,
    });
  }
  return permits;
}

const unix = (ts) => { const t = Date.parse(ts); return Number.isNaN(t) ? null : Math.floor(t / 1000); };

function findPermit(permits, record) {
  const ad = record && record.action_digest;
  if (typeof ad !== 'string') return null;
  const same = permits.filter((p) => p.action_digest === ad);
  const named = same.find((p) => p.stop_receipt && p.stop_receipt === record.digest);
  if (named) return named;
  const ts = unix(record.ts);
  if (ts === null) return null;
  let best = null, bestAt = null;
  const answering = record.decision === 'ALLOW' || record.decision === 'PERMIT_GRANTED';
  for (const p of same) {
    if (p.granted === null) continue;
    const g = Math.floor(p.granted);
    if (answering) { if (g <= ts && (bestAt === null || g > bestAt)) { best = p; bestAt = g; } }
    else if (g >= ts && !p.stop_receipt && (bestAt === null || g < bestAt)) { best = p; bestAt = g; }
  }
  return best;
}

function matchesRule(record, needle) {
  const low = String(needle).toLowerCase(), hit = (v) => typeof v === 'string' && v.toLowerCase().includes(low);
  return hit(record.rule) || hit(record.commitment) || (Array.isArray(record.commitments) && record.commitments.some(hit));
}

function precedentSummary(records, { rule, sinceDays, now = Date.now() }) {
  const cutoff = Math.floor(now / 1000) - sinceDays * 86400;
  let stops = 0, permitted = 0;
  for (const r of records) {
    const ts = unix(r.ts);
    if (ts === null || ts < cutoff || (rule && !matchesRule(r, rule))) continue;
    if (r.decision === 'STOP') stops++;
    else if (r.decision === 'ALLOW' && r.via === 'permit') permitted++;
  }
  return `${stops} stop${stops === 1 ? '' : 's'} in the last ${sinceDays}d${permitted ? `, ${permitted} permit${permitted === 1 ? '' : 's'} used` : ''}`;
}

const ruleKeyOf = (r) => String(r.commitment || r.rule || '');
const dayKey = (ts) => new Date(ts).toISOString().slice(0, 10);

function caseLaw(records, index, catalog) {
  const record = records[index], key = ruleKeyOf(record), cases = [];
  for (let i = 0; i < records.length; i++) if (records[i].decision === 'STOP' && ruleKeyOf(records[i]) === key) cases.push(i);
  const firstIndex = cases.find((i) => !Number.isNaN(Date.parse(records[i].ts))) ?? cases[0], first = records[firstIndex];
  const sources = {}, days = new Map();
  let sameAction = 0;
  for (const i of cases) {
    const r = records[i], src = String(r.source || 'unknown').toLowerCase();
    sources[src] = (sources[src] || 0) + 1;
    const t = Date.parse(r.ts);
    if (!Number.isNaN(t)) days.set(dayKey(t), (days.get(dayKey(t)) || 0) + 1);
    if (record.action_digest && r.action_digest === record.action_digest) sameAction++;
  }
  const rule = catalog.get(key) || (record.rule ? { id: key, mode: 'STOP', name: record.rule, text: '' } : { id: key, mode: 'LAW', name: key, text: '' });
  const firstTs = Date.parse(first.ts);
  return {
    key, rule, count: cases.length, position: cases.indexOf(index) + 1, sameAction,
    first: { ts: Number.isNaN(firstTs) ? null : firstTs, source: String(first.source || '').toLowerCase(), digest16: String(first.digest || '').slice(0, 16), isThis: firstIndex === index },
    sources: Object.entries(sources).sort((a, b) => b[1] - a[1]),
    days: [...days.entries()].sort((a, b) => (a[0] < b[0] ? -1 : 1)),
    caseIndexes: cases,
  };
}

const TOOL_LABEL = (t) => String(t || '?').replace(/^mcp__([^_]+(?:_[^_]+)*)__/, 'mcp:').replace(/[^\w.:-]/g, '').slice(0, 18) || '?';

function aftermath(records, index, { limit = 40 } = {}) {
  const record = records[index], session = record.session, next = [], later = [];
  let calls = 0, retried = 0, retriedStopped = 0;
  if (session) {
    for (let i = index + 1; i < records.length; i++) {
      const r = records[i];
      if (r.session !== session || !['PASS', 'STOP', 'SHADOW_STOP', 'ALLOW', 'SHADOW_TASTE'].includes(r.decision)) continue;
      calls++;
      const same = Boolean(record.action_digest) && r.action_digest === record.action_digest;
      if (same) { retried++; if (r.decision === 'STOP') retriedStopped++; }
      if (next.length < limit) next.push({ tool: TOOL_LABEL(r.tool), decision: r.decision, same, dt: Math.max(0, Math.round((Date.parse(r.ts) - Date.parse(record.ts)) / 1000)) });
    }
  }
  if (record.action_digest) {
    for (let i = index + 1; i < records.length; i++) {
      const r = records[i];
      if (r.session === session || r.action_digest !== record.action_digest || !['STOP', 'ALLOW', 'PASS', 'SHADOW_STOP'].includes(r.decision)) continue;
      later.push({ ts: Date.parse(r.ts), source: String(r.source || '').toLowerCase(), decision: r.decision, session8: String(r.session || '').slice(0, 8) });
    }
  }
  return { session8: String(session || '').slice(0, 8), calls, next, retried, retriedStopped, later: later.slice(-12), laterCount: later.length, laterSessions: new Set(later.map((l) => l.session8)).size };
}

function eligibleCases(log, { includeCanary = true, home, user } = {}) {
  const out = [];
  for (let i = log.records.length - 1; i >= 0; i--) {
    if (log.records[i].decision !== 'STOP') continue;
    const s = story.storyFromReceipt(log.records[i], { includeCanary, home, user });
    if (s) out.push({ index: i, story: s });
  }
  return out;
}

function caseNumber(log, index) {
  let n = 0;
  for (let i = 0; i <= index; i++) if (log.records[i].decision === 'STOP') n++;
  return n;
}

function buildCase(log, index, { catalog = new Map(), permits = [], home, user, now = Date.now() } = {}) {
  const record = log.records[index];
  const s = story.storyFromReceipt(record, { includeCanary: true, home, user });
  if (!s) return null;
  s.chainChecked = index > 0 && record.prev === log.records[index - 1].digest && Boolean(rederive(record));
  const law = caseLaw(log.records, index, catalog), permit = findPermit(permits, record);
  const sinceDays = law.first.ts ? Math.min(365, Math.max(1, Math.ceil((now - law.first.ts) / DAY_MS) + 1)) : 30;
  return {
    index, story: s, number: caseNumber(log, index),
    totalStops: log.records.reduce((n, r) => n + (r.decision === 'STOP' ? 1 : 0), 0),
    position: index + 1, total: log.records.length, digest: record.digest, prev: record.prev,
    actionDigest: typeof record.action_digest === 'string' ? record.action_digest : '',
    session8: String(record.session || '').slice(0, 8), file: record._file, line: record._line,
    neighbours: [-3, -2, -1, 0, 1, 2].map((d) => log.records[index + d]).filter(Boolean).map((r) => ({
      position: log.records.indexOf(r) + 1, digest16: String(r.digest || '').slice(0, 16), prev16: String(r.prev || '').slice(0, 16), decision: r.decision, ok: Boolean(rederive(r)),
    })),
    law,
    permit: permit ? { status: permit.status, granted: permit.granted, by: permit.by, singleUse: permit.single_use, named: permit.stop_receipt === record.digest } : null,
    permitsUsedForRule: log.records.filter((r) => r.decision === 'ALLOW' && r.via === 'permit' && ruleKeyOf(r) === law.key).length,
    aftermath: aftermath(log.records, index),
    precedent: { call: `precedent(rule="${law.key}", since="${sinceDays}d")`, answer: precedentSummary(log.records, { rule: law.key, sinceDays, now }) },
    recall: `recall(handle: "op-receipt-${String(record.digest).slice(0, 16)}")`,
  };
}

function apiBase(env = process.env) {
  try {
    const url = new URL(env.VESTIGE_API || 'http://127.0.0.1:3927');
    return (url.protocol === 'http:' && ['127.0.0.1', 'localhost', '[::1]', '::1'].includes(url.hostname)) ? url : null;
  } catch { return null; }
}

function getJSON(base, pathname, timeoutMs) {
  return new Promise((resolve) => {
    let settled = false;
    const done = (v) => { if (!settled) { settled = true; clearTimeout(timer); resolve(v); } };
    const req = http.get({ hostname: base.hostname.replace(/^\[|\]$/g, ''), port: base.port || 80, path: pathname, timeout: timeoutMs, headers: { accept: 'application/json' } }, (res) => {
      let body = '';
      res.setEncoding('utf8');
      res.on('data', (chunk) => { body += chunk; if (body.length > 2_000_000) { req.destroy(); done(null); } });
      res.on('end', () => { if (res.statusCode !== 200) return done(null); try { done(JSON.parse(body)); } catch { done(null); } });
      res.on('error', () => done(null));
    });
    const timer = setTimeout(() => { req.destroy(); done(null); }, timeoutMs);
    req.on('timeout', () => { req.destroy(); done(null); });
    req.on('error', () => done(null));
    req.on('close', () => done(null));
  });
}

const unit = (v) => { const n = Number(v); return Number.isFinite(n) && n >= 0 && n <= 1 ? n : null; };
const memoryView = (m) => (m && typeof m === 'object' && /^(mem-[0-9a-f]{16}|[0-9a-f-]{36})$/.test(String(m.id || ''))
  ? { id: String(m.id), type: String(m.nodeType || '').replace(/[^\w-]/g, '').slice(0, 16), retention: unit(m.retentionStrength), retrieval: unit(m.retrievalStrength), storage: unit(m.storageStrength), reviews: Number(m.reviewCount) || 0, createdAt: Date.parse(m.createdAt) || null, digestAgrees: null, content: String(m.content || '') }
  : null);

async function memoryOf(theCase, { env = process.env, timeoutMs = 1500 } = {}) {
  const base = apiBase(env);
  if (!base) return { reachable: false, reason: 'not-loopback' };
  const d16 = String(theCase.digest).slice(0, 16);
  const tag = (t) => `/api/memories?tag=${encodeURIComponent(t)}&limit=1`;
  const [health, stop, rule, under] = await Promise.all([
    getJSON(base, '/api/health', timeoutMs), getJSON(base, tag(`op-receipt-${d16}`), timeoutMs),
    getJSON(base, tag(`op-rule-${theCase.law.key}`), timeoutMs), getJSON(base, tag(theCase.law.key), timeoutMs),
  ]);
  if (!health) return { reachable: false, reason: 'no-answer', where: `${base.hostname}:${base.port || 80}` };
  const stopMemory = memoryView(stop && Array.isArray(stop.memories) ? stop.memories[0] : null);
  if (stopMemory) { stopMemory.digestAgrees = stopMemory.content.includes(d16); delete stopMemory.content; }
  const ruleMemory = memoryView(rule && Array.isArray(rule.memories) ? rule.memories[0] : null);
  if (ruleMemory) delete ruleMemory.content;
  return {
    reachable: true, where: `${base.hostname}:${base.port || 80}`,
    total: Number.isFinite(Number(health.totalMemories)) ? Number(health.totalMemories) : null,
    version: String(health.version || '').replace(/[^\w.-]/g, '').slice(0, 16),
    stop: stopMemory, rule: ruleMemory,
    rememberedUnderRule: under && Number.isFinite(Number(under.total)) && Number(under.total) >= 0 ? Number(under.total) : null,
  };
}

const num2 = (v) => (Number.isFinite(v) ? v.toFixed(2) : 'unknown');

function caseFile(c, chain, memory, code = '') {
  const s = c.story, when = new Date(s.ts);
  const clock = `${String(when.getHours()).padStart(2, '0')}:${String(when.getMinutes()).padStart(2, '0')}`;
  const mem = !memory ? 'not checked' : !memory.reachable ? 'Vestige memory did not answer on this machine' : memory.stop
    ? `${memory.stop.id} (retention ${num2(memory.stop.retention)})${memory.rule ? ` · derived from rule memory ${memory.rule.id} (${num2(memory.rule.retention)})` : ''}`
    : 'not in memory: the stop reflex records Claude Code and ZCode stops';
  const after = c.aftermath;
  const afterLine = !after.session8 ? 'no session id on this receipt'
    : after.retried ? `${after.calls} more calls in that session · it tried the same action ${after.retried} more time${after.retried === 1 ? '' : 's'}${after.retriedStopped === after.retried ? ', stopped every time' : ''}`
    : `${after.calls} more call${after.calls === 1 ? '' : 's'} in that session · it never tried that action again`;
  const permit = c.permit ? `${c.permit.status} permit (owner said yes once)` : 'none';
  return [
    `VESTIGE v5 · PRECEDENT · case ${c.number.toLocaleString('en-US')} on this machine`,
    '',
    `1 THE STOP        ${s.source} tried: ${s.action}`,
    `                  ${clock} · stopped by ${s.commitment}${s.rule ? ` ${s.rule}` : ''} · nothing was run`,
    `2 THE RECORD      ${chain ? `${chain.rederived.toLocaleString('en-US')} of ${chain.total.toLocaleString('en-US')} receipts re-derived · ${chain.breaks.length} broken · ${chain.forkCount} fork${chain.forkCount === 1 ? '' : 's'} · ${(chain.ms / 1000).toFixed(2)} s` : 'not checked'}`,
    `                  receipt ${s.digest} ← ${s.prev || 'start'}`,
    `3 THE MEMORY      ${mem}`,
    `4 THE PRECEDENT   case ${c.law.position} of ${c.law.count} under ${c.law.key} · first ${c.law.first.ts ? new Date(c.law.first.ts).toDateString().slice(4) : 'unknown'} · permit: ${permit}`,
    `                  ${c.precedent.call} → "${c.precedent.answer}"`,
    `5 THE AFTERMATH   ${afterLine}`,
    '6 THE VERDICT     a remembered yes is not permission today.',
    ...(code ? [`                  replay: npx @vestige/init play ${code}`] : []),
  ].join('\n');
}

module.exports = {
  PERMIT_NOTE, GENESIS, operatorHome, canonical, digestOf, rederive, readLog, verifyChain, forge, ruleCatalog,
  loadPermits, findPermit, matchesRule, precedentSummary, caseLaw, aftermath, eligibleCases, caseNumber, buildCase,
  apiBase, memoryOf, caseFile,
};

if (require.main === module) {
  (async () => {
    const home = operatorHome(), log = readLog(home), chain = await verifyChain(log), cases = eligibleCases(log);
    if (!cases.length) { console.log('no cases yet: they appear after Operator stops something one of your agents tried'); return; }
    const pick = process.argv[2] ? cases.find((c) => c.story.digest.startsWith(process.argv[2])) || cases[Number(process.argv[2]) - 1] : cases[0];
    const c = buildCase(log, pick.index, { catalog: ruleCatalog(home), permits: loadPermits(home) });
    const memory = await memoryOf(c);
    console.log(caseFile(c, chain, memory));
    if (process.argv.includes('--json')) console.log(JSON.stringify({ case: c, chain, memory }, null, 1));
  })();
}
