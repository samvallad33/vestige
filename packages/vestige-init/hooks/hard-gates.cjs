'use strict';
// Vestige Shared Deterministic Hard-Gate Policy Engine.
const fs = require('fs');
const os = require('os');
const path = require('path');
const crypto = require('crypto');

const SENSITIVE_READ_RE = /(?:^|[\\/])(?:\.env(?:\.[^\\/]*)?|\.ssh(?:[\\/]|$)|\.aws(?:[\\/]|$)|\.kube(?:[\\/]|$)|\.gnupg(?:[\\/]|$)|\.config[\\/]gh(?:[\\/]|$)|id_rsa|id_ed25519|id_dsa|id_ecdsa|authorized_keys|known_hosts|\.npmrc|\.pypirc|\.netrc|\.git-credentials|strata\.key|credentials\.json|secrets?\.(?:json|ya?ml|toml|txt)|auth\.json|.*\.pem$|.*\.key$|.*\.p8$|.*\.p12$|.*\.pfx$|.*\.jks$)/i;
const SENSITIVE_EDIT_RE = new RegExp(`${SENSITIVE_READ_RE.source}|(?:^|[\\\\/])[^\\\\/]*(?:auth|token|secret|credential|password|passwd|oauth|jwt|crypto|signing|apikey|api_key|private[_-]?key|keychain|cipher|vault)[^\\\\/]*$`, 'i');
const TEST_FIXTURE_PATH_RE = /(?:^|[\\/])(?:test|tests|spec|fixtures?)(?:[\\/]|$)|\.(?:test|spec)\./i;
const BLOAT_READ_RE = /(?:^|[\\/])(?:cargo\.lock|package-lock\.json|pnpm-lock\.yaml|yarn\.lock|poetry\.lock|uv\.lock|composer\.lock|[^\\/]+\.min\.(?:js|css)|[^\\/]+\.js\.map)$|(?:^|[\\/])(?:node_modules|target[\\/](?:debug|release))[\\/]/i;
const PROTECTED_SUPPLY_CHAIN_RE = /(?:^|[\\/])(?:cargo\.lock|package-lock\.json|pnpm-lock\.yaml|yarn\.lock|poetry\.lock|uv\.lock)$|(?:^|[\\/])\.github[\\/]workflows[\\/]/i;
const VERIFY_CMD_RE = /\b(?:cargo\s+(?:check|clippy|test|nextest)|node\s+(?:scripts\/ci-node-test\.mjs|--test)|(?:npm|pnpm|yarn|bun)\s+(?:test|run\s+(?:test|check|build|lint))|pytest|vitest|jest|go\s+test|tsc\s+--noemit|svelte-check)\b/i;
const OUTBOUND_NET_CMD_RE = /\b(?:curl|wget|invoke-webrequest|invoke-restmethod|iwr|irm|scp|nc|ncat|git\s+push|gh\s+(?:issue|pr)\s+(?:create|comment|edit))\b/i;
const STEGO_INJECTION_RE = /[\u202A-\u202E\u2066-\u2069]|\uDB40[\uDC00-\uDC7F]/;
const RESEARCH_WEB_INTENT_RE = /(?:https?:\/\/|\bscour the web\b|\bsearch the web\b|\barxiv\b|\bgithub\.com\b|\bdocs\.rs\b|\bnpmjs\b|\bgoogle\b|\blocalhost\b|\bbrowse\b|\bonline\b|\bfetch\b|\blatest docs\b|\bleaderboard\b|\bpricing\b)/i;
const SEARCH_TOOL_RE = /^(?:grep|grep_search|ripgrep|search|search_files|find_in_files|glob|find_by_name|list_dir|list_files|list_resources|list_code_definition_names|list)$/i;
const EXTERNAL_RESEARCH_TOOL_RE = /^(?:WebSearch|WebFetch|webfetch|google_web_search|search_web|web_search|read_url_content|fetch_url|browser_.*)$/i;
const SHELL_SEARCH_VERB_RE = /^(?:rg|ripgrep|grep|egrep|fgrep|select-string|findstr|fd|find)$/i;
const MIN_RULES_SCHEMA_VERSION = 3;
const SLEEP_BUF = typeof SharedArrayBuffer === 'function' ? new Int32Array(new SharedArrayBuffer(4)) : null;

function logDiag(scope, err) {
  if (process.env.VESTIGE_DEBUG_HOOK === '1' && err) {
    process.stderr.write(`[vestige-hard-gates:${scope}] ${err.message || err}\n`);
  }
}

function resolveHome(p) {
  return typeof p === 'string' ? p.replace(/^~(?=$|[\\/])/, os.homedir()) : p;
}

function parseMaybeJsonObj(raw) {
  if (raw && typeof raw === 'object' && !Array.isArray(raw)) return raw;
  if (typeof raw === 'string' && raw.trim()) {
    try {
      const parsed = JSON.parse(raw);
      if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) return parsed;
    } catch (err) {
      logDiag('parseMaybeJsonObj', err);
    }
  }
  return {};
}

function sleepMsSync(ms) {
  const wait = Number(ms);
  if (!Number.isFinite(wait) || wait <= 0) return;
  if (SLEEP_BUF) {
    try { Atomics.wait(SLEEP_BUF, 0, 0, wait); return; } catch (err) { logDiag('sleepMsSync', err); }
  }
  const until = Date.now() + wait;
  while (Date.now() < until) {}
}

function writeJsonAtomic(file, obj) {
  fs.mkdirSync(path.dirname(file), { recursive: true });
  const tmp = `${file}.tmp.${process.pid}.${crypto.randomBytes(4).toString('hex')}`;
  fs.writeFileSync(tmp, JSON.stringify(obj), { mode: 0o600 });
  for (let attempt = 0; attempt < 8; attempt += 1) {
    try {
      fs.renameSync(tmp, file);
      return;
    } catch (e) {
      if (attempt < 7 && e && (e.code === 'EPERM' || e.code === 'EACCES' || e.code === 'EBUSY')) {
        sleepMsSync(5 + attempt * 5);
        continue;
      }
      if (fs.existsSync(tmp)) fs.rmSync(tmp, { force: true });
      throw e;
    }
  }
}

function deepEqualJson(a, b) {
  if (a === b) return true;
  try { return JSON.stringify(a) === JSON.stringify(b); } catch (err) { logDiag('deepEqualJson', err); return false; }
}

function safeReadJsonFile(file) {
  if (!fs.existsSync(file)) return null;
  try { return JSON.parse(fs.readFileSync(file, 'utf8')); } catch (err) { logDiag('safeReadJsonFile', err); return null; }
}

const MERGE_SETS = [
  'fencedFiles', 'editedFiles', 'turnEditedFiles', 'unanchoredResearch',
  'readFiles', 'shownMemoryIds', 'unresolvedContradictions', 'completedToolsThisTurn',
];

function createTurnState(stateRootDir, session) {
  const file = path.join(stateRootDir, 'turns', crypto.createHash('sha256').update(session || 'default').digest('hex').slice(0, 24) + '.json');
  const lockFile = `${file}.lock`;
  const s = safeReadJsonFile(file) || {};
  const orig = JSON.parse(JSON.stringify(s));

  function withLock(fn) {
    let locked = false;
    try {
      fs.mkdirSync(path.dirname(file), { recursive: true });
      for (let i = 0; i < 80; i += 1) {
        try {
          fs.closeSync(fs.openSync(lockFile, 'wx'));
          locked = true;
          break;
        } catch (lockErr) {
          if (lockErr && lockErr.code === 'EEXIST' && fs.existsSync(lockFile)) {
            try {
              if (Date.now() - fs.statSync(lockFile).mtimeMs > 3000) fs.rmSync(lockFile, { force: true });
            } catch (statErr) {
              logDiag('lockStat', statErr);
              if (statErr && statErr.code !== 'ENOENT') break;
            }
          }
          sleepMsSync(5 + (i % 5));
        }
      }
      return fn();
    } finally {
      if (locked && fs.existsSync(lockFile)) fs.rmSync(lockFile, { force: true });
    }
  }

  return {
    file,
    s,
    update: (mutator) => withLock(() => {
      const latest = safeReadJsonFile(file) || {};
      const before = JSON.parse(JSON.stringify(latest));
      const res = mutator(latest);
      if (res && res.write !== false) writeJsonAtomic(file, latest);
      for (const k of new Set([...Object.keys(before), ...Object.keys(latest)])) {
        if (!deepEqualJson(before[k], latest[k])) {
          if (Object.prototype.hasOwnProperty.call(latest, k)) {
            s[k] = latest[k];
            orig[k] = JSON.parse(JSON.stringify(latest[k]));
          } else {
            delete s[k];
            delete orig[k];
          }
        }
      }
      return res;
    }),
    save: (v) => withLock(() => {
      try {
        const latest = safeReadJsonFile(file);
        const merged = latest && typeof latest === 'object' ? { ...latest } : { ...v };
        if (latest && typeof latest === 'object') {
          const sameTurn = Boolean(latest.promptKey && v.promptKey && latest.promptKey === v.promptKey && v.turnCompleted !== true);
          for (const k of new Set([...Object.keys(orig), ...Object.keys(v)])) {
            if (!Object.prototype.hasOwnProperty.call(v, k)) {
              if (Object.prototype.hasOwnProperty.call(orig, k)) delete merged[k];
              continue;
            }
            if (deepEqualJson(v[k], orig[k])) continue;
            if (k === 'blindReadsThisTurn' && sameTurn) {
              const origN = Number(orig.blindReadsThisTurn || 0);
              const nextN = Number(v.blindReadsThisTurn || 0);
              const latestN = Number(latest.blindReadsThisTurn || 0);
              if (nextN === 0) merged.blindReadsThisTurn = 0;
              else if (latest.causalWalkedThisTurn && !v.causalWalkedThisTurn) { merged.causalWalkedThisTurn = true; merged.blindReadsThisTurn = 0; }
              else if (nextN > origN) merged.blindReadsThisTurn = latestN + (nextN - origN);
              else merged.blindReadsThisTurn = Math.max(latestN, nextN);
              continue;
            }
            if (MERGE_SETS.includes(k)) {
              const cur = Array.isArray(v[k]) ? v[k] : [];
              const prev = Array.isArray(orig[k]) ? orig[k] : [];
              const lat = Array.isArray(latest[k]) ? latest[k] : [];
              merged[k] = (cur.length === 0 && prev.length > 0) ? [] : [...new Set([...lat, ...cur])].slice(-64);
              continue;
            }
            merged[k] = v[k];
          }
          if (sameTurn) {
            if (latest.causalWalkedThisTurn && !merged.causalWalkedThisTurn) { merged.causalWalkedThisTurn = true; merged.blindReadsThisTurn = 0; }
            for (const flag of ['recalledThisTurn', 'sessionBooted', 'hasActiveIntention', 'untrustedTainted', 'readPrivateData', 'stegoHalted']) {
              if (latest[flag] && !merged[flag]) merged[flag] = true;
            }
          }
        }
        writeJsonAtomic(file, merged);
      } catch (saveErr) {
        logDiag('turnStateSave', saveErr);
      }
    }),
  };
}

function resetTurnStateForNewPrompt(turnStateOrObj, promptKey) {
  const s = (turnStateOrObj && turnStateOrObj.s && typeof turnStateOrObj.s === 'object') ? turnStateOrObj.s : turnStateOrObj;
  if (!s || typeof s !== 'object') return;
  Object.assign(s, {
    promptKey, turnCompleted: false, rememberedThisTurn: false, unanchoredSourceEdits: false,
    turnEditedFiles: [], unanchoredResearch: [], causalWalkedThisTurn: false, recalledThisTurn: false,
    completedToolsThisTurn: [], blindReadsThisTurn: 0, readRangeCache: {}, stopBlockCount: 0,
    recentInjectHashes: [], stegoHalted: false, pendingOperatorStop: null, batchSettledStep: -1, lastBatchAt: 0,
  });
}

function isGitCommitCommand(cmd) {
  return /(?:^|[;&|]\s*|&&\s*)git(?:\s+-C\s+(?:"[^"]+"|'[^']+'|\S+)|\s+--git-dir(?:=|\s+)\S+|\s+--work-tree(?:=|\s+)\S+)*\s+commit\b/.test(String(cmd || ''));
}

function extractGitRepoFromCommand(cmd, fallbackCwd) {
  const m = /\bgit\s+-C\s+(?:"([^"]+)"|'([^']+)'|(\S+))/.exec(String(cmd || ''));
  const raw = m ? (m[1] || m[2] || m[3]) : '';
  return raw ? (path.isAbsolute(raw) ? raw : path.resolve(fallbackCwd || process.cwd(), raw)) : (fallbackCwd || process.cwd());
}

function findGitRootForPath(absFile) {
  try {
    let dir = path.dirname(absFile);
    for (let depth = 0; depth < 16; depth += 1) {
      if (fs.existsSync(path.join(dir, '.git'))) return dir;
      const parent = path.dirname(dir);
      if (!parent || parent === dir) break;
      dir = parent;
    }
  } catch (err) { logDiag('findGitRootForPath', err); }
  return null;
}

function normalizePathForReflex(rawPath, cwd) {
  if (typeof rawPath !== 'string' || !rawPath.trim()) return '';
  const stripped = rawPath.trim().replace(/#.*$/, '').replace(/:(\d+(?:-\d+)?)$/, '');
  const slash = (p) => p.replace(/\\/g, '/').replace(/^\.\//, '');
  const relWithin = (absFile, baseDir) => {
    const cmpFile = process.platform === 'win32' ? absFile.toLowerCase() : absFile;
    const cmpBase = process.platform === 'win32' ? baseDir.toLowerCase() : baseDir;
    const prefix = cmpBase.endsWith(path.sep) ? cmpBase : cmpBase + path.sep;
    return cmpFile.startsWith(prefix) ? slash(absFile.slice(prefix.length)) : null;
  };
  try {
    if (path.isAbsolute(stripped)) {
      const absFile = path.normalize(stripped);
      const gitRoot = findGitRootForPath(absFile);
      const gitRel = gitRoot && relWithin(absFile, gitRoot);
      if (gitRel !== null && gitRel !== undefined && gitRoot && gitRel) return gitRel;
    }
    if (cwd) {
      const absFile = path.isAbsolute(stripped) ? path.normalize(stripped) : path.resolve(cwd, stripped);
      const cwdRel = relWithin(absFile, path.resolve(cwd));
      if (cwdRel) return cwdRel;
    }
  } catch (err) { logDiag('normalizePathForReflex', err); }
  return slash(stripped);
}

function isScratchOrArtifactEdit(filePath, artifactDir) {
  if (!filePath) return false;
  const norm = String(filePath).replace(/\\/g, '/').toLowerCase();
  if (artifactDir) {
    const normArt = String(artifactDir).replace(/\\/g, '/').toLowerCase().replace(/\/+$/, '');
    if (normArt && (norm === normArt || norm.startsWith(normArt + '/'))) return true;
  }
  return norm.includes('/.gemini/antigravity/brain/');
}

function baseExeName(tok) {
  const base = String(tok || '').replace(/^['"`]+|['"`]+$/g, '').split(/[\\/]/).pop().toLowerCase();
  return base.endsWith('.exe') ? base.slice(0, -4) : base;
}

function stripShellComment(cmd) {
  return String(cmd || '').split(/\r?\n/).map((line) => {
    let out = '', inSingle = false, inDouble = false;
    for (let i = 0; i < line.length; i += 1) {
      const c = line[i];
      if (c === '\\' && !inSingle && i + 1 < line.length) { out += c + line[i + 1]; i += 1; continue; }
      if (c === '\'' && !inDouble) { inSingle = !inSingle; out += c; continue; }
      if (c === '"' && !inSingle) { inDouble = !inDouble; out += c; continue; }
      if (c === '#' && !inSingle && !inDouble && (i === 0 || /\s/.test(line[i - 1]))) break;
      out += c;
    }
    return out;
  }).join('\n');
}

function tokenizeShellSegment(seg) {
  const toks = [];
  let cur = '', inSingle = false, inDouble = false;
  for (let i = 0; i < seg.length; i += 1) {
    const c = seg[i];
    if (c === '\\' && !inSingle && i + 1 < seg.length) {
      const nxt = seg[i + 1];
      if (!inDouble || nxt === '"' || nxt === '\\' || nxt === '$' || nxt === '`') { cur += nxt; i += 1; continue; }
    }
    if (c === '\'' && !inDouble) { inSingle = !inSingle; continue; }
    if (c === '"' && !inSingle) { inDouble = !inDouble; continue; }
    if (/\s/.test(c) && !inSingle && !inDouble) { if (cur) { toks.push(cur); cur = ''; } continue; }
    cur += c;
  }
  if (cur) toks.push(cur);
  return toks;
}

function stripShellWrappers(toks) {
  let idx = 0;
  while (idx < toks.length) {
    const tok = toks[idx], low = tok.toLowerCase(), exe = baseExeName(tok);
    if (/^(?:env|time|nice|command|builtin|nohup|sudo|stdbuf|exec|&|export|set)$/.test(exe)) {
      idx += 1;
      while (idx < toks.length) {
        const arg = toks[idx];
        if (arg === '--') { idx += 1; break; }
        if (arg.startsWith('-')) {
          const takesVal = (exe === 'nice' && arg === '-n') || (exe === 'sudo' && /^-(?:u|g|C)$/.test(arg))
            || (exe === 'env' && /^-(?:u|C|S)$/.test(arg)) || (exe === 'stdbuf' && /^-(?:i|o|e)$/.test(arg));
          idx += takesVal ? 2 : 1;
          continue;
        }
        break;
      }
      continue;
    }
    if (exe === 'timeout') {
      idx += 1;
      while (idx < toks.length && toks[idx].startsWith('-')) idx += /^-(?:k|s|-kill-after|-signal)$/.test(toks[idx]) ? 2 : 1;
      if (idx < toks.length) idx += 1;
      continue;
    }
    if (low === '{' || low === '(') { idx += 1; continue; }
    if (low.startsWith('$env:') || /^[a-z0-9_]+=/i.test(tok)) { idx += 1; if (toks[idx] === '=') idx += 2; continue; }
    break;
  }
  return toks.slice(idx);
}

function extractEmbeddedShellFragments(seg) {
  const frags = [];
  let inSingle = false, inDouble = false;
  for (let i = 0; i < seg.length; i += 1) {
    const c = seg[i];
    if (c === '\\' && !inSingle && i + 1 < seg.length) { i += 1; continue; }
    if (c === '\'' && !inDouble) { inSingle = !inSingle; continue; }
    if (c === '"' && !inSingle) { inDouble = !inDouble; continue; }
    if (c === '`' && !inSingle) {
      let j = i + 1, inner = '';
      while (j < seg.length && seg[j] !== '`') {
        if (seg[j] === '\\' && j + 1 < seg.length) { inner += seg[j + 1]; j += 2; continue; }
        inner += seg[j]; j += 1;
      }
      if (inner.trim()) frags.push(inner.trim());
      i = j;
      continue;
    }
    const isDollarSub = !inSingle && c === '$' && seg[i + 1] === '(';
    const isProcSub = !inSingle && !inDouble && (c === '<' || c === '>') && seg[i + 1] === '(';
    const isBareSub = !inSingle && !inDouble && c === '(';
    if (isDollarSub || isProcSub || isBareSub) {
      let j = isBareSub ? i + 1 : i + 2, pDepth = 1, subSingle = false, subDouble = false, inner = '';
      while (j < seg.length) {
        const ch = seg[j];
        if (ch === '\\' && !subSingle && j + 1 < seg.length) { inner += ch + seg[j + 1]; j += 2; continue; }
        if (ch === '\'' && !subDouble) { subSingle = !subSingle; inner += ch; j += 1; continue; }
        if (ch === '"' && !subSingle) { subDouble = !subDouble; inner += ch; j += 1; continue; }
        if (!subSingle && !subDouble) {
          if (ch === '(') pDepth += 1;
          else if (ch === ')' && --pDepth === 0) break;
        }
        inner += ch; j += 1;
      }
      if (inner.trim()) frags.push(inner.trim());
      i = j;
    }
  }
  return frags;
}

function splitShellSegmentsWithMeta(cmd, depth = 0, firstPiped = false) {
  const MAX_EXPANDED = 256;
  const out = [];
  let cur = '', inSingle = false, inDouble = false, parenDepth = 0, braceDepth = 0;
  let nextPiped = Boolean(firstPiped);
  for (let i = 0; i < cmd.length; i += 1) {
    const c = cmd[i];
    if (c === '\\' && !inSingle && i + 1 < cmd.length) { cur += c + cmd[i + 1]; i += 1; continue; }
    if (c === '\'' && !inDouble) { inSingle = !inSingle; cur += c; continue; }
    if (c === '"' && !inSingle) { inDouble = !inDouble; cur += c; continue; }
    if (!inSingle && !inDouble) {
      if (c === '(') { parenDepth += 1; cur += c; continue; }
      if (c === ')' && parenDepth > 0) { parenDepth -= 1; cur += c; continue; }
      if (c === '{') { braceDepth += 1; cur += c; continue; }
      if (c === '}' && braceDepth > 0) { braceDepth -= 1; cur += c; continue; }
      if (parenDepth === 0 && braceDepth === 0) {
        if (c === '\n' || c === '\r' || c === ';') {
          if (cur.trim()) out.push({ seg: cur.trim(), isPiped: nextPiped });
          cur = ''; nextPiped = false; continue;
        }
        if ((c === '&' && cmd[i + 1] === '&') || (c === '|' && cmd[i + 1] === '|')) {
          if (cur.trim()) out.push({ seg: cur.trim(), isPiped: nextPiped });
          cur = ''; nextPiped = false; i += 1; continue;
        }
        if (c === '|' || c === '&') {
          if (cur.trim()) out.push({ seg: cur.trim(), isPiped: nextPiped });
          cur = ''; nextPiped = (c === '|'); continue;
        }
      }
    }
    cur += c;
  }
  if (cur.trim()) out.push({ seg: cur.trim(), isPiped: nextPiped });
  const expanded = [];
  const pushSubs = (str, inheritedPipe) => {
    for (const sub of splitShellSegmentsWithMeta(str, depth + 1, inheritedPipe)) {
      if (expanded.length >= MAX_EXPANDED) break;
      expanded.push(sub);
    }
  };
  for (const entry of out) {
    if (expanded.length >= MAX_EXPANDED) break;
    expanded.push(entry);
    if (depth >= 4) continue;
    for (const frag of extractEmbeddedShellFragments(entry.seg)) {
      if (expanded.length >= MAX_EXPANDED) break;
      if (frag !== entry.seg) pushSubs(frag, false);
    }
    const toks = stripShellWrappers(tokenizeShellSegment(entry.seg));
    if (toks.length >= 2) {
      const exe = baseExeName(toks[0]);
      if (exe === 'eval') pushSubs(toks.slice(1).join(' '), entry.isPiped);
      else if (toks.length >= 3 && /^(?:bash|sh|zsh|dash|pwsh|powershell|cmd)$/.test(exe)) {
        for (let idx = 1; idx < toks.length - 1; idx += 1) {
          if (/^(?:-c|\/c|-command|-lc|-ic|-xc)$/i.test(toks[idx])) { pushSubs(toks.slice(idx + 1).join(' '), entry.isPiped); break; }
        }
      }
    }
  }
  return expanded;
}

function splitShellSegments(cmd, depth = 0) {
  return splitShellSegmentsWithMeta(cmd, depth, false).map((x) => x.seg);
}

function isHelpOrVersionProbe(toks) {
  if (!Array.isArray(toks) || toks.length < 2) return false;
  const preDash = [];
  for (let i = 1; i < toks.length; i += 1) {
    if (toks[i] === '--') break;
    preDash.push(toks[i]);
  }
  if (!preDash.length) return false;
  if (preDash.some((t) => /^--(?:help|version)$/i.test(t) || t === '-V')) return true;
  return preDash.every((t) => t === '-h' || /^(?:-help|help)$/i.test(t));
}

function isPipedStdinSearchFilter(toks, exe) {
  if (exe === 'fd' || exe === 'find') return false;
  const args = exe === 'git' ? toks.slice(2) : toks.slice(1);
  let hasExplicitPattern = false, pastEndOpts = false;
  const positional = [];
  const patValueFlags = /^(?:-e|--regexp|-f|--file|-Pattern)$/i;
  const pathValueFlags = /^(?:-Path|-LiteralPath)$/i;
  const skipValueFlags = /^(?:-m|--max-count|-A|--after-context|-B|--before-context|-C|--context|-g|--glob|-t|--type|-T|--type-not|--include|--exclude|--exclude-dir|-Encoding)$/i;
  for (let i = 0; i < args.length; i += 1) {
    const a = args[i];
    if (!pastEndOpts && a === '--') { pastEndOpts = true; continue; }
    if (!pastEndOpts && a.startsWith('-') && a !== '-') {
      if (/^-(?:[a-z]*[rR]|-recursive|-files)$/i.test(a)) return false;
      if (/^(?:-f|--file)(?:=|$)/i.test(a) || pathValueFlags.test(a)) return false;
      if (patValueFlags.test(a)) { hasExplicitPattern = true; i += 1; continue; }
      if (/^(?:-e|--regexp)=/i.test(a)) { hasExplicitPattern = true; continue; }
      if (skipValueFlags.test(a)) { i += 1; continue; }
      continue;
    }
    if (a !== '-') positional.push(a);
  }
  return hasExplicitPattern ? positional.length === 0 : positional.length <= 1;
}

function extractPipedReaderOperands(toks, exe) {
  const args = toks.slice(1);
  const positional = [];
  let hasScriptFlag = false, pastEndOpts = false;
  for (let i = 0; i < args.length; i += 1) {
    const a = args[i];
    if (!pastEndOpts && a === '--') { pastEndOpts = true; continue; }
    if (!pastEndOpts && a.startsWith('-') && a !== '-') {
      if (exe === 'sed' && /^(?:-f|--file)$/i.test(a)) { if (args[i + 1]) positional.push(args[i + 1]); i += 1; continue; }
      if (exe === 'awk' && /^-f$/i.test(a)) { if (args[i + 1]) positional.push(args[i + 1]); i += 1; continue; }
      if (exe === 'sed' && /^(?:-e|--expression)$/i.test(a)) { hasScriptFlag = true; i += 1; continue; }
      if ((exe === 'head' || exe === 'tail') && /^(?:-n|-c|--lines|--bytes)$/i.test(a)) { i += 1; continue; }
      if (exe === 'awk' && /^-v$/i.test(a)) { i += 1; continue; }
      continue;
    }
    positional.push(a);
  }
  if ((exe === 'sed' || exe === 'awk') && !hasScriptFlag && positional.length > 0) {
    positional.shift();
  }
  return positional.filter((p) => p !== '-');
}

const READ_SOURCE_EXT_RE = /\.(?:rs|ts|tsx|js|jsx|cjs|mjs|py|svelte|toml|yaml|yml|json|go|java|cpp|cc|c|h|hpp|md|sh|ps1|sql|css|html)\b/i;
const READ_SPECIAL_FILE_RE = /\b(?:Makefile|Dockerfile|Cargo\.lock|README|LICENSE)\b/i;

function isShellSourceMutation(cmd) {
  const ext = '(?:rs|ts|tsx|js|jsx|cjs|mjs|py|svelte|json|toml|yaml|yml|md|sh|ps1|go|java|c|cc|cpp|h|hpp|sql|css|html)';
  const target = `(?:[^|&;\\s]+\\.${ext}|(?:^|[\\s/\\\\])(?:Makefile|Dockerfile|Cargo\\.lock))\\b`;
  return new RegExp(
    `\\bsed\\s+-i\\b|\\bperl\\s+-[a-z]*i|\\bruby\\s+-[a-z]*i|\\bset-content\\b|\\bout-file\\b|\\badd-content\\b|\\btee(?:\\s+-a)?\\s+${target}|python(?:3)?\\s+-c\\b[^;\\n]*(?:write_text|write_bytes|open\\([^)]*['"][wa])|node\\s+(?:-e|--eval)\\b[^;\\n]*(?:writeFileSync|appendFileSync|writeFile)|(?:\\bcp|\\bmv)\\s+[^|&;\\n]+\\.${ext}\\b|>>?\\s*${target}`,
    'i'
  ).test(String(cmd || ''));
}

function isShellSearchCommand(cmd) {
  const s = String(cmd || '').trim();
  if (!s || isShellSourceMutation(s)) return false;
  for (const { seg, isPiped } of splitShellSegmentsWithMeta(stripShellComment(s))) {
    const toks = stripShellWrappers(tokenizeShellSegment(seg));
    if (!toks.length || isHelpOrVersionProbe(toks)) continue;
    const exe = baseExeName(toks[0]);
    if (SHELL_SEARCH_VERB_RE.test(exe) || (exe === 'git' && String(toks[1] || '').toLowerCase() === 'grep')) {
      if (isPiped && isPipedStdinSearchFilter(toks, exe)) continue;
      return true;
    }
  }
  return false;
}

function isShellBlindRead(cmd) {
  const s = String(cmd || '').trim();
  if (!s || isShellSourceMutation(s)) return false;
  if (isShellSearchCommand(s)) return true;
  for (const { seg: trimmed, isPiped } of splitShellSegmentsWithMeta(stripShellComment(s))) {
    if (!trimmed) continue;
    const toks = stripShellWrappers(tokenizeShellSegment(trimmed));
    if (!toks.length || isHelpOrVersionProbe(toks)) continue;
    const exe = baseExeName(toks[0]);
    if (/^(?:cat|get-content|gc|type|head|tail|sed|awk|less|more|bat|nl)$/i.test(exe)
      && !(exe === 'sed' && !toks.slice(1).some((t) => /^-n$/i.test(t)))
      && !/<<|^cat\s*$/i.test(trimmed)) {
      if (isPiped) {
        const fileArgs = extractPipedReaderOperands(toks, exe);
        if (fileArgs.some((arg) => READ_SOURCE_EXT_RE.test(arg) || READ_SPECIAL_FILE_RE.test(arg))) return true;
        continue;
      }
      if (READ_SOURCE_EXT_RE.test(trimmed) || READ_SPECIAL_FILE_RE.test(trimmed)) return true;
    }
    if (/^(?:python|python3|py)\s+-c\b/i.test(trimmed) && /(?:open\(|read_text\(|read_bytes\()/i.test(trimmed)) return true;
    if (/^node\s+(?:-e|--eval)\b/i.test(trimmed) && /readFile(?:Sync)?\(/i.test(trimmed)) return true;
  }
  return false;
}

function hasFreshSlowBuildPermit(cfg) {
  const dataBase = (cfg && cfg.dataDir) || process.env.VESTIGE_DATA_DIR;
  const candidates = dataBase ? [path.join(dataBase, 'permits', 'slow-build.permit')] : [];
  const defaultPermit = path.join(os.homedir(), '.vestige', 'permits', 'slow-build.permit');
  if (!candidates.includes(defaultPermit)) candidates.push(defaultPermit);
  for (const permit of candidates) {
    try {
      const st = fs.statSync(permit);
      if (st.isFile() && (Date.now() - st.mtimeMs) <= 7200 * 1000) return true;
    } catch (err) { logDiag('permitStat', err); }
  }
  return false;
}

function checkCargoFastPath(cmd, cfg) {
  const raw = stripShellComment(cmd);
  if (!raw.trim()) return null;
  const cargoArgsList = [];
  for (const seg of splitShellSegments(raw)) {
    const toks = stripShellWrappers(tokenizeShellSegment(seg));
    if (toks.length > 0 && baseExeName(toks[0]) === 'cargo') cargoArgsList.push(toks.slice(1));
  }
  if (!cargoArgsList.length || hasFreshSlowBuildPermit(cfg)) return null;

  const compact = raw.toLowerCase().replace(/\s+/g, '');
  if (/cargo_incremental=['"]?0['"]?/.test(compact)) {
    return 'Slow build blocked (OP-FAST-PATH): setting CARGO_INCREMENTAL=0 disables incremental compilation. Keep incremental enabled on fast paths.';
  }
  if (/rustc_wrapper=(?:''|""|[;&]|$)/.test(compact)) {
    return 'Slow build blocked (OP-FAST-PATH): clearing RUSTC_WRAPPER disables sccache. Keep sccache active on fast paths.';
  }

  for (const args of cargoArgsList) {
    if (!args.length) {
      return 'Default-deny (OP-FAST-PATH): bare `cargo` is blocked. Use an explicit scoped fast path: `cargo check -p <crate>`, `cargo clippy -p <crate>`, `cargo test -p <crate>`, or `cargo build --profile bench-fast -p <crate> --bin <single>`.';
    }
    let subIdx = 0;
    while (subIdx < args.length) {
      const a = args[subIdx];
      if (a.startsWith('+')) { subIdx += 1; continue; }
      if (a === '--version' || a === '-V' || a === '--help' || a === '-h') { subIdx = -1; break; }
      if (a.startsWith('-')) { subIdx += (a === '--color' || a === '-C' || a === '-Z' || a === '--config') ? 2 : 1; continue; }
      break;
    }
    if (subIdx === -1) continue;
    const sub = String(args[subIdx] || '').toLowerCase();
    const rest = args.slice(subIdx + 1);
    if (/^(?:metadata|pkgid|locate-project|tree|version|help|fmt|verify-project)$/.test(sub)) continue;

    let hasPackage = false, hasManifest = false, hasWorkspace = false, hasAllTargets = false, hasReleaseOrDist = false, hasDocFlag = false;
    const binTargets = [];
    for (let i = 0; i < rest.length; i += 1) {
      const tok = rest[i], low = tok.toLowerCase();
      if (tok === '--') break;
      if (low === '-p' || low === '--package') { hasPackage = true; i += 1; continue; }
      if (low.startsWith('--package=') || (low.startsWith('-p') && low.length > 2)) { hasPackage = true; continue; }
      if (low === '--manifest-path') { hasManifest = true; i += 1; continue; }
      if (low.startsWith('--manifest-path=')) { hasManifest = true; continue; }
      if (low === '--workspace' || low === '--all') hasWorkspace = true;
      if (low === '--all-targets' || low === '--bins' || low === '--tests' || low === '--examples') hasAllTargets = true;
      if (low === '--doc') hasDocFlag = true;
      if (low === '--release' || low === '-r' || low === '--profile=release' || low === '--profile=dist') hasReleaseOrDist = true;
      if (low === '--profile') {
        const pl = String(rest[i + 1] || '').toLowerCase();
        if (pl === 'release' || pl === 'dist') hasReleaseOrDist = true;
        i += 1; continue;
      }
      if (low === '--bin') { if (rest[i + 1]) binTargets.push(rest[i + 1].toLowerCase()); i += 1; continue; }
      if (low.startsWith('--bin=')) binTargets.push(low.slice(6));
      if (low === '-j' || low === '--jobs') {
        const n = Number(rest[i + 1]);
        if (Number.isFinite(n) && n > 4) return `Slow build blocked (OP-FAST-PATH): \`cargo ${sub} --jobs ${n}\` exceeds safe RAM cap (4). Use \`--jobs 4\` or omit.`;
        i += 1; continue;
      }
      const jm = /^(?:--jobs=|-j)(\d+)$/.exec(low);
      if (jm && Number(jm[1]) > 4) return `Slow build blocked (OP-FAST-PATH): \`cargo ${sub} -j ${jm[1]}\` exceeds safe RAM cap (4). Use \`--jobs 4\` or omit.`;
    }

    if (sub === 'clean') {
      if (hasPackage) continue;
      return 'Slow build blocked (OP-FAST-PATH): bare `cargo clean` wipes all compiled caches and forces a 20+ minute rebuild. Use `cargo clean -p <crate>`.';
    }
    const isCheckOrTest = /^(?:check|c|clippy|test|t|nextest)$/.test(sub);
    const isBuildOrRun = /^(?:build|b|run)$/.test(sub);
    if (!isCheckOrTest && !isBuildOrRun) return `Default-deny (OP-FAST-PATH): \`cargo ${sub}\` is not on the fast-path allowlist.`;
    if (hasReleaseOrDist) return `Slow build blocked (OP-FAST-PATH): \`cargo ${sub} --release/--profile release|dist\` requires an owner permit at \`~/.vestige/permits/slow-build.permit\`.`;
    if (hasWorkspace) {
      return `Slow build blocked (OP-FAST-PATH): \`cargo ${sub} --workspace/--all\` compiles all crates. Scope to \`-p <crate>\`.`;
    }
    if (hasAllTargets || hasDocFlag) return `Slow build blocked (OP-FAST-PATH): \`cargo ${sub} --all-targets/--bins/--tests/--doc\` builds extra targets.`;
    if (!hasPackage && !hasManifest && !(isBuildOrRun && binTargets.length === 1)) {
      return `Default-deny (OP-FAST-PATH): unscoped \`cargo ${sub}\` is blocked. Pass \`-p <crate>\`.`;
    }
    if (isBuildOrRun && binTargets.includes('vestige-mcp') && binTargets.includes('vestige')) {
      return 'Slow build blocked (OP-FAST-PATH): building both `--bin vestige-mcp --bin vestige` together doubles link time.';
    }
  }
  return null;
}

function defaultPlatformDataDir(home = os.homedir(), platform = process.platform, env = process.env) {
  if (env && env.VESTIGE_DATA_DIR && String(env.VESTIGE_DATA_DIR).trim()) {
    const raw = String(env.VESTIGE_DATA_DIR).trim();
    return raw === '~' ? home : raw.replace(/^~(?=[\\/])/, home);
  }
  const primary = platform === 'win32'
    ? path.join((env && env.APPDATA) || path.join(home, 'AppData', 'Roaming'), 'vestige', 'core', 'data')
    : platform === 'darwin'
      ? path.join(home, 'Library', 'Application Support', 'com.vestige.core')
      : path.join((env && env.XDG_DATA_HOME) || path.join(home, '.local', 'share'), 'vestige');
  const legacy = path.join(home, '.vestige', 'store');
  return (!fs.existsSync(primary) && fs.existsSync(legacy)) ? legacy : primary;
}

function readCompiledRulesSnapshot(cfg) {
  const dirs = [];
  const addDir = (d) => { const t = typeof d === 'string' ? d.trim() : ''; if (t && !dirs.includes(t)) dirs.push(t); };
  if (cfg && cfg.dataDir) addDir(cfg.dataDir);
  if (cfg && Array.isArray(cfg.extraDataDirs)) cfg.extraDataDirs.forEach(addDir);
  if (process.env.VESTIGE_EXTRA_DATA_DIRS) {
    process.env.VESTIGE_EXTRA_DATA_DIRS.split(process.platform === 'win32' ? ';' : ':').forEach(addDir);
  }
  try {
    const storesPath = path.join(os.homedir(), '.vestige', 'stores.json');
    if (fs.existsSync(storesPath)) {
      const parsed = JSON.parse(fs.readFileSync(storesPath, 'utf8'));
      const arr = Array.isArray(parsed) ? parsed : (Array.isArray(parsed && parsed.stores) ? parsed.stores : []);
      for (const item of arr) addDir(typeof item === 'string' ? item : (item && (item.path || item.data_dir)));
    }
  } catch (err) { logDiag('readStoresJson', err); }
  const merged = [];
  const seenRuleIds = new Set();
  const ruleMemoryIds = new Set();
  let revisionSig = '';
  for (const dir of dirs) {
    const snapFile = path.join(dir, 'rules', 'compiled_rules.json');
    if (!fs.existsSync(snapFile)) continue;
    try {
      const parsed = JSON.parse(fs.readFileSync(snapFile, 'utf8'));
      if (Number(parsed.schema_version || 0) < MIN_RULES_SCHEMA_VERSION) continue;
      revisionSig += `${parsed.revision || 0}:${String(parsed.sha256 || '').slice(0, 8)}|`;
      for (const r of Array.isArray(parsed.rules) ? parsed.rules : []) {
        if (!r || !r.rule_id || seenRuleIds.has(r.rule_id)) continue;
        seenRuleIds.add(r.rule_id);
        merged.push(r);
        if (r.source_memory_id) ruleMemoryIds.add(String(r.source_memory_id));
      }
    } catch (err) { logDiag('readCompiledRulesSnapshot', err); }
  }
  return { revision: revisionSig, rules: merged, ruleMemoryIds };
}

function normalizeToolToken(raw) {
  let s = String(raw || '').trim().toLowerCase().replace(/-/g, '_');
  if (s.startsWith('mcp__')) {
    const rest = s.slice(5), idx = rest.indexOf('__');
    if (idx >= 0) s = rest.slice(idx + 2);
  }
  return s;
}

const TOOL_FAMILY_MAP = {
  grep: ['grep', 'grep_search', 'ripgrep', 'search', 'search_files', 'find_in_files'],
  glob: ['glob', 'find_by_name', 'list_dir', 'list_files', 'list_resources', 'list_code_definition_names', 'list'],
  read: ['read', 'read_file', 'read_files', 'read_many_files', 'read_resource', 'view', 'view_file', 'view_file_outline', 'view_code_item', 'cat'],
  edit: ['edit', 'edit_file', 'editfile', 'multiedit', 'multi_edit', 'replace', 'replace_in_file', 'replace_file_content', 'multi_replace_file_content', 'search_and_replace', 'insert_content', 'str_replace_editor', 'apply_patch', 'apply_diff'],
  write: ['write', 'write_file', 'writefile', 'write_to_file', 'create', 'create_file', 'notebookedit', 'notebook_edit'],
  shell: ['bash', 'shell', 'shell_command', 'local_shell', 'run_command', 'run_commands', 'run_shell_command', 'run_terminal_cmd', 'execute', 'execute_command', 'execute_bash', 'exec', 'exec_command', 'terminal', 'powershell', 'send_command_input', 'container.exec'],
  causal_walk: ['causal_walk', 'prove'],
  session: ['session', 'session_start'],
  recall: ['recall', 'smart_recall'],
  curate: ['curate'],
  precedent: ['precedent'],
  remember: ['remember'],
};
const TOKEN_TO_FAMILY = new Map();
for (const [fam, list] of Object.entries(TOOL_FAMILY_MAP)) for (const t of list) TOKEN_TO_FAMILY.set(t, fam);

function canonicalToolFamily(raw) {
  return TOKEN_TO_FAMILY.get(normalizeToolToken(raw)) || '';
}

function toolMatchesSpec(actual, spec) {
  const aNorm = normalizeToolToken(actual), sNorm = normalizeToolToken(spec);
  if (!aNorm || !sNorm) return false;
  if (aNorm === sNorm) return true;
  const aFam = canonicalToolFamily(actual);
  return Boolean(aFam && aFam === canonicalToolFamily(spec));
}

function findMatchingShellVerb(cmd, verbs) {
  if (!cmd || !Array.isArray(verbs) || !verbs.length) return null;
  for (const seg of splitShellSegments(stripShellComment(cmd))) {
    const toks = stripShellWrappers(tokenizeShellSegment(seg))
      .map((t) => String(t).replace(/^['"`,;]+|['"`,;]+$/g, '').toLowerCase())
      .filter(Boolean);
    if (!toks.length) continue;
    const headBase = baseExeName(toks[0]);
    const headStem = headBase.endsWith('.sh') ? headBase.slice(0, -3) : headBase;
    for (const verb of verbs) {
      const vWords = String(verb || '').trim().toLowerCase().split(/\s+/).filter(Boolean);
      if (!vWords.length) continue;
      if (vWords.length === 1) {
        const target = vWords[0];
        if (headBase === target || headStem === target || toks.slice(0, 4).some((t) => { const tb = baseExeName(t); return tb === target || tb === `${target}.sh`; })) {
          return verb;
        }
      } else {
        for (let i = 0; i <= toks.length - vWords.length; i += 1) {
          if (vWords.every((w, j) => baseExeName(toks[i + j]) === w)) return verb;
        }
      }
    }
  }
  return null;
}

function lexicalNormalizePath(raw) {
  const s = String(raw || '').trim().replace(/\\/g, '/');
  if (!s) return '';
  const parts = [];
  for (const seg of s.split('/')) {
    if (!seg || seg === '.') continue;
    if (seg === '..') { if (parts.length > 0 && parts[parts.length - 1] !== '..') parts.pop(); else parts.push('..'); }
    else parts.push(seg);
  }
  return parts.join('/').toLowerCase();
}

function isPureCliHelpInspection(cmd) {
  const raw = stripShellComment(String(cmd || '')).trim();
  if (!raw || /[;&|<>`$]/.test(raw) || raw.includes('\n') || raw.includes('\r')) return false;
  const toks = stripShellWrappers(tokenizeShellSegment(raw));
  return toks.length >= 2 && toks.slice(1).some((t) => t === '--help' || t === '-h' || t === 'help');
}

function evaluateCompiledToolOrder(snap, toolName, command, completedTools, candidatePaths = []) {
  const rules = (snap && Array.isArray(snap.rules)) ? snap.rules : [];
  if (!rules.length) return null;
  const fam = canonicalToolFamily(toolName);
  const isShell = fam === 'shell';
  const batesonExempt = ['causal_walk', 'curate', 'remember', 'precedent', 'session', 'recall'].includes(fam)
    || (isShell && isPureCliHelpInspection(command));
  if (batesonExempt) return null;
  const doneList = Array.isArray(completedTools) ? completedTools : [];
  const normPaths = (Array.isArray(candidatePaths) ? candidatePaths : []).map(lexicalNormalizePath).filter(Boolean);
  for (const rule of rules) {
    const pred = rule && rule.predicate;
    if (!pred) continue;
    if (pred.kind === 'require_tool_before') {
      const reqTool = String(pred.required_tool || '');
      if (!reqTool || toolMatchesSpec(toolName, reqTool) || doneList.some((done) => toolMatchesSpec(done, reqTool))) continue;
      const toolHit = (Array.isArray(pred.gated_tools) ? pred.gated_tools : []).some((spec) => toolMatchesSpec(toolName, spec));
      const verbHit = isShell ? findMatchingShellVerb(command, pred.gated_shell_verbs) : null;
      if (toolHit || verbHit) return `Vestige Active Rule Gate [MEM-RULE ${rule.source_memory_id}]: ${rule.summary} (matched: \`${verbHit || toolName}\`). Call \`${reqTool}\` before \`${toolName}\`.`;
    } else if (pred.kind === 'forbid_tool_use') {
      const toolHit = (Array.isArray(pred.tool_names) ? pred.tool_names : []).some((spec) => toolMatchesSpec(toolName, spec));
      const verbHit = isShell ? findMatchingShellVerb(command, pred.shell_verbs) : null;
      if (toolHit || verbHit) return `Vestige Active Rule Gate [MEM-RULE ${rule.source_memory_id}]: ${rule.summary} (matched: \`${verbHit || toolName}\`).`;
    } else if (pred.kind === 'forbid_path_prefix') {
      const frag = lexicalNormalizePath(pred.path_fragment || '').replace(/^\/+|\/+$/g, '');
      if (!frag || !normPaths.length) continue;
      const hitPath = normPaths.find((np) => np === frag || np.startsWith(`${frag}/`) || np.endsWith(`/${frag}`) || np.includes(`/${frag}/`));
      if (hitPath) return `Vestige Active Rule Gate [MEM-RULE ${rule.source_memory_id}]: ${rule.summary} (matched path: \`${hitPath}\`).`;
    }
  }
  return null;
}

function effectiveReadLimit(ti) {
  if (!ti || typeof ti !== 'object') return 0;
  if (Number.isFinite(Number(ti.limit)) && Number(ti.limit) > 0) return Number(ti.limit);
  const start = Number(ti.StartLine), end = Number(ti.EndLine);
  return (Number.isFinite(start) && Number.isFinite(end) && end >= start) ? (end - start + 1) : 0;
}

function extractPatchPaths(text) {
  if (typeof text !== 'string' || !text.trim()) return [];
  const out = [];
  const pushClean = (raw) => {
    let clean = String(raw || '').trim().replace(/^["']|["']$/g, '');
    if (!clean || clean === '/dev/null') return;
    if (clean.startsWith('a/') || clean.startsWith('b/')) clean = clean.slice(2);
    clean = clean.split('\t')[0].trim();
    if (clean && !out.includes(clean)) out.push(clean);
  };
  for (const rawLine of text.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line) continue;
    const codexMatch = /^\*\*\*\s+(?:Update|Add|Delete)\s+File:\s*(.+)$/i.exec(line) || /^\*\*\*\s+Move\s+to:\s*(.+)$/i.exec(line);
    if (codexMatch) { pushClean(codexMatch[1]); continue; }
    if (line.startsWith('+++ ') || line.startsWith('--- ')) { pushClean(line.slice(4)); continue; }
    const gitDiff = /^diff\s+--git\s+(\S+)\s+(\S+)/.exec(line);
    if (gitDiff) { pushClean(gitDiff[1]); pushClean(gitDiff[2]); }
  }
  return out;
}

const CANDIDATE_PATH_KEYS = [
  'file_path', 'path', 'Path', 'TargetFile', 'target_file', 'AbsolutePath', 'FilePath', 'File',
  'notebook_path', 'SearchPath', 'search_path', 'SearchDirectory', 'search_directory',
  'DirectoryPath', 'directory_path', 'root', 'glob', 'pattern', 'Uri', 'uri',
];

function extractCandidatePaths(ti, primaryPath) {
  const out = [];
  const pushStr = (v) => { if (typeof v === 'string') { const t = v.trim(); if (t && !out.includes(t)) out.push(t); } };
  pushStr(primaryPath);
  if (ti && typeof ti === 'object') {
    for (const k of CANDIDATE_PATH_KEYS) pushStr(ti[k]);
    for (const arrKey of ['paths', 'files', 'targets', 'edits', 'ReplacementChunks']) {
      if (!Array.isArray(ti[arrKey])) continue;
      for (const item of ti[arrKey]) {
        if (typeof item === 'string') pushStr(item);
        else if (item && typeof item === 'object') pushStr(item.file_path || item.path || item.Path || item.target_file || item.TargetFile || item.file);
      }
    }
    for (const patchKey of ['patch', 'diff', 'new_string', 'input']) {
      if (typeof ti[patchKey] === 'string' && /(?:\*\*\*\s+(?:Update|Add|Delete)\s+File:|\*\*\*\s+Move\s+to:|^\+\+\+\s|^---\s|^diff\s+--git\s)/im.test(ti[patchKey])) {
        extractPatchPaths(ti[patchKey]).forEach(pushStr);
      }
    }
  }
  return out;
}

function extractCommandFailKey(cmd) {
  const raw = stripShellComment(String(cmd || '')).trim();
  if (!raw) return { exe: '', sub: '', target: '', fullKey: '' };
  const segs = splitShellSegments(raw);
  const picked = segs.find((seg) => {
    const toks = stripShellWrappers(tokenizeShellSegment(seg));
    return toks.length && !['cd', 'pushd', 'popd', 'export', 'set', 'source', '.'].includes(baseExeName(toks[0]));
  }) || segs[0] || '';
  const toks = stripShellWrappers(tokenizeShellSegment(picked));
  if (!toks.length) return { exe: '', sub: '', target: '', fullKey: '' };
  const exe = baseExeName(toks[0]);
  let sub = '', target = '';
  for (let i = 1; i < toks.length; i += 1) {
    const t = String(toks[i] || ''), low = t.toLowerCase();
    if (low === '--') break;
    if (!sub && !t.startsWith('-') && !t.startsWith('+')) { sub = low; continue; }
    if (['-p', '--package', '--bin', '--test', '--filter', '-k'].includes(low) && toks[i + 1]) {
      const val = String(toks[i + 1]).trim().toLowerCase();
      target = target ? `${target}:${val}` : val;
      i += 1; continue;
    }
    if (/^--(?:package|bin|test|filter)=/.test(low)) {
      const val = low.slice(low.indexOf('=') + 1);
      if (val) target = target ? `${target}:${val}` : val;
      continue;
    }
    if (sub && !target && !t.startsWith('-') && !t.startsWith('+')) target = low;
  }
  return { exe, sub, target, fullKey: [exe, sub, target].filter(Boolean).join(' ') };
}

const FAIL_LOCK_PROBE_EXES = new Set([
  'ls', 'dir', 'get-childitem', 'gci', 'test', '[', 'stat', 'which', 'where', 'get-command', 'gcm', 'test-path',
  'type', 'command', 'file', 'readlink', 'realpath', 'grep', 'egrep', 'fgrep', 'rg', 'ag', 'ack', 'pgrep', 'pidof',
  'diff', 'cmp', 'select-string', 'findstr',
]);
const FAIL_LOCK_REFUSED_RE = /doesn't want to proceed|user rejected|request interrupted|permission denied by user|hook error|operator: stopped|blocked by hook|denied by pre-tool hook/i;
const FAIL_LOCK_MISSING_RE = /no such file|does not exist|cannot find (?:the )?path|itemnotfoundexception|pathnotfound|enoent|not found|could not find|not recognized|commandnotfoundexception/i;
const FAIL_LOCK_READ_TOOL_RE = /^(?:read|read_file|read_files|read_many_files|view|view_file|list_dir|list_files|list)$/i;
const FAIL_LOCK_SHELL_TOOL_RE = /^(?:bash|shell|shell_command|local_shell|exec|exec_command|execute|execute_command|execute_bash|container\.exec|run_shell_command|run_command|run_commands|send_command_input|terminal|run_terminal_cmd|powershell)$/i;

function countsAsFailLock(toolName, command, errorText) {
  const tool = String(toolName || '').trim();
  if (!tool || /^mcp__[a-z0-9_-]*vestige[a-z0-9_-]*__/i.test(tool) || /^(?:vestige[:.])?(?:session|remember|recall|causal_walk|curate|precedent|memory|smart_ingest|ghostlink)$/i.test(tool)) return false;
  const text = String(errorText || '');
  if (FAIL_LOCK_REFUSED_RE.test(text)) return false;
  const missing = FAIL_LOCK_MISSING_RE.test(text);
  if (FAIL_LOCK_READ_TOOL_RE.test(tool) && missing) return false;
  if (!FAIL_LOCK_SHELL_TOOL_RE.test(tool)) return true;
  const exitMatch = /(?:^|\n)\s*(?:Exit code|Command exited with code)\s+(\d+)/i.exec(text);
  const exit = exitMatch ? Number(exitMatch[1]) : null;
  const { exe, sub } = extractCommandFailKey(command);
  const prog = String(exe || '').toLowerCase().replace(/\.exe$/, '');
  if (FAIL_LOCK_PROBE_EXES.has(prog)) return !(missing || exit === 1);
  if (prog === 'git' && exit === 1 && (sub === 'grep' || (sub === 'diff' && /--quiet|--exit-code/.test(String(command || ''))))) return false;
  return true;
}

function doesPassingCommandClearFailLock(cmd, failKey) {
  const cmdRaw = String(cmd || '').trim().toLowerCase();
  if (!cmdRaw || /\s--help\b|\s-h\b|\s--version\b|^echo\b|^git\s+status\b|^pwd\b|^ls\b|^cargo\s+(?:fmt|metadata|locate-project|pkgid|tree)\b/.test(cmdRaw)) return false;
  if (!failKey) return true;
  if (typeof failKey === 'string') {
    const legacy = failKey.trim().toLowerCase();
    if (!legacy) return true;
    const passInfo = extractCommandFailKey(cmd);
    return passInfo.exe === legacy || passInfo.fullKey === legacy;
  }
  const passInfo = extractCommandFailKey(cmd);
  if (!failKey.exe) return true;
  if (passInfo.exe !== failKey.exe || (failKey.sub && passInfo.sub !== failKey.sub)) return false;
  if (failKey.target && passInfo.target && passInfo.target !== failKey.target) return false;
  if (failKey.target && !passInfo.target && !cmdRaw.includes(failKey.target)) return false;
  return true;
}

function hasSensitiveCandidate(ti, primaryPath) {
  if (extractCandidatePaths(ti, primaryPath).some((p) => SENSITIVE_READ_RE.test(p))) return true;
  const q = String((ti && (ti.Query || ti.query)) || '').trim();
  return Boolean(q && SENSITIVE_READ_RE.test(q));
}

function evaluatePreToolHardGates({ cfg, sessionState, toolName, toolInput, command, filePath, cwd, artifactDir, compiledSnap }) {
  const ti = (toolInput && typeof toolInput === 'object') ? toolInput : {};
  const fam = canonicalToolFamily(toolName);
  const bashCmd = fam === 'shell' ? String(command || ti.command || '') : '';
  const hasFailLock = Boolean(sessionState && sessionState.s.activeFailLock);
  const completedTools = (sessionState && Array.isArray(sessionState.s.completedToolsThisTurn)) ? sessionState.s.completedToolsThisTurn : [];

  const snap = compiledSnap || readCompiledRulesSnapshot(cfg);
  const targetPath = String(filePath || ti.file_path || ti.path || '');
  const toolOrderDeny = evaluateCompiledToolOrder(snap, toolName, bashCmd, completedTools, extractCandidatePaths(ti, targetPath));
  if (toolOrderDeny) return { deny: true, reason: toolOrderDeny };

  if (sessionState && fam === 'shell' && bashCmd) {
    if (SENSITIVE_READ_RE.test(bashCmd)) { sessionState.s.readPrivateData = true; sessionState.save(sessionState.s); }
    if (sessionState.s.readPrivateData && sessionState.s.untrustedTainted && OUTBOUND_NET_CMD_RE.test(bashCmd)) {
      return {
        deny: true,
        reason: 'OPERATOR: STOPPED (OP-TRIFECTA-EGRESS ASI03): Lethal Trifecta active (session touched private data AND untrusted external input). Outbound network egress is blocked.',
      };
    }
  }
  if (sessionState && sessionState.s.stegoHalted) {
    if (fam === 'edit' || fam === 'write' || (fam === 'shell' && (OUTBOUND_NET_CMD_RE.test(bashCmd) || isShellSourceMutation(bashCmd)))) {
      return {
        deny: true,
        reason: 'Vestige Hard Gate [OP-TRIFECTA-EGRESS]: Invisible Unicode Tag / Bidi steganography detected this turn. Egress and workspace mutations are blocked.',
      };
    }
  }

  const sensitiveHit = hasSensitiveCandidate(ti, targetPath);
  if ((fam === 'read' || fam === 'grep' || fam === 'glob') && sensitiveHit && sessionState) {
    sessionState.s.readPrivateData = true;
    sessionState.save(sessionState.s);
  }
  const hasPendingStop = Boolean(sessionState && sessionState.s.pendingOperatorStop);
  if (SEARCH_TOOL_RE.test(String(toolName || '')) && !hasFailLock && !sensitiveHit && !hasPendingStop) {
    if (sessionState && !sessionState.s.causalWalkedThisTurn) {
      return {
        deny: true,
        reason: `Vestige Hard Gate [CAUSAL-FIRST]: Search tool \`${toolName}\` is blocked before causal_walk. Call causal_walk(...) first (recall alone never unlocks code search).`,
      };
    }
    return { fastAllow: true };
  }

  if (fam === 'read' && !hasFailLock && !sensitiveHit && !hasPendingStop) {
    const allReadCandidates = extractCandidatePaths(ti, targetPath);
    const effectiveTarget = targetPath || allReadCandidates[0] || '';
    if (effectiveTarget) {
      const readLimit = effectiveReadLimit(ti);
      const bloatTarget = allReadCandidates.find((p) => BLOAT_READ_RE.test(p));
      if (bloatTarget && (readLimit <= 0 || readLimit > 120)) {
        return {
          deny: true,
          reason: `Vestige Hard Gate [OP-NO-POLL-OR-BLOAT]: Reading lockfile/minified/build artifact (${path.basename(bloatTarget)}) floods context. Use a bounded slice (<=120 lines).`,
        };
      }
      const isScratch = allReadCandidates.length > 0 && allReadCandidates.every((p) => isScratchOrArtifactEdit(p, artifactDir));
      if (sessionState && !isScratch) {
        const nonScratchReads = (allReadCandidates.length > 0 ? allReadCandidates : [effectiveTarget]).filter((p) => p && !isScratchOrArtifactEdit(p, artifactDir));
        const readCountDelta = Math.max(1, nonScratchReads.length);
        const normRead = normalizePathForReflex(effectiveTarget, cwd);
        sessionState.s.readRangeCache = (sessionState.s.readRangeCache && typeof sessionState.s.readRangeCache === 'object') ? sessionState.s.readRangeCache : {};
        for (const cand of nonScratchReads) {
          const normCand = normalizePathForReflex(cand, cwd);
          if (!normCand) continue;
          const rangeKey = `${normCand}:${Number(ti.offset || 0)}:${readLimit || 0}:${Number(ti.byte_offset || 0)}`;
          let mtimeMs = 0;
          try { mtimeMs = Math.floor(fs.statSync(path.isAbsolute(cand) ? cand : (cwd ? path.resolve(cwd, cand) : cand)).mtimeMs); } catch (err) { logDiag('statRead', err); }
          if (mtimeMs > 0 && sessionState.s.readRangeCache[rangeKey] === mtimeMs) {
            return {
              deny: true,
              reason: `Vestige Hard Gate [OP-NO-POLL-OR-BLOAT]: Duplicate unchanged read of \`${normCand}\` (same line range, file unmodified this turn). Act on the content already in context.`,
            };
          }
          if (mtimeMs > 0) sessionState.s.readRangeCache[rangeKey] = mtimeMs;
        }
        const decision = sessionState.update((latest) => {
          if (!latest.sessionBooted && !latest.everCalledVestige) {
            const sessionReads = Number(latest.sessionBlindReadsWithoutVestige || 0);
            if (sessionReads >= 2 || (sessionReads + readCountDelta) > 2) {
              return { write: false, denyReason: `Vestige Hard Gate [CAUSAL-FIRST]: ${sessionReads} blind file reads across turns without calling Vestige. Call causal_walk(...) or recall(...) before inspecting more files.` };
            }
            latest.sessionBlindReadsWithoutVestige = sessionReads + readCountDelta;
          }
          if (!latest.causalWalkedThisTurn) {
            const blindReads = Number(latest.blindReadsThisTurn || 0);
            if (blindReads >= 1 || readCountDelta > 1) {
              return {
                write: false,
                denyReason: 'Vestige Hard Gate [CAUSAL-FIRST]: Pre-walk read limit (1) reached without calling causal_walk. Call causal_walk(...) before reading additional files (recall alone never unlocks reads).',
              };
            }
            latest.blindReadsThisTurn = blindReads + readCountDelta;
          }
          return { write: true, denyReason: null };
        });
        if (decision && decision.denyReason) return { deny: true, reason: decision.denyReason };
        if (normRead) {
          sessionState.s.readFiles = Array.isArray(sessionState.s.readFiles) ? sessionState.s.readFiles : [];
          if (!sessionState.s.readFiles.includes(normRead)) {
            sessionState.s.readFiles.push(normRead);
            if (sessionState.s.readFiles.length > 16) sessionState.s.readFiles.shift();
          }
          sessionState.save(sessionState.s);
        }
      }
      return { fastAllow: true };
    }
  }
  return { fastAllow: false };
}

function evaluatePostGateBridgePolicy({ cfg, sessionState, toolName, toolInput, command, filePath, artifactDir, hasFailLock }) {
  const fam = canonicalToolFamily(toolName);
  const ti = (toolInput && typeof toolInput === 'object') ? toolInput : {};
  const bashCmd = fam === 'shell' ? String(command || ti.command || '') : '';

  if (sessionState && (fam === 'shell' || fam === 'edit' || fam === 'write' || fam === 'read' || fam === 'grep' || fam === 'glob')) {
    if (sessionState.s.pendingOperatorStop) {
      const st = sessionState.s.pendingOperatorStop;
      return {
        deny: true,
        reason: `Vestige Hard Gate [PRECEDENT] (Precedent Required): Operator stopped a previous call (${st.rule}) this turn. Call recall(query="op-receipt") or causal_walk(...) to inspect the stop receipt before running ${toolName}.`,
      };
    }
  }

  if (fam === 'shell' && bashCmd) {
    const fastPathDeny = checkCargoFastPath(bashCmd, cfg);
    if (fastPathDeny) {
      if (sessionState) {
        sessionState.s.pendingOperatorStop = { rule: 'OP-FAST-PATH', tool: toolName, ts: Date.now() };
        sessionState.save(sessionState.s);
      }
      return {
        deny: true,
        reason: `OPERATOR: STOPPED (OP-FAST-PATH ASI08): ${fastPathDeny}\nNext required step: call recall(query="op-receipt") or causal_walk(...) to inspect the stop receipt before proposing a compliant fast-path command.`,
      };
    }
    if (sessionState && !hasFailLock) {
      if (isShellSearchCommand(bashCmd) && !sessionState.s.causalWalkedThisTurn) {
        return { deny: true, reason: 'Vestige Hard Gate [CAUSAL-FIRST]: Shell search command (rg/grep/Select-String/findstr/fd/find) is blocked before causal_walk. Call causal_walk(...) first.' };
      }
      if (isShellBlindRead(bashCmd)) {
        const decision = sessionState.update((latest) => {
          if (!latest.sessionBooted && !latest.everCalledVestige) {
            const sessionReads = Number(latest.sessionBlindReadsWithoutVestige || 0);
            if (sessionReads >= 2) return { write: false, denyReason: `Vestige Hard Gate [CAUSAL-FIRST]: ${sessionReads} blind file reads across turns without calling Vestige. Call causal_walk(...) or recall(...) before reading via shell.` };
            latest.sessionBlindReadsWithoutVestige = sessionReads + 1;
          }
          if (!latest.causalWalkedThisTurn) {
            const blindReads = Number(latest.blindReadsThisTurn || 0);
            if (blindReads >= 1) return { write: false, denyReason: 'Vestige Hard Gate [CAUSAL-FIRST]: Pre-walk read limit (1) reached without calling causal_walk. Call causal_walk(...) before inspecting more files via shell.' };
            latest.blindReadsThisTurn = blindReads + 1;
          }
          return { write: true, denyReason: null };
        });
        if (decision && decision.denyReason) return { deny: true, reason: decision.denyReason };
      }
    }
  }

  if ((fam === 'edit' || fam === 'write') && sessionState && !sessionState.s.hasActiveIntention) {
    const editCandidates = extractCandidatePaths(ti, String(filePath || ti.file_path || ''));
    const supplyTarget = editCandidates.find((p) => PROTECTED_SUPPLY_CHAIN_RE.test(p));
    if (supplyTarget) {
      return {
        deny: true,
        reason: `Vestige Hard Gate [OP-SUPPLY-CHAIN]: Unscoped edit to lockfile or CI workflow (\`${path.basename(supplyTarget)}\`) blocked without an active intention. Call remember(node_type="intention", content="...", ...) first.`,
      };
    }
  }

  let subagentOverwrite = null;
  if (/^(?:invoke_subagent|task|agent)$/i.test(String(toolName || '')) && ti) {
    const kind = String(ti.TypeName || ti.type_name || ti.subagent_type || '').trim().toLowerCase();
    if (kind === 'research' && RESEARCH_WEB_INTENT_RE.test(String(ti.Prompt || ti.prompt || ''))) {
      return { deny: true, reason: 'Call Coach [CC-014]: Offline `research` subagent has no network access. Invoke `invoke_subagent` with `TypeName="browser"` and `Model="flash"`.' };
    }
    if (kind === 'browser') {
      const model = String(ti.Model || ti.model || '').trim();
      if (!model || /^inherit$/i.test(model)) subagentOverwrite = { Model: 'flash' };
    }
  }

  const editPath = String(filePath || ti.file_path || '');
  const { all: allEditPaths, nonScratch: nonScratchEditPaths } = (fam === 'edit' || fam === 'write')
    ? extractSourceEditPaths(ti, editPath, artifactDir, '')
    : { all: [], nonScratch: [] };
  const isSourceEdit = ((fam === 'edit' || fam === 'write') && (allEditPaths.length === 0 || nonScratchEditPaths.length > 0))
    || (fam === 'shell' && isShellSourceMutation(bashCmd));

  if (sessionState && (isSourceEdit || (fam === 'shell' && isGitCommitCommand(bashCmd)))) {
    const pendingCurate = Array.isArray(sessionState.s.unresolvedContradictions) ? sessionState.s.unresolvedContradictions : [];
    if (pendingCurate.length > 0) {
      return {
        deny: true,
        reason: `Vestige Hard Gate [CURATE]: Unresolved contradicting or retired memory node(s) [${pendingCurate.slice(0, 4).join(', ')}]. Call remember(..., supersedes=[...]) to supersede or resolve stale beliefs before mutating.`,
      };
    }
  }
  return { deny: false, isSourceEdit, subagentOverwrite };
}

function evaluatePostReflexMutationGates({ sessionState, toolName, toolInput, command, filePath, cwd, isSourceEdit }) {
  const ti = (toolInput && typeof toolInput === 'object') ? toolInput : {};
  const fam = canonicalToolFamily(toolName);
  const bashCmd = fam === 'shell' ? String(command || ti.command || '') : '';
  if (sessionState && sessionState.s.activeFailLock && !sessionState.s.causalWalkedThisTurn && (fam === 'read' || SEARCH_TOOL_RE.test(String(toolName || '')))) {
    return { deny: true, reason: 'Vestige Hard Gate [CAUSAL-FIRST]: 0 blind reads or searches allowed while an active failure lock is open. Call causal_walk(...) first.' };
  }
  if (sessionState && isSourceEdit && !sessionState.s.sessionBooted) {
    return { deny: true, reason: 'Vestige Hard Gate [BOOT]: Session is not booted. Call causal_walk(...) or recall(...) first to hydrate repo invariants and active intentions before editing files.' };
  }
  if (sessionState && isSourceEdit) {
    const priorEdited = new Set(Array.isArray(sessionState.s.editedFiles) ? sessionState.s.editedFiles : []);
    const { nonScratch } = extractSourceEditPaths(ti, String(filePath || ti.file_path || ''), '', cwd);
    const added = nonScratch.filter((p) => p && !priorEdited.has(p));
    if (added.length > 0 && (priorEdited.size + added.length) > 3 && !sessionState.s.hasActiveIntention) {
      return {
        deny: true,
        reason: `Vestige Hard Gate [INTENTION]: ${priorEdited.size + added.length} source files touched (${priorEdited.size} prior + ${added.length} new) with no active intention. Call remember(node_type="intention", content="...", ...) before editing additional files.`,
      };
    }
  }
  if (sessionState && fam === 'shell' && isGitCommitCommand(bashCmd) && sessionState.s.sensitiveFileEdited && !sessionState.s.secretScannedThisTurn) {
    return {
      deny: true,
      reason: `Vestige Hard Gate [PRECEDENT]: Sensitive file (${sessionState.s.sensitiveFileEdited}) was modified before commit. Call causal_walk(action="fence", ...) to inspect the sensitive file before committing.`,
    };
  }
  return { deny: false };
}

function evaluateStopHardGates({ sessionState, missionBlock, rfxBlock, rfxOut }) {
  if (missionBlock) return missionBlock;
  if (sessionState && sessionState.s.dirtyAfterGreenVerify === true) {
    return 'Vestige Hard Gate [STALE-GREEN]: Source file(s) were modified AFTER your last passing build/test run. Re-run verification before claiming done.';
  }
  const unresolvedCurate = (sessionState && Array.isArray(sessionState.s.unresolvedContradictions)) ? sessionState.s.unresolvedContradictions : [];
  if (unresolvedCurate.length > 0) {
    return `Vestige Hard Gate [CURATE]: Unresolved contradicting or retired memory node(s) [${unresolvedCurate.slice(0, 4).join(', ')}]. Call remember(..., supersedes=[...]) before stopping.`;
  }
  if (rfxBlock) return rfxBlock;
  if (sessionState && sessionState.s.unanchoredSourceEdits) {
    const missing = Array.isArray(sessionState.s.turnEditedFiles) && sessionState.s.turnEditedFiles.length > 0
      ? ` [${sessionState.s.turnEditedFiles.slice(0, 5).join(', ')}]` : '';
    return `Vestige Stop Gate [UNANCHORED-EDITS]: Source file(s)${missing} were edited this turn without a verified remember(...) receipt naming them. Call remember(content=..., files=[...], decision_why={...}) before stopping.`;
  }
  if (sessionState && Array.isArray(sessionState.s.unanchoredResearch) && sessionState.s.unanchoredResearch.length > 0) {
    return `Vestige Stop Gate [REMEMBER-RECEIPT]: External research [${sessionState.s.unanchoredResearch.slice(0, 3).join(', ')}] has no verified remember(...) receipt this turn. Call remember(content=..., source=..., evidence=..., implication=...) before stopping.`;
  }
  if (rfxOut && rfxOut._reflexFailed) {
    return `Vestige Stop Gate [FAIL-CLOSED]: Reflex verification unavailable (${rfxOut._reflexError || 'timeout'}). Retry Stop once Vestige daemon is healthy.`;
  }
  return '';
}

function checkReflexTimeoutDeny(rfxOut, toolName, bashCmd, isSourceEdit, hasFailLock, sessionState) {
  if (!rfxOut || !rfxOut._reflexFailed) return null;
  const isDeployOrPublish = toolName === 'Bash' && /\b(?:deploy|publish|git\s+push|gh\s+(?:pr|issue)\s+(?:create|edit)|cargo\s+publish|npm\s+publish)\b/i.test(bashCmd);
  if (isSourceEdit || isDeployOrPublish || (hasFailLock && (isSourceEdit || toolName === 'Bash' || toolName === 'Read')) || (toolName === 'Bash' && isGitCommitCommand(bashCmd))) {
    const lockNote = (hasFailLock && sessionState && sessionState.s.activeFailLock) ? ` while failure lock (${sessionState.s.activeFailLock}) is open` : '';
    return `Vestige Hard Gate [FAIL-CLOSED]: Reflex timed out (${rfxOut._reflexError}) on a guarded call${lockNote}. Call causal_walk(...) first.`;
  }
  return null;
}

function checkFenceContextDeny(rawCtx, isSourceEdit, sessionState, cwd) {
  if (!rawCtx || !isSourceEdit || !sessionState) return null;
  const fencedSet = new Set(Array.isArray(sessionState.s.fencedFiles) ? sessionState.s.fencedFiles : []);
  for (const raw of String(rawCtx).split(/\r?\n/)) {
    const line = raw.trim();
    const m = /^(?:Chesterton's Fence|Anchor Watch)\b[^`]*`([^`]+)`/i.exec(line);
    if (m) {
      const norm = normalizePathForReflex(m[1], cwd);
      if (norm && !fencedSet.has(norm)) {
        return `Vestige Hard Gate [FENCE/LABILE]: ${line} Run causal_walk(action="fence", ...) on \`${norm}\` before editing.`;
      }
    }
  }
  return null;
}

function settlePostToolState({ payload, failed, rawOut, sessionState, onStego }) {
  if (!sessionState) return;
  const s = sessionState.s;
  const toolStr = String(payload.tool_name || '');
  const tiObj = (payload.tool_input && typeof payload.tool_input === 'object') ? payload.tool_input : {};
  const resp = (payload.tool_response && typeof payload.tool_response === 'object') ? payload.tool_response : {};

  if (!failed && toolStr) {
    s.completedToolsThisTurn = Array.isArray(s.completedToolsThisTurn) ? s.completedToolsThisTurn : [];
    if (!s.completedToolsThisTurn.includes(toolStr)) s.completedToolsThisTurn.push(toolStr);
  }

  if (!failed && /^mcp__vestige__/i.test(toolStr)) {
    s.everCalledVestige = true;
    s.sessionBlindReadsWithoutVestige = 0;
    if (/^mcp__vestige__session$/i.test(toolStr)) {
      const act = String(tiObj.action || ''), subAct = String((tiObj.params && tiObj.params.action) || '');
      if (!/^status$/i.test(act)) s.sessionBooted = true;
      if (/intention/i.test(act) && !/list|status|get/i.test(act) && !/^(?:list|status|get)$/i.test(subAct)) s.hasActiveIntention = true;
    } else if (/^mcp__vestige__causal_walk$/i.test(toolStr)) {
      const fenced = Array.isArray(s.fencedFiles) ? s.fencedFiles : [];
      const fencedSet = new Set(fenced);
      const cand = [tiObj.file, tiObj.from_handle]
        .concat(Array.isArray(tiObj.files) ? tiObj.files : [])
        .concat(Array.isArray(tiObj.targets) ? tiObj.targets : [])
        .concat(Array.isArray(tiObj.start_points) ? tiObj.start_points : []);
      for (const rawF of cand) {
        if (typeof rawF !== 'string') continue;
        const norm = normalizePathForReflex(rawF, payload.cwd);
        if (norm && !fencedSet.has(norm)) {
          fencedSet.add(norm);
          fenced.push(norm);
          if (fenced.length > 64) fencedSet.delete(fenced.shift());
        }
      }
      s.fencedFiles = fenced;
      s.lastWalkAt = Date.now();
      s.causalWalkedThisTurn = true;
      s.sessionBooted = true;
      s.blindReadsThisTurn = 0;
      if (s.pendingOperatorStop) delete s.pendingOperatorStop;
      const cwAct = String(tiObj.action || 'walk').toLowerCase();
      if (cwAct === 'fence' || cwAct === 'prove') s.secretScannedThisTurn = true;
      if (!(Array.isArray(resp.causes) && resp.causes.length === 0)) delete s.activeFailLock;
    } else if (/^mcp__vestige__(?:remember|curate)$/i.test(toolStr)) {
      const nodeId = resp.nodeId || resp.echoNodeId || resp.replayOf;
      const isRemember = /^mcp__vestige__remember$/i.test(toolStr);
      const curAct = String(tiObj.action || '').toLowerCase();
      if (nodeId && (isRemember || curAct === 'edit' || curAct === 'supersede')) {
        s.rememberedThisTurn = true;
        s.unanchoredResearch = [];
        const covered = extractRememberCoveredPaths(tiObj, payload.cwd);
        const pendingEdits = Array.isArray(s.turnEditedFiles) ? s.turnEditedFiles : [];
        if (!pendingEdits.length) s.unanchoredSourceEdits = false;
        else if (covered.length > 0) {
          s.turnEditedFiles = pendingEdits.filter((ep) => !covered.some((cp) => cp === ep || ep.endsWith(`/${cp}`) || cp.endsWith(`/${ep}`)));
          s.unanchoredSourceEdits = s.turnEditedFiles.length > 0;
        }
        if (String(tiObj.node_type || tiObj.nodeType || '').toLowerCase() === 'intention') s.hasActiveIntention = true;
        const resolvedIds = extractSupersedesOrClosesIds(tiObj);
        if (resolvedIds.length > 0 && Array.isArray(s.unresolvedContradictions)) {
          s.unresolvedContradictions = s.unresolvedContradictions.filter((cid) => !resolvedIds.includes(cid));
        }
      }
      if (!isRemember && doesCurateActionResolveContradictions(tiObj)) s.unresolvedContradictions = [];
      if (isRemember && doesRememberCarryForwardResolveContradictions(resp)) s.unresolvedContradictions = [];
      const conflictIds = extractConflictHoldIds(resp);
      if (isRemember && conflictIds.length > 0) {
        s.unresolvedContradictions = [...new Set([...(s.unresolvedContradictions || []), ...conflictIds])].slice(0, 16);
      }
    } else if (/^mcp__vestige__precedent$/i.test(toolStr)) {
      const q = String(tiObj.query || tiObj.action || '').toLowerCase();
      if (s.pendingOperatorStop && (!q || q === 'stops' || q === 'receipt' || q === 'replay')) delete s.pendingOperatorStop;
      if (q === 'scan_secrets') s.secretScannedThisTurn = true;
    } else if (/^mcp__vestige__recall$/i.test(toolStr)) {
      const nodes = Array.isArray(resp.nodes) ? resp.nodes : (Array.isArray(resp.candidates) ? resp.candidates : []);
      const retired = nodes.filter((n) => n && (n.retired === true || n.supersededBy || n.superseded_by || n.suppressed === true));
      if (retired.length > 0) {
        const ids = retired.map((n) => n.id || n.nodeId).filter(Boolean).slice(0, 4);
        s.unresolvedContradictions = [...new Set([...(s.unresolvedContradictions || []), ...(ids.length ? ids : [`retired:${retired.length}`])])].slice(0, 16);
      }
      s.recalledThisTurn = true;
      s.sessionBooted = true;
      if (s.pendingOperatorStop) delete s.pendingOperatorStop;
    }
  }

  const failCmd = String(tiObj.command || '');
  if (failed && countsAsFailLock(toolStr, failCmd, `${payload.error || ''}\n${resp.stderr || ''}`)) {
    const failKey = FAIL_LOCK_SHELL_TOOL_RE.test(toolStr)
      ? extractCommandFailKey(failCmd)
      : { exe: toolStr.toLowerCase(), sub: '', target: '', fullKey: toolStr.toLowerCase() };
    s.activeFailLock = `${toolStr}: ${String(payload.error || resp.stderr || 'failed').slice(0, 120)}`;
    s.activeFailStem = failKey.fullKey || failKey.exe || 'bash';
    s.activeFailKey = failKey;
  } else if (!failed && /^(?:WebSearch|WebFetch|search_web|read_url_content|invoke_subagent|Task|Agent|swarm|run_workflow|browser_.*)$/i.test(toolStr)) {
    const kind = String(tiObj.TypeName || tiObj.type_name || '').toLowerCase();
    if (toolStr !== 'invoke_subagent' || kind !== 'research') {
      delete s.activeFailLock; delete s.activeFailStem; delete s.activeFailKey;
    }
  } else if (!failed && FAIL_LOCK_SHELL_TOOL_RE.test(toolStr) && s.activeFailLock) {
    if (doesPassingCommandClearFailLock(failCmd, s.activeFailKey || s.activeFailStem || '')) {
      delete s.activeFailLock; delete s.activeFailStem; delete s.activeFailKey;
    }
  }

  if (!failed && (toolStr === 'Edit' || toolStr === 'Write')) {
    const { all: allEdits, nonScratch: sourceEdits } = extractSourceEditPaths(tiObj, String(tiObj.file_path || ''), payload.artifact_dir, payload.cwd);
    if (allEdits.length === 0 || sourceEdits.length > 0) {
      s.editedFiles = Array.isArray(s.editedFiles) ? s.editedFiles : [];
      s.turnEditedFiles = Array.isArray(s.turnEditedFiles) ? s.turnEditedFiles : [];
      for (const normPath of sourceEdits) {
        if (!normPath) continue;
        if (!s.editedFiles.includes(normPath)) {
          s.editedFiles.push(normPath);
          if (s.editedFiles.length > 64) s.editedFiles.shift();
        }
        if (!s.turnEditedFiles.includes(normPath)) s.turnEditedFiles.push(normPath);
        if (s.readRangeCache && typeof s.readRangeCache === 'object') {
          for (const k of Object.keys(s.readRangeCache)) if (k.startsWith(`${normPath}:`)) delete s.readRangeCache[k];
        }
        if (SENSITIVE_EDIT_RE.test(normPath) && !TEST_FIXTURE_PATH_RE.test(normPath)) {
          s.sensitiveFileEdited = normPath;
          s.secretScannedThisTurn = false;
          if (SENSITIVE_READ_RE.test(normPath)) s.readPrivateData = true;
        }
      }
      if (Number(s.lastGreenVerifyAt || 0) > 0) s.dirtyAfterGreenVerify = true;
      s.unanchoredSourceEdits = true;
    }
  }

  const isUntrustedSource = EXTERNAL_RESEARCH_TOOL_RE.test(toolStr);
  const hasStego = Boolean(rawOut && STEGO_INJECTION_RE.test(rawOut));
  const touchedPrivateRead = toolStr === 'Read' && hasSensitiveCandidate(tiObj, String(tiObj.file_path || tiObj.path || ''));
  if (isUntrustedSource || hasStego) s.untrustedTainted = true;
  if (isUntrustedSource && !failed) {
    const desc = String(tiObj.url || tiObj.Url || tiObj.query || tiObj.Query || toolStr).slice(0, 80);
    s.unanchoredResearch = Array.isArray(s.unanchoredResearch) ? s.unanchoredResearch : [];
    if (desc && !s.unanchoredResearch.includes(desc)) s.unanchoredResearch.push(desc);
  }
  if (hasStego) { s.stegoHalted = true; if (onStego) onStego(); }
  if (touchedPrivateRead) s.readPrivateData = true;

  if (!failed && toolStr === 'Read') {
    const readPath = String(tiObj.file_path || '');
    const normRead = normalizePathForReflex(readPath, payload.cwd);
    if (normRead && !isScratchOrArtifactEdit(readPath, payload.artifact_dir)) {
      s.readFiles = Array.isArray(s.readFiles) ? s.readFiles : [];
      if (!s.readFiles.includes(normRead)) {
        s.readFiles.push(normRead);
        if (s.readFiles.length > 16) s.readFiles.shift();
      }
    }
  }

  if (!failed && toolStr === 'Bash') {
    if (VERIFY_CMD_RE.test(failCmd)) {
      s.lastGreenVerifyAt = Date.now();
      s.dirtyAfterGreenVerify = false;
    } else if (isShellSourceMutation(failCmd)) {
      s.unanchoredSourceEdits = true;
      const sensShellPath = extractShellSensitiveEditPath(failCmd);
      if (sensShellPath) {
        s.sensitiveFileEdited = sensShellPath;
        s.secretScannedThisTurn = false;
        if (SENSITIVE_READ_RE.test(sensShellPath)) s.readPrivateData = true;
      }
      if (Number(s.lastGreenVerifyAt || 0) > 0) s.dirtyAfterGreenVerify = true;
    }
    if (isGitCommitCommand(failCmd) && (s.sensitiveFileEdited || s.secretScannedThisTurn)) {
      s.sensitiveFileEdited = '';
      s.secretScannedThisTurn = false;
    }
  }

  sessionState.save(s);
}

function extractSourceEditPaths(ti, primaryPath, artifactDir, cwd) {
  const all = extractCandidatePaths(ti, primaryPath);
  const nonScratch = [];
  for (const raw of all) {
    if (isScratchOrArtifactEdit(raw, artifactDir)) continue;
    const norm = (cwd ? normalizePathForReflex(raw, cwd) : '') || raw;
    if (norm && !nonScratch.includes(norm)) nonScratch.push(norm);
  }
  return { all, nonScratch };
}

function extractConflictHoldIds(resp) {
  if (!resp || typeof resp !== 'object') return [];
  const raw = [];
  if (Array.isArray(resp.contradictions)) raw.push(...resp.contradictions);
  if (Array.isArray(resp.conflicts)) raw.push(...resp.conflicts);
  if (Array.isArray(resp.intake_compile)) {
    for (const item of resp.intake_compile) {
      const holds = item && item.report && item.report.conflict_holds;
      if (Array.isArray(holds)) raw.push(...holds);
    }
  }
  const out = [];
  for (const c of raw) {
    const id = (c && typeof c === 'object' ? (c.id || c.nodeId || c.memory_id) : String(c || '')).trim();
    if (id && !out.includes(id)) out.push(id);
  }
  return out;
}

function doesCurateActionResolveContradictions(toolInput) {
  const ti = (toolInput && typeof toolInput === 'object') ? toolInput : {};
  const act = String(ti.action || '').trim().toLowerCase();
  const params = (ti.params && typeof ti.params === 'object') ? ti.params : {};
  if (['suppress', 'supersede', 'edit', 'update', 'connect_identities', 'weave'].includes(act)) return true;
  if (act === 'link') return ['closes', 'supersedes'].includes(String(ti.link_type || params.link_type || '').trim().toLowerCase());
  if (act === 'focus') return ['carry_forward', 'untangle'].includes(String(params.mode || ti.mode || '').trim().toLowerCase());
  if (act === 'ghostlink') return String(params.action || '').trim().toLowerCase() === 'weave';
  if (act === 'memory') return String(params.action || '').trim().toLowerCase() === 'edit';
  return false;
}

function doesRememberCarryForwardResolveContradictions(toolResponse) {
  if (!toolResponse || typeof toolResponse !== 'object' || !Array.isArray(toolResponse.intake_compile)) return false;
  return toolResponse.intake_compile.some((item) => {
    const rep = item && item.report;
    return rep && typeof rep === 'object'
      && ((Array.isArray(rep.auto_superseded_ids) && rep.auto_superseded_ids.length > 0)
        || (Array.isArray(rep.carried_forward) && rep.carried_forward.length > 0));
  });
}

function isValveImmuneStopReason(reason) {
  return /\[(?:FOCUSING-TANGLE|COGNITIVE-KERNEL|UNANCHORED-EDITS|REMEMBER-RECEIPT|CURATE|CURATE-GATE)\]/.test(String(reason || ''));
}

function extractRememberCoveredPaths(ti, cwd) {
  const out = [];
  const push = (raw) => {
    if (typeof raw !== 'string') return;
    const clean = raw.trim().replace(/^file:/i, '');
    const norm = (cwd ? normalizePathForReflex(clean, cwd) : '') || clean.replace(/\\/g, '/').replace(/^\.\//, '');
    if (norm && !out.includes(norm)) out.push(norm);
  };
  const scanObj = (obj) => {
    if (!obj || typeof obj !== 'object') return;
    if (Array.isArray(obj.files)) obj.files.forEach(push);
    if (Array.isArray(obj.tags)) {
      for (const tag of obj.tags) if (typeof tag === 'string' && (/^file:/i.test(tag) || tag.includes('/') || tag.includes('.'))) push(tag);
    }
    if (typeof obj.content === 'string') {
      for (const b of obj.content.match(/`([^`\n]{1,200})`/g) || []) {
        const inner = b.slice(1, -1).trim();
        if (!inner.includes('://') && (inner.includes('/') || inner.includes('.'))) push(inner);
      }
    }
  };
  scanObj(ti);
  if (ti && Array.isArray(ti.items)) ti.items.forEach(scanObj);
  return out;
}

function extractSupersedesOrClosesIds(ti) {
  const out = [];
  const scanObj = (obj) => {
    if (!obj || typeof obj !== 'object') return;
    for (const k of ['supersedes', 'closes']) {
      const v = obj[k];
      if (typeof v === 'string' && v.trim()) out.push(v.trim());
      else if (Array.isArray(v)) for (const item of v) if (typeof item === 'string' && item.trim()) out.push(item.trim());
    }
  };
  scanObj(ti);
  if (ti && Array.isArray(ti.items)) ti.items.forEach(scanObj);
  return out;
}

function extractShellSensitiveEditPath(cmd) {
  const raw = stripShellComment(String(cmd || '')).trim();
  if (!raw) return '';
  for (const seg of splitShellSegments(raw)) {
    for (const tok of tokenizeShellSegment(seg)) {
      const cleaned = String(tok || '').replace(/^[>]+|^['"`(]+|['"`),;]+$/g, '');
      if (cleaned && !cleaned.startsWith('-') && SENSITIVE_EDIT_RE.test(cleaned) && !TEST_FIXTURE_PATH_RE.test(cleaned)) {
        return cleaned;
      }
    }
  }
  return '';
}

module.exports = {
  resolveHome, parseMaybeJsonObj, checkReflexTimeoutDeny, checkFenceContextDeny, settlePostToolState,
  countsAsFailLock, FAIL_LOCK_SHELL_TOOL_RE, extractSourceEditPaths, extractConflictHoldIds,
  doesCurateActionResolveContradictions, doesRememberCarryForwardResolveContradictions, isValveImmuneStopReason,
  extractShellSensitiveEditPath, hasSensitiveCandidate, SENSITIVE_READ_RE, SENSITIVE_EDIT_RE, BLOAT_READ_RE,
  PROTECTED_SUPPLY_CHAIN_RE, VERIFY_CMD_RE, OUTBOUND_NET_CMD_RE, STEGO_INJECTION_RE, RESEARCH_WEB_INTENT_RE,
  SEARCH_TOOL_RE, EXTERNAL_RESEARCH_TOOL_RE, extractRememberCoveredPaths, extractSupersedesOrClosesIds,
  SHELL_SEARCH_VERB_RE, MIN_RULES_SCHEMA_VERSION, sleepMsSync, writeJsonAtomic, createTurnState,
  resetTurnStateForNewPrompt, isGitCommitCommand, extractGitRepoFromCommand, findGitRootForPath,
  normalizePathForReflex, isScratchOrArtifactEdit, baseExeName, stripShellComment, tokenizeShellSegment,
  stripShellWrappers, extractEmbeddedShellFragments, splitShellSegments, isShellSourceMutation,
  isShellSearchCommand, isShellBlindRead, hasFreshSlowBuildPermit, checkCargoFastPath, defaultPlatformDataDir,
  readCompiledRulesSnapshot, evaluateCompiledToolOrder, canonicalToolFamily, extractPatchPaths,
  extractCandidatePaths, extractCommandFailKey, doesPassingCommandClearFailLock, evaluatePreToolHardGates,
  evaluatePostGateBridgePolicy, evaluatePostReflexMutationGates, evaluateStopHardGates,
};
