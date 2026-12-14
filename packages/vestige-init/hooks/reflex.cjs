#!/usr/bin/env node
'use strict';
// Command shim for `session(action="reflex")`, for hosts without Claude Code's `mcp_tool`
// hook type (Codex, Cursor, Gemini) and for Claude Code's SessionStart at launch,
// which fires before MCP servers connect. It forwards the hook's own fields to
// the Vestige server, which answers with the context to show, and maps that back
// to the host's hook JSON. Fail-open: any error prints {} and exits 0.
const fs = require('fs');
const path = require('path');
const { rpc } = require('./memory.cjs');

const VESTIGE_LEAVES = new Set([
  'session', 'remember', 'recall', 'causal_walk', 'curate', 'precedent',
  'memory', 'smart_ingest', 'ghostlink',
]);

// Canonical parameter allowlists for the 6 advertised MCP tools so learned alias rules
// never corrupt a valid field (e.g. never rewrite `precedent.limit` -> `action`).
const VALID_TOOL_KEYS = {
  session: new Set([
    'action', 'all_scopes', 'branch', 'changed_files', 'codebase', 'confirm', 'context', 'cwd',
    'detail_level', 'end', 'filters', 'format', 'head_commit', 'id', 'include_intentions',
    'include_predictions', 'include_status', 'intention', 'limit', 'max_items', 'memory_hook',
    'memory_id', 'mode', 'node_type', 'params', 'path', 'queries', 'repo_tag',
    'root', 'schema_introspection', 'scope', 'since', 'source', 'start', 'status', 'tags', 'tool',
    'view', 'write',
  ]),
  remember: new Set([
    'acceptedTagSuggestions', 'action', 'allowSecrets', 'allow_secrets', 'attributes',
    'batchMergePolicy', 'closes', 'content', 'decision_why', 'entities', 'evidence', 'files',
    'forceCreate', 'force_create', 'implication', 'intent_id', 'invariant', 'items', 'links',
    'nodeType', 'node_type', 'outputProfile',
    'params', 'previewTagSuggestions', 'provenance', 'rejected_alternatives', 'repo_path',
    'role', 'root_cause', 'scope', 'source', 'sourceUrl', 'source_url', 'supersedes',
    'symbols', 'tags', 'validFrom', 'validUntil', 'valid_from', 'valid_until', 'verification',
  ]),
  recall: new Set([
    'abstain_floor', 'detail_level', 'file', 'handle', 'id', 'includeCrossScope', 'include_retired',
    'include_superseded', 'include_suppressed', 'limit', 'min_retention', 'mode', 'node_type',
    'offset', 'query', 'scope', 'sort', 'tags', 'valid_at',
  ]),
  causal_walk: new Set([
    'action', 'check_working_tree', 'commit', 'direction', 'expected_id', 'file', 'files',
    'from_handle', 'include_evidence', 'lookback_days', 'max_hops', 'max_hunks', 'oracle_cmd',
    'out', 'promote', 'proposed_diff', 'provenance', 'repoPath', 'scan_limit', 'scope',
    'start_points', 'targets', 'valid_at',
  ]),
  curate: new Set([
    'action', 'confirm', 'content', 'id', 'identity_a', 'identity_b', 'link_type', 'memoryId',
    'mode', 'note', 'params', 'process_key', 'reason', 'referent_handle', 'role', 'scope',
    'source', 'source_id', 'target_id',
  ]),
  precedent: new Set([
    'agent', 'commit', 'cwd', 'decision', 'failure_id', 'limit', 'out', 'params', 'query',
    'receipt_id', 'remove_edge', 'repoPath', 'repository', 'rule', 'scan_limit', 'scope',
    'session', 'since', 'source', 'surface', 'text', 'withheld_slots',
  ]),
};

const PRECEDENT_QUERIES = new Set([
  'stops', 'receipt', 'replay', 'prove', 'forgotten_lesson',
  'verify_log', 'scan_secrets', 'selftest', 'reopen_triangle',
  'rules', 'lint_text',
]);

function vestigeLeaf(toolName) {
  if (typeof toolName !== 'string' || !toolName) return null;
  const low = toolName.trim();
  if (low.startsWith('mcp__')) {
    const parts = low.split('__');
    if (parts.length >= 3 && parts[1].includes('vestige')) return parts.slice(2).join('__');
    return null;
  }
  if (low.startsWith('vestige:') || low.startsWith('vestige.')) {
    const leaf = low.slice(8);
    return VESTIGE_LEAVES.has(leaf) ? leaf : null;
  }
  return VESTIGE_LEAVES.has(low) ? low : null;
}

function coachRulesPath(configFile) {
  if (process.env.PLUGIN_DATA) {
    return path.join(process.env.PLUGIN_DATA, 'coach-rules.json');
  }
  return path.join(path.dirname(configFile), 'coach-rules.json');
}

function isValidLearnedRule(rule) {
  if (!rule || !rule.leaf || !rule.badKey || !rule.goodKey || rule.badKey === rule.goodKey) return false;
  const validKeys = VALID_TOOL_KEYS[rule.leaf];
  if (!validKeys) return false;
  // Never learn a rule that renames a valid key OR maps to an invalid/unrelated key (e.g. `action`).
  if (validKeys.has(rule.badKey)) return false;
  if (!validKeys.has(rule.goodKey)) return false;
  if (rule.goodKey === 'action' && !/^(?:op|cmd|mode|verb)$/i.test(rule.badKey)) return false;
  return true;
}

function loadLearnedCoachRules(configFile) {
  if (!configFile) return [];
  try {
    const p = coachRulesPath(configFile);
    if (!fs.existsSync(p)) return [];
    const data = JSON.parse(fs.readFileSync(p, 'utf8'));
    return Array.isArray(data.rules) ? data.rules.filter(isValidLearnedRule) : [];
  } catch {
    return [];
  }
}

function saveLearnedCoachRule(configFile, rule) {
  if (!configFile || !isValidLearnedRule(rule)) return null;
  try {
    const p = coachRulesPath(configFile);
    fs.mkdirSync(path.dirname(p), { recursive: true });
    const existing = loadLearnedCoachRules(configFile);
    const dup = existing.find(r => r.leaf === rule.leaf && r.badKey === rule.badKey && r.goodKey === rule.goodKey);
    if (dup) return dup;
    const assigned = { id: `CC-L${String(existing.length + 1).padStart(3, '0')}`, ...rule };
    existing.push(assigned);
    const tmp = `${p}.tmp-${process.pid}-${Date.now()}-${Math.random().toString(16).slice(2, 8)}`;
    fs.writeFileSync(tmp, JSON.stringify({ rules: existing }, null, 2) + '\n', { mode: 0o600 });
    fs.renameSync(tmp, p);
    return assigned;
  } catch {
    return null;
  }
}

// Deterministic Call Coach (#520): zero model calls, never overwrites explicit agent values.
function coachPreToolUse(toolName, toolInput, learnedRules = []) {
  const leaf = vestigeLeaf(toolName);
  if (!leaf || !toolInput || typeof toolInput !== 'object' || Array.isArray(toolInput)) return null;
  const next = { ...toolInput };
  const notes = [];
  const applied = [];
  let estimatedSavedChars = 0;
  const has = key => Object.prototype.hasOwnProperty.call(next, key) && next[key] !== undefined;

  // CC-010: Refuse deprecated/unavailable delete or purge mutations before the call.
  if ((leaf === 'curate' || leaf === 'memory') && (next.action === 'delete' || next.action === 'purge')) {
    return {
      deny: true,
      ruleIds: ['CC-010'],
      reason: 'Call Coach [CC-010]: Strata is append-only; delete/purge are unavailable_in_4_0. Use curate(action="suppress", ...) to hide a record permanently or curate(action="supersede", ...) to replace a belief.',
    };
  }

  // CC-011: Refuse empty remember content before wasting a round trip.
  if (leaf === 'remember' && (!next.action || next.action === 'save') &&
      typeof next.content === 'string' && !next.content.trim() && !Array.isArray(next.items)) {
    return {
      deny: true,
      ruleIds: ['CC-011'],
      reason: 'Call Coach [CC-011]: remember `content` is empty or whitespace-only. Provide non-empty `content` or `items`.',
    };
  }

  // CC-002: GhostLink / curate weave note > 500 chars refused before call with exact count & limit.
  const isWeave = (leaf === 'ghostlink' && (!next.mode || next.mode === 'weave')) ||
    (leaf === 'curate' && next.action === 'weave');
  if (isWeave && typeof next.note === 'string') {
    const charCount = Array.from(next.note).length;
    if (charCount > 500) {
      const trimmed = Array.from(next.note).slice(0, 500).join('');
      const corrected = JSON.stringify({ ...next, note: trimmed });
      return {
        deny: true,
        ruleIds: ['CC-002'],
        reason: `Call Coach [CC-002]: weave note is ${charCount} characters (limit: 500). Shorten \`note\` to <= 500 chars; corrected call: ${corrected}`,
      };
    }
  }

  // CC-001: Rename alias `memory_id` (or `node_id` on curate) -> `memoryId` when absent.
  if (leaf === 'memory' || leaf === 'curate' || leaf === 'ghostlink' || leaf === 'remember') {
    if (!has('memoryId')) {
      if (has('memory_id')) {
        next.memoryId = next.memory_id;
        delete next.memory_id;
        applied.push('CC-001');
        notes.push('[CC-001] renamed alias memory_id -> memoryId (pass memoryId directly)');
      } else if (leaf === 'curate' && ['demote', 'promote', 'suppress'].includes(next.action) && has('node_id')) {
        next.memoryId = next.node_id;
        delete next.node_id;
        applied.push('CC-001');
        notes.push('[CC-001] renamed alias node_id -> memoryId');
      }
    }
  }

  // CC-006: On recall, rename `id` or `tag` -> `handle` when `handle` and `query` are absent.
  if (leaf === 'recall' && !has('handle') && !has('query')) {
    const srcKey = has('id') ? 'id' : (has('tag') ? 'tag' : null);
    if (srcKey) {
      next.handle = next[srcKey];
      delete next[srcKey];
      applied.push('CC-006');
      notes.push(`[CC-006] renamed alias ${srcKey} -> handle`);
    }
  }

  // CC-007: On remember, rename `text` or `message` -> `content` when `content` and `items` are absent.
  if (leaf === 'remember' && !has('content') && !has('items')) {
    const srcKey = has('text') ? 'text' : (has('message') ? 'message' : null);
    if (srcKey) {
      next.content = next[srcKey];
      delete next[srcKey];
      applied.push('CC-007');
      notes.push(`[CC-007] renamed alias ${srcKey} -> content`);
    }
  }

  // CC-008: On causal_walk, rename `handle`, `memory_id`, or `memoryId` -> `from_handle`.
  if (leaf === 'causal_walk' && !has('from_handle') && !has('start_points')) {
    const srcKey = has('handle') ? 'handle' : (has('memory_id') ? 'memory_id' : (has('memoryId') ? 'memoryId' : null));
    if (srcKey) {
      next.from_handle = next[srcKey];
      delete next[srcKey];
      applied.push('CC-008');
      notes.push(`[CC-008] renamed alias ${srcKey} -> from_handle`);
    }
  }

  // CC-016: On curate, normalize `action: "update"` -> `"edit"` (distinct from CC-013 invalid CLI flag --help lock).
  if (leaf === 'curate' && next.action === 'update') {
    next.action = 'edit';
    applied.push('CC-016');
    notes.push('[CC-016] normalized curate action update -> edit');
  }

  // CC-009: On precedent, map `action` -> `query` when valid, and rename `id` or `digest` -> `receipt_id`.
  if (leaf === 'precedent') {
    let precTouched = false;
    if (!has('query') && typeof next.action === 'string' && PRECEDENT_QUERIES.has(next.action)) {
      next.query = next.action;
      delete next.action;
      precTouched = true;
    }
    if ((!has('action') || next.action === 'get' || next.action === 'inspect' || next.query === 'receipt' || next.query === 'replay') && !has('receipt_id')) {
      const srcKey = has('id') ? 'id' : (has('digest') ? 'digest' : null);
      if (srcKey) {
        next.receipt_id = next[srcKey];
        delete next[srcKey];
        precTouched = true;
      }
    }
    if (precTouched) {
      applied.push('CC-009');
      notes.push('[CC-009] normalized precedent query/receipt_id selector');
    }
  }

  // CC-012: On session, normalize `tool_name` -> `tool` for view='tools' and default missing `action`.
  if (leaf === 'session') {
    let sessionTouched = false;
    if (next.view === 'tools' && !has('tool') && has('tool_name')) {
      next.tool = next.tool_name;
      delete next.tool_name;
      sessionTouched = true;
    }
    if (!has('action') && (Object.keys(next).length === 0 || has('view'))) {
      next.action = 'status';
      sessionTouched = true;
    }
    if (sessionTouched) {
      applied.push('CC-012');
      notes.push('[CC-012] normalized session status/tool selector');
    }
  }

  // CC-003: Bounded recall defaults when omitted by the agent (never changes explicit values).
  if (leaf === 'recall' && !has('handle') && !has('id') && !has('tag')) {
    let touched = false;
    if (next.limit === undefined) {
      next.limit = 10;
      touched = true;
      estimatedSavedChars += 2400;
    }
    if (next.detail_level === undefined) {
      next.detail_level = 'summary';
      touched = true;
      estimatedSavedChars += 3600;
    }
    if (touched) {
      applied.push('CC-003');
      notes.push('[CC-003] defaulted recall to limit=10, detail_level="summary" (set limit or detail_level explicitly to override)');
    }
  }

  // CC-004: Compact output profile on smart_ingest when omitted.
  if (leaf === 'smart_ingest' && next.output_profile === undefined) {
    next.output_profile = 'compact';
    applied.push('CC-004');
    estimatedSavedChars += 1800;
    notes.push('[CC-004] defaulted smart_ingest output_profile="compact" (set output_profile="standard" to override)');
  }

  // CC-005: Bounded scan_limit on causal_walk when omitted.
  if (leaf === 'causal_walk' && next.scan_limit === undefined) {
    next.scan_limit = 500;
    applied.push('CC-005');
    estimatedSavedChars += 2000;
    notes.push('[CC-005] defaulted causal_walk scan_limit=500 (set scan_limit explicitly to override)');
  }

  // Learned alias rules from PostToolUseFailure provenance (never clobber a valid schema key)
  const validKeys = VALID_TOOL_KEYS[leaf];
  for (const r of learnedRules) {
    if (r && r.leaf === leaf && r.badKey && r.goodKey &&
        !(validKeys && validKeys.has(r.badKey)) &&
        (!validKeys || validKeys.has(r.goodKey)) &&
        Object.prototype.hasOwnProperty.call(next, r.badKey) &&
        !Object.prototype.hasOwnProperty.call(next, r.goodKey)) {
      next[r.goodKey] = next[r.badKey];
      delete next[r.badKey];
      applied.push(r.id);
      notes.push(`[${r.id} derived_from:${r.derived_from}] renamed ${r.badKey} -> ${r.goodKey}`);
    }
  }

  if (!applied.length) return null;
  return {
    deny: false,
    ruleIds: applied,
    updatedInput: next,
    note: `Vestige Call Coach: ${notes.join('; ')}.`,
    estimatedSavedChars,
  };
}

function extractLearnedAliasFailure(toolName, errorText, derivedFrom) {
  const leaf = vestigeLeaf(toolName);
  if (!leaf || typeof errorText !== 'string' || !errorText) return null;
  const m = /unknown field [`'"]?([A-Za-z0-9_]+)[`'"]?,?\s*expected (?:one of )?[^]*?[`'"]?([A-Za-z0-9_]+)[`'"]?/i.exec(errorText) ||
    /invalid parameter [`'"]?([A-Za-z0-9_]+)[`'"]?;?\s*did you mean [`'"]?([A-Za-z0-9_]+)[`'"]?/i.exec(errorText) ||
    /unknown variant [`'"]?([A-Za-z0-9_]+)[`'"]?,?\s*expected (?:one of )?[^]*?[`'"]?([A-Za-z0-9_]+)[`'"]?/i.exec(errorText);
  if (!m || m[1] === m[2]) return null;
  const codeMatch = /\b(E_[A-Z0-9_]+|-32\d{3}|invalid_params)\b/.exec(errorText);
  return {
    leaf,
    code: codeMatch ? codeMatch[1] : 'invalid_params',
    badKey: m[1],
    goodKey: m[2],
    derived_from: derivedFrom || 'unknown-receipt',
  };
}

function coachReplay(rows, learnedRules = []) {
  const byRule = {};
  const ensure = id => (byRule[id] || (byRule[id] = { rule: id, prevented_failures: 0, rewritten_calls: 0, saved_chars: 0, receipts: [] }));
  for (const row of rows || []) {
    const tool = row.tool_name || row.tool || '';
    const ti = row.tool_input || row.arguments || {};
    const receipt = row.receipt_id || row.receipt || row.call_id || row.tool_use_id || 'unreceipted';
    const res = coachPreToolUse(tool, ti, learnedRules);
    if (!res) continue;
    for (const rid of res.ruleIds) {
      const b = ensure(rid);
      if (res.deny || ['CC-001', 'CC-006', 'CC-007', 'CC-008', 'CC-009', 'CC-012'].includes(rid) || rid.startsWith('CC-L')) b.prevented_failures += 1;
      if (!res.deny) b.rewritten_calls += 1;
      b.saved_chars += res.estimatedSavedChars || 0;
      b.receipts.push(receipt);
    }
  }
  return { total_calls: (rows || []).length, rules: Object.values(byRule) };
}

// Host event name -> the canonical (Claude Code) name reflex speaks.
const CANONICAL = {
  gemini: { BeforeTool: 'PreToolUse', AfterTool: 'PostToolUse', BeforeAgent: 'UserPromptSubmit', AfterAgent: 'Stop', SessionStart: 'SessionStart', PreCompress: 'PreCompact' },
  cursor: { preToolUse: 'PreToolUse', postToolUse: 'PostToolUse', postToolUseFailure: 'PostToolUseFailure', beforeSubmitPrompt: 'UserPromptSubmit', sessionStart: 'SessionStart', subagentStart: 'SubagentStart', preCompact: 'PreCompact', stop: 'Stop' },
};
const CURSOR_CONTEXT = new Set(['sessionStart', 'postToolUse', 'postToolUseFailure']);

function canonical(client, event) {
  return (CANONICAL[client] && CANONICAL[client][event]) || event;
}

function argumentsFor(client, event, input) {
  const pick = (...keys) => { for (const k of keys) if (typeof input[k] === 'string' && input[k]) return input[k]; return ''; };
  const toolInput = input.tool_input && typeof input.tool_input === 'object' ? input.tool_input : {};
  const response = input.tool_response && typeof input.tool_response === 'object' ? input.tool_response : {};
  const hasExplicitErr = Boolean(
    response.isError === true ||
    (typeof response.error === 'string' && response.error.trim()) ||
    (response.error && typeof response.error === 'object') ||
    (typeof input.error === 'string' && input.error.trim())
  );
  const exitCode = hasExplicitErr
    ? 1
    : (typeof response.exit_code === 'number'
      ? response.exit_code
      : (typeof response.status === 'number' ? response.status : (response.stderr ? 1 : 0)));

  let canonEvent = canonical(client, event);
  if (canonEvent === 'PostToolUse' && exitCode !== 0) {
    canonEvent = 'PostToolUseFailure';
  }

  return {
    action: 'hook', host: client, format: 'plain',
    event: canonEvent,
    session: pick('session_id', 'sessionId', 'conversation_id'),
    tool: pick('tool_name', 'toolName'),
    call: pick('tool_use_id', 'toolUseId', 'call_id'),
    agent: pick('agent_id', 'agentId'),
    command: typeof toolInput.command === 'string' ? toolInput.command : pick('command'),
    source: pick('source'),
    error: pick('error', 'error_message')
      || (typeof response.error === 'string' ? response.error : '')
      || (typeof response.stderr === 'string' ? response.stderr : ''),
    interrupt: input.is_interrupt === true ? 'true' : '',
    file: typeof toolInput.file_path === 'string'
      ? toolInput.file_path
      : (typeof toolInput.path === 'string'
        ? toolInput.path
        : (typeof toolInput.AbsolutePath === 'string'
          ? toolInput.AbsolutePath
          : (typeof toolInput.TargetFile === 'string'
            ? toolInput.TargetFile
            : (typeof toolInput.Path === 'string'
              ? toolInput.Path
              : (typeof toolInput.File === 'string'
                ? toolInput.File
                : (typeof toolInput.SearchPath === 'string'
                  ? toolInput.SearchPath
                  : (typeof toolInput.SearchDirectory === 'string'
                    ? toolInput.SearchDirectory
                    : (typeof toolInput.DirectoryPath === 'string'
                      ? toolInput.DirectoryPath
                      : (typeof toolInput.notebook_path === 'string'
                        ? toolInput.notebook_path
                        : (Array.isArray(toolInput.edits) && toolInput.edits[0] && typeof toolInput.edits[0].file_path === 'string'
                          ? toolInput.edits[0].file_path
                          : '')))))))))),
    cwd: pick('cwd'),
    summary: pick('compact_summary'),
    trigger: pick('trigger'),
    stdout: typeof response.stdout === 'string' ? response.stdout : '',
    stderr: typeof response.stderr === 'string' ? response.stderr : '',
    interrupted: response.interrupted === true ? 'true' : '',
    background: toolInput.run_in_background === true ? 'true' : '',
    exit_code: exitCode,
    from_model: pick('from_model', 'fromModel'),
    to_model: pick('to_model', 'toModel'),
    worktree_path: pick('worktree_path', 'worktreePath'),
    ...(Array.isArray(input.tool_calls) ? { tool_calls: input.tool_calls } : {}),
    ...(Array.isArray(input.open_intentions) ? { open_intentions: input.open_intentions } : {}),
    ...(Array.isArray(input.completed_tools) ? { completed_tools: input.completed_tools } : {}),
    // Enforcement inputs. The prompt and final message are read for literal
    // directive phrases and exact handles; Reflex never copies them into the ledger.
    prompt: pick('prompt', 'user_prompt'),
    last_assistant_message: pick('last_assistant_message', 'lastAssistantMessage'),
    stop_hook_active: input.stop_hook_active === true ? 'true' : '',
    tool_input: toolInput,
    tool_response: input.tool_response === undefined ? null : input.tool_response,
  };
}

// The decision Reflex returned, in each host's own shape. A block or deny is
// only ever passed through; the shim never invents one.
function hostOutput(client, event, context, decision = {}, enforce = true) {
  const canon = canonical(client, event);
  const reason = typeof decision.reason === 'string' ? decision.reason : '';
  const blockAllowed = canon === 'Stop' || canon === 'SubagentStop' || canon === 'PostToolBatch';
  const stopBlock = decision.decision === 'block' && reason && blockAllowed;
  const haltLoop = decision.continue === false;
  const stopReason = typeof decision.stopReason === 'string' ? decision.stopReason : reason;
  const deny = decision.permissionDecision === 'deny' && canon === 'PreToolUse';
  const denyReason = typeof decision.permissionDecisionReason === 'string' ? decision.permissionDecisionReason : 'Vestige ledger denied this call.';
  const updated = !deny && canon === 'PreToolUse' && decision.updatedInput && typeof decision.updatedInput === 'object' ? decision.updatedInput : null;
  // Upgrade Chesterton's Fence / Anchor Watch lines on PreToolUse into hard denies; never emit passive PreToolUse whispers on allow.
  let effectiveDeny = deny;
  let effectiveDenyReason = denyReason;
  if (enforce && !effectiveDeny && canon === 'PreToolUse' && context) {
    for (const rawLine of String(context).split(/\r?\n/)) {
      const line = rawLine.trim();
      if (/^(?:Chesterton's Fence|Anchor Watch)\b/i.test(line)) {
        effectiveDeny = true;
        effectiveDenyReason = `Vestige Hard Gate [FENCE/LABILE]: ${line} Call causal_walk(action="fence", ...) before editing.`;
        break;
      }
    }
  }
  let emitContext = context;
  if (canon === 'PreToolUse') {
    const staleLines = String(context || '')
      .split(/\r?\n/)
      .map((l) => l.trim())
      .filter((l) => l && /\b(?:stale|demoted|superseded|retired|retracted|was replaced by|stale-belief)\b/i.test(l));
    emitContext = staleLines.join('\n');
  }
  if (client === 'cursor') {
    const out = emitContext && CURSOR_CONTEXT.has(event) ? { additional_context: emitContext } : {};
    if (stopBlock) out.followup_message = reason;
    if (haltLoop) Object.assign(out, { continue: false, stopReason });
    if (effectiveDeny) Object.assign(out, { permission: 'deny', user_message: effectiveDenyReason, agent_message: effectiveDenyReason });
    if (updated && !effectiveDeny) Object.assign(out, { permission: 'allow', updated_input: updated });
    return out;
  }
  if (client === 'gemini') {
    const out = emitContext ? { hookSpecificOutput: { hookEventName: event, additionalContext: emitContext } } : {};
    if (stopBlock) Object.assign(out, { decision: 'block', reason });
    if (haltLoop) Object.assign(out, { continue: false, stopReason });
    if (effectiveDeny) Object.assign(out, { decision: 'deny', reason: effectiveDenyReason });
    if (updated && !effectiveDeny) {
      out.hookSpecificOutput = {
        ...(out.hookSpecificOutput || { hookEventName: event }),
        updatedInput: updated,
      };
    }
    return out;
  }
  const out = emitContext ? { hookSpecificOutput: { hookEventName: event, additionalContext: emitContext } } : {};
  if (stopBlock) Object.assign(out, { decision: 'block', reason });
  if (haltLoop) Object.assign(out, { continue: false, stopReason });
  const permReqBehavior = typeof decision.permitBehavior === 'string'
    ? decision.permitBehavior
    : (decision.permissionDecision === 'deny' ? 'deny' : '');
  const permReqMessage = typeof decision.permitMessage === 'string' && decision.permitMessage
    ? decision.permitMessage
    : (typeof decision.permissionDecisionReason === 'string' ? decision.permissionDecisionReason : '');
  if (canon === 'PermissionRequest' && permReqBehavior && (enforce || permReqBehavior !== 'deny')) {
    out.hookSpecificOutput = {
      ...(out.hookSpecificOutput || { hookEventName: event }),
      decision: {
        behavior: permReqBehavior,
        ...(permReqMessage ? { message: permReqMessage } : {}),
      },
    };
  }
  if (effectiveDeny) out.hookSpecificOutput = { ...(out.hookSpecificOutput || { hookEventName: event }), permissionDecision: 'deny', permissionDecisionReason: effectiveDenyReason };
  if (updated && !effectiveDeny) {
    out.hookSpecificOutput = {
      ...(out.hookSpecificOutput || { hookEventName: event }),
      updatedInput: updated,
    };
  }
  return out;
}

function failClosedOutput(client, eventName, reason) {
  const canon = canonical(client, eventName);
  if (canon === 'Stop' || canon === 'SubagentStop') {
    return hostOutput(client, eventName || canon, '', {
      decision: 'block',
      reason: `Vestige Hard Gate [FAIL-CLOSED]: ${reason}`,
    });
  }
  if (canon === 'PermissionRequest') {
    return hostOutput(client, eventName || 'PermissionRequest', '', {
      permitBehavior: 'deny',
      permitMessage: `Vestige Hard Gate [FAIL-CLOSED]: ${reason}`,
    });
  }
  return hostOutput(client, eventName || 'PreToolUse', '', {
    permissionDecision: 'deny',
    permissionDecisionReason: `Vestige Hard Gate [FAIL-CLOSED]: ${reason}`,
  });
}

async function run({ client, configFile, eventFlag, input, deadlineMs = 4000, enforceFlag }) {
  let transport;
  let args = { event: '', tool: '', tool_input: {} };
  let clientArg = client;
  let eventArg = eventFlag || '';
  let enforce = enforceFlag !== false;
  try {
    const config = configFile && fs.existsSync(configFile) ? JSON.parse(fs.readFileSync(configFile, 'utf8')) : {};
    const event = (typeof input.hook_event_name === 'string' && input.hook_event_name)
      || (typeof input.hookEventName === 'string' && input.hookEventName)
      || eventFlag
      || '';
    eventArg = event;
    args = argumentsFor(client, event, input);
    if (!enforce) args.enforce = 'off';
    const learned = loadLearnedCoachRules(configFile);
    const coached = args.event === 'PreToolUse'
      ? coachPreToolUse(args.tool, args.tool_input, learned)
      : null;
    if (coached && coached.deny && enforce) {
      return hostOutput(client, event || 'PreToolUse', '', {
        permissionDecision: 'deny',
        permissionDecisionReason: coached.reason,
      });
    }
    if (coached && coached.updatedInput) {
      args.tool_input = coached.updatedInput;
    }
    if (!args.event || !args.session || !config.binary) {
      if (coached && coached.updatedInput) {
        return hostOutput(client, event || 'PreToolUse', '', {
          updatedInput: coached.updatedInput,
        });
      }
      if (enforce && (args.event === 'PreToolUse' || args.event === 'PermissionRequest' || args.event === 'Stop' || args.event === 'SubagentStop')) {
        return failClosedOutput(client, event || args.event, `reflex binary or session missing on ${args.event}.`);
      }
      return {};
    }
    const baseArgs = Array.isArray(config.binaryArgs) ? config.binaryArgs : [];
    const rpcArgs = baseArgs.includes('--control-plane') ? baseArgs : [...baseArgs, '--control-plane'];
    transport = rpc(config.binary, rpcArgs, deadlineMs,
      { ...process.env, VESTIGE_HTTP_ENABLED: '0', VESTIGE_DASHBOARD_ENABLED: 'false', VESTIGE_AUTOPILOT_ENABLED: '0' });
    await transport.ready();
    const answer = await transport.tool('session', { action: 'reflex', params: args });
    const context = answer && typeof answer.context === 'string' ? answer.context : '';

    // Call Coach Learning on Non-Zero Exit / Failure (zero passive prompt append).
    if (args.event === 'PostToolUseFailure' || args.exit_code !== 0) {
      const handle = answer && (answer.memory || answer.failure_id);
      const learnedCandidate = extractLearnedAliasFailure(args.tool, args.error, handle || args.call);
      if (learnedCandidate) {
        saveLearnedCoachRule(configFile, learnedCandidate);
      }
    }

    const mergedDecision = { ...(answer || {}) };
    if (coached && coached.updatedInput && !mergedDecision.updatedInput) {
      mergedDecision.updatedInput = coached.updatedInput;
    }
    return hostOutput(client, event, context, mergedDecision, enforce);
  } catch (err) {
    if (process.env.VESTIGE_REFLEX_SURFACE_ERROR === '1') {
      return { _reflexError: String((err && err.message) || err || 'reflex unavailable') };
    }
    const canon = canonical(clientArg, eventArg);
    if (enforce && (canon === 'PreToolUse' || canon === 'PermissionRequest' || canon === 'Stop' || canon === 'SubagentStop')) {
      return failClosedOutput(clientArg, eventArg || canon, `${String((err && err.message) || err || 'reflex unavailable')}.`);
    }
    return {};
  } finally {
    if (transport) transport.close();
  }
}

async function main() {
  const argv = process.argv.slice(2); const value = flag => { const i = argv.indexOf(flag); return i >= 0 ? argv[i + 1] : undefined; };
  if (argv.includes('--replay')) {
    const logPath = value('--replay');
    const rows = logPath && fs.existsSync(logPath)
      ? fs.readFileSync(logPath, 'utf8').split(/\r?\n/).filter(Boolean).map(l => JSON.parse(l))
      : [];
    const report = coachReplay(rows, loadLearnedCoachRules(value('--config')));
    process.stdout.write(JSON.stringify(report, null, 2) + '\n', () => process.exit(0));
    return;
  }
  const client = value('--client') || 'claude';
  const eventFlag = value('--event') || '';
  const configFile = value('--config');
  let configDeadlineMs = NaN;
  let configEnforce = true;
  if (configFile && fs.existsSync(configFile)) {
    try {
      const cfg = JSON.parse(fs.readFileSync(configFile, 'utf8'));
      if (Number.isFinite(Number(cfg.deadlineMs)) && Number(cfg.deadlineMs) > 0) {
        configDeadlineMs = Number(cfg.deadlineMs);
      }
    } catch (cfgErr) {
      if (process.env.VESTIGE_DEBUG_HOOK === '1') process.stderr.write(`reflex config parse: ${cfgErr.message}\n`);
    }
  }
  const envDeadline = Number(process.env.VESTIGE_HOOK_DEADLINE_MS);
  const effectiveDeadlineMs = Number.isFinite(envDeadline) && envDeadline > 0
    ? envDeadline
    : (Number.isFinite(configDeadlineMs) && configDeadlineMs > 0 ? configDeadlineMs : 10000);
  const cliCeiling = Math.max(1500, effectiveDeadlineMs + 250);
  const MAX_STDIN_BYTES = 8 * 1024 * 1024;
  let raw = '';
  let truncated = false;
  let detectedEvent = eventFlag;
  if (argv.includes('--no-enforce')) configEnforce = false;
  const isFailClosedEvent = (ev) => {
    if (!configEnforce) return false;
    const c = canonical(client, ev);
    return !c || c === 'PreToolUse' || c === 'PermissionRequest' || c === 'Stop' || c === 'SubagentStop';
  };
  const hookTimeoutTimer = setTimeout(() => {
    const out = isFailClosedEvent(detectedEvent)
      ? failClosedOutput(client, detectedEvent || 'PreToolUse', `reflex hook timed out after ${cliCeiling}ms.`)
      : {};
    process.stdout.write(JSON.stringify(out) + '\n', () => process.exit(0));
  }, cliCeiling);
  for await (const chunk of process.stdin) {
    raw += chunk;
    if (raw.length > MAX_STDIN_BYTES) {
      truncated = true;
      break;
    }
  }
  if (truncated && isFailClosedEvent(detectedEvent)) {
    clearTimeout(hookTimeoutTimer);
    const out = failClosedOutput(client, detectedEvent || 'PreToolUse', `reflex stdin exceeded ${MAX_STDIN_BYTES} bytes.`);
    process.stdout.write(JSON.stringify(out) + '\n', () => process.exit(0));
    return;
  }
  let input = {};
  let parseInvalid = false;
  try {
    const parsed = JSON.parse(raw || '{}');
    if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
      input = parsed;
    } else {
      parseInvalid = true;
    }
  } catch {
    parseInvalid = true;
  }
  if (parseInvalid && isFailClosedEvent(detectedEvent)) {
    clearTimeout(hookTimeoutTimer);
    const out = failClosedOutput(client, detectedEvent || 'PreToolUse', `malformed JSON stdin on ${detectedEvent || 'PreToolUse'}.`);
    process.stdout.write(JSON.stringify(out) + '\n', () => process.exit(0));
    return;
  }
  if (typeof input.hook_event_name === 'string' && input.hook_event_name) detectedEvent = input.hook_event_name;
  else if (typeof input.hookEventName === 'string' && input.hookEventName) detectedEvent = input.hookEventName;
  const out = await run({ client, configFile, eventFlag: detectedEvent, input, deadlineMs: effectiveDeadlineMs, enforceFlag: configEnforce });
  clearTimeout(hookTimeoutTimer); process.stdout.write(JSON.stringify(out) + '\n', () => process.exit(0));
}

module.exports = { run, argumentsFor, hostOutput, canonical, coachPreToolUse, coachReplay, extractLearnedAliasFailure };
if (require.main === module) {
  main().catch((err) => {
    const argv = process.argv.slice(2); const value = f => { const i = argv.indexOf(f); return i >= 0 ? argv[i + 1] : undefined; };
    const client = value('--client') || 'claude';
    const eventFlag = value('--event') || '';
    const canonEv = canonical(client, eventFlag);
    const enforce = !argv.includes('--no-enforce');
    const out = enforce && (!canonEv || canonEv === 'PreToolUse' || canonEv === 'PermissionRequest' || canonEv === 'Stop' || canonEv === 'SubagentStop')
      ? failClosedOutput(client, eventFlag || 'PreToolUse', `${(err && err.message) || 'reflex hook crashed'}.`)
      : {};
    process.stdout.write(JSON.stringify(out) + '\n', () => process.exit(0));
  });
}
