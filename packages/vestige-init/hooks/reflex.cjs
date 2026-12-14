#!/usr/bin/env node
'use strict';
// Command shim for `session(action="reflex")` across Claude Code, Codex, Cursor, Gemini, and bridges.
const fs = require('fs');
const path = require('path');
const { rpc, atomic } = require('./memory.cjs');

const VESTIGE_LEAVES = new Set([
  'session', 'remember', 'recall', 'causal_walk', 'curate', 'precedent',
  'memory', 'smart_ingest', 'ghostlink',
]);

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
    'agent', 'commit', 'cwd', 'decision', 'failure_id', 'limit', 'out',
    'params', 'query', 'receipt_id', 'remove_edge', 'repoPath', 'repository', 'rule', 'scan_limit',
    'scope', 'session', 'since', 'source', 'surface', 'text', 'withheld_slots',
  ]),
};

const PRECEDENT_QUERIES = new Set([
  'stops', 'receipt', 'replay', 'prove', 'forgotten_lesson',
  'verify_log', 'scan_secrets', 'selftest', 'reopen_triangle', 'rules', 'lint_text',
]);

function vestigeLeaf(toolName) {
  if (typeof toolName !== 'string' || !toolName) return null;
  const low = toolName.trim();
  if (low.startsWith('mcp__')) {
    const parts = low.split('__');
    return (parts.length >= 3 && parts[1].includes('vestige')) ? parts.slice(2).join('__') : null;
  }
  if (low.startsWith('vestige:') || low.startsWith('vestige.')) {
    const leaf = low.slice(8);
    return VESTIGE_LEAVES.has(leaf) ? leaf : null;
  }
  return VESTIGE_LEAVES.has(low) ? low : null;
}

const coachRulesPath = configFile => path.join(process.env.PLUGIN_DATA || path.dirname(configFile), 'coach-rules.json');

function isValidLearnedRule(rule) {
  if (!rule || !rule.leaf || !rule.badKey || !rule.goodKey || rule.badKey === rule.goodKey) return false;
  const validKeys = VALID_TOOL_KEYS[rule.leaf];
  if (!validKeys || validKeys.has(rule.badKey) || !validKeys.has(rule.goodKey)) return false;
  return !(rule.goodKey === 'action' && !/^(?:op|cmd|mode|verb)$/i.test(rule.badKey));
}

function loadLearnedCoachRules(configFile) {
  if (!configFile) return [];
  try {
    const p = coachRulesPath(configFile);
    if (!fs.existsSync(p)) return [];
    const data = JSON.parse(fs.readFileSync(p, 'utf8'));
    return Array.isArray(data.rules) ? data.rules.filter(isValidLearnedRule) : [];
  } catch { return []; }
}

function saveLearnedCoachRule(configFile, rule) {
  if (!configFile || !isValidLearnedRule(rule)) return null;
  try {
    const existing = loadLearnedCoachRules(configFile);
    const dup = existing.find(r => r.leaf === rule.leaf && r.badKey === rule.badKey && r.goodKey === rule.goodKey);
    if (dup) return dup;
    const assigned = { id: `CC-L${String(existing.length + 1).padStart(3, '0')}`, ...rule };
    existing.push(assigned);
    atomic(coachRulesPath(configFile), { rules: existing });
    return assigned;
  } catch { return null; }
}

function coachPreToolUse(toolName, toolInput, learnedRules = []) {
  const leaf = vestigeLeaf(toolName);
  if (!leaf || !toolInput || typeof toolInput !== 'object' || Array.isArray(toolInput)) return null;
  const next = { ...toolInput }, notes = [], applied = [];
  let estimatedSavedChars = 0;
  const has = key => Object.prototype.hasOwnProperty.call(next, key) && next[key] !== undefined;
  const renameAlias = (dst, srcs, ruleId, fmtNote) => {
    const src = srcs.find(has);
    if (!src) return false;
    next[dst] = next[src]; delete next[src];
    applied.push(ruleId); notes.push(fmtNote(src));
    return true;
  };

  if ((leaf === 'curate' || leaf === 'memory') && (next.action === 'delete' || next.action === 'purge')) {
    return {
      deny: true, ruleIds: ['CC-010'],
      reason: 'Call Coach [CC-010]: Strata is append-only; delete/purge are unavailable_in_4_0. Use curate(action="suppress", ...) to hide a record permanently or curate(action="supersede", ...) to replace a belief.',
    };
  }
  if (leaf === 'remember' && (!next.action || next.action === 'save') && typeof next.content === 'string' && !next.content.trim() && !Array.isArray(next.items)) {
    return { deny: true, ruleIds: ['CC-011'], reason: 'Call Coach [CC-011]: remember `content` is empty or whitespace-only. Provide non-empty `content` or `items`.' };
  }
  if (((leaf === 'ghostlink' && (!next.mode || next.mode === 'weave')) || (leaf === 'curate' && next.action === 'weave')) && typeof next.note === 'string') {
    const chars = Array.from(next.note);
    if (chars.length > 500) {
      return {
        deny: true, ruleIds: ['CC-002'],
        reason: `Call Coach [CC-002]: weave note is ${chars.length} characters (limit: 500). Shorten \`note\` to <= 500 chars; corrected call: ${JSON.stringify({ ...next, note: chars.slice(0, 500).join('') })}`,
      };
    }
  }

  if ((leaf === 'memory' || leaf === 'curate' || leaf === 'ghostlink' || leaf === 'remember') && !has('memoryId')) {
    if (!renameAlias('memoryId', ['memory_id'], 'CC-001', () => '[CC-001] renamed alias memory_id -> memoryId (pass memoryId directly)')
        && leaf === 'curate' && ['demote', 'promote', 'suppress'].includes(next.action)) {
      renameAlias('memoryId', ['node_id'], 'CC-001', () => '[CC-001] renamed alias node_id -> memoryId');
    }
  }
  if (leaf === 'recall' && !has('handle') && !has('query')) renameAlias('handle', ['id', 'tag'], 'CC-006', k => `[CC-006] renamed alias ${k} -> handle`);
  if (leaf === 'remember' && !has('content') && !has('items')) renameAlias('content', ['text', 'message'], 'CC-007', k => `[CC-007] renamed alias ${k} -> content`);
  if (leaf === 'causal_walk' && !has('from_handle') && !has('start_points')) renameAlias('from_handle', ['handle', 'memory_id', 'memoryId'], 'CC-008', k => `[CC-008] renamed alias ${k} -> from_handle`);
  if (leaf === 'curate' && next.action === 'update') { next.action = 'edit'; applied.push('CC-016'); notes.push('[CC-016] normalized curate action update -> edit'); }

  if (leaf === 'precedent') {
    let precTouched = false;
    if (!has('query') && typeof next.action === 'string' && PRECEDENT_QUERIES.has(next.action)) {
      next.query = next.action; delete next.action; precTouched = true;
    }
    if ((!has('action') || next.action === 'get' || next.action === 'inspect' || next.query === 'receipt' || next.query === 'replay') && !has('receipt_id')) {
      const srcKey = ['id', 'digest'].find(has);
      if (srcKey) { next.receipt_id = next[srcKey]; delete next[srcKey]; precTouched = true; }
    }
    if (precTouched) { applied.push('CC-009'); notes.push('[CC-009] normalized precedent query/receipt_id selector'); }
  }

  if (leaf === 'session') {
    let sessionTouched = false;
    if (next.view === 'tools' && !has('tool') && has('tool_name')) { next.tool = next.tool_name; delete next.tool_name; sessionTouched = true; }
    if (!has('action') && (!Object.keys(next).length || has('view'))) { next.action = 'status'; sessionTouched = true; }
    if (sessionTouched) { applied.push('CC-012'); notes.push('[CC-012] normalized session status/tool selector'); }
  }

  if (leaf === 'recall' && !has('handle') && !has('id') && !has('tag')) {
    let touched = false;
    if (next.limit === undefined) { next.limit = 10; touched = true; estimatedSavedChars += 2400; }
    if (next.detail_level === undefined) { next.detail_level = 'summary'; touched = true; estimatedSavedChars += 3600; }
    if (touched) { applied.push('CC-003'); notes.push('[CC-003] defaulted recall to limit=10, detail_level="summary" (set limit or detail_level explicitly to override)'); }
  }
  if (leaf === 'smart_ingest' && next.output_profile === undefined) {
    next.output_profile = 'compact'; applied.push('CC-004'); estimatedSavedChars += 1800;
    notes.push('[CC-004] defaulted smart_ingest output_profile="compact" (set output_profile="standard" to override)');
  }
  if (leaf === 'causal_walk' && next.scan_limit === undefined) {
    next.scan_limit = 500; applied.push('CC-005'); estimatedSavedChars += 2000;
    notes.push('[CC-005] defaulted causal_walk scan_limit=500 (set scan_limit explicitly to override)');
  }

  const validKeys = VALID_TOOL_KEYS[leaf];
  for (const r of learnedRules) {
    if (r && r.leaf === leaf && r.badKey && r.goodKey && !(validKeys && validKeys.has(r.badKey)) && (!validKeys || validKeys.has(r.goodKey))
        && Object.prototype.hasOwnProperty.call(next, r.badKey) && !Object.prototype.hasOwnProperty.call(next, r.goodKey)) {
      next[r.goodKey] = next[r.badKey]; delete next[r.badKey];
      applied.push(r.id); notes.push(`[${r.id} derived_from:${r.derived_from}] renamed ${r.badKey} -> ${r.goodKey}`);
    }
  }

  if (!applied.length) return null;
  return { deny: false, ruleIds: applied, updatedInput: next, note: `Vestige Call Coach: ${notes.join('; ')}.`, estimatedSavedChars };
}

function extractLearnedAliasFailure(toolName, errorText, derivedFrom) {
  const leaf = vestigeLeaf(toolName);
  if (!leaf || typeof errorText !== 'string' || !errorText) return null;
  const m = /unknown field [`'"]?([A-Za-z0-9_]+)[`'"]?,?\s*expected (?:one of )?[^]*?[`'"]?([A-Za-z0-9_]+)[`'"]?/i.exec(errorText)
    || /invalid parameter [`'"]?([A-Za-z0-9_]+)[`'"]?;?\s*did you mean [`'"]?([A-Za-z0-9_]+)[`'"]?/i.exec(errorText)
    || /unknown variant [`'"]?([A-Za-z0-9_]+)[`'"]?,?\s*expected (?:one of )?[^]*?[`'"]?([A-Za-z0-9_]+)[`'"]?/i.exec(errorText);
  if (!m || m[1] === m[2]) return null;
  const codeMatch = /\b(E_[A-Z0-9_]+|-32\d{3}|invalid_params)\b/.exec(errorText);
  return { leaf, code: codeMatch ? codeMatch[1] : 'invalid_params', badKey: m[1], goodKey: m[2], derived_from: derivedFrom || 'unknown-receipt' };
}

function coachReplay(rows, learnedRules = []) {
  const byRule = {};
  const ensure = id => (byRule[id] || (byRule[id] = { rule: id, prevented_failures: 0, rewritten_calls: 0, saved_chars: 0, receipts: [] }));
  for (const row of rows || []) {
    const res = coachPreToolUse(row.tool_name || row.tool || '', row.tool_input || row.arguments || {}, learnedRules);
    if (!res) continue;
    const receipt = row.receipt_id || row.receipt || row.call_id || row.tool_use_id || 'unreceipted';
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

const CANONICAL = {
  gemini: { BeforeTool: 'PreToolUse', AfterTool: 'PostToolUse', BeforeAgent: 'UserPromptSubmit', AfterAgent: 'Stop', SessionStart: 'SessionStart', PreCompress: 'PreCompact' },
  cursor: { preToolUse: 'PreToolUse', postToolUse: 'PostToolUse', postToolUseFailure: 'PostToolUseFailure', beforeSubmitPrompt: 'UserPromptSubmit', sessionStart: 'SessionStart', subagentStart: 'SubagentStart', preCompact: 'PreCompact', stop: 'Stop' },
};
const CURSOR_CONTEXT = new Set(['sessionStart', 'postToolUse', 'postToolUseFailure']);
const canonical = (client, event) => (CANONICAL[client] && CANONICAL[client][event]) || event;
const isFailClosedCanon = c => c === 'PreToolUse' || c === 'PermissionRequest' || c === 'Stop' || c === 'SubagentStop';

function argumentsFor(client, event, input) {
  const pickObj = (obj, ...keys) => { for (const k of keys) if (typeof obj[k] === 'string' && obj[k]) return obj[k]; return ''; };
  const pick = (...keys) => pickObj(input, ...keys);
  const toolInput = input.tool_input && typeof input.tool_input === 'object' ? input.tool_input : {};
  const response = input.tool_response && typeof input.tool_response === 'object' ? input.tool_response : {};
  const hasExplicitErr = Boolean(
    response.isError === true || (typeof response.error === 'string' && response.error.trim())
    || (response.error && typeof response.error === 'object') || (typeof input.error === 'string' && input.error.trim())
  );
  const exitCode = hasExplicitErr ? 1 : (typeof response.exit_code === 'number' ? response.exit_code : (typeof response.status === 'number' ? response.status : (response.stderr ? 1 : 0)));
  let canonEvent = canonical(client, event);
  if (canonEvent === 'PostToolUse' && exitCode !== 0) canonEvent = 'PostToolUseFailure';

  return {
    action: 'hook', host: client, format: 'plain', event: canonEvent,
    session: pick('session_id', 'sessionId', 'conversation_id'),
    tool: pick('tool_name', 'toolName'),
    call: pick('tool_use_id', 'toolUseId', 'call_id'),
    agent: pick('agent_id', 'agentId'),
    command: typeof toolInput.command === 'string' ? toolInput.command : pick('command'),
    source: pick('source'),
    error: pick('error', 'error_message') || (typeof response.error === 'string' ? response.error : '') || (typeof response.stderr === 'string' ? response.stderr : ''),
    interrupt: input.is_interrupt === true ? 'true' : '',
    file: pickObj(toolInput, 'file_path', 'path', 'AbsolutePath', 'TargetFile', 'Path', 'File', 'SearchPath', 'SearchDirectory', 'DirectoryPath', 'notebook_path')
      || (Array.isArray(toolInput.edits) && toolInput.edits[0] && typeof toolInput.edits[0].file_path === 'string' ? toolInput.edits[0].file_path : ''),
    cwd: pick('cwd'), summary: pick('compact_summary'), trigger: pick('trigger'),
    stdout: typeof response.stdout === 'string' ? response.stdout : '',
    stderr: typeof response.stderr === 'string' ? response.stderr : '',
    interrupted: response.interrupted === true ? 'true' : '',
    background: toolInput.run_in_background === true ? 'true' : '',
    exit_code: exitCode,
    from_model: pick('from_model', 'fromModel'), to_model: pick('to_model', 'toModel'),
    worktree_path: pick('worktree_path', 'worktreePath'),
    ...(Array.isArray(input.tool_calls) ? { tool_calls: input.tool_calls } : {}),
    ...(Array.isArray(input.open_intentions) ? { open_intentions: input.open_intentions } : {}),
    ...(Array.isArray(input.completed_tools) ? { completed_tools: input.completed_tools } : {}),
    prompt: pick('prompt', 'user_prompt'),
    last_assistant_message: pick('last_assistant_message', 'lastAssistantMessage'),
    stop_hook_active: input.stop_hook_active === true ? 'true' : '',
    tool_input: toolInput,
    tool_response: input.tool_response === undefined ? null : input.tool_response,
  };
}

function hostOutput(client, event, context, decision = {}, enforce = true) {
  const canon = canonical(client, event);
  const reason = typeof decision.reason === 'string' ? decision.reason : '';
  const stopBlock = decision.decision === 'block' && reason && (canon === 'Stop' || canon === 'SubagentStop' || canon === 'PostToolBatch');
  const haltLoop = decision.continue === false;
  const stopReason = typeof decision.stopReason === 'string' ? decision.stopReason : reason;
  let effectiveDeny = decision.permissionDecision === 'deny' && canon === 'PreToolUse';
  let effectiveDenyReason = typeof decision.permissionDecisionReason === 'string' ? decision.permissionDecisionReason : 'Vestige ledger denied this call.';
  const updated = !effectiveDeny && canon === 'PreToolUse' && decision.updatedInput && typeof decision.updatedInput === 'object' ? decision.updatedInput : null;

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
  const emitContext = canon === 'PreToolUse'
    ? String(context || '').split(/\r?\n/).map(l => l.trim()).filter(l => l && /\b(?:stale|demoted|superseded|retired|retracted|was replaced by|stale-belief)\b/i.test(l)).join('\n')
    : context;

  if (client === 'cursor') {
    const out = emitContext && CURSOR_CONTEXT.has(event) ? { additional_context: emitContext } : {};
    if (stopBlock) out.followup_message = reason;
    if (haltLoop) Object.assign(out, { continue: false, stopReason });
    if (effectiveDeny) Object.assign(out, { permission: 'deny', user_message: effectiveDenyReason, agent_message: effectiveDenyReason });
    if (updated && !effectiveDeny) Object.assign(out, { permission: 'allow', updated_input: updated });
    return out;
  }

  const out = emitContext ? { hookSpecificOutput: { hookEventName: event, additionalContext: emitContext } } : {};
  const setHso = extra => { out.hookSpecificOutput = { ...(out.hookSpecificOutput || { hookEventName: event }), ...extra }; };
  if (stopBlock) Object.assign(out, { decision: 'block', reason });
  if (haltLoop) Object.assign(out, { continue: false, stopReason });
  if (client === 'gemini') {
    if (effectiveDeny) Object.assign(out, { decision: 'deny', reason: effectiveDenyReason });
    if (updated && !effectiveDeny) setHso({ updatedInput: updated });
    return out;
  }

  const permReqBehavior = typeof decision.permitBehavior === 'string' ? decision.permitBehavior : (decision.permissionDecision === 'deny' ? 'deny' : '');
  const permReqMessage = (typeof decision.permitMessage === 'string' && decision.permitMessage) ? decision.permitMessage : (typeof decision.permissionDecisionReason === 'string' ? decision.permissionDecisionReason : '');
  if (canon === 'PermissionRequest' && permReqBehavior && (enforce || permReqBehavior !== 'deny')) {
    setHso({ decision: { behavior: permReqBehavior, ...(permReqMessage ? { message: permReqMessage } : {}) } });
  }
  if (effectiveDeny) setHso({ permissionDecision: 'deny', permissionDecisionReason: effectiveDenyReason });
  if (updated && !effectiveDeny) setHso({ updatedInput: updated });
  return out;
}

function failClosedOutput(client, eventName, reason) {
  const canon = canonical(client, eventName);
  const msg = `Vestige Hard Gate [FAIL-CLOSED]: ${reason}`;
  if (canon === 'Stop' || canon === 'SubagentStop') return hostOutput(client, eventName || canon, '', { decision: 'block', reason: msg });
  if (canon === 'PermissionRequest') return hostOutput(client, eventName || 'PermissionRequest', '', { permitBehavior: 'deny', permitMessage: msg });
  return hostOutput(client, eventName || 'PreToolUse', '', { permissionDecision: 'deny', permissionDecisionReason: msg });
}

async function run({ client, configFile, eventFlag, input, deadlineMs = 4000, enforceFlag }) {
  let transport, eventArg = eventFlag || '';
  const enforce = enforceFlag !== false;
  try {
    const config = configFile && fs.existsSync(configFile) ? JSON.parse(fs.readFileSync(configFile, 'utf8')) : {};
    const event = (typeof input.hook_event_name === 'string' && input.hook_event_name)
      || (typeof input.hookEventName === 'string' && input.hookEventName) || eventFlag || '';
    eventArg = event;
    const args = argumentsFor(client, event, input);
    if (!enforce) args.enforce = 'off';
    const coached = args.event === 'PreToolUse' ? coachPreToolUse(args.tool, args.tool_input, loadLearnedCoachRules(configFile)) : null;
    if (coached && coached.deny && enforce) {
      return hostOutput(client, event || 'PreToolUse', '', { permissionDecision: 'deny', permissionDecisionReason: coached.reason });
    }
    if (coached && coached.updatedInput) args.tool_input = coached.updatedInput;
    if (!args.event || !args.session || !config.binary) {
      if (coached && coached.updatedInput) return hostOutput(client, event || 'PreToolUse', '', { updatedInput: coached.updatedInput });
      if (enforce && isFailClosedCanon(args.event)) return failClosedOutput(client, event || args.event, `reflex binary or session missing on ${args.event}.`);
      return {};
    }
    const baseArgs = Array.isArray(config.binaryArgs) ? config.binaryArgs : [];
    const rpcArgs = baseArgs.includes('--control-plane') ? baseArgs : [...baseArgs, '--control-plane'];
    transport = rpc(config.binary, rpcArgs, deadlineMs, { ...process.env, VESTIGE_HTTP_ENABLED: '0', VESTIGE_DASHBOARD_ENABLED: 'false', VESTIGE_AUTOPILOT_ENABLED: '0' });
    await transport.ready();
    const answer = await transport.tool('session', { action: 'reflex', params: args });
    const context = answer && typeof answer.context === 'string' ? answer.context : '';
    if (args.event === 'PostToolUseFailure' || args.exit_code !== 0) {
      const learnedCandidate = extractLearnedAliasFailure(args.tool, args.error, (answer && (answer.memory || answer.failure_id)) || args.call);
      if (learnedCandidate) saveLearnedCoachRule(configFile, learnedCandidate);
    }
    const mergedDecision = { ...(answer || {}), ...(coached && coached.updatedInput && !(answer && answer.updatedInput) ? { updatedInput: coached.updatedInput } : {}) };
    return hostOutput(client, event, context, mergedDecision, enforce);
  } catch (err) {
    if (process.env.VESTIGE_REFLEX_SURFACE_ERROR === '1') return { _reflexError: String((err && err.message) || err || 'reflex unavailable') };
    const canon = canonical(client, eventArg);
    if (enforce && isFailClosedCanon(canon)) return failClosedOutput(client, eventArg || canon, `${String((err && err.message) || err || 'reflex unavailable')}.`);
    return {};
  } finally {
    if (transport) transport.close();
  }
}

async function main() {
  const argv = process.argv.slice(2), value = flag => { const i = argv.indexOf(flag); return i >= 0 ? argv[i + 1] : undefined; };
  const emitExit = obj => process.stdout.write(JSON.stringify(obj) + '\n', () => process.exit(0));
  if (argv.includes('--replay')) {
    const logPath = value('--replay');
    const rows = logPath && fs.existsSync(logPath) ? fs.readFileSync(logPath, 'utf8').split(/\r?\n/).filter(Boolean).map(l => JSON.parse(l)) : [];
    process.stdout.write(JSON.stringify(coachReplay(rows, loadLearnedCoachRules(value('--config'))), null, 2) + '\n', () => process.exit(0));
    return;
  }
  const client = value('--client') || 'claude', eventFlag = value('--event') || '', configFile = value('--config');
  let configDeadlineMs = NaN;
  const configEnforce = !argv.includes('--no-enforce');
  if (configFile && fs.existsSync(configFile)) {
    try {
      const d = Number(JSON.parse(fs.readFileSync(configFile, 'utf8')).deadlineMs);
      if (Number.isFinite(d) && d > 0) configDeadlineMs = d;
    } catch (e) { if (process.env.VESTIGE_DEBUG_HOOK === '1') process.stderr.write(`reflex config parse: ${e.message}\n`); }
  }
  const envDeadline = Number(process.env.VESTIGE_HOOK_DEADLINE_MS);
  const effectiveDeadlineMs = Number.isFinite(envDeadline) && envDeadline > 0 ? envDeadline : (Number.isFinite(configDeadlineMs) ? configDeadlineMs : 10000);
  const cliCeiling = Math.max(1500, effectiveDeadlineMs + 250), MAX_STDIN_BYTES = 8 * 1024 * 1024;
  let raw = '', truncated = false, detectedEvent = eventFlag;
  const isFailClosedEvent = ev => configEnforce && (!canonical(client, ev) || isFailClosedCanon(canonical(client, ev)));
  const hookTimeoutTimer = setTimeout(() => emitExit(isFailClosedEvent(detectedEvent) ? failClosedOutput(client, detectedEvent || 'PreToolUse', `reflex hook timed out after ${cliCeiling}ms.`) : {}), cliCeiling);
  for await (const chunk of process.stdin) { raw += chunk; if (raw.length > MAX_STDIN_BYTES) { truncated = true; break; } }
  if (truncated && isFailClosedEvent(detectedEvent)) { clearTimeout(hookTimeoutTimer); emitExit(failClosedOutput(client, detectedEvent || 'PreToolUse', `reflex stdin exceeded ${MAX_STDIN_BYTES} bytes.`)); return; }
  let input = {}, parseInvalid = false;
  try {
    const parsed = JSON.parse(raw || '{}');
    if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) input = parsed;
    else parseInvalid = true;
  } catch { parseInvalid = true; }
  if (parseInvalid && isFailClosedEvent(detectedEvent)) { clearTimeout(hookTimeoutTimer); emitExit(failClosedOutput(client, detectedEvent || 'PreToolUse', `malformed JSON stdin on ${detectedEvent || 'PreToolUse'}.`)); return; }
  if (typeof input.hook_event_name === 'string' && input.hook_event_name) detectedEvent = input.hook_event_name;
  else if (typeof input.hookEventName === 'string' && input.hookEventName) detectedEvent = input.hookEventName;
  const out = await run({ client, configFile, eventFlag: detectedEvent, input, deadlineMs: effectiveDeadlineMs, enforceFlag: configEnforce });
  clearTimeout(hookTimeoutTimer); emitExit(out);
}

module.exports = { run, argumentsFor, hostOutput, canonical, coachPreToolUse, coachReplay, extractLearnedAliasFailure };
if (require.main === module) {
  main().catch((err) => {
    const argv = process.argv.slice(2), value = f => { const i = argv.indexOf(f); return i >= 0 ? argv[i + 1] : undefined; };
    const client = value('--client') || 'claude', eventFlag = value('--event') || '', canonEv = canonical(client, eventFlag);
    const out = !argv.includes('--no-enforce') && (!canonEv || isFailClosedCanon(canonEv))
      ? failClosedOutput(client, eventFlag || 'PreToolUse', `${(err && err.message) || 'reflex hook crashed'}.`) : {};
    process.stdout.write(JSON.stringify(out) + '\n', () => process.exit(0));
  });
}
