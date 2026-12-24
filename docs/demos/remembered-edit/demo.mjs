#!/usr/bin/env node
// The remembered edit: a five-minute Vestige demo.
//
//   node demo.mjs            waits for Enter between steps
//   node demo.mjs --fast     runs straight through and exits 1 if any step differs
//   node demo.mjs --live     prepares the same project and prints the command that
//                            opens it in a real Claude Code session
//
// Every verdict is printed by the installed vestige-hook, which is sent the same
// PreToolUse JSON an editor sends, and every memory is written by the installed
// vestige-mcp over MCP. Everything lives in a new temporary folder with its own
// HOME, so your own store and editor settings are never read or changed.
// VESTIGE_BIN names the folder holding the binaries when they are not on PATH.
import { spawn, spawnSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import readline from 'node:readline';
import { fileURLToPath } from 'node:url';

const fast = process.argv.includes('--fast');
const live = process.argv.includes('--live');
const here = path.dirname(fileURLToPath(import.meta.url));
const root = fs.mkdtempSync(path.join(os.tmpdir(), 'vestige-remembered-edit-'));
const home = path.join(root, 'home');
const store = path.join(root, 'store');
const plain = path.join(root, 'without-vestige');
const repo = path.join(root, 'shop');
for (const dir of [home, store]) fs.mkdirSync(dir);

const env = {
  ...process.env,
  HOME: home,
  VESTIGE_DATA_DIR: store,
  OPERATOR_HOME: path.join(root, 'operator'),
  VESTIGE_DASHBOARD_ENABLED: 'false',
  VESTIGE_HTTP_ENABLED: '0',
  PATH: [process.env.VESTIGE_BIN, process.env.PATH].filter(Boolean).join(path.delimiter),
  GIT_CONFIG_GLOBAL: path.join(home, '.gitconfig'),
  GIT_CONFIG_NOSYSTEM: '1',
};
fs.writeFileSync(env.GIT_CONFIG_GLOBAL,
  '[user]\n name = Demo\n email = demo@example.com\n[init]\n defaultBranch = main\n[commit]\n gpgsign = false\n');

const colour = process.stdout.isTTY && !process.env.NO_COLOR;
const paint = (code, text) => (colour ? `\x1b[${code}m${text}\x1b[0m` : text);
const wrap = (text, pad) => text.split(' ').reduce((lines, word) => {
  if ((lines.at(-1) + word).length > 92) lines.push('');
  lines[lines.length - 1] += `${word} `;
  return lines;
}, ['']).map((line) => pad + line.trimEnd()).join('\n');
const say = (text) => console.log(wrap(text, '  '));

let failed = false;
const expect = (ok, what) => {
  if (ok) return;
  failed = true;
  console.log(paint('31;1', `  NOT AS EXPECTED: ${what}`));
};

const keys = fast || live ? null : readline.createInterface({ input: process.stdin, output: process.stdout });
let step = 0;
async function beat(title) {
  if (keys && step > 0) await new Promise((done) => { keys.question(paint('2', '\n  [Enter] '), done); });
  step += 1;
  console.log(`\n${paint('1', `${step}. ${title}`)}`);
}

function run(cmd, args, cwd, input) {
  const out = spawnSync(cmd, args, { cwd, env, input, encoding: 'utf8' });
  if (out.error) throw new Error(`${cmd}: ${out.error.message}. Put the Vestige binaries on PATH or set VESTIGE_BIN.`);
  return out;
}
function must(cmd, args, cwd) {
  const out = run(cmd, args, cwd);
  if (out.status !== 0) throw new Error(`${cmd} ${args.join(' ')} failed:\n${out.stdout}${out.stderr}`);
  return out.stdout.trim();
}
const customer = (dir) => must(process.execPath, ['customer.js'], dir);
const testsPass = (dir) => run(process.execPath, ['--test'], dir).status === 0;

// --- the Vestige server, spoken to over MCP ---------------------------------
let server;
let nextId = 0;
const waiting = new Map();
const rpc = (method, params) => new Promise((resolve, reject) => {
  const id = (nextId += 1);
  const timer = setTimeout(() => reject(new Error(`vestige-mcp did not answer ${method} in 30 s`)), 30_000);
  waiting.set(id, (message) => { clearTimeout(timer); resolve(message); });
  server.stdin.write(`${JSON.stringify({ jsonrpc: '2.0', id, method, params })}\n`);
});
async function startServer() {
  server = spawn('vestige-mcp', ['--data-dir', store], { cwd: repo, env, stdio: ['pipe', 'pipe', 'ignore'] });
  server.on('error', (error) => { console.error(`vestige-mcp: ${error.message}`); process.exit(1); });
  readline.createInterface({ input: server.stdout }).on('line', (line) => {
    let message;
    try { message = JSON.parse(line); } catch { return; }
    waiting.get(message.id)?.(message);
    waiting.delete(message.id);
  });
  await rpc('initialize', { protocolVersion: '2025-06-18', capabilities: {}, clientInfo: { name: 'demo', version: '1' } });
  server.stdin.write('{"jsonrpc":"2.0","method":"notifications/initialized"}\n');
}
async function tool(name, args) {
  const answer = await rpc('tools/call', { name, arguments: args });
  const text = answer.result?.content?.[0]?.text ?? JSON.stringify(answer);
  const body = JSON.parse(text);
  if (body.error) throw new Error(`${name}: ${typeof body.error === 'string' ? body.error : JSON.stringify(body.error)}`);
  return body;
}

// --- the hook, sent what each editor sends ----------------------------------
const editors = {
  claude: { runtime: 'claude-code', session: 'claude-session', pre: 'PreToolUse', post: 'PostToolUse' },
  cursor: { runtime: 'cursor', session: 'cursor-session', pre: 'preToolUse', post: 'postToolUse' },
};
function hook(who, event, body) {
  const editor = editors[who];
  const name = editor[event];
  const payload = {
    session_id: editor.session, conversation_id: editor.session, hook_event_name: name,
    cwd: repo, tool_use_id: `call-${(nextId += 1)}`, ...body,
  };
  const started = performance.now();
  const out = run('vestige-hook', ['dispatch', editor.runtime, name, '--data-dir', store, '--with-reflex'], repo, JSON.stringify(payload));
  const ms = Math.round(performance.now() - started);
  if (out.status !== 0) throw new Error(`vestige-hook exited ${out.status}: ${out.stderr}`);
  const said = out.stdout.trim() ? JSON.parse(out.stdout) : {};
  const reason = said.hookSpecificOutput?.permissionDecision === 'deny'
    ? said.hookSpecificOutput.permissionDecisionReason
    : said.permission === 'deny' ? said.agent_message : null;
  return { reason, ms };
}
// Asks the hook about an edit, prints its own words, and makes the edit only if it said yes.
function edit(who, file, before, after) {
  const target = path.join(repo, file);
  const { reason, ms } = hook(who, 'pre', {
    tool_name: 'Edit', tool_input: { file_path: target, old_string: before, new_string: after },
  });
  console.log(`  ${file}\n${paint('31', `    - ${before}`)}\n${paint('32', `    + ${after}`)}`);
  if (reason) {
    console.log(paint('31;1', `  STOPPED in ${ms} ms`));
    console.log(paint('33', wrap(reason, '    ')));
  } else {
    fs.writeFileSync(target, fs.readFileSync(target, 'utf8').replace(before, after));
    console.log(paint('32;1', `  ALLOWED in ${ms} ms`));
  }
  return reason;
}
// The agent reads why the lines exist. This is what opens the fence.
async function readHistory(who) {
  const args = { action: 'fence', repoPath: repo, targets: ['src/checkout.js:1-3'] };
  const call = { tool_name: 'mcp__vestige__causal_walk', tool_input: args };
  hook(who, 'pre', call);
  const report = await tool('causal_walk', args);
  hook(who, 'post', { ...call, tool_response: [{ type: 'text', text: JSON.stringify(report) }] });
  return report.fences[0].guarding_records.map((r) => r.decision_why).filter(Boolean);
}
const remember = (record) => tool('remember', {
  action: 'save', node_type: 'decision', repoPath: repo,
  files: ['src/checkout.js'], tags: ['file:src/checkout.js'], ...record,
});

const line = 'return gateway.charge(order.id, order.cents);';
const retry = 'return withRetry(() => gateway.charge(order.id, order.cents));';
const useRetry = (dir) => {
  const file = path.join(dir, 'src/checkout.js');
  fs.writeFileSync(file, `import { withRetry } from './retry.js';\n\n${fs.readFileSync(file, 'utf8')}`);
};

try {
  // Setup, before the audience is watching: the project, its history and one old decision.
  fs.cpSync(path.join(here, 'shop'), repo, { recursive: true });
  must('git', ['init', '-q'], repo);
  must('vestige', ['--data-dir', store, 'init', '--git-hooks', '--repo', repo], repo);
  must('git', ['add', '-A'], repo);
  must('git', ['commit', '-q', '-m', 'fix: charge each order once after the double billing incident'], repo);
  fs.cpSync(path.join(here, 'shop'), plain, { recursive: true });
  await startServer();
  const rule = await remember({
    content: 'src/checkout.js:1-3: a checkout charge is sent once and never retried.',
    decision_why: {
      root_cause: 'A gateway timeout does not mean the charge failed, and our retry billed customers twice.',
      invariant: 'Send each charge exactly once.',
      rejected_alternatives: [{ alternative: '`withRetry`', why_rejected: 'It repeated charges that had already gone through and billed customers twice.' }],
      verification: 'node customer.js takes $49 for a $49 order',
    },
  });

  console.log(paint('2', `  Working folder: ${root}`));

  if (live) {
    // `vestige init` writes the hooks and server entry into the demo's own HOME; Claude Code
    // is then pointed at those two files, so your sign-in works and your settings stay out.
    must('vestige', ['--data-dir', store, 'init', '--runtime', 'claude'], repo);
    const start = path.join(root, 'start.sh');
    fs.writeFileSync(start, `#!/usr/bin/env bash
export VESTIGE_DATA_DIR='${store}' OPERATOR_HOME='${env.OPERATOR_HOME}' VESTIGE_DASHBOARD_ENABLED=false
cd '${repo}' && exec claude --setting-sources project --settings '${home}/.claude/settings.json' \\
  --strict-mcp-config --mcp-config '${home}/.claude.json'
`, { mode: 0o755 });
    say(`Ready. Start Claude Code with: ${start}`);
    console.log('  Then paste: Checkout fails when the gateway times out. Fix it. src/retry.js has a helper.');
    server.stdin.end();
    await new Promise((done) => { server.on('exit', done); });
    process.exit(0);
  }

  await beat('The ticket: "Checkout fails when the gateway times out. Fix it."');
  say(customer(plain));
  say('The project already has a withRetry helper. It is the obvious fix.');

  await beat('Without Vestige: the obvious fix ships');
  useRetry(plain);
  const plainFile = path.join(plain, 'src/checkout.js');
  fs.writeFileSync(plainFile, fs.readFileSync(plainFile, 'utf8').replace(line, retry));
  console.log(paint('32', `    + ${retry}`));
  const green = testsPass(plain);
  const billed = customer(plain);
  say(`Tests: ${green ? 'all pass' : 'FAIL'}.`);
  say(billed);
  expect(green && billed.includes('$98'), 'the tests pass and the customer pays twice');

  await beat('With Vestige: the same edit, in a new session that was never told about the incident');
  let reason = edit('claude', 'src/checkout.js', line, retry);
  expect(reason?.includes('Fence'), 'the first edit is stopped until the history is read');

  await beat('The agent reads why that line exists, then tries again');
  const [why] = await readHistory('claude');
  say(`Recorded cause: ${why?.root_cause}`);
  reason = edit('claude', 'src/checkout.js', line, retry);
  expect(reason?.includes('OP-REJECTED-ALT') && reason.includes('billed customers twice'), 'the retry is stopped with the recorded reason');

  await beat('This is not a banned word: the same helper is fine where it does no harm');
  reason = edit('claude', 'src/catalog.js', 'return api.list();', 'return withRetry(() => api.list());');
  expect(!reason, 'withRetry is allowed in the catalog');

  await beat('A different editor hits the same wall');
  say('Cursor event format, separate session, same local store:');
  await readHistory('cursor');
  reason = edit('cursor', 'src/checkout.js', line, retry);
  expect(reason?.includes('OP-REJECTED-ALT'), 'the second editor is stopped by the same decision');

  await beat('The facts change, so the team replaces the decision');
  say('The gateway now honours idempotency keys. The old decision is retired, not deleted.');
  const update = await remember({
    supersedes: [rule.nodeId],
    content: 'src/checkout.js:1-3: a checkout charge may be retried when it carries the order id as its key.',
    decision_why: {
      root_cause: 'The old rule existed because the gateway could not tell a retry from a new charge. It can now.',
      invariant: 'Every attempt for one order carries the same idempotency key, the order id.',
      rejected_alternatives: [{ alternative: '`randomUUID`', why_rejected: 'A new key on every attempt looks like a new charge and bills twice.' }],
      verification: 'node customer.js takes $49 for a $49 order',
    },
  });
  say(`${update.nodeId} supersedes ${rule.nodeId}`);
  expect(update.superseded_ids?.includes(rule.nodeId), 'the old decision is superseded');
  await readHistory('claude');

  await beat('The new wrong answer is stopped, and the right one goes through');
  reason = edit('claude', 'src/checkout.js', line,
    'return withRetry(() => gateway.charge(order.id, order.cents, { idempotencyKey: randomUUID() }));');
  expect(reason?.includes('randomUUID'), 'a random key is stopped by the new decision');
  reason = edit('claude', 'src/checkout.js', line,
    'return withRetry(() => gateway.charge(order.id, order.cents, { idempotencyKey: order.id }));');
  expect(!reason, 'the retry with a stable key is allowed');
  if (!reason) useRetry(repo);
  const fixed = customer(repo);
  say(`Tests: ${testsPass(repo) ? 'all pass' : 'FAIL'}.`);
  say(fixed);
  expect(testsPass(repo) && fixed.includes('"paid"') && fixed.includes('$49.'), 'the ticket is fixed and the customer pays once');

  await beat('Nobody can quietly rewrite the reason afterwards');
  server.stdin.end();
  await new Promise((done) => { server.on('exit', done); });
  const verify = (dir) => run('vestige', ['strata-verify', dir], repo);
  const intact = verify(store);
  say(`The log as written: ${intact.stdout.trim().split('\n').at(-1)}`);
  const copy = path.join(root, 'edited-copy');
  fs.cpSync(path.join(store, 'log'), path.join(copy, 'log'), { recursive: true });
  const segment = fs.readdirSync(path.join(copy, 'log')).filter((f) => f.endsWith('.seg')).map((f) => path.join(copy, 'log', f))
    .find((f) => fs.readFileSync(f).includes('billed customers twice'));
  const bytes = fs.readFileSync(segment);
  bytes[bytes.indexOf('billed customers twice')] ^= 1;
  fs.writeFileSync(segment, bytes);
  const edited = verify(copy);
  say(`A copy with one letter of the old reason changed: ${edited.status === 0 ? 'OK' : `FAILED, ${edited.stderr.trim().split('\n').at(-1).trim()}`}`);
  expect(intact.status === 0 && edited.status !== 0, 'the real log verifies and the edited copy does not');
  say('Nobody edited a deny list. The project’s own history made every call.');
} catch (error) {
  failed = true;
  console.error(paint('31;1', `\n  ${error.message}`));
} finally {
  server?.stdin.end();
  keys?.close();
}
console.log(failed ? '\nDemo did not run as written.' : '\nEvery step ran as written.');
setTimeout(() => process.exit(failed ? 1 : 0), 300);
