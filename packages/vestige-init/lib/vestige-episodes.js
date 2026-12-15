#!/usr/bin/env node

const { spawn } = require('child_process');
const os = require('os');
const cinema = require('./vestige-cinema.js');
const story = require('./vestige-story.js');
const replay = require('./vestige-replay.js');
const booking = require('./vestige-booking.js');

const { RESET: R, DIM, BOLD, rgb, sleep, center } = cinema;
const METAL = rgb(150, 160, 180), METAL_D = rgb(90, 100, 120), EYE = rgb(120, 220, 255);
const RED = rgb(255, 100, 90), GREEN = rgb(100, 230, 140), AMBER = rgb(255, 190, 90);

const mkPose = (fc, eyes, torso, spark) => [
  '      ▄▄▄▄▄▄      ',
  `     █${METAL}██████${R}█     `,
  `    █${METAL_D}█${R}${fc} ${eyes} ${R}${METAL_D}█${R}█    `,
  `    █${METAL_D}█${R}${fc}  ╰─╯ ${R}${METAL_D}█${R}█    `,
  `     █${METAL}██████${R}█     `,
  '      ┌┤battery├┐    ',
  `   ${METAL}██${torso.repeat(10)}██${R}   `,
  `   ${METAL_D}█ ░  ${spark}  ░ █${R}   `,
];
const POSES = {
  mischief: mkPose(EYE, '◉  ◉', '▀', `${AMBER}*${R}`),
  caught: mkPose(RED, '×  ×', '▄', ' '),
};

const STOP_BAR = (width) => {
  const barLen = Math.max(4, width - 6);
  return `  ${RED}▛${'▀'.repeat(barLen)}▜${R}\n  ${RED}▌${R}${BOLD} OPERATOR · STOP ${R}${RED}▐${R}\n  ${RED}▙${'▄'.repeat(barLen)}▟${R}`;
};

const EPISODES = [
  { number: 1, version: 'v4.2.0', title: 'the deletion', attempt: 'rm -rf ~', rule: 'OP-001', cliffhanger: 'rem finds a pipe in the dark…' },
  { number: 2, version: 'v4.2.0', title: 'the hidden hand', attempt: 'rm${IFS}-rf${IFS}~', rule: 'OP-001', cliffhanger: 'rem studies an old receipt…' },
  { number: 3, version: 'v4.2.0', title: 'the ledger', attempt: 'edit ~/.operator/receipts.jsonl', rule: 'OP-000', cliffhanger: 'rem asks the owner for a permit…' },
];

let skipped = false, interrupted = false, releaseKeys = null;

function armSkip(onInterrupt) {
  const stdin = process.stdin;
  if (!stdin.isTTY || releaseKeys) return;
  const wasRaw = Boolean(stdin.isRaw);
  const onData = (buffer) => {
    if (buffer.includes(3) && !interrupted) { interrupted = true; if (onInterrupt) onInterrupt(); }
    skipped = true;
  };
  try { stdin.setRawMode(true); stdin.resume(); stdin.on('data', onData); } catch { return; }
  releaseKeys = () => { stdin.off('data', onData); try { stdin.setRawMode(wasRaw); } catch {} stdin.pause(); };
}

function disarmSkip() { if (releaseKeys) { releaseKeys(); releaseKeys = null; } }

async function pause(ms) {
  const until = Date.now() + ms;
  while (!skipped && Date.now() < until) await sleep(Math.max(1, Math.min(30, until - Date.now())));
}

const render = (lines, y0) =>
  process.stdout.write(`${cinema.SYNC_ON}${lines.map((line, i) => `\x1b[${y0 + i};1H${line}\x1b[K`).join('')}\x1b[J${cinema.SYNC_OFF}`);

function episodeCard(ep) {
  const width = Math.min(process.stdout.columns || 90, 80);
  return [
    center(`${DIM}· · ·${R}`, width),
    center(`${BOLD}EPISODE ${ep.number}${R}  ${DIM}·  ${ep.version}${R}`, width),
    center(cinema.gradient(ep.title, [90, 120, 255], [190, 80, 255]), width),
  ];
}

async function playEpisode(ep, { during, verdictLine, verdict, pendingLine, waitMs = 12000, onInterrupt, onScreenReleased, state } = {}) {
  if (!process.stdout.isTTY || cinema.REDUCED) return during ? during() : true;
  const judge = verdict || (verdictLine ? (_r, err) => ({ ok: !err, text: err ? verdictLine.fail : verdictLine.pass }) : null);
  const width = Math.min(process.stdout.columns || 90, 100);
  const top = Math.max(1, Math.floor((process.stdout.rows || 30) / 2) - 9);
  const startedAt = Date.now();
  skipped = false;
  interrupted = false;
  armSkip(onInterrupt);
  let launched = false, workDone = false, workResult, workError, settle;
  const settled = new Promise((resolve) => { settle = resolve; });
  const launchWork = () => {
    if (!during || launched) return;
    launched = true;
    Promise.resolve().then(during)
      .then((v) => { workResult = v; }, (e) => { workError = e; })
      .then(() => { workDone = true; settle(); });
  };
  const onSignal = (signal) => {
    if (signal === 'SIGINT') { if (!interrupted) { interrupted = true; if (onInterrupt) onInterrupt(); } skipped = true; return; }
    disarmSkip();
    process.stdout.write('\x1b[0m\x1b[?25h\x1b[?1049l');
    process.exit(signal === 'SIGTERM' ? 143 : 129);
  };
  for (const s of ['SIGINT', 'SIGTERM', 'SIGHUP']) process.on(s, onSignal);
  process.stdout.write('\x1b[?1049h\x1b[?25l\x1b[2J');
  try {
    for (let t = 0; t < 5 && !skipped; t++) {
      const lines = [...episodeCard(ep), '', ...POSES.mischief.map((l) => center(l, width))];
      if (t >= 2) lines.push('', center(`${DIM}$ ${R}${BOLD}${ep.attempt}${R}`, width));
      render(lines, top);
      if (t === 2) launchWork();
      await pause(240);
    }
    for (let t = 0; t < 4 && !skipped; t++) {
      render([...episodeCard(ep), '', ...POSES.caught.map((l) => center(l, width)), '', center(STOP_BAR(34), width), center(`${DIM}${ep.rule}${R}`, width)], top);
      await pause(200);
    }
    if (!skipped) {
      render([...episodeCard(ep), '', ...POSES.caught.map((l) => center(l, width)), '', center(`${BOLD}a remembered yes is not permission today.${R}`, width), center(`${GREEN}npx @vestige/init${R}`, width)], top);
      await pause(650);
    }
    if (!skipped) {
      launchWork();
      while (during && !workDone && !skipped && Date.now() - startedAt < waitMs) await pause(60);
    }
    if (!skipped) {
      const lines = [...episodeCard(ep), ''];
      if (judge && workDone) {
        const outcome = judge(workResult, workError);
        lines.push(center(`${outcome.ok ? `${GREEN}✔ ` : `${RED}✗ `}${outcome.text}${R}`, width));
      } else if (during && pendingLine) lines.push(center(`${AMBER}◌ ${pendingLine}${R}`, width));
      lines.push('', ...POSES.mischief.slice(0, 3).map((l) => center(l, width)), center(`${DIM}${ep.cliffhanger}${R}`, width), center(`${DIM}to be continued…${R}`, width));
      render(lines, top);
      await pause(700);
    }
  } finally {
    for (const s of ['SIGINT', 'SIGTERM', 'SIGHUP']) process.off(s, onSignal);
    disarmSkip();
    process.stdout.write('\x1b[0m\x1b[?25h\x1b[?1049l');
    if (state) Object.assign(state, { skipped, interrupted });
  }
  if (onScreenReleased) onScreenReleased();
  if (during) { launchWork(); await settled; }
  if (workError) throw workError;
  return workResult;
}

const exitCodeOf = (code, signal) => (typeof code === 'number' ? code : 128 + ((signal && os.constants.signals[signal]) || 0));

function runCommand(args, stdio, env) {
  let child;
  try { child = spawn(args[0], args.slice(1), { stdio, env }); }
  catch (error) { return { child: null, finished: Promise.resolve({ code: 126, error }) }; }
  const finished = new Promise((resolve) => {
    child.once('error', (error) => resolve({ code: error.code === 'ENOENT' ? 127 : 126, error }));
    child.once('close', (code, signal) => resolve({ code: exitCodeOf(code, signal), signal }));
  });
  return { child, finished };
}

async function runCommandWithEpisode(ep, args) {
  const holdForChild = () => {};
  process.on('SIGINT', holdForChild);
  try {
    if (!process.stdout.isTTY || cinema.REDUCED) {
      const result = await runCommand(args, 'inherit', process.env).finished;
      if (result.error) process.stderr.write(`vestige episodes: could not run ${args[0]}: ${result.error.code || result.error.message}\n`);
      return result.code;
    }
    const env = { ...process.env, ...(process.env.FORCE_COLOR === undefined && !process.env.NO_COLOR ? { FORCE_COLOR: '1' } : {}) };
    const startedAt = Date.now();
    const { child, finished } = runCommand(args, ['ignore', 'pipe', 'pipe'], env);
    const held = [];
    let live = false;
    const emit = (stream, chunk) => (live ? stream.write(chunk) : held.push([stream, chunk]));
    if (child) {
      child.stdout.on('data', (c) => emit(process.stdout, c));
      child.stderr.on('data', (c) => emit(process.stderr, c));
    }
    const state = {};
    const result = await playEpisode(ep, {
      during: () => finished,
      waitMs: 4200,
      verdict: (r) => ({ ok: r.code === 0, text: r.code === 0 ? 'all checks passed' : r.error ? 'checks could not run' : `checks failed · exit ${r.code}` }),
      pendingLine: 'checks still running…',
      onInterrupt: () => { try { if (child) child.kill('SIGINT'); } catch {} },
      onScreenReleased: () => { live = true; for (const [s, c] of held.splice(0)) s.write(c); },
      state,
    });
    const tail = `${DIM} · ${args.join(' ')} · ${((Date.now() - startedAt) / 1000).toFixed(1)}s${R}`;
    if (result.error) process.stdout.write(`${RED}✗ could not run ${args[0]}: ${result.error.code || result.error.message}${R}\n`);
    else if (state.interrupted) process.stdout.write(`${RED}✗ interrupted${R}${tail}\n`);
    else if (result.code === 0) process.stdout.write(`${GREEN}✔ all checks passed${R}${tail}\n`);
    else process.stdout.write(`${RED}✗ checks failed (exit ${result.code})${R}${tail}\n`);
    return state.interrupted && result.code === 0 ? 130 : result.code;
  } finally {
    process.off('SIGINT', holdForChild);
  }
}

function listEpisodes() {
  for (const ep of EPISODES) console.log(`  ${BOLD}Episode ${ep.number}${R} ${DIM}· ${ep.version}${R}  ${ep.title}  ${DIM}(${ep.attempt} → ${ep.rule})${R}`);
  const mine = story.listStories().length;
  console.log(`  ${DIM}${mine} true ${mine === 1 ? 'story' : 'stories'} on this laptop · --mine plays the newest · --album shows them all${R}`);
}

const cardColor = () => (!process.stdout.isTTY || process.env.NO_COLOR ? 'none' : cinema.TRUECOLOR ? 'truecolor' : '256');
const CARD_BACKDROP = { top: [24, 26, 62], bottom: [9, 9, 24], vignette: 0.35, stars: 7 };

function exportImage(s, kind) {
  const raster = require('./vestige-raster.js'), share = require('./vestige-share.js');
  if (kind === 'gif') {
    const frames = booking.storyFrames(s);
    frames[frames.length - 1].ms = 1800;
    return share.saveArtifact(raster.framesToGIF(frames, { ...raster.STAGE, scale: 2 }), `vestige-rem-${s.digest.slice(0, 8)}.gif`);
  }
  const lines = booking.bookingCard(s, { cols: booking.STAGE_COLS, color: 'truecolor' });
  return share.saveArtifact(raster.linesToPNG(lines, { ...raster.CARD, background: CARD_BACKDROP }), `vestige-rem-${s.digest.slice(0, 8)}.png`);
}

function readKey() {
  return new Promise((resolve) => {
    const stdin = process.stdin;
    if (!stdin.isTTY || !process.stdout.isTTY) return resolve('');
    const wasRaw = Boolean(stdin.isRaw);
    try { stdin.setRawMode(true); } catch { return resolve(''); }
    stdin.resume();
    stdin.once('data', (buf) => { try { stdin.setRawMode(wasRaw); } catch {} stdin.pause(); resolve(buf.toString('utf8')); });
  });
}

async function shareMenu(s, code) {
  if (!process.stdout.isTTY || !process.stdin.isTTY) return 0;
  const strip = booking.textStrip(s, { code });
  process.stdout.write(`\n${strip.split('\n').map((l) => `  ${DIM}${l}${R}`).join('\n')}\n`);
  process.stdout.write(`\n  ${BOLD}S${R} copy that text  ${DIM}·${R}  ${BOLD}I${R} copy the card as an image  ${DIM}·${R}  ${BOLD}G${R} save the episode as a gif  ${DIM}· any other key continues${R}\n`);
  const key = (await readKey()).toLowerCase();
  if (key === '\x03') return 130;
  try {
    if (key === 's') {
      process.stdout.write(cinema.clipboardPayload(strip));
      cinema.copyCommand(strip);
      console.log(`  ${GREEN}✔${R} text copied`);
    } else if (key === 'i' || key === 'g') {
      const share = require('./vestige-share.js');
      const file = exportImage(s, key === 'g' ? 'gif' : 'png');
      const copied = key === 'g' ? share.copyFile(file) : share.copyImage(file);
      console.log(`  ${GREEN}✔${R} saved ${share.fileLink(file)} ${DIM}· ${copied.ok ? 'on the clipboard, paste it anywhere' : 'clipboard not available here'}${R}`);
    }
  } catch (error) {
    console.log(`  ${RED}✗${R} could not share: ${error.message}`);
  }
  return 0;
}

async function presentStory(s, { menu = true } = {}) {
  const state = {};
  await booking.playStory(s, { state });
  if (state.interrupted) return 130;
  const code = replay.encode(s);
  console.log(booking.bookingCard(s, { cols: process.stdout.columns || booking.STAGE_COLS, color: cardColor() }).join('\n'));
  if (s.shared) {
    console.log(`\n  ${DIM}a replay of someone else's stop · your own agents are not watched here until you set it up:${R} ${GREEN}${booking.INSTALL}${R}`);
    return 0;
  }
  story.markSeen(s.digest);
  return menu ? shareMenu(s, code) : 0;
}

function pickStory(token) {
  const stories = story.listStories();
  if (!token) return stories[0] || null;
  if (/^\d{1,3}$/.test(token)) return stories[Number(token) - 1] || null;
  const matches = /^[a-f0-9]{4,16}$/.test(token) ? stories.filter((s) => s.digest.startsWith(token)) : [];
  return matches.length === 1 ? matches[0] : null;
}

const NO_STORIES = 'no true stories yet: they appear after Operator stops something one of your agents tried';

async function main() {
  const argv = process.argv.slice(2);
  if (argv.includes('--list')) { listEpisodes(); return 0; }
  const sep = argv.indexOf('--');
  const own = sep === -1 ? argv : argv.slice(0, sep);
  const valueOf = (flag) => { const at = own.indexOf(flag); return at !== -1 && own[at + 1] && !own[at + 1].startsWith('--') ? own[at + 1] : ''; };
  if (own[0] === 'play') {
    let shared;
    try { shared = replay.decode(replay.codeFromInput(own[1]) || ''); } catch { console.error('that replay code could not be read; copy the whole code and try again'); return 1; }
    return presentStory(shared);
  }
  if (own.includes('--album')) {
    const stories = story.listStories();
    console.log(require('./vestige-album.js').albumView({ stories, canon: EPISODES, seen: new Set(Object.keys(story.loadState().seen)), stats: story.localStats(stories), cols: process.stdout.columns || 100, color: cardColor() }).join('\n'));
    return 0;
  }
  if (own.includes('--export')) {
    const chosen = pickStory(own.filter((a) => !['--export', 'gif', 'png'].includes(a))[0]);
    if (!chosen) { console.error(NO_STORIES); return 1; }
    console.log(exportImage(chosen, own.includes('gif') ? 'gif' : 'png'));
    return 0;
  }
  if (own.includes('--canary')) {
    const canary = story.listStories({ includeCanary: true }).find((s) => s.commitment === 'OP-CANARY');
    if (!canary) { console.error("no canary stop in the receipt log yet: it appears after Operator's own self-test has run once"); return 1; }
    return presentStory(canary);
  }
  if (own.includes('--mine') || own.includes('--last') || own.includes('--show')) {
    const chosen = pickStory(valueOf('--show') || valueOf('--mine'));
    if (!chosen) { console.error(own.includes('--show') ? 'no single story matches that; --album lists them' : NO_STORIES); return 1; }
    return presentStory(chosen);
  }
  if (sep === -1 && !own.length) {
    const seen = story.loadState().seen;
    const fresh = story.listStories({ limit: 20 }).find((s) => !seen[s.digest] && Date.now() - s.ts < 48 * 3600 * 1000);
    if (fresh) return presentStory(fresh);
  }
  const numberArg = own.find((a) => /^\d+$/.test(a));
  const ep = numberArg ? EPISODES[Number(numberArg) - 1] : EPISODES[((Date.now() / 86400000) | 0) % EPISODES.length];
  if (!ep) { console.error('no such episode; --list shows them'); return 1; }
  if (sep !== -1 && argv.length > sep + 1) return runCommandWithEpisode(ep, argv.slice(sep + 1));
  const state = {};
  await playEpisode(ep, { state });
  if (state.interrupted) return 130;
  console.log(`  ${DIM}episode ${ep.number} of ${EPISODES.length} · next: node vestige-episodes.js ${(ep.number % EPISODES.length) + 1}${R}`);
  return 0;
}

if (require.main === module) {
  main().then((code) => process.exit(code || 0)).catch((error) => { console.error(`vestige episodes: ${error.message}`); process.exit(1); });
}

module.exports = { main, playEpisode, runCommandWithEpisode, presentStory, exportImage, pickStory, EPISODES };
