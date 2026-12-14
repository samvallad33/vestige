#!/usr/bin/env node

const cinema = require('./vestige-cinema.js');

const { COLOR, RESET: R, DIM, BOLD, rgb, sleep, center } = cinema;
const HAIR = COLOR ? rgb(70, 46, 32) || '\x1b[38;5;130m' : '';
const HAIR2 = COLOR ? rgb(50, 32, 22) || '\x1b[38;5;94m' : '';
const SKIN = COLOR ? rgb(205, 168, 140) || '\x1b[38;5;180m' : '';
const GLOW = rgb(120, 200, 255);
const AMBER = rgb(255, 190, 90);
const GREEN = rgb(100, 230, 140);
const RED = rgb(255, 100, 90);
const WHITE = rgb(240, 245, 255);

const W = () => process.stdout.columns || 100;
const H = () => process.stdout.rows || 32;

let skipped = false, skipAll = false, restoreRaw = null, keyWaiter = null, inTitle = false, titleAnswer = null;
const SCREEN_ON = '\x1b[?1049h\x1b[?25l';
const SCREEN_OFF = '\x1b[0m\x1b[?5l\x1b[?25h\x1b[?1049l';
let screenTaken = false, introSuspended = false;

function armSkip() {
  if (!process.stdin.isTTY) return null;
  const wasRaw = Boolean(process.stdin.isRaw);
  const onData = (buffer) => {
    const key = buffer.toString('utf8');
    if (key.includes('\x03')) { process.stdout.write(SCREEN_OFF); try { process.stdin.setRawMode(wasRaw); } catch {} process.exit(130); }
    if (key.includes('\x1a')) { suspendIntro(); return; }
    if (key === 'q' || key === '\x1b') { skipAll = true; if (inTitle) titleAnswer = 'q'; }
    const burst = key.length > 1 && !/^\x1b[[O]/.test(key);
    if (burst) skipAll = true;
    skipped = true;
    if (keyWaiter) { const wake = keyWaiter; keyWaiter = null; wake(burst ? (key.includes('\r') ? '\r' : key[0]) : key); }
  };
  try { process.stdin.setRawMode(true); process.stdin.resume(); process.stdin.on('data', onData); } catch { return null; }
  restoreRaw = () => { process.stdin.off('data', onData); try { process.stdin.setRawMode(wasRaw); } catch {} process.stdin.pause(); };
  return true;
}

function disarmSkip() {
  if (restoreRaw) { restoreRaw(); restoreRaw = null; }
  keyWaiter = null;
}

function onQuitSignal(signal) {
  if (screenTaken) process.stdout.write(SCREEN_OFF);
  try { process.stdin.setRawMode(false); } catch {}
  process.exit(signal === 'SIGTERM' ? 143 : signal === 'SIGHUP' ? 129 : 130);
}

function suspendIntro() {
  if (process.platform === 'win32') return;
  introSuspended = true;
  if (screenTaken) process.stdout.write(SCREEN_OFF);
  try { process.stdin.setRawMode(false); } catch {}
  require('./vestige-stage.js').stopJob(resumeIntro);
}

function resumeIntro() {
  if (!screenTaken) { introSuspended = false; return; }
  try { process.stdin.setRawMode(true); } catch {}
  process.stdout.write(`${SCREEN_ON}\x1b[2J`);
  introSuspended = false;
}

function guardSignals(on) {
  const act = on ? 'on' : 'off';
  for (const sig of ['SIGTERM', 'SIGHUP', 'SIGINT']) process[act](sig, onQuitSignal);
  if (process.platform !== 'win32') { process[act]('SIGTSTP', suspendIntro); process[act]('SIGCONT', resumeIntro); }
}

const nextKey = () => new Promise((resolve) => { keyWaiter = resolve; });

function frame(lines, opts = {}) {
  if (introSuspended) return;
  const width = Math.min(W(), 110), rows = H(), out = [];
  let y0 = opts.y0 || 1;
  if (y0 + lines.length - 1 > rows) y0 = Math.max(1, rows - lines.length + 1);
  for (let y = 1; y < y0; y++) out.push(`\x1b[${y};1H\x1b[2K`);
  for (let i = 0; i < lines.length && y0 + i <= rows; i++) {
    const line = lines[i].replace(/\x1b\[[0-9;]*m/g, '').length > width ? lines[i].slice(0, width) : lines[i];
    out.push(`\x1b[${y0 + i};1H${line}\x1b[K`);
  }
  process.stdout.write(`${cinema.SYNC_ON}${out.join('')}\x1b[J${cinema.SYNC_OFF}`);
}

const STUDENT = [
  '          ▄▄▄▄▄▄▄▄▄          ',
  `       ▄█▀${HAIR}████████${R}▀█▄       `,
  `      █▀${HAIR}████████████${R}▀█      `,
  `     █${HAIR2}█${R}${SKIN}  ┌─┐  ┌─┐  ${R}${HAIR2}█${R}█     `,
  `     █${HAIR2}█${R}${SKIN}  └─┘◉◉└─┘  ${R}${HAIR2}█${R}█     `,
  `     █${HAIR2}█${R}${SKIN}     ⌄      ${R}${HAIR2}█${R}█     `,
  `      ▀${HAIR}█${R}${SKIN}▂▂▂▂▂▂▂▂▂${R}${HAIR}█${R}▀      `,
  `       ${SKIN}█▀▀▀█▀▀▀█${R}        `,
  `       ${SKIN}█   █   █${R}        `,
  `      ${SKIN}██▄▄█▄▄▄██${R}        `,
];

const DESK = [
  '  ┌─────────────────────────────────────────┐',
  `  │ ${DIM}▐${GLOW}█████████████${DIM}▌${R} ┌────┐               │`,
  `  │ ${DIM}▐${GLOW}█████████████${DIM}▌${R} │    │               │`,
  `  │ ${DIM}▐${GLOW}█████████████${DIM}▌${R} └────┘               │`,
  '  └─────────────────────────────────────────┘',
];

const CLOCK_DIGITS = {
  '1': ['██', ' █', ' █', ' █', ' █', '███'], '2': ['███', '  █', '  █', '███', '█  ', '███'],
  '5': ['███', '█  ', '███', '  █', '  █', '███'], ':': ['  ', '██', '  ', '  ', '██', '  '],
  A: ['███', '█ █', '███', '█ █', '█ █', '█ █'], M: ['█ █', '███', '█ █', '█ █', '█ █', '█ █'],
};

function bigText(text, color) {
  const rows = ['', '', '', '', '', ''];
  for (const ch of text) {
    const glyph = CLOCK_DIGITS[ch];
    if (glyph) for (let i = 0; i < 6; i++) rows[i] += `${color}${glyph[i]}${R} `;
  }
  return rows;
}

async function beatDesk() {
  const width = Math.min(W(), 110), sceneTop = Math.max(2, Math.floor(H() / 2) - 14);
  const flickers = [0, 1, 0.6, 1, 0.3, 1];
  for (let t = 0; t < 26 && !skipped; t++) {
    const flick = flickers[t % flickers.length];
    const clock = bigText(t % 8 < 4 ? '1:51AM' : '1:52AM', rgb(90, 90, 110));
    const deskGlow = DESK.map((l) => l.split(GLOW).join(rgb(120 * flick, 200 * flick, 255 * flick)));
    const cups = Math.min(3, Math.floor(t / 8));
    const cupRow = `${' ┌⊃┐ '.repeat(cups)}${'┌─┐ '.repeat(3 - cups).trim()}`;
    const lines = ['', ...clock.map((l) => center(l, width)), '', ...STUDENT.map((l) => center(l, width)), '', ...deskGlow.map((l) => center(l, width)), center(`  ${DIM}${cupRow}${R}`, width)];
    if (t > 18) lines.push(center(`${DIM}nine months in${R}`, width));
    frame(lines, { y0: sceneTop });
    await sleep(160);
  }
}

const RELEASES = ['v1.1.0', 'v1.4.0', 'v2.0.0', 'v2.5.0', 'v3.0.0', 'v3.5.0', 'v4.0.0', 'v4.1.1', 'v4.2.0', 'v5.0.0', 'v6.0.0', 'v6.2.0', 'v6.2.2'];
const MONTHS = ['JAN', 'FEB', 'MAR', 'APR', 'MAY', 'JUN', 'JUL', 'AUG', 'SEP', 'OCT'];

async function beatGrind() {
  const width = Math.min(W(), 110), sceneTop = Math.max(2, Math.floor(H() / 2) - 12);
  const rain = Array.from({ length: Math.floor((width - 4) / 14) }, (_, i) => ({ y: -((i * 7) % 20), speed: 0.5 + ((i * 13) % 10) / 10, rel: RELEASES[(i * 3) % RELEASES.length] }));
  const starHistory = [176, 336, 475, 540, 587, 606, 633, 645, 648, 649];
  for (let t = 0; t < 46 && !skipped; t++) {
    const lines = ['', center(`${BOLD}2026${R}`, width), ''];
    for (let row = 0; row < 12; row++) {
      let lineStr = '  ';
      for (const drop of rain) {
        const dy = drop.y + row;
        lineStr += (dy >= 0 && dy < 12 && Math.random() > 0.82) ? `${dy === 0 ? WHITE : rgb(120, 220, 180)}${drop.rel.slice(0, 7).padEnd(7)}${R}       ` : ' '.repeat(14);
      }
      lines.push(lineStr);
    }
    const monthIdx = Math.min(MONTHS.length - 1, Math.floor(t / 4.6));
    lines.push('', center(`${AMBER}${MONTHS[monthIdx]}${R}  ${DIM}★${R} ${BOLD}${starHistory[monthIdx]}${R}`, width), center('▁▂▃▄▅▆▇█'.slice(0, monthIdx + 1), width));
    for (const drop of rain) drop.y += drop.speed;
    frame(lines, { y0: sceneTop });
    await sleep(150);
  }
}

const BULB = [
  '    ▄▄▄▄▄    ', '  ▄█▀▀▀▀▀█▄  ', ` █▀  ${AMBER}╲ ╱${R}  ▀█ `, ` █   ${AMBER} ╳ ${R}   █ `,
  ` █  ${AMBER} ╱ ╲${R}   █ `, '  ▀█▄▄▄▄▄█▀  ', '    ▐▌ ▐▌    ', '    ▐▌ ▐▌    ', '     ▀▀▀     ',
];

async function beatLightbulb() {
  const width = Math.min(W(), 110), sceneTop = Math.max(2, Math.floor(H() / 2) - 8);
  const rays = center('   ✦       ✦       ✦   '.replace(/✦/g, (m) => `${AMBER}${m}${R}`), width);
  for (let t = 0; t < 24 && !skipped; t++) {
    const charge = Math.min(1, t / 16);
    const lines = t < 4
      ? Array.from({ length: 8 }, () => center(`${DIM}·${R}`, width))
      : BULB.map((row, i) => center(i / BULB.length < charge ? row : row.replace(/[╲╳╱▄▀█▌▐]/g, ' '), width));
    if (t >= 4 && charge >= 1) { lines.unshift(rays); lines.push(rays); }
    frame(lines, { y0: sceneTop });
    if (charge >= 1 && t === 19) { process.stdout.write('\x1b[?5h'); await sleep(90); process.stdout.write('\x1b[?5l'); }
    await sleep(130);
  }
}

async function beatNeuro() {
  const width = Math.min(W(), 110), height = Math.min(H() - 4, 26), total = 30;
  let keepPath = null;
  const px = (n) => Math.max(0, Math.min(width - 1, Math.round(n.x * (width - 2))));
  const py = (n) => Math.max(0, Math.min(height - 1, Math.round(n.y * (height - 2))));
  for (let t = 0; t < 64 && !skipped; t++) {
    const nodes = Array.from({ length: total }, (_, i) => {
      const a = i * 2.399963, r = 0.18 + 0.3 * (((i * 37) % 10) / 10);
      return { x: 0.5 + r * Math.cos(a + t * 0.004), y: 0.5 + r * 0.8 * Math.sin(a * 1.3 + t * 0.003) };
    });
    const litCount = Math.min(total, Math.floor(t / 2));
    const grid = Array.from({ length: height }, () => Array(width).fill(null));
    const plotLine = (a, b, fn) => {
      const x0 = px(a), y0 = py(a), x1 = px(b), y1 = py(b), steps = Math.max(1, Math.abs(x1 - x0), Math.abs(y1 - y0));
      for (let s = 0; s <= steps; s++) fn(Math.round(x0 + ((x1 - x0) * s) / steps), Math.round(y0 + ((y1 - y0) * s) / steps));
    };
    for (let i = 0; i < litCount; i++) {
      for (let j = i + 1; j < litCount; j++) {
        if ((i + j) % 3 !== 0) continue;
        const firing = Math.sin(t * 0.4 + i + j) > 0.55;
        if (!firing && t > 40 && !(keepPath && keepPath.includes(i) && keepPath.includes(j))) continue;
        plotLine(nodes[i], nodes[j], (gx, gy) => { if (!grid[gy][gx]) grid[gy][gx] = { ch: firing ? '·' : `${DIM}·${R}`, c: firing ? WHITE : DIM }; });
      }
    }
    if (t > 40 && !keepPath) keepPath = [3, 9, 17, 24, 29];
    if (keepPath) {
      for (let k = 0; k < keepPath.length - 1; k++) {
        const col = (t + k * 4) % 12 < 6 ? GREEN : rgb(60, 140, 90);
        plotLine(nodes[keepPath[k]], nodes[keepPath[k + 1]], (gx, gy) => { grid[gy][gx] = { ch: '◦', c: col }; });
      }
    }
    for (let i = 0; i < litCount; i++) {
      const kept = keepPath && keepPath.includes(i);
      grid[py(nodes[i])][px(nodes[i])] = { ch: kept ? '◉' : '●', c: kept ? GREEN : rgb(140, 170, 255) };
    }
    const lines = grid.map((row) => row.map((cell) => (cell ? `${cell.c}${cell.ch}${R}` : ' ')).join(''));
    if (t > 44) lines.push('', center(`${DIM}most paths fade. what matters, stays.${R}`, width));
    frame(lines, { y0: 2 });
    await sleep(120);
  }
}

async function beatAlive() {
  const width = Math.min(W(), 110), sceneTop = Math.max(2, Math.floor(H() / 2) - 10);
  const chainEvents = [
    { t: 2, text: 'block #1   genesis', color: DIM },
    { t: 8, text: 'block #12  first memory saved', color: rgb(140, 170, 255) },
    { t: 14, text: `block #31  ${RED}STOP${R}  rm\${IFS}-rf\${IFS}~`, color: WHITE },
    { t: 20, text: `block #47  receipt verified  ${GREEN}✔ chain intact${R}`, color: WHITE },
    { t: 26, text: 'block #48  six agents. one memory.', color: GREEN },
  ];
  const agents = ['claude', 'cursor', 'gemini', 'opencode', 'codex', 'zcode'];
  const plainLen = (s) => s.replace(/\x1b\[[0-9;]*m/g, '').length;
  const chainX = ' '.repeat(Math.max(0, Math.floor((width - (Math.max(...chainEvents.map((e) => plainLen(e.text))) + 4)) / 2)));
  const SLOT = 10;
  const names = agents.map((n) => { const p = Math.floor((SLOT - n.length) / 2); return `${' '.repeat(p)}${n}${' '.repeat(SLOT - p - n.length)}`; }).join('');
  const nodeAt = agents.map((n, i) => i * SLOT + Math.floor((SLOT - n.length) / 2) + Math.floor((n.length - 1) / 2));
  for (let t = 0; t < 44 && !skipped; t++) {
    const lines = ['', center(`${BOLD}EVERY ACTION. A RECEIPT.${R}`, width), ''];
    const shown = chainEvents.filter((e) => t >= e.t);
    shown.forEach((e, i) => {
      lines.push(`${chainX}  ${t - e.t < 3 ? `${GREEN}● ${R}` : `${DIM}· ${R}`}${e.color}${e.text}${R}`);
      if (i < shown.length - 1) lines.push(`${chainX}  ${DIM}│${R}`);
    });
    lines.push('');
    if (t >= 30) {
      const flow = t >= 34;
      let connected = '';
      for (let col = 0; col <= nodeAt[nodeAt.length - 1]; col++) {
        const i = nodeAt.indexOf(col);
        if (i >= 0) connected += `${flow && (t + i * 2) % 8 < 4 ? GREEN : rgb(140, 170, 255)}◉${R}`;
        else if (col > nodeAt[0]) connected += `${DIM}${flow && (t + col) % 9 === 0 ? '━' : '─'}${R}`;
        else connected += ' ';
      }
      lines.push(center(connected + ' '.repeat(Math.max(0, names.length - plainLen(connected))), width), center(`${DIM}${names}${R}`, width));
    }
    frame(lines, { y0: sceneTop });
    await sleep(140);
  }
}

const LOGO = [
  '██╗   ██╗███████╗███████╗████████╗██╗ ██████╗ ███████╗',
  '██║   ██║██╔════╝██╔════╝╚══██╔══╝██║██╔════╝ ██╔════╝',
  '██║   ██║█████╗  ███████╗   ██║   ██║██║  ███╗█████╗  ',
  '╚██╗ ██╔╝██╔══╝  ╚════██║   ██║   ██║██║   ██║██╔══╝  ',
  ' ╚████╔╝ ███████╗███████║   ██║   ██║╚██████╔╝███████╗',
  '  ╚═══╝  ╚══════╝╚══════╝   ╚═╝   ╚═╝ ╚═════╝ ╚══════╝',
];
const GLITCH_POOL = '!<>-_\\/[]{}=+*^?#01';

function glitchLogoLines(f, width) {
  return LOGO.map((row) => {
    let out = '';
    for (let i = 0; i < row.length; i++) {
      out += (f - i * 0.35) > 8 ? row[i] : (Math.random() < 0.5 ? GLITCH_POOL[(Math.random() * GLITCH_POOL.length) | 0] : ' ');
    }
    return center(cinema.gradient(out, [90, 120, 255], [190, 80, 255], f), width);
  });
}

function titleFinalLines(width, full = true) {
  const lines = ['', ...LOGO.map((l) => center(cinema.gradient(l, [90, 120, 255], [190, 80, 255]), width)), '', center(`${BOLD}the causal memory for every agent${R}`, width)];
  if (full) {
    lines.push(center(`${DIM}nine months. one student. 49 releases. 649 stars.${R}`, width), '', center(`${cinema.c.cyan}press ENTER to begin your journey${R}`, width));
  }
  return lines;
}

async function beatTitle(direct = false) {
  const width = Math.min(W(), 110), sceneTop = Math.max(2, Math.floor(H() / 2) - 8);
  if (direct || cinema.REDUCED) { frame(titleFinalLines(width, true), { y0: sceneTop }); return; }
  for (let f = 0; f < 40 && !skipped; f++) {
    frame(['', ...glitchLogoLines(f, width), ''], { y0: sceneTop });
    await sleep(60);
  }
  frame(titleFinalLines(width, true), { y0: sceneTop });
  await sleep(900);
}

async function playIntro({ skipToEnd = false, waitAtTitle = true, keepScreen = false } = {}) {
  const loc = process.env.LC_ALL || process.env.LC_CTYPE || process.env.LANG || '';
  const asciiLocale = Boolean(loc) && !/utf-?8/i.test(loc) && (/^(C|POSIX)$/i.test(loc) || /\./.test(loc));
  if (!process.stdout.isTTY || process.env.TERM === 'dumb' || asciiLocale || W() < 60 || H() < 20) return 'enter';
  skipAll = skipToEnd;
  skipped = false;
  armSkip();
  screenTaken = true;
  guardSignals(true);
  process.stdout.write('\x1b[?1049h\x1b[?25l\x1b[2J');
  let key = 'enter';
  try {
    for (const beat of [beatDesk, beatGrind, beatLightbulb, beatNeuro, beatAlive]) {
      if (skipAll) break;
      skipped = false;
      await beat();
      if (skipped && !skipAll) await sleep(120);
    }
    skipped = false;
    titleAnswer = null;
    inTitle = true;
    await beatTitle(skipAll || cinema.REDUCED);
    inTitle = false;
    if (waitAtTitle && process.stdin.isTTY) {
      const raw = titleAnswer || await nextKey();
      key = raw === '\r' || raw === '\n' || raw === ' ' ? 'enter' : raw === 'q' || raw === '\x1b' ? 'q' : raw;
    }
  } finally {
    disarmSkip();
    if (!keepScreen) { guardSignals(false); screenTaken = false; process.stdout.write(SCREEN_OFF); }
  }
  return key;
}

async function playQuickIntro(work, opts = {}) {
  const workFn = typeof work === 'function' ? work : () => work;
  if (!process.stdout.isTTY || cinema.REDUCED) return workFn();
  const maxMs = opts.maxMs || 4500, startedAt = Date.now(), width = Math.min(W(), 110);
  let workDone = false, workResult, workError, workLaunched = false;
  const launchWork = () => {
    if (workLaunched) return;
    workLaunched = true;
    (async () => { try { workResult = await workFn(); } catch (error) { workError = error; } workDone = true; })();
  };
  armSkip();
  process.stdout.write('\x1b[?1049h\x1b[?25l\x1b[2J');
  try {
    const topStamp = Math.max(2, Math.floor(H() / 2) - 8);
    for (let t = 0; t < 7 && !skipped && !workDone; t++) {
      const lines = ['', ...STUDENT.slice(1, 5).map((l) => center(l, width)), ''];
      if (t >= 3) lines.push(...BULB.slice(0, 6).map((l) => center(l.replace(/[╲╳╱]/g, t >= 5 ? (m) => m : ' '), width)));
      if (t >= 6) lines.push(center(`${DIM}nine months in${R}`, width));
      frame(lines, { y0: topStamp });
      await sleep(115);
    }
    launchWork();
    const topRise = Math.max(2, Math.floor(H() / 2) - 6);
    const starHistory = [176, 336, 475, 587, 649];
    for (let t = 0; t < 8 && !skipped && !workDone; t++) {
      const stars = starHistory[Math.min(starHistory.length - 1, Math.floor(t / 2))];
      const rel = RELEASES[Math.min(RELEASES.length - 1, Math.floor(t / 1.2))];
      frame(['', center(`${rgb(120, 220, 180)}${rel}${R}   ${AMBER}★${R} ${BOLD}${stars}${R}`, width), center('▁▂▃▄▅▆▇█'.slice(0, Math.min(8, t + 1)), width), '', center('·', width), center('✦', width), center('·', width)], { y0: topRise });
      await sleep(110);
    }
    const topGlitch = Math.max(2, Math.floor(H() / 2) - 7);
    let f = 0;
    while (!skipped) {
      if (workDone && f < LOGO.length * 4) f = LOGO.length * 4;
      if (f > LOGO.length * 4 + 6 || Date.now() - startedAt > maxMs) break;
      frame(['', ...glitchLogoLines(f++, width)], { y0: topGlitch });
      await sleep(58);
    }
    frame(titleFinalLines(width, false), { y0: topGlitch });
    while (!workDone && Date.now() - startedAt < 30000 && !skipped) await sleep(120);
  } finally {
    disarmSkip();
    process.stdout.write('\x1b[0m\x1b[?25h\x1b[?1049l');
  }
  if (workError) throw workError;
  return workResult;
}

async function standalone(argv = process.argv.slice(2)) {
  const key = await playIntro({ skipToEnd: argv.includes('--still'), keepScreen: true });
  if (key === 'enter' && process.stdin.isTTY) {
    let journey = null;
    try { journey = require('./vestige-journey.js'); } catch {}
    if (process.env.VESTIGE_ENTRY) process.env.VESTIGE_ENTRY = process.env.VESTIGE_ENTRY.replace(/ intro$/, ' precedent');
    if (journey) { try { return journey.main([]); } finally { guardSignals(false); screenTaken = false; } }
  }
  guardSignals(false);
  screenTaken = false;
  process.stdout.write(SCREEN_OFF);
  if (process.stdin.isTTY) {
    const via = /^npx /.test(process.env.VESTIGE_ENTRY || '') ? ['npx @vestige/init intro', 'npx @vestige/init precedent'] : ['node vestige-intro.js', 'node vestige-journey.js'];
    process.stdout.write(`\n  ${DIM}watch again: ${via[0]} · the journey: ${via[1]}${R}\n`);
  }
  return 0;
}

if (require.main === module) {
  standalone().then((code) => process.exit(code || 0)).catch((error) => { process.stdout.write('\x1b[0m\x1b[?25h\x1b[?1049l'); console.error(`vestige intro: ${error.message}`); process.exit(1); });
}

module.exports = { playIntro, playQuickIntro, standalone, SCREEN_OFF };
