// Terminal stage, colour ladder (truecolor, 256, 16, none), and signal-safe session wrapper.
const SYNC_ON = '\x1b[?2026h', SYNC_OFF = '\x1b[?2026l';
const mix = (a, b, t) => [0, 1, 2].map((i) => Math.round(a[i] + (b[i] - a[i]) * Math.max(0, Math.min(1, t))));
const chars = (text) => [...String(text)];

const WIDE = /[ᄀ-ᅟ〈〉⌚⌛⏩-⏬⏰⏳◽◾☔☕♈-♓♿⚓⚡⚪⚫⚽⚾⛄⛅⛎⛔⛪⛲-⛵⛺⛽✅✊✋✨❌❎❓-❕❗➕-➗➰➿⬛⬜⭐⭕⺀-〾ぁ-㏿㐀-䶿一-鿿ꀀ-꓏가-힣豈-﫿︰-﹏＀-｠￠-￦]|[\ud83c-\ud83e][\udc00-\udfff]|️/;
const UNSAFE = /[\x00-\x1f\x7f-\x9f\u200b-\u200f\u2028-\u202e\u2060-\u2069\ufeff]/;
const safeChar = (ch) => (WIDE.test(ch) || UNSAFE.test(ch) ? '?' : ch);

class Canvas {
  constructor(cols, rows) {
    this.cols = cols;
    this.rows = rows;
    this.cells = Array.from({ length: cols * rows }, () => ({ ch: ' ', fg: null, bg: null, bold: false, dim: false, rev: false }));
    this.reserved = new Uint8Array(cols * rows);
  }
  at(x, y) { return x >= 0 && y >= 0 && x < this.cols && y < this.rows ? this.cells[y * this.cols + x] : null; }
  put(x, y, text, style = {}) {
    let cx = x;
    for (const raw of chars(text)) {
      if (raw === '\ufe0f' || raw === '\u200d') continue;
      const cell = this.at(cx++, y);
      if (!cell) continue;
      cell.ch = safeChar(raw);
      cell.fg = style.fg || null;
      cell.bold = Boolean(style.bold);
      cell.dim = Boolean(style.dim);
      cell.rev = Boolean(style.rev);
      if (style.bg !== undefined) cell.bg = style.bg;
    }
    return cx;
  }
  gradient(x, y, text, from, to, style = {}) {
    const list = chars(text);
    list.forEach((ch, i) => this.put(x + i, y, ch, { ...style, fg: mix(from, to, list.length > 1 ? i / (list.length - 1) : 0) }));
    return x + list.length;
  }
  fill(x0, y0, x1, y1, bg) {
    for (let y = Math.max(0, y0); y <= Math.min(this.rows - 1, y1); y++) for (let x = Math.max(0, x0); x <= Math.min(this.cols - 1, x1); x++) this.cells[y * this.cols + x].bg = bg;
  }
  reserve(x0, y0, x1, y1) {
    for (let y = Math.max(0, y0); y <= Math.min(this.rows - 1, y1); y++) for (let x = Math.max(0, x0); x <= Math.min(this.cols - 1, x1); x++) this.reserved[y * this.cols + x] = 1;
  }
  free(x, y) { return x >= 0 && y >= 0 && x < this.cols && y < this.rows && !this.reserved[y * this.cols + x]; }
  blit(lines, x, y) {
    for (let r = 0; r < lines.rows; r++) for (let c = 0; c < lines.cols; c++) {
      const src = lines.cells[r * lines.cols + c], dst = this.at(x + c, y + r);
      if (!dst) continue;
      Object.assign(dst, { ch: safeChar(src.ch), fg: src.fg, bold: src.bold, dim: src.dim, rev: false });
      if (src.bg) dst.bg = src.bg;
    }
  }
  text() {
    return Array.from({ length: this.rows }, (_, y) => this.cells.slice(y * this.cols, (y + 1) * this.cols).map((c) => c.ch).join(''));
  }
}

function nearest16([r, g, b]) {
  const max = Math.max(r, g, b), min = Math.min(r, g, b), light = (max + min) / 2;
  if (max - min < 48) return light < 50 ? 0 : light < 140 ? 8 : light < 215 ? 7 : 15;
  const h = 60 * (max === r ? ((g - b) / (max - min) + 6) % 6 : max === g ? (b - r) / (max - min) + 2 : (r - g) / (max - min) + 4);
  const base = h < 25 || h >= 330 ? 1 : h < 70 ? 3 : h < 160 ? 2 : h < 200 ? 6 : h < 255 ? 4 : 5;
  return max < 70 ? 0 : max >= 160 ? base + 8 : base;
}

const CUBE = [0, 95, 135, 175, 215, 255];
function to256(r, g, b) {
  const level = (v) => { let best = 0; for (let i = 1; i < 6; i++) if (Math.abs(CUBE[i] - v) < Math.abs(CUBE[best] - v)) best = i; return best; };
  const [lr, lg, lb] = [level(r), level(g), level(b)];
  const gi = Math.max(0, Math.min(23, Math.round(((r + g + b) / 3 - 8) / 10))), grey = 8 + gi * 10;
  const d = (c) => (c[0] - r) ** 2 + (c[1] - g) ** 2 + (c[2] - b) ** 2;
  return d([grey, grey, grey]) < d([CUBE[lr], CUBE[lg], CUBE[lb]]) ? 232 + gi : 16 + 36 * lr + 6 * lg + lb;
}

function sgrFor(cell, mode) {
  if (mode === 'none') return `\x1b[0${cell.bold ? ';1' : ''}${cell.rev ? ';7' : ''}m`;
  let s = `\x1b[0${cell.bold ? ';1' : ''}${cell.dim ? ';2' : ''}${cell.rev ? ';7' : ''}`;
  const paint = (rgb, base) => {
    if (mode === 'truecolor') return `;${base};2;${rgb[0]};${rgb[1]};${rgb[2]}`;
    if (mode === '256') return `;${base};5;${base === 48 && Math.max(...rgb) < 64 ? 233 : to256(rgb[0], rgb[1], rgb[2])}`;
    const n = nearest16(rgb);
    return `;${base === 48 ? (n < 8 ? 40 + n : 100 + n - 8) : (n < 8 ? 30 + n : 90 + n - 8)}`;
  };
  if (cell.fg) s += paint(cell.fg, 38);
  if (cell.bg) s += mode === '16' && Math.max(...cell.bg) < 70 ? ';40' : paint(cell.bg, 48);
  return `${s}m`;
}

const ASCII = {
  '─': '-', '━': '-', '┄': '-', '│': '|', '┃': '|', '┌': '+', '┐': '+', '└': '+', '┘': '+', '├': '+', '┤': '+', '┬': '+', '┴': '+', '┼': '+',
  '╭': '+', '╮': '+', '╰': '+', '╯': '+', '═': '=', '║': '|', '╔': '+', '╗': '+', '╚': '+', '╝': '+', '█': '#', '▀': '#', '▄': '#', '▌': '#',
  '▐': '#', '░': ':', '▒': ':', '▓': '#', '▁': '_', '●': 'o', '○': '.', '•': '*', '·': '.', '…': '.', '←': '<', '→': '>', '↑': '^', '↓': 'v',
  '✔': 'v', '✗': 'x', '×': 'x', '◉': '@', '◎': '@', '▸': '>', '◂': '<', '›': '>', '»': '>', '«': '<', '⋆': '*', '✦': '*', '✧': '*', '˙': "'",
};
const asciiOf = (ch) => (ch <= '~' ? ch : ASCII[ch] || '?');

function renderRow(canvas, y, mode, ascii = false) {
  let line = '', last = '';
  for (let x = 0; x < canvas.cols; x++) {
    const cell = canvas.cells[y * canvas.cols + x];
    const sgr = mode === 'plain' ? '' : sgrFor(cell, mode);
    if (sgr !== last) { line += sgr; last = sgr; }
    line += ascii ? asciiOf(cell.ch) : cell.ch;
  }
  return mode === 'plain' ? line : `${line}\x1b[0m`;
}

function asciiOnly(env = process.env) {
  if (env.VESTIGE_ASCII === '1') return true;
  if (env.VESTIGE_ASCII === '0') return false;
  const loc = env.LC_ALL || env.LC_CTYPE || env.LANG || '';
  return Boolean(loc) && !/utf-?8/i.test(loc) && (/^(C|POSIX)$/i.test(loc) || /\./.test(loc));
}

function colorMode(env = process.env, stream = process.stdout) {
  if (!stream || !stream.isTTY || (env.NO_COLOR !== undefined && env.NO_COLOR !== '') || env.TERM === 'dumb' || env.FORCE_COLOR === '0') return 'none';
  if (['truecolor', '256', '16', 'none'].includes(env.VESTIGE_COLOR)) return env.VESTIGE_COLOR;
  if (/truecolor|24bit/i.test(env.COLORTERM || '') || env.WT_SESSION || /^(iTerm\.app|WezTerm|ghostty|vscode|WarpTerminal|Hyper|Tabby|rio)$/.test(env.TERM_PROGRAM || '') || /kitty|ghostty|wezterm|alacritty|foot|contour|rio/.test(env.TERM || '')) return 'truecolor';
  let depth = 4;
  try { depth = typeof stream.getColorDepth === 'function' ? stream.getColorDepth(env) : 4; } catch {}
  if (depth >= 24) return 'truecolor';
  if (depth >= 8 || /256/.test(env.TERM || '')) return '256';
  return depth >= 4 ? '16' : 'none';
}

const reducedMotion = (env = process.env, argv = process.argv) => env.VESTIGE_REDUCE_MOTION === '1' || env.NO_MOTION !== undefined || Boolean(env.CI) || argv.includes('--still');

function parentCatchesStop() {
  try {
    const comm = require('child_process').execFileSync('ps', ['-o', 'command=', '-p', String(process.ppid)], { encoding: 'utf8', timeout: 1000 }).trim();
    return /(^|\/)(npm|npx|node|pnpm|yarn|bun)(\s|$)|npm exec|npm-cli|npx-cli/.test(comm);
  } catch { return false; }
}

function jobShellAbove(table) {
  try {
    const out = table || require('child_process').execFileSync('ps', ['-A', '-o', 'pid=,ppid=,pgid=,tty='], { encoding: 'utf8', timeout: 1000 });
    const procs = new Map();
    for (const line of out.split('\n')) {
      const [pid, ppid, pgid, tty] = line.trim().split(/\s+/);
      if (pid && tty) procs.set(pid, { ppid, pgid, tty });
    }
    const me = procs.get(String(process.pid));
    if (!me) return null;
    if (/^(\?+|-)$/.test(me.tty)) return false;
    let at = me.ppid;
    for (let hops = 0; hops < 64 && at && at !== '0'; hops++) {
      const p = procs.get(at);
      if (!p) return null;
      if (p.pgid !== me.pgid) return p.tty === me.tty;
      at = p.ppid;
    }
    return false;
  } catch { return null; }
}

function stopJob(resumeIfNotStopped, shellAbove = jobShellAbove) {
  const asked = Date.now();
  if (shellAbove() === false) { setTimeout(resumeIfNotStopped, 0); return; }
  if (parentCatchesStop()) {
    try { process.kill(0, 'SIGSTOP'); } catch { try { process.kill(process.pid, 'SIGSTOP'); } catch {} }
    return;
  }
  const listeners = process.listeners('SIGTSTP');
  for (const l of listeners) process.off('SIGTSTP', l);
  try { process.kill(0, 'SIGTSTP'); } catch {}
  for (const l of listeners) process.on('SIGTSTP', l);
  setTimeout(() => { if (Date.now() - asked < 500) resumeIfNotStopped(); }, 60);
}

class Term {
  constructor({ out = process.stdout, input = process.stdin, env = process.env, onInterrupt } = {}) {
    this.out = out;
    this.input = input;
    this.mode = colorMode(env, out);
    this.ascii = asciiOnly(env);
    this.sync = this.mode !== 'none';
    this.queue = [];
    this.waiters = [];
    this.shown = [];
    this.resized = false;
    this.opened = false;
    this.onInterrupt = onInterrupt || (() => {});
    this.onData = (buf) => this.feed(buf);
    this.onResize = () => { this.resized = true; this.shown = []; this.wake('resize'); };
    this.onExit = () => this.restore();
    this.onSignal = (sig) => { this.suspended = false; this.restore(); process.exit(sig === 'SIGTERM' ? 143 : sig === 'SIGHUP' ? 129 : 130); };
    this.onCrash = (err) => { this.restore(); process.stderr.write(`vestige journey: ${err && err.stack ? err.stack : err}\n`); process.exit(1); };
    this.onStop = () => this.suspend();
    this.onCont = () => { if (this.suspended) { this.suspended = false; this.open(); } this.shown = []; this.resized = true; this.wake('resize'); };
  }
  size() { return { cols: this.out.columns || 80, rows: this.out.rows || 24 }; }
  open() {
    if (this.opened) return;
    this.opened = true;
    this.wasRaw = Boolean(this.input.isRaw);
    try { if (this.input.isTTY) this.input.setRawMode(true); } catch {}
    this.input.resume();
    this.input.on('data', this.onData);
    this.out.on('resize', this.onResize);
    if (!this.lifeSignals) {
      this.lifeSignals = true;
      process.on('exit', this.onExit);
      for (const s of ['SIGTERM', 'SIGHUP', 'SIGINT']) process.on(s, this.onSignal);
      process.on('uncaughtException', this.onCrash);
      process.on('unhandledRejection', this.onCrash);
    }
    if (process.platform !== 'win32' && !this.jobSignals) { this.jobSignals = true; process.on('SIGTSTP', this.onStop); process.on('SIGCONT', this.onCont); }
    this.out.write('\x1b[?1049h\x1b[?25l\x1b[?7l\x1b[2J\x1b[H');
  }
  restore() {
    if (!this.opened) return;
    this.opened = false;
    try { this.out.write(`\x1b[0m${SYNC_OFF}\x1b[?1000l\x1b[?1002l\x1b[?1003l\x1b[?1006l\x1b[?9l\x1b[?5l\x1b[?7h\x1b[?25h\x1b[?1049l`); } catch {}
    try { if (this.input.isTTY) this.input.setRawMode(this.wasRaw); } catch {}
    this.input.off('data', this.onData);
    this.input.pause();
    this.out.off('resize', this.onResize);
    if (this.suspended) return;
    this.lifeSignals = false;
    process.off('exit', this.onExit);
    for (const s of ['SIGTERM', 'SIGHUP', 'SIGINT']) process.off(s, this.onSignal);
    process.off('uncaughtException', this.onCrash);
    process.off('unhandledRejection', this.onCrash);
    if (this.jobSignals) { this.jobSignals = false; process.off('SIGTSTP', this.onStop); process.off('SIGCONT', this.onCont); }
  }
  suspend() {
    if (!this.opened || process.platform === 'win32') return;
    this.suspended = true;
    this.restore();
    stopJob(() => this.onCont());
  }
  draw(canvas) {
    if (!this.opened) return 0;
    let buffer = this.resized ? ((this.resized = false), '\x1b[0m\x1b[2J') : '';
    for (let y = 0; y < canvas.rows; y++) {
      const line = renderRow(canvas, y, this.mode, this.ascii);
      if (line !== this.shown[y]) { buffer += `\x1b[${y + 1};1H${line}`; this.shown[y] = line; }
    }
    if (buffer) this.out.write((this.sync ? SYNC_ON : '') + buffer + (this.sync ? SYNC_OFF : ''));
    return buffer.length;
  }
  feed(buffer) {
    for (const key of parseKeys(buffer.toString('utf8'))) {
      if (key === 'ctrl-c') { this.onInterrupt(); this.restore(); process.exit(130); }
      if (key === 'ctrl-z') { this.suspend(); continue; }
      this.queue.push(key);
    }
    this.wake();
  }
  wake(reason) { const waiters = this.waiters; this.waiters = []; for (const w of waiters) w(reason); }
  hasKey() { return this.queue.length > 0; }
  pushBack(key) { this.queue.unshift(key); }
  takeKey() { return this.queue.shift() || null; }
  next(ms) {
    if (this.queue.length) return Promise.resolve(this.queue.shift());
    return new Promise((resolve) => {
      let timer = null;
      const done = (reason) => { if (timer) clearTimeout(timer); resolve(this.queue.length ? this.queue.shift() : reason === 'resize' ? 'resize' : null); };
      this.waiters.push(done);
      if (ms !== undefined && ms !== Infinity) timer = setTimeout(() => { this.waiters = this.waiters.filter((w) => w !== done); resolve(null); }, ms);
    });
  }
}

function parseKeys(text) {
  const keys = [];
  for (let i = 0; i < text.length; ) {
    const seq = text.slice(i).match(/^\x1b(?:\[[0-9;]*[A-Za-z~]|O[A-Za-z])/);
    if (seq) {
      keys.push({ A: 'up', B: 'down', C: 'right', D: 'left', H: 'home', F: 'end', Z: 'shift-tab' }[seq[0].slice(-1)] || (seq[0] === '\x1b[3~' ? 'delete' : 'other'));
      i += seq[0].length;
      continue;
    }
    const ch = text[i++];
    if (ch === '\x03') keys.push('ctrl-c');
    else if (ch === '\x04') keys.push('ctrl-d');
    else if (ch === '\x1a') keys.push('ctrl-z');
    else if (ch === '\r' || ch === '\n') keys.push('enter');
    else if (ch === ' ') keys.push('space');
    else if (ch === '\t') keys.push('tab');
    else if (ch === '\x1b') keys.push('esc');
    else if (ch === '\x7f' || ch === '\b') keys.push('backspace');
    else if (ch >= ' ') keys.push(ch.toLowerCase());
  }
  return keys;
}

function seeded(seed) {
  let s = seed >>> 0 || 1;
  return () => { s ^= s << 13; s >>>= 0; s ^= s >>> 17; s ^= s << 5; s >>>= 0; return s / 4294967296; };
}

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

module.exports = { UNSAFE, stopJob, jobShellAbove, parentCatchesStop, Canvas, mix, chars, safeChar, renderRow, asciiOnly, asciiOf, sgrFor, colorMode, reducedMotion, Term, parseKeys, seeded, sleep, to256, nearest16, SYNC_ON, SYNC_OFF };
