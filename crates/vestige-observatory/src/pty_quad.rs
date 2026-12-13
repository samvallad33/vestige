//! Live 3D PTY quad framebuffer with `OSC 133` semantic boundary highlighting.
//! Renders `OperatorPostToolUse` stdout/diffs and `OperatorPreToolUse(BLOCK)` diagnostics
//! into a pre-allocated `256x128` RGBA8 texture uploaded to WebGPU (`pty_quad.slang`).

pub const PTY_TEX_W: usize = 256;
pub const PTY_TEX_H: usize = 128;
pub const PTY_ROWS: usize = 16;
pub const PTY_COLS: usize = 32;

pub struct PtyQuadBuffer {
    pub rgba: Box<[u8]>,
    lines: [[u8; PTY_COLS]; PTY_ROWS],
    line_blocked: [bool; PTY_ROWS],
    cursor_row: usize,
    pub dirty: bool,
}

impl Default for PtyQuadBuffer {
    fn default() -> Self {
        Self::new()
    }
}

impl PtyQuadBuffer {
    #[must_use]
    pub fn new() -> Self {
        let mut buf = Self {
            rgba: vec![0u8; PTY_TEX_W * PTY_TEX_H * 4].into_boxed_slice(),
            lines: [[b' '; PTY_COLS]; PTY_ROWS],
            line_blocked: [false; PTY_ROWS],
            cursor_row: 0,
            dirty: true,
        };
        buf.push_line(b"VESTIGE // OPERATOR PTY READY", false);
        buf.rasterize();
        buf
    }

    /// Parse `OSC 133` boundaries (`\x1b]133;...`) and push a diagnostic/output line.
    pub fn push_line(&mut self, raw: &[u8], is_blocked: bool) {
        let row = self.cursor_row;
        self.lines[row] = [b' '; PTY_COLS];
        let mut osc_blocked = is_blocked;
        let mut col = 0;
        let mut i = 0;
        while i < raw.len() && col < PTY_COLS {
            if raw[i] == 0x1b && i + 4 < raw.len() && &raw[i + 1..i + 5] == b"]133" {
                // Skip OSC 133 sequence up to BEL (\x07) or ST (\x1b\\)
                if raw.get(i + 6) == Some(&b'D') {
                    osc_blocked = true;
                }
                while i < raw.len() && raw[i] != 0x07 {
                    i += 1;
                }
                i += 1;
                continue;
            }
            let b = raw[i];
            if (0x20..0x7f).contains(&b) {
                self.lines[row][col] = b;
                col += 1;
            }
            i += 1;
        }
        self.line_blocked[row] = osc_blocked;
        self.cursor_row = (self.cursor_row + 1) % PTY_ROWS;
        self.dirty = true;
    }

    /// Rasterize the 16x32 character grid into the `256x128` RGBA8 texture (8x8px cells).
    pub fn rasterize(&mut self) {
        if !self.dirty {
            return;
        }
        // Clear with deep obsidian background
        for px in self.rgba.as_chunks_mut::<4>().0 {
            *px = [6, 10, 18, 240];
        }
        for row_idx in 0..PTY_ROWS {
            let src_row = (self.cursor_row + row_idx) % PTY_ROWS;
            let blocked = self.line_blocked[src_row];
            let (fg_r, fg_g, fg_b) = if blocked {
                (255u8, 72u8, 96u8)
            } else {
                (41u8, 242u8, 169u8)
            };
            for col_idx in 0..PTY_COLS {
                let ch = self.lines[src_row][col_idx];
                if ch == b' ' {
                    continue;
                }
                // Deterministic 5x5 procedural glyph hash pattern per ASCII codepoint
                let bits = (ch as u32).wrapping_mul(0x9e37_79b1);
                let base_x = col_idx * 8 + 1;
                let base_y = row_idx * 8 + 1;
                for dy in 0..6 {
                    for dx in 0..5 {
                        let bit = ((bits >> ((dy * 5 + dx) % 24)) & 1) == 1 || dy == 0 || dx == 0;
                        if bit {
                            let x = base_x + dx;
                            let y = base_y + dy;
                            let off = (y * PTY_TEX_W + x) * 4;
                            self.rgba[off] = fg_r;
                            self.rgba[off + 1] = fg_g;
                            self.rgba[off + 2] = fg_b;
                            self.rgba[off + 3] = 255;
                        }
                    }
                }
            }
        }
        self.dirty = false;
    }
}
