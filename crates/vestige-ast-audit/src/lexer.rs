//! Pure-Rust token, comment, string, char-literal, and lifetime lexer.
//!
//! Operates strictly over `Vec<char>` using `.get(...)` so zero byte-slicing or
//! indexing operations ever occur, and Rust lifetimes (`'a`, `'f64`), raw
//! strings (`r#"..."#`), byte strings (`b"..."`), and nested block comments
//! (`/* /* ... */ */`) are tokenized deterministically.

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TokenKind {
    LineComment(String),
    BlockComment(String),
    StringLiteral(String),
    CharLiteral(String),
    Lifetime(String),
    Ident(String),
    Number(String),
    Punct(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Token {
    pub kind: TokenKind,
    pub line: usize,
}

struct Cursor {
    chars: Vec<char>,
    pos: usize,
    line: usize,
}

impl Cursor {
    fn new(src: &str) -> Self {
        Self {
            chars: src.chars().collect(),
            pos: 0,
            line: 1,
        }
    }

    fn peek(&self, offset: usize) -> Option<char> {
        self.chars.get(self.pos.saturating_add(offset)).copied()
    }

    fn bump(&mut self) -> Option<char> {
        let ch = self.chars.get(self.pos).copied()?;
        self.pos = self.pos.saturating_add(1);
        if ch == '\n' {
            self.line = self.line.saturating_add(1);
        }
        Some(ch)
    }

    fn try_raw_string(&mut self) -> Option<Token> {
        let start_line = self.line;
        let prefix_len = match (self.peek(0), self.peek(1)) {
            (Some('r'), _) => 1usize,
            (Some('b' | 'c'), Some('r')) => 2usize,
            _ => return None,
        };

        let mut hashes = 0usize;
        while self.peek(prefix_len.saturating_add(hashes)) == Some('#') {
            hashes = hashes.saturating_add(1);
        }
        if self.peek(prefix_len.saturating_add(hashes)) != Some('"') {
            return None;
        }

        let opening_total = prefix_len.saturating_add(hashes).saturating_add(1);
        for _ in 0..opening_total {
            let _ = self.bump();
        }

        let mut content = String::new();
        while let Some(ch) = self.bump() {
            if ch == '"' {
                let mut matched_hashes = true;
                for h in 0..hashes {
                    if self.peek(h) != Some('#') {
                        matched_hashes = false;
                        break;
                    }
                }
                if matched_hashes {
                    for _ in 0..hashes {
                        let _ = self.bump();
                    }
                    break;
                }
            }
            content.push(ch);
        }

        Some(Token {
            kind: TokenKind::StringLiteral(content),
            line: start_line,
        })
    }

    fn lex_cooked_string(&mut self, prefix_len: usize) -> Token {
        let start_line = self.line;
        for _ in 0..prefix_len.saturating_add(1) {
            let _ = self.bump();
        }
        let mut content = String::new();
        while let Some(ch) = self.bump() {
            if ch == '"' {
                break;
            }
            if ch == '\\' {
                if let Some(esc) = self.bump() {
                    match esc {
                        'n' => content.push('\n'),
                        'r' => content.push('\r'),
                        't' => content.push('\t'),
                        '0' => content.push('\0'),
                        '\\' => content.push('\\'),
                        '"' => content.push('"'),
                        '\'' => content.push('\''),
                        other => {
                            content.push('\\');
                            content.push(other);
                        }
                    }
                }
            } else {
                content.push(ch);
            }
        }
        Token {
            kind: TokenKind::StringLiteral(content),
            line: start_line,
        }
    }

    fn try_escaped_char_literal(&mut self, prefix_len: usize) -> Option<Token> {
        // At `prefix_len`, peek is `'\''`, and `prefix_len + 1` is `'\\'`.
        let mut idx = prefix_len.saturating_add(2);
        let esc = self.peek(idx)?;
        idx = idx.saturating_add(1);
        if esc == 'x' {
            // \xHH
            idx = idx.saturating_add(2);
        } else if esc == 'u' && self.peek(idx) == Some('{') {
            idx = idx.saturating_add(1);
            while let Some(c) = self.peek(idx) {
                idx = idx.saturating_add(1);
                if c == '}' {
                    break;
                }
                if c == '\n' || idx > prefix_len.saturating_add(12) {
                    return None;
                }
            }
        }
        if self.peek(idx) != Some('\'') {
            return None;
        }
        let start_line = self.line;
        let total = idx.saturating_add(1);
        let mut raw = String::new();
        for _ in 0..total {
            if let Some(c) = self.bump() {
                raw.push(c);
            }
        }
        Some(Token {
            kind: TokenKind::CharLiteral(raw),
            line: start_line,
        })
    }

    fn lex_quote_or_lifetime(&mut self) -> Token {
        let start_line = self.line;
        if self.peek(1) == Some('\\')
            && let Some(tok) = self.try_escaped_char_literal(0)
        {
            return tok;
        }
        if let Some(ch1) = self.peek(1)
            && ch1 != '\''
            && ch1 != '\n'
            && ch1 != '\r'
            && self.peek(2) == Some('\'')
        {
            let mut lit = String::with_capacity(3);
            for _ in 0..3 {
                if let Some(c) = self.bump() {
                    lit.push(c);
                }
            }
            return Token {
                kind: TokenKind::CharLiteral(lit),
                line: start_line,
            };
        }
        if self.peek(1) == Some('r')
            && self.peek(2) == Some('#')
            && self.peek(3).is_some_and(is_ident_start)
        {
            let mut lt = String::new();
            for _ in 0..3 {
                if let Some(c) = self.bump() {
                    lt.push(c);
                }
            }
            while self.peek(0).is_some_and(is_ident_continue) {
                if let Some(c) = self.bump() {
                    lt.push(c);
                }
            }
            return Token {
                kind: TokenKind::Lifetime(lt),
                line: start_line,
            };
        }
        if self.peek(1).is_some_and(is_ident_start) {
            let mut lt = String::new();
            if let Some(q) = self.bump() {
                lt.push(q);
            }
            while self.peek(0).is_some_and(is_ident_continue) {
                if let Some(c) = self.bump() {
                    lt.push(c);
                }
            }
            return Token {
                kind: TokenKind::Lifetime(lt),
                line: start_line,
            };
        }

        let _ = self.bump();
        Token {
            kind: TokenKind::Punct("'".to_string()),
            line: start_line,
        }
    }

    fn lex_number(&mut self) -> Token {
        let start_line = self.line;
        let mut buf = String::new();
        let is_hex = self.peek(0) == Some('0') && matches!(self.peek(1), Some('x' | 'X'));
        if is_hex {
            for _ in 0..2 {
                if let Some(c) = self.bump() {
                    buf.push(c);
                }
            }
            while let Some(c) = self.peek(0) {
                if c.is_ascii_hexdigit() || c == '_' {
                    let _ = self.bump();
                    buf.push(c);
                } else {
                    break;
                }
            }
            while self.peek(0).is_some_and(is_ident_continue) {
                if let Some(c) = self.bump() {
                    buf.push(c);
                }
            }
            return Token {
                kind: TokenKind::Number(buf),
                line: start_line,
            };
        }

        while let Some(c) = self.peek(0) {
            if c.is_ascii_digit() || c == '_' {
                let _ = self.bump();
                buf.push(c);
            } else {
                break;
            }
        }

        if self.peek(0) == Some('.') && self.peek(1).is_some_and(|d| d.is_ascii_digit()) {
            if let Some(dot) = self.bump() {
                buf.push(dot);
            }
            while let Some(c) = self.peek(0) {
                if c.is_ascii_digit() || c == '_' {
                    let _ = self.bump();
                    buf.push(c);
                } else {
                    break;
                }
            }
        }

        if matches!(self.peek(0), Some('e' | 'E')) {
            let exp_valid = match self.peek(1) {
                Some('+' | '-') => self.peek(2).is_some_and(|d| d.is_ascii_digit()),
                Some(d) => d.is_ascii_digit(),
                None => false,
            };
            if exp_valid {
                if let Some(e) = self.bump() {
                    buf.push(e);
                }
                if matches!(self.peek(0), Some('+' | '-'))
                    && let Some(sign) = self.bump()
                {
                    buf.push(sign);
                }
                while let Some(c) = self.peek(0) {
                    if c.is_ascii_digit() || c == '_' {
                        let _ = self.bump();
                        buf.push(c);
                    } else {
                        break;
                    }
                }
            }
        }

        while self.peek(0).is_some_and(is_ident_continue) {
            if let Some(c) = self.bump() {
                buf.push(c);
            }
        }

        Token {
            kind: TokenKind::Number(buf),
            line: start_line,
        }
    }
}

fn is_ident_start(ch: char) -> bool {
    ch == '_' || ch.is_alphabetic()
}

fn is_ident_continue(ch: char) -> bool {
    ch == '_' || ch.is_alphanumeric()
}

pub fn lex_rust(src: &str) -> Vec<Token> {
    let mut cursor = Cursor::new(src);
    let mut tokens = Vec::new();

    // Handle optional Rust shebang (`#!` at byte 0 when not `#![`)
    if cursor.peek(0) == Some('#') && cursor.peek(1) == Some('!') && cursor.peek(2) != Some('[') {
        let start_line = cursor.line;
        let mut buf = String::new();
        while let Some(c) = cursor.peek(0) {
            if c == '\n' {
                break;
            }
            if let Some(b) = cursor.bump() {
                buf.push(b);
            }
        }
        tokens.push(Token {
            kind: TokenKind::LineComment(buf),
            line: start_line,
        });
    }

    while let Some(ch) = cursor.peek(0) {
        if ch.is_whitespace() {
            let _ = cursor.bump();
            continue;
        }

        // Line comment
        if ch == '/' && cursor.peek(1) == Some('/') {
            let start_line = cursor.line;
            let mut buf = String::new();
            while let Some(c) = cursor.peek(0) {
                if c == '\n' {
                    break;
                }
                if let Some(b) = cursor.bump() {
                    buf.push(b);
                }
            }
            tokens.push(Token {
                kind: TokenKind::LineComment(buf),
                line: start_line,
            });
            continue;
        }

        // Nested block comment
        if ch == '/' && cursor.peek(1) == Some('*') {
            let start_line = cursor.line;
            let mut buf = String::new();
            for _ in 0..2 {
                if let Some(b) = cursor.bump() {
                    buf.push(b);
                }
            }
            let mut depth = 1usize;
            while depth > 0 {
                if cursor.peek(0) == Some('/') && cursor.peek(1) == Some('*') {
                    for _ in 0..2 {
                        if let Some(b) = cursor.bump() {
                            buf.push(b);
                        }
                    }
                    depth = depth.saturating_add(1);
                } else if cursor.peek(0) == Some('*') && cursor.peek(1) == Some('/') {
                    for _ in 0..2 {
                        if let Some(b) = cursor.bump() {
                            buf.push(b);
                        }
                    }
                    depth = depth.saturating_sub(1);
                } else if let Some(b) = cursor.bump() {
                    buf.push(b);
                } else {
                    break;
                }
            }
            tokens.push(Token {
                kind: TokenKind::BlockComment(buf),
                line: start_line,
            });
            continue;
        }

        // Raw strings (`r"..."`, `r#"..."#`, `br"..."`, `cr"..."`)
        if matches!(ch, 'r' | 'b' | 'c')
            && let Some(raw_tok) = cursor.try_raw_string()
        {
            tokens.push(raw_tok);
            continue;
        }

        // Cooked strings (`"..."`, `b"..."`, `c"..."`)
        if ch == '"' {
            tokens.push(cursor.lex_cooked_string(0));
            continue;
        }
        if matches!(ch, 'b' | 'c') && cursor.peek(1) == Some('"') {
            tokens.push(cursor.lex_cooked_string(1));
            continue;
        }

        // Byte char literal (`b'...'`)
        if ch == 'b' && cursor.peek(1) == Some('\'') {
            if cursor.peek(2) == Some('\\')
                && let Some(tok) = cursor.try_escaped_char_literal(1)
            {
                tokens.push(tok);
                continue;
            }
            if let Some(c2) = cursor.peek(2)
                && c2 != '\''
                && c2 != '\n'
                && cursor.peek(3) == Some('\'')
            {
                let start_line = cursor.line;
                let mut lit = String::with_capacity(4);
                for _ in 0..4 {
                    if let Some(b) = cursor.bump() {
                        lit.push(b);
                    }
                }
                tokens.push(Token {
                    kind: TokenKind::CharLiteral(lit),
                    line: start_line,
                });
                continue;
            }
        }

        // Char literal vs lifetime (`'a'` vs `'a`)
        if ch == '\'' {
            tokens.push(cursor.lex_quote_or_lifetime());
            continue;
        }

        // Raw identifier (`r#ident`)
        if ch == 'r' && cursor.peek(1) == Some('#') && cursor.peek(2).is_some_and(is_ident_start) {
            let start_line = cursor.line;
            let mut ident = String::new();
            for _ in 0..2 {
                if let Some(b) = cursor.bump() {
                    ident.push(b);
                }
            }
            while cursor.peek(0).is_some_and(is_ident_continue) {
                if let Some(b) = cursor.bump() {
                    ident.push(b);
                }
            }
            tokens.push(Token {
                kind: TokenKind::Ident(ident),
                line: start_line,
            });
            continue;
        }

        // Standard identifier
        if is_ident_start(ch) {
            let start_line = cursor.line;
            let mut ident = String::new();
            while cursor.peek(0).is_some_and(is_ident_continue) {
                if let Some(b) = cursor.bump() {
                    ident.push(b);
                }
            }
            tokens.push(Token {
                kind: TokenKind::Ident(ident),
                line: start_line,
            });
            continue;
        }

        // Number literal
        if ch.is_ascii_digit() {
            tokens.push(cursor.lex_number());
            continue;
        }

        // Multi-char punctuation
        let start_line = cursor.line;
        if let Some(next) = cursor.peek(1) {
            let pair = match (ch, next) {
                (':', ':') => Some("::"),
                ('-', '>') => Some("->"),
                ('=', '>') => Some("=>"),
                ('=', '=') => Some("=="),
                ('!', '=') => Some("!="),
                ('<', '=') => Some("<="),
                ('>', '=') => Some(">="),
                ('&', '&') => Some("&&"),
                ('|', '|') => Some("||"),
                _ => None,
            };
            if let Some(sym) = pair {
                let _ = cursor.bump();
                let _ = cursor.bump();
                tokens.push(Token {
                    kind: TokenKind::Punct(sym.to_string()),
                    line: start_line,
                });
                continue;
            }
        }

        if let Some(single) = cursor.bump() {
            tokens.push(Token {
                kind: TokenKind::Punct(single.to_string()),
                line: start_line,
            });
        }
    }

    tokens
}
