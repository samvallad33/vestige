//! Pure-Rust token, comment, string, char-literal, and lifetime lexer for `vestige-wiring-audit`.

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TokenKind {
    LineComment,
    BlockComment,
    StringLiteral(String),
    CharLiteral,
    Lifetime,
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
        let open_len = prefix_len.saturating_add(hashes).saturating_add(1);
        for _ in 0..open_len {
            let _ = self.bump();
        }
        let mut content = String::new();
        while let Some(ch) = self.bump() {
            if ch == '"' {
                let mut ok = true;
                for h in 0..hashes {
                    if self.peek(h) != Some('#') {
                        ok = false;
                        break;
                    }
                }
                if ok {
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
                    content.push(esc);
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
        let mut idx = prefix_len.saturating_add(2);
        let esc = self.peek(idx)?;
        idx = idx.saturating_add(1);
        if esc == 'x' {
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
        for _ in 0..idx.saturating_add(1) {
            let _ = self.bump();
        }
        Some(Token {
            kind: TokenKind::CharLiteral,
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
            for _ in 0..3 {
                let _ = self.bump();
            }
            return Token {
                kind: TokenKind::CharLiteral,
                line: start_line,
            };
        }
        if self.peek(1) == Some('r')
            && self.peek(2) == Some('#')
            && self.peek(3).is_some_and(is_ident_start)
        {
            for _ in 0..3 {
                let _ = self.bump();
            }
            while self.peek(0).is_some_and(is_ident_continue) {
                let _ = self.bump();
            }
            return Token {
                kind: TokenKind::Lifetime,
                line: start_line,
            };
        }
        if self.peek(1).is_some_and(is_ident_start) {
            let _ = self.bump();
            while self.peek(0).is_some_and(is_ident_continue) {
                let _ = self.bump();
            }
            return Token {
                kind: TokenKind::Lifetime,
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

pub fn lex_rust_code(src: &str) -> Vec<Token> {
    let mut cursor = Cursor::new(src);
    let mut tokens = Vec::new();

    if cursor.peek(0) == Some('#') && cursor.peek(1) == Some('!') && cursor.peek(2) != Some('[') {
        while let Some(c) = cursor.peek(0) {
            if c == '\n' {
                break;
            }
            let _ = cursor.bump();
        }
    }

    while let Some(ch) = cursor.peek(0) {
        if ch.is_whitespace() {
            let _ = cursor.bump();
            continue;
        }
        if ch == '/' && cursor.peek(1) == Some('/') {
            let start_line = cursor.line;
            while let Some(c) = cursor.peek(0) {
                if c == '\n' {
                    break;
                }
                let _ = cursor.bump();
            }
            tokens.push(Token {
                kind: TokenKind::LineComment,
                line: start_line,
            });
            continue;
        }
        if ch == '/' && cursor.peek(1) == Some('*') {
            let start_line = cursor.line;
            let _ = cursor.bump();
            let _ = cursor.bump();
            let mut depth = 1usize;
            while depth > 0 {
                if cursor.peek(0) == Some('/') && cursor.peek(1) == Some('*') {
                    let _ = cursor.bump();
                    let _ = cursor.bump();
                    depth = depth.saturating_add(1);
                } else if cursor.peek(0) == Some('*') && cursor.peek(1) == Some('/') {
                    let _ = cursor.bump();
                    let _ = cursor.bump();
                    depth = depth.saturating_sub(1);
                } else if cursor.bump().is_none() {
                    break;
                }
            }
            tokens.push(Token {
                kind: TokenKind::BlockComment,
                line: start_line,
            });
            continue;
        }
        if matches!(ch, 'r' | 'b' | 'c')
            && let Some(raw_tok) = cursor.try_raw_string()
        {
            tokens.push(raw_tok);
            continue;
        }
        if ch == '"' {
            tokens.push(cursor.lex_cooked_string(0));
            continue;
        }
        if matches!(ch, 'b' | 'c') && cursor.peek(1) == Some('"') {
            tokens.push(cursor.lex_cooked_string(1));
            continue;
        }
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
                for _ in 0..4 {
                    let _ = cursor.bump();
                }
                tokens.push(Token {
                    kind: TokenKind::CharLiteral,
                    line: start_line,
                });
                continue;
            }
        }
        if ch == '\'' {
            tokens.push(cursor.lex_quote_or_lifetime());
            continue;
        }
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
        if ch.is_ascii_digit() {
            tokens.push(cursor.lex_number());
            continue;
        }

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
        .into_iter()
        .filter(|t| !matches!(t.kind, TokenKind::LineComment | TokenKind::BlockComment))
        .collect()
}
