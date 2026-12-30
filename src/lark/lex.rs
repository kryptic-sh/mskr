//! Iterative lexer for Lark grammar definitions.

use crate::Error;
use crate::Limits;
use crate::Result;
use crate::TokenId;
use crate::lark::json::scan_json_object;
use crate::regex::RegexOptions;

/// Source location metadata for diagnostics and indentation-aware rule continuations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Span {
    pub line: usize,
    pub col: usize,
    pub byte: usize,
}

/// Lexed token produced from a Lark grammar source string.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Token {
    pub kind: TokenKind,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum TokenKind {
    Newline,
    Ident(String),
    Literal(Vec<u8>),
    Regex {
        pattern: String,
        options: RegexOptions,
    },
    SpecialName(String),
    SpecialId(TokenId),
    DirectiveIgnore,
    DirectiveJson(String),
    DirectiveLlguidance(String),
    Colon,
    Pipe,
    LParen,
    RParen,
    Question,
    Star,
    Plus,
    Bang,
    Dot,
    Arrow,
    Tilde,
    DotDot,
    Int(u32),
    Minus,
    BraceQuantifier {
        min: u32,
        max: Option<u32>,
    },
}

pub(super) fn lex_lark(input: &str, limits: Limits, fuel_used: &mut usize) -> Result<Vec<Token>> {
    let mut lexer = Lexer {
        input,
        bytes: input.as_bytes(),
        pos: 0,
        line: 1,
        col: 1,
        limits,
        fuel_used,
    };
    lexer.lex_all()
}

struct Lexer<'a, 'f> {
    input: &'a str,
    bytes: &'a [u8],
    pos: usize,
    line: usize,
    col: usize,
    limits: Limits,
    fuel_used: &'f mut usize,
}

impl<'a, 'f> Lexer<'a, 'f> {
    fn consume_fuel(&mut self, units: usize) -> Result<()> {
        *self.fuel_used = self.fuel_used.saturating_add(units);
        if *self.fuel_used > self.limits.max_compile_fuel {
            return Err(Error::budget_exceeded(
                "max_compile_fuel",
                self.limits.max_compile_fuel,
            ));
        }
        Ok(())
    }

    fn span(&self) -> Span {
        Span {
            line: self.line,
            col: self.col,
            byte: self.pos,
        }
    }

    fn peek_byte(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn peek_char(&self) -> Option<char> {
        self.input[self.pos..].chars().next()
    }

    fn advance_char(&mut self) -> Option<char> {
        let ch = self.peek_char()?;
        self.pos += ch.len_utf8();
        if ch == '\n' {
            self.line += 1;
            self.col = 1;
        } else {
            self.col += 1;
        }
        Some(ch)
    }

    fn skip_horizontal_ws(&mut self) -> Result<()> {
        while let Some(b) = self.peek_byte() {
            if matches!(b, b' ' | b'\t' | b'\r') {
                self.consume_fuel(1)?;
                self.pos += 1;
                self.col += 1;
            } else {
                break;
            }
        }
        Ok(())
    }

    fn skip_all_ws(&mut self) -> Result<()> {
        while let Some(ch) = self.peek_char() {
            if matches!(ch, ' ' | '\t' | '\r' | '\n') {
                self.consume_fuel(1)?;
                self.advance_char();
            } else {
                break;
            }
        }
        Ok(())
    }

    fn sync_line_col_to(&mut self, target: usize) {
        while self.pos < target {
            if self.advance_char().is_none() {
                break;
            }
        }
    }

    fn lex_all(&mut self) -> Result<Vec<Token>> {
        let mut tokens = Vec::new();

        while self.pos < self.bytes.len() {
            self.skip_horizontal_ws()?;
            self.consume_fuel(1)?;
            let Some(b) = self.peek_byte() else {
                break;
            };
            let span = self.span();

            match b {
                b'\n' => {
                    self.advance_char();
                    tokens.push(Token {
                        kind: TokenKind::Newline,
                        span,
                    });
                }
                b':' => {
                    self.advance_char();
                    tokens.push(Token {
                        kind: TokenKind::Colon,
                        span,
                    });
                }
                b'|' => {
                    self.advance_char();
                    tokens.push(Token {
                        kind: TokenKind::Pipe,
                        span,
                    });
                }
                b'(' => {
                    self.advance_char();
                    tokens.push(Token {
                        kind: TokenKind::LParen,
                        span,
                    });
                }
                b')' => {
                    self.advance_char();
                    tokens.push(Token {
                        kind: TokenKind::RParen,
                        span,
                    });
                }
                b'?' => {
                    self.advance_char();
                    tokens.push(Token {
                        kind: TokenKind::Question,
                        span,
                    });
                }
                b'*' => {
                    self.advance_char();
                    tokens.push(Token {
                        kind: TokenKind::Star,
                        span,
                    });
                }
                b'+' => {
                    self.advance_char();
                    tokens.push(Token {
                        kind: TokenKind::Plus,
                        span,
                    });
                }
                b'!' => {
                    self.advance_char();
                    tokens.push(Token {
                        kind: TokenKind::Bang,
                        span,
                    });
                }
                b'~' => {
                    self.advance_char();
                    tokens.push(Token {
                        kind: TokenKind::Tilde,
                        span,
                    });
                }
                b'-' => {
                    self.advance_char();
                    if self.peek_byte() == Some(b'>') {
                        self.advance_char();
                        tokens.push(Token {
                            kind: TokenKind::Arrow,
                            span,
                        });
                    } else {
                        tokens.push(Token {
                            kind: TokenKind::Minus,
                            span,
                        });
                    }
                }
                b'.' => {
                    self.advance_char();
                    if self.peek_byte() == Some(b'.') {
                        self.advance_char();
                        tokens.push(Token {
                            kind: TokenKind::DotDot,
                            span,
                        });
                    } else {
                        tokens.push(Token {
                            kind: TokenKind::Dot,
                            span,
                        });
                    }
                }
                b'{' => {
                    let q = self.lex_brace_quantifier(span)?;
                    tokens.push(Token { kind: q, span });
                }
                b'"' => {
                    let bytes = self.lex_string(span)?;
                    tokens.push(Token {
                        kind: TokenKind::Literal(bytes),
                        span,
                    });
                }
                b'/' => {
                    if self.bytes.get(self.pos + 1).copied() == Some(b'/') {
                        while let Some(ch) = self.peek_char() {
                            if ch == '\n' {
                                break;
                            }
                            self.consume_fuel(1)?;
                            self.advance_char();
                        }
                    } else {
                        let (pattern, options) = self.lex_regex(span)?;
                        tokens.push(Token {
                            kind: TokenKind::Regex { pattern, options },
                            span,
                        });
                    }
                }
                b'<' => {
                    let tok = self.lex_special(span)?;
                    tokens.push(Token { kind: tok, span });
                }
                b'%' => {
                    let tok = self.lex_directive(span)?;
                    tokens.push(Token { kind: tok, span });
                }
                b'0'..=b'9' => {
                    let value = self.lex_u32(span)?;
                    tokens.push(Token {
                        kind: TokenKind::Int(value),
                        span,
                    });
                }
                b'A'..=b'Z' | b'a'..=b'z' | b'_' => {
                    let ident = self.lex_ident()?;
                    tokens.push(Token {
                        kind: TokenKind::Ident(ident),
                        span,
                    });
                }
                _ => {
                    let ch = self.peek_char().unwrap_or('?');
                    return Err(Error::invalid_lark(format!(
                        "unexpected character `{ch}` at line {}, col {}",
                        span.line, span.col
                    )));
                }
            }
        }

        Ok(tokens)
    }

    fn lex_ident(&mut self) -> Result<String> {
        let start = self.pos;
        while let Some(b) = self.peek_byte() {
            if matches!(b, b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'_') {
                self.consume_fuel(1)?;
                self.pos += 1;
                self.col += 1;
            } else {
                break;
            }
        }
        Ok(self.input[start..self.pos].to_owned())
    }

    fn lex_u32(&mut self, span: Span) -> Result<u32> {
        let mut value = 0u32;
        let mut saw_digit = false;
        while let Some(b) = self.peek_byte() {
            if b.is_ascii_digit() {
                self.consume_fuel(1)?;
                self.pos += 1;
                self.col += 1;
                saw_digit = true;
                let digit = u32::from(b - b'0');
                value = value
                    .checked_mul(10)
                    .and_then(|v| v.checked_add(digit))
                    .ok_or_else(|| {
                        Error::invalid_lark(format!(
                            "integer literal overflows u32 at line {}, col {}",
                            span.line, span.col
                        ))
                    })?;
            } else {
                break;
            }
        }
        if !saw_digit {
            return Err(Error::invalid_lark(format!(
                "expected integer at line {}, col {}",
                span.line, span.col
            )));
        }
        Ok(value)
    }

    fn lex_brace_quantifier(&mut self, span: Span) -> Result<TokenKind> {
        self.advance_char(); // consume '{'
        self.skip_horizontal_ws()?;
        let min = self.lex_u32(span)?;
        self.skip_horizontal_ws()?;
        let max = match self.peek_byte() {
            Some(b'}') => {
                self.advance_char();
                Some(min)
            }
            Some(b',') => {
                self.advance_char();
                self.skip_horizontal_ws()?;
                if self.peek_byte() == Some(b'}') {
                    self.advance_char();
                    None
                } else {
                    let upper = self.lex_u32(span)?;
                    self.skip_horizontal_ws()?;
                    if self.peek_byte() != Some(b'}') {
                        return Err(Error::invalid_lark(format!(
                            "expected `}}` in repetition quantifier at line {}, col {}",
                            span.line, span.col
                        )));
                    }
                    self.advance_char();
                    if upper < min {
                        return Err(Error::invalid_lark(format!(
                            "repetition range {{{min},{upper}}} has min > max at line {}, col {}",
                            span.line, span.col
                        )));
                    }
                    Some(upper)
                }
            }
            _ => {
                return Err(Error::invalid_lark(format!(
                    "malformed repetition quantifier at line {}, col {}",
                    span.line, span.col
                )));
            }
        };
        Ok(TokenKind::BraceQuantifier { min, max })
    }

    fn lex_string(&mut self, span: Span) -> Result<Vec<u8>> {
        self.advance_char(); // consume opening '"'
        let mut out = String::new();
        loop {
            self.consume_fuel(1)?;
            let Some(ch) = self.advance_char() else {
                return Err(Error::invalid_lark(format!(
                    "unterminated string literal starting at line {}, col {}",
                    span.line, span.col
                )));
            };
            match ch {
                '"' => break,
                '\n' | '\r' => {
                    return Err(Error::invalid_lark(format!(
                        "unterminated string literal on line {}",
                        span.line
                    )));
                }
                '\\' => {
                    let esc = self.lex_string_escape(span)?;
                    out.push(esc);
                }
                other => out.push(other),
            }
        }
        if let Some(b) = self.peek_byte() {
            if b.is_ascii_alphabetic() {
                return Err(Error::invalid_lark(format!(
                    "unsupported string literal suffix `{}` at line {}, col {}",
                    b as char, self.line, self.col
                )));
            }
        }
        Ok(out.into_bytes())
    }

    fn lex_string_escape(&mut self, span: Span) -> Result<char> {
        let Some(esc) = self.advance_char() else {
            return Err(Error::invalid_lark(format!(
                "unterminated escape in string literal starting at line {}, col {}",
                span.line, span.col
            )));
        };
        match esc {
            '"' => Ok('"'),
            '\\' => Ok('\\'),
            '/' => Ok('/'),
            '\'' => Ok('\''),
            'n' => Ok('\n'),
            'r' => Ok('\r'),
            't' => Ok('\t'),
            'b' => Ok('\x08'),
            'f' => Ok('\x0C'),
            '0' => Ok('\0'),
            'x' => {
                let code = self.lex_fixed_hex(2, span)?;
                char::from_u32(code).ok_or_else(|| {
                    Error::invalid_lark(format!(
                        "invalid hex escape in string literal at line {}",
                        span.line
                    ))
                })
            }
            'u' => {
                if self.peek_byte() == Some(b'{') {
                    self.advance_char();
                    let code = self.lex_braced_hex(span)?;
                    return char::from_u32(code).ok_or_else(|| {
                        Error::invalid_lark(format!(
                            "invalid Unicode scalar U+{code:04X} in string literal at line {}",
                            span.line
                        ))
                    });
                }
                let code = self.lex_fixed_hex(4, span)?;
                if (0xD800..=0xDBFF).contains(&code) {
                    if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                        return Err(Error::invalid_lark(format!(
                            "unpaired UTF-16 high surrogate in string literal at line {}",
                            span.line
                        )));
                    }
                    self.advance_char();
                    self.advance_char();
                    let low = self.lex_fixed_hex(4, span)?;
                    if !(0xDC00..=0xDFFF).contains(&low) {
                        return Err(Error::invalid_lark(format!(
                            "invalid UTF-16 low surrogate in string literal at line {}",
                            span.line
                        )));
                    }
                    let combined = 0x1_0000 + (((code - 0xD800) << 10) | (low - 0xDC00));
                    char::from_u32(combined).ok_or_else(|| {
                        Error::invalid_lark(format!(
                            "invalid surrogate pair in string literal at line {}",
                            span.line
                        ))
                    })
                } else if (0xDC00..=0xDFFF).contains(&code) {
                    Err(Error::invalid_lark(format!(
                        "unpaired UTF-16 low surrogate in string literal at line {}",
                        span.line
                    )))
                } else {
                    char::from_u32(code).ok_or_else(|| {
                        Error::invalid_lark(format!(
                            "invalid Unicode escape in string literal at line {}",
                            span.line
                        ))
                    })
                }
            }
            other => Err(Error::invalid_lark(format!(
                "unsupported escape `\\{other}` in string literal at line {}",
                span.line
            ))),
        }
    }

    fn lex_fixed_hex(&mut self, count: usize, span: Span) -> Result<u32> {
        let mut value = 0u32;
        for _ in 0..count {
            let Some(ch) = self.advance_char() else {
                return Err(Error::invalid_lark(format!(
                    "incomplete hex escape in string literal at line {}, col {}",
                    span.line, span.col
                )));
            };
            let Some(digit) = ch.to_digit(16) else {
                return Err(Error::invalid_lark(format!(
                    "invalid hex digit `{ch}` in string literal at line {}, col {}",
                    span.line, span.col
                )));
            };
            value = (value << 4) | digit;
        }
        Ok(value)
    }

    fn lex_braced_hex(&mut self, span: Span) -> Result<u32> {
        let mut value = 0u32;
        let mut count = 0usize;
        loop {
            let Some(ch) = self.advance_char() else {
                return Err(Error::invalid_lark(format!(
                    "unterminated `\\u{{...}}` escape in string literal at line {}, col {}",
                    span.line, span.col
                )));
            };
            if ch == '}' {
                if count == 0 {
                    return Err(Error::invalid_lark(format!(
                        "empty `\\u{{}}` escape in string literal at line {}, col {}",
                        span.line, span.col
                    )));
                }
                return Ok(value);
            }
            if count >= 6 {
                return Err(Error::invalid_lark(format!(
                    "too many digits in `\\u{{...}}` escape at line {}, col {}",
                    span.line, span.col
                )));
            }
            let Some(digit) = ch.to_digit(16) else {
                return Err(Error::invalid_lark(format!(
                    "invalid hex digit `{ch}` in `\\u{{...}}` escape at line {}, col {}",
                    span.line, span.col
                )));
            };
            value = (value << 4) | digit;
            count += 1;
        }
    }

    fn lex_regex(&mut self, span: Span) -> Result<(String, RegexOptions)> {
        self.advance_char(); // consume opening '/'
        let pattern_start = self.pos;
        let mut escaped = false;
        let mut in_class = false;
        let mut class_first = false;

        let pattern_end;
        loop {
            self.consume_fuel(1)?;
            let Some(ch) = self.advance_char() else {
                return Err(Error::invalid_lark(format!(
                    "unterminated regex literal starting at line {}, col {}",
                    span.line, span.col
                )));
            };
            if ch == '\n' || ch == '\r' {
                return Err(Error::invalid_lark(format!(
                    "unterminated regex literal on line {}",
                    span.line
                )));
            }
            if escaped {
                escaped = false;
                class_first = false;
                continue;
            }
            if ch == '\\' {
                escaped = true;
                class_first = false;
                continue;
            }
            if in_class {
                if ch == ']' && !class_first {
                    in_class = false;
                } else if class_first && ch == '^' {
                    // `[^` keeps `class_first` true so `[^]]` stays inside class.
                    continue;
                }
                class_first = false;
                continue;
            }
            match ch {
                '[' => {
                    in_class = true;
                    class_first = true;
                }
                '/' => {
                    pattern_end = self.pos - 1;
                    break;
                }
                _ => {}
            }
        }

        let pattern = self.input[pattern_start..pattern_end].to_owned();
        let mut options = RegexOptions::new();
        while let Some(b) = self.peek_byte() {
            if b.is_ascii_alphabetic() {
                self.consume_fuel(1)?;
                self.advance_char();
                match b {
                    b's' => options.dot_matches_new_line = true,
                    other => {
                        return Err(Error::invalid_lark(format!(
                            "unsupported regex flag `{}` at line {}, col {}",
                            other as char, self.line, self.col
                        )));
                    }
                }
            } else {
                break;
            }
        }
        Ok((pattern, options))
    }

    fn lex_special(&mut self, span: Span) -> Result<TokenKind> {
        self.advance_char(); // consume '<'
        if self.peek_byte() == Some(b'[') {
            self.advance_char(); // consume '['
            let id = self.lex_u32(span)?;
            if self.peek_byte() != Some(b']') {
                return Err(Error::invalid_lark(format!(
                    "expected `]>` in numeric special token at line {}, col {}",
                    span.line, span.col
                )));
            }
            self.advance_char();
            if self.peek_byte() != Some(b'>') {
                return Err(Error::invalid_lark(format!(
                    "expected `>` after `]` in numeric special token at line {}, col {}",
                    span.line, span.col
                )));
            }
            self.advance_char();
            return Ok(TokenKind::SpecialId(id));
        }

        let name_start = span.byte;
        let mut body_len = 0usize;
        loop {
            self.consume_fuel(1)?;
            let Some(ch) = self.advance_char() else {
                return Err(Error::invalid_lark(format!(
                    "unterminated special token literal starting at line {}, col {}",
                    span.line, span.col
                )));
            };
            match ch {
                '>' => {
                    if body_len == 0 {
                        return Err(Error::invalid_lark(format!(
                            "empty special token literal `<>` at line {}, col {}",
                            span.line, span.col
                        )));
                    }
                    let full = self.input[name_start..self.pos].to_owned();
                    return Ok(TokenKind::SpecialName(full));
                }
                '<' | '\n' | '\r' => {
                    return Err(Error::invalid_lark(format!(
                        "malformed special token literal starting at line {}, col {}",
                        span.line, span.col
                    )));
                }
                _ => body_len += ch.len_utf8(),
            }
        }
    }

    fn lex_directive(&mut self, span: Span) -> Result<TokenKind> {
        self.advance_char(); // consume '%'
        let name = self.lex_ident()?;
        if name.is_empty() {
            return Err(Error::invalid_lark(format!(
                "expected directive name after `%` at line {}, col {}",
                span.line, span.col
            )));
        }
        match name.as_str() {
            "ignore" => Ok(TokenKind::DirectiveIgnore),
            "json" => {
                self.skip_all_ws()?;
                let json_start = self.pos;
                let json_end =
                    scan_json_object(self.input, json_start, self.limits, self.fuel_used)?;
                let raw = self.input[json_start..json_end].to_owned();
                self.sync_line_col_to(json_end);
                Ok(TokenKind::DirectiveJson(raw))
            }
            "llguidance" => {
                self.skip_all_ws()?;
                let json_start = self.pos;
                let json_end =
                    scan_json_object(self.input, json_start, self.limits, self.fuel_used)?;
                let raw = self.input[json_start..json_end].to_owned();
                self.sync_line_col_to(json_end);
                Ok(TokenKind::DirectiveLlguidance(raw))
            }
            other => Err(Error::invalid_lark(format!(
                "unsupported directive `%{other}` at line {}, col {}",
                span.line, span.col
            ))),
        }
    }
}
