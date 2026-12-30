//! Iterative regular expression parser and arena-backed AST.

use crate::Error;
use crate::Limits;
use crate::Result;
use crate::regex::RegexOptions;

/// Inclusive range of Unicode scalar values (`start <= end`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct CharRange {
    pub start: char,
    pub end: char,
}

impl CharRange {
    pub const fn new(start: char, end: char) -> Self {
        Self { start, end }
    }

    pub const fn single(ch: char) -> Self {
        Self { start: ch, end: ch }
    }
}

/// Normalized, sorted, non-overlapping set of Unicode scalar ranges.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CharClass {
    ranges: Vec<CharRange>,
}

impl CharClass {
    /// Creates a normalized [`CharClass`] from arbitrary inclusive ranges.
    pub fn from_ranges(mut ranges: Vec<CharRange>) -> Self {
        if ranges.is_empty() {
            return Self { ranges };
        }
        ranges.sort_unstable_by_key(|r| (r.start, r.end));
        let mut merged: Vec<CharRange> = Vec::with_capacity(ranges.len());
        for range in ranges {
            if let Some(last) = merged.last_mut() {
                if u32::from(range.start) <= u32::from(last.end).saturating_add(1) {
                    if range.end > last.end {
                        last.end = range.end;
                    }
                    continue;
                }
            }
            merged.push(range);
        }
        Self { ranges: merged }
    }

    /// Returns the sorted, non-overlapping scalar ranges in this class.
    pub fn ranges(&self) -> &[CharRange] {
        &self.ranges
    }

    /// Returns `true` if this class matches no Unicode scalar values.
    pub fn is_empty(&self) -> bool {
        self.ranges.is_empty()
    }

    /// Returns the complement of this class over all valid Unicode scalar values.
    pub fn negate(&self) -> Self {
        const UNIVERSE: [CharRange; 2] = [
            CharRange::new('\0', '\u{D7FF}'),
            CharRange::new('\u{E000}', '\u{10FFFF}'),
        ];

        let mut out = Vec::new();
        for span in UNIVERSE {
            let mut cursor = u32::from(span.start);
            let span_end = u32::from(span.end);
            for &r in &self.ranges {
                let r_start = u32::from(r.start);
                let r_end = u32::from(r.end);
                if r_end < cursor {
                    continue;
                }
                if r_start > span_end {
                    break;
                }
                if r_start > cursor {
                    if let (Some(s), Some(e)) =
                        (char::from_u32(cursor), char::from_u32(r_start - 1))
                    {
                        out.push(CharRange::new(s, e));
                    }
                }
                if r_end >= span_end {
                    cursor = span_end + 1;
                    break;
                }
                cursor = r_end + 1;
            }
            if cursor <= span_end {
                if let (Some(s), Some(e)) = (char::from_u32(cursor), char::from_u32(span_end)) {
                    out.push(CharRange::new(s, e));
                }
            }
        }
        Self { ranges: out }
    }

    /// Returns the class matched by `.` under the given `dot_matches_new_line` flag.
    pub fn dot(dot_matches_new_line: bool) -> Self {
        if dot_matches_new_line {
            Self {
                ranges: vec![
                    CharRange::new('\0', '\u{D7FF}'),
                    CharRange::new('\u{E000}', '\u{10FFFF}'),
                ],
            }
        } else {
            Self::from_ranges(vec![CharRange::single('\n')]).negate()
        }
    }

    pub fn digit() -> Self {
        Self {
            ranges: vec![CharRange::new('0', '9')],
        }
    }

    pub fn word() -> Self {
        Self {
            ranges: vec![
                CharRange::new('0', '9'),
                CharRange::new('A', 'Z'),
                CharRange::single('_'),
                CharRange::new('a', 'z'),
            ],
        }
    }

    pub fn whitespace() -> Self {
        Self {
            ranges: vec![CharRange::new('\t', '\r'), CharRange::single(' ')],
        }
    }
}

/// Identifier of an [`AstNode`] inside an [`Ast`] arena.
pub type AstId = usize;

/// Arena-allocated regular expression AST node.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AstNode {
    /// Empty string `ε`.
    Empty,
    /// Exact Unicode scalar literal.
    Literal(char),
    /// Normalized Unicode scalar character class.
    Class(CharClass),
    /// Ordered concatenation of child expressions.
    Concat(Vec<AstId>),
    /// Ordered alternation of child expressions.
    Alt(Vec<AstId>),
    /// Repetition quantifier `{min, max}` (`max == None` means unbounded).
    Repeat {
        expr: AstId,
        min: u32,
        max: Option<u32>,
    },
}

/// Arena-allocated regular expression AST.
#[derive(Debug, Clone)]
pub struct Ast {
    nodes: Vec<AstNode>,
    root: AstId,
}

impl Ast {
    pub fn root(&self) -> AstId {
        self.root
    }

    pub fn node(&self, id: AstId) -> &AstNode {
        &self.nodes[id]
    }
}

#[derive(Debug)]
struct GroupFrame {
    alts: Vec<Vec<AstId>>,
    current_concat: Vec<AstId>,
    last_was_quantified: bool,
}

impl GroupFrame {
    fn new() -> Self {
        Self {
            alts: Vec::new(),
            current_concat: Vec::new(),
            last_was_quantified: false,
        }
    }
}

enum EscapeResult {
    Char(char),
    Class(CharClass),
}

struct Parser<'a> {
    input: &'a str,
    pos: usize,
    options: RegexOptions,
    limits: Limits,
    fuel_used: usize,
    nodes: Vec<AstNode>,
}

impl<'a> Parser<'a> {
    fn new(input: &'a str, options: RegexOptions, limits: Limits) -> Self {
        Self {
            input,
            pos: 0,
            options,
            limits,
            fuel_used: 0,
            nodes: Vec::new(),
        }
    }

    fn consume_fuel(&mut self, units: usize) -> Result<()> {
        self.fuel_used = self.fuel_used.saturating_add(units);
        if self.fuel_used > self.limits.max_compile_fuel {
            return Err(Error::budget_exceeded(
                "max_compile_fuel",
                self.limits.max_compile_fuel,
            ));
        }
        Ok(())
    }

    fn push_node(&mut self, node: AstNode) -> Result<AstId> {
        self.consume_fuel(1)?;
        let id = self.nodes.len();
        self.nodes.push(node);
        Ok(id)
    }

    fn peek_char(&self) -> Option<char> {
        self.input[self.pos..].chars().next()
    }

    fn next_char(&mut self) -> Option<char> {
        let ch = self.peek_char()?;
        self.pos += ch.len_utf8();
        Some(ch)
    }

    fn finish_concat(&mut self, items: Vec<AstId>) -> Result<AstId> {
        match items.len() {
            0 => self.push_node(AstNode::Empty),
            1 => Ok(items[0]),
            _ => self.push_node(AstNode::Concat(items)),
        }
    }

    fn finish_frame(&mut self, mut frame: GroupFrame) -> Result<AstId> {
        if frame.alts.is_empty() {
            return self.finish_concat(frame.current_concat);
        }
        frame.alts.push(frame.current_concat);
        let mut branches = Vec::with_capacity(frame.alts.len());
        for concat in frame.alts {
            branches.push(self.finish_concat(concat)?);
        }
        self.push_node(AstNode::Alt(branches))
    }

    fn parse(mut self) -> Result<(Ast, usize)> {
        let mut frames = vec![GroupFrame::new()];

        while let Some(ch) = self.next_char() {
            self.consume_fuel(1)?;
            match ch {
                '(' => {
                    if self.peek_char() == Some('?') {
                        let group_pos = self.pos - 1;
                        self.next_char();
                        if self.peek_char() == Some(':') {
                            self.next_char();
                        } else {
                            return Err(Error::invalid_regex(format!(
                                "unsupported group construct `(?...)` at byte {group_pos}"
                            )));
                        }
                    }
                    frames.push(GroupFrame::new());
                }
                ')' => {
                    if frames.len() == 1 {
                        return Err(Error::invalid_regex(format!(
                            "unmatched `)` at byte {}",
                            self.pos - 1
                        )));
                    }
                    let Some(frame) = frames.pop() else {
                        return Err(Error::invalid_regex("internal group stack underflow"));
                    };
                    let expr = self.finish_frame(frame)?;
                    if let Some(parent) = frames.last_mut() {
                        parent.current_concat.push(expr);
                        parent.last_was_quantified = false;
                    }
                }
                '|' => {
                    if let Some(frame) = frames.last_mut() {
                        let finished = std::mem::take(&mut frame.current_concat);
                        frame.alts.push(finished);
                        frame.last_was_quantified = false;
                    }
                }
                '*' | '+' | '?' => {
                    let q_pos = self.pos - 1;
                    let (min, max) = match ch {
                        '*' => (0, None),
                        '+' => (1, None),
                        '?' => (0, Some(1)),
                        _ => unreachable!(),
                    };
                    self.apply_quantifier(&mut frames, min, max, q_pos)?;
                }
                '{' => {
                    let q_pos = self.pos - 1;
                    let (min, max) = self.parse_braced_quantifier(q_pos)?;
                    self.apply_quantifier(&mut frames, min, max, q_pos)?;
                }
                '}' => {
                    return Err(Error::invalid_regex(format!(
                        "unmatched `}}` at byte {}",
                        self.pos - 1
                    )));
                }
                '^' | '$' => {
                    return Err(Error::invalid_regex(format!(
                        "anchor `{ch}` at byte {} is not supported; patterns match the full input",
                        self.pos - 1
                    )));
                }
                '.' => {
                    let node = self.push_node(AstNode::Class(CharClass::dot(
                        self.options.dot_matches_new_line,
                    )))?;
                    if let Some(frame) = frames.last_mut() {
                        frame.current_concat.push(node);
                        frame.last_was_quantified = false;
                    }
                }
                '[' => {
                    let class = self.parse_char_class(self.pos - 1)?;
                    let node = self.push_node(AstNode::Class(class))?;
                    if let Some(frame) = frames.last_mut() {
                        frame.current_concat.push(node);
                        frame.last_was_quantified = false;
                    }
                }
                '\\' => {
                    let esc_pos = self.pos - 1;
                    let node = match self.parse_escape(esc_pos)? {
                        EscapeResult::Char(c) => self.push_node(AstNode::Literal(c))?,
                        EscapeResult::Class(class) => self.push_node(AstNode::Class(class))?,
                    };
                    if let Some(frame) = frames.last_mut() {
                        frame.current_concat.push(node);
                        frame.last_was_quantified = false;
                    }
                }
                literal => {
                    let node = self.push_node(AstNode::Literal(literal))?;
                    if let Some(frame) = frames.last_mut() {
                        frame.current_concat.push(node);
                        frame.last_was_quantified = false;
                    }
                }
            }
        }

        if frames.len() > 1 {
            return Err(Error::invalid_regex("unclosed group `(`"));
        }

        let Some(root_frame) = frames.pop() else {
            return Err(Error::invalid_regex("empty parser stack"));
        };
        let root = self.finish_frame(root_frame)?;
        let fuel_used = self.fuel_used;
        Ok((
            Ast {
                nodes: self.nodes,
                root,
            },
            fuel_used,
        ))
    }

    fn apply_quantifier(
        &mut self,
        frames: &mut [GroupFrame],
        min: u32,
        max: Option<u32>,
        q_pos: usize,
    ) -> Result<()> {
        let Some(frame) = frames.last_mut() else {
            return Err(Error::invalid_regex("internal group stack underflow"));
        };
        if frame.last_was_quantified {
            return Err(Error::invalid_regex(format!(
                "nested quantifier without grouping at byte {q_pos}"
            )));
        }
        let Some(expr) = frame.current_concat.pop() else {
            return Err(Error::invalid_regex(format!(
                "quantifier has nothing to repeat at byte {q_pos}"
            )));
        };
        // Consume an optional non-greedy `?` modifier; full-match language is identical.
        if self.peek_char() == Some('?') {
            self.next_char();
        }
        let repeat = self.push_node(AstNode::Repeat { expr, min, max })?;
        if let Some(frame) = frames.last_mut() {
            frame.current_concat.push(repeat);
            frame.last_was_quantified = true;
        }
        Ok(())
    }

    fn parse_braced_quantifier(&mut self, open_pos: usize) -> Result<(u32, Option<u32>)> {
        let min = self.parse_decimal_u32(open_pos)?;
        match self.next_char() {
            Some('}') => Ok((min, Some(min))),
            Some(',') => {
                if self.peek_char() == Some('}') {
                    self.next_char();
                    Ok((min, None))
                } else {
                    let max = self.parse_decimal_u32(open_pos)?;
                    if self.next_char() != Some('}') {
                        return Err(Error::invalid_regex(format!(
                            "unclosed repetition quantifier starting at byte {open_pos}"
                        )));
                    }
                    if max < min {
                        return Err(Error::invalid_regex(format!(
                            "repetition range {{{min},{max}}} has min > max at byte {open_pos}"
                        )));
                    }
                    Ok((min, Some(max)))
                }
            }
            _ => Err(Error::invalid_regex(format!(
                "malformed repetition quantifier starting at byte {open_pos}"
            ))),
        }
    }

    fn parse_decimal_u32(&mut self, open_pos: usize) -> Result<u32> {
        let mut value = 0u32;
        let mut saw_digit = false;
        while let Some(ch) = self.peek_char() {
            if let Some(digit) = ch.to_digit(10) {
                self.consume_fuel(1)?;
                saw_digit = true;
                self.next_char();
                value = value
                    .checked_mul(10)
                    .and_then(|v| v.checked_add(digit))
                    .ok_or_else(|| {
                        Error::invalid_regex(format!(
                            "repetition count overflows u32 at byte {open_pos}"
                        ))
                    })?;
            } else {
                break;
            }
        }
        if !saw_digit {
            return Err(Error::invalid_regex(format!(
                "expected digit in repetition quantifier at byte {open_pos}"
            )));
        }
        Ok(value)
    }

    fn parse_char_class(&mut self, open_pos: usize) -> Result<CharClass> {
        let negated = if self.peek_char() == Some('^') {
            self.next_char();
            true
        } else {
            false
        };

        let mut ranges = Vec::new();
        let mut first = true;

        loop {
            self.consume_fuel(1)?;
            let Some(ch) = self.next_char() else {
                return Err(Error::invalid_regex(format!(
                    "unclosed character class starting at byte {open_pos}"
                )));
            };
            if ch == ']' && !first {
                break;
            }
            first = false;

            let item = if ch == '\\' {
                self.parse_escape(self.pos - 1)?
            } else {
                EscapeResult::Char(ch)
            };

            match item {
                EscapeResult::Class(shorthand) => {
                    ranges.extend_from_slice(shorthand.ranges());
                }
                EscapeResult::Char(start) => {
                    if self.peek_char() == Some('-') {
                        // Look ahead past `-`: if the next char is `]`, `-` is a literal.
                        let after_dash = self.input[self.pos + 1..].chars().next();
                        if after_dash.is_some() && after_dash != Some(']') {
                            self.next_char(); // consume '-'
                            let end_ch = match self.next_char() {
                                Some('\\') => match self.parse_escape(self.pos - 1)? {
                                    EscapeResult::Char(c) => c,
                                    EscapeResult::Class(_) => {
                                        return Err(Error::invalid_regex(format!(
                                            "character class shorthand cannot end a range at byte {}",
                                            self.pos
                                        )));
                                    }
                                },
                                Some(c) => c,
                                None => {
                                    return Err(Error::invalid_regex(format!(
                                        "unclosed character class starting at byte {open_pos}"
                                    )));
                                }
                            };
                            if start > end_ch {
                                return Err(Error::invalid_regex(format!(
                                    "character class range `{start}-{end_ch}` is out of order at byte {open_pos}"
                                )));
                            }
                            ranges.push(CharRange::new(start, end_ch));
                            continue;
                        }
                    }
                    ranges.push(CharRange::single(start));
                }
            }
        }

        let class = CharClass::from_ranges(ranges);
        if negated {
            Ok(class.negate())
        } else {
            Ok(class)
        }
    }

    fn parse_escape(&mut self, esc_pos: usize) -> Result<EscapeResult> {
        let Some(ch) = self.next_char() else {
            return Err(Error::invalid_regex(format!(
                "trailing backslash at byte {esc_pos}"
            )));
        };
        match ch {
            'n' => Ok(EscapeResult::Char('\n')),
            'r' => Ok(EscapeResult::Char('\r')),
            't' => Ok(EscapeResult::Char('\t')),
            'f' => Ok(EscapeResult::Char('\x0C')),
            'v' => Ok(EscapeResult::Char('\x0B')),
            '0' => Ok(EscapeResult::Char('\0')),
            '1'..='9' => Err(Error::invalid_regex(format!(
                "backreference `\\{ch}` at byte {esc_pos} is not supported"
            ))),
            'd' => Ok(EscapeResult::Class(CharClass::digit())),
            'D' => Ok(EscapeResult::Class(CharClass::digit().negate())),
            'w' => Ok(EscapeResult::Class(CharClass::word())),
            'W' => Ok(EscapeResult::Class(CharClass::word().negate())),
            's' => Ok(EscapeResult::Class(CharClass::whitespace())),
            'S' => Ok(EscapeResult::Class(CharClass::whitespace().negate())),
            'x' => {
                let code = self.parse_fixed_hex(2, esc_pos)?;
                let ch = char::from_u32(code).ok_or_else(|| {
                    Error::invalid_regex(format!("invalid hex escape at byte {esc_pos}"))
                })?;
                Ok(EscapeResult::Char(ch))
            }
            'u' => {
                let code = if self.peek_char() == Some('{') {
                    self.next_char();
                    self.parse_braced_hex(esc_pos)?
                } else {
                    self.parse_fixed_hex(4, esc_pos)?
                };
                let ch = char::from_u32(code).ok_or_else(|| {
                    Error::invalid_regex(format!(
                        "invalid Unicode scalar U+{code:04X} in escape at byte {esc_pos}"
                    ))
                })?;
                Ok(EscapeResult::Char(ch))
            }
            c if c.is_ascii_punctuation() => Ok(EscapeResult::Char(c)),
            other => Err(Error::invalid_regex(format!(
                "unsupported escape sequence `\\{other}` at byte {esc_pos}"
            ))),
        }
    }

    fn parse_fixed_hex(&mut self, digits: usize, esc_pos: usize) -> Result<u32> {
        let mut value = 0u32;
        for _ in 0..digits {
            let Some(ch) = self.next_char() else {
                return Err(Error::invalid_regex(format!(
                    "incomplete hex escape at byte {esc_pos}"
                )));
            };
            let Some(digit) = ch.to_digit(16) else {
                return Err(Error::invalid_regex(format!(
                    "invalid hex digit `{ch}` in escape at byte {esc_pos}"
                )));
            };
            value = (value << 4) | digit;
        }
        Ok(value)
    }

    fn parse_braced_hex(&mut self, esc_pos: usize) -> Result<u32> {
        let mut value = 0u32;
        let mut count = 0usize;
        loop {
            let Some(ch) = self.next_char() else {
                return Err(Error::invalid_regex(format!(
                    "unclosed Unicode escape `\\u{{...` at byte {esc_pos}"
                )));
            };
            if ch == '}' {
                if count == 0 {
                    return Err(Error::invalid_regex(format!(
                        "empty Unicode escape `\\u{{}}` at byte {esc_pos}"
                    )));
                }
                return Ok(value);
            }
            if count >= 6 {
                return Err(Error::invalid_regex(format!(
                    "too many hex digits in Unicode escape at byte {esc_pos}"
                )));
            }
            let Some(digit) = ch.to_digit(16) else {
                return Err(Error::invalid_regex(format!(
                    "invalid hex digit `{ch}` in Unicode escape at byte {esc_pos}"
                )));
            };
            value = (value << 4) | digit;
            count += 1;
        }
    }
}

/// Parses `pattern` into an arena-backed [`Ast`], returning the AST and compile fuel consumed.
pub fn parse_regex(pattern: &str, options: RegexOptions, limits: Limits) -> Result<(Ast, usize)> {
    Parser::new(pattern, options, limits).parse()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deeply_nested_groups_parse_iteratively_without_stack_overflow() {
        let depth = 5_000;
        let mut pattern = String::with_capacity(depth * 2 + 1);
        for _ in 0..depth {
            pattern.push('(');
        }
        pattern.push('a');
        for _ in 0..depth {
            pattern.push(')');
        }
        let (ast, _) = parse_regex(&pattern, RegexOptions::default(), Limits::default())
            .expect("deeply nested groups should parse");
        assert_eq!(ast.node(ast.root()), &AstNode::Literal('a'));
    }

    #[test]
    fn malformed_patterns_return_invalid_regex() {
        let cases = [
            "\\",
            "abc\\",
            "(",
            "(abc",
            ")",
            "a)",
            "(?=a)",
            "(?!a)",
            "(?<=a)",
            "(?P<x>a)",
            "[",
            "[a-",
            "[z-a]",
            "[a-\\d]",
            "*a",
            "+a",
            "?a",
            "a**",
            "a+*",
            "a{",
            "a{2,1}",
            "a{,2}",
            "a{abc}",
            "a}",
            "\\1",
            "\\x1",
            "\\xZZ",
            "\\u123",
            "\\u{}",
            "\\u{D800}",
            "\\u{110000}",
            "\\b",
            "^a",
            "a$",
        ];
        for pat in cases {
            let Err(err) = parse_regex(pat, RegexOptions::default(), Limits::default()) else {
                panic!("expected `{pat}` to fail");
            };
            assert!(
                matches!(err, Error::InvalidRegex { .. }),
                "pattern `{pat}` gave unexpected error: {err:?}"
            );
        }
    }

    #[test]
    fn char_class_negation_excludes_surrogates_and_matches_complement() {
        let only_a = CharClass::from_ranges(vec![CharRange::single('a')]);
        let not_a = only_a.negate();
        assert_eq!(
            not_a.ranges(),
            &[
                CharRange::new('\0', '`'),
                CharRange::new('b', '\u{D7FF}'),
                CharRange::new('\u{E000}', '\u{10FFFF}'),
            ]
        );
        // Double negation restores the original class.
        assert_eq!(not_a.negate(), only_a);
    }

    #[test]
    fn parse_enforces_compile_fuel() {
        let limits = Limits::default().with_max_compile_fuel(10);
        let err = parse_regex("abcdefghijklmnop", RegexOptions::default(), limits)
            .expect_err("should exceed compile fuel");
        assert!(matches!(
            err,
            Error::BudgetExceeded {
                budget: "max_compile_fuel",
                limit: 10
            }
        ));

        let leading_zeros = format!("a{{{}1}}", "0".repeat(32));
        let err = parse_regex(&leading_zeros, RegexOptions::default(), limits)
            .expect_err("leading-zero repetition count should exceed compile fuel");
        assert!(matches!(
            err,
            Error::BudgetExceeded {
                budget: "max_compile_fuel",
                limit: 10
            }
        ));
    }
}
