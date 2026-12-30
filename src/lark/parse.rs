//! Iterative Lark parser producing an arena-backed [`LarkGrammar`] AST.

use std::collections::HashSet;

use crate::Error;
use crate::Limits;
use crate::Result;
use crate::TokenId;
use crate::lark::lex::Span;
use crate::lark::lex::Token;
use crate::lark::lex::TokenKind;
use crate::lark::lex::lex_lark;
use crate::regex::RegexOptions;

/// Identifier of an expression node inside a [`LarkGrammar`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct LarkExprId(u32);

impl LarkExprId {
    /// Returns the raw numeric expression identifier.
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self.0
    }

    /// Returns the expression index as `usize`.
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }
}

/// Classification of a Lark definition as a parser rule or lexer terminal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RuleKind {
    /// Parser rule (name contains at least one lowercase ASCII letter or no uppercase letters).
    /// Subject to `%ignore` interspersing unless marked [`RuleModifier::Pinned`].
    Rule,
    /// Lexer terminal (name contains uppercase ASCII letters and no lowercase ASCII letters).
    /// Never receives `%ignore` interspersing inside its body.
    Terminal,
}

/// Optional Lark rule modifier prefix (`?` or `!`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RuleModifier {
    /// Unmodified rule or terminal.
    None,
    /// Inlined rule (`?rule`), equivalent in language recognition to [`Self::None`].
    Inline,
    /// Pinned / expanded rule (`!rule`), suppressing `%ignore` inside its body.
    Pinned,
}

/// Single rule or terminal definition inside a [`LarkGrammar`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LarkRule {
    name: String,
    kind: RuleKind,
    modifier: RuleModifier,
    expr: LarkExprId,
}

impl LarkRule {
    /// Returns the rule or terminal name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns whether this definition is a parser [`RuleKind::Rule`] or [`RuleKind::Terminal`].
    #[must_use]
    pub const fn kind(&self) -> RuleKind {
        self.kind
    }

    /// Returns the rule's optional [`RuleModifier`].
    #[must_use]
    pub const fn modifier(&self) -> RuleModifier {
        self.modifier
    }

    /// Returns the root [`LarkExprId`] of the rule's right-hand side expansion.
    #[must_use]
    pub const fn expr(&self) -> LarkExprId {
        self.expr
    }
}

/// Expression node stored in a [`LarkGrammar`] arena.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LarkExpr {
    /// Empty string `ε`.
    Empty,
    /// Ordered concatenation of child expressions.
    Sequence(Vec<LarkExprId>),
    /// Ordered alternation (`a | b`) of child expressions.
    Alt(Vec<LarkExprId>),
    /// Repetition quantifier `{min, max}` (`max == None` means unbounded).
    Repeat {
        /// Repeated inner expression.
        expr: LarkExprId,
        /// Minimum number of repetitions.
        min: u32,
        /// Inclusive maximum number of repetitions, or `None` if unbounded.
        max: Option<u32>,
    },
    /// Reference to another rule or terminal by name.
    RuleRef(String),
    /// Exact UTF-8 byte sequence from a `"..."` string literal.
    Literal(Vec<u8>),
    /// Regular expression terminal `/pattern/` with optional flags.
    Regex {
        /// Unescaped regex source pattern.
        pattern: String,
        /// Regex options (such as `/.../s`).
        options: RegexOptions,
    },
    /// Named special token `<name>`.
    SpecialName(String),
    /// Numeric special token `<[id]>`.
    SpecialId(TokenId),
    /// Embedded JSON Schema object from `%json { ... }`.
    JsonSchema(String),
}

/// Parsed, arena-backed Lark grammar AST.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LarkGrammar {
    rules: Vec<LarkRule>,
    nodes: Vec<LarkExpr>,
    ignores: Vec<LarkExprId>,
    llguidance_options: Option<String>,
}

impl LarkGrammar {
    /// Parses a Lark grammar source string under `limits`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidLark`] if the grammar has syntax errors, duplicate rules,
    /// unsupported directives, or malformed `%json`/`%llguidance` objects, or
    /// [`Error::BudgetExceeded`] if parsing exceeds `limits.max_compile_fuel`,
    /// `limits.max_schema_depth`, or `limits.max_json_values`.
    pub fn parse(input: &str, limits: Limits) -> Result<Self> {
        let (grammar, _) = parse_with_fuel(input, limits)?;
        Ok(grammar)
    }

    /// Returns all parsed rules and terminals in declaration order.
    #[must_use]
    pub fn rules(&self) -> &[LarkRule] {
        &self.rules
    }

    /// Looks up a rule or terminal definition by `name`.
    #[must_use]
    pub fn rule(&self, name: &str) -> Option<&LarkRule> {
        self.rules.iter().find(|r| r.name == name)
    }

    /// Returns the expression node for `id`.
    ///
    /// # Panics
    ///
    /// Panics if `id` does not belong to this [`LarkGrammar`].
    #[must_use]
    pub fn expr(&self, id: LarkExprId) -> &LarkExpr {
        &self.nodes[id.as_usize()]
    }

    /// Returns all `%ignore` expressions declared in the grammar, in declaration order.
    #[must_use]
    pub fn ignores(&self) -> &[LarkExprId] {
        &self.ignores
    }

    /// Returns the raw JSON object text from a `%llguidance { ... }` directive, if present.
    #[must_use]
    pub fn llguidance_options(&self) -> Option<&str> {
        self.llguidance_options.as_deref()
    }
}

pub(super) fn parse_with_fuel(input: &str, limits: Limits) -> Result<(LarkGrammar, usize)> {
    let mut fuel_used = 0usize;
    let tokens = lex_lark(input, limits, &mut fuel_used)?;
    let parser = Parser::new(&tokens, limits, fuel_used);
    parser.parse_all()
}

struct GroupFrame {
    alts: Vec<Vec<LarkExprId>>,
    current_seq: Vec<LarkExprId>,
    last_was_quantified: bool,
    saw_alias: bool,
    open_span: Option<Span>,
}

impl GroupFrame {
    const fn new(open_span: Option<Span>) -> Self {
        Self {
            alts: Vec::new(),
            current_seq: Vec::new(),
            last_was_quantified: false,
            saw_alias: false,
            open_span,
        }
    }
}

struct Parser<'a> {
    tokens: &'a [Token],
    pos: usize,
    limits: Limits,
    fuel_used: usize,
    nodes: Vec<LarkExpr>,
}

impl<'a> Parser<'a> {
    const fn new(tokens: &'a [Token], limits: Limits, fuel_used: usize) -> Self {
        Self {
            tokens,
            pos: 0,
            limits,
            fuel_used,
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

    fn push_node(&mut self, expr: LarkExpr) -> Result<LarkExprId> {
        self.consume_fuel(1)?;
        let id = u32::try_from(self.nodes.len()).map_err(|_| {
            Error::budget_exceeded("max_compile_fuel", self.limits.max_compile_fuel)
        })?;
        self.nodes.push(expr);
        Ok(LarkExprId(id))
    }

    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.pos)
    }

    fn skip_newlines(&mut self) {
        while let Some(tok) = self.peek() {
            if tok.kind == TokenKind::Newline {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn next_non_newline_index(&self, mut idx: usize) -> Option<usize> {
        while let Some(tok) = self.tokens.get(idx) {
            if tok.kind == TokenKind::Newline {
                idx += 1;
            } else {
                return Some(idx);
            }
        }
        None
    }

    /// Returns `true` if `tokens[idx..]` starts a `[?|!]? IDENT [. [-]? INT]? :` rule header.
    fn is_rule_header_at(&self, mut idx: usize) -> bool {
        if let Some(tok) = self.tokens.get(idx) {
            if matches!(tok.kind, TokenKind::Question | TokenKind::Bang) {
                idx += 1;
            }
        }
        let Some(tok) = self.tokens.get(idx) else {
            return false;
        };
        if !matches!(tok.kind, TokenKind::Ident(_)) {
            return false;
        }
        idx += 1;
        if let Some(tok) = self.tokens.get(idx) {
            if tok.kind == TokenKind::Dot {
                idx += 1;
                if let Some(tok) = self.tokens.get(idx) {
                    if tok.kind == TokenKind::Minus {
                        idx += 1;
                    }
                }
                if let Some(tok) = self.tokens.get(idx) {
                    if matches!(tok.kind, TokenKind::Int(_)) {
                        idx += 1;
                    } else {
                        return false;
                    }
                } else {
                    return false;
                }
            }
        }
        matches!(
            self.tokens.get(idx).map(|t| &t.kind),
            Some(TokenKind::Colon)
        )
    }

    fn parse_all(mut self) -> Result<(LarkGrammar, usize)> {
        let mut rules = Vec::new();
        let mut seen_names = HashSet::new();
        let mut ignores = Vec::new();
        let mut llguidance_options: Option<String> = None;

        loop {
            self.skip_newlines();
            let Some(tok) = self.peek().cloned() else {
                break;
            };
            self.consume_fuel(1)?;

            match tok.kind {
                TokenKind::DirectiveIgnore => {
                    self.pos += 1;
                    let expr = self.parse_expr(tok.span.col)?;
                    if matches!(self.nodes[expr.as_usize()], LarkExpr::Empty) {
                        return Err(Error::invalid_lark(format!(
                            "empty `%ignore` directive at line {}, col {}",
                            tok.span.line, tok.span.col
                        )));
                    }
                    ignores.push(expr);
                }
                TokenKind::DirectiveLlguidance(raw) => {
                    self.pos += 1;
                    if llguidance_options.is_some() {
                        return Err(Error::invalid_lark(format!(
                            "duplicate `%llguidance` directive at line {}, col {}",
                            tok.span.line, tok.span.col
                        )));
                    }
                    llguidance_options = Some(raw);
                    if let Some(next) = self.peek() {
                        if next.kind != TokenKind::Newline {
                            return Err(Error::invalid_lark(format!(
                                "unexpected token after `%llguidance` directive at line {}, col {}",
                                next.span.line, next.span.col
                            )));
                        }
                    }
                }
                TokenKind::DirectiveJson(_) => {
                    return Err(Error::invalid_lark(format!(
                        "`%json` directive must appear inside a rule definition at line {}, col {}",
                        tok.span.line, tok.span.col
                    )));
                }
                _ => {
                    let rule = self.parse_rule_def()?;
                    if !seen_names.insert(rule.name.clone()) {
                        return Err(Error::invalid_lark(format!(
                            "duplicate definition of rule `{}` at line {}, col {}",
                            rule.name, tok.span.line, tok.span.col
                        )));
                    }
                    rules.push(rule);
                }
            }
        }

        if rules.is_empty() {
            return Err(Error::invalid_lark("grammar has no rule definitions"));
        }

        Ok((
            LarkGrammar {
                rules,
                nodes: self.nodes,
                ignores,
                llguidance_options,
            },
            self.fuel_used,
        ))
    }

    fn parse_rule_def(&mut self) -> Result<LarkRule> {
        let header_tok = self.peek().cloned().ok_or_else(|| {
            Error::invalid_lark("unexpected end of input expecting rule definition")
        })?;
        let header_col = header_tok.span.col;

        let modifier = match header_tok.kind {
            TokenKind::Question => {
                self.pos += 1;
                RuleModifier::Inline
            }
            TokenKind::Bang => {
                self.pos += 1;
                RuleModifier::Pinned
            }
            _ => RuleModifier::None,
        };

        let name = match self.peek().cloned() {
            Some(Token {
                kind: TokenKind::Ident(name),
                ..
            }) => {
                self.pos += 1;
                name
            }
            Some(other) => {
                return Err(Error::invalid_lark(format!(
                    "expected rule or terminal name at line {}, col {}",
                    other.span.line, other.span.col
                )));
            }
            None => {
                return Err(Error::invalid_lark(format!(
                    "expected rule name after modifier at line {}, col {}",
                    header_tok.span.line, header_tok.span.col
                )));
            }
        };

        if let Some(tok) = self.peek() {
            if tok.kind == TokenKind::Dot {
                self.pos += 1;
                if let Some(tok) = self.peek() {
                    if tok.kind == TokenKind::Minus {
                        self.pos += 1;
                    }
                }
                match self.peek() {
                    Some(Token {
                        kind: TokenKind::Int(_),
                        ..
                    }) => {
                        self.pos += 1;
                    }
                    Some(other) => {
                        return Err(Error::invalid_lark(format!(
                            "expected integer priority after `.` at line {}, col {}",
                            other.span.line, other.span.col
                        )));
                    }
                    None => {
                        return Err(Error::invalid_lark("unexpected end of input after `.`"));
                    }
                }
            }
        }

        match self.peek() {
            Some(Token {
                kind: TokenKind::Colon,
                ..
            }) => {
                self.pos += 1;
            }
            Some(other) => {
                return Err(Error::invalid_lark(format!(
                    "expected `:` after rule name `{name}` at line {}, col {}",
                    other.span.line, other.span.col
                )));
            }
            None => {
                return Err(Error::invalid_lark(format!(
                    "expected `:` after rule name `{name}`"
                )));
            }
        }

        let kind = classify_rule_name(&name);
        let expr = self.parse_expr(header_col)?;

        Ok(LarkRule {
            name,
            kind,
            modifier,
            expr,
        })
    }

    fn parse_expr(&mut self, header_col: usize) -> Result<LarkExprId> {
        let mut frames = vec![GroupFrame::new(None)];
        let mut expect_after_pipe = false;

        while let Some(tok) = self.peek().cloned() {
            self.consume_fuel(1)?;

            match tok.kind {
                TokenKind::Newline => {
                    if frames.len() > 1 || expect_after_pipe {
                        self.skip_newlines();
                        continue;
                    }
                    let Some(next_idx) = self.next_non_newline_index(self.pos) else {
                        self.skip_newlines();
                        break;
                    };
                    let next = &self.tokens[next_idx];
                    let should_continue = if next.kind == TokenKind::Pipe {
                        true
                    } else if matches!(
                        next.kind,
                        TokenKind::DirectiveIgnore | TokenKind::DirectiveLlguidance(_)
                    ) || self.is_rule_header_at(next_idx)
                    {
                        false
                    } else {
                        next.span.col > header_col
                    };
                    if should_continue {
                        self.skip_newlines();
                        continue;
                    }
                    self.skip_newlines();
                    break;
                }
                TokenKind::LParen => {
                    if frames.len() >= self.limits.max_schema_depth {
                        return Err(Error::budget_exceeded(
                            "max_schema_depth",
                            self.limits.max_schema_depth,
                        ));
                    }
                    self.ensure_not_after_alias(&frames, tok.span)?;
                    self.pos += 1;
                    frames.push(GroupFrame::new(Some(tok.span)));
                    expect_after_pipe = false;
                }
                TokenKind::RParen => {
                    if frames.len() == 1 {
                        return Err(Error::invalid_lark(format!(
                            "unmatched `)` at line {}, col {}",
                            tok.span.line, tok.span.col
                        )));
                    }
                    self.pos += 1;
                    let Some(frame) = frames.pop() else {
                        return Err(Error::invalid_lark("internal parser group stack underflow"));
                    };
                    let expr = self.finish_frame(frame)?;
                    if let Some(parent) = frames.last_mut() {
                        parent.current_seq.push(expr);
                        parent.last_was_quantified = false;
                    }
                    expect_after_pipe = false;
                }
                TokenKind::Pipe => {
                    self.pos += 1;
                    if let Some(frame) = frames.last_mut() {
                        let seq = std::mem::take(&mut frame.current_seq);
                        frame.alts.push(seq);
                        frame.last_was_quantified = false;
                        frame.saw_alias = false;
                    }
                    expect_after_pipe = true;
                }
                TokenKind::Arrow => {
                    self.ensure_not_after_alias(&frames, tok.span)?;
                    self.pos += 1;
                    if frames.len() > 1 {
                        self.skip_newlines();
                    }
                    match self.peek() {
                        Some(Token {
                            kind: TokenKind::Ident(_),
                            ..
                        }) => {
                            self.pos += 1;
                        }
                        Some(other) => {
                            return Err(Error::invalid_lark(format!(
                                "expected alias name after `->` at line {}, col {}",
                                other.span.line, other.span.col
                            )));
                        }
                        None => {
                            return Err(Error::invalid_lark(format!(
                                "expected alias name after `->` at line {}, col {}",
                                tok.span.line, tok.span.col
                            )));
                        }
                    }
                    if let Some(frame) = frames.last_mut() {
                        frame.saw_alias = true;
                        frame.last_was_quantified = false;
                    }
                    expect_after_pipe = false;
                }
                TokenKind::Question => {
                    self.pos += 1;
                    self.apply_quantifier(&mut frames, 0, Some(1), tok.span)?;
                    expect_after_pipe = false;
                }
                TokenKind::Star => {
                    self.pos += 1;
                    self.apply_quantifier(&mut frames, 0, None, tok.span)?;
                    expect_after_pipe = false;
                }
                TokenKind::Plus => {
                    self.pos += 1;
                    self.apply_quantifier(&mut frames, 1, None, tok.span)?;
                    expect_after_pipe = false;
                }
                TokenKind::BraceQuantifier { min, max } => {
                    self.pos += 1;
                    self.apply_quantifier(&mut frames, min, max, tok.span)?;
                    expect_after_pipe = false;
                }
                TokenKind::Tilde => {
                    self.pos += 1;
                    let (min, max) = self.parse_tilde_quantifier(tok.span)?;
                    self.apply_quantifier(&mut frames, min, max, tok.span)?;
                    expect_after_pipe = false;
                }
                TokenKind::Ident(name) => {
                    self.ensure_not_after_alias(&frames, tok.span)?;
                    self.pos += 1;
                    let node = self.push_node(LarkExpr::RuleRef(name))?;
                    self.push_atom(&mut frames, node);
                    expect_after_pipe = false;
                }
                TokenKind::Literal(bytes) => {
                    self.ensure_not_after_alias(&frames, tok.span)?;
                    self.pos += 1;
                    let node = self.push_node(LarkExpr::Literal(bytes))?;
                    self.push_atom(&mut frames, node);
                    expect_after_pipe = false;
                }
                TokenKind::Regex { pattern, options } => {
                    self.ensure_not_after_alias(&frames, tok.span)?;
                    self.pos += 1;
                    let node = self.push_node(LarkExpr::Regex { pattern, options })?;
                    self.push_atom(&mut frames, node);
                    expect_after_pipe = false;
                }
                TokenKind::SpecialName(name) => {
                    self.ensure_not_after_alias(&frames, tok.span)?;
                    self.pos += 1;
                    let node = self.push_node(LarkExpr::SpecialName(name))?;
                    self.push_atom(&mut frames, node);
                    expect_after_pipe = false;
                }
                TokenKind::SpecialId(id) => {
                    self.ensure_not_after_alias(&frames, tok.span)?;
                    self.pos += 1;
                    let node = self.push_node(LarkExpr::SpecialId(id))?;
                    self.push_atom(&mut frames, node);
                    expect_after_pipe = false;
                }
                TokenKind::DirectiveJson(raw) => {
                    self.ensure_not_after_alias(&frames, tok.span)?;
                    self.pos += 1;
                    let node = self.push_node(LarkExpr::JsonSchema(raw))?;
                    self.push_atom(&mut frames, node);
                    expect_after_pipe = false;
                }
                TokenKind::Colon
                | TokenKind::Bang
                | TokenKind::Dot
                | TokenKind::DotDot
                | TokenKind::Int(_)
                | TokenKind::Minus
                | TokenKind::DirectiveIgnore
                | TokenKind::DirectiveLlguidance(_) => {
                    return Err(Error::invalid_lark(format!(
                        "unexpected token in rule expansion at line {}, col {}",
                        tok.span.line, tok.span.col
                    )));
                }
            }
        }

        if frames.len() > 1 {
            let open = frames.last().and_then(|f| f.open_span).unwrap_or(Span {
                line: 1,
                col: 1,
                byte: 0,
            });
            return Err(Error::invalid_lark(format!(
                "unclosed `(` starting at line {}, col {}",
                open.line, open.col
            )));
        }

        let Some(root) = frames.pop() else {
            return Err(Error::invalid_lark("internal parser frame stack empty"));
        };
        self.finish_frame(root)
    }

    fn ensure_not_after_alias(&self, frames: &[GroupFrame], span: Span) -> Result<()> {
        if frames.last().is_some_and(|f| f.saw_alias) {
            return Err(Error::invalid_lark(format!(
                "unexpected expression after `->` alias at line {}, col {}",
                span.line, span.col
            )));
        }
        Ok(())
    }

    fn push_atom(&self, frames: &mut [GroupFrame], node: LarkExprId) {
        if let Some(frame) = frames.last_mut() {
            frame.current_seq.push(node);
            frame.last_was_quantified = false;
        }
    }

    fn parse_tilde_quantifier(&mut self, span: Span) -> Result<(u32, Option<u32>)> {
        let min = match self.peek() {
            Some(Token {
                kind: TokenKind::Int(v),
                ..
            }) => {
                let v = *v;
                self.pos += 1;
                v
            }
            Some(other) => {
                return Err(Error::invalid_lark(format!(
                    "expected integer after `~` at line {}, col {}",
                    other.span.line, other.span.col
                )));
            }
            None => {
                return Err(Error::invalid_lark(format!(
                    "expected integer after `~` at line {}, col {}",
                    span.line, span.col
                )));
            }
        };

        if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::DotDot)) {
            self.pos += 1;
            let max = match self.peek() {
                Some(Token {
                    kind: TokenKind::Int(v),
                    ..
                }) => {
                    let v = *v;
                    self.pos += 1;
                    v
                }
                Some(other) => {
                    return Err(Error::invalid_lark(format!(
                        "expected upper bound after `..` at line {}, col {}",
                        other.span.line, other.span.col
                    )));
                }
                None => {
                    return Err(Error::invalid_lark(format!(
                        "expected upper bound after `..` at line {}, col {}",
                        span.line, span.col
                    )));
                }
            };
            if max < min {
                return Err(Error::invalid_lark(format!(
                    "repetition range ~ {min}..{max} has min > max at line {}, col {}",
                    span.line, span.col
                )));
            }
            Ok((min, Some(max)))
        } else {
            Ok((min, Some(min)))
        }
    }

    fn apply_quantifier(
        &mut self,
        frames: &mut [GroupFrame],
        min: u32,
        max: Option<u32>,
        span: Span,
    ) -> Result<()> {
        let Some(frame) = frames.last_mut() else {
            return Err(Error::invalid_lark("internal parser group stack underflow"));
        };
        if frame.saw_alias {
            return Err(Error::invalid_lark(format!(
                "quantifier cannot follow `->` alias at line {}, col {}",
                span.line, span.col
            )));
        }
        if frame.last_was_quantified {
            return Err(Error::invalid_lark(format!(
                "nested quantifier without grouping at line {}, col {}",
                span.line, span.col
            )));
        }
        let Some(expr) = frame.current_seq.pop() else {
            return Err(Error::invalid_lark(format!(
                "quantifier has nothing to repeat at line {}, col {}",
                span.line, span.col
            )));
        };
        let repeat = self.push_node(LarkExpr::Repeat { expr, min, max })?;
        if let Some(frame) = frames.last_mut() {
            frame.current_seq.push(repeat);
            frame.last_was_quantified = true;
        }
        Ok(())
    }

    fn finish_seq(&mut self, seq: Vec<LarkExprId>) -> Result<LarkExprId> {
        match seq.len() {
            0 => self.push_node(LarkExpr::Empty),
            1 => Ok(seq[0]),
            _ => self.push_node(LarkExpr::Sequence(seq)),
        }
    }

    fn finish_frame(&mut self, mut frame: GroupFrame) -> Result<LarkExprId> {
        if frame.alts.is_empty() {
            return self.finish_seq(frame.current_seq);
        }
        frame.alts.push(frame.current_seq);
        let mut branches = Vec::with_capacity(frame.alts.len());
        for seq in frame.alts {
            branches.push(self.finish_seq(seq)?);
        }
        self.push_node(LarkExpr::Alt(branches))
    }
}

fn classify_rule_name(name: &str) -> RuleKind {
    let has_upper = name.chars().any(|c| c.is_ascii_uppercase());
    let has_lower = name.chars().any(|c| c.is_ascii_lowercase());
    if has_upper && !has_lower {
        RuleKind::Terminal
    } else {
        RuleKind::Rule
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_multiline_rules_modifiers_comments_and_directives() {
        let src = r#"
            // Header comment
            %llguidance {}
            ?start:
                reply
              | calls -> tool_calls
            !pinned: "a" "b"
            reply: %json {"type": "object", "properties": {"n": {"type": "integer"}}}
            calls: (<[12]> call)+
            call: "get" WS? /[a-z]{2,4}/s <end>
            WS: /[\x20\x0A\x0D\x09]{1,20}/
            %ignore WS
        "#;
        let grammar = LarkGrammar::parse(src, Limits::default()).expect("valid lark");
        assert_eq!(grammar.llguidance_options(), Some("{}"));
        assert_eq!(grammar.ignores().len(), 1);
        assert_eq!(grammar.rules().len(), 6);

        let start = grammar.rule("start").expect("start");
        assert_eq!(start.modifier(), RuleModifier::Inline);
        assert_eq!(start.kind(), RuleKind::Rule);
        assert!(matches!(grammar.expr(start.expr()), LarkExpr::Alt(_)));

        let pinned = grammar.rule("pinned").expect("pinned");
        assert_eq!(pinned.modifier(), RuleModifier::Pinned);

        let ws = grammar.rule("WS").expect("WS");
        assert_eq!(ws.kind(), RuleKind::Terminal);
    }

    #[test]
    fn deeply_nested_parens_enforce_schema_depth_and_parse_iteratively() {
        let depth = 500;
        let mut deep = String::from("start: ");
        for _ in 0..depth {
            deep.push('(');
        }
        deep.push_str(r#""a""#);
        for _ in 0..depth {
            deep.push(')');
        }

        let err = LarkGrammar::parse(&deep, Limits::default())
            .expect_err("default max_schema_depth 256 should reject depth 500");
        assert!(matches!(
            err,
            Error::BudgetExceeded {
                budget: "max_schema_depth",
                limit: 256
            }
        ));

        let high = Limits::default().with_max_schema_depth(2_000);
        let parsed = LarkGrammar::parse(&deep, high).expect("iterative parser handles depth 500");
        assert_eq!(parsed.rules().len(), 1);
    }

    #[test]
    fn malformed_lark_and_json_directives_return_invalid_lark() {
        let bad_cases = [
            "",
            "// only comment\n",
            "start",
            ": \"a\"",
            "start: \"unterminated",
            "start: /unterminated",
            "start: /[unclosed/",
            "start: /abc/i",
            "start: \"abc\"i",
            "start: (\"a\"",
            "start: \"a\")",
            "start: +",
            "start: \"a\"**",
            "start: \"a\"{5,2}",
            "start: \"a\" ~ 5..2",
            "start: \"a\" ->",
            "start: \"a\" -> alias \"b\"",
            "start: \"a\" -> foo -> bar",
            "start: <>",
            "start: <[abc]>",
            "start: <[12",
            "start: %unknown {}",
            "start: %json 123",
            "start: %json {\"a\": [1,]}",
            "start: %json {\"a\": [,1]}",
            "start: %json {\"a\": 1,}",
            "start: %json {\"a\": 01}",
            "start: %json {\"a\": 1.}",
            "start: %json {\"a\": \"\\uD800\"}",
            "%llguidance {}\n%llguidance {}",
            "%llguidance {} extra",
            "%json {}",
            "%ignore",
            "start: \"a\"\nstart: \"b\"",
            "start: \"a\"\n\"b\"",
        ];
        for src in bad_cases {
            let err = LarkGrammar::parse(src, Limits::default())
                .expect_err(&format!("expected parse failure for: {src:?}"));
            assert!(
                matches!(err, Error::InvalidLark { .. }),
                "expected InvalidLark for {src:?}, got {err:?}"
            );
        }
    }

    #[test]
    fn escapes_priorities_tilde_and_json_limits_parse_cleanly() {
        let src = r#"
            start.2: esc | rx | rng | empty_rule
            esc.-1: "a\nb\tc\"\\\/\x41\u0042\uD83D\uDE00\u{1F601}"
            rx: /a\/b/ /a\\\/b/ /a\\/ /[a/b]/ /[^]]/ /a.b/s
            rng: "x"{2} "y"{1,3} "z" ~ 2..3
            empty_rule:
        "#;
        let grammar = LarkGrammar::parse(src, Limits::default()).expect("valid escapes and ranges");
        let esc_rule = grammar.rule("esc").expect("esc");
        assert_eq!(
            grammar.expr(esc_rule.expr()),
            &LarkExpr::Literal(
                "a\nb\tc\"\\/\x41\u{0042}\u{1F600}\u{1F601}"
                    .as_bytes()
                    .to_vec()
            )
        );

        let nested_json = r#"start: %json {"a":{"b":{"c":1}}}"#;
        let depth_err = LarkGrammar::parse(nested_json, Limits::default().with_max_schema_depth(2))
            .expect_err("json depth limit");
        assert!(matches!(
            depth_err,
            Error::BudgetExceeded {
                budget: "max_schema_depth",
                limit: 2
            }
        ));

        let val_err = LarkGrammar::parse(nested_json, Limits::default().with_max_json_values(3))
            .expect_err("json value count limit");
        assert!(matches!(
            val_err,
            Error::BudgetExceeded {
                budget: "max_json_values",
                limit: 3
            }
        ));
    }

    #[test]
    fn lexer_meters_whitespace_identifiers_and_regex_flags() {
        let tight = Limits::default().with_max_compile_fuel(8);

        let ws_src = format!("{}start: \"a\"", " ".repeat(32));
        assert!(matches!(
            LarkGrammar::parse(&ws_src, tight),
            Err(Error::BudgetExceeded {
                budget: "max_compile_fuel",
                limit: 8
            })
        ));

        let json_ws_src = format!("start: %json {{{}\"a\": 1}}", " ".repeat(32));
        assert!(matches!(
            LarkGrammar::parse(&json_ws_src, tight),
            Err(Error::BudgetExceeded {
                budget: "max_compile_fuel",
                limit: 8
            })
        ));

        let ident_src = format!("{}: \"a\"", "a".repeat(32));
        assert!(matches!(
            LarkGrammar::parse(&ident_src, tight),
            Err(Error::BudgetExceeded {
                budget: "max_compile_fuel",
                limit: 8
            })
        ));

        let flag_src = format!("start: /a/{}", "s".repeat(32));
        assert!(matches!(
            LarkGrammar::parse(&flag_src, tight),
            Err(Error::BudgetExceeded {
                budget: "max_compile_fuel",
                limit: 8
            })
        ));
    }
}
