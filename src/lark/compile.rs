//! Iterative lowering from [`LarkGrammar`] to [`Cfg`].

use std::collections::HashMap;

use crate::Error;
use crate::Limits;
use crate::Result;
use crate::TokenId;
use crate::TokenTrie;
use crate::cfg::Cfg;
use crate::cfg::CfgBuilder;
use crate::cfg::RuleId;
use crate::cfg::Symbol;
use crate::cfg::TerminalId;
use crate::lark::LarkOptions;
use crate::lark::parse::LarkExpr;
use crate::lark::parse::LarkExprId;
use crate::lark::parse::LarkGrammar;
use crate::lark::parse::RuleKind;
use crate::lark::parse::RuleModifier;
use crate::lark::parse::parse_with_fuel;
use crate::regex::RegexOptions;
use crate::schema::JsonSchemaOptions;
use crate::schema::splice_json_schema_into_cfg;

/// Parses and compiles a Lark grammar string into a [`Cfg`], lowering any inline `%json <schema>`
/// directives with default [`JsonSchemaOptions`].
///
/// Use [`compile_lark_with_json_hook`] to customize JSON Schema compilation options or intercept
/// `%json` directives.
///
/// # Errors
///
/// Returns [`Error::InvalidLark`] if the grammar is malformed, missing the entry rule, or
/// references an undefined rule or unknown special token; [`Error::InvalidRegex`] if a `/regex/`
/// terminal is malformed; [`Error::InvalidSchema`] or [`Error::UnsupportedKeyword`] if an inline
/// `%json` schema is invalid; or [`Error::BudgetExceeded`] if compilation exceeds `limits`.
pub fn compile_lark(
    input: &str,
    trie: &TokenTrie,
    options: &LarkOptions,
    limits: Limits,
) -> Result<Cfg> {
    compile_lark_with_json_hook(input, trie, options, limits, default_json_hook)
}

/// Parses and compiles a Lark grammar string into a [`Cfg`], delegating any inline
/// `%json <schema>` directives to `json_hook`.
///
/// `json_hook` receives the validated JSON Schema object text, the active [`CfgBuilder`], and
/// the remaining [`Limits`], and returns the [`RuleId`] of the compiled JSON subgrammar.
///
/// # Errors
///
/// Returns [`Error::InvalidLark`], [`Error::InvalidRegex`], [`Error::InvalidSchema`],
/// [`Error::UnsupportedKeyword`], or [`Error::BudgetExceeded`] on invalid input or exhausted
/// budgets.
pub fn compile_lark_with_json_hook<F>(
    input: &str,
    trie: &TokenTrie,
    options: &LarkOptions,
    limits: Limits,
    json_hook: F,
) -> Result<Cfg>
where
    F: FnMut(&str, &mut CfgBuilder, Limits) -> Result<RuleId>,
{
    let (grammar, parse_fuel) = parse_with_fuel(input, limits)?;
    compile_grammar_inner(&grammar, trie, options, limits, parse_fuel, json_hook)
}

impl LarkGrammar {
    /// Compiles this parsed [`LarkGrammar`] into a [`Cfg`] against `trie`, lowering any inline
    /// `%json <schema>` directives with default [`JsonSchemaOptions`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidLark`] if the grammar is missing the entry rule or references an
    /// undefined rule or unknown special token; [`Error::InvalidRegex`] if a `/regex/` terminal is
    /// malformed; [`Error::InvalidSchema`] or [`Error::UnsupportedKeyword`] if an inline `%json`
    /// schema is invalid; or [`Error::BudgetExceeded`] if compilation exceeds `limits`.
    pub fn compile(&self, trie: &TokenTrie, options: &LarkOptions, limits: Limits) -> Result<Cfg> {
        self.compile_with_json_hook(trie, options, limits, default_json_hook)
    }

    /// Compiles this parsed [`LarkGrammar`] into a [`Cfg`] against `trie`, delegating any
    /// inline `%json <schema>` directives to `json_hook`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidLark`], [`Error::InvalidRegex`], [`Error::InvalidSchema`],
    /// [`Error::UnsupportedKeyword`], or [`Error::BudgetExceeded`] on invalid input or exhausted
    /// budgets.
    pub fn compile_with_json_hook<F>(
        &self,
        trie: &TokenTrie,
        options: &LarkOptions,
        limits: Limits,
        json_hook: F,
    ) -> Result<Cfg>
    where
        F: FnMut(&str, &mut CfgBuilder, Limits) -> Result<RuleId>,
    {
        compile_grammar_inner(self, trie, options, limits, 0, json_hook)
    }
}

fn default_json_hook(raw_json: &str, cfg: &mut CfgBuilder, limits: Limits) -> Result<RuleId> {
    splice_json_schema_into_cfg(raw_json, cfg, &JsonSchemaOptions::default(), limits)
}

fn compile_grammar_inner<F>(
    grammar: &LarkGrammar,
    trie: &TokenTrie,
    options: &LarkOptions,
    limits: Limits,
    initial_fuel: usize,
    json_hook: F,
) -> Result<Cfg>
where
    F: FnMut(&str, &mut CfgBuilder, Limits) -> Result<RuleId>,
{
    let start_name = options.start_rule.as_str();
    let Some(start_rule) = grammar.rule(start_name) else {
        return Err(Error::invalid_lark(format!(
            "grammar has no `{start_name}` rule"
        )));
    };
    let start_needs_leading_ignore = !grammar.ignores().is_empty()
        && start_rule.kind() == RuleKind::Rule
        && start_rule.modifier() != RuleModifier::Pinned;

    let remaining_after_parse = limits.max_compile_fuel.saturating_sub(initial_fuel);
    let cfg_limits = limits.with_max_compile_fuel(remaining_after_parse);

    let compiler = Compiler {
        grammar,
        trie,
        cfg: CfgBuilder::new(cfg_limits),
        limits,
        fuel_used: initial_fuel,
        json_hook,
        rule_ids: HashMap::with_capacity(grammar.rules().len()),
        rule_meta: HashMap::with_capacity(grammar.rules().len()),
        literal_cache: HashMap::new(),
        regex_cache: HashMap::new(),
        ign_star: None,
        synth_counter: 0,
    };

    compiler.compile(start_name, start_needs_leading_ignore)
}

enum LowerFrame {
    Enter { id: LarkExprId, apply_ignore: bool },
    BuildSeq { count: usize },
    BuildAlt { count: usize },
    BuildRepeat { min: u32, max: Option<u32> },
}

struct Compiler<'a, F> {
    grammar: &'a LarkGrammar,
    trie: &'a TokenTrie,
    cfg: CfgBuilder,
    limits: Limits,
    fuel_used: usize,
    json_hook: F,
    rule_ids: HashMap<&'a str, RuleId>,
    rule_meta: HashMap<&'a str, (RuleKind, RuleModifier)>,
    literal_cache: HashMap<Vec<u8>, TerminalId>,
    regex_cache: HashMap<(String, bool), TerminalId>,
    ign_star: Option<RuleId>,
    synth_counter: usize,
}

impl<'a, F> Compiler<'a, F>
where
    F: FnMut(&str, &mut CfgBuilder, Limits) -> Result<RuleId>,
{
    fn consume_fuel(&mut self, units: usize) -> Result<()> {
        self.fuel_used = self.fuel_used.saturating_add(units);
        let total = self.fuel_used.saturating_add(self.cfg.fuel_used());
        if total > self.limits.max_compile_fuel {
            return Err(Error::budget_exceeded(
                "max_compile_fuel",
                self.limits.max_compile_fuel,
            ));
        }
        Ok(())
    }

    fn remaining_limits(&self) -> Limits {
        let total = self.fuel_used.saturating_add(self.cfg.fuel_used());
        let rem = self.limits.max_compile_fuel.saturating_sub(total);
        self.limits.with_max_compile_fuel(rem)
    }

    fn normalize_err(&self, err: Error) -> Error {
        match err {
            Error::BudgetExceeded {
                budget: "max_compile_fuel",
                ..
            } => Error::budget_exceeded("max_compile_fuel", self.limits.max_compile_fuel),
            other => other,
        }
    }

    fn fresh_rule(&mut self, prefix: &str) -> Result<RuleId> {
        let idx = self.synth_counter;
        self.synth_counter += 1;
        let name = format!("__{prefix}_{idx}");
        self.cfg
            .add_rule(name)
            .map_err(|err| self.normalize_err(err))
    }

    fn compile(mut self, start_name: &str, start_needs_leading_ignore: bool) -> Result<Cfg> {
        for rule in self.grammar.rules() {
            self.consume_fuel(1)?;
            let id = self
                .cfg
                .add_rule(rule.name())
                .map_err(|err| self.normalize_err(err))?;
            self.rule_ids.insert(rule.name(), id);
            self.rule_meta
                .insert(rule.name(), (rule.kind(), rule.modifier()));
        }

        if !self.grammar.ignores().is_empty() {
            let ign_star = self.fresh_rule("ignore")?;
            self.cfg
                .add_production(ign_star, [])
                .map_err(|err| self.normalize_err(err))?;
            for &ign_expr in self.grammar.ignores() {
                let syms = self.lower_expr(ign_expr, false)?;
                let sym = self.syms_to_single_symbol(syms, "ign_item")?;
                self.cfg
                    .add_production(ign_star, [sym, Symbol::NonTerminal(ign_star)])
                    .map_err(|err| self.normalize_err(err))?;
            }
            self.ign_star = Some(ign_star);
        }

        for rule in self.grammar.rules() {
            let rule_id = self.rule_ids[rule.name()];
            let apply_ignore = self.ign_star.is_some()
                && rule.kind() == RuleKind::Rule
                && rule.modifier() != RuleModifier::Pinned;
            self.lower_top_rule(rule_id, rule.expr(), apply_ignore)?;
        }

        let user_start = self.rule_ids[start_name];
        let entry = if start_needs_leading_ignore {
            if let Some(ign_star) = self.ign_star {
                let wrapper = self.fresh_rule("start")?;
                self.cfg
                    .add_production(
                        wrapper,
                        [
                            Symbol::NonTerminal(ign_star),
                            Symbol::NonTerminal(user_start),
                        ],
                    )
                    .map_err(|err| self.normalize_err(err))?;
                wrapper
            } else {
                user_start
            }
        } else {
            user_start
        };

        self.cfg.set_start(entry);
        let limit = self.limits.max_compile_fuel;
        self.cfg.build().map_err(|err| match err {
            Error::BudgetExceeded {
                budget: "max_compile_fuel",
                ..
            } => Error::budget_exceeded("max_compile_fuel", limit),
            other => other,
        })
    }

    fn lower_top_rule(
        &mut self,
        rule_id: RuleId,
        expr_id: LarkExprId,
        apply_ignore: bool,
    ) -> Result<()> {
        if let LarkExpr::Alt(branches) = self.grammar.expr(expr_id) {
            for &branch in branches {
                let syms = self.lower_expr(branch, apply_ignore)?;
                self.cfg
                    .add_production(rule_id, syms)
                    .map_err(|err| self.normalize_err(err))?;
            }
        } else {
            let syms = self.lower_expr(expr_id, apply_ignore)?;
            self.cfg
                .add_production(rule_id, syms)
                .map_err(|err| self.normalize_err(err))?;
        }
        Ok(())
    }

    fn lower_expr(&mut self, root: LarkExprId, apply_ignore: bool) -> Result<Vec<Symbol>> {
        let mut work = vec![LowerFrame::Enter {
            id: root,
            apply_ignore,
        }];
        let mut values: Vec<Vec<Symbol>> = Vec::new();

        while let Some(frame) = work.pop() {
            self.consume_fuel(1)?;
            match frame {
                LowerFrame::Enter { id, apply_ignore } => match self.grammar.expr(id) {
                    LarkExpr::Empty => {
                        values.push(Vec::new());
                    }
                    LarkExpr::Literal(bytes) => {
                        let tid = self.intern_literal(bytes)?;
                        values.push(self.with_trailing_ignore(Symbol::Terminal(tid), apply_ignore));
                    }
                    LarkExpr::Regex { pattern, options } => {
                        let tid = self.intern_regex(pattern, *options)?;
                        values.push(self.with_trailing_ignore(Symbol::Terminal(tid), apply_ignore));
                    }
                    LarkExpr::SpecialName(name) => {
                        let sym = CfgBuilder::special_token_by_name(self.trie, name)?;
                        values.push(self.with_trailing_ignore(sym, apply_ignore));
                    }
                    LarkExpr::SpecialId(tok_id) => {
                        let sym = self.resolve_special_id(*tok_id)?;
                        values.push(self.with_trailing_ignore(sym, apply_ignore));
                    }
                    LarkExpr::JsonSchema(raw) => {
                        let rem = self.remaining_limits();
                        let rid = (self.json_hook)(raw, &mut self.cfg, rem)
                            .map_err(|err| self.normalize_err(err))?;
                        values.push(
                            self.with_trailing_ignore(Symbol::NonTerminal(rid), apply_ignore),
                        );
                    }
                    LarkExpr::RuleRef(name) => {
                        let Some(&rid) = self.rule_ids.get(name.as_str()) else {
                            return Err(Error::invalid_lark(format!(
                                "undefined rule or terminal `{name}`"
                            )));
                        };
                        let target_atomic =
                            self.rule_meta
                                .get(name.as_str())
                                .is_some_and(|&(kind, modifier)| {
                                    kind == RuleKind::Terminal || modifier == RuleModifier::Pinned
                                });
                        values.push(self.with_trailing_ignore(
                            Symbol::NonTerminal(rid),
                            apply_ignore && target_atomic,
                        ));
                    }
                    LarkExpr::Sequence(children) => {
                        work.push(LowerFrame::BuildSeq {
                            count: children.len(),
                        });
                        for &child in children.iter().rev() {
                            work.push(LowerFrame::Enter {
                                id: child,
                                apply_ignore,
                            });
                        }
                    }
                    LarkExpr::Alt(branches) => {
                        work.push(LowerFrame::BuildAlt {
                            count: branches.len(),
                        });
                        for &branch in branches.iter().rev() {
                            work.push(LowerFrame::Enter {
                                id: branch,
                                apply_ignore,
                            });
                        }
                    }
                    LarkExpr::Repeat { expr, min, max } => {
                        work.push(LowerFrame::BuildRepeat {
                            min: *min,
                            max: *max,
                        });
                        work.push(LowerFrame::Enter {
                            id: *expr,
                            apply_ignore,
                        });
                    }
                },
                LowerFrame::BuildSeq { count } => {
                    let split = values.len().saturating_sub(count);
                    let mut combined = Vec::new();
                    for chunk in values.drain(split..) {
                        combined.extend(chunk);
                    }
                    values.push(combined);
                }
                LowerFrame::BuildAlt { count } => {
                    let split = values.len().saturating_sub(count);
                    let grp = self.fresh_rule("alt")?;
                    let drained: Vec<Vec<Symbol>> = values.drain(split..).collect();
                    for branch in drained {
                        self.cfg
                            .add_production(grp, branch)
                            .map_err(|err| self.normalize_err(err))?;
                    }
                    values.push(vec![Symbol::NonTerminal(grp)]);
                }
                LowerFrame::BuildRepeat { min, max } => {
                    let inner = values.pop().ok_or_else(|| {
                        Error::invalid_lark("internal compiler value stack underflow")
                    })?;
                    let lowered = self.lower_repeat(inner, min, max)?;
                    values.push(lowered);
                }
            }
        }

        values
            .pop()
            .ok_or_else(|| Error::invalid_lark("internal compiler produced no result"))
    }

    fn with_trailing_ignore(&self, sym: Symbol, apply_ignore: bool) -> Vec<Symbol> {
        if apply_ignore {
            if let Some(ign) = self.ign_star {
                return vec![sym, Symbol::NonTerminal(ign)];
            }
        }
        vec![sym]
    }

    fn intern_literal(&mut self, bytes: &[u8]) -> Result<TerminalId> {
        if let Some(&tid) = self.literal_cache.get(bytes) {
            return Ok(tid);
        }
        let tid = self
            .cfg
            .add_literal(bytes)
            .map_err(|err| self.normalize_err(err))?;
        self.literal_cache.insert(bytes.to_vec(), tid);
        Ok(tid)
    }

    fn intern_regex(&mut self, pattern: &str, options: RegexOptions) -> Result<TerminalId> {
        let key = (pattern.to_owned(), options.dot_matches_new_line);
        if let Some(&tid) = self.regex_cache.get(&key) {
            return Ok(tid);
        }
        let tid = self
            .cfg
            .add_regex(pattern, options)
            .map_err(|err| self.normalize_err(err))?;
        self.regex_cache.insert(key, tid);
        Ok(tid)
    }

    fn resolve_special_id(&self, id: TokenId) -> Result<Symbol> {
        if (id as usize) >= self.trie.vocab_size() {
            return Err(Error::invalid_lark(format!(
                "special token ID `<[{id}]>` exceeds vocabulary size ({})",
                self.trie.vocab_size()
            )));
        }
        if !self.trie.is_special(id) {
            return Err(Error::invalid_lark(format!(
                "token ID `<[{id}]>` is not a special token in the vocabulary"
            )));
        }
        Ok(Symbol::SpecialToken(id))
    }

    fn syms_to_single_symbol(&mut self, mut syms: Vec<Symbol>, prefix: &str) -> Result<Symbol> {
        if syms.len() == 1 {
            if let Some(sym) = syms.pop() {
                return Ok(sym);
            }
        }
        let rule = self.fresh_rule(prefix)?;
        self.cfg
            .add_production(rule, syms)
            .map_err(|err| self.normalize_err(err))?;
        Ok(Symbol::NonTerminal(rule))
    }

    fn lower_repeat(
        &mut self,
        inner: Vec<Symbol>,
        min: u32,
        max: Option<u32>,
    ) -> Result<Vec<Symbol>> {
        if min == 0 && max == Some(0) {
            return Ok(Vec::new());
        }
        if min == 1 && max == Some(1) {
            return Ok(inner);
        }

        let sym = self.syms_to_single_symbol(inner, "rep")?;
        match (min, max) {
            (0, Some(1)) => {
                let opt = self.make_opt(sym)?;
                Ok(vec![Symbol::NonTerminal(opt)])
            }
            (0, None) => {
                let star = self.make_star(sym)?;
                Ok(vec![Symbol::NonTerminal(star)])
            }
            (1, None) => {
                let plus = self.make_plus(sym)?;
                Ok(vec![Symbol::NonTerminal(plus)])
            }
            (m, Some(n)) => {
                let m_usize = m as usize;
                let extra = (n - m) as usize;
                self.consume_fuel(n as usize)?;
                let mut out = Vec::with_capacity(n as usize);
                for _ in 0..m_usize {
                    out.push(sym);
                }
                if extra > 0 {
                    let opt = self.make_opt(sym)?;
                    for _ in 0..extra {
                        out.push(Symbol::NonTerminal(opt));
                    }
                }
                Ok(out)
            }
            (m, None) => {
                let prefix_count = (m - 1) as usize;
                self.consume_fuel(prefix_count)?;
                let plus = self.make_plus(sym)?;
                let mut out = Vec::with_capacity(prefix_count + 1);
                for _ in 0..prefix_count {
                    out.push(sym);
                }
                out.push(Symbol::NonTerminal(plus));
                Ok(out)
            }
        }
    }

    fn make_opt(&mut self, sym: Symbol) -> Result<RuleId> {
        let opt = self.fresh_rule("opt")?;
        self.cfg
            .add_production(opt, [])
            .map_err(|err| self.normalize_err(err))?;
        self.cfg
            .add_production(opt, [sym])
            .map_err(|err| self.normalize_err(err))?;
        Ok(opt)
    }

    fn make_star(&mut self, sym: Symbol) -> Result<RuleId> {
        let star = self.fresh_rule("star")?;
        self.cfg
            .add_production(star, [])
            .map_err(|err| self.normalize_err(err))?;
        self.cfg
            .add_production(star, [sym, Symbol::NonTerminal(star)])
            .map_err(|err| self.normalize_err(err))?;
        Ok(star)
    }

    fn make_plus(&mut self, sym: Symbol) -> Result<RuleId> {
        let plus = self.fresh_rule("plus")?;
        self.cfg
            .add_production(plus, [sym])
            .map_err(|err| self.normalize_err(err))?;
        self.cfg
            .add_production(plus, [sym, Symbol::NonTerminal(plus)])
            .map_err(|err| self.normalize_err(err))?;
        Ok(plus)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::CfgMasker;
    use crate::TokenId;
    use crate::TokenMask;
    use crate::TokenTrieBuilder;

    fn byte_trie_with_specials(specials: &[&str]) -> (Arc<TokenTrie>, TokenId) {
        let mut tb = TokenTrieBuilder::new();
        for b in 0u8..=255 {
            tb.add_normal_token([b]).expect("byte token");
        }
        for &sp in specials {
            tb.add_special_token(sp).expect("special");
        }
        let eos = tb.add_special_token("<|eos|>").expect("eos");
        tb.eos_ids(&[eos]);
        (Arc::new(tb.build().expect("trie")), eos)
    }

    fn accepts_sequence(masker: &mut CfgMasker, tokens: &[TokenId], eos: TokenId) -> bool {
        masker.reset();
        for &tok in tokens {
            match masker.advance_token(tok) {
                Ok(true) => {}
                Ok(false) => return false,
                Err(_) => return false,
            }
        }
        if !masker.is_accepting() {
            return false;
        }
        matches!(masker.advance_token(eos), Ok(true))
    }

    fn encode_bytes_only(text: &[u8]) -> Vec<TokenId> {
        text.iter().map(|&b| TokenId::from(b)).collect()
    }

    #[test]
    fn hermes_style_lark_grammar_with_json_hook_and_masker_parity() {
        let (trie, eos) = byte_trie_with_specials(&["<tool_call>", "</tool_call>"]);
        let t_open = trie.special_token_id("<tool_call>").expect("open");
        let t_close = trie.special_token_id("</tool_call>").expect("close");

        let lark = r#"
            start: reply | calls
            reply: %json {"type": "object", "properties": {"n": {"type": "integer"}}}
            calls: call (WS? call)* WS?
            call: <tool_call> WS? %json {"type": "object", "required": ["name"]} WS? </tool_call>
            WS: /[\x20\x0A\x0D\x09]{1,20}/
        "#;

        let mut seen_schemas = Vec::new();
        let cfg = Arc::new(
            compile_lark_with_json_hook(
                lark,
                &trie,
                &LarkOptions::default(),
                Limits::default(),
                |raw, b, _lim| {
                    seen_schemas.push(raw.to_owned());
                    let r = b.add_rule("stub_json")?;
                    let lit = if raw.contains("\"required\"") {
                        b.add_literal(br#"{"name":"weather"}"#)?
                    } else {
                        b.add_literal(br#"{"n":1}"#)?
                    };
                    b.add_production(r, [Symbol::Terminal(lit)])?;
                    Ok(r)
                },
            )
            .expect("compile hermes lark"),
        );

        assert_eq!(seen_schemas.len(), 2);

        let mut masker = CfgMasker::new(cfg, Arc::clone(&trie), Limits::default()).expect("masker");

        // Reply branch: `{"n":1}`
        let reply_tokens = encode_bytes_only(br#"{"n":1}"#);
        assert!(accepts_sequence(&mut masker, &reply_tokens, eos));

        // Single call branch: `<tool_call>\n{"name":"weather"}</tool_call>`
        let mut one_call = vec![t_open];
        one_call.extend(encode_bytes_only(br#" {"name":"weather"} "#));
        one_call.push(t_close);
        assert!(accepts_sequence(&mut masker, &one_call, eos));

        // Multi-call branch with whitespace between calls
        let mut two_calls = one_call.clone();
        two_calls.extend(encode_bytes_only(b"\n"));
        two_calls.extend(one_call);
        assert!(accepts_sequence(&mut masker, &two_calls, eos));

        // Literal bytes `<tool_call>` must NOT substitute for the special token.
        let fake_open = encode_bytes_only(br#"<tool_call>{"name":"weather"}</tool_call>"#);
        assert!(!accepts_sequence(&mut masker, &fake_open, eos));

        // Invalid call body rejected.
        let mut bad_call = vec![t_open];
        bad_call.extend(encode_bytes_only(br#"{"n":1}"#));
        bad_call.push(t_close);
        assert!(!accepts_sequence(&mut masker, &bad_call, eos));
    }

    #[test]
    fn mistral_and_harmony_numeric_special_tokens_work_end_to_end() {
        let (trie, eos) = byte_trie_with_specials(&[
            "[TOOL_CALLS]",
            "[CALL_ID]",
            "[ARGS]",
            "<|channel|>",
            "<|constrain|>",
            "<|message|>",
        ]);
        let tc = trie.special_token_id("[TOOL_CALLS]").expect("tc");
        let cid = trie.special_token_id("[CALL_ID]").expect("cid");
        let args = trie.special_token_id("[ARGS]").expect("args");
        let ch = trie.special_token_id("<|channel|>").expect("ch");
        let con = trie.special_token_id("<|constrain|>").expect("con");
        let msg = trie.special_token_id("<|message|>").expect("msg");

        let mistral_lark = format!(
            "start: reply | calls\n\
             reply: %json {{\"type\":\"object\"}}\n\
             calls: (<[{tc}]> call)+\n\
             call0: \"get_weather\" <[{cid}]> CALL_ID <[{args}]> %json {{\"type\":\"object\"}}\n\
             call: call0\n\
             CALL_ID: /[a-zA-Z0-9]{{9}}/\n"
        );
        let mistral_cfg = Arc::new(
            compile_lark_with_json_hook(
                &mistral_lark,
                &trie,
                &LarkOptions::default(),
                Limits::default(),
                |_raw, b, _lim| {
                    let r = b.add_rule("obj")?;
                    let t = b.add_literal(b"{}")?;
                    b.add_production(r, [Symbol::Terminal(t)])?;
                    Ok(r)
                },
            )
            .expect("compile mistral"),
        );
        let mut masker =
            CfgMasker::new(mistral_cfg, Arc::clone(&trie), Limits::default()).expect("masker");
        let mut valid_mistral = vec![tc];
        valid_mistral.extend(encode_bytes_only(b"get_weather"));
        valid_mistral.push(cid);
        valid_mistral.extend(encode_bytes_only(b"abcDEF123"));
        valid_mistral.push(args);
        valid_mistral.extend(encode_bytes_only(b"{}"));
        assert!(accepts_sequence(&mut masker, &valid_mistral, eos));

        // 8-char CALL_ID must fail
        let mut short_id = vec![tc];
        short_id.extend(encode_bytes_only(b"get_weather"));
        short_id.push(cid);
        short_id.extend(encode_bytes_only(b"abcDEF12"));
        short_id.push(args);
        short_id.extend(encode_bytes_only(b"{}"));
        assert!(!accepts_sequence(&mut masker, &short_id, eos));

        let harmony_lark = format!(
            "start: reply | calls\n\
             reply: <[{ch}]> \"final\" <[{msg}]> %json {{\"type\":\"object\"}}\n\
             calls: <[{ch}]> \"commentary to=functions.\" call\n\
             call0: \"list\" \" \" <[{con}]> \"json\" <[{msg}]> %json {{\"type\":\"object\"}}\n\
             call: call0\n"
        );
        let harmony_cfg = Arc::new(
            compile_lark_with_json_hook(
                &harmony_lark,
                &trie,
                &LarkOptions::default(),
                Limits::default(),
                |_raw, b, _lim| {
                    let r = b.add_rule("obj")?;
                    let t = b.add_literal(b"{}")?;
                    b.add_production(r, [Symbol::Terminal(t)])?;
                    Ok(r)
                },
            )
            .expect("compile harmony"),
        );
        let mut h_masker =
            CfgMasker::new(harmony_cfg, Arc::clone(&trie), Limits::default()).expect("masker");
        let mut valid_harmony = vec![ch];
        valid_harmony.extend(encode_bytes_only(b"commentary to=functions.list "));
        valid_harmony.push(con);
        valid_harmony.extend(encode_bytes_only(b"json"));
        valid_harmony.push(msg);
        valid_harmony.extend(encode_bytes_only(b"{}"));
        assert!(accepts_sequence(&mut h_masker, &valid_harmony, eos));
    }

    #[test]
    fn ignore_directive_intersperses_whitespace_in_rules_but_not_terminals_or_pinned() {
        let (trie, eos) = byte_trie_with_specials(&[]);
        let lark = r#"
            start: pair | pinned
            pair: WORD "=" WORD
            !pinned: "x" "y"
            WORD: /[a-z]/ /[a-z]/
            %ignore /[ \t]+/
        "#;
        let cfg = Arc::new(
            compile_lark(lark, &trie, &LarkOptions::default(), Limits::default()).expect("compile"),
        );
        let mut masker = CfgMasker::new(cfg, Arc::clone(&trie), Limits::default()).expect("masker");

        assert!(accepts_sequence(
            &mut masker,
            &encode_bytes_only(b"  ab = cd  "),
            eos
        ));
        // Space inside WORD (a Terminal) is disallowed.
        assert!(!accepts_sequence(
            &mut masker,
            &encode_bytes_only(b"a b = cd"),
            eos
        ));
        // Space inside !pinned is disallowed, while leading/trailing space around !pinned in
        // `start` is allowed.
        assert!(accepts_sequence(
            &mut masker,
            &encode_bytes_only(b" xy "),
            eos
        ));
        assert!(!accepts_sequence(
            &mut masker,
            &encode_bytes_only(b"x y"),
            eos
        ));
    }

    #[test]
    fn fast_forward_and_bpe_tokens_work_with_compiled_lark() {
        let mut tb = TokenTrieBuilder::new();
        let t_prefix = tb.add_normal_token(br#"{"ok":"#).expect("prefix");
        let t_true = tb.add_normal_token(b"true").expect("true");
        let t_false = tb.add_normal_token(b"false").expect("false");
        let t_close = tb.add_normal_token(b"}").expect("close");
        let t_eos = tb.add_special_token("<|eos|>").expect("eos");
        tb.eos_ids(&[t_eos]);
        let trie = Arc::new(tb.build().expect("trie"));

        let lark = r#"
            %llguidance {}
            start: "{\"ok\":" BOOL "}"
            BOOL: "true" | "false"
        "#;
        let cfg = Arc::new(
            compile_lark(lark, &trie, &LarkOptions::default(), Limits::default()).expect("compile"),
        );
        let mut masker = CfgMasker::new(cfg, Arc::clone(&trie), Limits::default()).expect("masker");

        let ff1 = masker.fast_forward_tokens(8).expect("ff1");
        assert_eq!(ff1, vec![t_prefix]);

        let mut mask = TokenMask::new(trie.vocab_size());
        masker.compute_mask(&mut mask).expect("mask");
        assert_eq!(
            mask.iter_allowed().collect::<Vec<_>>(),
            vec![t_true, t_false]
        );

        assert!(masker.advance_token(t_true).expect("true"));
        let ff2 = masker.fast_forward_tokens(8).expect("ff2");
        assert_eq!(ff2, vec![t_close]);
        assert!(masker.is_accepting());
        assert!(masker.advance_token(t_eos).expect("eos"));
        assert!(masker.is_stopped());
    }

    #[test]
    fn compile_errors_cover_missing_rules_specials_json_regex_and_budgets() {
        let (trie, _) = byte_trie_with_specials(&["<ok>"]);
        let normal_id = 65u32; // 'A'

        let missing_start = compile_lark(
            "other: \"a\"",
            &trie,
            &LarkOptions::default(),
            Limits::default(),
        )
        .expect_err("missing start");
        assert!(matches!(missing_start, Error::InvalidLark { .. }));

        let custom_start = compile_lark(
            "entry: \"a\"",
            &trie,
            &LarkOptions::new().with_start_rule("entry"),
            Limits::default(),
        )
        .expect("custom start rule works");
        assert_eq!(custom_start.rule_name(custom_start.start()), Some("entry"));

        let undef_rule = compile_lark(
            "start: missing",
            &trie,
            &LarkOptions::default(),
            Limits::default(),
        )
        .expect_err("undefined rule");
        assert!(matches!(undef_rule, Error::InvalidLark { .. }));

        let bad_special = compile_lark(
            "start: <nope>",
            &trie,
            &LarkOptions::default(),
            Limits::default(),
        )
        .expect_err("unknown special");
        assert!(matches!(bad_special, Error::InvalidLark { .. }));

        let bad_special_id_oob = compile_lark(
            "start: <[999999]>",
            &trie,
            &LarkOptions::default(),
            Limits::default(),
        )
        .expect_err("oob special id");
        assert!(matches!(bad_special_id_oob, Error::InvalidLark { .. }));

        let bad_special_id_normal = compile_lark(
            &format!("start: <[{normal_id}]>"),
            &trie,
            &LarkOptions::default(),
            Limits::default(),
        )
        .expect_err("normal token id rejected as special");
        assert!(matches!(bad_special_id_normal, Error::InvalidLark { .. }));

        let inline_json_cfg = Arc::new(
            compile_lark(
                r#"start: %json {"type":"object","properties":{"n":{"type":"integer"}},"required":["n"],"additionalProperties":false}"#,
                &trie,
                &LarkOptions::default(),
                Limits::default(),
            )
            .expect("inline %json compiles out of the box"),
        );
        let (_, eos) = byte_trie_with_specials(&["<ok>"]);
        let mut json_masker =
            CfgMasker::new(inline_json_cfg, Arc::clone(&trie), Limits::default()).expect("masker");
        assert!(accepts_sequence(
            &mut json_masker,
            &encode_bytes_only(br#"{"n": 42}"#),
            eos
        ));
        assert!(!accepts_sequence(
            &mut json_masker,
            &encode_bytes_only(br#"{"n": "nope"}"#),
            eos
        ));

        let bad_inline_json = compile_lark(
            "start: %json {\"type\":\"bogus\"}",
            &trie,
            &LarkOptions::default(),
            Limits::default(),
        )
        .expect_err("invalid inline %json schema fails");
        assert!(matches!(bad_inline_json, Error::InvalidSchema { .. }));

        let bad_regex = compile_lark(
            "start: /(unclosed/",
            &trie,
            &LarkOptions::default(),
            Limits::default(),
        )
        .expect_err("bad regex");
        assert!(matches!(bad_regex, Error::InvalidRegex { .. }));

        let tight_fuel = Limits::default().with_max_compile_fuel(8);
        let fuel_err = compile_lark(
            "start: \"abcdefghij\" \"klmnop\"",
            &trie,
            &LarkOptions::default(),
            tight_fuel,
        )
        .expect_err("tight fuel");
        assert!(matches!(
            fuel_err,
            Error::BudgetExceeded {
                budget: "max_compile_fuel",
                limit: 8
            }
        ));

        let huge_repeat = compile_lark(
            "start: \"a\"{1000000000}",
            &trie,
            &LarkOptions::default(),
            Limits::default(),
        )
        .expect_err("huge repeat must hit fuel before allocating");
        assert!(matches!(
            huge_repeat,
            Error::BudgetExceeded {
                budget: "max_compile_fuel",
                ..
            }
        ));

        let cycle = compile_lark(
            "start: loop\nloop: loop",
            &trie,
            &LarkOptions::default(),
            Limits::default(),
        )
        .expect("unproductive cycle compiles without infinite loop");
        assert!(!cycle.is_rule_productive(cycle.start()));
    }

    #[test]
    fn quantifiers_multiple_ignores_and_mask_soundness_hold_on_padded_bpe_vocab() {
        let mut tb = TokenTrieBuilder::new();
        let t_ab = tb.add_normal_token(b"ab").expect("ab");
        let t_a = tb.add_normal_token(b"a").expect("a");
        let t_b = tb.add_normal_token(b"b").expect("b");
        let t_sp = tb.add_normal_token(b" ").expect("sp");
        let t_cmt = tb.add_normal_token(b"//c\n").expect("comment");
        let t_empty = tb.add_normal_token(b"").expect("empty");
        let t_call = tb.add_special_token("<call>").expect("call");
        let t_eos = tb.add_special_token("<eos>").expect("eos");
        tb.pad_to_vocab_size(12);
        tb.eos_ids(&[t_eos]);
        let trie = Arc::new(tb.build().expect("trie"));

        let lark = r#"
            start: <call> ("a" "b"){1,2}
            %ignore / +/
            %ignore /\/\/[^\n]*\n/
        "#;
        let cfg = Arc::new(
            compile_lark(lark, &trie, &LarkOptions::default(), Limits::default()).expect("compile"),
        );
        let mut masker = CfgMasker::new(cfg, Arc::clone(&trie), Limits::default()).expect("masker");

        let assert_sound = |m: &CfgMasker| {
            let mut mask = TokenMask::new(m.trie().vocab_size());
            m.compute_mask(&mut mask).expect("compute_mask");
            for raw in 0..m.trie().vocab_size() {
                let id = raw as TokenId;
                let mut probe = m.clone();
                let accepted = probe.advance_token(id).expect("advance");
                assert_eq!(mask.is_allowed(id), accepted, "token {id}");
            }
            let mut logits = vec![1.0f32; m.trie().vocab_size() + 4];
            mask.apply_logits(&mut logits);
            for (idx, &val) in logits.iter().enumerate() {
                if idx < m.trie().vocab_size() && mask.is_allowed(idx as TokenId) {
                    assert!(val.is_finite());
                } else {
                    assert_eq!(val, f32::NEG_INFINITY);
                }
            }
        };

        assert_sound(&masker);
        assert!(masker.advance_token(t_call).expect("call"));
        assert_sound(&masker);
        assert!(masker.advance_token(t_cmt).expect("ignored comment"));
        assert_sound(&masker);
        assert!(masker.advance_token(t_a).expect("a"));
        assert!(masker.advance_token(t_sp).expect("space"));
        assert!(masker.advance_token(t_b).expect("b"));
        assert!(masker.advance_token(t_ab).expect("second ab"));
        assert!(masker.advance_token(t_empty).expect("empty token"));
        assert!(masker.is_accepting());
        assert_sound(&masker);
        assert!(masker.advance_token(t_eos).expect("eos"));
        assert!(masker.is_stopped());
        assert_sound(&masker);
    }

    #[test]
    fn json_hook_receives_decreasing_remaining_compile_fuel() {
        let (trie, _) = byte_trie_with_specials(&[]);
        let lark = r#"
            start: a b
            a: %json {"type": "string"}
            b: %json {"type": "number"}
        "#;

        let mut observed_fuels = Vec::new();
        let limits = Limits::default().with_max_compile_fuel(500);
        compile_lark_with_json_hook(
            lark,
            &trie,
            &LarkOptions::default(),
            limits,
            |_raw, b, rem| {
                observed_fuels.push(rem.max_compile_fuel);
                let r = b.add_rule("j")?;
                let t = b.add_literal(b"1234567890")?;
                b.add_production(r, [Symbol::Terminal(t)])?;
                Ok(r)
            },
        )
        .expect("compile within 500 fuel");

        assert_eq!(observed_fuels.len(), 2);
        assert!(
            observed_fuels[1] < observed_fuels[0],
            "second hook should see reduced remaining fuel: {observed_fuels:?}"
        );
    }
}
