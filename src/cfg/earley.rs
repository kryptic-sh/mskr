//! Iterative byte-level Earley parser with Aycock–Horspool nullability and Leo
//! right-recursion optimization.
//!
//! Operates directly on byte steps (plus atomic [`TokenId`] special-token steps) so a single
//! BPE token can smoothly cross multiple CFG terminal boundaries and ambiguous lexeme splits.

use std::collections::HashMap;
use std::collections::HashSet;
use std::sync::Arc;

use crate::Error;
use crate::Limits;
use crate::Result;
use crate::TokenId;
use crate::cfg::grammar::Cfg;
use crate::cfg::grammar::ProductionId;
use crate::cfg::grammar::RuleId;
use crate::cfg::grammar::Symbol;
use crate::cfg::grammar::TerminalId;
use crate::regex::DfaStateId;
use crate::regex::LiveBytes;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct EarleyItem {
    prod: ProductionId,
    dot: u32,
    origin: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct TerminalItem {
    terminal: TerminalId,
    state: DfaStateId,
    origin: u32,
}

/// Fuel counter metering work units within a single step or mask computation.
#[derive(Debug, Clone, Copy)]
pub(super) struct Fuel {
    used: usize,
    limit: usize,
}

impl Fuel {
    pub(super) const fn new(limit: usize) -> Self {
        Self { used: 0, limit }
    }

    pub(super) fn consume(&mut self, units: usize) -> Result<()> {
        self.used = self.used.saturating_add(units);
        if self.used > self.limit {
            return Err(Error::budget_exceeded("max_step_fuel", self.limit));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Default)]
pub(super) struct Column {
    item_set: HashSet<EarleyItem>,
    waiting_nonterminal: HashMap<RuleId, Vec<EarleyItem>>,
    waiting_terminal: HashMap<TerminalId, Vec<EarleyItem>>,
    waiting_special: HashMap<TokenId, Vec<EarleyItem>>,
    term_set: HashSet<TerminalItem>,
    active_terminals: Vec<TerminalItem>,
    expected_specials: Vec<TokenId>,
    leo: HashMap<RuleId, EarleyItem>,
    is_accepting: bool,
}

impl Column {
    fn insert_item(&mut self, cfg: &Cfg, item: EarleyItem, work: &mut Vec<EarleyItem>) -> bool {
        if !self.item_set.insert(item) {
            return false;
        }
        let rhs = cfg.production(item.prod).rhs();
        if let Some(&sym) = rhs.get(item.dot as usize) {
            match sym {
                Symbol::NonTerminal(rule) => {
                    self.waiting_nonterminal.entry(rule).or_default().push(item);
                }
                Symbol::Terminal(term) => {
                    self.waiting_terminal.entry(term).or_default().push(item);
                }
                Symbol::SpecialToken(tok) => {
                    self.waiting_special.entry(tok).or_default().push(item);
                }
            }
        }
        work.push(item);
        true
    }

    fn insert_terminal(&mut self, item: TerminalItem) {
        if self.term_set.insert(item) {
            self.active_terminals.push(item);
        }
    }

    fn waiting_nonterminal(&self, rule: RuleId) -> &[EarleyItem] {
        self.waiting_nonterminal
            .get(&rule)
            .map_or(&[], Vec::as_slice)
    }

    fn waiting_terminal(&self, term: TerminalId) -> &[EarleyItem] {
        self.waiting_terminal.get(&term).map_or(&[], Vec::as_slice)
    }

    fn waiting_special(&self, token: TokenId) -> &[EarleyItem] {
        self.waiting_special.get(&token).map_or(&[], Vec::as_slice)
    }

    pub(super) fn is_accepting(&self) -> bool {
        self.is_accepting
    }

    pub(super) fn has_active_terminals(&self) -> bool {
        !self.active_terminals.is_empty()
    }

    pub(super) fn expected_specials(&self) -> &[TokenId] {
        &self.expected_specials
    }

    pub(super) fn is_dead(&self) -> bool {
        !self.is_accepting && self.active_terminals.is_empty() && self.expected_specials.is_empty()
    }

    /// Returns the uniquely forced next byte if all active terminals agree on a single live
    /// byte, or `None` if zero or multiple bytes are live.
    fn unique_live_byte(&self, cfg: &Cfg) -> Option<u8> {
        let mut unique: Option<u8> = None;
        for t_item in &self.active_terminals {
            match cfg.terminal(t_item.terminal).live_bytes(t_item.state) {
                LiveBytes::None => {}
                LiveBytes::Multiple => return None,
                LiveBytes::Single(b) => match unique {
                    None => unique = Some(b),
                    Some(prev) if prev == b => {}
                    Some(_) => return None,
                },
            }
        }
        unique
    }
}

/// Read-only view over a chart split between committed `base` columns and speculative `extra`
/// columns.
struct ChartView<'a> {
    base: &'a [Column],
    extra: &'a [Column],
}

impl<'a> ChartView<'a> {
    fn len(&self) -> usize {
        self.base.len() + self.extra.len()
    }

    fn get(&self, idx: usize) -> &'a Column {
        if idx < self.base.len() {
            &self.base[idx]
        } else {
            &self.extra[idx - self.base.len()]
        }
    }

    fn last(&self) -> &'a Column {
        if let Some(col) = self.extra.last() {
            col
        } else {
            &self.base[self.base.len() - 1]
        }
    }
}

fn run_closure(
    cfg: &Cfg,
    prior: &ChartView<'_>,
    col_idx: usize,
    col: &mut Column,
    work: &mut Vec<EarleyItem>,
    fuel: &mut Fuel,
) -> Result<()> {
    let col_idx_u32 =
        u32::try_from(col_idx).map_err(|_| Error::budget_exceeded("max_step_fuel", fuel.limit))?;
    let mut predicted: HashSet<RuleId> = HashSet::new();

    while let Some(item) = work.pop() {
        let prod = cfg.production(item.prod);
        let rhs = prod.rhs();
        let dot = item.dot as usize;

        if dot == rhs.len() {
            let lhs = prod.lhs();
            if item.origin == 0 && lhs == cfg.start() {
                col.is_accepting = true;
            }
            if (item.origin as usize) < col_idx {
                let orig_col = prior.get(item.origin as usize);
                if let Some(&leo_item) = orig_col.leo.get(&lhs) {
                    fuel.consume(1)?;
                    col.insert_item(cfg, leo_item, work);
                } else {
                    for &w in orig_col.waiting_nonterminal(lhs) {
                        fuel.consume(1)?;
                        col.insert_item(
                            cfg,
                            EarleyItem {
                                prod: w.prod,
                                dot: w.dot + 1,
                                origin: w.origin,
                            },
                            work,
                        );
                    }
                }
            }
            continue;
        }

        match rhs[dot] {
            Symbol::NonTerminal(rule) => {
                // Aycock–Horspool nullable advancement avoids ε-completion loops.
                if cfg.is_rule_nullable(rule) {
                    fuel.consume(1)?;
                    col.insert_item(
                        cfg,
                        EarleyItem {
                            prod: item.prod,
                            dot: item.dot + 1,
                            origin: item.origin,
                        },
                        work,
                    );
                }
                if predicted.insert(rule) {
                    for &prod_id in cfg.rule_productions(rule) {
                        fuel.consume(1)?;
                        col.insert_item(
                            cfg,
                            EarleyItem {
                                prod: prod_id,
                                dot: 0,
                                origin: col_idx_u32,
                            },
                            work,
                        );
                    }
                }
            }
            Symbol::Terminal(term) => {
                let dfa = cfg.terminal(term);
                if dfa.is_accepting(dfa.start()) {
                    fuel.consume(1)?;
                    col.insert_item(
                        cfg,
                        EarleyItem {
                            prod: item.prod,
                            dot: item.dot + 1,
                            origin: item.origin,
                        },
                        work,
                    );
                }
                if dfa.live_bytes(dfa.start()) != LiveBytes::None {
                    col.insert_terminal(TerminalItem {
                        terminal: term,
                        state: dfa.start(),
                        origin: col_idx_u32,
                    });
                }
            }
            Symbol::SpecialToken(_) => {}
        }
    }

    // Collect sorted, deduplicated special tokens expected at this column.
    if !col.waiting_special.is_empty() {
        col.expected_specials
            .extend(col.waiting_special.keys().copied());
        col.expected_specials.sort_unstable();
    }

    // Finalize Leo right-recursion shortcuts for deterministic penultimate items.
    for (&rule, waiters) in &col.waiting_nonterminal {
        if waiters.len() != 1 {
            continue;
        }
        let w = waiters[0];
        let rhs_len = cfg.production(w.prod).rhs().len();
        if (w.dot as usize) + 1 == rhs_len && (w.origin as usize) < col_idx {
            let lhs = cfg.production(w.prod).lhs();
            let orig_col = prior.get(w.origin as usize);
            let target = orig_col.leo.get(&lhs).copied().unwrap_or(EarleyItem {
                prod: w.prod,
                dot: w.dot + 1,
                origin: w.origin,
            });
            col.leo.insert(rule, target);
        }
    }

    Ok(())
}

fn build_initial_column(cfg: &Cfg, fuel: &mut Fuel) -> Result<Column> {
    let mut col = Column::default();
    let mut work = Vec::new();
    for &prod_id in cfg.rule_productions(cfg.start()) {
        fuel.consume(1)?;
        col.insert_item(
            cfg,
            EarleyItem {
                prod: prod_id,
                dot: 0,
                origin: 0,
            },
            &mut work,
        );
    }
    let empty_view = ChartView {
        base: &[],
        extra: &[],
    };
    run_closure(cfg, &empty_view, 0, &mut col, &mut work, fuel)?;
    Ok(col)
}

fn step_byte_column(cfg: &Cfg, prior: &ChartView<'_>, byte: u8, fuel: &mut Fuel) -> Result<Column> {
    let prev = prior.last();
    let col_idx = prior.len();
    let mut col = Column::default();
    let mut work = Vec::new();

    for t_item in &prev.active_terminals {
        fuel.consume(1)?;
        let dfa = cfg.terminal(t_item.terminal);
        let next_state = dfa.step(t_item.state, byte);
        if dfa.is_dead(next_state) {
            continue;
        }
        if dfa.live_bytes(next_state) != LiveBytes::None {
            col.insert_terminal(TerminalItem {
                terminal: t_item.terminal,
                state: next_state,
                origin: t_item.origin,
            });
        }
        if dfa.is_accepting(next_state) {
            let orig_col = prior.get(t_item.origin as usize);
            for &w in orig_col.waiting_terminal(t_item.terminal) {
                fuel.consume(1)?;
                col.insert_item(
                    cfg,
                    EarleyItem {
                        prod: w.prod,
                        dot: w.dot + 1,
                        origin: w.origin,
                    },
                    &mut work,
                );
            }
        }
    }

    if !work.is_empty() {
        run_closure(cfg, prior, col_idx, &mut col, &mut work, fuel)?;
    }

    Ok(col)
}

fn step_special_column(
    cfg: &Cfg,
    prior: &ChartView<'_>,
    token: TokenId,
    fuel: &mut Fuel,
) -> Result<Column> {
    let prev = prior.last();
    let col_idx = prior.len();
    let mut col = Column::default();
    let mut work = Vec::new();

    for &w in prev.waiting_special(token) {
        fuel.consume(1)?;
        col.insert_item(
            cfg,
            EarleyItem {
                prod: w.prod,
                dot: w.dot + 1,
                origin: w.origin,
            },
            &mut work,
        );
    }

    if !work.is_empty() {
        run_closure(cfg, prior, col_idx, &mut col, &mut work, fuel)?;
    }

    Ok(col)
}

/// Speculative chart overlay sharing an immutable committed prefix of Earley columns.
///
/// Used by [`crate::cfg::CfgMasker`] during `TokenTrie::walk_dfs` and by
/// [`EarleyParser::forced_bytes`] to explore byte extensions without cloning committed history.
pub(super) struct SpeculativeChart<'a> {
    cfg: &'a Cfg,
    base: &'a [Column],
    extra: Vec<Column>,
}

impl<'a> SpeculativeChart<'a> {
    pub(super) fn new(cfg: &'a Cfg, base: &'a [Column]) -> Self {
        Self {
            cfg,
            base,
            extra: Vec::new(),
        }
    }

    pub(super) fn truncate_extra(&mut self, len: usize) {
        self.extra.truncate(len);
    }

    pub(super) fn current(&self) -> &Column {
        if let Some(col) = self.extra.last() {
            col
        } else {
            &self.base[self.base.len() - 1]
        }
    }

    pub(super) fn push_byte(&mut self, byte: u8, fuel: &mut Fuel) -> Result<bool> {
        let view = ChartView {
            base: self.base,
            extra: &self.extra,
        };
        let next = step_byte_column(self.cfg, &view, byte, fuel)?;
        if next.is_dead() {
            return Ok(false);
        }
        self.extra.push(next);
        Ok(true)
    }
}

/// Iterative byte-level Earley parser with Leo right-recursion optimization.
#[derive(Debug, Clone)]
pub struct EarleyParser {
    cfg: Arc<Cfg>,
    limits: Limits,
    chart: Vec<Column>,
}

impl EarleyParser {
    /// Creates a new [`EarleyParser`] positioned at the start of `cfg`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BudgetExceeded`] if building the initial Earley column exceeds
    /// `limits.max_step_fuel`.
    pub fn new(cfg: Arc<Cfg>, limits: Limits) -> Result<Self> {
        let mut fuel = Fuel::new(limits.max_step_fuel);
        let initial = build_initial_column(&cfg, &mut fuel)?;
        Ok(Self {
            cfg,
            limits,
            chart: vec![initial],
        })
    }

    /// Returns the underlying compiled [`Cfg`].
    #[must_use]
    pub fn cfg(&self) -> &Cfg {
        &self.cfg
    }

    /// Returns the configured [`Limits`].
    #[must_use]
    pub const fn limits(&self) -> Limits {
        self.limits
    }

    /// Returns the number of input steps (bytes and special tokens) consumed so far.
    #[must_use]
    pub fn position(&self) -> usize {
        self.chart.len().saturating_sub(1)
    }

    /// Returns `true` if the start rule has a completed derivation spanning `0..position`.
    #[must_use]
    pub fn is_accepting(&self) -> bool {
        self.current().is_accepting()
    }

    /// Returns `true` if no completion, byte continuation, or special token is possible.
    #[must_use]
    pub fn is_dead(&self) -> bool {
        self.current().is_dead()
    }

    /// Returns `true` if at least one byte-level terminal can accept a next byte.
    #[must_use]
    pub fn has_active_terminals(&self) -> bool {
        self.current().has_active_terminals()
    }

    /// Returns the sorted, deduplicated special token IDs expected at the current position.
    #[must_use]
    pub fn expected_specials(&self) -> &[TokenId] {
        self.current().expected_specials()
    }

    /// Returns `true` if `token` is expected as a [`Symbol::SpecialToken`] at the current
    /// position.
    #[must_use]
    pub fn expects_special(&self, token: TokenId) -> bool {
        self.current()
            .expected_specials()
            .binary_search(&token)
            .is_ok()
    }

    /// Resets the parser back to position `0` (retaining the precomputed initial column).
    pub fn reset(&mut self) {
        self.chart.truncate(1);
    }

    /// Advances the parser by a single byte `byte`.
    ///
    /// Returns `Ok(true)` if the resulting state is non-dead, `Ok(false)` if `byte` leads to a
    /// dead state (leaving the parser unchanged), or [`Error::BudgetExceeded`] if stepping
    /// exceeds `limits.max_step_fuel`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BudgetExceeded`] if `limits.max_step_fuel` is exhausted.
    pub fn advance_byte(&mut self, byte: u8) -> Result<bool> {
        if self.is_dead() {
            return Ok(false);
        }
        let mut fuel = Fuel::new(self.limits.max_step_fuel);
        let view = ChartView {
            base: &self.chart,
            extra: &[],
        };
        let next = step_byte_column(&self.cfg, &view, byte, &mut fuel)?;
        if next.is_dead() {
            return Ok(false);
        }
        self.chart.push(next);
        Ok(true)
    }

    /// Atomically advances the parser across all bytes in `bytes`.
    ///
    /// If any byte transitions to a dead state or exhausts `limits.max_step_fuel`, the parser
    /// is rolled back to its exact state before the call.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BudgetExceeded`] if `limits.max_step_fuel` is exhausted.
    pub fn advance_bytes(&mut self, bytes: &[u8]) -> Result<bool> {
        if self.is_dead() {
            return Ok(false);
        }
        if bytes.is_empty() {
            return Ok(true);
        }
        let saved_len = self.chart.len();
        let mut fuel = Fuel::new(self.limits.max_step_fuel);
        for &byte in bytes {
            let view = ChartView {
                base: &self.chart,
                extra: &[],
            };
            let next = match step_byte_column(&self.cfg, &view, byte, &mut fuel) {
                Ok(col) => col,
                Err(err) => {
                    self.chart.truncate(saved_len);
                    return Err(err);
                }
            };
            if next.is_dead() {
                self.chart.truncate(saved_len);
                return Ok(false);
            }
            self.chart.push(next);
        }
        Ok(true)
    }

    /// Advances the parser by an atomic special token `token`.
    ///
    /// Returns `Ok(true)` if `token` is expected and transitions to a non-dead state, `Ok(false)`
    /// otherwise (leaving the parser unchanged).
    ///
    /// # Errors
    ///
    /// Returns [`Error::BudgetExceeded`] if `limits.max_step_fuel` is exhausted.
    pub fn advance_special(&mut self, token: TokenId) -> Result<bool> {
        if self.is_dead() || !self.expects_special(token) {
            return Ok(false);
        }
        let mut fuel = Fuel::new(self.limits.max_step_fuel);
        let view = ChartView {
            base: &self.chart,
            extra: &[],
        };
        let next = step_special_column(&self.cfg, &view, token, &mut fuel)?;
        if next.is_dead() {
            return Ok(false);
        }
        self.chart.push(next);
        Ok(true)
    }

    /// Extracts up to `max_len` deterministically forced bytes from the current parser state.
    ///
    /// Stops as soon as the state is accepting (EOS is also valid), expects any special token,
    /// has zero or multiple valid next bytes, or reaches `max_len`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BudgetExceeded`] if speculative stepping exceeds `limits.max_step_fuel`.
    pub fn forced_bytes(&self, max_len: usize) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        if max_len == 0 || self.is_dead() {
            return Ok(out);
        }
        let mut fuel = Fuel::new(self.limits.max_step_fuel);
        let mut spec = self.speculative();
        while out.len() < max_len {
            let col = spec.current();
            if col.is_dead() || col.is_accepting() || !col.expected_specials().is_empty() {
                break;
            }
            let Some(byte) = col.unique_live_byte(&self.cfg) else {
                break;
            };
            if !spec.push_byte(byte, &mut fuel)? {
                break;
            }
            out.push(byte);
        }
        Ok(out)
    }

    pub(super) fn speculative(&self) -> SpeculativeChart<'_> {
        SpeculativeChart::new(&self.cfg, &self.chart)
    }

    fn current(&self) -> &Column {
        &self.chart[self.chart.len() - 1]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cfg::grammar::CfgBuilder;
    use crate::regex::RegexOptions;

    #[test]
    fn nullable_and_left_recursive_grammars_parse_cleanly() {
        // A -> ε | "a" A
        let mut b = CfgBuilder::new(Limits::default());
        let a = b.add_rule("A").expect("A");
        let t_a = b.add_literal(b"a").expect("a");
        b.add_production(a, []).expect("eps");
        b.add_production(a, [Symbol::Terminal(t_a), Symbol::NonTerminal(a)])
            .expect("a A");
        b.set_start(a);
        let cfg = Arc::new(b.build().expect("cfg"));

        let mut parser = EarleyParser::new(cfg, Limits::default()).expect("parser");
        assert!(parser.is_accepting());
        assert!(parser.advance_bytes(b"aaaaa").expect("aaaaa"));
        assert!(parser.is_accepting());
        assert!(!parser.advance_bytes(b"b").expect("b rejected"));
        assert!(parser.is_accepting());

        // Left-recursive: L -> "x" | L "," "x"
        let mut lb = CfgBuilder::new(Limits::default());
        let l = lb.add_rule("L").expect("L");
        let t_x = lb.add_literal(b"x").expect("x");
        let t_comma = lb.add_literal(b",").expect(",");
        lb.add_production(l, [Symbol::Terminal(t_x)]).expect("x");
        lb.add_production(
            l,
            [
                Symbol::NonTerminal(l),
                Symbol::Terminal(t_comma),
                Symbol::Terminal(t_x),
            ],
        )
        .expect("L , x");
        lb.set_start(l);
        let lcfg = Arc::new(lb.build().expect("lcfg"));

        let mut lp = EarleyParser::new(lcfg, Limits::default()).expect("lp");
        assert!(!lp.is_accepting());
        assert!(lp.advance_bytes(b"x,x,x,x").expect("x,x,x,x"));
        assert!(lp.is_accepting());
        assert!(lp.advance_bytes(b",").expect("trailing comma alive"));
        assert!(!lp.is_accepting());
        assert!(lp.advance_bytes(b"x").expect("final x"));
        assert!(lp.is_accepting());
    }

    #[test]
    fn right_recursive_list_stays_linear_with_leo_optimization() {
        // R -> "x" | "x" "," R
        let mut b = CfgBuilder::new(Limits::default());
        let r = b.add_rule("R").expect("R");
        let t_x = b.add_literal(b"x").expect("x");
        let t_comma = b.add_literal(b",").expect(",");
        b.add_production(r, [Symbol::Terminal(t_x)]).expect("x");
        b.add_production(
            r,
            [
                Symbol::Terminal(t_x),
                Symbol::Terminal(t_comma),
                Symbol::NonTerminal(r),
            ],
        )
        .expect("x , R");
        b.set_start(r);
        let cfg = Arc::new(b.build().expect("cfg"));

        // Tight per-step fuel (200 units per byte) would blow up on 600 items without Leo
        // (O(n) completions on the final "x" would require > 600 fuel units).
        let tight = Limits::default().with_max_step_fuel(200);
        let mut parser = EarleyParser::new(cfg, tight).expect("parser");
        for i in 0..600 {
            if i > 0 {
                assert!(parser.advance_byte(b',').expect("comma"));
                assert!(!parser.is_accepting());
            }
            assert!(parser.advance_byte(b'x').expect("x"));
            assert!(parser.is_accepting());
        }
    }

    #[test]
    fn ambiguous_terminal_boundary_explores_both_splits() {
        // S -> /a+/ /a+b/
        let mut b = CfgBuilder::new(Limits::default());
        let s = b.add_rule("S").expect("S");
        let t1 = b.add_regex("a+", RegexOptions::default()).expect("a+");
        let t2 = b.add_regex("a+b", RegexOptions::default()).expect("a+b");
        b.add_production(s, [Symbol::Terminal(t1), Symbol::Terminal(t2)])
            .expect("S -> a+ a+b");
        b.set_start(s);
        let cfg = Arc::new(b.build().expect("cfg"));

        let mut parser = EarleyParser::new(cfg, Limits::default()).expect("parser");
        assert!(parser.advance_bytes(b"aa").expect("aa"));
        assert!(!parser.is_accepting());
        assert!(parser.advance_bytes(b"ab").expect("ab"));
        assert!(parser.is_accepting());
    }

    #[test]
    fn step_fuel_budget_exceeded_rolls_back_parser_cleanly() {
        let mut b = CfgBuilder::new(Limits::default());
        let s = b.add_rule("S").expect("S");
        let t = b.add_literal(b"abcdef").expect("abcdef");
        b.add_production(s, [Symbol::Terminal(t)]).expect("S -> t");
        b.set_start(s);
        let cfg = Arc::new(b.build().expect("cfg"));

        let tiny = Limits::default().with_max_step_fuel(5);
        let mut parser = EarleyParser::new(cfg, tiny).expect("init");
        let err = parser
            .advance_bytes(b"abcdef")
            .expect_err("should exceed tiny step fuel");
        assert!(matches!(
            err,
            Error::BudgetExceeded {
                budget: "max_step_fuel",
                limit: 5
            }
        ));
        assert_eq!(parser.position(), 0);
    }
}
