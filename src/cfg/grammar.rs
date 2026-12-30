//! Context-free grammar (CFG) intermediate representation and builder.
//!
//! Represents grammars with nonterminal rules, byte-level [`ByteDfa`] terminals, and atomic
//! special tokens ([`TokenId`]), precomputing Aycock–Horspool nullability and productivity
//! fixed points under [`Limits::max_compile_fuel`].

use crate::Error;
use crate::Limits;
use crate::Result;
use crate::TokenId;
use crate::TokenTrie;
use crate::regex::ByteDfa;
use crate::regex::RegexOptions;

/// Identifier of a nonterminal rule inside a [`Cfg`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct RuleId(u32);

impl RuleId {
    /// Returns the raw numeric rule identifier.
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self.0
    }

    /// Returns the rule index as `usize`.
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }
}

/// Identifier of a byte-level terminal inside a [`Cfg`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TerminalId(u32);

impl TerminalId {
    /// Returns the raw numeric terminal identifier.
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self.0
    }

    /// Returns the terminal index as `usize`.
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }
}

/// Identifier of a production inside a [`Cfg`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ProductionId(u32);

impl ProductionId {
    /// Returns the raw numeric production identifier.
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self.0
    }

    /// Returns the production index as `usize`.
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }
}

/// Grammar symbol appearing on the right-hand side of a [`Production`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Symbol {
    /// Reference to a nonterminal grammar rule.
    NonTerminal(RuleId),
    /// Reference to a byte-level terminal backed by a [`ByteDfa`].
    Terminal(TerminalId),
    /// Reference to an atomic special or control token by vocabulary [`TokenId`].
    SpecialToken(TokenId),
}

/// Single CFG production `lhs -> rhs[0] rhs[1] ...`.
///
/// An empty `rhs` represents an epsilon (ε) production.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Production {
    lhs: RuleId,
    rhs: Vec<Symbol>,
}

impl Production {
    /// Returns the left-hand side nonterminal [`RuleId`].
    #[must_use]
    pub const fn lhs(&self) -> RuleId {
        self.lhs
    }

    /// Returns the right-hand side symbol sequence.
    #[must_use]
    pub fn rhs(&self) -> &[Symbol] {
        &self.rhs
    }
}

#[derive(Debug, Clone)]
struct RuleInfo {
    name: String,
    productions: Vec<ProductionId>,
    nullable: bool,
    productive: bool,
}

/// Immutable, `Send + Sync` compiled context-free grammar.
///
/// Stores nonterminal rules, productions, byte-level [`ByteDfa`] terminals, and precomputed
/// Aycock–Horspool nullability and productivity flags. Unproductive productions are filtered
/// out of each rule's active production list so Earley parsing only explores derivations that
/// can reach a finite completion.
#[derive(Debug, Clone)]
pub struct Cfg {
    rules: Vec<RuleInfo>,
    productions: Vec<Production>,
    terminals: Vec<ByteDfa>,
    start: RuleId,
}

impl Cfg {
    /// Returns a [`CfgBuilder`] enforcing `limits`.
    #[must_use]
    pub fn builder(limits: Limits) -> CfgBuilder {
        CfgBuilder::new(limits)
    }

    /// Returns the grammar's start [`RuleId`].
    #[must_use]
    pub const fn start(&self) -> RuleId {
        self.start
    }

    /// Returns the number of rules in the grammar.
    #[must_use]
    pub fn rule_count(&self) -> usize {
        self.rules.len()
    }

    /// Returns the number of byte-level terminals in the grammar.
    #[must_use]
    pub fn terminal_count(&self) -> usize {
        self.terminals.len()
    }

    /// Returns the total number of productions stored in the grammar.
    #[must_use]
    pub fn production_count(&self) -> usize {
        self.productions.len()
    }

    /// Returns the human-readable name of `rule`, if in range.
    #[must_use]
    pub fn rule_name(&self, rule: RuleId) -> Option<&str> {
        self.rules
            .get(rule.as_usize())
            .map(|info| info.name.as_str())
    }

    /// Returns the productive [`ProductionId`]s for `rule`.
    #[must_use]
    pub fn rule_productions(&self, rule: RuleId) -> &[ProductionId] {
        self.rules
            .get(rule.as_usize())
            .map_or(&[], |info| info.productions.as_slice())
    }

    /// Returns `true` if `rule` can derive the empty string (ε).
    #[must_use]
    pub fn is_rule_nullable(&self, rule: RuleId) -> bool {
        self.rules
            .get(rule.as_usize())
            .is_some_and(|info| info.nullable)
    }

    /// Returns `true` if `rule` can derive at least one finite string.
    #[must_use]
    pub fn is_rule_productive(&self, rule: RuleId) -> bool {
        self.rules
            .get(rule.as_usize())
            .is_some_and(|info| info.productive)
    }

    /// Returns `true` if `symbol` can match the empty string (ε).
    #[must_use]
    pub fn is_symbol_nullable(&self, symbol: Symbol) -> bool {
        match symbol {
            Symbol::NonTerminal(rule) => self.is_rule_nullable(rule),
            Symbol::Terminal(term) => self
                .terminals
                .get(term.as_usize())
                .is_some_and(|dfa| dfa.is_accepting(dfa.start())),
            Symbol::SpecialToken(_) => false,
        }
    }

    /// Returns the [`Production`] for `id`.
    ///
    /// # Panics
    ///
    /// Panics if `id` is not a valid [`ProductionId`] belonging to this [`Cfg`].
    #[must_use]
    pub fn production(&self, id: ProductionId) -> &Production {
        &self.productions[id.as_usize()]
    }

    /// Returns the [`ByteDfa`] backing `id`.
    ///
    /// # Panics
    ///
    /// Panics if `id` is not a valid [`TerminalId`] belonging to this [`Cfg`].
    #[must_use]
    pub fn terminal(&self, id: TerminalId) -> &ByteDfa {
        &self.terminals[id.as_usize()]
    }
}

/// Incremental builder for [`Cfg`].
#[derive(Debug, Clone)]
pub struct CfgBuilder {
    limits: Limits,
    fuel_used: usize,
    rule_names: Vec<String>,
    productions: Vec<Production>,
    terminals: Vec<ByteDfa>,
    start: Option<RuleId>,
}

impl Default for CfgBuilder {
    fn default() -> Self {
        Self::new(Limits::default())
    }
}

impl CfgBuilder {
    /// Creates an empty [`CfgBuilder`] enforcing `limits`.
    #[must_use]
    pub const fn new(limits: Limits) -> Self {
        Self {
            limits,
            fuel_used: 0,
            rule_names: Vec::new(),
            productions: Vec::new(),
            terminals: Vec::new(),
            start: None,
        }
    }

    /// Returns the abstract compile-fuel units consumed by this builder so far.
    #[must_use]
    pub const fn fuel_used(&self) -> usize {
        self.fuel_used
    }

    /// Declares a new nonterminal rule with the given `name` and returns its [`RuleId`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::BudgetExceeded`] if compile fuel is exhausted or rule count exceeds
    /// `u32::MAX`.
    pub fn add_rule(&mut self, name: impl Into<String>) -> Result<RuleId> {
        self.consume_fuel(1)?;
        let id = u32::try_from(self.rule_names.len()).map_err(|_| {
            Error::budget_exceeded("max_compile_fuel", self.limits.max_compile_fuel)
        })?;
        self.rule_names.push(name.into());
        Ok(RuleId(id))
    }

    /// Sets the grammar's start rule.
    pub fn set_start(&mut self, rule: RuleId) -> &mut Self {
        self.start = Some(rule);
        self
    }

    /// Registers a precompiled [`ByteDfa`] terminal and returns its [`TerminalId`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::BudgetExceeded`] if compile fuel is exhausted or terminal count exceeds
    /// `u32::MAX`.
    pub fn add_terminal_dfa(&mut self, dfa: ByteDfa) -> Result<TerminalId> {
        self.consume_fuel(1)?;
        let id = u32::try_from(self.terminals.len()).map_err(|_| {
            Error::budget_exceeded("max_compile_fuel", self.limits.max_compile_fuel)
        })?;
        self.terminals.push(dfa);
        Ok(TerminalId(id))
    }

    /// Compiles an exact byte literal into a [`ByteDfa`] terminal and returns its [`TerminalId`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::BudgetExceeded`] if the literal exceeds DFA state or compile fuel limits.
    pub fn add_literal(&mut self, bytes: &[u8]) -> Result<TerminalId> {
        let remaining = self.remaining_limits();
        let dfa = ByteDfa::from_literal(bytes, remaining).map_err(|err| self.normalize_err(err))?;
        self.consume_fuel(bytes.len())?;
        self.add_terminal_dfa(dfa)
    }

    /// Compiles a regular expression pattern into a [`ByteDfa`] terminal and returns its
    /// [`TerminalId`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidRegex`] if `pattern` is malformed or [`Error::BudgetExceeded`] if
    /// compilation exceeds configured limits.
    pub fn add_regex(&mut self, pattern: &str, options: RegexOptions) -> Result<TerminalId> {
        let remaining = self.remaining_limits();
        let dfa =
            ByteDfa::compile(pattern, options, remaining).map_err(|err| self.normalize_err(err))?;
        self.consume_fuel(dfa.state_count())?;
        self.add_terminal_dfa(dfa)
    }

    /// Resolves a named special token against `trie`, returning [`Symbol::SpecialToken`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidLark`] if `name` does not match any special token in `trie`.
    pub fn special_token_by_name(trie: &TokenTrie, name: &str) -> Result<Symbol> {
        let Some(id) = trie.special_token_id(name) else {
            return Err(Error::invalid_lark(format!(
                "unknown special token `{name}`"
            )));
        };
        Ok(Symbol::SpecialToken(id))
    }

    /// Adds a production `lhs -> rhs` and returns its [`ProductionId`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidLark`] if `lhs` or any symbol in `rhs` references an undeclared
    /// rule or terminal, or [`Error::BudgetExceeded`] if compile fuel is exhausted.
    pub fn add_production(
        &mut self,
        lhs: RuleId,
        rhs: impl IntoIterator<Item = Symbol>,
    ) -> Result<ProductionId> {
        if lhs.as_usize() >= self.rule_names.len() {
            return Err(Error::invalid_lark(format!(
                "production references undeclared LHS rule {}",
                lhs.as_u32()
            )));
        }
        let rhs_vec: Vec<Symbol> = rhs.into_iter().collect();
        self.consume_fuel(rhs_vec.len().saturating_add(1))?;
        for &sym in &rhs_vec {
            match sym {
                Symbol::NonTerminal(rule) => {
                    if rule.as_usize() >= self.rule_names.len() {
                        return Err(Error::invalid_lark(format!(
                            "production references undeclared rule {}",
                            rule.as_u32()
                        )));
                    }
                }
                Symbol::Terminal(term) => {
                    if term.as_usize() >= self.terminals.len() {
                        return Err(Error::invalid_lark(format!(
                            "production references undeclared terminal {}",
                            term.as_u32()
                        )));
                    }
                }
                Symbol::SpecialToken(_) => {}
            }
        }
        let id = u32::try_from(self.productions.len()).map_err(|_| {
            Error::budget_exceeded("max_compile_fuel", self.limits.max_compile_fuel)
        })?;
        self.productions.push(Production { lhs, rhs: rhs_vec });
        Ok(ProductionId(id))
    }

    /// Validates the grammar, computes Aycock–Horspool nullability and productivity fixed points,
    /// and returns the compiled [`Cfg`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidLark`] if no start rule was configured or the start rule is out
    /// of range, or [`Error::BudgetExceeded`] if fixed-point analysis exceeds
    /// `limits.max_compile_fuel`.
    pub fn build(mut self) -> Result<Cfg> {
        let Some(start) = self.start else {
            return Err(Error::invalid_lark("grammar has no start rule"));
        };
        if start.as_usize() >= self.rule_names.len() {
            return Err(Error::invalid_lark(format!(
                "start rule {} is out of range",
                start.as_u32()
            )));
        }

        let rule_count = self.rule_names.len();
        let term_nullable: Vec<bool> = self
            .terminals
            .iter()
            .map(|dfa| dfa.is_accepting(dfa.start()))
            .collect();
        let term_productive: Vec<bool> = self
            .terminals
            .iter()
            .map(|dfa| !dfa.is_dead(dfa.start()))
            .collect();

        // Fixed-point nullability (Aycock–Horspool).
        let mut nullable = vec![false; rule_count];
        loop {
            let mut changed = false;
            for idx in 0..self.productions.len() {
                self.consume_fuel(1)?;
                let prod = &self.productions[idx];
                if nullable[prod.lhs.as_usize()] {
                    continue;
                }
                let all_null = prod.rhs.iter().all(|&sym| match sym {
                    Symbol::NonTerminal(r) => nullable[r.as_usize()],
                    Symbol::Terminal(t) => term_nullable[t.as_usize()],
                    Symbol::SpecialToken(_) => false,
                });
                if all_null {
                    nullable[prod.lhs.as_usize()] = true;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }

        // Fixed-point productivity: a rule is productive iff it can derive a finite string.
        let mut productive = vec![false; rule_count];
        loop {
            let mut changed = false;
            for idx in 0..self.productions.len() {
                self.consume_fuel(1)?;
                let prod = &self.productions[idx];
                if productive[prod.lhs.as_usize()] {
                    continue;
                }
                let all_prod = prod.rhs.iter().all(|&sym| match sym {
                    Symbol::NonTerminal(r) => productive[r.as_usize()],
                    Symbol::Terminal(t) => term_productive[t.as_usize()],
                    Symbol::SpecialToken(_) => true,
                });
                if all_prod {
                    productive[prod.lhs.as_usize()] = true;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }

        let mut rule_prods: Vec<Vec<ProductionId>> = vec![Vec::new(); rule_count];
        for (idx, prod) in self.productions.iter().enumerate() {
            let is_prod = prod.rhs.iter().all(|&sym| match sym {
                Symbol::NonTerminal(r) => productive[r.as_usize()],
                Symbol::Terminal(t) => term_productive[t.as_usize()],
                Symbol::SpecialToken(_) => true,
            });
            if is_prod {
                rule_prods[prod.lhs.as_usize()].push(ProductionId(idx as u32));
            }
        }

        let rules = self
            .rule_names
            .into_iter()
            .zip(rule_prods)
            .enumerate()
            .map(|(idx, (name, productions))| RuleInfo {
                name,
                productions,
                nullable: nullable[idx],
                productive: productive[idx],
            })
            .collect();

        Ok(Cfg {
            rules,
            productions: self.productions,
            terminals: self.terminals,
            start,
        })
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

    fn remaining_limits(&self) -> Limits {
        let remaining = self.limits.max_compile_fuel.saturating_sub(self.fuel_used);
        self.limits.with_max_compile_fuel(remaining)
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
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn cfg_is_send_sync() {
        assert_send_sync::<Cfg>();
    }

    #[test]
    fn nullable_and_productive_fixed_points_handle_cycles_and_epsilons() {
        let mut builder = CfgBuilder::new(Limits::default());
        let s = builder.add_rule("S").expect("S");
        let a = builder.add_rule("A").expect("A");
        let b = builder.add_rule("B").expect("B");
        let dead = builder.add_rule("Dead").expect("Dead");
        let cyc_null = builder.add_rule("CycNull").expect("CycNull");

        let t_x = builder.add_literal(b"x").expect("x");
        let t_opt = builder
            .add_regex("y*", RegexOptions::default())
            .expect("y*");

        // S -> A B
        builder
            .add_production(s, [Symbol::NonTerminal(a), Symbol::NonTerminal(b)])
            .expect("S -> A B");
        // A -> ε | "x" A
        builder.add_production(a, []).expect("A -> eps");
        builder
            .add_production(a, [Symbol::Terminal(t_x), Symbol::NonTerminal(a)])
            .expect("A -> x A");
        // B -> /y*/
        builder
            .add_production(b, [Symbol::Terminal(t_opt)])
            .expect("B -> y*");
        // Dead -> "x" Dead (no base case -> unproductive)
        builder
            .add_production(dead, [Symbol::Terminal(t_x), Symbol::NonTerminal(dead)])
            .expect("Dead -> x Dead");
        // CycNull -> CycNull | ε
        builder
            .add_production(cyc_null, [Symbol::NonTerminal(cyc_null)])
            .expect("CycNull -> CycNull");
        builder
            .add_production(cyc_null, [])
            .expect("CycNull -> eps");

        builder.set_start(s);
        let cfg = builder.build().expect("build cfg");

        assert!(cfg.is_rule_nullable(a));
        assert!(cfg.is_rule_nullable(b));
        assert!(cfg.is_rule_nullable(s));
        assert!(cfg.is_rule_nullable(cyc_null));
        assert!(!cfg.is_rule_nullable(dead));

        assert!(cfg.is_rule_productive(s));
        assert!(cfg.is_rule_productive(a));
        assert!(cfg.is_rule_productive(b));
        assert!(cfg.is_rule_productive(cyc_null));
        assert!(!cfg.is_rule_productive(dead));
        assert!(cfg.rule_productions(dead).is_empty());
    }

    #[test]
    fn builder_rejects_missing_start_and_enforces_compile_fuel() {
        let builder = CfgBuilder::new(Limits::default());
        let err = builder.build().expect_err("missing start should fail");
        assert!(matches!(err, Error::InvalidLark { .. }));

        let tiny = Limits::default().with_max_compile_fuel(3);
        let mut b = CfgBuilder::new(tiny);
        let r = b.add_rule("S").expect("S");
        let err = b
            .add_literal(b"abcdef")
            .expect_err("literal should exceed tiny compile fuel");
        assert!(matches!(
            err,
            Error::BudgetExceeded {
                budget: "max_compile_fuel",
                limit: 3
            }
        ));
        let _ = r;
    }
}
