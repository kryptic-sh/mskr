//! Pure-Rust Lark grammar lexer, parser, and [`crate::Cfg`] compiler.
//!
//! Supports Lark rule and terminal definitions, EBNF grouping and quantifiers (`?`, `*`, `+`,
//! `{m,n}`, `~ m..n`), string literals with escapes, `/regex/` terminals, `<special>` and
//! `<[id]>` special tokens, `//` line comments, `%ignore`, `%llguidance {}` compatibility
//! directives, and an extensible `%json <schema>` compiler hook.

mod compile;
mod json;
mod lex;
mod parse;

pub use compile::compile_lark;
pub use compile::compile_lark_with_json_hook;
pub use parse::LarkExpr;
pub use parse::LarkExprId;
pub use parse::LarkGrammar;
pub use parse::LarkRule;
pub use parse::RuleKind;
pub use parse::RuleModifier;

/// Configuration options controlling Lark grammar compilation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LarkOptions {
    /// Entry rule name in the Lark grammar (defaults to `"start"`).
    pub start_rule: String,
}

impl LarkOptions {
    /// Default entry rule name (`"start"`).
    pub const DEFAULT_START_RULE: &str = "start";

    /// Creates [`LarkOptions`] with default settings (`start_rule = "start"`).
    #[must_use]
    pub fn new() -> Self {
        Self {
            start_rule: Self::DEFAULT_START_RULE.to_owned(),
        }
    }

    /// Sets [`Self::start_rule`].
    #[must_use]
    pub fn with_start_rule(mut self, name: impl Into<String>) -> Self {
        self.start_rule = name.into();
        self
    }
}

impl Default for LarkOptions {
    fn default() -> Self {
        Self::new()
    }
}
