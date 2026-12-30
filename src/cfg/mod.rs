//! Iterative Earley CFG engine, cross-terminal BPE lexer-trie masker, and deterministic
//! fast-forward tokens.
//!
//! Compiles context-free grammars backed by [`crate::ByteDfa`] terminals and atomic
//! [`crate::TokenId`] special tokens into [`Cfg`], parses byte and special-token streams via
//! [`EarleyParser`] (with Aycock–Horspool nullability and Leo right-recursion optimization),
//! and masks [`crate::TokenTrie`] vocabularies via [`CfgMasker`].

mod earley;
mod grammar;
mod masker;

pub use earley::EarleyParser;
pub use grammar::Cfg;
pub use grammar::CfgBuilder;
pub use grammar::Production;
pub use grammar::ProductionId;
pub use grammar::RuleId;
pub use grammar::Symbol;
pub use grammar::TerminalId;
pub use masker::CfgMasker;
pub(crate) use masker::cover_forced_bytes;
