//! Pure-Rust byte-level regular expression engine and trie masker.
//!
//! Compiles Unicode regular expressions into exact UTF-8 byte-level DFAs ([`ByteDfa`]) with
//! co-accessible dead-state collapsing, and masks [`crate::TokenTrie`] vocabularies via
//! [`RegexMasker`] with dead-state subtree pruning.

mod dfa;
mod masker;
mod ops;
mod parse;
mod utf8;

pub use dfa::ByteDfa;
pub use dfa::DfaStateId;
pub use dfa::LiveBytes;
pub use masker::RegexMasker;
pub use masker::compute_mask_for_state;

/// Configuration options controlling regular expression parsing and matching.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RegexOptions {
    /// When `true`, `.` matches `\n` in addition to all other Unicode scalar values.
    pub dot_matches_new_line: bool,
}

impl RegexOptions {
    /// Creates [`RegexOptions`] with default settings (`dot_matches_new_line = false`).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            dot_matches_new_line: false,
        }
    }

    /// Sets [`Self::dot_matches_new_line`].
    #[must_use]
    pub const fn with_dot_matches_new_line(mut self, value: bool) -> Self {
        self.dot_matches_new_line = value;
        self
    }
}
