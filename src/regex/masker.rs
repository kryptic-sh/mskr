//! Regex trie masker with exact dead-state subtree pruning.

use std::sync::Arc;

use crate::Error;
use crate::Result;
use crate::TokenId;
use crate::TokenMask;
use crate::TokenTrie;
use crate::TraversalAction;
use crate::cfg::cover_forced_bytes;
use crate::regex::ByteDfa;
use crate::regex::DfaStateId;

/// Computes the exact [`TokenMask`] of tokens allowed from `state` in `dfa` over `trie`.
///
/// Walks `trie` with [`TokenTrie::walk_dfs`], pruning any trie subtree immediately when
/// `dfa.is_dead(next_state)`. End-of-sequence (`EOS`) token IDs are allowed if and only if
/// `dfa.is_accepting(state)`.
pub fn compute_mask_for_state(
    dfa: &ByteDfa,
    trie: &TokenTrie,
    state: DfaStateId,
    mask: &mut TokenMask,
) {
    mask.clear();
    if dfa.is_dead(state) {
        return;
    }

    let mut dfa_stack: Vec<DfaStateId> = Vec::with_capacity(trie.max_token_len() + 1);
    trie.walk_dfs(TokenTrie::ROOT, |step, _prefix| {
        if step.depth == 0 {
            dfa_stack.clear();
            dfa_stack.push(state);
            for &token in step.tokens {
                mask.allow(token);
            }
            return TraversalAction::Continue;
        }

        let Some(byte) = step.byte else {
            return TraversalAction::SkipChildren;
        };
        dfa_stack.truncate(step.depth);
        let parent_state = dfa_stack[step.depth - 1];
        let next_state = dfa.step(parent_state, byte);
        if dfa.is_dead(next_state) {
            return TraversalAction::SkipChildren;
        }

        dfa_stack.push(next_state);
        for &token in step.tokens {
            mask.allow(token);
        }
        TraversalAction::Continue
    });

    if dfa.is_accepting(state) {
        for &eos in trie.eos_ids() {
            mask.allow(eos);
        }
    }
}

/// Stateful per-request token masker backed by a compiled [`ByteDfa`] and shared [`TokenTrie`].
#[derive(Debug, Clone)]
pub struct RegexMasker {
    dfa: Arc<ByteDfa>,
    trie: Arc<TokenTrie>,
    state: DfaStateId,
    stopped: bool,
}

impl RegexMasker {
    /// Creates a new [`RegexMasker`] positioned at `dfa.start()`.
    #[must_use]
    pub fn new(dfa: Arc<ByteDfa>, trie: Arc<TokenTrie>) -> Self {
        let state = dfa.start();
        Self {
            dfa,
            trie,
            state,
            stopped: false,
        }
    }

    /// Returns the underlying compiled [`ByteDfa`].
    #[must_use]
    pub fn dfa(&self) -> &ByteDfa {
        &self.dfa
    }

    /// Returns the underlying [`TokenTrie`].
    #[must_use]
    pub fn trie(&self) -> &TokenTrie {
        &self.trie
    }

    /// Returns the current [`DfaStateId`].
    #[must_use]
    pub const fn state(&self) -> DfaStateId {
        self.state
    }

    /// Returns `true` if the current DFA state is accepting and generation has not stopped.
    #[must_use]
    pub fn is_accepting(&self) -> bool {
        !self.stopped && self.dfa.is_accepting(self.state)
    }

    /// Returns `true` if the current DFA state is dead.
    #[must_use]
    pub fn is_dead(&self) -> bool {
        self.dfa.is_dead(self.state)
    }

    /// Returns `true` if an EOS token has been accepted and no further tokens are allowed.
    #[must_use]
    pub const fn is_stopped(&self) -> bool {
        self.stopped
    }

    /// Resets the masker back to the DFA's initial state.
    pub fn reset(&mut self) {
        self.state = self.dfa.start();
        self.stopped = false;
    }

    /// Populates `mask` with all tokens permitted from the current masker state.
    ///
    /// When [`Self::is_stopped`] or [`Self::is_dead`] is `true`, `mask` is cleared.
    pub fn compute_mask(&self, mask: &mut TokenMask) {
        if self.stopped {
            mask.clear();
            return;
        }
        compute_mask_for_state(&self.dfa, &self.trie, self.state, mask);
    }

    /// Attempts to advance the masker by `token`.
    ///
    /// Returns `Ok(true)` if `token` was accepted and the masker state advanced (or stopped on
    /// EOS while accepting), `Ok(false)` if `token` is disallowed in the current state (leaving
    /// the masker state unchanged), or [`Error::InvalidToken`] if `token` is outside
    /// `0..trie.vocab_size()`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidToken`] if `token` is out of range for the configured [`TokenTrie`].
    pub fn advance_token(&mut self, token: TokenId) -> Result<bool> {
        if (token as usize) >= self.trie.vocab_size() {
            return Err(Error::invalid_token(
                token,
                format!(
                    "token ID exceeds vocabulary size ({})",
                    self.trie.vocab_size()
                ),
            ));
        }
        if self.stopped || self.dfa.is_dead(self.state) {
            return Ok(false);
        }
        if self.trie.is_eos(token) && self.dfa.is_accepting(self.state) {
            self.stopped = true;
            return Ok(true);
        }
        let Some(bytes) = self.trie.token_bytes(token) else {
            return Ok(false);
        };
        let next = self.dfa.step_bytes(self.state, bytes);
        if self.dfa.is_dead(next) {
            return Ok(false);
        }
        self.state = next;
        Ok(true)
    }

    /// Attempts to advance the masker by raw `bytes`.
    ///
    /// Returns `true` and updates the state if the resulting DFA state is non-dead; otherwise
    /// leaves the state unchanged and returns `false`.
    pub fn advance_bytes(&mut self, bytes: &[u8]) -> bool {
        if self.stopped || self.dfa.is_dead(self.state) {
            return false;
        }
        let next = self.dfa.step_bytes(self.state, bytes);
        if self.dfa.is_dead(next) {
            return false;
        }
        self.state = next;
        true
    }

    /// Returns up to `max_len` deterministically forced bytes from the current state.
    #[must_use]
    pub fn forced_prefix(&self, max_len: usize) -> Vec<u8> {
        if self.stopped {
            return Vec::new();
        }
        self.dfa.forced_prefix(self.state, max_len)
    }

    /// Greedily emits up to `max_tokens` deterministically forced [`TokenId`]s covering the
    /// DFA's forced byte prefix and advances the masker through them.
    ///
    /// Stops cleanly before any accepting state (where EOS is also valid) or branching point.
    pub fn fast_forward_tokens(&mut self, max_tokens: usize) -> Vec<TokenId> {
        let mut emitted = Vec::new();
        while emitted.len() < max_tokens {
            if self.stopped || self.dfa.is_dead(self.state) || self.dfa.is_accepting(self.state) {
                break;
            }
            let remaining_tokens = max_tokens - emitted.len();
            let max_token_len = self.trie.max_token_len().max(1);
            let max_bytes = remaining_tokens
                .saturating_add(1)
                .saturating_mul(max_token_len);
            let forced = self.dfa.forced_prefix(self.state, max_bytes);
            if forced.is_empty() {
                break;
            }
            let capped = forced.len() == max_bytes;
            let cover = cover_forced_bytes(&self.trie, &forced, capped);
            if cover.is_empty() {
                break;
            }
            let mut offset = 0usize;
            let mut matched_any = false;
            for (len, tok) in cover {
                if emitted.len() >= max_tokens {
                    break;
                }
                if !self.advance_bytes(&forced[offset..offset + len]) {
                    break;
                }
                emitted.push(tok);
                offset += len;
                matched_any = true;
                if self.dfa.is_accepting(self.state) || self.dfa.is_dead(self.state) {
                    break;
                }
            }
            if !matched_any {
                break;
            }
        }
        emitted
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Limits;
    use crate::TokenTrieBuilder;
    use crate::regex::RegexOptions;

    fn assert_mask_soundness(masker: &RegexMasker) {
        let mut mask = TokenMask::new(masker.trie().vocab_size());
        masker.compute_mask(&mut mask);

        for raw_id in 0..masker.trie().vocab_size() {
            let id = raw_id as TokenId;
            let mut probe = masker.clone();
            let accepted = probe
                .advance_token(id)
                .expect("in-range token should not error");
            assert_eq!(
                mask.is_allowed(id),
                accepted,
                "mask/advance mismatch for token {id} at state {:?}",
                masker.state()
            );
            if accepted && !probe.is_stopped() {
                assert!(
                    !probe.is_dead(),
                    "accepted non-EOS token {id} transitioned to dead state"
                );
            }
        }
    }

    #[test]
    fn split_multibyte_utf8_char_across_bpe_tokens_masks_and_advances_cleanly() {
        // '漢' is U+6F22 -> UTF-8 bytes [0xE6, 0xBC, 0xA2].
        // Split it across two BPE tokens: [0xE6, 0xBC] and [0xA2].
        let mut builder = TokenTrieBuilder::new();
        let tok_hi = builder.add_normal_token([0xE6, 0xBC]).expect("tok_hi");
        let tok_lo = builder.add_normal_token([0xA2]).expect("tok_lo");
        let tok_bad_lo = builder.add_normal_token([0x00]).expect("tok_bad_lo");
        let tok_ascii = builder.add_normal_token(b"a").expect("tok_ascii");
        let tok_eos = builder.add_special_token("<eos>").expect("tok_eos");
        builder.eos_ids(&[tok_eos]);
        let trie = Arc::new(builder.build().expect("trie"));

        let dfa = Arc::new(
            ByteDfa::compile("漢", RegexOptions::default(), Limits::default()).expect("dfa"),
        );
        let mut masker = RegexMasker::new(dfa, trie);

        // Start: only tok_hi is allowed (not tok_lo, not tok_bad_lo, not tok_ascii, not EOS).
        assert_mask_soundness(&masker);
        let mut mask = TokenMask::new(masker.trie().vocab_size());
        masker.compute_mask(&mut mask);
        assert_eq!(mask.iter_allowed().collect::<Vec<_>>(), vec![tok_hi]);
        assert!(!masker.is_accepting());

        // Advance first partial UTF-8 token.
        assert!(masker.advance_token(tok_hi).expect("advance tok_hi"));
        assert!(!masker.is_accepting());
        assert_mask_soundness(&masker);
        masker.compute_mask(&mut mask);
        assert_eq!(mask.iter_allowed().collect::<Vec<_>>(), vec![tok_lo]);

        // Rejected token must not corrupt state.
        assert!(!masker.advance_token(tok_bad_lo).expect("reject bad_lo"));
        assert!(!masker.is_dead());

        // Advance completing UTF-8 byte token.
        assert!(masker.advance_token(tok_lo).expect("advance tok_lo"));
        assert!(masker.is_accepting());
        assert_mask_soundness(&masker);
        masker.compute_mask(&mut mask);
        assert_eq!(mask.iter_allowed().collect::<Vec<_>>(), vec![tok_eos]);

        // Accept EOS -> stopped, mask becomes empty.
        assert!(masker.advance_token(tok_eos).expect("advance eos"));
        assert!(masker.is_stopped());
        assert!(!masker.is_accepting());
        assert_mask_soundness(&masker);
        masker.compute_mask(&mut mask);
        assert!(mask.is_empty());

        // Reset restores initial state.
        masker.reset();
        assert!(!masker.is_stopped());
        masker.compute_mask(&mut mask);
        assert_eq!(mask.iter_allowed().collect::<Vec<_>>(), vec![tok_hi]);
        let _ = tok_ascii;
    }

    #[test]
    fn soundness_across_bpe_vocab_with_special_and_unused_tokens() {
        let mut builder = TokenTrieBuilder::new();
        let t_a = builder.add_normal_token(b"a").expect("a");
        let t_ab = builder.add_normal_token(b"ab").expect("ab");
        let t_bc = builder.add_normal_token(b"bc").expect("bc");
        let t_c = builder.add_normal_token(b"c").expect("c");
        let t_d = builder.add_normal_token(b"d").expect("d");
        let t_abc = builder.add_normal_token(b"abc").expect("abc");
        let t_abcd = builder.add_normal_token(b"abcd").expect("abcd");
        let t_special = builder.add_special_token("<tool>").expect("special");
        let t_eos = builder.add_special_token("<eos>").expect("eos");
        builder.pad_to_vocab_size(12);
        builder.eos_ids(&[t_eos]);
        let trie = Arc::new(builder.build().expect("trie"));

        let dfa = Arc::new(
            ByteDfa::compile("(?:abc|ab)", RegexOptions::default(), Limits::default())
                .expect("dfa"),
        );
        let mut masker = RegexMasker::new(dfa, trie);

        assert_mask_soundness(&masker);
        let mut mask = TokenMask::new(masker.trie().vocab_size());
        masker.compute_mask(&mut mask);
        assert_eq!(
            mask.iter_allowed().collect::<Vec<_>>(),
            vec![t_a, t_ab, t_abc]
        );
        assert!(!mask.is_allowed(t_abcd));
        assert!(!mask.is_allowed(t_d));
        assert!(!mask.is_allowed(t_special));

        assert!(masker.advance_token(t_a).expect("advance a"));
        assert_mask_soundness(&masker);
        masker.compute_mask(&mut mask);
        assert_eq!(mask.iter_allowed().collect::<Vec<_>>(), vec![t_bc]);

        assert!(masker.advance_token(t_bc).expect("advance bc"));
        assert!(masker.is_accepting());
        assert_mask_soundness(&masker);

        // Out-of-range token returns InvalidToken.
        let err = masker
            .advance_token(12)
            .expect_err("out-of-range token should fail");
        assert!(matches!(err, Error::InvalidToken { token: 12, .. }));
        let _ = t_c;
    }

    #[test]
    fn advance_bytes_and_forced_prefix_preserve_state_on_rejection() {
        let mut builder = TokenTrieBuilder::new();
        let tok_eos = builder.add_special_token("<eos>").expect("eos");
        builder.add_normal_token(b"call_").expect("call_");
        builder.add_normal_token(b"123").expect("123");
        builder.eos_ids(&[tok_eos]);
        let trie = Arc::new(builder.build().expect("trie"));

        let dfa = Arc::new(
            ByteDfa::compile("call_[0-9]{3}", RegexOptions::default(), Limits::default())
                .expect("dfa"),
        );
        let mut masker = RegexMasker::new(dfa, trie);

        assert_eq!(masker.forced_prefix(16), b"call_");
        assert!(!masker.advance_bytes(b"nope"));
        assert_eq!(masker.forced_prefix(16), b"call_");

        assert!(masker.advance_bytes(b"call_"));
        assert_eq!(masker.forced_prefix(16), b"");
        assert!(!masker.is_accepting());

        assert!(masker.advance_bytes(b"123"));
        assert!(masker.is_accepting());
        assert_mask_soundness(&masker);
    }

    #[test]
    fn dead_state_pruning_disallows_entire_dead_subtrees() {
        let mut builder = TokenTrieBuilder::new();
        let t_x = builder.add_normal_token(b"x").expect("x");
        let t_xa = builder.add_normal_token(b"xa").expect("xa");
        let t_xab = builder.add_normal_token(b"xab").expect("xab");
        let t_y = builder.add_normal_token(b"y").expect("y");
        let t_ya = builder.add_normal_token(b"ya").expect("ya");
        let t_eos = builder.add_special_token("<eos>").expect("eos");
        builder.eos_ids(&[t_eos]);
        let trie = Arc::new(builder.build().expect("trie"));

        let dfa = Arc::new(
            ByteDfa::compile("ya", RegexOptions::default(), Limits::default()).expect("dfa"),
        );
        let masker = RegexMasker::new(dfa, trie);

        assert_mask_soundness(&masker);
        let mut mask = TokenMask::new(masker.trie().vocab_size());
        masker.compute_mask(&mut mask);
        assert_eq!(mask.iter_allowed().collect::<Vec<_>>(), vec![t_y, t_ya]);
        assert!(!mask.is_allowed(t_x));
        assert!(!mask.is_allowed(t_xa));
        assert!(!mask.is_allowed(t_xab));
    }

    #[test]
    fn empty_and_duplicate_byte_tokens_maintain_mask_soundness() {
        let mut builder = TokenTrieBuilder::new();
        let t_empty_1 = builder.add_normal_token(b"").expect("empty 1");
        let t_empty_2 = builder.add_normal_token(b"").expect("empty 2");
        let t_a_1 = builder.add_normal_token(b"a").expect("a 1");
        let t_a_2 = builder.add_normal_token(b"a").expect("a 2");
        let t_b = builder.add_normal_token(b"b").expect("b");
        let t_eos = builder.add_special_token("<eos>").expect("eos");
        builder.eos_ids(&[t_eos]);
        let trie = Arc::new(builder.build().expect("trie"));

        let dfa = Arc::new(
            ByteDfa::compile("ab", RegexOptions::default(), Limits::default()).expect("dfa"),
        );
        let mut masker = RegexMasker::new(dfa, trie);

        assert_mask_soundness(&masker);
        let mut mask = TokenMask::new(masker.trie().vocab_size());
        masker.compute_mask(&mut mask);
        assert_eq!(
            mask.iter_allowed().collect::<Vec<_>>(),
            vec![t_empty_1, t_empty_2, t_a_1, t_a_2]
        );

        // Advancing an empty token keeps the same state.
        let before = masker.state();
        assert!(masker.advance_token(t_empty_1).expect("advance empty"));
        assert_eq!(masker.state(), before);
        assert_mask_soundness(&masker);

        // Advancing either duplicate "a" token transitions identically.
        assert!(masker.advance_token(t_a_2).expect("advance a_2"));
        assert_mask_soundness(&masker);
        masker.compute_mask(&mut mask);
        assert_eq!(
            mask.iter_allowed().collect::<Vec<_>>(),
            vec![t_empty_1, t_empty_2, t_b]
        );

        assert!(masker.advance_token(t_b).expect("advance b"));
        assert!(masker.is_accepting());
        assert_mask_soundness(&masker);
    }
}
