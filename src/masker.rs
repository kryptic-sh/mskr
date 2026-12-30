//! Stateful per-request high-level [`Masker`] facade over [`CompiledGrammar`].

use std::sync::Arc;

use crate::Error;
use crate::Limits;
use crate::Result;
use crate::TokenId;
use crate::TokenMask;
use crate::TokenTrie;
use crate::cfg::CfgMasker;
use crate::grammar::CompiledBackend;
use crate::grammar::CompiledGrammar;
use crate::regex::RegexMasker;

/// Stateful per-request token masker created cheaply from a shared [`CompiledGrammar`].
///
/// Wraps either a [`RegexMasker`] (for [`crate::Grammar::Regex`]) or a [`CfgMasker`] (for
/// [`crate::Grammar::Lark`] and [`crate::Grammar::JsonSchema`]) and reuses an internal
/// [`TokenMask`] buffer so [`Self::apply_mask`] is allocation-free after creation.
#[derive(Debug, Clone)]
pub struct Masker {
    backend: MaskerBackend,
    limits: Limits,
    mask_buf: TokenMask,
}

#[derive(Debug, Clone)]
enum MaskerBackend {
    Regex(RegexMasker),
    Cfg(CfgMasker),
}

// Compile-time guarantee that `Masker` can be moved across threads / async tasks.
const _: fn() = || {
    fn assert_send<T: Send>() {}
    assert_send::<Masker>();
};

impl Masker {
    /// Creates a new [`Masker`] from a compiled grammar reference.
    ///
    /// Cheaply clones the internal `Arc` handles to the compiled automaton and [`TokenTrie`].
    /// Also accepts `&Arc<CompiledGrammar>` via deref coercion.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BudgetExceeded`] if initializing a CFG Earley parser exceeds
    /// `grammar.limits().max_step_fuel`.
    pub fn new(grammar: &CompiledGrammar) -> Result<Self> {
        let trie = Arc::clone(grammar.trie());
        let vocab_size = trie.vocab_size();
        let limits = grammar.limits();
        let backend = match grammar.backend() {
            CompiledBackend::Regex(dfa) => {
                MaskerBackend::Regex(RegexMasker::new(Arc::clone(dfa), trie))
            }
            CompiledBackend::Cfg(cfg) => {
                MaskerBackend::Cfg(CfgMasker::new(Arc::clone(cfg), trie, limits)?)
            }
        };
        Ok(Self {
            backend,
            limits,
            mask_buf: TokenMask::new(vocab_size),
        })
    }

    /// Creates a new [`Masker`] from an [`Arc<CompiledGrammar>`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::BudgetExceeded`] if initializing a CFG Earley parser exceeds
    /// `grammar.limits().max_step_fuel`.
    pub fn from_arc(grammar: &Arc<CompiledGrammar>) -> Result<Self> {
        Self::new(grammar.as_ref())
    }

    /// Returns the underlying [`TokenTrie`].
    #[must_use]
    pub fn trie(&self) -> &TokenTrie {
        match &self.backend {
            MaskerBackend::Regex(m) => m.trie(),
            MaskerBackend::Cfg(m) => m.trie(),
        }
    }

    /// Returns the vocabulary size covered by this masker.
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.trie().vocab_size()
    }

    /// Computes and returns a fresh [`TokenMask`] of all tokens allowed from the current state.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BudgetExceeded`] if CFG mask computation exceeds `max_step_fuel`.
    pub fn compute_mask(&mut self) -> Result<TokenMask> {
        let mut mask = TokenMask::new(self.vocab_size());
        self.compute_mask_into(&mut mask)?;
        Ok(mask)
    }

    /// Populates `out` with all tokens allowed from the current state.
    ///
    /// Allocation-free when `out.vocab_size() == self.vocab_size()`. If `out` has a different
    /// vocabulary width, it is replaced with a mask matching `self.vocab_size()`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BudgetExceeded`] if CFG mask computation exceeds `max_step_fuel`
    /// (leaving `out` cleared fail-closed).
    pub fn compute_mask_into(&mut self, out: &mut TokenMask) -> Result<()> {
        if out.vocab_size() != self.vocab_size() {
            *out = TokenMask::new(self.vocab_size());
        }
        match &self.backend {
            MaskerBackend::Regex(m) => {
                m.compute_mask(out);
                Ok(())
            }
            MaskerBackend::Cfg(m) => m.compute_mask(out),
        }
    }

    /// Computes the current token mask into an internal reusable buffer and applies it fail-closed
    /// to `logits` via [`TokenMask::apply_logits`].
    ///
    /// Both disallowed token IDs in `0..self.vocab_size()` and any padded tail slots
    /// `logits[self.vocab_size()..]` are set to `f32::NEG_INFINITY`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BudgetExceeded`] if CFG mask computation exceeds `max_step_fuel`
    /// (masking all `logits` to `f32::NEG_INFINITY` fail-closed before returning the error).
    pub fn apply_mask(&mut self, logits: &mut [f32]) -> Result<()> {
        let res = match &self.backend {
            MaskerBackend::Regex(m) => {
                m.compute_mask(&mut self.mask_buf);
                Ok(())
            }
            MaskerBackend::Cfg(m) => m.compute_mask(&mut self.mask_buf),
        };
        self.mask_buf.apply_logits(logits);
        res
    }

    /// Greedily emits deterministically forced [`TokenId`]s from the current state and advances
    /// the masker through them, bounded by `limits.max_step_fuel`.
    ///
    /// Stops cleanly before any accepting state (where EOS is also valid) or any branching point.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BudgetExceeded`] if CFG forced-prefix extraction or stepping exceeds
    /// `max_step_fuel`.
    pub fn fast_forward(&mut self) -> Result<Vec<TokenId>> {
        self.fast_forward_with_limit(self.limits.max_step_fuel)
    }

    /// Greedily emits up to `max_tokens` deterministically forced [`TokenId`]s from the current
    /// state and advances the masker through them.
    ///
    /// Stops cleanly before any accepting state (where EOS is also valid) or any branching point.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BudgetExceeded`] if CFG forced-prefix extraction or stepping exceeds
    /// `max_step_fuel`.
    pub fn fast_forward_with_limit(&mut self, max_tokens: usize) -> Result<Vec<TokenId>> {
        match &mut self.backend {
            MaskerBackend::Regex(m) => Ok(m.fast_forward_tokens(max_tokens)),
            MaskerBackend::Cfg(m) => m.fast_forward_tokens(max_tokens),
        }
    }

    /// Attempts to accept `token` and advance the masker state.
    ///
    /// Returns `Ok(true)` if `token` was accepted (advancing the grammar or stopping on EOS while
    /// accepting), `Ok(false)` if `token` is disallowed in the current state (leaving state
    /// unchanged), or an error if `token` is out of range or `max_step_fuel` is exceeded.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidToken`] if `token` is outside `0..self.vocab_size()`, or
    /// [`Error::BudgetExceeded`] if CFG stepping exceeds `max_step_fuel`.
    pub fn try_accept(&mut self, token: TokenId) -> Result<bool> {
        match &mut self.backend {
            MaskerBackend::Regex(m) => m.advance_token(token),
            MaskerBackend::Cfg(m) => m.advance_token(token),
        }
    }

    /// Consumes a slice of tokens sequentially via [`Self::try_accept`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidToken`] if any token is out of range or disallowed in the grammar
    /// state at that position, or [`Error::BudgetExceeded`] if CFG stepping exceeds
    /// `max_step_fuel`.
    pub fn consume_tokens(&mut self, tokens: &[TokenId]) -> Result<()> {
        for &token in tokens {
            if !self.try_accept(token)? {
                return Err(Error::invalid_token(
                    token,
                    "token is not allowed in the current grammar state",
                ));
            }
        }
        Ok(())
    }

    /// Returns `true` if the grammar is currently accepting (so EOS is allowed) and generation
    /// has not stopped.
    #[must_use]
    pub fn is_accepting(&self) -> bool {
        match &self.backend {
            MaskerBackend::Regex(m) => m.is_accepting(),
            MaskerBackend::Cfg(m) => m.is_accepting(),
        }
    }

    /// Returns `true` if an EOS token has been accepted and no further tokens are allowed.
    #[must_use]
    pub fn is_stopped(&self) -> bool {
        match &self.backend {
            MaskerBackend::Regex(m) => m.is_stopped(),
            MaskerBackend::Cfg(m) => m.is_stopped(),
        }
    }

    /// Returns `true` if the underlying automaton is in a dead (unsatisfiable) state.
    #[must_use]
    pub fn is_dead(&self) -> bool {
        match &self.backend {
            MaskerBackend::Regex(m) => m.is_dead(),
            MaskerBackend::Cfg(m) => m.is_dead(),
        }
    }

    /// Resets the masker back to the grammar's initial state.
    pub fn reset(&mut self) {
        match &mut self.backend {
            MaskerBackend::Regex(m) => m.reset(),
            MaskerBackend::Cfg(m) => m.reset(),
        }
        self.mask_buf.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CompileOptions;
    use crate::Grammar;
    use crate::JsonSchemaOptions;
    use crate::TokenTrieBuilder;

    fn bpe_trie() -> (Arc<TokenTrie>, TokenId, TokenId, TokenId) {
        let mut tb = TokenTrieBuilder::new();
        for b in 0u8..=127 {
            tb.add_normal_token([b]).expect("ascii");
        }
        let t_prefix = tb.add_normal_token(br#"{"name":""#).expect("prefix");
        let t_close = tb.add_normal_token(br#""}"#).expect("close");
        let t_call = tb.add_special_token("<tool_call>").expect("call");
        let t_end = tb.add_special_token("</tool_call>").expect("end");
        let eos = tb.add_special_token("<|eos|>").expect("eos");
        tb.pad_to_vocab_size(140);
        tb.eos_ids(&[eos]);
        let _ = (t_prefix, t_close);
        (Arc::new(tb.build().expect("trie")), t_call, t_end, eos)
    }

    #[test]
    fn compiled_grammar_and_masker_work_across_regex_lark_and_json_schema() {
        let (trie, t_call, t_end, eos) = bpe_trie();
        let opts = CompileOptions::new();

        // 1. Regex grammar with fast-forward and fail-closed padded logit tail.
        let regex_g = Arc::new(
            CompiledGrammar::compile(&Grammar::regex("call_[0-9]{2}"), Arc::clone(&trie), &opts)
                .expect("regex"),
        );
        let mut rm = Masker::from_arc(&regex_g).expect("regex masker");
        let ff = rm.fast_forward().expect("regex ff");
        let ff_bytes: Vec<u8> = ff
            .iter()
            .flat_map(|&id| trie.token_bytes(id).expect("normal").iter().copied())
            .collect();
        assert_eq!(ff_bytes, b"call_");

        let mut logits = vec![1.0f32; trie.vocab_size() + 8];
        rm.apply_mask(&mut logits).expect("apply_mask");
        assert!(logits[usize::from(b'7')].is_finite());
        assert_eq!(logits[usize::from(b'a')], f32::NEG_INFINITY);
        assert!(
            logits[trie.vocab_size()..]
                .iter()
                .all(|&v| v == f32::NEG_INFINITY),
            "padded logit tail must be masked fail-closed"
        );

        rm.consume_tokens(&[TokenId::from(b'4'), TokenId::from(b'2')])
            .expect("digits");
        assert!(rm.is_accepting());
        assert!(rm.try_accept(eos).expect("eos"));
        assert!(rm.is_stopped());

        // 2. JSON Schema grammar with compact whitespace and fast-forward.
        let compact_opts = CompileOptions::new()
            .with_json_schema(JsonSchemaOptions::new().with_whitespace_pattern(""));
        let schema = r#"{
            "type": "object",
            "properties": {"name": {"enum": ["sun", "rain"]}},
            "required": ["name"],
            "additionalProperties": false
        }"#;
        let json_g = CompiledGrammar::from_json_schema(schema, Arc::clone(&trie), &compact_opts)
            .expect("json");
        let mut jm = json_g.masker().expect("json masker");
        let ff = jm.fast_forward().expect("json ff");
        let ff_bytes: Vec<u8> = ff
            .iter()
            .flat_map(|&id| trie.token_bytes(id).expect("normal").iter().copied())
            .collect();
        assert_eq!(ff_bytes, br#"{"name":""#);

        jm.consume_tokens(&[
            TokenId::from(b's'),
            TokenId::from(b'u'),
            TokenId::from(b'n'),
        ])
        .expect("sun");
        let ff_tail = jm.fast_forward().expect("json ff tail");
        let tail_bytes: Vec<u8> = ff_tail
            .iter()
            .flat_map(|&id| trie.token_bytes(id).expect("normal").iter().copied())
            .collect();
        assert_eq!(tail_bytes, br#""}"#);
        assert!(jm.is_accepting());
        assert!(jm.try_accept(eos).expect("eos"));
        assert!(jm.is_stopped());

        // Reset restores initial state.
        jm.reset();
        assert!(!jm.is_stopped());
        assert!(!jm.is_accepting());
        assert!(
            jm.compute_mask()
                .expect("mask")
                .is_allowed(TokenId::from(b'{'))
        );

        // 3. Lark grammar with inline `%json` and special tokens.
        let lark = r#"
            start: <tool_call> %json {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"], "additionalProperties": false} </tool_call>
        "#;
        let lark_g = CompiledGrammar::from_lark(lark, Arc::clone(&trie), &compact_opts)
            .expect("lark with inline json");
        let mut lm = lark_g.masker().expect("lark masker");
        let ff = lm.fast_forward().expect("lark ff");
        assert_eq!(ff.first().copied(), Some(t_call));
        let rest_bytes: Vec<u8> = ff[1..]
            .iter()
            .flat_map(|&id| trie.token_bytes(id).expect("normal").iter().copied())
            .collect();
        assert_eq!(rest_bytes, br#"{"x":"#);

        lm.consume_tokens(&[TokenId::from(b'9')]).expect("9");
        assert!(lm.try_accept(TokenId::from(b'}')).expect("close brace"));
        let ff_end = lm.fast_forward().expect("ff end");
        assert_eq!(ff_end, vec![t_end]);
        assert!(lm.is_accepting());
        assert!(lm.try_accept(eos).expect("eos"));
        assert!(lm.is_stopped());

        // Disallowed token in consume_tokens returns InvalidToken.
        lm.reset();
        let err = lm
            .consume_tokens(&[TokenId::from(b'z')])
            .expect_err("disallowed token should error");
        assert!(matches!(err, Error::InvalidToken { .. }));
    }
}
