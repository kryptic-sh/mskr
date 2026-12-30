//! Optional integration bridge from [`tknz::Tokenizer`] to [`TokenTrie`].

use tknz::TokenId as TknzTokenId;
use tknz::TokenKind as TknzTokenKind;
use tknz::Tokenizer;

use crate::Error;
use crate::Result;
use crate::TokenId;
use crate::TokenTrie;
use crate::TokenTrieBuilder;

impl TokenTrie {
    /// Builds a [`TokenTrie`] directly from an in-memory [`tknz::Tokenizer`].
    ///
    /// `vocab_size` is the model's full logit width and may exceed `tokenizer.vocab_size()` when
    /// logits are padded; extra trailing slots are recorded as unused padding slots. Tokens that
    /// `tknz` classifies as special (`Control`, `Unknown`, or `special = true`) or `<...>`
    /// `UserDefined` markers are stored as special tokens so they never match ordinary byte
    /// literals. `Unused` tokens are recorded as unused slots.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidVocab`] if:
    /// - `vocab_size` is smaller than `tokenizer.vocab_size()` or exceeds `u32::MAX`,
    /// - any ID in `eos_ids` is `>= tokenizer.vocab_size()`, or
    /// - [`tknz::Tokenizer::token_bytes`] fails for an ordinary token.
    pub fn from_tknz(
        tokenizer: &Tokenizer,
        vocab_size: usize,
        eos_ids: &[TokenId],
    ) -> Result<Self> {
        let tok_vocab = tokenizer.vocab_size();
        if vocab_size < tok_vocab {
            return Err(Error::invalid_vocab(format!(
                "vocab_size ({vocab_size}) is smaller than tokenizer vocabulary ({tok_vocab})"
            )));
        }
        if u32::try_from(vocab_size).is_err() {
            return Err(Error::invalid_vocab(format!(
                "vocab_size ({vocab_size}) exceeds u32::MAX"
            )));
        }

        for &eos in eos_ids {
            if (eos as usize) >= tok_vocab {
                return Err(Error::invalid_vocab(format!(
                    "eos token ID {eos} is out of range for tokenizer vocabulary size {tok_vocab}"
                )));
            }
        }

        let vocab = tokenizer.vocab();
        let mut builder = TokenTrieBuilder::with_capacity(vocab_size);
        for (id, piece) in tokenizer.iter_vocab() {
            let is_special = vocab.is_special(id)
                || (vocab.kind(id) == Some(TknzTokenKind::UserDefined)
                    && piece.starts_with('<')
                    && piece.ends_with('>'));
            if is_special {
                builder.add_special_token(piece)?;
            } else if vocab.is_unused(id) {
                builder.add_unused_token()?;
            } else {
                let bytes = tokenizer.token_bytes(id).map_err(|err| {
                    Error::invalid_vocab_with_source(
                        format!("failed to decode bytes for token {id}"),
                        err,
                    )
                })?;
                builder.add_normal_token(bytes)?;
            }
        }

        builder.pad_to_vocab_size(vocab_size);
        builder.eos_ids(eos_ids);
        builder.bos_id(tokenizer.bos_id().map(TknzTokenId::as_u32));
        builder.pad_id(tokenizer.pad_id().map(TknzTokenId::as_u32));
        builder.unk_id(tokenizer.unk_id().map(TknzTokenId::as_u32));
        builder.eot_id(tokenizer.eot_id().map(TknzTokenId::as_u32));
        builder.build()
    }
}

#[cfg(test)]
mod tests {
    use tknz::BpeConfig;
    use tknz::BpeModel;
    use tknz::Decoder;
    use tknz::PreTokenizer;
    use tknz::TokenKind;
    use tknz::Tokenizer;
    use tknz::Vocab;

    use super::*;
    use crate::TokenEntry;

    struct SampleTokenizer {
        tok: Tokenizer,
        unk: TokenId,
        bos: TokenId,
        eos: TokenId,
        tool_call: TokenId,
        user_word: TokenId,
        unused: TokenId,
        space_a: TokenId,
    }

    fn sample_tokenizer() -> SampleTokenizer {
        let mut vb = Vocab::builder();
        let unk = vb.add_token("<unk>", TokenKind::Unknown, None).unwrap();
        let bos = vb.add_token("<s>", TokenKind::Control, None).unwrap();
        let eos = vb.add_token("</s>", TokenKind::Control, None).unwrap();
        let tool_call = vb
            .add_token("<tool_call>", TokenKind::UserDefined, None)
            .unwrap();
        let user_word = vb.add_token("hello", TokenKind::UserDefined, None).unwrap();
        let unused = vb.add_token("<unused0>", TokenKind::Unused, None).unwrap();
        let space_a = vb.add_token("\u{0120}a", TokenKind::Normal, None).unwrap();
        vb.add_token("a", TokenKind::Normal, None).unwrap();
        let vocab = vb.build().unwrap();

        let model = BpeModel::new::<&str>(vocab, &[], BpeConfig::default()).unwrap();
        let tok = Tokenizer::builder(model)
            .pre_tokenizer(Some(PreTokenizer::byte_level(false, false)))
            .decoder(Decoder::ByteLevel)
            .bos_id(Some(bos))
            .eos_id(Some(eos))
            .unk_id(Some(unk))
            .build()
            .unwrap();

        SampleTokenizer {
            tok,
            unk: unk.as_u32(),
            bos: bos.as_u32(),
            eos: eos.as_u32(),
            tool_call: tool_call.as_u32(),
            user_word: user_word.as_u32(),
            unused: unused.as_u32(),
            space_a: space_a.as_u32(),
        }
    }

    #[test]
    fn from_tknz_builds_trie_with_specials_bytes_and_padded_vocab() {
        let s = sample_tokenizer();
        let trie = TokenTrie::from_tknz(&s.tok, 12, &[s.eos, s.eos]).unwrap();

        assert_eq!(trie.vocab_size(), 12);
        assert_eq!(trie.eos_ids(), &[s.eos]);
        assert_eq!(trie.bos_id(), Some(s.bos));
        assert_eq!(trie.unk_id(), Some(s.unk));

        // Control/Unknown and <...> UserDefined tokens become special tokens.
        assert!(trie.is_special(s.unk));
        assert!(trie.is_special(s.bos));
        assert!(trie.is_special(s.eos));
        assert!(trie.is_special(s.tool_call));
        assert_eq!(trie.special_token_id("<tool_call>"), Some(s.tool_call));
        assert_eq!(trie.token_bytes(s.tool_call), None);

        // Non-<...> UserDefined token stays a normal byte token.
        assert!(trie.is_normal(s.user_word));
        assert_eq!(trie.token_bytes(s.user_word), Some(&b"hello"[..]));
        assert_eq!(trie.lookup_exact(b"hello"), &[s.user_word]);

        // ByteLevel `Ġa` decodes to ` a`.
        assert_eq!(trie.token_bytes(s.space_a), Some(&b" a"[..]));
        assert_eq!(trie.lookup_exact(b" a"), &[s.space_a]);

        // Unused and padded slots are TokenEntry::Unused.
        assert!(trie.is_unused(s.unused));
        for padded_id in 8..12 {
            assert_eq!(trie.token_entry(padded_id), Some(TokenEntry::Unused));
        }
    }

    #[test]
    fn from_tknz_rejects_too_small_vocab_or_eos_in_padding_tail() {
        let s = sample_tokenizer();
        let small = TokenTrie::from_tknz(&s.tok, s.tok.vocab_size() - 1, &[]).unwrap_err();
        assert!(matches!(small, Error::InvalidVocab { .. }));

        // EOS pointing into padding slot must be rejected even though vocab_size is larger.
        let tail_eos = TokenTrie::from_tknz(&s.tok, 12, &[9]).unwrap_err();
        assert!(matches!(tail_eos, Error::InvalidVocab { .. }));
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn from_tknz_rejects_vocab_size_above_u32_max_without_allocating() {
        let s = sample_tokenizer();
        let err = TokenTrie::from_tknz(&s.tok, (u32::MAX as usize) + 1, &[]).unwrap_err();
        assert!(matches!(err, Error::InvalidVocab { .. }));
        assert!(err.to_string().contains("u32::MAX"));
    }
}
