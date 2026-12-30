//! Compact bitset token mask with fail-closed logit application.

use std::iter::FusedIterator;

use crate::TokenId;

/// Bitset over `0..vocab_size` representing which token IDs are permitted at a decode step.
///
/// Unused trailing bits in the final `u64` word (when `vocab_size` is not a multiple of 64) are
/// always kept cleared so [`Self::count_allowed`], [`Self::single_allowed`],
/// [`Self::iter_allowed`], and equality remain exact.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenMask {
    words: Vec<u64>,
    vocab_size: usize,
}

impl TokenMask {
    /// Creates a [`TokenMask`] covering `0..vocab_size` with all tokens initially disallowed.
    #[must_use]
    pub fn new(vocab_size: usize) -> Self {
        Self {
            words: vec![0; vocab_size.div_ceil(64)],
            vocab_size,
        }
    }

    /// Creates a [`TokenMask`] covering `0..vocab_size` with all tokens initially allowed.
    #[must_use]
    pub fn all_allowed(vocab_size: usize) -> Self {
        let mut mask = Self::new(vocab_size);
        mask.allow_all();
        mask
    }

    /// Returns the number of token IDs covered by this mask.
    #[must_use]
    pub const fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Disallows all tokens in the mask.
    pub fn clear(&mut self) {
        self.words.fill(0);
    }

    /// Allows every token in `0..self.vocab_size()`.
    pub fn allow_all(&mut self) {
        self.words.fill(u64::MAX);
        self.mask_unused_tail_bits();
    }

    /// Marks `id` as allowed if `id` is within `0..self.vocab_size()`.
    ///
    /// Out-of-range IDs are ignored so callers can never widen the mask past `vocab_size`.
    pub fn allow(&mut self, id: TokenId) {
        let idx = id as usize;
        if idx < self.vocab_size {
            self.words[idx / 64] |= 1u64 << (idx % 64);
        }
    }

    /// Marks `id` as disallowed if `id` is within `0..self.vocab_size()`.
    pub fn disallow(&mut self, id: TokenId) {
        let idx = id as usize;
        if idx < self.vocab_size {
            self.words[idx / 64] &= !(1u64 << (idx % 64));
        }
    }

    /// Returns `true` if `id` is within `0..self.vocab_size()` and marked allowed.
    #[must_use]
    pub fn is_allowed(&self, id: TokenId) -> bool {
        let idx = id as usize;
        idx < self.vocab_size && ((self.words[idx / 64] >> (idx % 64)) & 1) != 0
    }

    /// Returns `true` if no token is allowed.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.words.iter().all(|&word| word == 0)
    }

    /// Returns the total number of allowed tokens in `0..self.vocab_size()`.
    #[must_use]
    pub fn count_allowed(&self) -> usize {
        self.words
            .iter()
            .map(|word| word.count_ones() as usize)
            .sum()
    }

    /// Returns the sole allowed [`TokenId`] if exactly one token is allowed, otherwise `None`.
    #[must_use]
    pub fn single_allowed(&self) -> Option<TokenId> {
        let mut found: Option<TokenId> = None;
        for (word_idx, &word) in self.words.iter().enumerate() {
            if word == 0 {
                continue;
            }
            if found.is_some() || word.count_ones() != 1 {
                return None;
            }
            let raw = word_idx * 64 + word.trailing_zeros() as usize;
            found = TokenId::try_from(raw).ok();
            found?;
        }
        found
    }

    /// Iterates over all allowed [`TokenId`]s in ascending order.
    pub fn iter_allowed(&self) -> AllowedIter<'_> {
        AllowedIter {
            words: &self.words,
            word_idx: 0,
            current_word: self.words.first().copied().unwrap_or(0),
        }
    }

    /// Applies this mask in place to `logits`, setting disallowed entries to `f32::NEG_INFINITY`.
    ///
    /// Application is fail-closed on padded logit tables: when `logits.len() > self.vocab_size()`,
    /// every slot in `logits[self.vocab_size()..]` is forced to `f32::NEG_INFINITY`. When
    /// `logits.len() < self.vocab_size()`, masking stops safely at `logits.len()`.
    pub fn apply_logits(&self, logits: &mut [f32]) {
        let covered = logits.len().min(self.vocab_size);
        for (chunk, &word) in logits[..covered].chunks_mut(64).zip(self.words.iter()) {
            if word == u64::MAX {
                continue;
            }
            if word == 0 {
                chunk.fill(f32::NEG_INFINITY);
                continue;
            }
            for (bit, logit) in chunk.iter_mut().enumerate() {
                if ((word >> bit) & 1) == 0 {
                    *logit = f32::NEG_INFINITY;
                }
            }
        }
        if logits.len() > covered {
            logits[covered..].fill(f32::NEG_INFINITY);
        }
    }

    fn mask_unused_tail_bits(&mut self) {
        let rem = self.vocab_size % 64;
        if rem != 0 {
            if let Some(last) = self.words.last_mut() {
                *last &= (1u64 << rem) - 1;
            }
        }
    }
}

/// Iterator over allowed [`TokenId`]s in a [`TokenMask`], yielded in ascending order.
#[derive(Debug, Clone)]
pub struct AllowedIter<'a> {
    words: &'a [u64],
    word_idx: usize,
    current_word: u64,
}

impl Iterator for AllowedIter<'_> {
    type Item = TokenId;

    fn next(&mut self) -> Option<Self::Item> {
        while self.current_word == 0 {
            self.word_idx += 1;
            let &next_word = self.words.get(self.word_idx)?;
            self.current_word = next_word;
        }
        let bit = self.current_word.trailing_zeros() as usize;
        self.current_word &= self.current_word - 1;
        let raw = self.word_idx * 64 + bit;
        TokenId::try_from(raw).ok()
    }
}

impl FusedIterator for AllowedIter<'_> {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_vocab_mask_is_always_empty_and_masks_all_logits() {
        let mut mask = TokenMask::new(0);
        assert_eq!(mask.vocab_size(), 0);
        assert!(mask.is_empty());
        assert_eq!(mask.count_allowed(), 0);
        assert_eq!(mask.single_allowed(), None);
        assert_eq!(
            mask.iter_allowed().collect::<Vec<_>>(),
            Vec::<TokenId>::new()
        );

        mask.allow(0);
        mask.allow_all();
        assert!(mask.is_empty());
        assert!(!mask.is_allowed(0));
        assert_eq!(mask.count_allowed(), 0);

        let mut logits = [1.0_f32, -2.5, 0.0];
        mask.apply_logits(&mut logits);
        assert_eq!(logits, [f32::NEG_INFINITY; 3]);

        let mut empty_logits: [f32; 0] = [];
        mask.apply_logits(&mut empty_logits);
    }

    #[test]
    fn non_multiple_of_64_tail_bits_stay_cleared() {
        let vocab_size = 130;
        let mut mask = TokenMask::all_allowed(vocab_size);
        assert_eq!(mask.count_allowed(), vocab_size);
        assert!(!mask.is_empty());
        assert!(mask.is_allowed(0));
        assert!(mask.is_allowed(129));
        assert!(!mask.is_allowed(130));
        assert!(!mask.is_allowed(191));

        // Out-of-bounds allow must be ignored.
        mask.allow(130);
        mask.allow(u32::MAX);
        assert_eq!(mask.count_allowed(), vocab_size);
        assert!(!mask.is_allowed(130));

        let collected: Vec<TokenId> = mask.iter_allowed().collect();
        assert_eq!(collected.len(), vocab_size);
        assert_eq!(collected.first().copied(), Some(0));
        assert_eq!(collected.last().copied(), Some(129));

        mask.clear();
        assert!(mask.is_empty());
        assert_eq!(mask.count_allowed(), 0);
        assert_eq!(mask.single_allowed(), None);
    }

    #[test]
    fn allow_disallow_single_and_iter_work_across_words() {
        let mut mask = TokenMask::new(200);
        assert_eq!(mask.single_allowed(), None);

        mask.allow(65);
        assert_eq!(mask.single_allowed(), Some(65));
        assert_eq!(mask.count_allowed(), 1);
        assert!(mask.is_allowed(65));
        assert!(!mask.is_allowed(64));

        mask.allow(64);
        assert_eq!(mask.single_allowed(), None);
        mask.disallow(64);
        assert_eq!(mask.single_allowed(), Some(65));

        mask.allow(0);
        mask.allow(199);
        assert_eq!(mask.single_allowed(), None);
        assert_eq!(mask.count_allowed(), 3);
        assert_eq!(mask.iter_allowed().collect::<Vec<_>>(), vec![0, 65, 199]);

        mask.disallow(0);
        mask.disallow(199);
        mask.disallow(999);
        assert_eq!(mask.single_allowed(), Some(65));
        assert_eq!(mask.iter_allowed().collect::<Vec<_>>(), vec![65]);
    }

    #[test]
    fn apply_logits_masks_disallowed_and_padded_tail_fail_closed() {
        let mut mask = TokenMask::new(70);
        mask.allow(1);
        mask.allow(64);
        mask.allow(69);

        let mut logits: Vec<f32> = (0..100).map(|i| i as f32).collect();
        mask.apply_logits(&mut logits);

        for (idx, &val) in logits.iter().enumerate() {
            if matches!(idx, 1 | 64 | 69) {
                assert_eq!(val, idx as f32, "allowed token {idx} was altered");
            } else {
                assert_eq!(
                    val,
                    f32::NEG_INFINITY,
                    "disallowed or tail slot {idx} was not masked"
                );
            }
        }
    }

    #[test]
    fn apply_logits_handles_shorter_logit_slice_without_panicking() {
        let mut mask = TokenMask::new(130);
        mask.allow(2);
        mask.allow(100);

        let mut short_logits = [0.5_f32, 1.5, 2.5, 3.5];
        mask.apply_logits(&mut short_logits);
        assert_eq!(
            short_logits,
            [f32::NEG_INFINITY, f32::NEG_INFINITY, 2.5, f32::NEG_INFINITY,]
        );
    }

    #[test]
    fn apply_logits_handles_all_allowed_and_all_cleared_chunks() {
        let mut mask = TokenMask::all_allowed(70);
        let mut logits = vec![1.25_f32; 75];
        mask.apply_logits(&mut logits);
        assert!(logits[..70].iter().all(|&v| v == 1.25));
        assert!(logits[70..].iter().all(|&v| v == f32::NEG_INFINITY));

        mask.clear();
        let mut logits2 = vec![1.25_f32; 75];
        mask.apply_logits(&mut logits2);
        assert!(logits2.iter().all(|&v| v == f32::NEG_INFINITY));
    }
}
