//! Exact UTF-8 byte-range compiler for Unicode scalar ranges.
//!
//! Converts sorted Unicode scalar ranges (`char..=char`) into minimal sequences of 1-to-4
//! inclusive byte ranges (`u8..=u8`) that accept the exact valid UTF-8 encodings of those
//! scalars and reject surrogates, overlong encodings, and invalid UTF-8 sequences.

use crate::regex::parse::CharClass;

/// Inclusive byte range `start..=end`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ByteRange {
    pub start: u8,
    pub end: u8,
}

impl ByteRange {
    pub const fn new(start: u8, end: u8) -> Self {
        Self { start, end }
    }

    #[cfg(test)]
    pub const fn matches(self, byte: u8) -> bool {
        self.start <= byte && byte <= self.end
    }
}

/// A 1-to-4 byte sequence of inclusive byte ranges representing a contiguous UTF-8 scalar span.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Utf8Sequence {
    bytes: [ByteRange; 4],
    len: u8,
}

impl Utf8Sequence {
    fn from_slice(slice: &[ByteRange]) -> Self {
        debug_assert!(!slice.is_empty() && slice.len() <= 4);
        let mut bytes = [ByteRange::new(0, 0); 4];
        bytes[..slice.len()].copy_from_slice(slice);
        Self {
            bytes,
            len: slice.len() as u8,
        }
    }

    /// Returns the active byte ranges (length `1..=4`).
    pub fn as_slice(&self) -> &[ByteRange] {
        &self.bytes[..usize::from(self.len)]
    }

    #[cfg(test)]
    pub fn matches(&self, input: &[u8]) -> bool {
        let slice = self.as_slice();
        slice.len() == input.len()
            && slice
                .iter()
                .zip(input.iter())
                .all(|(range, &byte)| range.matches(byte))
    }
}

/// Compiles all ranges in `class` into minimal UTF-8 byte-range sequences.
pub fn compile_char_class(class: &CharClass) -> Vec<Utf8Sequence> {
    let mut out = Vec::new();
    for &range in class.ranges() {
        compile_char_range(range.start, range.end, &mut out);
    }
    out
}

/// Appends the minimal UTF-8 byte-range sequences covering `start..=end` to `out`.
pub fn compile_char_range(start: char, end: char, out: &mut Vec<Utf8Sequence>) {
    if start > end {
        return;
    }
    let mut stack = vec![(u32::from(start), u32::from(end))];

    while let Some((s, e)) = stack.pop() {
        // 1. Exclude UTF-16 surrogate code points (U+D800..=U+DFFF).
        if s <= 0xD7FF && e >= 0xE000 {
            stack.push((0xE000, e));
            stack.push((s, 0xD7FF));
            continue;
        }
        if (0xD800..=0xDFFF).contains(&s) && (0xD800..=0xDFFF).contains(&e) {
            continue;
        }

        // 2. Split across UTF-8 encoded length boundaries.
        if let Some(split) = utf8_len_split(s, e) {
            stack.push((split + 1, e));
            stack.push((s, split));
            continue;
        }

        // 3. Single-byte ASCII needs no continuation-byte splitting.
        if e <= 0x7F {
            out.push(Utf8Sequence::from_slice(&[ByteRange::new(
                s as u8, e as u8,
            )]));
            continue;
        }

        // 4. Peel off unaligned prefix/suffix spans at 6-bit continuation boundaries.
        let mut did_split = false;
        for shift in 1..4u32 {
            let mask = (1u32 << (6 * shift)) - 1;
            if (s & !mask) != (e & !mask) {
                if (s & mask) != 0 {
                    let mid = s | mask;
                    stack.push((mid + 1, e));
                    stack.push((s, mid));
                    did_split = true;
                    break;
                }
                if (e & mask) != mask {
                    let mid = e & !mask;
                    stack.push((mid, e));
                    stack.push((s, mid - 1));
                    did_split = true;
                    break;
                }
            }
        }
        if did_split {
            continue;
        }

        // 5. Aligned range of uniform UTF-8 length: encode endpoints directly.
        let mut s_buf = [0u8; 4];
        let mut e_buf = [0u8; 4];
        let Some(s_ch) = char::from_u32(s) else {
            continue;
        };
        let Some(e_ch) = char::from_u32(e) else {
            continue;
        };
        let s_bytes = s_ch.encode_utf8(&mut s_buf).as_bytes();
        let e_bytes = e_ch.encode_utf8(&mut e_buf).as_bytes();
        debug_assert_eq!(s_bytes.len(), e_bytes.len());

        let mut ranges = [ByteRange::new(0, 0); 4];
        for i in 0..s_bytes.len() {
            ranges[i] = ByteRange::new(s_bytes[i], e_bytes[i]);
        }
        out.push(Utf8Sequence::from_slice(&ranges[..s_bytes.len()]));
    }
}

/// If `s..=e` crosses a UTF-8 byte-length boundary, returns the highest scalar in `s`'s length band.
const fn utf8_len_split(s: u32, e: u32) -> Option<u32> {
    const MAX_1: u32 = 0x007F;
    const MAX_2: u32 = 0x07FF;
    const MAX_3: u32 = 0xFFFF;

    if s <= MAX_1 && e > MAX_1 {
        Some(MAX_1)
    } else if s <= MAX_2 && e > MAX_2 {
        Some(MAX_2)
    } else if s <= MAX_3 && e > MAX_3 {
        Some(MAX_3)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matches_any(seqs: &[Utf8Sequence], bytes: &[u8]) -> bool {
        seqs.iter().any(|seq| seq.matches(bytes))
    }

    #[test]
    fn full_unicode_range_accepts_every_valid_scalar_and_rejects_invalid_utf8() {
        let all = CharClass::dot(true);
        let seqs = compile_char_class(&all);

        // Every valid Unicode scalar must match exactly one sequence.
        let mut buf = [0u8; 4];
        for cp in 0u32..=0x10_FFFF {
            let Some(ch) = char::from_u32(cp) else {
                continue;
            };
            let encoded = ch.encode_utf8(&mut buf).as_bytes();
            let count = seqs.iter().filter(|seq| seq.matches(encoded)).count();
            assert_eq!(
                count, 1,
                "U+{cp:04X} ({encoded:02X?}) matched {count} sequences"
            );
        }

        // Invalid UTF-8 sequences must never match:
        // - Lone continuation byte
        assert!(!matches_any(&seqs, &[0x80]));
        assert!(!matches_any(&seqs, &[0xBF]));
        // - Overlong 2-byte NUL (C0 80) and overlong '/' (C0 AF)
        assert!(!matches_any(&seqs, &[0xC0, 0x80]));
        assert!(!matches_any(&seqs, &[0xC0, 0xAF]));
        assert!(!matches_any(&seqs, &[0xC1, 0xBF]));
        // - Overlong 3-byte (E0 80 80 .. E0 9F BF)
        assert!(!matches_any(&seqs, &[0xE0, 0x80, 0x80]));
        assert!(!matches_any(&seqs, &[0xE0, 0x9F, 0xBF]));
        // - UTF-16 surrogates (ED A0 80 .. ED BF BF)
        assert!(!matches_any(&seqs, &[0xED, 0xA0, 0x80]));
        assert!(!matches_any(&seqs, &[0xED, 0xBF, 0xBF]));
        // - Overlong 4-byte (F0 80 80 80 .. F0 8F BF BF)
        assert!(!matches_any(&seqs, &[0xF0, 0x80, 0x80, 0x80]));
        assert!(!matches_any(&seqs, &[0xF0, 0x8F, 0xBF, 0xBF]));
        // - Past U+10FFFF (F4 90 80 80 .. F7 BF BF BF)
        assert!(!matches_any(&seqs, &[0xF4, 0x90, 0x80, 0x80]));
        assert!(!matches_any(&seqs, &[0xF5, 0x80, 0x80, 0x80]));
        assert!(!matches_any(&seqs, &[0xFF]));
    }

    #[test]
    fn cjk_and_emoji_ranges_match_exact_bounds() {
        let mut seqs = Vec::new();
        compile_char_range('\u{4E00}', '\u{9FFF}', &mut seqs);

        let mut buf = [0u8; 4];
        assert!(matches_any(
            &seqs,
            '\u{4E00}'.encode_utf8(&mut buf).as_bytes()
        ));
        assert!(matches_any(
            &seqs,
            '\u{6F22}'.encode_utf8(&mut buf).as_bytes()
        ));
        assert!(matches_any(
            &seqs,
            '\u{9FFF}'.encode_utf8(&mut buf).as_bytes()
        ));
        assert!(!matches_any(
            &seqs,
            '\u{4DFF}'.encode_utf8(&mut buf).as_bytes()
        ));
        assert!(!matches_any(
            &seqs,
            '\u{A000}'.encode_utf8(&mut buf).as_bytes()
        ));

        let mut emoji_seqs = Vec::new();
        compile_char_range('\u{1F600}', '\u{1F64F}', &mut emoji_seqs);
        assert!(matches_any(
            &emoji_seqs,
            '\u{1F600}'.encode_utf8(&mut buf).as_bytes()
        ));
        assert!(matches_any(
            &emoji_seqs,
            '\u{1F64F}'.encode_utf8(&mut buf).as_bytes()
        ));
        assert!(!matches_any(
            &emoji_seqs,
            '\u{1F5FF}'.encode_utf8(&mut buf).as_bytes()
        ));
        assert!(!matches_any(
            &emoji_seqs,
            '\u{1F650}'.encode_utf8(&mut buf).as_bytes()
        ));
    }
}
