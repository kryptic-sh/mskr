//! RFC 8259 JSON string length, pattern, format, and literal DFA builders.
//!
//! Compiles JSON-quoted string constraints (`minLength`, `maxLength`, `pattern`, `format`,
//! `const`, `enum`) into exact byte-level [`ByteDfa`]s that enforce valid UTF-8, valid JSON
//! escapes (including UTF-16 surrogate pairs), and rejection of unescaped control bytes
//! `0x00..=0x1F`.

use crate::Error;
use crate::Limits;
use crate::Result;
use crate::regex::ByteDfa;
use crate::regex::RegexOptions;

/// Standard JSON Schema `format` validators supported by `mskr`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StringFormat {
    /// RFC 3339 `full-date` (`YYYY-MM-DD`).
    Date,
    /// RFC 3339 `full-time` (`HH:MM:SS(.frac)?(Z|z|[+-]HH:MM)`).
    Time,
    /// RFC 3339 `date-time` (`YYYY-MM-DD(T|t)HH:MM:SS(.frac)?(Z|z|[+-]HH:MM)`).
    DateTime,
    /// RFC 4122 / RFC 9562 UUID (`8-4-4-4-12` hex digits).
    Uuid,
    /// Dotted-quad IPv4 address (`0.0.0.0` .. `255.255.255.255`, no leading zeros).
    Ipv4,
    /// RFC 4291 / RFC 3986 IPv6 address (full or `::`-compressed).
    Ipv6,
    /// RFC 1123 DNS hostname.
    Hostname,
    /// RFC 5322 practical email address (`local@hostname`).
    Email,
    /// RFC 3986 URI (`scheme:hier-part[?query][#fragment]`).
    Uri,
}

impl StringFormat {
    /// Parses a JSON Schema `format` name into a [`StringFormat`].
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "date" => Some(Self::Date),
            "time" => Some(Self::Time),
            "date-time" => Some(Self::DateTime),
            "uuid" => Some(Self::Uuid),
            "ipv4" => Some(Self::Ipv4),
            "ipv6" => Some(Self::Ipv6),
            "hostname" => Some(Self::Hostname),
            "email" => Some(Self::Email),
            "uri" => Some(Self::Uri),
            _ => None,
        }
    }

    /// Returns the unquoted regular expression pattern validating this format.
    #[must_use]
    pub const fn regex_pattern(self) -> &'static str {
        match self {
            Self::Date => DATE_PATTERN,
            Self::Time => TIME_PATTERN,
            Self::DateTime => DATE_TIME_PATTERN,
            Self::Uuid => UUID_PATTERN,
            Self::Ipv4 => IPV4_PATTERN,
            Self::Ipv6 => IPV6_PATTERN,
            Self::Hostname => HOSTNAME_PATTERN,
            Self::Email => EMAIL_PATTERN,
            Self::Uri => URI_PATTERN,
        }
    }
}

/// Combined JSON Schema string constraints (`minLength`, `maxLength`, `pattern`, `format`).
///
/// Intersecting two string schemas (for example via `allOf` or `$ref` siblings) can accumulate
/// multiple `pattern` and `format` constraints, all of which must hold simultaneously.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct StringConstraint {
    /// Optional minimum number of Unicode scalar values (`minLength`).
    pub min_length: Option<usize>,
    /// Optional maximum number of Unicode scalar values (`maxLength`).
    pub max_length: Option<usize>,
    /// ECMA-262 / JSON Schema regular expressions (`pattern`), all of which must match.
    pub patterns: Vec<String>,
    /// Standard `format` validators, all of which must match.
    pub formats: Vec<StringFormat>,
}

impl StringConstraint {
    /// Creates an unconstrained JSON string constraint.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            min_length: None,
            max_length: None,
            patterns: Vec::new(),
            formats: Vec::new(),
        }
    }

    /// Sets [`Self::min_length`], tightening if a lower minimum was already present.
    #[must_use]
    pub fn with_min_length(mut self, min: usize) -> Self {
        self.min_length = Some(self.min_length.map_or(min, |prev| prev.max(min)));
        self
    }

    /// Sets [`Self::max_length`], tightening if a higher maximum was already present.
    #[must_use]
    pub fn with_max_length(mut self, max: usize) -> Self {
        self.max_length = Some(self.max_length.map_or(max, |prev| prev.min(max)));
        self
    }

    /// Adds a `pattern` constraint (deduplicated).
    #[must_use]
    pub fn with_pattern(mut self, pattern: impl Into<String>) -> Self {
        let pat = pattern.into();
        if !self.patterns.iter().any(|existing| existing == &pat) {
            self.patterns.push(pat);
        }
        self
    }

    /// Adds a `format` constraint (deduplicated).
    #[must_use]
    pub fn with_format(mut self, format: StringFormat) -> Self {
        if !self.formats.contains(&format) {
            self.formats.push(format);
        }
        self
    }

    /// Returns `true` if `min_length > max_length`, making the constraint trivially unsatisfiable.
    #[must_use]
    pub const fn is_trivially_empty(&self) -> bool {
        match (self.min_length, self.max_length) {
            (Some(min), Some(max)) => min > max,
            _ => false,
        }
    }

    /// Intersects two [`StringConstraint`]s by tightening length bounds and combining all
    /// `pattern` and `format` constraints deterministically.
    #[must_use]
    pub fn intersect(&self, other: &Self) -> Self {
        let min_length = match (self.min_length, other.min_length) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (a, b) => a.or(b),
        };
        let max_length = match (self.max_length, other.max_length) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        let mut patterns = self.patterns.clone();
        for pat in &other.patterns {
            if !patterns.iter().any(|existing| existing == pat) {
                patterns.push(pat.clone());
            }
        }
        let mut formats = self.formats.clone();
        for &fmt in &other.formats {
            if !formats.contains(&fmt) {
                formats.push(fmt);
            }
        }
        Self {
            min_length,
            max_length,
            patterns,
            formats,
        }
    }
}

/// Single JSON string character unit (1 Unicode scalar value):
/// - Unescaped UTF-8 scalar excluding `0x00..=0x1F`, `"`, `\`,
/// - Simple escape (`\"`, `\\`, `\/`, `\b`, `\f`, `\n`, `\r`, `\t`),
/// - Non-surrogate BMP escape (`\uXXXX` outside `D800..=DFFF`),
/// - Valid UTF-16 surrogate pair (`\uD800..\uDBFF` followed by `\uDC00..\uDFFF`).
const JSON_CHAR_PATTERN: &str = concat!(
    "(",
    "[^\\x00-\\x1F\"\\\\]",
    "|\\\\[\"\\\\/bfnrt]",
    "|\\\\u([0-9A-Ca-c][0-9A-Fa-f]{3}|[Dd][0-7][0-9A-Fa-f]{2}|[EeFf][0-9A-Fa-f]{3})",
    "|\\\\u[Dd][89AaBb][0-9A-Fa-f]{2}\\\\u[Dd][CcDdEeFf][0-9A-Fa-f]{2}",
    ")"
);

const DATE_PATTERN: &str = concat!(
    "[0-9]{4}-(",
    "(0[13578]|1[02])-(0[1-9]|[12][0-9]|3[01])",
    "|(0[469]|11)-(0[1-9]|[12][0-9]|30)",
    "|02-(0[1-9]|[12][0-9])",
    ")"
);

const TIME_PATTERN: &str = concat!(
    "([01][0-9]|2[0-3]):[0-5][0-9]:([0-5][0-9]|60)",
    "(\\.[0-9]+)?",
    "([Zz]|[+-]([01][0-9]|2[0-3]):[0-5][0-9])"
);

const DATE_TIME_PATTERN: &str = concat!(
    "[0-9]{4}-(",
    "(0[13578]|1[02])-(0[1-9]|[12][0-9]|3[01])",
    "|(0[469]|11)-(0[1-9]|[12][0-9]|30)",
    "|02-(0[1-9]|[12][0-9])",
    ")[Tt]",
    "([01][0-9]|2[0-3]):[0-5][0-9]:([0-5][0-9]|60)",
    "(\\.[0-9]+)?",
    "([Zz]|[+-]([01][0-9]|2[0-3]):[0-5][0-9])"
);

const UUID_PATTERN: &str =
    "[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}";

const IPV4_PATTERN: &str = concat!(
    "(25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])\\.",
    "(25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])\\.",
    "(25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])\\.",
    "(25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])"
);

// RFC 4291 / 3986 IPv6 (8 groups or `::`-compressed forms).
const IPV6_PATTERN: &str = concat!(
    "(",
    "([0-9a-fA-F]{1,4}:){7}[0-9a-fA-F]{1,4}",
    "|([0-9a-fA-F]{1,4}:){1,7}:",
    "|([0-9a-fA-F]{1,4}:){1,6}:[0-9a-fA-F]{1,4}",
    "|([0-9a-fA-F]{1,4}:){1,5}(:[0-9a-fA-F]{1,4}){1,2}",
    "|([0-9a-fA-F]{1,4}:){1,4}(:[0-9a-fA-F]{1,4}){1,3}",
    "|([0-9a-fA-F]{1,4}:){1,3}(:[0-9a-fA-F]{1,4}){1,4}",
    "|([0-9a-fA-F]{1,4}:){1,2}(:[0-9a-fA-F]{1,4}){1,5}",
    "|[0-9a-fA-F]{1,4}:(:[0-9a-fA-F]{1,4}){1,6}",
    "|:((:[0-9a-fA-F]{1,4}){1,7}|:)",
    ")"
);

const HOSTNAME_PATTERN: &str = concat!(
    "[a-zA-Z0-9]([a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?",
    "(\\.[a-zA-Z0-9]([a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?)*"
);

const EMAIL_PATTERN: &str = concat!(
    "[a-zA-Z0-9.!#$%&'*+/=?^_`{|}~-]+",
    "@",
    "[a-zA-Z0-9]([a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?",
    "(\\.[a-zA-Z0-9]([a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?)*"
);

const URI_PATTERN: &str = concat!(
    "[a-zA-Z][a-zA-Z0-9+.-]*:",
    "(//[a-zA-Z0-9._~%!$&'()*+,;=:@-]*(/[a-zA-Z0-9._~%!$&'()*+,;=:@-]*)*",
    "|/?[a-zA-Z0-9._~%!$&'()*+,;=:@-]+(/[a-zA-Z0-9._~%!$&'()*+,;=:@-]*)*)?",
    "(\\?[a-zA-Z0-9._~%!$&'()*+,;=:@/?-]*)?",
    "(#[a-zA-Z0-9._~%!$&'()*+,;=:@/?-]*)?"
);

/// Compiles a [`StringConstraint`] into an exact RFC 8259 JSON-quoted string [`ByteDfa`].
///
/// # Errors
///
/// Returns [`Error::InvalidRegex`] if `constraint.pattern` is invalid, or
/// [`Error::BudgetExceeded`] if compiling or intersecting the DFA exceeds `limits`.
pub fn compile_string_dfa(constraint: &StringConstraint, limits: Limits) -> Result<ByteDfa> {
    if constraint.is_trivially_empty() {
        return Ok(ByteDfa::empty());
    }

    let mut dfa =
        compile_json_string_length_dfa(constraint.min_length, constraint.max_length, limits)?;

    for &format in &constraint.formats {
        let fmt_pat = format!("\"{}\"", format.regex_pattern());
        let fmt_dfa = ByteDfa::compile(&fmt_pat, RegexOptions::new(), limits)?;
        dfa = dfa.intersect(&fmt_dfa, limits)?;
    }

    for pattern in &constraint.patterns {
        let pat_dfa = compile_json_string_pattern_dfa(pattern, limits)?;
        dfa = dfa.intersect(&pat_dfa, limits)?;
    }

    Ok(dfa)
}

/// Compiles an RFC 8259 JSON string DFA enforcing Unicode scalar `min_length` and `max_length`.
fn compile_json_string_length_dfa(
    min_length: Option<usize>,
    max_length: Option<usize>,
    limits: Limits,
) -> Result<ByteDfa> {
    let min = min_length.unwrap_or(0);
    if min > limits.max_dfa_states {
        return Err(Error::budget_exceeded(
            "max_dfa_states",
            limits.max_dfa_states,
        ));
    }
    if let Some(max) = max_length {
        if max > limits.max_dfa_states {
            return Err(Error::budget_exceeded(
                "max_dfa_states",
                limits.max_dfa_states,
            ));
        }
    }

    let pat = match (min, max_length) {
        (0, None) => format!("\"{JSON_CHAR_PATTERN}*\""),
        (1, None) => format!("\"{JSON_CHAR_PATTERN}+\""),
        (m, None) => format!("\"{JSON_CHAR_PATTERN}{{{m},}}\""),
        (0, Some(0)) => String::from("\"\""),
        (m, Some(n)) if m == n => format!("\"{JSON_CHAR_PATTERN}{{{m}}}\""),
        (m, Some(n)) => format!("\"{JSON_CHAR_PATTERN}{{{m},{n}}}\""),
    };

    ByteDfa::compile(
        &pat,
        RegexOptions::new().with_dot_matches_new_line(true),
        limits,
    )
}

/// Compiles a JSON Schema `pattern` (unanchored by default unless `^`/`$` are present) into a
/// raw UTF-8 string [`ByteDfa`] (without JSON quotes or JSON escape lifting).
///
/// Used both as the inner automaton for [`compile_json_string_pattern_dfa`] and to match
/// `patternProperties` regexes against literal `properties` keys.
pub(crate) fn compile_unanchored_pattern_dfa(pattern: &str, limits: Limits) -> Result<ByteDfa> {
    let branches = split_top_level_alt(pattern);
    let mut full = String::with_capacity(pattern.len() + branches.len() * 16);
    if branches.len() > 1 {
        full.push('(');
    }
    for (idx, branch) in branches.iter().enumerate() {
        if idx > 0 {
            full.push('|');
        }
        let (anchored_start, body) = match branch.strip_prefix('^') {
            Some(rest) => (true, rest),
            None => (false, *branch),
        };
        let (anchored_end, body) = match strip_unescaped_dollar(body) {
            Some(rest) => (true, rest),
            None => (false, body),
        };
        if !anchored_start {
            full.push_str("(.|\\n)*");
        }
        full.push('(');
        full.push_str(body);
        full.push(')');
        if !anchored_end {
            full.push_str("(.|\\n)*");
        }
    }
    if branches.len() > 1 {
        full.push(')');
    }

    ByteDfa::compile(&full, RegexOptions::new(), limits)
}

/// Compiles a JSON Schema `pattern` (unanchored by default unless `^`/`$` are present) into a
/// JSON-quoted string DFA.
///
/// Splits top-level `|` alternations so anchors apply per branch (e.g. `^foo|bar$`), and
/// compiles with `dot_matches_new_line = false` to match ECMA-262 / JSON Schema semantics where
/// `.` excludes `\n`.
fn compile_json_string_pattern_dfa(pattern: &str, limits: Limits) -> Result<ByteDfa> {
    let inner = compile_unanchored_pattern_dfa(pattern, limits)?;
    inner.lift_to_json_string(limits)
}

/// Splits `pattern` on top-level `|` alternations outside `(...)`, `[...]`, and `\` escapes.
fn split_top_level_alt(pattern: &str) -> Vec<&str> {
    let bytes = pattern.as_bytes();
    let mut parts = Vec::new();
    let mut start = 0usize;
    let mut depth = 0usize;
    let mut in_class = false;
    let mut class_first = false;
    let mut i = 0usize;

    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\\' {
            i = (i + 2).min(bytes.len());
            class_first = false;
            continue;
        }
        if in_class {
            if b == b']' && !class_first {
                in_class = false;
            } else if class_first && b == b'^' {
                // `[^]` keeps `]` literal on the immediately following position.
                i += 1;
                continue;
            } else {
                class_first = false;
            }
            i += 1;
            continue;
        }
        match b {
            b'[' => {
                in_class = true;
                class_first = true;
            }
            b'(' => {
                depth += 1;
            }
            b')' => {
                depth = depth.saturating_sub(1);
            }
            b'|' if depth == 0 => {
                parts.push(&pattern[start..i]);
                start = i + 1;
            }
            _ => {}
        }
        i += 1;
    }
    parts.push(&pattern[start..]);
    parts
}

fn strip_unescaped_dollar(s: &str) -> Option<&str> {
    let without = s.strip_suffix('$')?;
    let backslashes = without.bytes().rev().take_while(|&b| b == b'\\').count();
    if backslashes % 2 == 0 {
        Some(without)
    } else {
        None
    }
}

/// Encodes `value` as a canonical RFC 8259 JSON string literal (including surrounding `"`).
#[must_use]
pub fn encode_json_string_literal(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    out.push('"');
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Compiles an exact JSON string literal (`const`) into a [`ByteDfa`].
///
/// # Errors
///
/// Returns [`Error::BudgetExceeded`] if the literal exceeds `limits.max_dfa_states` or
/// `limits.max_compile_fuel`.
pub fn compile_json_string_literal(value: &str, limits: Limits) -> Result<ByteDfa> {
    let encoded = encode_json_string_literal(value);
    ByteDfa::from_literal(encoded.as_bytes(), limits)
}

/// Compiles a finite set of exact JSON string literals (`enum`) into a single [`ByteDfa`].
///
/// # Errors
///
/// Returns [`Error::BudgetExceeded`] if the union DFA exceeds `limits.max_dfa_states` or
/// `limits.max_compile_fuel`.
pub fn compile_json_string_enum(values: &[&str], limits: Limits) -> Result<ByteDfa> {
    let mut iter = values.iter();
    let Some(&first) = iter.next() else {
        return Ok(ByteDfa::empty());
    };
    let mut acc = compile_json_string_literal(first, limits)?;
    for &val in iter {
        let next = compile_json_string_literal(val, limits)?;
        acc = acc.union(&next, limits)?;
    }
    Ok(acc)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_string_accepts_escapes_surrogates_and_rejects_raw_controls() {
        let limits = Limits::new();
        let dfa = compile_string_dfa(&StringConstraint::new(), limits).unwrap();

        assert!(dfa.is_match(br#""""#));
        assert!(dfa.is_match(br#""hello world""#));
        assert!(dfa.is_match(br#""\"\\\/\b\f\n\r\t""#));
        assert!(dfa.is_match(br#""\u0041\u00e9\u4E2D""#));
        // Valid UTF-16 surrogate pair for U+1F600 (😀): `\uD83D\uDE00`.
        assert!(dfa.is_match(br#""\uD83D\uDE00""#));
        // Direct UTF-8 multi-byte scalar.
        assert!(dfa.is_match("\"café 🚀\"".as_bytes()));

        // Reject unescaped control chars `0x00..=0x1F`.
        assert!(!dfa.is_match(b"\"a\nb\""));
        assert!(!dfa.is_match(b"\"a\tb\""));
        assert!(!dfa.is_match(b"\"a\x00b\""));
        assert!(!dfa.is_match(b"\"a\x1fb\""));
        // Reject invalid escapes and lone surrogates.
        assert!(!dfa.is_match(br#""\x41""#));
        assert!(!dfa.is_match(br#""\uD83D""#));
        assert!(!dfa.is_match(br#""\uDE00""#));
        assert!(!dfa.is_match(br#""\uD83D\u0041""#));
    }

    #[test]
    fn min_and_max_length_count_unicode_scalars_across_utf8_and_escapes() {
        let limits = Limits::new();
        let c = StringConstraint::new()
            .with_min_length(2)
            .with_max_length(3);
        let dfa = compile_string_dfa(&c, limits).unwrap();

        // 1 scalar -> reject.
        assert!(!dfa.is_match(br#""a""#));
        assert!(!dfa.is_match("\"🚀\"".as_bytes()));
        assert!(!dfa.is_match(br#""\uD83D\uDE00""#));

        // 2 scalars -> accept (ASCII, UTF-8 4-byte, simple escape, surrogate pair).
        assert!(dfa.is_match(br#""ab""#));
        assert!(dfa.is_match("\"é🚀\"".as_bytes()));
        assert!(dfa.is_match(br#""\n\t""#));
        assert!(dfa.is_match(br#""\uD83D\uDE00a""#));

        // 3 scalars -> accept.
        assert!(dfa.is_match(br#""a\u0042c""#));
        assert!(dfa.is_match("\"aé🚀\"".as_bytes()));

        // 4 scalars -> reject.
        assert!(!dfa.is_match(br#""abcd""#));
        assert!(!dfa.is_match(br#""a\nb\tc""#));
    }

    #[test]
    fn unsatisfiable_string_length_is_empty() {
        let limits = Limits::new();
        let c = StringConstraint::new()
            .with_min_length(5)
            .with_max_length(2);
        let dfa = compile_string_dfa(&c, limits).unwrap();
        assert!(dfa.is_empty());
    }

    #[test]
    fn format_validators_match_valid_and_reject_invalid_values() {
        let limits = Limits::new();

        let date_dfa = compile_string_dfa(
            &StringConstraint::new().with_format(StringFormat::Date),
            limits,
        )
        .unwrap();
        assert!(date_dfa.is_match(br#""2026-12-30""#));
        assert!(date_dfa.is_match(br#""2024-02-29""#));
        assert!(!date_dfa.is_match(br#""2026-02-30""#));
        assert!(!date_dfa.is_match(br#""2026-04-31""#));
        assert!(!date_dfa.is_match(br#""2026-13-01""#));

        let dt_dfa = compile_string_dfa(
            &StringConstraint::new().with_format(StringFormat::DateTime),
            limits,
        )
        .unwrap();
        assert!(dt_dfa.is_match(br#""2026-12-30T02:24:45Z""#));
        assert!(dt_dfa.is_match(br#""2026-12-30t02:24:45.123+02:00""#));
        assert!(!dt_dfa.is_match(br#""2026-12-30 02:24:45Z""#));
        assert!(!dt_dfa.is_match(br#""2026-12-30T25:00:00Z""#));

        let uuid_dfa = compile_string_dfa(
            &StringConstraint::new().with_format(StringFormat::Uuid),
            limits,
        )
        .unwrap();
        assert!(uuid_dfa.is_match(br#""550e8400-e29b-41d4-a716-446655440000""#));
        assert!(!uuid_dfa.is_match(br#""550e8400-e29b-41d4-a716-44665544000g""#));
        assert!(!uuid_dfa.is_match(br#""550e8400e29b41d4a716446655440000""#));

        let ipv4_dfa = compile_string_dfa(
            &StringConstraint::new().with_format(StringFormat::Ipv4),
            limits,
        )
        .unwrap();
        assert!(ipv4_dfa.is_match(br#""0.0.0.0""#));
        assert!(ipv4_dfa.is_match(br#""192.168.1.255""#));
        assert!(!ipv4_dfa.is_match(br#""256.0.0.1""#));
        assert!(!ipv4_dfa.is_match(br#""01.2.3.4""#));

        let ipv6_dfa = compile_string_dfa(
            &StringConstraint::new().with_format(StringFormat::Ipv6),
            limits,
        )
        .unwrap();
        assert!(ipv6_dfa.is_match(br#""::1""#));
        assert!(ipv6_dfa.is_match(br#""2001:db8::1""#));
        assert!(ipv6_dfa.is_match(br#""2001:0db8:85a3:0000:0000:8a2e:0370:7334""#));
        assert!(!ipv6_dfa.is_match(br#""2001::db8::1""#));

        let email_dfa = compile_string_dfa(
            &StringConstraint::new().with_format(StringFormat::Email),
            limits,
        )
        .unwrap();
        assert!(email_dfa.is_match(br#""user.name+tag@example.com""#));
        assert!(!email_dfa.is_match(br#""not-an-email""#));
        assert!(!email_dfa.is_match(br#""@example.com""#));

        let uri_dfa = compile_string_dfa(
            &StringConstraint::new().with_format(StringFormat::Uri),
            limits,
        )
        .unwrap();
        assert!(uri_dfa.is_match(br#""https://example.com/path?a=1#frag""#));
        assert!(!uri_dfa.is_match(br#""no-scheme""#));
    }

    #[test]
    fn pattern_combines_with_length_and_escapes_control_chars() {
        let limits = Limits::new();
        let c = StringConstraint::new()
            .with_min_length(3)
            .with_max_length(5)
            .with_pattern("^[a-z]+[0-9]+$");
        let dfa = compile_string_dfa(&c, limits).unwrap();

        assert!(dfa.is_match(br#""ab1""#));
        assert!(dfa.is_match(br#""abc12""#));
        assert!(!dfa.is_match(br#""a1""#));
        assert!(!dfa.is_match(br#""abcd12""#));
        assert!(!dfa.is_match(br#""123""#));
    }

    #[test]
    fn const_and_enum_json_string_literals_match_exact_encoded_values() {
        let limits = Limits::new();
        let lit = compile_json_string_literal("line1\n\"q\"", limits).unwrap();
        assert!(lit.is_match(br#""line1\n\"q\"""#));
        assert!(!lit.is_match(br#""line1""#));

        let en = compile_json_string_enum(&["red", "green", "blue"], limits).unwrap();
        assert!(en.is_match(br#""red""#));
        assert!(en.is_match(br#""green""#));
        assert!(en.is_match(br#""blue""#));
        assert!(!en.is_match(br#""yellow""#));
    }

    #[test]
    fn time_hostname_unanchored_pattern_and_length_budget_behave_cleanly() {
        let limits = Limits::new();

        assert_eq!(StringFormat::from_name("date"), Some(StringFormat::Date));
        assert_eq!(StringFormat::from_name("time"), Some(StringFormat::Time));
        assert_eq!(
            StringFormat::from_name("date-time"),
            Some(StringFormat::DateTime)
        );
        assert_eq!(StringFormat::from_name("uuid"), Some(StringFormat::Uuid));
        assert_eq!(StringFormat::from_name("ipv4"), Some(StringFormat::Ipv4));
        assert_eq!(StringFormat::from_name("ipv6"), Some(StringFormat::Ipv6));
        assert_eq!(
            StringFormat::from_name("hostname"),
            Some(StringFormat::Hostname)
        );
        assert_eq!(StringFormat::from_name("email"), Some(StringFormat::Email));
        assert_eq!(StringFormat::from_name("uri"), Some(StringFormat::Uri));
        assert_eq!(StringFormat::from_name("unknown"), None);

        let time_dfa = compile_string_dfa(
            &StringConstraint::new().with_format(StringFormat::Time),
            limits,
        )
        .unwrap();
        assert!(time_dfa.is_match(br#""14:30:00Z""#));
        assert!(time_dfa.is_match(br#""23:59:60.5-05:30""#));
        assert!(!time_dfa.is_match(br#""24:00:00Z""#));

        let host_dfa = compile_string_dfa(
            &StringConstraint::new()
                .with_format(StringFormat::Hostname)
                .with_max_length(12),
            limits,
        )
        .unwrap();
        assert!(host_dfa.is_match(br#""example.com""#));
        assert!(!host_dfa.is_match(br#""too-long-hostname.example.com""#));
        assert!(!host_dfa.is_match(br#""-bad.com""#));

        // Unanchored pattern matches anywhere inside the string.
        let unanchored =
            compile_string_dfa(&StringConstraint::new().with_pattern("foo"), limits).unwrap();
        assert!(unanchored.is_match(br#""foo""#));
        assert!(unanchored.is_match(br#""123foo456""#));
        assert!(!unanchored.is_match(br#""bar""#));

        // Huge minLength enforces max_dfa_states budget cleanly.
        let tight = Limits::new().with_max_dfa_states(32);
        assert!(matches!(
            compile_string_dfa(&StringConstraint::new().with_min_length(100), tight),
            Err(Error::BudgetExceeded {
                budget: "max_dfa_states",
                limit: 32
            })
        ));
    }

    #[test]
    fn pattern_handles_top_level_alternation_anchors_and_dot_excludes_newline() {
        let limits = Limits::new();

        // Top-level alternation with per-branch anchors: `^foo|bar$`.
        let alt =
            compile_string_dfa(&StringConstraint::new().with_pattern("^foo|bar$"), limits).unwrap();
        assert!(alt.is_match(br#""foo""#));
        assert!(alt.is_match(br#""foo123""#));
        assert!(alt.is_match(br#""foo\n123""#));
        assert!(alt.is_match(br#""bar""#));
        assert!(alt.is_match(br#""123bar""#));
        assert!(alt.is_match(br#""123\nbar""#));
        assert!(!alt.is_match(br#""xfoox""#));
        assert!(!alt.is_match(br#""xbarx""#));

        // ECMA-262 / JSON Schema `.` does not match `\n`.
        let dot =
            compile_string_dfa(&StringConstraint::new().with_pattern("^a.b$"), limits).unwrap();
        assert!(dot.is_match(br#""axb""#));
        assert!(dot.is_match(br#""a b""#));
        assert!(!dot.is_match(br#""a\nb""#));
        assert!(!dot.is_match(br#""a\u000ab""#));
    }
}
