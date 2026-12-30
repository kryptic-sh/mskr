//! Exact arbitrary-precision JSON `integer` and `number` DFA compiler.
//!
//! Compiles any combination of `minimum`, `maximum`, `exclusiveMinimum`, `exclusiveMaximum`,
//! `multipleOf`, and optional [`NumberBounds`] into an exact byte-level [`ByteDfa`] without
//! converting through `f64`, `i64`, or `u32`.

use crate::Error;
use crate::Limits;
use crate::Result;
use crate::decimal::Decimal;
use crate::regex::ByteDfa;
use crate::regex::RegexOptions;

/// Inclusive or exclusive numeric bound.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Bound {
    /// Inclusive bound (`>= value` for lower, `<= value` for upper).
    Inclusive(Decimal),
    /// Exclusive bound (`> value` for lower, `< value` for upper).
    Exclusive(Decimal),
}

impl Bound {
    /// Returns the bound's exact decimal value.
    #[must_use]
    pub const fn value(&self) -> &Decimal {
        match self {
            Self::Inclusive(v) | Self::Exclusive(v) => v,
        }
    }

    /// Returns `true` if the bound is inclusive.
    #[must_use]
    pub const fn is_inclusive(&self) -> bool {
        matches!(self, Self::Inclusive(_))
    }
}

/// Optional default bounds applied to otherwise unconstrained numeric schemas.
///
/// Applied cleanly without conflicting with explicit user bounds.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct NumberBounds {
    /// Optional maximum number of integral digits (before `.`).
    pub max_integer_digits: Option<usize>,
    /// Optional maximum number of fractional digits (after `.`).
    pub max_fraction_digits: Option<usize>,
    /// Optional default inclusive minimum applied when compatible with user bounds.
    pub minimum: Option<Decimal>,
    /// Optional default inclusive maximum applied when compatible with user bounds.
    pub maximum: Option<Decimal>,
}

impl NumberBounds {
    /// Creates an empty [`NumberBounds`] with no default restrictions.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            max_integer_digits: None,
            max_fraction_digits: None,
            minimum: None,
            maximum: None,
        }
    }

    /// Sets [`Self::max_integer_digits`].
    #[must_use]
    pub const fn with_max_integer_digits(mut self, digits: usize) -> Self {
        self.max_integer_digits = Some(digits);
        self
    }

    /// Sets [`Self::max_fraction_digits`].
    #[must_use]
    pub const fn with_max_fraction_digits(mut self, digits: usize) -> Self {
        self.max_fraction_digits = Some(digits);
        self
    }

    /// Sets [`Self::minimum`].
    #[must_use]
    pub fn with_minimum(mut self, value: Decimal) -> Self {
        self.minimum = Some(value);
        self
    }

    /// Sets [`Self::maximum`].
    #[must_use]
    pub fn with_maximum(mut self, value: Decimal) -> Self {
        self.maximum = Some(value);
        self
    }
}

/// Combined JSON Schema numeric constraints for `type: "integer"` or `type: "number"`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NumberConstraint {
    /// When `true`, matches only JSON integers (`type: "integer"`); otherwise `type: "number"`.
    pub is_integer: bool,
    /// Optional lower bound (`minimum` / `exclusiveMinimum`).
    pub lower: Option<Bound>,
    /// Optional upper bound (`maximum` / `exclusiveMaximum`).
    pub upper: Option<Bound>,
    /// Optional `multipleOf` step (must be strictly positive).
    pub multiple_of: Option<Decimal>,
    /// Optional default bounds applied without conflicting with user bounds.
    pub default_bounds: Option<NumberBounds>,
}

impl NumberConstraint {
    /// Creates an unconstrained `type: "integer"` constraint.
    #[must_use]
    pub const fn integer() -> Self {
        Self {
            is_integer: true,
            lower: None,
            upper: None,
            multiple_of: None,
            default_bounds: None,
        }
    }

    /// Creates an unconstrained `type: "number"` constraint.
    #[must_use]
    pub const fn number() -> Self {
        Self {
            is_integer: false,
            lower: None,
            upper: None,
            multiple_of: None,
            default_bounds: None,
        }
    }

    /// Tightens the lower bound to at least `value` (inclusive).
    #[must_use]
    pub fn with_minimum(mut self, value: Decimal) -> Self {
        self.lower = tighten_lower(self.lower, Some(Bound::Inclusive(value)));
        self
    }

    /// Tightens the lower bound to strictly greater than `value`.
    #[must_use]
    pub fn with_exclusive_minimum(mut self, value: Decimal) -> Self {
        self.lower = tighten_lower(self.lower, Some(Bound::Exclusive(value)));
        self
    }

    /// Tightens the upper bound to at most `value` (inclusive).
    #[must_use]
    pub fn with_maximum(mut self, value: Decimal) -> Self {
        self.upper = tighten_upper(self.upper, Some(Bound::Inclusive(value)));
        self
    }

    /// Tightens the upper bound to strictly less than `value`.
    #[must_use]
    pub fn with_exclusive_maximum(mut self, value: Decimal) -> Self {
        self.upper = tighten_upper(self.upper, Some(Bound::Exclusive(value)));
        self
    }

    /// Sets `multipleOf`.
    #[must_use]
    pub fn with_multiple_of(mut self, step: Decimal) -> Self {
        self.multiple_of = Some(step);
        self
    }

    /// Sets optional [`NumberBounds`].
    #[must_use]
    pub fn with_default_bounds(mut self, bounds: NumberBounds) -> Self {
        self.default_bounds = Some(bounds);
        self
    }

    /// Intersects two [`NumberConstraint`]s using exact interval and `lcm` arithmetic.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidSchema`] if a `multipleOf` step is not strictly positive, or
    /// [`Error::BudgetExceeded`] if combining steps exceeds scale or divisor limits.
    pub fn intersect(&self, other: &Self, limits: Limits) -> Result<Self> {
        let is_integer = self.is_integer || other.is_integer;
        let lower = tighten_lower(self.lower.clone(), other.lower.clone());
        let upper = tighten_upper(self.upper.clone(), other.upper.clone());
        let scale_gap = scale_gap_budget(limits);
        let multiple_of = match (&self.multiple_of, &other.multiple_of) {
            (None, None) => None,
            (Some(a), None) | (None, Some(a)) => {
                if !a.is_positive() {
                    return Err(Error::invalid_schema(
                        "multipleOf must be strictly positive",
                    ));
                }
                Some(a.clone())
            }
            (Some(a), Some(b)) => Some(a.lcm(b, scale_gap)?),
        };
        Ok(Self {
            is_integer,
            lower,
            upper,
            multiple_of,
            default_bounds: self
                .default_bounds
                .clone()
                .or_else(|| other.default_bounds.clone()),
        })
    }

    /// Normalizes integer/multipleOf bounds and returns `true` if no value can satisfy this
    /// constraint.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidSchema`] if `multipleOf <= 0`, or [`Error::BudgetExceeded`] if
    /// normalization exceeds scale budgets.
    pub fn is_empty(&self, limits: Limits) -> Result<bool> {
        Ok(self.normalize(limits)?.is_none())
    }

    fn normalize(&self, limits: Limits) -> Result<Option<NormalizedConstraint>> {
        let scale_gap = scale_gap_budget(limits);

        let mut step = match &self.multiple_of {
            Some(s) => {
                if !s.is_positive() {
                    return Err(Error::invalid_schema(
                        "multipleOf must be strictly positive",
                    ));
                }
                Some(s.clone())
            }
            None => None,
        };

        let mut lower = self.lower.clone();
        let mut upper = self.upper.clone();

        if self.is_integer {
            if let Some(s) = &step {
                let combined = s.lcm(&Decimal::one(), scale_gap)?;
                step = if combined == Decimal::one() {
                    None
                } else {
                    Some(combined)
                };
            }
            lower = match lower {
                None => None,
                Some(Bound::Inclusive(v)) => Some(Bound::Inclusive(v.ceil_to_int(scale_gap)?)),
                Some(Bound::Exclusive(v)) => {
                    let f = v.floor_to_int(scale_gap)?;
                    Some(Bound::Inclusive(f.checked_add(&Decimal::one(), scale_gap)?))
                }
            };
            upper = match upper {
                None => None,
                Some(Bound::Inclusive(v)) => Some(Bound::Inclusive(v.floor_to_int(scale_gap)?)),
                Some(Bound::Exclusive(v)) => {
                    let c = v.ceil_to_int(scale_gap)?;
                    Some(Bound::Inclusive(c.checked_sub(&Decimal::one(), scale_gap)?))
                }
            };
        }

        if let Some(s) = &step {
            lower = match lower {
                None => None,
                Some(Bound::Inclusive(v)) => Some(Bound::Inclusive(v.ceil_multiple(s, scale_gap)?)),
                Some(Bound::Exclusive(v)) => {
                    Some(Bound::Inclusive(v.next_multiple_above(s, scale_gap)?))
                }
            };
            upper = match upper {
                None => None,
                Some(Bound::Inclusive(v)) => {
                    Some(Bound::Inclusive(v.floor_multiple(s, scale_gap)?))
                }
                Some(Bound::Exclusive(v)) => {
                    Some(Bound::Inclusive(v.prev_multiple_below(s, scale_gap)?))
                }
            };
        }

        if is_interval_empty(&lower, &upper) {
            return Ok(None);
        }

        // Apply optional default bounds without contradicting explicit user bounds.
        // Snap candidate default bounds to the integer / multipleOf grid BEFORE checking
        // emptiness so a default bound cannot snap past the opposite user bound.
        let mut max_int_digits = None;
        let mut max_frac_digits = None;
        if let Some(defaults) = &self.default_bounds {
            if lower.is_none() {
                if let Some(def_min) = &defaults.minimum {
                    let snapped = snap_lower(def_min, self.is_integer, step.as_ref(), scale_gap)?;
                    let candidate = Some(Bound::Inclusive(snapped));
                    if !is_interval_empty(&candidate, &upper) {
                        lower = candidate;
                    }
                }
            }
            if upper.is_none() {
                if let Some(def_max) = &defaults.maximum {
                    let snapped = snap_upper(def_max, self.is_integer, step.as_ref(), scale_gap)?;
                    let candidate = Some(Bound::Inclusive(snapped));
                    if !is_interval_empty(&lower, &candidate) {
                        upper = candidate;
                    }
                }
            }
            max_int_digits = defaults.max_integer_digits;
            max_frac_digits = defaults.max_fraction_digits;
        }

        if is_interval_empty(&lower, &upper) {
            return Ok(None);
        }

        Ok(Some(NormalizedConstraint {
            is_integer: self.is_integer,
            lower,
            upper,
            multiple_of: step,
            max_int_digits,
            max_frac_digits,
        }))
    }
}

struct NormalizedConstraint {
    is_integer: bool,
    lower: Option<Bound>,
    upper: Option<Bound>,
    multiple_of: Option<Decimal>,
    max_int_digits: Option<usize>,
    max_frac_digits: Option<usize>,
}

/// Compiles a [`NumberConstraint`] into an exact byte-level [`ByteDfa`].
///
/// # Errors
///
/// Returns [`Error::InvalidSchema`] if `multipleOf` is not strictly positive, or
/// [`Error::BudgetExceeded`] if compiling the range or `multipleOf` automaton exceeds
/// `limits.max_multiple_of_divisor`, `limits.max_dfa_states`, or `limits.max_compile_fuel`.
pub fn compile_number_dfa(constraint: &NumberConstraint, limits: Limits) -> Result<ByteDfa> {
    let Some(norm) = constraint.normalize(limits)? else {
        return Ok(ByteDfa::empty());
    };

    let has_bounds_or_step = norm.lower.is_some()
        || norm.upper.is_some()
        || norm.multiple_of.is_some()
        || norm.max_int_digits.is_some()
        || norm.max_frac_digits.is_some();

    if !has_bounds_or_step {
        let pat = if norm.is_integer {
            "0|-?[1-9][0-9]*"
        } else {
            "-?(0|[1-9][0-9]*)(\\.[0-9]+)?([eE][+-]?[0-9]+)?"
        };
        return ByteDfa::compile(pat, RegexOptions::new(), limits);
    }

    let mut acc: Option<ByteDfa> = None;
    let max_digits = limits.max_dfa_states.min(Decimal::DEFAULT_MAX_SCALE_GAP);

    if let Some(lower) = &norm.lower {
        let dfa = build_lower_bound_dfa(lower, norm.is_integer, max_digits, limits)?;
        acc = Some(match acc {
            None => dfa,
            Some(prev) => prev.intersect(&dfa, limits)?,
        });
    }

    if let Some(upper) = &norm.upper {
        let dfa = build_upper_bound_dfa(upper, norm.is_integer, max_digits, limits)?;
        acc = Some(match acc {
            None => dfa,
            Some(prev) => prev.intersect(&dfa, limits)?,
        });
    }

    if let Some(step) = &norm.multiple_of {
        let dfa = build_multiple_of_dfa(step, norm.is_integer, limits)?;
        acc = Some(match acc {
            None => dfa,
            Some(prev) => prev.intersect(&dfa, limits)?,
        });
    }

    if norm.max_int_digits.is_some() || norm.max_frac_digits.is_some() {
        let dfa = build_digit_bounds_dfa(
            norm.is_integer,
            norm.max_int_digits,
            norm.max_frac_digits,
            limits,
        )?;
        acc = Some(match acc {
            None => dfa,
            Some(prev) => {
                let intersected = prev.intersect(&dfa, limits)?;
                // Do not let default digit bounds contradict a satisfiable user range.
                if intersected.is_empty() {
                    prev
                } else {
                    intersected
                }
            }
        });
    }

    match acc {
        Some(dfa) => Ok(dfa),
        None => Ok(ByteDfa::empty()),
    }
}

fn scale_gap_budget(limits: Limits) -> usize {
    limits
        .max_dfa_states
        .clamp(64, Decimal::DEFAULT_MAX_SCALE_GAP)
}

fn snap_lower(
    value: &Decimal,
    is_integer: bool,
    step: Option<&Decimal>,
    scale_gap: usize,
) -> Result<Decimal> {
    if let Some(s) = step {
        value.ceil_multiple(s, scale_gap)
    } else if is_integer {
        value.ceil_to_int(scale_gap)
    } else {
        Ok(value.clone())
    }
}

fn snap_upper(
    value: &Decimal,
    is_integer: bool,
    step: Option<&Decimal>,
    scale_gap: usize,
) -> Result<Decimal> {
    if let Some(s) = step {
        value.floor_multiple(s, scale_gap)
    } else if is_integer {
        value.floor_to_int(scale_gap)
    } else {
        Ok(value.clone())
    }
}

fn tighten_lower(a: Option<Bound>, b: Option<Bound>) -> Option<Bound> {
    match (a, b) {
        (None, x) | (x, None) => x,
        (Some(ba), Some(bb)) => {
            use std::cmp::Ordering;
            match ba.value().cmp(bb.value()) {
                Ordering::Greater => Some(ba),
                Ordering::Less => Some(bb),
                Ordering::Equal => {
                    if !ba.is_inclusive() {
                        Some(ba)
                    } else {
                        Some(bb)
                    }
                }
            }
        }
    }
}

fn tighten_upper(a: Option<Bound>, b: Option<Bound>) -> Option<Bound> {
    match (a, b) {
        (None, x) | (x, None) => x,
        (Some(ba), Some(bb)) => {
            use std::cmp::Ordering;
            match ba.value().cmp(bb.value()) {
                Ordering::Less => Some(ba),
                Ordering::Greater => Some(bb),
                Ordering::Equal => {
                    if !ba.is_inclusive() {
                        Some(ba)
                    } else {
                        Some(bb)
                    }
                }
            }
        }
    }
}

fn is_interval_empty(lower: &Option<Bound>, upper: &Option<Bound>) -> bool {
    let (Some(lo), Some(hi)) = (lower, upper) else {
        return false;
    };
    use std::cmp::Ordering;
    match lo.value().cmp(hi.value()) {
        Ordering::Greater => true,
        Ordering::Equal => !lo.is_inclusive() || !hi.is_inclusive(),
        Ordering::Less => false,
    }
}

/// Builds a regex matching positive integers `>= digits` (where `digits` has no leading zeros).
fn pos_int_ge_pattern(digits: &str) -> String {
    debug_assert!(!digits.is_empty() && !digits.starts_with('0'));
    let len = digits.len();
    let bytes = digits.as_bytes();
    let mut parts = Vec::with_capacity(len + 2);
    // Strictly more digits than `len`.
    parts.push(format!("[1-9][0-9]{{{len},}}"));
    // Same length, strictly greater at position `i`.
    for i in 0..len {
        let d = bytes[i];
        if d < b'9' {
            let prefix = &digits[..i];
            let next_d = (d + 1) as char;
            let rem = len - 1 - i;
            if rem == 0 {
                parts.push(format!("{prefix}[{next_d}-9]"));
            } else {
                parts.push(format!("{prefix}[{next_d}-9][0-9]{{{rem}}}"));
            }
        }
    }
    // Exact match.
    parts.push(digits.to_string());
    format!("({})", parts.join("|"))
}

/// Builds a regex matching positive integers `<= digits` (where `digits` has no leading zeros, `>= 1`).
fn pos_int_le_pattern(digits: &str) -> String {
    debug_assert!(!digits.is_empty() && !digits.starts_with('0'));
    let len = digits.len();
    let bytes = digits.as_bytes();
    let mut parts = Vec::with_capacity(len + 2);
    // Strictly fewer digits (1..=len-1).
    if len == 2 {
        parts.push(String::from("[1-9]"));
    } else if len > 2 {
        let max_tail = len - 2;
        parts.push(format!("[1-9][0-9]{{0,{max_tail}}}"));
    }
    // Same length, strictly less at position `i`.
    for i in 0..len {
        let d = bytes[i];
        let min_d = if i == 0 { b'1' } else { b'0' };
        if d > min_d {
            let prefix = &digits[..i];
            let prev_d = (d - 1) as char;
            let min_c = min_d as char;
            let rem = len - 1 - i;
            let range = if min_c == prev_d {
                format!("{min_c}")
            } else {
                format!("[{min_c}-{prev_d}]")
            };
            if rem == 0 {
                parts.push(format!("{prefix}{range}"));
            } else {
                parts.push(format!("{prefix}{range}[0-9]{{{rem}}}"));
            }
        }
    }
    // Exact match.
    parts.push(digits.to_string());
    format!("({})", parts.join("|"))
}

/// Builds a regex matching decimal strings `>= |val|` (or `> |val|`) for `val > 0`.
fn pos_decimal_ge_pattern(int_part: &str, frac_part: &str, inclusive: bool) -> String {
    let mut branches = Vec::new();
    // Case 1: integer part strictly greater than `int_part` -> any optional fraction.
    let next_int = increment_decimal_str(int_part);
    branches.push(format!("{}(\\.[0-9]+)?", pos_int_ge_pattern(&next_int)));

    // Case 2: integer part equals `int_part`, fraction satisfies `>= frac_part` or `> frac_part`.
    if frac_part.is_empty() {
        if inclusive {
            branches.push(format!("{int_part}(\\.[0-9]+)?"));
        } else {
            branches.push(format!("{int_part}\\.0*[1-9][0-9]*"));
        }
    } else {
        let frac_pat = frac_ge_pattern(frac_part, inclusive);
        branches.push(format!("{int_part}\\.{frac_pat}"));
    }

    format!("({})", branches.join("|"))
}

/// Builds a regex matching positive decimal strings `<= |val|` (or `< |val|`) for `val > 0`.
/// Does NOT include `0` or `0.0+`.
fn pos_decimal_le_pattern(int_part: &str, frac_part: &str, inclusive: bool) -> String {
    let mut branches = Vec::new();
    // Case 1: integer part strictly less than `int_part` (and > 0).
    if int_part != "0" {
        if int_part != "1" {
            let prev_int = decrement_decimal_str(int_part);
            branches.push(format!("{}(\\.[0-9]+)?", pos_int_le_pattern(&prev_int)));
        }
        // `0.<nonzero>` is also strictly positive and has integer part 0 < int_part.
        branches.push(String::from("0\\.0*[1-9][0-9]*"));
    }

    // Case 2: integer part equals `int_part`.
    if frac_part.is_empty() {
        if inclusive {
            branches.push(format!("{int_part}(\\.0+)?"));
        }
    } else {
        let frac_pat = frac_le_pattern(frac_part, inclusive);
        if int_part == "0" {
            // Must remain strictly positive (exclude `0` and `0.0+`).
            let pos_frac = frac_le_positive_pattern(frac_part, inclusive);
            if !pos_frac.is_empty() {
                branches.push(format!("0\\.{pos_frac}"));
            }
        } else {
            branches.push(format!("{int_part}(\\.{frac_pat})?"));
        }
    }

    if branches.is_empty() {
        // Impossible range (unreachable for valid `val > 0`).
        return String::from("[^\\x00-\\xFF]");
    }
    format!("({})", branches.join("|"))
}

/// Fractional digit sequence (after `.`) `>= frac` or `> frac` (`frac` non-empty, no trailing 0).
fn frac_ge_pattern(frac: &str, inclusive: bool) -> String {
    let bytes = frac.as_bytes();
    let mut parts = Vec::with_capacity(bytes.len() + 1);
    for i in 0..bytes.len() {
        let d = bytes[i];
        if d < b'9' {
            let prefix = &frac[..i];
            let next_d = (d + 1) as char;
            parts.push(format!("{prefix}[{next_d}-9][0-9]*"));
        }
    }
    if inclusive {
        parts.push(format!("{frac}[0-9]*"));
    } else {
        parts.push(format!("{frac}0*[1-9][0-9]*"));
    }
    format!("({})", parts.join("|"))
}

/// Fractional digit sequence (after `.`) `<= frac` or `< frac` (`frac` non-empty, no trailing 0).
fn frac_le_pattern(frac: &str, inclusive: bool) -> String {
    let bytes = frac.as_bytes();
    let mut parts = Vec::with_capacity(bytes.len() * 2 + 1);
    for i in 0..bytes.len() {
        let d = bytes[i];
        let prefix = &frac[..i];
        if i > 0 {
            // Shorter prefix is strictly less because `frac` has no trailing zeros.
            parts.push(prefix.to_string());
        }
        if d > b'0' {
            let prev_d = (d - 1) as char;
            let range = if prev_d == '0' {
                String::from("0")
            } else {
                format!("[0-{prev_d}]")
            };
            parts.push(format!("{prefix}{range}[0-9]*"));
        }
    }
    if inclusive {
        parts.push(format!("{frac}0*"));
    }
    format!("({})", parts.join("|"))
}

/// Strictly positive fractional digit sequence (`> 0` and `<=/< frac`).
fn frac_le_positive_pattern(frac: &str, inclusive: bool) -> String {
    let bytes = frac.as_bytes();
    let mut parts = Vec::new();
    let first_nz = bytes.iter().position(|&b| b != b'0').unwrap_or(bytes.len());

    // Any prefix shorter than `frac` that contains at least one non-zero digit.
    for i in (first_nz + 1)..bytes.len() {
        parts.push(frac[..i].to_string());
    }

    // Diverge strictly below `frac` at index `i`.
    for i in 0..bytes.len() {
        let d = bytes[i];
        if d == b'0' {
            continue;
        }
        let prefix = &frac[..i];
        let prev_d = (d - 1) as char;
        if i <= first_nz {
            // `prefix` is all zeros!
            // If we pick `0`, we must still have a non-zero digit later (`0*[1-9][0-9]*`).
            parts.push(format!("{prefix}0+0*[1-9][0-9]*"));
            // If `d >= '2'`, picking `1..=(d-1)` already makes it strictly positive.
            if d >= b'2' {
                let range = if prev_d == '1' {
                    String::from("1")
                } else {
                    format!("[1-{prev_d}]")
                };
                parts.push(format!("{prefix}{range}[0-9]*"));
            }
        } else {
            // `prefix` already has a non-zero digit, so any digit `0..=(d-1)` is strictly > 0.
            let range = if prev_d == '0' {
                String::from("0")
            } else {
                format!("[0-{prev_d}]")
            };
            parts.push(format!("{prefix}{range}[0-9]*"));
        }
    }

    if inclusive {
        parts.push(format!("{frac}0*"));
    }

    if parts.is_empty() {
        String::new()
    } else {
        format!("({})", parts.join("|"))
    }
}

fn increment_decimal_str(s: &str) -> String {
    let mut digits: Vec<u8> = s.as_bytes().to_vec();
    let mut carry = true;
    for b in digits.iter_mut().rev() {
        if !carry {
            break;
        }
        if *b == b'9' {
            *b = b'0';
        } else {
            *b += 1;
            carry = false;
        }
    }
    if carry {
        let mut out = String::with_capacity(digits.len() + 1);
        out.push('1');
        if let Ok(rest) = std::str::from_utf8(&digits) {
            out.push_str(rest);
        }
        out
    } else {
        String::from_utf8(digits).unwrap_or_default()
    }
}

fn decrement_decimal_str(s: &str) -> String {
    debug_assert!(s != "0");
    let mut digits: Vec<u8> = s.as_bytes().to_vec();
    let mut borrow = true;
    for b in digits.iter_mut().rev() {
        if !borrow {
            break;
        }
        if *b == b'0' {
            *b = b'9';
        } else {
            *b -= 1;
            borrow = false;
        }
    }
    let first_nz = digits.iter().position(|&b| b != b'0');
    match first_nz {
        Some(idx) => String::from_utf8(digits[idx..].to_vec()).unwrap_or_default(),
        None => String::from("0"),
    }
}

fn build_lower_bound_dfa(
    bound: &Bound,
    is_integer: bool,
    max_digits: usize,
    limits: Limits,
) -> Result<ByteDfa> {
    let val = bound.value();
    let inc = bound.is_inclusive();
    let (neg, int_part, frac_part) = val.split_int_and_frac(max_digits)?;

    let pat = if is_integer {
        // After normalization, integer bounds are always inclusive integers.
        debug_assert!(inc && frac_part.is_empty());
        if val.is_zero() {
            String::from("0|[1-9][0-9]*")
        } else if !neg {
            pos_int_ge_pattern(&int_part)
        } else {
            // `>= -M` means `-([1..=M]) | 0 | [1-9][0-9]*`.
            format!("-{}|0|[1-9][0-9]*", pos_int_le_pattern(&int_part))
        }
    } else if val.is_zero() {
        if inc {
            String::from("0(\\.[0-9]+)?|[1-9][0-9]*(\\.[0-9]+)?")
        } else {
            String::from("0\\.0*[1-9][0-9]*|[1-9][0-9]*(\\.[0-9]+)?")
        }
    } else if !neg {
        pos_decimal_ge_pattern(&int_part, &frac_part, inc)
    } else {
        // `>= -M` (or `> -M`): `- (pos <= M)` | `0(.0+ or .[0-9]+)` | positive.
        let neg_part = pos_decimal_le_pattern(&int_part, &frac_part, inc);
        format!("-{neg_part}|0(\\.[0-9]+)?|[1-9][0-9]*(\\.[0-9]+)?")
    };

    ByteDfa::compile(&pat, RegexOptions::new(), limits)
}

fn build_upper_bound_dfa(
    bound: &Bound,
    is_integer: bool,
    max_digits: usize,
    limits: Limits,
) -> Result<ByteDfa> {
    let val = bound.value();
    let inc = bound.is_inclusive();
    let (neg, int_part, frac_part) = val.split_int_and_frac(max_digits)?;

    let pat = if is_integer {
        debug_assert!(inc && frac_part.is_empty());
        if val.is_zero() {
            String::from("0|-[1-9][0-9]*")
        } else if neg {
            format!("-{}", pos_int_ge_pattern(&int_part))
        } else {
            format!("-[1-9][0-9]*|0|{}", pos_int_le_pattern(&int_part))
        }
    } else if val.is_zero() {
        if inc {
            String::from("0(\\.0+)?|-0\\.0*[1-9][0-9]*|-[1-9][0-9]*(\\.[0-9]+)?")
        } else {
            String::from("-0\\.0*[1-9][0-9]*|-[1-9][0-9]*(\\.[0-9]+)?")
        }
    } else if neg {
        let neg_part = pos_decimal_ge_pattern(&int_part, &frac_part, inc);
        format!("-{neg_part}")
    } else {
        let pos_part = pos_decimal_le_pattern(&int_part, &frac_part, inc);
        format!("-0\\.0*[1-9][0-9]*|-[1-9][0-9]*(\\.[0-9]+)?|0(\\.0+)?|{pos_part}")
    };

    ByteDfa::compile(&pat, RegexOptions::new(), limits)
}

fn build_digit_bounds_dfa(
    is_integer: bool,
    max_int_digits: Option<usize>,
    max_frac_digits: Option<usize>,
    limits: Limits,
) -> Result<ByteDfa> {
    let int_pat = match max_int_digits {
        None => String::from("0|[1-9][0-9]*"),
        Some(0) => return Ok(ByteDfa::empty()),
        Some(1) => String::from("[0-9]"),
        Some(n) => {
            if n > limits.max_dfa_states {
                return Err(Error::budget_exceeded(
                    "max_dfa_states",
                    limits.max_dfa_states,
                ));
            }
            let tail = n - 1;
            format!("0|[1-9][0-9]{{0,{tail}}}")
        }
    };

    let pat = if is_integer {
        format!("0|-?({int_pat})")
    } else {
        let frac_pat = match max_frac_digits {
            None => String::from("(\\.[0-9]+)?"),
            Some(0) => String::new(),
            Some(f) => {
                if f > limits.max_dfa_states {
                    return Err(Error::budget_exceeded(
                        "max_dfa_states",
                        limits.max_dfa_states,
                    ));
                }
                format!("(\\.[0-9]{{1,{f}}})?")
            }
        };
        format!("-?({int_pat}){frac_pat}")
    };

    ByteDfa::compile(&pat, RegexOptions::new(), limits)
}

/// Builds an exact remainder [`ByteDfa`] accepting plain JSON numbers divisible by `step`
/// (`step > 0`).
fn build_multiple_of_dfa(step: &Decimal, is_integer: bool, limits: Limits) -> Result<ByteDfa> {
    debug_assert!(step.is_positive());
    let Some(m) = step.mantissa_as_usize() else {
        return Err(Error::budget_exceeded(
            "max_multiple_of_divisor",
            limits.max_multiple_of_divisor,
        ));
    };
    if m == 0 || m > limits.max_multiple_of_divisor {
        return Err(Error::budget_exceeded(
            "max_multiple_of_divisor",
            limits.max_multiple_of_divisor,
        ));
    }

    let scale = step.scale();
    if scale <= 0 {
        let k = (-i64::from(scale)) as usize;
        build_multiple_of_int_dfa(m, k, is_integer, limits)
    } else {
        build_multiple_of_frac_dfa(m, scale as usize, limits)
    }
}

/// Exact DFA for `step = m * 10^k` (`m >= 1`, `k >= 0`).
///
/// Tracks `(r = prefix % m, z = consecutive_zeros_since_r_became_0.min(k))`, which requires
/// only `m + k` core states!
fn build_multiple_of_int_dfa(
    m: usize,
    k: usize,
    is_integer: bool,
    limits: Limits,
) -> Result<ByteDfa> {
    // State layout:
    // 0: DEAD
    // 1: START
    // 2: AFTER_MINUS (only allows `1..=9`)
    // 3: ZERO_INT (accepting; if `!is_integer`, `.` -> DOT_ZERO)
    // 4: DOT_ZERO (after `.`, requires >= 1 `'0'`)  [only used if `!is_integer`]
    // 5: FRAC_ZERO (accepting, loops on `'0'`)      [only used if `!is_integer`]
    // 6 .. 6 + m: int remainder states `r in 0..m` with `z = 0`
    // 6 + m .. 6 + m + k: `r = 0` with `z in 1..=k`
    let base_rem = 6usize;
    let base_z = base_rem + m;
    let total_states = base_z
        .checked_add(k)
        .ok_or_else(|| Error::budget_exceeded("max_dfa_states", limits.max_dfa_states))?;
    if total_states > limits.max_dfa_states || u32::try_from(total_states).is_err() {
        return Err(Error::budget_exceeded(
            "max_dfa_states",
            limits.max_dfa_states,
        ));
    }
    let build_fuel = total_states.saturating_mul(10);
    if build_fuel > limits.max_compile_fuel {
        return Err(Error::budget_exceeded(
            "max_compile_fuel",
            limits.max_compile_fuel,
        ));
    }

    let mut accepting = vec![false; total_states];
    let mut transitions = vec![0u32; total_states * 256];
    let m64 = m as u64;

    let rem_state = |r: usize| -> u32 { (base_rem + r) as u32 };
    let z_state = |z: usize| -> u32 {
        if z == 0 {
            base_rem as u32
        } else {
            (base_z + z - 1) as u32
        }
    };

    // START (1)
    transitions[256 + usize::from(b'-')] = 2;
    transitions[256 + usize::from(b'0')] = 3;
    for d in 1..=9usize {
        let b = usize::from(b'0' + d as u8);
        let dst = rem_state(d % m);
        transitions[256 + b] = dst;
        transitions[2 * 256 + b] = dst; // AFTER_MINUS (2)
    }

    // ZERO_INT (3)
    accepting[3] = true;
    if !is_integer {
        transitions[3 * 256 + usize::from(b'.')] = 4;
        transitions[4 * 256 + usize::from(b'0')] = 5;
        accepting[5] = true;
        transitions[5 * 256 + usize::from(b'0')] = 5;
    }

    // Remainder states `r in 0..m` (with `z = 0`).
    for r in 0..m {
        let s = base_rem + r;
        for d in 0..=9usize {
            let b = usize::from(b'0' + d as u8);
            let dst = if d == 0 && r == 0 && k > 0 {
                z_state(1)
            } else {
                rem_state((((r as u64) * 10 + (d as u64)) % m64) as usize)
            };
            transitions[s * 256 + b] = dst;
        }
    }

    // Trailing-zero states `z in 1..=k` (all have `r == 0`).
    for z in 1..=k {
        let s = base_z + z - 1;
        for d in 0..=9usize {
            let b = usize::from(b'0' + d as u8);
            let dst = if d == 0 {
                z_state((z + 1).min(k))
            } else {
                rem_state(d % m)
            };
            transitions[s * 256 + b] = dst;
        }
    }

    // Accepting integer state is `z_state(k)`.
    let acc_int = z_state(k) as usize;
    accepting[acc_int] = true;
    if !is_integer {
        transitions[acc_int * 256 + usize::from(b'.')] = 4;
    }

    let remaining_limits =
        limits.with_max_compile_fuel(limits.max_compile_fuel.saturating_sub(build_fuel));
    ByteDfa::from_raw_table(total_states, 1, &accepting, &transitions, remaining_limits)
}

/// Exact DFA for fractional `step = m * 10^(-s)` (`m >= 1`, `s >= 1`).
fn build_multiple_of_frac_dfa(m: usize, s: usize, limits: Limits) -> Result<ByteDfa> {
    let m64 = m as u64;

    // State layout:
    // 0: DEAD
    // 1: START
    // 2: AFTER_MINUS (`0` -> NEG_ZERO_INT, `1..=9` -> int_state(d % m))
    // 3: ZERO_INT (accepting; `.` -> dot_state(0))
    // 4: NEG_ZERO_INT (NOT accepting; `.` -> neg_zero_dot)
    // 5: NEG_ZERO_DOT (`0` -> neg_zero_frac(1), `1..=9` -> frac_state(1, d % m))
    // 6: TRAILING_ZERO (accepting; loops on `'0'`)
    // 7 .. 7 + m: int_state(r) for `r in 0..m`
    // base_dot .. base_dot + m: dot_state(r) after `.` expecting first frac digit
    // base_frac .. base_frac + s * m: frac_state(pos, r) for `pos in 1..=s, r in 0..m`
    // base_nz_frac .. base_nz_frac + s: neg_zero_frac(pos) for `pos in 1..=s` (all-zero frac so far after `-0.`)
    let base_int = 7usize;
    let base_dot = base_int + m;
    let base_frac = base_dot + m;
    let frac_count = s
        .checked_mul(m)
        .ok_or_else(|| Error::budget_exceeded("max_dfa_states", limits.max_dfa_states))?;
    let base_nz_frac = base_frac
        .checked_add(frac_count)
        .ok_or_else(|| Error::budget_exceeded("max_dfa_states", limits.max_dfa_states))?;
    let total_states = base_nz_frac
        .checked_add(s)
        .ok_or_else(|| Error::budget_exceeded("max_dfa_states", limits.max_dfa_states))?;
    if total_states > limits.max_dfa_states || u32::try_from(total_states).is_err() {
        return Err(Error::budget_exceeded(
            "max_dfa_states",
            limits.max_dfa_states,
        ));
    }
    let build_fuel = total_states.saturating_mul(10);
    if build_fuel > limits.max_compile_fuel {
        return Err(Error::budget_exceeded(
            "max_compile_fuel",
            limits.max_compile_fuel,
        ));
    }

    // Precompute `pow10[j] = 10^j % m` for `j in 0..=s` in `u64` to prevent 32-bit overflow.
    let mut pow10 = vec![0u64; s + 1];
    pow10[0] = 1 % m64;
    for j in 1..=s {
        pow10[j] = (pow10[j - 1] * 10) % m64;
    }

    let mut accepting = vec![false; total_states];
    let mut transitions = vec![0u32; total_states * 256];

    let int_state = |r: usize| -> u32 { (base_int + r) as u32 };
    let dot_state = |r: usize| -> u32 { (base_dot + r) as u32 };
    let frac_state = |pos: usize, r: usize| -> u32 { (base_frac + (pos - 1) * m + r) as u32 };
    let nz_frac_state = |pos: usize| -> u32 { (base_nz_frac + pos - 1) as u32 };

    // START (1) & AFTER_MINUS (2)
    transitions[256 + usize::from(b'-')] = 2;
    transitions[256 + usize::from(b'0')] = 3;
    transitions[2 * 256 + usize::from(b'0')] = 4;
    for d in 1..=9usize {
        let b = usize::from(b'0' + d as u8);
        let dst = int_state(d % m);
        transitions[256 + b] = dst;
        transitions[2 * 256 + b] = dst;
    }

    // ZERO_INT (3): accepts `0`, on `.` -> dot_state(0).
    accepting[3] = true;
    transitions[3 * 256 + usize::from(b'.')] = dot_state(0);

    // NEG_ZERO_INT (4) -> NEG_ZERO_DOT (5)
    transitions[4 * 256 + usize::from(b'.')] = 5;
    transitions[5 * 256 + usize::from(b'0')] = nz_frac_state(1);
    for d in 1..=9usize {
        let b = usize::from(b'0' + d as u8);
        transitions[5 * 256 + b] = frac_state(1, d % m);
    }

    // TRAILING_ZERO (6)
    accepting[6] = true;
    transitions[6 * 256 + usize::from(b'0')] = 6;

    // Integer states `r in 0..m`.
    for r in 0..m {
        let st = base_int + r;
        if ((r as u64) * pow10[s]) % m64 == 0 {
            accepting[st] = true;
        }
        transitions[st * 256 + usize::from(b'.')] = dot_state(r);
        for d in 0..=9usize {
            let b = usize::from(b'0' + d as u8);
            transitions[st * 256 + b] = int_state((((r as u64) * 10 + (d as u64)) % m64) as usize);
        }
    }

    // Dot states `r in 0..m`: must read first fractional digit (`pos = 1`).
    for r in 0..m {
        let st = base_dot + r;
        for d in 0..=9usize {
            let b = usize::from(b'0' + d as u8);
            transitions[st * 256 + b] =
                frac_state(1, (((r as u64) * 10 + (d as u64)) % m64) as usize);
        }
    }

    // Fractional states `pos in 1..=s, r in 0..m`.
    for pos in 1..=s {
        let rem_shift = s - pos;
        for r in 0..m {
            let st = frac_state(pos, r) as usize;
            if ((r as u64) * pow10[rem_shift]) % m64 == 0 {
                accepting[st] = true;
            }
            if pos < s {
                for d in 0..=9usize {
                    let b = usize::from(b'0' + d as u8);
                    transitions[st * 256 + b] =
                        frac_state(pos + 1, (((r as u64) * 10 + (d as u64)) % m64) as usize);
                }
            } else if r == 0 {
                // At `pos == s` with `r == 0`, allow arbitrary trailing `'0'`s.
                transitions[st * 256 + usize::from(b'0')] = 6;
            }
        }
    }

    // Neg-zero fractional states `pos in 1..=s` (never accepting; waits for first non-zero digit).
    for pos in 1..s {
        let st = nz_frac_state(pos) as usize;
        transitions[st * 256 + usize::from(b'0')] = nz_frac_state(pos + 1);
        for d in 1..=9usize {
            let b = usize::from(b'0' + d as u8);
            transitions[st * 256 + b] = frac_state(pos + 1, d % m);
        }
    }
    // `nz_frac_state(s)` has no outgoing transitions (all `s` fractional digits were 0 after `-0.`).

    let remaining_limits =
        limits.with_max_compile_fuel(limits.max_compile_fuel.saturating_sub(build_fuel));
    ByteDfa::from_raw_table(total_states, 1, &accepting, &transitions, remaining_limits)
}

#[cfg(test)]
mod tests {
    use std::str::FromStr;

    use super::*;

    fn dec(s: &str) -> Decimal {
        Decimal::from_str(s).unwrap()
    }

    #[test]
    fn integer_range_past_u32_and_i64_max_is_exact() {
        let limits = Limits::new();
        let lo = dec("9223372036854775808"); // i64::MAX + 1
        let hi = dec("9223372036854775812");
        let c = NumberConstraint::integer()
            .with_minimum(lo)
            .with_maximum(hi);
        let dfa = compile_number_dfa(&c, limits).unwrap();

        assert!(!dfa.is_match(b"9223372036854775807"));
        assert!(dfa.is_match(b"9223372036854775808"));
        assert!(dfa.is_match(b"9223372036854775810"));
        assert!(dfa.is_match(b"9223372036854775812"));
        assert!(!dfa.is_match(b"9223372036854775813"));
        assert!(!dfa.is_match(b"9223372036854775808.0"));
    }

    #[test]
    fn llguidance_fine_fractional_multiple_of_steps_are_exact() {
        let limits = Limits::new();

        // `0.0007`: llguidance mangled this via f64 conversion.
        let c_0007 = NumberConstraint::number().with_multiple_of(dec("0.0007"));
        let dfa = compile_number_dfa(&c_0007, limits).unwrap();
        assert!(dfa.is_match(b"0"));
        assert!(dfa.is_match(b"0.0007"));
        assert!(dfa.is_match(b"-0.0007"));
        assert!(dfa.is_match(b"0.0014"));
        assert!(dfa.is_match(b"0.007"));
        assert!(dfa.is_match(b"0.00070"));
        assert!(dfa.is_match(b"7"));
        assert!(!dfa.is_match(b"0.0008"));
        assert!(!dfa.is_match(b"0.00007"));
        assert!(!dfa.is_match(b"-0"));
        assert!(!dfa.is_match(b"-0.0"));

        // `1e-12`: llguidance overflowed u32 RemainderIs.
        let c_1e12 = NumberConstraint::number().with_multiple_of(dec("1e-12"));
        let dfa_1e12 = compile_number_dfa(&c_1e12, limits).unwrap();
        assert!(dfa_1e12.is_match(b"0.000000000001"));
        assert!(dfa_1e12.is_match(b"1.123456789012"));
        assert!(dfa_1e12.is_match(b"1.12345678901200"));
        assert!(!dfa_1e12.is_match(b"0.0000000000001"));

        // `0.01`, `0.25`, `0.1`, `1.5e-2` (0.015).
        let dfa_25 = compile_number_dfa(
            &NumberConstraint::number().with_multiple_of(dec("0.25")),
            limits,
        )
        .unwrap();
        assert!(dfa_25.is_match(b"0"));
        assert!(dfa_25.is_match(b"1"));
        assert!(dfa_25.is_match(b"1.5"));
        assert!(dfa_25.is_match(b"-2.75"));
        assert!(dfa_25.is_match(b"0.2500"));
        assert!(!dfa_25.is_match(b"0.26"));
        assert!(!dfa_25.is_match(b"0.1"));

        let dfa_015 = compile_number_dfa(
            &NumberConstraint::number().with_multiple_of(dec("1.5e-2")),
            limits,
        )
        .unwrap();
        assert!(dfa_015.is_match(b"0.015"));
        assert!(dfa_015.is_match(b"0.03"));
        assert!(dfa_015.is_match(b"0.3"));
        assert!(!dfa_015.is_match(b"0.01"));
    }

    #[test]
    fn large_power_of_ten_multiple_of_compiles_compactly() {
        let limits = Limits::new();
        let c = NumberConstraint::integer().with_multiple_of(dec("1e10"));
        let dfa = compile_number_dfa(&c, limits).unwrap();
        assert!(dfa.is_match(b"0"));
        assert!(dfa.is_match(b"10000000000"));
        assert!(dfa.is_match(b"-250000000000"));
        assert!(!dfa.is_match(b"1000000000"));
        assert!(!dfa.is_match(b"10000000001"));

        // Non-coprime mantissa * 10^k (`2500 = 25 * 10^2`).
        let c2 = NumberConstraint::integer().with_multiple_of(dec("2500"));
        let dfa2 = compile_number_dfa(&c2, limits).unwrap();
        assert!(dfa2.is_match(b"0"));
        assert!(dfa2.is_match(b"2500"));
        assert!(dfa2.is_match(b"5000"));
        assert!(dfa2.is_match(b"10000"));
        assert!(dfa2.is_match(b"-7500"));
        assert!(!dfa2.is_match(b"500"));
        assert!(!dfa2.is_match(b"1000"));
        assert!(!dfa2.is_match(b"250100"));
    }

    #[test]
    fn negative_bounds_and_exclusive_bounds_are_exact() {
        let limits = Limits::new();
        let c = NumberConstraint::number()
            .with_exclusive_minimum(dec("-1.5"))
            .with_exclusive_maximum(dec("0.5"));
        let dfa = compile_number_dfa(&c, limits).unwrap();

        assert!(!dfa.is_match(b"-1.5"));
        assert!(!dfa.is_match(b"-1.50"));
        assert!(dfa.is_match(b"-1.4999"));
        assert!(dfa.is_match(b"-1"));
        assert!(dfa.is_match(b"-0.01"));
        assert!(dfa.is_match(b"0"));
        assert!(dfa.is_match(b"0.0"));
        assert!(dfa.is_match(b"0.499"));
        assert!(!dfa.is_match(b"0.5"));
        assert!(!dfa.is_match(b"0.50"));
        assert!(!dfa.is_match(b"1"));
    }

    #[test]
    fn unsatisfiable_intervals_produce_empty_dfa() {
        let limits = Limits::new();
        // min > max
        let c1 = NumberConstraint::number()
            .with_minimum(dec("5"))
            .with_maximum(dec("3"));
        assert!(compile_number_dfa(&c1, limits).unwrap().is_empty());

        // integer with exclusiveMinimum: 1, exclusiveMaximum: 2 -> no integer in (1, 2)
        let c2 = NumberConstraint::integer()
            .with_exclusive_minimum(dec("1"))
            .with_exclusive_maximum(dec("2"));
        assert!(compile_number_dfa(&c2, limits).unwrap().is_empty());

        // multipleOf: 5 in [6, 9] -> no multiple in range
        let c3 = NumberConstraint::integer()
            .with_minimum(dec("6"))
            .with_maximum(dec("9"))
            .with_multiple_of(dec("5"));
        assert!(compile_number_dfa(&c3, limits).unwrap().is_empty());
    }

    #[test]
    fn intersection_combines_multiple_of_via_exact_lcm() {
        let limits = Limits::new();
        let a = NumberConstraint::number()
            .with_minimum(dec("0"))
            .with_multiple_of(dec("0.2"));
        let b = NumberConstraint::number()
            .with_maximum(dec("2"))
            .with_multiple_of(dec("0.3"));
        let both = a.intersect(&b, limits).unwrap();
        let dfa = compile_number_dfa(&both, limits).unwrap();

        assert!(dfa.is_match(b"0"));
        assert!(dfa.is_match(b"0.6"));
        assert!(dfa.is_match(b"1.2"));
        assert!(dfa.is_match(b"1.8"));
        assert!(!dfa.is_match(b"0.2"));
        assert!(!dfa.is_match(b"0.3"));
        assert!(!dfa.is_match(b"2.4"));
    }

    #[test]
    fn huge_prime_multiple_of_returns_budget_exceeded() {
        let limits = Limits::new().with_max_multiple_of_divisor(100);
        let c = NumberConstraint::integer().with_multiple_of(dec("101"));
        let err = compile_number_dfa(&c, limits).unwrap_err();
        assert!(matches!(
            err,
            Error::BudgetExceeded {
                budget: "max_multiple_of_divisor",
                limit: 100
            }
        ));
    }

    #[test]
    fn default_number_bounds_do_not_conflict_with_user_bounds() {
        let limits = Limits::new();
        let defaults = NumberBounds::new()
            .with_minimum(dec("-10"))
            .with_maximum(dec("10"))
            .with_max_integer_digits(2);
        // User specifies minimum: 1000 (outside default max 10 and > 2 digits).
        let c = NumberConstraint::integer()
            .with_minimum(dec("1000"))
            .with_maximum(dec("1005"))
            .with_default_bounds(defaults);
        let dfa = compile_number_dfa(&c, limits).unwrap();
        assert!(!dfa.is_empty());
        assert!(dfa.is_match(b"1000"));
        assert!(dfa.is_match(b"1005"));
        assert!(!dfa.is_match(b"999"));
    }

    #[test]
    fn fractional_range_and_multiple_of_edges_work_for_tiny_and_negative_intervals() {
        let limits = Limits::new();

        // Tiny positive fractional interval `[0.001, 0.002]`.
        let tiny = NumberConstraint::number()
            .with_minimum(dec("0.001"))
            .with_maximum(dec("0.002"));
        let dfa = compile_number_dfa(&tiny, limits).unwrap();
        assert!(dfa.is_match(b"0.001"));
        assert!(dfa.is_match(b"0.0015"));
        assert!(dfa.is_match(b"0.002"));
        assert!(dfa.is_match(b"0.0020"));
        assert!(!dfa.is_match(b"0"));
        assert!(!dfa.is_match(b"0.0009"));
        assert!(!dfa.is_match(b"0.0021"));

        // Integer with fractional multipleOf: `1.5` -> multiples of `3`; `0.5` -> all integers.
        let int_15 = NumberConstraint::integer().with_multiple_of(dec("1.5"));
        let dfa_15 = compile_number_dfa(&int_15, limits).unwrap();
        assert!(dfa_15.is_match(b"0"));
        assert!(dfa_15.is_match(b"3"));
        assert!(dfa_15.is_match(b"-6"));
        assert!(!dfa_15.is_match(b"1"));
        assert!(!dfa_15.is_match(b"1.5"));

        let int_05 = NumberConstraint::integer().with_multiple_of(dec("0.5"));
        let dfa_05 = compile_number_dfa(&int_05, limits).unwrap();
        assert!(dfa_05.is_match(b"-7"));
        assert!(dfa_05.is_match(b"0"));
        assert!(dfa_05.is_match(b"42"));
        assert!(!dfa_05.is_match(b"0.5"));

        // Negative bounds beyond i64::MIN.
        let neg_huge = NumberConstraint::integer()
            .with_minimum(dec("-100000000000000000000"))
            .with_maximum(dec("-99999999999999999998"));
        let dfa_neg = compile_number_dfa(&neg_huge, limits).unwrap();
        assert!(dfa_neg.is_match(b"-100000000000000000000"));
        assert!(dfa_neg.is_match(b"-99999999999999999999"));
        assert!(dfa_neg.is_match(b"-99999999999999999998"));
        assert!(!dfa_neg.is_match(b"-99999999999999999997"));
        assert!(!dfa_neg.is_match(b"-100000000000000000001"));

        // Non-positive multipleOf is rejected as InvalidSchema.
        assert!(matches!(
            compile_number_dfa(
                &NumberConstraint::number().with_multiple_of(dec("0")),
                limits
            ),
            Err(Error::InvalidSchema { .. })
        ));
        assert!(matches!(
            compile_number_dfa(
                &NumberConstraint::number().with_multiple_of(dec("-0.5")),
                limits
            ),
            Err(Error::InvalidSchema { .. })
        ));

        // Adversarial `1e-100` under tight DFA state budget returns BudgetExceeded.
        let tight = Limits::new().with_max_dfa_states(50);
        assert!(matches!(
            compile_number_dfa(
                &NumberConstraint::number().with_multiple_of(dec("1e-100")),
                tight
            ),
            Err(Error::BudgetExceeded {
                budget: "max_dfa_states",
                limit: 50
            })
        ));
    }

    #[test]
    fn default_bound_snapping_past_user_bound_does_not_empty_satisfiable_constraint() {
        let limits = Limits::new();
        // `multipleOf: 10, maximum: 5` is satisfied by `0`, `-10`, etc.
        // Default `minimum: 1` snaps up to `10 > 5` and must be skipped, not turn empty.
        let defaults = NumberBounds::new().with_minimum(dec("1"));
        let c = NumberConstraint::integer()
            .with_maximum(dec("5"))
            .with_multiple_of(dec("10"))
            .with_default_bounds(defaults);
        let dfa = compile_number_dfa(&c, limits).unwrap();
        assert!(!dfa.is_empty());
        assert!(dfa.is_match(b"0"));
        assert!(dfa.is_match(b"-10"));
        assert!(!dfa.is_match(b"10"));
    }

    #[test]
    fn multiple_of_enforces_compile_fuel_budget() {
        let tight_fuel = Limits::new().with_max_compile_fuel(200);
        let c = NumberConstraint::integer().with_multiple_of(dec("97"));
        assert!(matches!(
            compile_number_dfa(&c, tight_fuel),
            Err(Error::BudgetExceeded {
                budget: "max_compile_fuel",
                ..
            })
        ));

        let c_frac = NumberConstraint::number().with_multiple_of(dec("0.0007"));
        assert!(matches!(
            compile_number_dfa(&c_frac, tight_fuel),
            Err(Error::BudgetExceeded {
                budget: "max_compile_fuel",
                ..
            })
        ));
    }
}
