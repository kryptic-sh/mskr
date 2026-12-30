//! Exact arbitrary-precision base-10 decimal arithmetic.
//!
//! [`Decimal`] represents rational numbers of the form `(-1)^sign * mantissa * 10^(-scale)` with
//! an arbitrary-precision base-10 mantissa and signed `i32` scale. It never converts through
//! `f64`, `i64`, or `u32`, eliminating overflow and binary floating-point rounding defects on
//! JSON Schema numeric bounds and `multipleOf` steps (such as `0.0007`, `1e-12`, or integers
//! beyond `i64::MAX`).

use std::cmp::Ordering;
use std::fmt;
use std::str::FromStr;

use crate::Error;
use crate::Result;

const BASE: u32 = 1_000_000_000;
const BASE_U64: u64 = 1_000_000_000;
const LIMB_DIGITS: usize = 9;

/// Arbitrary-precision non-negative integer stored in little-endian base-`10^9` limbs.
///
/// Invariant: the most-significant limb is never `0` (so `0` is represented by an empty `Vec`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default)]
pub(crate) struct BigUint {
    limbs: Vec<u32>,
}

impl BigUint {
    pub(crate) const fn zero() -> Self {
        Self { limbs: Vec::new() }
    }

    pub(crate) fn one() -> Self {
        Self { limbs: vec![1] }
    }

    pub(crate) fn from_u64(mut value: u64) -> Self {
        let mut limbs = Vec::new();
        while value > 0 {
            limbs.push((value % BASE_U64) as u32);
            value /= BASE_U64;
        }
        Self { limbs }
    }

    pub(crate) fn from_u128(mut value: u128) -> Self {
        let mut limbs = Vec::new();
        let base = u128::from(BASE);
        while value > 0 {
            limbs.push((value % base) as u32);
            value /= base;
        }
        Self { limbs }
    }

    pub(crate) fn is_zero(&self) -> bool {
        self.limbs.is_empty()
    }

    fn trim(&mut self) {
        while self.limbs.last() == Some(&0) {
            self.limbs.pop();
        }
    }

    pub(crate) fn to_usize(&self) -> Option<usize> {
        let mut acc: usize = 0;
        for &limb in self.limbs.iter().rev() {
            acc = acc.checked_mul(BASE as usize)?;
            acc = acc.checked_add(limb as usize)?;
        }
        Some(acc)
    }

    /// Parses an ASCII base-10 digit slice (`b'0'..=b'9'`) into a [`BigUint`].
    pub(crate) fn from_decimal_digits(digits: &[u8]) -> Self {
        let first_nz = digits.iter().position(|&b| b != b'0');
        let Some(start) = first_nz else {
            return Self::zero();
        };
        let slice = &digits[start..];
        let limb_count = slice.len().div_ceil(LIMB_DIGITS);
        let mut limbs = Vec::with_capacity(limb_count);
        let mut end = slice.len();
        while end > 0 {
            let chunk_start = end.saturating_sub(LIMB_DIGITS);
            let mut val: u32 = 0;
            for &b in &slice[chunk_start..end] {
                val = val * 10 + u32::from(b - b'0');
            }
            limbs.push(val);
            end = chunk_start;
        }
        let mut out = Self { limbs };
        out.trim();
        out
    }

    /// Returns the number of base-10 digits (0 for zero).
    pub(crate) fn decimal_len(&self) -> usize {
        let Some(&top) = self.limbs.last() else {
            return 0;
        };
        let mut top_digits = 0usize;
        let mut v = top;
        while v > 0 {
            top_digits += 1;
            v /= 10;
        }
        (self.limbs.len() - 1) * LIMB_DIGITS + top_digits
    }

    /// Formats this integer in canonical base-10 without leading zeros (`"0"` for zero).
    pub(crate) fn to_decimal_string(&self) -> String {
        if self.is_zero() {
            return String::from("0");
        }
        let mut out = String::with_capacity(self.decimal_len());
        let last = self.limbs.len() - 1;
        out.push_str(&self.limbs[last].to_string());
        for &limb in self.limbs[..last].iter().rev() {
            let mut buf = [b'0'; LIMB_DIGITS];
            let mut v = limb;
            for slot in buf.iter_mut().rev() {
                *slot = b'0' + (v % 10) as u8;
                v /= 10;
            }
            if let Ok(s) = std::str::from_utf8(&buf) {
                out.push_str(s);
            }
        }
        out
    }

    /// Strips all trailing base-10 zeros in-place, returning the count removed.
    pub(crate) fn strip_trailing_zeros(&mut self) -> usize {
        if self.is_zero() {
            return 0;
        }
        let zero_limbs = self.limbs.iter().take_while(|&&l| l == 0).count();
        if zero_limbs > 0 {
            self.limbs.drain(0..zero_limbs);
        }
        let mut extra = 0usize;
        let mut low = self.limbs[0];
        while low % 10 == 0 {
            low /= 10;
            extra += 1;
        }
        if extra > 0 {
            let div = 10u32.pow(extra as u32);
            let _ = self.div_rem_u32_in_place(div);
        }
        zero_limbs * LIMB_DIGITS + extra
    }

    fn div_rem_u32_in_place(&mut self, divisor: u32) -> u32 {
        debug_assert!(divisor > 0);
        let d = u64::from(divisor);
        let mut rem: u64 = 0;
        for limb in self.limbs.iter_mut().rev() {
            let cur = rem * BASE_U64 + u64::from(*limb);
            *limb = (cur / d) as u32;
            rem = cur % d;
        }
        self.trim();
        rem as u32
    }

    pub(crate) fn mul_pow10(&self, k: usize) -> Self {
        if self.is_zero() || k == 0 {
            return self.clone();
        }
        let full_limbs = k / LIMB_DIGITS;
        let rem_digits = k % LIMB_DIGITS;
        let mut limbs = Vec::with_capacity(self.limbs.len() + full_limbs + 1);
        limbs.resize(full_limbs, 0);
        if rem_digits == 0 {
            limbs.extend_from_slice(&self.limbs);
        } else {
            let factor = 10u64.pow(rem_digits as u32);
            let mut carry: u64 = 0;
            for &l in &self.limbs {
                let prod = u64::from(l) * factor + carry;
                limbs.push((prod % BASE_U64) as u32);
                carry = prod / BASE_U64;
            }
            if carry > 0 {
                limbs.push(carry as u32);
            }
        }
        let mut out = Self { limbs };
        out.trim();
        out
    }

    pub(crate) fn add(&self, other: &Self) -> Self {
        let len = self.limbs.len().max(other.limbs.len());
        let mut limbs = Vec::with_capacity(len + 1);
        let mut carry: u64 = 0;
        for i in 0..len {
            let a = u64::from(self.limbs.get(i).copied().unwrap_or(0));
            let b = u64::from(other.limbs.get(i).copied().unwrap_or(0));
            let sum = a + b + carry;
            if sum >= BASE_U64 {
                limbs.push((sum - BASE_U64) as u32);
                carry = 1;
            } else {
                limbs.push(sum as u32);
                carry = 0;
            }
        }
        if carry > 0 {
            limbs.push(carry as u32);
        }
        Self { limbs }
    }

    /// Computes `self - other`, assuming `self >= other`.
    pub(crate) fn sub(&self, other: &Self) -> Self {
        debug_assert!(self >= other);
        let mut limbs = Vec::with_capacity(self.limbs.len());
        let mut borrow: i64 = 0;
        for (i, &limb_a) in self.limbs.iter().enumerate() {
            let a = i64::from(limb_a);
            let b = i64::from(other.limbs.get(i).copied().unwrap_or(0));
            let mut diff = a - b - borrow;
            if diff < 0 {
                diff += BASE_U64 as i64;
                borrow = 1;
            } else {
                borrow = 0;
            }
            limbs.push(diff as u32);
        }
        let mut out = Self { limbs };
        out.trim();
        out
    }

    pub(crate) fn mul_u32(&self, factor: u32) -> Self {
        if self.is_zero() || factor == 0 {
            return Self::zero();
        }
        let f = u64::from(factor);
        let mut limbs = Vec::with_capacity(self.limbs.len() + 1);
        let mut carry: u64 = 0;
        for &l in &self.limbs {
            let prod = u64::from(l) * f + carry;
            limbs.push((prod % BASE_U64) as u32);
            carry = prod / BASE_U64;
        }
        if carry > 0 {
            limbs.push(carry as u32);
        }
        Self { limbs }
    }

    pub(crate) fn mul(&self, other: &Self) -> Self {
        if self.is_zero() || other.is_zero() {
            return Self::zero();
        }
        let mut limbs = vec![0u32; self.limbs.len() + other.limbs.len()];
        for (i, &a) in self.limbs.iter().enumerate() {
            let mut carry: u64 = 0;
            let a64 = u64::from(a);
            for (j, &b) in other.limbs.iter().enumerate() {
                let prod = a64 * u64::from(b) + u64::from(limbs[i + j]) + carry;
                limbs[i + j] = (prod % BASE_U64) as u32;
                carry = prod / BASE_U64;
            }
            let mut idx = i + other.limbs.len();
            while carry > 0 {
                let sum = u64::from(limbs[idx]) + carry;
                limbs[idx] = (sum % BASE_U64) as u32;
                carry = sum / BASE_U64;
                idx += 1;
            }
        }
        let mut out = Self { limbs };
        out.trim();
        out
    }

    /// Computes `(quotient, remainder)` for `self / divisor` (`divisor > 0`).
    pub(crate) fn div_rem(&self, divisor: &Self) -> (Self, Self) {
        debug_assert!(!divisor.is_zero());
        if self < divisor {
            return (Self::zero(), self.clone());
        }
        if divisor.limbs.len() == 1 {
            let mut q = self.clone();
            let r = q.div_rem_u32_in_place(divisor.limbs[0]);
            return (q, Self::from_u64(u64::from(r)));
        }

        // Base-10^9 long division with binary search per quotient limb.
        let mut q_limbs = vec![0u32; self.limbs.len()];
        let mut rem = Self::zero();
        for i in (0..self.limbs.len()).rev() {
            // Shift `rem` left by one base-10^9 limb and add `self.limbs[i]`.
            if !rem.is_zero() || self.limbs[i] != 0 {
                rem.limbs.insert(0, self.limbs[i]);
            }
            if rem < *divisor {
                continue;
            }
            let mut lo: u32 = 1;
            let mut hi: u32 = BASE - 1;
            let mut best: u32 = 0;
            while lo <= hi {
                let mid = lo + (hi - lo) / 2;
                let prod = divisor.mul_u32(mid);
                match prod.cmp(&rem) {
                    Ordering::Less => {
                        best = mid;
                        lo = mid + 1;
                    }
                    Ordering::Equal => {
                        best = mid;
                        break;
                    }
                    Ordering::Greater => {
                        hi = mid - 1;
                    }
                }
            }
            q_limbs[i] = best;
            rem = rem.sub(&divisor.mul_u32(best));
        }
        let mut q = Self { limbs: q_limbs };
        q.trim();
        (q, rem)
    }

    pub(crate) fn gcd(&self, other: &Self) -> Self {
        let mut a = self.clone();
        let mut b = other.clone();
        while !b.is_zero() {
            let (_, r) = a.div_rem(&b);
            a = b;
            b = r;
        }
        a
    }
}

impl Ord for BigUint {
    fn cmp(&self, other: &Self) -> Ordering {
        self.limbs
            .len()
            .cmp(&other.limbs.len())
            .then_with(|| self.limbs.iter().rev().cmp(other.limbs.iter().rev()))
    }
}

impl PartialOrd for BigUint {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Exact arbitrary-precision base-10 decimal number.
///
/// Represents `(-1)^negative * digits * 10^(-scale)` in canonical form:
/// - Zero always has `negative == false`, `digits == 0`, `scale == 0`.
/// - Non-zero values have no trailing base-10 zeros in `digits`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Decimal {
    negative: bool,
    digits: BigUint,
    scale: i32,
}

impl Decimal {
    /// Default scale-gap ceiling when combining two decimals in arithmetic helpers.
    pub const DEFAULT_MAX_SCALE_GAP: usize = 4_096;

    /// Returns exact zero (`0`).
    #[must_use]
    pub const fn zero() -> Self {
        Self {
            negative: false,
            digits: BigUint::zero(),
            scale: 0,
        }
    }

    /// Returns exact one (`1`).
    #[must_use]
    pub fn one() -> Self {
        Self {
            negative: false,
            digits: BigUint::one(),
            scale: 0,
        }
    }

    /// Creates a [`Decimal`] from an `i64`.
    #[must_use]
    pub fn from_i64(value: i64) -> Self {
        Self::from_int_parts(value < 0, BigUint::from_u64(value.unsigned_abs()))
    }

    /// Creates a [`Decimal`] from a `u64`.
    #[must_use]
    pub fn from_u64(value: u64) -> Self {
        Self::from_int_parts(false, BigUint::from_u64(value))
    }

    /// Creates a [`Decimal`] from an `i128`.
    #[must_use]
    pub fn from_i128(value: i128) -> Self {
        Self::from_int_parts(value < 0, BigUint::from_u128(value.unsigned_abs()))
    }

    /// Creates a [`Decimal`] from a `u128`.
    #[must_use]
    pub fn from_u128(value: u128) -> Self {
        Self::from_int_parts(false, BigUint::from_u128(value))
    }

    fn from_int_parts(negative: bool, mut digits: BigUint) -> Self {
        if digits.is_zero() {
            return Self::zero();
        }
        let stripped = digits.strip_trailing_zeros();
        // Fixed-width integer types have at most 39 decimal digits, so `-stripped` always fits i32.
        let scale = -(stripped as i32);
        Self {
            negative,
            digits,
            scale,
        }
    }

    pub(crate) fn from_parts(negative: bool, mut digits: BigUint, scale: i32) -> Result<Self> {
        if digits.is_zero() {
            return Ok(Self::zero());
        }
        let stripped = digits.strip_trailing_zeros();
        let stripped_i32 =
            i32::try_from(stripped).map_err(|_| Error::invalid_schema("decimal scale overflow"))?;
        let new_scale = scale
            .checked_sub(stripped_i32)
            .ok_or_else(|| Error::invalid_schema("decimal scale overflow"))?;
        Ok(Self {
            negative,
            digits,
            scale: new_scale,
        })
    }

    /// Returns `true` if `self == 0`.
    #[must_use]
    pub fn is_zero(&self) -> bool {
        self.digits.is_zero()
    }

    /// Returns `true` if `self < 0`.
    #[must_use]
    pub const fn is_negative(&self) -> bool {
        self.negative
    }

    /// Returns `true` if `self > 0`.
    #[must_use]
    pub fn is_positive(&self) -> bool {
        !self.negative && !self.digits.is_zero()
    }

    /// Returns `true` if `self` has no non-zero fractional digits.
    #[must_use]
    pub fn is_integer(&self) -> bool {
        self.digits.is_zero() || self.scale <= 0
    }

    /// Returns the canonical base-10 scale (`value = mantissa * 10^(-scale)`).
    ///
    /// Positive values indicate fractional digits after the decimal point; negative values
    /// indicate trailing integer zeros.
    #[must_use]
    pub const fn scale(&self) -> i32 {
        self.scale
    }

    /// Returns the unscaled canonical mantissa (no trailing base-10 zeros) as `usize`, if it
    /// fits.
    #[must_use]
    pub fn mantissa_as_usize(&self) -> Option<usize> {
        self.digits.to_usize()
    }

    /// Returns `|self|`.
    #[must_use]
    pub fn abs(&self) -> Self {
        Self {
            negative: false,
            digits: self.digits.clone(),
            scale: self.scale,
        }
    }

    /// Returns `-self`.
    #[must_use]
    pub fn negate(&self) -> Self {
        if self.digits.is_zero() {
            Self::zero()
        } else {
            Self {
                negative: !self.negative,
                digits: self.digits.clone(),
                scale: self.scale,
            }
        }
    }

    /// Compares magnitudes `|self|` and `|other|` without expanding large exponents.
    fn cmp_magnitude(&self, other: &Self) -> Ordering {
        match (self.is_zero(), other.is_zero()) {
            (true, true) => return Ordering::Equal,
            (true, false) => return Ordering::Less,
            (false, true) => return Ordering::Greater,
            (false, false) => {}
        }
        let msd_a = self.digits.decimal_len() as i64 - 1 - i64::from(self.scale);
        let msd_b = other.digits.decimal_len() as i64 - 1 - i64::from(other.scale);
        if msd_a != msd_b {
            return msd_a.cmp(&msd_b);
        }
        // Same order of magnitude; compare canonical digit strings lexicographically.
        // Because neither mantissa has trailing zeros, prefix comparison is exact.
        let s_a = self.digits.to_decimal_string();
        let s_b = other.digits.to_decimal_string();
        s_a.cmp(&s_b)
    }

    /// Aligns `self` and `other` to a common scale `max(self.scale, other.scale)`, enforcing
    /// `max_scale_gap` to prevent blow-up on adversarial exponent differences.
    fn align_pair(&self, other: &Self, max_scale_gap: usize) -> Result<(BigUint, BigUint, i32)> {
        let common_scale = self.scale.max(other.scale);
        let shift_a = i64::from(common_scale) - i64::from(self.scale);
        let shift_b = i64::from(common_scale) - i64::from(other.scale);
        let max_shift = shift_a.max(shift_b);
        if max_shift < 0 || max_shift as usize > max_scale_gap {
            return Err(Error::budget_exceeded("max_compile_fuel", max_scale_gap));
        }
        let a = self.digits.mul_pow10(shift_a as usize);
        let b = other.digits.mul_pow10(shift_b as usize);
        Ok((a, b, common_scale))
    }

    /// Computes `self + other` exactly, failing with [`Error::BudgetExceeded`] if the scale gap
    /// exceeds `max_scale_gap`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BudgetExceeded`] if aligning the two scales requires shifting by more
    /// than `max_scale_gap` decimal places.
    pub fn checked_add(&self, other: &Self, max_scale_gap: usize) -> Result<Self> {
        if self.is_zero() {
            return Ok(other.clone());
        }
        if other.is_zero() {
            return Ok(self.clone());
        }
        let (a, b, scale) = self.align_pair(other, max_scale_gap)?;
        if self.negative == other.negative {
            Self::from_parts(self.negative, a.add(&b), scale)
        } else {
            match a.cmp(&b) {
                Ordering::Equal => Ok(Self::zero()),
                Ordering::Greater => Self::from_parts(self.negative, a.sub(&b), scale),
                Ordering::Less => Self::from_parts(other.negative, b.sub(&a), scale),
            }
        }
    }

    /// Computes `self - other` exactly, failing with [`Error::BudgetExceeded`] if the scale gap
    /// exceeds `max_scale_gap`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BudgetExceeded`] if aligning the two scales requires shifting by more
    /// than `max_scale_gap` decimal places.
    pub fn checked_sub(&self, other: &Self, max_scale_gap: usize) -> Result<Self> {
        self.checked_add(&other.negate(), max_scale_gap)
    }

    /// Returns the greatest integer `<= self`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BudgetExceeded`] if `self` has scale larger than `max_scale_gap` in
    /// magnitude when computing the integer part.
    pub fn floor_to_int(&self, max_scale_gap: usize) -> Result<Self> {
        if self.is_integer() {
            return Ok(self.clone());
        }
        let scale = self.scale as usize;
        if scale > max_scale_gap {
            // `0 < |self| < 1` if `digits.decimal_len() <= scale`, else too large to expand.
            if self.digits.decimal_len() <= scale {
                return Ok(if self.negative {
                    Self::from_i64(-1)
                } else {
                    Self::zero()
                });
            }
            return Err(Error::budget_exceeded("max_compile_fuel", max_scale_gap));
        }
        let pow10 = BigUint::one().mul_pow10(scale);
        let (q, r) = self.digits.div_rem(&pow10);
        if self.negative && !r.is_zero() {
            Self::from_parts(true, q.add(&BigUint::one()), 0)
        } else {
            Self::from_parts(self.negative, q, 0)
        }
    }

    /// Returns the least integer `>= self`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BudgetExceeded`] if computing the integer part exceeds `max_scale_gap`.
    pub fn ceil_to_int(&self, max_scale_gap: usize) -> Result<Self> {
        if self.is_integer() {
            return Ok(self.clone());
        }
        let scale = self.scale as usize;
        if scale > max_scale_gap {
            if self.digits.decimal_len() <= scale {
                return Ok(if self.negative {
                    Self::zero()
                } else {
                    Self::one()
                });
            }
            return Err(Error::budget_exceeded("max_compile_fuel", max_scale_gap));
        }
        let pow10 = BigUint::one().mul_pow10(scale);
        let (q, r) = self.digits.div_rem(&pow10);
        if !self.negative && !r.is_zero() {
            Self::from_parts(false, q.add(&BigUint::one()), 0)
        } else {
            Self::from_parts(self.negative, q, 0)
        }
    }

    /// Returns `true` if `self` is an exact integer multiple of `step` (`step > 0`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidSchema`] if `step <= 0`, or [`Error::BudgetExceeded`] if the
    /// scale alignment exceeds `max_scale_gap`.
    pub fn is_multiple_of(&self, step: &Self, max_scale_gap: usize) -> Result<bool> {
        if !step.is_positive() {
            return Err(Error::invalid_schema(
                "multipleOf must be strictly positive",
            ));
        }
        if self.is_zero() {
            return Ok(true);
        }
        let (a, b, _) = self.align_pair(step, max_scale_gap)?;
        let (_, r) = a.div_rem(&b);
        Ok(r.is_zero())
    }

    /// Computes the exact positive greatest common divisor of two positive decimals.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidSchema`] if either operand is not strictly positive, or
    /// [`Error::BudgetExceeded`] if scale alignment exceeds `max_scale_gap`.
    pub fn gcd(&self, other: &Self, max_scale_gap: usize) -> Result<Self> {
        if !self.is_positive() || !other.is_positive() {
            return Err(Error::invalid_schema(
                "gcd operands must be strictly positive",
            ));
        }
        let (a, b, scale) = self.align_pair(other, max_scale_gap)?;
        Self::from_parts(false, a.gcd(&b), scale)
    }

    /// Computes the exact positive least common multiple of two positive decimals.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidSchema`] if either operand is not strictly positive, or
    /// [`Error::BudgetExceeded`] if scale alignment exceeds `max_scale_gap`.
    pub fn lcm(&self, other: &Self, max_scale_gap: usize) -> Result<Self> {
        if !self.is_positive() || !other.is_positive() {
            return Err(Error::invalid_schema(
                "lcm operands must be strictly positive",
            ));
        }
        let (a, b, scale) = self.align_pair(other, max_scale_gap)?;
        let g = a.gcd(&b);
        let (q, _) = a.div_rem(&g);
        let prod = q.mul(&b);
        Self::from_parts(false, prod, scale)
    }

    /// Returns the smallest multiple of `step` (`step > 0`) that is `>= self`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidSchema`] if `step <= 0`, or [`Error::BudgetExceeded`] if scale
    /// alignment exceeds `max_scale_gap`.
    pub fn ceil_multiple(&self, step: &Self, max_scale_gap: usize) -> Result<Self> {
        if !step.is_positive() {
            return Err(Error::invalid_schema(
                "multipleOf must be strictly positive",
            ));
        }
        if self.is_zero() {
            return Ok(Self::zero());
        }
        let (a, b, scale) = self.align_pair(step, max_scale_gap)?;
        let (q, r) = a.div_rem(&b);
        if r.is_zero() {
            return Ok(self.clone());
        }
        if self.negative {
            // `-a = -(q*b + r)`, so `-q*b` is the smallest multiple `>= -a`.
            Self::from_parts(true, q.mul(&b), scale)
        } else {
            let next_q = q.add(&BigUint::one());
            Self::from_parts(false, next_q.mul(&b), scale)
        }
    }

    /// Returns the largest multiple of `step` (`step > 0`) that is `<= self`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidSchema`] if `step <= 0`, or [`Error::BudgetExceeded`] if scale
    /// alignment exceeds `max_scale_gap`.
    pub fn floor_multiple(&self, step: &Self, max_scale_gap: usize) -> Result<Self> {
        if !step.is_positive() {
            return Err(Error::invalid_schema(
                "multipleOf must be strictly positive",
            ));
        }
        if self.is_zero() {
            return Ok(Self::zero());
        }
        let (a, b, scale) = self.align_pair(step, max_scale_gap)?;
        let (q, r) = a.div_rem(&b);
        if r.is_zero() {
            return Ok(self.clone());
        }
        if self.negative {
            let next_q = q.add(&BigUint::one());
            Self::from_parts(true, next_q.mul(&b), scale)
        } else {
            Self::from_parts(false, q.mul(&b), scale)
        }
    }

    /// Returns the smallest multiple of `step` (`step > 0`) strictly `> self`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidSchema`] if `step <= 0`, or [`Error::BudgetExceeded`] if scale
    /// alignment exceeds `max_scale_gap`.
    pub fn next_multiple_above(&self, step: &Self, max_scale_gap: usize) -> Result<Self> {
        let c = self.ceil_multiple(step, max_scale_gap)?;
        if c == *self {
            c.checked_add(step, max_scale_gap)
        } else {
            Ok(c)
        }
    }

    /// Returns the largest multiple of `step` (`step > 0`) strictly `< self`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidSchema`] if `step <= 0`, or [`Error::BudgetExceeded`] if scale
    /// alignment exceeds `max_scale_gap`.
    pub fn prev_multiple_below(&self, step: &Self, max_scale_gap: usize) -> Result<Self> {
        let f = self.floor_multiple(step, max_scale_gap)?;
        if f == *self {
            f.checked_sub(step, max_scale_gap)
        } else {
            Ok(f)
        }
    }

    /// Splits this decimal into `(negative, int_digits, frac_digits)` in plain base-10 notation,
    /// where `int_digits` has no leading zeros (except `"0"`) and `frac_digits` has no trailing
    /// zeros (empty if integer).
    ///
    /// # Errors
    ///
    /// Returns [`Error::BudgetExceeded`] if the expanded plain decimal string would exceed
    /// `max_digits` digits.
    pub(crate) fn split_int_and_frac(&self, max_digits: usize) -> Result<(bool, String, String)> {
        if self.is_zero() {
            return Ok((false, String::from("0"), String::new()));
        }
        let raw = self.digits.to_decimal_string();
        if self.scale <= 0 {
            let trailing_zeros = (-i64::from(self.scale)) as usize;
            let total = raw.len().saturating_add(trailing_zeros);
            if total > max_digits {
                return Err(Error::budget_exceeded("max_dfa_states", max_digits));
            }
            let mut int_part = String::with_capacity(total);
            int_part.push_str(&raw);
            for _ in 0..trailing_zeros {
                int_part.push('0');
            }
            Ok((self.negative, int_part, String::new()))
        } else {
            let scale = self.scale as usize;
            if scale >= raw.len() {
                let leading_zeros = scale - raw.len();
                let total = 1usize
                    .saturating_add(leading_zeros)
                    .saturating_add(raw.len());
                if total > max_digits {
                    return Err(Error::budget_exceeded("max_dfa_states", max_digits));
                }
                let mut frac_part = String::with_capacity(scale);
                for _ in 0..leading_zeros {
                    frac_part.push('0');
                }
                frac_part.push_str(&raw);
                Ok((self.negative, String::from("0"), frac_part))
            } else {
                if raw.len() > max_digits {
                    return Err(Error::budget_exceeded("max_dfa_states", max_digits));
                }
                let split = raw.len() - scale;
                Ok((
                    self.negative,
                    raw[..split].to_string(),
                    raw[split..].to_string(),
                ))
            }
        }
    }
}

impl Ord for Decimal {
    fn cmp(&self, other: &Self) -> Ordering {
        let sign_a: i8 = if self.is_zero() {
            0
        } else if self.negative {
            -1
        } else {
            1
        };
        let sign_b: i8 = if other.is_zero() {
            0
        } else if other.negative {
            -1
        } else {
            1
        };
        if sign_a != sign_b {
            return sign_a.cmp(&sign_b);
        }
        match sign_a {
            0 => Ordering::Equal,
            1 => self.cmp_magnitude(other),
            _ => other.cmp_magnitude(self),
        }
    }
}

impl PartialOrd for Decimal {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl FromStr for Decimal {
    type Err = Error;

    /// Parses an exact RFC 8259 JSON number (`-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?`).
    fn from_str(s: &str) -> Result<Self> {
        let bytes = s.as_bytes();
        if bytes.is_empty() {
            return Err(Error::invalid_schema("empty JSON number"));
        }
        let mut pos = 0usize;
        let negative = if bytes[pos] == b'-' {
            pos += 1;
            true
        } else {
            false
        };

        // Integer part: `0` or `[1-9][0-9]*`.
        let int_start = pos;
        match bytes.get(pos).copied() {
            Some(b'0') => {
                pos += 1;
                if matches!(bytes.get(pos), Some(b'0'..=b'9')) {
                    return Err(Error::invalid_schema(format!(
                        "leading zero in JSON number `{s}`"
                    )));
                }
            }
            Some(b'1'..=b'9') => {
                pos += 1;
                while matches!(bytes.get(pos), Some(b'0'..=b'9')) {
                    pos += 1;
                }
            }
            _ => {
                return Err(Error::invalid_schema(format!("invalid JSON number `{s}`")));
            }
        }
        let int_end = pos;

        // Optional fractional part: `.` followed by one or more digits.
        let mut frac_start = pos;
        let mut frac_end = pos;
        if bytes.get(pos).copied() == Some(b'.') {
            pos += 1;
            frac_start = pos;
            while matches!(bytes.get(pos), Some(b'0'..=b'9')) {
                pos += 1;
            }
            frac_end = pos;
            if frac_start == frac_end {
                return Err(Error::invalid_schema(format!(
                    "missing fractional digits in JSON number `{s}`"
                )));
            }
        }

        // Optional exponent: `(e|E)[+-]?[0-9]+`.
        let mut exp: i64 = 0;
        if matches!(bytes.get(pos).copied(), Some(b'e' | b'E')) {
            pos += 1;
            let exp_neg = match bytes.get(pos).copied() {
                Some(b'-') => {
                    pos += 1;
                    true
                }
                Some(b'+') => {
                    pos += 1;
                    false
                }
                _ => false,
            };
            let exp_start = pos;
            while matches!(bytes.get(pos), Some(b'0'..=b'9')) {
                let d = i64::from(bytes[pos] - b'0');
                exp = exp
                    .checked_mul(10)
                    .and_then(|v| v.checked_add(d))
                    .ok_or_else(|| {
                        Error::invalid_schema(format!("exponent overflow in JSON number `{s}`"))
                    })?;
                pos += 1;
            }
            if pos == exp_start {
                return Err(Error::invalid_schema(format!(
                    "missing exponent digits in JSON number `{s}`"
                )));
            }
            if exp_neg {
                exp = -exp;
            }
        }

        if pos != bytes.len() {
            return Err(Error::invalid_schema(format!(
                "trailing characters in JSON number `{s}`"
            )));
        }

        // Combine integer and fractional digits.
        let frac_len = frac_end - frac_start;
        let mut combined = Vec::with_capacity((int_end - int_start) + frac_len);
        combined.extend_from_slice(&bytes[int_start..int_end]);
        combined.extend_from_slice(&bytes[frac_start..frac_end]);

        let mut digits = BigUint::from_decimal_digits(&combined);
        if digits.is_zero() {
            return Ok(Self::zero());
        }

        let stripped = digits.strip_trailing_zeros();
        let raw_scale = (frac_len as i64)
            .checked_sub(exp)
            .and_then(|v| v.checked_sub(stripped as i64))
            .ok_or_else(|| Error::invalid_schema(format!("scale overflow in JSON number `{s}`")))?;
        let scale = i32::try_from(raw_scale).map_err(|_| {
            Error::invalid_schema(format!("scale out of i32 range in JSON number `{s}`"))
        })?;

        Ok(Self {
            negative,
            digits,
            scale,
        })
    }
}

impl fmt::Display for Decimal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_zero() {
            return f.write_str("0");
        }
        if let Ok((neg, int_part, frac_part)) = self.split_int_and_frac(64) {
            if neg {
                f.write_str("-")?;
            }
            f.write_str(&int_part)?;
            if !frac_part.is_empty() {
                f.write_str(".")?;
                f.write_str(&frac_part)?;
            }
            return Ok(());
        }
        // Fallback to exact scientific notation for very large/small exponents.
        if self.negative {
            f.write_str("-")?;
        }
        let raw = self.digits.to_decimal_string();
        let exp = -i64::from(self.scale);
        write!(f, "{raw}e{exp}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dec(s: &str) -> Decimal {
        Decimal::from_str(s).unwrap()
    }

    #[test]
    fn parses_exact_decimals_and_rejects_malformed_json_numbers() {
        assert_eq!(dec("0"), Decimal::zero());
        assert_eq!(dec("-0"), Decimal::zero());
        assert_eq!(dec("-0.000e50"), Decimal::zero());
        assert_eq!(dec("0.0007").to_string(), "0.0007");
        assert_eq!(dec("1e-12").to_string(), "0.000000000001");
        assert_eq!(dec("1e20").to_string(), "100000000000000000000");
        assert_eq!(dec("1.50e-2"), dec("0.015"));
        assert_eq!(dec("18446744073709551616"), Decimal::from_u128(1u128 << 64));

        for bad in ["", "+1", "01", "-01", "1.", ".5", "1e", "1e+", "NaN", "1 2"] {
            assert!(Decimal::from_str(bad).is_err(), "expected `{bad}` to fail");
        }
    }

    #[test]
    fn orders_decimals_across_huge_exponents_without_overflow() {
        let mut vals = [
            dec("-1e1000000"),
            dec("-100"),
            dec("-1.25"),
            dec("-1e-1000000"),
            dec("0"),
            dec("1e-1000000"),
            dec("0.0007"),
            dec("0.1"),
            dec("1.2"),
            dec("1.200001"),
            dec("1.23"),
            dec("9223372036854775808"),
            dec("1e1000000"),
        ];
        let expected = vals.clone();
        vals.reverse();
        vals.sort();
        assert_eq!(vals, expected);
    }

    #[test]
    fn gcd_and_lcm_are_exact_for_fractional_steps() {
        let g = Decimal::DEFAULT_MAX_SCALE_GAP;
        assert_eq!(dec("0.2").lcm(&dec("0.3"), g).unwrap(), dec("0.6"));
        assert_eq!(dec("0.01").lcm(&dec("0.25"), g).unwrap(), dec("0.25"));
        assert_eq!(dec("0.0007").lcm(&dec("0.001"), g).unwrap(), dec("0.007"));
        assert_eq!(dec("1.5").lcm(&dec("1"), g).unwrap(), dec("3"));
        assert_eq!(dec("0.0007").gcd(&dec("0.0014"), g).unwrap(), dec("0.0007"));
        assert_eq!(dec("1e-12").lcm(&dec("1e-9"), g).unwrap(), dec("1e-9"));
    }

    #[test]
    fn floor_ceil_and_multiple_rounding_handle_negative_and_positive_values() {
        let g = Decimal::DEFAULT_MAX_SCALE_GAP;
        assert_eq!(dec("1.5").floor_to_int(g).unwrap(), dec("1"));
        assert_eq!(dec("1.5").ceil_to_int(g).unwrap(), dec("2"));
        assert_eq!(dec("-1.5").floor_to_int(g).unwrap(), dec("-2"));
        assert_eq!(dec("-1.5").ceil_to_int(g).unwrap(), dec("-1"));

        assert_eq!(
            dec("0.26").ceil_multiple(&dec("0.25"), g).unwrap(),
            dec("0.5")
        );
        assert_eq!(
            dec("0.26").floor_multiple(&dec("0.25"), g).unwrap(),
            dec("0.25")
        );
        assert_eq!(
            dec("-0.26").ceil_multiple(&dec("0.25"), g).unwrap(),
            dec("-0.25")
        );
        assert_eq!(
            dec("-0.26").floor_multiple(&dec("0.25"), g).unwrap(),
            dec("-0.5")
        );
        assert_eq!(
            dec("0.25").next_multiple_above(&dec("0.25"), g).unwrap(),
            dec("0.5")
        );
        assert_eq!(
            dec("0.25").prev_multiple_below(&dec("0.25"), g).unwrap(),
            dec("0")
        );
        assert!(dec("0.0021").is_multiple_of(&dec("0.0007"), g).unwrap());
        assert!(!dec("0.0022").is_multiple_of(&dec("0.0007"), g).unwrap());
    }

    #[test]
    fn from_parts_rejects_scale_underflow_instead_of_saturating() {
        let err = Decimal::from_parts(false, BigUint::from_u64(10), i32::MIN).unwrap_err();
        assert!(matches!(err, Error::InvalidSchema { .. }));
    }
}
