//! Iterative RFC 8259 JSON parser, exact value representation, and RFC 6901 JSON Pointer resolver.
//!
//! [`JsonValue`] stores numbers as exact [`Decimal`] values rather than `f64`, preserving
//! arbitrary-precision bounds and `multipleOf` steps, and stores objects in [`JsonObject`] to
//! preserve key declaration order.

use std::collections::HashMap;
use std::fmt;
use std::ops::Index;
use std::str::FromStr;

use crate::Error;
use crate::Limits;
use crate::Result;
use crate::decimal::Decimal;
use crate::schema::string::encode_json_string_literal;

/// Insertion-ordered JSON object mapping string keys to [`JsonValue`]s.
///
/// Preserves the declaration order of keys as parsed from JSON input while providing O(1) key
/// lookups. Equality ([`PartialEq`] / [`Eq`]) compares key-value pairs independent of key order,
/// matching RFC 8259 / JSON Schema value equality.
#[derive(Debug, Clone, Default)]
pub struct JsonObject {
    entries: Vec<(String, JsonValue)>,
    index: HashMap<String, usize>,
}

impl JsonObject {
    /// Creates an empty [`JsonObject`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an empty [`JsonObject`] with space preallocated for at least `capacity` entries.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            entries: Vec::with_capacity(capacity),
            index: HashMap::with_capacity(capacity),
        }
    }

    /// Returns the number of key-value pairs in the object.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if the object contains no key-value pairs.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Inserts a key-value pair, preserving the original key position if `key` already exists.
    ///
    /// Returns the previous value if `key` was already present.
    pub fn insert(&mut self, key: String, value: JsonValue) -> Option<JsonValue> {
        if let Some(&idx) = self.index.get(&key) {
            Some(std::mem::replace(&mut self.entries[idx].1, value))
        } else {
            let idx = self.entries.len();
            self.index.insert(key.clone(), idx);
            self.entries.push((key, value));
            None
        }
    }

    /// Returns a reference to the value corresponding to `key`, if present.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        self.index.get(key).map(|&idx| &self.entries[idx].1)
    }

    /// Returns `true` if the object contains `key`.
    #[must_use]
    pub fn contains_key(&self, key: &str) -> bool {
        self.index.contains_key(key)
    }

    /// Iterates over `(&String, &JsonValue)` pairs in declaration order.
    pub fn iter(
        &self,
    ) -> impl DoubleEndedIterator<Item = (&String, &JsonValue)> + ExactSizeIterator {
        self.entries.iter().map(|(k, v)| (k, v))
    }

    /// Iterates over keys in declaration order.
    pub fn keys(&self) -> impl DoubleEndedIterator<Item = &String> + ExactSizeIterator {
        self.entries.iter().map(|(k, _)| k)
    }

    /// Iterates over values in declaration order.
    pub fn values(&self) -> impl DoubleEndedIterator<Item = &JsonValue> + ExactSizeIterator {
        self.entries.iter().map(|(_, v)| v)
    }

    /// Consumes the object and iterates over its values in declaration order.
    pub fn into_values(self) -> impl DoubleEndedIterator<Item = JsonValue> + ExactSizeIterator {
        self.entries.into_iter().map(|(_, v)| v)
    }
}

impl PartialEq for JsonObject {
    fn eq(&self, other: &Self) -> bool {
        if self.entries.len() != other.entries.len() {
            return false;
        }
        self.entries
            .iter()
            .all(|(k, v)| other.get(k).is_some_and(|ov| ov == v))
    }
}

impl Eq for JsonObject {}

impl Index<&str> for JsonObject {
    type Output = JsonValue;

    fn index(&self, key: &str) -> &Self::Output {
        self.get(key).expect("no entry found for key")
    }
}

impl IntoIterator for JsonObject {
    type Item = (String, JsonValue);
    type IntoIter = std::vec::IntoIter<(String, JsonValue)>;

    fn into_iter(self) -> Self::IntoIter {
        self.entries.into_iter()
    }
}

impl<'a> IntoIterator for &'a JsonObject {
    type Item = (&'a String, &'a JsonValue);
    type IntoIter = std::iter::Map<
        std::slice::Iter<'a, (String, JsonValue)>,
        fn(&'a (String, JsonValue)) -> (&'a String, &'a JsonValue),
    >;

    fn into_iter(self) -> Self::IntoIter {
        self.entries.iter().map(|(k, v)| (k, v))
    }
}

impl FromIterator<(String, JsonValue)> for JsonObject {
    fn from_iter<T: IntoIterator<Item = (String, JsonValue)>>(iter: T) -> Self {
        let mut obj = Self::new();
        for (k, v) in iter {
            obj.insert(k, v);
        }
        obj
    }
}

/// Exact, deterministic RFC 8259 JSON value.
///
/// Object keys are stored in a [`JsonObject`] preserving declaration order and numbers are stored
/// as exact arbitrary-precision [`Decimal`] values.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JsonValue {
    /// JSON `null`.
    Null,
    /// JSON boolean (`true` or `false`).
    Bool(bool),
    /// Exact arbitrary-precision JSON number.
    Number(Decimal),
    /// Decoded UTF-8 JSON string.
    String(String),
    /// Ordered JSON array.
    Array(Vec<Self>),
    /// Insertion-ordered JSON object mapping keys to values.
    Object(JsonObject),
}

impl JsonValue {
    /// Parses an RFC 8259 JSON document iteratively, enforcing `limits.max_schema_depth`,
    /// `limits.max_json_values`, and `limits.max_compile_fuel`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidSchema`] on malformed JSON syntax or [`Error::BudgetExceeded`]
    /// if the document exceeds `limits`.
    pub fn parse(input: &str, limits: Limits) -> Result<Self> {
        let mut parser = JsonParser::new(input, limits);
        parser.parse_document()
    }

    /// Resolves an RFC 6901 JSON Pointer against `self`.
    ///
    /// An empty pointer (`""`) returns `Some(self)`. Any non-empty pointer must start with `'/'`;
    /// each segment is unescaped (`~1` -> `/`, `~0` -> `~`). Invalid escape sequences or
    /// non-canonical array indices (e.g. leading zeros like `"01"`) return `None`.
    #[must_use]
    pub fn pointer(&self, pointer: &str) -> Option<&Self> {
        if pointer.is_empty() {
            return Some(self);
        }
        let rest = pointer.strip_prefix('/')?;
        let mut current = self;
        for raw_segment in rest.split('/') {
            let segment = unescape_pointer_segment(raw_segment)?;
            match current {
                Self::Object(map) => {
                    current = map.get(segment.as_str())?;
                }
                Self::Array(items) => {
                    let idx = parse_rfc6901_array_index(&segment)?;
                    current = items.get(idx)?;
                }
                _ => return None,
            }
        }
        Some(current)
    }

    /// Returns `true` if `self` is [`Self::Null`].
    #[must_use]
    pub const fn is_null(&self) -> bool {
        matches!(self, Self::Null)
    }

    /// Returns the boolean value if `self` is [`Self::Bool`].
    #[must_use]
    pub const fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    /// Returns the exact [`Decimal`] if `self` is [`Self::Number`].
    #[must_use]
    pub const fn as_number(&self) -> Option<&Decimal> {
        match self {
            Self::Number(n) => Some(n),
            _ => None,
        }
    }

    /// Returns the string slice if `self` is [`Self::String`].
    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    /// Returns the slice of elements if `self` is [`Self::Array`].
    #[must_use]
    pub fn as_array(&self) -> Option<&[Self]> {
        match self {
            Self::Array(items) => Some(items.as_slice()),
            _ => None,
        }
    }

    /// Returns the object map if `self` is [`Self::Object`].
    #[must_use]
    pub const fn as_object(&self) -> Option<&JsonObject> {
        match self {
            Self::Object(map) => Some(map),
            _ => None,
        }
    }

    /// Returns `true` if `self` is [`Self::Bool`].
    #[must_use]
    pub const fn is_bool(&self) -> bool {
        matches!(self, Self::Bool(_))
    }

    /// Returns `true` if `self` is [`Self::Number`].
    #[must_use]
    pub const fn is_number(&self) -> bool {
        matches!(self, Self::Number(_))
    }

    /// Returns `true` if `self` is [`Self::String`].
    #[must_use]
    pub const fn is_string(&self) -> bool {
        matches!(self, Self::String(_))
    }

    /// Returns `true` if `self` is [`Self::Array`].
    #[must_use]
    pub const fn is_array(&self) -> bool {
        matches!(self, Self::Array(_))
    }

    /// Returns `true` if `self` is [`Self::Object`].
    #[must_use]
    pub const fn is_object(&self) -> bool {
        matches!(self, Self::Object(_))
    }

    /// Formats `self` as compact RFC 8259 JSON iteratively (safe on deeply nested values).
    #[must_use]
    pub fn to_json_string(&self) -> String {
        enum Frame<'a> {
            Value(&'a JsonValue),
            Literal(&'static str),
            Key(&'a str),
        }

        let mut out = String::new();
        let mut stack = vec![Frame::Value(self)];
        while let Some(frame) = stack.pop() {
            match frame {
                Frame::Literal(lit) => out.push_str(lit),
                Frame::Key(k) => {
                    out.push_str(&encode_json_string_literal(k));
                    out.push(':');
                }
                Frame::Value(val) => match val {
                    Self::Null => out.push_str("null"),
                    Self::Bool(true) => out.push_str("true"),
                    Self::Bool(false) => out.push_str("false"),
                    Self::Number(d) => out.push_str(&d.to_string()),
                    Self::String(s) => out.push_str(&encode_json_string_literal(s)),
                    Self::Array(items) => {
                        out.push('[');
                        stack.push(Frame::Literal("]"));
                        for (idx, item) in items.iter().enumerate().rev() {
                            stack.push(Frame::Value(item));
                            if idx > 0 {
                                stack.push(Frame::Literal(","));
                            }
                        }
                    }
                    Self::Object(map) => {
                        out.push('{');
                        stack.push(Frame::Literal("}"));
                        for (idx, (k, v)) in map.iter().enumerate().rev() {
                            stack.push(Frame::Value(v));
                            stack.push(Frame::Key(k));
                            if idx > 0 {
                                stack.push(Frame::Literal(","));
                            }
                        }
                    }
                },
            }
        }
        out
    }
}

impl fmt::Display for JsonValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_json_string())
    }
}

impl Drop for JsonValue {
    fn drop(&mut self) {
        let mut stack = Vec::new();
        match self {
            Self::Array(items) => stack.append(items),
            Self::Object(map) => {
                let taken = std::mem::take(map);
                stack.extend(taken.into_values());
            }
            _ => return,
        }
        while let Some(mut val) = stack.pop() {
            match &mut val {
                Self::Array(items) => stack.append(items),
                Self::Object(map) => {
                    let taken = std::mem::take(map);
                    stack.extend(taken.into_values());
                }
                _ => {}
            }
        }
    }
}

fn unescape_pointer_segment(segment: &str) -> Option<String> {
    if !segment.contains('~') {
        return Some(segment.to_string());
    }
    let mut out = String::with_capacity(segment.len());
    let mut chars = segment.chars();
    while let Some(ch) = chars.next() {
        if ch == '~' {
            match chars.next() {
                Some('0') => out.push('~'),
                Some('1') => out.push('/'),
                _ => return None,
            }
        } else {
            out.push(ch);
        }
    }
    Some(out)
}

fn parse_rfc6901_array_index(segment: &str) -> Option<usize> {
    if segment == "0" {
        return Some(0);
    }
    let bytes = segment.as_bytes();
    if bytes.is_empty() || bytes[0] == b'0' || !bytes.iter().all(u8::is_ascii_digit) {
        return None;
    }
    segment.parse::<usize>().ok()
}

enum OpenContainer {
    Array(Vec<JsonValue>),
    Object {
        map: JsonObject,
        pending_key: Option<String>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParserState {
    Value,
    ObjectKeyOrEnd,
    ObjectColon,
    ObjectCommaOrEnd,
    ArrayValueOrEnd,
    ArrayCommaOrEnd,
    Done,
}

struct JsonParser<'a> {
    input: &'a str,
    bytes: &'a [u8],
    pos: usize,
    limits: Limits,
    fuel_used: usize,
    values: usize,
}

impl<'a> JsonParser<'a> {
    const fn new(input: &'a str, limits: Limits) -> Self {
        Self {
            input,
            bytes: input.as_bytes(),
            pos: 0,
            limits,
            fuel_used: 0,
            values: 0,
        }
    }

    fn consume_fuel(&mut self, units: usize) -> Result<()> {
        self.fuel_used = self.fuel_used.saturating_add(units);
        if self.fuel_used > self.limits.max_compile_fuel {
            return Err(Error::budget_exceeded(
                "max_compile_fuel",
                self.limits.max_compile_fuel,
            ));
        }
        Ok(())
    }

    fn count_value(&mut self) -> Result<()> {
        self.values = self.values.saturating_add(1);
        if self.values > self.limits.max_json_values {
            return Err(Error::budget_exceeded(
                "max_json_values",
                self.limits.max_json_values,
            ));
        }
        Ok(())
    }

    fn skip_ws(&mut self) -> Result<()> {
        while let Some(&b) = self.bytes.get(self.pos) {
            if matches!(b, b' ' | b'\t' | b'\n' | b'\r') {
                self.consume_fuel(1)?;
                self.pos += 1;
            } else {
                break;
            }
        }
        Ok(())
    }

    fn parse_document(&mut self) -> Result<JsonValue> {
        let mut stack: Vec<OpenContainer> = Vec::new();
        let mut state = ParserState::Value;
        let mut root: Option<JsonValue> = None;

        loop {
            self.skip_ws()?;
            self.consume_fuel(1)?;

            match state {
                ParserState::Value => {
                    let Some(&b) = self.bytes.get(self.pos) else {
                        return Err(Error::invalid_schema(format!(
                            "unexpected end of JSON input at byte {}",
                            self.pos
                        )));
                    };
                    self.count_value()?;
                    match b {
                        b'{' => {
                            if stack.len() >= self.limits.max_schema_depth {
                                return Err(Error::budget_exceeded(
                                    "max_schema_depth",
                                    self.limits.max_schema_depth,
                                ));
                            }
                            self.pos += 1;
                            stack.push(OpenContainer::Object {
                                map: JsonObject::new(),
                                pending_key: None,
                            });
                            state = ParserState::ObjectKeyOrEnd;
                        }
                        b'[' => {
                            if stack.len() >= self.limits.max_schema_depth {
                                return Err(Error::budget_exceeded(
                                    "max_schema_depth",
                                    self.limits.max_schema_depth,
                                ));
                            }
                            self.pos += 1;
                            stack.push(OpenContainer::Array(Vec::new()));
                            state = ParserState::ArrayValueOrEnd;
                        }
                        _ => {
                            let scalar = self.parse_scalar()?;
                            state = attach_value(&mut stack, &mut root, scalar);
                        }
                    }
                }
                ParserState::ObjectKeyOrEnd => match self.bytes.get(self.pos).copied() {
                    Some(b'}') => {
                        self.pos += 1;
                        let Some(OpenContainer::Object { map, .. }) = stack.pop() else {
                            return Err(Error::invalid_schema("internal JSON parser state error"));
                        };
                        state = attach_value(&mut stack, &mut root, JsonValue::Object(map));
                    }
                    Some(b'"') => {
                        let key = self.parse_string()?;
                        if let Some(OpenContainer::Object { pending_key, .. }) = stack.last_mut() {
                            *pending_key = Some(key);
                        }
                        state = ParserState::ObjectColon;
                    }
                    _ => {
                        return Err(Error::invalid_schema(format!(
                            "expected JSON object key or `}}` at byte {}",
                            self.pos
                        )));
                    }
                },
                ParserState::ObjectColon => {
                    if self.bytes.get(self.pos).copied() != Some(b':') {
                        return Err(Error::invalid_schema(format!(
                            "expected `:` after JSON object key at byte {}",
                            self.pos
                        )));
                    }
                    self.pos += 1;
                    state = ParserState::Value;
                }
                ParserState::ObjectCommaOrEnd => match self.bytes.get(self.pos).copied() {
                    Some(b',') => {
                        self.pos += 1;
                        self.skip_ws()?;
                        if self.bytes.get(self.pos).copied() != Some(b'"') {
                            return Err(Error::invalid_schema(format!(
                                "expected JSON object key after `,` at byte {}",
                                self.pos
                            )));
                        }
                        let key = self.parse_string()?;
                        if let Some(OpenContainer::Object { pending_key, .. }) = stack.last_mut() {
                            *pending_key = Some(key);
                        }
                        state = ParserState::ObjectColon;
                    }
                    Some(b'}') => {
                        self.pos += 1;
                        let Some(OpenContainer::Object { map, .. }) = stack.pop() else {
                            return Err(Error::invalid_schema("internal JSON parser state error"));
                        };
                        state = attach_value(&mut stack, &mut root, JsonValue::Object(map));
                    }
                    _ => {
                        return Err(Error::invalid_schema(format!(
                            "expected `,` or `}}` in JSON object at byte {}",
                            self.pos
                        )));
                    }
                },
                ParserState::ArrayValueOrEnd => {
                    if self.bytes.get(self.pos).copied() == Some(b']') {
                        self.pos += 1;
                        let Some(OpenContainer::Array(items)) = stack.pop() else {
                            return Err(Error::invalid_schema("internal JSON parser state error"));
                        };
                        state = attach_value(&mut stack, &mut root, JsonValue::Array(items));
                    } else {
                        state = ParserState::Value;
                    }
                }
                ParserState::ArrayCommaOrEnd => match self.bytes.get(self.pos).copied() {
                    Some(b',') => {
                        self.pos += 1;
                        state = ParserState::Value;
                    }
                    Some(b']') => {
                        self.pos += 1;
                        let Some(OpenContainer::Array(items)) = stack.pop() else {
                            return Err(Error::invalid_schema("internal JSON parser state error"));
                        };
                        state = attach_value(&mut stack, &mut root, JsonValue::Array(items));
                    }
                    _ => {
                        return Err(Error::invalid_schema(format!(
                            "expected `,` or `]` in JSON array at byte {}",
                            self.pos
                        )));
                    }
                },
                ParserState::Done => {
                    if self.pos != self.bytes.len() {
                        return Err(Error::invalid_schema(format!(
                            "trailing characters after JSON document at byte {}",
                            self.pos
                        )));
                    }
                    return root.ok_or_else(|| Error::invalid_schema("empty JSON schema document"));
                }
            }
        }
    }

    fn parse_scalar(&mut self) -> Result<JsonValue> {
        let cur = self.pos;
        match self.bytes[cur] {
            b'"' => Ok(JsonValue::String(self.parse_string()?)),
            b't' => {
                if self.bytes.get(cur..cur + 4) == Some(b"true") {
                    self.pos = cur + 4;
                    Ok(JsonValue::Bool(true))
                } else {
                    Err(Error::invalid_schema(format!(
                        "invalid JSON literal at byte {cur}"
                    )))
                }
            }
            b'f' => {
                if self.bytes.get(cur..cur + 5) == Some(b"false") {
                    self.pos = cur + 5;
                    Ok(JsonValue::Bool(false))
                } else {
                    Err(Error::invalid_schema(format!(
                        "invalid JSON literal at byte {cur}"
                    )))
                }
            }
            b'n' => {
                if self.bytes.get(cur..cur + 4) == Some(b"null") {
                    self.pos = cur + 4;
                    Ok(JsonValue::Null)
                } else {
                    Err(Error::invalid_schema(format!(
                        "invalid JSON literal at byte {cur}"
                    )))
                }
            }
            b'-' | b'0'..=b'9' => Ok(JsonValue::Number(self.parse_number()?)),
            _ => Err(Error::invalid_schema(format!(
                "unexpected byte in JSON value at byte {cur}"
            ))),
        }
    }

    fn parse_string(&mut self) -> Result<String> {
        let start = self.pos;
        self.pos += 1; // skip opening `"`
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            self.consume_fuel(1)?;
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b < 0x20 {
                return Err(Error::invalid_schema(format!(
                    "unescaped control byte 0x{b:02X} in JSON string at byte {}",
                    self.pos
                )));
            }
            if b == b'\\' {
                self.pos += 1;
                let Some(&esc) = self.bytes.get(self.pos) else {
                    return Err(Error::invalid_schema(format!(
                        "unterminated escape in JSON string starting at byte {start}"
                    )));
                };
                match esc {
                    b'"' => {
                        out.push('"');
                        self.pos += 1;
                    }
                    b'\\' => {
                        out.push('\\');
                        self.pos += 1;
                    }
                    b'/' => {
                        out.push('/');
                        self.pos += 1;
                    }
                    b'b' => {
                        out.push('\u{08}');
                        self.pos += 1;
                    }
                    b'f' => {
                        out.push('\u{0C}');
                        self.pos += 1;
                    }
                    b'n' => {
                        out.push('\n');
                        self.pos += 1;
                    }
                    b'r' => {
                        out.push('\r');
                        self.pos += 1;
                    }
                    b't' => {
                        out.push('\t');
                        self.pos += 1;
                    }
                    b'u' => {
                        self.pos += 1;
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                return Err(Error::invalid_schema(format!(
                                    "unpaired UTF-16 high surrogate in JSON string at byte {}",
                                    self.pos
                                )));
                            }
                            self.pos += 2;
                            let low = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return Err(Error::invalid_schema(format!(
                                    "invalid UTF-16 low surrogate in JSON string at byte {}",
                                    self.pos
                                )));
                            }
                            let combined = 0x10000
                                + ((u32::from(code) - 0xD800) << 10)
                                + (u32::from(low) - 0xDC00);
                            let ch = char::from_u32(combined).ok_or_else(|| {
                                Error::invalid_schema("invalid Unicode scalar from surrogate pair")
                            })?;
                            out.push(ch);
                        } else if (0xDC00..=0xDFFF).contains(&code) {
                            return Err(Error::invalid_schema(format!(
                                "unpaired UTF-16 low surrogate in JSON string at byte {}",
                                self.pos
                            )));
                        } else {
                            let ch = char::from_u32(u32::from(code)).ok_or_else(|| {
                                Error::invalid_schema("invalid Unicode scalar in `\\uXXXX` escape")
                            })?;
                            out.push(ch);
                        }
                    }
                    _ => {
                        return Err(Error::invalid_schema(format!(
                            "invalid escape `\\{}` in JSON string at byte {}",
                            esc as char, self.pos
                        )));
                    }
                }
                continue;
            }
            let ch = self.input[self.pos..].chars().next().ok_or_else(|| {
                Error::invalid_schema(format!("invalid UTF-8 in JSON string at byte {}", self.pos))
            })?;
            out.push(ch);
            self.pos += ch.len_utf8();
        }
        Err(Error::invalid_schema(format!(
            "unterminated JSON string starting at byte {start}"
        )))
    }

    fn parse_hex4(&mut self) -> Result<u16> {
        let Some(slice) = self.bytes.get(self.pos..self.pos + 4) else {
            return Err(Error::invalid_schema(format!(
                "incomplete `\\uXXXX` escape in JSON string at byte {}",
                self.pos
            )));
        };
        let mut val = 0u16;
        for &b in slice {
            let digit = match b {
                b'0'..=b'9' => u16::from(b - b'0'),
                b'a'..=b'f' => u16::from(b - b'a' + 10),
                b'A'..=b'F' => u16::from(b - b'A' + 10),
                _ => {
                    return Err(Error::invalid_schema(format!(
                        "invalid hex digit in JSON `\\uXXXX` escape at byte {}",
                        self.pos
                    )));
                }
            };
            val = (val << 4) | digit;
        }
        self.pos += 4;
        Ok(val)
    }

    fn parse_number(&mut self) -> Result<Decimal> {
        let start = self.pos;
        if self.bytes.get(self.pos).copied() == Some(b'-') {
            self.pos += 1;
        }
        match self.bytes.get(self.pos).copied() {
            Some(b'0') => {
                self.pos += 1;
                if matches!(self.bytes.get(self.pos).copied(), Some(b'0'..=b'9')) {
                    return Err(Error::invalid_schema(format!(
                        "leading zero in JSON number at byte {start}"
                    )));
                }
            }
            Some(b'1'..=b'9') => {
                while matches!(self.bytes.get(self.pos).copied(), Some(b'0'..=b'9')) {
                    self.consume_fuel(1)?;
                    self.pos += 1;
                }
            }
            _ => {
                return Err(Error::invalid_schema(format!(
                    "invalid JSON number at byte {start}"
                )));
            }
        }
        if self.bytes.get(self.pos).copied() == Some(b'.') {
            self.pos += 1;
            if !matches!(self.bytes.get(self.pos).copied(), Some(b'0'..=b'9')) {
                return Err(Error::invalid_schema(format!(
                    "expected digit after `.` in JSON number at byte {start}"
                )));
            }
            while matches!(self.bytes.get(self.pos).copied(), Some(b'0'..=b'9')) {
                self.consume_fuel(1)?;
                self.pos += 1;
            }
        }
        if matches!(self.bytes.get(self.pos).copied(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.bytes.get(self.pos).copied(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.bytes.get(self.pos).copied(), Some(b'0'..=b'9')) {
                return Err(Error::invalid_schema(format!(
                    "expected exponent digits in JSON number at byte {start}"
                )));
            }
            while matches!(self.bytes.get(self.pos).copied(), Some(b'0'..=b'9')) {
                self.consume_fuel(1)?;
                self.pos += 1;
            }
        }
        Decimal::from_str(&self.input[start..self.pos])
    }
}

fn attach_value(
    stack: &mut [OpenContainer],
    root: &mut Option<JsonValue>,
    value: JsonValue,
) -> ParserState {
    match stack.last_mut() {
        None => {
            *root = Some(value);
            ParserState::Done
        }
        Some(OpenContainer::Array(items)) => {
            items.push(value);
            ParserState::ArrayCommaOrEnd
        }
        Some(OpenContainer::Object { map, pending_key }) => {
            if let Some(key) = pending_key.take() {
                map.insert(key, value);
            }
            ParserState::ObjectCommaOrEnd
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_exact_decimals_escapes_surrogates_and_nested_containers() {
        let doc = r#"{
            "null": null,
            "bool": true,
            "step": 0.0007,
            "tiny": 1e-12,
            "huge": 18446744073709551616,
            "str": "hello\n\uD83D\uDE00\"\\/",
            "arr": [false, -42, {"k/1~2": "v"}]
        }"#;
        let val = JsonValue::parse(doc, Limits::new()).unwrap();
        assert_eq!(val.pointer("/null"), Some(&JsonValue::Null));
        assert_eq!(val.pointer("/bool"), Some(&JsonValue::Bool(true)));
        assert_eq!(
            val.pointer("/step"),
            Some(&JsonValue::Number(Decimal::from_str("0.0007").unwrap()))
        );
        assert_eq!(
            val.pointer("/tiny"),
            Some(&JsonValue::Number(Decimal::from_str("1e-12").unwrap()))
        );
        assert_eq!(
            val.pointer("/huge"),
            Some(&JsonValue::Number(Decimal::from_u128(1u128 << 64)))
        );
        assert_eq!(
            val.pointer("/str"),
            Some(&JsonValue::String("hello\n😀\"\\/".to_string()))
        );
        assert_eq!(
            val.pointer("/arr/2/k~11~02"),
            Some(&JsonValue::String("v".to_string()))
        );
        assert_eq!(val.pointer(""), Some(&val));
        assert_eq!(val.pointer("/arr/01"), None);
        assert_eq!(val.pointer("/arr/2/k~2"), None);
        assert_eq!(val.pointer("no-leading-slash"), None);
    }

    #[test]
    fn iterative_parser_enforces_depth_and_value_budgets_without_stack_overflow() {
        let deep = format!("{}{}", "[".repeat(1000), "]".repeat(1000));
        let err = JsonValue::parse(&deep, Limits::new().with_max_schema_depth(64)).unwrap_err();
        assert!(matches!(
            err,
            Error::BudgetExceeded {
                budget: "max_schema_depth",
                limit: 64
            }
        ));

        let wide = format!("[{}]", vec!["0"; 50].join(","));
        let err = JsonValue::parse(&wide, Limits::new().with_max_json_values(20)).unwrap_err();
        assert!(matches!(
            err,
            Error::BudgetExceeded {
                budget: "max_json_values",
                limit: 20
            }
        ));
    }

    #[test]
    fn json_object_preserves_declaration_order_overwrites_in_place_and_compares_order_independently()
     {
        let limits = Limits::new();

        // Duplicate key uses last-wins value while preserving first-seen key position.
        let parsed = JsonValue::parse(r#"{"z": 1, "a": 2, "z": 3, "m": 4}"#, limits).unwrap();
        let obj = parsed.as_object().expect("object");
        let keys: Vec<&str> = obj.keys().map(String::as_str).collect();
        assert_eq!(keys, vec!["z", "a", "m"]);
        assert_eq!(obj["z"], JsonValue::Number(Decimal::from_i64(3)));
        assert_eq!(obj["a"], JsonValue::Number(Decimal::from_i64(2)));
        assert_eq!(obj["m"], JsonValue::Number(Decimal::from_i64(4)));
        assert_eq!(parsed.to_json_string(), r#"{"z":3,"a":2,"m":4}"#);

        // Direct `insert` overwrite returns previous value and preserves position.
        let mut manual = JsonObject::new();
        assert_eq!(
            manual.insert("first".to_owned(), JsonValue::Bool(true)),
            None
        );
        assert_eq!(
            manual.insert("second".to_owned(), JsonValue::Bool(false)),
            None
        );
        assert_eq!(
            manual.insert("first".to_owned(), JsonValue::Null),
            Some(JsonValue::Bool(true))
        );
        let manual_keys: Vec<&str> = manual.keys().map(String::as_str).collect();
        assert_eq!(manual_keys, vec!["first", "second"]);
        assert_eq!(manual["first"], JsonValue::Null);

        // Equality is order-independent (RFC 8259 / JSON Schema value semantics).
        let a = JsonValue::parse(r#"{"name": "Ada", "age": 36}"#, limits).unwrap();
        let b = JsonValue::parse(r#"{"age": 36, "name": "Ada"}"#, limits).unwrap();
        let c = JsonValue::parse(r#"{"name": "Ada", "age": 37}"#, limits).unwrap();
        assert_eq!(a, b);
        assert_ne!(a, c);
    }

    #[test]
    fn deeply_nested_json_value_drops_iteratively_without_stack_overflow() {
        let mut arr = JsonValue::Null;
        for _ in 0..50_000 {
            arr = JsonValue::Array(vec![arr]);
        }
        drop(arr);

        let mut obj = JsonValue::Null;
        for _ in 0..50_000 {
            let mut map = JsonObject::new();
            map.insert("nested".to_owned(), obj);
            obj = JsonValue::Object(map);
        }
        drop(obj);
    }

    #[test]
    fn rejects_trailing_garbage_and_malformed_escapes() {
        let limits = Limits::new();
        for bad in [
            "",
            "{} trailing",
            "{\"a\": 01}",
            "{\"a\": \"\\uD83D\"}",
            "{\"a\": \"raw\nnewline\"}",
            "[1,]",
        ] {
            assert!(
                matches!(
                    JsonValue::parse(bad, limits),
                    Err(Error::InvalidSchema { .. })
                ),
                "expected InvalidSchema for `{bad}`"
            );
        }
    }
}
