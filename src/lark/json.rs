//! Iterative RFC 8259 JSON object validator and span scanner for `%json` and `%llguidance`
//! directives.

use crate::Error;
use crate::Limits;
use crate::Result;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Container {
    Object,
    Array,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Expect {
    RootOpen,
    ObjectKeyOrEnd,
    ObjectColon,
    ObjectValue,
    ObjectCommaOrEnd,
    ArrayValue,
    ArrayValueOrEnd,
    ArrayCommaOrEnd,
}

/// Scans and validates a single RFC 8259 JSON object starting at `start` (pointing at `{`) in
/// `input`, returning the byte offset immediately after the matching closing `}`.
///
/// Enforces `limits.max_schema_depth`, `limits.max_json_values`, and `limits.max_compile_fuel`.
pub(super) fn scan_json_object(
    input: &str,
    start: usize,
    limits: Limits,
    fuel_used: &mut usize,
) -> Result<usize> {
    let bytes = input.as_bytes();
    let mut pos = start;
    let mut values = 0usize;
    let mut stack: Vec<Container> = Vec::new();
    let mut expect = Expect::RootOpen;

    loop {
        pos = skip_ws(bytes, pos, limits, fuel_used)?;
        consume_fuel(fuel_used, limits, 1)?;

        match expect {
            Expect::RootOpen => {
                if bytes.get(pos).copied() != Some(b'{') {
                    return Err(Error::invalid_lark(format!(
                        "expected JSON object `{{...}}` at byte {pos}"
                    )));
                }
                count_value(&mut values, limits)?;
                push_container(&mut stack, Container::Object, limits)?;
                pos += 1;
                expect = Expect::ObjectKeyOrEnd;
            }
            Expect::ObjectKeyOrEnd => {
                if bytes.get(pos).copied() == Some(b'}') {
                    stack.pop();
                    pos += 1;
                    if stack.is_empty() {
                        return Ok(pos);
                    }
                    expect = after_value_expect(&stack);
                } else {
                    if bytes.get(pos).copied() != Some(b'"') {
                        return Err(Error::invalid_lark(format!(
                            "expected JSON object string key or `}}` at byte {pos}"
                        )));
                    }
                    pos = scan_json_string(input, pos, limits, fuel_used)?;
                    expect = Expect::ObjectColon;
                }
            }
            Expect::ObjectColon => {
                if bytes.get(pos).copied() != Some(b':') {
                    return Err(Error::invalid_lark(format!(
                        "expected `:` after JSON object key at byte {pos}"
                    )));
                }
                pos += 1;
                expect = Expect::ObjectValue;
            }
            Expect::ObjectValue => {
                expect =
                    scan_value_start(input, &mut pos, &mut stack, &mut values, limits, fuel_used)?;
                if stack.is_empty() {
                    return Ok(pos);
                }
            }
            Expect::ObjectCommaOrEnd => match bytes.get(pos).copied() {
                Some(b',') => {
                    pos += 1;
                    pos = skip_ws(bytes, pos, limits, fuel_used)?;
                    if bytes.get(pos).copied() != Some(b'"') {
                        return Err(Error::invalid_lark(format!(
                            "expected JSON object key after `,` at byte {pos}"
                        )));
                    }
                    pos = scan_json_string(input, pos, limits, fuel_used)?;
                    expect = Expect::ObjectColon;
                }
                Some(b'}') => {
                    stack.pop();
                    pos += 1;
                    if stack.is_empty() {
                        return Ok(pos);
                    }
                    expect = after_value_expect(&stack);
                }
                _ => {
                    return Err(Error::invalid_lark(format!(
                        "expected `,` or `}}` in JSON object at byte {pos}"
                    )));
                }
            },
            Expect::ArrayValue => {
                expect =
                    scan_value_start(input, &mut pos, &mut stack, &mut values, limits, fuel_used)?;
            }
            Expect::ArrayValueOrEnd => {
                if bytes.get(pos).copied() == Some(b']') {
                    stack.pop();
                    pos += 1;
                    expect = after_value_expect(&stack);
                } else {
                    expect = scan_value_start(
                        input,
                        &mut pos,
                        &mut stack,
                        &mut values,
                        limits,
                        fuel_used,
                    )?;
                }
            }
            Expect::ArrayCommaOrEnd => match bytes.get(pos).copied() {
                Some(b',') => {
                    pos += 1;
                    expect = Expect::ArrayValue;
                }
                Some(b']') => {
                    stack.pop();
                    pos += 1;
                    expect = after_value_expect(&stack);
                }
                _ => {
                    return Err(Error::invalid_lark(format!(
                        "expected `,` or `]` in JSON array at byte {pos}"
                    )));
                }
            },
        }
    }
}

fn scan_value_start(
    input: &str,
    pos: &mut usize,
    stack: &mut Vec<Container>,
    values: &mut usize,
    limits: Limits,
    fuel_used: &mut usize,
) -> Result<Expect> {
    let bytes = input.as_bytes();
    let cur = *pos;
    let Some(&b) = bytes.get(cur) else {
        return Err(Error::invalid_lark(format!(
            "unexpected end of input expecting JSON value at byte {cur}"
        )));
    };
    count_value(values, limits)?;
    match b {
        b'{' => {
            push_container(stack, Container::Object, limits)?;
            *pos = cur + 1;
            Ok(Expect::ObjectKeyOrEnd)
        }
        b'[' => {
            push_container(stack, Container::Array, limits)?;
            *pos = cur + 1;
            Ok(Expect::ArrayValueOrEnd)
        }
        b'"' => {
            *pos = scan_json_string(input, cur, limits, fuel_used)?;
            Ok(after_value_expect(stack))
        }
        b't' => {
            if bytes.get(cur..cur + 4) == Some(b"true") {
                *pos = cur + 4;
                Ok(after_value_expect(stack))
            } else {
                Err(Error::invalid_lark(format!(
                    "invalid JSON literal at byte {cur}"
                )))
            }
        }
        b'f' => {
            if bytes.get(cur..cur + 5) == Some(b"false") {
                *pos = cur + 5;
                Ok(after_value_expect(stack))
            } else {
                Err(Error::invalid_lark(format!(
                    "invalid JSON literal at byte {cur}"
                )))
            }
        }
        b'n' => {
            if bytes.get(cur..cur + 4) == Some(b"null") {
                *pos = cur + 4;
                Ok(after_value_expect(stack))
            } else {
                Err(Error::invalid_lark(format!(
                    "invalid JSON literal at byte {cur}"
                )))
            }
        }
        b'-' | b'0'..=b'9' => {
            *pos = scan_json_number(bytes, cur, limits, fuel_used)?;
            Ok(after_value_expect(stack))
        }
        _ => Err(Error::invalid_lark(format!(
            "unexpected byte in JSON value at byte {cur}"
        ))),
    }
}

fn after_value_expect(stack: &[Container]) -> Expect {
    match stack.last() {
        Some(Container::Object) => Expect::ObjectCommaOrEnd,
        Some(Container::Array) => Expect::ArrayCommaOrEnd,
        None => Expect::RootOpen,
    }
}

fn skip_ws(bytes: &[u8], mut pos: usize, limits: Limits, fuel_used: &mut usize) -> Result<usize> {
    while let Some(&b) = bytes.get(pos) {
        if matches!(b, b' ' | b'\t' | b'\n' | b'\r') {
            consume_fuel(fuel_used, limits, 1)?;
            pos += 1;
        } else {
            break;
        }
    }
    Ok(pos)
}

fn consume_fuel(fuel_used: &mut usize, limits: Limits, units: usize) -> Result<()> {
    *fuel_used = fuel_used.saturating_add(units);
    if *fuel_used > limits.max_compile_fuel {
        return Err(Error::budget_exceeded(
            "max_compile_fuel",
            limits.max_compile_fuel,
        ));
    }
    Ok(())
}

fn count_value(values: &mut usize, limits: Limits) -> Result<()> {
    *values = values.saturating_add(1);
    if *values > limits.max_json_values {
        return Err(Error::budget_exceeded(
            "max_json_values",
            limits.max_json_values,
        ));
    }
    Ok(())
}

fn push_container(stack: &mut Vec<Container>, item: Container, limits: Limits) -> Result<()> {
    if stack.len() >= limits.max_schema_depth {
        return Err(Error::budget_exceeded(
            "max_schema_depth",
            limits.max_schema_depth,
        ));
    }
    stack.push(item);
    Ok(())
}

fn scan_json_string(
    input: &str,
    start: usize,
    limits: Limits,
    fuel_used: &mut usize,
) -> Result<usize> {
    let bytes = input.as_bytes();
    let mut pos = start + 1;
    while pos < bytes.len() {
        consume_fuel(fuel_used, limits, 1)?;
        let b = bytes[pos];
        if b == b'"' {
            return Ok(pos + 1);
        }
        if b < 0x20 {
            return Err(Error::invalid_lark(format!(
                "unescaped control byte 0x{b:02X} in JSON string at byte {pos}"
            )));
        }
        if b == b'\\' {
            pos += 1;
            let Some(&esc) = bytes.get(pos) else {
                return Err(Error::invalid_lark(format!(
                    "unterminated escape in JSON string starting at byte {start}"
                )));
            };
            match esc {
                b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {
                    pos += 1;
                }
                b'u' => {
                    pos += 1;
                    let code = parse_hex4(bytes, pos)?;
                    pos += 4;
                    if (0xD800..=0xDBFF).contains(&code) {
                        if bytes.get(pos..pos + 2) != Some(b"\\u") {
                            return Err(Error::invalid_lark(format!(
                                "unpaired UTF-16 high surrogate in JSON string at byte {pos}"
                            )));
                        }
                        pos += 2;
                        let low = parse_hex4(bytes, pos)?;
                        if !(0xDC00..=0xDFFF).contains(&low) {
                            return Err(Error::invalid_lark(format!(
                                "invalid UTF-16 low surrogate in JSON string at byte {pos}"
                            )));
                        }
                        pos += 4;
                    } else if (0xDC00..=0xDFFF).contains(&code) {
                        return Err(Error::invalid_lark(format!(
                            "unpaired UTF-16 low surrogate in JSON string at byte {pos}"
                        )));
                    }
                }
                _ => {
                    return Err(Error::invalid_lark(format!(
                        "invalid escape `\\{}` in JSON string at byte {pos}",
                        esc as char
                    )));
                }
            }
            continue;
        }
        let ch_len = input[pos..].chars().next().map_or(1, char::len_utf8);
        pos += ch_len;
    }
    Err(Error::invalid_lark(format!(
        "unterminated JSON string starting at byte {start}"
    )))
}

fn parse_hex4(bytes: &[u8], pos: usize) -> Result<u16> {
    let Some(slice) = bytes.get(pos..pos + 4) else {
        return Err(Error::invalid_lark(format!(
            "incomplete `\\uXXXX` escape in JSON string at byte {pos}"
        )));
    };
    let mut val = 0u16;
    for &b in slice {
        let digit = match b {
            b'0'..=b'9' => u16::from(b - b'0'),
            b'a'..=b'f' => u16::from(b - b'a' + 10),
            b'A'..=b'F' => u16::from(b - b'A' + 10),
            _ => {
                return Err(Error::invalid_lark(format!(
                    "invalid hex digit in JSON `\\uXXXX` escape at byte {pos}"
                )));
            }
        };
        val = (val << 4) | digit;
    }
    Ok(val)
}

fn scan_json_number(
    bytes: &[u8],
    start: usize,
    limits: Limits,
    fuel_used: &mut usize,
) -> Result<usize> {
    let mut pos = start;
    if bytes.get(pos).copied() == Some(b'-') {
        pos += 1;
    }
    match bytes.get(pos).copied() {
        Some(b'0') => {
            pos += 1;
            if matches!(bytes.get(pos).copied(), Some(b'0'..=b'9')) {
                return Err(Error::invalid_lark(format!(
                    "leading zero in JSON number at byte {start}"
                )));
            }
        }
        Some(b'1'..=b'9') => {
            while matches!(bytes.get(pos).copied(), Some(b'0'..=b'9')) {
                consume_fuel(fuel_used, limits, 1)?;
                pos += 1;
            }
        }
        _ => {
            return Err(Error::invalid_lark(format!(
                "invalid JSON number at byte {start}"
            )));
        }
    }

    if bytes.get(pos).copied() == Some(b'.') {
        pos += 1;
        if !matches!(bytes.get(pos).copied(), Some(b'0'..=b'9')) {
            return Err(Error::invalid_lark(format!(
                "expected digit after `.` in JSON number at byte {start}"
            )));
        }
        while matches!(bytes.get(pos).copied(), Some(b'0'..=b'9')) {
            consume_fuel(fuel_used, limits, 1)?;
            pos += 1;
        }
    }

    if matches!(bytes.get(pos).copied(), Some(b'e' | b'E')) {
        pos += 1;
        if matches!(bytes.get(pos).copied(), Some(b'+' | b'-')) {
            pos += 1;
        }
        if !matches!(bytes.get(pos).copied(), Some(b'0'..=b'9')) {
            return Err(Error::invalid_lark(format!(
                "expected exponent digits in JSON number at byte {start}"
            )));
        }
        while matches!(bytes.get(pos).copied(), Some(b'0'..=b'9')) {
            consume_fuel(fuel_used, limits, 1)?;
            pos += 1;
        }
    }

    Ok(pos)
}
