//! Regression tests for JSON Schema edge cases where `llguidance` failed or panicked:
//! fine `multipleOf` decimals, `> i64::MAX` / `< i64::MIN` integer bounds, `allOf` + numeric
//! bounds + recursive `$ref` intersections + post-intersection `default_number_bounds`, and
//! adversarial deep/cyclic schemas under tight `Limits`.

use std::fmt::Write as _;
use std::str::FromStr;
use std::sync::Arc;

use mskr::CompileOptions;
use mskr::Decimal;
use mskr::Error;
use mskr::JsonSchemaOptions;
use mskr::Limits;
use mskr::NumberBounds;
use mskr::TokenId;
use mskr::TokenTrie;
use mskr::TokenTrieBuilder;

fn ascii_trie() -> (Arc<TokenTrie>, TokenId) {
    let mut tb = TokenTrieBuilder::new();
    for b in 0u8..=127 {
        tb.add_normal_token([b]).expect("ascii byte");
    }
    let eos = tb.add_special_token("<|eos|>").expect("eos");
    tb.eos_ids(&[eos]);
    (Arc::new(tb.build().expect("ascii trie")), eos)
}

fn accepts_str(compiled: &mskr::CompiledGrammar, eos: TokenId, text: &str) -> bool {
    let mut masker = compiled.masker().expect("masker");
    for b in text.bytes() {
        match masker.try_accept(TokenId::from(b)) {
            Ok(true) => {}
            Ok(false) | Err(_) => return false,
        }
    }
    masker.is_accepting() && masker.try_accept(eos).unwrap_or(false)
}

#[test]
fn fine_multiple_of_decimals_and_lcm_intersection_are_exact() {
    let (trie, eos) = ascii_trie();
    let opts = CompileOptions::new();

    // 1. multipleOf: 1e-9
    let g_1e9 = mskr::CompiledGrammar::from_json_schema(
        r#"{"type": "number", "multipleOf": 1e-9}"#,
        Arc::clone(&trie),
        &opts,
    )
    .expect("compile multipleOf 1e-9");
    for (s, ok) in [
        ("0", true),
        ("0.000000001", true),
        ("1.000000002", true),
        ("-0.000000003", true),
        ("42", true),
        ("0.0000000005", false),
        ("0.0000000001", false),
    ] {
        assert_eq!(accepts_str(&g_1e9, eos, s), ok, "1e-9: {s}");
    }

    // 2. multipleOf: 1e-12
    let g_1e12 = mskr::CompiledGrammar::from_json_schema(
        r#"{"type": "number", "multipleOf": 1e-12}"#,
        Arc::clone(&trie),
        &opts,
    )
    .expect("compile multipleOf 1e-12");
    for (s, ok) in [
        ("0", true),
        ("0.000000000001", true),
        ("42.000000000007", true),
        ("-0.000000000009", true),
        ("0.0000000000001", false),
        ("0.0000000000005", false),
    ] {
        assert_eq!(accepts_str(&g_1e12, eos, s), ok, "1e-12: {s}");
    }

    // 3. multipleOf: 0.0007 (non-power-of-10 prime factor 7)
    let g_0007 = mskr::CompiledGrammar::from_json_schema(
        r#"{"type": "number", "multipleOf": 0.0007}"#,
        Arc::clone(&trie),
        &opts,
    )
    .expect("compile multipleOf 0.0007");
    for (s, ok) in [
        ("0", true),
        ("0.0007", true),
        ("0.0014", true),
        ("0.007", true),
        ("0.7", true),
        ("-0.0021", true),
        ("7", true),
        ("0.0001", false),
        ("0.0008", false),
        ("0.001", false),
        ("1", false),
    ] {
        assert_eq!(accepts_str(&g_0007, eos, s), ok, "0.0007: {s}");
    }

    // 4. allOf multipleOf: 0.3 AND multipleOf: 0.2 => lcm(0.3, 0.2) = 0.6
    let g_lcm = mskr::CompiledGrammar::from_json_schema(
        r#"{"allOf": [{"type": "number", "multipleOf": 0.3}, {"multipleOf": 0.2}]}"#,
        Arc::clone(&trie),
        &opts,
    )
    .expect("compile lcm(0.3, 0.2) = 0.6");
    for (s, ok) in [
        ("0", true),
        ("0.6", true),
        ("1.2", true),
        ("-1.8", true),
        ("6", true),
        ("0.2", false),
        ("0.3", false),
        ("0.4", false),
        ("0.9", false),
    ] {
        assert_eq!(accepts_str(&g_lcm, eos, s), ok, "lcm(0.3, 0.2): {s}");
    }
}

#[test]
fn integer_bounds_beyond_i64_range_are_exact() {
    let (trie, eos) = ascii_trie();
    let opts = CompileOptions::new();

    // Above i64::MAX (9223372036854775807).
    let g_hi = mskr::CompiledGrammar::from_json_schema(
        r#"{
            "type": "integer",
            "minimum": 9223372036854775808,
            "maximum": 9223372036854775810
        }"#,
        Arc::clone(&trie),
        &opts,
    )
    .expect("compile > i64::MAX integer bounds");

    for (s, ok) in [
        ("9223372036854775807", false),
        ("9223372036854775808", true),
        ("9223372036854775809", true),
        ("9223372036854775810", true),
        ("9223372036854775811", false),
    ] {
        assert_eq!(accepts_str(&g_hi, eos, s), ok, "hi: {s}");
    }

    // Below i64::MIN (-9223372036854775808).
    let g_lo = mskr::CompiledGrammar::from_json_schema(
        r#"{
            "type": "integer",
            "minimum": -9223372036854775810,
            "maximum": -9223372036854775809
        }"#,
        Arc::clone(&trie),
        &opts,
    )
    .expect("compile < i64::MIN integer bounds");

    for (s, ok) in [
        ("-9223372036854775811", false),
        ("-9223372036854775810", true),
        ("-9223372036854775809", true),
        ("-9223372036854775808", false),
    ] {
        assert_eq!(accepts_str(&g_lo, eos, s), ok, "lo: {s}");
    }

    // Arbitrary-precision 31-digit integer bound (far beyond u64::MAX).
    let g_huge = mskr::CompiledGrammar::from_json_schema(
        r#"{
            "type": "integer",
            "minimum": 1000000000000000000000000000000,
            "maximum": 1000000000000000000000000000002
        }"#,
        Arc::clone(&trie),
        &opts,
    )
    .expect("compile huge integer bounds");
    assert!(!accepts_str(&g_huge, eos, "999999999999999999999999999999"));
    assert!(accepts_str(&g_huge, eos, "1000000000000000000000000000000"));
    assert!(accepts_str(&g_huge, eos, "1000000000000000000000000000002"));
    assert!(!accepts_str(
        &g_huge,
        eos,
        "1000000000000000000000000000003"
    ));
}

#[test]
fn all_of_with_recursive_ref_numeric_bounds_and_default_number_bounds_succeeds() {
    let (trie, eos) = ascii_trie();

    // 1. Recursive `$ref` intersected via `allOf` with extra numeric bounds + `patternProperties`.
    let recursive_all_of = r##"{
        "$defs": {
            "node": {
                "type": "object",
                "properties": {
                    "count": {"type": "number", "minimum": 10},
                    "next": {"anyOf": [{"type": "null"}, {"$ref": "#/$defs/node"}]}
                },
                "patternProperties": {
                    "^c": {"type": "integer", "maximum": 20}
                },
                "required": ["count", "next"],
                "additionalProperties": false
            }
        },
        "allOf": [
            {"$ref": "#/$defs/node"},
            {
                "type": "object",
                "properties": {
                    "count": {"multipleOf": 5}
                }
            }
        ]
    }"##;
    let g_rec = mskr::CompiledGrammar::from_json_schema(
        recursive_all_of,
        Arc::clone(&trie),
        &CompileOptions::new(),
    )
    .expect("compile allOf + recursive $ref + patternProperties");

    assert!(accepts_str(&g_rec, eos, r#"{"count": 15, "next": null}"#));
    assert!(accepts_str(
        &g_rec,
        eos,
        r#"{"count": 20, "next": {"count": 12, "next": null}}"#
    ));
    // Root `count` must be a multiple of 5 (from allOf), and in 10..=20 integer (from properties ∩ patternProperties).
    assert!(!accepts_str(&g_rec, eos, r#"{"count": 12, "next": null}"#));
    assert!(!accepts_str(&g_rec, eos, r#"{"count": 25, "next": null}"#));
    assert!(!accepts_str(
        &g_rec,
        eos,
        r#"{"count": 15, "next": {"count": 21, "next": null}}"#
    ));

    // 2. Post-intersection `default_number_bounds` must NOT conflict with explicit user bounds
    //    above the default maximum, while still bounding unconstrained numbers.
    let bounds = NumberBounds::new()
        .with_minimum(Decimal::from_str("0").expect("0"))
        .with_maximum(Decimal::from_str("100").expect("100"));
    let bounded_opts = CompileOptions::new()
        .with_json_schema(JsonSchemaOptions::new().with_default_number_bounds(bounds));

    let schema = r#"{
        "type": "object",
        "properties": {
            "big": {
                "allOf": [
                    {"type": "integer"},
                    {"minimum": 1000, "maximum": 1005}
                ]
            },
            "free": {"type": "integer"}
        },
        "required": ["big", "free"],
        "additionalProperties": false
    }"#;
    let g_bounded =
        mskr::CompiledGrammar::from_json_schema(schema, Arc::clone(&trie), &bounded_opts)
            .expect("compile with post-intersection default_number_bounds");

    assert!(accepts_str(&g_bounded, eos, r#"{"big": 1002, "free": 50}"#));
    assert!(!accepts_str(&g_bounded, eos, r#"{"big": 999, "free": 50}"#));
    assert!(!accepts_str(
        &g_bounded,
        eos,
        r#"{"big": 1002, "free": 101}"#
    ));
    assert!(!accepts_str(
        &g_bounded,
        eos,
        r#"{"big": 1002, "free": -1}"#
    ));
}

#[test]
fn adversarial_deep_cyclic_and_budget_limited_schemas_never_overflow_stack() {
    let (trie, eos) = ascii_trie();

    // 1. 500-deep nested array schema hits `max_schema_depth` cleanly (no stack overflow).
    let mut deep = String::new();
    for _ in 0..500 {
        deep.push_str(r#"{"type":"array","items":"#);
    }
    deep.push_str(r#"{"type":"integer"}"#);
    for _ in 0..500 {
        deep.push('}');
    }
    let err =
        mskr::CompiledGrammar::from_json_schema(&deep, Arc::clone(&trie), &CompileOptions::new())
            .expect_err("500-deep schema must exceed default max_schema_depth");
    assert!(
        matches!(
            err,
            Error::BudgetExceeded {
                budget: "max_schema_depth",
                ..
            }
        ),
        "unexpected error: {err:?}"
    );

    // 2. 1000-property object schema under tight `max_json_values` budget.
    let mut wide = String::from(r#"{"type":"object","properties":{"#);
    for i in 0..1000 {
        if i > 0 {
            wide.push(',');
        }
        let _ = write!(wide, r#""k{i}":{{"type":"integer"}}"#);
    }
    wide.push_str("}}");
    let tight_values = CompileOptions::new().with_limits(Limits::new().with_max_json_values(500));
    let err = mskr::CompiledGrammar::from_json_schema(&wide, Arc::clone(&trie), &tight_values)
        .expect_err("1000-node object must exceed max_json_values=500");
    assert!(
        matches!(
            err,
            Error::BudgetExceeded {
                budget: "max_json_values",
                ..
            }
        ),
        "unexpected error: {err:?}"
    );

    // 3. Direct cyclic `$ref` and mutual cyclic `$ref`s do not overflow the stack.
    let direct_cycle = r##"{"$defs":{"loop":{"$ref":"#/$defs/loop"}},"$ref":"#/$defs/loop"}"##;
    let res = mskr::CompiledGrammar::from_json_schema(
        direct_cycle,
        Arc::clone(&trie),
        &CompileOptions::new(),
    );
    match res {
        Ok(g) => {
            let mut m = g.masker().expect("masker");
            assert!(!accepts_str(&g, eos, "null"));
            let mask = m.compute_mask().expect("mask");
            assert_eq!(mask.count_allowed(), 0);
        }
        Err(Error::InvalidSchema { .. } | Error::BudgetExceeded { .. }) => {}
        Err(other) => panic!("unexpected error on direct cycle: {other:?}"),
    }

    // 4. Excessive `$ref` count hits `max_refs` budget.
    let mut many_refs = String::from(r##"{"$defs":{"leaf":{"type":"integer"}},"anyOf":["##);
    for i in 0..50 {
        if i > 0 {
            many_refs.push(',');
        }
        many_refs.push_str(r##"{"$ref":"#/$defs/leaf"}"##);
    }
    many_refs.push_str("]}");
    let tight_refs = CompileOptions::new().with_limits(Limits::new().with_max_refs(10));
    let err = mskr::CompiledGrammar::from_json_schema(&many_refs, Arc::clone(&trie), &tight_refs)
        .expect_err("50 refs must exceed max_refs=10");
    assert!(
        matches!(
            err,
            Error::BudgetExceeded {
                budget: "max_refs",
                ..
            }
        ),
        "unexpected error: {err:?}"
    );

    // 5. Unsupported keywords and dialects return `Error::UnsupportedKeyword`.
    for schema in [
        r#"{"$schema": "http://json-schema.org/draft-04/schema#", "type": "string"}"#,
        r#"{"not": {"type": "null"}}"#,
        r#"{"if": {"type": "string"}, "then": {"minLength": 1}}"#,
    ] {
        let err = mskr::CompiledGrammar::from_json_schema(
            schema,
            Arc::clone(&trie),
            &CompileOptions::new(),
        )
        .expect_err("unsupported schema must fail");
        assert!(
            matches!(err, Error::UnsupportedKeyword { .. }),
            "expected UnsupportedKeyword for {schema}, got {err:?}"
        );
    }

    // 6. External or dangling `$ref` returns `Error::InvalidSchema`.
    for schema in [
        r#"{"$ref": "https://example.com/schema.json"}"#,
        r##"{"$ref": "#/$defs/does_not_exist"}"##,
        r#"{"type": "object", "#,
    ] {
        let err = mskr::CompiledGrammar::from_json_schema(
            schema,
            Arc::clone(&trie),
            &CompileOptions::new(),
        )
        .expect_err("invalid schema must fail");
        assert!(
            matches!(err, Error::InvalidSchema { .. }),
            "expected InvalidSchema for {schema}, got {err:?}"
        );
    }
}
