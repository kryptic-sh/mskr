//! Iterative JSON Schema dialect, shape, keyword, and `$ref` validator.
//!
//! Validates a [`JsonValue`] schema before IR lowering without unbounded recursion, enforcing
//! [`Limits::max_json_values`], [`Limits::max_schema_depth`], [`Limits::max_refs`], and
//! [`Limits::max_compile_fuel`].

use std::collections::BTreeMap;
use std::collections::HashMap;
use std::collections::HashSet;

use crate::Error;
use crate::Limits;
use crate::Result;
use crate::decimal::Decimal;
use crate::schema::json::JsonValue;

/// Accepted JSON Schema dialects.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SchemaDialect {
    /// JSON Schema Draft 2020-12 (also the default when `$schema` is omitted).
    Draft2020_12,
    /// JSON Schema Draft 2019-09.
    Draft2019_09,
    /// JSON Schema Draft-07.
    Draft07,
    /// JSON Schema Draft-06.
    Draft06,
}

impl SchemaDialect {
    /// Parses a `$schema` URI (with or without a trailing `#`) into an accepted dialect.
    #[must_use]
    pub fn from_uri(uri: &str) -> Option<Self> {
        match uri.trim_end_matches('#') {
            "https://json-schema.org/draft/2020-12/schema" => Some(Self::Draft2020_12),
            "https://json-schema.org/draft/2019-09/schema" => Some(Self::Draft2019_09),
            "http://json-schema.org/draft-07/schema"
            | "https://json-schema.org/draft-07/schema" => Some(Self::Draft07),
            "http://json-schema.org/draft-06/schema"
            | "https://json-schema.org/draft-06/schema" => Some(Self::Draft06),
            _ => None,
        }
    }

    /// Returns the canonical URI for this dialect.
    #[must_use]
    pub const fn canonical_uri(self) -> &'static str {
        match self {
            Self::Draft2020_12 => "https://json-schema.org/draft/2020-12/schema",
            Self::Draft2019_09 => "https://json-schema.org/draft/2019-09/schema",
            Self::Draft07 => "http://json-schema.org/draft-07/schema",
            Self::Draft06 => "http://json-schema.org/draft-06/schema",
        }
    }
}

/// Keywords that name a resource, shift the reference base URI, or switch dialect.
const IDENTITY_KEYWORDS: [&str; 8] = [
    "$id",
    "$anchor",
    "$dynamicAnchor",
    "$dynamicRef",
    "$recursiveRef",
    "$recursiveAnchor",
    "$vocabulary",
    "$schema",
];

/// Unsupported validation/applicator keywords refused with [`Error::UnsupportedKeyword`].
const UNSUPPORTED_KEYWORDS: [&str; 15] = [
    "not",
    "contains",
    "minContains",
    "maxContains",
    "if",
    "then",
    "else",
    "dependentSchemas",
    "dependentRequired",
    "dependencies",
    "propertyNames",
    "unevaluatedProperties",
    "unevaluatedItems",
    "uniqueItems",
    "contentSchema",
];

/// Keywords whose value is a single subschema (`items` may also be a list of subschemas).
const SCHEMA_ONE: [&str; 3] = ["additionalProperties", "additionalItems", "items"];

/// Keywords whose value is a list of subschemas.
const SCHEMA_LIST: [&str; 4] = ["allOf", "anyOf", "oneOf", "prefixItems"];

/// Keywords whose value is a map of names to subschemas.
const SCHEMA_MAP: [&str; 4] = ["$defs", "definitions", "patternProperties", "properties"];

/// Definition-container map keywords reached only via `$ref`.
const DEFINITIONS: [&str; 2] = ["$defs", "definitions"];

/// Valid JSON Schema `type` names.
const VALID_TYPES: [&str; 7] = [
    "null", "boolean", "integer", "number", "string", "array", "object",
];

/// Validates a JSON Schema document iteratively against `limits`, accepted dialects, supported
/// keywords, and local `#/...` JSON Pointer targets.
///
/// # Errors
///
/// Returns [`Error::UnsupportedKeyword`] on unsupported dialects or refused identity/validation
/// keywords, [`Error::InvalidSchema`] on malformed keyword values or invalid/external/dangling
/// `$ref`s, and [`Error::BudgetExceeded`] if any [`Limits`] budget is exceeded.
pub fn validate_schema(root: &JsonValue, limits: Limits) -> Result<SchemaDialect> {
    let mut fuel_used = 0usize;

    // 1. Count every JSON value and enforce raw nesting depth iteratively (even if `root` was
    //    constructed programmatically rather than via `JsonValue::parse`).
    check_raw_value_limits(root, limits, &mut fuel_used)?;

    // 2. Root must be a boolean schema or an object schema.
    let root_obj = match root {
        JsonValue::Bool(_) => return Ok(SchemaDialect::Draft2020_12),
        JsonValue::Object(obj) => obj,
        _ => {
            return Err(Error::invalid_schema(
                "JSON Schema root must be an object or boolean",
            ));
        }
    };

    // 3. Validate root `$schema` dialect.
    let dialect = match root_obj.get("$schema") {
        None => SchemaDialect::Draft2020_12,
        Some(JsonValue::String(uri)) => SchemaDialect::from_uri(uri).ok_or_else(|| {
            Error::unsupported_keyword(
                "$schema",
                format!(
                    "dialect `{uri}` is not supported: only draft-06, draft-07, 2019-09, and \
                     2020-12 are supported"
                ),
            )
        })?,
        Some(other) => {
            return Err(Error::invalid_schema(format!(
                "`$schema` must be a URI string, got `{other}`"
            )));
        }
    };

    // 4. Collect all walked schema positions and verify container shapes first.
    let positions = collect_schema_positions(root, limits, &mut fuel_used)?;

    // 5. Validate every walked schema object (keywords, value types, `$ref` resolution).
    let mut ref_count = 0usize;
    let mut stack = vec![(root, true)];
    while let Some((node, is_root)) = stack.pop() {
        consume_fuel(&mut fuel_used, limits, 1)?;
        let JsonValue::Object(obj) = node else {
            continue;
        };

        validate_schema_object(
            root,
            obj,
            is_root,
            dialect,
            &positions,
            &mut ref_count,
            limits,
        )?;

        for child in subschemas(obj, true) {
            stack.push((child, false));
        }
    }

    // 6. Verify reference-graph depth (longest simple path through `$ref`s <= max_schema_depth).
    check_ref_graph_depth(root, limits, &mut fuel_used)?;

    Ok(dialect)
}

fn check_raw_value_limits(root: &JsonValue, limits: Limits, fuel_used: &mut usize) -> Result<()> {
    let mut values = 0usize;
    let mut stack = vec![(root, 1usize)];
    while let Some((val, depth)) = stack.pop() {
        consume_fuel(fuel_used, limits, 1)?;
        values = values.saturating_add(1);
        if values > limits.max_json_values {
            return Err(Error::budget_exceeded(
                "max_json_values",
                limits.max_json_values,
            ));
        }
        if depth > limits.max_schema_depth {
            return Err(Error::budget_exceeded(
                "max_schema_depth",
                limits.max_schema_depth,
            ));
        }
        match val {
            JsonValue::Object(map) => {
                for child in map.values() {
                    stack.push((child, depth + 1));
                }
            }
            JsonValue::Array(items) => {
                for child in items {
                    stack.push((child, depth + 1));
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn collect_schema_positions(
    root: &JsonValue,
    limits: Limits,
    fuel_used: &mut usize,
) -> Result<HashSet<*const JsonValue>> {
    let mut seen = HashSet::new();
    let mut stack = vec![root];
    while let Some(node) = stack.pop() {
        consume_fuel(fuel_used, limits, 1)?;
        seen.insert(node as *const JsonValue);
        let JsonValue::Object(obj) = node else {
            continue;
        };
        if let Some(bad_key) = malformed_container(obj) {
            return Err(Error::invalid_schema(format!(
                "keyword `{bad_key}` holds the wrong kind of JSON value"
            )));
        }
        for child in subschemas(obj, true) {
            if !child.is_object() && !child.is_bool() {
                return Err(Error::invalid_schema(
                    "subschema must be a JSON object or boolean",
                ));
            }
            stack.push(child);
        }
    }
    Ok(seen)
}

fn validate_schema_object(
    root: &JsonValue,
    obj: &BTreeMap<String, JsonValue>,
    is_root: bool,
    dialect: SchemaDialect,
    positions: &HashSet<*const JsonValue>,
    ref_count: &mut usize,
    limits: Limits,
) -> Result<()> {
    // Check identity keywords (`$schema` is only allowed at the root).
    for kw in IDENTITY_KEYWORDS {
        if obj.contains_key(kw) {
            if kw == "$schema" && is_root {
                continue;
            }
            return Err(Error::unsupported_keyword(
                kw,
                "only local `#/...` references against the root document are supported",
            ));
        }
    }

    // Check dialect-specific keyword restrictions.
    if dialect != SchemaDialect::Draft2020_12 && obj.contains_key("prefixItems") {
        return Err(Error::unsupported_keyword(
            "prefixItems",
            format!("not part of dialect `{}`", dialect.canonical_uri()),
        ));
    }

    // Check unsupported validation/applicator keywords.
    for kw in UNSUPPORTED_KEYWORDS {
        if obj.contains_key(kw) {
            return Err(Error::unsupported_keyword(kw, "keyword is not supported"));
        }
    }

    // Validate `$ref`.
    if let Some(target) = obj.get("$ref") {
        *ref_count = ref_count.saturating_add(1);
        if *ref_count > limits.max_refs {
            return Err(Error::budget_exceeded("max_refs", limits.max_refs));
        }
        let target_str = target.as_str().ok_or_else(|| {
            Error::invalid_schema(format!("`$ref` must be a string, got `{target}`"))
        })?;
        let pointer = target_str.strip_prefix('#').ok_or_else(|| {
            Error::invalid_schema(format!(
                "`$ref` `{target_str}` is not supported: only local `#/...` pointers are supported"
            ))
        })?;
        if (!pointer.is_empty() && !pointer.starts_with('/')) || pointer.contains('%') {
            return Err(Error::invalid_schema(format!(
                "`$ref` `{target_str}` is not a valid local JSON Pointer"
            )));
        }
        let resolved = root.pointer(pointer).ok_or_else(|| {
            Error::invalid_schema(format!(
                "`$ref` `{target_str}` does not resolve to any value in the schema"
            ))
        })?;
        if !positions.contains(&(resolved as *const JsonValue)) {
            return Err(Error::invalid_schema(format!(
                "`$ref` `{target_str}` must resolve to a schema position, not data"
            )));
        }
    }

    // Validate `type`.
    if let Some(ty) = obj.get("type") {
        validate_type_keyword(ty)?;
    }

    // Validate `enum`.
    if let Some(en) = obj.get("enum") {
        if !en.is_array() {
            return Err(Error::invalid_schema("`enum` must be an array"));
        }
    }

    // Validate applicator arrays (`allOf`, `anyOf`, `oneOf`, `prefixItems`) are non-empty.
    for kw in SCHEMA_LIST {
        if let Some(JsonValue::Array(items)) = obj.get(kw) {
            if items.is_empty() {
                return Err(Error::invalid_schema(format!(
                    "`{kw}` must be a non-empty array of subschemas"
                )));
            }
        }
    }

    // Refuse conflicting `prefixItems` + tuple `items` array on the same schema object.
    if obj.contains_key("prefixItems") {
        if let Some(JsonValue::Array(_)) = obj.get("items") {
            return Err(Error::invalid_schema(
                "`prefixItems` cannot be combined with array-form `items`",
            ));
        }
    }

    // Validate numeric keywords.
    for kw in ["minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"] {
        if let Some(v) = obj.get(kw) {
            if !v.is_number() {
                return Err(Error::invalid_schema(format!("`{kw}` must be a number")));
            }
        }
    }
    if let Some(v) = obj.get("multipleOf") {
        let Some(d) = v.as_number() else {
            return Err(Error::invalid_schema("`multipleOf` must be a number"));
        };
        if !d.is_positive() {
            return Err(Error::invalid_schema(
                "`multipleOf` must be strictly positive",
            ));
        }
    }

    // Validate non-negative integer length/count keywords.
    for kw in [
        "minLength",
        "maxLength",
        "minItems",
        "maxItems",
        "minProperties",
        "maxProperties",
    ] {
        if let Some(v) = obj.get(kw) {
            parse_non_negative_usize(kw, v)?;
        }
    }

    // Validate string keywords.
    if let Some(v) = obj.get("pattern") {
        if !v.is_string() {
            return Err(Error::invalid_schema("`pattern` must be a string"));
        }
    }
    if let Some(v) = obj.get("format") {
        if !v.is_string() {
            return Err(Error::invalid_schema("`format` must be a string"));
        }
    }

    // Validate `required`.
    if let Some(v) = obj.get("required") {
        let Some(arr) = v.as_array() else {
            return Err(Error::invalid_schema(
                "`required` must be an array of strings",
            ));
        };
        for item in arr {
            if !item.is_string() {
                return Err(Error::invalid_schema(
                    "`required` must contain only strings",
                ));
            }
        }
    }

    Ok(())
}

fn validate_type_keyword(ty: &JsonValue) -> Result<()> {
    match ty {
        JsonValue::String(s) => {
            if VALID_TYPES.contains(&s.as_str()) {
                Ok(())
            } else {
                Err(Error::invalid_schema(format!("unknown `type` `{s}`")))
            }
        }
        JsonValue::Array(items) => {
            if items.is_empty() {
                return Err(Error::invalid_schema("`type` array must not be empty"));
            }
            let mut seen = HashSet::with_capacity(items.len());
            for item in items {
                let Some(s) = item.as_str() else {
                    return Err(Error::invalid_schema(
                        "`type` array must contain only strings",
                    ));
                };
                if !VALID_TYPES.contains(&s) {
                    return Err(Error::invalid_schema(format!("unknown `type` `{s}`")));
                }
                if !seen.insert(s) {
                    return Err(Error::invalid_schema(format!(
                        "duplicate entry `{s}` in `type` array"
                    )));
                }
            }
            Ok(())
        }
        _ => Err(Error::invalid_schema(
            "`type` must be a string or array of strings",
        )),
    }
}

/// Parses a JSON Schema non-negative integer keyword (`minLength`, `maxItems`, etc.) into `usize`.
pub(crate) fn parse_non_negative_usize(keyword: &str, value: &JsonValue) -> Result<usize> {
    let Some(d) = value.as_number() else {
        return Err(Error::invalid_schema(format!(
            "`{keyword}` must be a non-negative integer"
        )));
    };
    decimal_to_usize(d).ok_or_else(|| {
        Error::invalid_schema(format!(
            "`{keyword}` must be a non-negative integer fitting in usize"
        ))
    })
}

fn decimal_to_usize(d: &Decimal) -> Option<usize> {
    if d.is_negative() || !d.is_integer() {
        return None;
    }
    if d.is_zero() {
        return Some(0);
    }
    let (_, int_part, frac_part) = d.split_int_and_frac(32).ok()?;
    if !frac_part.is_empty() {
        return None;
    }
    int_part.parse::<usize>().ok()
}

fn malformed_container(obj: &BTreeMap<String, JsonValue>) -> Option<&str> {
    obj.iter().find_map(|(k, v)| {
        let k = k.as_str();
        let ok = if SCHEMA_LIST.contains(&k) {
            v.is_array()
        } else if SCHEMA_MAP.contains(&k) {
            v.is_object()
        } else if SCHEMA_ONE.contains(&k) {
            v.is_object() || v.is_bool() || (k == "items" && v.is_array())
        } else {
            true
        };
        (!ok).then_some(k)
    })
}

fn subschemas(obj: &BTreeMap<String, JsonValue>, with_definitions: bool) -> Vec<&JsonValue> {
    let mut out = Vec::new();
    for (k, v) in obj {
        let k = k.as_str();
        if SCHEMA_ONE.contains(&k) {
            match v {
                JsonValue::Array(items) if k == "items" => out.extend(items),
                other => out.push(other),
            }
        } else if SCHEMA_LIST.contains(&k) {
            if let JsonValue::Array(items) = v {
                out.extend(items);
            }
        } else if SCHEMA_MAP.contains(&k) && (with_definitions || !DEFINITIONS.contains(&k)) {
            if let JsonValue::Object(map) = v {
                out.extend(map.values());
            }
        }
    }
    out
}

struct RefVertex {
    own_depth: usize,
    refs: Vec<(usize, usize)>,
}

/// Checks that the longest simple path through the `$ref` graph does not exceed
/// `limits.max_schema_depth` using iterative Tarjan SCC condensation.
fn check_ref_graph_depth(root: &JsonValue, limits: Limits, fuel_used: &mut usize) -> Result<()> {
    let mut index: HashMap<*const JsonValue, usize> = HashMap::new();
    let mut nodes: Vec<&JsonValue> = vec![root];
    index.insert(root as *const JsonValue, 0);
    let mut vertices: Vec<RefVertex> = Vec::new();

    let mut next = 0usize;
    while next < nodes.len() {
        let start = nodes[next];
        let mut own_depth = 0usize;
        let mut refs = Vec::new();
        let mut stack = vec![(start, 1usize)];
        while let Some((node, level)) = stack.pop() {
            consume_fuel(fuel_used, limits, 1)?;
            let JsonValue::Object(obj) = node else {
                continue;
            };
            own_depth = own_depth.max(level);
            if own_depth > limits.max_schema_depth {
                return Err(Error::budget_exceeded(
                    "max_schema_depth",
                    limits.max_schema_depth,
                ));
            }
            if let Some(target_str) = obj.get("$ref").and_then(JsonValue::as_str) {
                if let Some(ptr) = target_str.strip_prefix('#') {
                    if let Some(target) = root.pointer(ptr) {
                        let id = *index.entry(target as *const JsonValue).or_insert_with(|| {
                            nodes.push(target);
                            nodes.len() - 1
                        });
                        refs.push((level, id));
                    }
                }
            }
            for child in subschemas(obj, false) {
                stack.push((child, level + 1));
            }
        }
        vertices.push(RefVertex { own_depth, refs });
        next += 1;
    }

    // Iterative Tarjan SCC to compute longest simple-path height in reverse topological order.
    let n = vertices.len();
    let mut height = vec![0usize; n];
    let mut order = vec![usize::MAX; n];
    let mut low = vec![usize::MAX; n];
    let mut on_stack = vec![false; n];
    let mut scc_stack: Vec<usize> = Vec::new();
    let mut counter = 0usize;

    for start in 0..n {
        if order[start] != usize::MAX {
            continue;
        }
        let mut call: Vec<(usize, usize)> = vec![(start, 0)];
        order[start] = counter;
        low[start] = counter;
        counter += 1;
        scc_stack.push(start);
        on_stack[start] = true;

        while let Some(&mut (v, ref mut edge)) = call.last_mut() {
            consume_fuel(fuel_used, limits, 1)?;
            if let Some(&(_, w)) = vertices[v].refs.get(*edge) {
                *edge += 1;
                if order[w] == usize::MAX {
                    order[w] = counter;
                    low[w] = counter;
                    counter += 1;
                    scc_stack.push(w);
                    on_stack[w] = true;
                    call.push((w, 0));
                } else if on_stack[w] {
                    low[v] = low[v].min(order[w]);
                }
                continue;
            }
            call.pop();
            if let Some(&(parent, _)) = call.last() {
                low[parent] = low[parent].min(low[v]);
            }
            if low[v] != order[v] {
                continue;
            }
            let mut members = Vec::new();
            while let Some(w) = scc_stack.pop() {
                on_stack[w] = false;
                members.push(w);
                if w == v {
                    break;
                }
            }
            let h = if members.len() == 1 {
                let m = members[0];
                vertices[m]
                    .refs
                    .iter()
                    .filter(|&&(_, t)| t != m)
                    .map(|&(lvl, t)| lvl.saturating_add(height[t]))
                    .fold(vertices[m].own_depth, usize::max)
            } else {
                let within: usize = members.iter().map(|&m| vertices[m].own_depth).sum();
                let out = members
                    .iter()
                    .flat_map(|&m| vertices[m].refs.iter())
                    .filter(|&&(_, t)| !members.contains(&t))
                    .map(|&(lvl, t)| lvl.saturating_add(height[t]))
                    .max()
                    .unwrap_or(0);
                within.saturating_add(out)
            };
            for &m in &members {
                height[m] = h;
            }
        }
    }

    if height[0] > limits.max_schema_depth {
        return Err(Error::budget_exceeded(
            "max_schema_depth",
            limits.max_schema_depth,
        ));
    }
    Ok(())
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

#[cfg(test)]
mod tests {
    use super::*;

    fn validate_str(s: &str, limits: Limits) -> Result<SchemaDialect> {
        let val = JsonValue::parse(s, limits)?;
        validate_schema(&val, limits)
    }

    #[test]
    fn accepts_supported_dialects_and_refuses_draft_04_and_unknown_dialects() {
        let limits = Limits::new();
        assert_eq!(
            validate_str(r#"{"type": "string"}"#, limits).unwrap(),
            SchemaDialect::Draft2020_12
        );
        assert_eq!(
            validate_str(
                r#"{"$schema": "https://json-schema.org/draft/2020-12/schema#"}"#,
                limits
            )
            .unwrap(),
            SchemaDialect::Draft2020_12
        );
        assert_eq!(
            validate_str(
                r#"{"$schema": "https://json-schema.org/draft/2019-09/schema"}"#,
                limits
            )
            .unwrap(),
            SchemaDialect::Draft2019_09
        );
        assert_eq!(
            validate_str(
                r#"{"$schema": "http://json-schema.org/draft-07/schema#"}"#,
                limits
            )
            .unwrap(),
            SchemaDialect::Draft07
        );
        assert_eq!(
            validate_str(
                r#"{"$schema": "http://json-schema.org/draft-06/schema"}"#,
                limits
            )
            .unwrap(),
            SchemaDialect::Draft06
        );

        for bad in [
            r#"{"$schema": "http://json-schema.org/draft-04/schema#"}"#,
            r#"{"$schema": "https://example.com/custom-dialect"}"#,
            r#"{"properties": {"a": {"$schema": "https://json-schema.org/draft/2020-12/schema"}}}"#,
        ] {
            assert!(
                matches!(
                    validate_str(bad, limits),
                    Err(Error::UnsupportedKeyword { ref keyword, .. }) if keyword == "$schema"
                ),
                "expected UnsupportedKeyword($schema) for `{bad}`"
            );
        }
        assert!(matches!(
            validate_str(r#"{"$schema": 42}"#, limits),
            Err(Error::InvalidSchema { .. })
        ));
    }

    #[test]
    fn refuses_identity_and_unsupported_keywords_while_ignoring_annotations() {
        let limits = Limits::new();

        // Annotations and data under properties/const/enum/default are accepted.
        let annotated = r#"{
            "title": "User",
            "description": "A user object",
            "default": {"$ref": "https://example.com/ignored", "$id": "urn:x"},
            "examples": [{"not": true}],
            "$comment": "pure annotation",
            "readOnly": false,
            "writeOnly": false,
            "deprecated": true,
            "type": "object",
            "properties": {
                "$id": {"type": "string"},
                "not": {"type": "boolean"}
            }
        }"#;
        assert!(validate_str(annotated, limits).is_ok());

        for (bad, expected_kw) in [
            (r#"{"$id": "https://example.com/a"}"#, "$id"),
            (r#"{"$anchor": "foo"}"#, "$anchor"),
            (r##"{"$dynamicRef": "#foo"}"##, "$dynamicRef"),
            (r#"{"$dynamicAnchor": "foo"}"#, "$dynamicAnchor"),
            (r#"{"$vocabulary": {}}"#, "$vocabulary"),
            (r#"{"not": {"type": "null"}}"#, "not"),
            (r#"{"contains": {"type": "string"}}"#, "contains"),
            (
                r#"{"if": {"type": "number"}, "then": {"minimum": 0}, "else": {"type": "string"}}"#,
                "if",
            ),
            (
                r#"{"dependentSchemas": {"a": {"required": ["b"]}}}"#,
                "dependentSchemas",
            ),
            (
                r#"{"dependentRequired": {"a": ["b"]}}"#,
                "dependentRequired",
            ),
            (r#"{"dependencies": {"a": ["b"]}}"#, "dependencies"),
            (r#"{"propertyNames": {"minLength": 1}}"#, "propertyNames"),
            (
                r#"{"unevaluatedProperties": false}"#,
                "unevaluatedProperties",
            ),
            (r#"{"unevaluatedItems": false}"#, "unevaluatedItems"),
            (r#"{"uniqueItems": true}"#, "uniqueItems"),
            (
                r#"{"$schema": "http://json-schema.org/draft-07/schema#", "prefixItems": [{"type": "string"}]}"#,
                "prefixItems",
            ),
        ] {
            assert!(
                matches!(
                    validate_str(bad, limits),
                    Err(Error::UnsupportedKeyword { ref keyword, .. }) if keyword == expected_kw
                ),
                "expected UnsupportedKeyword(`{expected_kw}`) for `{bad}`, got {:?}",
                validate_str(bad, limits)
            );
        }
    }

    #[test]
    fn validates_local_json_pointer_refs_and_refuses_remote_or_data_refs() {
        let limits = Limits::new();

        for ok in [
            r##"{"$ref": "#"}"##,
            r##"{"$ref": "#/$defs/a~1b~0c", "$defs": {"a/b~c": {"type": "string"}}}"##,
            r##"{"$ref": "#/definitions/Item", "definitions": {"Item": {"type": "integer"}}}"##,
            r##"{"items": [{"type": "string"}, true], "$ref": "#/items/1"}"##,
        ] {
            assert!(validate_str(ok, limits).is_ok(), "expected ok for `{ok}`");
        }

        for bad in [
            r#"{"$ref": "https://example.com/schema.json"}"#,
            r##"{"$ref": "#/$defs/missing"}"##,
            r##"{"$ref": "#/default", "default": {"type": "string"}}"##,
            r##"{"$ref": "#/properties", "properties": {"a": {"type": "string"}}}"##,
            r##"{"$ref": "#/$defs/a%20b", "$defs": {"a b": {}}}"##,
        ] {
            assert!(
                matches!(validate_str(bad, limits), Err(Error::InvalidSchema { .. })),
                "expected InvalidSchema for `{bad}`"
            );
        }
    }

    #[test]
    fn enforces_max_refs_and_ref_chain_depth_while_allowing_cyclic_refs() {
        // Recursive linked list passes with normal depth limit.
        let cyclic = r##"{
            "type": "object",
            "properties": {
                "val": {"type": "integer"},
                "next": {"anyOf": [{"type": "null"}, {"$ref": "#"}]}
            },
            "required": ["val"]
        }"##;
        assert!(validate_str(cyclic, Limits::new().with_max_schema_depth(16)).is_ok());

        // Exceeding max_refs returns BudgetExceeded.
        let two_refs = r##"{
            "$defs": {"A": {"type": "string"}},
            "properties": {
                "x": {"$ref": "#/$defs/A"},
                "y": {"$ref": "#/$defs/A"}
            }
        }"##;
        assert!(matches!(
            validate_str(two_refs, Limits::new().with_max_refs(1)),
            Err(Error::BudgetExceeded {
                budget: "max_refs",
                limit: 1
            })
        ));

        // Non-cyclic `$ref` chain deeper than max_schema_depth returns BudgetExceeded.
        let chain = r##"{
            "$defs": {
                "A": {"$ref": "#/$defs/B"},
                "B": {"$ref": "#/$defs/C"},
                "C": {"$ref": "#/$defs/D"},
                "D": {"type": "string"}
            },
            "$ref": "#/$defs/A"
        }"##;
        assert!(matches!(
            validate_str(chain, Limits::new().with_max_schema_depth(3)),
            Err(Error::BudgetExceeded {
                budget: "max_schema_depth",
                limit: 3
            })
        ));
    }
}
