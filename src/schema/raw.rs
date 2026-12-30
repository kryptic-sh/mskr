//! Pass-1 raw JSON Schema arena lowering.
//!
//! Lowers a validated [`JsonValue`] tree into an immutable [`RawArena`] of [`RawNode`]s,
//! preserving cyclic `$ref` edges and unmerged `allOf` conjunctions so Pass-2 intersection
//! normalization never reads placeholder slots.

use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::collections::HashMap;

use crate::Error;
use crate::Limits;
use crate::Result;
use crate::schema::ir::SchemaOptions;
use crate::schema::json::JsonObject;
use crate::schema::json::JsonValue;
use crate::schema::number::NumberConstraint;
use crate::schema::string::StringConstraint;
use crate::schema::string::StringFormat;
use crate::schema::validate::parse_non_negative_usize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) struct RawId(pub(super) u32);

impl RawId {
    pub(super) const fn index(self) -> usize {
        self.0 as usize
    }
}

#[derive(Debug, Clone)]
pub(super) struct RawArray {
    pub(super) prefix_items: Vec<RawId>,
    pub(super) items: RawId,
    pub(super) min_items: usize,
    pub(super) max_items: Option<usize>,
}

#[derive(Debug, Clone)]
pub(super) struct RawObject {
    pub(super) properties: BTreeMap<String, RawId>,
    pub(super) property_order: Vec<String>,
    pub(super) pattern_properties: BTreeMap<String, RawId>,
    pub(super) additional_properties: RawId,
    pub(super) required: BTreeSet<String>,
    pub(super) required_order: Vec<String>,
    pub(super) min_properties: usize,
    pub(super) max_properties: Option<usize>,
}

#[derive(Debug, Clone)]
pub(super) enum RawNode {
    Any,
    Never,
    Null,
    Bool,
    Const(JsonValue),
    Enum(Vec<JsonValue>),
    Integer(NumberConstraint),
    Number(NumberConstraint),
    String(StringConstraint),
    Array(RawArray),
    Object(RawObject),
    AnyOf(Vec<RawId>),
    OneOf(Vec<RawId>),
    AllOf(Vec<RawId>),
    Ref(RawId),
}

pub(super) struct RawArena {
    nodes: Vec<RawNode>,
}

impl RawArena {
    pub(super) fn node(&self, id: RawId) -> &RawNode {
        &self.nodes[id.index()]
    }
}

/// Lowers a validated [`JsonValue`] schema iteratively into an immutable [`RawArena`], returning
/// `(arena, root_id, fuel_used)`.
pub(super) fn lower_to_raw(
    root: &JsonValue,
    options: &SchemaOptions,
    limits: Limits,
) -> Result<(RawArena, RawId, usize)> {
    let mut builder = RawBuilder::new(root, options, limits);
    let root_id = builder.reserve(root)?;
    while let Some((slot, obj)) = builder.pending.pop() {
        let built = builder.lower_object(obj)?;
        builder.nodes[slot.index()] = built;
    }
    let fuel_used = builder.fuel_used;
    Ok((
        RawArena {
            nodes: builder.nodes,
        },
        root_id,
        fuel_used,
    ))
}

struct RawBuilder<'a> {
    root: &'a JsonValue,
    options: &'a SchemaOptions,
    limits: Limits,
    fuel_used: usize,
    nodes: Vec<RawNode>,
    any_id: RawId,
    never_id: RawId,
    memo: HashMap<*const JsonValue, RawId>,
    pending: Vec<(RawId, &'a JsonObject)>,
}

impl<'a> RawBuilder<'a> {
    fn new(root: &'a JsonValue, options: &'a SchemaOptions, limits: Limits) -> Self {
        let nodes = vec![RawNode::Any, RawNode::Never];
        Self {
            root,
            options,
            limits,
            fuel_used: 0,
            nodes,
            any_id: RawId(0),
            never_id: RawId(1),
            memo: HashMap::new(),
            pending: Vec::new(),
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

    fn push(&mut self, node: RawNode) -> Result<RawId> {
        let id = u32::try_from(self.nodes.len()).map_err(|_| {
            Error::budget_exceeded("max_compile_fuel", self.limits.max_compile_fuel)
        })?;
        self.nodes.push(node);
        Ok(RawId(id))
    }

    fn reserve(&mut self, val: &'a JsonValue) -> Result<RawId> {
        self.consume_fuel(1)?;
        let ptr = val as *const JsonValue;
        if let Some(&existing) = self.memo.get(&ptr) {
            return Ok(existing);
        }

        match val {
            JsonValue::Bool(true) => Ok(self.any_id),
            JsonValue::Bool(false) => Ok(self.never_id),
            JsonValue::Object(obj) => {
                // Reserve slot before lowering children/targets so cyclic `$ref`s resolve cleanly
                // without Rust call-stack recursion.
                let slot = self.push(RawNode::Any)?;
                self.memo.insert(ptr, slot);
                self.pending.push((slot, obj));
                Ok(slot)
            }
            _ => Err(Error::invalid_schema(
                "subschema must be a JSON object or boolean",
            )),
        }
    }

    fn lower_object(&mut self, obj: &'a JsonObject) -> Result<RawNode> {
        let mut parts: Vec<RawId> = Vec::new();

        // 1. `$ref`
        if let Some(target_str) = obj.get("$ref").and_then(JsonValue::as_str) {
            let ptr = target_str
                .strip_prefix('#')
                .ok_or_else(|| Error::invalid_schema("invalid local `$ref`"))?;
            let target = self
                .root
                .pointer(ptr)
                .ok_or_else(|| Error::invalid_schema("dangling `$ref`"))?;
            let target_id = self.reserve(target)?;
            parts.push(target_id);
        }

        // 2. `allOf`
        if let Some(JsonValue::Array(items)) = obj.get("allOf") {
            for item in items {
                parts.push(self.reserve(item)?);
            }
        }

        // 3. `anyOf`
        if let Some(JsonValue::Array(items)) = obj.get("anyOf") {
            let mut branches = Vec::with_capacity(items.len());
            for item in items {
                branches.push(self.reserve(item)?);
            }
            parts.push(self.push(RawNode::AnyOf(branches))?);
        }

        // 4. `oneOf`
        if let Some(JsonValue::Array(items)) = obj.get("oneOf") {
            let mut branches = Vec::with_capacity(items.len());
            for item in items {
                branches.push(self.reserve(item)?);
            }
            let node = if self.options.coerce_one_of {
                RawNode::AnyOf(branches)
            } else {
                RawNode::OneOf(branches)
            };
            parts.push(self.push(node)?);
        }

        // 5. `const`
        if let Some(val) = obj.get("const") {
            parts.push(self.push(RawNode::Const(val.clone()))?);
        }

        // 6. `enum`
        if let Some(JsonValue::Array(items)) = obj.get("enum") {
            let mut dedup = Vec::with_capacity(items.len());
            for item in items {
                if !dedup.contains(item) {
                    dedup.push(item.clone());
                }
            }
            let node = match dedup.len() {
                0 => RawNode::Never,
                1 => RawNode::Const(dedup.remove(0)),
                _ => RawNode::Enum(dedup),
            };
            parts.push(self.push(node)?);
        }

        // 7. Local type / type-specific constraint keywords.
        if let Some(local_node) = self.lower_local_constraints(obj)? {
            parts.push(self.push(local_node)?);
        }

        match parts.len() {
            0 => Ok(RawNode::Any),
            1 => Ok(RawNode::Ref(parts[0])),
            _ => Ok(RawNode::AllOf(parts)),
        }
    }

    fn lower_local_constraints(&mut self, obj: &'a JsonObject) -> Result<Option<RawNode>> {
        let has_num = has_any_key(
            obj,
            &[
                "minimum",
                "maximum",
                "exclusiveMinimum",
                "exclusiveMaximum",
                "multipleOf",
            ],
        );
        let has_str = has_any_key(obj, &["minLength", "maxLength", "pattern", "format"]);
        let has_arr = has_any_key(
            obj,
            &[
                "prefixItems",
                "items",
                "additionalItems",
                "minItems",
                "maxItems",
            ],
        );
        let has_obj = has_any_key(
            obj,
            &[
                "properties",
                "patternProperties",
                "additionalProperties",
                "required",
                "minProperties",
                "maxProperties",
            ],
        );

        let types: Vec<&str> = match obj.get("type") {
            Some(JsonValue::String(s)) => vec![s.as_str()],
            Some(JsonValue::Array(arr)) => arr.iter().filter_map(JsonValue::as_str).collect(),
            None => {
                if !has_num && !has_str && !has_arr && !has_obj {
                    return Ok(None);
                }
                // Untyped schema with type-specific keywords: constraints apply only to matching
                // JSON types; all other JSON types remain allowed (exact JSON Schema semantics).
                vec!["null", "boolean", "number", "string", "array", "object"]
            }
            _ => Vec::new(),
        };

        let mut branches = Vec::with_capacity(types.len());
        for ty in types {
            let node = match ty {
                "null" => RawNode::Null,
                "boolean" => RawNode::Bool,
                "integer" => RawNode::Integer(extract_number_constraint(obj, true)?),
                "number" => RawNode::Number(extract_number_constraint(obj, false)?),
                "string" => RawNode::String(extract_string_constraint(obj)?),
                "array" => RawNode::Array(self.extract_array_schema(obj)?),
                "object" => RawNode::Object(self.extract_object_schema(obj)?),
                _ => {
                    return Err(Error::invalid_schema(format!("unknown `type` `{ty}`")));
                }
            };
            branches.push(node);
        }

        match branches.len() {
            0 => Ok(Some(RawNode::Never)),
            1 => Ok(branches.into_iter().next()),
            _ => {
                let mut ids = Vec::with_capacity(branches.len());
                for b in branches {
                    ids.push(self.push(b)?);
                }
                Ok(Some(RawNode::AnyOf(ids)))
            }
        }
    }

    fn extract_array_schema(&mut self, obj: &'a JsonObject) -> Result<RawArray> {
        let mut prefix_items = Vec::new();
        let mut items = self.any_id;

        if let Some(JsonValue::Array(prefix)) = obj.get("prefixItems") {
            for elem in prefix {
                prefix_items.push(self.reserve(elem)?);
            }
            if let Some(tail) = obj.get("items") {
                items = self.reserve(tail)?;
            }
        } else if let Some(items_val) = obj.get("items") {
            match items_val {
                JsonValue::Array(tuple_items) => {
                    for elem in tuple_items {
                        prefix_items.push(self.reserve(elem)?);
                    }
                    if let Some(add) = obj.get("additionalItems") {
                        items = self.reserve(add)?;
                    }
                }
                single => {
                    items = self.reserve(single)?;
                }
            }
        }

        let min_items = match obj.get("minItems") {
            Some(v) => parse_non_negative_usize("minItems", v)?,
            None => 0,
        };
        let max_items = match obj.get("maxItems") {
            Some(v) => Some(parse_non_negative_usize("maxItems", v)?),
            None => None,
        };

        Ok(RawArray {
            prefix_items,
            items,
            min_items,
            max_items,
        })
    }

    fn extract_object_schema(&mut self, obj: &'a JsonObject) -> Result<RawObject> {
        let mut properties = BTreeMap::new();
        let mut property_order = Vec::new();
        if let Some(JsonValue::Object(props)) = obj.get("properties") {
            for (k, v) in props {
                properties.insert(k.clone(), self.reserve(v)?);
                property_order.push(k.clone());
            }
        }

        let mut pattern_properties = BTreeMap::new();
        if let Some(JsonValue::Object(pprops)) = obj.get("patternProperties") {
            for (pat, v) in pprops {
                pattern_properties.insert(pat.clone(), self.reserve(v)?);
            }
        }

        let additional_properties = match obj.get("additionalProperties") {
            Some(v) => self.reserve(v)?,
            None => self.any_id,
        };

        let mut required = BTreeSet::new();
        let mut required_order = Vec::new();
        if let Some(JsonValue::Array(reqs)) = obj.get("required") {
            for item in reqs {
                if let Some(s) = item.as_str() {
                    if required.insert(s.to_string()) {
                        required_order.push(s.to_string());
                    }
                }
            }
        }

        let min_properties = match obj.get("minProperties") {
            Some(v) => parse_non_negative_usize("minProperties", v)?,
            None => 0,
        };
        let max_properties = match obj.get("maxProperties") {
            Some(v) => Some(parse_non_negative_usize("maxProperties", v)?),
            None => None,
        };

        Ok(RawObject {
            properties,
            property_order,
            pattern_properties,
            additional_properties,
            required,
            required_order,
            min_properties,
            max_properties,
        })
    }
}

fn has_any_key(obj: &JsonObject, keys: &[&str]) -> bool {
    keys.iter().any(|&k| obj.contains_key(k))
}

fn extract_number_constraint(obj: &JsonObject, is_integer: bool) -> Result<NumberConstraint> {
    let mut c = if is_integer {
        NumberConstraint::integer()
    } else {
        NumberConstraint::number()
    };
    if let Some(d) = obj.get("minimum").and_then(JsonValue::as_number) {
        c = c.with_minimum(d.clone());
    }
    if let Some(d) = obj.get("exclusiveMinimum").and_then(JsonValue::as_number) {
        c = c.with_exclusive_minimum(d.clone());
    }
    if let Some(d) = obj.get("maximum").and_then(JsonValue::as_number) {
        c = c.with_maximum(d.clone());
    }
    if let Some(d) = obj.get("exclusiveMaximum").and_then(JsonValue::as_number) {
        c = c.with_exclusive_maximum(d.clone());
    }
    if let Some(d) = obj.get("multipleOf").and_then(JsonValue::as_number) {
        if !d.is_positive() {
            return Err(Error::invalid_schema(
                "`multipleOf` must be strictly positive",
            ));
        }
        c = c.with_multiple_of(d.clone());
    }
    Ok(c)
}

fn extract_string_constraint(obj: &JsonObject) -> Result<StringConstraint> {
    let mut c = StringConstraint::new();
    if let Some(v) = obj.get("minLength") {
        c = c.with_min_length(parse_non_negative_usize("minLength", v)?);
    }
    if let Some(v) = obj.get("maxLength") {
        c = c.with_max_length(parse_non_negative_usize("maxLength", v)?);
    }
    if let Some(pat) = obj.get("pattern").and_then(JsonValue::as_str) {
        c = c.with_pattern(pat);
    }
    if let Some(fmt_name) = obj.get("format").and_then(JsonValue::as_str) {
        if let Some(fmt) = StringFormat::from_name(fmt_name) {
            c = c.with_format(fmt);
        }
    }
    Ok(c)
}
