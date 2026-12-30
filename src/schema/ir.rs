//! Normalized JSON Schema intermediate representation (IR) arena.
//!
//! [`SchemaIr`] stores a deterministic, arena-indexed graph of typed schema nodes produced by
//! validating and normalizing a JSON Schema document (resolving local `$ref`s, intersecting
//! `allOf` / sibling applicators / `properties` ∩ `patternProperties`, and applying optional
//! default [`NumberBounds`] post-intersection).

use std::collections::BTreeMap;
use std::collections::BTreeSet;

use crate::schema::json::JsonValue;
use crate::schema::number::NumberBounds;
use crate::schema::number::NumberConstraint;
use crate::schema::string::StringConstraint;

/// Compact index identifying a [`SchemaNode`] inside a [`SchemaIr`] arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SchemaNodeId(pub u32);

impl SchemaNodeId {
    /// Returns the arena index as `usize`.
    #[must_use]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// Options controlling JSON Schema IR normalization.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SchemaOptions {
    /// When `true` (default), `oneOf` is lowered to [`SchemaNode::AnyOf`] (matching standard LLM
    /// structured-output semantics); when `false`, `oneOf` is preserved as [`SchemaNode::OneOf`].
    pub coerce_one_of: bool,
    /// Optional default [`NumberBounds`] applied to unconstrained numeric nodes *after* all
    /// `allOf`, `$ref`, and sibling intersections complete.
    pub default_number_bounds: Option<NumberBounds>,
}

impl SchemaOptions {
    /// Creates default [`SchemaOptions`] (`coerce_one_of = true`, no default number bounds).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            coerce_one_of: true,
            default_number_bounds: None,
        }
    }

    /// Sets [`Self::coerce_one_of`].
    #[must_use]
    pub const fn with_coerce_one_of(mut self, coerce: bool) -> Self {
        self.coerce_one_of = coerce;
        self
    }

    /// Sets [`Self::default_number_bounds`].
    #[must_use]
    pub fn with_default_number_bounds(mut self, bounds: NumberBounds) -> Self {
        self.default_number_bounds = Some(bounds);
        self
    }
}

impl Default for SchemaOptions {
    fn default() -> Self {
        Self::new()
    }
}

/// Normalized JSON array schema (`prefixItems`, `items`, `additionalItems`, `minItems`,
/// `maxItems`).
///
/// Both Draft 2020-12 (`prefixItems` + `items`) and Draft 06/07/2019-09 (tuple `items` +
/// `additionalItems`) normalize uniformly into `prefix_items` for positional indices
/// `0..prefix_items.len()` and `items` for all indices `>= prefix_items.len()`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArraySchema {
    /// Positional schemas for indices `0..prefix_items.len()`.
    pub prefix_items: Vec<SchemaNodeId>,
    /// Schema for all elements at indices `>= prefix_items.len()` (`Any` if unconstrained,
    /// `Never` if additional elements are forbidden).
    pub items: SchemaNodeId,
    /// Minimum array length (`minItems`, default `0`).
    pub min_items: usize,
    /// Optional maximum array length (`maxItems`).
    pub max_items: Option<usize>,
}

/// Normalized JSON object schema (`properties`, `patternProperties`, `additionalProperties`,
/// `required`, `minProperties`, `maxProperties`).
///
/// Property declaration order is preserved in [`Self::property_order`] so compiled grammars emit
/// keys in the order declared by the schema (and left-to-right across `allOf` intersections).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ObjectSchema {
    /// Named property schemas (already intersected with any matching `pattern_properties`).
    pub properties: BTreeMap<String, SchemaNodeId>,
    /// Declaration order of keys in `properties` (preserving input JSON Schema order).
    pub property_order: Vec<String>,
    /// Regex-keyed property schemas for keys not listed in `properties`.
    pub pattern_properties: BTreeMap<String, SchemaNodeId>,
    /// Schema for keys matching neither `properties` nor `pattern_properties` (`Any` by default,
    /// `Never` when `additionalProperties: false`).
    pub additional_properties: SchemaNodeId,
    /// Property names that must be present on the object.
    pub required: BTreeSet<String>,
    /// Minimum number of properties (`minProperties`, default `0`).
    pub min_properties: usize,
    /// Optional maximum number of properties (`maxProperties`).
    pub max_properties: Option<usize>,
}

/// A single normalized JSON Schema IR node.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SchemaNode {
    /// Matches any valid JSON value (boolean schema `true` or `{}`).
    Any,
    /// Matches no JSON value (boolean schema `false` or unsatisfiable intersection).
    Never,
    /// Matches JSON `null`.
    Null,
    /// Matches JSON `true` or `false`.
    Bool,
    /// Matches a single exact JSON value (`const`).
    Const(JsonValue),
    /// Matches any of a finite set of exact JSON values (`enum`).
    Enum(Vec<JsonValue>),
    /// Matches a JSON integer subject to [`NumberConstraint`].
    Integer(NumberConstraint),
    /// Matches a JSON number subject to [`NumberConstraint`].
    Number(NumberConstraint),
    /// Matches a JSON string subject to [`StringConstraint`].
    String(StringConstraint),
    /// Matches a JSON array subject to [`ArraySchema`].
    Array(ArraySchema),
    /// Matches a JSON object subject to [`ObjectSchema`].
    Object(ObjectSchema),
    /// Matches if any listed branch matches (`anyOf`, multi-`type`, or coerced `oneOf`).
    AnyOf(Vec<SchemaNodeId>),
    /// Matches if exactly one listed branch matches (`oneOf` when `coerce_one_of` is `false`).
    OneOf(Vec<SchemaNodeId>),
    /// Indirection to another arena node (used for cyclic `$ref` graphs).
    Ref(SchemaNodeId),
}

/// Arena-allocated, normalized JSON Schema IR graph.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SchemaIr {
    nodes: Vec<SchemaNode>,
    root: SchemaNodeId,
}

impl SchemaIr {
    pub(crate) const fn new(nodes: Vec<SchemaNode>, root: SchemaNodeId) -> Self {
        Self { nodes, root }
    }

    /// Returns the root [`SchemaNodeId`] of this schema graph.
    #[must_use]
    pub const fn root(&self) -> SchemaNodeId {
        self.root
    }

    /// Returns the [`SchemaNode`] at `id`.
    ///
    /// # Panics
    ///
    /// Panics if `id` was not produced by this [`SchemaIr`] arena.
    #[must_use]
    pub fn node(&self, id: SchemaNodeId) -> &SchemaNode {
        &self.nodes[id.index()]
    }

    /// Returns the root [`SchemaNode`].
    #[must_use]
    pub fn root_node(&self) -> &SchemaNode {
        self.node(self.root)
    }

    /// Returns all nodes in the arena.
    #[must_use]
    pub fn nodes(&self) -> &[SchemaNode] {
        &self.nodes
    }

    /// Returns the total number of nodes in the arena.
    #[must_use]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Returns `true` if the arena contains no nodes.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }
}
