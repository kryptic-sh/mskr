//! JSON Schema parsing, dialect/shape validation, normalized IR, intersection, and numeric/string
//! automata builders.
//!
//! This module provides:
//! - Iterative RFC 8259 JSON parsing and RFC 6901 JSON Pointer resolution ([`json`]),
//! - Iterative dialect, keyword, and `$ref` validation ([`validate`]),
//! - Normalized schema IR arena ([`ir`]) and cycle-safe `allOf` / sibling / `patternProperties`
//!   intersection ([`intersect`]),
//! - Exact arbitrary-precision numeric range and `multipleOf` DFA compilation ([`number`]),
//! - RFC 8259 JSON string length, pattern, format, and literal DFA compilation ([`string`]), and
//! - Iterative IR-to-[`crate::Cfg`] lowering and Lark `%json` splicing ([`compile`]).

pub mod compile;
pub mod intersect;
pub mod ir;
pub mod json;
pub mod number;
mod raw;
pub mod string;
pub mod validate;

pub use compile::JsonSchemaOptions;
pub use compile::compile_json_schema;
pub use compile::compile_json_schema_value;
pub use compile::compile_schema_ir_to_cfg;
pub use compile::splice_json_schema_into_cfg;
pub use compile::splice_schema_ir_into_cfg;
pub use intersect::build_schema_ir;
pub use intersect::compile_schema_ir;
pub use ir::ArraySchema;
pub use ir::ObjectSchema;
pub use ir::SchemaIr;
pub use ir::SchemaNode;
pub use ir::SchemaNodeId;
pub use ir::SchemaOptions;
pub use json::JsonObject;
pub use json::JsonValue;
pub use number::Bound;
pub use number::NumberBounds;
pub use number::NumberConstraint;
pub use number::compile_number_dfa;
pub use string::StringConstraint;
pub use string::StringFormat;
pub use string::compile_json_string_enum;
pub use string::compile_json_string_literal;
pub use string::compile_string_dfa;
pub use validate::SchemaDialect;
pub use validate::validate_schema;
