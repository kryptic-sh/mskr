//! Pure-Rust constrained decoding and grammar-guided token masking for LLMs.
//!
//! `mskr` builds a [`TokenTrie`] over a model's vocabulary (directly from raw token bytes or
//! optionally from `tknz::Tokenizer` via `TokenTrie::from_tknz` under the `tknz` feature),
//! computes [`TokenMask`] bitsets, and applies them fail-closed to padded logit slices.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod cfg;
pub mod decimal;
mod error;
mod grammar;
pub mod lark;
mod limits;
mod mask;
mod masker;
pub mod regex;
pub mod schema;
#[cfg(feature = "tknz")]
mod tknz_bridge;
mod trie;

/// Vocabulary token identifier matching GGUF and HuggingFace `tokenizer.json` ID spaces.
pub type TokenId = u32;

pub use cfg::Cfg;
pub use cfg::CfgBuilder;
pub use cfg::CfgMasker;
pub use cfg::EarleyParser;
pub use cfg::Production;
pub use cfg::ProductionId;
pub use cfg::RuleId;
pub use cfg::Symbol;
pub use cfg::TerminalId;
pub use decimal::Decimal;
pub use error::Error;
pub use error::Result;
pub use grammar::CompileOptions;
pub use grammar::CompiledGrammar;
pub use grammar::Grammar;
pub use lark::LarkExpr;
pub use lark::LarkExprId;
pub use lark::LarkGrammar;
pub use lark::LarkOptions;
pub use lark::LarkRule;
pub use lark::RuleKind;
pub use lark::RuleModifier;
pub use lark::compile_lark;
pub use lark::compile_lark_with_json_hook;
pub use limits::Limits;
pub use mask::AllowedIter;
pub use mask::TokenMask;
pub use masker::Masker;
pub use regex::ByteDfa;
pub use regex::DfaStateId;
pub use regex::LiveBytes;
pub use regex::RegexMasker;
pub use regex::RegexOptions;
pub use schema::ArraySchema;
pub use schema::Bound;
pub use schema::JsonObject;
pub use schema::JsonSchemaOptions;
pub use schema::JsonValue;
pub use schema::NumberBounds;
pub use schema::NumberConstraint;
pub use schema::ObjectSchema;
pub use schema::SchemaDialect;
pub use schema::SchemaIr;
pub use schema::SchemaNode;
pub use schema::SchemaNodeId;
pub use schema::SchemaOptions;
pub use schema::StringConstraint;
pub use schema::StringFormat;
pub use schema::build_schema_ir;
pub use schema::compile_json_schema;
pub use schema::compile_json_schema_value;
pub use schema::compile_schema_ir;
pub use schema::compile_schema_ir_to_cfg;
pub use schema::splice_json_schema_into_cfg;
pub use schema::splice_schema_ir_into_cfg;
pub use schema::validate_schema;
pub use trie::PrefixMatches;
pub use trie::TokenEntry;
pub use trie::TokenTrie;
pub use trie::TokenTrieBuilder;
pub use trie::TraversalAction;
pub use trie::TrieBfs;
pub use trie::TrieDfs;
pub use trie::TrieEdge;
pub use trie::TrieNodeId;
pub use trie::TrieStep;
