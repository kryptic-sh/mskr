//! JSON Schema numeric, string, and format automata builders.
//!
//! This module provides exact arbitrary-precision numeric range and `multipleOf` DFA
//! compilation ([`number`]) and RFC 8259 JSON string length, pattern, format, and literal DFA
//! compilation ([`string`]).

pub mod number;
pub mod string;

pub use number::Bound;
pub use number::NumberBounds;
pub use number::NumberConstraint;
pub use number::compile_number_dfa;
pub use string::StringConstraint;
pub use string::StringFormat;
pub use string::compile_json_string_enum;
pub use string::compile_json_string_literal;
pub use string::compile_string_dfa;
