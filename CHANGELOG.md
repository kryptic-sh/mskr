# Changelog

All notable changes to this crate will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.0] - 2026-12-30

### Breaking

- `JsonValue::Object` now wraps an insertion-ordered `JsonObject` (re-exported
  at crate root) instead of `BTreeMap<String, JsonValue>`, and
  `JsonValue::as_object` now returns `Option<&JsonObject>`, preserving schema
  declaration order for JSON object keys.
- `ObjectSchema` adds a public `property_order: Vec<String>` field so JSON
  Schema object properties emit in schema declaration order (and first-seen
  order across `allOf` intersections) rather than alphabetical order.

### Changed

- Raised `Limits::DEFAULT_MAX_STEP_FUEL` from `100_000` to `4_000_000` to fit
  150k+ BPE vocabularies out of the box.

### Fixed

- Reject unsatisfiable root schemas (`SchemaNode::Never`) at compile time with
  `Error::InvalidSchema` across all JSON Schema and inline Lark `%json` entry
  points.
- Made schema IR lowering and normalization (`compile_schema_ir` /
  `build_schema_ir`) iterative on heap stacks so 250-hop `$ref` chains compile
  cleanly on a 2 MiB debug thread stack without stack overflow.

## [0.1.0] - 2026-12-30

### Added

- Integration parity, schema edge-case, and randomized soundness test suites
  (`tests/infr_parity.rs`, `tests/schema_edge_cases.rs`,
  `tests/mask_soundness.rs`) plus `README.md` quickstart documentation.
- Iterative JSON Schema IR → CFG compiler (`compile_json_schema`,
  `compile_json_schema_value`, `compile_schema_ir_to_cfg`,
  `splice_json_schema_into_cfg`, `JsonSchemaOptions`, `ByteDfa::difference`
  exclusion for `patternProperties`/`additionalProperties`, `minProperties`/
  `maxProperties` suffix DP) wired into Lark's inline `%json` hook.
- High-level `Grammar` (`Regex`, `Lark`, `JsonSchema`), `CompileOptions`,
  `Send + Sync` `CompiledGrammar`, and `Send` `Masker` facade (`compute_mask`,
  `apply_mask`, `fast_forward`, `try_accept`, `consume_tokens`, `is_accepting`,
  `is_stopped`, `reset`), plus `RegexMasker::fast_forward_tokens`.
- Iterative RFC 8259 JSON parser (`JsonValue`, RFC 6901 JSON Pointer, iterative
  `Drop`), JSON Schema dialect/shape validator (`validate_schema`, returning
  `Error::UnsupportedKeyword` on refused keywords/dialects), arena-allocated
  `SchemaIr`, and cycle-safe `allOf`/intersection normalizer
  (`compile_schema_ir`, `build_schema_ir`, post-intersection
  `default_number_bounds`, exact numeric + multi-pattern string intersections).
- Exact arbitrary-precision base-10 decimal arithmetic (`Decimal`), DFA product
  intersection/union (`ByteDfa::intersect`, `union`) and JSON-string lifting,
  exact numeric range and `multipleOf` DFA compilation (`NumberConstraint`,
  `NumberBounds`, `compile_number_dfa`), and JSON string length/pattern/format
  DFA compilation (`StringConstraint`, `StringFormat`, `compile_string_dfa`)
  under `Limits` budgets.
- Iterative Lark grammar lexer, parser (`LarkGrammar`, `LarkOptions`), and `Cfg`
  compiler (`compile_lark`, `compile_lark_with_json_hook`) supporting EBNF
  grouping and quantifiers, string/regex terminals, `<name>` and `<[id]>`
  special tokens, `%ignore`, `%llguidance {}`, and extensible `%json` schema
  hooks under `Limits` budgets.
- Iterative byte-level Earley CFG engine (`Cfg`, `CfgBuilder`, `EarleyParser`)
  with Aycock–Horspool nullability, Leo right-recursion optimization,
  cross-terminal BPE lexer-trie masking (`CfgMasker`), and DP-covered
  deterministic `fast_forward_tokens` under `Limits` budgets.
- Pure-Rust byte-level regular expression engine (`ByteDfa`, `DfaStateId`,
  `RegexOptions`) with iterative AST parsing, exact UTF-8 scalar-to-byte-range
  compilation, co-accessible dead-state collapsing, deterministic forced-prefix
  extraction, and `Limits` fuel/state budgeting.
- `RegexMasker` and `compute_mask_for_state` for pruned DFS masking of
  `TokenTrie` vocabularies against `ByteDfa` states, including multi-byte UTF-8
  characters split across BPE tokens.
- Core `TokenId`, typed `Error`/`Result`, and `Limits` compile/step resource
  budgets.
- Bitset `TokenMask` with fail-closed `apply_logits` tail masking for padded
  logit tables.
- Compact `Send + Sync` byte-prefix `TokenTrie` and `TokenTrieBuilder`
  supporting duplicate byte sequences, empty tokens, special-token separation,
  validated/deduplicated `eos_ids`, prefix matching, and iterative DFS/BFS
  traversals.
- Optional `tknz` feature providing `TokenTrie::from_tknz` integration with
  `tknz::Tokenizer`.

## [0.0.0] - 2026-12-30

### Added

- Initial crate scaffold reserving `mskr` on crates.io.

[Unreleased]: https://github.com/kryptic-sh/mskr/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/kryptic-sh/mskr/compare/v0.1.0...v0.2.0
[0.1.0]:
  https://github.com/kryptic-sh/mskr/compare/8d5770204c0a973d06e757f44dced18ca3973a1a...v0.1.0
[0.0.0]:
  https://github.com/kryptic-sh/mskr/commit/8d5770204c0a973d06e757f44dced18ca3973a1a
