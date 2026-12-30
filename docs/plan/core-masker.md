# Core masker plan

Pure-Rust constrained decoding and grammar-guided token masking crate replacing
`llguidance` (and `toktrie` / `derivre`) in `infr` and standalone consumers.

## Goals

- Exact, zero-C-dependency, `#![forbid(unsafe_code)]` token masking for LLMs
  over Regex, Lark CFG, and JSON Schema grammars.
- First-class `TokenTrie` built directly from in-memory token bytes (with an
  optional `tknz` feature for zero-copy integration with `tknz::Tokenizer`),
  matching both normal byte tokens and control/special tokens without JSON
  round-trips or token-healing superset drift.
- Eliminate the two upstream `llguidance` defects tracked in `infr`:
  1. **Exact decimal arithmetic** for `multipleOf` and integer/number bounds (no
     `u32` `RemainderIs` / `lcm` overflow, no `i64` saturation panics, no `f64`
     step mangling on values like `0.0007` or `1e-12`).
  2. **Clean `allOf` / intersection normalization** at the schema IR level with
     cycle-safe `$ref` memoization and post-intersection optional number
     bounding, so valid schemas with `allOf`, sibling applicators, or
     `properties` + `patternProperties` are never falsely rejected.
- Iterative (non-recursive) schema and grammar compilation with explicit
  compile-time and step-time budgets (`Limits`), removing any need for a 64 MiB
  compile thread to avoid stack overflows on adversarial schemas.
- `Send + Sync` shared `TokenTrie` and `CompiledGrammar`, cheap per-request
  `Masker` with allocation-free `compute_mask` / `apply_mask` (fail-closed on
  padded logit tails), deterministic fast-forward tokens, and exact
  `compute_mask` ↔ `try_accept` agreement.

## Requirements audited from `infr`

From `infr/crates/infr-llama/src/grammar.rs` and
`grammar/{caps,harmony,request,shape}.rs`:

- **Per-model vs. per-request split:** `TokenTrie` is constructed once per model
  with explicit `vocab_size` (which may exceed `tokenizer.vocab_size()` for
  padded logit tables), multiple deduplicated `eos_ids`, and special-token
  classification (both `is_special` and `<...>` `UserDefined` tokens). Padding
  slots past `vocab_size` in `logits` must always be masked to `-inf`
  (fail-closed).
- **Special tokens in grammars:** Lark rules reference special/control tokens
  both by name (`<tool_call>`, `</tool_call>`) and by numeric ID (`<[12345]>`
  for Mistral `[TOOL_CALLS]` / `[ARGS]` / `[CALL_ID]` and Harmony `<|channel|>`
  / `<|message|>` / `<|constrain|>`). Special tokens never match ordinary byte
  literals.
- **Lark + `%json` embedding:** `infr` composes `start: reply | calls` grammars
  where `reply` and `call{i}` embed `%json <schema>` inline alongside literal
  markers, regex terminals (`CALL_ID: /[a-zA-Z0-9]{9}/`), and bounded whitespace
  (`WS: /[\x20\x0A\x0D\x09]{1,20}/`).
- **Custom tool grammars:** OpenAI Responses API `custom` tools pass arbitrary
  `lark` or `regex` definitions, rejecting empty definitions and malformed
  patterns cleanly as grammar errors.
- **Decode loop contract:** Every step drains deterministic fast-forward tokens
  (`fast_forward(budget)`) first, otherwise computes the mask, applies it to
  `logits`, samples, allows EOS only when `is_accepting()`, validates via
  `try_accept(token)`, and distinguishes `Open`, `Complete` (`is_stopped()` or
  EOS while accepting), `Stuck` (not accepting and no allowed tokens), and
  `NoBudget`.
- **JSON Schema coverage:** Drafts `2020-12`, `2019-09`, `draft-07`, and
  `draft-06` (refusing `draft-04`, unknown dialects, and remote `$ref`s); local
  `#/...` JSON Pointers; `type`, `const`, `enum`, `anyOf`, `oneOf` (with
  `coerce_one_of`), `allOf`, `$ref`, `$defs`/`definitions`, `properties`,
  `required`, `additionalProperties`, `patternProperties`, `minProperties`,
  `maxProperties`, `items` (single and tuple), `prefixItems`, `additionalItems`,
  `minItems`, `maxItems`, `minLength`, `maxLength`, `pattern`, `format`,
  `minimum`, `maximum`, `exclusiveMinimum`, `exclusiveMaximum`, `multipleOf`,
  plus configurable whitespace pattern and optional default number bounds.

## Slices

### 1. Core types, errors, `TokenMask`, and `TokenTrie` (done)

- Typed `Error` and `Result` (`src/error.rs`) implementing `std::error::Error`
  with `source()`: `InvalidVocab`, `InvalidRegex`, `InvalidLark`,
  `InvalidSchema`, `UnsupportedKeyword`, `BudgetExceeded`, `InvalidToken`.
- `Limits` (`src/limits.rs`): compile-time (`max_compile_fuel`,
  `max_dfa_states`, `max_schema_depth`, `max_json_values`, `max_refs`,
  `max_multiple_of_divisor`) and step-time (`max_step_fuel`) budgets with safe
  defaults.
- `TokenMask` (`src/mask.rs`): compact `Vec<u64>` bitset over `vocab_size` with
  `allow`, `disallow`, `clear`, `allow_all`, `is_allowed`, `count_allowed`,
  `single_allowed`, `iter_allowed`, and
  `apply_logits(&self, logits: &mut [f32])` (fail-closed: masks both disallowed
  IDs in `0..vocab_size` and any padding tail `logits[vocab_size..]`).
- `TokenTrie` and `TokenTrieBuilder` (`src/trie.rs`): `Send + Sync` compact
  byte-prefix trie over normal tokens, special-token name ↔ ID tables,
  validated/deduplicated `eos_ids`, optional `bos`/`pad`/`unk`/`eot` IDs, and
  `special_token_id(name: &str) -> Option<u32>`.
- Optional `tknz` Cargo feature (`src/tknz_bridge.rs`):
  `TokenTrie::from_tknz(tokenizer: &tknz::Tokenizer, vocab_size: usize, eos_ids: &[u32])`.

### 2. Pure-Rust byte-level Regex engine and DFA trie masker (done)

- Regex parser & AST (`src/regex/parse.rs`): literals, escapes, character
  classes (`[...]`, `[^...]`, `\d`, `\w`, `\s`, `.`), Unicode scalar ranges,
  quantifiers (`?`, `*`, `+`, `{m}`, `{m,}`, `{m,n}`), alternation, grouping,
  and clear syntax error reporting (including trailing unescaped `\`).
- UTF-8 byte-range compiler (`src/regex/utf8.rs`): lowers Unicode scalar ranges
  into exact 1-to-4-byte UTF-8 transition sequences so the DFA runs purely on
  bytes (`u8`) while enforcing valid UTF-8.
- Thompson NFA + byte DFA (`src/regex/dfa.rs`): deterministic byte stepping,
  dead-state pruning, accepting-state query, forced-byte-prefix extraction (for
  fast-forward), and `Limits::max_dfa_states` / fuel metering.
- Trie-vs-DFA walker (`src/regex/masker.rs`): walks `TokenTrie` against a DFA
  state with dead-state subtree pruning, proving exact `compute_mask` ↔
  `advance_token` parity on byte and BPE vocabularies.

### 3. Iterative Earley CFG engine and fast-forward tokens (done)

- Grammar IR (`src/cfg/grammar.rs`): rules, productions, terminals (literal
  bytes, regex DFA IDs, special token IDs), precomputed Aycock–Horspool nullable
  sets, and productivity filtering under `Limits::max_compile_fuel`.
- Iterative Earley parser with Leo right-recursion optimization
  (`src/cfg/earley.rs`): byte- and special-token-level stepping across
  multi-token and cross-terminal BPE boundaries (e.g., a single token `": "` or
  `"}, "` crossing terminal boundaries), with `Limits::max_step_fuel` metering.
- Combined lexer-trie masking (`src/cfg/masker.rs`): computes the exact set of
  allowed normal and special tokens at the current Earley state, plus EOS
  allowance strictly when `is_accepting()`.
- Deterministic fast-forward (`fast_forward_tokens(max_tokens)`): extracts
  forced special tokens or maximal forced byte prefixes from the active Earley +
  DFA frontier and greedily matches longest valid tokens in `TokenTrie`.

### 4. Lark grammar parser (done)

- Lexer and parser for Lark syntax (`src/lark.rs`): rule definitions,
  alternatives (`|`), grouping `(...)`, quantifiers (`?`, `*`, `+`, `{m,n}`),
  string literals (with escapes), regex terminals (`/pattern/`), special-token
  literals by name (`<tool_call>`) and by ID (`<[12345]>`), comments, and
  `%ignore` directives.
- Inline `%json <schema>` rule hook: parses the embedded JSON Schema value
  (tracking exact JSON object span) and hands it to the schema compiler to
  splice its root nonterminal into the Lark CFG.
- Validation of undefined rules, empty grammars, unknown special tokens, and
  cycle/budget limits with diagnostic `Error::InvalidLark`.

### 5. Exact decimal arithmetic and numeric / string / format automata (done)

- Exact base-10 decimal type (`src/decimal.rs`): arbitrary-precision integer
  mantissa + `i32` scale parsed directly from `serde_json::Number` / string text
  (never `f64` or `u32`), supporting exact comparison, `gcd`, `lcm`, floor/ceil
  to integer, and interval arithmetic.
- Numeric regex/DFA builder (`src/schema/number.rs`):
  - Exact integer and decimal range automata for any combination of `minimum`,
    `maximum`, `exclusiveMinimum`, `exclusiveMaximum` (including bounds past
    `i64::MAX` / `i64::MIN`).
  - Exact `multipleOf` remainder automaton over arbitrary-precision scaled
    divisors (handling `0.0007`, `1e-9`, `1e-12`, and arbitrary `lcm`
    combinations cleanly, metered by `Limits::max_multiple_of_divisor` and
    `max_dfa_states`).
  - Optional default bounds (`NumberBounds`: max integral/fractional digits or
    magnitude) applied cleanly without conflicting with user bounds.
- String length and format builders (`src/schema/string.rs`): JSON-escaped
  string automata enforcing Unicode code-point `minLength` / `maxLength`,
  `pattern` (via byte-level regex intersection), and standard `format`
  validators (`date`, `time`, `date-time`, `uuid`, `email`, `uri`, `ipv4`,
  `ipv6`).

### 6. JSON Schema IR, dialect/shape validator, and intersection normalizer (done)

- Iterative shape & dialect validator (`src/schema/validate.rs`): enforces
  `Limits` (`max_json_values`, `max_schema_depth`, `max_refs`), accepted
  dialects (`2020-12`, `2019-09`, `draft-07`, `draft-06`), refusal of
  unsupported/identity keywords (`$id`, `$anchor`, `$dynamicRef`, `not`,
  `contains`, `if`/`then`/`else`, etc.), and local `#/...` JSON Pointer
  resolution into walked schema positions.
- Schema IR (`src/schema/ir.rs`): normalized arena of typed schema nodes (`Any`,
  `Never`, `Null`, `Bool`, `Const`, `Enum`, `Integer`, `Number`, `String`,
  `Array`, `Object`, `AnyOf`, `Ref`).
- Cycle-safe `allOf` / intersection normalizer (`src/schema/intersect.rs`):
  merges `allOf`, sibling keywords alongside `$ref`/`anyOf`/`oneOf`, and
  `properties` ∩ `patternProperties` at the IR level with `(NodeId, NodeId)`
  memoization, exact numeric interval + `lcm` intersection, and
  post-intersection application of optional default number bounds.

### 7. JSON Schema → CFG compiler and public `CompiledGrammar` / `Masker` API (done)

- Iterative IR → CFG compiler (`src/schema/compile/mod.rs` and
  `src/schema/compile/object.rs`): lowers normalized schema IR into CFG rules
  with configurable `JsonSchemaOptions` (`whitespace_pattern`, `coerce_one_of`,
  `default_number_bounds`), handling required/optional properties,
  `additionalProperties`, `patternProperties`, `minProperties`/`maxProperties`,
  `prefixItems`/`items`/`additionalItems`, `minItems`/`maxItems`, and recursive
  `$defs`.
- Public facade (`src/lib.rs`, `src/grammar.rs`, `src/masker.rs`):
  - `Grammar` enum (`Regex`, `Lark`, `JsonSchema`) and `CompileOptions`.
  - `CompiledGrammar` (`Send + Sync`, compiled once against `Arc<TokenTrie>`).
  - `Masker` (`Send`, created cheaply from `&CompiledGrammar` or
    `Arc<CompiledGrammar>`, exposing `compute_mask`, `apply_mask`,
    `fast_forward`, `try_accept`, `consume_tokens`, `is_accepting`,
    `is_stopped`, `reset`).

### 8. Parity suite, fuzz/property verification, and docs (done)

- `infr` parity test suite (`tests/infr_parity.rs`): Hermes `<tool_call>`,
  Mistral `[TOOL_CALLS]` / `[CALL_ID]` / `[ARGS]`, Harmony `<|channel|>` /
  `<|constrain|>` / `<|message|>`, OpenAI Responses `custom` Lark & regex
  grammars, padded vocab tail masking, and multi-token BPE vocabularies.
- Bug-fix regression tests (`tests/schema_edge_cases.rs`): fine `multipleOf`
  (`1e-9`, `1e-12`, `0.0007`), `> i64::MAX` integer bounds, `allOf` + numeric
  bounds + recursive `$ref` intersections, and adversarial deep/cyclic schemas
  verifying zero stack overflows and clean `BudgetExceeded` errors.
- Property / randomized walk tests (`tests/mask_soundness.rs`): verifies across
  random token sequences that every allowed token is accepted, every disallowed
  token is rejected, and every accepted complete output parses and validates
  against its JSON Schema.
- `README.md` documentation: overview, quickstart (`TokenTrieBuilder`,
  `CompiledGrammar::compile`, `Masker::fast_forward` / `compute_mask` /
  `apply_mask`), supported grammar types, and `tknz` feature flag table.
  (150k-token BPE micro-benchmarks are tracked in
  [150k-vocab-benchmarks](../backlog/150k-vocab-benchmarks.md).)
