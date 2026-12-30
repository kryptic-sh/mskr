# mskr

Pure-Rust constrained decoding and grammar-guided token masking for large
language models.

`mskr` is `#![forbid(unsafe_code)]`, has zero C/C++ build dependencies, and
compiles Regular Expressions, Lark CFGs (including inline `%json` schemas and
special/control tokens), and JSON Schemas into `Send + Sync` compiled grammars
for cheap per-request token masking.

## Features

- **Exact token masking:** Walks a compact `TokenTrie` over normal byte tokens
  and special/control tokens, computing `TokenMask` bitsets and applying them
  fail-closed to padded logit slices (`logits[vocab_size..]` is always masked to
  `-inf`).
- **Deterministic fast-forward:** `Masker::fast_forward` greedily emits forced
  special tokens and maximal forced byte prefixes without calling the model.
- **Supported grammar types:**
  - `Grammar::Regex`: Pure-Rust byte-level UTF-8 DFA engine.
  - `Grammar::Lark`: Iterative Earley CFG parser with Leo right-recursion
    optimization, special tokens by name (`<tool_call>`) or numeric ID
    (`<[12345]>`), and inline `%json <schema>` splicing.
  - `Grammar::JsonSchema`: Drafts `2020-12`, `2019-09`, `draft-07`, and
    `draft-06`; exact arbitrary-precision decimal arithmetic for `multipleOf`
    and numeric bounds (including `> i64::MAX` / `< i64::MIN`); cycle-safe
    `allOf`, `$ref`, and `patternProperties` intersection normalization; and
    explicit compile-time and step-time `Limits` budgets.
- **Optional `tknz` feature:** Enables `TokenTrie::from_tknz` for zero-copy
  integration with `tknz::Tokenizer` (`default = []`).

## Quickstart

```rust
use std::sync::Arc;

use mskr::CompileOptions;
use mskr::CompiledGrammar;
use mskr::Grammar;
use mskr::JsonSchemaOptions;
use mskr::TokenId;
use mskr::TokenTrieBuilder;

// 1. Build a shared TokenTrie once per model.
let mut tb = TokenTrieBuilder::new();
for b in 0u8..=127 {
    tb.add_normal_token([b]).expect("ascii byte");
}
let eos = tb.add_special_token("<|eos|>").expect("eos");
tb.eos_ids(&[eos]);
let trie = Arc::new(tb.build().expect("trie"));

// 2. Compile a grammar once against the shared TokenTrie.
let schema = r#"{
    "type": "object",
    "properties": {
        "city": {"enum": ["Oslo", "Tokyo"]}
    },
    "required": ["city"],
    "additionalProperties": false
}"#;
let opts = CompileOptions::new()
    .with_json_schema(JsonSchemaOptions::new().with_whitespace_pattern(""));
let compiled = CompiledGrammar::compile(&Grammar::json_schema(schema), Arc::clone(&trie), &opts)
    .expect("compile schema");

// 3. Spawn a cheap per-request Masker.
let mut masker = compiled.masker().expect("masker");

// Drain deterministically forced tokens (e.g. `{"city":"`).
let forced = masker.fast_forward().expect("fast_forward");
assert!(!forced.is_empty());

// Compute a mask or apply it directly to a (possibly padded) logits slice.
let mask = masker.compute_mask().expect("compute_mask");
assert!(mask.is_allowed(TokenId::from(b'O')));
assert!(mask.is_allowed(TokenId::from(b'T')));

let mut logits = vec![0.0f32; trie.vocab_size() + 8];
masker.apply_mask(&mut logits).expect("apply_mask");
assert_eq!(logits[trie.vocab_size()], f32::NEG_INFINITY);
```

## Feature Flags

| Feature | Default | Description                                                          |
| ------- | ------- | -------------------------------------------------------------------- |
| `tknz`  | off     | Adds `TokenTrie::from_tknz` to build a trie from a `tknz::Tokenizer` |

## License

MIT. See [LICENSE](LICENSE).
