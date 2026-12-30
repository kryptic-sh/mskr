//! Deterministic seeded randomized soundness walk verifying exact `compute_mask` <->
//! `try_accept` agreement, `reset()` determinism, and schema-valid output across `Regex`,
//! `Lark`, and `JsonSchema` grammars over a realistic multi-token BPE vocabulary.

use std::sync::Arc;

use mskr::CompileOptions;
use mskr::CompiledGrammar;
use mskr::Grammar;
use mskr::JsonSchemaOptions;
use mskr::JsonValue;
use mskr::Limits;
use mskr::TokenId;
use mskr::TokenTrie;
use mskr::TokenTrieBuilder;

/// Tiny deterministic SplitMix64 PRNG so soundness tests require zero external crates.
struct Rng(u64);

impl Rng {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_usize(&mut self, upper_exclusive: usize) -> usize {
        assert!(upper_exclusive > 0);
        let val = self.next_u64();
        let bound = u64::try_from(upper_exclusive).expect("usize fits u64");
        usize::try_from(val % bound).expect("remainder fits usize")
    }
}

/// Builds a realistic multi-token BPE vocabulary with:
/// - Printable ASCII + whitespace bytes + selected UTF-8 byte sequences,
/// - Multi-byte JSON/English/UTF-8 BPE tokens crossing terminal boundaries,
/// - Duplicate token byte sequences,
/// - Special tokens and multiple EOS IDs,
/// - Padded unused tail slots.
fn bpe_soundness_vocab() -> (Arc<TokenTrie>, Vec<TokenId>) {
    let mut tb = TokenTrieBuilder::new();

    // Printable ASCII + JSON whitespace bytes.
    for b in *b"\t\n\r" {
        tb.add_normal_token([b]).expect("ws byte");
    }
    for b in 0x20u8..=0x7E {
        tb.add_normal_token([b]).expect("ascii byte");
    }

    // Multi-byte UTF-8 pieces (including split 2-byte "é" and 4-byte "🦀").
    for bytes in [
        [0xC3u8].as_slice(),
        [0xA9u8].as_slice(),
        "é".as_bytes(),
        [0xF0u8, 0x9F].as_slice(),
        [0xA6u8, 0x80].as_slice(),
        "🦀".as_bytes(),
    ] {
        tb.add_normal_token(bytes).expect("utf8 piece");
    }

    // Multi-token BPE chunks crossing JSON and Lark boundaries.
    for piece in [
        b"{\"id\":".as_slice(),
        b",\"tags\":[".as_slice(),
        b"\":\"".as_slice(),
        b"\": ".as_slice(),
        b"\", \"".as_slice(),
        b"\"}".as_slice(),
        b"]}".as_slice(),
        b"true".as_slice(),
        b"true".as_slice(), // intentional duplicate byte sequence
        b"false".as_slice(),
        b"null".as_slice(),
        b"red".as_slice(),
        b"green".as_slice(),
        b"blue".as_slice(),
        b"42".as_slice(),
        b"100".as_slice(),
        b"-5".as_slice(),
        b"0.5".as_slice(),
        b"hello".as_slice(),
        b"world".as_slice(),
        b"\\n".as_slice(),
        b"\\\"".as_slice(),
        b"  ".as_slice(),
    ] {
        tb.add_normal_token(piece).expect("bpe chunk");
    }

    let _t_open = tb.add_special_token("<call>").expect("call open");
    let _t_close = tb.add_special_token("</call>").expect("call close");
    let eos1 = tb.add_special_token("<|eos|>").expect("eos1");
    let eos2 = tb.add_special_token("</s>").expect("eos2");

    let padded = usize::try_from(eos2).expect("u32 fits usize") + 5;
    tb.pad_to_vocab_size(padded);
    tb.eos_ids(&[eos1, eos2]);

    (
        Arc::new(tb.build().expect("soundness trie")),
        vec![eos1, eos2],
    )
}

/// Walks a compiled grammar randomly for up to `max_steps`, verifying at EVERY step:
/// 1. Every token in `0..vocab_size` agrees between `compute_mask()` and `clone.try_accept(id)`.
/// 2. After finishing (EOS accepted), `is_stopped()` is true and `compute_mask()` allows 0 tokens.
/// 3. `reset()` followed by replaying the exact same token sequence yields bit-for-bit identical
///    masks at every single step.
///
/// Returns the emitted normal bytes (excluding special/EOS tokens) if the walk reached EOS.
fn run_soundness_walk(
    compiled: &CompiledGrammar,
    eos_ids: &[TokenId],
    rng: &mut Rng,
    max_steps: usize,
) -> Option<Vec<u8>> {
    let trie = compiled.trie();
    let vocab_size = trie.vocab_size();
    let mut masker = compiled.masker().expect("masker");
    let mut recorded_masks = Vec::new();
    let mut chosen_tokens = Vec::new();
    let mut emitted_bytes = Vec::new();

    for step in 0..max_steps {
        let mask = masker.compute_mask().expect("compute_mask");

        // Exhaustively verify compute_mask <-> try_accept parity for every token ID in the vocab.
        for raw_id in 0..vocab_size {
            let tid = TokenId::try_from(raw_id).expect("fits u32");
            let mut probe = masker.clone();
            let accepted = probe.try_accept(tid).expect("try_accept");
            assert_eq!(
                accepted,
                mask.is_allowed(tid),
                "mask/try_accept mismatch at step {step} for token {tid} ({:?})",
                trie.token_bytes(tid)
            );
        }

        recorded_masks.push(mask.clone());

        let allowed: Vec<TokenId> = mask.iter_allowed().collect();
        if allowed.is_empty() {
            assert!(
                masker.is_stopped() || masker.is_dead(),
                "empty mask must only occur when stopped or dead"
            );
            break;
        }

        // Prefer EOS once we're near max_steps (or with 1/3 probability when accepting) so walks
        // reliably terminate with complete outputs while also exploring deeper paths.
        let non_eos: Vec<TokenId> = allowed
            .iter()
            .copied()
            .filter(|id| !eos_ids.contains(id))
            .collect();
        let eos_allowed: Vec<TokenId> = allowed
            .iter()
            .copied()
            .filter(|id| eos_ids.contains(id))
            .collect();

        let next = if !eos_allowed.is_empty()
            && (non_eos.is_empty() || step + 2 >= max_steps || rng.next_usize(3) == 0)
        {
            eos_allowed[rng.next_usize(eos_allowed.len())]
        } else if !non_eos.is_empty() {
            non_eos[rng.next_usize(non_eos.len())]
        } else {
            allowed[rng.next_usize(allowed.len())]
        };

        assert!(
            masker
                .try_accept(next)
                .expect("accept chosen allowed token")
        );
        chosen_tokens.push(next);

        if let Some(bytes) = trie.token_bytes(next) {
            emitted_bytes.extend_from_slice(bytes);
        }

        if eos_ids.contains(&next) {
            assert!(masker.is_stopped());
            let post_eos_mask = masker.compute_mask().expect("post-eos mask");
            assert_eq!(post_eos_mask.count_allowed(), 0);
            break;
        }
    }

    let reached_eos = masker.is_stopped();

    // Verify `reset()` reproduces bit-for-bit identical masks along the entire replay.
    masker.reset();
    assert!(!masker.is_stopped());
    for (step, (&tok, expected_mask)) in chosen_tokens.iter().zip(&recorded_masks).enumerate() {
        let replay_mask = masker.compute_mask().expect("replay compute_mask");
        assert_eq!(
            &replay_mask, expected_mask,
            "reset() replay diverged at step {step}"
        );
        assert!(masker.try_accept(tok).expect("replay accept"));
    }

    reached_eos.then_some(emitted_bytes)
}

#[test]
fn randomized_walk_regex_grammars_have_exact_mask_soundness() {
    let (trie, eos_ids) = bpe_soundness_vocab();
    let opts = CompileOptions::new();
    let mut rng = Rng::new(0xDEAD_BEEF_CAFE_0001);

    let patterns = [
        r"(red|green|blue)(-[0-9]{1,2})?",
        r"[a-z]{1,4}(é|🦀)?[0-9]{0,2}",
        r"(true|false|null)",
    ];

    for pattern in patterns {
        let compiled = CompiledGrammar::compile(&Grammar::regex(pattern), Arc::clone(&trie), &opts)
            .expect("compile regex");
        let mut completed = 0usize;
        for _ in 0..8 {
            if let Some(bytes) = run_soundness_walk(&compiled, &eos_ids, &mut rng, 16) {
                let text = std::str::from_utf8(&bytes).expect("regex output must be valid UTF-8");
                assert!(
                    !text.is_empty(),
                    "matched output for {pattern} should be non-empty"
                );
                completed += 1;
            }
        }
        assert!(completed > 0, "regex {pattern} never completed a walk");
    }
}

#[test]
fn randomized_walk_lark_grammars_with_special_tokens_and_inline_json_are_sound() {
    let (trie, eos_ids) = bpe_soundness_vocab();
    let compact = CompileOptions::new()
        .with_json_schema(JsonSchemaOptions::new().with_whitespace_pattern(""));
    let mut rng = Rng::new(0xDEAD_BEEF_CAFE_0002);

    let lark = r#"
        start: <call> %json {"type":"object","properties":{"color":{"enum":["red","green","blue"]},"n":{"type":"integer","minimum":-5,"maximum":10}},"required":["color","n"],"additionalProperties":false} </call>
    "#;
    let compiled = CompiledGrammar::from_lark(lark, Arc::clone(&trie), &compact)
        .expect("compile lark with special tokens and inline json");

    let mut completed = 0usize;
    for _ in 0..10 {
        if let Some(bytes) = run_soundness_walk(&compiled, &eos_ids, &mut rng, 24) {
            let text = std::str::from_utf8(&bytes).expect("utf8 json payload");
            let val = JsonValue::parse(text, Limits::new()).expect("valid json payload");
            let obj = val.as_object().expect("object");
            assert_eq!(obj.len(), 2);
            let color = obj
                .get("color")
                .and_then(JsonValue::as_str)
                .expect("color str");
            assert!(matches!(color, "red" | "green" | "blue"));
            let n = obj
                .get("n")
                .and_then(JsonValue::as_number)
                .expect("n number");
            assert!(n.is_integer());
            completed += 1;
        }
    }
    assert!(completed > 0, "lark walk never completed");
}

#[test]
fn randomized_walk_json_schema_outputs_parse_and_satisfy_schema() {
    let (trie, eos_ids) = bpe_soundness_vocab();
    let opts = CompileOptions::new()
        .with_json_schema(JsonSchemaOptions::new().with_whitespace_pattern("[ ]?"));
    let mut rng = Rng::new(0xDEAD_BEEF_CAFE_0003);

    // 1. Structured object with integer bounds, multipleOf, string length, and bounded array.
    let schema1 = r#"{
        "type": "object",
        "properties": {
            "id": {"type": "integer", "minimum": -5, "maximum": 100, "multipleOf": 5},
            "tags": {
                "type": "array",
                "items": {"enum": ["red", "green", "blue"]},
                "minItems": 1,
                "maxItems": 2
            },
            "label": {"type": "string", "minLength": 1, "maxLength": 4}
        },
        "required": ["id", "tags"],
        "additionalProperties": false
    }"#;
    let compiled1 =
        CompiledGrammar::from_json_schema(schema1, Arc::clone(&trie), &opts).expect("schema1");

    let mut completed1 = 0usize;
    for _ in 0..12 {
        if let Some(bytes) = run_soundness_walk(&compiled1, &eos_ids, &mut rng, 40) {
            let text = std::str::from_utf8(&bytes).expect("valid utf8");
            let val = JsonValue::parse(text, Limits::new())
                .unwrap_or_else(|e| panic!("invalid JSON `{text}`: {e}"));
            let obj = val.as_object().expect("must be object");
            assert!(obj.contains_key("id") && obj.contains_key("tags"));
            assert!(
                obj.keys()
                    .all(|k| matches!(k.as_str(), "id" | "tags" | "label"))
            );

            let id = obj["id"].as_number().expect("id number");
            assert!(id.is_integer(), "id must be integer: {id}");
            let id_i64: i64 = id.to_string().parse().expect("id fits i64");
            assert!((-5..=100).contains(&id_i64), "id out of range: {id_i64}");
            assert_eq!(id_i64 % 5, 0, "id not multiple of 5: {id_i64}");

            let tags = obj["tags"].as_array().expect("tags array");
            assert!((1..=2).contains(&tags.len()), "tags len: {}", tags.len());
            for tag in tags {
                let s = tag.as_str().expect("tag str");
                assert!(matches!(s, "red" | "green" | "blue"), "unexpected tag {s}");
            }

            if let Some(label) = obj.get("label") {
                let s = label.as_str().expect("label str");
                let chars = s.chars().count();
                assert!((1..=4).contains(&chars), "label char len {chars} for {s:?}");
            }

            completed1 += 1;
        }
    }
    assert!(completed1 > 0, "schema1 never completed a walk");

    // 2. Recursive `$defs` linked-list schema with `anyOf`.
    let schema2 = r##"{
        "$defs": {
            "node": {
                "type": "object",
                "properties": {
                    "v": {"type": "boolean"},
                    "next": {"anyOf": [{"type": "null"}, {"$ref": "#/$defs/node"}]}
                },
                "required": ["v", "next"],
                "additionalProperties": false
            }
        },
        "$ref": "#/$defs/node"
    }"##;
    let compiled2 =
        CompiledGrammar::from_json_schema(schema2, Arc::clone(&trie), &opts).expect("schema2");

    let mut completed2 = 0usize;
    for _ in 0..10 {
        if let Some(bytes) = run_soundness_walk(&compiled2, &eos_ids, &mut rng, 48) {
            let text = std::str::from_utf8(&bytes).expect("valid utf8");
            let val = JsonValue::parse(text, Limits::new())
                .unwrap_or_else(|e| panic!("invalid JSON `{text}`: {e}"));
            // Walk the linked list iteratively and verify every node.
            let mut cur = &val;
            loop {
                let obj = cur.as_object().expect("node object");
                assert_eq!(obj.len(), 2);
                assert!(obj["v"].as_bool().is_some());
                if obj["next"].is_null() {
                    break;
                }
                cur = &obj["next"];
            }
            completed2 += 1;
        }
    }
    assert!(completed2 > 0, "schema2 never completed a walk");
}
