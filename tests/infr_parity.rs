//! End-to-end parity tests matching the exact constrained-decoding grammars emitted by `infr`:
//! Hermes `<tool_call>`, Mistral `[TOOL_CALLS]` / `[CALL_ID]` / `[ARGS]`, Harmony
//! `<|channel|>` / `<|constrain|>` / `<|message|>` / `<|call|>`, OpenAI Responses `custom`
//! Lark and regex grammars, fail-closed padded logit tails, and multi-token BPE vocabularies.

use std::sync::Arc;

use mskr::CompileOptions;
use mskr::Error;
use mskr::Grammar;
use mskr::JsonSchemaOptions;
use mskr::Masker;
use mskr::TokenId;
use mskr::TokenTrie;
use mskr::TokenTrieBuilder;

/// Bounded JSON whitespace pattern used by `infr` across all tool and response grammars.
const INFR_JSON_WHITESPACE: &str = r"[\x20\x0A\x0D\x09]{1,20}";

struct ParityVocab {
    trie: Arc<TokenTrie>,
    eos: TokenId,
    call_eos: TokenId,
    tool_call_open: TokenId,
    tool_call_close: TokenId,
    mistral_tool_calls: TokenId,
    mistral_call_id: TokenId,
    mistral_args: TokenId,
    harmony_channel: TokenId,
    harmony_constrain: TokenId,
    harmony_message: TokenId,
    special_by_text: Vec<(&'static str, TokenId)>,
}

impl ParityVocab {
    /// Builds a realistic multi-token BPE + control-token vocabulary with padded slots.
    fn build() -> Self {
        let mut tb = TokenTrieBuilder::new();

        // All 256 single-byte fallback tokens (IDs 0..=255).
        for b in 0u8..=255 {
            tb.add_normal_token([b]).expect("single byte token");
        }

        // Common multi-byte BPE chunks that cross JSON/grammar terminal boundaries.
        for piece in [
            b"{\"name\": \"".as_slice(),
            b"\", \"arguments\": {".as_slice(),
            b"{\"arguments\": {".as_slice(),
            b"}, \"name\": \"".as_slice(),
            b"\": \"".as_slice(),
            b"\": ".as_slice(),
            b"\"}".as_slice(),
            b"\"}}".as_slice(),
            b"get_weather".as_slice(),
            b"Oslo".as_slice(),
            b"commentary to=functions.".as_slice(),
            b"final".as_slice(),
            b"json".as_slice(),
            b"city".as_slice(),
            b"{\"n\": ".as_slice(),
            b"SELECT ".as_slice(),
            b" FROM ".as_slice(),
            b"WHERE ".as_slice(),
            b"   ".as_slice(),
            b"\n  ".as_slice(),
            // Literal text that looks like a special token name (must NEVER match special token).
            b"<tool_call>".as_slice(),
            b"</tool_call>".as_slice(),
            b"[TOOL_CALLS]".as_slice(),
            b"[ARGS]".as_slice(),
            b"<|channel|>".as_slice(),
        ] {
            tb.add_normal_token(piece).expect("bpe chunk");
        }

        // Special/control tokens.
        let eos = tb.add_special_token("</s>").expect("eos");
        let call_eos = tb.add_special_token("<|call|>").expect("call_eos");
        let tool_call_open = tb.add_special_token("<tool_call>").expect("tool_call_open");
        let tool_call_close = tb
            .add_special_token("</tool_call>")
            .expect("tool_call_close");
        let mistral_tool_calls = tb
            .add_special_token("[TOOL_CALLS]")
            .expect("mistral_tool_calls");
        let mistral_call_id = tb.add_special_token("[CALL_ID]").expect("mistral_call_id");
        let mistral_args = tb.add_special_token("[ARGS]").expect("mistral_args");
        let harmony_channel = tb
            .add_special_token("<|channel|>")
            .expect("harmony_channel");
        let harmony_constrain = tb
            .add_special_token("<|constrain|>")
            .expect("harmony_constrain");
        let harmony_message = tb
            .add_special_token("<|message|>")
            .expect("harmony_message");

        // Pad vocab beyond the last assigned token ID (matching GGUF padded vocab tables).
        let padded_vocab = usize::try_from(harmony_message).expect("u32 fits usize") + 17;
        tb.pad_to_vocab_size(padded_vocab);
        tb.eos_ids(&[eos, call_eos]);

        let trie = Arc::new(tb.build().expect("build parity trie"));
        let special_by_text = vec![
            ("<tool_call>", tool_call_open),
            ("</tool_call>", tool_call_close),
            ("[TOOL_CALLS]", mistral_tool_calls),
            ("[CALL_ID]", mistral_call_id),
            ("[ARGS]", mistral_args),
            ("<|channel|>", harmony_channel),
            ("<|constrain|>", harmony_constrain),
            ("<|message|>", harmony_message),
            ("<|call|>", call_eos),
            ("</s>", eos),
        ];

        Self {
            trie,
            eos,
            call_eos,
            tool_call_open,
            tool_call_close,
            mistral_tool_calls,
            mistral_call_id,
            mistral_args,
            harmony_channel,
            harmony_constrain,
            harmony_message,
            special_by_text,
        }
    }

    /// Encodes `text` greedily: special token markers map to their special `TokenId`, and normal
    /// bytes greedily match the longest normal token in the trie (simulating BPE tokenization).
    fn encode_bpe(&self, text: &str) -> Vec<TokenId> {
        let mut out = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            if let Some((marker, id)) = self
                .special_by_text
                .iter()
                .find(|(m, _)| rest.starts_with(*m))
            {
                out.push(*id);
                rest = &rest[marker.len()..];
                continue;
            }
            // Find longest normal token prefix that doesn't swallow a special marker.
            let next_special = self
                .special_by_text
                .iter()
                .filter_map(|(m, _)| rest.find(*m))
                .min()
                .unwrap_or(rest.len());
            let chunk = &rest.as_bytes()[..next_special];
            let mut best_len = 1usize;
            let mut best_id = TokenId::from(chunk[0]);
            for (len, ids) in self.trie.prefix_matches(chunk) {
                if len > best_len {
                    if let Some(&id) = ids.first() {
                        best_len = len;
                        best_id = id;
                    }
                }
            }
            out.push(best_id);
            rest = &rest[best_len..];
        }
        out
    }

    /// Encodes `text` strictly as raw single-byte normal tokens (never emitting special tokens).
    fn encode_raw_bytes(text: &str) -> Vec<TokenId> {
        text.bytes().map(TokenId::from).collect()
    }
}

fn infr_options() -> CompileOptions {
    CompileOptions::new().with_json_schema(
        JsonSchemaOptions::new()
            .with_whitespace_pattern(INFR_JSON_WHITESPACE)
            .with_coerce_one_of(true),
    )
}

fn accepts_tokens(masker: &mut Masker, tokens: &[TokenId], eos: TokenId) -> bool {
    for &tok in tokens {
        match masker.try_accept(tok) {
            Ok(true) => {}
            Ok(false) | Err(_) => return false,
        }
    }
    if !masker.is_accepting() {
        return false;
    }
    masker.try_accept(eos).unwrap_or(false) && masker.is_stopped()
}

fn accepts_bpe(masker: &mut Masker, vocab: &ParityVocab, text: &str, eos: TokenId) -> bool {
    let tokens = vocab.encode_bpe(text);
    accepts_tokens(masker, &tokens, eos)
}

#[test]
fn hermes_forced_tool_call_and_response_format_match_infr() {
    let vocab = ParityVocab::build();
    let opts = infr_options();

    let call_schema = r#"{
        "anyOf": [
            {
                "type": "object",
                "properties": {
                    "name": {"const": "get_weather"},
                    "arguments": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                        "additionalProperties": false
                    }
                },
                "required": ["name", "arguments"],
                "additionalProperties": false
            },
            {
                "type": "object",
                "properties": {
                    "name": {"const": "list"},
                    "arguments": {"type": "object", "additionalProperties": false}
                },
                "required": ["name", "arguments"],
                "additionalProperties": false
            }
        ]
    }"#;

    // 1. Forced tool-call JSON body (prefilled `<tool_call>`).
    //    `mskr` emits object properties in schema declaration order, so `"name"` precedes
    //    `"arguments"` (matching standard LLM tool-call payloads).
    let forced = mskr::CompiledGrammar::compile(
        &Grammar::json_schema(call_schema),
        Arc::clone(&vocab.trie),
        &opts,
    )
    .expect("compile forced hermes schema");

    for (text, expected) in [
        (
            r#"{"name": "get_weather", "arguments": {"city": "Oslo"}}"#,
            true,
        ),
        (r#"{"name": "list", "arguments": {}}"#, true),
        (
            r#"{"arguments": {"city": "Oslo"}, "name": "get_weather"}"#,
            false,
        ),
        (
            r#"{"name": "get_weather", "arguments": {"town": "Oslo"}}"#,
            false,
        ),
        (r#"{"name": "rm_rf", "arguments": {}}"#, false),
    ] {
        let mut m = forced.masker().expect("masker");
        assert_eq!(
            accepts_bpe(&mut m, &vocab, text, vocab.eos),
            expected,
            "{text}"
        );
    }

    // 2. Response format + callable Hermes `<tool_call>` blocks (both single and multi-call).
    let reply_schema = r#"{"type":"object","properties":{"n":{"type":"integer"}},"required":["n"],"additionalProperties":false}"#;
    let call_compact = call_schema.replace('\n', " ");

    for single_tool_call in [false, true] {
        let calls_rhs = if single_tool_call {
            "call"
        } else {
            "call (WS? call)* WS?"
        };
        let lark = format!(
            "start: reply | calls\n\
             reply: %json {reply_schema}\n\
             calls: {calls_rhs}\n\
             call: <tool_call> WS? %json {call_compact} WS? </tool_call>\n\
             WS: /{INFR_JSON_WHITESPACE}/\n"
        );
        let compiled = mskr::CompiledGrammar::from_lark(&lark, Arc::clone(&vocab.trie), &opts)
            .expect("compile hermes response_format lark");

        let one_call = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Oslo\"}}\n</tool_call>";
        let two_calls = format!("{one_call}\n{one_call}");

        let mut m = compiled.masker().expect("masker");
        assert!(accepts_bpe(&mut m, &vocab, r#"{"n": 42}"#, vocab.eos));

        m.reset();
        assert!(accepts_bpe(&mut m, &vocab, one_call, vocab.eos));

        m.reset();
        assert_eq!(
            accepts_bpe(&mut m, &vocab, &two_calls, vocab.eos),
            !single_tool_call,
            "single_tool_call={single_tool_call}"
        );

        // Special token `<tool_call>` must NOT be satisfied by raw ASCII bytes `"<tool_call>"`.
        m.reset();
        let raw_tokens = ParityVocab::encode_raw_bytes(one_call);
        assert!(
            !accepts_tokens(&mut m, &raw_tokens, vocab.eos),
            "raw byte literal <tool_call> must not satisfy special token"
        );

        // Also verify numeric special-token ID syntax `<[id]>` works identically for Hermes.
        let lark_by_id = format!(
            "start: <[{open}]> WS? %json {call_compact} WS? <[{close}]>\n\
             WS: /{INFR_JSON_WHITESPACE}/\n",
            open = vocab.tool_call_open,
            close = vocab.tool_call_close,
        );
        let compiled_by_id =
            mskr::CompiledGrammar::from_lark(&lark_by_id, Arc::clone(&vocab.trie), &opts)
                .expect("compile hermes by numeric special token id");
        let mut m_id = compiled_by_id.masker().expect("masker");
        assert!(accepts_bpe(&mut m_id, &vocab, one_call, vocab.eos));

        // Bounded whitespace: 20 spaces ok, 21 spaces rejected.
        let ws20 = format!(
            "<tool_call>{}{{\"name\": \"list\", \"arguments\": {{}}}}</tool_call>",
            " ".repeat(20)
        );
        let ws21 = format!(
            "<tool_call>{}{{\"name\": \"list\", \"arguments\": {{}}}}</tool_call>",
            " ".repeat(21)
        );
        m.reset();
        assert!(accepts_bpe(&mut m, &vocab, &ws20, vocab.eos));
        m.reset();
        assert!(!accepts_bpe(&mut m, &vocab, &ws21, vocab.eos));
    }
}

#[test]
fn mistral_tool_calls_with_and_without_call_id_match_infr() {
    let vocab = ParityVocab::build();
    let opts = infr_options();

    let weather_params = r#"{"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false}"#;
    let odd_params = r#"{"type":"object"}"#;
    let reply_schema = r#"{"type":"object","properties":{"n":{"type":"integer"}},"required":["n"],"additionalProperties":false}"#;

    let open = format!("<[{}]>", vocab.mistral_tool_calls);
    let call_id_tok = format!("<[{}]>", vocab.mistral_call_id);
    let args_tok = format!("<[{}]>", vocab.mistral_args);

    // 1. Forced Mistral calls without [CALL_ID].
    let forced_no_id = format!(
        "start: call\n\
         call0: \"get_weather\" {args_tok} %json {weather_params}\n\
         call1: \"odd \\\"name\\\"\\n\" {args_tok} %json {odd_params}\n\
         call: call0 | call1\n"
    );
    let compiled = mskr::CompiledGrammar::from_lark(&forced_no_id, Arc::clone(&vocab.trie), &opts)
        .expect("compile mistral forced no call_id");
    for (text, expected) in [
        (r#"get_weather[ARGS]{"city": "Oslo"}"#, true),
        ("odd \"name\"\n[ARGS]{}", true),
        (r#"get_weather[ARGS]{"town": "Oslo"}"#, false),
        (r#"rm_rf[ARGS]{}"#, false),
        (r#"<tool_call>"#, false),
    ] {
        let mut m = compiled.masker().expect("masker");
        assert_eq!(
            accepts_bpe(&mut m, &vocab, text, vocab.eos),
            expected,
            "{text}"
        );
    }

    // 2. Forced Mistral calls WITH [CALL_ID] (exact 9 alphanumeric chars).
    let forced_with_id = format!(
        "start: call\n\
         call0: \"get_weather\" {call_id_tok} CALL_ID {args_tok} %json {weather_params}\n\
         call: call0\n\
         CALL_ID: /[a-zA-Z0-9]{{9}}/\n"
    );
    let compiled_id =
        mskr::CompiledGrammar::from_lark(&forced_with_id, Arc::clone(&vocab.trie), &opts)
            .expect("compile mistral forced with call_id");
    for (text, expected) in [
        (
            r#"get_weather[CALL_ID]abcDEF123[ARGS]{"city": "Oslo"}"#,
            true,
        ),
        (
            r#"get_weather[CALL_ID]short123[ARGS]{"city": "Oslo"}"#,
            false,
        ),
        (
            r#"get_weather[CALL_ID]toolong123[ARGS]{"city": "Oslo"}"#,
            false,
        ),
        (
            r#"get_weather[CALL_ID]abc_EF123[ARGS]{"city": "Oslo"}"#,
            false,
        ),
        (r#"get_weather[ARGS]{"city": "Oslo"}"#, false),
    ] {
        let mut m = compiled_id.masker().expect("masker");
        assert_eq!(
            accepts_bpe(&mut m, &vocab, text, vocab.eos),
            expected,
            "{text}"
        );
    }

    // 3. Response format + Mistral calls (single vs multiple).
    for single_tool_call in [false, true] {
        let calls_rhs = if single_tool_call {
            format!("{open} call")
        } else {
            format!("({open} call)+")
        };
        let lark = format!(
            "start: reply | calls\n\
             reply: %json {reply_schema}\n\
             calls: {calls_rhs}\n\
             call0: \"get_weather\" {call_id_tok} CALL_ID {args_tok} %json {weather_params}\n\
             call: call0\n\
             CALL_ID: /[a-zA-Z0-9]{{9}}/\n"
        );
        let compiled_resp = mskr::CompiledGrammar::from_lark(&lark, Arc::clone(&vocab.trie), &opts)
            .expect("compile mistral response_format");
        let call = r#"[TOOL_CALLS]get_weather[CALL_ID]abcDEF123[ARGS]{"city": "Oslo"}"#;
        let two_calls = format!("{call}{call}");

        let mut m = compiled_resp.masker().expect("masker");
        assert!(accepts_bpe(&mut m, &vocab, r#"{"n": 1}"#, vocab.eos));

        m.reset();
        assert!(accepts_bpe(&mut m, &vocab, call, vocab.eos));

        m.reset();
        assert_eq!(
            accepts_bpe(&mut m, &vocab, &two_calls, vocab.eos),
            !single_tool_call,
            "single_tool_call={single_tool_call}"
        );

        m.reset();
        assert!(!accepts_bpe(
            &mut m,
            &vocab,
            r#"get_weather[CALL_ID]abcDEF123[ARGS]{"city": "Oslo"}"#,
            vocab.eos
        ));
    }
}

#[test]
fn harmony_channel_constrain_message_and_call_eos_match_infr() {
    let vocab = ParityVocab::build();
    let opts = infr_options();

    let weather_params = r#"{"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false}"#;
    let list_params = r#"{"type":"object"}"#;
    let reply_schema = r#"{"type":"object","properties":{"n":{"type":"integer"}},"required":["n"],"additionalProperties":false}"#;

    let channel = format!("<[{}]>", vocab.harmony_channel);
    let constrain = format!("<[{}]>", vocab.harmony_constrain);
    let message = format!("<[{}]>", vocab.harmony_message);

    // 1. Forced Harmony call (prompt ends with `...to=functions.`).
    let forced = format!(
        "start: call\n\
         call0: \"get_weather\" \" \" {constrain} \"json\" {message} %json {weather_params}\n\
         call1: \"list\" \" \" {constrain} \"json\" {message} %json {list_params}\n\
         call: call0 | call1\n"
    );
    let compiled_forced = mskr::CompiledGrammar::from_lark(&forced, Arc::clone(&vocab.trie), &opts)
        .expect("compile forced harmony");

    for (text, expected) in [
        (
            "get_weather <|constrain|>json<|message|>{\"city\": \"Oslo\"}",
            true,
        ),
        ("list <|constrain|>json<|message|>{}", true),
        (
            "get_weather <|constrain|>json<|message|>{\"town\": \"Oslo\"}",
            false,
        ),
        ("rm_rf <|constrain|>json<|message|>{}", false),
        ("get_weather<|message|>{\"city\": \"Oslo\"}", false),
    ] {
        let mut m = compiled_forced.masker().expect("masker");
        assert_eq!(
            accepts_bpe(&mut m, &vocab, text, vocab.call_eos),
            expected,
            "{text}"
        );
    }

    // 2. Response format + Harmony call (always at most one call).
    let response_lark = format!(
        "start: reply | calls\n\
         reply: {channel} \"final\" {message} %json {reply_schema}\n\
         calls: {channel} \"commentary to=functions.\" call\n\
         call0: \"get_weather\" \" \" {constrain} \"json\" {message} %json {weather_params}\n\
         call1: \"list\" \" \" {constrain} \"json\" {message} %json {list_params}\n\
         call: call0 | call1\n"
    );
    let compiled_resp =
        mskr::CompiledGrammar::from_lark(&response_lark, Arc::clone(&vocab.trie), &opts)
            .expect("compile harmony response_format");

    let one_call = "<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>{\"city\": \"Oslo\"}";
    for (text, expected) in [
        ("<|channel|>final<|message|>{\"n\": 1}".to_owned(), true),
        (one_call.to_owned(), true),
        (format!("{one_call}{one_call}"), false),
        ("{\"n\": 1}".to_owned(), false),
        ("<|channel|>analysis<|message|>{\"n\": 1}".to_owned(), false),
    ] {
        let mut m = compiled_resp.masker().expect("masker");
        assert_eq!(
            accepts_bpe(&mut m, &vocab, &text, vocab.call_eos),
            expected,
            "{text}"
        );
    }
}

#[test]
fn openai_responses_custom_lark_and_regex_grammars_work_and_reject_invalid() {
    let vocab = ParityVocab::build();
    let opts = CompileOptions::new();

    // 1. Custom Lark SQL subset grammar.
    let sql_lark = r#"
        start: "SELECT " cols " FROM " IDENT (" WHERE " IDENT "=" NUM)? ";"
        cols: IDENT (", " IDENT)*
        IDENT: /[a-z_][a-z0-9_]*/
        NUM: /[0-9]+/
    "#;
    let sql_g = mskr::CompiledGrammar::from_lark(sql_lark, Arc::clone(&vocab.trie), &opts)
        .expect("compile custom lark sql");
    let mut sql_m = sql_g.masker().expect("sql masker");
    assert!(accepts_bpe(
        &mut sql_m,
        &vocab,
        "SELECT id, name FROM users WHERE id=42;",
        vocab.eos
    ));
    sql_m.reset();
    assert!(!accepts_bpe(
        &mut sql_m,
        &vocab,
        "DROP TABLE users;",
        vocab.eos
    ));

    // 2. Custom Regex ISO-date grammar.
    let date_regex = r"20[0-9]{2}-(0[1-9]|1[0-2])-(0[1-9]|[12][0-9]|3[01])";
    let date_g = mskr::CompiledGrammar::from_regex(date_regex, Arc::clone(&vocab.trie), &opts)
        .expect("compile custom regex date");
    let mut date_m = date_g.masker().expect("date masker");
    assert!(accepts_bpe(&mut date_m, &vocab, "2026-12-30", vocab.eos));
    date_m.reset();
    assert!(!accepts_bpe(&mut date_m, &vocab, "2026-13-01", vocab.eos));

    // 3. Invalid custom definitions fail cleanly.
    let trailing_bs = mskr::CompiledGrammar::from_regex(r"abc\", Arc::clone(&vocab.trie), &opts);
    assert!(matches!(trailing_bs, Err(Error::InvalidRegex { .. })));

    let empty_lark = mskr::CompiledGrammar::from_lark("", Arc::clone(&vocab.trie), &opts);
    assert!(matches!(empty_lark, Err(Error::InvalidLark { .. })));

    let bad_lark =
        mskr::CompiledGrammar::from_lark("start: undefined_rule", Arc::clone(&vocab.trie), &opts);
    assert!(matches!(bad_lark, Err(Error::InvalidLark { .. })));
}

#[test]
fn padded_vocab_tail_slots_are_always_masked_fail_closed() {
    let vocab = ParityVocab::build();
    let opts = CompileOptions::new();

    let grammars = [
        mskr::CompiledGrammar::from_regex("ok", Arc::clone(&vocab.trie), &opts).expect("regex"),
        mskr::CompiledGrammar::from_lark("start: \"ok\"", Arc::clone(&vocab.trie), &opts)
            .expect("lark"),
        mskr::CompiledGrammar::from_json_schema(
            r#"{"const": "ok"}"#,
            Arc::clone(&vocab.trie),
            &opts,
        )
        .expect("json"),
    ];

    let padded_unused_start = usize::try_from(vocab.harmony_message).expect("u32 fits usize") + 1;
    let vocab_size = vocab.trie.vocab_size();
    assert!(padded_unused_start < vocab_size);

    for g in &grammars {
        let mut masker = g.masker().expect("masker");
        let mut logits = vec![2.5f32; vocab_size + 37];
        // Plant NaN and +inf in the padded tail to ensure fail-closed overwrite.
        logits[vocab_size] = f32::NAN;
        logits[vocab_size + 1] = f32::INFINITY;
        logits[padded_unused_start] = 99.0;

        masker.apply_mask(&mut logits).expect("apply_mask");

        // Unused padded slots inside 0..vocab_size must be -inf.
        for (idx, &v) in logits[padded_unused_start..vocab_size].iter().enumerate() {
            assert_eq!(
                v,
                f32::NEG_INFINITY,
                "unused padded vocab slot {} must be -inf",
                padded_unused_start + idx
            );
        }
        // Tail slots past vocab_size must be -inf.
        for (idx, &v) in logits[vocab_size..].iter().enumerate() {
            assert_eq!(
                v,
                f32::NEG_INFINITY,
                "padded logit tail slot {} must be -inf",
                vocab_size + idx
            );
        }
    }
}

#[test]
fn multi_token_bpe_with_split_utf8_duplicates_and_fast_forward_works_end_to_end() {
    let mut tb = TokenTrieBuilder::new();
    for b in 0u8..=255 {
        tb.add_normal_token([b]).expect("byte");
    }

    // Multi-byte UTF-8 split across BPE tokens:
    // "é" = [0xC3, 0xA9], "€" = [0xE2, 0x82, 0xAC], "🦀" = [0xF0, 0x9F, 0xA6, 0x80]
    let crab_hi = tb.add_normal_token([0xF0, 0x9F]).expect("crab hi");
    let crab_lo = tb.add_normal_token([0xA6, 0x80]).expect("crab lo");
    let euro_full = tb.add_normal_token("€".as_bytes()).expect("euro");

    // Duplicate token byte sequences (two distinct TokenIds with identical bytes).
    let dup_true_a = tb.add_normal_token(b"true").expect("dup true a");
    let dup_true_b = tb.add_normal_token(b"true").expect("dup true b");

    // Multi-byte fast-forward tokens.
    let ff_open = tb.add_normal_token(br#"{"emoji":""#).expect("ff_open");
    let ff_mid = tb.add_normal_token(br#"","ok":"#).expect("ff_mid");
    let eos = tb.add_special_token("<|eos|>").expect("eos");
    tb.eos_ids(&[eos]);

    let trie = Arc::new(tb.build().expect("trie"));
    let compact = CompileOptions::new()
        .with_json_schema(JsonSchemaOptions::new().with_whitespace_pattern(""));
    let schema = r#"{
        "type": "object",
        "properties": {
            "emoji": {"type": "string", "minLength": 2, "maxLength": 2},
            "ok": {"type": "boolean"}
        },
        "required": ["emoji", "ok"],
        "additionalProperties": false
    }"#;
    let compiled = mskr::CompiledGrammar::from_json_schema(schema, Arc::clone(&trie), &compact)
        .expect("compile utf8 bpe schema");
    let mut masker = compiled.masker().expect("masker");

    // Fast-forward should greedily emit the multi-byte `{"emoji":"` token.
    let ff1 = masker.fast_forward().expect("ff1");
    assert_eq!(ff1, vec![ff_open]);

    // Feed split 4-byte UTF-8 "🦀" as two 2-byte BPE tokens, followed by whole-char "€" (2 code points total).
    let mask_before_crab = masker.compute_mask().expect("mask before crab");
    assert!(mask_before_crab.is_allowed(crab_hi));
    assert!(!mask_before_crab.is_allowed(crab_lo)); // continuation bytes invalid at char start
    assert!(masker.try_accept(crab_hi).expect("crab_hi"));

    let mask_mid_crab = masker.compute_mask().expect("mask mid crab");
    assert!(mask_mid_crab.is_allowed(crab_lo));
    assert!(!mask_mid_crab.is_allowed(TokenId::from(b'"'))); // cannot close string mid-UTF-8
    assert!(!mask_mid_crab.is_allowed(TokenId::from(b'a'))); // ASCII invalid mid-UTF-8
    assert!(masker.try_accept(crab_lo).expect("crab_lo"));

    // Second Unicode scalar: "€" (3 bytes, 1 code point).
    assert!(masker.try_accept(euro_full).expect("euro"));

    // Now maxLength=2 is reached, so `","ok":` is deterministically forced!
    let ff2 = masker.fast_forward().expect("ff2");
    assert_eq!(ff2, vec![ff_mid]);

    // Both duplicate `true` token IDs must be allowed identically.
    let mask_bool = masker.compute_mask().expect("mask bool");
    assert!(mask_bool.is_allowed(dup_true_a));
    assert!(mask_bool.is_allowed(dup_true_b));

    let mut clone_b = masker.clone();
    assert!(masker.try_accept(dup_true_a).expect("dup_true_a"));
    assert!(clone_b.try_accept(dup_true_b).expect("dup_true_b"));

    // Close object via fast-forward and accept EOS.
    let ff3 = masker.fast_forward().expect("ff3");
    assert_eq!(ff3, vec![TokenId::from(b'}')]);
    assert!(masker.is_accepting());
    assert!(masker.try_accept(eos).expect("eos"));
    assert!(masker.is_stopped());

    let ff3_b = clone_b.fast_forward().expect("ff3_b");
    assert_eq!(ff3_b, vec![TokenId::from(b'}')]);
    assert!(clone_b.try_accept(eos).expect("eos b"));
    assert!(clone_b.is_stopped());
}
