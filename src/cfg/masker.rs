//! Cross-terminal BPE lexer-trie masker and deterministic fast-forward tokens for [`Cfg`].

use std::sync::Arc;

use crate::Error;
use crate::Limits;
use crate::Result;
use crate::TokenId;
use crate::TokenMask;
use crate::TokenTrie;
use crate::TraversalAction;
use crate::cfg::earley::EarleyParser;
use crate::cfg::earley::Fuel;
use crate::cfg::grammar::Cfg;

/// Stateful per-request CFG token masker combining [`EarleyParser`] and [`TokenTrie`].
///
/// Walks `TokenTrie` with dead-state subtree pruning across terminal boundaries, allows
/// expected special tokens and EOS (strictly when accepting), and supports deterministic
/// fast-forward token emission.
#[derive(Debug, Clone)]
pub struct CfgMasker {
    parser: EarleyParser,
    trie: Arc<TokenTrie>,
    stopped: bool,
}

impl CfgMasker {
    /// Creates a new [`CfgMasker`] positioned at the start of `cfg`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BudgetExceeded`] if initializing the Earley chart exceeds
    /// `limits.max_step_fuel`.
    pub fn new(cfg: Arc<Cfg>, trie: Arc<TokenTrie>, limits: Limits) -> Result<Self> {
        let parser = EarleyParser::new(cfg, limits)?;
        Ok(Self {
            parser,
            trie,
            stopped: false,
        })
    }

    /// Returns the underlying compiled [`Cfg`].
    #[must_use]
    pub fn cfg(&self) -> &Cfg {
        self.parser.cfg()
    }

    /// Returns the underlying [`TokenTrie`].
    #[must_use]
    pub fn trie(&self) -> &TokenTrie {
        &self.trie
    }

    /// Returns the underlying [`EarleyParser`].
    #[must_use]
    pub const fn parser(&self) -> &EarleyParser {
        &self.parser
    }

    /// Returns `true` if the grammar is currently accepting and generation has not stopped.
    #[must_use]
    pub fn is_accepting(&self) -> bool {
        !self.stopped && self.parser.is_accepting()
    }

    /// Returns `true` if the parser is in a dead state.
    #[must_use]
    pub fn is_dead(&self) -> bool {
        self.parser.is_dead()
    }

    /// Returns `true` if an EOS token has been accepted and no further tokens are allowed.
    #[must_use]
    pub const fn is_stopped(&self) -> bool {
        self.stopped
    }

    /// Resets the masker back to the grammar's initial state.
    pub fn reset(&mut self) {
        self.parser.reset();
        self.stopped = false;
    }

    /// Populates `mask` with all tokens permitted from the current masker state.
    ///
    /// Walks `self.trie()` via [`TokenTrie::walk_dfs`] with speculative Earley stepping and
    /// dead-state subtree pruning. Expected special tokens and EOS tokens (when accepting) are
    /// added to `mask`. When [`Self::is_stopped`] or [`Self::is_dead`] is `true`, `mask` is
    /// cleared.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BudgetExceeded`] if mask computation exceeds `limits.max_step_fuel`
    /// (leaving `mask` cleared fail-closed).
    pub fn compute_mask(&self, mask: &mut TokenMask) -> Result<()> {
        mask.clear();
        if self.stopped || self.parser.is_dead() {
            return Ok(());
        }

        let mut fuel = Fuel::new(self.parser.limits().max_step_fuel);
        let mut spec = self.parser.speculative();
        let mut budget_err: Option<Error> = None;

        if self.parser.has_active_terminals() || !self.trie.empty_tokens().is_empty() {
            self.trie.walk_dfs(TokenTrie::ROOT, |step, _prefix| {
                if step.depth == 0 {
                    spec.truncate_extra(0);
                    for &tok in step.tokens {
                        mask.allow(tok);
                    }
                    if !spec.current().has_active_terminals() {
                        return TraversalAction::SkipChildren;
                    }
                    return TraversalAction::Continue;
                }

                let Some(byte) = step.byte else {
                    return TraversalAction::SkipChildren;
                };
                if let Err(err) = fuel.consume(1) {
                    budget_err = Some(err);
                    return TraversalAction::Stop;
                }
                spec.truncate_extra(step.depth - 1);
                match spec.push_byte(byte, &mut fuel) {
                    Err(err) => {
                        budget_err = Some(err);
                        TraversalAction::Stop
                    }
                    Ok(false) => TraversalAction::SkipChildren,
                    Ok(true) => {
                        for &tok in step.tokens {
                            mask.allow(tok);
                        }
                        if !spec.current().has_active_terminals() {
                            return TraversalAction::SkipChildren;
                        }
                        TraversalAction::Continue
                    }
                }
            });
        }

        if let Some(err) = budget_err {
            mask.clear();
            return Err(err);
        }

        for &tok in self.parser.expected_specials() {
            if self.trie.is_special(tok) {
                mask.allow(tok);
            }
        }

        if self.parser.is_accepting() {
            for &eos in self.trie.eos_ids() {
                mask.allow(eos);
            }
        }

        Ok(())
    }

    /// Attempts to advance the masker by `token`.
    ///
    /// Returns `Ok(true)` if `token` was accepted (advancing the grammar or stopping on EOS
    /// while accepting), `Ok(false)` if `token` is disallowed in the current state (leaving the
    /// masker unchanged), or an error if `token` is out of range or `max_step_fuel` is exceeded.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidToken`] if `token` is outside `0..trie.vocab_size()`, or
    /// [`Error::BudgetExceeded`] if stepping exceeds `limits.max_step_fuel`.
    pub fn advance_token(&mut self, token: TokenId) -> Result<bool> {
        if (token as usize) >= self.trie.vocab_size() {
            return Err(Error::invalid_token(
                token,
                format!(
                    "token ID exceeds vocabulary size ({})",
                    self.trie.vocab_size()
                ),
            ));
        }
        if self.stopped || self.parser.is_dead() {
            return Ok(false);
        }
        if self.trie.is_special(token) {
            if self.parser.expects_special(token) {
                return self.parser.advance_special(token);
            }
            if self.trie.is_eos(token) && self.parser.is_accepting() {
                self.stopped = true;
                return Ok(true);
            }
            return Ok(false);
        }
        if self.trie.is_eos(token) && self.parser.is_accepting() {
            self.stopped = true;
            return Ok(true);
        }
        let Some(bytes) = self.trie.token_bytes(token) else {
            return Ok(false);
        };
        self.parser.advance_bytes(bytes)
    }

    /// Attempts to advance the masker by raw `bytes`.
    ///
    /// Returns `Ok(true)` if `bytes` kept the grammar non-dead, `Ok(false)` if rejected
    /// (leaving the masker unchanged).
    ///
    /// # Errors
    ///
    /// Returns [`Error::BudgetExceeded`] if stepping exceeds `limits.max_step_fuel`.
    pub fn advance_bytes(&mut self, bytes: &[u8]) -> Result<bool> {
        if self.stopped || self.parser.is_dead() {
            return Ok(false);
        }
        self.parser.advance_bytes(bytes)
    }

    /// Greedily emits up to `max_tokens` deterministically forced [`TokenId`]s and advances the
    /// masker through them.
    ///
    /// Emits:
    /// - A uniquely forced non-EOS special token when the parser is not accepting and has no
    ///   active byte terminals;
    /// - Longest-prefix [`TokenTrie`] tokens covering the parser's uniquely forced byte prefix
    ///   when the parser is not accepting and expects no special tokens.
    ///
    /// Stops cleanly before any accepting state (where EOS is also valid) or any branching point.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BudgetExceeded`] if forced-prefix extraction or stepping exceeds
    /// `limits.max_step_fuel`.
    pub fn fast_forward_tokens(&mut self, max_tokens: usize) -> Result<Vec<TokenId>> {
        let mut emitted = Vec::new();
        while emitted.len() < max_tokens {
            if self.stopped || self.parser.is_dead() || self.parser.is_accepting() {
                break;
            }

            if !self.parser.has_active_terminals() {
                let mut forced_special: Option<TokenId> = None;
                let mut ambiguous = false;
                for &id in self.parser.expected_specials() {
                    if !self.trie.is_special(id) {
                        continue;
                    }
                    if forced_special.is_some() {
                        ambiguous = true;
                        break;
                    }
                    forced_special = Some(id);
                }
                if ambiguous {
                    break;
                }
                let Some(tok) = forced_special else {
                    break;
                };
                if self.trie.is_eos(tok) {
                    break;
                }
                if !self.parser.advance_special(tok)? {
                    break;
                }
                emitted.push(tok);
                continue;
            }

            if self
                .parser
                .expected_specials()
                .iter()
                .any(|&id| self.trie.is_special(id))
            {
                break;
            }

            let remaining_tokens = max_tokens - emitted.len();
            let max_token_len = self.trie.max_token_len().max(1);
            let max_bytes = remaining_tokens
                .saturating_add(1)
                .saturating_mul(max_token_len);
            let forced = self.parser.forced_bytes(max_bytes)?;
            if forced.is_empty() {
                break;
            }

            let capped = forced.len() == max_bytes;
            let cover = self.cover_forced_bytes(&forced, capped);
            if cover.is_empty() {
                break;
            }

            let mut offset = 0usize;
            let mut matched_any = false;
            for (len, tok) in cover {
                if emitted.len() >= max_tokens {
                    break;
                }
                if !self.parser.advance_bytes(&forced[offset..offset + len])? {
                    break;
                }
                emitted.push(tok);
                offset += len;
                matched_any = true;
                if self.parser.is_accepting() || self.parser.is_dead() {
                    break;
                }
            }

            if !matched_any {
                break;
            }
        }
        Ok(emitted)
    }

    /// Computes a valid non-empty, non-EOS tokenization cover of `forced` via backward DP,
    /// preferring the longest match at each byte offset whose target can complete the cover.
    ///
    /// When `capped` is `false`, a cover must reach `forced.len()` exactly so non-byte-complete
    /// vocabularies never get stranded mid-prefix. When `capped` is `true` (`forced` was
    /// truncated by the `max_bytes` budget), any end position within the final `max_token_len`
    /// bytes is accepted as a valid cover endpoint.
    fn cover_forced_bytes(&self, forced: &[u8], capped: bool) -> Vec<(usize, TokenId)> {
        let n = forced.len();
        let min_end = if capped {
            n.saturating_sub(self.trie.max_token_len())
        } else {
            n
        };

        let mut reachable = vec![false; n + 1];
        for slot in &mut reachable[min_end..=n] {
            *slot = true;
        }
        let mut choice: Vec<Option<(usize, TokenId)>> = vec![None; n];

        for i in (0..n).rev() {
            let mut best: Option<(usize, TokenId)> = None;
            for (len, tokens) in self.trie.prefix_matches(&forced[i..]) {
                if len == 0 {
                    continue;
                }
                let next = i + len;
                if !reachable[next] {
                    continue;
                }
                let Some(tok) = tokens.iter().copied().find(|&id| !self.trie.is_eos(id)) else {
                    continue;
                };
                // `prefix_matches` yields strictly increasing lengths, so the last valid match
                // is the longest non-EOS match that still reaches a valid cover endpoint.
                best = Some((len, tok));
            }
            if best.is_some() {
                reachable[i] = true;
                choice[i] = best;
            }
        }

        let mut plan = Vec::new();
        let mut pos = 0usize;
        while pos < n {
            let Some((len, tok)) = choice[pos] else {
                break;
            };
            plan.push((len, tok));
            pos += len;
        }
        if pos < min_end {
            return Vec::new();
        }
        plan
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::TokenTrieBuilder;
    use crate::cfg::grammar::CfgBuilder;
    use crate::cfg::grammar::Symbol;
    use crate::regex::RegexOptions;

    fn assert_mask_soundness(masker: &CfgMasker) {
        let mut mask = TokenMask::new(masker.trie().vocab_size());
        masker.compute_mask(&mut mask).expect("compute_mask");

        for raw_id in 0..masker.trie().vocab_size() {
            let id = raw_id as TokenId;
            let mut probe = masker.clone();
            let accepted = probe
                .advance_token(id)
                .expect("in-range token should not error");
            assert_eq!(
                mask.is_allowed(id),
                accepted,
                "mask/advance mismatch for token {id} ({:?}) at pos {}",
                masker.trie().token_entry(id),
                masker.parser().position()
            );
            if accepted && !probe.is_stopped() {
                assert!(
                    !probe.is_dead(),
                    "accepted non-EOS token {id} transitioned to dead state"
                );
            }
        }
    }

    fn build_json_cfg() -> Arc<Cfg> {
        let mut b = CfgBuilder::new(Limits::default());
        let value = b.add_rule("value").expect("value");
        let object = b.add_rule("object").expect("object");
        let members = b.add_rule("members").expect("members");
        let pair = b.add_rule("pair").expect("pair");
        let array = b.add_rule("array").expect("array");
        let elements = b.add_rule("elements").expect("elements");
        let ws = b.add_rule("ws").expect("ws");

        let t_lbrace = b.add_literal(b"{").expect("{");
        let t_rbrace = b.add_literal(b"}").expect("}");
        let t_lbracket = b.add_literal(b"[").expect("[");
        let t_rbracket = b.add_literal(b"]").expect("]");
        let t_colon = b.add_literal(b":").expect(":");
        let t_comma = b.add_literal(b",").expect(",");
        let t_str = b
            .add_regex(r#""[a-zA-Z0-9_]*""#, RegexOptions::default())
            .expect("string");
        let t_num = b
            .add_regex(r"[0-9]+", RegexOptions::default())
            .expect("number");
        let t_ws = b
            .add_regex(r"[ \t\n]*", RegexOptions::default())
            .expect("ws");

        b.add_production(ws, [Symbol::Terminal(t_ws)]).expect("ws");

        // value -> object | array | string | number
        b.add_production(value, [Symbol::NonTerminal(object)])
            .expect("val obj");
        b.add_production(value, [Symbol::NonTerminal(array)])
            .expect("val arr");
        b.add_production(value, [Symbol::Terminal(t_str)])
            .expect("val str");
        b.add_production(value, [Symbol::Terminal(t_num)])
            .expect("val num");

        // object -> "{" ws "}" | "{" ws members ws "}"
        b.add_production(
            object,
            [
                Symbol::Terminal(t_lbrace),
                Symbol::NonTerminal(ws),
                Symbol::Terminal(t_rbrace),
            ],
        )
        .expect("empty obj");
        b.add_production(
            object,
            [
                Symbol::Terminal(t_lbrace),
                Symbol::NonTerminal(ws),
                Symbol::NonTerminal(members),
                Symbol::NonTerminal(ws),
                Symbol::Terminal(t_rbrace),
            ],
        )
        .expect("obj");

        // members -> pair | pair ws "," ws members
        b.add_production(members, [Symbol::NonTerminal(pair)])
            .expect("members single");
        b.add_production(
            members,
            [
                Symbol::NonTerminal(pair),
                Symbol::NonTerminal(ws),
                Symbol::Terminal(t_comma),
                Symbol::NonTerminal(ws),
                Symbol::NonTerminal(members),
            ],
        )
        .expect("members rec");

        // pair -> string ws ":" ws value
        b.add_production(
            pair,
            [
                Symbol::Terminal(t_str),
                Symbol::NonTerminal(ws),
                Symbol::Terminal(t_colon),
                Symbol::NonTerminal(ws),
                Symbol::NonTerminal(value),
            ],
        )
        .expect("pair");

        // array -> "[" ws "]" | "[" ws elements ws "]"
        b.add_production(
            array,
            [
                Symbol::Terminal(t_lbracket),
                Symbol::NonTerminal(ws),
                Symbol::Terminal(t_rbracket),
            ],
        )
        .expect("empty arr");
        b.add_production(
            array,
            [
                Symbol::Terminal(t_lbracket),
                Symbol::NonTerminal(ws),
                Symbol::NonTerminal(elements),
                Symbol::NonTerminal(ws),
                Symbol::Terminal(t_rbracket),
            ],
        )
        .expect("arr");

        // elements -> value | value ws "," ws elements
        b.add_production(elements, [Symbol::NonTerminal(value)])
            .expect("elems single");
        b.add_production(
            elements,
            [
                Symbol::NonTerminal(value),
                Symbol::NonTerminal(ws),
                Symbol::Terminal(t_comma),
                Symbol::NonTerminal(ws),
                Symbol::NonTerminal(elements),
            ],
        )
        .expect("elems rec");

        b.set_start(value);
        Arc::new(b.build().expect("json cfg"))
    }

    #[test]
    fn json_nested_object_array_with_cross_terminal_bpe_tokens_and_soundness() {
        let cfg = build_json_cfg();

        let mut tb = TokenTrieBuilder::new();
        let t_open = tb.add_normal_token(b"{\"").expect("{\"");
        let t_k1 = tb.add_normal_token(b"items").expect("items");
        let t_colon_sp = tb.add_normal_token(b"\": [").expect("\": [");
        let t_n1 = tb.add_normal_token(b"1").expect("1");
        let t_sep = tb.add_normal_token(b", ").expect(", ");
        let t_n2 = tb.add_normal_token(b"23").expect("23");
        let t_close_pair = tb.add_normal_token(b"], \"").expect("], \"");
        let t_k2 = tb.add_normal_token(b"ok").expect("ok");
        let t_colon_str = tb.add_normal_token(b"\": \"").expect("\": \"");
        let t_val = tb.add_normal_token(b"yes").expect("yes");
        let t_end_obj = tb.add_normal_token(b"\"}").expect("\"}");
        let t_bad = tb.add_normal_token(b":::").expect(":::");
        let t_special = tb.add_special_token("<|tool|>").expect("special");
        let t_eos = tb.add_special_token("<|eos|>").expect("eos");
        tb.pad_to_vocab_size(16);
        tb.eos_ids(&[t_eos]);
        let trie = Arc::new(tb.build().expect("trie"));

        let mut masker = CfgMasker::new(cfg, trie, Limits::default()).expect("masker");
        assert_mask_soundness(&masker);

        // Step through `{"items": [1, 23], "ok": "yes"}` using multi-terminal BPE tokens!
        let sequence = [
            t_open,
            t_k1,
            t_colon_sp,
            t_n1,
            t_sep,
            t_n2,
            t_close_pair,
            t_k2,
            t_colon_str,
            t_val,
            t_end_obj,
        ];
        for tok in sequence {
            assert_mask_soundness(&masker);
            assert!(
                masker.advance_token(tok).expect("advance"),
                "token {tok} should be accepted"
            );
        }

        assert!(masker.is_accepting());
        assert_mask_soundness(&masker);

        let mut mask = TokenMask::new(masker.trie().vocab_size());
        masker.compute_mask(&mut mask).expect("mask at end");
        assert!(mask.is_allowed(t_eos));
        assert!(!mask.is_allowed(t_bad));
        assert!(!mask.is_allowed(t_special));

        assert!(masker.advance_token(t_eos).expect("accept eos"));
        assert!(masker.is_stopped());
        assert!(!masker.is_accepting());
        assert_mask_soundness(&masker);

        masker.compute_mask(&mut mask).expect("mask when stopped");
        assert!(mask.is_empty());

        masker.reset();
        assert!(!masker.is_stopped());
        assert_mask_soundness(&masker);
    }

    #[test]
    fn special_tokens_and_eos_are_enforced_with_full_soundness() {
        let mut tb = TokenTrieBuilder::new();
        let t_call = tb.add_special_token("<|call|>").expect("call");
        let t_end = tb.add_special_token("<|end|>").expect("end");
        let t_eos = tb.add_special_token("<|eos|>").expect("eos");
        let t_hi = tb.add_normal_token(b"hi").expect("hi");
        let t_call_bytes = tb.add_normal_token(b"<|call|>").expect("literal call");
        tb.eos_ids(&[t_eos]);
        let trie = Arc::new(tb.build().expect("trie"));

        let mut b = CfgBuilder::new(Limits::default());
        let s = b.add_rule("S").expect("S");
        let sym_call = CfgBuilder::special_token_by_name(&trie, "<|call|>").expect("sym call");
        let sym_end = CfgBuilder::special_token_by_name(&trie, "<|end|>").expect("sym end");
        let t_body = b.add_literal(b"hi").expect("hi");
        b.add_production(s, [sym_call, Symbol::Terminal(t_body), sym_end])
            .expect("prod");
        b.set_start(s);
        let cfg = Arc::new(b.build().expect("cfg"));

        let mut masker = CfgMasker::new(cfg, trie, Limits::default()).expect("masker");
        assert_mask_soundness(&masker);

        // Literal bytes `<|call|>` must NOT match SpecialToken(<|call|>).
        let mut mask = TokenMask::new(masker.trie().vocab_size());
        masker.compute_mask(&mut mask).expect("mask 0");
        assert_eq!(mask.iter_allowed().collect::<Vec<_>>(), vec![t_call]);
        assert!(!mask.is_allowed(t_call_bytes));

        assert!(masker.advance_token(t_call).expect("call"));
        assert_mask_soundness(&masker);

        assert!(masker.advance_token(t_hi).expect("hi"));
        assert_mask_soundness(&masker);
        masker.compute_mask(&mut mask).expect("mask before end");
        assert_eq!(mask.iter_allowed().collect::<Vec<_>>(), vec![t_end]);

        assert!(masker.advance_token(t_end).expect("end"));
        assert!(masker.is_accepting());
        assert_mask_soundness(&masker);

        assert!(masker.advance_token(t_eos).expect("eos"));
        assert!(masker.is_stopped());
        assert_mask_soundness(&masker);
    }

    #[test]
    fn fast_forward_tokens_emits_deterministic_prefix_and_stops_at_branch() {
        let mut tb = TokenTrieBuilder::new();
        let t_call = tb.add_special_token("<|call|>").expect("call");
        let t_open = tb.add_normal_token(b"{\"").expect("{\"");
        let t_tool = tb.add_normal_token(b"tool").expect("tool");
        let t_colon = tb.add_normal_token(b"\":\"").expect("\":\"");
        let t_search = tb.add_normal_token(b"search").expect("search");
        let t_comma = tb.add_normal_token(b"\",\"").expect("\",\"");
        let t_args = tb.add_normal_token(b"args").expect("args");
        let t_tail = tb.add_normal_token(b"\":").expect("\":");
        let t_num1 = tb.add_normal_token(b"1").expect("1");
        let t_num2 = tb.add_normal_token(b"2").expect("2");
        let t_close = tb.add_normal_token(b"}").expect("}");
        let t_eos = tb.add_special_token("<|eos|>").expect("eos");
        tb.eos_ids(&[t_eos]);
        let trie = Arc::new(tb.build().expect("trie"));

        let mut b = CfgBuilder::new(Limits::default());
        let s = b.add_rule("S").expect("S");
        let t_prefix = b
            .add_literal(br#"{"tool":"search","args":"#)
            .expect("prefix");
        let t_digit = b.add_regex("[12]", RegexOptions::default()).expect("digit");
        let t_rbrace = b.add_literal(b"}").expect("}");
        b.add_production(
            s,
            [
                Symbol::SpecialToken(t_call),
                Symbol::Terminal(t_prefix),
                Symbol::Terminal(t_digit),
                Symbol::Terminal(t_rbrace),
            ],
        )
        .expect("prod");
        b.set_start(s);
        let cfg = Arc::new(b.build().expect("cfg"));

        let mut masker = CfgMasker::new(cfg, trie, Limits::default()).expect("masker");

        // Budget-limited fast-forward emits first 3 tokens.
        let part1 = masker.fast_forward_tokens(3).expect("ff part1");
        assert_eq!(part1, vec![t_call, t_open, t_tool]);
        assert_mask_soundness(&masker);

        // Remaining deterministic prefix emits up to the branching digit `[12]`.
        let part2 = masker.fast_forward_tokens(32).expect("ff part2");
        assert_eq!(part2, vec![t_colon, t_search, t_comma, t_args, t_tail]);
        assert_mask_soundness(&masker);

        // At `[12]`, fast-forward stops (two choices: `1` or `2`).
        assert!(masker.fast_forward_tokens(8).expect("ff branch").is_empty());
        let mut mask = TokenMask::new(masker.trie().vocab_size());
        masker.compute_mask(&mut mask).expect("mask at branch");
        assert_eq!(
            mask.iter_allowed().collect::<Vec<_>>(),
            vec![t_num1, t_num2]
        );

        // Pick `1`, then `}` is deterministically forced!
        assert!(masker.advance_token(t_num1).expect("advance 1"));
        let part3 = masker.fast_forward_tokens(8).expect("ff close");
        assert_eq!(part3, vec![t_close]);
        assert!(masker.is_accepting());
        assert_mask_soundness(&masker);

        // Once accepting, fast-forward never auto-emits EOS.
        assert!(masker.fast_forward_tokens(8).expect("ff at eos").is_empty());
    }

    #[test]
    fn dead_grammar_and_out_of_range_token_behave_fail_closed() {
        let mut tb = TokenTrieBuilder::new();
        let t_a = tb.add_normal_token(b"a").expect("a");
        let t_eos = tb.add_special_token("<|eos|>").expect("eos");
        tb.eos_ids(&[t_eos]);
        let trie = Arc::new(tb.build().expect("trie"));

        // Unproductive grammar: S -> "a" S (no base case).
        let mut b = CfgBuilder::new(Limits::default());
        let s = b.add_rule("S").expect("S");
        let ta = b.add_literal(b"a").expect("a");
        b.add_production(s, [Symbol::Terminal(ta), Symbol::NonTerminal(s)])
            .expect("prod");
        b.set_start(s);
        let cfg = Arc::new(b.build().expect("cfg"));

        let mut masker = CfgMasker::new(cfg, trie, Limits::default()).expect("masker");
        assert!(masker.is_dead());
        assert!(!masker.is_accepting());
        assert_mask_soundness(&masker);

        let mut mask = TokenMask::new(masker.trie().vocab_size());
        masker.compute_mask(&mut mask).expect("mask dead");
        assert!(mask.is_empty());
        assert!(!masker.advance_token(t_a).expect("reject a"));

        let err = masker
            .advance_token(99)
            .expect_err("out-of-range token should error");
        assert!(matches!(err, Error::InvalidToken { token: 99, .. }));
    }

    #[test]
    fn compute_mask_budget_exceeded_clears_mask_fail_closed() {
        let mut tb = TokenTrieBuilder::new();
        for b in b'a'..=b'z' {
            tb.add_normal_token([b]).expect("letter");
        }
        let t_eos = tb.add_special_token("<|eos|>").expect("eos");
        tb.eos_ids(&[t_eos]);
        let trie = Arc::new(tb.build().expect("trie"));

        let mut b = CfgBuilder::new(Limits::default());
        let s = b.add_rule("S").expect("S");
        let t_any = b.add_regex("[a-z]+", RegexOptions::default()).expect("any");
        b.add_production(s, [Symbol::Terminal(t_any)])
            .expect("prod");
        b.set_start(s);
        let cfg = Arc::new(b.build().expect("cfg"));

        let tight = Limits::default().with_max_step_fuel(10);
        let masker = CfgMasker::new(cfg, trie, tight).expect("init within 10 fuel");
        let mut mask = TokenMask::all_allowed(masker.trie().vocab_size());
        let err = masker
            .compute_mask(&mut mask)
            .expect_err("26-token trie walk should exceed 10 fuel");
        assert!(matches!(
            err,
            Error::BudgetExceeded {
                budget: "max_step_fuel",
                limit: 10
            }
        ));
        assert!(
            mask.is_empty(),
            "mask must be cleared fail-closed on budget error"
        );
    }

    #[test]
    fn fast_forward_avoids_stranding_on_non_byte_complete_vocab_and_skips_eos_duplicates() {
        // Grammar: S -> "abc"; Vocab: {"ab", "a", "bc", "<eos>"} (no "c" token).
        // Greedy longest_prefix_match would pick "ab" and strand; DP must emit ["a", "bc"].
        let mut tb = TokenTrieBuilder::new();
        let _t_ab = tb.add_normal_token(b"ab").expect("ab");
        let t_a_eos = tb.add_normal_token(b"a").expect("a_eos");
        let t_a = tb.add_normal_token(b"a").expect("a");
        let t_bc = tb.add_normal_token(b"bc").expect("bc");
        let t_eos = tb.add_special_token("<eos>").expect("eos");
        // Mark the first "a" duplicate as EOS as well to verify non-EOS duplicate selection.
        tb.eos_ids(&[t_a_eos, t_eos]);
        let trie = Arc::new(tb.build().expect("trie"));

        let mut b = CfgBuilder::new(Limits::default());
        let s = b.add_rule("S").expect("S");
        let t_abc = b.add_literal(b"abc").expect("abc");
        b.add_production(s, [Symbol::Terminal(t_abc)])
            .expect("prod");
        b.set_start(s);
        let cfg = Arc::new(b.build().expect("cfg"));

        let mut masker = CfgMasker::new(cfg.clone(), trie, Limits::default()).expect("masker");
        let emitted = masker.fast_forward_tokens(8).expect("ff");
        assert_eq!(emitted, vec![t_a, t_bc]);
        assert!(masker.is_accepting());
        assert_mask_soundness(&masker);

        // When no complete cover exists (vocab only has {"ab", "<eos>"}), fast-forward stops
        // cleanly without advancing or stranding.
        let mut tb2 = TokenTrieBuilder::new();
        let _t_ab2 = tb2.add_normal_token(b"ab").expect("ab2");
        let t_eos2 = tb2.add_special_token("<eos>").expect("eos2");
        tb2.eos_ids(&[t_eos2]);
        let trie2 = Arc::new(tb2.build().expect("trie2"));

        let mut masker2 = CfgMasker::new(cfg, trie2, Limits::default()).expect("masker2");
        assert!(masker2.fast_forward_tokens(8).expect("ff2").is_empty());
        assert_eq!(masker2.parser().position(), 0);
    }

    #[test]
    fn empty_and_duplicate_byte_tokens_maintain_soundness_across_all_states() {
        let mut tb = TokenTrieBuilder::new();
        let t_empty_1 = tb.add_normal_token(b"").expect("empty 1");
        let t_empty_2 = tb.add_normal_token(b"").expect("empty 2");
        let t_a_1 = tb.add_normal_token(b"a").expect("a 1");
        let t_a_2 = tb.add_normal_token(b"a").expect("a 2");
        let t_call = tb.add_special_token("<|call|>").expect("call");
        let t_eos = tb.add_special_token("<|eos|>").expect("eos");
        tb.eos_ids(&[t_eos]);
        let trie = Arc::new(tb.build().expect("trie"));

        // S -> <|call|> "a"
        let mut b = CfgBuilder::new(Limits::default());
        let s = b.add_rule("S").expect("S");
        let ta = b.add_literal(b"a").expect("a");
        b.add_production(s, [Symbol::SpecialToken(t_call), Symbol::Terminal(ta)])
            .expect("prod");
        b.set_start(s);
        let cfg = Arc::new(b.build().expect("cfg"));

        let mut masker = CfgMasker::new(cfg, trie, Limits::default()).expect("masker");
        let mut mask = TokenMask::new(masker.trie().vocab_size());

        // State 1: has_active_terminals() == false, only <|call|> is expected (+ empty tokens).
        assert!(!masker.parser().has_active_terminals());
        assert_mask_soundness(&masker);
        masker.compute_mask(&mut mask).expect("mask before call");
        assert_eq!(
            mask.iter_allowed().collect::<Vec<_>>(),
            vec![t_empty_1, t_empty_2, t_call]
        );
        assert!(masker.advance_token(t_empty_1).expect("empty before call"));
        assert_eq!(masker.parser().position(), 0);

        // State 2: after <|call|>, has_active_terminals() == true, duplicate "a" tokens allowed.
        assert!(masker.advance_token(t_call).expect("advance call"));
        assert!(masker.parser().has_active_terminals());
        assert_mask_soundness(&masker);
        masker.compute_mask(&mut mask).expect("mask after call");
        assert_eq!(
            mask.iter_allowed().collect::<Vec<_>>(),
            vec![t_empty_1, t_empty_2, t_a_1, t_a_2]
        );

        // Advance via the second duplicate "a" token.
        assert!(masker.advance_token(t_a_2).expect("advance a_2"));

        // State 3: accepting, has_active_terminals() == false, only EOS (+ empty tokens) allowed.
        assert!(masker.is_accepting());
        assert!(!masker.parser().has_active_terminals());
        assert_mask_soundness(&masker);
        masker.compute_mask(&mut mask).expect("mask accepting");
        assert_eq!(
            mask.iter_allowed().collect::<Vec<_>>(),
            vec![t_empty_1, t_empty_2, t_eos]
        );

        // State 4: stopped -> no tokens (not even empty tokens) allowed.
        assert!(masker.advance_token(t_eos).expect("advance eos"));
        assert!(masker.is_stopped());
        assert_mask_soundness(&masker);
        masker.compute_mask(&mut mask).expect("mask stopped");
        assert!(mask.is_empty());
    }
}
