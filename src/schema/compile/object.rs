//! JSON Schema `object` lowering into [`crate::Cfg`] productions.
//!
//! Handles deterministic property ordering for required and optional `properties`, exact DFA
//! exclusion for `patternProperties` and `additionalProperties`, and unified suffix DP for
//! `minProperties` / `maxProperties`.

use crate::Error;
use crate::Result;
use crate::cfg::RuleId;
use crate::cfg::Symbol;
use crate::regex::ByteDfa;
use crate::regex::RegexOptions;
use crate::schema::compile::SchemaCompiler;
use crate::schema::compile::normalize_fuel_err;
use crate::schema::ir::ObjectSchema;
use crate::schema::ir::SchemaNodeId;
use crate::schema::string::compile_json_string_literal;
use crate::schema::string::compile_unanchored_pattern_dfa;

impl SchemaCompiler<'_, '_> {
    pub(super) fn lower_object(&mut self, object: &ObjectSchema, rule: RuleId) -> Result<()> {
        // 1. Collect named property slots in schema declaration order (`property_order`),
        //    falling back to `BTreeMap` order for any keys absent from `property_order`.
        let mut slots: Vec<(RuleId, bool)> = Vec::new();
        let mut req_count = 0usize;
        let mut opt_count = 0usize;
        let mut ordered_keys: Vec<&str> = Vec::with_capacity(object.properties.len());
        let mut seen_keys = std::collections::HashSet::with_capacity(object.properties.len());
        for key in &object.property_order {
            if object.properties.contains_key(key) && seen_keys.insert(key.as_str()) {
                ordered_keys.push(key.as_str());
            }
        }
        for key in object.properties.keys() {
            if seen_keys.insert(key.as_str()) {
                ordered_keys.push(key.as_str());
            }
        }

        for key in ordered_keys {
            let val_id = object.properties[key];
            self.consume_fuel(1)?;
            let is_req = object.required.contains(key);
            if self.is_never(val_id) {
                if is_req {
                    // Required property is unsatisfiable -> whole object is unsatisfiable.
                    return Ok(());
                }
                // Optional property with `Never` schema can never appear, but its key stays
                // excluded from `patternProperties` and `additionalProperties` below.
                continue;
            }
            let pair_rule = self.build_named_pair(key, val_id)?;
            if is_req {
                req_count += 1;
            } else {
                opt_count += 1;
            }
            slots.push((pair_rule, is_req));
        }

        // Guard against hand-constructed `SchemaIr` where a required key is absent from
        // `properties`: treat it under `additional_properties`.
        for key in &object.required {
            if object.properties.contains_key(key) {
                continue;
            }
            self.consume_fuel(1)?;
            if self.is_never(object.additional_properties) {
                return Ok(());
            }
            let pair_rule = self.build_named_pair(key, object.additional_properties)?;
            req_count += 1;
            slots.push((pair_rule, true));
        }

        // 2. Build the extra-member rule covering `patternProperties` and `additionalProperties`,
        //    strictly excluding explicit `properties` (and excluding `patternProperties` from
        //    `additionalProperties`).
        let extra_pair = self.build_extra_pair_rule(object)?;

        // 3. Check `minProperties` / `maxProperties` satisfiability.
        if extra_pair.is_none() && object.min_properties > req_count + opt_count {
            return Ok(());
        }
        if let Some(max) = object.max_properties {
            if max < object.min_properties || max < req_count {
                return Ok(());
            }
        }

        let min_extra = object.min_properties.saturating_sub(req_count);
        let raw_max_extra = object.max_properties.map(|m| m.saturating_sub(req_count));
        let max_extra = match raw_max_extra {
            Some(m) if extra_pair.is_none() && m >= opt_count => None,
            other => other,
        };
        let count_cap = max_extra.unwrap_or(min_extra);

        let n = slots.len();
        let dp_cells = (n + 1).saturating_mul(count_cap + 1);
        self.consume_fuel(dp_cells)?;

        // 4. Unified linear/DP suffix construction for deterministic member ordering.
        //    `first[c]` emits remaining members when NO member has been emitted yet;
        //    `after[c]` emits remaining members when AT LEAST ONE member was already emitted.
        let mut next_first: Vec<RuleId> = Vec::with_capacity(count_cap + 1);
        let mut next_after: Vec<RuleId> = Vec::with_capacity(count_cap + 1);

        for c in 0..=count_cap {
            let rem_min = min_extra.saturating_sub(c);
            let rem_max = max_extra.map(|m| m.saturating_sub(c));
            let (f_rule, a_rule) = self.build_extra_tail(extra_pair, rem_min, rem_max)?;
            next_first.push(f_rule);
            next_after.push(a_rule);
        }

        for &(pair_rule, is_req) in slots.iter().rev() {
            let mut cur_first: Vec<RuleId> = Vec::with_capacity(count_cap + 1);
            let mut cur_after: Vec<RuleId> = Vec::with_capacity(count_cap + 1);

            for c in 0..=count_cap {
                let f_rule = self.fresh_rule("obj_f")?;
                let a_rule = self.fresh_rule("obj_a")?;

                if is_req {
                    // Must emit `pair_rule`; count of optional properties does not change.
                    self.add_prod(
                        f_rule,
                        [
                            Symbol::NonTerminal(pair_rule),
                            Symbol::NonTerminal(next_after[c]),
                        ],
                    )?;
                    let mut a_rhs = Vec::new();
                    self.push_ws(&mut a_rhs);
                    a_rhs.push(Symbol::Terminal(self.term.comma));
                    self.push_ws(&mut a_rhs);
                    a_rhs.push(Symbol::NonTerminal(pair_rule));
                    a_rhs.push(Symbol::NonTerminal(next_after[c]));
                    self.add_prod(a_rule, a_rhs)?;
                } else {
                    // Skip branch.
                    self.add_prod(f_rule, [Symbol::NonTerminal(next_first[c])])?;
                    self.add_prod(a_rule, [Symbol::NonTerminal(next_after[c])])?;

                    // Take branch (only when under `max_extra`).
                    let can_take = max_extra.is_none_or(|m| c < m);
                    if can_take {
                        let next_c = if max_extra.is_some() {
                            c + 1
                        } else {
                            (c + 1).min(min_extra)
                        };
                        self.add_prod(
                            f_rule,
                            [
                                Symbol::NonTerminal(pair_rule),
                                Symbol::NonTerminal(next_after[next_c]),
                            ],
                        )?;
                        let mut a_rhs = Vec::new();
                        self.push_ws(&mut a_rhs);
                        a_rhs.push(Symbol::Terminal(self.term.comma));
                        self.push_ws(&mut a_rhs);
                        a_rhs.push(Symbol::NonTerminal(pair_rule));
                        a_rhs.push(Symbol::NonTerminal(next_after[next_c]));
                        self.add_prod(a_rule, a_rhs)?;
                    }
                }

                cur_first.push(f_rule);
                cur_after.push(a_rule);
            }

            next_first = cur_first;
            next_after = cur_after;
        }

        let mut obj_rhs = vec![Symbol::Terminal(self.term.lbrace)];
        self.push_ws(&mut obj_rhs);
        obj_rhs.push(Symbol::NonTerminal(next_first[0]));
        self.push_ws(&mut obj_rhs);
        obj_rhs.push(Symbol::Terminal(self.term.rbrace));
        self.add_prod(rule, obj_rhs)
    }

    fn build_named_pair(&mut self, key: &str, val_id: SchemaNodeId) -> Result<RuleId> {
        let rem = self.remaining_limits();
        let key_dfa = compile_json_string_literal(key, rem)
            .map_err(|err| normalize_fuel_err(err, self.limits.max_compile_fuel))?;
        let key_tid = self.add_dfa(key_dfa)?;
        let val_rule = self.ensure_node_rule(val_id)?;

        let pair_rule = self.fresh_rule("pair")?;
        let mut rhs = vec![Symbol::Terminal(key_tid)];
        self.push_ws(&mut rhs);
        rhs.push(Symbol::Terminal(self.term.colon));
        self.push_ws(&mut rhs);
        rhs.push(Symbol::NonTerminal(val_rule));
        self.add_prod(pair_rule, rhs)?;
        Ok(pair_rule)
    }

    fn build_extra_pair_rule(&mut self, object: &ObjectSchema) -> Result<Option<RuleId>> {
        let has_live_pat = object
            .pattern_properties
            .values()
            .any(|&id| !self.is_never(id));
        let has_live_add = !self.is_never(object.additional_properties);
        if !has_live_pat && !has_live_add {
            return Ok(None);
        }

        // Build union of all explicit `properties` keys (including `Never` ones) as raw UTF-8 DFAs.
        let mut raw_props_union: Option<ByteDfa> = None;
        for key in object.properties.keys().chain(
            object
                .required
                .iter()
                .filter(|k| !object.properties.contains_key(*k)),
        ) {
            let rem = self.remaining_limits();
            let lit = ByteDfa::from_literal(key.as_bytes(), rem)
                .map_err(|err| normalize_fuel_err(err, self.limits.max_compile_fuel))?;
            self.consume_fuel(lit.state_count())?;
            raw_props_union = Some(self.union_opt_dfa(raw_props_union, lit)?);
        }

        // Compile all `patternProperties` up front so `Never`-typed patterns are excluded from
        // every live pattern and pairwise overlap between distinct live patterns is checked.
        let mut raw_pats_union: Option<ByteDfa> = None;
        let mut raw_never_pats_union: Option<ByteDfa> = None;
        let mut live_pats: Vec<(&str, ByteDfa, SchemaNodeId)> = Vec::new();

        for (pat, &val_id) in &object.pattern_properties {
            let rem = self.remaining_limits();
            let raw_pat = compile_unanchored_pattern_dfa(pat, rem)
                .map_err(|err| normalize_fuel_err(err, self.limits.max_compile_fuel))?;
            self.consume_fuel(raw_pat.state_count())?;

            if has_live_add {
                raw_pats_union = Some(self.union_opt_dfa(raw_pats_union, raw_pat.clone())?);
            }

            if self.is_never(val_id) {
                raw_never_pats_union = Some(self.union_opt_dfa(raw_never_pats_union, raw_pat)?);
            } else {
                live_pats.push((pat.as_str(), raw_pat, val_id));
            }
        }

        let pat_excluded = match (&raw_props_union, raw_never_pats_union) {
            (Some(props), Some(never_pats)) => {
                let rem = self.remaining_limits();
                let u = props
                    .union(&never_pats, rem)
                    .map_err(|err| normalize_fuel_err(err, self.limits.max_compile_fuel))?;
                self.consume_fuel(u.state_count())?;
                Some(u)
            }
            (Some(props), None) => Some(props.clone()),
            (None, Some(never_pats)) => Some(never_pats),
            (None, None) => None,
        };

        let mut filtered_live: Vec<(&str, ByteDfa, SchemaNodeId)> =
            Vec::with_capacity(live_pats.len());
        for (pat, raw_pat, val_id) in live_pats {
            let key_raw = match &pat_excluded {
                Some(excluded) => {
                    let rem = self.remaining_limits();
                    let diff = raw_pat
                        .difference(excluded, rem)
                        .map_err(|err| normalize_fuel_err(err, self.limits.max_compile_fuel))?;
                    self.consume_fuel(diff.state_count())?;
                    diff
                }
                None => raw_pat,
            };
            if !key_raw.is_empty() {
                filtered_live.push((pat, key_raw, val_id));
            }
        }

        // Verify pairwise disjointness among live `patternProperties` with distinct value schemas
        // so overlapping keys are never over-approximated as a union instead of an intersection.
        for i in 0..filtered_live.len() {
            for j in (i + 1)..filtered_live.len() {
                let (pat_i, dfa_i, val_i) = &filtered_live[i];
                let (pat_j, dfa_j, val_j) = &filtered_live[j];
                if val_i == val_j {
                    continue;
                }
                let rem = self.remaining_limits();
                let inter = dfa_i
                    .intersect(dfa_j, rem)
                    .map_err(|err| normalize_fuel_err(err, self.limits.max_compile_fuel))?;
                self.consume_fuel(inter.state_count())?;
                if !inter.is_empty() {
                    return Err(Error::invalid_schema(format!(
                        "overlapping `patternProperties` (`{pat_i}` and `{pat_j}`) with \
                         distinct value schemas cannot be lowered soundly"
                    )));
                }
            }
        }

        let mut extra_rule: Option<RuleId> = None;
        for (_pat, key_raw, val_id) in filtered_live {
            let rem = self.remaining_limits();
            let key_json = key_raw
                .lift_to_json_string(rem)
                .map_err(|err| normalize_fuel_err(err, self.limits.max_compile_fuel))?;
            let key_tid = self.add_dfa(key_json)?;
            let val_rule = self.ensure_node_rule(val_id)?;

            let target = match extra_rule {
                Some(r) => r,
                None => {
                    let r = self.fresh_rule("extra_pair")?;
                    extra_rule = Some(r);
                    r
                }
            };
            let mut rhs = vec![Symbol::Terminal(key_tid)];
            self.push_ws(&mut rhs);
            rhs.push(Symbol::Terminal(self.term.colon));
            self.push_ws(&mut rhs);
            rhs.push(Symbol::NonTerminal(val_rule));
            self.add_prod(target, rhs)?;
        }

        if has_live_add {
            let key_tid = if raw_props_union.is_none() && raw_pats_union.is_none() {
                Some(self.any_string_terminal()?)
            } else {
                let excluded = match (raw_props_union, raw_pats_union) {
                    (Some(a), Some(b)) => {
                        let rem = self.remaining_limits();
                        let u = a
                            .union(&b, rem)
                            .map_err(|err| normalize_fuel_err(err, self.limits.max_compile_fuel))?;
                        self.consume_fuel(u.state_count())?;
                        u
                    }
                    (Some(a), None) | (None, Some(a)) => a,
                    (None, None) => ByteDfa::empty(),
                };
                let rem = self.remaining_limits();
                let all_utf8 = ByteDfa::compile("(.|\\n)*", RegexOptions::new(), rem)
                    .map_err(|err| normalize_fuel_err(err, self.limits.max_compile_fuel))?;
                let rem = self.remaining_limits();
                let key_raw = all_utf8
                    .difference(&excluded, rem)
                    .map_err(|err| normalize_fuel_err(err, self.limits.max_compile_fuel))?;
                self.consume_fuel(key_raw.state_count())?;
                if key_raw.is_empty() {
                    None
                } else {
                    let rem = self.remaining_limits();
                    let key_json = key_raw
                        .lift_to_json_string(rem)
                        .map_err(|err| normalize_fuel_err(err, self.limits.max_compile_fuel))?;
                    Some(self.add_dfa(key_json)?)
                }
            };

            if let Some(tid) = key_tid {
                let val_rule = self.ensure_node_rule(object.additional_properties)?;
                let target = match extra_rule {
                    Some(r) => r,
                    None => {
                        let r = self.fresh_rule("extra_pair")?;
                        extra_rule = Some(r);
                        r
                    }
                };
                let mut rhs = vec![Symbol::Terminal(tid)];
                self.push_ws(&mut rhs);
                rhs.push(Symbol::Terminal(self.term.colon));
                self.push_ws(&mut rhs);
                rhs.push(Symbol::NonTerminal(val_rule));
                self.add_prod(target, rhs)?;
            }
        }

        Ok(extra_rule)
    }

    fn union_opt_dfa(&mut self, acc: Option<ByteDfa>, next: ByteDfa) -> Result<ByteDfa> {
        match acc {
            None => Ok(next),
            Some(prev) => {
                let rem = self.remaining_limits();
                let u = prev
                    .union(&next, rem)
                    .map_err(|err| normalize_fuel_err(err, self.limits.max_compile_fuel))?;
                self.consume_fuel(u.state_count())?;
                Ok(u)
            }
        }
    }

    /// Builds `(tail_first, tail_after)` rules emitting between `rem_min` and `rem_max` copies of
    /// `extra_pair`.
    fn build_extra_tail(
        &mut self,
        extra_pair: Option<RuleId>,
        rem_min: usize,
        rem_max: Option<usize>,
    ) -> Result<(RuleId, RuleId)> {
        let Some(ep) = extra_pair else {
            let f_rule = self.fresh_rule("tail_f")?;
            let a_rule = self.fresh_rule("tail_a")?;
            if rem_min == 0 {
                self.add_prod(f_rule, [])?;
                self.add_prod(a_rule, [])?;
            }
            return Ok((f_rule, a_rule));
        };

        match rem_max {
            Some(hi) => {
                if hi < rem_min {
                    return Ok((self.fresh_rule("tail_f")?, self.fresh_rule("tail_a")?));
                }
                if hi == 0 {
                    let f_rule = self.fresh_rule("tail_f")?;
                    let a_rule = self.fresh_rule("tail_a")?;
                    self.add_prod(f_rule, [])?;
                    self.add_prod(a_rule, [])?;
                    return Ok((f_rule, a_rule));
                }

                self.consume_fuel(hi)?;
                let mut step_after: Vec<RuleId> = Vec::with_capacity(hi + 1);
                for _ in 0..=hi {
                    step_after.push(self.fresh_rule("ex_a")?);
                }
                self.add_prod(step_after[hi], [])?;
                for k in (0..hi).rev() {
                    if k >= rem_min {
                        self.add_prod(step_after[k], [])?;
                    }
                    let mut rhs = Vec::new();
                    self.push_ws(&mut rhs);
                    rhs.push(Symbol::Terminal(self.term.comma));
                    self.push_ws(&mut rhs);
                    rhs.push(Symbol::NonTerminal(ep));
                    rhs.push(Symbol::NonTerminal(step_after[k + 1]));
                    self.add_prod(step_after[k], rhs)?;
                }

                let f_rule = self.fresh_rule("tail_f")?;
                if rem_min == 0 {
                    self.add_prod(f_rule, [])?;
                }
                self.add_prod(
                    f_rule,
                    [Symbol::NonTerminal(ep), Symbol::NonTerminal(step_after[1])],
                )?;
                Ok((f_rule, step_after[0]))
            }
            None => {
                let ep_star = self.fresh_rule("ex_star")?;
                self.add_prod(ep_star, [])?;
                let mut star_rec = Vec::new();
                self.push_ws(&mut star_rec);
                star_rec.push(Symbol::Terminal(self.term.comma));
                self.push_ws(&mut star_rec);
                star_rec.push(Symbol::NonTerminal(ep));
                star_rec.push(Symbol::NonTerminal(ep_star));
                self.add_prod(ep_star, star_rec)?;

                if rem_min == 0 {
                    let f_rule = self.fresh_rule("tail_f")?;
                    self.add_prod(f_rule, [])?;
                    self.add_prod(
                        f_rule,
                        [Symbol::NonTerminal(ep), Symbol::NonTerminal(ep_star)],
                    )?;
                    return Ok((f_rule, ep_star));
                }

                self.consume_fuel(rem_min)?;
                let mut step_after: Vec<RuleId> = Vec::with_capacity(rem_min + 1);
                for _ in 0..rem_min {
                    step_after.push(self.fresh_rule("ex_req")?);
                }
                step_after.push(ep_star);

                for k in (0..rem_min).rev() {
                    let mut rhs = Vec::new();
                    self.push_ws(&mut rhs);
                    rhs.push(Symbol::Terminal(self.term.comma));
                    self.push_ws(&mut rhs);
                    rhs.push(Symbol::NonTerminal(ep));
                    rhs.push(Symbol::NonTerminal(step_after[k + 1]));
                    self.add_prod(step_after[k], rhs)?;
                }

                let f_rule = self.fresh_rule("tail_f")?;
                self.add_prod(
                    f_rule,
                    [Symbol::NonTerminal(ep), Symbol::NonTerminal(step_after[1])],
                )?;
                Ok((f_rule, step_after[0]))
            }
        }
    }
}
