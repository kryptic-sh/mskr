//! Boolean algebra, raw table construction, and JSON-string lifting for [`ByteDfa`].

use std::collections::HashMap;
use std::collections::VecDeque;

use crate::Error;
use crate::Limits;
use crate::Result;
use crate::regex::dfa::ByteDfa;
use crate::regex::dfa::DfaStateId;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ProductOp {
    Intersect,
    Union,
    Difference,
}

impl ProductOp {
    const fn combine_accepting(self, a: bool, b: bool) -> bool {
        match self {
            Self::Intersect => a && b,
            Self::Union => a || b,
            Self::Difference => a && !b,
        }
    }

    const fn is_dead_pair(self, a: u32, b: u32) -> bool {
        match self {
            Self::Intersect => a == 0 || b == 0,
            Self::Union => a == 0 && b == 0,
            Self::Difference => a == 0,
        }
    }
}

impl ByteDfa {
    /// Builds a canonical, co-accessible [`ByteDfa`] from a raw dense transition table.
    ///
    /// State `0` is reserved as the dead state. `transitions` must have length
    /// `state_count * 256`, indexed as `state * 256 + byte`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BudgetExceeded`] if `state_count` exceeds `limits.max_dfa_states` or
    /// table compaction exceeds `limits.max_compile_fuel`.
    pub(crate) fn from_raw_table(
        state_count: usize,
        start: u32,
        accepting: &[bool],
        transitions: &[u32],
        limits: Limits,
    ) -> Result<Self> {
        if state_count > limits.max_dfa_states || u32::try_from(state_count).is_err() {
            return Err(Error::budget_exceeded(
                "max_dfa_states",
                limits.max_dfa_states,
            ));
        }
        debug_assert_eq!(accepting.len(), state_count);
        debug_assert_eq!(transitions.len(), state_count * 256);

        if state_count <= 1 || start == 0 || (start as usize) >= state_count {
            return Ok(Self::empty());
        }

        let mut fuel_used = 0usize;
        let consume_fuel = |fuel_used: &mut usize, units: usize| -> Result<()> {
            *fuel_used = fuel_used.saturating_add(units);
            if *fuel_used > limits.max_compile_fuel {
                return Err(Error::budget_exceeded(
                    "max_compile_fuel",
                    limits.max_compile_fuel,
                ));
            }
            Ok(())
        };

        // 1. Reachability from `start`.
        let mut reachable = vec![false; state_count];
        let mut queue = VecDeque::new();
        reachable[start as usize] = true;
        queue.push_back(start);
        while let Some(s) = queue.pop_front() {
            consume_fuel(&mut fuel_used, 256)?;
            let row = &transitions[s as usize * 256..(s as usize + 1) * 256];
            for &dst in row {
                let d = dst as usize;
                if d != 0 && d < state_count && !reachable[d] {
                    reachable[d] = true;
                    queue.push_back(dst);
                }
            }
        }

        // 2. Co-accessibility (reverse reachability from accepting states).
        let mut reverse_edges: Vec<Vec<u32>> = vec![Vec::new(); state_count];
        for src in 1..state_count {
            if !reachable[src] {
                continue;
            }
            consume_fuel(&mut fuel_used, 256)?;
            let row = &transitions[src * 256..(src + 1) * 256];
            for &dst in row {
                let d = dst as usize;
                if d != 0 && d < state_count && reachable[d] {
                    reverse_edges[d].push(src as u32);
                }
            }
        }

        let mut live = vec![false; state_count];
        let mut rev_queue = VecDeque::new();
        for (id, &is_acc) in accepting.iter().enumerate() {
            if id != 0 && reachable[id] && is_acc {
                live[id] = true;
                rev_queue.push_back(id as u32);
            }
        }
        while let Some(node) = rev_queue.pop_front() {
            consume_fuel(&mut fuel_used, reverse_edges[node as usize].len().max(1))?;
            for &pred in &reverse_edges[node as usize] {
                if !live[pred as usize] {
                    live[pred as usize] = true;
                    rev_queue.push_back(pred);
                }
            }
        }

        if !live[start as usize] {
            return Ok(Self::empty());
        }

        // 3. Compact live states.
        let mut remap = vec![DfaStateId::DEAD; state_count];
        let mut compact_count = 1usize;
        for id in 1..state_count {
            if live[id] {
                remap[id] = DfaStateId(compact_count as u32);
                compact_count += 1;
            }
        }

        // 4. Compress byte equivalence classes across live states.
        let mut byte_classes = [0u8; 256];
        let mut class_rep: Vec<u8> = Vec::new();
        let mut class_size: Vec<u16> = Vec::new();
        let mut col_map: HashMap<Vec<u32>, u8> = HashMap::new();
        let mut col_buf = Vec::with_capacity(compact_count);

        for b in 0..256usize {
            consume_fuel(&mut fuel_used, compact_count)?;
            col_buf.clear();
            for old_id in 1..state_count {
                if live[old_id] {
                    let old_dst = transitions[old_id * 256 + b] as usize;
                    let mapped = if old_dst < state_count {
                        remap[old_dst].as_u32()
                    } else {
                        0
                    };
                    col_buf.push(mapped);
                }
            }
            if let Some(&cls) = col_map.get(&col_buf) {
                byte_classes[b] = cls;
                class_size[usize::from(cls)] += 1;
            } else {
                let cls = class_rep.len() as u8;
                byte_classes[b] = cls;
                class_rep.push(b as u8);
                class_size.push(1);
                col_map.insert(col_buf.clone(), cls);
            }
        }

        let num_classes = class_rep.len();
        let mut compact_transitions = vec![DfaStateId::DEAD; compact_count * num_classes];
        let mut compact_accepting = vec![false; compact_count];

        for old_id in 1..state_count {
            let new_id = remap[old_id];
            if new_id.is_dead() {
                continue;
            }
            compact_accepting[new_id.as_u32() as usize] = accepting[old_id];
            let new_row = &mut compact_transitions[new_id.as_u32() as usize * num_classes
                ..(new_id.as_u32() as usize + 1) * num_classes];
            for (cls_idx, &rep) in class_rep.iter().enumerate() {
                let old_dst = transitions[old_id * 256 + usize::from(rep)] as usize;
                new_row[cls_idx] = if old_dst < state_count {
                    remap[old_dst]
                } else {
                    DfaStateId::DEAD
                };
            }
        }

        Ok(Self {
            byte_classes,
            class_rep,
            class_size,
            num_classes,
            transitions: compact_transitions,
            accepting: compact_accepting,
            start: remap[start as usize],
            state_count: compact_count,
        })
    }

    /// Computes the exact language intersection `L(self) ∩ L(other)` via product construction.
    ///
    /// Enforces `limits.max_dfa_states` and `limits.max_compile_fuel`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BudgetExceeded`] if the product automaton exceeds `limits.max_dfa_states`
    /// or `limits.max_compile_fuel`.
    pub fn intersect(&self, other: &Self, limits: Limits) -> Result<Self> {
        if self.is_empty() || other.is_empty() {
            return Ok(Self::empty());
        }
        self.product(other, ProductOp::Intersect, limits)
    }

    /// Computes the exact language union `L(self) ∪ L(other)` via product construction.
    ///
    /// Enforces `limits.max_dfa_states` and `limits.max_compile_fuel`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BudgetExceeded`] if the product automaton exceeds `limits.max_dfa_states`
    /// or `limits.max_compile_fuel`.
    pub fn union(&self, other: &Self, limits: Limits) -> Result<Self> {
        if self.is_empty() {
            return Ok(other.clone());
        }
        if other.is_empty() {
            return Ok(self.clone());
        }
        self.product(other, ProductOp::Union, limits)
    }

    /// Computes the exact language difference `L(self) \ L(other)` via product construction.
    ///
    /// Enforces `limits.max_dfa_states` and `limits.max_compile_fuel`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BudgetExceeded`] if the product automaton exceeds `limits.max_dfa_states`
    /// or `limits.max_compile_fuel`.
    pub fn difference(&self, other: &Self, limits: Limits) -> Result<Self> {
        if self.is_empty() {
            return Ok(Self::empty());
        }
        if other.is_empty() {
            return Ok(self.clone());
        }
        self.product(other, ProductOp::Difference, limits)
    }

    fn product(&self, other: &Self, op: ProductOp, limits: Limits) -> Result<Self> {
        // Build refined byte classes over pairs `(self_class, other_class)`.
        let mut pair_to_class: HashMap<(u8, u8), u8> = HashMap::new();
        let mut byte_classes = [0u8; 256];
        let mut class_rep = Vec::new();
        let mut class_size = Vec::new();
        for b in 0..256usize {
            let key = (self.byte_classes[b], other.byte_classes[b]);
            let cls = if let Some(&existing) = pair_to_class.get(&key) {
                class_size[usize::from(existing)] += 1;
                existing
            } else {
                let idx = class_rep.len() as u8;
                pair_to_class.insert(key, idx);
                class_rep.push(b as u8);
                class_size.push(1);
                idx
            };
            byte_classes[b] = cls;
        }
        let num_classes = class_rep.len();

        let mut pair_map: HashMap<(u32, u32), u32> = HashMap::new();
        let mut pairs: Vec<(u32, u32)> = vec![(0, 0)];
        let mut raw_accepting: Vec<bool> = vec![false];
        let mut raw_transitions: Vec<u32> = vec![0; num_classes];
        pair_map.insert((0, 0), 0);

        let start_pair = (self.start.as_u32(), other.start.as_u32());
        if limits.max_dfa_states < 2 {
            return Err(Error::budget_exceeded(
                "max_dfa_states",
                limits.max_dfa_states,
            ));
        }
        let start_acc = op.combine_accepting(
            self.is_accepting(self.start),
            other.is_accepting(other.start),
        );
        pairs.push(start_pair);
        raw_accepting.push(start_acc);
        raw_transitions.resize(2 * num_classes, 0);
        pair_map.insert(start_pair, 1);

        let mut queue = VecDeque::new();
        queue.push_back(1u32);
        let mut fuel_used = 0usize;

        while let Some(state_id) = queue.pop_front() {
            fuel_used = fuel_used.saturating_add(num_classes);
            if fuel_used > limits.max_compile_fuel {
                return Err(Error::budget_exceeded(
                    "max_compile_fuel",
                    limits.max_compile_fuel,
                ));
            }

            let (s_a, s_b) = pairs[state_id as usize];
            for (cls_idx, &rep) in class_rep.iter().enumerate() {
                let n_a = self.step(DfaStateId(s_a), rep).as_u32();
                let n_b = other.step(DfaStateId(s_b), rep).as_u32();

                let is_dead_pair = op.is_dead_pair(n_a, n_b);

                let target = if is_dead_pair {
                    0u32
                } else if let Some(&existing) = pair_map.get(&(n_a, n_b)) {
                    existing
                } else {
                    let new_id = pairs.len();
                    if new_id >= limits.max_dfa_states {
                        return Err(Error::budget_exceeded(
                            "max_dfa_states",
                            limits.max_dfa_states,
                        ));
                    }
                    let new_id_u32 = u32::try_from(new_id).map_err(|_| {
                        Error::budget_exceeded("max_dfa_states", limits.max_dfa_states)
                    })?;
                    let acc = op.combine_accepting(
                        self.is_accepting(DfaStateId(n_a)),
                        other.is_accepting(DfaStateId(n_b)),
                    );
                    pairs.push((n_a, n_b));
                    raw_accepting.push(acc);
                    raw_transitions.resize((new_id + 1) * num_classes, 0);
                    pair_map.insert((n_a, n_b), new_id_u32);
                    queue.push_back(new_id_u32);
                    new_id_u32
                };

                raw_transitions[state_id as usize * num_classes + cls_idx] = target;
            }
        }

        // Co-accessibility pruning.
        let raw_count = pairs.len();
        let mut reverse_edges: Vec<Vec<u32>> = vec![Vec::new(); raw_count];
        for src in 1..raw_count {
            let row = &raw_transitions[src * num_classes..(src + 1) * num_classes];
            for &dst in row {
                if dst != 0 {
                    reverse_edges[dst as usize].push(src as u32);
                }
            }
        }

        let mut live = vec![false; raw_count];
        let mut rev_queue = VecDeque::new();
        for (id, &is_acc) in raw_accepting.iter().enumerate() {
            if is_acc {
                live[id] = true;
                rev_queue.push_back(id as u32);
            }
        }
        while let Some(node) = rev_queue.pop_front() {
            for &pred in &reverse_edges[node as usize] {
                if !live[pred as usize] {
                    live[pred as usize] = true;
                    rev_queue.push_back(pred);
                }
            }
        }

        if !live[1] {
            return Ok(Self::empty());
        }

        let mut remap = vec![DfaStateId::DEAD; raw_count];
        let mut compact_count = 1usize;
        for id in 1..raw_count {
            if live[id] {
                remap[id] = DfaStateId(compact_count as u32);
                compact_count += 1;
            }
        }

        let mut transitions = vec![DfaStateId::DEAD; compact_count * num_classes];
        let mut accepting = vec![false; compact_count];
        for old_id in 1..raw_count {
            let new_id = remap[old_id];
            if new_id.is_dead() {
                continue;
            }
            accepting[new_id.as_u32() as usize] = raw_accepting[old_id];
            let old_row = &raw_transitions[old_id * num_classes..(old_id + 1) * num_classes];
            let new_row = &mut transitions[new_id.as_u32() as usize * num_classes
                ..(new_id.as_u32() as usize + 1) * num_classes];
            for (dst_slot, &old_dst) in new_row.iter_mut().zip(old_row.iter()) {
                *dst_slot = remap[old_dst as usize];
            }
        }

        Ok(Self {
            byte_classes,
            class_rep,
            class_size,
            num_classes,
            transitions,
            accepting,
            start: remap[1],
            state_count: compact_count,
        })
    }

    /// Lifts a DFA over raw UTF-8 string content into a DFA over RFC 8259 JSON-quoted strings
    /// `"..."` where `"`, `\`, and control bytes `0x00..=0x1F` are canonically escaped.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BudgetExceeded`] if the lifted DFA exceeds `limits.max_dfa_states` or
    /// `limits.max_compile_fuel`.
    pub(crate) fn lift_to_json_string(&self, limits: Limits) -> Result<Self> {
        if self.is_empty() {
            return Ok(Self::empty());
        }

        // State 0: DEAD
        // State 1: outer start (expects opening '"', goes to mapped self.start)
        // State 2: final accept (after closing '"')
        // States 3..3 + (self.state_count - 1): mapped inner states `1..self.state_count`
        let base_inner = 3usize;
        let inner_count = self.state_count - 1;
        let mut num_states = base_inner + inner_count;
        if num_states > limits.max_dfa_states {
            return Err(Error::budget_exceeded(
                "max_dfa_states",
                limits.max_dfa_states,
            ));
        }
        let mut accepting = vec![false; num_states];
        accepting[2] = true;
        let mut transitions = vec![0u32; num_states * 256];

        let map_inner = |s: DfaStateId| -> u32 {
            debug_assert!(!s.is_dead());
            (base_inner + (s.as_u32() as usize - 1)) as u32
        };

        // Opening quote.
        transitions[256 + usize::from(b'"')] = map_inner(self.start);

        let mut fuel_used = 0usize;
        let alloc_state = |num_states: &mut usize,
                           accepting: &mut Vec<bool>,
                           transitions: &mut Vec<u32>,
                           fuel_used: &mut usize|
         -> Result<u32> {
            *fuel_used = fuel_used.saturating_add(1);
            if *fuel_used > limits.max_compile_fuel {
                return Err(Error::budget_exceeded(
                    "max_compile_fuel",
                    limits.max_compile_fuel,
                ));
            }
            if *num_states >= limits.max_dfa_states {
                return Err(Error::budget_exceeded(
                    "max_dfa_states",
                    limits.max_dfa_states,
                ));
            }
            let id = u32::try_from(*num_states)
                .map_err(|_| Error::budget_exceeded("max_dfa_states", limits.max_dfa_states))?;
            *num_states += 1;
            accepting.push(false);
            transitions.resize(*num_states * 256, 0);
            Ok(id)
        };

        for old_s in 1..self.state_count {
            let src_id = DfaStateId(old_s as u32);
            let mapped_src = map_inner(src_id) as usize;
            fuel_used = fuel_used.saturating_add(1);
            if fuel_used > limits.max_compile_fuel {
                return Err(Error::budget_exceeded(
                    "max_compile_fuel",
                    limits.max_compile_fuel,
                ));
            }

            if self.is_accepting(src_id) {
                transitions[mapped_src * 256 + usize::from(b'"')] = 2;
            }

            // Copy non-escaped printable and UTF-8 continuation/lead bytes (`>= 0x20`, not `"` or `\`).
            for b in 0x20u8..=0xFF {
                if b == b'"' || b == b'\\' {
                    continue;
                }
                let dst = self.step(src_id, b);
                if !dst.is_dead() {
                    transitions[mapped_src * 256 + usize::from(b)] = map_inner(dst);
                }
            }

            // Check if any escaped bytes (`"`, `\`, or `0x00..=0x1F`) are live from `src_id`.
            let mut has_escape =
                !self.step(src_id, b'"').is_dead() || !self.step(src_id, b'\\').is_dead();
            if !has_escape {
                for b in 0x00u8..0x20 {
                    if !self.step(src_id, b).is_dead() {
                        has_escape = true;
                        break;
                    }
                }
            }

            if !has_escape {
                continue;
            }

            let esc_state = alloc_state(
                &mut num_states,
                &mut accepting,
                &mut transitions,
                &mut fuel_used,
            )?;
            transitions[mapped_src * 256 + usize::from(b'\\')] = esc_state;

            let simple_escapes: [(u8, u8); 7] = [
                (b'"', b'"'),
                (b'\\', b'\\'),
                (0x08, b'b'),
                (0x0C, b'f'),
                (b'\n', b'n'),
                (b'\r', b'r'),
                (b'\t', b't'),
            ];
            for (raw_b, esc_ch) in simple_escapes {
                let dst = self.step(src_id, raw_b);
                if !dst.is_dead() {
                    transitions[esc_state as usize * 256 + usize::from(esc_ch)] = map_inner(dst);
                }
            }

            // Control bytes `0x00..=0x1F` via `\u00XX` (accepting both lowercase and uppercase hex).
            let mut u_state: Option<u32> = None;
            let mut z1_state: Option<u32> = None;
            let mut z2_state: Option<u32> = None;
            let mut hi_states: [Option<u32>; 2] = [None; 2];

            for b in 0x00u8..0x20 {
                let dst = self.step(src_id, b);
                if dst.is_dead() {
                    continue;
                }
                let mapped_dst = map_inner(dst);
                let hi_nibble = usize::from(b >> 4);
                let lo_nibble = b & 0x0F;

                let u_id = match u_state {
                    Some(id) => id,
                    None => {
                        let id = alloc_state(
                            &mut num_states,
                            &mut accepting,
                            &mut transitions,
                            &mut fuel_used,
                        )?;
                        transitions[esc_state as usize * 256 + usize::from(b'u')] = id;
                        u_state = Some(id);
                        id
                    }
                };
                let z1_id = match z1_state {
                    Some(id) => id,
                    None => {
                        let id = alloc_state(
                            &mut num_states,
                            &mut accepting,
                            &mut transitions,
                            &mut fuel_used,
                        )?;
                        transitions[u_id as usize * 256 + usize::from(b'0')] = id;
                        z1_state = Some(id);
                        id
                    }
                };
                let z2_id = match z2_state {
                    Some(id) => id,
                    None => {
                        let id = alloc_state(
                            &mut num_states,
                            &mut accepting,
                            &mut transitions,
                            &mut fuel_used,
                        )?;
                        transitions[z1_id as usize * 256 + usize::from(b'0')] = id;
                        z2_state = Some(id);
                        id
                    }
                };
                let hi_id = match hi_states[hi_nibble] {
                    Some(id) => id,
                    None => {
                        let id = alloc_state(
                            &mut num_states,
                            &mut accepting,
                            &mut transitions,
                            &mut fuel_used,
                        )?;
                        let hi_ch = b'0' + (hi_nibble as u8);
                        transitions[z2_id as usize * 256 + usize::from(hi_ch)] = id;
                        hi_states[hi_nibble] = Some(id);
                        id
                    }
                };

                if lo_nibble < 10 {
                    transitions[hi_id as usize * 256 + usize::from(b'0' + lo_nibble)] = mapped_dst;
                } else {
                    let offset = lo_nibble - 10;
                    transitions[hi_id as usize * 256 + usize::from(b'a' + offset)] = mapped_dst;
                    transitions[hi_id as usize * 256 + usize::from(b'A' + offset)] = mapped_dst;
                }
            }
        }

        Self::from_raw_table(num_states, 1, &accepting, &transitions, limits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::regex::RegexOptions;

    #[test]
    fn dfa_intersect_and_union_match_exact_languages() {
        let limits = Limits::new();
        let a = ByteDfa::compile("[a-z]{3}", RegexOptions::new(), limits).unwrap();
        let b = ByteDfa::compile("a[a-z]*c", RegexOptions::new(), limits).unwrap();

        let inter = a.intersect(&b, limits).unwrap();
        assert!(inter.is_match(b"abc"));
        assert!(inter.is_match(b"azc"));
        assert!(!inter.is_match(b"ab"));
        assert!(!inter.is_match(b"abcd"));
        assert!(!inter.is_match(b"bbc"));

        let uni = a.union(&b, limits).unwrap();
        assert!(uni.is_match(b"xyz"));
        assert!(uni.is_match(b"ac"));
        assert!(uni.is_match(b"abbbbc"));
        assert!(!uni.is_match(b"xy"));
        assert!(!uni.is_match(b"123"));
    }

    #[test]
    fn disjoint_dfa_intersection_is_empty() {
        let limits = Limits::new();
        let a = ByteDfa::compile("[0-9]+", RegexOptions::new(), limits).unwrap();
        let b = ByteDfa::compile("[a-z]+", RegexOptions::new(), limits).unwrap();
        let inter = a.intersect(&b, limits).unwrap();
        assert!(inter.is_empty());
        assert!(!inter.is_match(b""));
        assert!(!inter.is_match(b"1"));
        assert!(!inter.is_match(b"a"));
    }

    #[test]
    fn lift_to_json_string_escapes_quotes_and_control_bytes() {
        let limits = Limits::new();
        let inner = ByteDfa::compile("a\nb\"c\\\\d", RegexOptions::new(), limits).unwrap();
        assert!(inner.is_match(b"a\nb\"c\\d"));
        let json = inner.lift_to_json_string(limits).unwrap();
        assert!(json.is_match(br#""a\nb\"c\\d""#));
        assert!(json.is_match(br#""a\u000ab\"c\\d""#));
        assert!(json.is_match(br#""a\u000Ab\"c\\d""#));
        assert!(!json.is_match(b"\"a\nb\\\"c\\\\d\""));
        assert!(!json.is_match(br#"a\nb\"c\\d"#));
    }

    #[test]
    fn dfa_difference_subtracts_excluded_language_exactly() {
        let limits = Limits::new();
        let all = ByteDfa::compile("[a-z]+", RegexOptions::new(), limits).unwrap();
        let excluded = ByteDfa::compile("foo|bar", RegexOptions::new(), limits).unwrap();
        let diff = all.difference(&excluded, limits).unwrap();

        assert!(diff.is_match(b"baz"));
        assert!(diff.is_match(b"foobar"));
        assert!(diff.is_match(b"fo"));
        assert!(!diff.is_match(b"foo"));
        assert!(!diff.is_match(b"bar"));
        assert!(!diff.is_match(b"123"));

        // Subtracting a superset yields empty.
        let empty = excluded.difference(&all, limits).unwrap();
        assert!(empty.is_empty());
    }

    #[test]
    fn from_raw_table_enforces_compile_fuel_budget() {
        let mut transitions = vec![0u32; 3 * 256];
        transitions[256 + usize::from(b'a')] = 2;
        let accepting = [false, false, true];
        let tight = Limits::new().with_max_compile_fuel(100);
        assert!(matches!(
            ByteDfa::from_raw_table(3, 1, &accepting, &transitions, tight),
            Err(Error::BudgetExceeded {
                budget: "max_compile_fuel",
                limit: 100
            })
        ));
    }
}
