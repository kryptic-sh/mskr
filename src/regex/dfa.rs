//! Thompson NFA compiler and byte-level deterministic finite automaton (DFA).

use std::collections::HashMap;
use std::collections::VecDeque;

use crate::Error;
use crate::Limits;
use crate::Result;
use crate::regex::RegexOptions;
use crate::regex::parse::Ast;
use crate::regex::parse::AstId;
use crate::regex::parse::AstNode;
use crate::regex::parse::CharClass;
use crate::regex::parse::parse_regex;
use crate::regex::utf8::compile_char_class;

const UNPATCHED: u32 = u32::MAX;

/// Identifier of a state inside a [`ByteDfa`].
///
/// [`DfaStateId::DEAD`] (`0`) is reserved for the canonical dead (sink) state from which no
/// accepting state is reachable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DfaStateId(pub(super) u32);

impl DfaStateId {
    /// Canonical dead (non-co-accessible) sink state.
    pub const DEAD: Self = Self(0);

    /// Returns the raw numeric state identifier.
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self.0
    }

    /// Returns `true` if this state is [`Self::DEAD`].
    #[must_use]
    pub const fn is_dead(self) -> bool {
        self.0 == 0
    }
}

/// Classification of live outgoing byte transitions from a [`ByteDfa`] state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LiveBytes {
    /// No byte transitions to a non-dead state.
    None,
    /// Exactly one byte transitions to a non-dead state.
    Single(u8),
    /// Two or more distinct bytes transition to non-dead states.
    Multiple,
}

/// Immutable, `Send + Sync` byte-level DFA compiled from a regular expression.
///
/// Transitions operate directly on raw UTF-8 bytes (`u8`) using compressed byte equivalence
/// classes. Every non-dead state is guaranteed to be co-accessible (some byte suffix leads to an
/// accepting state), so dead-state pruning in trie masking is both sound and complete.
#[derive(Debug, Clone)]
pub struct ByteDfa {
    pub(super) byte_classes: [u8; 256],
    pub(super) class_rep: Vec<u8>,
    pub(super) class_size: Vec<u16>,
    pub(super) num_classes: usize,
    pub(super) transitions: Vec<DfaStateId>,
    pub(super) accepting: Vec<bool>,
    pub(super) start: DfaStateId,
    pub(super) state_count: usize,
}

impl ByteDfa {
    /// Compiles `pattern` into a byte-level [`ByteDfa`] enforcing `limits`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidRegex`] if `pattern` is malformed or uses unsupported syntax, or
    /// [`Error::BudgetExceeded`] if compilation exceeds `limits.max_compile_fuel` or
    /// `limits.max_dfa_states`.
    pub fn compile(pattern: &str, options: RegexOptions, limits: Limits) -> Result<Self> {
        let (ast, parse_fuel) = parse_regex(pattern, options, limits)?;
        let mut nfa_builder = NfaBuilder::new(limits, parse_fuel);
        let nfa = nfa_builder.build(&ast)?;
        determinize(&nfa, limits, nfa_builder.fuel_used)
    }

    /// Builds a minimal [`ByteDfa`] matching the exact byte sequence `bytes`.
    ///
    /// Works for empty byte slices (`b""`) and arbitrary raw bytes without regex parsing.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BudgetExceeded`] if `bytes.len() + 2` exceeds `limits.max_dfa_states` or
    /// `bytes.len()` exceeds `limits.max_compile_fuel`.
    pub fn from_literal(bytes: &[u8], limits: Limits) -> Result<Self> {
        let state_count = bytes.len().saturating_add(2);
        if state_count > limits.max_dfa_states || u32::try_from(state_count).is_err() {
            return Err(Error::budget_exceeded(
                "max_dfa_states",
                limits.max_dfa_states,
            ));
        }
        if bytes.len() > limits.max_compile_fuel {
            return Err(Error::budget_exceeded(
                "max_compile_fuel",
                limits.max_compile_fuel,
            ));
        }

        let mut present = [false; 256];
        for &b in bytes {
            present[usize::from(b)] = true;
        }

        let mut byte_classes = [0u8; 256];
        let mut class_rep = Vec::new();
        let mut class_size = Vec::new();

        // Class 0 is reserved for all bytes not appearing in `bytes` (if any).
        let mut other_count: u16 = 0;
        let mut other_rep: u8 = 0;
        let mut has_other = false;
        for (b, &is_present) in present.iter().enumerate() {
            if !is_present {
                if !has_other {
                    other_rep = b as u8;
                    has_other = true;
                }
                other_count += 1;
            }
        }
        if has_other {
            class_rep.push(other_rep);
            class_size.push(other_count);
        }

        for (b, &is_present) in present.iter().enumerate() {
            if is_present {
                let class_idx = class_rep.len() as u8;
                byte_classes[b] = class_idx;
                class_rep.push(b as u8);
                class_size.push(1);
            }
        }

        let num_classes = class_rep.len();
        let mut transitions = vec![DfaStateId::DEAD; state_count * num_classes];
        for (idx, &b) in bytes.iter().enumerate() {
            let src = idx + 1;
            let dst = DfaStateId((idx + 2) as u32);
            let class = usize::from(byte_classes[usize::from(b)]);
            transitions[src * num_classes + class] = dst;
        }

        let mut accepting = vec![false; state_count];
        accepting[bytes.len() + 1] = true;

        Ok(Self {
            byte_classes,
            class_rep,
            class_size,
            num_classes,
            transitions,
            accepting,
            start: DfaStateId(1),
            state_count,
        })
    }

    /// Builds a canonical empty [`ByteDfa`] that matches no byte strings.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            byte_classes: [0; 256],
            class_rep: vec![0],
            class_size: vec![256],
            num_classes: 1,
            transitions: vec![DfaStateId::DEAD],
            accepting: vec![false],
            start: DfaStateId::DEAD,
            state_count: 1,
        }
    }

    /// Returns `true` if this DFA matches no byte strings.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.start.is_dead()
    }

    /// Returns the initial state of this DFA.
    ///
    /// If the compiled regular expression matches no strings, this is [`DfaStateId::DEAD`].
    #[must_use]
    pub const fn start(&self) -> DfaStateId {
        self.start
    }

    /// Returns the total number of states in this DFA, including [`DfaStateId::DEAD`].
    #[must_use]
    pub const fn state_count(&self) -> usize {
        self.state_count
    }

    /// Returns `true` if `state` is dead (no byte suffix from `state` can reach an accepting
    /// state) or out of range.
    #[must_use]
    pub const fn is_dead(&self, state: DfaStateId) -> bool {
        state.0 == 0 || (state.0 as usize) >= self.state_count
    }

    /// Returns `true` if `state` is an accepting state.
    #[must_use]
    pub fn is_accepting(&self, state: DfaStateId) -> bool {
        self.accepting
            .get(state.0 as usize)
            .copied()
            .unwrap_or(false)
    }

    /// Advances `state` by a single byte `byte`, returning the next [`DfaStateId`].
    #[must_use]
    pub fn step(&self, state: DfaStateId, byte: u8) -> DfaStateId {
        let idx = state.0 as usize;
        if idx == 0 || idx >= self.state_count {
            return DfaStateId::DEAD;
        }
        let class = usize::from(self.byte_classes[usize::from(byte)]);
        self.transitions[idx * self.num_classes + class]
    }

    /// Advances `state` across all bytes in `bytes`, stopping early if [`DfaStateId::DEAD`] is
    /// reached.
    #[must_use]
    pub fn step_bytes(&self, mut state: DfaStateId, bytes: &[u8]) -> DfaStateId {
        for &byte in bytes {
            state = self.step(state, byte);
            if state.is_dead() {
                break;
            }
        }
        state
    }

    /// Returns `true` if `bytes` is matched in full by this DFA.
    #[must_use]
    pub fn is_match(&self, bytes: &[u8]) -> bool {
        self.is_accepting(self.step_bytes(self.start, bytes))
    }

    /// Classifies how many distinct bytes transition out of `state` to a non-dead state.
    #[must_use]
    pub fn live_bytes(&self, state: DfaStateId) -> LiveBytes {
        if self.is_dead(state) {
            return LiveBytes::None;
        }
        let base = state.0 as usize * self.num_classes;
        let row = &self.transitions[base..base + self.num_classes];
        let mut unique: Option<u8> = None;
        for (class_idx, &target) in row.iter().enumerate() {
            if target.is_dead() {
                continue;
            }
            if unique.is_some() || self.class_size[class_idx] != 1 {
                return LiveBytes::Multiple;
            }
            unique = Some(self.class_rep[class_idx]);
        }
        match unique {
            Some(byte) => LiveBytes::Single(byte),
            None => LiveBytes::None,
        }
    }

    /// Extracts up to `max_len` deterministically forced bytes starting from `state`.
    ///
    /// Stops as soon as `state` is dead, accepting (EOS is also allowed), has zero or multiple
    /// live outgoing bytes, or `max_len` bytes have been collected.
    #[must_use]
    pub fn forced_prefix(&self, mut state: DfaStateId, max_len: usize) -> Vec<u8> {
        let mut out = Vec::new();
        while out.len() < max_len {
            if self.is_dead(state) || self.is_accepting(state) {
                break;
            }
            let LiveBytes::Single(byte) = self.live_bytes(state) else {
                break;
            };
            out.push(byte);
            state = self.step(state, byte);
        }
        out
    }
}

#[derive(Debug, Clone, Copy)]
enum NfaState {
    Dead,
    Epsilon(u32),
    Split(u32, u32),
    ByteRange { start: u8, end: u8, next: u32 },
    Accept,
}

#[derive(Debug, Clone, Copy)]
struct Fragment {
    base: usize,
    end: usize,
    entry: u32,
    exit: Option<u32>,
}

struct Nfa {
    states: Vec<NfaState>,
    start: u32,
}

struct NfaBuilder {
    states: Vec<NfaState>,
    limits: Limits,
    fuel_used: usize,
}

impl NfaBuilder {
    fn new(limits: Limits, initial_fuel: usize) -> Self {
        Self {
            states: Vec::new(),
            limits,
            fuel_used: initial_fuel,
        }
    }

    fn consume_fuel(&mut self, units: usize) -> Result<()> {
        self.fuel_used = self.fuel_used.saturating_add(units);
        if self.fuel_used > self.limits.max_compile_fuel {
            return Err(Error::budget_exceeded(
                "max_compile_fuel",
                self.limits.max_compile_fuel,
            ));
        }
        Ok(())
    }

    fn push_state(&mut self, state: NfaState) -> Result<u32> {
        self.consume_fuel(1)?;
        let id = u32::try_from(self.states.len()).map_err(|_| {
            Error::budget_exceeded("max_compile_fuel", self.limits.max_compile_fuel)
        })?;
        self.states.push(state);
        Ok(id)
    }

    fn patch_exit(&mut self, exit: u32, target: u32) {
        self.states[exit as usize] = NfaState::Epsilon(target);
    }

    fn emit_empty(&mut self) -> Result<Fragment> {
        let base = self.states.len();
        let exit = self.push_state(NfaState::Epsilon(UNPATCHED))?;
        Ok(Fragment {
            base,
            end: self.states.len(),
            entry: exit,
            exit: Some(exit),
        })
    }

    fn emit_dead(&mut self) -> Result<Fragment> {
        let base = self.states.len();
        let entry = self.push_state(NfaState::Dead)?;
        Ok(Fragment {
            base,
            end: self.states.len(),
            entry,
            exit: None,
        })
    }

    fn emit_literal(&mut self, ch: char) -> Result<Fragment> {
        let mut buf = [0u8; 4];
        let bytes = ch.encode_utf8(&mut buf).as_bytes();
        let base = self.states.len();
        let entry = u32::try_from(base).map_err(|_| {
            Error::budget_exceeded("max_compile_fuel", self.limits.max_compile_fuel)
        })?;
        for (i, &byte) in bytes.iter().enumerate() {
            let next = entry + i as u32 + 1;
            self.push_state(NfaState::ByteRange {
                start: byte,
                end: byte,
                next,
            })?;
        }
        let exit = self.push_state(NfaState::Epsilon(UNPATCHED))?;
        Ok(Fragment {
            base,
            end: self.states.len(),
            entry,
            exit: Some(exit),
        })
    }

    fn emit_class(&mut self, class: &CharClass) -> Result<Fragment> {
        if class.is_empty() {
            return self.emit_dead();
        }
        let seqs = compile_char_class(class);
        if seqs.is_empty() {
            return self.emit_dead();
        }
        let base = self.states.len();
        let exit = self.push_state(NfaState::Epsilon(UNPATCHED))?;
        let mut branch_entries = Vec::with_capacity(seqs.len());
        for seq in seqs {
            let ranges = seq.as_slice();
            let branch_start = u32::try_from(self.states.len()).map_err(|_| {
                Error::budget_exceeded("max_compile_fuel", self.limits.max_compile_fuel)
            })?;
            for (i, &range) in ranges.iter().enumerate() {
                let next = if i + 1 == ranges.len() {
                    exit
                } else {
                    branch_start + i as u32 + 1
                };
                self.push_state(NfaState::ByteRange {
                    start: range.start,
                    end: range.end,
                    next,
                })?;
            }
            branch_entries.push(branch_start);
        }
        let entry = self.chain_splits(&branch_entries)?;
        Ok(Fragment {
            base,
            end: self.states.len(),
            entry,
            exit: Some(exit),
        })
    }

    fn chain_splits(&mut self, entries: &[u32]) -> Result<u32> {
        debug_assert!(!entries.is_empty());
        let mut acc = entries[0];
        for &branch in &entries[1..] {
            acc = self.push_state(NfaState::Split(acc, branch))?;
        }
        Ok(acc)
    }

    fn clone_slice(
        &mut self,
        template: &[NfaState],
        template_base: usize,
        entry: u32,
        exit: u32,
    ) -> Result<Fragment> {
        self.consume_fuel(template.len())?;
        let new_base = self.states.len();
        let delta = u32::try_from(new_base - template_base).map_err(|_| {
            Error::budget_exceeded("max_compile_fuel", self.limits.max_compile_fuel)
        })?;
        let shift = |target: u32| -> u32 {
            if target == UNPATCHED {
                UNPATCHED
            } else {
                target + delta
            }
        };
        for &st in template {
            let cloned = match st {
                NfaState::Dead => NfaState::Dead,
                NfaState::Epsilon(t) => NfaState::Epsilon(shift(t)),
                NfaState::Split(a, b) => NfaState::Split(shift(a), shift(b)),
                NfaState::ByteRange { start, end, next } => NfaState::ByteRange {
                    start,
                    end,
                    next: shift(next),
                },
                NfaState::Accept => NfaState::Accept,
            };
            self.states.push(cloned);
        }
        Ok(Fragment {
            base: new_base,
            end: self.states.len(),
            entry: entry + delta,
            exit: Some(exit + delta),
        })
    }

    fn finish_concat(&mut self, children: &[Fragment]) -> Result<Fragment> {
        if children.is_empty() {
            return self.emit_empty();
        }
        let base = children[0].base;
        let end = children[children.len() - 1].end;
        let entry = children[0].entry;
        let mut cur_exit = children[0].exit;
        for child in &children[1..] {
            let Some(prev_exit) = cur_exit else {
                return Ok(Fragment {
                    base,
                    end,
                    entry,
                    exit: None,
                });
            };
            self.patch_exit(prev_exit, child.entry);
            cur_exit = child.exit;
        }
        Ok(Fragment {
            base,
            end,
            entry,
            exit: cur_exit,
        })
    }

    fn finish_alt(&mut self, children: &[Fragment]) -> Result<Fragment> {
        if children.is_empty() {
            return self.emit_empty();
        }
        let base = children[0].base;
        let mut live_entries = Vec::with_capacity(children.len());
        let mut live_exits = Vec::with_capacity(children.len());
        for child in children {
            if let Some(exit) = child.exit {
                live_entries.push(child.entry);
                live_exits.push(exit);
            }
        }
        if live_entries.is_empty() {
            return Ok(Fragment {
                base,
                end: self.states.len(),
                entry: children[0].entry,
                exit: None,
            });
        }
        let shared_exit = self.push_state(NfaState::Epsilon(UNPATCHED))?;
        for exit in live_exits {
            self.patch_exit(exit, shared_exit);
        }
        let entry = self.chain_splits(&live_entries)?;
        Ok(Fragment {
            base,
            end: self.states.len(),
            entry,
            exit: Some(shared_exit),
        })
    }

    fn finish_repeat(&mut self, frag: Fragment, min: u32, max: Option<u32>) -> Result<Fragment> {
        if min == 0 && max == Some(0) {
            self.states.truncate(frag.base);
            return self.emit_empty();
        }
        let Some(frag_exit) = frag.exit else {
            if min == 0 {
                self.states.truncate(frag.base);
                return self.emit_empty();
            }
            return Ok(frag);
        };

        if min == 0 && max == Some(1) {
            let new_exit = self.push_state(NfaState::Epsilon(UNPATCHED))?;
            let split = self.push_state(NfaState::Split(frag.entry, new_exit))?;
            self.patch_exit(frag_exit, new_exit);
            return Ok(Fragment {
                base: frag.base,
                end: self.states.len(),
                entry: split,
                exit: Some(new_exit),
            });
        }

        if min == 0 && max.is_none() {
            let new_exit = self.push_state(NfaState::Epsilon(UNPATCHED))?;
            let split = self.push_state(NfaState::Split(frag.entry, new_exit))?;
            self.patch_exit(frag_exit, split);
            return Ok(Fragment {
                base: frag.base,
                end: self.states.len(),
                entry: split,
                exit: Some(new_exit),
            });
        }

        if min == 1 && max.is_none() {
            let new_exit = self.push_state(NfaState::Epsilon(UNPATCHED))?;
            let split = self.push_state(NfaState::Split(frag.entry, new_exit))?;
            self.patch_exit(frag_exit, split);
            return Ok(Fragment {
                base: frag.base,
                end: self.states.len(),
                entry: frag.entry,
                exit: Some(new_exit),
            });
        }

        // Snapshot template before patching `frag_exit`.
        let template = self.states[frag.base..frag.end].to_vec();
        let template_base = frag.base;
        let template_entry = frag.entry;
        let template_exit = frag_exit;

        let mut overall_entry: Option<u32> = None;
        let mut cur_exit: Option<u32> = None;
        let mut last_copy_entry = frag.entry;

        if min >= 1 {
            overall_entry = Some(frag.entry);
            cur_exit = Some(frag_exit);
            for _ in 1..min {
                let copy =
                    self.clone_slice(&template, template_base, template_entry, template_exit)?;
                if let Some(prev_exit) = cur_exit {
                    self.patch_exit(prev_exit, copy.entry);
                }
                last_copy_entry = copy.entry;
                cur_exit = copy.exit;
            }
        }

        match max {
            None => {
                // `min >= 2` here (0 and 1 handled above): loop the last mandatory copy.
                let new_exit = self.push_state(NfaState::Epsilon(UNPATCHED))?;
                let split = self.push_state(NfaState::Split(last_copy_entry, new_exit))?;
                if let Some(prev_exit) = cur_exit {
                    self.patch_exit(prev_exit, split);
                }
                cur_exit = Some(new_exit);
            }
            Some(max_count) => {
                let optional_count = max_count - min;
                for i in 0..optional_count {
                    let copy = if min == 0 && i == 0 {
                        frag
                    } else {
                        self.clone_slice(&template, template_base, template_entry, template_exit)?
                    };
                    let copy_exit = copy.exit.unwrap_or(UNPATCHED);
                    let opt_exit = self.push_state(NfaState::Epsilon(UNPATCHED))?;
                    let split = self.push_state(NfaState::Split(copy.entry, opt_exit))?;
                    self.patch_exit(copy_exit, opt_exit);
                    if let Some(prev_exit) = cur_exit {
                        self.patch_exit(prev_exit, split);
                    } else {
                        overall_entry = Some(split);
                    }
                    cur_exit = Some(opt_exit);
                }
            }
        }

        Ok(Fragment {
            base: frag.base,
            end: self.states.len(),
            entry: overall_entry.unwrap_or(frag.entry),
            exit: cur_exit,
        })
    }

    fn build(&mut self, ast: &Ast) -> Result<Nfa> {
        enum Work {
            Visit(AstId),
            FinishConcat(usize),
            FinishAlt(usize),
            FinishRepeat { min: u32, max: Option<u32> },
        }

        let mut work = vec![Work::Visit(ast.root())];
        let mut frags: Vec<Fragment> = Vec::new();

        while let Some(task) = work.pop() {
            match task {
                Work::Visit(id) => match ast.node(id) {
                    AstNode::Empty => frags.push(self.emit_empty()?),
                    AstNode::Literal(ch) => frags.push(self.emit_literal(*ch)?),
                    AstNode::Class(class) => frags.push(self.emit_class(class)?),
                    AstNode::Concat(children) => {
                        work.push(Work::FinishConcat(children.len()));
                        for &child in children.iter().rev() {
                            work.push(Work::Visit(child));
                        }
                    }
                    AstNode::Alt(children) => {
                        work.push(Work::FinishAlt(children.len()));
                        for &child in children.iter().rev() {
                            work.push(Work::Visit(child));
                        }
                    }
                    AstNode::Repeat { expr, min, max } => {
                        work.push(Work::FinishRepeat {
                            min: *min,
                            max: *max,
                        });
                        work.push(Work::Visit(*expr));
                    }
                },
                Work::FinishConcat(count) => {
                    let start_idx = frags.len() - count;
                    let frag = self.finish_concat(&frags[start_idx..])?;
                    frags.truncate(start_idx);
                    frags.push(frag);
                }
                Work::FinishAlt(count) => {
                    let start_idx = frags.len() - count;
                    let frag = self.finish_alt(&frags[start_idx..])?;
                    frags.truncate(start_idx);
                    frags.push(frag);
                }
                Work::FinishRepeat { min, max } => {
                    let Some(frag) = frags.pop() else {
                        return Err(Error::invalid_regex("internal NFA stack underflow"));
                    };
                    let repeated = self.finish_repeat(frag, min, max)?;
                    frags.push(repeated);
                }
            }
        }

        let Some(root_frag) = frags.pop() else {
            return Err(Error::invalid_regex("empty NFA fragment stack"));
        };
        if let Some(exit) = root_frag.exit {
            self.states[exit as usize] = NfaState::Accept;
        }
        Ok(Nfa {
            states: std::mem::take(&mut self.states),
            start: root_frag.entry,
        })
    }
}

struct ByteClasses {
    byte_to_class: [u8; 256],
    class_rep: Vec<u8>,
    class_size: Vec<u16>,
}

fn compute_byte_classes(nfa: &Nfa) -> ByteClasses {
    let mut boundary = [false; 257];
    boundary[0] = true;
    for &state in &nfa.states {
        if let NfaState::ByteRange { start, end, .. } = state {
            boundary[usize::from(start)] = true;
            boundary[usize::from(end) + 1] = true;
        }
    }

    let mut byte_to_class = [0u8; 256];
    let mut class_rep = Vec::new();
    let mut class_size = Vec::new();
    let mut current_class: usize = 0;

    for b in 0..256usize {
        if b > 0 && boundary[b] {
            current_class += 1;
        }
        if class_rep.len() == current_class {
            class_rep.push(b as u8);
            class_size.push(0);
        }
        byte_to_class[b] = current_class as u8;
        class_size[current_class] += 1;
    }

    ByteClasses {
        byte_to_class,
        class_rep,
        class_size,
    }
}

struct ClosureScratch {
    visited: Vec<u32>,
    gen_id: u32,
    stack: Vec<u32>,
    active: Vec<u32>,
}

impl ClosureScratch {
    fn new(nfa_len: usize) -> Self {
        Self {
            visited: vec![0; nfa_len],
            gen_id: 0,
            stack: Vec::new(),
            active: Vec::new(),
        }
    }

    fn closure(&mut self, nfa: &Nfa, seeds: &[u32]) -> (Box<[u32]>, bool) {
        self.gen_id = self.gen_id.wrapping_add(1);
        if self.gen_id == 0 {
            self.visited.fill(0);
            self.gen_id = 1;
        }
        let gen_id = self.gen_id;
        self.stack.clear();
        self.active.clear();

        for &seed in seeds {
            if self.visited[seed as usize] != gen_id {
                self.visited[seed as usize] = gen_id;
                self.stack.push(seed);
            }
        }

        let mut is_accept = false;
        while let Some(id) = self.stack.pop() {
            match nfa.states[id as usize] {
                NfaState::Dead => {}
                NfaState::Epsilon(next) => {
                    if next != UNPATCHED && self.visited[next as usize] != gen_id {
                        self.visited[next as usize] = gen_id;
                        self.stack.push(next);
                    }
                }
                NfaState::Split(a, b) => {
                    if b != UNPATCHED && self.visited[b as usize] != gen_id {
                        self.visited[b as usize] = gen_id;
                        self.stack.push(b);
                    }
                    if a != UNPATCHED && self.visited[a as usize] != gen_id {
                        self.visited[a as usize] = gen_id;
                        self.stack.push(a);
                    }
                }
                NfaState::ByteRange { .. } => {
                    self.active.push(id);
                }
                NfaState::Accept => {
                    is_accept = true;
                }
            }
        }

        self.active.sort_unstable();
        (self.active.as_slice().into(), is_accept)
    }
}

fn determinize(nfa: &Nfa, limits: Limits, mut fuel_used: usize) -> Result<ByteDfa> {
    let classes = compute_byte_classes(nfa);
    let num_classes = classes.class_rep.len();
    let mut scratch = ClosureScratch::new(nfa.states.len());

    // State 0 is the canonical dead state (empty active set, not accepting).
    let mut state_sets: Vec<Box<[u32]>> = vec![Box::new([])];
    let mut raw_accepting: Vec<bool> = vec![false];
    let mut raw_transitions: Vec<u32> = vec![0; num_classes];
    let mut state_map: HashMap<(Box<[u32]>, bool), u32> = HashMap::new();
    state_map.insert((Box::new([]), false), 0);

    let (start_set, start_accept) = scratch.closure(nfa, &[nfa.start]);
    let raw_start = if start_set.is_empty() && !start_accept {
        0u32
    } else {
        if limits.max_dfa_states < 2 {
            return Err(Error::budget_exceeded(
                "max_dfa_states",
                limits.max_dfa_states,
            ));
        }
        state_sets.push(start_set.clone());
        raw_accepting.push(start_accept);
        raw_transitions.resize(2 * num_classes, 0);
        state_map.insert((start_set, start_accept), 1);
        1u32
    };

    let mut queue = VecDeque::new();
    if raw_start != 0 {
        queue.push_back(raw_start);
    }

    let mut next_seeds: Vec<u32> = Vec::new();
    while let Some(state_id) = queue.pop_front() {
        fuel_used = fuel_used.saturating_add(num_classes);
        if fuel_used > limits.max_compile_fuel {
            return Err(Error::budget_exceeded(
                "max_compile_fuel",
                limits.max_compile_fuel,
            ));
        }

        for class_idx in 0..num_classes {
            let rep = classes.class_rep[class_idx];
            next_seeds.clear();
            for &nfa_id in &state_sets[state_id as usize] {
                if let NfaState::ByteRange { start, end, next } = nfa.states[nfa_id as usize] {
                    if start <= rep && rep <= end {
                        next_seeds.push(next);
                    }
                }
            }

            let target = if next_seeds.is_empty() {
                0u32
            } else {
                let (next_set, next_accept) = scratch.closure(nfa, &next_seeds);
                if next_set.is_empty() && !next_accept {
                    0u32
                } else if let Some(&existing) = state_map.get(&(next_set.clone(), next_accept)) {
                    existing
                } else {
                    let new_id = state_sets.len();
                    if new_id >= limits.max_dfa_states {
                        return Err(Error::budget_exceeded(
                            "max_dfa_states",
                            limits.max_dfa_states,
                        ));
                    }
                    let new_id_u32 = u32::try_from(new_id).map_err(|_| {
                        Error::budget_exceeded("max_dfa_states", limits.max_dfa_states)
                    })?;
                    state_sets.push(next_set.clone());
                    raw_accepting.push(next_accept);
                    raw_transitions.resize((new_id + 1) * num_classes, 0);
                    state_map.insert((next_set, next_accept), new_id_u32);
                    queue.push_back(new_id_u32);
                    new_id_u32
                }
            };

            raw_transitions[state_id as usize * num_classes + class_idx] = target;
        }
    }

    // Co-accessibility pruning: collapse all states that cannot reach any accepting state to DEAD.
    let raw_count = state_sets.len();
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
        accepting[new_id.0 as usize] = raw_accepting[old_id];
        let old_row = &raw_transitions[old_id * num_classes..(old_id + 1) * num_classes];
        let new_row = &mut transitions
            [new_id.0 as usize * num_classes..(new_id.0 as usize + 1) * num_classes];
        for (dst_slot, &old_dst) in new_row.iter_mut().zip(old_row.iter()) {
            *dst_slot = remap[old_dst as usize];
        }
    }

    Ok(ByteDfa {
        byte_classes: classes.byte_to_class,
        class_rep: classes.class_rep,
        class_size: classes.class_size,
        num_classes,
        transitions,
        accepting,
        start: remap[raw_start as usize],
        state_count: compact_count,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn byte_dfa_is_send_sync() {
        assert_send_sync::<ByteDfa>();
    }

    #[test]
    fn ascii_literals_alternation_and_quantifiers_match_exactly() {
        let dfa = ByteDfa::compile(
            r"(?:foo|bar)[0-9]{2,4}\n?",
            RegexOptions::default(),
            Limits::default(),
        )
        .expect("should compile");

        assert!(dfa.is_match(b"foo01"));
        assert!(dfa.is_match(b"bar9999\n"));
        assert!(dfa.is_match(b"foo123"));
        assert!(!dfa.is_match(b"foo1"));
        assert!(!dfa.is_match(b"foo12345"));
        assert!(!dfa.is_match(b"baz12"));
        assert!(!dfa.is_match(b""));
    }

    #[test]
    fn escapes_and_shorthands_match_expected_bytes() {
        let dfa = ByteDfa::compile(
            r"\d+\s+\w+\x20\u{1F600}",
            RegexOptions::default(),
            Limits::default(),
        )
        .expect("should compile");

        assert!(dfa.is_match("42 \t abc_1 \u{1F600}".as_bytes()));
        assert!(!dfa.is_match("42abc_1 \u{1F600}".as_bytes()));
        assert!(!dfa.is_match("42  abc-1 \u{1F600}".as_bytes()));
    }

    #[test]
    fn dot_respects_dotall_option_and_rejects_invalid_utf8() {
        let normal =
            ByteDfa::compile(".", RegexOptions::default(), Limits::default()).expect("normal dot");
        assert!(normal.is_match(b"a"));
        assert!(normal.is_match("漢".as_bytes()));
        assert!(normal.is_match("🦀".as_bytes()));
        assert!(!normal.is_match(b"\n"));
        assert!(!normal.is_match(&[0xFF]));
        assert!(!normal.is_match(&[0xED, 0xA0, 0x80]));

        let dotall = ByteDfa::compile(
            ".",
            RegexOptions::new().with_dot_matches_new_line(true),
            Limits::default(),
        )
        .expect("dotall dot");
        assert!(dotall.is_match(b"\n"));
        assert!(!dotall.is_match(&[0xC0, 0xAF]));
    }

    #[test]
    fn negated_class_matches_multibyte_utf8_but_not_excluded_char() {
        let dfa = ByteDfa::compile("[^a]+", RegexOptions::default(), Limits::default())
            .expect("negated class");
        assert!(dfa.is_match("b漢🦀\n".as_bytes()));
        assert!(!dfa.is_match(b"a"));
        assert!(!dfa.is_match(b"ba"));
        assert!(!dfa.is_match(&[0x80]));
    }

    #[test]
    fn forced_prefix_extracts_deterministic_literal_bytes() {
        let dfa = ByteDfa::compile(r"hello-[0-9]+", RegexOptions::default(), Limits::default())
            .expect("should compile");
        assert_eq!(dfa.forced_prefix(dfa.start(), 32), b"hello-");
        assert_eq!(dfa.forced_prefix(dfa.start(), 3), b"hel");

        let after_prefix = dfa.step_bytes(dfa.start(), b"hello-");
        assert_eq!(dfa.forced_prefix(after_prefix, 32), b"");
    }

    #[test]
    fn max_dfa_states_limit_returns_budget_exceeded() {
        // `.*a.{12}` requires > 2^12 DFA states.
        let limits = Limits::default().with_max_dfa_states(64);
        let err = ByteDfa::compile(".*a.{12}", RegexOptions::default(), limits)
            .expect_err("should exceed max_dfa_states");
        assert!(matches!(
            err,
            Error::BudgetExceeded {
                budget: "max_dfa_states",
                limit: 64
            }
        ));
    }

    #[test]
    fn empty_and_unsatisfiable_patterns_behave_cleanly() {
        let empty = ByteDfa::compile("", RegexOptions::default(), Limits::default())
            .expect("empty pattern");
        assert!(empty.is_match(b""));
        assert!(!empty.is_match(b"a"));
        assert!(!empty.is_dead(empty.start()));
        assert!(empty.is_dead(empty.step(empty.start(), b'a')));

        let never = ByteDfa::compile(
            r"[^\0-\u{10FFFF}]",
            RegexOptions::default(),
            Limits::default(),
        )
        .expect("unsatisfiable pattern");
        assert!(never.is_dead(never.start()));
        assert!(!never.is_match(b""));
        assert!(!never.is_match(b"a"));
    }

    #[test]
    fn quantifiers_edge_cases_and_empty_alternatives_work() {
        let zero =
            ByteDfa::compile("a{0}b", RegexOptions::default(), Limits::default()).expect("a{0}b");
        assert!(zero.is_match(b"b"));
        assert!(!zero.is_match(b"ab"));

        let zero_to_two =
            ByteDfa::compile("a{0,2}", RegexOptions::default(), Limits::default()).expect("a{0,2}");
        assert!(zero_to_two.is_match(b""));
        assert!(zero_to_two.is_match(b"a"));
        assert!(zero_to_two.is_match(b"aa"));
        assert!(!zero_to_two.is_match(b"aaa"));

        let at_least_two = ByteDfa::compile("(ab){2,}", RegexOptions::default(), Limits::default())
            .expect("(ab){2,}");
        assert!(!at_least_two.is_match(b""));
        assert!(!at_least_two.is_match(b"ab"));
        assert!(at_least_two.is_match(b"abab"));
        assert!(at_least_two.is_match(b"ababab"));

        let empty_alt = ByteDfa::compile("(|foo|)", RegexOptions::default(), Limits::default())
            .expect("empty alt");
        assert!(empty_alt.is_match(b""));
        assert!(empty_alt.is_match(b"foo"));
        assert!(!empty_alt.is_match(b"bar"));

        let bracket_edge =
            ByteDfa::compile(r"[]a][-z][a-]", RegexOptions::default(), Limits::default())
                .expect("bracket edges");
        assert!(bracket_edge.is_match(b"]-a"));
        assert!(bracket_edge.is_match(b"az-"));
        assert!(!bracket_edge.is_match(b"aaa"));
    }

    #[test]
    fn utf8_two_three_and_four_byte_ranges_match_accurately() {
        // 2-byte: Greek α..=ω (U+03B1..=U+03C9)
        // 3-byte: CJK 漢 (U+6F22)
        // 4-byte: Emoji 😀..=🙏 (U+1F600..=U+1F64F)
        let dfa = ByteDfa::compile(
            "[\u{03B1}-\u{03C9}]+漢[\u{1F600}-\u{1F64F}]",
            RegexOptions::default(),
            Limits::default(),
        )
        .expect("multibyte dfa");
        assert!(dfa.is_match("αβω漢😀".as_bytes()));
        assert!(dfa.is_match("π漢🙏".as_bytes()));
        assert!(!dfa.is_match("a漢😀".as_bytes()));
        assert!(!dfa.is_match("α漢🦀".as_bytes()));
    }

    #[test]
    fn huge_repetition_count_returns_compile_fuel_budget_exceeded() {
        let limits = Limits::default();
        let err = ByteDfa::compile("a{1000000}", RegexOptions::default(), limits)
            .expect_err("huge repetition should exceed compile fuel");
        assert!(matches!(
            err,
            Error::BudgetExceeded {
                budget: "max_compile_fuel",
                limit
            } if limit == limits.max_compile_fuel
        ));
    }

    #[test]
    fn from_literal_handles_empty_raw_and_full_byte_alphabet() {
        let empty = ByteDfa::from_literal(b"", Limits::default()).expect("empty literal");
        assert!(empty.is_match(b""));
        assert!(!empty.is_match(b"a"));
        assert_eq!(empty.live_bytes(empty.start()), LiveBytes::None);

        let raw = ByteDfa::from_literal(&[0xFF, 0x00, 0x41], Limits::default()).expect("raw");
        assert!(raw.is_match(&[0xFF, 0x00, 0x41]));
        assert!(!raw.is_match(&[0xFF, 0x00]));
        assert_eq!(raw.forced_prefix(raw.start(), 8), vec![0xFF, 0x00, 0x41]);

        let all_bytes: Vec<u8> = (0u8..=255u8).collect();
        let full = ByteDfa::from_literal(&all_bytes, Limits::default()).expect("all 256 bytes");
        assert!(full.is_match(&all_bytes));
        assert!(!full.is_match(&all_bytes[..255]));
    }
}
