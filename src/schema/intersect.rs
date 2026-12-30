//! Cycle-safe JSON Schema IR lowering and `allOf` / sibling / `patternProperties` intersection
//! normalizer.
//!
//! Normalization runs in three passes:
//! 1. Lower the validated [`JsonValue`] tree into an immutable raw node arena (`raw`), preserving
//!    all `$ref` cycles without running intersections against placeholder slots.
//! 2. Normalize conjunctions of raw node IDs into [`SchemaIr`] with memoization on canonical
//!    conjunction sets, so cyclic `$ref` intersections terminate cleanly while merging `allOf`,
//!    sibling keywords alongside `$ref`/`anyOf`/`oneOf`, and `properties` ∩ `patternProperties`.
//! 3. Apply optional default [`crate::schema::NumberBounds`] *post-intersection* so defaults
//!    never conflict with explicit bounds merged from `allOf` or `$ref` siblings.

use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::collections::HashMap;
use std::collections::HashSet;

use crate::Error;
use crate::Limits;
use crate::Result;
use crate::decimal::Decimal;
use crate::regex::ByteDfa;
use crate::regex::RegexOptions;
use crate::schema::ir::ArraySchema;
use crate::schema::ir::ObjectSchema;
use crate::schema::ir::SchemaIr;
use crate::schema::ir::SchemaNode;
use crate::schema::ir::SchemaNodeId;
use crate::schema::ir::SchemaOptions;
use crate::schema::json::JsonValue;
use crate::schema::number::Bound;
use crate::schema::number::NumberConstraint;
use crate::schema::raw::RawArena;
use crate::schema::raw::RawArray;
use crate::schema::raw::RawId;
use crate::schema::raw::RawNode;
use crate::schema::raw::RawObject;
use crate::schema::raw::lower_to_raw;
use crate::schema::string::StringConstraint;
use crate::schema::string::compile_unanchored_pattern_dfa;
use crate::schema::validate::validate_schema;

/// Parses, validates, and normalizes a JSON Schema string into a [`SchemaIr`].
///
/// # Errors
///
/// Returns [`Error::UnsupportedKeyword`] on unsupported dialects or keywords,
/// [`Error::InvalidSchema`] on malformed JSON, invalid keyword values, invalid `$ref`s, or
/// unmergeable overlapping `patternProperties`, [`Error::InvalidRegex`] on invalid `pattern` /
/// `patternProperties` regexes, or [`Error::BudgetExceeded`] if any [`Limits`] budget is
/// exceeded.
pub fn compile_schema_ir(input: &str, options: &SchemaOptions, limits: Limits) -> Result<SchemaIr> {
    let root = JsonValue::parse(input, limits)?;
    build_schema_ir(&root, options, limits)
}

/// Validates and normalizes an already-parsed [`JsonValue`] JSON Schema into a [`SchemaIr`].
///
/// # Errors
///
/// Returns [`Error::UnsupportedKeyword`] on unsupported dialects or keywords,
/// [`Error::InvalidSchema`] on malformed keyword values, invalid `$ref`s, or unmergeable
/// overlapping `patternProperties`, [`Error::InvalidRegex`] on invalid `pattern` /
/// `patternProperties` regexes, or [`Error::BudgetExceeded`] if any [`Limits`] budget is
/// exceeded.
pub fn build_schema_ir(
    root: &JsonValue,
    options: &SchemaOptions,
    limits: Limits,
) -> Result<SchemaIr> {
    let _dialect = validate_schema(root, limits)?;

    // Pass 1: lower JSON Schema into an immutable raw arena (zero placeholders left at end).
    let (raw, raw_root, fuel_used) = lower_to_raw(root, options, limits)?;

    // Pass 2: cycle-safe conjunction normalization into `SchemaIr`.
    let mut normalizer = Normalizer::new(&raw, limits, fuel_used);
    let root_id = normalizer.normalize_conjunction(&[raw_root])?;
    let mut nodes = normalizer.nodes;

    // Pass 3: post-intersection application of optional default `NumberBounds`.
    if let Some(defaults) = &options.default_number_bounds {
        for node in &mut nodes {
            match node {
                SchemaNode::Integer(c) | SchemaNode::Number(c) if c.default_bounds.is_none() => {
                    c.default_bounds = Some(defaults.clone());
                }
                _ => {}
            }
        }
    }

    Ok(SchemaIr::new(nodes, root_id))
}

enum StartResult {
    Ready(SchemaNodeId),
    Push(Box<NormFrame>),
}

enum FrameStep {
    NeedChild(Vec<RawId>),
    Done(SchemaNode),
}

enum ObjectWaiting {
    Prop(String),
    Additional,
    Pattern(String),
}

enum NormFrame {
    AnyOf {
        slot: SchemaNodeId,
        remaining: Vec<Vec<RawId>>,
        out: Vec<SchemaNodeId>,
    },
    OneOf {
        slot: SchemaNodeId,
        remaining: Vec<Vec<RawId>>,
        out: Vec<SchemaNodeId>,
    },
    Array {
        slot: SchemaNodeId,
        min_items: usize,
        max_items: Option<usize>,
        prefix_tasks: Vec<Vec<RawId>>,
        prefix_items: Vec<SchemaNodeId>,
        tail_raws: Option<Vec<RawId>>,
        waiting_tail: bool,
    },
    Object {
        slot: SchemaNodeId,
        min_properties: usize,
        max_properties: Option<usize>,
        required: BTreeSet<String>,
        prop_tasks: Vec<(String, Vec<RawId>)>,
        properties: BTreeMap<String, SchemaNodeId>,
        property_order: Vec<String>,
        add_raws: Option<Vec<RawId>>,
        additional_properties: SchemaNodeId,
        pat_tasks: Vec<(String, Vec<RawId>)>,
        pattern_properties: BTreeMap<String, SchemaNodeId>,
        waiting: Option<ObjectWaiting>,
    },
}

impl NormFrame {
    const fn slot(&self) -> SchemaNodeId {
        match self {
            Self::AnyOf { slot, .. }
            | Self::OneOf { slot, .. }
            | Self::Array { slot, .. }
            | Self::Object { slot, .. } => *slot,
        }
    }
}

struct Normalizer<'a> {
    raw: &'a RawArena,
    limits: Limits,
    fuel_used: usize,
    nodes: Vec<SchemaNode>,
    any_id: SchemaNodeId,
    never_id: SchemaNodeId,
    conj_memo: HashMap<Vec<RawId>, SchemaNodeId>,
    pattern_dfas: HashMap<String, ByteDfa>,
}

impl<'a> Normalizer<'a> {
    fn new(raw: &'a RawArena, limits: Limits, fuel_used: usize) -> Self {
        let nodes = vec![SchemaNode::Any, SchemaNode::Never];
        Self {
            raw,
            limits,
            fuel_used,
            nodes,
            any_id: SchemaNodeId(0),
            never_id: SchemaNodeId(1),
            conj_memo: HashMap::new(),
            pattern_dfas: HashMap::new(),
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

    fn push(&mut self, node: SchemaNode) -> Result<SchemaNodeId> {
        let id = u32::try_from(self.nodes.len()).map_err(|_| {
            Error::budget_exceeded("max_compile_fuel", self.limits.max_compile_fuel)
        })?;
        self.nodes.push(node);
        Ok(SchemaNodeId(id))
    }

    fn ensure_pattern_dfa(&mut self, pattern: &str) -> Result<()> {
        if !self.pattern_dfas.contains_key(pattern) {
            let dfa = compile_unanchored_pattern_dfa(pattern, self.limits)?;
            self.pattern_dfas.insert(pattern.to_string(), dfa);
        }
        Ok(())
    }

    fn pattern_matches(&mut self, pattern: &str, key: &str) -> Result<bool> {
        self.ensure_pattern_dfa(pattern)?;
        Ok(self.pattern_dfas[pattern].is_match(key.as_bytes()))
    }

    fn patterns_overlap(&mut self, pat_a: &str, pat_b: &str) -> Result<bool> {
        self.ensure_pattern_dfa(pat_a)?;
        self.ensure_pattern_dfa(pat_b)?;
        let inter = self.pattern_dfas[pat_a].intersect(&self.pattern_dfas[pat_b], self.limits)?;
        Ok(!inter.is_empty())
    }

    /// Expands `Ref` and `AllOf` nodes iteratively into a deterministic, deduplicated list of
    /// concrete `RawId`s in left-to-right first-seen order.
    fn expand_conjunction(&mut self, seeds: &[RawId]) -> Result<(Vec<RawId>, bool, bool)> {
        let mut work: Vec<RawId> = seeds.iter().rev().copied().collect();
        let mut seen: HashSet<RawId> = HashSet::new();
        let mut concrete: Vec<RawId> = Vec::new();
        let mut saw_never = false;
        let mut saw_cycle_only = false;
        let mut saw_any = false;

        while let Some(id) = work.pop() {
            self.consume_fuel(1)?;
            if !seen.insert(id) {
                saw_cycle_only = true;
                continue;
            }
            match self.raw.node(id) {
                RawNode::Never => {
                    saw_never = true;
                    break;
                }
                RawNode::Any => {
                    saw_any = true;
                }
                RawNode::Ref(target) => {
                    work.push(*target);
                }
                RawNode::AllOf(parts) => {
                    for &p in parts.iter().rev() {
                        work.push(p);
                    }
                }
                _ => {
                    concrete.push(id);
                }
            }
        }

        if saw_never {
            return Ok((Vec::new(), true, false));
        }

        let pure_cycle = concrete.is_empty() && saw_cycle_only && !saw_any;
        Ok((concrete, false, pure_cycle))
    }

    /// Normalizes a conjunction of `RawId`s iteratively into a single [`SchemaNodeId`], memoizing
    /// on the canonical expanded conjunction so cyclic `$ref` intersections always terminate
    /// without Rust call-stack recursion.
    fn normalize_conjunction(&mut self, root_seeds: &[RawId]) -> Result<SchemaNodeId> {
        let mut stack: Vec<NormFrame> = Vec::new();
        let root_slot = match self.start_conjunction(root_seeds)? {
            StartResult::Ready(id) => return Ok(id),
            StartResult::Push(frame) => {
                let slot = frame.slot();
                stack.push(*frame);
                slot
            }
        };

        let mut completed: Option<SchemaNodeId> = None;

        while let Some(frame) = stack.last_mut() {
            if let Some(child_id) = completed.take() {
                if let Some(finished_node) = self.deliver_child(frame, child_id) {
                    let slot = frame.slot();
                    self.nodes[slot.index()] = finished_node;
                    stack.pop();
                    completed = Some(slot);
                    continue;
                }
            }

            match self.step_frame(frame) {
                FrameStep::NeedChild(seeds) => match self.start_conjunction(&seeds)? {
                    StartResult::Ready(id) => {
                        completed = Some(id);
                    }
                    StartResult::Push(child_frame) => {
                        stack.push(*child_frame);
                    }
                },
                FrameStep::Done(node) => {
                    let slot = frame.slot();
                    self.nodes[slot.index()] = node;
                    stack.pop();
                    completed = Some(slot);
                }
            }
        }

        Ok(root_slot)
    }

    fn start_conjunction(&mut self, seeds: &[RawId]) -> Result<StartResult> {
        let (concrete, is_never, pure_cycle) = self.expand_conjunction(seeds)?;
        if is_never {
            return Ok(StartResult::Ready(self.never_id));
        }
        if pure_cycle {
            let slot = self.push(SchemaNode::Never)?;
            self.nodes[slot.index()] = SchemaNode::Ref(slot);
            return Ok(StartResult::Ready(slot));
        }
        if concrete.is_empty() {
            return Ok(StartResult::Ready(self.any_id));
        }

        if let Some(&cached) = self.conj_memo.get(&concrete) {
            return Ok(StartResult::Ready(cached));
        }

        // Initialize the reserved slot to a self-ref `Ref(slot)` (never `Any` or `Never`) so
        // cyclic `anyOf`/`oneOf` normalization cannot observe a bogus `Any` placeholder.
        let slot = self.push(SchemaNode::Never)?;
        self.nodes[slot.index()] = SchemaNode::Ref(slot);
        self.conj_memo.insert(concrete.clone(), slot);

        self.start_concrete(slot, &concrete)
    }

    fn deliver_child(&self, frame: &mut NormFrame, child_id: SchemaNodeId) -> Option<SchemaNode> {
        match frame {
            NormFrame::AnyOf { out, .. } => {
                self.push_any_of_branch(out, child_id);
                None
            }
            NormFrame::OneOf { out, .. } => {
                if !self.is_never(child_id) {
                    out.push(child_id);
                }
                None
            }
            NormFrame::Array {
                min_items,
                max_items,
                prefix_tasks,
                prefix_items,
                tail_raws,
                waiting_tail,
                ..
            } => {
                if *waiting_tail {
                    if self.is_never(child_id) {
                        let cap = prefix_items.len();
                        *max_items = Some(max_items.map_or(cap, |m| m.min(cap)));
                    }
                    if let Some(max) = *max_items {
                        if max < *min_items {
                            return Some(SchemaNode::Never);
                        }
                    }
                    Some(SchemaNode::Array(ArraySchema {
                        prefix_items: std::mem::take(prefix_items),
                        items: child_id,
                        min_items: *min_items,
                        max_items: *max_items,
                    }))
                } else if self.is_never(child_id) {
                    let idx = prefix_items.len();
                    *max_items = Some(max_items.map_or(idx, |m| m.min(idx)));
                    prefix_tasks.clear();
                    *tail_raws = None;
                    if let Some(max) = *max_items {
                        if max < *min_items {
                            return Some(SchemaNode::Never);
                        }
                    }
                    Some(SchemaNode::Array(ArraySchema {
                        prefix_items: std::mem::take(prefix_items),
                        items: self.never_id,
                        min_items: *min_items,
                        max_items: *max_items,
                    }))
                } else {
                    prefix_items.push(child_id);
                    None
                }
            }
            NormFrame::Object {
                required,
                properties,
                property_order,
                additional_properties,
                pattern_properties,
                waiting,
                ..
            } => {
                match waiting.take() {
                    Some(ObjectWaiting::Prop(key)) => {
                        if self.is_never(child_id) && required.contains(&key) {
                            return Some(SchemaNode::Never);
                        }
                        properties.insert(key.clone(), child_id);
                        property_order.push(key);
                    }
                    Some(ObjectWaiting::Additional) => {
                        *additional_properties = child_id;
                    }
                    Some(ObjectWaiting::Pattern(pat)) => {
                        pattern_properties.insert(pat, child_id);
                    }
                    None => {}
                }
                None
            }
        }
    }

    fn step_frame(&self, frame: &mut NormFrame) -> FrameStep {
        match frame {
            NormFrame::AnyOf { remaining, out, .. } => {
                if let Some(seeds) = remaining.pop() {
                    FrameStep::NeedChild(seeds)
                } else {
                    FrameStep::Done(self.collapse_any_of(std::mem::take(out)))
                }
            }
            NormFrame::OneOf { remaining, out, .. } => {
                if let Some(seeds) = remaining.pop() {
                    FrameStep::NeedChild(seeds)
                } else {
                    let out = std::mem::take(out);
                    FrameStep::Done(match out.len() {
                        0 => SchemaNode::Never,
                        1 => SchemaNode::Ref(out[0]),
                        _ => SchemaNode::OneOf(out),
                    })
                }
            }
            NormFrame::Array {
                prefix_tasks,
                tail_raws,
                waiting_tail,
                ..
            } => {
                if let Some(seeds) = prefix_tasks.pop() {
                    FrameStep::NeedChild(seeds)
                } else if let Some(tail) = tail_raws.take() {
                    *waiting_tail = true;
                    FrameStep::NeedChild(tail)
                } else {
                    FrameStep::Done(SchemaNode::Never)
                }
            }
            NormFrame::Object {
                min_properties,
                max_properties,
                required,
                prop_tasks,
                properties,
                property_order,
                add_raws,
                additional_properties,
                pat_tasks,
                pattern_properties,
                waiting,
                ..
            } => {
                if let Some((key, seeds)) = prop_tasks.pop() {
                    *waiting = Some(ObjectWaiting::Prop(key));
                    FrameStep::NeedChild(seeds)
                } else if let Some(seeds) = add_raws.take() {
                    *waiting = Some(ObjectWaiting::Additional);
                    FrameStep::NeedChild(seeds)
                } else if let Some((pat, seeds)) = pat_tasks.pop() {
                    *waiting = Some(ObjectWaiting::Pattern(pat));
                    FrameStep::NeedChild(seeds)
                } else {
                    FrameStep::Done(SchemaNode::Object(ObjectSchema {
                        properties: std::mem::take(properties),
                        property_order: std::mem::take(property_order),
                        pattern_properties: std::mem::take(pattern_properties),
                        additional_properties: *additional_properties,
                        required: std::mem::take(required),
                        min_properties: *min_properties,
                        max_properties: *max_properties,
                    }))
                }
            }
        }
    }

    fn start_concrete(&mut self, slot: SchemaNodeId, concrete: &[RawId]) -> Result<StartResult> {
        self.consume_fuel(1)?;

        // 1. Distribute over `AnyOf` first.
        if let Some(pos) = concrete
            .iter()
            .position(|&id| matches!(self.raw.node(id), RawNode::AnyOf(_)))
        {
            let RawNode::AnyOf(branches) = self.raw.node(concrete[pos]) else {
                unreachable!();
            };
            let rest: Vec<RawId> = concrete
                .iter()
                .enumerate()
                .filter_map(|(i, &id)| (i != pos).then_some(id))
                .collect();
            let remaining = branches
                .iter()
                .rev()
                .map(|&b| {
                    let mut combined = rest.clone();
                    combined.push(b);
                    combined
                })
                .collect();
            return Ok(StartResult::Push(Box::new(NormFrame::AnyOf {
                slot,
                remaining,
                out: Vec::new(),
            })));
        }

        // 2. Distribute over `OneOf` (when `coerce_one_of` is `false`).
        //    Do not deduplicate identical branches: under exclusive-or, two identical branches
        //    match simultaneously and therefore never satisfy `oneOf`.
        if let Some(pos) = concrete
            .iter()
            .position(|&id| matches!(self.raw.node(id), RawNode::OneOf(_)))
        {
            let RawNode::OneOf(branches) = self.raw.node(concrete[pos]) else {
                unreachable!();
            };
            let rest: Vec<RawId> = concrete
                .iter()
                .enumerate()
                .filter_map(|(i, &id)| (i != pos).then_some(id))
                .collect();
            let remaining = branches
                .iter()
                .rev()
                .map(|&b| {
                    let mut combined = rest.clone();
                    combined.push(b);
                    combined
                })
                .collect();
            return Ok(StartResult::Push(Box::new(NormFrame::OneOf {
                slot,
                remaining,
                out: Vec::new(),
            })));
        }

        // 3. Handle `Const` / `Enum` by validating candidate values directly against `RawArena`.
        if let Some(pos) = concrete
            .iter()
            .position(|&id| matches!(self.raw.node(id), RawNode::Const(_) | RawNode::Enum(_)))
        {
            let candidates: Vec<JsonValue> = match self.raw.node(concrete[pos]) {
                RawNode::Const(v) => vec![v.clone()],
                RawNode::Enum(vs) => vs.clone(),
                _ => unreachable!(),
            };
            let rest: Vec<RawId> = concrete
                .iter()
                .enumerate()
                .filter_map(|(i, &id)| (i != pos).then_some(id))
                .collect();
            let mut surviving = Vec::new();
            for val in candidates {
                let mut matches_all = true;
                for &r in &rest {
                    if !self.value_matches_raw(&val, r, 0)? {
                        matches_all = false;
                        break;
                    }
                }
                if matches_all && !surviving.contains(&val) {
                    surviving.push(val);
                }
            }
            let node = match surviving.len() {
                0 => SchemaNode::Never,
                1 => SchemaNode::Const(surviving.remove(0)),
                _ => SchemaNode::Enum(surviving),
            };
            self.nodes[slot.index()] = node;
            return Ok(StartResult::Ready(slot));
        }

        // 4. All remaining nodes are typed primitives or containers.
        match self.raw.node(concrete[0]) {
            RawNode::Null => {
                let node = if concrete
                    .iter()
                    .all(|&id| matches!(self.raw.node(id), RawNode::Null))
                {
                    SchemaNode::Null
                } else {
                    SchemaNode::Never
                };
                self.nodes[slot.index()] = node;
                Ok(StartResult::Ready(slot))
            }
            RawNode::Bool => {
                let node = if concrete
                    .iter()
                    .all(|&id| matches!(self.raw.node(id), RawNode::Bool))
                {
                    SchemaNode::Bool
                } else {
                    SchemaNode::Never
                };
                self.nodes[slot.index()] = node;
                Ok(StartResult::Ready(slot))
            }
            RawNode::Integer(_) | RawNode::Number(_) => {
                let node = self.intersect_numbers(concrete)?;
                self.nodes[slot.index()] = node;
                Ok(StartResult::Ready(slot))
            }
            RawNode::String(_) => {
                let node = self.intersect_strings(concrete)?;
                self.nodes[slot.index()] = node;
                Ok(StartResult::Ready(slot))
            }
            RawNode::Array(_) => self.start_intersect_arrays(slot, concrete),
            RawNode::Object(_) => self.start_intersect_objects(slot, concrete),
            RawNode::Any
            | RawNode::Never
            | RawNode::Const(_)
            | RawNode::Enum(_)
            | RawNode::AnyOf(_)
            | RawNode::OneOf(_)
            | RawNode::AllOf(_)
            | RawNode::Ref(_) => unreachable!("handled above"),
        }
    }

    fn push_any_of_branch(&self, out: &mut Vec<SchemaNodeId>, child: SchemaNodeId) {
        if self.is_never(child) {
            return;
        }
        if let SchemaNode::AnyOf(nested) = &self.nodes[child.index()] {
            for &sub in nested {
                if !self.is_never(sub) && !out.contains(&sub) {
                    out.push(sub);
                }
            }
        } else if !out.contains(&child) {
            out.push(child);
        }
    }

    fn collapse_any_of(&self, out: Vec<SchemaNodeId>) -> SchemaNode {
        if out
            .iter()
            .any(|&id| matches!(self.nodes[id.index()], SchemaNode::Any))
        {
            return SchemaNode::Any;
        }
        match out.len() {
            0 => SchemaNode::Never,
            1 => SchemaNode::Ref(out[0]),
            _ => SchemaNode::AnyOf(out),
        }
    }

    fn intersect_numbers(&self, concrete: &[RawId]) -> Result<SchemaNode> {
        let mut acc: Option<NumberConstraint> = None;
        for &id in concrete {
            let (RawNode::Integer(c) | RawNode::Number(c)) = self.raw.node(id) else {
                return Ok(SchemaNode::Never);
            };
            acc = Some(match acc {
                None => c.clone(),
                Some(prev) => prev.intersect(c, self.limits)?,
            });
        }
        let Some(merged) = acc else {
            return Ok(SchemaNode::Never);
        };
        if merged.is_empty(self.limits)? {
            return Ok(SchemaNode::Never);
        }
        if merged.is_integer {
            Ok(SchemaNode::Integer(merged))
        } else {
            Ok(SchemaNode::Number(merged))
        }
    }

    fn intersect_strings(&self, concrete: &[RawId]) -> Result<SchemaNode> {
        let mut acc: Option<StringConstraint> = None;
        for &id in concrete {
            let RawNode::String(c) = self.raw.node(id) else {
                return Ok(SchemaNode::Never);
            };
            acc = Some(match acc {
                None => c.clone(),
                Some(prev) => prev.intersect(c),
            });
        }
        let Some(merged) = acc else {
            return Ok(SchemaNode::Never);
        };
        if merged.is_trivially_empty() {
            Ok(SchemaNode::Never)
        } else {
            Ok(SchemaNode::String(merged))
        }
    }

    fn start_intersect_arrays(
        &mut self,
        slot: SchemaNodeId,
        concrete: &[RawId],
    ) -> Result<StartResult> {
        let mut arrays: Vec<&RawArray> = Vec::with_capacity(concrete.len());
        for &id in concrete {
            let RawNode::Array(a) = self.raw.node(id) else {
                self.nodes[slot.index()] = SchemaNode::Never;
                return Ok(StartResult::Ready(slot));
            };
            arrays.push(a);
        }

        let min_items = arrays.iter().map(|a| a.min_items).max().unwrap_or(0);
        let max_items = arrays.iter().filter_map(|a| a.max_items).min();
        if let Some(max) = max_items {
            if max < min_items {
                self.nodes[slot.index()] = SchemaNode::Never;
                return Ok(StartResult::Ready(slot));
            }
        }

        let max_prefix_len = arrays
            .iter()
            .map(|a| a.prefix_items.len())
            .max()
            .unwrap_or(0);
        let prefix_tasks: Vec<Vec<RawId>> = (0..max_prefix_len)
            .rev()
            .map(|idx| {
                arrays
                    .iter()
                    .map(|a| a.prefix_items.get(idx).copied().unwrap_or(a.items))
                    .collect()
            })
            .collect();
        let tail_raws: Vec<RawId> = arrays.iter().map(|a| a.items).collect();

        Ok(StartResult::Push(Box::new(NormFrame::Array {
            slot,
            min_items,
            max_items,
            prefix_tasks,
            prefix_items: Vec::with_capacity(max_prefix_len),
            tail_raws: Some(tail_raws),
            waiting_tail: false,
        })))
    }

    fn start_intersect_objects(
        &mut self,
        slot: SchemaNodeId,
        concrete: &[RawId],
    ) -> Result<StartResult> {
        let mut objects: Vec<&RawObject> = Vec::with_capacity(concrete.len());
        for &id in concrete {
            let RawNode::Object(o) = self.raw.node(id) else {
                self.nodes[slot.index()] = SchemaNode::Never;
                return Ok(StartResult::Ready(slot));
            };
            objects.push(o);
        }

        let min_properties = objects.iter().map(|o| o.min_properties).max().unwrap_or(0);
        let max_properties = objects.iter().filter_map(|o| o.max_properties).min();

        let mut required = BTreeSet::new();
        for o in &objects {
            for req in &o.required {
                required.insert(req.clone());
            }
        }

        if let Some(max) = max_properties {
            if max < min_properties || required.len() > max {
                self.nodes[slot.index()] = SchemaNode::Never;
                return Ok(StartResult::Ready(slot));
            }
        }

        // Collect all named property keys AND all `required` keys in deterministic first-seen
        // declaration order (left-to-right across intersected objects) so every required key's
        // exact intersected schema is retained in `properties` and declaration order is preserved.
        let mut seen_prop_keys: HashSet<String> = HashSet::new();
        let mut all_prop_keys: Vec<String> = Vec::new();
        for o in &objects {
            for k in &o.property_order {
                if seen_prop_keys.insert(k.clone()) {
                    all_prop_keys.push(k.clone());
                }
            }
        }
        for o in &objects {
            for req in &o.required_order {
                if seen_prop_keys.insert(req.clone()) {
                    all_prop_keys.push(req.clone());
                }
            }
        }

        let mut prop_tasks: Vec<(String, Vec<RawId>)> = Vec::with_capacity(all_prop_keys.len());
        for key in all_prop_keys {
            let mut key_raws = Vec::new();
            for o in &objects {
                let mut matched = false;
                if let Some(&prop_id) = o.properties.get(&key) {
                    key_raws.push(prop_id);
                    matched = true;
                }
                for (pat, &pat_id) in &o.pattern_properties {
                    if self.pattern_matches(pat, &key)? {
                        key_raws.push(pat_id);
                        matched = true;
                    }
                }
                if !matched {
                    key_raws.push(o.additional_properties);
                }
            }
            prop_tasks.push((key, key_raws));
        }
        prop_tasks.reverse();

        let add_raws: Vec<RawId> = objects.iter().map(|o| o.additional_properties).collect();

        // Merge `patternProperties` soundly across all intersected objects.
        let mut all_patterns: BTreeSet<String> = BTreeSet::new();
        for o in &objects {
            for p in o.pattern_properties.keys() {
                all_patterns.insert(p.clone());
            }
        }
        let mut pat_tasks: Vec<(String, Vec<RawId>)> = Vec::with_capacity(all_patterns.len());
        for pat in all_patterns {
            let mut pat_raws = Vec::new();
            for o in &objects {
                if let Some(&id) = o.pattern_properties.get(&pat) {
                    pat_raws.push(id);
                    continue;
                }
                if o.pattern_properties.is_empty() {
                    pat_raws.push(o.additional_properties);
                    continue;
                }
                // `o` has other `patternProperties` without exact key `pat`: verify disjointness
                // via DFA intersection. If disjoint from all of `o`'s patterns, keys matching
                // `pat` fall through to `o.additional_properties`; if overlapping with any
                // restrictive pattern/additionalProperties, reject explicitly rather than
                // producing an unsound over-approximation.
                let mut overlapping: Option<&str> = None;
                for (o_pat, &o_id) in &o.pattern_properties {
                    if self.patterns_overlap(&pat, o_pat)? {
                        let o_trivially_any = matches!(self.raw.node(o_id), RawNode::Any)
                            && matches!(self.raw.node(o.additional_properties), RawNode::Any);
                        if !o_trivially_any {
                            overlapping = Some(o_pat.as_str());
                            break;
                        }
                    }
                }
                if let Some(o_pat) = overlapping {
                    return Err(Error::invalid_schema(format!(
                        "overlapping `patternProperties` (`{pat}` and `{o_pat}`) across \
                         intersected objects cannot be merged soundly"
                    )));
                }
                pat_raws.push(o.additional_properties);
            }
            pat_tasks.push((pat, pat_raws));
        }
        pat_tasks.reverse();

        Ok(StartResult::Push(Box::new(NormFrame::Object {
            slot,
            min_properties,
            max_properties,
            required,
            prop_tasks,
            properties: BTreeMap::new(),
            property_order: Vec::new(),
            add_raws: Some(add_raws),
            additional_properties: self.any_id,
            pat_tasks,
            pattern_properties: BTreeMap::new(),
            waiting: None,
        })))
    }

    fn is_never(&self, mut id: SchemaNodeId) -> bool {
        let mut steps = 0usize;
        while steps < self.nodes.len() {
            match self.nodes[id.index()] {
                SchemaNode::Never => return true,
                SchemaNode::Ref(next) if next != id => {
                    id = next;
                    steps += 1;
                }
                _ => return false,
            }
        }
        false
    }

    /// Evaluates whether a concrete [`JsonValue`] satisfies `raw_id` in the immutable [`RawArena`].
    fn value_matches_raw(
        &mut self,
        val: &JsonValue,
        mut raw_id: RawId,
        mut depth: usize,
    ) -> Result<bool> {
        loop {
            self.consume_fuel(1)?;
            if depth > self.limits.max_schema_depth {
                return Err(Error::budget_exceeded(
                    "max_schema_depth",
                    self.limits.max_schema_depth,
                ));
            }
            if let RawNode::Ref(target) = self.raw.node(raw_id) {
                raw_id = *target;
                depth += 1;
                continue;
            }
            break;
        }

        match self.raw.node(raw_id) {
            RawNode::Any => Ok(true),
            RawNode::Never => Ok(false),
            RawNode::Null => Ok(val.is_null()),
            RawNode::Bool => Ok(val.is_bool()),
            RawNode::Const(expected) => Ok(val == expected),
            RawNode::Enum(allowed) => Ok(allowed.contains(val)),
            RawNode::Integer(c) => match val.as_number() {
                Some(d) if d.is_integer() => number_matches(d, c, self.limits),
                _ => Ok(false),
            },
            RawNode::Number(c) => match val.as_number() {
                Some(d) => number_matches(d, c, self.limits),
                _ => Ok(false),
            },
            RawNode::String(c) => match val.as_str() {
                Some(s) => self.string_matches(s, c),
                None => Ok(false),
            },
            RawNode::Array(a) => {
                let Some(items) = val.as_array() else {
                    return Ok(false);
                };
                if items.len() < a.min_items {
                    return Ok(false);
                }
                if let Some(max) = a.max_items {
                    if items.len() > max {
                        return Ok(false);
                    }
                }
                for (idx, item) in items.iter().enumerate() {
                    let elem_schema = a.prefix_items.get(idx).copied().unwrap_or(a.items);
                    if !self.value_matches_raw(item, elem_schema, depth + 1)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            RawNode::Object(o) => {
                let Some(map) = val.as_object() else {
                    return Ok(false);
                };
                if map.len() < o.min_properties {
                    return Ok(false);
                }
                if let Some(max) = o.max_properties {
                    if map.len() > max {
                        return Ok(false);
                    }
                }
                for req in &o.required {
                    if !map.contains_key(req) {
                        return Ok(false);
                    }
                }
                for (k, v) in map {
                    let mut matched = false;
                    if let Some(&prop_id) = o.properties.get(k) {
                        matched = true;
                        if !self.value_matches_raw(v, prop_id, depth + 1)? {
                            return Ok(false);
                        }
                    }
                    for (pat, &pat_id) in &o.pattern_properties {
                        if self.pattern_matches(pat, k)? {
                            matched = true;
                            if !self.value_matches_raw(v, pat_id, depth + 1)? {
                                return Ok(false);
                            }
                        }
                    }
                    if !matched && !self.value_matches_raw(v, o.additional_properties, depth + 1)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            RawNode::AnyOf(branches) => {
                for &b in branches {
                    if self.value_matches_raw(val, b, depth + 1)? {
                        return Ok(true);
                    }
                }
                Ok(false)
            }
            RawNode::OneOf(branches) => {
                let mut count = 0usize;
                for &b in branches {
                    if self.value_matches_raw(val, b, depth + 1)? {
                        count += 1;
                        if count > 1 {
                            return Ok(false);
                        }
                    }
                }
                Ok(count == 1)
            }
            RawNode::AllOf(parts) => {
                for &p in parts {
                    if !self.value_matches_raw(val, p, depth + 1)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            RawNode::Ref(_) => unreachable!("dereferenced iteratively above"),
        }
    }

    fn string_matches(&mut self, s: &str, c: &StringConstraint) -> Result<bool> {
        let char_len = s.chars().count();
        if let Some(min) = c.min_length {
            if char_len < min {
                return Ok(false);
            }
        }
        if let Some(max) = c.max_length {
            if char_len > max {
                return Ok(false);
            }
        }
        for &fmt in &c.formats {
            let dfa = ByteDfa::compile(fmt.regex_pattern(), RegexOptions::new(), self.limits)?;
            if !dfa.is_match(s.as_bytes()) {
                return Ok(false);
            }
        }
        for pat in &c.patterns {
            if !self.pattern_matches(pat, s)? {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

fn number_matches(d: &Decimal, c: &NumberConstraint, limits: Limits) -> Result<bool> {
    if let Some(lower) = &c.lower {
        match lower {
            Bound::Inclusive(lo) => {
                if d < lo {
                    return Ok(false);
                }
            }
            Bound::Exclusive(lo) => {
                if d <= lo {
                    return Ok(false);
                }
            }
        }
    }
    if let Some(upper) = &c.upper {
        match upper {
            Bound::Inclusive(hi) => {
                if d > hi {
                    return Ok(false);
                }
            }
            Bound::Exclusive(hi) => {
                if d >= hi {
                    return Ok(false);
                }
            }
        }
    }
    if let Some(step) = &c.multiple_of {
        let scale_gap = limits
            .max_dfa_states
            .clamp(64, Decimal::DEFAULT_MAX_SCALE_GAP);
        if !d.is_multiple_of(step, scale_gap)? {
            return Ok(false);
        }
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use std::str::FromStr;

    use super::*;
    use crate::schema::number::NumberBounds;
    use crate::schema::number::compile_number_dfa;
    use crate::schema::string::StringFormat;
    use crate::schema::string::compile_string_dfa;

    fn dec(s: &str) -> Decimal {
        Decimal::from_str(s).unwrap()
    }

    fn resolve_node(ir: &SchemaIr, mut id: SchemaNodeId) -> &SchemaNode {
        let mut steps = 0usize;
        while steps < ir.len() {
            match ir.node(id) {
                SchemaNode::Ref(next) if *next != id => {
                    id = *next;
                    steps += 1;
                }
                other => return other,
            }
        }
        ir.node(id)
    }

    #[test]
    fn boolean_schemas_normalize_to_any_and_never() {
        let opts = SchemaOptions::new();
        let limits = Limits::new();

        let t = compile_schema_ir("true", &opts, limits).unwrap();
        assert_eq!(t.root_node(), &SchemaNode::Any);

        let f = compile_schema_ir("false", &opts, limits).unwrap();
        assert_eq!(f.root_node(), &SchemaNode::Never);
    }

    #[test]
    fn all_of_numeric_intersection_merges_integer_bounds_and_lcm_multiple_of() {
        let schema = r#"{
            "allOf": [
                {"type": "number", "minimum": 0.6, "multipleOf": 0.2},
                {"type": "integer", "maximum": 10, "multipleOf": 0.3}
            ]
        }"#;
        let ir = compile_schema_ir(schema, &SchemaOptions::new(), Limits::new()).unwrap();
        let SchemaNode::Integer(c) = resolve_node(&ir, ir.root()) else {
            panic!("expected Integer node, got {:?}", ir.root_node());
        };
        assert_eq!(c.lower, Some(Bound::Inclusive(dec("0.6"))));
        assert_eq!(c.upper, Some(Bound::Inclusive(dec("10"))));
        assert_eq!(c.multiple_of, Some(dec("0.6")));

        // Integer multiple of 0.6 => integer multiple of lcm(0.6, 1) = 3 in [1, 10] => {3, 6, 9}.
        let dfa = compile_number_dfa(c, Limits::new()).unwrap();
        assert!(dfa.is_match(b"3"));
        assert!(dfa.is_match(b"6"));
        assert!(dfa.is_match(b"9"));
        assert!(!dfa.is_match(b"0"));
        assert!(!dfa.is_match(b"2"));
        assert!(!dfa.is_match(b"12"));
    }

    #[test]
    fn unsatisfiable_all_of_numeric_interval_collapses_to_never() {
        let schema = r#"{
            "allOf": [
                {"type": "integer", "minimum": 10},
                {"type": "integer", "maximum": 5}
            ]
        }"#;
        let ir = compile_schema_ir(schema, &SchemaOptions::new(), Limits::new()).unwrap();
        assert_eq!(resolve_node(&ir, ir.root()), &SchemaNode::Never);
    }

    #[test]
    fn default_number_bounds_apply_post_intersection_without_breaking_all_of() {
        let schema = r#"{
            "allOf": [
                {"type": "integer", "minimum": 5000},
                {"maximum": 10000}
            ]
        }"#;
        let opts = SchemaOptions::new().with_default_number_bounds(
            NumberBounds::new()
                .with_minimum(Decimal::from_i64(-1000))
                .with_maximum(Decimal::from_i64(1000)),
        );
        let ir = compile_schema_ir(schema, &opts, Limits::new()).unwrap();
        let SchemaNode::Integer(c) = resolve_node(&ir, ir.root()) else {
            panic!("expected Integer node, got {:?}", ir.root_node());
        };
        assert_eq!(c.lower, Some(Bound::Inclusive(dec("5000"))));
        assert_eq!(c.upper, Some(Bound::Inclusive(dec("10000"))));
        assert!(c.default_bounds.is_some());

        let dfa = compile_number_dfa(c, Limits::new()).unwrap();
        assert!(dfa.is_match(b"5000"));
        assert!(dfa.is_match(b"7500"));
        assert!(dfa.is_match(b"10000"));
        assert!(!dfa.is_match(b"1000"));
    }

    #[test]
    fn string_intersection_combines_length_bounds_multiple_patterns_and_formats() {
        let schema = r#"{
            "allOf": [
                {"type": "string", "minLength": 4, "pattern": "^[a-z0-9-]+$"},
                {"type": "string", "maxLength": 12, "pattern": "foo", "format": "hostname"}
            ]
        }"#;
        let ir = compile_schema_ir(schema, &SchemaOptions::new(), Limits::new()).unwrap();
        let SchemaNode::String(c) = resolve_node(&ir, ir.root()) else {
            panic!("expected String node, got {:?}", ir.root_node());
        };
        assert_eq!(c.min_length, Some(4));
        assert_eq!(c.max_length, Some(12));
        assert_eq!(c.patterns.len(), 2);
        assert_eq!(c.formats, vec![StringFormat::Hostname]);

        let dfa = compile_string_dfa(c, Limits::new()).unwrap();
        assert!(dfa.is_match(br#""foo1""#));
        assert!(dfa.is_match(br#""my-foo-9""#));
        assert!(!dfa.is_match(br#""foo""#));
        assert!(!dfa.is_match(br#""bar123""#));
        assert!(!dfa.is_match(br#""-foo1""#));
    }

    #[test]
    fn properties_intersect_with_matching_pattern_properties() {
        let schema = r#"{
            "type": "object",
            "properties": {
                "x_count": {"type": "integer", "minimum": 0},
                "name": {"type": "string"}
            },
            "patternProperties": {
                "^x_": {"maximum": 10}
            },
            "required": ["x_count"]
        }"#;
        let ir = compile_schema_ir(schema, &SchemaOptions::new(), Limits::new()).unwrap();
        let SchemaNode::Object(obj) = resolve_node(&ir, ir.root()) else {
            panic!("expected Object node, got {:?}", ir.root_node());
        };
        let x_node = resolve_node(&ir, obj.properties["x_count"]);
        let SchemaNode::Integer(c) = x_node else {
            panic!("expected Integer for x_count, got {x_node:?}");
        };
        assert_eq!(c.lower, Some(Bound::Inclusive(dec("0"))));
        assert_eq!(c.upper, Some(Bound::Inclusive(dec("10"))));
        assert!(matches!(
            resolve_node(&ir, obj.properties["name"]),
            SchemaNode::String(_)
        ));
    }

    #[test]
    fn disjoint_and_overlapping_pattern_properties_across_intersected_objects_are_sound() {
        // Disjoint patterns with `additionalProperties: false` must both collapse to `Never`.
        let disjoint = r#"{
            "allOf": [
                {
                    "type": "object",
                    "patternProperties": {"^a": {"type": "string"}},
                    "additionalProperties": false
                },
                {
                    "type": "object",
                    "patternProperties": {"^b": {"type": "integer"}},
                    "additionalProperties": false
                }
            ]
        }"#;
        let ir = compile_schema_ir(disjoint, &SchemaOptions::new(), Limits::new()).unwrap();
        let SchemaNode::Object(obj) = resolve_node(&ir, ir.root()) else {
            panic!("expected Object node, got {:?}", ir.root_node());
        };
        assert_eq!(
            resolve_node(&ir, obj.pattern_properties["^a"]),
            &SchemaNode::Never
        );
        assert_eq!(
            resolve_node(&ir, obj.pattern_properties["^b"]),
            &SchemaNode::Never
        );
        assert_eq!(
            resolve_node(&ir, obj.additional_properties),
            &SchemaNode::Never
        );

        // Required key not in `properties` retains its intersected schema in `properties`.
        let req_retention = r#"{
            "allOf": [
                {
                    "type": "object",
                    "patternProperties": {"^x_": {"type": "integer", "minimum": 1}},
                    "required": ["x_id"]
                },
                {
                    "type": "object",
                    "additionalProperties": {"maximum": 5}
                }
            ]
        }"#;
        let req_ir =
            compile_schema_ir(req_retention, &SchemaOptions::new(), Limits::new()).unwrap();
        let SchemaNode::Object(req_obj) = resolve_node(&req_ir, req_ir.root()) else {
            panic!("expected Object node");
        };
        let SchemaNode::Integer(x_id_c) = resolve_node(&req_ir, req_obj.properties["x_id"]) else {
            panic!("expected Integer for required x_id");
        };
        assert_eq!(x_id_c.lower, Some(Bound::Inclusive(dec("1"))));
        assert_eq!(x_id_c.upper, Some(Bound::Inclusive(dec("5"))));

        // Overlapping distinct patterns across intersected objects reject explicitly.
        let overlapping = r#"{
            "allOf": [
                {
                    "type": "object",
                    "patternProperties": {"^a": {"type": "string"}},
                    "additionalProperties": false
                },
                {
                    "type": "object",
                    "patternProperties": {"b$": {"type": "integer"}},
                    "additionalProperties": false
                }
            ]
        }"#;
        assert!(matches!(
            compile_schema_ir(overlapping, &SchemaOptions::new(), Limits::new()),
            Err(Error::InvalidSchema { .. })
        ));
    }

    #[test]
    fn cyclic_any_of_and_one_of_do_not_collapse_to_any_placeholder() {
        let cyclic_any = r##"{"anyOf": [{"$ref": "#"}, {"type": "string"}]}"##;
        let ir = compile_schema_ir(cyclic_any, &SchemaOptions::new(), Limits::new()).unwrap();
        let SchemaNode::AnyOf(branches) = ir.root_node() else {
            panic!("expected AnyOf, got {:?}", ir.root_node());
        };
        assert_eq!(branches.len(), 2);
        assert!(branches.contains(&ir.root()));
        assert!(
            branches
                .iter()
                .any(|&b| matches!(resolve_node(&ir, b), SchemaNode::String(_)))
        );

        let cyclic_one = r##"{"oneOf": [{"$ref": "#"}, false]}"##;
        let ir_one = compile_schema_ir(
            cyclic_one,
            &SchemaOptions::new().with_coerce_one_of(false),
            Limits::new(),
        )
        .unwrap();
        assert_eq!(ir_one.root_node(), &SchemaNode::Ref(ir_one.root()));
    }

    #[test]
    fn cyclic_ref_intersection_with_sibling_keywords_terminates_cleanly() {
        let schema = r##"{
            "$defs": {
                "Node": {
                    "type": "object",
                    "properties": {
                        "val": {"type": "integer"},
                        "next": {
                            "anyOf": [
                                {"type": "null"},
                                {
                                    "$ref": "#/$defs/Node",
                                    "properties": {
                                        "val": {"minimum": 0},
                                        "tag": {"type": "string"}
                                    },
                                    "required": ["tag"]
                                }
                            ]
                        }
                    },
                    "required": ["val"]
                }
            },
            "$ref": "#/$defs/Node"
        }"##;
        let ir = compile_schema_ir(schema, &SchemaOptions::new(), Limits::new()).unwrap();
        let SchemaNode::Object(root_obj) = resolve_node(&ir, ir.root()) else {
            panic!("expected root Object, got {:?}", ir.root_node());
        };
        assert!(root_obj.required.contains("val"));
        assert!(!root_obj.required.contains("tag"));

        let SchemaNode::AnyOf(branches) = resolve_node(&ir, root_obj.properties["next"]) else {
            panic!("expected AnyOf for next");
        };
        assert_eq!(branches.len(), 2);

        let child_obj = branches
            .iter()
            .find_map(|&b| match resolve_node(&ir, b) {
                SchemaNode::Object(o) => Some(o),
                _ => None,
            })
            .expect("expected intersected child Object branch");
        assert!(child_obj.required.contains("val"));
        assert!(child_obj.required.contains("tag"));
        let SchemaNode::Integer(val_c) = resolve_node(&ir, child_obj.properties["val"]) else {
            panic!("expected Integer for child.val");
        };
        assert_eq!(val_c.lower, Some(Bound::Inclusive(dec("0"))));
    }

    #[test]
    fn one_of_respects_coerce_one_of_preserves_duplicates_and_filters_enums() {
        let schema = r#"{
            "oneOf": [
                {"type": "string"},
                {"type": "integer"}
            ]
        }"#;
        let coerced = compile_schema_ir(
            schema,
            &SchemaOptions::new().with_coerce_one_of(true),
            Limits::new(),
        )
        .unwrap();
        assert!(matches!(
            resolve_node(&coerced, coerced.root()),
            SchemaNode::AnyOf(_)
        ));

        let preserved = compile_schema_ir(
            schema,
            &SchemaOptions::new().with_coerce_one_of(false),
            Limits::new(),
        )
        .unwrap();
        assert!(matches!(
            resolve_node(&preserved, preserved.root()),
            SchemaNode::OneOf(_)
        ));

        // Duplicate branches in `oneOf` with `coerce_one_of == false` are NOT deduplicated.
        let dup_one_of = r#"{"oneOf": [{"type": "string"}, {"type": "string"}]}"#;
        let dup_ir = compile_schema_ir(
            dup_one_of,
            &SchemaOptions::new().with_coerce_one_of(false),
            Limits::new(),
        )
        .unwrap();
        let SchemaNode::OneOf(dup_branches) = resolve_node(&dup_ir, dup_ir.root()) else {
            panic!(
                "expected OneOf with 2 duplicate branches, got {:?}",
                dup_ir.root_node()
            );
        };
        assert_eq!(dup_branches.len(), 2);

        // Enum intersected with integer >= 2 filters down to a single Const(3).
        let enum_schema = r#"{
            "allOf": [
                {"enum": ["a", 1, 2.5, 3]},
                {"type": "integer", "minimum": 2}
            ]
        }"#;
        let filtered =
            compile_schema_ir(enum_schema, &SchemaOptions::new(), Limits::new()).unwrap();
        assert_eq!(
            resolve_node(&filtered, filtered.root()),
            &SchemaNode::Const(JsonValue::Number(dec("3")))
        );
    }

    #[test]
    fn tuple_and_prefix_items_array_intersection_caps_bounds_and_collapses_impossible() {
        let schema = r#"{
            "allOf": [
                {
                    "type": "array",
                    "prefixItems": [{"type": "integer", "minimum": 1}, {"type": "string"}],
                    "items": false
                },
                {
                    "type": "array",
                    "items": {"type": "integer", "maximum": 5}
                }
            ]
        }"#;
        let ir = compile_schema_ir(schema, &SchemaOptions::new(), Limits::new()).unwrap();
        let SchemaNode::Array(arr) = resolve_node(&ir, ir.root()) else {
            panic!("expected Array node, got {:?}", ir.root_node());
        };
        assert_eq!(arr.prefix_items.len(), 1);
        assert_eq!(arr.max_items, Some(1));
        assert_eq!(resolve_node(&ir, arr.items), &SchemaNode::Never);
    }
}
