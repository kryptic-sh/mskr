//! Iterative JSON Schema IR to [`Cfg`] compiler.
//!
//! Lowers a normalized [`SchemaIr`] into a [`Cfg`] (or splices it into an existing [`CfgBuilder`]
//! for Lark `%json` directives) without Rust call-stack recursion, preserving shared `$defs` and
//! cyclic `$ref`s as shared CFG nonterminals while enforcing [`Limits`].

mod object;

use std::collections::HashSet;

use crate::Error;
use crate::Limits;
use crate::Result;
use crate::cfg::Cfg;
use crate::cfg::CfgBuilder;
use crate::cfg::RuleId;
use crate::cfg::Symbol;
use crate::cfg::TerminalId;
use crate::regex::ByteDfa;
use crate::regex::RegexOptions;
use crate::schema::intersect::build_schema_ir;
use crate::schema::intersect::compile_schema_ir;
use crate::schema::ir::ArraySchema;
use crate::schema::ir::SchemaIr;
use crate::schema::ir::SchemaNode;
use crate::schema::ir::SchemaNodeId;
use crate::schema::ir::SchemaOptions;
use crate::schema::json::JsonValue;
use crate::schema::number::NumberBounds;
use crate::schema::number::NumberConstraint;
use crate::schema::number::compile_number_dfa;
use crate::schema::string::StringConstraint;
use crate::schema::string::compile_json_string_enum;
use crate::schema::string::compile_json_string_literal;
use crate::schema::string::compile_string_dfa;

/// Configuration options controlling JSON Schema compilation into a [`Cfg`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JsonSchemaOptions {
    /// Regular expression matching optional JSON structural whitespace around delimiters
    /// (`{`, `}`, `[`, `]`, `:`, `,`).
    ///
    /// Defaults to RFC 8259 whitespace (`"[ \\t\\n\\r]*"`). Set to `""` for compact JSON with no
    /// insignificant whitespace.
    pub whitespace_pattern: String,
    /// When `true` (default), `oneOf` is lowered as `anyOf` (matching standard LLM
    /// structured-output semantics); when `false`, multi-branch `oneOf` is rejected with
    /// [`Error::UnsupportedKeyword`].
    pub coerce_one_of: bool,
    /// Optional default [`NumberBounds`] applied to unconstrained numeric schemas *after* all
    /// `allOf`, `$ref`, and sibling intersections complete.
    pub default_number_bounds: Option<NumberBounds>,
}

impl JsonSchemaOptions {
    /// Default RFC 8259 structural whitespace pattern (`"[ \\t\\n\\r]*"`).
    pub const DEFAULT_WHITESPACE_PATTERN: &str = "[ \t\n\r]*";

    /// Creates [`JsonSchemaOptions`] with default settings.
    #[must_use]
    pub fn new() -> Self {
        Self {
            whitespace_pattern: Self::DEFAULT_WHITESPACE_PATTERN.to_owned(),
            coerce_one_of: true,
            default_number_bounds: None,
        }
    }

    /// Sets [`Self::whitespace_pattern`].
    #[must_use]
    pub fn with_whitespace_pattern(mut self, pattern: impl Into<String>) -> Self {
        self.whitespace_pattern = pattern.into();
        self
    }

    /// Sets [`Self::coerce_one_of`].
    #[must_use]
    pub const fn with_coerce_one_of(mut self, coerce: bool) -> Self {
        self.coerce_one_of = coerce;
        self
    }

    /// Sets [`Self::default_number_bounds`].
    #[must_use]
    pub fn with_default_number_bounds(mut self, bounds: NumberBounds) -> Self {
        self.default_number_bounds = Some(bounds);
        self
    }

    /// Projects the IR-level normalization options into [`SchemaOptions`].
    #[must_use]
    pub fn to_schema_options(&self) -> SchemaOptions {
        let mut opts = SchemaOptions::new().with_coerce_one_of(self.coerce_one_of);
        if let Some(bounds) = &self.default_number_bounds {
            opts = opts.with_default_number_bounds(bounds.clone());
        }
        opts
    }
}

impl Default for JsonSchemaOptions {
    fn default() -> Self {
        Self::new()
    }
}

/// Parses, validates, normalizes, and compiles a JSON Schema string into a [`Cfg`].
///
/// # Errors
///
/// Returns [`Error::InvalidSchema`], [`Error::UnsupportedKeyword`], [`Error::InvalidRegex`], or
/// [`Error::BudgetExceeded`] if the schema is invalid, unsatisfiable, uses unsupported features,
/// or exceeds `limits`.
pub fn compile_json_schema(
    input: &str,
    options: &JsonSchemaOptions,
    limits: Limits,
) -> Result<Cfg> {
    let ir = compile_schema_ir(input, &options.to_schema_options(), limits)?;
    compile_schema_ir_to_cfg(&ir, options, limits)
}

/// Validates, normalizes, and compiles an already-parsed [`JsonValue`] JSON Schema into a [`Cfg`].
///
/// # Errors
///
/// Returns [`Error::InvalidSchema`], [`Error::UnsupportedKeyword`], [`Error::InvalidRegex`], or
/// [`Error::BudgetExceeded`] if the schema is invalid, unsatisfiable, uses unsupported features,
/// or exceeds `limits`.
pub fn compile_json_schema_value(
    root: &JsonValue,
    options: &JsonSchemaOptions,
    limits: Limits,
) -> Result<Cfg> {
    let ir = build_schema_ir(root, &options.to_schema_options(), limits)?;
    compile_schema_ir_to_cfg(&ir, options, limits)
}

/// Compiles a normalized [`SchemaIr`] into a standalone [`Cfg`].
///
/// # Errors
///
/// Returns [`Error::InvalidSchema`] if the normalized root schema is unsatisfiable
/// ([`SchemaNode::Never`]), [`Error::InvalidRegex`] if `options.whitespace_pattern` or a schema
/// `pattern` is invalid, [`Error::UnsupportedKeyword`] if a multi-branch [`SchemaNode::OneOf`] is
/// encountered with `options.coerce_one_of == false`, or [`Error::BudgetExceeded`] if compilation
/// exceeds `limits`.
pub fn compile_schema_ir_to_cfg(
    ir: &SchemaIr,
    options: &JsonSchemaOptions,
    limits: Limits,
) -> Result<Cfg> {
    let mut cfg = CfgBuilder::new(limits);
    let root_rule = splice_schema_ir_into_cfg(ir, &mut cfg, options, limits)?;
    cfg.set_start(root_rule);
    cfg.build()
}

/// Parses, validates, normalizes, and splices a JSON Schema string into an existing
/// [`CfgBuilder`], returning the [`RuleId`] of the spliced schema's root nonterminal.
///
/// Used to wire Lark `%json <schema>` directives directly into the JSON Schema compiler.
///
/// # Errors
///
/// Returns [`Error::InvalidSchema`], [`Error::UnsupportedKeyword`], [`Error::InvalidRegex`], or
/// [`Error::BudgetExceeded`] if the schema is invalid, unsatisfiable, uses unsupported features,
/// or exceeds `limits`.
pub fn splice_json_schema_into_cfg(
    input: &str,
    cfg: &mut CfgBuilder,
    options: &JsonSchemaOptions,
    limits: Limits,
) -> Result<RuleId> {
    let ir = compile_schema_ir(input, &options.to_schema_options(), limits)?;
    splice_schema_ir_into_cfg(&ir, cfg, options, limits)
}

/// Splices a normalized [`SchemaIr`] into an existing [`CfgBuilder`], returning the [`RuleId`] of
/// the spliced schema's root nonterminal.
///
/// # Errors
///
/// Returns [`Error::InvalidSchema`] if the normalized root schema is unsatisfiable
/// ([`SchemaNode::Never`]), or [`Error::InvalidRegex`], [`Error::UnsupportedKeyword`], or
/// [`Error::BudgetExceeded`] if lowering fails or exceeds `limits`.
pub fn splice_schema_ir_into_cfg(
    ir: &SchemaIr,
    cfg: &mut CfgBuilder,
    options: &JsonSchemaOptions,
    limits: Limits,
) -> Result<RuleId> {
    if ir_node_is_never(ir, ir.root()) {
        return Err(Error::invalid_schema("schema is unsatisfiable"));
    }
    let mut compiler = SchemaCompiler::new(ir, cfg, options, limits)?;
    compiler.compile()
}

fn ir_node_is_never(ir: &SchemaIr, mut id: SchemaNodeId) -> bool {
    let mut steps = 0usize;
    while steps < ir.len() {
        match ir.node(id) {
            SchemaNode::Never => return true,
            SchemaNode::Ref(next) if *next != id => {
                id = *next;
                steps += 1;
            }
            _ => return false,
        }
    }
    false
}

pub(super) struct StructuralTerminals {
    pub(super) ws: Option<TerminalId>,
    pub(super) lbrace: TerminalId,
    pub(super) rbrace: TerminalId,
    pub(super) lbracket: TerminalId,
    pub(super) rbracket: TerminalId,
    pub(super) colon: TerminalId,
    pub(super) comma: TerminalId,
    pub(super) null_lit: TerminalId,
    pub(super) true_lit: TerminalId,
    pub(super) false_lit: TerminalId,
}

pub(super) struct SchemaCompiler<'a, 'b> {
    ir: &'a SchemaIr,
    cfg: &'b mut CfgBuilder,
    options: &'a JsonSchemaOptions,
    pub(super) limits: Limits,
    base_cfg_fuel: usize,
    fuel_used: usize,
    node_rules: Vec<Option<RuleId>>,
    pending: Vec<SchemaNodeId>,
    pub(super) term: StructuralTerminals,
    any_value_rule: Option<RuleId>,
    any_string_tid: Option<TerminalId>,
    synth_counter: usize,
}

impl<'a, 'b> SchemaCompiler<'a, 'b> {
    fn new(
        ir: &'a SchemaIr,
        cfg: &'b mut CfgBuilder,
        options: &'a JsonSchemaOptions,
        limits: Limits,
    ) -> Result<Self> {
        let base_cfg_fuel = cfg.fuel_used();
        let mut fuel_used = 0usize;
        let ws = if options.whitespace_pattern.is_empty() {
            None
        } else {
            let raw_dfa =
                ByteDfa::compile(&options.whitespace_pattern, RegexOptions::new(), limits)
                    .map_err(|err| normalize_fuel_err(err, limits.max_compile_fuel))?;
            // Structural JSON whitespace is always optional around delimiters (matching
            // `llguidance` / `infr` where `whitespace_pattern` is e.g. `[\x20\x0A\x0D\x09]{1,20}`).
            let opt_dfa = if raw_dfa.is_accepting(raw_dfa.start()) {
                raw_dfa
            } else {
                let opt_pattern = format!("({})?", options.whitespace_pattern);
                ByteDfa::compile(&opt_pattern, RegexOptions::new(), limits)
                    .map_err(|err| normalize_fuel_err(err, limits.max_compile_fuel))?
            };
            fuel_used = fuel_used.saturating_add(opt_dfa.state_count());
            if fuel_used > limits.max_compile_fuel {
                return Err(Error::budget_exceeded(
                    "max_compile_fuel",
                    limits.max_compile_fuel,
                ));
            }
            let tid = cfg
                .add_terminal_dfa(opt_dfa)
                .map_err(|err| normalize_fuel_err(err, limits.max_compile_fuel))?;
            Some(tid)
        };
        let lbrace = cfg
            .add_literal(b"{")
            .map_err(|err| normalize_fuel_err(err, limits.max_compile_fuel))?;
        let rbrace = cfg
            .add_literal(b"}")
            .map_err(|err| normalize_fuel_err(err, limits.max_compile_fuel))?;
        let lbracket = cfg
            .add_literal(b"[")
            .map_err(|err| normalize_fuel_err(err, limits.max_compile_fuel))?;
        let rbracket = cfg
            .add_literal(b"]")
            .map_err(|err| normalize_fuel_err(err, limits.max_compile_fuel))?;
        let colon = cfg
            .add_literal(b":")
            .map_err(|err| normalize_fuel_err(err, limits.max_compile_fuel))?;
        let comma = cfg
            .add_literal(b",")
            .map_err(|err| normalize_fuel_err(err, limits.max_compile_fuel))?;
        let null_lit = cfg
            .add_literal(b"null")
            .map_err(|err| normalize_fuel_err(err, limits.max_compile_fuel))?;
        let true_lit = cfg
            .add_literal(b"true")
            .map_err(|err| normalize_fuel_err(err, limits.max_compile_fuel))?;
        let false_lit = cfg
            .add_literal(b"false")
            .map_err(|err| normalize_fuel_err(err, limits.max_compile_fuel))?;

        let term = StructuralTerminals {
            ws,
            lbrace,
            rbrace,
            lbracket,
            rbracket,
            colon,
            comma,
            null_lit,
            true_lit,
            false_lit,
        };

        Ok(Self {
            ir,
            cfg,
            options,
            limits,
            base_cfg_fuel,
            fuel_used,
            node_rules: vec![None; ir.len()],
            pending: Vec::new(),
            term,
            any_value_rule: None,
            any_string_tid: None,
            synth_counter: 0,
        })
    }

    fn total_fuel(&self) -> usize {
        self.fuel_used
            .saturating_add(self.cfg.fuel_used().saturating_sub(self.base_cfg_fuel))
    }

    pub(super) fn consume_fuel(&mut self, units: usize) -> Result<()> {
        self.fuel_used = self.fuel_used.saturating_add(units);
        if self.total_fuel() > self.limits.max_compile_fuel {
            return Err(Error::budget_exceeded(
                "max_compile_fuel",
                self.limits.max_compile_fuel,
            ));
        }
        Ok(())
    }

    pub(super) fn remaining_limits(&self) -> Limits {
        let rem = self
            .limits
            .max_compile_fuel
            .saturating_sub(self.total_fuel());
        self.limits.with_max_compile_fuel(rem)
    }

    pub(super) fn fresh_rule(&mut self, prefix: &str) -> Result<RuleId> {
        let idx = self.synth_counter;
        self.synth_counter += 1;
        let name = format!("__js_{prefix}_{idx}");
        self.cfg
            .add_rule(name)
            .map_err(|err| normalize_fuel_err(err, self.limits.max_compile_fuel))
    }

    pub(super) fn add_prod(
        &mut self,
        lhs: RuleId,
        rhs: impl IntoIterator<Item = Symbol>,
    ) -> Result<()> {
        self.cfg
            .add_production(lhs, rhs)
            .map_err(|err| normalize_fuel_err(err, self.limits.max_compile_fuel))?;
        Ok(())
    }

    pub(super) fn add_dfa(&mut self, dfa: ByteDfa) -> Result<TerminalId> {
        self.consume_fuel(dfa.state_count())?;
        self.cfg
            .add_terminal_dfa(dfa)
            .map_err(|err| normalize_fuel_err(err, self.limits.max_compile_fuel))
    }

    pub(super) fn push_ws(&self, syms: &mut Vec<Symbol>) {
        if let Some(ws) = self.term.ws {
            syms.push(Symbol::Terminal(ws));
        }
    }

    pub(super) fn ensure_node_rule(&mut self, id: SchemaNodeId) -> Result<RuleId> {
        if let Some(rule) = self.node_rules[id.index()] {
            return Ok(rule);
        }
        let rule = self.fresh_rule(&format!("n{}", id.0))?;
        self.node_rules[id.index()] = Some(rule);
        self.pending.push(id);
        Ok(rule)
    }

    pub(super) fn is_never(&self, id: SchemaNodeId) -> bool {
        ir_node_is_never(self.ir, id)
    }

    pub(super) fn any_string_terminal(&mut self) -> Result<TerminalId> {
        if let Some(tid) = self.any_string_tid {
            return Ok(tid);
        }
        let rem = self.remaining_limits();
        let dfa = compile_string_dfa(&StringConstraint::new(), rem)
            .map_err(|err| normalize_fuel_err(err, self.limits.max_compile_fuel))?;
        let tid = self.add_dfa(dfa)?;
        self.any_string_tid = Some(tid);
        Ok(tid)
    }

    fn ensure_any_value_rule(&mut self) -> Result<RuleId> {
        if let Some(rule) = self.any_value_rule {
            return Ok(rule);
        }

        let value = self.fresh_rule("any")?;
        self.any_value_rule = Some(value);

        let any_str = self.any_string_terminal()?;
        let mut num_constraint = NumberConstraint::number();
        if let Some(bounds) = &self.options.default_number_bounds {
            num_constraint = num_constraint.with_default_bounds(bounds.clone());
        }
        let rem = self.remaining_limits();
        let num_dfa = compile_number_dfa(&num_constraint, rem)
            .map_err(|err| normalize_fuel_err(err, self.limits.max_compile_fuel))?;
        let any_num = self.add_dfa(num_dfa)?;

        let array = self.fresh_rule("any_arr")?;
        let elements = self.fresh_rule("any_elems")?;
        let object = self.fresh_rule("any_obj")?;
        let members = self.fresh_rule("any_members")?;
        let pair = self.fresh_rule("any_pair")?;

        // value -> null | true | false | number | string | array | object
        self.add_prod(value, [Symbol::Terminal(self.term.null_lit)])?;
        self.add_prod(value, [Symbol::Terminal(self.term.true_lit)])?;
        self.add_prod(value, [Symbol::Terminal(self.term.false_lit)])?;
        self.add_prod(value, [Symbol::Terminal(any_num)])?;
        self.add_prod(value, [Symbol::Terminal(any_str)])?;
        self.add_prod(value, [Symbol::NonTerminal(array)])?;
        self.add_prod(value, [Symbol::NonTerminal(object)])?;

        // array -> "[" ws "]" | "[" ws elements ws "]"
        let mut empty_arr = vec![Symbol::Terminal(self.term.lbracket)];
        self.push_ws(&mut empty_arr);
        empty_arr.push(Symbol::Terminal(self.term.rbracket));
        self.add_prod(array, empty_arr)?;

        let mut full_arr = vec![Symbol::Terminal(self.term.lbracket)];
        self.push_ws(&mut full_arr);
        full_arr.push(Symbol::NonTerminal(elements));
        self.push_ws(&mut full_arr);
        full_arr.push(Symbol::Terminal(self.term.rbracket));
        self.add_prod(array, full_arr)?;

        // elements -> value | value ws "," ws elements
        self.add_prod(elements, [Symbol::NonTerminal(value)])?;
        let mut elem_rec = vec![Symbol::NonTerminal(value)];
        self.push_ws(&mut elem_rec);
        elem_rec.push(Symbol::Terminal(self.term.comma));
        self.push_ws(&mut elem_rec);
        elem_rec.push(Symbol::NonTerminal(elements));
        self.add_prod(elements, elem_rec)?;

        // object -> "{" ws "}" | "{" ws members ws "}"
        let mut empty_obj = vec![Symbol::Terminal(self.term.lbrace)];
        self.push_ws(&mut empty_obj);
        empty_obj.push(Symbol::Terminal(self.term.rbrace));
        self.add_prod(object, empty_obj)?;

        let mut full_obj = vec![Symbol::Terminal(self.term.lbrace)];
        self.push_ws(&mut full_obj);
        full_obj.push(Symbol::NonTerminal(members));
        self.push_ws(&mut full_obj);
        full_obj.push(Symbol::Terminal(self.term.rbrace));
        self.add_prod(object, full_obj)?;

        // members -> pair | pair ws "," ws members
        self.add_prod(members, [Symbol::NonTerminal(pair)])?;
        let mut mem_rec = vec![Symbol::NonTerminal(pair)];
        self.push_ws(&mut mem_rec);
        mem_rec.push(Symbol::Terminal(self.term.comma));
        self.push_ws(&mut mem_rec);
        mem_rec.push(Symbol::NonTerminal(members));
        self.add_prod(members, mem_rec)?;

        // pair -> any_str ws ":" ws value
        let mut pair_rhs = vec![Symbol::Terminal(any_str)];
        self.push_ws(&mut pair_rhs);
        pair_rhs.push(Symbol::Terminal(self.term.colon));
        self.push_ws(&mut pair_rhs);
        pair_rhs.push(Symbol::NonTerminal(value));
        self.add_prod(pair, pair_rhs)?;

        Ok(value)
    }

    fn compile(&mut self) -> Result<RuleId> {
        let root_rule = self.ensure_node_rule(self.ir.root())?;
        while let Some(node_id) = self.pending.pop() {
            self.consume_fuel(1)?;
            let Some(rule) = self.node_rules[node_id.index()] else {
                continue;
            };
            self.lower_node(node_id, rule)?;
        }
        Ok(root_rule)
    }

    fn lower_node(&mut self, node_id: SchemaNodeId, rule: RuleId) -> Result<()> {
        match self.ir.node(node_id) {
            SchemaNode::Never => Ok(()),
            SchemaNode::Any => {
                let any_rule = self.ensure_any_value_rule()?;
                self.add_prod(rule, [Symbol::NonTerminal(any_rule)])
            }
            SchemaNode::Null => self.add_prod(rule, [Symbol::Terminal(self.term.null_lit)]),
            SchemaNode::Bool => {
                self.add_prod(rule, [Symbol::Terminal(self.term.true_lit)])?;
                self.add_prod(rule, [Symbol::Terminal(self.term.false_lit)])
            }
            SchemaNode::Const(val) => self.lower_const_value(val, rule),
            SchemaNode::Enum(values) => self.lower_enum(values, rule),
            SchemaNode::Integer(constraint) | SchemaNode::Number(constraint) => {
                let rem = self.remaining_limits();
                let dfa = compile_number_dfa(constraint, rem)
                    .map_err(|err| normalize_fuel_err(err, self.limits.max_compile_fuel))?;
                if !dfa.is_empty() {
                    let tid = self.add_dfa(dfa)?;
                    self.add_prod(rule, [Symbol::Terminal(tid)])?;
                }
                Ok(())
            }
            SchemaNode::String(constraint) => {
                let rem = self.remaining_limits();
                let dfa = compile_string_dfa(constraint, rem)
                    .map_err(|err| normalize_fuel_err(err, self.limits.max_compile_fuel))?;
                if !dfa.is_empty() {
                    let tid = self.add_dfa(dfa)?;
                    self.add_prod(rule, [Symbol::Terminal(tid)])?;
                }
                Ok(())
            }
            SchemaNode::Array(array) => self.lower_array(array, rule),
            SchemaNode::Object(object) => self.lower_object(object, rule),
            SchemaNode::AnyOf(branches) => self.lower_any_of(branches, rule),
            SchemaNode::OneOf(branches) => {
                if self.options.coerce_one_of {
                    return self.lower_any_of(branches, rule);
                }
                match branches.len() {
                    0 => Ok(()),
                    1 => {
                        let target = branches[0];
                        if !self.is_never(target) {
                            let target_rule = self.ensure_node_rule(target)?;
                            self.add_prod(rule, [Symbol::NonTerminal(target_rule)])?;
                        }
                        Ok(())
                    }
                    _ => Err(Error::unsupported_keyword(
                        "oneOf",
                        "strict `oneOf` with `coerce_one_of = false` cannot be lowered to a CFG; \
                         enable `coerce_one_of` to treat `oneOf` as `anyOf`",
                    )),
                }
            }
            SchemaNode::Ref(target) => {
                if *target == node_id {
                    return Ok(());
                }
                let target_rule = self.ensure_node_rule(*target)?;
                self.add_prod(rule, [Symbol::NonTerminal(target_rule)])
            }
        }
    }

    fn lower_any_of(&mut self, branches: &[SchemaNodeId], rule: RuleId) -> Result<()> {
        let mut seen = HashSet::with_capacity(branches.len());
        for &branch in branches {
            self.consume_fuel(1)?;
            if self.is_never(branch) || !seen.insert(branch) {
                continue;
            }
            let b_rule = self.ensure_node_rule(branch)?;
            self.add_prod(rule, [Symbol::NonTerminal(b_rule)])?;
        }
        Ok(())
    }

    fn lower_enum(&mut self, values: &[JsonValue], rule: RuleId) -> Result<()> {
        if values.is_empty() {
            return Ok(());
        }
        if values.iter().all(|v| v.as_str().is_some()) {
            let strs: Vec<&str> = values.iter().filter_map(JsonValue::as_str).collect();
            let rem = self.remaining_limits();
            let dfa = compile_json_string_enum(&strs, rem)
                .map_err(|err| normalize_fuel_err(err, self.limits.max_compile_fuel))?;
            if !dfa.is_empty() {
                let tid = self.add_dfa(dfa)?;
                self.add_prod(rule, [Symbol::Terminal(tid)])?;
            }
            return Ok(());
        }
        for val in values {
            self.consume_fuel(1)?;
            self.lower_const_value(val, rule)?;
        }
        Ok(())
    }

    /// Lowers a concrete [`JsonValue`] iteratively into productions on `root_rule`, allowing
    /// configured whitespace around structural array/object delimiters.
    fn lower_const_value(&mut self, root_val: &JsonValue, root_rule: RuleId) -> Result<()> {
        let mut work: Vec<(&JsonValue, RuleId)> = vec![(root_val, root_rule)];
        while let Some((val, target_rule)) = work.pop() {
            self.consume_fuel(1)?;
            match val {
                JsonValue::Null => {
                    self.add_prod(target_rule, [Symbol::Terminal(self.term.null_lit)])?;
                }
                JsonValue::Bool(true) => {
                    self.add_prod(target_rule, [Symbol::Terminal(self.term.true_lit)])?;
                }
                JsonValue::Bool(false) => {
                    self.add_prod(target_rule, [Symbol::Terminal(self.term.false_lit)])?;
                }
                JsonValue::Number(d) => {
                    let text = d.to_string();
                    let tid = self
                        .cfg
                        .add_literal(text.as_bytes())
                        .map_err(|err| normalize_fuel_err(err, self.limits.max_compile_fuel))?;
                    self.add_prod(target_rule, [Symbol::Terminal(tid)])?;
                }
                JsonValue::String(s) => {
                    let rem = self.remaining_limits();
                    let dfa = compile_json_string_literal(s, rem)
                        .map_err(|err| normalize_fuel_err(err, self.limits.max_compile_fuel))?;
                    let tid = self.add_dfa(dfa)?;
                    self.add_prod(target_rule, [Symbol::Terminal(tid)])?;
                }
                JsonValue::Array(items) => {
                    let mut rhs = vec![Symbol::Terminal(self.term.lbracket)];
                    self.push_ws(&mut rhs);
                    for (idx, item) in items.iter().enumerate() {
                        if idx > 0 {
                            self.push_ws(&mut rhs);
                            rhs.push(Symbol::Terminal(self.term.comma));
                            self.push_ws(&mut rhs);
                        }
                        let child_rule = self.fresh_rule("c_elem")?;
                        rhs.push(Symbol::NonTerminal(child_rule));
                        work.push((item, child_rule));
                    }
                    if !items.is_empty() {
                        self.push_ws(&mut rhs);
                    }
                    rhs.push(Symbol::Terminal(self.term.rbracket));
                    self.add_prod(target_rule, rhs)?;
                }
                JsonValue::Object(map) => {
                    let mut rhs = vec![Symbol::Terminal(self.term.lbrace)];
                    self.push_ws(&mut rhs);
                    for (idx, (k, v)) in map.iter().enumerate() {
                        if idx > 0 {
                            self.push_ws(&mut rhs);
                            rhs.push(Symbol::Terminal(self.term.comma));
                            self.push_ws(&mut rhs);
                        }
                        let rem = self.remaining_limits();
                        let key_dfa = compile_json_string_literal(k, rem)
                            .map_err(|err| normalize_fuel_err(err, self.limits.max_compile_fuel))?;
                        let key_tid = self.add_dfa(key_dfa)?;
                        rhs.push(Symbol::Terminal(key_tid));
                        self.push_ws(&mut rhs);
                        rhs.push(Symbol::Terminal(self.term.colon));
                        self.push_ws(&mut rhs);
                        let val_rule = self.fresh_rule("c_val")?;
                        rhs.push(Symbol::NonTerminal(val_rule));
                        work.push((v, val_rule));
                    }
                    if !map.is_empty() {
                        self.push_ws(&mut rhs);
                    }
                    rhs.push(Symbol::Terminal(self.term.rbrace));
                    self.add_prod(target_rule, rhs)?;
                }
            }
        }
        Ok(())
    }

    fn lower_array(&mut self, array: &ArraySchema, rule: RuleId) -> Result<()> {
        // Compute effective maximum length taking `Never` prefix/tail schemas into account.
        let mut effective_max = array.max_items;
        let mut valid_prefix_len = array.prefix_items.len();
        for (idx, &item_id) in array.prefix_items.iter().enumerate() {
            if self.is_never(item_id) {
                valid_prefix_len = idx;
                effective_max = Some(effective_max.map_or(idx, |m| m.min(idx)));
                break;
            }
        }
        let tail_never = valid_prefix_len < array.prefix_items.len() || self.is_never(array.items);
        if tail_never {
            effective_max =
                Some(effective_max.map_or(valid_prefix_len, |m| m.min(valid_prefix_len)));
        }

        let min = array.min_items;
        if let Some(max) = effective_max {
            if max < min {
                return Ok(());
            }
        }

        if min == 0 {
            let mut empty_rhs = vec![Symbol::Terminal(self.term.lbracket)];
            self.push_ws(&mut empty_rhs);
            empty_rhs.push(Symbol::Terminal(self.term.rbracket));
            self.add_prod(rule, empty_rhs)?;
        }

        if effective_max == Some(0) {
            return Ok(());
        }

        let prefix_rules: Vec<RuleId> = array.prefix_items[..valid_prefix_len]
            .iter()
            .map(|&id| self.ensure_node_rule(id))
            .collect::<Result<Vec<_>>>()?;

        let elem_rule_at = |idx: usize, tail_rule: Option<RuleId>| -> RuleId {
            if idx < prefix_rules.len() {
                prefix_rules[idx]
            } else {
                tail_rule.expect("tail_rule is always present when idx >= prefix_rules.len()")
            }
        };

        match effective_max {
            Some(hi) => {
                self.consume_fuel(hi)?;
                let tail_rule = if hi > prefix_rules.len() {
                    Some(self.ensure_node_rule(array.items)?)
                } else {
                    None
                };

                let mut chain: Vec<RuleId> = Vec::with_capacity(hi);
                for _ in 0..hi {
                    chain.push(self.fresh_rule("arr_pos")?);
                }
                for idx in (0..hi).rev() {
                    let elem = elem_rule_at(idx, tail_rule);
                    if idx + 1 >= min {
                        self.add_prod(chain[idx], [Symbol::NonTerminal(elem)])?;
                    }
                    if idx + 1 < hi {
                        let mut rhs = vec![Symbol::NonTerminal(elem)];
                        self.push_ws(&mut rhs);
                        rhs.push(Symbol::Terminal(self.term.comma));
                        self.push_ws(&mut rhs);
                        rhs.push(Symbol::NonTerminal(chain[idx + 1]));
                        self.add_prod(chain[idx], rhs)?;
                    }
                }

                let mut full_rhs = vec![Symbol::Terminal(self.term.lbracket)];
                self.push_ws(&mut full_rhs);
                full_rhs.push(Symbol::NonTerminal(chain[0]));
                self.push_ws(&mut full_rhs);
                full_rhs.push(Symbol::Terminal(self.term.rbracket));
                self.add_prod(rule, full_rhs)?;
            }
            None => {
                let tail_rule = self.ensure_node_rule(array.items)?;
                let k = prefix_rules.len().max(min);
                if k == 0 {
                    // Unbounded array with no prefixItems and minItems == 0.
                    let elems = self.fresh_rule("arr_elems")?;
                    self.add_prod(elems, [Symbol::NonTerminal(tail_rule)])?;
                    let mut rec = vec![Symbol::NonTerminal(tail_rule)];
                    self.push_ws(&mut rec);
                    rec.push(Symbol::Terminal(self.term.comma));
                    self.push_ws(&mut rec);
                    rec.push(Symbol::NonTerminal(elems));
                    self.add_prod(elems, rec)?;

                    let mut full_rhs = vec![Symbol::Terminal(self.term.lbracket)];
                    self.push_ws(&mut full_rhs);
                    full_rhs.push(Symbol::NonTerminal(elems));
                    self.push_ws(&mut full_rhs);
                    full_rhs.push(Symbol::Terminal(self.term.rbracket));
                    self.add_prod(rule, full_rhs)?;
                } else {
                    self.consume_fuel(k)?;
                    // `more_items -> ε | ws "," ws tail_rule more_items`
                    let more_items = self.fresh_rule("arr_more")?;
                    self.add_prod(more_items, [])?;
                    let mut more_rec = Vec::new();
                    self.push_ws(&mut more_rec);
                    more_rec.push(Symbol::Terminal(self.term.comma));
                    self.push_ws(&mut more_rec);
                    more_rec.push(Symbol::NonTerminal(tail_rule));
                    more_rec.push(Symbol::NonTerminal(more_items));
                    self.add_prod(more_items, more_rec)?;

                    let mut chain: Vec<RuleId> = Vec::with_capacity(k);
                    for _ in 0..k {
                        chain.push(self.fresh_rule("arr_pos")?);
                    }
                    // Last fixed index `k - 1` transitions into `more_items`.
                    let last_elem = elem_rule_at(k - 1, Some(tail_rule));
                    self.add_prod(
                        chain[k - 1],
                        [
                            Symbol::NonTerminal(last_elem),
                            Symbol::NonTerminal(more_items),
                        ],
                    )?;

                    for idx in (0..k - 1).rev() {
                        let elem = elem_rule_at(idx, Some(tail_rule));
                        if idx + 1 >= min {
                            self.add_prod(chain[idx], [Symbol::NonTerminal(elem)])?;
                        }
                        let mut rhs = vec![Symbol::NonTerminal(elem)];
                        self.push_ws(&mut rhs);
                        rhs.push(Symbol::Terminal(self.term.comma));
                        self.push_ws(&mut rhs);
                        rhs.push(Symbol::NonTerminal(chain[idx + 1]));
                        self.add_prod(chain[idx], rhs)?;
                    }

                    let mut full_rhs = vec![Symbol::Terminal(self.term.lbracket)];
                    self.push_ws(&mut full_rhs);
                    full_rhs.push(Symbol::NonTerminal(chain[0]));
                    self.push_ws(&mut full_rhs);
                    full_rhs.push(Symbol::Terminal(self.term.rbracket));
                    self.add_prod(rule, full_rhs)?;
                }
            }
        }

        Ok(())
    }
}

pub(super) fn normalize_fuel_err(err: Error, limit: usize) -> Error {
    match err {
        Error::BudgetExceeded {
            budget: "max_compile_fuel",
            ..
        } => Error::budget_exceeded("max_compile_fuel", limit),
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::CfgMasker;
    use crate::TokenId;
    use crate::TokenTrie;
    use crate::TokenTrieBuilder;

    fn byte_trie() -> (Arc<TokenTrie>, TokenId) {
        let mut tb = TokenTrieBuilder::new();
        for b in 0u8..=255 {
            tb.add_normal_token([b]).expect("byte");
        }
        let eos = tb.add_special_token("<|eos|>").expect("eos");
        tb.eos_ids(&[eos]);
        (Arc::new(tb.build().expect("trie")), eos)
    }

    fn accepts(cfg: &Arc<Cfg>, trie: &Arc<TokenTrie>, eos: TokenId, text: &str) -> bool {
        let mut masker =
            CfgMasker::new(Arc::clone(cfg), Arc::clone(trie), Limits::default()).expect("masker");
        for &b in text.as_bytes() {
            match masker.advance_token(TokenId::from(b)) {
                Ok(true) => {}
                Ok(false) | Err(_) => return false,
            }
        }
        masker.is_accepting() && matches!(masker.advance_token(eos), Ok(true))
    }

    #[test]
    fn primitives_const_enum_and_any_json_compile_and_match_accurately() {
        let (trie, eos) = byte_trie();

        let any_cfg = Arc::new(
            compile_json_schema("{}", &JsonSchemaOptions::default(), Limits::default())
                .expect("any"),
        );
        assert!(accepts(&any_cfg, &trie, eos, "null"));
        assert!(accepts(&any_cfg, &trie, eos, "true"));
        assert!(accepts(&any_cfg, &trie, eos, "false"));
        assert!(accepts(&any_cfg, &trie, eos, "-12.5e+2"));
        assert!(accepts(&any_cfg, &trie, eos, r#""hello""#));
        assert!(accepts(&any_cfg, &trie, eos, r#"[1, "a", {"k": [true]}]"#));
        assert!(!accepts(&any_cfg, &trie, eos, "{bad}"));

        let never_err =
            compile_json_schema("false", &JsonSchemaOptions::default(), Limits::default())
                .expect_err("unsatisfiable root schema must fail");
        assert!(matches!(never_err, Error::InvalidSchema { .. }));

        let const_cfg = Arc::new(
            compile_json_schema(
                r#"{"const": {"a": [1, true], "b": "hi"}}"#,
                &JsonSchemaOptions::default(),
                Limits::default(),
            )
            .expect("const"),
        );
        assert!(accepts(
            &const_cfg,
            &trie,
            eos,
            r#"{"a":[1,true],"b":"hi"}"#
        ));
        assert!(accepts(
            &const_cfg,
            &trie,
            eos,
            r#"{ "a" : [ 1 , true ] , "b" : "hi" }"#
        ));
        assert!(!accepts(
            &const_cfg,
            &trie,
            eos,
            r#"{"a":[2,true],"b":"hi"}"#
        ));

        let enum_cfg = Arc::new(
            compile_json_schema(
                r#"{"enum": ["red", "green", "blue"]}"#,
                &JsonSchemaOptions::default(),
                Limits::default(),
            )
            .expect("enum"),
        );
        assert!(accepts(&enum_cfg, &trie, eos, r#""red""#));
        assert!(accepts(&enum_cfg, &trie, eos, r#""blue""#));
        assert!(!accepts(&enum_cfg, &trie, eos, r#""yellow""#));
    }

    #[test]
    fn array_prefix_items_and_bounds_enforce_exact_lengths_and_types() {
        let (trie, eos) = byte_trie();
        let schema = r#"{
            "type": "array",
            "prefixItems": [{"type": "integer"}, {"type": "boolean"}],
            "items": {"type": "string"},
            "minItems": 1,
            "maxItems": 3
        }"#;
        let cfg = Arc::new(
            compile_json_schema(schema, &JsonSchemaOptions::default(), Limits::default())
                .expect("array"),
        );

        assert!(!accepts(&cfg, &trie, eos, "[]"));
        assert!(accepts(&cfg, &trie, eos, "[42]"));
        assert!(accepts(&cfg, &trie, eos, "[42, true]"));
        assert!(accepts(&cfg, &trie, eos, r#"[42, false, "ok"]"#));
        assert!(!accepts(&cfg, &trie, eos, r#"[42, false, "a", "b"]"#));
        assert!(!accepts(&cfg, &trie, eos, r#"["wrong"]"#));
        assert!(!accepts(&cfg, &trie, eos, r#"[42, "not_bool"]"#));

        // Unbounded array with minItems=2 and prefixItems.
        let unbounded_schema = r#"{
            "type": "array",
            "prefixItems": [{"type": "boolean"}],
            "items": {"type": "integer"},
            "minItems": 2
        }"#;
        let unbounded = Arc::new(
            compile_json_schema(
                unbounded_schema,
                &JsonSchemaOptions::default(),
                Limits::default(),
            )
            .expect("unbounded"),
        );
        assert!(!accepts(&unbounded, &trie, eos, "[true]"));
        assert!(accepts(&unbounded, &trie, eos, "[true, 1]"));
        assert!(accepts(&unbounded, &trie, eos, "[false, 1, 2, 3]"));
        assert!(!accepts(&unbounded, &trie, eos, "[1, 2]"));

        // Unsatisfiable minItems > maxItems is rejected at compile time.
        let impossible = compile_json_schema(
            r#"{"type": "array", "minItems": 4, "maxItems": 2}"#,
            &JsonSchemaOptions::default(),
            Limits::default(),
        )
        .expect_err("impossible array must fail");
        assert!(matches!(impossible, Error::InvalidSchema { .. }));
    }

    #[test]
    fn object_properties_pattern_properties_additional_and_count_bounds_work() {
        let (trie, eos) = byte_trie();
        let schema = r#"{
            "type": "object",
            "properties": {
                "a": {"type": "integer"},
                "b": {"type": "boolean"},
                "forbidden": false
            },
            "required": ["a"],
            "patternProperties": {
                "^x_": {"type": "integer"},
                "^bad_": false
            },
            "additionalProperties": {"type": "string"},
            "minProperties": 2,
            "maxProperties": 3
        }"#;
        let cfg = Arc::new(
            compile_json_schema(schema, &JsonSchemaOptions::default(), Limits::default())
                .expect("object"),
        );

        // Missing required "a" or fewer than minProperties=2.
        assert!(!accepts(&cfg, &trie, eos, "{}"));
        assert!(!accepts(&cfg, &trie, eos, r#"{"a": 1}"#));
        assert!(!accepts(&cfg, &trie, eos, r#"{"b": true, "c": "hi"}"#));

        // Valid 2- and 3-property objects.
        assert!(accepts(&cfg, &trie, eos, r#"{"a": 1, "b": true}"#));
        assert!(accepts(&cfg, &trie, eos, r#"{"a": 1, "x_1": 9}"#));
        assert!(accepts(&cfg, &trie, eos, r#"{"a": 1, "other": "ok"}"#));
        assert!(accepts(
            &cfg,
            &trie,
            eos,
            r#"{"a": 1, "b": false, "x_2": 7}"#
        ));

        // Pattern property value type mismatch: "x_1" must be integer, NOT string.
        assert!(!accepts(&cfg, &trie, eos, r#"{"a": 1, "x_1": "nope"}"#));
        // Forbidden property and forbidden patternProperty stay excluded from additionalProperties.
        assert!(!accepts(&cfg, &trie, eos, r#"{"a": 1, "forbidden": "ok"}"#));
        assert!(!accepts(&cfg, &trie, eos, r#"{"a": 1, "bad_1": "ok"}"#));
        // Additional property cannot re-use explicit property name "b" with string type.
        assert!(!accepts(&cfg, &trie, eos, r#"{"a": 1, "b": "not_bool"}"#));
        // Exceeds maxProperties=3.
        assert!(!accepts(
            &cfg,
            &trie,
            eos,
            r#"{"a": 1, "b": true, "c": "x", "d": "y"}"#
        ));
    }

    #[test]
    fn overlapping_pattern_properties_exclude_never_and_reject_unsound_live_overlaps() {
        let (trie, eos) = byte_trie();

        // A `Never`-typed pattern (`^x_bad_`) overlapping a live pattern (`^x_`) must exclude
        // matching keys from the live pattern.
        let never_overlap = r#"{
            "type": "object",
            "patternProperties": {
                "^x_": {"type": "integer"},
                "^x_bad_": false
            },
            "additionalProperties": false
        }"#;
        let cfg = Arc::new(
            compile_json_schema(
                never_overlap,
                &JsonSchemaOptions::default(),
                Limits::default(),
            )
            .expect("never overlap compiles"),
        );
        assert!(accepts(&cfg, &trie, eos, r#"{"x_ok": 1}"#));
        assert!(!accepts(&cfg, &trie, eos, r#"{"x_bad_1": 1}"#));

        // Two live overlapping `patternProperties` with distinct schemas must be rejected rather
        // than over-approximated as a union.
        let live_overlap = r#"{
            "type": "object",
            "patternProperties": {
                "^x_": {"type": "integer"},
                "foo$": {"type": "string"}
            }
        }"#;
        let err = compile_json_schema(
            live_overlap,
            &JsonSchemaOptions::default(),
            Limits::default(),
        )
        .expect_err("overlapping live patternProperties must fail");
        assert!(matches!(err, Error::InvalidSchema { .. }));

        // If the only overlapping key is covered by an explicit `properties` entry, the remaining
        // pattern DFAs are disjoint and compile cleanly (with `x_foo` intersected to `5..=10`).
        let resolved_overlap = r#"{
            "type": "object",
            "properties": {
                "x_foo": true
            },
            "patternProperties": {
                "^x_foo$": {"type": "integer", "minimum": 5},
                "^x_": {"type": "integer", "maximum": 10}
            },
            "additionalProperties": false
        }"#;
        let resolved_cfg = Arc::new(
            compile_json_schema(
                resolved_overlap,
                &JsonSchemaOptions::default(),
                Limits::default(),
            )
            .expect("disjoint after explicit property exclusion compiles"),
        );
        assert!(accepts(&resolved_cfg, &trie, eos, r#"{"x_foo": 7}"#));
        assert!(!accepts(&resolved_cfg, &trie, eos, r#"{"x_foo": 3}"#));
        assert!(accepts(&resolved_cfg, &trie, eos, r#"{"x_bar": 3}"#));
        assert!(!accepts(&resolved_cfg, &trie, eos, r#"{"x_bar": 11}"#));
    }

    #[test]
    fn recursive_defs_all_of_compact_whitespace_and_budgets_work() {
        let (trie, eos) = byte_trie();
        let tree_schema = r##"{
            "$defs": {
                "node": {
                    "type": "object",
                    "properties": {
                        "v": {
                            "allOf": [
                                {"type": "integer", "minimum": 0},
                                {"maximum": 10, "multipleOf": 2}
                            ]
                        },
                        "next": {"anyOf": [{"$ref": "#/$defs/node"}, {"type": "null"}]}
                    },
                    "required": ["v", "next"],
                    "additionalProperties": false
                }
            },
            "$ref": "#/$defs/node"
        }"##;
        let compact = JsonSchemaOptions::new().with_whitespace_pattern("");
        let cfg = Arc::new(
            compile_json_schema(tree_schema, &compact, Limits::default()).expect("recursive"),
        );

        assert!(accepts(&cfg, &trie, eos, r#"{"v":4,"next":null}"#));
        assert!(accepts(
            &cfg,
            &trie,
            eos,
            r#"{"v":0,"next":{"v":10,"next":null}}"#
        ));
        // Wrong key order violates declaration order ("v" before "next").
        assert!(!accepts(&cfg, &trie, eos, r#"{"next":null,"v":4}"#));
        // Odd integer violates `multipleOf: 2` from `allOf`.
        assert!(!accepts(&cfg, &trie, eos, r#"{"v":3,"next":null}"#));
        // Compact whitespace forbids spaces around `:`.
        assert!(!accepts(&cfg, &trie, eos, r#"{"v": 4, "next": null}"#));

        // `oneOf` coerces when `coerce_one_of == true` and errors when `false`.
        let one_of_schema = r#"{"oneOf": [{"type": "integer"}, {"type": "string"}]}"#;
        let coerced = Arc::new(
            compile_json_schema(
                one_of_schema,
                &JsonSchemaOptions::default(),
                Limits::default(),
            )
            .expect("coerced oneOf"),
        );
        assert!(accepts(&coerced, &trie, eos, "5"));
        assert!(accepts(&coerced, &trie, eos, r#""hi""#));

        let strict = JsonSchemaOptions::new().with_coerce_one_of(false);
        let err = compile_json_schema(one_of_schema, &strict, Limits::default())
            .expect_err("strict oneOf should fail");
        assert!(matches!(
            err,
            Error::UnsupportedKeyword { keyword, .. } if keyword == "oneOf"
        ));

        // Tight compile fuel returns BudgetExceeded cleanly.
        let tight = Limits::default().with_max_compile_fuel(20);
        let err = compile_json_schema(tree_schema, &JsonSchemaOptions::default(), tight)
            .expect_err("tight fuel should fail");
        assert!(matches!(
            err,
            Error::BudgetExceeded {
                budget: "max_compile_fuel",
                limit: 20
            }
        ));
    }
}
