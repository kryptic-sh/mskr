//! Compile-time and step-time resource limits for grammar compilation and masking.

/// Resource budgets enforced during grammar compilation and per-step masking.
///
/// All limits default to values large enough for typical tool-calling and JSON Schema
/// workloads while bounding work on adversarial or deeply nested inputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits {
    /// Maximum abstract work units allowed while compiling a grammar or schema.
    pub max_compile_fuel: usize,
    /// Maximum abstract work units allowed during a single masker step or mask computation.
    pub max_step_fuel: usize,
    /// Maximum number of states permitted in a compiled byte DFA.
    pub max_dfa_states: usize,
    /// Maximum nesting depth permitted when walking a JSON Schema or grammar AST.
    pub max_schema_depth: usize,
    /// Maximum total JSON values permitted inside a single JSON Schema document.
    pub max_json_values: usize,
    /// Maximum number of `$ref` edges permitted in a JSON Schema document.
    pub max_refs: usize,
    /// Maximum scaled integer modulus permitted for `multipleOf` remainder automata.
    pub max_multiple_of_divisor: usize,
}

impl Limits {
    /// Default value for [`Self::max_compile_fuel`].
    pub const DEFAULT_MAX_COMPILE_FUEL: usize = 1_000_000;
    /// Default value for [`Self::max_step_fuel`].
    pub const DEFAULT_MAX_STEP_FUEL: usize = 4_000_000;
    /// Default value for [`Self::max_dfa_states`].
    pub const DEFAULT_MAX_DFA_STATES: usize = 65_536;
    /// Default value for [`Self::max_schema_depth`].
    pub const DEFAULT_MAX_SCHEMA_DEPTH: usize = 256;
    /// Default value for [`Self::max_json_values`].
    pub const DEFAULT_MAX_JSON_VALUES: usize = 100_000;
    /// Default value for [`Self::max_refs`].
    pub const DEFAULT_MAX_REFS: usize = 1_000;
    /// Default value for [`Self::max_multiple_of_divisor`].
    pub const DEFAULT_MAX_MULTIPLE_OF_DIVISOR: usize = 65_536;

    /// Creates a [`Limits`] instance initialized with the crate's safe defaults.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            max_compile_fuel: Self::DEFAULT_MAX_COMPILE_FUEL,
            max_step_fuel: Self::DEFAULT_MAX_STEP_FUEL,
            max_dfa_states: Self::DEFAULT_MAX_DFA_STATES,
            max_schema_depth: Self::DEFAULT_MAX_SCHEMA_DEPTH,
            max_json_values: Self::DEFAULT_MAX_JSON_VALUES,
            max_refs: Self::DEFAULT_MAX_REFS,
            max_multiple_of_divisor: Self::DEFAULT_MAX_MULTIPLE_OF_DIVISOR,
        }
    }

    /// Sets [`Self::max_compile_fuel`].
    #[must_use]
    pub const fn with_max_compile_fuel(mut self, value: usize) -> Self {
        self.max_compile_fuel = value;
        self
    }

    /// Sets [`Self::max_step_fuel`].
    #[must_use]
    pub const fn with_max_step_fuel(mut self, value: usize) -> Self {
        self.max_step_fuel = value;
        self
    }

    /// Sets [`Self::max_dfa_states`].
    #[must_use]
    pub const fn with_max_dfa_states(mut self, value: usize) -> Self {
        self.max_dfa_states = value;
        self
    }

    /// Sets [`Self::max_schema_depth`].
    #[must_use]
    pub const fn with_max_schema_depth(mut self, value: usize) -> Self {
        self.max_schema_depth = value;
        self
    }

    /// Sets [`Self::max_json_values`].
    #[must_use]
    pub const fn with_max_json_values(mut self, value: usize) -> Self {
        self.max_json_values = value;
        self
    }

    /// Sets [`Self::max_refs`].
    #[must_use]
    pub const fn with_max_refs(mut self, value: usize) -> Self {
        self.max_refs = value;
        self
    }

    /// Sets [`Self::max_multiple_of_divisor`].
    #[must_use]
    pub const fn with_max_multiple_of_divisor(mut self, value: usize) -> Self {
        self.max_multiple_of_divisor = value;
        self
    }
}

impl Default for Limits {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_limits_match_constants() {
        let limits = Limits::default();
        assert_eq!(limits, Limits::new());
        assert_eq!(limits.max_compile_fuel, Limits::DEFAULT_MAX_COMPILE_FUEL);
        assert_eq!(limits.max_step_fuel, Limits::DEFAULT_MAX_STEP_FUEL);
        assert_eq!(limits.max_dfa_states, Limits::DEFAULT_MAX_DFA_STATES);
        assert_eq!(limits.max_schema_depth, Limits::DEFAULT_MAX_SCHEMA_DEPTH);
        assert_eq!(limits.max_json_values, Limits::DEFAULT_MAX_JSON_VALUES);
        assert_eq!(limits.max_refs, Limits::DEFAULT_MAX_REFS);
        assert_eq!(
            limits.max_multiple_of_divisor,
            Limits::DEFAULT_MAX_MULTIPLE_OF_DIVISOR
        );
    }

    #[test]
    fn builder_methods_override_individual_fields() {
        let limits = Limits::new()
            .with_max_compile_fuel(10)
            .with_max_step_fuel(20)
            .with_max_dfa_states(30)
            .with_max_schema_depth(40)
            .with_max_json_values(50)
            .with_max_refs(60)
            .with_max_multiple_of_divisor(70);

        assert_eq!(limits.max_compile_fuel, 10);
        assert_eq!(limits.max_step_fuel, 20);
        assert_eq!(limits.max_dfa_states, 30);
        assert_eq!(limits.max_schema_depth, 40);
        assert_eq!(limits.max_json_values, 50);
        assert_eq!(limits.max_refs, 60);
        assert_eq!(limits.max_multiple_of_divisor, 70);
    }
}
