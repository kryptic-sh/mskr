//! High-level grammar specification, compilation options, and shared [`CompiledGrammar`].

use std::sync::Arc;

use crate::Limits;
use crate::Result;
use crate::TokenTrie;
use crate::cfg::Cfg;
use crate::lark::LarkOptions;
use crate::lark::compile_lark_with_json_hook;
use crate::masker::Masker;
use crate::regex::ByteDfa;
use crate::regex::RegexOptions;
use crate::schema::JsonSchemaOptions;
use crate::schema::compile_json_schema;
use crate::schema::splice_json_schema_into_cfg;

/// High-level grammar input accepted by [`CompiledGrammar::compile`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Grammar {
    /// A regular expression pattern compiled to a byte-level [`ByteDfa`].
    Regex(String),
    /// A Lark context-free grammar (supporting inline `%json <schema>` directives) compiled to a
    /// [`Cfg`].
    Lark(String),
    /// A JSON Schema document string compiled to a [`Cfg`].
    JsonSchema(String),
}

impl Grammar {
    /// Creates a [`Grammar::Regex`] variant.
    #[must_use]
    pub fn regex(pattern: impl Into<String>) -> Self {
        Self::Regex(pattern.into())
    }

    /// Creates a [`Grammar::Lark`] variant.
    #[must_use]
    pub fn lark(source: impl Into<String>) -> Self {
        Self::Lark(source.into())
    }

    /// Creates a [`Grammar::JsonSchema`] variant.
    #[must_use]
    pub fn json_schema(schema: impl Into<String>) -> Self {
        Self::JsonSchema(schema.into())
    }
}

/// Combined compilation options for [`CompiledGrammar::compile`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct CompileOptions {
    /// Compile-time and step-time resource limits.
    pub limits: Limits,
    /// Options for [`Grammar::Regex`] compilation.
    pub regex: RegexOptions,
    /// Options for [`Grammar::Lark`] compilation.
    pub lark: LarkOptions,
    /// Options for [`Grammar::JsonSchema`] and inline Lark `%json` compilation.
    pub json_schema: JsonSchemaOptions,
}

impl CompileOptions {
    /// Creates [`CompileOptions`] initialized with safe defaults.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets [`Self::limits`].
    #[must_use]
    pub const fn with_limits(mut self, limits: Limits) -> Self {
        self.limits = limits;
        self
    }

    /// Sets [`Self::regex`].
    #[must_use]
    pub const fn with_regex(mut self, regex: RegexOptions) -> Self {
        self.regex = regex;
        self
    }

    /// Sets [`Self::lark`].
    #[must_use]
    pub fn with_lark(mut self, lark: LarkOptions) -> Self {
        self.lark = lark;
        self
    }

    /// Sets [`Self::json_schema`].
    #[must_use]
    pub fn with_json_schema(mut self, json_schema: JsonSchemaOptions) -> Self {
        self.json_schema = json_schema;
        self
    }
}

#[derive(Debug, Clone)]
pub enum CompiledBackend {
    Regex(Arc<ByteDfa>),
    Cfg(Arc<Cfg>),
}

/// Immutable, `Send + Sync` compiled grammar bound to a shared [`TokenTrie`].
///
/// Compile a [`CompiledGrammar`] once and spawn cheap per-request [`Masker`] instances via
/// [`Self::masker`] or [`Masker::new`].
#[derive(Debug, Clone)]
pub struct CompiledGrammar {
    backend: CompiledBackend,
    trie: Arc<TokenTrie>,
    limits: Limits,
}

// Compile-time guarantee that `CompiledGrammar` can be shared across threads.
const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<CompiledGrammar>();
};

impl CompiledGrammar {
    /// Compiles `grammar` against `trie` using `options`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::InvalidRegex`], [`crate::Error::InvalidLark`],
    /// [`crate::Error::InvalidSchema`], [`crate::Error::UnsupportedKeyword`], or
    /// [`crate::Error::BudgetExceeded`] if `grammar` is malformed or exceeds `options.limits`.
    pub fn compile(
        grammar: &Grammar,
        trie: Arc<TokenTrie>,
        options: &CompileOptions,
    ) -> Result<Self> {
        let backend = match grammar {
            Grammar::Regex(pattern) => {
                let dfa = ByteDfa::compile(pattern, options.regex, options.limits)?;
                CompiledBackend::Regex(Arc::new(dfa))
            }
            Grammar::Lark(source) => {
                let cfg = compile_lark_with_json_hook(
                    source,
                    &trie,
                    &options.lark,
                    options.limits,
                    |raw, cfg_builder, rem| {
                        splice_json_schema_into_cfg(raw, cfg_builder, &options.json_schema, rem)
                    },
                )?;
                CompiledBackend::Cfg(Arc::new(cfg))
            }
            Grammar::JsonSchema(schema) => {
                let cfg = compile_json_schema(schema, &options.json_schema, options.limits)?;
                CompiledBackend::Cfg(Arc::new(cfg))
            }
        };

        Ok(Self {
            backend,
            trie,
            limits: options.limits,
        })
    }

    /// Convenience wrapper compiling a [`Grammar::Regex`] pattern.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::InvalidRegex`] or [`crate::Error::BudgetExceeded`].
    pub fn from_regex(
        pattern: &str,
        trie: Arc<TokenTrie>,
        options: &CompileOptions,
    ) -> Result<Self> {
        let dfa = ByteDfa::compile(pattern, options.regex, options.limits)?;
        Ok(Self {
            backend: CompiledBackend::Regex(Arc::new(dfa)),
            trie,
            limits: options.limits,
        })
    }

    /// Convenience wrapper compiling a [`Grammar::Lark`] grammar string.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::InvalidLark`], [`crate::Error::InvalidRegex`],
    /// [`crate::Error::InvalidSchema`], [`crate::Error::UnsupportedKeyword`], or
    /// [`crate::Error::BudgetExceeded`].
    pub fn from_lark(source: &str, trie: Arc<TokenTrie>, options: &CompileOptions) -> Result<Self> {
        let cfg = compile_lark_with_json_hook(
            source,
            &trie,
            &options.lark,
            options.limits,
            |raw, cfg_builder, rem| {
                splice_json_schema_into_cfg(raw, cfg_builder, &options.json_schema, rem)
            },
        )?;
        Ok(Self {
            backend: CompiledBackend::Cfg(Arc::new(cfg)),
            trie,
            limits: options.limits,
        })
    }

    /// Convenience wrapper compiling a [`Grammar::JsonSchema`] document string.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::InvalidSchema`], [`crate::Error::UnsupportedKeyword`],
    /// [`crate::Error::InvalidRegex`], or [`crate::Error::BudgetExceeded`].
    pub fn from_json_schema(
        schema: &str,
        trie: Arc<TokenTrie>,
        options: &CompileOptions,
    ) -> Result<Self> {
        let cfg = compile_json_schema(schema, &options.json_schema, options.limits)?;
        Ok(Self {
            backend: CompiledBackend::Cfg(Arc::new(cfg)),
            trie,
            limits: options.limits,
        })
    }

    /// Returns the shared [`TokenTrie`] bound to this compiled grammar.
    #[must_use]
    pub const fn trie(&self) -> &Arc<TokenTrie> {
        &self.trie
    }

    /// Returns the [`Limits`] configured when this grammar was compiled.
    #[must_use]
    pub const fn limits(&self) -> Limits {
        self.limits
    }

    /// Returns the vocabulary size of the bound [`TokenTrie`].
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.trie.vocab_size()
    }

    /// Creates a fresh per-request [`Masker`] from this compiled grammar.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::BudgetExceeded`] if initializing a CFG masker exceeds
    /// `self.limits().max_step_fuel`.
    pub fn masker(&self) -> Result<Masker> {
        Masker::new(self)
    }

    pub(crate) const fn backend(&self) -> &CompiledBackend {
        &self.backend
    }
}
