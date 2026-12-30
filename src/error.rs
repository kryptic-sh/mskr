//! Typed error and result definitions for `mskr`.

use std::error::Error as StdError;
use std::fmt;

use crate::TokenId;

/// Convenience result alias using [`Error`].
pub type Result<T> = std::result::Result<T, Error>;

/// Errors returned by `mskr` when validating vocabularies, compiling grammars,
/// or stepping a masker.
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    /// The token vocabulary, vocabulary size, or EOS/boundary token IDs are invalid.
    InvalidVocab {
        /// Human-readable description of the vocabulary error.
        message: String,
        /// Underlying cause, if any.
        source: Option<Box<dyn StdError + Send + Sync + 'static>>,
    },
    /// A regular expression failed to parse or compile.
    InvalidRegex {
        /// Human-readable description of the regex error.
        message: String,
    },
    /// A Lark grammar failed to parse or validate.
    InvalidLark {
        /// Human-readable description of the Lark grammar error.
        message: String,
    },
    /// A JSON Schema failed dialect, shape, or structural validation.
    InvalidSchema {
        /// Human-readable description of the schema error.
        message: String,
    },
    /// A JSON Schema used a keyword or dialect that is not supported.
    UnsupportedKeyword {
        /// The unsupported keyword or dialect identifier.
        keyword: String,
        /// Additional context explaining why it is unsupported.
        message: String,
    },
    /// Compilation or stepping exceeded a configured [`crate::Limits`] budget.
    BudgetExceeded {
        /// Name of the limit or resource that was exhausted.
        budget: &'static str,
        /// Configured maximum value for `budget`.
        limit: usize,
    },
    /// A token ID is outside the vocabulary or invalid in the current context.
    InvalidToken {
        /// The offending token ID.
        token: TokenId,
        /// Context describing why the token was rejected.
        message: String,
    },
}

impl Error {
    /// Creates an [`Error::InvalidVocab`] with no underlying source error.
    #[must_use]
    pub fn invalid_vocab(message: impl Into<String>) -> Self {
        Self::InvalidVocab {
            message: message.into(),
            source: None,
        }
    }

    /// Creates an [`Error::InvalidVocab`] wrapping an underlying cause.
    #[must_use]
    pub fn invalid_vocab_with_source(
        message: impl Into<String>,
        source: impl StdError + Send + Sync + 'static,
    ) -> Self {
        Self::InvalidVocab {
            message: message.into(),
            source: Some(Box::new(source)),
        }
    }

    /// Creates an [`Error::InvalidRegex`].
    #[must_use]
    pub fn invalid_regex(message: impl Into<String>) -> Self {
        Self::InvalidRegex {
            message: message.into(),
        }
    }

    /// Creates an [`Error::InvalidLark`].
    #[must_use]
    pub fn invalid_lark(message: impl Into<String>) -> Self {
        Self::InvalidLark {
            message: message.into(),
        }
    }

    /// Creates an [`Error::InvalidSchema`].
    #[must_use]
    pub fn invalid_schema(message: impl Into<String>) -> Self {
        Self::InvalidSchema {
            message: message.into(),
        }
    }

    /// Creates an [`Error::UnsupportedKeyword`].
    #[must_use]
    pub fn unsupported_keyword(keyword: impl Into<String>, message: impl Into<String>) -> Self {
        Self::UnsupportedKeyword {
            keyword: keyword.into(),
            message: message.into(),
        }
    }

    /// Creates an [`Error::BudgetExceeded`].
    #[must_use]
    pub const fn budget_exceeded(budget: &'static str, limit: usize) -> Self {
        Self::BudgetExceeded { budget, limit }
    }

    /// Creates an [`Error::InvalidToken`].
    #[must_use]
    pub fn invalid_token(token: TokenId, message: impl Into<String>) -> Self {
        Self::InvalidToken {
            token,
            message: message.into(),
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidVocab {
                message,
                source: Some(source),
            } => write!(f, "invalid vocabulary: {message}: {source}"),
            Self::InvalidVocab {
                message,
                source: None,
            } => write!(f, "invalid vocabulary: {message}"),
            Self::InvalidRegex { message } => write!(f, "invalid regex: {message}"),
            Self::InvalidLark { message } => write!(f, "invalid lark grammar: {message}"),
            Self::InvalidSchema { message } => write!(f, "invalid json schema: {message}"),
            Self::UnsupportedKeyword { keyword, message } => {
                write!(f, "unsupported keyword `{keyword}`: {message}")
            }
            Self::BudgetExceeded { budget, limit } => {
                write!(f, "budget `{budget}` exceeded (limit: {limit})")
            }
            Self::InvalidToken { token, message } => {
                write!(f, "invalid token {token}: {message}")
            }
        }
    }
}

impl StdError for Error {
    fn source(&self) -> Option<&(dyn StdError + 'static)> {
        match self {
            Self::InvalidVocab { source, .. } => source
                .as_deref()
                .map(|err| err as &(dyn StdError + 'static)),
            Self::InvalidRegex { .. }
            | Self::InvalidLark { .. }
            | Self::InvalidSchema { .. }
            | Self::UnsupportedKeyword { .. }
            | Self::BudgetExceeded { .. }
            | Self::InvalidToken { .. } => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io;

    use super::*;

    fn assert_send_sync_static<T: Send + Sync + 'static>() {}

    #[test]
    fn error_is_send_sync_static() {
        assert_send_sync_static::<Error>();
    }

    #[test]
    fn error_source_preserves_vocab_cause() {
        let cause = io::Error::new(io::ErrorKind::InvalidData, "corrupt entry");
        let err = Error::invalid_vocab_with_source("cannot decode token 7", cause);
        assert!(err.source().is_some());
        assert!(err.to_string().contains("cannot decode token 7"));
        assert!(err.to_string().contains("corrupt entry"));

        let plain = Error::invalid_vocab("empty vocab");
        assert!(plain.source().is_none());
        assert_eq!(plain.to_string(), "invalid vocabulary: empty vocab");
    }

    #[test]
    fn error_variants_format_clearly() {
        assert_eq!(
            Error::invalid_regex("trailing backslash").to_string(),
            "invalid regex: trailing backslash"
        );
        assert_eq!(
            Error::invalid_lark("missing start rule").to_string(),
            "invalid lark grammar: missing start rule"
        );
        assert_eq!(
            Error::invalid_schema("unresolvable ref").to_string(),
            "invalid json schema: unresolvable ref"
        );
        assert_eq!(
            Error::unsupported_keyword("$dynamicRef", "not supported").to_string(),
            "unsupported keyword `$dynamicRef`: not supported"
        );
        assert_eq!(
            Error::budget_exceeded("max_dfa_states", 65_536).to_string(),
            "budget `max_dfa_states` exceeded (limit: 65536)"
        );
        assert_eq!(
            Error::invalid_token(42, "out of vocabulary").to_string(),
            "invalid token 42: out of vocabulary"
        );
    }
}
