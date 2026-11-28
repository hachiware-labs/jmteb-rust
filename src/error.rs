//! One error type for the whole crate: a message for the person running it.

use std::fmt;

/// An error with a message that says what failed and where, such as the task, split and file.
///
/// It implements [`std::error::Error`], so `?` turns it into a `Box<dyn std::error::Error>`
/// or an `anyhow::Error` in the caller.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error(String);

impl Error {
    /// An error with this message.
    pub fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }

    /// The same error with `context` in front, such as the file it happened in.
    pub fn context(self, context: impl fmt::Display) -> Self {
        Self(format!("{context}: {}", self.0))
    }

    /// The message, with its context.
    pub fn message(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

macro_rules! from {
    ($($source:ty),* $(,)?) => {
        $(impl From<$source> for Error {
            fn from(error: $source) -> Self {
                Self(error.to_string())
            }
        })*
    };
}

from!(
    std::io::Error,
    parquet::errors::ParquetError,
    serde_json::Error,
    ureq::Error,
);

/// The result of the functions of this crate.
pub type Result<T> = std::result::Result<T, Error>;

/// Adds context to the error of a result.
pub(crate) trait Context<T> {
    /// The result with `context` in front of its error message.
    fn context(self, context: impl fmt::Display) -> Result<T>;
}

impl<T, E: Into<Error>> Context<T> for std::result::Result<T, E> {
    fn context(self, context: impl fmt::Display) -> Result<T> {
        self.map_err(|error| error.into().context(context))
    }
}

/// Returns early with an [`Error`] built from a format string.
macro_rules! bail {
    ($($arg:tt)*) => {
        return Err($crate::error::Error::new(format!($($arg)*)))
    };
}

pub(crate) use bail;
