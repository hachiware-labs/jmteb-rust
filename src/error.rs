//! One error type for the whole crate: a message for the person running it, and a kind for the
//! code that handles it.

use std::fmt;
use std::sync::Arc;

/// What went wrong, for a caller that handles some errors and passes the others on.
///
/// ```no_run
/// use jmteb_rust::{ErrorKind, Loader, get_task};
///
/// let task = get_task("JaGovFaqsRetrieval")?;
/// match Loader::new()?.offline(true).load(&task, "test") {
///     Ok(data) => println!("{} documents", data.corpus.len()),
///     Err(error) if error.kind() == ErrorKind::NotCached => {
///         println!("Run `jmteb-rust fetch JaGovFaqsRetrieval` first.")
///     }
///     Err(error) => return Err(error),
/// }
/// # Ok::<(), jmteb_rust::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ErrorKind {
    /// A file is not in the cache, and the loader is offline.
    NotCached,
    /// A file does not have the SHA-256 or the size the task fixes: a cached file read offline,
    /// or a download.
    HashMismatch,
    /// A download failed: the connection, or the answer of the server.
    Network,
    /// Reading or writing a local file failed.
    Io,
    /// A file does not hold what it must: a missing column, a count that differs from the task,
    /// a qrel that names a query or a document that is not there, or JSON of the wrong shape.
    InvalidData,
    /// No built-in task has the name.
    UnknownTask,
    /// The task has no split of the name.
    UnknownSplit,
    /// An injected [`Source`](crate::Source) failed with an error of its own.
    Source,
    /// The [`Retriever`](crate::Retriever) failed in `index` or `search`.
    Retriever,
    /// The retriever returned an id that is not a document of the corpus, or not one ranking
    /// for each query.
    InvalidRanking,
    /// An [`Observer`](crate::Observer) failed.
    Observer,
    /// Anything else, such as no cache folder or an output folder that is not empty.
    Other,
}

/// An error with a message that says what failed and where, such as the task, split and file.
///
/// [`kind`](Error::kind) tells what failed. When the error comes from another error, such as an
/// I/O error or the error of a [`Retriever`](crate::Retriever), [`get_ref`](Error::get_ref)
/// returns it. The message already holds its text, so [`source`](std::error::Error::source)
/// returns the source of that error, as [`std::io::Error`] does.
///
/// It is `Send` and `Sync`, so `?` turns it into a `Box<dyn std::error::Error + Send + Sync>`
/// or an `anyhow::Error` in the caller.
#[derive(Debug, Clone)]
pub struct Error {
    kind: ErrorKind,
    message: String,
    inner: Option<Arc<dyn std::error::Error + Send + Sync>>,
}

impl Error {
    /// An error of this kind with this message.
    pub fn new(kind: ErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
            inner: None,
        }
    }

    /// An error of [`ErrorKind::Other`] with this message.
    pub fn other(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::Other, message)
    }

    /// An error of this kind from another error, with `what` in front of its message.
    pub(crate) fn wrap(
        kind: ErrorKind,
        what: &str,
        error: Box<dyn std::error::Error + Send + Sync>,
    ) -> Self {
        Self {
            kind,
            message: format!("{what}: {error}"),
            inner: Some(Arc::from(error)),
        }
    }

    /// The same error with `context` in front, such as the file it happened in.
    pub fn context(mut self, context: impl fmt::Display) -> Self {
        self.message = format!("{context}: {}", self.message);
        self
    }

    /// What went wrong.
    pub fn kind(&self) -> ErrorKind {
        self.kind
    }

    /// The message, with its context.
    pub fn message(&self) -> &str {
        &self.message
    }

    /// The error this one comes from, if any, such as the error a
    /// [`Retriever`](crate::Retriever) returned. Downcast it to reach its type.
    pub fn get_ref(&self) -> Option<&(dyn std::error::Error + Send + Sync + 'static)> {
        self.inner.as_deref()
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        self.inner.as_deref().and_then(|inner| inner.source())
    }
}

macro_rules! from {
    ($($source:ty => $kind:ident),* $(,)?) => {
        $(impl From<$source> for Error {
            fn from(error: $source) -> Self {
                Self {
                    kind: ErrorKind::$kind,
                    message: error.to_string(),
                    inner: Some(Arc::new(error)),
                }
            }
        })*
    };
}

from!(
    std::io::Error => Io,
    parquet::errors::ParquetError => InvalidData,
    serde_json::Error => InvalidData,
    ureq::Error => Network,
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

/// Returns early with an [`Error`] of a kind, built from a format string.
macro_rules! bail {
    ($kind:ident, $($arg:tt)*) => {
        return Err($crate::error::Error::new(
            $crate::error::ErrorKind::$kind,
            format!($($arg)*),
        ))
    };
}

pub(crate) use bail;
