//! The retrieval tasks of JMTEB (Japanese Massive Text Embedding Benchmark) as data.
//!
//! The crate fixes each task to a revision of its Hugging Face files, downloads them into a
//! cache outside the repository, checks their SHA-256 and row counts, and returns the corpus,
//! queries and qrels. Building a search system over the corpus and scoring it are left to the
//! caller.
//!
//! ```no_run
//! let loader = jmteb_rust::Loader::new()?;
//! let tasks = jmteb_rust::tasks();
//! let task = jmteb_rust::find(&tasks, "JaGovFaqsRetrieval").unwrap();
//! let data = loader.load(task, "test")?;
//! for document in &data.corpus {
//!     let _text = data.document_text(document);
//! }
//! let _relevance = data.relevance();
//! # Ok::<(), jmteb_rust::Error>(())
//! ```

#![warn(missing_docs)]

pub mod beir;
pub mod dataset;
pub mod error;
pub mod fetch;
pub mod task;

use std::path::{Path, PathBuf};

pub use dataset::{Dataset, Document, Qrel, Query, SourceFile};
pub use error::{Error, Result};
pub use task::{FileRef, Join, PublicValue, Split, Task, find};

/// Every task the crate knows, in the order of the requirements.
pub fn tasks() -> Vec<Task> {
    task::builtin()
}

/// Loads tasks through the cache.
#[derive(Debug, Clone)]
pub struct Loader {
    cache: PathBuf,
    endpoint: String,
    offline: bool,
}

impl Loader {
    /// A loader with the cache of `JMTEB_RUST_CACHE` or the cache folder of the user, and the
    /// endpoint of `HF_ENDPOINT` or `https://huggingface.co`.
    pub fn new() -> Result<Self> {
        Ok(Self {
            cache: fetch::cache_dir(None)?,
            endpoint: fetch::endpoint(),
            offline: false,
        })
    }

    /// A loader with this cache folder.
    pub fn with_cache(cache: impl Into<PathBuf>) -> Self {
        Self {
            cache: cache.into(),
            endpoint: fetch::endpoint(),
            offline: false,
        }
    }

    /// Never downloads: a file missing from the cache is an error.
    pub fn offline(mut self, offline: bool) -> Self {
        self.offline = offline;
        self
    }

    /// Downloads from this endpoint instead of `HF_ENDPOINT` or `https://huggingface.co`, such
    /// as a mirror.
    pub fn endpoint(mut self, endpoint: impl Into<String>) -> Self {
        self.endpoint = endpoint.into();
        self
    }

    /// The cache folder.
    pub fn cache(&self) -> &Path {
        &self.cache
    }

    /// Makes sure the three files of a split are in the cache, and returns their paths in the
    /// order corpus, queries, qrels.
    pub fn fetch(&self, task: &Task, split: &str) -> Result<[PathBuf; 3]> {
        let split = split_of(task, split)?;
        let get = |file| {
            fetch::ensure(&self.cache, &self.endpoint, task, file, self.offline)
                .map(|(path, _)| path)
        };
        Ok([
            get(&split.corpus)?,
            get(&split.queries)?,
            get(&split.qrels)?,
        ])
    }

    /// Fetches a split and reads it, checking the counts the task expects.
    pub fn load(&self, task: &Task, split: &str) -> Result<Dataset> {
        let [corpus, queries, qrels] = self.fetch(task, split)?;
        Dataset::read(task, split_of(task, split)?, &corpus, &queries, &qrels)
    }
}

fn split_of<'a>(task: &'a Task, split: &str) -> Result<&'a Split> {
    task.split(split).ok_or_else(|| {
        Error::new(format!(
            "{} has no split {split}. It has {}.",
            task.name,
            task.split_names().join(", ")
        ))
    })
}
