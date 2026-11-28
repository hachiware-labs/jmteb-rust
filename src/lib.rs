//! The retrieval tasks of JMTEB (Japanese Massive Text Embedding Benchmark), evaluated in Rust the
//! way JMTEB evaluates them, through an interface a search library implements.
//!
//! The crate holds what JMTEB defines: the tasks, their pinned and checked data, the scoring of
//! MTEB ([`metrics`]) and the result files of JMTEB v2. The search system is injected: a RAG
//! library implements [`Retriever`] with its own models, indexes and prompts, and passes it to
//! an [`Evaluator`]. Where the data comes from ([`Source`]) and what happens with the results
//! ([`Observer`]) are injected the same way.
//!
//! ```no_run
//! use jmteb_rust::evaluate::BoxError;
//! use jmteb_rust::observers::{JmtebFiles, Progress};
//! use jmteb_rust::{Doc, Evaluator, Retriever, Task, get_tasks};
//!
//! /// The search system of your library.
//! struct MySearch;
//!
//! impl Retriever for MySearch {
//!     fn index(&mut self, _task: &Task, _documents: &[Doc<'_>]) -> Result<(), BoxError> {
//!         Ok(())
//!     }
//!     fn search(&mut self, _query: &str, _k: usize) -> Result<Vec<String>, BoxError> {
//!         Ok(Vec::new())
//!     }
//! }
//!
//! let results = Evaluator::new(get_tasks(&["NLPJournalTitleAbsRetrieval.V2"])?)
//!     .observe(Progress::stderr())
//!     .observe(JmtebFiles::new("results/my-search"))
//!     .run(&mut MySearch)?;
//! println!("{}", results.table());
//! # Ok::<(), jmteb_rust::Error>(())
//! ```
//!
//! [`Loader`] returns the corpus, queries and qrels alone, for scoring of your own.

#![warn(missing_docs)]

pub mod beir;
pub mod dataset;
pub mod error;
pub mod evaluate;
pub mod fetch;
pub mod metrics;
pub mod observers;
pub mod task;

use std::path::{Path, PathBuf};

pub use dataset::{Dataset, Document, Qrel, Query, SourceFile};
pub(crate) use error::bail;
pub use error::{Error, Result};
pub use evaluate::{
    Doc, Evaluator, Observer, QueryResult, Results, Retriever, Source, TaskResult, get_task,
    get_tasks, get_tasks_of_stage,
};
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
