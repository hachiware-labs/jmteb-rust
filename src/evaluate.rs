//! Evaluates a search system on tasks, as JMTEB does, through interfaces the caller implements.
//!
//! The crate holds what JMTEB defines: the tasks, their data, the scoring and the result files.
//! Everything else is injected:
//!
//! - [`Retriever`]: the search system under test. A RAG library implements it with its own
//!   models, indexes and prompts.
//! - [`Source`]: where the data comes from. [`Loader`] is the default.
//! - [`Observer`]: what happens with each result, such as
//!   [`JmtebFiles`](crate::observers::JmtebFiles) and
//!   [`Progress`](crate::observers::Progress).

use std::collections::HashSet;
use std::time::Instant;

use serde::Serialize;

use crate::dataset::Dataset;
use crate::error::{Context, Error, Result};
use crate::metrics::{self, K_VALUES, MAIN_SCORE, Scores};
use crate::task::{PublicValue, Task};
use crate::{Loader, Query, bail};

/// The error the injected parts return.
pub type BoxError = Box<dyn std::error::Error + Send + Sync>;

/// A document handed to [`Retriever::index`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Doc<'a> {
    /// The id to return from [`Retriever::search`].
    pub id: &'a str,
    /// The title and the text joined, as MTEB gives them to a model.
    pub text: &'a str,
}

/// The search system under test: BM25, a vector database, a hybrid search, a RAG pipeline.
///
/// The evaluator calls [`index`](Retriever::index) once for each task, then searches every
/// judged query of that task.
pub trait Retriever {
    /// Replaces the index with the documents of `task`. The task is given so that a system can
    /// choose its settings for it, such as the prompts of an embedding model.
    fn index(&mut self, task: &Task, documents: &[Doc<'_>]) -> std::result::Result<(), BoxError>;

    /// The ids of the best documents for a query, best first. Return up to `k` distinct
    /// documents; repeated ids, such as several chunks of one document, are dropped after the
    /// first.
    fn search(&mut self, query: &str, k: usize) -> std::result::Result<Vec<String>, BoxError>;

    /// Searches several queries. Override it to search in batches or in parallel.
    fn search_batch(
        &mut self,
        queries: &[&str],
        k: usize,
    ) -> std::result::Result<Vec<Vec<String>>, BoxError> {
        queries.iter().map(|query| self.search(query, k)).collect()
    }
}

/// Where the data of a task comes from.
pub trait Source {
    /// The split of a task, with its corpus, queries and qrels.
    fn load(&self, task: &Task, split: &str) -> std::result::Result<Dataset, BoxError>;
}

impl Source for Loader {
    fn load(&self, task: &Task, split: &str) -> std::result::Result<Dataset, BoxError> {
        Ok(Loader::load(self, task, split)?)
    }
}

/// Is told about each task of a run: to save, print or collect the results.
pub trait Observer {
    /// The data of a task is loaded and its search is about to start.
    fn started(
        &mut self,
        task: &Task,
        data: &Dataset,
        queries: usize,
    ) -> std::result::Result<(), BoxError> {
        let _ = (task, data, queries);
        Ok(())
    }

    /// A task is scored.
    fn finished(&mut self, task: &Task, result: &TaskResult) -> std::result::Result<(), BoxError>;
}

/// The scores of one query.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct QueryResult {
    /// The query id.
    pub id: String,
    /// The scores, such as `ndcg_at_10`.
    pub scores: Scores,
    /// The first 10 distinct documents found, best first.
    pub top10: Vec<String>,
}

/// The result of one task.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TaskResult {
    /// The MTEB name of the task.
    pub task: String,
    /// The split evaluated.
    pub split: String,
    /// The language subset (`ja`), or `None`.
    pub subset: Option<String>,
    /// The data revision.
    pub revision: String,
    /// The license of the data.
    pub license: String,
    /// The mean over the judged queries of each score.
    pub scores: Scores,
    /// `ndcg_at_10`.
    pub main_score: f64,
    /// Seconds spent on indexing and searching.
    pub evaluation_time: f64,
    /// The scores of each query, in the order of the data.
    pub queries: Vec<QueryResult>,
    /// The published value of the split, if any.
    pub public: Option<PublicValue>,
}

impl TaskResult {
    /// `main_score` minus the published nDCG@10, if there is one.
    pub fn difference_from_public(&self) -> Option<f64> {
        self.public
            .as_ref()
            .map(|public| self.main_score - public.ndcg_at_10)
    }
}

/// The results of a run, one for each task in order.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Results {
    /// The tasks, in the order they were given.
    pub tasks: Vec<TaskResult>,
}

impl Results {
    /// A Markdown table of nDCG@10, Recall@10 and MRR@10 beside the published nDCG@10.
    pub fn table(&self) -> String {
        let mut out = String::from(
            "| Task | Split | nDCG@10 | Recall@10 | MRR@10 | Published nDCG@10 | Difference |\n| --- | --- | --- | --- | --- | --- | --- |\n",
        );
        for result in &self.tasks {
            let get = |name: &str| result.scores.get(name).copied().unwrap_or(0.0);
            let (public, difference) = match (&result.public, result.difference_from_public()) {
                (Some(public), Some(difference)) => (
                    format!("{:.5} ({})", public.ndcg_at_10, public.model),
                    format!("{difference:+.5}"),
                ),
                _ => (String::new(), String::new()),
            };
            out.push_str(&format!(
                "| {} | {} | {:.5} | {:.5} | {:.5} | {public} | {difference} |\n",
                result.task,
                result.split,
                get("ndcg_at_10"),
                get("recall_at_10"),
                get("mrr_at_10"),
            ));
        }
        out
    }
}

/// Runs tasks against a [`Retriever`], like `JMTEBV2Evaluator`.
///
/// ```no_run
/// use jmteb_rust::evaluate::BoxError;
/// use jmteb_rust::observers::{JmtebFiles, Progress};
/// use jmteb_rust::{Doc, Evaluator, Retriever, Task, get_tasks};
///
/// /// Stands for a search system of a RAG library.
/// struct Firsts(Vec<String>);
///
/// impl Retriever for Firsts {
///     fn index(&mut self, _task: &Task, documents: &[Doc<'_>]) -> Result<(), BoxError> {
///         self.0 = documents.iter().map(|doc| doc.id.to_owned()).collect();
///         Ok(())
///     }
///     fn search(&mut self, _query: &str, k: usize) -> Result<Vec<String>, BoxError> {
///         Ok(self.0.iter().take(k).cloned().collect())
///     }
/// }
///
/// let results = Evaluator::new(get_tasks(&["JaGovFaqsRetrieval"])?)
///     .observe(Progress::stderr())
///     .observe(JmtebFiles::new("results/firsts"))
///     .run(&mut Firsts(Vec::new()))?;
/// println!("{}", results.table());
/// # Ok::<(), jmteb_rust::Error>(())
/// ```
pub struct Evaluator {
    tasks: Vec<Task>,
    source: Option<Box<dyn Source>>,
    observers: Vec<Box<dyn Observer>>,
    split: Option<String>,
    top_k: usize,
}

impl Evaluator {
    /// An evaluator of these tasks, on the split each task reports by default
    /// ([`Task::default_split`]), with the data of [`Loader::new`] and no observers.
    pub fn new(tasks: impl IntoIterator<Item = Task>) -> Self {
        Self {
            tasks: tasks.into_iter().collect(),
            source: None,
            observers: Vec::new(),
            split: None,
            top_k: 100,
        }
    }

    /// Reads the data from this source instead of [`Loader::new`], such as a [`Loader`] with
    /// its own cache folder or offline.
    pub fn source(mut self, source: impl Source + 'static) -> Self {
        self.source = Some(Box::new(source));
        self
    }

    /// Tells this observer about each task, after the ones added before.
    pub fn observe(mut self, observer: impl Observer + 'static) -> Self {
        self.observers.push(Box::new(observer));
        self
    }

    /// Evaluates this split of every task instead of its default.
    pub fn split(mut self, split: impl Into<String>) -> Self {
        self.split = Some(split.into());
        self
    }

    /// How many documents to ask for each query (default 100, enough for every score).
    pub fn top_k(mut self, k: usize) -> Self {
        self.top_k = k.max(1);
        self
    }

    /// Indexes and searches every task with `retriever`, scores it as MTEB does, and tells the
    /// observers. An error names the task and split it happened in.
    pub fn run<R: Retriever + ?Sized>(&mut self, retriever: &mut R) -> Result<Results> {
        let default = match &self.source {
            Some(_) => None,
            None => Some(Loader::new()?),
        };
        let mut results = Vec::new();
        for task in &self.tasks {
            let split = self.split.as_deref().unwrap_or(&task.default_split);
            let context = format!("{} ({split})", task.name);
            let source: &dyn Source = match (&self.source, &default) {
                (Some(source), _) => source.as_ref(),
                (None, Some(loader)) => loader,
                (None, None) => unreachable!("a default loader is made when no source is given"),
            };
            let data = source
                .load(task, split)
                .map_err(|error| Error::new(error.to_string()))?;
            let judged = data.judged_queries();
            for observer in &mut self.observers {
                observer
                    .started(task, &data, judged.len())
                    .map_err(|error| Error::new(format!("observer: {error}")))
                    .context(&context)?;
            }
            let started = Instant::now();
            let rankings = search(task, &data, &judged, retriever, self.top_k).context(&context)?;
            let evaluation_time = started.elapsed().as_secs_f64();
            let result =
                score(task, &data, &judged, &rankings, evaluation_time).context(&context)?;
            for observer in &mut self.observers {
                observer
                    .finished(task, &result)
                    .map_err(|error| Error::new(format!("observer: {error}")))
                    .context(&context)?;
            }
            results.push(result);
        }
        Ok(Results { tasks: results })
    }
}

fn search<R: Retriever + ?Sized>(
    task: &Task,
    data: &Dataset,
    queries: &[&Query],
    retriever: &mut R,
    k: usize,
) -> Result<Vec<Vec<String>>> {
    let texts: Vec<String> = data.corpus.iter().map(|d| data.document_text(d)).collect();
    let documents: Vec<Doc<'_>> = data
        .corpus
        .iter()
        .zip(&texts)
        .map(|(document, text)| Doc {
            id: &document.id,
            text,
        })
        .collect();
    retriever
        .index(task, &documents)
        .map_err(|error| Error::new(format!("index: {error}")))?;
    let questions: Vec<&str> = queries.iter().map(|query| query.text.as_str()).collect();
    let found = retriever
        .search_batch(&questions, k)
        .map_err(|error| Error::new(format!("search: {error}")))?;
    if found.len() != questions.len() {
        bail!(
            "search_batch returned {} rankings for {} queries",
            found.len(),
            questions.len()
        );
    }
    Ok(found)
}

fn score(
    task: &Task,
    data: &Dataset,
    queries: &[&Query],
    rankings: &[Vec<String>],
    evaluation_time: f64,
) -> Result<TaskResult> {
    let corpus: HashSet<&str> = data.corpus.iter().map(|d| d.id.as_str()).collect();
    let relevance = data.relevance();
    let mut results = Vec::with_capacity(queries.len());
    for (query, ranking) in queries.iter().zip(rankings) {
        if let Some(unknown) = ranking.iter().find(|id| !corpus.contains(id.as_str())) {
            bail!(
                "query {} returned {unknown:?}, which is not a document id of the corpus",
                query.id
            );
        }
        let ranking = metrics::dedupe(ranking.iter().map(String::as_str));
        let scores = metrics::score_query(&ranking, &relevance[query.id.as_str()], &K_VALUES);
        results.push(QueryResult {
            id: query.id.clone(),
            scores,
            top10: ranking.iter().take(10).map(|id| (*id).to_owned()).collect(),
        });
    }
    let scores = metrics::mean(results.iter().map(|query| &query.scores));
    Ok(TaskResult {
        task: task.name.clone(),
        split: data.split.clone(),
        subset: data.subset.clone(),
        revision: data.revision.clone(),
        license: data.license.clone(),
        main_score: scores.get(MAIN_SCORE).copied().unwrap_or(0.0),
        scores,
        evaluation_time,
        queries: results,
        public: task.public_value(&data.split).cloned(),
    })
}

/// Every built-in task with one of these names, in the order given, like `get_jmteb_tasks`.
/// An unknown name is an error.
pub fn get_tasks(names: &[&str]) -> Result<Vec<Task>> {
    names.iter().map(|name| get_task(name)).collect()
}

/// The built-in task of this name, like `get_task_by_name`. The name ignores case and an
/// optional `mteb/` prefix.
pub fn get_task(name: &str) -> Result<Task> {
    let tasks = crate::tasks();
    match crate::task::find(&tasks, name) {
        Some(task) => Ok(task.clone()),
        None => Err(Error::new(format!(
            "Unknown task {name}. The tasks are: {}.",
            tasks
                .iter()
                .map(|task| task.name.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        ))),
    }
}

/// The built-in tasks of a stage (1 or 2).
pub fn get_tasks_of_stage(stage: u8) -> Vec<Task> {
    crate::tasks()
        .into_iter()
        .filter(|task| task.stage == stage)
        .collect()
}
