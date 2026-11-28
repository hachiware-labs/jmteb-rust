//! The corpus, queries and qrels of one split, read from the parquet files of a task.

use std::collections::BTreeMap;
use std::fs::File;
use std::path::{Path, PathBuf};

use parquet::file::reader::{FileReader, SerializedFileReader};
use parquet::record::Field;
use serde::Serialize;

use crate::bail;
use crate::error::{Context, Error, Result};
use crate::task::{Join, Split, Task};

/// A row of the corpus.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Document {
    pub id: String,
    pub title: String,
    pub text: String,
}

/// A row of the queries.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Query {
    pub id: String,
    pub text: String,
}

/// A row of the qrels: how relevant a document is to a query.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Qrel {
    pub query_id: String,
    pub document_id: String,
    /// The relevance as the data gives it. MTEB uses it as the gain of nDCG.
    pub score: i64,
}

/// A file a dataset was read from.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SourceFile {
    pub path: String,
    pub sha256: String,
    pub size: u64,
    #[serde(skip)]
    pub local: PathBuf,
}

/// One split of a task, with its rows in the order of the files.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Dataset {
    pub task: String,
    pub repository: String,
    pub revision: String,
    pub subset: Option<String>,
    pub split: String,
    pub license: String,
    pub join: Join,
    pub files: Vec<SourceFile>,
    pub corpus: Vec<Document>,
    pub queries: Vec<Query>,
    pub qrels: Vec<Qrel>,
}

impl Dataset {
    /// The text of a document as MTEB gives it to a model: the title and the text joined by the
    /// rule of the task.
    pub fn document_text(&self, document: &Document) -> String {
        self.join.apply(&document.title, &document.text)
    }

    /// The qrels by query id, then by document id.
    pub fn relevance(&self) -> BTreeMap<&str, BTreeMap<&str, i64>> {
        let mut map: BTreeMap<&str, BTreeMap<&str, i64>> = BTreeMap::new();
        for qrel in &self.qrels {
            map.entry(&qrel.query_id)
                .or_default()
                .insert(&qrel.document_id, qrel.score);
        }
        map
    }

    /// The queries that have at least one qrel, which are the ones an evaluation scores.
    pub fn judged_queries(&self) -> Vec<&Query> {
        let relevance = self.relevance();
        self.queries
            .iter()
            .filter(|query| relevance.contains_key(query.id.as_str()))
            .collect()
    }

    /// Reads a split from parquet files already on disk and checks the counts that the task
    /// definition expects.
    pub fn read(
        task: &Task,
        split: &Split,
        corpus: &Path,
        queries: &Path,
        qrels: &Path,
    ) -> Result<Self> {
        let source = |file: &crate::task::FileRef, local: &Path| SourceFile {
            path: file.path.clone(),
            sha256: file.sha256.clone(),
            size: file.size,
            local: local.to_owned(),
        };
        let dataset = Dataset {
            task: task.name.clone(),
            repository: task.repository.clone(),
            revision: task.revision.clone(),
            subset: task.subset.clone(),
            split: split.name.clone(),
            license: task.license.clone(),
            join: task.join,
            files: vec![
                source(&split.corpus, corpus),
                source(&split.queries, queries),
                source(&split.qrels, qrels),
            ],
            corpus: read_corpus(corpus)?,
            queries: read_queries(queries)?,
            qrels: read_qrels(qrels)?,
        };
        dataset.check(task, split)?;
        Ok(dataset)
    }

    /// Stops when a count differs from the task definition, or the qrels name a query or a
    /// document that is not there.
    fn check(&self, task: &Task, split: &Split) -> Result<()> {
        let context = format!("{} ({})", task.name, split.name);
        let mut problems = Vec::new();
        for (what, actual, expected) in [
            ("documents", self.corpus.len(), task.expected_documents),
            ("queries", self.queries.len(), split.expected_queries),
            ("qrels", self.qrels.len(), split.expected_qrels),
        ] {
            if actual != expected {
                problems.push(format!("{actual} {what}, not {expected}"));
            }
        }
        let documents: std::collections::HashSet<&str> = self
            .corpus
            .iter()
            .map(|document| document.id.as_str())
            .collect();
        if documents.len() != self.corpus.len() {
            problems.push(format!(
                "{} document ids appear more than once",
                self.corpus.len() - documents.len()
            ));
        }
        let queries: std::collections::HashSet<&str> =
            self.queries.iter().map(|query| query.id.as_str()).collect();
        if queries.len() != self.queries.len() {
            problems.push(format!(
                "{} query ids appear more than once",
                self.queries.len() - queries.len()
            ));
        }
        let unknown_documents = self
            .qrels
            .iter()
            .filter(|qrel| !documents.contains(qrel.document_id.as_str()))
            .count();
        if unknown_documents > 0 {
            problems.push(format!(
                "{unknown_documents} qrels name a document that is not in the corpus"
            ));
        }
        let unknown_queries = self
            .qrels
            .iter()
            .filter(|qrel| !queries.contains(qrel.query_id.as_str()))
            .count();
        if unknown_queries > 0 {
            problems.push(format!(
                "{unknown_queries} qrels name a query that is not in the queries"
            ));
        }
        if problems.is_empty() {
            Ok(())
        } else {
            Err(Error::new(problems.join("; ")).context(context))
        }
    }
}

/// The rows of a parquet file as column name and value.
fn rows(path: &Path) -> Result<Vec<Vec<(String, Field)>>> {
    let file = File::open(path).context(path.display())?;
    let reader = SerializedFileReader::new(file).context(path.display())?;
    let mut rows = Vec::with_capacity(
        usize::try_from(reader.metadata().file_metadata().num_rows()).unwrap_or(0),
    );
    for row in reader.get_row_iter(None).context(path.display())? {
        let row = row.context(path.display())?;
        rows.push(
            row.get_column_iter()
                .map(|(name, field)| (name.clone(), field.clone()))
                .collect(),
        );
    }
    Ok(rows)
}

/// The value of the first of `names` the row has. A missing column is an error; a null value
/// is `None`.
fn column<'a>(
    row: &'a [(String, Field)],
    names: &[&str],
    path: &Path,
) -> Result<Option<&'a Field>> {
    for name in names {
        if let Some((_, field)) = row.iter().find(|(column, _)| column == name) {
            return Ok(match field {
                Field::Null => None,
                field => Some(field),
            });
        }
    }
    bail!("{}: no column {}", path.display(), names.join(" or "))
}

fn string(row: &[(String, Field)], names: &[&str], path: &Path, required: bool) -> Result<String> {
    match column(row, names, path)? {
        Some(Field::Str(value)) => Ok(value.clone()),
        // Ids are strings in the MTEB copies, but a number is read as its decimal form.
        Some(Field::Long(value)) => Ok(value.to_string()),
        Some(Field::Int(value)) => Ok(value.to_string()),
        Some(other) => bail!(
            "{}: column {} holds {other:?}, not a string",
            path.display(),
            names[0]
        ),
        None if required => bail!("{}: column {} is null", path.display(), names[0]),
        None => Ok(String::new()),
    }
}

fn integer(row: &[(String, Field)], names: &[&str], path: &Path) -> Result<i64> {
    match column(row, names, path)? {
        Some(Field::Long(value)) => Ok(*value),
        Some(Field::Int(value)) => Ok(i64::from(*value)),
        Some(Field::Short(value)) => Ok(i64::from(*value)),
        Some(Field::Byte(value)) => Ok(i64::from(*value)),
        Some(Field::Double(value)) if value.fract() == 0.0 => Ok(*value as i64),
        Some(Field::Float(value)) if value.fract() == 0.0 => Ok(*value as i64),
        Some(other) => bail!(
            "{}: column {} holds {other:?}, not an integer",
            path.display(),
            names[0]
        ),
        None => bail!("{}: column {} is null", path.display(), names[0]),
    }
}

const ID: &[&str] = &["_id", "id"];

/// Reads a corpus file: `_id` or `id`, `text`, and an optional `title`.
pub fn read_corpus(path: &Path) -> Result<Vec<Document>> {
    rows(path)?
        .iter()
        .map(|row| {
            let title = if row.iter().any(|(name, _)| name == "title") {
                string(row, &["title"], path, false)?
            } else {
                String::new()
            };
            Ok(Document {
                id: string(row, ID, path, true)?,
                title,
                text: string(row, &["text"], path, false)?,
            })
        })
        .collect()
}

/// Reads a queries file: `_id` or `id`, and `text`.
pub fn read_queries(path: &Path) -> Result<Vec<Query>> {
    rows(path)?
        .iter()
        .map(|row| {
            Ok(Query {
                id: string(row, ID, path, true)?,
                text: string(row, &["text"], path, false)?,
            })
        })
        .collect()
}

/// Reads a qrels file: `query-id`, `corpus-id` and `score`.
pub fn read_qrels(path: &Path) -> Result<Vec<Qrel>> {
    rows(path)?
        .iter()
        .map(|row| {
            Ok(Qrel {
                query_id: string(row, &["query-id", "query_id"], path, true)?,
                document_id: string(row, &["corpus-id", "corpus_id"], path, true)?,
                score: integer(row, &["score"], path)?,
            })
        })
        .collect()
}
