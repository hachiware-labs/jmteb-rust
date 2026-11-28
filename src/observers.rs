//! [`Observer`]s that come with the crate: the result files of JMTEB v2, and progress lines.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use serde_json::{Value, json};

use crate::bail;
use crate::dataset::Dataset;
use crate::error::{Context, Error, Result};
use crate::evaluate::{BoxError, Observer, TaskResult};
use crate::metrics::MAIN_SCORE;
use crate::task::Task;

/// Saves results in the layout of JMTEB v2, like its `save_path`.
///
/// - `<Task>.json`: the MTEB result format. An existing file keeps its other splits; the split
///   evaluated is replaced.
/// - `summary.json`: the JMTEB v2 format. `Retrieval.<Task>` holds `main_metric`, `main_score`
///   in percent and `eval_time (s)`; other entries are kept.
#[derive(Debug, Clone)]
pub struct JmtebFiles {
    folder: PathBuf,
}

impl JmtebFiles {
    /// Saves into this folder, making it when it does not exist.
    pub fn new(folder: impl Into<PathBuf>) -> Self {
        Self {
            folder: folder.into(),
        }
    }

    /// The folder the results go to.
    pub fn folder(&self) -> &Path {
        &self.folder
    }

    fn save(&self, task: &Task, result: &TaskResult) -> Result<()> {
        let folder = &self.folder;
        fs::create_dir_all(folder).context(folder.display())?;
        let path = folder.join(format!("{}.json", task.name));
        let mut file = read_json(&path)?.unwrap_or_else(|| json!({}));
        let mut entry = serde_json::Map::new();
        entry.insert(
            "hf_subset".into(),
            json!(result.subset.as_deref().unwrap_or("default")),
        );
        entry.insert("languages".into(), json!(["jpn-Jpan"]));
        entry.insert("main_score".into(), json!(result.main_score));
        for (name, value) in &result.scores {
            entry.insert(name.clone(), json!(value));
        }
        let Some(object) = file.as_object_mut() else {
            bail!(InvalidData, "{} is not a JSON object", path.display());
        };
        object.insert("dataset_revision".into(), json!(result.revision));
        object.insert("task_name".into(), json!(task.name));
        object.insert(
            "jmteb_rust_version".into(),
            json!(env!("CARGO_PKG_VERSION")),
        );
        object.insert("evaluation_time".into(), json!(result.evaluation_time));
        let scores = object.entry("scores").or_insert_with(|| json!({}));
        let Some(scores) = scores.as_object_mut() else {
            bail!(InvalidData, "{}: scores is not an object", path.display());
        };
        scores.insert(result.split.clone(), json!([Value::Object(entry)]));
        write_json(&path, &file)?;

        let summary_path = folder.join("summary.json");
        let mut summary = read_json(&summary_path)?.unwrap_or_else(|| json!({}));
        let Some(summary_object) = summary.as_object_mut() else {
            bail!(
                InvalidData,
                "{} is not a JSON object",
                summary_path.display()
            );
        };
        let retrieval = summary_object
            .entry("Retrieval")
            .or_insert_with(|| json!({}));
        let Some(retrieval) = retrieval.as_object_mut() else {
            bail!(
                InvalidData,
                "{}: Retrieval is not an object",
                summary_path.display()
            );
        };
        retrieval.insert(
            task.name.clone(),
            json!({
                "main_metric": MAIN_SCORE,
                "main_score": (result.main_score * 10_000.0).round() / 100.0,
                "eval_time (s)": format!("{:.2}", result.evaluation_time),
            }),
        );
        write_json(&summary_path, &summary)
    }
}

impl Observer for JmtebFiles {
    fn finished(&mut self, task: &Task, result: &TaskResult) -> std::result::Result<(), BoxError> {
        Ok(self.save(task, result)?)
    }
}

fn read_json(path: &Path) -> Result<Option<Value>> {
    match fs::read_to_string(path) {
        Ok(text) => Ok(Some(serde_json::from_str(&text).context(path.display())?)),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(Error::from(error).context(path.display())),
    }
}

fn write_json(path: &Path, value: &Value) -> Result<()> {
    let text = serde_json::to_string_pretty(value)?;
    fs::write(path, text + "\n").context(path.display())
}

/// Prints a line when each task starts and ends.
pub struct Progress {
    out: Box<dyn Write + Send>,
}

impl Progress {
    /// Prints to standard error.
    pub fn stderr() -> Self {
        Self::to(std::io::stderr())
    }

    /// Prints to this writer.
    pub fn to(out: impl Write + Send + 'static) -> Self {
        Self { out: Box::new(out) }
    }
}

impl Observer for Progress {
    fn started(
        &mut self,
        task: &Task,
        data: &Dataset,
        queries: usize,
    ) -> std::result::Result<(), BoxError> {
        writeln!(
            self.out,
            "{} ({}): {} documents, {queries} queries",
            task.name,
            data.split,
            data.corpus.len()
        )?;
        Ok(())
    }

    fn finished(&mut self, task: &Task, result: &TaskResult) -> std::result::Result<(), BoxError> {
        writeln!(
            self.out,
            "{} ({}): nDCG@10 {:.5} in {:.1} s",
            task.name, result.split, result.main_score, result.evaluation_time
        )?;
        Ok(())
    }
}
