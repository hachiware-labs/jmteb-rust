//! Writes a dataset in the BEIR layout that MTEB and most retrieval tools read.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

use serde_json::json;

use crate::bail;
use crate::dataset::Dataset;
use crate::error::{Context, Result};
use crate::task::Task;

/// Writes `corpus.jsonl`, `queries.jsonl`, `qrels/<split>.tsv` and `jmteb.json` (the source,
/// revision, hashes, counts, license and published value) into `output`, which must be empty
/// or not exist.
pub fn write(task: &Task, data: &Dataset, output: &Path) -> Result<()> {
    if output.exists() {
        let mut entries = fs::read_dir(output).context(output.display())?;
        if entries.next().is_some() {
            bail!(Other, "{} is not empty.", output.display());
        }
    }
    for qrel in &data.qrels {
        if [&qrel.query_id, &qrel.document_id]
            .iter()
            .any(|id| id.contains(['\t', '\n', '\r']))
        {
            bail!(
                InvalidData,
                "A qrel id holds a tab or a line break: {qrel:?}"
            );
        }
    }
    let qrels_dir = output.join("qrels");
    fs::create_dir_all(&qrels_dir).context(qrels_dir.display())?;
    lines(&output.join("corpus.jsonl"), |out| {
        for document in &data.corpus {
            let line =
                json!({ "_id": document.id, "title": document.title, "text": document.text });
            writeln!(out, "{line}")?;
        }
        Ok(())
    })?;
    lines(&output.join("queries.jsonl"), |out| {
        for query in &data.queries {
            writeln!(out, "{}", json!({ "_id": query.id, "text": query.text }))?;
        }
        Ok(())
    })?;
    lines(&qrels_dir.join(format!("{}.tsv", data.split)), |out| {
        writeln!(out, "query-id\tcorpus-id\tscore")?;
        for qrel in &data.qrels {
            writeln!(
                out,
                "{}\t{}\t{}",
                qrel.query_id, qrel.document_id, qrel.score
            )?;
        }
        Ok(())
    })?;
    lines(&output.join("jmteb.json"), |out| {
        writeln!(
            out,
            "{}",
            serde_json::to_string_pretty(&metadata(task, data))?
        )?;
        Ok(())
    })
}

/// What `jmteb.json` holds.
pub fn metadata(task: &Task, data: &Dataset) -> serde_json::Value {
    json!({
        "task": task.name,
        "repository": data.repository,
        "revision": data.revision,
        "subset": data.subset,
        "split": data.split,
        "license": data.license,
        "join": data.join,
        "files": data.files,
        "counts": {
            "documents": data.corpus.len(),
            "queries": data.queries.len(),
            "judged_queries": data.judged_queries().len(),
            "qrels": data.qrels.len(),
        },
        "public": task.public_value(&data.split),
        "tool": { "name": env!("CARGO_PKG_NAME"), "version": env!("CARGO_PKG_VERSION") },
    })
}

fn lines(path: &Path, write: impl FnOnce(&mut BufWriter<File>) -> Result<()>) -> Result<()> {
    let mut file = BufWriter::new(File::create(path).context(path.display())?);
    write(&mut file).context(path.display())?;
    file.flush().context(path.display())?;
    Ok(())
}
