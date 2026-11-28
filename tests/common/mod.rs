//! Helpers shared by the tests: small parquet files, a task over them, and a scratch folder.
#![allow(dead_code)]

use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use jmteb_rust::fetch;
use jmteb_rust::{FileRef, Join, Split, Task};
use parquet::basic::Compression;
use parquet::data_type::{ByteArray, ByteArrayType, Int64Type};
use parquet::file::properties::WriterProperties;
use parquet::file::writer::SerializedFileWriter;
use parquet::schema::parser::parse_message_type;

pub enum Column {
    Text(&'static str, Vec<Option<&'static str>>),
    Integer(&'static str, Vec<i64>),
}

/// Writes a parquet file with optional columns and Snappy, as the Hugging Face files are.
pub fn write_parquet(path: &Path, columns: Vec<Column>) {
    let fields: Vec<String> = columns
        .iter()
        .map(|column| match column {
            Column::Text(name, _) => format!("OPTIONAL BYTE_ARRAY {name} (UTF8);"),
            Column::Integer(name, _) => format!("OPTIONAL INT64 {name};"),
        })
        .collect();
    let schema = Arc::new(
        parse_message_type(&format!("message schema {{ {} }}", fields.join(" "))).unwrap(),
    );
    let properties = Arc::new(
        WriterProperties::builder()
            .set_compression(Compression::SNAPPY)
            .build(),
    );
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    let mut writer =
        SerializedFileWriter::new(File::create(path).unwrap(), schema, properties).unwrap();
    let mut group = writer.next_row_group().unwrap();
    for column in &columns {
        let mut writer = group.next_column().unwrap().unwrap();
        match column {
            Column::Text(_, values) => {
                let levels: Vec<i16> = values
                    .iter()
                    .map(|value| i16::from(value.is_some()))
                    .collect();
                let data: Vec<ByteArray> = values
                    .iter()
                    .flatten()
                    .map(|value| ByteArray::from(*value))
                    .collect();
                writer
                    .typed::<ByteArrayType>()
                    .write_batch(&data, Some(&levels), None)
                    .unwrap();
            }
            Column::Integer(_, values) => {
                let levels = vec![1; values.len()];
                writer
                    .typed::<Int64Type>()
                    .write_batch(values, Some(&levels), None)
                    .unwrap();
            }
        }
        writer.close().unwrap();
    }
    group.close().unwrap();
    writer.close().unwrap();
}

/// A temporary folder of this test, removed when dropped.
pub struct Scratch(pub PathBuf);

impl Scratch {
    pub fn new(name: &str) -> Self {
        static COUNT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "jmteb-rust-test-{}-{name}-{}",
            std::process::id(),
            COUNT.fetch_add(1, Ordering::SeqCst)
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Writes the three files of a small task into `dir` and returns a task definition for them.
pub fn small_task(dir: &Path) -> Task {
    let corpus = dir.join("corpus.parquet");
    let queries = dir.join("queries.parquet");
    let qrels = dir.join("qrels.parquet");
    write_parquet(
        &corpus,
        vec![
            Column::Text("_id", vec![Some("d1"), Some("d2"), Some("d3")]),
            Column::Text(
                "text",
                vec![
                    Some("住民票の取り方。"),
                    Some("　本文だけ\n"),
                    Some("税の話"),
                ],
            ),
            Column::Text("title", vec![Some("住民票"), Some(""), None]),
        ],
    );
    write_parquet(
        &queries,
        vec![
            Column::Text("id", vec![Some("q1"), Some("q2"), Some("q3")]),
            Column::Text(
                "text",
                vec![Some("住民票はどこで"), Some("税"), Some("判定のない質問")],
            ),
        ],
    );
    write_parquet(
        &qrels,
        vec![
            Column::Text("query-id", vec![Some("q1"), Some("q1"), Some("q2")]),
            Column::Text("corpus-id", vec![Some("d1"), Some("d2"), Some("d3")]),
            Column::Integer("score", vec![2, 1, 1]),
        ],
    );
    let file = |path: &Path, name: &str| FileRef {
        path: format!("{name}/test-00000-of-00001.parquet"),
        sha256: fetch::sha256_file(path).unwrap(),
        size: fs::metadata(path).unwrap().len(),
    };
    Task {
        name: "SmallRetrieval".to_owned(),
        description: "試験用".to_owned(),
        stage: 1,
        repository: "test/SmallRetrieval".to_owned(),
        revision: "0123456789abcdef0123456789abcdef01234567".to_owned(),
        subset: None,
        license: "CC-BY-4.0".to_owned(),
        join: Join::TitleSpaceText,
        expected_documents: 3,
        splits: vec![Split {
            name: "test".to_owned(),
            corpus: file(&corpus, "corpus"),
            queries: file(&queries, "queries"),
            qrels: file(&qrels, "qrels"),
            expected_queries: 3,
            expected_qrels: 3,
        }],
        default_split: "test".to_owned(),
        verifiable: true,
        public: vec![],
    }
}

/// Copies the source files of `task` into the cache layout, as a download would leave them.
pub fn fill_cache(cache: &Path, source: &Path, task: &Task) {
    let split = &task.splits[0];
    for (file, name) in [
        (&split.corpus, "corpus.parquet"),
        (&split.queries, "queries.parquet"),
        (&split.qrels, "qrels.parquet"),
    ] {
        let target = fetch::cached_path(cache, task, file);
        fs::create_dir_all(target.parent().unwrap()).unwrap();
        fs::copy(source.join(name), target).unwrap();
    }
}
