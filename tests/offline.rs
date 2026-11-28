//! From fetching to export, with small parquet files and no network.

use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use jmteb_rust::fetch::{self, Origin};
use jmteb_rust::{FileRef, Join, Loader, Split, Task};
use parquet::basic::Compression;
use parquet::data_type::{ByteArray, ByteArrayType, Int64Type};
use parquet::file::properties::WriterProperties;
use parquet::file::writer::SerializedFileWriter;
use parquet::schema::parser::parse_message_type;

enum Column {
    Text(&'static str, Vec<Option<&'static str>>),
    Integer(&'static str, Vec<i64>),
}

/// Writes a parquet file with optional columns and Snappy, as the Hugging Face files are.
fn write_parquet(path: &Path, columns: Vec<Column>) {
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
struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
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
fn small_task(dir: &Path) -> Task {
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
        verifiable: true,
        public: vec![],
    }
}

/// Copies the source files of `task` into the cache layout, as a download would leave them.
fn fill_cache(cache: &Path, source: &Path, task: &Task) {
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

#[test]
fn loads_a_split_from_the_cache_without_the_network() {
    let scratch = Scratch::new("load");
    let task = small_task(&scratch.0.join("source"));
    let cache = scratch.0.join("cache");
    fill_cache(&cache, &scratch.0.join("source"), &task);
    let data = Loader::with_cache(&cache)
        .offline(true)
        .load(&task, "test")
        .unwrap();

    let ids: Vec<&str> = data
        .corpus
        .iter()
        .map(|document| document.id.as_str())
        .collect();
    assert_eq!(ids, ["d1", "d2", "d3"]);
    assert_eq!(
        data.document_text(&data.corpus[0]),
        "住民票 住民票の取り方。"
    );
    // An empty or null title leaves the text, stripped as Python's str.strip does.
    assert_eq!(data.document_text(&data.corpus[1]), "本文だけ");
    assert_eq!(data.document_text(&data.corpus[2]), "税の話");
    assert_eq!(data.queries[1].text, "税");

    let relevance = data.relevance();
    assert_eq!(relevance["q1"]["d1"], 2);
    assert_eq!(relevance["q1"]["d2"], 1);
    assert_eq!(relevance["q2"]["d3"], 1);
    let judged: Vec<&str> = data
        .judged_queries()
        .iter()
        .map(|query| query.id.as_str())
        .collect();
    assert_eq!(judged, ["q1", "q2"]);
    assert_eq!(data.files[0].sha256, task.splits[0].corpus.sha256);
}

#[test]
fn stops_when_a_count_differs() {
    let scratch = Scratch::new("count");
    let mut task = small_task(&scratch.0.join("source"));
    let cache = scratch.0.join("cache");
    fill_cache(&cache, &scratch.0.join("source"), &task);
    task.expected_documents = 4;
    task.splits[0].expected_qrels = 2;
    let error = Loader::with_cache(&cache)
        .offline(true)
        .load(&task, "test")
        .unwrap_err();
    assert_eq!(
        error.message(),
        "SmallRetrieval (test): 3 documents, not 4; 3 qrels, not 2"
    );
}

#[test]
fn stops_when_the_qrels_name_a_missing_document() {
    let scratch = Scratch::new("qrels");
    let source = scratch.0.join("source");
    let mut task = small_task(&source);
    write_parquet(
        &source.join("qrels.parquet"),
        vec![
            Column::Text("query-id", vec![Some("q1"), Some("q9"), Some("q2")]),
            Column::Text("corpus-id", vec![Some("d1"), Some("d2"), Some("d9")]),
            Column::Integer("score", vec![1, 1, 1]),
        ],
    );
    let qrels = source.join("qrels.parquet");
    task.splits[0].qrels.sha256 = fetch::sha256_file(&qrels).unwrap();
    task.splits[0].qrels.size = fs::metadata(&qrels).unwrap().len();
    let cache = scratch.0.join("cache");
    fill_cache(&cache, &source, &task);
    let error = Loader::with_cache(&cache)
        .offline(true)
        .load(&task, "test")
        .unwrap_err();
    assert_eq!(
        error.message(),
        "SmallRetrieval (test): 1 qrels name a document that is not in the corpus; 1 qrels name a query that is not in the queries"
    );
}

#[test]
fn offline_refuses_a_missing_or_changed_file() {
    let scratch = Scratch::new("offline");
    let task = small_task(&scratch.0.join("source"));
    let cache = scratch.0.join("cache");
    let loader = Loader::with_cache(&cache).offline(true);
    let error = loader.load(&task, "test").unwrap_err();
    assert!(error.message().contains("is not in the cache"), "{error}");

    fill_cache(&cache, &scratch.0.join("source"), &task);
    let corpus = fetch::cached_path(&cache, &task, &task.splits[0].corpus);
    fs::write(&corpus, b"changed").unwrap();
    let error = loader.load(&task, "test").unwrap_err();
    assert!(
        error.message().contains("the cached file has SHA-256"),
        "{error}"
    );

    let error = loader.load(&task, "dev").unwrap_err();
    assert_eq!(
        error.message(),
        "SmallRetrieval has no split dev. It has test."
    );
}

/// A server on 127.0.0.1 that answers each GET with the bytes `serve` gives for its path.
fn serve(
    serve: impl Fn(&str) -> Option<Vec<u8>> + Send + 'static,
) -> (String, Arc<Mutex<Vec<String>>>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = format!("http://{}", listener.local_addr().unwrap());
    let requests = Arc::new(Mutex::new(Vec::new()));
    let seen = Arc::clone(&requests);
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let mut stream = stream.unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            let path = line.split_whitespace().nth(1).unwrap_or("").to_owned();
            loop {
                let mut header = String::new();
                if reader.read_line(&mut header).unwrap() == 0 || header == "\r\n" {
                    break;
                }
            }
            seen.lock().unwrap().push(path.clone());
            let response = match serve(&path) {
                Some(body) => {
                    let mut response = format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    )
                    .into_bytes();
                    response.extend(body);
                    response
                }
                None => b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                    .to_vec(),
            };
            stream.write_all(&response).unwrap();
        }
    });
    (address, requests)
}

#[test]
fn downloads_once_and_then_uses_the_cache() {
    let scratch = Scratch::new("download");
    let source = scratch.0.join("source");
    let task = small_task(&source);
    let files: Vec<(String, Vec<u8>)> = ["corpus", "queries", "qrels"]
        .iter()
        .map(|name| {
            let mut bytes = Vec::new();
            File::open(source.join(format!("{name}.parquet")))
                .unwrap()
                .read_to_end(&mut bytes)
                .unwrap();
            (
                format!(
                    "/datasets/test/SmallRetrieval/resolve/{}/{name}/test-00000-of-00001.parquet",
                    task.revision
                ),
                bytes,
            )
        })
        .collect();
    let (endpoint, requests) = serve(move |path| {
        files
            .iter()
            .find(|(url, _)| url == path)
            .map(|(_, bytes)| bytes.clone())
    });
    let cache = scratch.0.join("cache");
    let split = &task.splits[0];
    let (path, origin) = fetch::ensure(&cache, &endpoint, &task, &split.corpus, false).unwrap();
    assert_eq!(origin, Origin::Downloaded);
    assert_eq!(fetch::sha256_file(&path).unwrap(), split.corpus.sha256);
    let (_, origin) = fetch::ensure(&cache, &endpoint, &task, &split.corpus, false).unwrap();
    assert_eq!(origin, Origin::Cache);
    assert_eq!(requests.lock().unwrap().len(), 1);

    let data = Loader::with_cache(&cache)
        .endpoint(endpoint)
        .load(&task, "test")
        .unwrap();
    assert_eq!(data.corpus.len(), 3);
    assert_eq!(requests.lock().unwrap().len(), 3);
}

#[test]
fn rejects_a_download_with_another_hash() {
    let scratch = Scratch::new("corrupt");
    let task = small_task(&scratch.0.join("source"));
    let (endpoint, _) = serve(|_| Some(b"not the parquet file".to_vec()));
    let cache = scratch.0.join("cache");
    let split = &task.splits[0];
    let error = fetch::ensure(&cache, &endpoint, &task, &split.corpus, false).unwrap_err();
    assert!(
        error.message().contains("The downloaded file has SHA-256"),
        "{error}"
    );
    let path = fetch::cached_path(&cache, &task, &split.corpus);
    assert!(!path.exists());
    assert!(!path.with_extension("parquet.part").exists());
}

#[test]
fn exports_the_beir_layout() {
    let scratch = Scratch::new("export");
    let task = small_task(&scratch.0.join("source"));
    let cache = scratch.0.join("cache");
    fill_cache(&cache, &scratch.0.join("source"), &task);
    let data = Loader::with_cache(&cache)
        .offline(true)
        .load(&task, "test")
        .unwrap();
    let output = scratch.0.join("out");
    jmteb_rust::beir::write(&task, &data, &output).unwrap();

    let corpus = fs::read_to_string(output.join("corpus.jsonl")).unwrap();
    assert_eq!(
        corpus.lines().next().unwrap(),
        r#"{"_id":"d1","text":"住民票の取り方。","title":"住民票"}"#
    );
    assert_eq!(corpus.lines().count(), 3);
    let queries = fs::read_to_string(output.join("queries.jsonl")).unwrap();
    assert_eq!(
        queries.lines().nth(2).unwrap(),
        r#"{"_id":"q3","text":"判定のない質問"}"#
    );
    assert_eq!(
        fs::read_to_string(output.join("qrels").join("test.tsv")).unwrap(),
        "query-id\tcorpus-id\tscore\nq1\td1\t2\nq1\td2\t1\nq2\td3\t1\n"
    );
    let metadata: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(output.join("jmteb.json")).unwrap()).unwrap();
    assert_eq!(metadata["revision"], task.revision);
    assert_eq!(metadata["counts"]["judged_queries"], 2);
    assert_eq!(metadata["license"], "CC-BY-4.0");
    assert_eq!(metadata["join"], "title_space_text");

    let error = jmteb_rust::beir::write(&task, &data, &output).unwrap_err();
    assert!(error.message().ends_with("is not empty."), "{error}");
}
