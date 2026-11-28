//! From fetching to export, with small parquet files and no network.

mod common;

use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};

use common::{Column, Scratch, fill_cache, small_task, write_parquet};
use jmteb_rust::fetch::{self, Origin};
use jmteb_rust::{ErrorKind, Loader};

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
    assert_eq!(error.kind(), ErrorKind::InvalidData);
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
    assert_eq!(error.kind(), ErrorKind::NotCached);

    fill_cache(&cache, &scratch.0.join("source"), &task);
    let corpus = fetch::cached_path(&cache, &task, &task.splits[0].corpus);
    fs::write(&corpus, b"changed").unwrap();
    let error = loader.load(&task, "test").unwrap_err();
    assert!(
        error.message().contains("the cached file has SHA-256"),
        "{error}"
    );
    assert_eq!(error.kind(), ErrorKind::HashMismatch);

    let error = loader.load(&task, "dev").unwrap_err();
    assert_eq!(
        error.message(),
        "SmallRetrieval has no split dev. It has test."
    );
    assert_eq!(error.kind(), ErrorKind::UnknownSplit);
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
    assert_eq!(error.kind(), ErrorKind::HashMismatch);
    let path = fetch::cached_path(&cache, &task, &split.corpus);
    assert!(!path.exists());
    assert!(!path.with_extension("parquet.part").exists());
}

#[test]
fn names_a_failed_connection_a_network_error() {
    let scratch = Scratch::new("network");
    let task = small_task(&scratch.0.join("source"));
    // Nothing listens on a port that was just freed.
    let port = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let endpoint = format!("http://127.0.0.1:{port}");
    let cache = scratch.0.join("cache");
    let error = fetch::ensure(&cache, &endpoint, &task, &task.splits[0].corpus, false).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Network, "{error}");
    assert!(error.get_ref().is_some());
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

#[test]
fn reuses_a_cached_file_with_the_same_hash() {
    let scratch = Scratch::new("reuse");
    let source = scratch.0.join("source");
    let mut task = small_task(&source);
    // A second split whose corpus is the same file under another path, as in MLDR.
    let mut dev = task.splits[0].clone();
    dev.name = "dev".to_owned();
    dev.corpus.path = "corpus/dev-00000-of-00001.parquet".to_owned();
    task.splits.insert(0, dev);
    let cache = scratch.0.join("cache");
    let test = task.splits[1].clone();
    let mut only_test = task.clone();
    only_test.splits = vec![test];
    fill_cache(&cache, &source, &only_test);

    let corpus = &task.splits[0].corpus;
    let (path, origin) = fetch::ensure(&cache, "http://127.0.0.1:9", &task, corpus, true).unwrap();
    assert_eq!(origin, Origin::Reused);
    assert_eq!(fetch::sha256_file(&path).unwrap(), corpus.sha256);
    let data = Loader::with_cache(&cache)
        .offline(true)
        .load(&task, "dev")
        .unwrap();
    assert_eq!(data.corpus.len(), 3);
}
