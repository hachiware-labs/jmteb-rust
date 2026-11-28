//! The evaluator on a small task, with injected parts and without the network.

mod common;

use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::sync::{Arc, Mutex};

use common::{Scratch, fill_cache, small_task};
use jmteb_rust::evaluate::BoxError;
use jmteb_rust::observers::{JmtebFiles, Progress};
use jmteb_rust::{
    Dataset, Doc, Document, ErrorKind, Evaluator, Join, Loader, Observer, Qrel, Query, Retriever,
    Source, Task, TaskResult,
};

fn l(rank: f64) -> f64 {
    1.0 / (rank + 1.0).log2()
}

fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-9, "{a} != {b}");
}

/// Answers each query with a fixed ranking, and records what it was given.
#[derive(Default)]
struct Fixed {
    rankings: HashMap<&'static str, Vec<&'static str>>,
    tasks: Vec<String>,
    indexed: Vec<(String, String)>,
    searched: Vec<(String, usize)>,
}

impl Retriever for Fixed {
    fn index(&mut self, task: &Task, documents: &[Doc<'_>]) -> Result<(), BoxError> {
        self.tasks.push(task.name.clone());
        self.indexed = documents
            .iter()
            .map(|doc| (doc.id.to_owned(), doc.text.to_owned()))
            .collect();
        Ok(())
    }

    fn search(&mut self, query: &str, k: usize) -> Result<Vec<String>, BoxError> {
        self.searched.push((query.to_owned(), k));
        let ranking = self
            .rankings
            .get(query)
            .ok_or("no ranking for this query")?;
        Ok(ranking.iter().map(|id| (*id).to_owned()).collect())
    }
}

fn fixed() -> Fixed {
    Fixed {
        // Repeated ids, as chunks of one document, count once.
        rankings: HashMap::from([
            ("住民票はどこで", vec!["d1", "d1", "d3", "d2"]),
            ("税", vec!["d2", "d3"]),
        ]),
        ..Fixed::default()
    }
}

fn setup(name: &str) -> (Scratch, Task, Loader) {
    let scratch = Scratch::new(name);
    let task = small_task(&scratch.0.join("source"));
    let cache = scratch.0.join("cache");
    fill_cache(&cache, &scratch.0.join("source"), &task);
    let loader = Loader::with_cache(&cache).offline(true);
    (scratch, task, loader)
}

/// q1: d1 (2) and d2 (1) are relevant, ranked d1, d3, d2. q2: d3 (1), ranked second.
fn expected_ndcg_q1() -> f64 {
    (2.0 * l(1.0) + l(3.0)) / (2.0 * l(1.0) + l(2.0))
}

/// Records the events it is told about.
#[derive(Clone, Default)]
struct Events(Arc<Mutex<Vec<String>>>);

impl Observer for Events {
    fn started(&mut self, task: &Task, data: &Dataset, queries: usize) -> Result<(), BoxError> {
        self.0.lock().unwrap().push(format!(
            "started {} {} {} {queries}",
            task.name,
            data.split,
            data.corpus.len()
        ));
        Ok(())
    }

    fn finished(&mut self, task: &Task, result: &TaskResult) -> Result<(), BoxError> {
        self.0
            .lock()
            .unwrap()
            .push(format!("finished {} {:.5}", task.name, result.main_score));
        Ok(())
    }
}

#[derive(Clone, Default)]
struct Buffer(Arc<Mutex<Vec<u8>>>);

impl Write for Buffer {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[test]
fn runs_a_retriever_and_tells_the_observers() {
    let (scratch, task, loader) = setup("retriever");
    let mut retriever = fixed();
    let events = Events::default();
    let printed = Buffer::default();
    let results = Evaluator::new([task.clone()])
        .source(loader)
        .observe(events.clone())
        .observe(Progress::to(printed.clone()))
        .run(&mut retriever)
        .unwrap();

    assert_eq!(retriever.tasks, ["SmallRetrieval"]);
    assert_eq!(
        retriever.indexed,
        [
            ("d1".to_owned(), "住民票 住民票の取り方。".to_owned()),
            ("d2".to_owned(), "本文だけ".to_owned()),
            ("d3".to_owned(), "税の話".to_owned()),
        ]
    );
    // Only the judged queries are searched, for 100 documents each.
    assert_eq!(
        retriever.searched,
        [("住民票はどこで".to_owned(), 100), ("税".to_owned(), 100)]
    );

    let result = &results.tasks[0];
    assert_eq!(result.split, "test");
    assert_eq!(result.queries[0].top10, ["d1", "d3", "d2"]);
    close(result.queries[0].scores["ndcg_at_10"], expected_ndcg_q1());
    close(result.queries[1].scores["ndcg_at_10"], l(2.0));
    close(result.queries[1].scores["mrr_at_10"], 0.5);
    close(result.main_score, (expected_ndcg_q1() + l(2.0)) / 2.0);
    close(result.scores["recall_at_10"], 1.0);
    close(result.scores["mrr_at_10"], 0.75);
    assert!(result.public.is_none());
    assert!(results.table().contains("| SmallRetrieval | test | "));

    assert_eq!(
        *events.0.lock().unwrap(),
        [
            "started SmallRetrieval test 3 2".to_owned(),
            format!("finished SmallRetrieval {:.5}", result.main_score),
        ]
    );
    let printed = String::from_utf8(printed.0.lock().unwrap().clone()).unwrap();
    assert!(
        printed.starts_with("SmallRetrieval (test): 3 documents, 2 queries\n"),
        "{printed}"
    );
    drop(scratch);
}

#[test]
fn saves_the_files_of_jmteb() {
    let (scratch, task, loader) = setup("files");
    let output = scratch.0.join("results");
    fs::create_dir_all(&output).unwrap();
    fs::write(
        output.join("summary.json"),
        r#"{"STS": {"JSTS": {"main_score": 80.0}}}"#,
    )
    .unwrap();
    let results = Evaluator::new([task.clone()])
        .source(loader)
        .observe(JmtebFiles::new(&output))
        .run(&mut fixed())
        .unwrap();
    let result = &results.tasks[0];

    let saved: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(output.join("SmallRetrieval.json")).unwrap())
            .unwrap();
    assert_eq!(saved["task_name"], "SmallRetrieval");
    assert_eq!(saved["dataset_revision"], task.revision);
    let entry = &saved["scores"]["test"][0];
    assert_eq!(entry["hf_subset"], "default");
    close(entry["main_score"].as_f64().unwrap(), result.main_score);
    close(entry["ndcg_at_10"].as_f64().unwrap(), result.main_score);
    assert!(entry["map_at_100"].is_number());

    let summary: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(output.join("summary.json")).unwrap()).unwrap();
    // What was there stays; the task is added in percent, as JMTEB writes it.
    assert_eq!(summary["STS"]["JSTS"]["main_score"], 80.0);
    let entry = &summary["Retrieval"]["SmallRetrieval"];
    assert_eq!(entry["main_metric"], "ndcg_at_10");
    close(
        entry["main_score"].as_f64().unwrap(),
        (result.main_score * 10_000.0).round() / 100.0,
    );
    assert!(entry["eval_time (s)"].is_string());
}

/// Data from memory instead of the cache.
struct Memory;

impl Source for Memory {
    fn load(&self, task: &Task, split: &str) -> Result<Dataset, BoxError> {
        let text = |id: &str, text: &str| Document {
            id: id.to_owned(),
            title: String::new(),
            text: text.to_owned(),
        };
        Ok(Dataset {
            task: task.name.clone(),
            repository: task.repository.clone(),
            revision: task.revision.clone(),
            subset: None,
            split: split.to_owned(),
            license: task.license.clone(),
            join: Join::TitleSpaceText,
            files: Vec::new(),
            corpus: vec![text("a", "りんご"), text("b", "みかん")],
            queries: vec![Query {
                id: "q".to_owned(),
                text: "みかん".to_owned(),
            }],
            qrels: vec![Qrel {
                query_id: "q".to_owned(),
                document_id: "b".to_owned(),
                score: 1,
            }],
        })
    }
}

#[test]
fn reads_an_injected_source() {
    let task = jmteb_rust::get_task("MintakaRetrieval").unwrap();
    let mut retriever = Fixed {
        rankings: HashMap::from([("みかん", vec!["b", "a"])]),
        ..Fixed::default()
    };
    let results = Evaluator::new([task])
        .source(Memory)
        .split("test")
        .top_k(5)
        .run(&mut retriever)
        .unwrap();
    assert_eq!(retriever.searched, [("みかん".to_owned(), 5)]);
    let result = &results.tasks[0];
    close(result.main_score, 1.0);
    // The published value of the task is set beside it.
    let difference = result.difference_from_public().unwrap();
    close(difference, 1.0 - 0.3353);
}

#[test]
fn stops_on_an_id_that_is_not_a_document() {
    let (_scratch, task, loader) = setup("unknown-id");
    let mut retriever = Fixed {
        rankings: HashMap::from([("住民票はどこで", vec!["d1#chunk-0"]), ("税", vec!["d3"])]),
        ..Fixed::default()
    };
    let error = Evaluator::new([task])
        .source(loader)
        .run(&mut retriever)
        .unwrap_err();
    assert_eq!(
        error.message(),
        "SmallRetrieval (test): query q1 returned \"d1#chunk-0\", which is not a document id of the corpus"
    );
    assert_eq!(error.kind(), ErrorKind::InvalidRanking);
}

struct Failing;

impl Observer for Failing {
    fn finished(&mut self, _task: &Task, _result: &TaskResult) -> Result<(), BoxError> {
        Err("disk full".into())
    }
}

#[test]
fn passes_errors_with_the_task() {
    let (_scratch, task, loader) = setup("error");
    let error = Evaluator::new([task.clone()])
        .source(loader.clone())
        .run(&mut Fixed::default())
        .unwrap_err();
    assert_eq!(
        error.message(),
        "SmallRetrieval (test): search: no ranking for this query"
    );
    assert_eq!(error.kind(), ErrorKind::Retriever);
    // The error of the retriever is kept, to downcast.
    assert_eq!(
        error.get_ref().unwrap().to_string(),
        "no ranking for this query"
    );
    let error = Evaluator::new([task])
        .source(loader)
        .observe(Failing)
        .run(&mut fixed())
        .unwrap_err();
    assert_eq!(
        error.message(),
        "SmallRetrieval (test): observer: disk full"
    );
    assert_eq!(error.kind(), ErrorKind::Observer);
}

#[test]
fn finds_tasks_by_name() {
    let tasks = jmteb_rust::get_tasks(&["JaGovFaqsRetrieval", "mteb/MintakaRetrieval"]).unwrap();
    let names: Vec<&str> = tasks.iter().map(|task| task.name.as_str()).collect();
    assert_eq!(names, ["JaGovFaqsRetrieval", "MintakaRetrieval"]);
    let error = jmteb_rust::get_task("JSTS").unwrap_err();
    assert!(error.message().starts_with("Unknown task JSTS."), "{error}");
    assert_eq!(error.kind(), ErrorKind::UnknownTask);
    assert_eq!(jmteb_rust::get_tasks_of_stage(1).len(), 5);
    assert_eq!(jmteb_rust::get_tasks_of_stage(2).len(), 2);
}

#[test]
fn an_evaluator_and_its_errors_can_move_to_another_thread() {
    fn send<T: Send>() {}
    fn send_sync<T: Send + Sync>() {}
    send::<Evaluator>();
    send::<Progress>();
    send_sync::<jmteb_rust::Error>();
    send_sync::<Loader>();
}
