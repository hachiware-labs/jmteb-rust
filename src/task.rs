//! The tasks the crate knows, each fixed to a revision of its Hugging Face files.

use serde::Serialize;

use crate::error::{Error, ErrorKind, Result};

/// How the title and the text of a corpus row become one document.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum Join {
    /// `(title + " " + text).strip()`, as MTEB builds the input of the embedding model
    /// (`corpus_to_str` in `mteb`). An empty title leaves the text alone.
    TitleSpaceText,
}

impl Join {
    /// Joins a title and a text by this rule.
    ///
    /// ```
    /// use jmteb_rust::Join;
    /// assert_eq!(Join::TitleSpaceText.apply("題", "本文"), "題 本文");
    /// assert_eq!(Join::TitleSpaceText.apply("", "本文"), "本文");
    /// ```
    pub fn apply(self, title: &str, text: &str) -> String {
        match self {
            Join::TitleSpaceText => format!("{title} {text}").trim().to_owned(),
        }
    }
}

/// One parquet file of a task, as the Hugging Face repository holds it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct FileRef {
    /// The path in the repository, such as `corpus/test-00000-of-00001.parquet`.
    pub path: String,
    /// The SHA-256 of the file (the LFS object id), in lower-case hex.
    pub sha256: String,
    /// The size in bytes.
    pub size: u64,
}

/// The files and the expected counts of one split.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Split {
    /// `test` or `dev`.
    pub name: String,
    /// The corpus file. Every split of a task has the same corpus.
    pub corpus: FileRef,
    /// The queries file.
    pub queries: FileRef,
    /// The qrels file.
    pub qrels: FileRef,
    /// The number of rows the queries file must have.
    pub expected_queries: usize,
    /// The number of rows the qrels file must have.
    pub expected_qrels: usize,
}

/// A published score of a model on a split, to compare a measurement with.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PublicValue {
    /// The Hugging Face name of the model, such as `cl-nagoya/ruri-v3-310m`.
    pub model: String,
    /// The split the value was measured on.
    pub split: String,
    /// The main score of MTEB retrieval tasks.
    pub ndcg_at_10: f64,
    /// The share of the relevant documents found in the first 10.
    pub recall_at_10: f64,
    /// The mean reciprocal rank of the first relevant document in the first 10.
    pub mrr_at_10: f64,
    /// The data revision the value was measured on.
    pub dataset_revision: String,
    /// The version of `mteb` that measured it.
    pub mteb_version: String,
    /// The result file the value is read from.
    pub url: String,
}

/// A retrieval task: where its data is, what it must hold, and what to compare with.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Task {
    /// The MTEB name, such as `JaGovFaqsRetrieval`.
    pub name: String,
    /// What the task asks, in Japanese.
    pub description: String,
    /// A grouping by cost: 1 for the five tasks with short documents that run in minutes, 2 for
    /// the tasks with long documents (MLDR) or knowledge questions (Mintaka).
    pub stage: u8,
    /// The Hugging Face dataset repository, such as `mteb/JaGovFaqsRetrieval`.
    pub repository: String,
    /// The commit of the repository the files are fixed to.
    pub revision: String,
    /// The language subset (`ja`) of a multilingual repository, or `None`.
    pub subset: Option<String>,
    /// The license of the data, as an SPDX id.
    pub license: String,
    /// How the title and the text of a document are joined.
    pub join: Join,
    /// The number of rows the corpus file must have.
    pub expected_documents: usize,
    /// The splits, in the order `dev`, `test`.
    pub splits: Vec<Split>,
    /// The split JMTEB v2 reports: `dev` for MLDR, `test` for the others. [`Evaluator`]
    /// evaluates it unless told otherwise.
    ///
    /// [`Evaluator`]: crate::Evaluator
    pub default_split: String,
    /// Whether nearly every document fits in one chunk of a typical RAG system (about 97% are
    /// 800 characters or shorter). A RAG system that chunks its documents then searches them
    /// as the published values did, so its measurement can be checked against them.
    pub verifiable: bool,
    /// The published values, one for each split that has one.
    pub public: Vec<PublicValue>,
}

impl Task {
    /// The split of this name, or `None`.
    pub fn split(&self, name: &str) -> Option<&Split> {
        self.splits.iter().find(|split| split.name == name)
    }

    /// The names of the splits.
    pub fn split_names(&self) -> Vec<&str> {
        self.splits
            .iter()
            .map(|split| split.name.as_str())
            .collect()
    }

    /// The published value of a split, or `None`.
    pub fn public_value(&self, split: &str) -> Option<&PublicValue> {
        self.public.iter().find(|value| value.split == split)
    }

    /// The URL a file is downloaded from, under `endpoint` (`https://huggingface.co`).
    pub fn url(&self, endpoint: &str, file: &FileRef) -> String {
        format!(
            "{}/datasets/{}/resolve/{}/{}",
            endpoint.trim_end_matches('/'),
            self.repository,
            self.revision,
            file.path
        )
    }
}

fn file(path: &str, sha256: &str, size: u64) -> FileRef {
    FileRef {
        path: path.to_owned(),
        sha256: sha256.to_owned(),
        size,
    }
}

/// The commit of `embeddings-benchmark/results` the published values are read from.
const RESULTS_COMMIT: &str = "af6430eeb1f06249a49567ccd20cc5fd604c05ef";
/// The model revision directory of ruri-v3-310m in that repository.
const RURI_V3_310M: &str = "18b60fb8c2b9df296fb4212bb7d23ef94e579cd3";

fn ruri(task: &str, split: &str, revision: &str, scores: [f64; 3]) -> PublicValue {
    PublicValue {
        model: "cl-nagoya/ruri-v3-310m".to_owned(),
        split: split.to_owned(),
        ndcg_at_10: scores[0],
        recall_at_10: scores[1],
        mrr_at_10: scores[2],
        dataset_revision: revision.to_owned(),
        mteb_version: "2.2.0".to_owned(),
        url: format!(
            "https://github.com/embeddings-benchmark/results/blob/{RESULTS_COMMIT}/results/cl-nagoya__ruri-v3-310m/{RURI_V3_310M}/{task}.json"
        ),
    }
}

struct NlpJournal {
    name: &'static str,
    description: &'static str,
    revision: &'static str,
    corpus: FileRef,
    queries: FileRef,
    scores: [f64; 3],
}

/// The four NLP Journal tasks share the questions or the corpus, and all 510 qrels.
fn nlp_journal(task: NlpJournal) -> Task {
    let qrels = file(
        "qrels/test-00000-of-00001.parquet",
        "576368ee2d0cba3ffa61395437e5e2db508516d31f2c25ac97c053842967475e",
        6803,
    );
    Task {
        name: task.name.to_owned(),
        description: task.description.to_owned(),
        stage: 1,
        repository: format!("mteb/{}", task.name),
        revision: task.revision.to_owned(),
        subset: None,
        license: "CC-BY-4.0".to_owned(),
        join: Join::TitleSpaceText,
        expected_documents: 637,
        splits: vec![Split {
            name: "test".to_owned(),
            corpus: task.corpus,
            queries: task.queries,
            qrels,
            expected_queries: 510,
            expected_qrels: 510,
        }],
        default_split: "test".to_owned(),
        verifiable: task.name == "NLPJournalTitleAbsRetrieval.V2",
        public: vec![ruri(task.name, "test", task.revision, task.scores)],
    }
}

/// Every task the crate knows: stage 1, then stage 2.
fn builtin() -> Vec<Task> {
    let abstracts = || {
        file(
            "corpus/test-00000-of-00001.parquet",
            "8dfb3aa3b56031bbf65778e682b07bbce55b4ce07fa480b72b53ca140e5d2443",
            419_471,
        )
    };
    let intros = || {
        file(
            "corpus/test-00000-of-00001.parquet",
            "e1cab3e5c9f4be82912456624f7a08582018f78767dcfdfd8bb3138b96a4a9ce",
            1_682_785,
        )
    };
    let titles = || {
        file(
            "queries/test-00000-of-00001.parquet",
            "f0e89c4a3d532a2c1a690ae3a818a7389e5a0e3d48750e6ec056857b3f0139a7",
            26_845,
        )
    };
    let abstract_queries = || {
        file(
            "queries/test-00000-of-00001.parquet",
            "18ffca31041d7ec8307e1a094aeb27e28a6ba003243325b5ab1be329bbe12cc2",
            332_635,
        )
    };
    let mldr = "837028901907a7d419b4ab906f28e011ce1cc824";
    let mldr_corpus = |split: &str| {
        file(
            &format!("ja-corpus/{split}-00000-of-00001.parquet"),
            "2924dbf78d20243ea54d530f1ad33ba7661950bc8d1ed3c61867d183f3b02d1e",
            224_328_147,
        )
    };
    let mintaka = "43bc699486e768138ce3a6d4cd859da306ac9eef";
    let govfaqs = "0726b2af53c907628067871e2e7c84e0d8e099c2";
    vec![
        nlp_journal(NlpJournal {
            name: "NLPJournalTitleAbsRetrieval.V2",
            description: "論文の題から概要を探す",
            revision: "7ea085c4107e8554f92409193358790fe40516f8",
            corpus: abstracts(),
            queries: titles(),
            scores: [0.97848, 0.99216, 0.973693],
        }),
        nlp_journal(NlpJournal {
            name: "NLPJournalTitleIntroRetrieval.V2",
            description: "題から序論を探す",
            revision: "39b53c8298ce1948d2a4caaa55fee5b34eeb647e",
            corpus: intros(),
            queries: titles(),
            scores: [0.96532, 0.99412, 0.955563],
        }),
        nlp_journal(NlpJournal {
            name: "NLPJournalAbsIntroRetrieval.V2",
            description: "概要から序論を探す",
            revision: "8a7ae2cbcd62a3df5a880f4e4afff30a977afe0d",
            corpus: intros(),
            queries: abstract_queries(),
            scores: [0.99076, 0.99608, 0.988889],
        }),
        nlp_journal(NlpJournal {
            name: "NLPJournalAbsArticleRetrieval.V2",
            description: "概要から本文を探す",
            revision: "683ad149644acc21180dceeac3a5c57eac171df3",
            corpus: file(
                "corpus/test-00000-of-00001.parquet",
                "d76924117afae035282e26f48eba20c532e36b5daf5b85e38f1a413aaabc3ddc",
                16_549_347,
            ),
            queries: abstract_queries(),
            scores: [0.99587, 0.99804, 0.995098],
        }),
        Task {
            name: "JaGovFaqsRetrieval".to_owned(),
            description: "行政の FAQ。質問から回答を探す".to_owned(),
            stage: 1,
            repository: "mteb/JaGovFaqsRetrieval".to_owned(),
            revision: govfaqs.to_owned(),
            subset: None,
            license: "CC-BY-4.0".to_owned(),
            join: Join::TitleSpaceText,
            expected_documents: 22_794,
            splits: vec![Split {
                name: "test".to_owned(),
                corpus: file(
                    "corpus/test-00000-of-00001.parquet",
                    "adfb0603381ce9e04e2dcb15561f4ae2ba371170ab07848cda0db42d2ea3425b",
                    5_972_179,
                ),
                queries: file(
                    "queries/test-00000-of-00001.parquet",
                    "70d8af556ba8715fc0f30ef9201e5bfae1ce540ea0829643b0ca5fa5b933255a",
                    222_422,
                ),
                qrels: file(
                    "qrels/test-00000-of-00001.parquet",
                    "11e158ddda25162bc9f40d23ebee1c375dfac4796665bbc3b7b13cd75ad72a84",
                    26_787,
                ),
                expected_queries: 2_048,
                expected_qrels: 2_048,
            }],
            default_split: "test".to_owned(),
            verifiable: true,
            public: vec![ruri(
                "JaGovFaqsRetrieval",
                "test",
                govfaqs,
                [0.77257, 0.88916, 0.733625],
            )],
        },
        Task {
            name: "MultiLongDocRetrieval".to_owned(),
            description: "長い文書（MLDR の ja）".to_owned(),
            stage: 2,
            repository: "mteb/MultiLongDocRetrieval".to_owned(),
            revision: mldr.to_owned(),
            subset: Some("ja".to_owned()),
            license: "MIT".to_owned(),
            join: Join::TitleSpaceText,
            expected_documents: 10_000,
            splits: vec![
                Split {
                    name: "dev".to_owned(),
                    corpus: mldr_corpus("dev"),
                    queries: file(
                        "ja-queries/dev-00000-of-00001.parquet",
                        "423b7063d4d6b532dcd3828ee6678288de2f5ae1342c9d70f51f16575bfa6d13",
                        22_783,
                    ),
                    qrels: file(
                        "ja-qrels/dev-00000-of-00001.parquet",
                        "b5f9bdaac6b367c12309d5fd998519991fe33e9db0556f601cd3d7c96bf80170",
                        4_075,
                    ),
                    expected_queries: 200,
                    expected_qrels: 200,
                },
                Split {
                    name: "test".to_owned(),
                    corpus: mldr_corpus("test"),
                    queries: file(
                        "ja-queries/test-00000-of-00001.parquet",
                        "0aa0b64970d27c5efe7c37426effeb06a139ddf5e1f0599c664b74d663028515",
                        22_530,
                    ),
                    qrels: file(
                        "ja-qrels/test-00000-of-00001.parquet",
                        "bdf5858fdd954a0b8567a282893d1c6bfc0db4fd34fccc2f3499dd926049f551",
                        4_064,
                    ),
                    expected_queries: 200,
                    expected_qrels: 200,
                },
            ],
            default_split: "dev".to_owned(),
            verifiable: false,
            public: vec![
                ruri(
                    "MultiLongDocRetrieval",
                    "dev",
                    mldr,
                    [0.44195, 0.54, 0.411238],
                ),
                ruri(
                    "MultiLongDocRetrieval",
                    "test",
                    mldr,
                    [0.43662, 0.54, 0.403603],
                ),
            ],
        },
        Task {
            name: "MintakaRetrieval".to_owned(),
            description: "知識の質問（Mintaka の ja）".to_owned(),
            stage: 2,
            repository: "mteb/MintakaRetrieval".to_owned(),
            revision: mintaka.to_owned(),
            subset: Some("ja".to_owned()),
            license: "CC-BY-4.0".to_owned(),
            join: Join::TitleSpaceText,
            expected_documents: 1_592,
            splits: vec![Split {
                name: "test".to_owned(),
                corpus: file(
                    "ja-corpus/test-00000-of-00001.parquet",
                    "97d7a5bde200ade55377884056cc3528be632ff43a53848359096bd54f96f92e",
                    38_696,
                ),
                queries: file(
                    "ja-queries/test-00000-of-00001.parquet",
                    "ef03ed2d84871cdf23aa84e67edb4407a972f5828112737803b90a8220d12818",
                    114_370,
                ),
                qrels: file(
                    "ja-qrels/test-00000-of-00001.parquet",
                    "bddbd6adb8393953fb91ed8057962d10f93537ac0198292e28406fa4db58f8f3",
                    26_055,
                ),
                expected_queries: 2_312,
                expected_qrels: 2_312,
            }],
            default_split: "test".to_owned(),
            verifiable: false,
            public: vec![ruri(
                "MintakaRetrieval",
                "test",
                mintaka,
                [0.3353, 0.49438, 0.286006],
            )],
        },
    ]
}

/// Every task the crate knows, in the order of the requirements: stage 1, then stage 2.
pub fn tasks() -> Vec<Task> {
    builtin()
}

/// The built-in task of this name, like `get_task_by_name` of JMTEB. The name ignores case
/// and an optional `mteb/` prefix. An unknown name is an error of [`ErrorKind::UnknownTask`].
pub fn get_task(name: &str) -> Result<Task> {
    let tasks = builtin();
    match find(&tasks, name) {
        Some(task) => Ok(task.clone()),
        None => Err(Error::new(
            ErrorKind::UnknownTask,
            format!(
                "Unknown task {name}. The tasks are: {}.",
                tasks
                    .iter()
                    .map(|task| task.name.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        )),
    }
}

/// Every built-in task with one of these names, in the order given, like `get_jmteb_tasks`
/// of JMTEB. The names are matched as [`get_task`] matches them.
pub fn get_tasks(names: &[&str]) -> Result<Vec<Task>> {
    names.iter().map(|name| get_task(name)).collect()
}

/// The built-in tasks of a stage (1 or 2), in order.
pub fn get_tasks_of_stage(stage: u8) -> Vec<Task> {
    builtin()
        .into_iter()
        .filter(|task| task.stage == stage)
        .collect()
}

/// The task of this name, ignoring case and an optional `mteb/` prefix.
fn find<'a>(tasks: &'a [Task], name: &str) -> Option<&'a Task> {
    let name = name.strip_prefix("mteb/").unwrap_or(name);
    tasks
        .iter()
        .find(|task| task.name.eq_ignore_ascii_case(name))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn joins_as_mteb_does() {
        let join = Join::TitleSpaceText;
        assert_eq!(join.apply("題", "本文"), "題 本文");
        assert_eq!(join.apply("", "本文"), "本文");
        assert_eq!(join.apply("", "\u{3000}本文\n"), "本文");
        assert_eq!(join.apply("題", ""), "題");
    }

    #[test]
    fn the_builtin_tasks_are_complete() {
        let tasks = builtin();
        assert_eq!(tasks.len(), 7);
        let mut names: Vec<&str> = tasks.iter().map(|task| task.name.as_str()).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), tasks.len());
        for task in &tasks {
            assert_eq!(task.revision.len(), 40, "{}", task.name);
            assert!(task.repository.ends_with(&task.name), "{}", task.name);
            assert!(!task.splits.is_empty(), "{}", task.name);
            for split in &task.splits {
                for file in [&split.corpus, &split.queries, &split.qrels] {
                    assert_eq!(file.sha256.len(), 64, "{} {}", task.name, file.path);
                    assert!(file.sha256.bytes().all(|byte| byte.is_ascii_hexdigit()));
                    assert!(file.path.ends_with(".parquet"));
                    if let Some(subset) = &task.subset {
                        assert!(
                            file.path.starts_with(&format!("{subset}-")),
                            "{}",
                            file.path
                        );
                    }
                }
                let public = task.public_value(&split.name).expect("a published value");
                assert_eq!(public.dataset_revision, task.revision, "{}", task.name);
            }
        }
        let verifiable: Vec<&str> = tasks
            .iter()
            .filter(|task| task.verifiable)
            .map(|task| task.name.as_str())
            .collect();
        assert_eq!(
            verifiable,
            ["NLPJournalTitleAbsRetrieval.V2", "JaGovFaqsRetrieval"]
        );
    }

    #[test]
    fn finds_a_task_by_name() {
        let tasks = builtin();
        assert_eq!(
            find(&tasks, "jagovfaqsretrieval").unwrap().name,
            "JaGovFaqsRetrieval"
        );
        assert_eq!(
            find(&tasks, "mteb/MintakaRetrieval").unwrap().name,
            "MintakaRetrieval"
        );
        assert!(find(&tasks, "JaQuAD").is_none());
        let task = find(&tasks, "MultiLongDocRetrieval").unwrap();
        assert_eq!(task.split_names(), ["dev", "test"]);
        assert_eq!(task.default_split, "dev");
        for task in &tasks {
            assert!(task.split(&task.default_split).is_some(), "{}", task.name);
        }
        assert_eq!(
            task.url("https://huggingface.co/", &task.splits[1].qrels),
            "https://huggingface.co/datasets/mteb/MultiLongDocRetrieval/resolve/837028901907a7d419b4ab906f28e011ce1cc824/ja-qrels/test-00000-of-00001.parquet"
        );
    }
}
