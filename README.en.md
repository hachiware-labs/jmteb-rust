# jmteb-rust

[日本語](README.md)

A crate that provides the retrieval tasks of JMTEB (Japanese Massive Text Embedding Benchmark) as data for Rust.

- Each task is pinned to a revision (commit) of its MTEB copy on Hugging Face and to the SHA-256 of every file.
- Downloaded files are kept in a cache outside your repository. Later runs read the cache, and work without the network.
- Loading stops, with the reason, when the number of documents, queries or qrels differs from the task definition.
- Each task carries published scores to compare with (nDCG@10, Recall@10 and MRR@10 of ruri-v3-310m) and their source.

Building a search system and scoring its results are outside this crate and up to you. [examples/evaluate.rs](examples/evaluate.rs) shows how to score. Python is not needed.

## Tasks

| Stage | Task | Documents | Queries | What it asks | ruri-v3-310m nDCG@10 | License |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | `NLPJournalTitleAbsRetrieval.V2` ✓ | 637 | test 510 | Find a paper's abstract from its title | 0.97848 | CC BY 4.0 |
| 1 | `NLPJournalTitleIntroRetrieval.V2` ✓ | 637 | test 510 | Find the introduction from the title | 0.96532 | CC BY 4.0 |
| 1 | `NLPJournalAbsIntroRetrieval.V2` ✓ | 637 | test 510 | Find the introduction from the abstract | 0.99076 | CC BY 4.0 |
| 1 | `NLPJournalAbsArticleRetrieval.V2` | 637 | test 510 | Find the body from the abstract | 0.99587 | CC BY 4.0 |
| 1 | `JaGovFaqsRetrieval` ✓ | 22,794 | test 2,048 | Government FAQs: find the answer to a question | 0.77257 | CC BY 4.0 |
| 2 | `MultiLongDocRetrieval` (`ja`) | 10,000 | dev 200 / test 200 | Long documents | dev 0.44195 / test 0.43662 | MIT |
| 2 | `MintakaRetrieval` (`ja`) | 1,592 | test 2,312 | Knowledge questions | 0.33530 | CC BY 4.0 |

- **Stage** (`Task::stage`) groups the tasks by cost. Stage 1 is the five tasks with short documents that run in minutes; stage 2 is long documents (MLDR) and knowledge questions (Mintaka).
- **✓** (`Task::verifiable`) marks tasks whose documents are short enough to fit in one chunk of a typical RAG system. A search with the embedding model alone should reproduce the published value there, so they check that your measurement itself is right.
- The counts were checked on 28 November 2026 at the pinned revisions. They differ from JMTEB v1 (the sbintuitions data) in the number of JaGovFaqs queries (3,420 in v1) and Mintaka documents. When you set values side by side with v1, say that the counts differ.
- `MultiLongDocRetrieval` is pinned to the revision its published values were measured on (`8370289…`). Its ja files are the same as in the current main.

## Installation

You need Rust 1.94 or later (edition 2024). Until the crate is published on crates.io, install it from GitHub.

```toml
[dev-dependencies]
jmteb-rust = { git = "https://github.com/hachiware-labs/jmteb-rust" }
```

```sh
cargo install --git https://github.com/hachiware-labs/jmteb-rust
```

Once it is on crates.io, `jmteb-rust = "0.1"` and `cargo install jmteb-rust` will install it.

## Using the library

```rust
use jmteb_rust::{Loader, find, tasks};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let tasks = tasks();
    let task = find(&tasks, "JaGovFaqsRetrieval").ok_or("unknown task")?;
    // Downloads the first time, and reads the cache afterwards.
    let data = Loader::new()?.load(task, "test")?;

    for document in &data.corpus {
        // The title and the text joined, as MTEB gives them to a model.
        let text = data.document_text(document);
        // Put document.id and text into your own search system.
    }
    // Query id → document id → relevance.
    let relevance = data.relevance();
    for query in data.judged_queries() {
        // Search with query.text, and score with relevance[query.id.as_str()].
    }
    // The published value to compare with, and its source.
    if let Some(public) = task.public_value("test") {
        println!("{} nDCG@10 {} ({})", public.model, public.ndcg_at_10, public.url);
    }
    Ok(())
}
```

- `Loader::with_cache(path)` sets the cache folder, and `.offline(true)` keeps it off the network.
- A `Dataset` holds its `repository`, `revision`, `files` (path, SHA-256 and size) and `license`. Record them with the values you measure.
- Errors are `jmteb_rust::Error`, which implements `std::error::Error`; `?` turns it into a `Box<dyn Error>` or an `anyhow::Error`. The message says which task, split and file it happened in.
- `cargo doc --open` shows the API in detail.

### How the title and the text are joined

As MTEB's `corpus_to_str` does, `(title + " " + text).strip()` (`Join::TitleSpaceText`). An empty title leaves the text alone. Leading and trailing white space is removed, ideographic spaces included.

## Scoring and comparing with the published values

The published values were computed by MTEB with pytrec_eval. To get the same values, score as follows. [examples/evaluate.rs](examples/evaluate.rs) implements exactly this, and a test checks it against a hand calculation.

| Metric | How to compute it |
| --- | --- |
| nDCG@10 | The sum over the first 10 of relevance × 1 / log2(rank + 1), divided by the same sum for the ideal order. The gain is the relevance itself, not 2^relevance − 1 |
| Recall@10 | The share of the documents with a relevance above 0 that are in the first 10 |
| MRR@10 | The reciprocal of the rank of the first relevant document in the first 10, or 0 |
| Mean | Averaged over `judged_queries()` (queries with at least one qrel) |

- If your search returns chunks (parts of documents), drop every chunk after the first of the same document to get a ranking of documents, then take the first 10. Otherwise one document fills the top and Recall falls.
- Do not tune a method by looking at test values. Tune on the dev split of `MultiLongDocRetrieval`, which has one.

The example searches with BM25 over character bigrams and prints the published values below its own.

```sh
cargo run --release --example evaluate -- NLPJournalTitleAbsRetrieval.V2 test
```

```text
NLPJournalTitleAbsRetrieval.V2 test: nDCG@10 0.96604  Recall@10 0.98824  MRR@10 0.95839  (510 queries)
cl-nagoya/ruri-v3-310m: nDCG@10 0.97848  Recall@10 0.99216  MRR@10 0.97369
```

## Using the command

```sh
jmteb-rust tasks              # The tasks, their counts and published values (--json for the definitions as JSON)
jmteb-rust fetch JaGovFaqsRetrieval
jmteb-rust fetch --all        # Fetch every task and check the hashes and counts
jmteb-rust export NLPJournalTitleAbsRetrieval.V2 --split test --output ./nlp-title-abs
```

`export` writes a split in the BEIR layout, for tools outside Rust such as Python ones. The output folder must be empty or not exist yet.

| File | Contents |
| --- | --- |
| `corpus.jsonl` | One `{"_id", "title", "text"}` per line |
| `queries.jsonl` | One `{"_id", "text"}` per line |
| `qrels/<split>.tsv` | `query-id`, `corpus-id` and `score` |
| `jmteb.json` | The source, revision, file hashes, counts, license, join rule and published value |

Every command takes `--cache-dir <dir>` and `--offline`.

## Cache, network and memory

| Variable | Meaning |
| --- | --- |
| `JMTEB_RUST_CACHE` | The cache folder. The default is `%LOCALAPPDATA%\jmteb-rust` on Windows, `$XDG_CACHE_HOME/jmteb-rust` (or `~/.cache/jmteb-rust`) on Linux, and `~/Library/Caches/jmteb-rust` on macOS |
| `HF_ENDPOINT` | The Hugging Face endpoint. The default is `https://huggingface.co` |
| `HTTPS_PROXY`, `ALL_PROXY`, `NO_PROXY` | The proxy, used when set |

- Only public data is read, so no Hugging Face token is needed.
- Files are kept at `<cache>/<repository>/<revision>/<path>`. A file whose hash does not match is downloaded again (or is an error with `--offline`), and a download cut off midway is never used.
- On disk, the five stage 1 tasks take about 27 MB, and the `MultiLongDocRetrieval` corpus about 224 MB.
- `load` reads the whole split into memory. `MultiLongDocRetrieval` takes about 0.5 GB (the peak measured on Windows); the other tasks take 70 MB or less.

## Data licenses

The code of this crate is under the MIT license. The data is not part of the crate, and what you download keeps its own license: CC BY 4.0 for NLP Journal, JaGovFaqs and Mintaka, and MIT for MLDR. When you redistribute the data or publish results, give the source and the license.
