# jmteb-rust

[日本語](README.md)

A crate for evaluating any search system on the retrieval tasks of JMTEB (Japanese Massive Text Embedding Benchmark). The evaluation is that of JMTEB; the search system is injected from outside.

- jmteb-rust provides an interface, `Retriever`, and the evaluation of JMTEB itself: the task definitions, the data, the scoring of MTEB, and the result files of JMTEB v2.
- A library that builds RAG implements `Retriever` with its own models, indexes and prompts, and passes it to an `Evaluator`. jmteb-rust knows nothing of what is inside.
- Where the data comes from (`Source`) and where the results go (`Observer`) are injected the same way.
- The data is pinned to a revision of its MTEB copy on Hugging Face and to the SHA-256 of every file. Downloaded files are kept in a cache outside your repository, and later runs work without the network. Loading stops, with the reason, when a count differs from the task definition.
- Each task carries the published scores of ruri-v3-310m to compare with, and their source.

Python is not needed.

## What is provided and what is injected

| | Held by | What |
| --- | --- | --- |
| Tasks and data | jmteb-rust | Seven retrieval tasks, with revisions, hashes and counts pinned and checked |
| Scoring | jmteb-rust | nDCG, MAP, recall, precision and MRR, as MTEB (pytrec_eval) computes them |
| The flow of an evaluation | jmteb-rust | `Evaluator`: load → index → search every judged query → score → notify |
| The search system | You | Implement `Retriever`. The models, indexes, prompts, chunking and everything else are yours |
| Where the data comes from | You (`Loader` by default) | Implement `Source` to replace it |
| Where the results go | You (implementations included) | Implement `Observer`, or use the included `JmtebFiles` (the result files of JMTEB v2) and `Progress` (progress lines) |

How it maps to JMTEB v2:

| JMTEB v2 (Python) | jmteb-rust |
| --- | --- |
| `JMTEBModel` (what is evaluated) | What implements `Retriever` |
| `get_jmteb_tasks(task_names=[...])` | `get_tasks(&[...])` |
| `get_task_by_name("...")` | `get_task("...")` |
| `JMTEBV2Evaluator(model, tasks, save_path).run()` | `Evaluator::new(tasks).observe(JmtebFiles::new(save_path)).run(&mut retriever)` |
| `<save_path>/<Task>.json`, `summary.json` | `JmtebFiles` writes them in the same layout |

JMTEB also covers classification, clustering, STS and reranking; this crate covers only the retrieval tasks.

## Usage

```rust
use jmteb_rust::evaluate::BoxError;
use jmteb_rust::observers::{JmtebFiles, Progress};
use jmteb_rust::{Doc, Evaluator, Retriever, Task, get_tasks};

/// The search system of your library.
struct MySearch;

impl Retriever for MySearch {
    fn index(&mut self, task: &Task, documents: &[Doc<'_>]) -> Result<(), BoxError> {
        // Put doc.id and doc.text (the title and text joined) in the index. Called once per task.
        // The task is given, so settings such as prompts can differ by task.
        Ok(())
    }
    fn search(&mut self, query: &str, k: usize) -> Result<Vec<String>, BoxError> {
        // Up to k document ids, best first.
        Ok(Vec::new())
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let results = Evaluator::new(get_tasks(&["JaGovFaqsRetrieval"])?)
        .observe(Progress::stderr())
        .observe(JmtebFiles::new("results/my-search"))
        .run(&mut MySearch)?;
    print!("{}", results.table());
    Ok(())
}
```

- A system that returns chunks should return the id of the document each chunk belongs to. Repeated ids are dropped after the first before scoring. Returning anything that is not a document id stops the run.
- Override `search_batch` to search in batches or in parallel. An embedding model can embed the queries together this way.
- There are two examples.
  - [examples/bm25.rs](examples/bm25.rs): BM25 over character bigrams.
  - [examples/ollama.rs](examples/ollama.rs): an embedding model on Ollama and a cosine search over the whole corpus. It shows how a RAG library wraps its own model and index in a `Retriever`.

## Tasks

| Stage | Task | Documents | Queries | What it asks | Use | ruri-v3-310m nDCG@10 | License |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | `NLPJournalTitleAbsRetrieval.V2` ✓ | 637 | test 510 | Find a paper's abstract from its title | Checking (saturated) | 0.97848 | CC BY 4.0 |
| 1 | `NLPJournalTitleIntroRetrieval.V2` | 637 | test 510 | Find the introduction from the title | Checking long documents (saturated) | 0.96532 | CC BY 4.0 |
| 1 | `NLPJournalAbsIntroRetrieval.V2` | 637 | test 510 | Find the introduction from the abstract | Checking long documents (saturated) | 0.99076 | CC BY 4.0 |
| 1 | `NLPJournalAbsArticleRetrieval.V2` | 637 | test 510 | Find the body from the abstract | Checking long documents (saturated) | 0.99587 | CC BY 4.0 |
| 1 | `JaGovFaqsRetrieval` ✓ | 22,794 | test 2,048 | Government FAQs: find the answer to a question | **Comparing** (searching by meaning) | 0.77257 | CC BY 4.0 |
| 2 | `MultiLongDocRetrieval` (`ja`) | 10,000 | **dev 200** / test 200 | Long documents | **Comparing** (handling long documents) | dev 0.44195 / test 0.43662 | MIT |
| 2 | `MintakaRetrieval` (`ja`) | 1,592 | test 2,312 | Knowledge questions | What a model knows | 0.33530 | CC BY 4.0 |

- **Use** is explained in [What each task is like](#what-each-task-is-like) and [Which tasks to evaluate on](#which-tasks-to-evaluate-on). Saturated tasks score nearly full marks with any method, so they do not suit comparing methods.
- **Stage** (`Task::stage`) groups the tasks by cost. Stage 1 is the five tasks with short documents that run in minutes; stage 2 is long documents (MLDR) and knowledge questions (Mintaka). `get_tasks_of_stage(1)` returns them.
- **✓** (`Task::verifiable`) marks tasks where nearly every document (about 97%) is 800 characters or shorter and fits in one chunk of a typical RAG system. Even a RAG system that chunks its documents then searches them as the published values did, so they check that your measurement itself is right.
- **The split in bold** is the one `Evaluator` evaluates by default (`Task::default_split`). As in JMTEB v2, it is dev for MLDR and test for the others.
- The counts were checked on 28 November 2026 at the pinned revisions.

## What each task is like

The numbers were counted by reading the data at the pinned revisions with this crate (MLDR queries: test). "Overlap" is the mean share of a query's character bigrams that also appear in its relevant document; the higher it is, the easier keyword search finds the document.

| Task | Query → relevant document | Document length (median) | Documents over 800 characters | Query length (median) | Overlap |
| --- | --- | --- | --- | --- | --- |
| `NLPJournalTitleAbsRetrieval.V2` | A paper's title → its abstract | 436 chars | 22 / 637 | 27 chars | 0.71 |
| `NLPJournalTitleIntroRetrieval.V2` | A paper's title → its introduction | 1,990 chars | 611 / 637 | 27 chars | 0.80 |
| `NLPJournalAbsIntroRetrieval.V2` | An abstract → the introduction | 1,990 chars | 611 / 637 | 445 chars | 0.66 |
| `NLPJournalAbsArticleRetrieval.V2` | An abstract → the body (with LaTeX markup) | 26,570 chars | 637 / 637 | 445 chars | 0.90 |
| `JaGovFaqsRetrieval` | A question from a government FAQ → its answer | 147 chars | 530 / 22,794 | 43 chars | 0.40 |
| `MultiLongDocRetrieval` | A question GPT-3.5 wrote from one paragraph → the long article (Wikipedia and others) | 13,070 chars | 10,000 / 10,000 | 45 chars | 0.71 |
| `MintakaRetrieval` | A knowledge question (translated from English) → the name of the answer (such as 「マーク・トウェイン」) | 9 chars | 0 / 1,592 | 28 chars | 0.04 |

No task has a title field; documents are text alone.

Below, "BM25" is BM25 over character bigrams ([examples/bm25.rs](examples/bm25.rs)), and "models" are the nDCG@10 of the embedding models in [Reference scores](#reference-scores). The smaller the gap between them, the more saturated a task is, and the less a difference between methods shows in its score.

### NLPJournalTitleAbsRetrieval.V2 (title → abstract) ✓

- **What it is:** find a paper's abstract from its title, in the journal of the Association for Natural Language Processing. It was made by shuffling the titles, abstracts, introductions and bodies.
- **Saturation:** BM25 gets 0.966 and the models 0.944 to 0.981. Every method scores nearly full marks.
- **Use:** checking. The documents are short (median 436 characters) and nearly all fit in one chunk, so a large drop here likely means a mistake in loading the documents or returning their ids. It runs in tens of seconds.

### NLPJournalTitleIntroRetrieval.V2 (title → introduction) and NLPJournalAbsIntroRetrieval.V2 (abstract → introduction)

- **What they are:** find the introduction (median 1,990 characters) from the title, or from the abstract (median 445 characters).
- **Saturation:** BM25 gets 0.959 and 0.990, and strong models 0.96 to 0.98 and 0.98 to 1.00: nearly full marks. multilingual-e5, whose maximum length is short (512 tokens), falls to 0.73 to 0.75 and 0.84 to 0.86, though.
- **Use:** checking that long documents are handled. Most introductions (611 of 637) are over 800 characters, so a RAG system that chunks is tested on how it gathers chunks back into documents. They do not suit comparing methods.

### NLPJournalAbsArticleRetrieval.V2 (abstract → body)

- **What it is:** find the body (median 27,000 characters, with LaTeX markup) from the abstract. The overlap between query and answer is 0.90, the largest of the seven tasks.
- **Saturation:** BM25 gets 0.998, above every model (0.83 to 0.996).
- **Use:** checking that very long documents are loaded. Every body is long, so a system that cuts documents off scores lower. It does not suit comparing methods.

### JaGovFaqsRetrieval (FAQ question → answer) ✓

- **What it is:** find the answer to a question, from the FAQs on the websites of government agencies. Over 20,000 documents, on the short side (median 147 characters).
- **How methods differ:** questions and answers are often worded differently (overlap 0.40). BM25 gets 0.607, the models 0.68 to 0.77.
- **Use:** the main task for comparing methods. The ability to search by meaning (embeddings, combining with keywords, rerankers) shows. The documents fit in one chunk, so it is also easy to compare with the published values.

### MultiLongDocRetrieval (question → long article)

- **What it is:** GPT-3.5 wrote each question from one paragraph somewhere in a long article (median 13,000 characters) from Wikipedia and others. Find the article from the question.
- **How methods differ:** BM25 (dev 0.609) beats every model (0.34 to 0.51). One embedding for the whole article likely dilutes the paragraph with the answer, or cuts it off at the maximum length.
- **Use:** the best task for comparing how RAG systems are built. Chunk sizes, combining with keyword search, and how chunks are gathered back into documents all show clearly in the score. With only 200 queries, look at the scores of each query in `QueryResult` too when you compare.

### MintakaRetrieval (knowledge question → name of the answer)

- **What it is:** knowledge questions in English (superlatives, intersections, multi-hop questions and others), translated into Japanese. Each document is just the name of an answer (such as 「マーク・トウェイン」, median 9 characters).
- **How methods differ:** queries and documents have almost no wording in common (overlap 0.04), and BM25 gets 0.159. The models get 0.22 to 0.60, mostly higher for larger models (Qwen3-Embedding-8B 0.604, ruri-v3-310m 0.335).
- **Use:** it measures what an embedding model knows. For comparing typical RAG systems that find answers in documents, treat it as a reference only.

## Which tasks to evaluate on

| Purpose | Tasks |
| --- | --- |
| Checking loading and measurement | `NLPJournalTitleAbsRetrieval.V2` (short documents), `NLPJournalAbsArticleRetrieval.V2` (very long documents) |
| Comparing RAG methods | `JaGovFaqsRetrieval` (short documents, rewording), `MultiLongDocRetrieval` (long documents, chunking) |
| What an embedding model knows | `MintakaRetrieval` |

- When you report values, give the value of each task, not only the mean. Saturated tasks in a mean dilute the differences between methods.
- If you give a mean, say which tasks it is over. To compare with JMTEB's retrieval mean, average over the same tasks as JMTEB.

### Our recommendation for measuring how good a method is

**Use JaGovFaqs and MLDR (test) as the main tasks, with TitleAbs as a check.**

| Role | Task | Why | Standard error of the mean (95% interval) |
| --- | --- | --- | --- |
| Main | `JaGovFaqsRetrieval` | The ability to search by meaning shows steadily, over as many as 2,048 queries. The documents fit in one chunk, so search itself is compared, apart from how documents are chunked | 0.009 (±0.018) |
| Main | `MultiLongDocRetrieval` (test) | Differences in how a RAG system is built (chunk size, combining with keywords, gathering chunks back into documents) show the most. Embeddings alone stay at 0.34 to 0.51, so there is room to improve | 0.031 (±0.061) |
| Check | `NLPJournalTitleAbsRetrieval.V2` | Finishes in tens of seconds with nearly full marks. Run it first after every change; a drop points to a mistake in loading documents or returning ids | 0.006 (±0.012) |

- **MLDR has only 200 queries, so the 95% interval of its mean is ±0.06.** To compare methods, compare the difference on the same queries (`TaskResult::queries`). Comparing on the same queries tells smaller differences apart than comparing two means taken separately.
- **On MLDR, tune on dev and compare on test.** Test has published values from MTEB, so you can set your values beside them. To compare with JMTEB v2, dev is an evaluation split too, so tune on data of your own.
- **Look at Recall@k, where k is the number of documents put in the context, as well as nDCG@10.** Every task has exactly one relevant document per query. nDCG@10 says at what rank that one was found; Recall@k says whether it made it into the context. The latter is what bears directly on the answers of a RAG system (Recall@5 when five documents go into the context).
- **The other three NLP Journal tasks and Mintaka can be left out when measuring a method.** The NLP Journal ones are saturated, and Mintaka measures what a model knows more than the method.
- The standard errors were computed from the per-query nDCG@10 of BM25 over character bigrams (standard deviation ÷ √queries; the 95% interval is 1.96 times that). They vary a little with the method.

## Reference scores

Set the nDCG@10 of your RAG beside these, on the same task and split.

The model values are from [embeddings-benchmark/results](https://github.com/embeddings-benchmark/results) (commit `087cf65`), **only those measured on the same data revision as this crate**. "—" means there is no value at that revision (values at older revisions are left out, as their counts can differ).

| Model (nDCG@10) | TitleAbs | TitleIntro | AbsIntro | AbsArticle | JaGovFaqs | MLDR dev | MLDR test | Mintaka |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BM25 over character bigrams ([examples/bm25.rs](examples/bm25.rs), measured with this crate) | 0.966 | 0.959 | 0.990 | 0.998 | 0.607 | 0.609 | 0.642 | 0.159 |
| `intfloat/multilingual-e5-small` | 0.944 | 0.746 | 0.842 | 0.840 | — | — | — | — |
| `intfloat/multilingual-e5-base` | 0.949 | 0.748 | 0.841 | 0.836 | — | — | — | — |
| `intfloat/multilingual-e5-large` | 0.953 | 0.726 | 0.860 | 0.834 | 0.724 | — | — | 0.265 |
| `BAAI/bge-m3` | 0.959 | 0.916 | 0.971 | 0.953 | 0.707 | 0.494 | 0.513 | 0.215 |
| `cl-nagoya/ruri-v3-30m` | 0.975 | 0.954 | 0.991 | 0.989 | 0.724 | 0.460 | 0.465 | 0.284 |
| `cl-nagoya/ruri-v3-70m` | 0.970 | 0.962 | 0.986 | 0.990 | 0.746 | 0.439 | 0.439 | 0.297 |
| `cl-nagoya/ruri-v3-130m` | 0.981 | 0.964 | 0.989 | 0.996 | 0.773 | 0.456 | 0.457 | 0.328 |
| `cl-nagoya/ruri-v3-310m` | 0.978 | 0.965 | 0.991 | 0.996 | 0.773 | 0.442 | 0.437 | 0.335 |
| `sbintuitions/sarashina-embedding-v1-1b` | 0.969 | 0.966 | 0.992 | 0.992 | 0.722 | 0.337 | 0.347 | 0.402 |
| `sbintuitions/sarashina-embedding-v2-1b` | 0.980 | 0.978 | 0.995 | 0.986 | 0.756 | 0.448 | 0.458 | 0.436 |
| `Qwen/Qwen3-Embedding-0.6B` | 0.952 | 0.928 | 0.983 | 0.995 | 0.678 | — | — | 0.253 |
| `Qwen/Qwen3-Embedding-4B` | 0.979 | 0.966 | 0.990 | 0.995 | 0.683 | — | — | 0.528 |
| `Qwen/Qwen3-Embedding-8B` | 0.969 | 0.961 | 0.990 | 0.996 | 0.731 | — | — | 0.604 |
| `mteb/baseline-bm25s` (MTEB's baseline; splits words on spaces) | 0.079 | 0.085 | 0.695 | 0.831 | 0.126 | 0.133 | 0.113 | 0.038 |

How to read them; how to read each task is in [What each task is like](#what-each-task-is-like):

- **Take care when tuning on MLDR.** To compare with JMTEB v2, dev is an evaluation split, so it cannot be used for tuning ([Choosing splits, and data for tuning](#choosing-splits-and-data-for-tuning)).
- **MTEB's `bm25s` baseline means little for Japanese.** It splits words on spaces, so a Japanese sentence becomes nearly one word. For a keyword baseline in Japanese, use BM25 over character bigrams or with a morphological analyzer.
- **Do not compare with JMTEB's official table (v1).** The values of the [JMTEB leaderboard](https://github.com/sbintuitions/JMTEB/blob/main/leaderboard.md) were measured on the v1 data, whose counts differ for some tasks.

## Installation

You need Rust 1.94 or later (edition 2024). Install it from [crates.io](https://crates.io/crates/jmteb-rust). For evaluation alone, `[dev-dependencies]` is enough.

```toml
[dev-dependencies]
jmteb-rust = { version = "0.1", default-features = false }
```

`default-features = false` leaves out the parts of the command line tool (clap, behind the `cli` feature), which a library does not need.

The command line tool (`jmteb-rust tasks`, `fetch` and `export`) installs with:

```sh
cargo install jmteb-rust
```

To try changes not yet published, install from GitHub (`jmteb-rust = { git = "https://github.com/hachiware-labs/jmteb-rust" }`, `cargo install --git https://github.com/hachiware-labs/jmteb-rust`). The API is documented on [docs.rs](https://docs.rs/jmteb-rust).

## Evaluator settings

| Method | Default | Meaning |
| --- | --- | --- |
| `observe(observer)` | None | Tell this observer when each task starts and how it scored. Add as many as you like |
| `source(source)` | `Loader::new()` | Where the data comes from: a `Loader` with its own cache folder or offline, or a `Source` of your own |
| `split(name)` | Each task's default | Evaluate this split of every task |
| `top_k(n)` | 100 | How many documents to ask `search` for; scores up to @100 need it |

### Included observers

| Type | What |
| --- | --- |
| `JmtebFiles::new(dir)` | Saves in the layout of JMTEB v2's `save_path`. `<Task>.json` is the MTEB result format, with `main_score`, `ndcg_at_10` and the rest in `scores.<split>[0]` (other splits of the file are kept). `summary.json` is the JMTEB v2 format, with `main_metric`, `main_score` (in percent) and `eval_time (s)` in `Retrieval.<Task>` (other entries are kept) |
| `Progress::stderr()`, `Progress::to(writer)` | Writes a line when each task starts and ends |

To save in a layout of your own or send results elsewhere, implement `Observer` (`started` and `finished`). So that an `Evaluator` can move to another thread, what you pass to `observe(..)` and `source(..)` must be `Send`. To read results from outside, wrap them in `Arc<Mutex<..>>` rather than `Rc<RefCell<..>>`.

### Where the data comes from (Source)

By default `Loader` reads the data at the pinned revision from the cache, downloading what is missing. To evaluate on data kept elsewhere, implement `Source` and pass it to `source(..)`.

## Results

`run` returns `Results`. Each `TaskResult` holds:

- `scores`: the mean of each score
- `main_score`: the main score (nDCG@10)
- `queries`: the scores and the first 10 documents of each query
- `public`: the published value; `difference_from_public()` gives the difference

`Results::table()` returns a Markdown table beside the published values.

## Scoring

Scoring is that of MTEB. nDCG, MAP, recall and precision follow pytrec_eval (trec_eval); MRR follows MTEB. Each is computed at k = 1, 3, 5, 10, 20 and 100, under MTEB's names (such as `ndcg_at_10`). To use the scoring alone, call `jmteb_rust::metrics`.

| Score | How it is computed |
| --- | --- |
| nDCG@k | The sum over the first k of relevance × 1 / log2(rank + 1), divided by the same sum for the ideal order. The gain is the relevance itself, not 2^relevance − 1 |
| MAP@k | The sum of the precision at each relevant document in the first k, divided by the number of relevant documents |
| Recall@k | The share of the documents with a relevance above 0 that are in the first k |
| Precision@k | The relevant documents in the first k, divided by k (by k even when fewer were returned) |
| MRR@k | The reciprocal of the rank of the first relevant document in the first k, or 0 |
| Mean | Averaged over the queries with at least one qrel (`judged_queries()`). A query with nothing returned counts as 0 |

Scoring follows the order the `Retriever` returns. pytrec_eval reorders by score, and puts the larger document id first on a tie. To reproduce published values, order the same way in your `Retriever` ([examples/ollama.rs](examples/ollama.rs) does).

## Checking the measurement against the published values

ruri-v3-310m on Ollama (GGUF, Q8_0) was evaluated with the `Retriever` of [examples/ollama.rs](examples/ollama.rs) and compared with the published values (MTEB, original weights). Measured on 28 November 2026 on Windows.

| Task (test) | Measured nDCG@10 | Published | Difference |
| --- | --- | --- | --- |
| `NLPJournalTitleAbsRetrieval.V2` | 0.97944 | 0.97848 | +0.00096 |
| `NLPJournalTitleIntroRetrieval.V2` | 0.96298 | 0.96532 | −0.00234 |
| `NLPJournalAbsIntroRetrieval.V2` | 0.99003 | 0.99076 | −0.00073 |
| `JaGovFaqsRetrieval` | 0.76560 | 0.77257 | −0.00697 |

- The conditions are those of JMTEB: the prompts `検索クエリ: ` and `検索文書: `, and inputs of up to 8192 tokens (Ollama's `num_ctx` and `num_batch`).
- The differences are within 0.007. They are likely from the quantization (Q8_0) and the inference engine, but this was not checked with the original weights.
- TitleAbs took about 21 seconds, TitleIntro and AbsIntro about a minute and a half each, and JaGovFaqs about 6 minutes, nearly all of it embedding.

## Choosing splits, and data for tuning

- Compare with published values only on evaluation splits, and do not tune a method by looking at those values.
- MLDR has published values (MTEB) for both dev and test. To compare with MTEB, compare on test and tune on dev. To compare with JMTEB v2 (which reports MLDR on dev), dev is an evaluation split too, so tune on data of your own.
- The MLDR train split is left out. MTEB evaluates only dev and test (`eval_splits`). In the MTEB copy, 1,364 of the 2,262 train qrels name documents that are not in the corpus of 10,000, so it cannot be evaluated as it is.

## How counts are checked

MTEB records the number of documents, queries and qrels of each split in `descriptive_stats`. JMTEB v2 leaves counts to MTEB, and documents its differences from v1 (such as the number of MLDR documents) in its README. This crate goes one step further and stops when a count read differs from the task definition. The counts in the definitions match MTEB's records (MLDR ja: 10,000 documents, 200 queries, 200 qrels).

They differ from JMTEB v1 (the sbintuitions data) in the number of JaGovFaqs queries (3,420 in v1) and Mintaka documents. When you set values side by side with v1, say that the counts differ.

## Using the data alone

When you need only the data, for example to score yourself, read it with `Loader`.

```rust
use jmteb_rust::{Loader, get_task};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let task = get_task("JaGovFaqsRetrieval")?;
    // Downloads the first time, and reads the cache afterwards.
    let data = Loader::new()?.load(&task, "test")?;
    for document in &data.corpus {
        // The title and the text joined, as MTEB gives them to a model.
        let _text = data.document_text(document);
    }
    // Query id → document id → relevance.
    let relevance = data.relevance();
    println!("{} queries judged", relevance.len());
    Ok(())
}
```

- `Loader::with_cache(path)` sets the cache folder, and `.offline(true)` keeps it off the network.
- A `Dataset` holds its `repository`, `revision`, `files` (path, SHA-256 and size) and `license`. Record them with the values you measure.
- The title and the text are joined as MTEB's `corpus_to_str` does, `(title + " " + text).strip()` (`Join::TitleSpaceText`). Leading and trailing white space is removed, ideographic spaces included.
- Errors are `jmteb_rust::Error`, which implements `std::error::Error` and is `Send + Sync`; `?` turns it into a `Box<dyn Error>` or an `anyhow::Error`. The message says which task, split and file it happened in.
- `error.kind()` tells what happened as an `ErrorKind`, such as `NotCached` (offline and not in the cache), `HashMismatch` (the hash does not match), `Network` (a download failed) and `Retriever` (`index` or `search` failed). The original error, such as the one a `Retriever` returned, is at `error.get_ref()`.
- `cargo doc --open` shows the API in detail.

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
- Files are kept at `<cache>/<repository>/<revision>/<path>`. A file whose hash does not match is downloaded again (or is an error with `--offline`), and a download cut off midway is never used. When the task already has a cached file with the same content, it is used instead of downloading (the dev and test splits of MLDR share one corpus).
- On disk, the five stage 1 tasks take about 27 MB, and the `MultiLongDocRetrieval` corpus about 224 MB.
- `load` reads the whole split into memory. `MultiLongDocRetrieval` takes about 0.5 GB (the peak measured on Windows); the other tasks take 70 MB or less. The memory of your `Retriever`'s index comes on top.

## Data licenses

The code of this crate is under the MIT license. The data is not part of the crate, and what you download keeps its own license: CC BY 4.0 for NLP Journal, JaGovFaqs and Mintaka, and MIT for MLDR. When you redistribute the data or publish results, give the source and the license.
