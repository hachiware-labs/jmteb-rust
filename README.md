# jmteb-rust

JMTEB（Japanese Massive Text Embedding Benchmark）の検索タスクのデータを、Rust から使える形で提供するクレートです。

- タスクごとに、Hugging Face にある MTEB の写しのリビジョン（コミット）とファイルの SHA-256 を固定しています。
- 取得したファイルはリポジトリの外のキャッシュに置きます。2回目からはキャッシュを使い、ネットワークなしでも読めます。
- 読んだ文書・質問・正解の件数がタスクの定義と違えば、止めて理由を返します。
- 比べる相手として、公開されている値（ruri-v3-310m の nDCG@10・Recall@10・MRR@10）と出典をタスクの定義に持っています。

検索の仕組みを作ること、検索結果を採点することはこのクレートの範囲外で、使う側が行います。採点の仕方は [examples/evaluate.rs](examples/evaluate.rs) に例があります。Python は要りません。

<details>
<summary>English</summary>

jmteb-rust provides the retrieval tasks of JMTEB as data for Rust. Each task is pinned to a
revision of its MTEB copy on Hugging Face and to the SHA-256 of every file. The files are
cached outside your repository and read offline afterwards. Loading stops when a count of
documents, queries or qrels differs from the definition. Each task also carries the published
scores of `cl-nagoya/ruri-v3-310m` with their source. Building a search system and scoring
it are up to you; [examples/evaluate.rs](examples/evaluate.rs) shows scoring that matches
MTEB (pytrec_eval).

```rust
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let tasks = jmteb_rust::tasks();
    let task = jmteb_rust::find(&tasks, "JaGovFaqsRetrieval").ok_or("unknown task")?;
    let data = jmteb_rust::Loader::new()?.load(task, "test")?;
    // data.corpus, data.document_text(&doc), data.judged_queries(), data.relevance()
    println!("{} documents", data.corpus.len());
    Ok(())
}
```

The CLI lists (`tasks`), downloads (`fetch`) and exports a split in the BEIR layout
(`export`). Code is MIT; the data keeps its own license (CC BY 4.0, or MIT for MLDR).

</details>

## タスク

| 段階 | タスク | 文書 | 質問 | 中身 | ruri-v3-310m nDCG@10 | ライセンス |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | `NLPJournalTitleAbsRetrieval.V2` ✓ | 637 | test 510 | 論文の題から概要を探す | 0.97848 | CC BY 4.0 |
| 1 | `NLPJournalTitleIntroRetrieval.V2` ✓ | 637 | test 510 | 題から序論を探す | 0.96532 | CC BY 4.0 |
| 1 | `NLPJournalAbsIntroRetrieval.V2` ✓ | 637 | test 510 | 概要から序論を探す | 0.99076 | CC BY 4.0 |
| 1 | `NLPJournalAbsArticleRetrieval.V2` | 637 | test 510 | 概要から本文を探す | 0.99587 | CC BY 4.0 |
| 1 | `JaGovFaqsRetrieval` ✓ | 22,794 | test 2,048 | 行政の FAQ。質問から回答を探す | 0.77257 | CC BY 4.0 |
| 2 | `MultiLongDocRetrieval`（`ja`） | 10,000 | dev 200 / test 200 | 長い文書 | dev 0.44195 / test 0.43662 | MIT |
| 2 | `MintakaRetrieval`（`ja`） | 1,592 | test 2,312 | 知識の質問 | 0.33530 | CC BY 4.0 |

- **段階**（`Task::stage`）は、扱う費用による分け方です。1は文書が短く数分で回せる5タスク、2は長い文書（MLDR）と知識の質問（Mintaka）です。
- **✓**（`Task::verifiable`）は、文書が短く、ふつうの RAG のチャンク1つに収まるタスクです。埋め込みモデルだけで検索すれば公開値を再現できるはずなので、自分の測り方が正しいかを確かめるのに使えます。
- 件数は、2026年11月28日に固定したリビジョンで確かめた値です。JMTEB v1（sbintuitions のデータ）とは、JaGovFaqs の質問の件数（v1 は3,420問）や Mintaka の文書の件数が違います。v1 の値と並べるときは、件数が違うことを書き添えてください。
- `MultiLongDocRetrieval` は、公開値を測ったときのリビジョン（`8370289…`）に固定しています。現在の main と ja のファイルは同じです。

## 入れ方

Rust 1.94 以降（edition 2024）が要ります。crates.io に公開するまでは、GitHub から入れてください。

```toml
[dev-dependencies]
jmteb-rust = { git = "https://github.com/hachiware-labs/jmteb-rust" }
```

```sh
cargo install --git https://github.com/hachiware-labs/jmteb-rust
```

crates.io に公開したあとは、`jmteb-rust = "0.1"` と `cargo install jmteb-rust` で入ります。

## ライブラリとして使う

```rust
use jmteb_rust::{Loader, find, tasks};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let tasks = tasks();
    let task = find(&tasks, "JaGovFaqsRetrieval").ok_or("unknown task")?;
    // 初回はダウンロードし、2回目からはキャッシュを読む。
    let data = Loader::new()?.load(task, "test")?;

    for document in &data.corpus {
        // MTEB がモデルに渡すのと同じ、題と本文をつないだ文字列。
        let text = data.document_text(document);
        // document.id と text を、自分の検索の仕組みに入れる。
    }
    // 質問の ID → 文書の ID → 関連度。
    let relevance = data.relevance();
    for query in data.judged_queries() {
        // query.text で検索し、relevance[query.id.as_str()] で採点する。
    }
    // 比べる公開値と出典。
    if let Some(public) = task.public_value("test") {
        println!("{} nDCG@10 {} ({})", public.model, public.ndcg_at_10, public.url);
    }
    Ok(())
}
```

- `Loader::with_cache(path)` でキャッシュの場所を、`.offline(true)` でネットワークを使わないことを指定できます。
- `Dataset` は `repository`・`revision`・`files`（パス、SHA-256、大きさ）・`license` を持ちます。測った値と一緒に記録するのに使ってください。
- エラーは `jmteb_rust::Error` で、`std::error::Error` を実装しています。`?` で `Box<dyn Error>` や `anyhow::Error` に変えられます。メッセージには、どのタスク・分割・ファイルで起きたかが入ります。
- API の詳細は `cargo doc --open` で読めます。

### 題と本文のつなぎ方

MTEB の `corpus_to_str` と同じく `(title + " " + text).strip()` です（`Join::TitleSpaceText`）。題が空なら本文だけになります。前後の空白は、全角の空白も含めて除きます。

## 採点して公開値と比べる

公開値は MTEB が pytrec_eval で計算したものです。同じ値になるよう、次のように採点してください。[examples/evaluate.rs](examples/evaluate.rs) がこのとおりに実装した例で、手で計算した値と一致することを試験で確かめています。

| 指標 | 計算の仕方 |
| --- | --- |
| nDCG@10 | 上位10件の、関連度 × 1 / log2(順位 + 1) の和を、理想の並びでの値で割る。利得は関連度そのもの（2^関連度 − 1 ではない） |
| Recall@10 | 関連度が0より大きい文書のうち、上位10件に入った割合 |
| MRR@10 | 上位10件で最初に現れた関連する文書の順位の逆数。なければ0 |
| 平均 | `judged_queries()`（正解が1つ以上ある質問）で平均する |

- 検索がチャンク（文書の一部）を返す仕組みなら、同じ文書の2件目以降を除いて文書の順位にしてから上位10件を取ってください。除かないと、同じ文書が上位を埋めて Recall が下がります。
- test の値を見て手法を調整しないでください。調整には dev のある `MultiLongDocRetrieval` の dev を使ってください。

例は文字の2文字組（bigram）の BM25 で検索し、公開値と並べて表示します。

```sh
cargo run --release --example evaluate -- NLPJournalTitleAbsRetrieval.V2 test
```

```text
NLPJournalTitleAbsRetrieval.V2 test: nDCG@10 0.96604  Recall@10 0.98824  MRR@10 0.95839  (510 queries)
cl-nagoya/ruri-v3-310m: nDCG@10 0.97848  Recall@10 0.99216  MRR@10 0.97369
```

## コマンドとして使う

```sh
jmteb-rust tasks              # タスクの一覧、件数、公開値（--json で定義を JSON に）
jmteb-rust fetch JaGovFaqsRetrieval
jmteb-rust fetch --all        # 全タスクを取得し、ハッシュと件数を確かめる
jmteb-rust export NLPJournalTitleAbsRetrieval.V2 --split test --output ./nlp-title-abs
```

`export` は、Python の道具など Rust の外から使うために、BEIR の形で書き出します。書き出し先は空のフォルダか、まだないフォルダにしてください。

| ファイル | 中身 |
| --- | --- |
| `corpus.jsonl` | `{"_id", "title", "text"}` を1行に1つ |
| `queries.jsonl` | `{"_id", "text"}` を1行に1つ |
| `qrels/<split>.tsv` | `query-id`・`corpus-id`・`score` |
| `jmteb.json` | 取得元、リビジョン、ファイルのハッシュ、件数、ライセンス、つなぎ方、公開値 |

どのコマンドにも `--cache-dir <dir>` と `--offline` を付けられます。

## キャッシュ、ネットワーク、メモリ

| 変数 | 意味 |
| --- | --- |
| `JMTEB_RUST_CACHE` | キャッシュの場所。既定は Windows で `%LOCALAPPDATA%\jmteb-rust`、Linux で `$XDG_CACHE_HOME/jmteb-rust`（なければ `~/.cache/jmteb-rust`）、macOS で `~/Library/Caches/jmteb-rust` |
| `HF_ENDPOINT` | Hugging Face の接続先。既定は `https://huggingface.co` |
| `HTTPS_PROXY`・`ALL_PROXY`・`NO_PROXY` | プロキシ。設定されていれば使う |

- 公開データだけを扱うので、Hugging Face のトークンは要りません。
- ファイルは `<キャッシュ>/<リポジトリ>/<リビジョン>/<パス>` に置かれます。ハッシュが合わないファイルは取り直し（`--offline` ならエラー）、取得中に途切れたファイルは使いません。
- ディスクは、段階1の5タスクで約27 MB、`MultiLongDocRetrieval` の文書で約224 MB を使います。
- `load` は分割の全体をメモリに読み込みます。`MultiLongDocRetrieval` では約0.5 GB を使います（Windows で測った最大値）。ほかのタスクは 70 MB 以下です。

## データのライセンス

このクレートのコードは MIT ライセンスです。データはクレートに含まれず、取得したデータにはそれぞれのライセンスが付きます。NLP Journal・JaGovFaqs・Mintaka は CC BY 4.0、MLDR は MIT です。データを再配布したり結果を公開したりするときは、出典とライセンスを示してください。
