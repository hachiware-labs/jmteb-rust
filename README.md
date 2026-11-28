# jmteb-rust

JMTEB（Japanese Massive Text Embedding Benchmark）の検索タスクのデータを、Rust から使える形で提供するクレートです。

- タスクごとに、Hugging Face にある MTEB の写しのリビジョン（コミット）とファイルの SHA-256 を固定しています。
- 取得したファイルはリポジトリの外のキャッシュに置きます。2回目からはキャッシュを使い、ネットワークなしでも読めます。
- 読んだ文書・質問・正解の件数がタスクの定義と違えば、止めて理由を返します。
- 比べる相手として、公開されている値（ruri-v3-310m の nDCG@10・Recall@10・MRR@10）と出典をタスクの定義に持っています。

検索の仕組みを作ること、検索結果を採点することはこのクレートの範囲外で、使う側が行います。Python は要りません。

## タスク

| 段階 | タスク | 文書 | 質問 | 中身 | ライセンス |
| --- | --- | --- | --- | --- | --- |
| 1 | `NLPJournalTitleAbsRetrieval.V2` | 637 | test 510 | 論文の題から概要を探す | CC BY 4.0 |
| 1 | `NLPJournalTitleIntroRetrieval.V2` | 637 | test 510 | 題から序論を探す | CC BY 4.0 |
| 1 | `NLPJournalAbsIntroRetrieval.V2` | 637 | test 510 | 概要から序論を探す | CC BY 4.0 |
| 1 | `NLPJournalAbsArticleRetrieval.V2` | 637 | test 510 | 概要から本文を探す | CC BY 4.0 |
| 1 | `JaGovFaqsRetrieval` | 22,794 | test 2,048 | 行政の FAQ。質問から回答を探す | CC BY 4.0 |
| 2 | `MultiLongDocRetrieval`（`ja`） | 10,000 | dev 200 / test 200 | 長い文書 | MIT |
| 2 | `MintakaRetrieval`（`ja`） | 1,592 | test 2,312 | 知識の質問 | CC BY 4.0 |

件数は、2026年11月28日に固定したリビジョンで確かめた値です。JMTEB v1（sbintuitions のデータ）とは、JaGovFaqs の質問の件数（v1 は3,420問）や Mintaka の文書の件数が違います。v1 の値と並べるときは、件数が違うことを書き添えてください。

`MultiLongDocRetrieval` は、公開値を測ったときのリビジョン（`8370289…`）に固定しています。現在の main と ja のファイルは同じです。

## ライブラリとして使う

```toml
[dev-dependencies]
jmteb-rust = "0.1"
```

```rust
use jmteb_rust::{Loader, find, tasks};

let tasks = tasks();
let task = find(&tasks, "JaGovFaqsRetrieval").unwrap();
let data = Loader::new()?.load(task, "test")?;

for document in &data.corpus {
    // MTEB がモデルに渡すのと同じ、題と本文をつないだ文字列。
    let text = data.document_text(document);
}
for query in data.judged_queries() {
    // query.id, query.text
}
// 質問の ID → 文書の ID → 関連度（MTEB は nDCG の利得にこの値を使う）。
let relevance = data.relevance();
// 比べる公開値と出典。
let public = task.public_value("test");
# Ok::<(), jmteb_rust::Error>(())
```

- `Loader::with_cache(path)` でキャッシュの場所を、`.offline(true)` でネットワークを使わないことを指定できます。
- `Dataset` は `repository`・`revision`・`files`（パス、SHA-256、大きさ）・`license` を持ちます。結果に記録するのに使ってください。

### 題と本文のつなぎ方

MTEB の `corpus_to_str` と同じく `(title + " " + text).strip()` です。題が空なら本文だけになります。

## コマンドとして使う

```sh
cargo install jmteb-rust
```

```sh
jmteb-rust tasks              # タスクの一覧、件数、公開値（--json で定義を JSON に）
jmteb-rust fetch JaGovFaqsRetrieval
jmteb-rust fetch --all        # 全タスクを取得し、ハッシュと件数を確かめる
jmteb-rust export NLPJournalTitleAbsRetrieval.V2 --split test --output ./nlp-title-abs
```

`export` は BEIR の形で書き出します。

| ファイル | 中身 |
| --- | --- |
| `corpus.jsonl` | `{"_id", "title", "text"}` を1行に1つ |
| `queries.jsonl` | `{"_id", "text"}` を1行に1つ |
| `qrels/<split>.tsv` | `query-id`・`corpus-id`・`score` |
| `jmteb.json` | 取得元、リビジョン、ファイルのハッシュ、件数、ライセンス、つなぎ方、公開値 |

どのコマンドにも `--cache-dir <dir>` と `--offline` を付けられます。

## キャッシュと環境変数

| 変数 | 意味 |
| --- | --- |
| `JMTEB_RUST_CACHE` | キャッシュの場所。既定は Windows で `%LOCALAPPDATA%\jmteb-rust`、Linux で `$XDG_CACHE_HOME/jmteb-rust`（なければ `~/.cache/jmteb-rust`）、macOS で `~/Library/Caches/jmteb-rust` |
| `HF_ENDPOINT` | Hugging Face の接続先。既定は `https://huggingface.co` |

公開データだけを扱うので、Hugging Face のトークンは要りません。ファイルは `<キャッシュ>/<リポジトリ>/<リビジョン>/<パス>` に置かれ、ハッシュが合わないファイルは取り直します。段階1の5タスクで約27 MB、`MultiLongDocRetrieval` の文書は約224 MB です。

## 公開値と比べるときの注意

- 公開値は [embeddings-benchmark/results](https://github.com/embeddings-benchmark/results) の ruri-v3-310m の結果（MTEB 2.2.0）から取り、出典の URL をタスクの定義に持っています。
- MTEB の nDCG@10 は pytrec_eval で計算され、正解の関連度をそのまま利得にします（2^rel − 1 ではありません）。正解のない質問は平均に入りません（`judged_queries`）。
- test の値を見て手法を調整しないでください。調整には dev のある `MultiLongDocRetrieval` の dev を使ってください。

## データのライセンス

このクレートのコードは MIT ライセンスです。データはクレートに含まれず、取得したデータにはそれぞれのライセンスが付きます。NLP Journal・JaGovFaqs・Mintaka は CC BY 4.0、MLDR は MIT です。データを再配布したり結果を公開したりするときは、出典とライセンスを示してください。
