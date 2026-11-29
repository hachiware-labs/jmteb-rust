# jmteb-rust

[English](README.en.md)

JMTEB（Japanese Massive Text Embedding Benchmark）の検索タスクで、どんな検索の仕組みでも評価できるようにするクレートです。評価の仕組みは JMTEB と同じで、検索の仕組みは外から注入します。

- jmteb-rust が提供するのは、`Retriever` という I/F と、JMTEB の評価そのものです。評価とは、タスクの定義、データ、MTEB と同じ採点、JMTEB v2 と同じ結果のファイルを指します。
- RAG を作るライブラリは、自分のモデル・索引・プロンプトを使って `Retriever` を実装し、`Evaluator` に渡します。jmteb-rust は、検索の中身を知りません。
- データの出どころ（`Source`）と結果の出し先（`Observer`）も、同じく注入できます。
- データは、Hugging Face にある MTEB の写しのリビジョンとファイルの SHA-256 に固定しています。取得したファイルはリポジトリの外のキャッシュに置き、2回目からはネットワークなしで読めます。件数がタスクの定義と違えば、止めて理由を返します。
- 比べる相手として、公開されている ruri-v3-310m の値と出典をタスクの定義に持っています。

Python は要りません。

## 何を提供し、何を注入するか

| | 持つ側 | 中身 |
| --- | --- | --- |
| タスク・データ | jmteb-rust | 7つの検索タスク。リビジョン・ハッシュ・件数を固定し、確かめる |
| 採点 | jmteb-rust | MTEB（pytrec_eval）と同じ nDCG・MAP・Recall・Precision・MRR |
| 評価の流れ | jmteb-rust | `Evaluator`：読み込み → 索引 → 正解のある質問をすべて検索 → 採点 → 通知 |
| 検索の仕組み | 使う側 | `Retriever` を実装する。モデル・索引・プロンプト・チャンクの切り方などはすべて使う側のもの |
| データの出どころ | 使う側（既定は `Loader`） | `Source` を実装すれば差し替えられる |
| 結果の出し先 | 使う側（付属の実装あり） | `Observer` を実装する。付属の `JmtebFiles`（JMTEB v2 の保存の形）と `Progress`（進み具合の表示）を使ってもよい |

JMTEB v2 との対応は次のとおりです。

| JMTEB v2（Python） | jmteb-rust |
| --- | --- |
| `JMTEBModel`（評価するもの） | `Retriever` を実装したもの |
| `get_jmteb_tasks(task_names=[...])` | `get_tasks(&[...])` |
| `get_task_by_name("...")` | `get_task("...")` |
| `JMTEBV2Evaluator(model, tasks, save_path).run()` | `Evaluator::new(tasks).observe(JmtebFiles::new(save_path)).run(&mut retriever)` |
| `<save_path>/<Task>.json`・`summary.json` | `JmtebFiles` が同じ形で書く |

JMTEB は分類・クラスタリング・STS・並べ替えも含みますが、このクレートは検索のタスクだけを扱います。

## 使い方

```rust
use jmteb_rust::evaluate::BoxError;
use jmteb_rust::observers::{JmtebFiles, Progress};
use jmteb_rust::{Doc, Evaluator, Retriever, Task, get_tasks};

/// 自分のライブラリの検索の仕組み。
struct MySearch;

impl Retriever for MySearch {
    fn index(&mut self, task: &Task, documents: &[Doc<'_>]) -> Result<(), BoxError> {
        // doc.id と doc.text（題と本文をつないだもの）を索引に入れる。タスクごとに1回呼ばれる。
        // task を見て、プロンプトなどの設定をタスクごとに変えてもよい。
        Ok(())
    }
    fn search(&mut self, query: &str, k: usize) -> Result<Vec<String>, BoxError> {
        // 文書の ID を、良い順に k 件まで。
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

- チャンクを返す仕組みなら、チャンクの属する文書の ID を返してください。同じ ID の2件目以降は除いてから採点します。文書の ID でないものを返すと止まります。
- `search_batch` を上書きすると、まとめて、あるいは並列に検索できます。埋め込みモデルなら、質問をまとめて埋め込めます。
- 例が2つあります。
  - [examples/bm25.rs](examples/bm25.rs)：文字の2文字組（bigram）の BM25。
  - [examples/ollama.rs](examples/ollama.rs)：Ollama の埋め込みモデルと、総当たりのコサイン検索。RAG ライブラリが自分のモデルと索引を `Retriever` で包むときの見本です。

## タスク

| 段階 | タスク | 文書 | 質問 | 中身 | 使いどころ | ruri-v3-310m nDCG@10 | ライセンス |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | `NLPJournalTitleAbsRetrieval.V2` ✓ | 637 | test 510 | 論文の題から概要を探す | 確認用（飽和） | 0.97848 | CC BY 4.0 |
| 1 | `NLPJournalTitleIntroRetrieval.V2` | 637 | test 510 | 題から序論を探す | 長い文書の確認（飽和） | 0.96532 | CC BY 4.0 |
| 1 | `NLPJournalAbsIntroRetrieval.V2` | 637 | test 510 | 概要から序論を探す | 長い文書の確認（飽和） | 0.99076 | CC BY 4.0 |
| 1 | `NLPJournalAbsArticleRetrieval.V2` | 637 | test 510 | 概要から本文を探す | 長い文書の確認（飽和） | 0.99587 | CC BY 4.0 |
| 1 | `JaGovFaqsRetrieval` ✓ | 22,794 | test 2,048 | 行政の FAQ。質問から回答を探す | **比較**（意味で探す力） | 0.77257 | CC BY 4.0 |
| 2 | `MultiLongDocRetrieval`（`ja`） | 10,000 | **dev 200** / test 200 | 長い文書 | **比較**（長い文書の扱い） | dev 0.44195 / test 0.43662 | MIT |
| 2 | `MintakaRetrieval`（`ja`） | 1,592 | test 2,312 | 知識の質問 | モデルの知識 | 0.33530 | CC BY 4.0 |

- **使いどころ**は、[タスクの特色](#タスクの特色)と[どのタスクで評価するか](#どのタスクで評価するか)にまとめました。飽和したタスクは、どの手法でもほぼ満点になるので、手法の比較には向きません。
- **段階**（`Task::stage`）は、扱う費用による分け方です。1は文書が短く数分で回せる5タスク、2は長い文書（MLDR）と知識の質問（Mintaka）です。`get_tasks_of_stage(1)` で取れます。
- **✓**（`Task::verifiable`）は、文書のほとんど（約97%）が800字以下で、ふつうの RAG のチャンク1つに収まるタスクです。チャンクに分ける RAG でも、公開値と同じ条件で文書を探すことになるので、自分の測り方が正しいかを確かめるのに使えます。
- **太字の分割**は、`Evaluator` が既定で評価する分割（`Task::default_split`）です。JMTEB v2 に合わせ、MLDR は dev、ほかは test です。
- 件数は、2026年11月28日に固定したリビジョンで確かめた値です。

## タスクの特色

数は、固定したリビジョンのデータをこのクレートで読んで数えたものです（MLDR の質問は test）。「重なり」は、質問の文字2文字組のうち、正解の文書にも現れるものの割合の平均です。高いほど、キーワード検索で見つけやすくなります。

| タスク | 質問 → 正解の文書 | 文書の長さ（中央値） | 800字を超える文書 | 質問の長さ（中央値） | 重なり |
| --- | --- | --- | --- | --- | --- |
| `NLPJournalTitleAbsRetrieval.V2` | 論文の題 → 概要 | 436字 | 22 / 637 | 27字 | 0.71 |
| `NLPJournalTitleIntroRetrieval.V2` | 論文の題 → 序論 | 1,990字 | 611 / 637 | 27字 | 0.80 |
| `NLPJournalAbsIntroRetrieval.V2` | 概要 → 序論 | 1,990字 | 611 / 637 | 445字 | 0.66 |
| `NLPJournalAbsArticleRetrieval.V2` | 概要 → 本文（LaTeX の記法を含む） | 26,570字 | 637 / 637 | 445字 | 0.90 |
| `JaGovFaqsRetrieval` | 官公庁の FAQ の質問 → 回答 | 147字 | 530 / 22,794 | 43字 | 0.40 |
| `MultiLongDocRetrieval` | GPT-3.5 が記事の段落から作った質問 → Wikipedia などの長い記事 | 13,070字 | 10,000 / 10,000 | 45字 | 0.71 |
| `MintakaRetrieval` | 知識の質問（英語から翻訳） → 答えの名前（例「マーク・トウェイン」） | 9字 | 0 / 1,592 | 28字 | 0.04 |

どのタスクにも題（title）の欄はありません。文書は本文だけです。

以下の「BM25」は文字2文字組の BM25（[examples/bm25.rs](examples/bm25.rs)）、「モデル」は[参考スコア](#参考スコア)の埋め込みモデルの nDCG@10 です。両者の差が小さいタスクほど飽和していて、手法の差が値に出にくくなります。

### NLPJournalTitleAbsRetrieval.V2（題 → 概要）✓

- **中身：** 言語処理学会の論文誌『自然言語処理』の論文の題から、その論文の概要を探します。題・概要・序論・本文を入れ替えて作られています。
- **飽和：** BM25 が 0.966、モデルが 0.944〜0.981 です。どの手法でもほぼ満点です。
- **使いどころ：** 確認用です。文書が短く（中央値436字）、ほぼすべてがチャンク1つに収まるので、ここで値が大きく下がるなら、文書の取り込みや ID の返し方に誤りがある見込みが高いです。数十秒で回せます。

### NLPJournalTitleIntroRetrieval.V2（題 → 序論）・NLPJournalAbsIntroRetrieval.V2（概要 → 序論）

- **中身：** 題、または概要（中央値445字）から、序論（中央値1,990字）を探します。
- **飽和：** BM25 が 0.959・0.990、強いモデルは 0.96〜0.98・0.98〜1.00 で、ほぼ満点です。ただし、最大長の短い multilingual-e5（512トークン）は 0.73〜0.75・0.84〜0.86 に下がります。
- **使いどころ：** 長い文書を正しく扱えているかの確認です。序論の多く（637件中611件）が800字を超えるので、チャンクに分ける RAG なら、チャンクから文書へのまとめ方が試されます。手法どうしの比較には向きません。

### NLPJournalAbsArticleRetrieval.V2（概要 → 本文）

- **中身：** 概要から本文（中央値2.7万字、LaTeX の記法を含む）を探します。質問と正解の言葉の重なりは0.90と、7タスクでいちばん大きいです。
- **飽和：** BM25 が 0.998 で、どのモデル（0.83〜0.996）よりも高い値です。
- **使いどころ：** 非常に長い文書の取り込みの確認です。本文がすべて長いので、文書を切り捨てる作りだと値が下がります。手法どうしの比較には向きません。

### JaGovFaqsRetrieval（FAQ の質問 → 回答）✓

- **中身：** 官公庁のサイトの FAQ から作られ、質問からその回答を探します。文書は2万件余りと多く、短めです（中央値147字）。
- **差の出方：** 質問と回答の言い回しが違うことが多く（重なり0.40）、BM25 は 0.607、モデルは 0.68〜0.77 です。
- **使いどころ：** 手法の比較の中心です。意味で探す力（埋め込み、キーワードとの組み合わせ、リランカー）の差が出ます。文書がチャンク1つに収まるので、公開値とも比べやすいタスクです。

### MultiLongDocRetrieval（質問 → 長い記事）

- **中身：** Wikipedia などの長い記事（中央値1.3万字）のどこか一段落から、GPT-3.5 が質問を作っています。その質問から記事を探します。
- **差の出方：** BM25（dev 0.609）が、どのモデル（0.34〜0.51）よりも高い値です。記事全体を1つの埋め込みにすると、答えのある段落が薄まったり、最大長で切られたりするためと考えられます。
- **使いどころ：** RAG の作りの比較にいちばん向いています。チャンクの大きさ、キーワード検索との組み合わせ、チャンクから文書へのまとめ方の差が、はっきり値に出ます。質問が200問と少ないので、差を見るときは `QueryResult` の質問ごとの値も見てください。

### MintakaRetrieval（知識の質問 → 答えの名前）

- **中身：** 英語の知識の質問（最上級、組み合わせ、複数の段階を踏む質問など）を日本語に訳したものです。文書は答えの名前だけ（例「マーク・トウェイン」、中央値9字）です。
- **差の出方：** 質問と文書の言葉の重なりはほとんどなく（0.04）、BM25 は 0.159 です。モデルは 0.22〜0.60 で、おおむね大きいモデルほど高くなります（Qwen3-Embedding-8B 0.604、ruri-v3-310m 0.335）。
- **使いどころ：** 埋め込みモデルが持つ知識を測るタスクです。文書から答えを探すふつうの RAG の比較には、参考程度にしてください。

## どのタスクで評価するか

| 目的 | タスク |
| --- | --- |
| 取り込みと測り方の確認 | `NLPJournalTitleAbsRetrieval.V2`（短い文書）、`NLPJournalAbsArticleRetrieval.V2`（非常に長い文書） |
| RAG の手法の比較 | `JaGovFaqsRetrieval`（短い文書・言い換え）、`MultiLongDocRetrieval`（長い文書・チャンク） |
| 埋め込みモデルの知識 | `MintakaRetrieval` |

- 値を報告するときは、平均だけでなくタスクごとの値を出してください。飽和したタスクを平均に入れると、手法の差が薄まります。
- 平均を出すなら、どのタスクで平均したかを書いてください。JMTEB の検索の平均と比べるなら、JMTEB と同じタスクの組で平均する必要があります。

### おすすめ：手法の力量を測るなら

**JaGovFaqs と MLDR（test）を主に使い、TitleAbs を確認用に添える**のがおすすめです。

| 役割 | タスク | 理由 | 平均の標準誤差（95%区間） |
| --- | --- | --- | --- |
| 主 | `JaGovFaqsRetrieval` | 意味で探す力の差が安定して見える。質問が2,048問と多い。文書がチャンク1つに収まるので、チャンクの切り方に左右されずに検索そのものの力を比べられる | 0.009（±0.018） |
| 主 | `MultiLongDocRetrieval`（test） | RAG の作り（チャンクの大きさ、キーワードとの組み合わせ、チャンクから文書へのまとめ方）の差がいちばん大きく出る。埋め込みだけでは 0.34〜0.51 に留まり、伸びしろも大きい | 0.031（±0.061） |
| 確認 | `NLPJournalTitleAbsRetrieval.V2` | 数十秒で終わり、ほぼ満点になる。手法を変えるたびにまず回し、下がったら取り込みや ID の返し方の誤りを疑う | 0.006（±0.012） |

- **MLDR は質問が200問と少なく、平均の95%区間は ±0.06 あります。** 手法どうしを比べるときは、同じ質問での値の差（`TaskResult::queries`）で比べてください。同じ質問どうしで比べると、別々に出した平均を比べるより小さい差まで見分けられます。
- **MLDR は、調整に dev、比較に test を使ってください。** test には MTEB の公開値があるので、外の値とも並べられます。JMTEB v2 の値と比べるなら dev も評価の分割になるので、調整には自前のデータを使ってください。
- **nDCG@10 に加えて、文脈に入れる件数 k での Recall@k も見てください。** どのタスクも、正解の文書は質問ごとに1つです。nDCG@10 は「その1つを何位に出せたか」を、Recall@k は「その1つが文脈に入ったか」を表します。RAG の答えの良さに直接効くのは後者です（文脈に5件入れるなら Recall@5）。
- **NLP Journal の残り3つと Mintaka は、手法の力量を測るのには入れなくてかまいません。** NLP Journal の残りは飽和していて、Mintaka は手法よりモデルの知識を測ります。
- 標準誤差は、文字2文字組の BM25 の質問ごとの nDCG@10 から計算しました（標準偏差 ÷ √質問数。95%区間はその1.96倍）。手法によって多少変わります。

## 参考スコア

自分の RAG の nDCG@10 を、同じタスク・同じ分割の値と並べてください。

モデルの値は [embeddings-benchmark/results](https://github.com/embeddings-benchmark/results)（コミット `087cf65`）から、**このクレートと同じデータのリビジョンで測られたものだけ**を取りました。「—」は、同じリビジョンの値がないことを示します（古いリビジョンの値は、件数が違うことがあるので載せていません）。

| モデル（nDCG@10） | TitleAbs | TitleIntro | AbsIntro | AbsArticle | JaGovFaqs | MLDR dev | MLDR test | Mintaka |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 文字2文字組の BM25（[examples/bm25.rs](examples/bm25.rs)、このクレートで測定） | 0.966 | 0.959 | 0.990 | 0.998 | 0.607 | 0.609 | 0.642 | 0.159 |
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
| `mteb/baseline-bm25s`（MTEB の基準。語を空白で切る） | 0.079 | 0.085 | 0.695 | 0.831 | 0.126 | 0.133 | 0.113 | 0.038 |

読み方は次のとおりです。タスクごとの見方は[タスクの特色](#タスクの特色)に書きました。

- **MLDR を調整に使うときは注意してください。** JMTEB v2 と比べるなら dev が評価の分割になるので、調整には使えません（[分割の選び方と、調整に使うデータ](#分割の選び方と調整に使うデータ)）。
- **MTEB の基準の `bm25s` は、日本語では参考になりません。** 語を空白で切るため、日本語の文がほぼ1語になります。日本語のキーワード検索の目安には、文字2文字組の BM25 か、形態素解析を使う BM25 を使ってください。
- **JMTEB の公式の表（v1）とは比べないでください。** [JMTEB のリーダーボード](https://github.com/sbintuitions/JMTEB/blob/main/leaderboard.md)の値は v1 のデータで測られていて、件数が違うタスクがあります。

## 入れ方

Rust 1.94 以降（edition 2024）が要ります。[crates.io](https://crates.io/crates/jmteb-rust) から入れます。評価だけに使うなら、`[dev-dependencies]` に入れれば足ります。

```toml
[dev-dependencies]
jmteb-rust = { version = "0.1", default-features = false }
```

`default-features = false` は、コマンドラインツールの部品（`cli` フィーチャーの clap）を外します。ライブラリとして使うだけなら、これらは要りません。

コマンドラインツール（`jmteb-rust tasks`・`fetch`・`export`）は、次で入ります。

```sh
cargo install jmteb-rust
```

公開前の変更を試すときは、GitHub から入れられます（`jmteb-rust = { git = "https://github.com/hachiware-labs/jmteb-rust" }`、`cargo install --git https://github.com/hachiware-labs/jmteb-rust`）。API の説明は [docs.rs](https://docs.rs/jmteb-rust) にあります。

## Evaluator の設定

| メソッド | 既定 | 意味 |
| --- | --- | --- |
| `observe(observer)` | なし | 各タスクの始まりと結果を知らせる。何度でも足せる |
| `source(source)` | `Loader::new()` | データの出どころ。キャッシュの場所やオフラインを指定した `Loader` や、自前の `Source` |
| `split(name)` | タスクごとの既定 | すべてのタスクでこの分割を評価する |
| `top_k(n)` | 100 | 質問ごとに `search` に求める文書の数。@100 までの値に要る |

### 付属の Observer

| 型 | 中身 |
| --- | --- |
| `JmtebFiles::new(dir)` | JMTEB v2 の `save_path` と同じ形で保存する。`<Task>.json` は MTEB の結果の形で、`scores.<split>[0]` に `main_score`・`ndcg_at_10` などが入る（同じファイルの、ほかの分割の値は残す）。`summary.json` は JMTEB v2 の形で、`Retrieval.<Task>` に `main_metric`・`main_score`（百分率）・`eval_time (s)` が入る（ほかの項目は残す） |
| `Progress::stderr()`・`Progress::to(writer)` | タスクの始まりと終わりに1行ずつ書く |

自分の形で保存したり、ほかの仕組みへ送ったりするときは、`Observer` を実装します（`started` と `finished`）。`Evaluator` をほかのスレッドへ渡せるように、`observe(..)` と `source(..)` に渡す型は `Send` である必要があります。結果を外から読むなら、`Rc<RefCell<..>>` ではなく `Arc<Mutex<..>>` で包んでください。

### データの出どころ（Source）

既定では `Loader` が、固定したリビジョンのデータをキャッシュから読みます（なければ取得）。別の場所に置いたデータで評価したいときは、`Source` を実装して `source(..)` に渡します。

## 結果

`run` は `Results` を返します。タスクごとの `TaskResult` は、次を持ちます。

- `scores`：平均の値
- `main_score`：主な値（nDCG@10）
- `queries`：質問ごとの値と上位10件
- `public`：公開値。差は `difference_from_public()` で得られる

`Results::table()` は、公開値と並べた Markdown の表を返します。

## 採点

採点は MTEB と同じです。nDCG・MAP・Recall・Precision は pytrec_eval（trec_eval）の定義で、MRR は MTEB の定義です。それぞれ k = 1, 3, 5, 10, 20, 100 で出し、名前も MTEB と同じ（`ndcg_at_10` など）です。採点だけを使いたいときは `jmteb_rust::metrics` を呼べます。

| 値 | 計算の仕方 |
| --- | --- |
| nDCG@k | 上位 k 件の、関連度 × 1 / log2(順位 + 1) の和を、理想の並びでの値で割る。利得は関連度そのもの（2^関連度 − 1 ではない） |
| MAP@k | 上位 k 件で関連する文書が現れるたびの Precision の和を、関連する文書の数で割る |
| Recall@k | 関連度が0より大きい文書のうち、上位 k 件に入った割合 |
| Precision@k | 上位 k 件のうち関連する文書の数を k で割る（返した件数が k より少なくても k で割る） |
| MRR@k | 上位 k 件で最初に現れた関連する文書の順位の逆数。なければ0 |
| 平均 | 正解が1つ以上ある質問（`judged_queries()`）で平均する。何も返さなかった質問は0として数える |

採点は `Retriever` が返した順番のとおりに行います。pytrec_eval はスコアで並べ直し、同点なら文書の ID の大きいほうを先にします。公開値を再現したいときは、`Retriever` の側で同じ順に並べてください（[examples/ollama.rs](examples/ollama.rs) はそうしています）。

## 公開値で測り方を確かめた結果

Ollama の ruri-v3-310m（GGUF、Q8_0）を [examples/ollama.rs](examples/ollama.rs) の `Retriever` で評価し、公開値（MTEB、元の重み）と比べました。2026年11月28日、Windows で測りました。

| タスク（test） | 実測 nDCG@10 | 公開値 | 差 |
| --- | --- | --- | --- |
| `NLPJournalTitleAbsRetrieval.V2` | 0.97944 | 0.97848 | +0.00096 |
| `NLPJournalTitleIntroRetrieval.V2` | 0.96298 | 0.96532 | −0.00234 |
| `NLPJournalAbsIntroRetrieval.V2` | 0.99003 | 0.99076 | −0.00073 |
| `JaGovFaqsRetrieval` | 0.76560 | 0.77257 | −0.00697 |

- 条件は JMTEB と同じです。プロンプトは `検索クエリ: `・`検索文書: `、入力の最大長は 8192 トークン（Ollama の `num_ctx` と `num_batch`）です。
- 差は 0.007 以内です。量子化（Q8_0）と推論の仕組みの違いによるものと考えられますが、元の重みでは確かめていません。
- 時間は、TitleAbs が約21秒、TitleIntro と AbsIntro が約1分半、JaGovFaqs が約6分でした（埋め込みの計算がほぼすべて）。

## 分割の選び方と、調整に使うデータ

- 公開値と比べるのは評価の分割だけにし、その値を見て手法を調整しないでください。
- MLDR には dev と test の両方の公開値（MTEB）があります。MTEB の値と比べるなら、test で比べ、dev で調整できます。JMTEB v2 の値（MLDR は dev で報告）と比べるなら、dev も評価の分割になるので、調整には自前の評価データを使ってください。
- MLDR の train は扱いません。MTEB も評価に使うのは dev と test だけです（`eval_splits`）。MTEB の写しの train は、正解 2,262件のうち 1,364件が文書（1万件）にない文書を指していて、そのままでは評価に使えません。

## 件数の確かめ方

MTEB は、分割ごとの文書・質問・正解の件数を `descriptive_stats` に記録しています。JMTEB v2 は件数を MTEB に任せ、v1 との違い（たとえば MLDR の文書の件数）は文書に書いて済ませています。このクレートはもう一歩進めて、読んだ件数がタスクの定義と違えば止めます。定義の件数は MTEB の記録と一致します（たとえば MLDR の ja は文書10,000・質問200・正解200）。

JMTEB v1（sbintuitions のデータ）とは、JaGovFaqs の質問の件数（v1 は3,420問）や Mintaka の文書の件数が違います。v1 の値と並べるときは、件数が違うことを書き添えてください。

## データだけを使う

採点を自分で行うなど、データだけが要るときは `Loader` で読めます。

```rust
use jmteb_rust::{Loader, get_task};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let task = get_task("JaGovFaqsRetrieval")?;
    // 初回はダウンロードし、2回目からはキャッシュを読む。
    let data = Loader::new()?.load(&task, "test")?;
    for document in &data.corpus {
        // MTEB がモデルに渡すのと同じ、題と本文をつないだ文字列。
        let _text = data.document_text(document);
    }
    // 質問の ID → 文書の ID → 関連度。
    let relevance = data.relevance();
    println!("{} queries judged", relevance.len());
    Ok(())
}
```

- `Loader::with_cache(path)` でキャッシュの場所を、`.offline(true)` でネットワークを使わないことを指定できます。
- `Dataset` は `repository`・`revision`・`files`（パス、SHA-256、大きさ）・`license` を持ちます。測った値と一緒に記録するのに使ってください。
- 題と本文は、MTEB の `corpus_to_str` と同じく `(title + " " + text).strip()` でつなぎます（`Join::TitleSpaceText`）。前後の空白は、全角の空白も含めて除きます。
- エラーは `jmteb_rust::Error` で、`std::error::Error` を実装しています（`Send + Sync`）。`?` で `Box<dyn Error>` や `anyhow::Error` に変えられます。メッセージには、どのタスク・分割・ファイルで起きたかが入ります。
- `error.kind()` で、何が起きたかを `ErrorKind` で見分けられます。たとえば `NotCached`（オフラインでキャッシュにない）、`HashMismatch`（ハッシュが合わない）、`Network`（取得の失敗）、`Retriever`（`index` や `search` の失敗）です。元のエラー（`Retriever` が返したものなど）は `error.get_ref()` で取り出せます。
- API の詳細は `cargo doc --open` で読めます。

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
- ファイルは `<キャッシュ>/<リポジトリ>/<リビジョン>/<パス>` に置かれます。ハッシュが合わないファイルは取り直し（`--offline` ならエラー）、取得中に途切れたファイルは使いません。同じタスクに同じ内容のファイルがあれば、取り直さずにそれを使います（MLDR の dev と test は同じ文書を持つ）。
- ディスクは、段階1の5タスクで約27 MB、`MultiLongDocRetrieval` の文書で約224 MB を使います。
- `load` は分割の全体をメモリに読み込みます。`MultiLongDocRetrieval` では約0.5 GB を使います（Windows で測った最大値）。ほかのタスクは 70 MB 以下です。`Retriever` の索引が使うメモリは、これとは別です。

## データのライセンス

このクレートのコードは MIT ライセンスです。データはクレートに含まれず、取得したデータにはそれぞれのライセンスが付きます。NLP Journal・JaGovFaqs・Mintaka は CC BY 4.0、MLDR は MIT です。データを再配布したり結果を公開したりするときは、出典とライセンスを示してください。
