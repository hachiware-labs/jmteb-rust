//! A [`Retriever`] over an embedding model served by Ollama: embeds the documents, and ranks them
//! by cosine similarity to the query.
//!
//! ```sh
//! ollama pull hf.co/Targoyle/ruri-v3-310m-GGUF:Q8_0
//! cargo run --release --example ollama -- hf.co/Targoyle/ruri-v3-310m-GGUF:Q8_0 NLPJournalTitleAbsRetrieval.V2
//! ```
//!
//! It shows what a RAG library does to be evaluated: wrap its own model and index in a
//! `Retriever`. The model, the prompts and the search all belong to it; the crate only hands
//! over the documents and the queries. The prompts are those JMTEB uses for ruri-v3, and the
//! ranking breaks ties as trec_eval does, so that the published values can be reproduced.
//!
//! Set `OLLAMA_HOST` to reach another server (default `http://127.0.0.1:11434`; on Windows,
//! `localhost` can be slow), and `OLLAMA_NUM_CTX` for the longest input in tokens (default 8192,
//! the length of ruri-v3).

use jmteb_rust::evaluate::BoxError;
use jmteb_rust::observers::{JmtebFiles, Progress};
use jmteb_rust::{Doc, Evaluator, Retriever, Task, get_tasks};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let model = args.next().ok_or("usage: ollama <model> [task ...]")?;
    let names: Vec<String> = args.collect();
    let names: Vec<&str> = if names.is_empty() {
        vec!["NLPJournalTitleAbsRetrieval.V2"]
    } else {
        names.iter().map(String::as_str).collect()
    };
    let host = std::env::var("OLLAMA_HOST").unwrap_or_else(|_| "http://127.0.0.1:11434".into());
    let mut retriever = Dense {
        model: Ollama {
            url: format!("{}/api/embed", host.trim_end_matches('/')),
            model: model.clone(),
            context: std::env::var("OLLAMA_NUM_CTX")
                .ok()
                .and_then(|value| value.parse().ok())
                .unwrap_or(8192),
        },
        query_prompt: "検索クエリ: ",
        document_prompt: "検索文書: ",
        batch_size: 32,
        ids: Vec::new(),
        vectors: Vec::new(),
    };
    let folder = format!("results/{}", model.replace(['/', ':'], "_"));
    let results = Evaluator::new(get_tasks(&names)?)
        .observe(Progress::stderr())
        .observe(JmtebFiles::new(folder))
        .run(&mut retriever)?;
    print!("{}", results.table());
    Ok(())
}

/// Embeddings of the corpus, searched by cosine similarity over all of it.
struct Dense {
    model: Ollama,
    query_prompt: &'static str,
    document_prompt: &'static str,
    batch_size: usize,
    ids: Vec<String>,
    vectors: Vec<Vec<f32>>,
}

impl Dense {
    fn embed(&self, prompt: &str, texts: &[&str]) -> Result<Vec<Vec<f32>>, BoxError> {
        let mut vectors = Vec::with_capacity(texts.len());
        for batch in texts.chunks(self.batch_size) {
            let batch: Vec<String> = batch.iter().map(|text| format!("{prompt}{text}")).collect();
            vectors.extend(self.model.embed(&batch)?.into_iter().map(normalize));
        }
        Ok(vectors)
    }

    /// The `k` closest documents. Ties go to the larger id, as trec_eval orders them.
    fn rank(&self, query: &[f32], k: usize) -> Vec<String> {
        let mut scored: Vec<(f32, usize)> = self
            .vectors
            .iter()
            .enumerate()
            .map(|(index, doc)| (query.iter().zip(doc).map(|(a, b)| a * b).sum(), index))
            .collect();
        let ids = &self.ids;
        let order = |a: &(f32, usize), b: &(f32, usize)| {
            b.0.total_cmp(&a.0).then_with(|| ids[b.1].cmp(&ids[a.1]))
        };
        if k < scored.len() {
            scored.select_nth_unstable_by(k, order);
            scored.truncate(k);
        }
        scored.sort_by(order);
        scored
            .into_iter()
            .map(|(_, index)| ids[index].clone())
            .collect()
    }
}

fn normalize(vector: Vec<f32>) -> Vec<f32> {
    let norm = vector.iter().map(|x| x * x).sum::<f32>().sqrt();
    vector
        .into_iter()
        .map(|x| if norm > 0.0 { x / norm } else { 0.0 })
        .collect()
}

impl Retriever for Dense {
    fn index(&mut self, _task: &Task, documents: &[Doc<'_>]) -> Result<(), BoxError> {
        let texts: Vec<&str> = documents.iter().map(|doc| doc.text).collect();
        self.vectors = self.embed(self.document_prompt, &texts)?;
        self.ids = documents.iter().map(|doc| doc.id.to_owned()).collect();
        Ok(())
    }

    fn search(&mut self, query: &str, k: usize) -> Result<Vec<String>, BoxError> {
        Ok(self.search_batch(&[query], k)?.remove(0))
    }

    fn search_batch(&mut self, queries: &[&str], k: usize) -> Result<Vec<Vec<String>>, BoxError> {
        let queries = self.embed(self.query_prompt, queries)?;
        Ok(queries.iter().map(|query| self.rank(query, k)).collect())
    }
}

struct Ollama {
    url: String,
    model: String,
    /// The longest input in tokens.
    context: u32,
}

impl Ollama {
    fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, BoxError> {
        // Ollama embeds a text in one batch, so a text longer than num_batch (2048 tokens by
        // default) is refused even with truncate. Allow the 8192 tokens ruri-v3 and MTEB use.
        let body = serde_json::json!({
            "model": self.model,
            "input": texts,
            "truncate": true,
            "options": { "num_ctx": self.context, "num_batch": self.context },
        });
        let mut response = ureq::post(&self.url)
            .header("Content-Type", "application/json")
            .send(body.to_string())?;
        let text = response
            .body_mut()
            .with_config()
            .limit(512 * 1024 * 1024)
            .read_to_string()?;
        let value: serde_json::Value = serde_json::from_str(&text)?;
        let embeddings = value["embeddings"]
            .as_array()
            .ok_or_else(|| format!("Ollama answered without embeddings: {text:.200}"))?;
        if embeddings.len() != texts.len() {
            return Err(
                format!("{} embeddings for {} texts", embeddings.len(), texts.len()).into(),
            );
        }
        embeddings
            .iter()
            .map(|embedding| {
                embedding
                    .as_array()
                    .ok_or("an embedding is not an array")?
                    .iter()
                    .map(|x| x.as_f64().map(|x| x as f32).ok_or("not a number".into()))
                    .collect()
            })
            .collect()
    }
}
