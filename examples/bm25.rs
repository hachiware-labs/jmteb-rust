//! Evaluates a search system: BM25 over character bigrams, as a [`Retriever`].
//!
//! ```sh
//! cargo run --release --example bm25 -- NLPJournalTitleAbsRetrieval.V2 JaGovFaqsRetrieval
//! ```
//!
//! The BM25 stands for the search system of your library. Implement `index` and `search`, and
//! the evaluator does the rest, as JMTEB does: loading, searching every judged query, scoring as
//! MTEB does, and, through the observers given, saving `results/bm25/<Task>.json` and
//! `summary.json`.

use std::collections::HashMap;

use jmteb_rust::evaluate::BoxError;
use jmteb_rust::observers::{JmtebFiles, Progress};
use jmteb_rust::{Doc, Evaluator, Retriever, Task, get_tasks};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let names: Vec<String> = std::env::args().skip(1).collect();
    let names: Vec<&str> = if names.is_empty() {
        vec!["NLPJournalTitleAbsRetrieval.V2"]
    } else {
        names.iter().map(String::as_str).collect()
    };
    let results = Evaluator::new(get_tasks(&names)?)
        .observe(Progress::stderr())
        .observe(JmtebFiles::new("results/bm25"))
        .run(&mut Bm25::default())?;
    print!("{}", results.table());
    Ok(())
}

/// BM25 over character bigrams: no tokenizer, so it works on Japanese as is.
#[derive(Default)]
struct Bm25 {
    ids: Vec<String>,
    postings: HashMap<String, Vec<(usize, f64)>>,
    lengths: Vec<f64>,
    average: f64,
}

fn bigrams(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().filter(|c| !c.is_whitespace()).collect();
    chars.windows(2).map(|pair| pair.iter().collect()).collect()
}

impl Retriever for Bm25 {
    fn index(&mut self, _task: &Task, documents: &[Doc<'_>]) -> Result<(), BoxError> {
        *self = Bm25::default();
        for (index, doc) in documents.iter().enumerate() {
            self.ids.push(doc.id.to_owned());
            let grams = bigrams(doc.text);
            self.lengths.push(grams.len() as f64);
            let mut counts: HashMap<String, f64> = HashMap::new();
            for gram in grams {
                *counts.entry(gram).or_default() += 1.0;
            }
            for (gram, count) in counts {
                self.postings.entry(gram).or_default().push((index, count));
            }
        }
        self.average = self.lengths.iter().sum::<f64>() / self.lengths.len().max(1) as f64;
        Ok(())
    }

    fn search(&mut self, query: &str, k: usize) -> Result<Vec<String>, BoxError> {
        let (k1, b) = (1.2, 0.75);
        let n = self.lengths.len() as f64;
        let mut scores = vec![0.0; self.lengths.len()];
        let mut grams = bigrams(query);
        grams.sort();
        grams.dedup();
        for gram in grams {
            let Some(list) = self.postings.get(&gram) else {
                continue;
            };
            let df = list.len() as f64;
            let idf = ((n - df + 0.5) / (df + 0.5) + 1.0).ln();
            for &(doc, tf) in list {
                let norm = k1 * (1.0 - b + b * self.lengths[doc] / self.average);
                scores[doc] += idf * tf * (k1 + 1.0) / (tf + norm);
            }
        }
        let mut order: Vec<usize> = (0..scores.len()).filter(|&i| scores[i] > 0.0).collect();
        order.sort_by(|&x, &y| scores[y].total_cmp(&scores[x]).then(x.cmp(&y)));
        order.truncate(k);
        Ok(order.into_iter().map(|i| self.ids[i].clone()).collect())
    }
}
