//! Searches a task with a toy retriever and scores it as MTEB does.
//!
//! ```sh
//! cargo run --release --example evaluate -- NLPJournalTitleAbsRetrieval.V2 test
//! ```
//!
//! The retriever (character bigrams, BM25) stands for your own system. The scoring part is what
//! to copy: nDCG@10, Recall@10 and MRR@10 as pytrec_eval computes them for MTEB.

use std::collections::{BTreeMap, HashMap};

use jmteb_rust::{Loader, find, tasks};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let name = args
        .next()
        .unwrap_or_else(|| "NLPJournalTitleAbsRetrieval.V2".to_owned());
    let split = args.next().unwrap_or_else(|| "test".to_owned());
    let tasks = tasks();
    let task = find(&tasks, &name).ok_or(format!("unknown task {name}"))?;
    let data = Loader::new()?.load(task, &split)?;

    // Index the documents as MTEB gives them to a model: title and text joined.
    let texts: Vec<String> = data.corpus.iter().map(|d| data.document_text(d)).collect();
    let index = Bm25::new(&texts);

    let relevance = data.relevance();
    let mut totals = Scores::default();
    let queries = data.judged_queries();
    for query in &queries {
        // A ranking of document ids, best first. A system that returns chunks must keep only
        // the first chunk of each document before taking the first 10.
        let ranking: Vec<&str> = index
            .search(&query.text, 10)
            .into_iter()
            .map(|i| data.corpus[i].id.as_str())
            .collect();
        totals.add(&score(&ranking, &relevance[query.id.as_str()]));
    }
    let mean = totals.mean(queries.len());
    println!(
        "{} {split}: nDCG@10 {:.5}  Recall@10 {:.5}  MRR@10 {:.5}  ({} queries)",
        task.name,
        mean.ndcg,
        mean.recall,
        mean.mrr,
        queries.len()
    );
    if let Some(public) = task.public_value(&split) {
        println!(
            "{}: nDCG@10 {:.5}  Recall@10 {:.5}  MRR@10 {:.5}",
            public.model, public.ndcg_at_10, public.recall_at_10, public.mrr_at_10
        );
    }
    Ok(())
}

#[derive(Default)]
struct Scores {
    ndcg: f64,
    recall: f64,
    mrr: f64,
}

impl Scores {
    fn add(&mut self, other: &Scores) {
        self.ndcg += other.ndcg;
        self.recall += other.recall;
        self.mrr += other.mrr;
    }

    fn mean(&self, count: usize) -> Scores {
        let n = count as f64;
        Scores {
            ndcg: self.ndcg / n,
            recall: self.recall / n,
            mrr: self.mrr / n,
        }
    }
}

/// The scores of one query, as pytrec_eval computes them for MTEB.
///
/// - `ranking`: distinct document ids, best first; only the first 10 count.
/// - `relevant`: the qrels of the query. A score above 0 is relevant, and the score itself is
///   the gain of nDCG (not 2^score − 1).
fn score(ranking: &[&str], relevant: &BTreeMap<&str, i64>) -> Scores {
    let top = &ranking[..ranking.len().min(10)];
    let gain = |id: &str| relevant.get(id).copied().unwrap_or(0).max(0) as f64;
    let discount = |rank: usize| 1.0 / ((rank + 1) as f64).log2(); // rank starts at 1
    let dcg: f64 = top
        .iter()
        .enumerate()
        .map(|(i, id)| gain(id) * discount(i + 1))
        .sum();
    let mut ideal: Vec<f64> = relevant.values().map(|&s| s.max(0) as f64).collect();
    ideal.sort_by(|a, b| b.total_cmp(a));
    let idcg: f64 = ideal
        .iter()
        .take(10)
        .enumerate()
        .map(|(i, g)| g * discount(i + 1))
        .sum();
    let wanted = relevant.values().filter(|&&s| s > 0).count();
    let found = top.iter().filter(|id| gain(id) > 0.0).count();
    let first = top.iter().position(|id| gain(id) > 0.0);
    Scores {
        ndcg: if idcg > 0.0 { dcg / idcg } else { 0.0 },
        recall: if wanted > 0 {
            found as f64 / wanted as f64
        } else {
            0.0
        },
        mrr: first.map_or(0.0, |i| 1.0 / (i + 1) as f64),
    }
}

/// BM25 over character bigrams: no tokenizer, so it works on Japanese as is.
struct Bm25 {
    postings: HashMap<String, Vec<(usize, f64)>>,
    lengths: Vec<f64>,
    average: f64,
}

fn bigrams(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().filter(|c| !c.is_whitespace()).collect();
    chars.windows(2).map(|pair| pair.iter().collect()).collect()
}

impl Bm25 {
    fn new(texts: &[String]) -> Self {
        let mut postings: HashMap<String, Vec<(usize, f64)>> = HashMap::new();
        let mut lengths = Vec::with_capacity(texts.len());
        for (doc, text) in texts.iter().enumerate() {
            let grams = bigrams(text);
            lengths.push(grams.len() as f64);
            let mut counts: HashMap<String, f64> = HashMap::new();
            for gram in grams {
                *counts.entry(gram).or_default() += 1.0;
            }
            for (gram, count) in counts {
                postings.entry(gram).or_default().push((doc, count));
            }
        }
        let average = lengths.iter().sum::<f64>() / lengths.len().max(1) as f64;
        Self {
            postings,
            lengths,
            average,
        }
    }

    /// The indexes of the best `limit` documents, best first; ties go to the earlier document.
    fn search(&self, query: &str, limit: usize) -> Vec<usize> {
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
        order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
        order.truncate(limit);
        order
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scores_match_a_hand_calculation() {
        let relevant = BTreeMap::from([("d1", 2), ("d3", 1), ("d4", 0)]);
        let scores = score(&["d2", "d1", "d3", "d4"], &relevant);
        // DCG = 2 / log2(3) + 1 / log2(4); IDCG = 2 / log2(2) + 1 / log2(3).
        let dcg = 2.0 / 3f64.log2() + 0.5;
        let idcg = 2.0 + 1.0 / 3f64.log2();
        assert!((scores.ndcg - dcg / idcg).abs() < 1e-12);
        assert!((scores.ndcg - 0.669_67).abs() < 1e-5);
        assert_eq!(scores.recall, 1.0);
        assert_eq!(scores.mrr, 0.5);

        let none = score(&["d2"], &relevant);
        assert_eq!((none.ndcg, none.recall, none.mrr), (0.0, 0.0, 0.0));
        // Only the first 10 count.
        let ranking: Vec<String> = (0..10).map(|i| format!("x{i}")).collect();
        let mut late: Vec<&str> = ranking.iter().map(String::as_str).collect();
        late.push("d1");
        assert_eq!(score(&late, &relevant).recall, 0.0);
    }
}
