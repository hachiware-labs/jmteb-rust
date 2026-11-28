//! Retrieval scores as MTEB computes them: pytrec_eval (trec_eval) for nDCG, MAP, recall and
//! precision, and MTEB's own MRR.
//!
//! A document is relevant when its qrel score is above 0. The gain of nDCG is the score itself,
//! not 2^score − 1. The names of the scores are those of MTEB, such as `ndcg_at_10`.

use std::collections::{BTreeMap, HashSet};

/// The cut-offs of the scores: those of MTEB up to 100.
pub const K_VALUES: [usize; 6] = [1, 3, 5, 10, 20, 100];

/// The main score of every retrieval task.
pub const MAIN_SCORE: &str = "ndcg_at_10";

/// Scores by name, such as `ndcg_at_10`.
pub type Scores = BTreeMap<String, f64>;

/// The first occurrence of each id, in order: a ranking of documents from a ranking of chunks.
pub fn dedupe<'a>(ids: impl IntoIterator<Item = &'a str>) -> Vec<&'a str> {
    let mut seen = HashSet::new();
    ids.into_iter().filter(|id| seen.insert(*id)).collect()
}

/// The scores of one query.
///
/// - `ranking`: distinct document ids, best first.
/// - `relevance`: the qrels of the query, document id to score.
/// - `k_values`: the cut-offs, such as [`K_VALUES`].
///
/// ```
/// use std::collections::BTreeMap;
/// use jmteb_rust::metrics;
///
/// let relevance = BTreeMap::from([("d1", 1)]);
/// let scores = metrics::score_query(&["d2", "d1"], &relevance, &[10]);
/// assert_eq!(scores["mrr_at_10"], 0.5);
/// assert_eq!(scores["recall_at_10"], 1.0);
/// ```
pub fn score_query(
    ranking: &[&str],
    relevance: &BTreeMap<&str, i64>,
    k_values: &[usize],
) -> Scores {
    let gain = |id: &str| relevance.get(id).copied().unwrap_or(0).max(0) as f64;
    let relevant = relevance.values().filter(|&&score| score > 0).count();
    let mut ideal: Vec<f64> = relevance
        .values()
        .map(|&score| score.max(0) as f64)
        .collect();
    ideal.sort_by(|a, b| b.total_cmp(a));
    let discount = |rank: usize| 1.0 / ((rank + 1) as f64).log2();
    let mut scores = Scores::new();
    for &k in k_values {
        let top = &ranking[..ranking.len().min(k)];
        let dcg: f64 = top
            .iter()
            .enumerate()
            .map(|(index, id)| gain(id) * discount(index + 1))
            .sum();
        let idcg: f64 = ideal
            .iter()
            .take(k)
            .enumerate()
            .map(|(index, gain)| gain * discount(index + 1))
            .sum();
        let mut found = 0;
        let mut precision_sum = 0.0;
        let mut first = None;
        for (index, id) in top.iter().enumerate() {
            if gain(id) > 0.0 {
                found += 1;
                precision_sum += found as f64 / (index + 1) as f64;
                first.get_or_insert(index + 1);
            }
        }
        let share = |value: f64| {
            if relevant > 0 {
                value / relevant as f64
            } else {
                0.0
            }
        };
        scores.insert(
            format!("ndcg_at_{k}"),
            if idcg > 0.0 { dcg / idcg } else { 0.0 },
        );
        scores.insert(format!("map_at_{k}"), share(precision_sum));
        scores.insert(format!("recall_at_{k}"), share(found as f64));
        scores.insert(format!("precision_at_{k}"), found as f64 / k as f64);
        scores.insert(
            format!("mrr_at_{k}"),
            first.map_or(0.0, |rank| 1.0 / rank as f64),
        );
    }
    scores
}

/// The mean of each score over the queries.
pub fn mean<'a>(queries: impl IntoIterator<Item = &'a Scores>) -> Scores {
    let mut sums = Scores::new();
    let mut count = 0usize;
    for scores in queries {
        count += 1;
        for (name, value) in scores {
            *sums.entry(name.clone()).or_default() += value;
        }
    }
    for value in sums.values_mut() {
        *value /= count.max(1) as f64;
    }
    sums
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64) {
        assert!((a - b).abs() < 1e-12, "{a} != {b}");
    }

    #[test]
    fn matches_a_hand_calculation() {
        // d1 (2) at rank 2, d3 (1) at rank 3; d5 (1) is never found.
        let relevance = BTreeMap::from([("d1", 2), ("d3", 1), ("d4", 0), ("d5", 1)]);
        let s = score_query(&["d2", "d1", "d3", "d4"], &relevance, &[1, 3, 10]);
        let l = |rank: f64| 1.0 / (rank + 1.0).log2();
        let dcg3 = 2.0 * l(2.0) + l(3.0);
        let idcg3 = 2.0 * l(1.0) + l(2.0) + l(3.0);
        close(s["ndcg_at_3"], dcg3 / idcg3);
        close(s["ndcg_at_10"], dcg3 / idcg3);
        close(s["ndcg_at_1"], 0.0);
        // AP: (1/2 + 2/3) over 3 relevant documents.
        close(s["map_at_3"], (0.5 + 2.0 / 3.0) / 3.0);
        close(s["recall_at_3"], 2.0 / 3.0);
        close(s["recall_at_1"], 0.0);
        close(s["precision_at_3"], 2.0 / 3.0);
        // Precision divides by k even when fewer documents were returned.
        close(s["precision_at_10"], 0.2);
        close(s["mrr_at_3"], 0.5);
        close(s["mrr_at_1"], 0.0);
    }

    #[test]
    fn handles_empty_rankings_and_ideal_order() {
        let relevance = BTreeMap::from([("d1", 1)]);
        let empty = score_query(&[], &relevance, &[10]);
        assert!(empty.values().all(|value| *value == 0.0));
        let perfect = score_query(&["d1"], &relevance, &[10]);
        close(perfect["ndcg_at_10"], 1.0);
        close(perfect["map_at_10"], 1.0);
        close(perfect["mrr_at_10"], 1.0);
        // Only the first k count.
        let late: Vec<String> = (0..10).map(|i| format!("x{i}")).collect();
        let mut ranking: Vec<&str> = late.iter().map(String::as_str).collect();
        ranking.push("d1");
        close(
            score_query(&ranking, &relevance, &[10])["recall_at_10"],
            0.0,
        );
    }

    #[test]
    fn dedupes_and_averages() {
        assert_eq!(dedupe(["a", "b", "a", "c", "b"]), ["a", "b", "c"]);
        let a = Scores::from([("ndcg_at_10".to_owned(), 1.0)]);
        let b = Scores::from([("ndcg_at_10".to_owned(), 0.5)]);
        close(mean([&a, &b])["ndcg_at_10"], 0.75);
        assert!(mean([]).is_empty());
    }
}
