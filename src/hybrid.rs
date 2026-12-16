//! Hybrid search score fusion: Reciprocal Rank Fusion (RRF) and weighted normalization.

use std::cmp::Ordering;
use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct FusedHit {
    pub id: String,
    pub rrf_score: f32,
    pub dense_rank: Option<usize>,
    pub sparse_rank: Option<usize>,
}

/// Combines ranked lists using Reciprocal Rank Fusion:
/// score(d) = sum_i weight_i / (k_rrf + rank_i(d))
pub fn reciprocal_rank_fusion(
    dense_results: &[(String, f32)],
    sparse_results: &[(String, f32)],
    k_rrf: f32,
    dense_weight: f32,
    sparse_weight: f32,
    top_k: usize,
) -> Vec<FusedHit> {
    let mut table: HashMap<String, FusedHit> = HashMap::new();

    for (idx, (id, _)) in dense_results.iter().enumerate() {
        let rank = idx + 1;
        let contrib = dense_weight / (k_rrf + rank as f32);
        let entry = table.entry(id.clone()).or_insert_with(|| FusedHit {
            id: id.clone(),
            rrf_score: 0.0,
            dense_rank: None,
            sparse_rank: None,
        });
        entry.rrf_score += contrib;
        entry.dense_rank = Some(rank);
    }

    for (idx, (id, _)) in sparse_results.iter().enumerate() {
        let rank = idx + 1;
        let contrib = sparse_weight / (k_rrf + rank as f32);
        let entry = table.entry(id.clone()).or_insert_with(|| FusedHit {
            id: id.clone(),
            rrf_score: 0.0,
            dense_rank: None,
            sparse_rank: None,
        });
        entry.rrf_score += contrib;
        entry.sparse_rank = Some(rank);
    }

    let mut out: Vec<FusedHit> = table.into_values().collect();
    out.sort_by(|a, b| {
        b.rrf_score
            .partial_cmp(&a.rrf_score)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.id.cmp(&b.id))
    });
    out.truncate(top_k);
    out
}
