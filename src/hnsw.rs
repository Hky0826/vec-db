//! Hierarchical Navigable Small World (HNSW) approximate nearest neighbor index.
//! Implements Malkov & Yashunin (2018) with Algorithm 4 diversity-aware neighbor selection,
//! soft deletion tombstones, and predicate-aware graph traversal.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap, HashSet};

use crate::distance::{distance, Metric};
use crate::metadata::{Filter, Metadata};

#[derive(Debug, Clone)]
pub struct HnswConfig {
    pub dim: usize,
    pub metric: Metric,
    pub m: usize,
    pub m_max0: usize,
    pub ef_construction: usize,
    pub seed: u64,
}

impl Default for HnswConfig {
    fn default() -> Self {
        Self {
            dim: 128,
            metric: Metric::Cosine,
            m: 16,
            m_max0: 32,
            ef_construction: 128,
            seed: 0x5EED_CAFE_BABE_0001,
        }
    }
}

#[derive(Debug, Clone)]
pub struct HnswNode {
    pub id: String,
    pub vector: Vec<f32>,
    pub neighbors: Vec<Vec<usize>>, // neighbors[layer] -> internal node indices
    pub deleted: bool,
}

#[derive(Debug, Clone, Copy)]
struct Candidate {
    dist: f32,
    idx: usize,
}

impl PartialEq for Candidate {
    fn eq(&self, other: &Self) -> bool {
        self.dist.to_bits() == other.dist.to_bits() && self.idx == other.idx
    }
}
impl Eq for Candidate {}

// Max-heap ordering (largest distance on top)
impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.dist
            .partial_cmp(&other.dist)
            .unwrap_or(Ordering::Equal)
            .then_with(|| self.idx.cmp(&other.idx))
    }
}
impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

// Min-heap wrapper (smallest distance on top)
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
struct RevCandidate(Candidate);

impl Ord for RevCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        other.0.cmp(&self.0)
    }
}
impl PartialOrd for RevCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Debug, Clone)]
pub struct HnswIndex {
    pub config: HnswConfig,
    pub nodes: Vec<HnswNode>,
    pub entry_point: Option<usize>,
    pub max_level: usize,
    rng_state: u64,
    m_l: f64,
}

impl HnswIndex {
    pub fn new(config: HnswConfig) -> Self {
        let m = config.m.max(2);
        let m_l = 1.0 / (m as f64).ln();
        let seed = if config.seed == 0 { 1 } else { config.seed };
        Self {
            config,
            nodes: Vec::new(),
            entry_point: None,
            max_level: 0,
            rng_state: seed,
            m_l,
        }
    }

    /// Reconstructs an index from deserialized state.
    pub fn from_parts(
        config: HnswConfig,
        nodes: Vec<HnswNode>,
        entry_point: Option<usize>,
        max_level: usize,
        rng_state: u64,
    ) -> Self {
        let m = config.m.max(2);
        let m_l = 1.0 / (m as f64).ln();
        Self {
            config,
            nodes,
            entry_point,
            max_level,
            rng_state: if rng_state == 0 { 1 } else { rng_state },
            m_l,
        }
    }

    pub fn rng_state(&self) -> u64 {
        self.rng_state
    }

    fn next_uniform(&mut self) -> f64 {
        // SplitMix64 deterministic PRNG
        self.rng_state = self.rng_state.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.rng_state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^= z >> 31;
        ((z >> 11) as f64) / ((1u64 << 53) as f64)
    }

    fn sample_level(&mut self) -> usize {
        let u = self.next_uniform().max(1e-12);
        (-u.ln() * self.m_l).floor() as usize
    }

    #[inline]
    fn dist_to_vec(&self, idx: usize, query: &[f32]) -> f32 {
        distance(self.config.metric, &self.nodes[idx].vector, query)
    }

    #[inline]
    fn dist_between(&self, a: usize, b: usize) -> f32 {
        distance(
            self.config.metric,
            &self.nodes[a].vector,
            &self.nodes[b].vector,
        )
    }

    /// Inserts a new vector or updates an existing ID (soft-deletes prior internal node).
    pub fn insert(&mut self, id: String, vector: Vec<f32>) -> Result<usize, String> {
        if vector.len() != self.config.dim {
            return Err(format!(
                "expected dimension {}, got {}",
                self.config.dim,
                vector.len()
            ));
        }
        // Mark any active node with the same external ID as deleted
        for node in &mut self.nodes {
            if !node.deleted && node.id == id {
                node.deleted = true;
            }
        }

        let level = self.sample_level();
        let new_idx = self.nodes.len();
        self.nodes.push(HnswNode {
            id,
            vector,
            neighbors: vec![Vec::new(); level + 1],
            deleted: false,
        });

        let Some(mut curr_ep) = self.entry_point else {
            self.entry_point = Some(new_idx);
            self.max_level = level;
            return Ok(new_idx);
        };

        let mut curr_dist = self.dist_between(new_idx, curr_ep);
        let top_level = self.max_level;

        // Phase 1: Greedy descent from top_level down to level + 1
        if top_level > level {
            for lc in ((level + 1)..=top_level).rev() {
                let (next_ep, next_dist) =
                    self.greedy_search_layer(&self.nodes[new_idx].vector, curr_ep, curr_dist, lc);
                curr_ep = next_ep;
                curr_dist = next_dist;
            }
        }

        // Phase 2: Search & link bi-directionally on layers min(level, top_level)..=0
        let connect_top = level.min(top_level);
        for lc in (0..=connect_top).rev() {
            let candidates = self.search_layer_raw(
                &self.nodes[new_idx].vector,
                curr_ep,
                self.config.ef_construction,
                lc,
            );
            let m_max = if lc == 0 {
                self.config.m_max0
            } else {
                self.config.m
            };
            let selected = self.select_neighbors_heuristic(&candidates, m_max);

            self.nodes[new_idx].neighbors[lc] = selected.clone();

            for &nb in &selected {
                self.nodes[nb].neighbors[lc].push(new_idx);
                if self.nodes[nb].neighbors[lc].len() > m_max {
                    let nb_neighbors = self.nodes[nb].neighbors[lc].clone();
                    let mut nb_cands: Vec<Candidate> = nb_neighbors
                        .into_iter()
                        .map(|other| Candidate {
                            dist: self.dist_between(nb, other),
                            idx: other,
                        })
                        .collect();
                    nb_cands.sort_by(|a, b| a.dist.partial_cmp(&b.dist).unwrap_or(Ordering::Equal));
                    self.nodes[nb].neighbors[lc] =
                        self.select_neighbors_heuristic(&nb_cands, m_max);
                }
            }

            if let Some(best) = candidates.first() {
                curr_ep = best.idx;
            }
        }

        if level > self.max_level {
            self.max_level = level;
            self.entry_point = Some(new_idx);
        }

        Ok(new_idx)
    }

    pub fn delete_by_id(&mut self, id: &str) -> bool {
        let mut found = false;
        for node in &mut self.nodes {
            if !node.deleted && node.id == id {
                node.deleted = true;
                found = true;
            }
        }
        found
    }

    pub fn active_count(&self) -> usize {
        self.nodes.iter().filter(|n| !n.deleted).count()
    }

    fn greedy_search_layer(
        &self,
        query: &[f32],
        mut curr: usize,
        mut curr_dist: f32,
        layer: usize,
    ) -> (usize, f32) {
        loop {
            let mut improved = false;
            for &nb in &self.nodes[curr].neighbors[layer] {
                let d = self.dist_to_vec(nb, query);
                if d < curr_dist {
                    curr = nb;
                    curr_dist = d;
                    improved = true;
                }
            }
            if !improved {
                break;
            }
        }
        (curr, curr_dist)
    }

    fn search_layer_raw(
        &self,
        query: &[f32],
        entry: usize,
        ef: usize,
        layer: usize,
    ) -> Vec<Candidate> {
        let ef = ef.max(1);
        let mut visited = HashSet::with_capacity(ef * 2);
        let mut candidates: BinaryHeap<RevCandidate> = BinaryHeap::new();
        let mut results: BinaryHeap<Candidate> = BinaryHeap::new();

        let entry_dist = self.dist_to_vec(entry, query);
        visited.insert(entry);
        let entry_cand = Candidate {
            dist: entry_dist,
            idx: entry,
        };
        candidates.push(RevCandidate(entry_cand));
        results.push(entry_cand);

        while let Some(RevCandidate(curr)) = candidates.pop() {
            let worst_res = results.peek().map(|c| c.dist).unwrap_or(f32::INFINITY);
            if curr.dist > worst_res && results.len() >= ef {
                break;
            }
            if layer >= self.nodes[curr.idx].neighbors.len() {
                continue;
            }
            for &nb in &self.nodes[curr.idx].neighbors[layer] {
                if !visited.insert(nb) {
                    continue;
                }
                let d = self.dist_to_vec(nb, query);
                let worst = results.peek().map(|c| c.dist).unwrap_or(f32::INFINITY);
                if results.len() < ef || d < worst {
                    let c = Candidate { dist: d, idx: nb };
                    candidates.push(RevCandidate(c));
                    results.push(c);
                    if results.len() > ef {
                        results.pop();
                    }
                }
            }
        }

        let mut sorted = results.into_vec();
        sorted.sort_by(|a, b| a.dist.partial_cmp(&b.dist).unwrap_or(Ordering::Equal));
        sorted
    }

    /// Algorithm 4 (Malkov & Yashunin): selects diverse neighbors to preserve long-range shortcuts.
    fn select_neighbors_heuristic(&self, candidates: &[Candidate], m: usize) -> Vec<usize> {
        let mut selected: Vec<usize> = Vec::with_capacity(m);
        let mut discarded: Vec<Candidate> = Vec::new();

        for &cand in candidates {
            if selected.len() >= m {
                break;
            }
            let closer_to_selected = selected
                .iter()
                .any(|&s| self.dist_between(cand.idx, s) < cand.dist);
            if !closer_to_selected {
                selected.push(cand.idx);
            } else {
                discarded.push(cand);
            }
        }

        // Fill remaining slots from discarded candidates so graph stays well-connected
        for cand in discarded {
            if selected.len() >= m {
                break;
            }
            if !selected.contains(&cand.idx) {
                selected.push(cand.idx);
            }
        }
        selected
    }

    /// Searches the HNSW graph for top-k non-deleted vectors, optionally matching a metadata filter.
    pub fn search(
        &self,
        query: &[f32],
        k: usize,
        ef_search: usize,
        filter: Option<&Filter>,
        metadata: &BTreeMap<String, Metadata>,
    ) -> Result<Vec<(String, f32)>, String> {
        if query.len() != self.config.dim {
            return Err(format!(
                "query dimension {} does not match index dimension {}",
                query.len(),
                self.config.dim
            ));
        }
        if k == 0 {
            return Ok(Vec::new());
        }
        let Some(mut curr_ep) = self.entry_point else {
            return Ok(Vec::new());
        };

        let mut curr_dist = self.dist_to_vec(curr_ep, query);
        for lc in (1..=self.max_level).rev() {
            let (next_ep, next_dist) = self.greedy_search_layer(query, curr_ep, curr_dist, lc);
            curr_ep = next_ep;
            curr_dist = next_dist;
        }

        // Expand search budget when filtering so selective predicates still yield k matches
        let adaptive_ef = if filter.is_some() {
            (ef_search.max(k) * 4).min(self.nodes.len().max(ef_search))
        } else {
            ef_search.max(k)
        };

        let raw = self.search_layer_raw(query, curr_ep, adaptive_ef, 0);
        let mut results: Vec<(String, f32)> = Vec::with_capacity(k);
        for cand in raw {
            let node = &self.nodes[cand.idx];
            if node.deleted {
                continue;
            }
            if let Some(pred) = filter {
                let passes = metadata.get(&node.id).is_some_and(|m| pred.matches(m));
                if !passes {
                    continue;
                }
            }
            results.push((node.id.clone(), cand.dist));
            if results.len() >= k {
                break;
            }
        }
        Ok(results)
    }

    /// Exact linear scan over non-deleted nodes (ground truth for recall@k benchmarks).
    pub fn brute_force_search(
        &self,
        query: &[f32],
        k: usize,
        filter: Option<&Filter>,
        metadata: &BTreeMap<String, Metadata>,
    ) -> Result<Vec<(String, f32)>, String> {
        if query.len() != self.config.dim {
            return Err(format!(
                "query dimension {} does not match index dimension {}",
                query.len(),
                self.config.dim
            ));
        }
        let mut scored: Vec<(String, f32)> = self
            .nodes
            .iter()
            .filter(|n| !n.deleted)
            .filter(|n| match filter {
                Some(pred) => metadata.get(&n.id).is_some_and(|m| pred.matches(m)),
                None => true,
            })
            .map(|n| (n.id.clone(), distance(self.config.metric, &n.vector, query)))
            .collect();
        scored.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(Ordering::Equal));
        scored.truncate(k);
        Ok(scored)
    }
}
