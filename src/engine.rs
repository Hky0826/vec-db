//! High-level VectorDB engine unifying HNSW, SQ8 quantization, BM25, RRF fusion, and WAL persistence.

use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::RwLock;

use crate::bm25::Bm25Index;
use crate::distance::{distance, distance_to_score, Metric};
use crate::hnsw::{HnswConfig, HnswIndex};
use crate::hybrid::reciprocal_rank_fusion;
use crate::metadata::{Filter, Metadata};
use crate::quantization::ScalarQuantizer;
use crate::storage::{
    load_snapshot, replay_wal, save_snapshot, SnapshotData, WalRecord, WalWriter,
};

#[derive(Debug, Clone)]
pub struct SearchResult {
    pub id: String,
    pub score: f32,
    pub distance: Option<f32>,
    pub text: Option<String>,
    pub metadata: Metadata,
}

#[derive(Debug, Clone)]
pub struct DbStats {
    pub active_vectors: usize,
    pub total_nodes_including_tombstones: usize,
    pub bm25_docs: usize,
    pub quantized_vectors: usize,
    pub dim: usize,
    pub metric: Metric,
    pub max_level: usize,
    pub recovered_wal_records: usize,
    pub truncated_corrupt_tail_bytes: usize,
}

struct DbInner {
    index: HnswIndex,
    bm25: Bm25Index,
    metadata: BTreeMap<String, Metadata>,
    texts: BTreeMap<String, String>,
    quantizer: Option<ScalarQuantizer>,
    sq8_codes: HashMap<String, Vec<u8>>,
    wal: Option<WalWriter>,
    data_dir: Option<PathBuf>,
    recovered_wal_records: usize,
    truncated_corrupt_tail_bytes: usize,
}

pub struct VectorDB {
    inner: RwLock<DbInner>,
}

impl VectorDB {
    pub fn in_memory(config: HnswConfig) -> Self {
        Self {
            inner: RwLock::new(DbInner {
                index: HnswIndex::new(config),
                bm25: Bm25Index::default(),
                metadata: BTreeMap::new(),
                texts: BTreeMap::new(),
                quantizer: None,
                sq8_codes: HashMap::new(),
                wal: None,
                data_dir: None,
                recovered_wal_records: 0,
                truncated_corrupt_tail_bytes: 0,
            }),
        }
    }

    /// Opens or recovers a disk-backed database from snapshot.bin + wal.log.
    pub fn open(dir: &Path, config: HnswConfig) -> Result<Self, String> {
        let snap_path = dir.join("snapshot.bin");
        let wal_path = dir.join("wal.log");

        let (mut index, mut texts, mut metadata) = if snap_path.exists() {
            let snap = load_snapshot(&snap_path).map_err(|e| format!("snapshot load: {e}"))?;
            (snap.index, snap.texts, snap.metadata)
        } else {
            (HnswIndex::new(config), BTreeMap::new(), BTreeMap::new())
        };

        let mut bm25 = Bm25Index::default();
        for (id, txt) in &texts {
            bm25.upsert(id, txt);
        }

        let (wal_records, truncated_bytes) =
            replay_wal(&wal_path).map_err(|e| format!("wal replay: {e}"))?;
        let recovered_wal_records = wal_records.len();

        for rec in wal_records {
            match rec {
                WalRecord::Upsert {
                    id,
                    vector,
                    text,
                    metadata: meta,
                } => {
                    index.insert(id.clone(), vector)?;
                    if let Some(t) = text {
                        bm25.upsert(&id, &t);
                        texts.insert(id.clone(), t);
                    }
                    metadata.insert(id, meta);
                }
                WalRecord::Delete { id } => {
                    index.delete_by_id(&id);
                    bm25.remove(&id);
                    texts.remove(&id);
                    metadata.remove(&id);
                }
            }
        }

        let wal = WalWriter::open(&wal_path).map_err(|e| format!("wal open: {e}"))?;
        let mut inner = DbInner {
            index,
            bm25,
            metadata,
            texts,
            quantizer: None,
            sq8_codes: HashMap::new(),
            wal: Some(wal),
            data_dir: Some(dir.to_path_buf()),
            recovered_wal_records,
            truncated_corrupt_tail_bytes: truncated_bytes,
        };
        Self::recalibrate_sq8_locked(&mut inner);
        Ok(Self {
            inner: RwLock::new(inner),
        })
    }

    pub fn upsert(
        &self,
        id: impl Into<String>,
        vector: Vec<f32>,
        text: Option<String>,
        metadata: Metadata,
    ) -> Result<(), String> {
        let id = id.into();
        let mut inner = self.inner.write().map_err(|_| "lock poisoned".to_string())?;
        if vector.len() != inner.index.config.dim {
            return Err(format!(
                "expected dimension {}, got {}",
                inner.index.config.dim,
                vector.len()
            ));
        }

        if let Some(wal) = inner.wal.as_mut() {
            wal.append(&WalRecord::Upsert {
                id: id.clone(),
                vector: vector.clone(),
                text: text.clone(),
                metadata: metadata.clone(),
            })
            .map_err(|e| format!("wal append failed: {e}"))?;
        }

        inner.index.insert(id.clone(), vector.clone())?;
        if let Some(t) = text {
            inner.bm25.upsert(&id, &t);
            inner.texts.insert(id.clone(), t);
        }
        inner.metadata.insert(id.clone(), metadata);
        if let Some(code) = inner.quantizer.as_ref().map(|q| q.encode(&vector)) {
            inner.sq8_codes.insert(id, code);
        }
        Ok(())
    }

    pub fn delete(&self, id: &str) -> Result<bool, String> {
        let mut inner = self.inner.write().map_err(|_| "lock poisoned".to_string())?;
        if let Some(wal) = inner.wal.as_mut() {
            wal.append(&WalRecord::Delete { id: id.to_string() })
                .map_err(|e| format!("wal append failed: {e}"))?;
        }
        let deleted = inner.index.delete_by_id(id);
        inner.bm25.remove(id);
        inner.texts.remove(id);
        inner.metadata.remove(id);
        inner.sq8_codes.remove(id);
        Ok(deleted)
    }

    /// Calibrates Int8 Scalar Quantization across all active vectors.
    pub fn build_sq8_quantizer(&self) -> Result<usize, String> {
        let mut inner = self.inner.write().map_err(|_| "lock poisoned".to_string())?;
        Ok(Self::recalibrate_sq8_locked(&mut inner))
    }

    fn recalibrate_sq8_locked(inner: &mut DbInner) -> usize {
        let active: Vec<(String, Vec<f32>)> = inner
            .index
            .nodes
            .iter()
            .filter(|n| !n.deleted)
            .map(|n| (n.id.clone(), n.vector.clone()))
            .collect();
        if active.is_empty() {
            return 0;
        }
        let vecs: Vec<Vec<f32>> = active.iter().map(|(_, v)| v.clone()).collect();
        let quantizer = ScalarQuantizer::fit(&vecs, inner.index.config.dim);
        let mut codes = HashMap::with_capacity(active.len());
        for (id, v) in active {
            codes.insert(id, quantizer.encode(&v));
        }
        let count = codes.len();
        inner.quantizer = Some(quantizer);
        inner.sq8_codes = codes;
        count
    }

    pub fn search_vector(
        &self,
        query: &[f32],
        k: usize,
        ef_search: usize,
        filter: Option<&Filter>,
    ) -> Result<Vec<SearchResult>, String> {
        let inner = self.inner.read().map_err(|_| "lock poisoned".to_string())?;
        let metric = inner.index.config.metric;
        let hits = inner
            .index
            .search(query, k, ef_search, filter, &inner.metadata)?;
        Ok(hits
            .into_iter()
            .map(|(id, dist)| SearchResult {
                score: distance_to_score(metric, dist),
                distance: Some(dist),
                text: inner.texts.get(&id).cloned(),
                metadata: inner.metadata.get(&id).cloned().unwrap_or_default(),
                id,
            })
            .collect())
    }

    /// Two-stage quantized search: coarse SQ8 candidate scan -> exact f32 rerank.
    pub fn search_sq8_rerank(
        &self,
        query: &[f32],
        k: usize,
        oversample: usize,
        filter: Option<&Filter>,
    ) -> Result<Vec<SearchResult>, String> {
        let inner = self.inner.read().map_err(|_| "lock poisoned".to_string())?;
        let Some(quantizer) = inner.quantizer.as_ref() else {
            return Err("SQ8 quantizer not calibrated; call build_sq8_quantizer()".to_string());
        };
        if query.len() != inner.index.config.dim {
            return Err("query dimension mismatch".to_string());
        }
        let metric = inner.index.config.metric;

        let mut coarse: Vec<(String, f32)> = inner
            .sq8_codes
            .iter()
            .filter(|(id, _)| match filter {
                Some(pred) => inner.metadata.get(*id).is_some_and(|m| pred.matches(m)),
                None => true,
            })
            .map(|(id, code)| {
                (
                    id.clone(),
                    quantizer.asymmetric_distance(metric, query, code),
                )
            })
            .collect();
        coarse.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(Ordering::Equal));
        coarse.truncate((k * oversample.max(1)).max(k));

        // Exact rerank over coarse shortlist
        let exact_lookup: HashMap<&str, &[f32]> = inner
            .index
            .nodes
            .iter()
            .filter(|n| !n.deleted)
            .map(|n| (n.id.as_str(), n.vector.as_slice()))
            .collect();

        let mut exact: Vec<(String, f32)> = coarse
            .into_iter()
            .filter_map(|(id, _)| {
                exact_lookup
                    .get(id.as_str())
                    .map(|v| (id, distance(metric, v, query)))
            })
            .collect();
        exact.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(Ordering::Equal));
        exact.truncate(k);

        Ok(exact
            .into_iter()
            .map(|(id, dist)| SearchResult {
                score: distance_to_score(metric, dist),
                distance: Some(dist),
                text: inner.texts.get(&id).cloned(),
                metadata: inner.metadata.get(&id).cloned().unwrap_or_default(),
                id,
            })
            .collect())
    }

    pub fn search_bm25(
        &self,
        query_text: &str,
        k: usize,
        filter: Option<&Filter>,
    ) -> Result<Vec<SearchResult>, String> {
        let inner = self.inner.read().map_err(|_| "lock poisoned".to_string())?;
        let candidate_k = if filter.is_some() { k * 6 } else { k };
        let hits = inner.bm25.search(query_text, candidate_k);
        let mut out = Vec::with_capacity(k);
        for (id, score) in hits {
            if let Some(pred) = filter {
                if !inner.metadata.get(&id).is_some_and(|m| pred.matches(m)) {
                    continue;
                }
            }
            out.push(SearchResult {
                score,
                distance: None,
                text: inner.texts.get(&id).cloned(),
                metadata: inner.metadata.get(&id).cloned().unwrap_or_default(),
                id,
            });
            if out.len() >= k {
                break;
            }
        }
        Ok(out)
    }

    /// Hybrid retrieval fusing dense HNSW + sparse BM25 using Reciprocal Rank Fusion (RRF).
    pub fn search_hybrid(
        &self,
        query_vec: &[f32],
        query_text: &str,
        k: usize,
        ef_search: usize,
        dense_weight: f32,
        sparse_weight: f32,
        filter: Option<&Filter>,
    ) -> Result<Vec<SearchResult>, String> {
        let inner = self.inner.read().map_err(|_| "lock poisoned".to_string())?;
        let fetch_k = (k * 3).max(20);
        let dense = inner
            .index
            .search(query_vec, fetch_k, ef_search, filter, &inner.metadata)?;
        let sparse_raw = inner.bm25.search(query_text, fetch_k * 2);
        let sparse: Vec<(String, f32)> = sparse_raw
            .into_iter()
            .filter(|(id, _)| match filter {
                Some(pred) => inner.metadata.get(id).is_some_and(|m| pred.matches(m)),
                None => true,
            })
            .take(fetch_k)
            .collect();

        let fused =
            reciprocal_rank_fusion(&dense, &sparse, 60.0, dense_weight, sparse_weight, k);
        Ok(fused
            .into_iter()
            .map(|hit| SearchResult {
                score: hit.rrf_score,
                distance: None,
                text: inner.texts.get(&hit.id).cloned(),
                metadata: inner.metadata.get(&hit.id).cloned().unwrap_or_default(),
                id: hit.id,
            })
            .collect())
    }

    pub fn brute_force_search(
        &self,
        query: &[f32],
        k: usize,
        filter: Option<&Filter>,
    ) -> Result<Vec<SearchResult>, String> {
        let inner = self.inner.read().map_err(|_| "lock poisoned".to_string())?;
        let metric = inner.index.config.metric;
        let hits = inner
            .index
            .brute_force_search(query, k, filter, &inner.metadata)?;
        Ok(hits
            .into_iter()
            .map(|(id, dist)| SearchResult {
                score: distance_to_score(metric, dist),
                distance: Some(dist),
                text: inner.texts.get(&id).cloned(),
                metadata: inner.metadata.get(&id).cloned().unwrap_or_default(),
                id,
            })
            .collect())
    }

    /// Writes an atomic snapshot and truncates the WAL (compaction).
    pub fn snapshot(&self) -> Result<(), String> {
        let mut inner = self.inner.write().map_err(|_| "lock poisoned".to_string())?;
        let Some(dir) = inner.data_dir.clone() else {
            return Err("in-memory database has no data_dir".to_string());
        };
        let snap_path = dir.join("snapshot.bin");
        let data = SnapshotData {
            index: inner.index.clone(),
            texts: inner.texts.clone(),
            metadata: inner.metadata.clone(),
        };
        save_snapshot(&snap_path, &data).map_err(|e| format!("snapshot failed: {e}"))?;
        if let Some(wal) = inner.wal.as_mut() {
            wal.reset().map_err(|e| format!("wal reset failed: {e}"))?;
        }
        Ok(())
    }

    pub fn stats(&self) -> Result<DbStats, String> {
        let inner = self.inner.read().map_err(|_| "lock poisoned".to_string())?;
        Ok(DbStats {
            active_vectors: inner.index.active_count(),
            total_nodes_including_tombstones: inner.index.nodes.len(),
            bm25_docs: inner.bm25.docs.len(),
            quantized_vectors: inner.sq8_codes.len(),
            dim: inner.index.config.dim,
            metric: inner.index.config.metric,
            max_level: inner.index.max_level,
            recovered_wal_records: inner.recovered_wal_records,
            truncated_corrupt_tail_bytes: inner.truncated_corrupt_tail_bytes,
        })
    }
}
