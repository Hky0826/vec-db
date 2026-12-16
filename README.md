# vec-db

A zero-dependency, disk-backed **HNSW Vector Database & Hybrid Search Engine** written from scratch in Rust. Designed for AI retrieval workloads requiring low-latency approximate nearest neighbors, memory compression, predicate filtering during graph traversal, and crash-safe persistence.

## Key Engineering Highlights

- **HNSW Graph Index (`src/hnsw.rs`):** Hierarchical Navigable Small World graph implementing Malkov & Yashunin's **Algorithm 4 diversity-aware neighbor heuristic**, deterministic SplitMix64 level sampling, soft-delete tombstones, and adaptive `ef_search` expansion for metadata-filtered traversal.
- **Memory Compression (`src/quantization.rs`):**
  - **Int8 Scalar Quantization (SQ8):** Per-dimension affine calibration reducing vector memory `4.0x` (`512 B -> 128 B` at `dim=128`) with two-stage coarse SQ8 + exact `f32` reranking.
  - **1-Bit Binary Quantization (BQ):** Sign-threshold bitpacking (`32x` compression) with fast `u64` POPCNT Hamming distance.
- **Hybrid Search (`src/bm25.rs`, `src/hybrid.rs`):** Okapi BM25 inverted index fused with dense HNSW retrieval via **Reciprocal Rank Fusion (RRF)**.
- **Crash-Safe Storage (`src/storage.rs`):** Append-only Write-Ahead Log (WAL) with IEEE 802.3 **CRC32** checksums per frame, `sync_data()` durability, atomic snapshot compaction (`.tmp` -> `snapshot.bin`), and graceful recovery when a crash leaves a torn/corrupted WAL tail.
- **HTTP/1.1 JSON REST Server (`src/server.rs`, `src/json.rs`):** Concurrent `TcpListener` server with RFC 8259 JSON parser/serializer and `/health`, `/stats`, `/upsert`, `/search`, `/delete`, `/snapshot` endpoints.

## Measured Benchmark (`cargo run --release -- bench --n 3000 --dim 128 --queries 100 --ef 64`)

| Mode | Throughput (QPS) | Recall@10 | Latency |
| --- | --- | --- | --- |
| Brute-Force Exact Scan | 805.9 QPS | 100.00% | 124.1 ms / 100 queries |
| **HNSW (`ef=64`)** | **1803.9 QPS (2.24x speedup)** | **94.20%** | **p50: 0.537 ms, p99: 0.953 ms** |
| SQ8 (4x compression) + Exact Rerank | 514.9 QPS | 100.00% | 194.2 ms / 100 queries |

## Quickstart

```bash
# Run unit & crash-recovery integration tests
cargo test

# Run release benchmark (HNSW vs brute-force vs SQ8)
cargo run --release -- bench --n 3000 --dim 128 --queries 100 --ef 64

# Run hybrid BM25 + HNSW + metadata filter demo
cargo run --release -- demo

# Start HTTP REST server with WAL persistence
cargo run --release -- serve --addr 127.0.0.1:7878 --data ./vecdb_data --dim 128
```

## HTTP API Examples

```bash
curl -X POST http://127.0.0.1:7878/upsert -d '{
  "id": "doc-1",
  "vector": [0.9, 0.1, 0.0, 0.0],
  "text": "HNSW vector database with WAL recovery",
  "metadata": {"category": "ai", "latency_ms": 12}
}'

curl -X POST http://127.0.0.1:7878/search -d '{
  "mode": "hybrid",
  "vector": [0.9, 0.1, 0.0, 0.0],
  "text": "WAL recovery",
  "k": 5,
  "filter": {"field": "category", "op": "eq", "value": "ai"}
}'
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for the system diagram and trade-off notes.
