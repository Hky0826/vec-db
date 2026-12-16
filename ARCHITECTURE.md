# `vec-db` Architecture

## System Overview

```mermaid
flowchart TB
    Client["Client / HTTP REST / Rust API"] --> Engine["VectorDB (RwLock Engine)"]
    Engine --> WAL["Append-Only WAL (IEEE CRC32 Frames)"]
    Engine --> HNSW["HNSW Graph Index (Algorithm 4 Heuristic)"]
    Engine --> SQ8["SQ8 & Binary Quantizers"]
    Engine --> BM25["Okapi BM25 Inverted Index"]
    Engine --> Meta["Metadata Store & Predicate Evaluator"]

    HNSW --> RRF["Reciprocal Rank Fusion (RRF)"]
    BM25 --> RRF
    RRF --> Results["Ranked SearchResult"]

    Snapshot["Atomic Binary Snapshot (.tmp -> snapshot.bin)"] <--> Engine
```

## Core Design Decisions & Trade-offs

1. **Zero-Dependency Pure Rust Core:** Every index structure (HNSW, BM25, SQ8, Binary Quantizer, CRC32, binary WAL/snapshot codec, RFC 8259 JSON parser, and HTTP/1.1 server) uses only the Rust standard library, eliminating external supply-chain drift and enabling instant compilation.
2. **Algorithm 4 Diversity-Aware HNSW Pruning:** Rather than naive nearest-K neighbor selection, `HnswIndex::select_neighbors_heuristic` preserves long-range shortcut edges across dense clusters, improving recall under high-dimensional queries.
3. **Predicate Filtering During Traversal + Adaptive `ef`:** Metadata filters are evaluated directly against candidate IDs during top-layer-zero extraction with a `4x` `ef_search` expansion budget so selective filters still return `k` matching items without post-filter starvation.
4. **Two-Stage SQ8 Coarse-to-Fine Reranking:** Per-dimension affine quantization compresses `f32` vectors `4x` (`u8`) for fast asymmetric distance scanning, followed by exact `f32` reranking over the `oversample * k` shortlist.
5. **Crash-Safe WAL + Atomic Snapshots:** Every mutation is framed with `[length: u32][crc32: u32][payload]` and `sync_data()`. On startup, `snapshot.bin` is loaded first and `wal.log` is replayed frame-by-frame; torn or corrupted tail bytes from a simulated power loss are cleanly truncated without failing startup.
