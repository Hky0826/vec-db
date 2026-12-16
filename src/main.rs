use std::collections::{BTreeMap, HashSet};
use std::env;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use vec_db::distance::{normalize_in_place, Metric};
use vec_db::engine::VectorDB;
use vec_db::hnsw::HnswConfig;
use vec_db::metadata::{Filter, MetadataValue};
use vec_db::quantization::BinaryQuantizer;
use vec_db::server;

fn main() {
    let args: Vec<String> = env::args().collect();
    let cmd = args.get(1).map(String::as_str).unwrap_or("bench");

    match cmd {
        "bench" => {
            let n = parse_flag(&args, "--n").unwrap_or(5000);
            let dim = parse_flag(&args, "--dim").unwrap_or(128);
            let queries = parse_flag(&args, "--queries").unwrap_or(100);
            let ef = parse_flag(&args, "--ef").unwrap_or(64);
            run_benchmark(n, dim, queries, ef);
        }
        "demo" => run_hybrid_demo(),
        "serve" => {
            let addr = parse_str_flag(&args, "--addr").unwrap_or_else(|| "127.0.0.1:7878".into());
            let dir = parse_str_flag(&args, "--data").unwrap_or_else(|| "./vecdb_data".into());
            let dim = parse_flag(&args, "--dim").unwrap_or(128);
            let cfg = HnswConfig {
                dim,
                metric: Metric::Cosine,
                ..Default::default()
            };
            let db = Arc::new(
                VectorDB::open(&PathBuf::from(dir), cfg).expect("failed to open vec-db"),
            );
            server::serve(db, &addr).expect("server failed");
        }
        _ => {
            eprintln!("Usage: vecdb [bench|demo|serve] [--n 5000] [--dim 128] [--queries 100] [--ef 64] [--addr 127.0.0.1:7878]");
        }
    }
}

fn parse_flag(args: &[String], name: &str) -> Option<usize> {
    args.windows(2)
        .find(|w| w[0] == name)
        .and_then(|w| w[1].parse::<usize>().ok())
}

fn parse_str_flag(args: &[String], name: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == name).map(|w| w[1].clone())
}

fn gen_vec(seed: &mut u64, dim: usize) -> Vec<f32> {
    let mut v = Vec::with_capacity(dim);
    for _ in 0..dim {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = (((*seed >> 33) as f32) / (u32::MAX as f32)) * 2.0 - 1.0;
        v.push(u);
    }
    normalize_in_place(&mut v);
    v
}

fn run_benchmark(n: usize, dim: usize, n_queries: usize, ef: usize) {
    println!("=== vec-db Benchmark (N={n}, dim={dim}, queries={n_queries}, ef_search={ef}) ===");
    let db = VectorDB::in_memory(HnswConfig {
        dim,
        metric: Metric::Cosine,
        m: 16,
        m_max0: 32,
        ef_construction: 128,
        seed: 42,
    });

    let mut seed = 0x1234_5678_9ABC_DEF0u64;
    let t0 = Instant::now();
    for i in 0..n {
        let v = gen_vec(&mut seed, dim);
        let mut meta = BTreeMap::new();
        meta.insert("shard".into(), MetadataValue::Int((i % 4) as i64));
        db.upsert(format!("doc-{i}"), v, None, meta).unwrap();
    }
    let build_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "Index build: {:.1} ms ({:.0} vectors/sec)",
        build_ms,
        n as f64 / (build_ms / 1000.0)
    );

    let sq_t0 = Instant::now();
    db.build_sq8_quantizer().unwrap();
    println!(
        "SQ8 calibration: {:.1} ms (4.0x compression: {} B -> {} B per vector; BQ: {} B)",
        sq_t0.elapsed().as_secs_f64() * 1000.0,
        dim * 4,
        dim,
        dim.div_ceil(64) * 8
    );

    let queries: Vec<Vec<f32>> = (0..n_queries).map(|_| gen_vec(&mut seed, dim)).collect();
    let k = 10usize;

    let mut ground_truth = Vec::with_capacity(n_queries);
    let bf_t0 = Instant::now();
    for q in &queries {
        let hits = db.brute_force_search(q, k, None).unwrap();
        ground_truth.push(hits.into_iter().map(|h| h.id).collect::<HashSet<_>>());
    }
    let bf_ms = bf_t0.elapsed().as_secs_f64() * 1000.0;

    let mut hnsw_latencies = Vec::with_capacity(n_queries);
    let mut recall_sum = 0.0f64;
    let hnsw_t0 = Instant::now();
    for (qi, q) in queries.iter().enumerate() {
        let qt = Instant::now();
        let hits = db.search_vector(q, k, ef, None).unwrap();
        hnsw_latencies.push(qt.elapsed().as_secs_f64() * 1000.0);
        let found: HashSet<String> = hits.into_iter().map(|h| h.id).collect();
        let overlap = found.intersection(&ground_truth[qi]).count();
        recall_sum += overlap as f64 / k as f64;
    }
    let hnsw_ms = hnsw_t0.elapsed().as_secs_f64() * 1000.0;
    hnsw_latencies.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p50 = hnsw_latencies[n_queries / 2];
    let p99 = hnsw_latencies[((n_queries as f64 * 0.99) as usize).min(n_queries - 1)];

    let mut sq8_recall_sum = 0.0f64;
    let sq8_t0 = Instant::now();
    for (qi, q) in queries.iter().enumerate() {
        let hits = db.search_sq8_rerank(q, k, 5, None).unwrap();
        let found: HashSet<String> = hits.into_iter().map(|h| h.id).collect();
        sq8_recall_sum += found.intersection(&ground_truth[qi]).count() as f64 / k as f64;
    }
    let sq8_ms = sq8_t0.elapsed().as_secs_f64() * 1000.0;

    let sample_bq = BinaryQuantizer::encode(&queries[0]);
    let bq_dist = BinaryQuantizer::hamming_distance(&sample_bq, &sample_bq);
    assert_eq!(bq_dist, 0);

    println!("Brute-force exact: {:.1} ms total ({:.1} QPS)", bf_ms, n_queries as f64 / (bf_ms / 1000.0));
    println!(
        "HNSW (ef={ef}): {:.1} ms total ({:.1} QPS, {:.2}x speedup) | Recall@{k}: {:.2}% | p50: {:.3} ms | p99: {:.3} ms",
        hnsw_ms,
        n_queries as f64 / (hnsw_ms / 1000.0),
        bf_ms / hnsw_ms.max(0.001),
        (recall_sum / n_queries as f64) * 100.0,
        p50,
        p99
    );
    println!(
        "SQ8 + Exact Rerank: {:.1} ms total ({:.1} QPS) | Recall@{k}: {:.2}%",
        sq8_ms,
        n_queries as f64 / (sq8_ms / 1000.0),
        (sq8_recall_sum / n_queries as f64) * 100.0
    );
}

fn run_hybrid_demo() {
    let db = VectorDB::in_memory(HnswConfig {
        dim: 4,
        metric: Metric::Cosine,
        ..Default::default()
    });
    let docs = [
        ("raft", [0.9, 0.1, 0.0, 0.0], "Raft consensus leader election and log replication", "systems"),
        ("hnsw", [0.85, 0.2, 0.1, 0.0], "HNSW hierarchical navigable small world vector search", "ai"),
        ("lsm", [0.1, 0.9, 0.0, 0.0], "LSM tree write ahead log and SSTable compaction", "systems"),
        ("rrf", [0.7, 0.3, 0.4, 0.0], "Hybrid search combining BM25 lexical and vector similarity via RRF", "ai"),
    ];
    for (id, v, text, cat) in docs {
        let mut meta = BTreeMap::new();
        meta.insert("category".into(), MetadataValue::String(cat.into()));
        db.upsert(id, v.to_vec(), Some(text.into()), meta).unwrap();
    }
    let filter = Filter::Eq("category".into(), MetadataValue::String("ai".into()));
    let hits = db
        .search_hybrid(&[0.8, 0.25, 0.2, 0.0], "BM25 vector RRF", 5, 32, 1.0, 1.0, Some(&filter))
        .unwrap();
    println!("Hybrid RRF hits (category=ai):");
    for h in hits {
        println!("  {} -> score={:.4} | {:?}", h.id, h.score, h.text.unwrap_or_default());
    }
}
