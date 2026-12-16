use std::collections::{BTreeMap, HashSet};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use vec_db::distance::{normalize_in_place, Metric};
use vec_db::engine::VectorDB;
use vec_db::hnsw::HnswConfig;
use vec_db::metadata::{Filter, MetadataValue};
use vec_db::quantization::BinaryQuantizer;
use vec_db::server::dispatch;

fn temp_dir(name: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let p = std::env::temp_dir().join(format!("vecdb_{name}_{nanos}"));
    let _ = fs::remove_dir_all(&p);
    fs::create_dir_all(&p).unwrap();
    p
}

fn gen_unit_vec(seed: &mut u64, dim: usize) -> Vec<f32> {
    let mut v = Vec::with_capacity(dim);
    for _ in 0..dim {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = (((*seed >> 33) as f32) / (u32::MAX as f32)) * 2.0 - 1.0;
        v.push(u);
    }
    normalize_in_place(&mut v);
    v
}

#[test]
fn hnsw_achieves_high_recall_over_brute_force() {
    let dim = 32;
    let db = VectorDB::in_memory(HnswConfig {
        dim,
        metric: Metric::Cosine,
        m: 16,
        m_max0: 32,
        ef_construction: 128,
        seed: 7,
    });
    let mut seed = 9999u64;
    for i in 0..600 {
        db.upsert(format!("v-{i}"), gen_unit_vec(&mut seed, dim), None, BTreeMap::new())
            .unwrap();
    }

    let mut recall_sum = 0.0;
    let queries = 25;
    for _ in 0..queries {
        let q = gen_unit_vec(&mut seed, dim);
        let exact: HashSet<String> = db
            .brute_force_search(&q, 10, None)
            .unwrap()
            .into_iter()
            .map(|h| h.id)
            .collect();
        let approx: HashSet<String> = db
            .search_vector(&q, 10, 64, None)
            .unwrap()
            .into_iter()
            .map(|h| h.id)
            .collect();
        recall_sum += exact.intersection(&approx).count() as f64 / 10.0;
    }
    let avg_recall = recall_sum / queries as f64;
    assert!(
        avg_recall >= 0.90,
        "expected HNSW Recall@10 >= 0.90, got {avg_recall:.3}"
    );
}

#[test]
fn sq8_quantization_and_binary_quantizer_work() {
    let dim = 64;
    let db = VectorDB::in_memory(HnswConfig {
        dim,
        metric: Metric::L2,
        ..Default::default()
    });
    let mut seed = 12345u64;
    for i in 0..200 {
        db.upsert(format!("item-{i}"), gen_unit_vec(&mut seed, dim), None, BTreeMap::new())
            .unwrap();
    }
    assert_eq!(db.build_sq8_quantizer().unwrap(), 200);

    let q = gen_unit_vec(&mut seed, dim);
    let exact = db.brute_force_search(&q, 5, None).unwrap();
    let sq8 = db.search_sq8_rerank(&q, 5, 6, None).unwrap();
    assert_eq!(sq8.len(), 5);
    let exact_ids: HashSet<_> = exact.iter().map(|r| r.id.clone()).collect();
    let sq8_ids: HashSet<_> = sq8.iter().map(|r| r.id.clone()).collect();
    assert!(
        exact_ids.intersection(&sq8_ids).count() >= 4,
        "SQ8 + rerank should recover >= 4/5 exact neighbors"
    );

    let b1 = BinaryQuantizer::encode(&[1.0, -1.0, 0.5, -0.2]);
    let b2 = BinaryQuantizer::encode(&[1.0, 1.0, 0.5, -0.2]);
    assert_eq!(BinaryQuantizer::hamming_distance(&b1, &b2), 1);
}

#[test]
fn hybrid_rrf_and_metadata_filters() {
    let db = VectorDB::in_memory(HnswConfig {
        dim: 4,
        metric: Metric::Cosine,
        ..Default::default()
    });

    let mut m1 = BTreeMap::new();
    m1.insert("env".into(), MetadataValue::String("prod".into()));
    m1.insert("latency_ms".into(), MetadataValue::Int(12));
    db.upsert(
        "d1",
        vec![0.9, 0.1, 0.0, 0.0],
        Some("distributed raft consensus wal recovery".into()),
        m1,
    )
    .unwrap();

    let mut m2 = BTreeMap::new();
    m2.insert("env".into(), MetadataValue::String("staging".into()));
    m2.insert("latency_ms".into(), MetadataValue::Int(40));
    db.upsert(
        "d2",
        vec![0.95, 0.05, 0.0, 0.0],
        Some("distributed raft consensus wal recovery".into()),
        m2,
    )
    .unwrap();

    let mut m3 = BTreeMap::new();
    m3.insert("env".into(), MetadataValue::String("prod".into()));
    m3.insert("latency_ms".into(), MetadataValue::Int(8));
    db.upsert(
        "d3",
        vec![0.5, 0.5, 0.0, 0.0],
        Some("hybrid bm25 search ranking with wal".into()),
        m3,
    )
    .unwrap();

    let filter = Filter::And(vec![
        Filter::Eq("env".into(), MetadataValue::String("prod".into())),
        Filter::Lt("latency_ms".into(), 20.0),
    ]);
    let hits = db
        .search_hybrid(
            &[0.9, 0.1, 0.0, 0.0],
            "raft consensus wal",
            5,
            32,
            1.0,
            1.0,
            Some(&filter),
        )
        .unwrap();
    assert_eq!(hits.len(), 2);
    assert_eq!(hits[0].id, "d1");
    assert!(hits.iter().all(|h| h.id != "d2"));
}

#[test]
fn wal_snapshot_and_torn_tail_crash_recovery() {
    let dir = temp_dir("crash_recovery");
    let cfg = HnswConfig {
        dim: 3,
        metric: Metric::Cosine,
        ..Default::default()
    };

    {
        let db = VectorDB::open(&dir, cfg.clone()).unwrap();
        db.upsert("a", vec![1.0, 0.0, 0.0], Some("alpha node".into()), BTreeMap::new())
            .unwrap();
        db.upsert("b", vec![0.0, 1.0, 0.0], Some("beta node".into()), BTreeMap::new())
            .unwrap();
        db.snapshot().unwrap();
        // Post-snapshot WAL entries
        db.upsert("c", vec![0.0, 0.0, 1.0], Some("gamma node".into()), BTreeMap::new())
            .unwrap();
        db.delete("b").unwrap();
    }

    // Simulate a torn write / partial crash frame at the end of wal.log
    {
        let mut f = OpenOptions::new().append(true).open(dir.join("wal.log")).unwrap();
        f.write_all(&[0x44, 0x00, 0x00, 0x00, 0xDE, 0xAD, 0xBE, 0xEF, 0x01, 0x02])
            .unwrap();
    }

    let recovered = VectorDB::open(&dir, cfg).unwrap();
    let stats = recovered.stats().unwrap();
    assert_eq!(stats.active_vectors, 2); // a and c (b was deleted)
    assert_eq!(stats.recovered_wal_records, 2);
    assert_eq!(stats.truncated_corrupt_tail_bytes, 10);

    let hits = recovered.search_vector(&[0.0, 0.0, 1.0], 2, 16, None).unwrap();
    assert_eq!(hits[0].id, "c");
    assert!(hits.iter().all(|h| h.id != "b"));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn http_dispatch_roundtrip() {
    let db = VectorDB::in_memory(HnswConfig {
        dim: 3,
        metric: Metric::Cosine,
        ..Default::default()
    });
    let (code, _, body) = dispatch(&db, "GET", "/health", "");
    assert_eq!(code, 200);
    assert!(body.contains("ok"));

    let (code, _, _) = dispatch(
        &db,
        "POST",
        "/upsert",
        r#"{"id":"x1","vector":[1.0,0.0,0.0],"text":"hnsw rust vector engine","metadata":{"tier":"gold"}}"#,
    );
    assert_eq!(code, 200);

    let (code, _, search_body) = dispatch(
        &db,
        "POST",
        "/search",
        r#"{"mode":"hybrid","vector":[1.0,0.0,0.0],"text":"rust vector","k":5,"filter":{"field":"tier","op":"eq","value":"gold"}}"#,
    );
    assert_eq!(code, 200);
    assert!(search_body.contains("x1"));
}
