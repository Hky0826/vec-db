//! Concurrent HTTP/1.1 JSON REST server built directly on std::net::TcpListener.

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::Arc;
use std::thread;

use crate::engine::{SearchResult, VectorDB};
use crate::json::{parse_json, JsonValue};
use crate::metadata::{Filter, Metadata, MetadataValue};

pub fn serve(db: Arc<VectorDB>, addr: &str) -> std::io::Result<()> {
    let listener = TcpListener::bind(addr)?;
    println!("vec-db HTTP server listening on http://{addr}");
    for stream in listener.incoming() {
        match stream {
            Ok(sock) => {
                let db_ref = Arc::clone(&db);
                thread::spawn(move || {
                    let _ = handle_connection(sock, &db_ref);
                });
            }
            Err(e) => eprintln!("accept error: {e}"),
        }
    }
    Ok(())
}

pub fn handle_connection(mut stream: TcpStream, db: &VectorDB) -> std::io::Result<()> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut request_line = String::new();
    if reader.read_line(&mut request_line)? == 0 {
        return Ok(());
    }
    let parts: Vec<&str> = request_line.trim_end().split_whitespace().collect();
    if parts.len() < 2 {
        return write_response(&mut stream, 400, "Bad Request", r#"{"error":"bad request line"}"#);
    }
    let method = parts[0];
    let path = parts[1].split('?').next().unwrap_or(parts[1]);

    let mut content_length = 0usize;
    loop {
        let mut line = String::new();
        reader.read_line(&mut line)?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            if k.eq_ignore_ascii_case("Content-Length") {
                content_length = v.trim().parse().unwrap_or(0);
            }
        }
    }

    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        reader.read_exact(&mut body)?;
    }
    let body_str = String::from_utf8_lossy(&body);

    let (status, reason, resp_json) = dispatch(db, method, path, &body_str);
    write_response(&mut stream, status, reason, &resp_json)
}

pub fn dispatch(db: &VectorDB, method: &str, path: &str, body: &str) -> (u16, &'static str, String) {
    match (method, path) {
        ("GET", "/health") => (200, "OK", r#"{"status":"ok"}"#.to_string()),
        ("GET", "/stats") => match db.stats() {
            Ok(s) => {
                let mut m = BTreeMap::new();
                m.insert("active_vectors".into(), JsonValue::Number(s.active_vectors as f64));
                m.insert(
                    "total_nodes".into(),
                    JsonValue::Number(s.total_nodes_including_tombstones as f64),
                );
                m.insert("bm25_docs".into(), JsonValue::Number(s.bm25_docs as f64));
                m.insert(
                    "quantized_vectors".into(),
                    JsonValue::Number(s.quantized_vectors as f64),
                );
                m.insert("dim".into(), JsonValue::Number(s.dim as f64));
                m.insert("max_level".into(), JsonValue::Number(s.max_level as f64));
                m.insert(
                    "recovered_wal_records".into(),
                    JsonValue::Number(s.recovered_wal_records as f64),
                );
                (200, "OK", JsonValue::Object(m).to_json_string())
            }
            Err(e) => err_json(500, &e),
        },
        ("POST", "/upsert") => handle_upsert(db, body),
        ("POST", "/search") => handle_search(db, body),
        ("POST", "/delete") => handle_delete(db, body),
        ("POST", "/snapshot") => match db.snapshot() {
            Ok(()) => (200, "OK", r#"{"snapshot":"ok"}"#.to_string()),
            Err(e) => err_json(400, &e),
        },
        _ => err_json(404, "route not found"),
    }
}

fn handle_upsert(db: &VectorDB, body: &str) -> (u16, &'static str, String) {
    let Ok(JsonValue::Object(obj)) = parse_json(body) else {
        return err_json(400, "expected JSON object");
    };
    let Some(id) = obj.get("id").and_then(|v| v.as_str()).map(str::to_string) else {
        return err_json(400, "missing string 'id'");
    };
    let Some(vec_arr) = obj.get("vector").and_then(|v| v.as_array()) else {
        return err_json(400, "missing array 'vector'");
    };
    let mut vector = Vec::with_capacity(vec_arr.len());
    for item in vec_arr {
        let Some(n) = item.as_f64() else {
            return err_json(400, "vector elements must be numbers");
        };
        vector.push(n as f32);
    }
    let text = obj.get("text").and_then(|v| v.as_str()).map(str::to_string);
    let metadata = obj
        .get("metadata")
        .and_then(|v| v.as_object())
        .map(json_to_metadata)
        .unwrap_or_default();

    match db.upsert(id, vector, text, metadata) {
        Ok(()) => (200, "OK", r#"{"upserted":true}"#.to_string()),
        Err(e) => err_json(400, &e),
    }
}

fn handle_delete(db: &VectorDB, body: &str) -> (u16, &'static str, String) {
    let Ok(JsonValue::Object(obj)) = parse_json(body) else {
        return err_json(400, "expected JSON object");
    };
    let Some(id) = obj.get("id").and_then(|v| v.as_str()) else {
        return err_json(400, "missing string 'id'");
    };
    match db.delete(id) {
        Ok(deleted) => (200, "OK", format!(r#"{{"deleted":{deleted}}}"#)),
        Err(e) => err_json(400, &e),
    }
}

fn handle_search(db: &VectorDB, body: &str) -> (u16, &'static str, String) {
    let Ok(JsonValue::Object(obj)) = parse_json(body) else {
        return err_json(400, "expected JSON object");
    };
    let k = obj.get("k").and_then(|v| v.as_f64()).unwrap_or(10.0) as usize;
    let ef = obj.get("ef_search").and_then(|v| v.as_f64()).unwrap_or(64.0) as usize;
    let mode = obj.get("mode").and_then(|v| v.as_str()).unwrap_or("vector");
    let filter = obj.get("filter").and_then(parse_filter);

    let vec_opt: Option<Vec<f32>> = obj.get("vector").and_then(|v| v.as_array()).map(|arr| {
        arr.iter()
            .filter_map(|x| x.as_f64().map(|n| n as f32))
            .collect()
    });
    let text_opt = obj.get("text").and_then(|v| v.as_str());

    let res = match mode {
        "hybrid" => {
            let Some(v) = vec_opt.as_deref() else {
                return err_json(400, "hybrid mode requires 'vector'");
            };
            let txt = text_opt.unwrap_or("");
            db.search_hybrid(v, txt, k, ef, 1.0, 1.0, filter.as_ref())
        }
        "bm25" => {
            let Some(txt) = text_opt else {
                return err_json(400, "bm25 mode requires 'text'");
            };
            db.search_bm25(txt, k, filter.as_ref())
        }
        "sq8" => {
            let Some(v) = vec_opt.as_deref() else {
                return err_json(400, "sq8 mode requires 'vector'");
            };
            db.search_sq8_rerank(v, k, 4, filter.as_ref())
        }
        _ => {
            let Some(v) = vec_opt.as_deref() else {
                return err_json(400, "vector mode requires 'vector'");
            };
            db.search_vector(v, k, ef, filter.as_ref())
        }
    };

    match res {
        Ok(hits) => (200, "OK", hits_to_json(&hits)),
        Err(e) => err_json(400, &e),
    }
}

fn parse_filter(val: &JsonValue) -> Option<Filter> {
    let obj = val.as_object()?;
    if let Some(arr) = obj.get("and").and_then(|v| v.as_array()) {
        return Some(Filter::And(arr.iter().filter_map(parse_filter).collect()));
    }
    if let Some(arr) = obj.get("or").and_then(|v| v.as_array()) {
        return Some(Filter::Or(arr.iter().filter_map(parse_filter).collect()));
    }
    let field = obj.get("field").and_then(|v| v.as_str())?.to_string();
    let op = obj.get("op").and_then(|v| v.as_str()).unwrap_or("eq");
    let raw = obj.get("value")?;
    match op {
        "eq" => json_to_meta_val(raw).map(|mv| Filter::Eq(field, mv)),
        "ne" => json_to_meta_val(raw).map(|mv| Filter::Ne(field, mv)),
        "gt" => raw.as_f64().map(|n| Filter::Gt(field, n)),
        "gte" => raw.as_f64().map(|n| Filter::Gte(field, n)),
        "lt" => raw.as_f64().map(|n| Filter::Lt(field, n)),
        "lte" => raw.as_f64().map(|n| Filter::Lte(field, n)),
        "contains" => raw.as_str().map(|s| Filter::Contains(field, s.to_string())),
        _ => None,
    }
}

fn json_to_metadata(map: &BTreeMap<String, JsonValue>) -> Metadata {
    let mut out = BTreeMap::new();
    for (k, v) in map {
        if let Some(mv) = json_to_meta_val(v) {
            out.insert(k.clone(), mv);
        }
    }
    out
}

fn json_to_meta_val(v: &JsonValue) -> Option<MetadataValue> {
    match v {
        JsonValue::String(s) => Some(MetadataValue::String(s.clone())),
        JsonValue::Bool(b) => Some(MetadataValue::Bool(*b)),
        JsonValue::Number(n) => {
            if n.fract() == 0.0 {
                Some(MetadataValue::Int(*n as i64))
            } else {
                Some(MetadataValue::Float(*n))
            }
        }
        _ => None,
    }
}

fn hits_to_json(hits: &[SearchResult]) -> String {
    let arr: Vec<JsonValue> = hits
        .iter()
        .map(|h| {
            let mut m = BTreeMap::new();
            m.insert("id".into(), JsonValue::String(h.id.clone()));
            m.insert("score".into(), JsonValue::Number(h.score as f64));
            if let Some(d) = h.distance {
                m.insert("distance".into(), JsonValue::Number(d as f64));
            }
            if let Some(t) = &h.text {
                m.insert("text".into(), JsonValue::String(t.clone()));
            }
            JsonValue::Object(m)
        })
        .collect();
    let mut root = BTreeMap::new();
    root.insert("results".into(), JsonValue::Array(arr));
    JsonValue::Object(root).to_json_string()
}

fn err_json(code: u16, msg: &str) -> (u16, &'static str, String) {
    let reason = match code {
        400 => "Bad Request",
        404 => "Not Found",
        _ => "Internal Server Error",
    };
    let mut m = BTreeMap::new();
    m.insert("error".into(), JsonValue::String(msg.to_string()));
    (code, reason, JsonValue::Object(m).to_json_string())
}

fn write_response(stream: &mut TcpStream, code: u16, reason: &str, body: &str) -> std::io::Result<()> {
    let resp = format!(
        "HTTP/1.1 {code} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(resp.as_bytes())?;
    stream.flush()
}
