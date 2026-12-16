//! Crash-safe binary persistence: IEEE CRC32, Write-Ahead Log (WAL), and atomic snapshots.

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use crate::distance::Metric;
use crate::hnsw::{HnswConfig, HnswIndex, HnswNode};
use crate::metadata::{Metadata, MetadataValue};

const WAL_MAGIC: &[u8; 4] = b"VWAL";
const SNAP_MAGIC: &[u8; 4] = b"VSNP";
const FORMAT_VERSION: u16 = 1;

const OP_UPSERT: u8 = 1;
const OP_DELETE: u8 = 2;

#[derive(Debug, Clone)]
pub enum WalRecord {
    Upsert {
        id: String,
        vector: Vec<f32>,
        text: Option<String>,
        metadata: Metadata,
    },
    Delete {
        id: String,
    },
}

pub struct SnapshotData {
    pub index: HnswIndex,
    pub texts: BTreeMap<String, String>,
    pub metadata: BTreeMap<String, Metadata>,
}

/// Standard IEEE 802.3 CRC32 checksum.
pub fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

pub struct WalWriter {
    path: PathBuf,
    file: BufWriter<File>,
}

impl WalWriter {
    pub fn open(path: &Path) -> std::io::Result<Self> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let exists_and_nonempty = path.exists() && fs::metadata(path)?.len() >= 6;
        let mut file = OpenOptions::new().create(true).append(true).open(path)?;
        if !exists_and_nonempty {
            file.write_all(WAL_MAGIC)?;
            file.write_all(&FORMAT_VERSION.to_le_bytes())?;
            file.flush()?;
        }
        Ok(Self {
            path: path.to_path_buf(),
            file: BufWriter::new(file),
        })
    }

    pub fn append(&mut self, record: &WalRecord) -> std::io::Result<()> {
        let mut payload = Vec::new();
        encode_wal_record(record, &mut payload);
        let len = payload.len() as u32;
        let checksum = crc32(&payload);
        self.file.write_all(&len.to_le_bytes())?;
        self.file.write_all(&checksum.to_le_bytes())?;
        self.file.write_all(&payload)?;
        self.file.flush()?;
        self.file.get_ref().sync_data()?;
        Ok(())
    }

    pub fn reset(&mut self) -> std::io::Result<()> {
        self.file.flush()?;
        let mut file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&self.path)?;
        file.write_all(WAL_MAGIC)?;
        file.write_all(&FORMAT_VERSION.to_le_bytes())?;
        file.flush()?;
        file.sync_data()?;
        self.file = BufWriter::new(
            OpenOptions::new()
                .create(true)
                .append(true)
                .open(&self.path)?,
        );
        Ok(())
    }
}

/// Replays valid WAL frames; stops cleanly if a torn/corrupt tail frame is encountered.
pub fn replay_wal(path: &Path) -> std::io::Result<(Vec<WalRecord>, usize)> {
    if !path.exists() {
        return Ok((Vec::new(), 0));
    }
    let bytes = fs::read(path)?;
    if bytes.len() < 6 {
        return Ok((Vec::new(), 0));
    }
    if &bytes[0..4] != WAL_MAGIC {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "invalid WAL magic header",
        ));
    }
    let version = u16::from_le_bytes([bytes[4], bytes[5]]);
    if version != FORMAT_VERSION {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "unsupported WAL version",
        ));
    }

    let mut pos = 6usize;
    let mut records = Vec::new();
    let mut truncated_bytes = 0usize;

    while pos + 8 <= bytes.len() {
        let len = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        let expected_crc = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap());
        let frame_end = pos + 8 + len;
        if frame_end > bytes.len() {
            truncated_bytes = bytes.len() - pos;
            break;
        }
        let payload = &bytes[pos + 8..frame_end];
        if crc32(payload) != expected_crc {
            truncated_bytes = bytes.len() - pos;
            break;
        }
        match decode_wal_record(payload) {
            Some(rec) => {
                records.push(rec);
                pos = frame_end;
            }
            None => {
                truncated_bytes = bytes.len() - pos;
                break;
            }
        }
    }
    if pos < bytes.len() && truncated_bytes == 0 {
        truncated_bytes = bytes.len() - pos;
    }

    Ok((records, truncated_bytes))
}

pub fn save_snapshot(path: &Path, data: &SnapshotData) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp_path = path.with_extension("bin.tmp");
    let mut body = Vec::new();

    // Index config
    write_u32(&mut body, data.index.config.dim as u32);
    body.push(data.index.config.metric as u8);
    write_u32(&mut body, data.index.config.m as u32);
    write_u32(&mut body, data.index.config.m_max0 as u32);
    write_u32(&mut body, data.index.config.ef_construction as u32);
    write_u64(&mut body, data.index.config.seed);
    write_u64(&mut body, data.index.rng_state());
    write_u32(&mut body, data.index.max_level as u32);
    match data.index.entry_point {
        Some(ep) => {
            body.push(1);
            write_u32(&mut body, ep as u32);
        }
        None => {
            body.push(0);
        }
    }

    // Nodes
    write_u32(&mut body, data.index.nodes.len() as u32);
    for node in &data.index.nodes {
        write_str(&mut body, &node.id);
        body.push(if node.deleted { 1 } else { 0 });
        write_u32(&mut body, node.vector.len() as u32);
        for &v in &node.vector {
            body.extend_from_slice(&v.to_le_bytes());
        }
        write_u32(&mut body, node.neighbors.len() as u32);
        for layer in &node.neighbors {
            write_u32(&mut body, layer.len() as u32);
            for &nb in layer {
                write_u32(&mut body, nb as u32);
            }
        }
    }

    // Texts
    write_u32(&mut body, data.texts.len() as u32);
    for (id, txt) in &data.texts {
        write_str(&mut body, id);
        write_str(&mut body, txt);
    }

    // Metadata
    write_u32(&mut body, data.metadata.len() as u32);
    for (id, meta) in &data.metadata {
        write_str(&mut body, id);
        encode_metadata(meta, &mut body);
    }

    let checksum = crc32(&body);
    {
        let mut f = BufWriter::new(File::create(&tmp_path)?);
        f.write_all(SNAP_MAGIC)?;
        f.write_all(&FORMAT_VERSION.to_le_bytes())?;
        f.write_all(&(body.len() as u64).to_le_bytes())?;
        f.write_all(&body)?;
        f.write_all(&checksum.to_le_bytes())?;
        f.flush()?;
        f.get_ref().sync_all()?;
    }
    if path.exists() {
        fs::remove_file(path)?;
    }
    fs::rename(&tmp_path, path)?;
    Ok(())
}

pub fn load_snapshot(path: &Path) -> std::io::Result<SnapshotData> {
    let mut reader = BufReader::new(File::open(path)?);
    let mut header = [0u8; 14];
    reader.read_exact(&mut header)?;
    if &header[0..4] != SNAP_MAGIC {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "invalid snapshot magic",
        ));
    }
    let version = u16::from_le_bytes([header[4], header[5]]);
    if version != FORMAT_VERSION {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "unsupported snapshot version",
        ));
    }
    let body_len = u64::from_le_bytes(header[6..14].try_into().unwrap()) as usize;
    let mut body = vec![0u8; body_len];
    reader.read_exact(&mut body)?;
    let mut crc_bytes = [0u8; 4];
    reader.read_exact(&mut crc_bytes)?;
    let expected_crc = u32::from_le_bytes(crc_bytes);
    if crc32(&body) != expected_crc {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "snapshot CRC32 mismatch",
        ));
    }

    let mut c = Cursor::new(&body);
    let dim = c.read_u32()? as usize;
    let metric = Metric::from_u8(c.read_u8()?).ok_or_else(invalid_data)?;
    let m = c.read_u32()? as usize;
    let m_max0 = c.read_u32()? as usize;
    let ef_construction = c.read_u32()? as usize;
    let seed = c.read_u64()?;
    let rng_state = c.read_u64()?;
    let max_level = c.read_u32()? as usize;
    let entry_point = if c.read_u8()? == 1 {
        Some(c.read_u32()? as usize)
    } else {
        None
    };

    let node_count = c.read_u32()? as usize;
    let mut nodes = Vec::with_capacity(node_count);
    for _ in 0..node_count {
        let id = c.read_str()?;
        let deleted = c.read_u8()? != 0;
        let vec_len = c.read_u32()? as usize;
        let mut vector = Vec::with_capacity(vec_len);
        for _ in 0..vec_len {
            vector.push(c.read_f32()?);
        }
        let layers_len = c.read_u32()? as usize;
        let mut neighbors = Vec::with_capacity(layers_len);
        for _ in 0..layers_len {
            let nb_len = c.read_u32()? as usize;
            let mut layer = Vec::with_capacity(nb_len);
            for _ in 0..nb_len {
                layer.push(c.read_u32()? as usize);
            }
            neighbors.push(layer);
        }
        nodes.push(HnswNode {
            id,
            vector,
            neighbors,
            deleted,
        });
    }

    let texts_len = c.read_u32()? as usize;
    let mut texts = BTreeMap::new();
    for _ in 0..texts_len {
        let k = c.read_str()?;
        let v = c.read_str()?;
        texts.insert(k, v);
    }

    let meta_len = c.read_u32()? as usize;
    let mut metadata = BTreeMap::new();
    for _ in 0..meta_len {
        let id = c.read_str()?;
        let meta = decode_metadata(&mut c)?;
        metadata.insert(id, meta);
    }

    let config = HnswConfig {
        dim,
        metric,
        m,
        m_max0,
        ef_construction,
        seed,
    };
    let index = HnswIndex::from_parts(config, nodes, entry_point, max_level, rng_state);
    Ok(SnapshotData {
        index,
        texts,
        metadata,
    })
}

fn encode_wal_record(rec: &WalRecord, out: &mut Vec<u8>) {
    match rec {
        WalRecord::Upsert {
            id,
            vector,
            text,
            metadata,
        } => {
            out.push(OP_UPSERT);
            write_str(out, id);
            write_u32(out, vector.len() as u32);
            for &v in vector {
                out.extend_from_slice(&v.to_le_bytes());
            }
            match text {
                Some(t) => {
                    out.push(1);
                    write_str(out, t);
                }
                None => out.push(0),
            }
            encode_metadata(metadata, out);
        }
        WalRecord::Delete { id } => {
            out.push(OP_DELETE);
            write_str(out, id);
        }
    }
}

fn decode_wal_record(bytes: &[u8]) -> Option<WalRecord> {
    let mut c = Cursor::new(bytes);
    let op = c.read_u8().ok()?;
    match op {
        OP_UPSERT => {
            let id = c.read_str().ok()?;
            let vec_len = c.read_u32().ok()? as usize;
            let mut vector = Vec::with_capacity(vec_len);
            for _ in 0..vec_len {
                vector.push(c.read_f32().ok()?);
            }
            let has_text = c.read_u8().ok()?;
            let text = if has_text == 1 {
                Some(c.read_str().ok()?)
            } else {
                None
            };
            let metadata = decode_metadata(&mut c).ok()?;
            Some(WalRecord::Upsert {
                id,
                vector,
                text,
                metadata,
            })
        }
        OP_DELETE => {
            let id = c.read_str().ok()?;
            Some(WalRecord::Delete { id })
        }
        _ => None,
    }
}

fn encode_metadata(meta: &Metadata, out: &mut Vec<u8>) {
    write_u32(out, meta.len() as u32);
    for (k, v) in meta {
        write_str(out, k);
        match v {
            MetadataValue::String(s) => {
                out.push(0);
                write_str(out, s);
            }
            MetadataValue::Int(i) => {
                out.push(1);
                out.extend_from_slice(&i.to_le_bytes());
            }
            MetadataValue::Float(f) => {
                out.push(2);
                out.extend_from_slice(&f.to_le_bytes());
            }
            MetadataValue::Bool(b) => {
                out.push(3);
                out.push(if *b { 1 } else { 0 });
            }
        }
    }
}

fn decode_metadata(c: &mut Cursor<'_>) -> std::io::Result<Metadata> {
    let len = c.read_u32()? as usize;
    let mut meta = BTreeMap::new();
    for _ in 0..len {
        let k = c.read_str()?;
        let tag = c.read_u8()?;
        let val = match tag {
            0 => MetadataValue::String(c.read_str()?),
            1 => MetadataValue::Int(c.read_i64()?),
            2 => MetadataValue::Float(c.read_f64()?),
            3 => MetadataValue::Bool(c.read_u8()? != 0),
            _ => return Err(invalid_data()),
        };
        meta.insert(k, val);
    }
    Ok(meta)
}

fn write_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn write_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn write_str(out: &mut Vec<u8>, s: &str) {
    let b = s.as_bytes();
    write_u32(out, b.len() as u32);
    out.extend_from_slice(b);
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn take(&mut self, n: usize) -> std::io::Result<&'a [u8]> {
        if self.pos + n > self.buf.len() {
            return Err(invalid_data());
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    fn read_u8(&mut self) -> std::io::Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn read_u32(&mut self) -> std::io::Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn read_u64(&mut self) -> std::io::Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn read_i64(&mut self) -> std::io::Result<i64> {
        Ok(i64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn read_f32(&mut self) -> std::io::Result<f32> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn read_f64(&mut self) -> std::io::Result<f64> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn read_str(&mut self) -> std::io::Result<String> {
        let len = self.read_u32()? as usize;
        let bytes = self.take(len)?;
        String::from_utf8(bytes.to_vec()).map_err(|_| invalid_data())
    }
}

fn invalid_data() -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidData, "corrupt binary payload")
}
