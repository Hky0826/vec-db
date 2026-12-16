//! Distance metrics and fast similarity primitives.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Metric {
    Cosine = 0,
    Dot = 1,
    L2 = 2,
}

impl Metric {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Metric::Cosine),
            1 => Some(Metric::Dot),
            2 => Some(Metric::L2),
            _ => None,
        }
    }

    pub fn from_str(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "cosine" => Some(Metric::Cosine),
            "dot" | "ip" | "inner_product" => Some(Metric::Dot),
            "l2" | "euclidean" => Some(Metric::L2),
            _ => None,
        }
    }
}

/// Computes lower-is-better distance between two equal-length vectors.
#[inline]
pub fn distance(metric: Metric, a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len(), "vector dimension mismatch");
    match metric {
        Metric::Cosine => cosine_distance(a, b),
        Metric::Dot => -dot_product(a, b),
        Metric::L2 => l2_squared(a, b),
    }
}

/// Converts a distance back into a higher-is-better similarity score.
#[inline]
pub fn distance_to_score(metric: Metric, dist: f32) -> f32 {
    match metric {
        Metric::Cosine => 1.0 - dist,
        Metric::Dot => -dist,
        Metric::L2 => 1.0 / (1.0 + dist.max(0.0)),
    }
}

#[inline]
pub fn dot_product(a: &[f32], b: &[f32]) -> f32 {
    let mut sum0 = 0.0f32;
    let mut sum1 = 0.0f32;
    let mut sum2 = 0.0f32;
    let mut sum3 = 0.0f32;
    let chunks = a.len() / 4;
    for i in 0..chunks {
        let base = i * 4;
        sum0 += a[base] * b[base];
        sum1 += a[base + 1] * b[base + 1];
        sum2 += a[base + 2] * b[base + 2];
        sum3 += a[base + 3] * b[base + 3];
    }
    let mut total = (sum0 + sum1) + (sum2 + sum3);
    for i in (chunks * 4)..a.len() {
        total += a[i] * b[i];
    }
    total
}

#[inline]
pub fn l2_squared(a: &[f32], b: &[f32]) -> f32 {
    let mut sum0 = 0.0f32;
    let mut sum1 = 0.0f32;
    let mut sum2 = 0.0f32;
    let mut sum3 = 0.0f32;
    let chunks = a.len() / 4;
    for i in 0..chunks {
        let base = i * 4;
        let d0 = a[base] - b[base];
        let d1 = a[base + 1] - b[base + 1];
        let d2 = a[base + 2] - b[base + 2];
        let d3 = a[base + 3] - b[base + 3];
        sum0 += d0 * d0;
        sum1 += d1 * d1;
        sum2 += d2 * d2;
        sum3 += d3 * d3;
    }
    let mut total = (sum0 + sum1) + (sum2 + sum3);
    for i in (chunks * 4)..a.len() {
        let d = a[i] - b[i];
        total += d * d;
    }
    total
}

#[inline]
pub fn cosine_distance(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for i in 0..a.len() {
        let av = a[i];
        let bv = b[i];
        dot += av * bv;
        na += av * av;
        nb += bv * bv;
    }
    let denom = (na * nb).sqrt();
    if denom <= 1e-12 {
        1.0
    } else {
        (1.0 - (dot / denom).clamp(-1.0, 1.0)).max(0.0)
    }
}

pub fn normalize_in_place(v: &mut [f32]) {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 1e-12 {
        for x in v.iter_mut() {
            *x /= norm;
        }
    }
}
