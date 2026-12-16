//! 8-bit Scalar Quantization (SQ8) and Binary Quantization (BQ) for memory-compressed search.

use crate::distance::{distance, Metric};

/// Per-dimension affine scalar quantizer mapping f32 -> u8 (4x memory reduction).
#[derive(Debug, Clone)]
pub struct ScalarQuantizer {
    pub dim: usize,
    pub mins: Vec<f32>,
    pub scales: Vec<f32>,
}

impl ScalarQuantizer {
    /// Calibrates min/max bounds across a sample of vectors.
    pub fn fit(vectors: &[Vec<f32>], dim: usize) -> Self {
        if vectors.is_empty() {
            return Self {
                dim,
                mins: vec![-1.0; dim],
                scales: vec![2.0 / 255.0; dim],
            };
        }
        let mut mins = vec![f32::INFINITY; dim];
        let mut maxs = vec![f32::NEG_INFINITY; dim];
        for v in vectors {
            for (i, &val) in v.iter().enumerate().take(dim) {
                if val < mins[i] {
                    mins[i] = val;
                }
                if val > maxs[i] {
                    maxs[i] = val;
                }
            }
        }
        let scales = mins
            .iter()
            .zip(maxs.iter())
            .map(|(&lo, &hi)| {
                let span = hi - lo;
                if span <= 1e-9 {
                    1.0 / 255.0
                } else {
                    span / 255.0
                }
            })
            .collect();
        Self { dim, mins, scales }
    }

    pub fn encode(&self, v: &[f32]) -> Vec<u8> {
        v.iter()
            .enumerate()
            .take(self.dim)
            .map(|(i, &val)| {
                let q = ((val - self.mins[i]) / self.scales[i]).round();
                q.clamp(0.0, 255.0) as u8
            })
            .collect()
    }

    pub fn decode(&self, q: &[u8]) -> Vec<f32> {
        q.iter()
            .enumerate()
            .take(self.dim)
            .map(|(i, &byte)| self.mins[i] + (byte as f32) * self.scales[i])
            .collect()
    }

    /// Asymmetric distance between an exact f32 query and an SQ8-compressed vector.
    #[inline]
    pub fn asymmetric_distance(&self, metric: Metric, query: &[f32], code: &[u8]) -> f32 {
        match metric {
            Metric::L2 => {
                let mut sum = 0.0f32;
                for i in 0..self.dim {
                    let approx = self.mins[i] + (code[i] as f32) * self.scales[i];
                    let d = query[i] - approx;
                    sum += d * d;
                }
                sum
            }
            Metric::Dot => {
                let mut dot = 0.0f32;
                for i in 0..self.dim {
                    let approx = self.mins[i] + (code[i] as f32) * self.scales[i];
                    dot += query[i] * approx;
                }
                -dot
            }
            Metric::Cosine => {
                let decoded = self.decode(code);
                distance(Metric::Cosine, query, &decoded)
            }
        }
    }
}

/// 1-bit Binary Quantization (32x memory reduction) using sign thresholding and Hamming distance.
#[derive(Debug, Clone)]
pub struct BinaryQuantizer;

impl BinaryQuantizer {
    pub fn encode(v: &[f32]) -> Vec<u64> {
        let words = v.len().div_ceil(64);
        let mut out = vec![0u64; words];
        for (i, &val) in v.iter().enumerate() {
            if val >= 0.0 {
                out[i / 64] |= 1u64 << (i % 64);
            }
        }
        out
    }

    #[inline]
    pub fn hamming_distance(a: &[u64], b: &[u64]) -> u32 {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x ^ y).count_ones())
            .sum()
    }
}
