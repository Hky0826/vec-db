//! Okapi BM25 inverted index for sparse lexical retrieval and hybrid fusion.

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone)]
pub struct Bm25Index {
    pub k1: f32,
    pub b: f32,
    pub docs: HashMap<String, String>,
    pub doc_lengths: HashMap<String, usize>,
    pub postings: HashMap<String, HashMap<String, usize>>, // term -> (doc_id -> tf)
    pub total_tokens: usize,
}

impl Default for Bm25Index {
    fn default() -> Self {
        Self::new(1.2, 0.75)
    }
}

impl Bm25Index {
    pub fn new(k1: f32, b: f32) -> Self {
        Self {
            k1,
            b,
            docs: HashMap::new(),
            doc_lengths: HashMap::new(),
            postings: HashMap::new(),
            total_tokens: 0,
        }
    }

    pub fn tokenize(text: &str) -> Vec<String> {
        text.split(|c: char| !c.is_alphanumeric())
            .filter(|t| !t.is_empty())
            .map(|t| t.to_ascii_lowercase())
            .filter(|t| !is_stopword(t))
            .collect()
    }

    pub fn upsert(&mut self, doc_id: &str, text: &str) {
        self.remove(doc_id);
        let tokens = Self::tokenize(text);
        let len = tokens.len();
        self.docs.insert(doc_id.to_string(), text.to_string());
        self.doc_lengths.insert(doc_id.to_string(), len);
        self.total_tokens += len;

        let mut tf_map: HashMap<String, usize> = HashMap::new();
        for tok in tokens {
            *tf_map.entry(tok).or_insert(0) += 1;
        }
        for (term, tf) in tf_map {
            self.postings
                .entry(term)
                .or_default()
                .insert(doc_id.to_string(), tf);
        }
    }

    pub fn remove(&mut self, doc_id: &str) {
        if let Some(old_text) = self.docs.remove(doc_id) {
            if let Some(old_len) = self.doc_lengths.remove(doc_id) {
                self.total_tokens = self.total_tokens.saturating_sub(old_len);
            }
            let unique_terms: HashSet<String> = Self::tokenize(&old_text).into_iter().collect();
            for term in unique_terms {
                if let Some(map) = self.postings.get_mut(&term) {
                    map.remove(doc_id);
                    if map.is_empty() {
                        self.postings.remove(&term);
                    }
                }
            }
        }
    }

    pub fn search(&self, query: &str, k: usize) -> Vec<(String, f32)> {
        if k == 0 || self.docs.is_empty() {
            return Vec::new();
        }
        let n_docs = self.docs.len() as f32;
        let avg_dl = (self.total_tokens as f32 / n_docs).max(1.0);
        let query_terms = Self::tokenize(query);
        if query_terms.is_empty() {
            return Vec::new();
        }

        let mut scores: HashMap<&str, f32> = HashMap::new();
        for term in query_terms {
            let Some(posting) = self.postings.get(&term) else {
                continue;
            };
            let df = posting.len() as f32;
            let idf = ((n_docs - df + 0.5) / (df + 0.5) + 1.0).ln();

            for (doc_id, &tf) in posting {
                let dl = *self.doc_lengths.get(doc_id).unwrap_or(&1) as f32;
                let tf_f = tf as f32;
                let norm = self.k1 * (1.0 - self.b + self.b * (dl / avg_dl));
                let term_score = idf * ((tf_f * (self.k1 + 1.0)) / (tf_f + norm));
                *scores.entry(doc_id.as_str()).or_insert(0.0) += term_score;
            }
        }

        let mut ranked: Vec<(String, f32)> = scores
            .into_iter()
            .map(|(id, score)| (id.to_string(), score))
            .collect();
        ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));
        ranked.truncate(k);
        ranked
    }
}

fn is_stopword(term: &str) -> bool {
    matches!(
        term,
        "a" | "an"
            | "the"
            | "and"
            | "or"
            | "of"
            | "to"
            | "in"
            | "is"
            | "it"
            | "for"
            | "on"
            | "with"
            | "as"
            | "by"
            | "at"
    )
}
