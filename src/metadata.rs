//! Metadata types and composable filter predicates evaluated during graph traversal.

use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq)]
pub enum MetadataValue {
    String(String),
    Int(i64),
    Float(f64),
    Bool(bool),
}

impl MetadataValue {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            MetadataValue::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            MetadataValue::Int(i) => Some(*i as f64),
            MetadataValue::Float(f) => Some(*f),
            _ => None,
        }
    }
}

pub type Metadata = BTreeMap<String, MetadataValue>;

#[derive(Debug, Clone, PartialEq)]
pub enum Filter {
    Eq(String, MetadataValue),
    Ne(String, MetadataValue),
    In(String, Vec<MetadataValue>),
    Gt(String, f64),
    Gte(String, f64),
    Lt(String, f64),
    Lte(String, f64),
    Contains(String, String),
    And(Vec<Filter>),
    Or(Vec<Filter>),
    Not(Box<Filter>),
}

impl Filter {
    pub fn matches(&self, meta: &Metadata) -> bool {
        match self {
            Filter::Eq(k, v) => meta.get(k).is_some_and(|m| m == v),
            Filter::Ne(k, v) => meta.get(k).is_none_or(|m| m != v),
            Filter::In(k, vals) => meta.get(k).is_some_and(|m| vals.iter().any(|v| v == m)),
            Filter::Gt(k, bound) => meta.get(k).and_then(|m| m.as_f64()).is_some_and(|x| x > *bound),
            Filter::Gte(k, bound) => meta.get(k).and_then(|m| m.as_f64()).is_some_and(|x| x >= *bound),
            Filter::Lt(k, bound) => meta.get(k).and_then(|m| m.as_f64()).is_some_and(|x| x < *bound),
            Filter::Lte(k, bound) => meta.get(k).and_then(|m| m.as_f64()).is_some_and(|x| x <= *bound),
            Filter::Contains(k, sub) => meta
                .get(k)
                .and_then(|m| m.as_str())
                .is_some_and(|s| s.contains(sub.as_str())),
            Filter::And(fs) => fs.iter().all(|f| f.matches(meta)),
            Filter::Or(fs) => fs.iter().any(|f| f.matches(meta)),
            Filter::Not(f) => !f.matches(meta),
        }
    }
}
