use std::collections::HashMap;

use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyList;

fn build_ranges(n_tokens: usize, window: usize, stride: usize, padding: bool) -> Vec<(usize, usize)> {
    if window == 0 || stride == 0 {
        return vec![(0, n_tokens)];
    }
    if n_tokens < window {
        return vec![(0, n_tokens)];
    }
    let mut ranges = Vec::new();
    let mut start = 0_usize;
    while start < n_tokens {
        let end = (start + window).min(n_tokens);
        if padding || end - start == window {
            ranges.push((start, end));
        }
        start += stride;
    }
    if padding {
        let t = (window + stride - 1) / stride;
        if t > 1 {
            let prefix_count = t - 1;
            let mut padded = Vec::with_capacity(prefix_count);
            for i in 0..prefix_count {
                let end = window.saturating_sub((prefix_count - i) * stride).min(n_tokens);
                padded.push((0, end));
            }
            padded.extend(ranges);
            ranges = padded;
        }
    }
    ranges
}

#[allow(clippy::too_many_arguments)]
fn accumulate_range(
    ids: &[Option<usize>],
    start: usize,
    end: usize,
    idf: &[f64],
    topic_matrix: &[f64],
    topic_norms: &[f64],
    n_topics: usize,
    n_vocab: usize,
    min_similarity: f64,
    reduce_frequent_words: bool,
    similarity: &mut [f64],
) -> bool {
    let mut counts: Vec<(usize, u32)> = Vec::with_capacity(end.saturating_sub(start));
    for pos in start..end {
        if let Some(token_id) = ids[pos] {
            if let Some(entry) = counts.iter_mut().find(|(idx, _)| *idx == token_id) {
                entry.1 += 1;
            } else {
                counts.push((token_id, 1));
            }
        }
    }
    if counts.is_empty() {
        for value in similarity.iter_mut() {
            *value = 0.0;
        }
        return false;
    }
    counts.sort_by_key(|(idx, _)| *idx);
    let total_tokens: f64 = counts.iter().map(|(_, count)| *count as f64).sum();
    let mut entries: Vec<(usize, f64)> = Vec::with_capacity(counts.len());
    let mut norm_sq = 0.0_f64;
    for (token_id, count) in counts {
        let mut tf = count as f64 / total_tokens;
        if reduce_frequent_words {
            tf = tf.sqrt();
        }
        let weight = tf * idf[token_id];
        norm_sq += weight * weight;
        entries.push((token_id, weight));
    }
    let norm = norm_sq.sqrt();
    if norm == 0.0 {
        for value in similarity.iter_mut() {
            *value = 0.0;
        }
        return false;
    }
    for topic in 0..n_topics {
        let row = &topic_matrix[topic * n_vocab..(topic + 1) * n_vocab];
        let mut dot = 0.0_f64;
        for (token_id, weight) in &entries {
            dot += weight * row[*token_id];
        }
        let topic_norm = topic_norms[topic];
        let mut value = if topic_norm == 0.0 { 0.0 } else { dot / (norm * topic_norm) };
        if value < min_similarity {
            value = 0.0;
        }
        similarity[topic] = value;
    }
    true
}

struct ApproxKernel<'a> {
    vocab: &'a HashMap<String, usize>,
    idf: &'a [f64],
    topic_matrix: &'a [f64],
    topic_norms: &'a [f64],
    n_topics: usize,
    n_vocab: usize,
    window: usize,
    stride: usize,
    min_similarity: f64,
    padding: bool,
    reduce_frequent_words: bool,
    lowercase: bool,
}

impl<'a> ApproxKernel<'a> {
    fn compute<'py>(
        &self,
        py: Python<'py>,
        tokens: &[Vec<String>],
        calculate_tokens: bool,
    ) -> PyResult<(Bound<'py, PyArray2<f64>>, Option<PyObject>)> {
        let n_topics = self.n_topics;
        let n_vocab = self.n_vocab;
        let n_docs = tokens.len();
        let mut doc_distributions = vec![0.0_f64; n_docs * n_topics];
        let mut token_distributions: Option<Vec<Vec<f64>>> = if calculate_tokens {
            Some(Vec::with_capacity(n_docs))
        } else {
            None
        };
        let mut similarity = vec![0.0_f64; n_topics];

        for (doc_index, doc_tokens) in tokens.iter().enumerate() {
            let n_tokens = doc_tokens.len();
            let ids: Vec<Option<usize>> = doc_tokens
                .iter()
                .map(|token| {
                    if self.lowercase {
                        let key = token.to_lowercase();
                        self.vocab.get(&key).copied()
                    } else {
                        self.vocab.get(token).copied()
                    }
                })
                .collect();
            let ranges = build_ranges(n_tokens, self.window, self.stride, self.padding);

            let doc_offset = doc_index * n_topics;
            if calculate_tokens {
                let rows = n_tokens.max(1);
                let mut token_sums = vec![0.0_f64; rows * n_topics];
                for (start, end) in ranges {
                    accumulate_range(
                        &ids,
                        start,
                        end,
                        self.idf,
                        self.topic_matrix,
                        self.topic_norms,
                        n_topics,
                        n_vocab,
                        self.min_similarity,
                        self.reduce_frequent_words,
                        &mut similarity,
                    );
                    for pos in start..end {
                        let offset = pos * n_topics;
                        for topic in 0..n_topics {
                            token_sums[offset + topic] += similarity[topic];
                        }
                    }
                }
                for pos in 0..rows {
                    let offset = pos * n_topics;
                    for topic in 0..n_topics {
                        doc_distributions[doc_offset + topic] += token_sums[offset + topic];
                    }
                }
                let l1: f64 = doc_distributions[doc_offset..doc_offset + n_topics]
                    .iter()
                    .map(|value| value.abs())
                    .sum();
                if l1 != 0.0 {
                    for topic in 0..n_topics {
                        doc_distributions[doc_offset + topic] /= l1;
                    }
                }
                if let Some(list) = token_distributions.as_mut() {
                    list.push(token_sums);
                }
            } else {
                for (start, end) in ranges {
                    accumulate_range(
                        &ids,
                        start,
                        end,
                        self.idf,
                        self.topic_matrix,
                        self.topic_norms,
                        n_topics,
                        n_vocab,
                        self.min_similarity,
                        self.reduce_frequent_words,
                        &mut similarity,
                    );
                    for topic in 0..n_topics {
                        doc_distributions[doc_offset + topic] += similarity[topic];
                    }
                }
                let l1: f64 = doc_distributions[doc_offset..doc_offset + n_topics]
                    .iter()
                    .map(|value| value.abs())
                    .sum();
                if l1 != 0.0 {
                    for topic in 0..n_topics {
                        doc_distributions[doc_offset + topic] /= l1;
                    }
                }
            }
        }

        let dist_array = Array2::from_shape_vec((n_docs, n_topics), doc_distributions)
            .map_err(|err| PyValueError::new_err(format!("cannot build distribution array: {err}")))?
            .into_pyarray_bound(py);

        let token_object = if let Some(mats) = token_distributions {
            let list = PyList::empty_bound(py);
            for flat in mats {
                let rows = if n_topics == 0 {
                    flat.len()
                } else {
                    flat.len() / n_topics.max(1)
                };
                let cols = n_topics;
                let array = Array2::from_shape_vec((rows, cols), flat)
                    .map_err(|err| PyValueError::new_err(format!("cannot build token array: {err}")))?;
                let py_array = array.into_pyarray_bound(py);
                list.append(py_array)?;
            }
            Some(list.into_any().unbind())
        } else {
            None
        };

        Ok((dist_array, token_object))
    }
}

fn compute_topic_norms(topic_slice: &[f64], n_topics: usize, n_vocab: usize) -> Vec<f64> {
    let mut topic_norms = vec![0.0_f64; n_topics];
    for topic in 0..n_topics {
        let row = &topic_slice[topic * n_vocab..(topic + 1) * n_vocab];
        let mut sum = 0.0_f64;
        for value in row {
            sum += value * value;
        }
        topic_norms[topic] = sum.sqrt();
    }
    topic_norms
}

#[pyfunction]
#[pyo3(signature = (
    tokens,
    vocab,
    idf,
    topic_matrix,
    window,
    stride,
    min_similarity,
    padding,
    reduce_frequent_words,
    lowercase,
    calculate_tokens
))]
pub fn approximate_distribution<'py>(
    py: Python<'py>,
    tokens: Vec<Vec<String>>,
    vocab: HashMap<String, usize>,
    idf: PyReadonlyArray1<'py, f64>,
    topic_matrix: PyReadonlyArray2<'py, f64>,
    window: usize,
    stride: usize,
    min_similarity: f64,
    padding: bool,
    reduce_frequent_words: bool,
    lowercase: bool,
    calculate_tokens: bool,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Option<PyObject>)> {
    let topic_view = topic_matrix.as_array();
    let (n_topics, n_vocab) = topic_view.dim();
    let idf_slice = idf
        .as_slice()
        .map_err(|err| PyValueError::new_err(format!("idf must be contiguous: {err}")))?;
    let topic_slice = topic_matrix
        .as_slice()
        .map_err(|err| PyValueError::new_err(format!("topic_matrix must be contiguous: {err}")))?;
    if idf_slice.len() != n_vocab {
        return Err(PyValueError::new_err("idf length does not match topic_matrix columns"));
    }
    let topic_norms = compute_topic_norms(topic_slice, n_topics, n_vocab);
    let kernel = ApproxKernel {
        vocab: &vocab,
        idf: idf_slice,
        topic_matrix: topic_slice,
        topic_norms: &topic_norms,
        n_topics,
        n_vocab,
        window,
        stride,
        min_similarity,
        padding,
        reduce_frequent_words,
        lowercase,
    };
    kernel.compute(py, &tokens, calculate_tokens)
}

#[pyclass(module = "bertopic._core")]
pub struct ApproximateEngine {
    vocab: HashMap<String, usize>,
    idf: Vec<f64>,
    topic_matrix: Vec<f64>,
    topic_norms: Vec<f64>,
    n_topics: usize,
    n_vocab: usize,
    window: usize,
    stride: usize,
    min_similarity: f64,
    padding: bool,
    reduce_frequent_words: bool,
    lowercase: bool,
    calculate_tokens: bool,
}

#[pymethods]
impl ApproximateEngine {
    #[new]
    #[pyo3(signature = (
        vocab,
        idf,
        topic_matrix,
        window,
        stride,
        min_similarity,
        padding,
        reduce_frequent_words,
        lowercase,
        calculate_tokens
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        vocab: HashMap<String, usize>,
        idf: PyReadonlyArray1<'_, f64>,
        topic_matrix: PyReadonlyArray2<'_, f64>,
        window: usize,
        stride: usize,
        min_similarity: f64,
        padding: bool,
        reduce_frequent_words: bool,
        lowercase: bool,
        calculate_tokens: bool,
    ) -> PyResult<Self> {
        let topic_view = topic_matrix.as_array();
        let (n_topics, n_vocab) = topic_view.dim();
        let idf_slice = idf
            .as_slice()
            .map_err(|err| PyValueError::new_err(format!("idf must be contiguous: {err}")))?;
        let topic_slice = topic_matrix
            .as_slice()
            .map_err(|err| PyValueError::new_err(format!("topic_matrix must be contiguous: {err}")))?;
        if idf_slice.len() != n_vocab {
            return Err(PyValueError::new_err("idf length does not match topic_matrix columns"));
        }
        let topic_norms = compute_topic_norms(topic_slice, n_topics, n_vocab);
        Ok(Self {
            vocab,
            idf: idf_slice.to_vec(),
            topic_matrix: topic_slice.to_vec(),
            topic_norms,
            n_topics,
            n_vocab,
            window,
            stride,
            min_similarity,
            padding,
            reduce_frequent_words,
            lowercase,
            calculate_tokens,
        })
    }

    fn process_chunk<'py>(
        &self,
        py: Python<'py>,
        tokens: Vec<Vec<String>>,
    ) -> PyResult<(Bound<'py, PyArray2<f64>>, Option<PyObject>)> {
        let kernel = ApproxKernel {
            vocab: &self.vocab,
            idf: &self.idf,
            topic_matrix: &self.topic_matrix,
            topic_norms: &self.topic_norms,
            n_topics: self.n_topics,
            n_vocab: self.n_vocab,
            window: self.window,
            stride: self.stride,
            min_similarity: self.min_similarity,
            padding: self.padding,
            reduce_frequent_words: self.reduce_frequent_words,
            lowercase: self.lowercase,
        };
        kernel.compute(py, &tokens, self.calculate_tokens)
    }

    #[getter]
    fn n_topics(&self) -> usize {
        self.n_topics
    }

    #[getter]
    fn n_vocab(&self) -> usize {
        self.n_vocab
    }
}
