use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

struct TreeLookup<'a> {
    child: &'a [i64],
    parent: &'a [i64],
    lambda: &'a [f64],
}

impl<'a> TreeLookup<'a> {
    fn parent_of(&self, cluster: i64) -> Option<i64> {
        match self.child.binary_search(&cluster) {
            Ok(index) => Some(self.parent[index]),
            Err(_) => None,
        }
    }

    fn lambda_of(&self, cluster: i64) -> Option<f64> {
        match self.child.binary_search(&cluster) {
            Ok(index) => Some(self.lambda[index]),
            Err(_) => None,
        }
    }
}

fn fill_heights(
    point_cluster: i64,
    point_lambda: f64,
    clusters: &[i64],
    lookup: &TreeLookup<'_>,
    heights: &mut [f64],
) {
    let max_steps = lookup.child.len().saturating_mul(2).max(64);
    for (i, &cluster) in clusters.iter().enumerate() {
        let mut left = point_cluster;
        let mut right = cluster;
        let mut took_left = false;
        let mut took_right = false;
        let mut last = 0_i64;
        let mut steps = 0_usize;

        while left != right && steps < max_steps {
            steps += 1;
            if left > right {
                took_left = true;
                last = left;
                match lookup.parent_of(left) {
                    Some(parent) => left = parent,
                    None => break,
                }
            } else {
                took_right = true;
                last = right;
                match lookup.parent_of(right) {
                    Some(parent) => right = parent,
                    None => break,
                }
            }
        }

        if took_left && took_right {
            heights[i] = lookup.lambda_of(last).unwrap_or(point_lambda);
        } else {
            heights[i] = point_lambda;
        }
    }
}

fn slice_i64<'a>(
    arr: &'a PyReadonlyArray1<'_, i64>,
    name: &str,
) -> PyResult<&'a [i64]> {
    arr.as_slice()
        .map_err(|err| PyValueError::new_err(format!("{name} must be contiguous: {err}")))
}

fn slice_f64<'a>(
    arr: &'a PyReadonlyArray1<'_, f64>,
    name: &str,
) -> PyResult<&'a [f64]> {
    arr.as_slice()
        .map_err(|err| PyValueError::new_err(format!("{name} must be contiguous: {err}")))
}

#[pyfunction]
#[pyo3(signature = (
    raw,
    exemplars,
    exemplar_offsets,
    clusters,
    child_lk,
    parent_lk,
    lambda_lk,
    point_parent,
    point_lambda,
    point_max_lambda,
    cluster_max_lambda,
    start,
    end
))]
pub fn membership_vectors_range<'py>(
    py: Python<'py>,
    raw: PyReadonlyArray2<'py, f64>,
    exemplars: PyReadonlyArray2<'py, f64>,
    exemplar_offsets: PyReadonlyArray1<'py, i64>,
    clusters: PyReadonlyArray1<'py, i64>,
    child_lk: PyReadonlyArray1<'py, i64>,
    parent_lk: PyReadonlyArray1<'py, i64>,
    lambda_lk: PyReadonlyArray1<'py, f64>,
    point_parent: PyReadonlyArray1<'py, i64>,
    point_lambda: PyReadonlyArray1<'py, f64>,
    point_max_lambda: PyReadonlyArray1<'py, f64>,
    cluster_max_lambda: PyReadonlyArray1<'py, f64>,
    start: usize,
    end: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let raw_view = raw.as_array();
    let (n_points, dim) = raw_view.dim();
    let ex_view = exemplars.as_array();
    let (n_exemplars, ex_dim) = ex_view.dim();
    if dim != ex_dim {
        return Err(PyValueError::new_err("raw and exemplars dimensions differ"));
    }
    if end > n_points || start > end {
        return Err(PyValueError::new_err("invalid row range"));
    }

    let raw_slice = raw
        .as_slice()
        .map_err(|err| PyValueError::new_err(format!("raw must be contiguous: {err}")))?;
    let ex_slice = exemplars
        .as_slice()
        .map_err(|err| PyValueError::new_err(format!("exemplars must be contiguous: {err}")))?;
    let offsets = slice_i64(&exemplar_offsets, "exemplar_offsets")?;
    let clusters_slice = slice_i64(&clusters, "clusters")?;
    let child = slice_i64(&child_lk, "child_lk")?;
    let parent = slice_i64(&parent_lk, "parent_lk")?;
    let lambda = slice_f64(&lambda_lk, "lambda_lk")?;
    let point_parent_slice = slice_i64(&point_parent, "point_parent")?;
    let point_lambda_slice = slice_f64(&point_lambda, "point_lambda")?;
    let point_max_lambda_slice = slice_f64(&point_max_lambda, "point_max_lambda")?;
    let cluster_max_lambda_slice = slice_f64(&cluster_max_lambda, "cluster_max_lambda")?;

    let k = clusters_slice.len();
    if k == 0 {
        return Ok(Array2::<f64>::zeros((end - start, 0)).into_pyarray_bound(py));
    }
    if point_parent_slice.len() != n_points
        || point_lambda_slice.len() != n_points
        || point_max_lambda_slice.len() != n_points
        || cluster_max_lambda_slice.len() != k
        || offsets.len() != k + 1
    {
        return Err(PyValueError::new_err("probability input array shapes mismatch"));
    }
    if n_exemplars != offsets[k].max(0) as usize {
        return Err(PyValueError::new_err("exemplar offsets do not match exemplars"));
    }
    if child.len() != parent.len() || child.len() != lambda.len() {
        return Err(PyValueError::new_err("cluster tree lookup arrays have unequal lengths"));
    }
    for index in 1..child.len() {
        if child[index - 1] >= child[index] {
            return Err(PyValueError::new_err("child_lk must be strictly increasing"));
        }
    }

    let lookup = TreeLookup {
        child,
        parent,
        lambda,
    };
    let rows = end - start;
    let mut output = vec![0.0_f64; rows * k];
    let n_double_cols = rows * k;

    output
        .par_chunks_mut(k)
        .enumerate()
        .for_each(|(local_row, out_row)| {
            let p = start + local_row;
            let pc = point_parent_slice[p];
            let plam = point_lambda_slice[p];
            let mut heights = vec![0.0_f64; k];
            fill_heights(pc, plam, clusters_slice, &lookup, &mut heights);

            let point_max_lambda = point_max_lambda_slice[p];
            let mut scores = vec![0.0_f64; k];
            for j in 0..k {
                scores[j] = (-(point_max_lambda / heights[j])).exp();
            }
            let mut max_score = f64::NAN;
            for &score in &scores {
                if !score.is_nan() {
                    if max_score.is_nan() || score > max_score {
                        max_score = score;
                    }
                }
            }
            let mut ov = vec![0.0_f64; k];
            let mut ov_sum = 0.0_f64;
            for j in 0..k {
                ov[j] = (scores[j] - max_score).exp();
                ov_sum += ov[j];
            }
            for j in 0..k {
                ov[j] /= ov_sum;
            }

            let mut max_height = f64::NEG_INFINITY;
            let mut argmax = 0_usize;
            let mut height_nan = false;
            for j in 0..k {
                let height = heights[j];
                if height.is_nan() {
                    if !height_nan {
                        height_nan = true;
                        argmax = j;
                    }
                } else if !height_nan && height > max_height {
                    max_height = height;
                    argmax = j;
                }
            }
            if height_nan {
                max_height = f64::NAN;
            }
            let max_lambda_ip = cluster_max_lambda_slice[argmax].max(plam);
            let in_cluster_prob = max_height / max_lambda_ip;

            let mut dv = vec![0.0_f64; k];
            let mut weight_sum = 0.0_f64;
            let raw_offset = p * dim;
            for j in 0..k {
                let begin = offsets[j].max(0) as usize;
                let finish = offsets[j + 1].max(0) as usize;
                let mut min_dist = f64::INFINITY;
                for e in begin..finish {
                    let ex_offset = e * dim;
                    let mut sq_sum = 0.0_f64;
                    for d in 0..dim {
                        let diff = raw_slice[raw_offset + d] - ex_slice[ex_offset + d];
                        sq_sum += diff * diff;
                    }
                    let distance = sq_sum.sqrt();
                    if distance < min_dist {
                        min_dist = distance;
                    }
                }
                let weight = if min_dist != 0.0 {
                    1.0 / min_dist
                } else {
                    f64::MAX / (k as f64)
                };
                dv[j] = weight;
                weight_sum += weight;
            }
            for j in 0..k {
                dv[j] /= weight_sum;
            }

            let mut row_sum = 0.0_f64;
            for j in 0..k {
                let value = dv[j] * ov[j];
                out_row[j] = value;
                row_sum += value;
            }
            for j in 0..k {
                out_row[j] = (out_row[j] / row_sum) * in_cluster_prob;
            }
        });

    if n_double_cols != output.len() {
        return Err(PyValueError::new_err("unexpected output length"));
    }
    let array = Array2::from_shape_vec((rows, k), output)
        .map_err(|err| PyValueError::new_err(format!("cannot build output array: {err}")))?;
    Ok(array.into_pyarray_bound(py))
}
