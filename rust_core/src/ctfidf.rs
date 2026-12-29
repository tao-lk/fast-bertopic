use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

fn slice_f64<'a>(arr: &'a PyReadonlyArray1<'_, f64>, name: &str) -> PyResult<&'a [f64]> {
    arr.as_slice()
        .map_err(|err| PyValueError::new_err(format!("{name} must be contiguous: {err}")))
}

fn slice_i32<'a>(arr: &'a PyReadonlyArray1<'_, i32>, name: &str) -> PyResult<&'a [i32]> {
    arr.as_slice()
        .map_err(|err| PyValueError::new_err(format!("{name} must be contiguous: {err}")))
}

fn validate_csr(
    data: &[f64],
    indices: &[i32],
    indptr: &[i32],
    n_rows: usize,
    n_cols: usize,
) -> PyResult<()> {
    if indptr.len() != n_rows + 1 {
        return Err(PyValueError::new_err("indptr length does not match row count"));
    }
    if indptr[0] < 0 || indptr[n_rows] < 0 {
        return Err(PyValueError::new_err("indptr values must be non-negative"));
    }
    for row in 0..n_rows {
        if indptr[row] > indptr[row + 1] {
            return Err(PyValueError::new_err("indptr must be non-decreasing"));
        }
    }
    let nnz = indptr[n_rows] as usize;
    if nnz != data.len() || nnz != indices.len() {
        return Err(PyValueError::new_err("sparse data length does not match indptr"));
    }
    for &idx in indices {
        if idx < 0 || idx as usize >= n_cols {
            return Err(PyValueError::new_err("sparse column index out of range"));
        }
    }
    Ok(())
}

#[pyfunction]
#[pyo3(signature = (
    data,
    indices,
    indptr,
    n_rows,
    n_cols,
    bm25_weighting,
    multiplier = None
))]
pub fn ctfidf_fit<'py>(
    py: Python<'py>,
    data: PyReadonlyArray1<'py, f64>,
    indices: PyReadonlyArray1<'py, i32>,
    indptr: PyReadonlyArray1<'py, i32>,
    n_rows: usize,
    n_cols: usize,
    bm25_weighting: bool,
    multiplier: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let data_slice = slice_f64(&data, "data")?;
    let indices_slice = slice_i32(&indices, "indices")?;
    let indptr_slice = slice_i32(&indptr, "indptr")?;
    validate_csr(data_slice, indices_slice, indptr_slice, n_rows, n_cols)?;

    let multiplier_slice = match &multiplier {
        Some(arr) => {
            let values = slice_f64(arr, "multiplier")?;
            if values.len() != n_cols {
                return Err(PyValueError::new_err("multiplier length does not match column count"));
            }
            Some(values)
        }
        None => None,
    };

    let mut df = vec![0.0_f64; n_cols];
    let mut total = 0.0_f64;
    for row in 0..n_rows {
        let start = indptr_slice[row] as usize;
        let end = indptr_slice[row + 1] as usize;
        let mut row_sum = 0.0_f64;
        for pos in start..end {
            let value = data_slice[pos];
            let col = indices_slice[pos] as usize;
            df[col] += value;
            row_sum += value;
        }
        total += row_sum;
    }
    let avg_nr_samples = if n_rows == 0 {
        0_i64
    } else {
        (total / n_rows as f64) as i64
    };
    let avg = avg_nr_samples as f64;

    let mut idf = vec![0.0_f64; n_cols];
    for col in 0..n_cols {
        let value = if bm25_weighting {
            (1.0 + ((avg - df[col] + 0.5) / (df[col] + 0.5))).ln()
        } else {
            ((avg / df[col]) + 1.0).ln()
        };
        idf[col] = value;
    }
    if let Some(mult) = multiplier_slice {
        for col in 0..n_cols {
            idf[col] *= mult[col];
        }
    }
    Ok(idf.into_pyarray_bound(py))
}

#[pyfunction]
pub fn ctfidf_transform<'py>(
    py: Python<'py>,
    data: PyReadonlyArray1<'py, f64>,
    indices: PyReadonlyArray1<'py, i32>,
    indptr: PyReadonlyArray1<'py, i32>,
    n_rows: usize,
    n_cols: usize,
    idf: PyReadonlyArray1<'py, f64>,
    reduce_frequent_words: bool,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<i32>>)> {
    let data_slice = slice_f64(&data, "data")?;
    let indices_slice = slice_i32(&indices, "indices")?;
    let indptr_slice = slice_i32(&indptr, "indptr")?;
    validate_csr(data_slice, indices_slice, indptr_slice, n_rows, n_cols)?;
    let idf_slice = slice_f64(&idf, "idf")?;
    if idf_slice.len() != n_cols {
        return Err(PyValueError::new_err("idf length does not match column count"));
    }

    let nnz = data_slice.len();
    let mut output = vec![0.0_f64; nnz];
    let mut output_indices = vec![0_i32; nnz];
    let mut row_values: Vec<(i32, f64)> = Vec::new();
    for row in 0..n_rows {
        let start = indptr_slice[row] as usize;
        let end = indptr_slice[row + 1] as usize;
        let mut row_sum = 0.0_f64;
        for pos in start..end {
            row_sum += data_slice[pos];
        }
        row_values.clear();
        if row_sum != 0.0 {
            for pos in start..end {
                let mut value = data_slice[pos] / row_sum;
                if reduce_frequent_words {
                    value = value.sqrt();
                }
                row_values.push((
                    indices_slice[pos],
                    value * idf_slice[indices_slice[pos] as usize],
                ));
            }
        } else {
            for pos in start..end {
                let mut value = data_slice[pos];
                if reduce_frequent_words {
                    value = value.sqrt();
                }
                row_values.push((
                    indices_slice[pos],
                    value * idf_slice[indices_slice[pos] as usize],
                ));
            }
        }
        let mut ascending = true;
        for position in 1..row_values.len() {
            if row_values[position - 1].0 > row_values[position].0 {
                ascending = false;
                break;
            }
        }
        if ascending {
            for (offset, item) in row_values.iter().rev().enumerate() {
                let target = start + offset;
                output_indices[target] = item.0;
                output[target] = item.1;
            }
        } else {
            row_values.sort_by(|left, right| right.0.cmp(&left.0));
            for (offset, item) in row_values.iter().enumerate() {
                let target = start + offset;
                output_indices[target] = item.0;
                output[target] = item.1;
            }
        }
    }
    Ok((
        output.into_pyarray_bound(py),
        output_indices.into_pyarray_bound(py),
    ))
}
