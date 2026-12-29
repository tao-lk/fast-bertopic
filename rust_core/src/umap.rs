use numpy::{PyArray2, PyArrayMethods, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::prelude::*;
use rayon::prelude::*;

fn cosine_f32(x: &[f32], y: &[f32]) -> f32 {
    let mut result = 0.0_f64;
    let mut norm_x = 0.0_f64;
    let mut norm_y = 0.0_f64;
    for i in 0..x.len() {
        let xi = x[i];
        let yi = y[i];
        result += (xi * yi) as f64;
        norm_x += (xi * xi) as f64;
        norm_y += (yi * yi) as f64;
    }
    if norm_x == 0.0 && norm_y == 0.0 {
        0.0
    } else if norm_x == 0.0 || norm_y == 0.0 {
        1.0
    } else {
        (1.0 - (result / (norm_x * norm_y).sqrt())) as f32
    }
}

fn cosine_f64(x: &[f64], y: &[f64]) -> f64 {
    let mut result = 0.0_f64;
    let mut norm_x = 0.0_f64;
    let mut norm_y = 0.0_f64;
    for i in 0..x.len() {
        let xi = x[i];
        let yi = y[i];
        result += xi * yi;
        norm_x += xi * xi;
        norm_y += yi * yi;
    }
    if norm_x == 0.0 && norm_y == 0.0 {
        0.0
    } else if norm_x == 0.0 || norm_y == 0.0 {
        1.0
    } else {
        1.0 - (result / (norm_x * norm_y).sqrt())
    }
}

#[pyfunction]
pub fn umap_pairwise_cosine_f32<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f32>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let shape = x.shape();
    let n = shape[0];
    let d = shape[1];
    let xs = x.as_slice()?;
    let output = PyArray2::<f32>::zeros_bound(py, [n, n], false);
    if n == 0 {
        return Ok(output);
    }
    {
        let out = unsafe { output.as_slice_mut()? };
        let ptr = out.as_mut_ptr() as usize;
        (0..n).into_par_iter().for_each(move |i| {
            let xi = &xs[i * d..(i + 1) * d];
            for j in (i + 1)..n {
                let value = cosine_f32(xi, &xs[j * d..(j + 1) * d]);
                unsafe {
                    *(ptr as *mut f32).add(i * n + j) = value;
                    *(ptr as *mut f32).add(j * n + i) = value;
                }
            }
        });
        for i in 0..n {
            let xi = &xs[i * d..(i + 1) * d];
            out[i * n + i] = cosine_f32(xi, xi);
        }
    }
    Ok(output)
}

#[pyfunction]
pub fn umap_pairwise_cosine_rows_f32<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f32>,
    row_start: usize,
    row_end: usize,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let shape = x.shape();
    let n = shape[0];
    let d = shape[1];
    if row_start > row_end || row_end > n {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "invalid row range",
        ));
    }
    let rows = row_end - row_start;
    let xs = x.as_slice()?;
    let output = PyArray2::<f32>::zeros_bound(py, [rows, n], false);
    if rows == 0 || n == 0 {
        return Ok(output);
    }
    {
        let out = unsafe { output.as_slice_mut()? };
        let ptr = out.as_mut_ptr() as usize;
        (0..rows).into_par_iter().for_each(move |r| {
            let i = row_start + r;
            let xi = &xs[i * d..(i + 1) * d];
            for j in 0..n {
                let value = cosine_f32(xi, &xs[j * d..(j + 1) * d]);
                unsafe {
                    *(ptr as *mut f32).add(r * n + j) = value;
                }
            }
        });
    }
    Ok(output)
}

#[pyfunction]
pub fn umap_pairwise_cosine_rows_f64<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f64>,
    row_start: usize,
    row_end: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let shape = x.shape();
    let n = shape[0];
    let d = shape[1];
    if row_start > row_end || row_end > n {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "invalid row range",
        ));
    }
    let rows = row_end - row_start;
    let xs = x.as_slice()?;
    let output = PyArray2::<f64>::zeros_bound(py, [rows, n], false);
    if rows == 0 || n == 0 {
        return Ok(output);
    }
    {
        let out = unsafe { output.as_slice_mut()? };
        let ptr = out.as_mut_ptr() as usize;
        (0..rows).into_par_iter().for_each(move |r| {
            let i = row_start + r;
            let xi = &xs[i * d..(i + 1) * d];
            for j in 0..n {
                let value = cosine_f64(xi, &xs[j * d..(j + 1) * d]);
                unsafe {
                    *(ptr as *mut f64).add(r * n + j) = value;
                }
            }
        });
    }
    Ok(output)
}

#[pyfunction]
pub fn umap_pairwise_cosine_f64<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let shape = x.shape();
    let n = shape[0];
    let d = shape[1];
    let xs = x.as_slice()?;
    let output = PyArray2::<f64>::zeros_bound(py, [n, n], false);
    if n == 0 {
        return Ok(output);
    }
    {
        let out = unsafe { output.as_slice_mut()? };
        let ptr = out.as_mut_ptr() as usize;
        (0..n).into_par_iter().for_each(move |i| {
            let xi = &xs[i * d..(i + 1) * d];
            for j in (i + 1)..n {
                let value = cosine_f64(xi, &xs[j * d..(j + 1) * d]);
                unsafe {
                    *(ptr as *mut f64).add(i * n + j) = value;
                    *(ptr as *mut f64).add(j * n + i) = value;
                }
            }
        });
        for i in 0..n {
            let xi = &xs[i * d..(i + 1) * d];
            out[i * n + i] = cosine_f64(xi, xi);
        }
    }
    Ok(output)
}