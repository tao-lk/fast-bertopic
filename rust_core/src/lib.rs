mod approx;
mod ctfidf;
mod hdbscan_tree;
mod probability;
mod umap;

use pyo3::prelude::*;

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(probability::membership_vectors_range, m)?)?;
    m.add_function(wrap_pyfunction!(approx::approximate_distribution, m)?)?;
    m.add_function(wrap_pyfunction!(ctfidf::ctfidf_fit, m)?)?;
    m.add_function(wrap_pyfunction!(ctfidf::ctfidf_transform, m)?)?;
    m.add_function(wrap_pyfunction!(hdbscan_tree::hdbscan_tree, m)?)?;
    m.add_function(wrap_pyfunction!(
        hdbscan_tree::hdbscan_outlier_scores,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(umap::umap_pairwise_cosine_f32, m)?)?;
    m.add_function(wrap_pyfunction!(umap::umap_pairwise_cosine_rows_f32, m)?)?;
    m.add_function(wrap_pyfunction!(umap::umap_pairwise_cosine_f64, m)?)?;
    m.add_function(wrap_pyfunction!(umap::umap_pairwise_cosine_rows_f64, m)?)?;
    m.add_class::<approx::ApproximateEngine>()?;
    Ok(())
}
