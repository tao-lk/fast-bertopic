mod approx;
mod probability;

use pyo3::prelude::*;

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(probability::membership_vectors_range, m)?)?;
    m.add_function(wrap_pyfunction!(approx::approximate_distribution, m)?)?;
    m.add_class::<approx::ApproximateEngine>()?;
    Ok(())
}
