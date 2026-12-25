use pyo3::prelude::*;

mod bloom;
mod decon;
mod hashing;
mod marshaling;
mod minhash_ops;
mod ops;
mod pipeline;

use bloom::Bloom;
use decon::{DeconBatchScan, DeconKeyTable};
use hashing::HashAlgorithm;

#[pymodule]
fn dupekit_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Bloom>()?;
    m.add_class::<DeconBatchScan>()?;
    m.add_class::<DeconKeyTable>()?;
    m.add_class::<HashAlgorithm>()?;
    m.add("DEFAULT_HASH_ALGORITHM", hashing::DEFAULT_HASH_ALGO)?;

    // Composable Pipeline
    m.add_class::<pipeline::Transformation>()?;
    m.add_function(wrap_pyfunction!(pipeline::transform, m)?)?;

    // Hashing functions
    m.add_function(wrap_pyfunction!(hashing::hash_blake2, m)?)?;
    m.add_function(wrap_pyfunction!(hashing::hash_xxh3_128, m)?)?;
    m.add_function(wrap_pyfunction!(hashing::hash_xxh3_64, m)?)?;
    m.add_function(wrap_pyfunction!(hashing::hash_xxh3_64_batch, m)?)?;

    // Decontamination Stage 1 scanner
    m.add_function(wrap_pyfunction!(decon::decon_stream_with_offsets, m)?)?;
    m.add_function(wrap_pyfunction!(decon::decon_text_stream, m)?)?;
    m.add_function(wrap_pyfunction!(decon::decon_window_hashes, m)?)?;

    // Marshaling Benchmarks
    m.add_function(wrap_pyfunction!(marshaling::process_arrow_batch, m)?)?;
    m.add_function(wrap_pyfunction!(marshaling::process_rust_structs, m)?)?;
    m.add_function(wrap_pyfunction!(marshaling::process_dicts_batch, m)?)?;
    m.add_function(wrap_pyfunction!(marshaling::process_dicts_loop, m)?)?;
    m.add_class::<marshaling::Document>()?;

    Ok(())
}
