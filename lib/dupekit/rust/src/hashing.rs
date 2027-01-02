use blake2::{Blake2b512, Digest};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use xxhash_rust::xxh3;

const HEX_DIGITS: &[u8; 16] = b"0123456789abcdef";

/// Maximum hex-encoded digest length across all `HashAlgorithm` variants (Blake2b-512 = 64 bytes).
pub const MAX_HEX_LEN: usize = 128;

#[inline]
fn encode_hex_lower<'a>(bytes: &[u8], out: &'a mut [u8]) -> &'a str {
    let mut j = 0;
    for &b in bytes {
        out[j] = HEX_DIGITS[(b >> 4) as usize];
        out[j + 1] = HEX_DIGITS[(b & 0x0F) as usize];
        j += 2;
    }
    std::str::from_utf8(&out[..j]).expect("HEX_DIGITS is valid ASCII")
}

#[derive(Clone, Debug, PartialEq)]
// Generate __eq__ and __hash__
#[pyclass(eq, eq_int, from_py_object)]
pub enum HashAlgorithm {
    Blake2b,
    Xxh3_128,
    Xxh3_64,
}

pub const DEFAULT_HASH_ALGO: HashAlgorithm = HashAlgorithm::Xxh3_128;

impl HashAlgorithm {
    /// Hex string length in ASCII bytes for this algorithm.
    #[inline]
    pub const fn hex_len(&self) -> usize {
        match self {
            HashAlgorithm::Blake2b => MAX_HEX_LEN,
            HashAlgorithm::Xxh3_128 => 32,
            HashAlgorithm::Xxh3_64 => 16,
        }
    }

    /// Hash `input` and write lowercase hex into `buf` without heap allocation.
    #[inline]
    pub fn hash_to_hex_buf<'a>(&self, input: &[u8], buf: &'a mut [u8; MAX_HEX_LEN]) -> &'a str {
        match self {
            HashAlgorithm::Blake2b => {
                let mut hasher = Blake2b512::new();
                hasher.update(input);
                let digest = hasher.finalize();
                encode_hex_lower(&digest, buf)
            }
            HashAlgorithm::Xxh3_128 => {
                let bytes = xxh3::xxh3_128(input).to_be_bytes();
                encode_hex_lower(&bytes, buf)
            }
            HashAlgorithm::Xxh3_64 => {
                let bytes = xxh3::xxh3_64(input).to_be_bytes();
                encode_hex_lower(&bytes, buf)
            }
        }
    }
}

#[pyfunction]
pub fn hash_blake2(text: &[u8]) -> Vec<u8> {
    let mut hasher = Blake2b512::new();
    hasher.update(text);
    hasher.finalize().to_vec()
}

#[pyfunction]
pub fn hash_xxh3_128(text: &[u8]) -> u128 {
    xxh3::xxh3_128(text)
}

#[pyfunction]
pub fn hash_xxh3_64(text: &[u8]) -> u64 {
    xxh3::xxh3_64(text)
}

#[pyfunction]
// Bound<'_, ...>: Smart pointer to allow safe access to Python's internal memory.
pub fn hash_xxh3_64_batch(texts: Vec<Bound<'_, PyBytes>>) -> Vec<u64> {
    let mut results = Vec::with_capacity(texts.len());
    for text in texts {
        results.push(xxh3::xxh3_64(text.as_bytes()));
    }
    results
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hex_buf_matches_known_vectors_and_format_macros() {
        let mut buf = [0u8; MAX_HEX_LEN];

        let h64 = HashAlgorithm::Xxh3_64.hash_to_hex_buf(b"hello", &mut buf);
        assert_eq!(h64, format!("{:016x}", xxh3::xxh3_64(b"hello")));
        assert_eq!(h64.len(), HashAlgorithm::Xxh3_64.hex_len());

        let h128 = HashAlgorithm::Xxh3_128.hash_to_hex_buf(b"hello", &mut buf);
        assert_eq!(h128, format!("{:032x}", xxh3::xxh3_128(b"hello")));
        assert_eq!(h128.len(), HashAlgorithm::Xxh3_128.hex_len());

        let hb2 = HashAlgorithm::Blake2b.hash_to_hex_buf(b"hello", &mut buf);
        assert_eq!(hb2.len(), HashAlgorithm::Blake2b.hex_len());
        assert_eq!(
            hb2,
            "e4cfa39a3d37be31c59609e807970799caa68a19bfaa15135f165085e01d41a65ba1e1b146aeb6bd0092b49eac214c103ccfa3a365954bbbe52f74a2b3620c94"
        );
    }
}
