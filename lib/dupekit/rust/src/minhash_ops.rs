use crate::ops::{OpsError, StringColumn};
use arrow::array::{Array, ListArray, ListBuilder, StringArray, StringBuilder, UInt64Builder};
use rand::{Rng, SeedableRng};
use rand_pcg::Pcg64;
use std::sync::Arc;
use xxhash_rust::xxh3;

/// Clean text using the SlimPajama text cleaning process:
/// 1. Lowercase
/// 2. Remove ASCII punctuation
/// 3. Collapse whitespace runs to a single space
/// 4. Trim
pub fn clean_text(col: &StringColumn) -> Arc<StringArray> {
    let mut builder = StringBuilder::with_capacity(col.len(), col.approx_data_bytes());
    let mut cleaned = String::new();

    for i in 0..col.len() {
        let Some(text) = col.value(i) else {
            builder.append_null();
            continue;
        };

        cleaned.clear();
        clean_into(text, &mut cleaned);
        builder.append_value(&cleaned);
    }

    Arc::new(builder.finish())
}

fn clean_into(text: &str, cleaned: &mut String) {
    cleaned.reserve(text.len());
    let mut pending_space = false;

    if text.is_ascii() {
        for &b in text.as_bytes() {
            if b.is_ascii_punctuation() {
                continue;
            }
            // Match `char::is_whitespace` for all ASCII bytes (includes 0x0B vertical tab).
            if matches!(b, b' ' | b'\t' | b'\n' | b'\x0B' | b'\x0C' | b'\r') {
                pending_space = !cleaned.is_empty();
                continue;
            }
            if pending_space {
                cleaned.push(' ');
                pending_space = false;
            }
            cleaned.push(b.to_ascii_lowercase() as char);
        }
        return;
    }

    // Whole-string lowercasing preserves context-sensitive mappings such as
    // Greek final sigma; lowercasing each character independently does not.
    let lower = text.to_lowercase();
    for character in lower.chars() {
        if character.is_ascii_punctuation() {
            continue;
        }
        if character.is_whitespace() {
            pending_space = !cleaned.is_empty();
            continue;
        }
        if pending_space {
            cleaned.push(' ');
            pending_space = false;
        }
        cleaned.push(character);
    }
}

/// Reusable generation-stamped open-addressed set for already-hashed `u64` shingle hashes.
/// Avoids per-document heap allocation and `O(cap)` clearing between documents.
struct HashSetU64 {
    slots: Vec<(u64, u32)>,
    gen: u32,
    len: usize,
}

impl HashSetU64 {
    fn new(initial_cap: usize) -> Self {
        let cap = initial_cap.max(64).next_power_of_two();
        Self {
            slots: vec![(0, 0); cap],
            gen: 1,
            len: 0,
        }
    }

    fn clear(&mut self) {
        self.len = 0;
        if self.gen == u32::MAX {
            self.slots.fill((0, 0));
            self.gen = 1;
        } else {
            self.gen += 1;
        }
    }

    #[inline]
    fn insert(&mut self, value: u64) -> bool {
        if self.len * 2 >= self.slots.len() {
            self.grow();
        }
        let mask = self.slots.len() - 1;
        let mut idx = (value as usize) & mask;
        loop {
            let (slot_val, slot_gen) = self.slots[idx];
            if slot_gen != self.gen {
                self.slots[idx] = (value, self.gen);
                self.len += 1;
                return true;
            }
            if slot_val == value {
                return false;
            }
            idx = (idx + 1) & mask;
        }
    }

    #[cold]
    fn grow(&mut self) {
        let new_cap = self.slots.len() * 2;
        let mask = new_cap - 1;
        let mut new_slots = vec![(0u64, 0u32); new_cap];
        let gen = self.gen;
        for &(val, slot_gen) in &self.slots {
            if slot_gen != gen {
                continue;
            }
            let mut idx = (val as usize) & mask;
            while new_slots[idx].1 == gen {
                idx = (idx + 1) & mask;
            }
            new_slots[idx] = (val, gen);
        }
        self.slots = new_slots;
    }
}

/// Fused operation: Shingling -> Hashing -> Permutation -> Min extraction
pub fn compute_minhash(
    col: &StringColumn,
    num_perms: usize,
    ngram_size: usize,
    seed: u64,
) -> Result<Arc<dyn Array>, OpsError> {
    if ngram_size == 0 {
        return Err(OpsError::InvalidInput(
            "ngram_size must be positive".to_string(),
        ));
    }
    let coeffs = permutation_coefficients(num_perms, seed);

    let values_builder = UInt64Builder::with_capacity(col.len() * num_perms);
    let mut list_builder = ListBuilder::new(values_builder);

    let mut signature = vec![u64::MAX; num_perms];
    let mut unique_hashes = Vec::new();
    let mut char_offsets = Vec::new();
    let mut seen = HashSetU64::new(1024);

    for i in 0..col.len() {
        let Some(text) = col.value(i) else {
            list_builder.append_null();
            continue;
        };

        if num_perms == 0 {
            list_builder.append(true);
            continue;
        }

        collect_unique_shingle_hashes(
            text,
            ngram_size,
            &mut char_offsets,
            &mut seen,
            &mut unique_hashes,
        );
        compute_signature(&unique_hashes, &coeffs, &mut signature);
        list_builder.values().append_slice(&signature);
        list_builder.append(true);
    }
    Ok(Arc::new(list_builder.finish()))
}

fn permutation_coefficients(num_perms: usize, seed: u64) -> Vec<u128> {
    // Generate permutations using the Duplodocus strategy (one u128 coefficient).
    let mut rng = Pcg64::seed_from_u64(seed);
    let mut coeffs = Vec::with_capacity(num_perms);
    for _ in 0..num_perms {
        // Odd coefficients preserve the permutation group's properties.
        let mut coefficient = rng.gen::<u128>();
        if coefficient % 2 == 0 {
            coefficient = coefficient.wrapping_add(1);
        }
        coeffs.push(coefficient);
    }
    coeffs
}

fn collect_unique_shingle_hashes(
    text: &str,
    ngram_size: usize,
    char_offsets: &mut Vec<usize>,
    seen: &mut HashSetU64,
    out: &mut Vec<u64>,
) {
    out.clear();
    seen.clear();
    let bytes = text.as_bytes();
    if text.is_ascii() {
        if bytes.len() < ngram_size {
            out.push(xxh3::xxh3_64(bytes));
            return;
        }
        for ngram in bytes.windows(ngram_size) {
            let h = xxh3::xxh3_64(ngram);
            if seen.insert(h) {
                out.push(h);
            }
        }
        return;
    }

    char_offsets.clear();
    char_offsets.extend(text.char_indices().map(|(offset, _)| offset));
    char_offsets.push(text.len());
    let char_count = char_offsets.len() - 1;

    if char_count < ngram_size {
        out.push(xxh3::xxh3_64(bytes));
        return;
    }

    for start in 0..=char_count - ngram_size {
        let ngram = &bytes[char_offsets[start]..char_offsets[start + ngram_size]];
        let h = xxh3::xxh3_64(ngram);
        if seen.insert(h) {
            out.push(h);
        }
    }
}

/// Evaluate all permutations over unique shingle hashes into `signature`.
fn compute_signature(hashes: &[u64], coeffs: &[u128], signature: &mut [u64]) {
    let (coeff_chunks, coeff_rem) = coeffs.as_chunks::<4>();
    let (sig_chunks, sig_rem) = signature.as_chunks_mut::<4>();

    // Process 4 permutations per pass over `hashes` so the accumulators and coefficients
    // stay in registers and each shingle hash is loaded once per 4-wide block.
    for (&[c0, c1, c2, c3], s) in coeff_chunks.iter().zip(sig_chunks.iter_mut()) {
        let (mut s0, mut s1, mut s2, mut s3) = (u64::MAX, u64::MAX, u64::MAX, u64::MAX);
        for &h in hashes {
            let h = h as u128;
            s0 = s0.min((h.wrapping_mul(c0) >> 64) as u64);
            s1 = s1.min((h.wrapping_mul(c1) >> 64) as u64);
            s2 = s2.min((h.wrapping_mul(c2) >> 64) as u64);
            s3 = s3.min((h.wrapping_mul(c3) >> 64) as u64);
        }
        *s = [s0, s1, s2, s3];
    }

    for (&coeff, sig_val) in coeff_rem.iter().zip(sig_rem.iter_mut()) {
        let mut s = u64::MAX;
        for &h in hashes {
            s = s.min(((h as u128).wrapping_mul(coeff) >> 64) as u64);
        }
        *sig_val = s;
    }
}

pub fn compute_lsh(input_col: &dyn Array, num_bands: usize) -> Result<Arc<dyn Array>, OpsError> {
    let list_arr = input_col
        .as_any()
        .downcast_ref::<ListArray>()
        .ok_or_else(|| {
            OpsError::InvalidInput("Input to MinHashLSH must be a ListArray of UInt64".to_string())
        })?;

    let values_arr = list_arr
        .values()
        .as_any()
        .downcast_ref::<arrow::array::UInt64Array>()
        .ok_or_else(|| OpsError::InvalidInput("Inner array must be UInt64".to_string()))?;

    let out_values_builder = UInt64Builder::with_capacity(list_arr.len() * num_bands);
    let mut out_list_builder = ListBuilder::new(out_values_builder);
    let mut band_bytes = Vec::new();

    for i in 0..list_arr.len() {
        if list_arr.is_null(i) {
            out_list_builder.append_null();
            continue;
        }

        let start = list_arr.value_offsets()[i] as usize;
        let end = list_arr.value_offsets()[i + 1] as usize;
        let sig_len = end - start;

        if sig_len == 0 {
            out_list_builder.append(true);
            continue;
        }

        if !sig_len.is_multiple_of(num_bands) {
            return Err(OpsError::InvalidInput(format!(
                "Signature length {} is not divisible by num_bands {}",
                sig_len, num_bands
            )));
        }

        let rows_per_band = sig_len / num_bands;
        let slice = &values_arr.values()[start..end];

        for band_data in slice.chunks_exact(rows_per_band) {
            band_bytes.clear();
            band_bytes.reserve(std::mem::size_of_val(band_data));
            for &word in band_data {
                band_bytes.extend_from_slice(&word.to_ne_bytes());
            }
            let bucket_hash = xxh3::xxh3_64(&band_bytes);
            out_list_builder.values().append_value(bucket_hash);
        }
        out_list_builder.append(true);
    }

    Ok(Arc::new(out_list_builder.finish()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::UInt64Array;

    fn reference_clean(text: &str) -> String {
        let lower = text.to_lowercase();
        let mut cleaned = String::with_capacity(text.len());
        let mut pending_space = false;
        for character in lower.chars() {
            if character.is_ascii_punctuation() {
                continue;
            }
            if character.is_whitespace() {
                pending_space = !cleaned.is_empty();
                continue;
            }
            if pending_space {
                cleaned.push(' ');
                pending_space = false;
            }
            cleaned.push(character);
        }
        cleaned
    }

    fn reference_minhash(text: &str, coeffs: &[u128], ngram_size: usize) -> Vec<u64> {
        let mut sig = vec![u64::MAX; coeffs.len()];
        let chars: Vec<char> = text.chars().collect();
        let update = |sig: &mut [u64], bytes: &[u8]| {
            let h = xxh3::xxh3_64(bytes) as u128;
            for (s, &c) in sig.iter_mut().zip(coeffs) {
                let p = (h.wrapping_mul(c) >> 64) as u64;
                if p < *s {
                    *s = p;
                }
            }
        };
        if chars.len() < ngram_size {
            update(&mut sig, text.as_bytes());
            return sig;
        }
        for window in chars.windows(ngram_size) {
            let s: String = window.iter().collect();
            update(&mut sig, s.as_bytes());
        }
        sig
    }

    #[test]
    fn clean_text_ascii_matches_reference_for_all_128_bytes() {
        let all_ascii: String = (0u8..128).map(|b| b as char).collect();
        let cases = [
            all_ascii.as_str(),
            "Hello,   World!\x0BThis\tis\na\r\ntest...",
            "   \t\x0B\n  ",
            "",
            "  NAÏVE\u{2003}CAFÉ...  ",
            "ΟΣ",
            "Straße über 日本語!",
        ];
        let arr = StringColumn::Utf8(StringArray::from(vec![
            Some(cases[0]),
            None,
            Some(cases[1]),
            Some(cases[2]),
            Some(cases[3]),
            Some(cases[4]),
            Some(cases[5]),
            Some(cases[6]),
        ]));
        let out = clean_text(&arr);
        assert!(out.is_null(1));
        for (row, &input) in [0, 2, 3, 4, 5, 6, 7].iter().zip(cases.iter()) {
            assert_eq!(
                out.value(*row),
                reference_clean(input),
                "mismatch on row {row}"
            );
        }
    }

    #[test]
    fn compute_minhash_matches_reference_across_perm_counts_and_scripts() {
        let docs = vec![
            Some("the quick brown fox jumps over the lazy dog the quick brown fox"),
            None,
            Some("naïve café résumé ος naïve café résumé"),
            Some("tiny"),
            Some(""),
        ];
        let arr = StringColumn::Utf8(StringArray::from(docs.clone()));

        for num_perms in [1, 3, 4, 5, 7, 13, 64] {
            let coeffs = permutation_coefficients(num_perms, 42);
            let res = compute_minhash(&arr, num_perms, 5, 42).unwrap();
            let list = res.as_any().downcast_ref::<ListArray>().unwrap();
            let values = list
                .values()
                .as_any()
                .downcast_ref::<UInt64Array>()
                .unwrap();

            for (i, doc) in docs.iter().enumerate() {
                match doc {
                    None => assert!(list.is_null(i)),
                    Some(text) => {
                        let start = list.value_offsets()[i] as usize;
                        let end = list.value_offsets()[i + 1] as usize;
                        let actual = &values.values()[start..end];
                        let expected = reference_minhash(text, &coeffs, 5);
                        assert_eq!(actual, expected.as_slice(), "doc {i} perms {num_perms}");
                    }
                }
            }
        }
    }

    #[test]
    fn compute_lsh_matches_expected_band_hashes() {
        let arr = StringColumn::Utf8(StringArray::from(vec![Some(
            "the quick brown fox jumps over the lazy dog",
        )]));
        let sigs = compute_minhash(&arr, 12, 5, 7).unwrap();
        let lsh = compute_lsh(sigs.as_ref(), 3).unwrap();
        let list = lsh.as_any().downcast_ref::<ListArray>().unwrap();
        assert_eq!(list.len(), 1);
        let buckets = list
            .values()
            .as_any()
            .downcast_ref::<UInt64Array>()
            .unwrap();
        assert_eq!(buckets.len(), 3);

        // Verify exact band hash against manual native-endian bytes.
        let sig_list = sigs.as_any().downcast_ref::<ListArray>().unwrap();
        let sig_vals = sig_list
            .values()
            .as_any()
            .downcast_ref::<UInt64Array>()
            .unwrap();
        for (band_idx, chunk) in sig_vals.values().as_chunks::<4>().0.iter().enumerate() {
            let bytes: Vec<u8> = chunk.iter().flat_map(|w| w.to_ne_bytes()).collect();
            assert_eq!(buckets.value(band_idx), xxh3::xxh3_64(&bytes));
        }
    }
}
