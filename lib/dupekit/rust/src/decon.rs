use crate::ops::StringColumn;
use arrow::array::{Array, ArrayData, UInt32Array, UInt64Array};
use arrow::pyarrow::PyArrowType;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use unicode_general_category::{get_general_category, GeneralCategory};
use unicode_normalization::char::{canonical_combining_class, compose, decompose_compatible};
use unicode_normalization::UnicodeNormalization;

/// Default window width in stream characters (matches `marin.datakit.decon_keys.WINDOW`).
pub const WINDOW: usize = 20;
const MULTIPLIER: u64 = 0x9E37_79B9_7F4A_7C15;
const POW_WINDOW: u64 = MULTIPLIER.wrapping_pow(WINDOW as u32);
const ESCAPE_DEPTH: usize = 2;
const FILTER_BITS: u32 = 26;
const FILTER_SHIFT: u32 = 64 - FILTER_BITS;
const FILTER_WORDS: usize = 1 << (FILTER_BITS - 6); // 2^20 u64s = 8 MiB packed bitset

/// One level of JSON string unescaping matching `marin.datakit.decon_keys.json_unescaped`.
///
/// Returns `None` when no recognized JSON escape was present so callers can skip redundant scans.
pub fn json_unescaped_if_changed(text: &str) -> Option<String> {
    let bytes = text.as_bytes();
    let mut out: Option<String> = None;
    let mut i = 0;
    let mut copy_start = 0;

    while i < bytes.len() {
        if bytes[i] != b'\\' || i + 1 >= bytes.len() {
            i += 1;
            continue;
        }
        let next = bytes[i + 1];
        match next {
            b'\\' | b'"' | b'/' => {
                let buf = out.get_or_insert_with(|| String::with_capacity(text.len()));
                buf.push_str(&text[copy_start..i]);
                buf.push(next as char);
                i += 2;
                copy_start = i;
            }
            b'n' | b't' | b'r' => {
                let buf = out.get_or_insert_with(|| String::with_capacity(text.len()));
                buf.push_str(&text[copy_start..i]);
                buf.push(' ');
                i += 2;
                copy_start = i;
            }
            b'u' if i + 6 <= bytes.len() => {
                if let Some(code_unit) = parse_hex4(&bytes[i + 2..i + 6]) {
                    let buf = out.get_or_insert_with(|| String::with_capacity(text.len()));
                    buf.push_str(&text[copy_start..i]);
                    if (0xD800..=0xDBFF).contains(&code_unit) {
                        // High surrogate: join with an immediately following escaped low surrogate.
                        if i + 12 <= bytes.len() && bytes[i + 6] == b'\\' && bytes[i + 7] == b'u' {
                            if let Some(low) = parse_hex4(&bytes[i + 8..i + 12]) {
                                if (0xDC00..=0xDFFF).contains(&low) {
                                    let scalar = 0x10000
                                        + ((((code_unit as u32) - 0xD800) << 10)
                                            | ((low as u32) - 0xDC00));
                                    buf.push(
                                        char::from_u32(scalar)
                                            .unwrap_or(char::REPLACEMENT_CHARACTER),
                                    );
                                    i += 12;
                                    copy_start = i;
                                    continue;
                                }
                            }
                        }
                        buf.push(char::REPLACEMENT_CHARACTER);
                    } else if (0xDC00..=0xDFFF).contains(&code_unit) {
                        buf.push(char::REPLACEMENT_CHARACTER);
                    } else {
                        buf.push(
                            char::from_u32(code_unit as u32).unwrap_or(char::REPLACEMENT_CHARACTER),
                        );
                    }
                    i += 6;
                    copy_start = i;
                } else {
                    i += 1;
                }
            }
            _ => {
                i += 1;
            }
        }
    }

    if let Some(mut buf) = out {
        if copy_start < bytes.len() {
            buf.push_str(&text[copy_start..]);
        }
        Some(buf)
    } else {
        None
    }
}

#[inline]
fn hex_val(b: u8) -> Option<u16> {
    match b {
        b'0'..=b'9' => Some((b - b'0') as u16),
        b'a'..=b'f' => Some((b - b'a' + 10) as u16),
        b'A'..=b'F' => Some((b - b'A' + 10) as u16),
        _ => None,
    }
}

#[inline]
fn parse_hex4(bytes: &[u8]) -> Option<u16> {
    let a = hex_val(bytes[0])?;
    let b = hex_val(bytes[1])?;
    let c = hex_val(bytes[2])?;
    let d = hex_val(bytes[3])?;
    Some((a << 12) | (b << 8) | (c << 4) | d)
}

#[inline]
fn is_stream_char(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_alphanumeric();
    }
    matches!(
        get_general_category(c),
        GeneralCategory::UppercaseLetter
            | GeneralCategory::LowercaseLetter
            | GeneralCategory::TitlecaseLetter
            | GeneralCategory::ModifierLetter
            | GeneralCategory::OtherLetter
            | GeneralCategory::DecimalNumber
            | GeneralCategory::LetterNumber
            | GeneralCategory::OtherNumber
    )
}

#[inline]
fn emit_ascii_slice<F: FnMut(u32)>(bytes: &[u8], emit: &mut F) {
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\\' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_alphabetic() {
            i += 2;
            while i < bytes.len() && bytes[i].is_ascii_alphabetic() {
                i += 1;
            }
            continue;
        }
        if b.is_ascii_alphanumeric() {
            emit(b.to_ascii_lowercase() as u32);
        }
        i += 1;
    }
}

#[inline]
fn emit_unicode_slice<F: FnMut(u32)>(text: &str, scratch: &mut String, emit: &mut F) {
    scratch.clear();
    let mut iter = text.nfkc().peekable();
    while let Some(c) = iter.next() {
        if c == '\\' && iter.peek().is_some_and(|n| n.is_ascii_alphabetic()) {
            while iter.peek().is_some_and(|n| n.is_ascii_alphabetic()) {
                iter.next();
            }
            scratch.push(' ');
        } else {
            scratch.push(c);
        }
    }
    for c in scratch.to_lowercase().chars() {
        if is_stream_char(c) {
            emit(c as u32);
        }
    }
}

#[inline]
fn is_ascii_boundary(b: u8) -> bool {
    // Exclude `\` (LaTeX commands) and Unicode Case_Ignorable ASCII punctuation
    // (`'`, `.`, `:`, `^`, `` ` ``) so Greek final-sigma casing sees across them.
    b < 0x80
        && !b.is_ascii_alphanumeric()
        && !matches!(b, b'\\' | b'\'' | b'.' | b':' | b'^' | b'`')
}

/// Emit normalized stream code points matching `marin.datakit.decon_keys.text_stream`
/// (NFKC fold, strip LaTeX `\\[a-zA-Z]+`, lowercase, keep Unicode General Category `L*` and `N*`).
#[inline]
fn for_each_stream_code<F: FnMut(u32)>(text: &str, mut emit: F) {
    let bytes = text.as_bytes();
    if text.is_ascii() {
        emit_ascii_slice(bytes, &mut emit);
        return;
    }

    // Split at ASCII separators (excluding `\`) so ASCII runs inside Unicode documents
    // stay on the zero-allocation byte path.
    let mut scratch = String::new();
    let mut i = 0;
    while i < bytes.len() {
        while i < bytes.len() && is_ascii_boundary(bytes[i]) {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let start = i;
        let mut has_non_ascii = false;
        while i < bytes.len() && !is_ascii_boundary(bytes[i]) {
            has_non_ascii |= bytes[i] >= 0x80;
            i += 1;
        }
        if !has_non_ascii {
            emit_ascii_slice(&bytes[start..i], &mut emit);
        } else {
            emit_unicode_slice(&text[start..i], &mut scratch, &mut emit);
        }
    }
}

/// Normalized text stream (matches `marin.datakit.decon_keys.text_stream`).
#[pyfunction]
pub fn decon_text_stream(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for_each_stream_code(text, |code| {
        if let Some(c) = char::from_u32(code) {
            out.push(c);
        }
    });
    out
}

/// Emit stream chars and their exact 1-based source char offsets for an ASCII slice.
#[inline]
fn emit_ascii_with_offsets(
    bytes: &[u8],
    base_char: u32,
    stream: &mut String,
    offsets: &mut Vec<u32>,
) {
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\\' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_alphabetic() {
            i += 2;
            while i < bytes.len() && bytes[i].is_ascii_alphabetic() {
                i += 1;
            }
            continue;
        }
        if b.is_ascii_alphanumeric() {
            stream.push(b.to_ascii_lowercase() as char);
            offsets.push(base_char + i as u32 + 1);
        }
        i += 1;
    }
}

#[inline]
fn preceded_by_tex_backslash(prefix: &[(char, u32)]) -> bool {
    for &(c, _) in prefix.iter().rev() {
        if c == '\\' {
            return true;
        }
        if !c.is_ascii_alphabetic() {
            return false;
        }
    }
    false
}

fn decompose_nfkd_with_offsets(text: &str, base_char: u32, decomposed: &mut Vec<(char, u32)>) {
    decomposed.clear();
    for (idx, ch) in text.chars().enumerate() {
        let src_offset = base_char + idx as u32 + 1;
        decompose_compatible(ch, |d| decomposed.push((d, src_offset)));
    }
}

fn canonical_reorder_and_compose(decomposed: &mut [(char, u32)], composed: &mut Vec<(char, u32)>) {
    let mut i = 0;
    while i < decomposed.len() {
        if canonical_combining_class(decomposed[i].0) == 0 {
            i += 1;
            continue;
        }
        let start = i;
        while i < decomposed.len() && canonical_combining_class(decomposed[i].0) != 0 {
            i += 1;
        }
        if i - start > 1 {
            decomposed[start..i].sort_by_key(|&(c, _)| canonical_combining_class(c));
        }
    }

    composed.clear();
    let mut last_starter: Option<usize> = None;
    let mut tex_ascii_starter: Option<char> = None;
    let mut last_ccc: u8 = 0;
    for &(ch, src_offset) in decomposed.iter() {
        let ccc = canonical_combining_class(ch);
        if let Some(si) = last_starter {
            if last_ccc == 0 || last_ccc < ccc {
                if let Some(merged) = compose(composed[si].0, ch) {
                    // An ASCII letter after `\\[a-zA-Z]*` was swallowed by the LaTeX command until
                    // composition turned it non-ASCII. Track the earliest source prefix whose mark
                    // would already compose with the original ASCII starter.
                    if let Some(orig) = tex_ascii_starter {
                        if composed[si].0 == orig {
                            composed[si].1 = src_offset;
                        } else if compose(orig, ch).is_some() {
                            composed[si].1 = composed[si].1.min(src_offset);
                        }
                    }
                    composed[si].0 = merged;
                    continue;
                }
                if let Some(orig) = tex_ascii_starter {
                    if composed[si].0 != orig && compose(orig, ch).is_some() {
                        composed[si].1 = composed[si].1.min(src_offset);
                    }
                }
            }
        }
        if ccc == 0 {
            last_starter = Some(composed.len());
            tex_ascii_starter =
                (ch.is_ascii_alphabetic() && preceded_by_tex_backslash(composed)).then_some(ch);
            last_ccc = 0;
        } else {
            last_ccc = ccc;
        }
        composed.push((ch, src_offset));
    }
}

/// Replace LaTeX `\\[a-zA-Z]+` runs in place with a space and report whether Greek capital
/// sigma (`Σ`) remains in `composed`.
fn strip_latex_commands(composed: &mut Vec<(char, u32)>) -> bool {
    let mut write = 0;
    let mut read = 0;
    let mut has_sigma = false;
    while read < composed.len() {
        let (ch, src_offset) = composed[read];
        if ch == '\\' && read + 1 < composed.len() && composed[read + 1].0.is_ascii_alphabetic() {
            read += 2;
            while read < composed.len() && composed[read].0.is_ascii_alphabetic() {
                read += 1;
            }
            composed[write] = (' ', src_offset);
            write += 1;
        } else {
            has_sigma |= ch == '\u{03A3}';
            composed[write] = (ch, src_offset);
            write += 1;
            read += 1;
        }
    }
    composed.truncate(write);
    has_sigma
}

fn emit_lowercased_stream(
    composed: &[(char, u32)],
    has_sigma: bool,
    folded: &mut String,
    stream: &mut String,
    offsets: &mut Vec<u32>,
) {
    if !has_sigma {
        for &(ch, src_offset) in composed.iter() {
            for lc in ch.to_lowercase() {
                if is_stream_char(lc) {
                    stream.push(lc);
                    offsets.push(src_offset);
                }
            }
        }
        return;
    }

    // Greek capital sigma (`Σ`) lowercases context-sensitively (`σ` vs final `ς`). Every
    // `char::to_lowercase()` matches `str::to_lowercase()` in char count, so stepping
    // `folded.to_lowercase()` in lockstep preserves exact source offsets.
    folded.clear();
    for &(ch, _) in composed.iter() {
        folded.push(ch);
    }
    let lowered = folded.to_lowercase();
    let mut lower_chars = lowered.chars();
    for &(ch, src_offset) in composed.iter() {
        let count = ch.to_lowercase().count();
        for _ in 0..count {
            if let Some(lc) = lower_chars.next() {
                if is_stream_char(lc) {
                    stream.push(lc);
                    offsets.push(src_offset);
                }
            }
        }
    }
}

/// Emit stream chars and exact 1-based source char offsets for a non-ASCII slice.
fn emit_unicode_with_offsets(
    text: &str,
    base_char: u32,
    decomposed: &mut Vec<(char, u32)>,
    composed: &mut Vec<(char, u32)>,
    folded: &mut String,
    stream: &mut String,
    offsets: &mut Vec<u32>,
) {
    decompose_nfkd_with_offsets(text, base_char, decomposed);
    canonical_reorder_and_compose(decomposed, composed);
    let has_sigma = strip_latex_commands(composed);
    emit_lowercased_stream(composed, has_sigma, folded, stream, offsets);
}

/// Compute `text_stream(text)` and, for every character position `p` of that stream, the smallest
/// prefix length `k` of `text` (in Python `str` code points) such that `len(text_stream(text[:k])) > p`.
#[pyfunction]
pub fn decon_stream_with_offsets(py: Python<'_>, text: &str) -> (String, PyArrowType<ArrayData>) {
    let (stream, offsets) = py.detach(|| stream_with_offsets_impl(text));
    let arr = UInt32Array::from(offsets);
    (stream, PyArrowType(arr.into_data()))
}

fn stream_with_offsets_impl(text: &str) -> (String, Vec<u32>) {
    let bytes = text.as_bytes();
    let mut stream = String::with_capacity(text.len());
    let mut offsets = Vec::with_capacity(text.len());

    if text.is_ascii() {
        emit_ascii_with_offsets(bytes, 0, &mut stream, &mut offsets);
        return (stream, offsets);
    }

    let mut decomposed = Vec::new();
    let mut composed = Vec::new();
    let mut folded = String::new();
    let mut i = 0usize;
    let mut char_pos = 0u32;

    while i < bytes.len() {
        let sep_start = i;
        while i < bytes.len() && is_ascii_boundary(bytes[i]) {
            i += 1;
        }
        char_pos += (i - sep_start) as u32;
        if i >= bytes.len() {
            break;
        }
        let start = i;
        let mut has_non_ascii = false;
        while i < bytes.len() && !is_ascii_boundary(bytes[i]) {
            has_non_ascii |= bytes[i] >= 0x80;
            i += 1;
        }
        if !has_non_ascii {
            emit_ascii_with_offsets(&bytes[start..i], char_pos, &mut stream, &mut offsets);
            char_pos += (i - start) as u32;
        } else {
            let chunk = &text[start..i];
            emit_unicode_with_offsets(
                chunk,
                char_pos,
                &mut decomposed,
                &mut composed,
                &mut folded,
                &mut stream,
                &mut offsets,
            );
            char_pos += chunk.chars().count() as u32;
        }
    }
    (stream, offsets)
}

/// Stack-allocated rolling polynomial hash specialized for the production `WINDOW = 20`.
struct RollingWindow20 {
    ring: [u32; WINDOW],
    filled: usize,
    pos: usize,
    hash: u64,
}

impl RollingWindow20 {
    #[inline]
    fn new() -> Self {
        Self {
            ring: [0; WINDOW],
            filled: 0,
            pos: 0,
            hash: 0,
        }
    }

    #[inline(always)]
    fn push(&mut self, code: u32) -> Option<u64> {
        if self.filled < WINDOW {
            self.hash = self.hash.wrapping_mul(MULTIPLIER).wrapping_add(code as u64);
            self.ring[self.filled] = code;
            self.filled += 1;
            if self.filled == WINDOW {
                return Some(self.hash);
            }
            return None;
        }
        let old = self.ring[self.pos];
        self.ring[self.pos] = code;
        self.pos += 1;
        if self.pos == WINDOW {
            self.pos = 0;
        }
        self.hash = self
            .hash
            .wrapping_mul(MULTIPLIER)
            .wrapping_sub((old as u64).wrapping_mul(POW_WINDOW))
            .wrapping_add(code as u64);
        Some(self.hash)
    }
}

/// Generic rolling polynomial hash state for arbitrary `width != WINDOW`.
struct RollingWindow {
    width: usize,
    pow_w: u64,
    ring: Vec<u32>,
    filled: usize,
    pos: usize,
    hash: u64,
}

impl RollingWindow {
    fn new(width: usize) -> Self {
        Self {
            width,
            pow_w: MULTIPLIER.wrapping_pow(width as u32),
            ring: vec![0; width],
            filled: 0,
            pos: 0,
            hash: 0,
        }
    }

    #[inline]
    fn push(&mut self, code: u32) -> Option<u64> {
        if self.filled < self.width {
            self.hash = self.hash.wrapping_mul(MULTIPLIER).wrapping_add(code as u64);
            self.ring[self.filled] = code;
            self.filled += 1;
            if self.filled == self.width {
                return Some(self.hash);
            }
            return None;
        }
        let old = self.ring[self.pos];
        self.ring[self.pos] = code;
        self.pos += 1;
        if self.pos == self.width {
            self.pos = 0;
        }
        self.hash = self
            .hash
            .wrapping_mul(MULTIPLIER)
            .wrapping_sub((old as u64).wrapping_mul(self.pow_w))
            .wrapping_add(code as u64);
        Some(self.hash)
    }
}

/// Single-pass polynomial hashes of every `width`-character window of `stream`
/// (matches `marin.datakit.decon_keys.window_hashes`).
#[pyfunction]
#[pyo3(signature = (stream, width = WINDOW))]
pub fn decon_window_hashes(stream: &str, width: usize) -> PyResult<PyArrowType<ArrayData>> {
    if width == 0 {
        return Err(PyValueError::new_err("width must be positive"));
    }
    let char_count = if stream.is_ascii() {
        stream.len()
    } else {
        stream.chars().count()
    };
    if char_count < width {
        let empty = UInt64Array::from(Vec::<u64>::new());
        return Ok(PyArrowType(empty.into_data()));
    }
    let mut hashes = Vec::with_capacity(char_count - width + 1);
    if width == WINDOW {
        let mut win = RollingWindow20::new();
        if stream.is_ascii() {
            for &b in stream.as_bytes() {
                if let Some(h) = win.push(b as u32) {
                    hashes.push(h);
                }
            }
        } else {
            for c in stream.chars() {
                if let Some(h) = win.push(c as u32) {
                    hashes.push(h);
                }
            }
        }
    } else {
        let mut win = RollingWindow::new(width);
        if stream.is_ascii() {
            for &b in stream.as_bytes() {
                if let Some(h) = win.push(b as u32) {
                    hashes.push(h);
                }
            }
        } else {
            for c in stream.chars() {
                if let Some(h) = win.push(c as u32) {
                    hashes.push(h);
                }
            }
        }
    }
    let arr = UInt64Array::from(hashes);
    Ok(PyArrowType(arr.into_data()))
}

/// Packed 8 MiB 26-bit pre-filter + sorted unique key hashes for Stage 1 decontamination scans.
#[pyclass(module = "dupekit")]
pub struct DeconKeyTable {
    unique: Vec<u64>,
    present: Box<[u64]>,
}

impl DeconKeyTable {
    fn from_unique(unique: Vec<u64>) -> Self {
        let mut present = vec![0u64; FILTER_WORDS].into_boxed_slice();
        for &h in &unique {
            let bucket = (h >> FILTER_SHIFT) as usize;
            present[bucket >> 6] |= 1u64 << (bucket & 63);
        }
        Self { unique, present }
    }

    #[inline(always)]
    fn probe(&self, h: u64, hits: &mut Vec<usize>) {
        let bucket = (h >> FILTER_SHIFT) as usize;
        if (self.present[bucket >> 6] & (1u64 << (bucket & 63))) != 0 {
            if let Ok(idx) = self.unique.binary_search(&h) {
                hits.push(idx);
            }
        }
    }

    fn scan_single(&self, text: &str, width: usize, hits: &mut Vec<usize>) {
        if self.unique.is_empty() || width == 0 {
            return;
        }
        if width == WINDOW {
            let mut win = RollingWindow20::new();
            for_each_stream_code(text, |code| {
                if let Some(h) = win.push(code) {
                    self.probe(h, hits);
                }
            });
            return;
        }
        let mut win = RollingWindow::new(width);
        for_each_stream_code(text, |code| {
            if let Some(h) = win.push(code) {
                self.probe(h, hits);
            }
        });
    }

    fn scan_readings(&self, text: &str, width: usize) -> Vec<usize> {
        let mut hits = Vec::new();
        self.scan_single(text, width, &mut hits);
        if text.as_bytes().contains(&b'\\') {
            if let Some(mut current) = json_unescaped_if_changed(text) {
                self.scan_single(&current, width, &mut hits);
                for _ in 1..ESCAPE_DEPTH {
                    if !current.as_bytes().contains(&b'\\') {
                        break;
                    }
                    match json_unescaped_if_changed(&current) {
                        Some(next) => {
                            current = next;
                            self.scan_single(&current, width, &mut hits);
                        }
                        None => break,
                    }
                }
            }
        }
        hits.sort_unstable();
        hits.dedup();
        hits
    }

    fn scan_string_column(
        &self,
        col: &StringColumn,
        width: usize,
        max_doc_chars: Option<usize>,
    ) -> DeconBatchScan {
        let mut matched = Vec::new();
        let mut long_rows = Vec::new();
        let mut total_chars = 0usize;
        for row in 0..col.len() {
            let Some(text) = col.value(row) else {
                continue;
            };
            let char_len = if text.is_ascii() {
                text.len()
            } else {
                text.chars().count()
            };
            total_chars += char_len;
            if max_doc_chars.is_some_and(|cap| char_len > cap) {
                long_rows.push(row);
                continue;
            }
            let hits = self.scan_readings(text, width);
            if !hits.is_empty() {
                matched.push((row, hits));
            }
        }
        DeconBatchScan {
            matched,
            long_rows,
            total_chars,
        }
    }
}

/// Result of scanning an Arrow string array against a `DeconKeyTable`.
#[pyclass(module = "dupekit", get_all)]
pub struct DeconBatchScan {
    /// `(row_index, matched_key_indices)` for non-oversized rows matching >= 1 key.
    pub matched: Vec<(usize, Vec<usize>)>,
    /// Row indices whose character length exceeds `max_doc_chars` (skipped from scan).
    pub long_rows: Vec<usize>,
    /// Sum of Unicode scalar lengths across all non-null rows.
    pub total_chars: usize,
}

#[pymethods]
impl DeconKeyTable {
    /// Build a key table from a sorted unique Arrow `UInt64Array` of key hashes.
    #[new]
    fn new(unique_hashes: PyArrowType<ArrayData>) -> PyResult<Self> {
        let array = arrow::array::make_array(unique_hashes.0);
        let u64_arr = array
            .as_any()
            .downcast_ref::<UInt64Array>()
            .ok_or_else(|| PyValueError::new_err("unique_hashes must be a UInt64Array"))?;
        if u64_arr.null_count() > 0 {
            return Err(PyValueError::new_err(
                "unique_hashes must not contain nulls",
            ));
        }
        let values = u64_arr.values();
        if !values.windows(2).all(|w| w[0] < w[1]) {
            return Err(PyValueError::new_err(
                "unique_hashes must be strictly sorted and unique",
            ));
        }
        Ok(Self::from_unique(values.to_vec()))
    }

    /// Indices into `unique_hashes` of any hashes present in the table.
    fn found(&self, py: Python<'_>, hashes: PyArrowType<ArrayData>) -> PyResult<Vec<usize>> {
        let array = arrow::array::make_array(hashes.0);
        let u64_arr = array
            .as_any()
            .downcast_ref::<UInt64Array>()
            .ok_or_else(|| PyValueError::new_err("hashes must be a UInt64Array"))?;
        Ok(py.detach(|| {
            let mut hits = Vec::new();
            if !self.unique.is_empty() {
                if u64_arr.null_count() == 0 {
                    for &h in u64_arr.values() {
                        self.probe(h, &mut hits);
                    }
                } else {
                    for h in u64_arr.iter().flatten() {
                        self.probe(h, &mut hits);
                    }
                }
                hits.sort_unstable();
                hits.dedup();
            }
            hits
        }))
    }

    /// Scan a record across its raw and JSON-unescaped readings (up to depth 2).
    #[pyo3(signature = (text, width = WINDOW))]
    fn scan_record(&self, py: Python<'_>, text: &str, width: usize) -> PyResult<Vec<usize>> {
        if width == 0 {
            return Err(PyValueError::new_err("width must be positive"));
        }
        Ok(py.detach(|| self.scan_readings(text, width)))
    }

    /// Scan a single already-unescaped piece of a long record.
    #[pyo3(signature = (text, width = WINDOW))]
    fn scan_piece(&self, py: Python<'_>, text: &str, width: usize) -> PyResult<Vec<usize>> {
        if width == 0 {
            return Err(PyValueError::new_err("width must be positive"));
        }
        Ok(py.detach(|| {
            let mut hits = Vec::new();
            self.scan_single(text, width, &mut hits);
            hits.sort_unstable();
            hits.dedup();
            hits
        }))
    }

    /// Scan an Arrow string column in one GIL-released pass.
    #[pyo3(signature = (texts, width = WINDOW, max_doc_chars = None))]
    fn scan_batch(
        &self,
        py: Python<'_>,
        texts: PyArrowType<ArrayData>,
        width: usize,
        max_doc_chars: Option<usize>,
    ) -> PyResult<DeconBatchScan> {
        if width == 0 {
            return Err(PyValueError::new_err("width must be positive"));
        }
        let array = arrow::array::make_array(texts.0);
        let col = StringColumn::from_array(&array, "texts")?;
        Ok(py.detach(|| self.scan_string_column(&col, width, max_doc_chars)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive_window_hashes(stream: &str, width: usize) -> Vec<u64> {
        let codes: Vec<u32> = stream.chars().map(|c| c as u32).collect();
        if codes.len() < width {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(codes.len() - width + 1);
        for window in codes.windows(width) {
            let mut h = 0u64;
            for &c in window {
                h = h.wrapping_mul(MULTIPLIER).wrapping_add(c as u64);
            }
            out.push(h);
        }
        out
    }

    fn whole_string_unicode_stream(text: &str) -> String {
        let mut scratch = String::new();
        let mut out = String::new();
        emit_unicode_slice(text, &mut scratch, &mut |code| {
            if let Some(c) = char::from_u32(code) {
                out.push(c);
            }
        });
        out
    }

    #[test]
    fn rolling_window_matches_naive_on_ascii_and_unicode() {
        for text in [
            "thestylomastoidforamenwillcauseipsilateralpalsy",
            "她把杯子清洗了就去她把杯子清洗了就去杯子被她清洗了",
            "short",
            "0123456789abcdefghij",
            "αβγδεζηθικλμνξοπρστυφχψω12345",
        ] {
            for width in [1, 5, 20] {
                let mut got = Vec::new();
                if width == WINDOW {
                    let mut win = RollingWindow20::new();
                    for c in text.chars() {
                        if let Some(h) = win.push(c as u32) {
                            got.push(h);
                        }
                    }
                } else {
                    let mut win = RollingWindow::new(width);
                    for c in text.chars() {
                        if let Some(h) = win.push(c as u32) {
                            got.push(h);
                        }
                    }
                }
                assert_eq!(got, naive_window_hashes(text, width), "{text} w={width}");
            }
        }
    }

    #[test]
    fn text_stream_handles_latex_nfkc_and_final_sigma() {
        assert_eq!(
            decon_text_stream("**What is $\\frac{1}{3}$ of 12?**"),
            "whatis13of12"
        );
        assert_eq!(decon_text_stream("\u{ff31}\u{ff11}: \u{ff21}"), "q1a");
        // Fullwidth `\frac` NFKC-folds to `\frac` and is then stripped as a LaTeX command.
        assert_eq!(
            decon_text_stream("\u{ff3c}\u{ff46}\u{ff52}\u{ff41}\u{ff43}12"),
            "12"
        );
        // Double backslash before LaTeX command still strips `\alpha`.
        assert_eq!(decon_text_stream("x\\\\alpha y"), "xy");
        // Greek final sigma matches Python `str.lower()`, including across Case_Ignorable ASCII punctuation.
        assert_eq!(decon_text_stream("\u{0391}\u{03a3}"), "\u{03b1}\u{03c2}");
        assert_eq!(
            decon_text_stream("\u{0391}\u{03a3}.\u{0391}"),
            "\u{03b1}\u{03c3}\u{03b1}"
        );
        assert_eq!(decon_text_stream("\u{0391}'.:\u{03a3}"), "\u{03b1}\u{03c2}");
        // Dotted capital I (`İ`) lowercases to `i` + combining dot; combining mark is stripped.
        assert_eq!(decon_text_stream("\u{0130}x"), "ix");
        // Other_Alphabetic marks (`Mn`/`Mc`) and symbols (`So`) are excluded like Python `\W`.
        assert_eq!(decon_text_stream("\u{0b47}\u{0b3e}\u{05b0}\u{1f150}"), "");
        // Chunked ASCII/Unicode path matches whole-string Unicode normalization exactly.
        let mixed = "Intro: \u{0391}\u{03a3} — e\u{0301} \\frac{1}{2} \u{ff3c}\u{ff46}\u{ff52}\u{ff41}\u{ff43} \u{1100}\u{1161}\u{11a8} \u{0b47}\u{0b3e} plain ASCII words 123!";
        assert_eq!(decon_text_stream(mixed), whole_string_unicode_stream(mixed));
    }

    #[test]
    fn json_unescaped_handles_escapes_and_surrogate_pairs() {
        assert_eq!(
            json_unescaped_if_changed(r#"a\nb\tc\rd\"e\/f\\g"#).as_deref(),
            Some("a b c d\"e/f\\g")
        );
        assert_eq!(
            json_unescaped_if_changed(r"\u0020\u0041").as_deref(),
            Some(" A")
        );
        // Surrogate pair for U+1F600 (😀)
        assert_eq!(
            json_unescaped_if_changed(r"\uD83D\uDE00").as_deref(),
            Some("😀")
        );
        // Lone surrogates become replacement character
        assert_eq!(
            json_unescaped_if_changed(r"\uD83D").as_deref(),
            Some("\u{FFFD}")
        );
        assert_eq!(
            json_unescaped_if_changed(r"\uDE00").as_deref(),
            Some("\u{FFFD}")
        );
        // Non-JSON escape returns None (unchanged)
        assert_eq!(json_unescaped_if_changed(r"\alpha"), None);
    }

    #[test]
    fn scan_readings_finds_plain_once_and_twice_escaped_keys() {
        let item = "Which planet of the solar system has the most moons in total?";
        let stream = decon_text_stream(item);
        let hashes = naive_window_hashes(&stream, WINDOW);
        let key = hashes[10];
        let table = DeconKeyTable::from_unique(vec![key]);

        assert_eq!(
            table.scan_readings(&format!("intro {item} outro"), WINDOW),
            vec![0]
        );
        let once = r#"{"text": "Which planet of\nthe solar system has the most moons"}"#;
        assert_eq!(table.scan_readings(once, WINDOW), vec![0]);
        let twice =
            r#"{"row": "{\"text\": \"Which planet of\\nthe solar system has the most moons\"}"}"#;
        assert_eq!(table.scan_readings(twice, WINDOW), vec![0]);
        assert!(table
            .scan_readings("unrelated weather forecast text", WINDOW)
            .is_empty());
    }

    #[test]
    fn stream_with_offsets_matches_full_binary_search() {
        let cases = [
            "word \\frac{1}{2} e\u{0301} \u{1100}\u{1161}\u{11a8} \u{0b47}\u{0b3e} \u{ff3c}\u{ff46}\u{ff52}\u{ff41}\u{ff43} \u{fb01}x \u{0391}\u{03a3} \u{0130} \\\\alpha \u{6570}\u{5b66}",
            "\u{ff3c}\u{ff46}\u{ff52}\u{ff41}\u{ff43}e\u{0301}\\alpha",
            "\\e\u{0301}\u{0323}x",
            "\\e\u{030b}\u{0323}x",
            "\\e\u{030b}\u{0301}\u{0323}x",
            "\\a\u{0302}\u{0323}x",
            "\u{0391}\u{03a3}.\u{0391}",
            "\\aaaaaaaaa Which planet?",
            "\u{00a9} intro abcdefghij outro",
        ];
        for text in cases {
            let (stream, offsets) = stream_with_offsets_impl(text);
            assert_eq!(stream, decon_text_stream(text));
            assert_eq!(stream.chars().count(), offsets.len());
            let chars: Vec<char> = text.chars().collect();
            for (pos, &got) in offsets.iter().enumerate() {
                let mut low = 0usize;
                let mut high = chars.len();
                while low < high {
                    let mid = (low + high) / 2;
                    let prefix: String = chars[..mid].iter().collect();
                    if decon_text_stream(&prefix).chars().count() > pos {
                        high = mid;
                    } else {
                        low = mid + 1;
                    }
                }
                assert_eq!(got as usize, low, "mismatch at pos {pos} for {text:?}");
            }
        }
    }
}
