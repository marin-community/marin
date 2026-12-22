use crate::hashing::HashAlgorithm;
use arrow::array::{
    Array, ArrayRef, Int64Builder, LargeStringArray, ListBuilder, RecordBatch, StringArray,
    StringBuilder, StringViewArray, StructArray,
};
use arrow::compute::cast;
use arrow::datatypes::{DataType, Field, Fields, Schema};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use std::sync::Arc;

pub struct SubSpan<'a> {
    pub text: &'a str,
    pub start: i64,
    pub end: i64,
}

pub fn split_paragraphs_str(text: &str) -> impl Iterator<Item = SubSpan<'_>> {
    let mut offset = 0;
    text.split('\n').map(move |para| {
        let len = para.len();
        let start = offset;
        offset += len + 1; // +1 for the newline
        SubSpan {
            text: para,
            start: start as i64,
            end: (start + len) as i64,
        }
    })
}

/// Zero-copy view over an Arrow string column (`Utf8`, `LargeUtf8`, or `Utf8View`),
/// falling back to a single cast only for non-string types (e.g. dictionary-encoded strings).
pub enum StringColumn {
    Utf8(StringArray),
    LargeUtf8(LargeStringArray),
    Utf8View(StringViewArray),
}

impl StringColumn {
    pub fn from_batch(batch: &RecordBatch, name: &str) -> PyResult<Self> {
        let col = batch
            .column_by_name(name)
            .ok_or_else(|| PyValueError::new_err(format!("Column '{}' missing", name)))?;
        Self::from_array(col, name)
    }

    pub fn from_array(col: &ArrayRef, name: &str) -> PyResult<Self> {
        if let Some(arr) = col.as_any().downcast_ref::<StringArray>() {
            return Ok(Self::Utf8(arr.clone()));
        }
        if let Some(arr) = col.as_any().downcast_ref::<LargeStringArray>() {
            return Ok(Self::LargeUtf8(arr.clone()));
        }
        if let Some(arr) = col.as_any().downcast_ref::<StringViewArray>() {
            return Ok(Self::Utf8View(arr.clone()));
        }
        let casted = cast(col, &DataType::Utf8).map_err(|e| {
            PyValueError::new_err(format!("Failed to cast column '{}': {}", name, e))
        })?;
        let arr = casted
            .as_any()
            .downcast_ref::<StringArray>()
            .ok_or_else(|| {
                PyValueError::new_err(format!("Column '{}' is not Utf8 after cast", name))
            })?;
        Ok(Self::Utf8(arr.clone()))
    }

    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::Utf8(a) => a.len(),
            Self::LargeUtf8(a) => a.len(),
            Self::Utf8View(a) => a.len(),
        }
    }

    #[inline]
    pub fn value(&self, index: usize) -> Option<&str> {
        match self {
            Self::Utf8(arr) => arr.is_valid(index).then(|| arr.value(index)),
            Self::LargeUtf8(arr) => arr.is_valid(index).then(|| arr.value(index)),
            Self::Utf8View(arr) => arr.is_valid(index).then(|| arr.value(index)),
        }
    }

    /// Approximate total UTF-8 byte length across all rows (for builder pre-allocation).
    pub fn approx_data_bytes(&self) -> usize {
        match self {
            Self::Utf8(arr) => arr.values().len(),
            Self::LargeUtf8(arr) => arr.values().len(),
            Self::Utf8View(arr) => arr.data_buffers().iter().map(|buf| buf.len()).sum(),
        }
    }
}

pub fn hash_array(col: &StringColumn, algo: &HashAlgorithm) -> PyResult<Arc<StringArray>> {
    let mut builder = StringBuilder::with_capacity(col.len(), col.len() * algo.hex_len());
    let mut hex_buf = [0u8; 128];
    for i in 0..col.len() {
        if let Some(text) = col.value(i) {
            builder.append_value(algo.hash_to_hex_buf(text.as_bytes(), &mut hex_buf));
        } else {
            builder.append_null();
        }
    }
    Ok(Arc::new(builder.finish()))
}

pub fn add_column(batch: &RecordBatch, name: &str, col: Arc<dyn Array>) -> PyResult<RecordBatch> {
    let mut fields: Vec<Arc<Field>> = batch.schema().fields().iter().cloned().collect();
    fields.push(Arc::new(Field::new(name, col.data_type().clone(), true)));

    let mut columns = batch.columns().to_vec();
    columns.push(col);

    let schema = Arc::new(Schema::new(Fields::from(fields)));
    RecordBatch::try_new(schema, columns).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

pub fn select_columns(batch: &RecordBatch, columns: &[String]) -> PyResult<RecordBatch> {
    let indices: Vec<usize> = columns
        .iter()
        .map(|name| batch.schema().index_of(name))
        .collect::<Result<_, _>>()
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    batch
        .project(&indices)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

pub fn split_paragraphs(
    text_col: &StringColumn,
    id_col: &StringColumn,
) -> PyResult<(Arc<StringArray>, Arc<StructArray>, Arc<StringArray>)> {
    let est_paras = text_col.len().saturating_mul(8);
    let mut para_text_builder =
        StringBuilder::with_capacity(est_paras, text_col.approx_data_bytes());
    let mut span_builder = ListBuilder::with_capacity(
        Int64Builder::with_capacity(est_paras.saturating_mul(2)),
        est_paras,
    );
    let mut doc_id_builder =
        StringBuilder::with_capacity(est_paras, id_col.approx_data_bytes().saturating_mul(8));

    for i in 0..text_col.len() {
        let Some(text) = text_col.value(i) else {
            continue;
        };
        let doc_id = id_col.value(i).unwrap_or("");

        for span in split_paragraphs_str(text) {
            if !span.text.is_empty() {
                para_text_builder.append_value(span.text);
                span_builder.values().append_slice(&[span.start, span.end]);
                span_builder.append(true);
                doc_id_builder.append_value(doc_id);
            }
        }
    }

    let span_array = Arc::new(span_builder.finish()) as Arc<dyn Array>;
    let span_struct = StructArray::from(vec![(
        Arc::new(Field::new("span", span_array.data_type().clone(), false)),
        span_array,
    )]);

    Ok((
        Arc::new(para_text_builder.finish()),
        Arc::new(span_struct),
        Arc::new(doc_id_builder.finish()),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hash_array_zero_copy_matches_across_utf8_large_utf8_and_view() {
        let inputs = [Some("hello"), None, Some("world"), Some("")];
        let a_utf8: ArrayRef = Arc::new(StringArray::from(inputs.to_vec()));
        let a_large: ArrayRef = Arc::new(LargeStringArray::from(inputs.to_vec()));
        let a_view: ArrayRef = Arc::new(StringViewArray::from(inputs.to_vec()));

        for algo in [
            HashAlgorithm::Xxh3_128,
            HashAlgorithm::Xxh3_64,
            HashAlgorithm::Blake2b,
        ] {
            let expected =
                hash_array(&StringColumn::from_array(&a_utf8, "t").unwrap(), &algo).unwrap();
            let got_large =
                hash_array(&StringColumn::from_array(&a_large, "t").unwrap(), &algo).unwrap();
            let got_view =
                hash_array(&StringColumn::from_array(&a_view, "t").unwrap(), &algo).unwrap();
            assert_eq!(expected.as_ref(), got_large.as_ref());
            assert_eq!(expected.as_ref(), got_view.as_ref());
            assert!(expected.is_null(1));
            assert_eq!(expected.value(0).len(), algo.hex_len());
        }
    }

    #[test]
    fn split_paragraphs_tracks_byte_spans_and_skips_empty_lines() {
        let texts: ArrayRef = Arc::new(LargeStringArray::from(vec![
            Some("alpha\n\nbeta"),
            None,
            Some("gamma"),
        ]));
        let ids: ArrayRef = Arc::new(StringViewArray::from(vec![
            Some("d0"),
            Some("d1"),
            Some("d2"),
        ]));
        let (paras, spans, doc_ids) = split_paragraphs(
            &StringColumn::from_array(&texts, "text").unwrap(),
            &StringColumn::from_array(&ids, "id").unwrap(),
        )
        .unwrap();

        let para_vec: Vec<&str> = (0..paras.len()).map(|i| paras.value(i)).collect();
        let id_vec: Vec<&str> = (0..doc_ids.len()).map(|i| doc_ids.value(i)).collect();
        assert_eq!(para_vec, vec!["alpha", "beta", "gamma"]);
        assert_eq!(id_vec, vec!["d0", "d0", "d2"]);
        assert_eq!(spans.len(), 3);
    }
}
