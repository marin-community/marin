//! Row-group pruning for `contains(data, needle)` via per-segment trigram
//! sections in `.fidx` bundles.
//!
//! The provider delegates the scan to DataFusion as usual, then this module
//! *injects* a `ParquetAccessPlan` into each `PartitionedFile`: the parquet
//! opener composes our per-row-group skips with its existing range / min-max /
//! bloom pruning (`datafusion-datasource-parquet/src/opener.rs`). Our skips are
//! applied first, so the controller `key =` band prune still happens — the
//! trigram prune only removes *more* row groups, never fewer.
//!
//! Safety: substring conjuncts and same-column disjunctions preserve their
//! boolean structure. A disjunction with an unsupported branch is left
//! unpruned, so rows satisfying that branch cannot disappear. The pushdown stays
//! `Inexact`, so DataFusion keeps a `FilterExec` that re-checks the predicate
//! exactly — a kept row group that doesn't actually match (Bloom false positive,
//! or trigrams split across rows) is filtered there, not returned.
//!
//! A `LIKE` pattern contributes every literal run between its wildcards, since
//! `%` and `_` only insert characters *between* those runs: `%a%b%` requires
//! both `a` and `b`, and `%CUDA\_ERROR%` requires the single run `CUDA_ERROR`.
//! `NOT LIKE`, `ILIKE`, and an explicit `ESCAPE` char are left unpruned — none of
//! them imply the runs appear verbatim under the parse used here.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use datafusion::logical_expr::{BinaryExpr, Expr, Like, Operator};
use datafusion::physical_plan::ExecutionPlan;
use datafusion::scalar::ScalarValue;
use datafusion_datasource_parquet::ParquetAccessPlan;
use parquet::arrow::arrow_reader::{RowSelection, RowSelector};
use regex_syntax::hir::{Hir, HirKind};
use regex_syntax::Parser;

use crate::indices::trigram::needle_trigrams;
use crate::indices::{IndexRegistry, SegmentArtifacts};

/// An inclusive key range constraining a single column, distilled from a query's
/// top-level conjuncts. Used to scope which segments' index sections are read: a
/// segment whose key band can't overlap this range is pruned by the parquet key
/// statistics anyway, so its blooms are never loaded.
///
/// Bounds are conservatively widened to *inclusive* (a strict `<` is treated as
/// `<=`): widening can only keep a borderline segment in scope, never wrongly
/// drop one — and skipping is a pure I/O optimization, so the safe direction is
/// to over-include.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct StringRange {
    pub lo: Option<Vec<u8>>,
    pub hi: Option<Vec<u8>>,
}

/// Eliminate whole segments whose advertised trigram bundle proves that no row
/// can satisfy the required string predicates. Missing or uncached artifacts
/// keep the segment, so this remains a fail-open optimization.
pub fn plan_segments(
    segment_paths: &[String],
    needles: &HashMap<String, SubstringPredicate>,
    key_ranges: &HashMap<String, StringRange>,
    indices: &IndexRegistry,
    artifacts: &SegmentArtifacts,
) -> SegmentPruning {
    let mut masks = HashMap::new();
    let columns = ordered_trigram_needles(needles, key_ranges);
    if columns.is_empty() {
        return SegmentPruning {
            paths: segment_paths.to_vec(),
            masks,
        };
    }

    let mut pruned = 0usize;
    let retained = segment_paths
        .iter()
        .filter(|path| {
            let Some(segment_artifacts) = artifacts.get(path.as_str()) else {
                return true;
            };
            let Some(segment) = indices.open_summary(segment_artifacts) else {
                return true;
            };
            let key_column = segment.header.sections.iter().find_map(|section| {
                crate::indices::parse_trigram_coverage(&section.coverage)
                    .filter(|coverage| !coverage.key_column.is_empty())
                    .map(|coverage| coverage.key_column)
            });
            let mut segment_columns = columns.clone();
            segment_columns.sort_by_key(|(column, _)| key_column.as_deref() != Some(*column));
            let mut combined: Option<Vec<bool>> = None;
            let mut span_rows = None;
            for (column, needle_sets) in &segment_columns {
                let Some((coverage, index)) = indices.summary_trigram(&segment, column) else {
                    continue;
                };
                if !coverage.key_column.is_empty()
                    && key_ranges.get(&coverage.key_column).is_some_and(|range| {
                        !coverage.key_band_overlaps(range.lo.as_deref(), range.hi.as_deref())
                    })
                {
                    pruned += 1;
                    return false;
                }
                if span_rows.is_some_and(|rows| rows != coverage.span_rows)
                    || combined
                        .as_ref()
                        .is_some_and(|mask| mask.len() != coverage.span_count as usize)
                {
                    return true;
                }
                span_rows = Some(coverage.span_rows);
                let mask = combined.get_or_insert_with(|| vec![true; coverage.span_count as usize]);
                for (keep, matches) in mask
                    .iter_mut()
                    .zip(needle_sets.keep_mask(&index, coverage.span_count as usize))
                {
                    *keep &= matches;
                }
                if mask.iter().all(|keep| !keep) {
                    pruned += 1;
                    return false;
                }
            }
            if let (Some(keep), Some(span_rows)) = (combined, span_rows) {
                if keep.iter().any(|&keep| !keep) {
                    masks.insert(
                        path.to_string(),
                        SpanMask {
                            keep,
                            span_rows: span_rows as usize,
                        },
                    );
                }
            }
            true
        })
        .cloned()
        .collect();
    if pruned > 0 {
        tracing::debug!(segments_pruned = pruned, "trigram segment prune");
    }
    SegmentPruning {
        paths: retained,
        masks,
    }
}

/// Selected segments and their query-owned masks. Retaining masks avoids a
/// second sweep through an index working set larger than the shared cache.
pub struct SegmentPruning {
    pub paths: Vec<String>,
    masks: HashMap<String, SpanMask>,
}

struct SpanMask {
    keep: Vec<bool>,
    span_rows: usize,
}

/// Attach the masks already computed before source planning.
pub fn apply_pruning(
    plan: Arc<dyn ExecutionPlan>,
    pruning: &SegmentPruning,
    indices: &IndexRegistry,
) -> Arc<dyn ExecutionPlan> {
    rewrite_file_groups(plan, &access_plans(pruning, indices))
}

fn access_plans(
    pruning: &SegmentPruning,
    indices: &IndexRegistry,
) -> HashMap<String, ParquetAccessPlan> {
    pruning
        .masks
        .iter()
        .filter_map(|(path, mask)| {
            let (_, rows) = indices.source_layout(Path::new(path))?;
            let access = span_access_plan(&mask.keep, mask.span_rows, &rows)?;
            let basename = Path::new(path).file_name()?.to_str()?.to_string();
            Some((basename, access))
        })
        .collect()
}

pub(crate) fn ordered_trigram_needles<'a>(
    needles: &'a HashMap<String, SubstringPredicate>,
    key_ranges: &HashMap<String, StringRange>,
) -> Vec<(&'a str, &'a SubstringPredicate)> {
    let mut columns: Vec<_> = needles
        .iter()
        .map(|(column, predicate)| (column.as_str(), predicate))
        .collect();
    columns.sort_by_key(|(column, _)| (!key_ranges.contains_key(*column), *column));
    columns
}

/// A literal a column must contain, with its distinct trigrams. The query
/// decomposes it once, and each segment only checks the trigrams against its
/// blooms.
#[derive(Debug, Clone)]
pub struct Needle {
    text: String,
    trigrams: Vec<[u8; 3]>,
}

impl Needle {
    /// `None` for a literal shorter than
    /// [`MIN_TRIGRAM_LEN`](crate::indices::trigram::MIN_TRIGRAM_LEN), which cannot prune.
    pub fn new(text: String) -> Option<Self> {
        let trigrams = needle_trigrams(&text)?;
        Some(Self { text, trigrams })
    }

    pub fn text(&self) -> &str {
        &self.text
    }
}

/// Required substrings, preserving conjunction and disjunction on one column.
#[derive(Debug, Clone)]
pub enum SubstringPredicate {
    Contains(Vec<Needle>),
    And(Vec<Self>),
    Or(Vec<Self>),
}

impl SubstringPredicate {
    pub(crate) fn keep_mask(
        &self,
        index: &crate::indices::trigram::ColumnIndex,
        spans: usize,
    ) -> Vec<bool> {
        match self {
            Self::Contains(needles) => {
                let mut keep = vec![true; spans];
                for needle in needles {
                    for (keep, matches) in
                        keep.iter_mut().zip(index.keep_mask_for(&needle.trigrams))
                    {
                        *keep &= matches;
                    }
                }
                keep
            }
            Self::And(branches) | Self::Or(branches) => {
                let conjunction = matches!(self, Self::And(_));
                let mut keep = vec![conjunction; spans];
                for branch in branches {
                    for (keep, matches) in keep.iter_mut().zip(branch.keep_mask(index, spans)) {
                        if conjunction {
                            *keep &= matches;
                        } else {
                            *keep |= matches;
                        }
                    }
                }
                keep
            }
        }
    }
}

/// Inclusive per-column key ranges implied by a query's top-level conjuncts.
///
/// Walks `filters` (descending through top-level `AND`s) for `column <cmp>
/// <utf8 literal>` comparisons — including the `key >= P AND key < succ(P)`
/// bounds the [`crate::query::optimizer::PrefixRangeRewrite`] synthesizes from a
/// `prefix`/`LIKE`/anchored-regex predicate — and folds them into one inclusive
/// `[lo, hi]` per column (lo = greatest lower bound, hi = least upper bound).
/// Pure expr inspection, no I/O.
pub fn string_column_ranges(filters: &[Expr]) -> HashMap<String, StringRange> {
    let mut out: HashMap<String, StringRange> = HashMap::new();
    for f in filters {
        collect_ranges(f, &mut out);
    }
    out
}

/// Accumulate `column <cmp> literal` bounds from `expr`, descending through
/// top-level conjunctions so a single `AND`-chained predicate contributes each
/// of its comparisons.
fn collect_ranges(expr: &Expr, out: &mut HashMap<String, StringRange>) {
    match expr {
        Expr::BinaryExpr(be) if be.op == Operator::And => {
            collect_ranges(&be.left, out);
            collect_ranges(&be.right, out);
        }
        Expr::BinaryExpr(be) => {
            if let Some((column, op, value)) = col_literal_comparison(be) {
                apply_bound(out.entry(column).or_default(), op, value);
            }
        }
        _ => {}
    }
}

/// Normalize a `column <cmp> utf8-literal` (or the mirrored `literal <cmp>
/// column`) comparison to `(column, op, literal_bytes)` with `op` oriented as
/// `column <op> literal`. `None` for anything else.
fn col_literal_comparison(be: &BinaryExpr) -> Option<(String, Operator, Vec<u8>)> {
    if let Expr::Column(c) = be.left.as_ref() {
        if let Some(v) = utf8_literal(&be.right) {
            return Some((c.name.clone(), be.op, v.into_bytes()));
        }
    }
    if let Expr::Column(c) = be.right.as_ref() {
        if let Some(v) = utf8_literal(&be.left) {
            return Some((c.name.clone(), flip_comparison(be.op)?, v.into_bytes()));
        }
    }
    None
}

/// Mirror a comparison operator for `literal <op> column` ⇒ `column <flipped>
/// literal`. `None` for non-orderings (so they don't constrain the range).
fn flip_comparison(op: Operator) -> Option<Operator> {
    match op {
        Operator::Lt => Some(Operator::Gt),
        Operator::LtEq => Some(Operator::GtEq),
        Operator::Gt => Some(Operator::Lt),
        Operator::GtEq => Some(Operator::LtEq),
        Operator::Eq => Some(Operator::Eq),
        _ => None,
    }
}

/// Fold one `column <op> value` bound into `range`, tightening to the
/// intersection (greatest lower / least upper). Strictness is dropped — the
/// bounds stay inclusive (see [`StringRange`]).
fn apply_bound(range: &mut StringRange, op: Operator, value: Vec<u8>) {
    let tighten_lo = |lo: &mut Option<Vec<u8>>, v: Vec<u8>| {
        if lo.as_deref().is_none_or(|cur| v.as_slice() > cur) {
            *lo = Some(v);
        }
    };
    let tighten_hi = |hi: &mut Option<Vec<u8>>, v: Vec<u8>| {
        if hi.as_deref().is_none_or(|cur| v.as_slice() < cur) {
            *hi = Some(v);
        }
    };
    match op {
        Operator::Eq => {
            tighten_lo(&mut range.lo, value.clone());
            tighten_hi(&mut range.hi, value);
        }
        Operator::Gt | Operator::GtEq => tighten_lo(&mut range.lo, value),
        Operator::Lt | Operator::LtEq => tighten_hi(&mut range.hi, value),
        _ => {}
    }
}

/// The needles [`substring_needles_by_column`] would apply to `column`.
#[cfg(test)]
fn substring_needles(filters: &[Expr], column: &str) -> Vec<String> {
    match substring_needles_by_column(filters).remove(column) {
        Some(SubstringPredicate::Contains(needles)) => needles
            .iter()
            .map(|needle| needle.text().to_string())
            .collect(),
        _ => Vec::new(),
    }
}

/// Substring needles grouped by the column each constrains, from every top-level
/// `contains(col, lit)` / `col LIKE '%lit%'` / `regexp_matches(col, pattern)`
/// conjunct, keeping the literals long enough to decompose into at least one
/// trigram (`>= MIN_TRIGRAM_LEN`).
///
/// Same-column AND/OR structure is preserved. An unsupported alternative
/// declines the whole disjunction, retaining rows that satisfy that branch.
///
/// Pure expr inspection (no I/O) — the provider calls this on the hot path to
/// decide (cheaply) whether the substring prune applies at all before touching
/// any bundle. A column the query constrains but a given segment's bundle does
/// not index is simply ignored when that segment is pruned.
pub fn substring_needles_by_column(filters: &[Expr]) -> HashMap<String, SubstringPredicate> {
    let mut out = HashMap::new();
    for filter in filters {
        collect_substrings(filter, &mut out);
    }
    out
}

fn collect_substrings(expr: &Expr, out: &mut HashMap<String, SubstringPredicate>) {
    if let Expr::BinaryExpr(binary) = expr {
        if binary.op == Operator::And {
            collect_substrings(&binary.left, out);
            collect_substrings(&binary.right, out);
            return;
        }
    }
    if let Some((column, predicate)) = substring_predicate(expr) {
        if let Some(previous) = out.remove(&column) {
            out.insert(column, SubstringPredicate::And(vec![previous, predicate]));
        } else {
            out.insert(column, predicate);
        }
    }
}

fn substring_predicate(expr: &Expr) -> Option<(String, SubstringPredicate)> {
    if let Expr::BinaryExpr(binary) = expr {
        if binary.op == Operator::Eq {
            let (column, _, value) = col_literal_comparison(binary)?;
            let needle = Needle::new(String::from_utf8(value).ok()?)?;
            return Some((column, SubstringPredicate::Contains(vec![needle])));
        }
        if matches!(binary.op, Operator::And | Operator::Or) {
            let (left_column, left) = substring_predicate(&binary.left)?;
            let (right_column, right) = substring_predicate(&binary.right)?;
            if left_column != right_column {
                return None;
            }
            let branches = vec![left, right];
            return Some((
                left_column,
                if binary.op == Operator::And {
                    SubstringPredicate::And(branches)
                } else {
                    SubstringPredicate::Or(branches)
                },
            ));
        }
    }
    let (column, needles) = substring_column_needles(expr)?;
    let needles: Vec<_> = needles.into_iter().filter_map(Needle::new).collect();
    if needles.is_empty() {
        return None;
    }
    Some((column, SubstringPredicate::Contains(needles)))
}

/// `Some((column, needles))` if `expr` constrains some column to contain literal
/// substrings — all of them, since they are ANDed: `contains(<col>, <utf8
/// literal>)`, the literal runs of a `<col> LIKE` pattern (see
/// [`like_column_needles`]), or the literals required by a regex match.
fn substring_column_needles(expr: &Expr) -> Option<(String, Vec<String>)> {
    match expr {
        Expr::ScalarFunction(sf) => scalar_function_needles(sf),
        Expr::Like(like) => like_column_needles(like),
        _ => None,
    }
}

fn scalar_function_needles(
    sf: &datafusion::logical_expr::expr::ScalarFunction,
) -> Option<(String, Vec<String>)> {
    if sf.args.len() != 2 {
        return None;
    }
    let Expr::Column(col) = &sf.args[0] else {
        return None;
    };
    let value = utf8_literal(&sf.args[1])?;
    match sf.func.name() {
        "contains" | "prefix" => Some((col.name.clone(), vec![value])),
        "regexp_matches" => Some((col.name.clone(), regex_required_literals(&value))),
        _ => None,
    }
}

/// Literal byte strings that every match of `pattern` must contain.
///
/// The HIR has already resolved escapes and flags. Literals beneath optional
/// repetition are discarded, while alternation keeps only literals required by
/// every branch. Returning too few literals only loses an optimization;
/// returning one that is not required could incorrectly prune matching rows.
fn regex_required_literals(pattern: &str) -> Vec<String> {
    let Ok(hir) = Parser::new().parse(pattern) else {
        return Vec::new();
    };
    required_hir_literals(&hir)
        .into_iter()
        .filter_map(|literal| String::from_utf8(literal).ok())
        .collect()
}

fn required_hir_literals(hir: &Hir) -> Vec<Vec<u8>> {
    match hir.kind() {
        HirKind::Literal(literal) => vec![literal.0.to_vec()],
        HirKind::Capture(capture) => required_hir_literals(&capture.sub),
        HirKind::Repetition(repetition) if repetition.min > 0 => {
            required_hir_literals(&repetition.sub)
        }
        HirKind::Concat(parts) => parts.iter().flat_map(required_hir_literals).collect(),
        HirKind::Alternation(branches) => {
            let Some((first, rest)) = branches.split_first() else {
                return Vec::new();
            };
            let mut required = required_hir_literals(first);
            for branch in rest {
                let branch_required = required_hir_literals(branch);
                required.retain(|literal| branch_required.contains(literal));
            }
            required
        }
        HirKind::Empty | HirKind::Class(_) | HirKind::Look(_) | HirKind::Repetition(_) => {
            Vec::new()
        }
    }
}

/// `Some((column, needles))` if `like` is `<column> LIKE '<pattern>'`, where
/// `needles` are the pattern's literal runs (see [`like_literal_runs`]). Every
/// run is a substring of any matching value, so requiring all of them is sound.
///
/// `NOT LIKE` and `ILIKE` return `None`: a negated match implies nothing about
/// the runs, and a case-insensitive one can match bytes the trigrams never saw.
/// An explicit `ESCAPE` char also returns `None`, because it redefines the
/// escape that [`like_literal_runs`] resolves.
fn like_column_needles(like: &Like) -> Option<(String, Vec<String>)> {
    if like.negated || like.case_insensitive || like.escape_char.is_some() {
        return None;
    }
    let Expr::Column(col) = like.expr.as_ref() else {
        return None;
    };
    let pattern = utf8_literal(&like.pattern)?;
    Some((col.name.clone(), like_literal_runs(&pattern)))
}

/// The literal runs of a `LIKE` pattern, in order.
///
/// `%` (any sequence) and `_` (any single character) end a run, and `\` escapes
/// the next character into the current one — so `%CUDA\_ERROR%` is the single run
/// `CUDA_ERROR`, while the unescaped `%CUDA_ERROR%` is the two runs `CUDA` and
/// `ERROR`. A trailing `\` is a literal backslash. This mirrors how the arrow
/// `LIKE` kernel compiles a pattern with no explicit escape character; the
/// [`crate::query`] tests pin the two against each other.
fn like_literal_runs(pattern: &str) -> Vec<String> {
    let mut runs = Vec::new();
    let mut run = String::new();
    let mut chars = pattern.chars();
    while let Some(c) = chars.next() {
        match c {
            '%' | '_' if !run.is_empty() => runs.push(std::mem::take(&mut run)),
            '%' | '_' => {}
            '\\' => run.push(chars.next().unwrap_or('\\')),
            c => run.push(c),
        }
    }
    if !run.is_empty() {
        runs.push(run);
    }
    runs
}

/// The string value of a Utf8 / LargeUtf8 / Utf8View literal, else `None`.
fn utf8_literal(expr: &Expr) -> Option<String> {
    match expr {
        Expr::Literal(ScalarValue::Utf8(Some(s)), _)
        | Expr::Literal(ScalarValue::LargeUtf8(Some(s)), _)
        | Expr::Literal(ScalarValue::Utf8View(Some(s)), _) => Some(s.clone()),
        _ => None,
    }
}

/// Per-segment access plans keyed by file basename (unique within a namespace).
///
/// A segment contributes an entry only when its trigram section loads, aligns with the
/// parquet's row-group count, and the needles actually prune at least one row
/// group. Everything else (missing/stale/corrupt section, short needle, key band
/// out of scope, nothing pruned) is skipped — the file then scans unpruned,
/// which is correct.
///
/// Bundle reads go through the registry's shared parsed-section cache, so a repeated
/// query reuses parsed blooms and resident bytes stay within the configured
/// budget.
#[cfg(test)]
fn build_access_plans(
    segment_paths: &[String],
    needles: &HashMap<String, SubstringPredicate>,
    key_ranges: &HashMap<String, StringRange>,
    indices: &IndexRegistry,
    artifacts: &SegmentArtifacts,
) -> HashMap<String, ParquetAccessPlan> {
    access_plans(
        &plan_segments(segment_paths, needles, key_ranges, indices, artifacts),
        indices,
    )
}

/// Turn a per-span keep mask into a row-group access plan.
///
/// Spans and row groups both partition the segment's rows in order but at
/// different strides, so a row group can be fully kept, fully skipped, or —
/// the case that makes the decoupling worthwhile — partly covered, where it
/// carries a row selection instead. `None` when the spans do not account for
/// exactly the segment's rows, which means the section is stale.
pub(crate) fn span_access_plan(
    keep: &[bool],
    span_rows: usize,
    row_group_rows: &[usize],
) -> Option<ParquetAccessPlan> {
    if span_rows == 0 {
        return None;
    }
    let total_rows: usize = row_group_rows.iter().sum();
    if keep.len() != total_rows.div_ceil(span_rows) {
        return None;
    }
    let mut access = ParquetAccessPlan::new_all(row_group_rows.len());
    let mut row_start = 0usize;
    for (rg, &rows) in row_group_rows.iter().enumerate() {
        if rows == 0 {
            row_start += rows;
            continue;
        }
        let spans = (row_start / span_rows)..=((row_start + rows - 1) / span_rows);
        if spans.clone().all(|s| keep[s]) {
            row_start += rows;
            continue;
        }
        if spans.clone().all(|s| !keep[s]) {
            access.skip(rg);
            row_start += rows;
            continue;
        }
        // Partly covered: walk this row group's rows span by span, emitting one
        // selector per run. Selectors are in row-group-local coordinates.
        let mut selectors: Vec<RowSelector> = Vec::new();
        for span in spans {
            let span_begin = span * span_rows;
            let begin = span_begin.max(row_start);
            let end = (span_begin + span_rows).min(row_start + rows);
            let run = end - begin;
            let selector = if keep[span] {
                RowSelector::select(run)
            } else {
                RowSelector::skip(run)
            };
            match selectors.last_mut() {
                Some(last) if last.skip == selector.skip => last.row_count += run,
                _ => selectors.push(selector),
            }
        }
        access.scan_selection(rg, RowSelection::from(selectors));
        row_start += rows;
    }
    Some(access)
}

/// Rebuild the scan's file groups, attaching each file's access plan as a
/// `PartitionedFile` extension. Non-parquet plans are returned unchanged.
fn rewrite_file_groups(
    plan: Arc<dyn ExecutionPlan>,
    access_plans: &HashMap<String, ParquetAccessPlan>,
) -> Arc<dyn ExecutionPlan> {
    crate::query::file_scan::rewrite_parquet_files(plan, |file| {
        match file
            .object_meta
            .location
            .filename()
            .and_then(|basename| access_plans.get(basename))
        {
            Some(access) => crate::query::file_scan::with_only_extension(file, access.clone()),
            None => file.clone(),
        }
    })
}

#[cfg(test)]
mod tests {
    use std::os::unix::fs::FileExt;

    use datafusion::logical_expr::{col, lit};

    use super::*;
    use crate::indices::format;

    fn scalar_predicate_expr(name: &str, column: &str, value: &str) -> Expr {
        use datafusion::execution::FunctionRegistry;
        use datafusion::logical_expr::expr::ScalarFunction;
        use datafusion::prelude::SessionContext;
        let ctx = SessionContext::new();
        crate::query::udf::register_scalar_udfs(&ctx);
        let udf = ctx.udf(name).unwrap();
        Expr::ScalarFunction(ScalarFunction::new_udf(udf, vec![col(column), lit(value)]))
    }

    /// `contains(data, 'x')` built as a logical expr, mirroring how the planner
    /// represents the UDF call.
    fn contains_expr(column: &str, needle: &str) -> Expr {
        scalar_predicate_expr("contains", column, needle)
    }

    fn regex_expr(column: &str, pattern: &str) -> Expr {
        scalar_predicate_expr("regexp_matches", column, pattern)
    }

    /// `<column> LIKE '<pattern>'` (or `NOT LIKE` / `ILIKE` via the flags).
    fn like_expr(column: &str, pattern: &str, negated: bool, case_insensitive: bool) -> Expr {
        Expr::Like(Like {
            negated,
            expr: Box::new(col(column)),
            pattern: Box::new(lit(pattern)),
            escape_char: None,
            case_insensitive,
        })
    }

    #[test]
    fn extracts_only_top_level_contains_on_indexed_column() {
        let filters = vec![
            contains_expr("data", "Bootstrap completed"),
            contains_expr("source", "stderr"), // wrong column: ignored
            col("seq").gt(lit(5_i64)),         // not a contains: ignored
        ];
        assert_eq!(
            substring_needles(&filters, "data"),
            vec!["Bootstrap completed".to_string()]
        );
    }

    #[test]
    fn contains_under_or_is_not_extracted() {
        // This OR has an unconstrained branch, so its substring alone is unsafe.
        let buried = contains_expr("data", "x").or(col("seq").gt(lit(1_i64)));
        assert!(substring_needles(&[buried], "data").is_empty());
    }

    #[test]
    fn regex_extracts_only_literals_required_by_every_match() {
        assert_eq!(
            substring_needles(&[regex_expr("data", r"rank0.*train/loss")], "data"),
            vec!["rank0", "train/loss"]
        );
        assert_eq!(
            substring_needles(&[regex_expr("data", r"start(?:middle)+end")], "data"),
            vec!["start", "middle", "end"]
        );

        // Optional text and branch-specific text are not guaranteed. The common
        // suffix remains usable, while a case-insensitive literal becomes an HIR
        // class and therefore cannot be checked against case-sensitive trigrams.
        assert_eq!(
            substring_needles(
                &[regex_expr("data", r"(?:foo|bar)(?:optional)?tail")],
                "data"
            ),
            vec!["tail"]
        );
        assert!(substring_needles(&[regex_expr("data", r"(?i)needle")], "data").is_empty());
        assert!(substring_needles(&[regex_expr("data", r"foo|bar")], "data").is_empty());
        assert!(substring_needles(&[regex_expr("data", r"[")], "data").is_empty());
    }

    #[test]
    fn like_extracts_wildcard_framed_substring() {
        // `%lit%`, `lit%`, and `%lit` all imply the value contains `lit`.
        for pattern in [
            "%Bootstrap completed%",
            "Bootstrap completed%",
            "%Bootstrap completed",
        ] {
            assert_eq!(
                substring_needles(&[like_expr("data", pattern, false, false)], "data"),
                vec!["Bootstrap completed".to_string()],
                "pattern {pattern:?}"
            );
        }
    }

    #[test]
    fn like_extracts_every_literal_run() {
        // Wildcards only insert characters between the runs, so each run is
        // required and they are ANDed. An escaped `_` is part of its run; a bare
        // one splits it.
        let cases = [
            ("%abc%def%", vec!["abc", "def"]),
            (r"%CUDA\_ERROR\_OUT%", vec!["CUDA_ERROR_OUT"]),
            ("%CUDA_ERROR%", vec!["CUDA", "ERROR"]),
            ("foo%bar", vec!["foo", "bar"]),
        ];
        for (pattern, expected) in cases {
            assert_eq!(
                substring_needles(&[like_expr("data", pattern, false, false)], "data"),
                expected,
                "pattern {pattern:?}"
            );
        }
    }

    #[test]
    fn like_unsafe_patterns_are_not_extracted() {
        // Each of these would risk a needle the match does not imply, so the
        // prune must decline (scan unpruned) rather than over-prune.
        let unsafe_cases = [
            ("%a_c%", false, false),  // runs too short for a trigram
            ("%a\\c%", false, false), // escape collapses to the 2-byte run `ac`
            ("%%", false, false),     // matches everything: no needle
            ("%abc%", true, false),   // NOT LIKE
            ("%abc%", false, true),   // ILIKE (case-insensitive)
        ];
        for (pattern, negated, case_insensitive) in unsafe_cases {
            assert!(
                substring_needles(
                    &[like_expr("data", pattern, negated, case_insensitive)],
                    "data"
                )
                .is_empty(),
                "pattern {pattern:?} negated={negated} ci={case_insensitive} must not extract"
            );
        }
        // Wrong column is ignored too.
        assert!(
            substring_needles(&[like_expr("source", "%abc%", false, false)], "data").is_empty()
        );
        // An explicit ESCAPE redefines what `\` means, so the run parse no longer
        // describes the pattern.
        let escaped = Expr::Like(Like {
            negated: false,
            expr: Box::new(col("data")),
            pattern: Box::new(lit("%abc!%def%")),
            escape_char: Some('!'),
            case_insensitive: false,
        });
        assert!(substring_needles(&[escaped], "data").is_empty());
    }

    #[test]
    fn short_needles_are_dropped_before_the_blocking_path() {
        // `substring_needles_by_column` filters needles too short to form a
        // trigram, so the provider returns on the hot path without touching a
        // bundle.
        let filters = vec![
            contains_expr("data", "ab"),             // 2 bytes: no trigram
            like_expr("data", "%xy%", false, false), // 2 bytes: no trigram
        ];
        assert!(substring_needles_by_column(&filters).is_empty());
    }

    #[test]
    fn string_column_ranges_folds_conjunct_bounds() {
        // `key >= 'a' AND key < 'b'` is the analyzer's synthesized prefix range
        // shape; the contains() conjunct contributes no range.
        let filters = vec![
            col("key").gt_eq(lit("a")),
            col("key").lt(lit("b")),
            contains_expr("data", "needle here"),
        ];
        let r = string_column_ranges(&filters);
        let band = r.get("key").expect("key range extracted");
        assert_eq!(band.lo.as_deref(), Some(b"a".as_slice()));
        assert_eq!(band.hi.as_deref(), Some(b"b".as_slice()));
        assert!(!r.contains_key("data"));

        // A single AND-chained predicate is descended into.
        let anded = col("key").gt_eq(lit("a")).and(col("key").lt(lit("b")));
        let r2 = string_column_ranges(std::slice::from_ref(&anded));
        assert_eq!(r2.get("key").unwrap().lo.as_deref(), Some(b"a".as_slice()));
        assert_eq!(r2.get("key").unwrap().hi.as_deref(), Some(b"b".as_slice()));

        // `key = 'x'` pins both ends; the mirrored `'m' <= key` orients correctly.
        let eq = string_column_ranges(&[col("key").eq(lit("x"))]);
        assert_eq!(eq.get("key").unwrap().lo.as_deref(), Some(b"x".as_slice()));
        assert_eq!(eq.get("key").unwrap().hi.as_deref(), Some(b"x".as_slice()));
        let mirrored = string_column_ranges(&[lit("m").lt_eq(col("key"))]);
        assert_eq!(
            mirrored.get("key").unwrap().lo.as_deref(),
            Some(b"m".as_slice())
        );
        assert!(mirrored.get("key").unwrap().hi.is_none());
    }

    /// Write two index spans, with the needle in the last row and one key per
    /// span; return the segment path.
    fn write_scoping_segment(
        dir: &std::path::Path,
        first_key: &str,
        last_key: &str,
        needle: &str,
    ) -> String {
        use crate::indices::trigram::SIDECAR_SPAN_ROWS;
        use crate::store::segment::write_segment_to_dir;
        use arrow::array::{Int64Array, StringArray};
        use arrow::datatypes::{DataType, Field, Schema as ArrowSchema};
        use arrow::record_batch::RecordBatch;

        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("seq", DataType::Int64, false),
            Field::new("key", DataType::Utf8, false),
            Field::new("data", DataType::Utf8, false),
        ]));
        let mut data: Vec<String> = (0..SIDECAR_SPAN_ROWS)
            .map(|_| "idle heartbeat ok".to_string())
            .collect();
        data.push(needle.to_string()); // the only row in the second span
        let n = data.len() as i64;
        let mut keys = vec![first_key; SIDECAR_SPAN_ROWS];
        keys.push(last_key);
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from_iter_values(1..=n)),
                Arc::new(StringArray::from(keys)),
                Arc::new(StringArray::from(data)),
            ],
        )
        .unwrap();
        let (path, _) = write_segment_to_dir(dir, 1, 1, &batch).unwrap();
        crate::indices::write_segment_index(
            &path,
            std::slice::from_ref(&batch),
            &crate::indices::SegmentIndexConfig::from_policies(
                ["key", "data"],
                &[],
                &[],
                Some("key".to_string()),
            ),
        )
        .unwrap();
        path.to_string_lossy().into_owned()
    }

    #[test]
    fn key_band_scopes_out_of_band_segments() {
        let dir = std::env::temp_dir().join(format!(
            "finelog_prune_scope_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = write_scoping_segment(
            &dir,
            "/system/controller",
            "/system/controller",
            "Bootstrap completed for TPU here",
        );
        let paths = vec![path];
        let needles = HashMap::from([(
            "data".to_string(),
            SubstringPredicate::Contains(vec![Needle::new(
                "Bootstrap completed for TPU".to_string(),
            )
            .unwrap()]),
        )]);
        let indices = crate::indices::test_index_registry();
        let artifacts = crate::indices::sidecar_artifacts(&paths);

        // No key constraint: the needle prunes row group 0, so a plan is produced.
        let unscoped = build_access_plans(&paths, &needles, &HashMap::new(), &indices, &artifacts);
        assert_eq!(
            unscoped.len(),
            1,
            "needle alone must prune the empty row group"
        );

        // In-band key range: still pruned.
        let inband = HashMap::from([(
            "key".to_string(),
            StringRange {
                lo: Some(b"/system/".to_vec()),
                hi: Some(b"/system/z".to_vec()),
            },
        )]);
        assert_eq!(
            build_access_plans(&paths, &needles, &inband, &indices, &artifacts).len(),
            1
        );

        // Out-of-band key range: the segment is scoped out before its blooms load,
        // so no access plan is emitted (the key statistics prune it at scan time).
        let out_of_band = HashMap::from([(
            "key".to_string(),
            StringRange {
                lo: Some(b"/zzz".to_vec()),
                hi: Some(b"/zzz9".to_vec()),
            },
        )]);
        assert!(
            build_access_plans(&paths, &needles, &out_of_band, &indices, &artifacts).is_empty()
        );

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn key_trigrams_skip_unneeded_data_section() {
        let dir = std::env::temp_dir().join(format!(
            "finelog_prune_key_first_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = write_scoping_segment(&dir, "/a", "/z", "Model");

        // A broken data section should remain untouched: neither key span can
        // match /middle, even though the segment's /a..../z key band overlaps it.
        let bundle_path = format::bundle_path(std::path::Path::new(&path));
        let header = format::read_header(&bundle_path).unwrap();
        let offset = header.section("trigram:data").unwrap().offset;
        let file = std::fs::OpenOptions::new()
            .write(true)
            .open(&bundle_path)
            .unwrap();
        file.write_all_at(&[0xff], offset).unwrap();

        let needles = HashMap::from([
            (
                "key".to_string(),
                SubstringPredicate::Contains(vec![Needle::new("/middle".to_string()).unwrap()]),
            ),
            (
                "data".to_string(),
                SubstringPredicate::Contains(vec![Needle::new("Model".to_string()).unwrap()]),
            ),
        ]);
        let ranges = HashMap::from([(
            "key".to_string(),
            StringRange {
                lo: Some(b"/middle".to_vec()),
                hi: Some(b"/n".to_vec()),
            },
        )]);
        let paths = vec![path];
        let artifacts = crate::indices::sidecar_artifacts(&paths);
        let indices = crate::indices::test_index_registry();
        // Repetition makes a regression to unordered column iteration likely to
        // expose a data-first plan that reads the corrupted section.
        for _ in 0..16 {
            assert!(
                plan_segments(&paths, &needles, &ranges, &indices, &artifacts)
                    .paths
                    .is_empty()
            );
            assert_eq!(
                build_access_plans(&paths, &needles, &ranges, &indices, &artifacts).len(),
                0
            );
        }
        assert_eq!(indices.cache().corruption_counts().sections, 0);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_bundle_the_segment_does_not_advertise_is_not_used() {
        // Sitting beside the Parquet is not membership: pruning uses the bundle
        // the snapshotted table state names, so a segment with no artifact
        // reference scans unpruned even though a complete bundle is on disk.
        let dir = std::env::temp_dir().join(format!(
            "finelog_prune_unadvertised_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = write_scoping_segment(
            &dir,
            "/system/controller",
            "/system/controller",
            "Bootstrap completed for TPU here",
        );
        let paths = vec![path];
        let needles = HashMap::from([(
            "data".to_string(),
            SubstringPredicate::Contains(vec![Needle::new(
                "Bootstrap completed for TPU".to_string(),
            )
            .unwrap()]),
        )]);
        let indices = crate::indices::test_index_registry();

        let advertised = crate::indices::sidecar_artifacts(&paths);
        assert_eq!(
            build_access_plans(&paths, &needles, &HashMap::new(), &indices, &advertised).len(),
            1
        );
        assert!(build_access_plans(
            &paths,
            &needles,
            &HashMap::new(),
            &indices,
            &crate::indices::SegmentArtifacts::new(),
        )
        .is_empty());

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn span_mask_maps_onto_row_groups_of_a_different_stride() {
        use datafusion_datasource_parquet::RowGroupAccess;

        // 5 spans of 4 rows over row groups of 10, 10 — so row group 0 holds
        // spans 0-2 (the third only partly) and row group 1 holds spans 2-4.
        let keep = [true, false, false, true, false];
        let plan = span_access_plan(&keep, 4, &[10, 10]).expect("spans cover the 20 rows");
        let [first, second] = plan.inner() else {
            panic!("two row groups: {plan:?}");
        };
        // Row group 0: rows 0-3 kept, 4-9 dropped.
        let RowGroupAccess::Selection(first) = first else {
            panic!("row group 0 is partly covered: {first:?}");
        };
        assert_eq!(first.row_count(), 4);
        // Row group 1: rows 12-15 kept (span 3), the rest dropped.
        let RowGroupAccess::Selection(second) = second else {
            panic!("row group 1 is partly covered: {second:?}");
        };
        assert_eq!(second.row_count(), 4);

        // A row group every one of whose spans survives is scanned whole, and one
        // whose spans are all pruned is skipped outright.
        let plan = span_access_plan(&[true, true, false, false, false], 4, &[10, 10]).unwrap();
        assert!(matches!(plan.inner()[1], RowGroupAccess::Skip));

        // Spans that do not account for exactly the segment's rows mean a stale
        // section, which must not produce a plan at all.
        assert!(span_access_plan(&keep, 4, &[10, 20]).is_none());
        assert!(span_access_plan(&keep, 8, &[10, 10]).is_none());
    }

    #[tokio::test]
    async fn like_runs_are_implied_by_the_engines_own_match() {
        // The prune is only sound if every row the engine's LIKE accepts really
        // does contain each extracted run — an escape parse that disagreed with
        // the kernel's would silently drop matching rows. Run the patterns
        // through the real planner and check that against the runs.
        use datafusion::arrow::array::{Array, RecordBatch, StringArray};
        use datafusion::arrow::datatypes::{DataType, Field, Schema as ArrowSchema};

        let values = [
            "CUDA_ERROR_OUT_OF_MEMORY",
            "CUDAxERRORx",
            "cuda_error_out_of_memory",
            "xxabcxxdefxx",
            "foo123bar",
            "foo123barbaz",
            "at 100% capacity",
            r"a back\slash here",
        ];
        let schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "v",
            DataType::Utf8,
            false,
        )]));
        let batch =
            RecordBatch::try_new(schema, vec![Arc::new(StringArray::from(values.to_vec()))])
                .unwrap();
        let ctx = crate::query::make_ctx();
        ctx.register_batch("t", batch).unwrap();

        for pattern in [
            r"%CUDA\_ERROR%",
            "%CUDA_ERROR%",
            "%abc%def%",
            "foo%bar",
            r"%100\%%",
            r"%back\\slash%",
        ] {
            let runs = like_literal_runs(pattern);
            let batches = ctx
                .sql(&format!("SELECT v FROM t WHERE v LIKE '{pattern}'"))
                .await
                .unwrap()
                .collect()
                .await
                .unwrap();
            let matched: Vec<String> = batches
                .iter()
                .flat_map(|b| {
                    let col = b
                        .column(0)
                        .as_any()
                        .downcast_ref::<StringArray>()
                        .unwrap()
                        .clone();
                    (0..col.len()).map(move |i| col.value(i).to_string())
                })
                .collect();
            assert!(!matched.is_empty(), "pattern {pattern:?} matched nothing");
            for value in &matched {
                for run in &runs {
                    assert!(
                        value.contains(run.as_str()),
                        "pattern {pattern:?} matched {value:?}, which lacks the run {run:?}"
                    );
                }
            }
        }
    }

    #[tokio::test]
    async fn regex_literals_are_implied_by_the_engines_own_match() {
        use datafusion::arrow::array::{Array, RecordBatch, StringArray};
        use datafusion::arrow::datatypes::{DataType, Field, Schema as ArrowSchema};

        let values = [
            "rank0 step train/loss=1.2",
            "error: task 123 failed",
            "warning: task 7 failed",
            "footail",
            "foooptionaltail",
            "abcabc",
            "path/to.file",
            "unrelated",
        ];
        let schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "v",
            DataType::Utf8,
            false,
        )]));
        let batch =
            RecordBatch::try_new(schema, vec![Arc::new(StringArray::from(values.to_vec()))])
                .unwrap();
        let ctx = crate::query::make_ctx();
        ctx.register_batch("t", batch).unwrap();

        for pattern in [
            r"rank0.*train/loss",
            r"^(?:error|warning): task [0-9]+ failed$",
            r"foo(?:optional)?tail",
            r"(?:abc){2,}",
            r"path/to\.file",
        ] {
            let literals = regex_required_literals(pattern);
            let batches = ctx
                .sql(&format!(
                    "SELECT v FROM t WHERE regexp_matches(v, '{pattern}')"
                ))
                .await
                .unwrap()
                .collect()
                .await
                .unwrap();
            let matched: Vec<String> = batches
                .iter()
                .flat_map(|batch| {
                    let column = batch
                        .column(0)
                        .as_any()
                        .downcast_ref::<StringArray>()
                        .unwrap()
                        .clone();
                    (0..column.len()).map(move |i| column.value(i).to_string())
                })
                .collect();
            assert!(!matched.is_empty(), "pattern {pattern:?} matched nothing");
            for value in &matched {
                for literal in &literals {
                    assert!(
                        value.contains(literal),
                        "pattern {pattern:?} matched {value:?}, which lacks {literal:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn needles_keep_exactly_the_spans_that_contain_them() {
        use crate::indices::trigram::{
            read_column_from_bytes, serialize_sidecar, TrigramIndex, MIN_TRIGRAM_LEN,
            SIDECAR_SPAN_ROWS,
        };
        use arrow::array::{Int64Array, StringArray};
        use arrow::datatypes::{DataType, Field, Schema as ArrowSchema};
        use arrow::record_batch::RecordBatch;

        let long = "checkpoint shard upload ".repeat(12);
        let spans = [
            "Bootstrap completed for TPU v6e-4".to_string(),
            "héllo wörld aaaaaa abcabcabc".to_string(),
            format!("{long}done"),
            "idle heartbeat ok".to_string(),
        ];
        let data: Vec<&str> = spans
            .iter()
            .flat_map(|line| std::iter::repeat_n(line.as_str(), SIDECAR_SPAN_ROWS))
            .collect();
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("seq", DataType::Int64, false),
            Field::new("data", DataType::Utf8, false),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from_iter_values(1..=data.len() as i64)),
                Arc::new(StringArray::from(data)),
            ],
        )
        .unwrap();
        let built = TrigramIndex::build(&[batch], "data").unwrap();
        let bytes = serialize_sidecar(
            built.len() as u32,
            "",
            None,
            None,
            std::slice::from_ref(&built),
        );
        let index = read_column_from_bytes(&bytes, "data").unwrap();
        assert_eq!(index.len(), spans.len());

        let cases: Vec<Vec<String>> = vec![
            vec!["Bootstrap completed".into()],
            vec!["TPU".into()],
            vec!["aaaaaa".into()],
            vec!["abcabcabc".into()],
            vec!["wörld".into()],
            vec!["ö w".into()],
            vec![long.clone()],
            vec![format!("{long}missing")],
            vec!["ab".into()],
            vec!["ab".into(), "heartbeat".into()],
            vec!["héllo".into(), "abcabc".into()],
            vec!["Bootstrap".into(), "heartbeat".into()],
            vec!["zq-absent".into(), "TPU".into(), "ok".into()],
        ];
        let mut pruned_some = false;
        for needles in cases {
            // Each span holds one repeated line, so its blooms admit a needle
            // exactly when the line contains it. Needles under three bytes
            // cannot prune and constrain nothing.
            let expected: Vec<bool> = spans
                .iter()
                .map(|line| {
                    needles
                        .iter()
                        .filter(|needle| needle.len() >= MIN_TRIGRAM_LEN)
                        .all(|needle| line.contains(needle.as_str()))
                })
                .collect();
            let predicate = SubstringPredicate::Contains(
                needles.iter().cloned().filter_map(Needle::new).collect(),
            );
            assert_eq!(
                predicate.keep_mask(&index, index.len()),
                expected,
                "needles {needles:?}"
            );
            pruned_some |= expected.contains(&false);
        }
        assert!(pruned_some, "the cases must exercise pruning");
        assert!(Needle::new("ab".to_string()).is_none());
    }
}
