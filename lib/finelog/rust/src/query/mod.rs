//! DataFusion read engine.
//!
//! `make_ctx()` builds a `SessionContext` configured to match DuckDB's result
//! shape (Utf8 strings, DuckDB parsing dialect) with the scalar UDFs registered.
//! `run_query_over()` registers the selected namespaces as `TableProvider`s, runs
//! the user SQL under a SELECT-only gate (see `read_only_sql_options`), collects
//! the result, and deregisters — the body of the `StatsService::Query` handler.
//!
//! Query visibility = sealed parquet segments ONLY (see `provider.rs`). The
//! durability contract makes written rows visible because they are sealed before
//! WriteRows/PushLogs ack.

pub mod exact_aggregate;
pub mod exact_prune;
pub(crate) mod file_scan;
pub mod group_extrema;
pub(crate) mod indexed_scan;
pub(crate) mod object_reader;
pub mod optimizer;
pub(crate) mod predicate;
pub mod provider;
pub(crate) mod read_scope;
pub mod string_values;
pub(crate) mod trigram_prune;
pub mod udf;

use std::collections::HashMap;
use std::future::Future;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use datafusion::arrow::array::{
    Array, ArrayRef, AsArray, FixedSizeListArray, GenericListArray, GenericListViewArray, MapArray,
    RecordBatch, StructArray, UnionArray,
};
use datafusion::arrow::compute::{can_cast_types, cast};
use datafusion::arrow::datatypes::{
    DataType, Field, Schema as ArrowSchema, SchemaRef, UnionFields,
};
use datafusion::arrow::error::ArrowError;
use datafusion::catalog::TableProvider;
use datafusion::common::config::Dialect;
use datafusion::common::TableReference;
use datafusion::error::Result as DFResult;
use datafusion::execution::memory_pool::GreedyMemoryPool;
use datafusion::execution::runtime_env::{RuntimeEnv, RuntimeEnvBuilder};
use datafusion::execution::session_state::SessionStateBuilder;
use datafusion::prelude::{DataFrame, SQLOptions, SessionConfig, SessionContext};
use futures::TryStreamExt;

use crate::query::provider::NamespaceProvider;
use crate::query::string_values::StringValues;

/// A namespace ready to register: its exact name (used verbatim in `FROM`) and
/// its provider over the snapshotted sealed segments.
pub struct RegisteredProvider {
    pub name: String,
    pub provider: NamespaceProvider,
}

pub(crate) fn snapshot_deadline(providers: &[RegisteredProvider]) -> Option<tokio::time::Instant> {
    providers
        .iter()
        .filter_map(|provider| provider.provider.read_deadline())
        .min()
}

pub(crate) fn bind_read_deadline(
    ctx: &SessionContext,
    deadline: Option<tokio::time::Instant>,
) -> Option<tokio::time::Instant> {
    if let Some(scope) = ctx.copied_config().get_extension::<read_scope::ReadScope>() {
        scope.constrain(deadline);
        return scope.deadline();
    }
    deadline
}

pub(crate) async fn run_before_deadline<T>(
    deadline: Option<tokio::time::Instant>,
    read: impl Future<Output = DFResult<T>>,
) -> DFResult<T> {
    let Some(deadline) = deadline else {
        return read.await;
    };
    let expired = || {
        datafusion::error::DataFusionError::External(Box::new(
            crate::errors::StatsError::DeadlineExceeded("snapshot read deadline exceeded".into()),
        ))
    };
    if tokio::time::Instant::now() >= deadline {
        return Err(expired());
    }
    let result = tokio::time::timeout_at(deadline, read)
        .await
        .map_err(|_| expired())?;
    if tokio::time::Instant::now() >= deadline {
        return Err(expired());
    }
    result
}

pub(crate) fn is_read_deadline(error: &datafusion::error::DataFusionError) -> bool {
    matches!(error.find_root(), datafusion::error::DataFusionError::External(error)
        if matches!(error.downcast_ref::<crate::errors::StatsError>(), Some(crate::errors::StatsError::DeadlineExceeded(_))))
}

/// Floor for the query memory pool so a tiny/misreported cgroup can't strangle
/// every query (256 MiB).
const MIN_QUERY_POOL_BYTES: usize = 256 * 1024 * 1024;

/// Fraction of the container/host memory the query engine may use for
/// pool-tracked operators (sorts, joins, aggregations). The remainder is
/// headroom for non-pool allocations (parquet decode scratch, IPC encode,
/// tokio/allocator overhead).
const QUERY_POOL_FRACTION: f64 = 0.7;

const MEBIBYTE: usize = 1024 * 1024;

/// Repartition multi-file Parquet scans once they contain enough work to
/// amortize parallel decoder setup. DataFusion's 10 MiB default serialized the
/// narrow covering projections used by dashboard queries, even when they
/// represented hundreds of thousands of rows across several files.
const PARQUET_REPARTITION_FILE_MIN_BYTES: usize = MEBIBYTE;

/// Floor for the session's scan/exec parallelism. DataFusion defaults
/// `target_partitions` to the CPU count, which also caps how many files a scan
/// reads concurrently — the right bound for CPU work, but a remote cold scan
/// is round-trip bound, and on a small host it serializes into
/// `files / cpus` sequential footer+page fetches. Measured on a 4-CPU host:
/// a 36-object, 3 MB table cost ~10 s cold at 4-way. The floor buys I/O
/// overlap; extra partitions cost only smaller per-partition work locally.
const MIN_TARGET_PARTITIONS: usize = 16;

/// Best-effort detect the process memory ceiling: the cgroup v2 limit
/// (`memory.max`, i.e. the container's `--memory`) if set, else `/proc/meminfo`
/// `MemTotal`. `None` when neither is readable/finite.
fn detect_memory_limit_bytes() -> Option<usize> {
    if let Ok(raw) = std::fs::read_to_string("/sys/fs/cgroup/memory.max") {
        let raw = raw.trim();
        if raw != "max" {
            if let Ok(v) = raw.parse::<usize>() {
                return Some(v);
            }
        }
    }
    let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in meminfo.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            return rest
                .trim()
                .trim_end_matches("kB")
                .trim()
                .parse::<usize>()
                .ok()
                .map(|kb| kb.saturating_mul(1024));
        }
    }
    None
}

/// The byte ceiling for the shared query memory pool.
///
/// `FINELOG_QUERY_MEMORY_LIMIT_MB` overrides everything (explicit ops control);
/// otherwise `QUERY_POOL_FRACTION` of the detected container/host memory, floored
/// at `MIN_QUERY_POOL_BYTES`. When memory can't be detected the pool is left
/// effectively unbounded (no regression vs. an un-pooled context).
fn query_pool_bytes() -> usize {
    if let Ok(raw) = std::env::var("FINELOG_QUERY_MEMORY_LIMIT_MB") {
        if let Ok(mb) = raw.trim().parse::<usize>() {
            return mb.saturating_mul(1024 * 1024).max(MIN_QUERY_POOL_BYTES);
        }
    }
    match detect_memory_limit_bytes() {
        Some(total) => (((total as f64) * QUERY_POOL_FRACTION) as usize).max(MIN_QUERY_POOL_BYTES),
        None => usize::MAX / 2,
    }
}

fn build_runtime_env(
    memory_pool_bytes: usize,
    metadata_cache_bytes: Option<usize>,
) -> Arc<RuntimeEnv> {
    let mut builder = RuntimeEnvBuilder::new()
        .with_memory_pool(Arc::new(GreedyMemoryPool::new(memory_pool_bytes)));
    if let Some(bytes) = metadata_cache_bytes {
        builder = builder.with_metadata_cache_limit(bytes);
    }
    builder.build_arc().expect("build query RuntimeEnv")
}

static SHARED_RUNTIME_ENV: OnceLock<Arc<RuntimeEnv>> = OnceLock::new();

fn configured_runtime_env(metadata_cache_mb: Option<usize>) -> Arc<RuntimeEnv> {
    let memory_pool_bytes = query_pool_bytes();
    let metadata_cache_bytes = metadata_cache_mb.map(|mb| mb.saturating_mul(MEBIBYTE));
    let runtime = build_runtime_env(memory_pool_bytes, metadata_cache_bytes);
    tracing::info!(
        memory_pool_limit_mb = memory_pool_bytes / MEBIBYTE,
        metadata_cache_limit_mb = runtime.cache_manager.get_metadata_cache_limit() / MEBIBYTE,
        "query engine configured"
    );
    runtime
}

/// Initialize the process-wide DataFusion runtime before serving requests.
///
/// `metadata_cache_mb = None` preserves DataFusion's default. The deployment
/// entry point calls this once with its parsed CLI configuration; library users
/// that only call [`make_ctx`] receive the default.
pub fn configure_query_runtime(metadata_cache_mb: Option<usize>) -> Result<(), &'static str> {
    SHARED_RUNTIME_ENV
        .set(configured_runtime_env(metadata_cache_mb))
        .map_err(|_| "query runtime is already initialized")
}

/// A process-wide `RuntimeEnv` whose `GreedyMemoryPool` bounds total query
/// memory. Shared across every `make_ctx` so concurrent queries compete for one
/// budget (bounding the SERVER, not each query independently): a runaway query
/// — e.g. an `ORDER BY <blob> DESC LIMIT n` whose TopK can't push a pruning
/// filter through an intervening join, so it materializes the whole blob column
/// — hits the ceiling and fails with `ResourcesExhausted` instead of
/// OOM-killing the process (which surfaces to clients as a dropped connection /
/// 502).
fn shared_runtime_env() -> Arc<RuntimeEnv> {
    SHARED_RUNTIME_ENV
        .get_or_init(|| configured_runtime_env(None))
        .clone()
}

/// Register a remote object store so scans can read `base_url` objects
/// directly. Called once at store construction for a bucket-backed provider;
/// local-directory providers scan through the default file store.
pub fn register_scan_object_store(
    base_url: &str,
    store: Arc<dyn object_store::ObjectStore>,
) -> Result<(), crate::errors::StatsError> {
    let url = url::Url::parse(base_url).map_err(|error| {
        crate::errors::StatsError::Internal(format!("parse scan store URL {base_url:?}: {error}"))
    })?;
    shared_runtime_env().register_object_store(&url, store);
    Ok(())
}

/// Occupancy of the process-wide parquet metadata cache.
///
/// The cache holds decoded footers, so it is what stands between a query and a
/// re-parse of every segment's row-group statistics. `size_bytes` at the limit
/// with a low hit count says the working set of footers no longer fits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MetadataCacheStats {
    pub limit_bytes: usize,
    pub size_bytes: usize,
    pub entries: usize,
    pub hits: usize,
}

/// Read the shared metadata cache's occupancy.
pub fn metadata_cache_stats() -> MetadataCacheStats {
    cache_stats_of(&shared_runtime_env())
}

fn cache_stats_of(runtime: &RuntimeEnv) -> MetadataCacheStats {
    let cache_manager = &runtime.cache_manager;
    let entries = cache_manager.get_file_metadata_cache().list_entries();
    MetadataCacheStats {
        limit_bytes: cache_manager.get_metadata_cache_limit(),
        size_bytes: entries.values().fold(0_usize, |total, entry| {
            total.saturating_add(entry.size_bytes)
        }),
        entries: entries.len(),
        hits: entries
            .values()
            .fold(0_usize, |total, entry| total.saturating_add(entry.hits)),
    }
}

/// Build a read-only `SessionContext` matching DuckDB's externally-observable
/// result shape.
///
/// - `map_string_types_to_utf8view = false`: SQL `VARCHAR`/`STRING` plan as
///   `Utf8` (not `Utf8View`), matching the pyarrow/DuckDB result schema.
/// - `dialect = "DuckDB"`: DuckDB sqlparser sugar (parsing only).
/// - `enable_ident_normalization` left at the DF53 default (true): the corpus
///   quotes dotted identifiers (`"iris.worker"`), which are preserved verbatim;
///   lowercase unquoted column names are unaffected.
/// - `parquet.pushdown_filters = true` + `parquet.reorder_filters = true`: apply
///   scan predicates *inside* the parquet decoder via a row selection, so other
///   projected columns are read only for surviving rows. Without this, DataFusion
///   reads every projected column for all rows and filters afterward — fatal for
///   namespaces with a large blob column (e.g. `iris.profile.profile_data`):
///   `SELECT length(profile_data) ... WHERE source = ?` would otherwise decode
///   the entire ~GB blob column before the `source` filter drops the rows, where
///   DuckDB's late materialization reads zero blobs for a non-matching key. This
///   is the dominant cost in the dashboard's profile-history query.
///
/// The scalar UDFs (`prefix`/`regexp_matches`/`contains` and the `json_*`
/// extraction family — see [`crate::query::udf`]) are registered so the corpus,
/// FetchLogs, and JSON-label queries resolve them, and the [`PrefixRangeRewrite`]
/// analyzer rule rewrites starts-with predicates to expose a prunable key range
/// to the planner (so both FetchLogs and the generic Query API prune row groups
/// on the `[key, seq]`-sorted segments — see [`crate::query::optimizer`]).
///
/// The context runs on a shared, memory-bounded `RuntimeEnv` (see
/// [`shared_runtime_env`]) so a pathological query fails cleanly rather than
/// OOM-killing the server.
pub fn make_ctx() -> SessionContext {
    let mut cfg = SessionConfig::new()
        .with_extension(Arc::new(
            crate::store::object_store::QueryCacheAdmission::default(),
        ))
        .with_extension(Arc::new(read_scope::ReadScope::default()));
    cfg.options_mut().sql_parser.map_string_types_to_utf8view = false;
    cfg.options_mut().sql_parser.dialect = Dialect::DuckDB;
    cfg.options_mut().execution.parquet.pushdown_filters = true;
    cfg.options_mut().execution.parquet.reorder_filters = true;
    cfg.options_mut().optimizer.repartition_file_min_size = PARQUET_REPARTITION_FILE_MIN_BYTES;
    let default_partitions = cfg.options().execution.target_partitions;
    cfg = cfg.with_target_partitions(default_partitions.max(MIN_TARGET_PARTITIONS));
    let state = SessionStateBuilder::new_with_default_features()
        .with_config(cfg)
        .with_runtime_env(shared_runtime_env())
        .with_query_planner(Arc::new(exact_aggregate::FinelogQueryPlanner))
        .build();
    let ctx = SessionContext::new_with_state(state);
    ctx.add_analyzer_rule(Arc::new(crate::query::optimizer::PrefixRangeRewrite));
    udf::register_scalar_udfs(&ctx);
    ctx
}

/// A collected query result: its arrow schema (always present, even for an
/// empty result so the IPC stream can carry it) and the result batches.
#[derive(Clone)]
pub struct QueryResult {
    pub schema: SchemaRef,
    pub batches: Vec<RecordBatch>,
    pub(crate) timings: QueryTimings,
}

#[derive(Clone, Copy, Default)]
pub(crate) struct QueryTimings {
    pub logical_plan: Duration,
    pub physical_plan: Duration,
    pub execution: Duration,
    pub normalize: Duration,
}

struct CollectedQuery {
    schema: SchemaRef,
    batches: Vec<RecordBatch>,
    timings: QueryTimings,
}

async fn plan_and_collect<F>(ctx: &SessionContext, dataframe: F) -> DFResult<CollectedQuery>
where
    F: Future<Output = DFResult<DataFrame>>,
{
    let scope = ctx.copied_config().get_extension::<read_scope::ReadScope>();
    if let Some(scope) = &scope {
        scope.phase(read_scope::ReadPhase::LogicalPlan);
    }
    let logical_started = Instant::now();
    let dataframe = dataframe.await?;
    let logical_plan = logical_started.elapsed();
    let schema = Arc::new(dataframe.schema().as_arrow().clone());

    let physical_started = Instant::now();
    if let Some(scope) = &scope {
        scope.phase(read_scope::ReadPhase::PhysicalPlan);
    }
    let plan = dataframe.create_physical_plan().await?;
    let physical_plan = physical_started.elapsed();

    let execution_started = Instant::now();
    if let Some(scope) = &scope {
        scope.phase(read_scope::ReadPhase::Execution);
    }
    let batches = datafusion::physical_plan::execute_stream(plan, ctx.task_ctx())?
        .inspect_ok(|batch| {
            if batch.num_rows() > 0 {
                if let Some(scope) = &scope {
                    scope.first_batch();
                }
            }
        })
        .try_collect()
        .await?;
    let execution = execution_started.elapsed();
    if let Some(scope) = &scope {
        scope.phase(read_scope::ReadPhase::Normalize);
    }

    Ok(CollectedQuery {
        schema,
        batches,
        timings: QueryTimings {
            logical_plan,
            physical_plan,
            execution,
            normalize: Duration::ZERO,
        },
    })
}

fn normalize_nested_field(field: &Arc<Field>) -> Arc<Field> {
    let data_type = normalize_data_type(field.data_type());
    if &data_type == field.data_type() {
        Arc::clone(field)
    } else {
        Arc::new(field.as_ref().clone().with_data_type(data_type))
    }
}

fn normalize_data_type(data_type: &DataType) -> DataType {
    match data_type {
        DataType::Utf8View => DataType::Utf8,
        DataType::List(field) => DataType::List(normalize_nested_field(field)),
        DataType::ListView(field) => DataType::ListView(normalize_nested_field(field)),
        DataType::FixedSizeList(field, size) => {
            DataType::FixedSizeList(normalize_nested_field(field), *size)
        }
        DataType::LargeList(field) => DataType::LargeList(normalize_nested_field(field)),
        DataType::LargeListView(field) => DataType::LargeListView(normalize_nested_field(field)),
        DataType::Struct(fields) => {
            DataType::Struct(fields.iter().map(normalize_nested_field).collect())
        }
        DataType::Map(field, keys_sorted) => {
            DataType::Map(normalize_nested_field(field), *keys_sorted)
        }
        DataType::Dictionary(key_type, value_type) => DataType::Dictionary(
            Box::new(normalize_data_type(key_type)),
            Box::new(normalize_data_type(value_type)),
        ),
        DataType::RunEndEncoded(run_ends, values) => DataType::RunEndEncoded(
            normalize_nested_field(run_ends),
            normalize_nested_field(values),
        ),
        DataType::Union(fields, mode) => {
            let (type_ids, children): (Vec<i8>, Vec<Arc<Field>>) = fields
                .iter()
                .map(|(type_id, field)| (type_id, normalize_nested_field(field)))
                .unzip();
            DataType::Union(
                UnionFields::try_new(type_ids, children).expect("preserve valid UnionFields"),
                *mode,
            )
        }
        _ => data_type.clone(),
    }
}

fn normalize_column(column: &ArrayRef, target: &DataType) -> Result<ArrayRef, ArrowError> {
    if column.data_type() == target {
        return Ok(Arc::clone(column));
    }
    if can_cast_types(column.data_type(), target) {
        return cast(column, target);
    }
    match target {
        DataType::Union(fields, _) => {
            let union = column
                .as_any()
                .downcast_ref::<UnionArray>()
                .ok_or_else(|| {
                    ArrowError::CastError(format!(
                        "expected UnionArray for {target:?}, got {:?}",
                        column.data_type()
                    ))
                })?;
            let children = fields
                .iter()
                .map(|(type_id, field)| normalize_column(union.child(type_id), field.data_type()))
                .collect::<Result<Vec<_>, _>>()?;
            Ok(Arc::new(UnionArray::try_new(
                fields.clone(),
                union.type_ids().clone(),
                union.offsets().cloned(),
                children,
            )?))
        }
        DataType::List(field) => {
            let list = column.as_list::<i32>();
            let values = normalize_column(list.values(), field.data_type())?;
            Ok(Arc::new(GenericListArray::<i32>::try_new(
                Arc::clone(field),
                list.offsets().clone(),
                values,
                list.nulls().cloned(),
            )?))
        }
        DataType::LargeList(field) => {
            let list = column.as_list::<i64>();
            let values = normalize_column(list.values(), field.data_type())?;
            Ok(Arc::new(GenericListArray::<i64>::try_new(
                Arc::clone(field),
                list.offsets().clone(),
                values,
                list.nulls().cloned(),
            )?))
        }
        DataType::ListView(field) => {
            let list = column.as_list_view::<i32>();
            let values = normalize_column(list.values(), field.data_type())?;
            Ok(Arc::new(GenericListViewArray::<i32>::try_new(
                Arc::clone(field),
                list.offsets().clone(),
                list.sizes().clone(),
                values,
                list.nulls().cloned(),
            )?))
        }
        DataType::LargeListView(field) => {
            let list = column.as_list_view::<i64>();
            let values = normalize_column(list.values(), field.data_type())?;
            Ok(Arc::new(GenericListViewArray::<i64>::try_new(
                Arc::clone(field),
                list.offsets().clone(),
                list.sizes().clone(),
                values,
                list.nulls().cloned(),
            )?))
        }
        DataType::FixedSizeList(field, size) => {
            let list = column.as_fixed_size_list();
            let values = normalize_column(list.values(), field.data_type())?;
            Ok(Arc::new(FixedSizeListArray::try_new(
                Arc::clone(field),
                *size,
                values,
                list.nulls().cloned(),
            )?))
        }
        DataType::Struct(fields) => {
            let struct_array = column.as_struct();
            let columns = struct_array
                .columns()
                .iter()
                .zip(fields.iter())
                .map(|(child, field)| normalize_column(child, field.data_type()))
                .collect::<Result<Vec<_>, _>>()?;
            Ok(Arc::new(StructArray::try_new(
                fields.clone(),
                columns,
                struct_array.nulls().cloned(),
            )?))
        }
        DataType::Map(entries_field, ordered) => {
            let map = column.as_map();
            let DataType::Struct(entry_fields) = entries_field.data_type() else {
                return cast(column, target);
            };
            let entries = normalize_column(
                &(Arc::new(map.entries().clone()) as ArrayRef),
                &DataType::Struct(entry_fields.clone()),
            )?;
            Ok(Arc::new(MapArray::try_new(
                Arc::clone(entries_field),
                map.offsets().clone(),
                entries.as_struct().clone(),
                map.nulls().cloned(),
                *ordered,
            )?))
        }
        _ => cast(column, target),
    }
}

/// Normalize a result for the wire: every top-level field nullable, and every
/// `Utf8View` (including nested inside `List`, `Struct`, `Map`, etc.)
/// materialized back to `Utf8`.
///
/// DuckDB returns ALL result columns as nullable, while
/// DataFusion propagates source non-nullability (e.g. the store-form `seq`
/// column is non-nullable), so a result column would carry `nullable = false`
/// and the decoded-Arrow result schema would diverge on the wire. Relaxing here
/// makes the QueryResponse IPC schema match DuckDB exactly. Widening
/// non-nullable -> nullable is always valid (a non-null array satisfies a
/// nullable field), so no array data is touched.
///
/// The scan reads string columns as `Utf8View` (see
/// [`crate::query::provider::view_typed_schema`]), which is an in-memory layout
/// clients do not need to know about. Aggregates and constructors such as
/// `array_agg(col)` or `named_struct(...)` wrap `Utf8View` inside nested types;
/// converting recursively here — after `LIMIT` and after any aggregation —
/// costs the result's size rather than the scan's and keeps `Utf8View` off the
/// Arrow IPC wire.
fn normalize_result(
    schema: &SchemaRef,
    batches: Vec<RecordBatch>,
) -> DFResult<(SchemaRef, Vec<RecordBatch>)> {
    let fields: Vec<Field> = schema
        .fields()
        .iter()
        .map(|f| {
            let data_type = normalize_data_type(f.data_type());
            f.as_ref()
                .clone()
                .with_nullable(true)
                .with_data_type(data_type)
        })
        .collect();
    let normalized: SchemaRef = Arc::new(ArrowSchema::new_with_metadata(
        fields,
        schema.metadata().clone(),
    ));
    let mut out = Vec::with_capacity(batches.len());
    for b in batches {
        let columns = b
            .columns()
            .iter()
            .zip(normalized.fields())
            .map(|(c, f)| normalize_column(c, f.data_type()))
            .collect::<Result<Vec<_>, _>>()?;
        out.push(RecordBatch::try_new(Arc::clone(&normalized), columns)?);
    }
    Ok((normalized, out))
}

/// Threshold (ms) at or above which a completed query is logged at WARN with its
/// SQL — the diagnostic the RPC-level slow-warn can't provide (the interceptor
/// only sees the encoded request, never the SQL). Defaults to the same bar as the
/// RPC warn ([`crate::server::interceptors::DEFAULT_SLOW_RPC_THRESHOLD_MS`]);
/// `FINELOG_SLOW_QUERY_LOG_MS` overrides it (set it low to capture more while
/// debugging a specific slow shape).
pub(crate) fn slow_query_log_ms() -> u128 {
    static MS: OnceLock<u128> = OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("FINELOG_SLOW_QUERY_LOG_MS")
            .ok()
            .and_then(|v| v.trim().parse::<u128>().ok())
            .unwrap_or(crate::server::interceptors::DEFAULT_SLOW_RPC_THRESHOLD_MS as u128)
    })
}

/// Default server-side wall-clock deadline for a single Query RPC. A query
/// still running when this elapses is aborted (its execution future is dropped,
/// cancelling the scan) and the caller gets `deadline_exceeded` — so one
/// pathological query can no longer run unbounded and crash-loop the hub on
/// memory. This bounds the SERVER independently of any client deadline, which
/// a caller may set huge or omit entirely.
const DEFAULT_QUERY_TIMEOUT: Duration = Duration::from_secs(30);

/// Parse the `FINELOG_QUERY_TIMEOUT_MS` override: an integer millisecond budget,
/// `0` to disable the deadline entirely (ops escape hatch for a known-heavy
/// backfill), or absent/unparseable → [`DEFAULT_QUERY_TIMEOUT`].
fn parse_query_timeout(raw: Option<&str>) -> Option<Duration> {
    match raw {
        None => Some(DEFAULT_QUERY_TIMEOUT),
        Some(v) => match v.trim().parse::<u64>() {
            Ok(0) => None,
            Ok(ms) => Some(Duration::from_millis(ms)),
            Err(_) => Some(DEFAULT_QUERY_TIMEOUT),
        },
    }
}

fn earliest_timeout(
    server_timeout: Option<Duration>,
    request_timeout: Option<Duration>,
) -> Option<Duration> {
    match (server_timeout, request_timeout) {
        (Some(server), Some(request)) => Some(server.min(request)),
        (Some(timeout), None) | (None, Some(timeout)) => Some(timeout),
        (None, None) => None,
    }
}

/// The wall-clock bound one server read runs under.
///
/// Three budgets fold into one: the configured server ceiling
/// (`FINELOG_QUERY_TIMEOUT_MS`, see [`parse_query_timeout`]), the caller's
/// remaining deadline, and `table_bound` — the tightest `max_query_time` among
/// the object-backed tables this read plans over.
///
/// `table_bound` is not disableable. A table promises that a retired object
/// stays readable for `max_query_time` after the last state that referenced it,
/// so a read allowed to outlive that window could scan bytes the table no
/// longer promises. `FINELOG_QUERY_TIMEOUT_MS=0` therefore removes only the
/// environment ceiling; a read over an object-backed table is still bounded.
pub(crate) fn query_timeout(
    request_timeout: Option<Duration>,
    table_bound: Option<Duration>,
) -> Option<Duration> {
    static TIMEOUT: OnceLock<Option<Duration>> = OnceLock::new();
    let server_timeout = *TIMEOUT.get_or_init(|| {
        parse_query_timeout(std::env::var("FINELOG_QUERY_TIMEOUT_MS").ok().as_deref())
    });
    effective_query_timeout(server_timeout, request_timeout, table_bound)
}

fn effective_query_timeout(
    server_timeout: Option<Duration>,
    request_timeout: Option<Duration>,
    table_bound: Option<Duration>,
) -> Option<Duration> {
    match (
        table_bound,
        earliest_timeout(server_timeout, request_timeout),
    ) {
        (Some(bound), Some(configured)) => Some(bound.min(configured)),
        (Some(bound), None) => Some(bound),
        (None, configured) => configured,
    }
}

/// Await one server read under `timeout`, folding both failure modes into the
/// caller's error type.
///
/// `timeout` is the budget from [`query_timeout`]; `None` runs the read
/// unbounded. On elapse the read future is dropped, aborting its scan, and
/// `on_elapsed` builds the error from the budget that was exceeded. A read that
/// finishes but fails goes through `on_error`.
pub(crate) async fn run_within_query_timeout<T, ReadError, Error>(
    timeout: Option<Duration>,
    read: impl Future<Output = Result<T, ReadError>>,
    on_elapsed: impl FnOnce(Duration) -> Error,
    on_error: impl FnOnce(ReadError) -> Error,
) -> Result<T, Error> {
    let Some(timeout) = timeout else {
        return read.await.map_err(on_error);
    };
    match tokio::time::timeout(timeout, read).await {
        Ok(result) => result.map_err(on_error),
        Err(_elapsed) => Err(on_elapsed(timeout)),
    }
}

/// Cap arbitrary (possibly user-supplied) SQL for a single log line. Truncates on
/// a char boundary — never mid-codepoint — so non-ASCII SQL can't panic the
/// logger, in a single pass over at most `MAX_CHARS + 1` chars.
pub(crate) fn truncate_sql_for_log(sql: &str) -> String {
    const MAX_CHARS: usize = 4000;
    let mut chars = sql.chars();
    let head: String = chars.by_ref().take(MAX_CHARS).collect();
    if chars.next().is_some() {
        format!("{head} …[truncated]")
    } else {
        head
    }
}

/// Emit one WARN carrying the SQL when a query's execution time reached the slow
/// threshold. `rows` is the result row count on success, `None` when the query
/// errored — a slow *failed* query (e.g. `ResourcesExhausted` after a long scan)
/// is exactly the case worth seeing.
fn log_slow_query(
    ctx: &SessionContext,
    elapsed: Duration,
    kind: &str,
    sql: &str,
    rows: Option<usize>,
    timings: Option<QueryTimings>,
) {
    let elapsed_ms = elapsed.as_millis();
    if elapsed_ms < slow_query_log_ms() {
        return;
    }
    let preview = truncate_sql_for_log(sql);
    let rows_str = rows.map_or_else(|| "ERR".to_string(), |n| n.to_string());
    let cache = cache_stats_of(&ctx.runtime_env());
    let timings = timings.unwrap_or_default();
    tracing::warn!(
        kind,
        elapsed_ms = elapsed_ms as u64,
        rows = %rows_str,
        metadata_cache_limit_bytes = cache.limit_bytes,
        metadata_cache_size_bytes = cache.size_bytes,
        metadata_cache_entries = cache.entries,
        metadata_cache_hits = cache.hits,
        logical_plan_ms = timings.logical_plan.as_millis() as u64,
        physical_plan_ms = timings.physical_plan.as_millis() as u64,
        execution_ms = timings.execution.as_millis() as u64,
        normalize_ms = timings.normalize.as_millis() as u64,
        sql = %preview,
        "slow {kind}: {elapsed_ms}ms rows={rows_str} sql={preview}",
    );
}

/// The SQL surface the generic Query RPC exposes: `SELECT` only.
///
/// DDL (`CREATE`/`DROP`), DML (`INSERT` and `COPY … TO`), and statements
/// (`SET`/`BEGIN`) are denied at plan-verification time (`verify_plan` inside
/// [`SessionContext::sql_with_options`]) — a denied plan surfaces as
/// `DataFusionError::Plan`, which the handler maps to `invalid_argument`.
///
/// DML is the load-bearing denial. DataFusion's default object-store registry
/// registers a `LocalFileSystem` rooted at `/` for `file://`, so an admitted
/// caller could otherwise `COPY <table> TO 'file:///…'` and write the finelog
/// VM's own filesystem (the registered GCS/S3 stores live only in the store's
/// remote-sync layer, not on this query context, so those stay out of reach).
/// Denying DML closes both the store-mutation and the host-write paths.
fn read_only_sql_options() -> SQLOptions {
    SQLOptions::new()
        .with_allow_ddl(false)
        .with_allow_dml(false)
        .with_allow_statements(false)
}

/// Resolve source namespaces with the same parser and identifier rules as execution.
/// CTE aliases are excluded; quoted dotted names remain one namespace.
pub fn query_namespaces(ctx: &SessionContext, sql: &str) -> DFResult<Vec<String>> {
    let state = ctx.state();
    let statement = state.sql_to_statement(sql, &state.config_options().sql_parser.dialect)?;
    Ok(state
        .resolve_table_references(&statement)?
        .into_iter()
        .map(|reference| reference.table().to_owned())
        .collect())
}

/// Register every namespace in `providers`, run `sql` (SELECT-only, see
/// [`read_only_sql_options`]), collect, and deregister. Returns the result
/// schema + batches.
///
/// Registration is per-call (a fresh `ctx`): names are used exactly as the
/// catalog records them, so `FROM "iris.worker"` resolves. An unknown namespace
/// in the FROM clause surfaces as a DataFusion plan error (the caller maps it to
/// `invalid_argument`, the DuckDB CatalogException slot). The schema is captured
/// from the planned `DataFrame` BEFORE deregistration, so an empty result still
/// carries the correct typed schema without re-planning.
pub async fn run_query_over(
    ctx: &SessionContext,
    providers: Vec<RegisteredProvider>,
    sql: &str,
) -> DFResult<QueryResult> {
    let deadline = bind_read_deadline(ctx, snapshot_deadline(&providers));
    let scope = ctx.copied_config().get_extension::<read_scope::ReadScope>();
    let mut trace = scope
        .clone()
        .map(|scope| read_scope::ReadTrace::new(scope, sql, "Query"));
    let aggregate_sources: HashMap<String, exact_aggregate::AggregateSource> = providers
        .iter()
        .map(|provider| {
            (
                provider.name.clone(),
                exact_aggregate::AggregateSource {
                    segment_paths: provider.provider.segment_paths().to_vec(),
                    indices: Arc::clone(provider.provider.indices()),
                    artifacts: Arc::clone(provider.provider.segment_artifacts()),
                    schema: provider.provider.schema(),
                },
            )
        })
        .collect();
    let names: Vec<String> = providers.iter().map(|p| p.name.clone()).collect();
    for rp in providers {
        // `TableReference::bare` keeps a dotted name (`iris.worker`) as ONE
        // table identifier rather than a `schema.table` split, so the user's
        // quoted `FROM "iris.worker"` resolves to exactly this registration.
        ctx.register_table(TableReference::bare(rp.name), Arc::new(rp.provider))?;
    }
    ctx.add_optimizer_rule(Arc::new(exact_aggregate::ExactAggregateRewrite::new(
        aggregate_sources.clone(),
    )));
    ctx.add_optimizer_rule(Arc::new(group_extrema::GroupExtremaRewrite::new(
        aggregate_sources,
    )));
    let started = Instant::now();
    let result = run_before_deadline(deadline, async {
        let collected =
            plan_and_collect(ctx, ctx.sql_with_options(sql, read_only_sql_options())).await?;
        // Match DuckDB's all-nullable result schema (the captured plan schema
        // keeps source non-nullability that DuckDB would have dropped).
        let normalize_started = Instant::now();
        let (schema, batches) = normalize_result(&collected.schema, collected.batches)?;
        let normalize = normalize_started.elapsed();
        Ok(QueryResult {
            schema,
            batches,
            timings: QueryTimings {
                normalize,
                ..collected.timings
            },
        })
    })
    .await;
    let elapsed = started.elapsed();
    for name in &names {
        // Best-effort cleanup; a deregister failure must not mask the query
        // result/error.
        let _ = ctx.deregister_table(TableReference::bare(name.as_str()));
    }
    let rows = result
        .as_ref()
        .ok()
        .map(|r| r.batches.iter().map(|b| b.num_rows()).sum());
    let timings = result.as_ref().ok().map(|result| result.timings);
    log_slow_query(ctx, elapsed, "Query", sql, rows, timings);
    if let Some(trace) = &mut trace {
        trace.finish(&result);
    }
    if result.is_ok() {
        if let Some(scope) = &scope {
            scope.phase(read_scope::ReadPhase::Complete);
        }
    }
    result
}

/// Read `log`-namespace rows matching `where_parts`, ordered by seq.
///
/// Registers `provider` (over the sealed `log` segments) under a fixed internal
/// table name, runs `SELECT seq, [key,] source, data, epoch_ms, level FROM ...
/// WHERE <where_parts> ORDER BY seq [DESC] [LIMIT]`, and decodes the result
/// batches into `LogRow`s. `tail && max_lines > 0` orders `seq DESC` (the caller
/// reverses); otherwise `seq ASC`. `max_lines <= 0` means no LIMIT.
pub async fn fetch_log_rows(
    ctx: &SessionContext,
    provider: NamespaceProvider,
    where_parts: &[String],
    include_key: bool,
    tail: bool,
    max_lines: i32,
) -> DFResult<Vec<crate::store::log_read::LogRow>> {
    const LOG_TABLE: &str = "__finelog_log";
    let deadline = bind_read_deadline(ctx, provider.read_deadline());
    ctx.register_table(TableReference::bare(LOG_TABLE), Arc::new(provider))?;

    let select_cols = if include_key {
        "seq, key, source, data, epoch_ms, level"
    } else {
        "seq, source, data, epoch_ms, level"
    };
    let order = if tail && max_lines > 0 {
        "ORDER BY seq DESC"
    } else {
        "ORDER BY seq"
    };
    let limit = if max_lines > 0 {
        format!("LIMIT {max_lines}")
    } else {
        String::new()
    };
    let where_clause = if where_parts.is_empty() {
        "TRUE".to_string()
    } else {
        where_parts.join(" AND ")
    };
    let sql =
        format!("SELECT {select_cols} FROM \"{LOG_TABLE}\" WHERE {where_clause} {order} {limit}");
    let scope = ctx.copied_config().get_extension::<read_scope::ReadScope>();
    let mut trace = scope
        .clone()
        .map(|scope| read_scope::ReadTrace::new(scope, &sql, "FetchLogs"));

    let started = Instant::now();
    let collected = run_before_deadline(deadline, plan_and_collect(ctx, ctx.sql(&sql))).await;
    let elapsed = started.elapsed();
    let _ = ctx.deregister_table(TableReference::bare(LOG_TABLE));
    let rows = collected
        .as_ref()
        .ok()
        .map(|result| result.batches.iter().map(|batch| batch.num_rows()).sum());
    let timings = collected.as_ref().ok().map(|result| result.timings);
    log_slow_query(ctx, elapsed, "FetchLogs", &sql, rows, timings);
    let result = collected.and_then(|collected| decode_log_rows(&collected.batches, include_key));
    if let Some(trace) = &mut trace {
        trace.finish(&result);
    }
    if result.is_ok() {
        if let Some(scope) = &scope {
            scope.phase(read_scope::ReadPhase::Complete);
        }
    }
    result
}

fn decode_log_rows(
    batches: &[RecordBatch],
    include_key: bool,
) -> DFResult<Vec<crate::store::log_read::LogRow>> {
    use datafusion::arrow::array::{Int32Array, Int64Array};

    let mut rows = Vec::new();
    for b in batches {
        let seq = b
            .column_by_name("seq")
            .and_then(|c| c.as_any().downcast_ref::<Int64Array>());
        let key = if include_key {
            b.column_by_name("key").and_then(StringValues::new)
        } else {
            None
        };
        let source = b.column_by_name("source").and_then(StringValues::new);
        let data = b.column_by_name("data").and_then(StringValues::new);
        let epoch_ms = b
            .column_by_name("epoch_ms")
            .and_then(|c| c.as_any().downcast_ref::<Int64Array>());
        let level = b
            .column_by_name("level")
            .and_then(|c| c.as_any().downcast_ref::<Int32Array>());
        let (Some(seq), Some(source), Some(data), Some(epoch_ms), Some(level)) =
            (seq, source, data, epoch_ms, level)
        else {
            return Err(datafusion::error::DataFusionError::Internal(
                "log read result missing an expected column".to_string(),
            ));
        };
        for i in 0..b.num_rows() {
            rows.push(crate::store::log_read::LogRow {
                seq: seq.value(i),
                key: key.as_ref().map(|k| k.value(i).to_string()),
                source: source.value(i).to_string(),
                data: data.value(i).to_string(),
                epoch_ms: epoch_ms.value(i),
                level: level.value(i),
            });
        }
    }
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::ipc::{decode_one_record_batch, encode_ipc};
    use crate::test_support::unique_dir;
    use datafusion::arrow::array::Int64Array;

    #[test]
    fn query_namespaces_resolves_joins_ctes_and_explain_without_decoys() {
        let ctx = make_ctx();
        for (sql, expected) in [
            ("SELECT 1", vec![]),
            (
                r#"SELECT * FROM "levanter.metrics""#,
                vec!["levanter.metrics"],
            ),
            (
                r#"WITH metrics AS (SELECT * FROM "levanter.metrics")
                   SELECT * FROM metrics JOIN "iris.task_state" ON true"#,
                vec!["iris.task_state", "levanter.metrics"],
            ),
            (
                r#"EXPLAIN ANALYZE WITH "iris.task_state" AS (SELECT 1 AS x)
                   SELECT * FROM "iris.task_state", "levanter.metrics""#,
                vec!["levanter.metrics"],
            ),
            (
                r#"SELECT * FROM (SELECT * FROM "Mixed.Case") nested
                   WHERE EXISTS (SELECT 1 FROM "log")"#,
                vec!["Mixed.Case", "log"],
            ),
        ] {
            let mut names = query_namespaces(&ctx, sql).unwrap();
            names.sort();
            assert_eq!(names, expected, "{sql}");
        }
    }

    #[test]
    fn truncate_sql_caps_on_char_boundary() {
        // Short SQL is returned unchanged.
        let short = "SELECT 1";
        assert_eq!(truncate_sql_for_log(short), short);
        // A long multibyte string must truncate WITHOUT panicking mid-codepoint
        // and gain a marker. 5000 '✓' (3 bytes each) exceeds the 4000-char cap;
        // byte-indexed truncation would panic here.
        let long: String = "✓".repeat(5000);
        let out = truncate_sql_for_log(&long);
        assert!(out.ends_with("…[truncated]"));
        assert_eq!(out.chars().filter(|&c| c == '✓').count(), 4000);
    }

    #[test]
    fn parse_query_timeout_variants() {
        // Absent, unparseable, and negative-ish garbage all fall back to the default.
        assert_eq!(
            parse_query_timeout(None),
            Some(Duration::from_secs(30)),
            "the default bounds clients that send no deadline; dashboards send their own"
        );
        assert_eq!(
            parse_query_timeout(Some("nonsense")),
            Some(DEFAULT_QUERY_TIMEOUT)
        );
        assert_eq!(parse_query_timeout(Some("-5")), Some(DEFAULT_QUERY_TIMEOUT));
        // An explicit millisecond budget (whitespace tolerated).
        assert_eq!(
            parse_query_timeout(Some("5000")),
            Some(Duration::from_millis(5000))
        );
        assert_eq!(
            parse_query_timeout(Some("  250 ")),
            Some(Duration::from_millis(250))
        );
        // Zero is the explicit disable escape hatch.
        assert_eq!(parse_query_timeout(Some("0")), None);
    }

    /// A table's maximum query time is a contract about how long retired
    /// objects stay readable, so neither a disabled server ceiling nor a longer
    /// caller deadline may lift it.
    #[test]
    fn a_table_bound_survives_a_disabled_server_ceiling() {
        let bound = Some(Duration::from_secs(30));
        assert_eq!(effective_query_timeout(None, None, bound), bound);
        assert_eq!(
            effective_query_timeout(None, Some(Duration::from_secs(600)), bound),
            bound,
            "a longer caller deadline cannot lift the table bound"
        );
        assert_eq!(
            effective_query_timeout(None, Some(Duration::from_secs(5)), bound),
            Some(Duration::from_secs(5)),
            "a shorter caller deadline still applies"
        );
        assert_eq!(
            effective_query_timeout(Some(Duration::from_secs(10)), None, bound),
            Some(Duration::from_secs(10)),
            "the server ceiling still applies when it is tighter"
        );
        assert_eq!(
            effective_query_timeout(None, None, None),
            None,
            "a read over no object-backed table keeps the configured ceiling"
        );
    }

    #[test]
    fn query_timeout_uses_the_earliest_available_deadline() {
        let server = Some(Duration::from_secs(10));
        let short_request = Some(Duration::from_secs(3));
        let long_request = Some(Duration::from_secs(30));

        assert_eq!(
            earliest_timeout(server, short_request),
            short_request,
            "a caller deadline must stop work before the server ceiling"
        );
        assert_eq!(earliest_timeout(server, long_request), server);
        assert_eq!(earliest_timeout(None, short_request), short_request);
        assert_eq!(earliest_timeout(server, None), server);
        assert_eq!(earliest_timeout(None, None), None);
    }

    #[tokio::test]
    async fn read_only_options_reject_mutations() {
        // The generic Query RPC exposes SELECT only. Each mutating statement is
        // rejected at plan verification as a `Plan` error (which the handler maps
        // to invalid_argument) — never executed, so nothing is created or written.
        // These plan without any registered table, so the rejection is the gate,
        // not a missing-table error.
        let ctx = make_ctx();
        let copy_target = std::env::temp_dir().join(format!(
            "finelog_copy_gate_{}.parquet",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let copy_sql = format!("COPY (SELECT 1 AS n) TO 'file://{}'", copy_target.display());
        let cases = [
            ("CREATE TABLE t (x INT)", "DDL not supported"),
            (copy_sql.as_str(), "DML not supported"),
            (
                "SET datafusion.execution.batch_size = 1",
                "Statement not supported",
            ),
        ];
        for (sql, expected) in cases {
            let err = match run_query_over(&ctx, Vec::new(), sql).await {
                Ok(_) => panic!("{sql} should have been rejected, but ran"),
                Err(e) => e,
            };
            assert!(
                matches!(err.find_root(), datafusion::error::DataFusionError::Plan(_)),
                "{sql} should be rejected as a Plan error, got: {err}"
            );
            assert!(
                err.to_string().contains(expected),
                "{sql} error should mention {expected:?}, got: {err}"
            );
        }
        // The rejected COPY must not have touched the VM filesystem.
        assert!(
            !copy_target.exists(),
            "COPY was rejected but still wrote {}",
            copy_target.display()
        );
    }

    #[tokio::test]
    async fn read_only_options_allow_select() {
        // The positive control: a plain SELECT still runs through the gated path.
        let ctx = make_ctx();
        let result = run_query_over(&ctx, Vec::new(), "SELECT 1 AS n")
            .await
            .unwrap();
        assert_eq!(
            result.batches.iter().map(|b| b.num_rows()).sum::<usize>(),
            1
        );
    }

    #[tokio::test]
    async fn select_one_roundtrips() {
        let ctx = make_ctx();
        let batches = ctx
            .sql("SELECT 1 AS n")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        assert_eq!(batches.len(), 1);
        let schema = batches[0].schema();
        // Encode -> decode through the wire IPC codec.
        let buf = encode_ipc(&schema, &batches).unwrap();
        let decoded = decode_one_record_batch(&buf).unwrap();
        assert_eq!(decoded.num_rows(), 1);
        assert_eq!(decoded.schema().field(0).name(), "n");
        let col = decoded
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        assert_eq!(col.value(0), 1);
    }

    #[tokio::test]
    async fn string_literal_is_utf8_not_utf8view() {
        // map_string_types_to_utf8view=false must make string results Utf8.
        let ctx = make_ctx();
        let batches = ctx
            .sql("SELECT 'hello' AS s")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        assert_eq!(
            batches[0].schema().field(0).data_type(),
            &datafusion::arrow::datatypes::DataType::Utf8
        );
    }

    fn contains_utf8_view(data_type: &DataType) -> bool {
        match data_type {
            DataType::Utf8View => true,
            DataType::List(field)
            | DataType::ListView(field)
            | DataType::FixedSizeList(field, _)
            | DataType::LargeList(field)
            | DataType::LargeListView(field)
            | DataType::Map(field, _) => contains_utf8_view(field.data_type()),
            DataType::Struct(fields) => fields
                .iter()
                .any(|field| contains_utf8_view(field.data_type())),
            DataType::Dictionary(key, value) => {
                contains_utf8_view(key) || contains_utf8_view(value)
            }
            DataType::RunEndEncoded(run_ends, values) => {
                contains_utf8_view(run_ends.data_type()) || contains_utf8_view(values.data_type())
            }
            DataType::Union(fields, _) => fields
                .iter()
                .any(|(_, field)| contains_utf8_view(field.data_type())),
            _ => false,
        }
    }

    #[tokio::test]
    async fn query_normalizes_nested_utf8view_columns_on_ipc_wire() {
        // Scanned Utf8 columns enter DataFusion as Utf8View; aggregates and
        // nested constructors (`array_agg`, `named_struct`, `map`, fixed/large
        // list casts) wrap Utf8View inside composite types that older Arrow IPC
        // readers (such as the dashboard's apache-arrow JS client) reject with
        // `Unrecognized type: "undefined" (24)`.
        use crate::query::provider::NamespaceProvider;
        use crate::store::segment::{discover_segments, write_segment_to_dir};
        use datafusion::arrow::array::{
            AsArray, FixedSizeListArray, LargeListArray, ListArray, MapArray, StringArray,
            StructArray,
        };
        use datafusion::arrow::compute::concat_batches;
        use datafusion::arrow::ipc::reader::StreamReader;

        let dir = unique_dir("nested_utf8view");
        let schema: SchemaRef = Arc::new(ArrowSchema::new(vec![
            Field::new("seq", DataType::Int64, false),
            Field::new("job_id", DataType::Utf8, false),
            Field::new("tags", DataType::Utf8, true),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3, 4])),
                Arc::new(StringArray::from(vec!["job-b", "job-a", "job-c", "job-d"])),
                Arc::new(StringArray::from(vec![
                    Some(r#"{"gh_issue":"101"}"#),
                    Some(r#"{"gh_issue":"101"}"#),
                    Some(r#"{"gh_issue":"202"}"#),
                    None,
                ])),
            ],
        )
        .unwrap();
        write_segment_to_dir(&dir, 1, 1, &batch).unwrap();
        let paths: Vec<String> = discover_segments(&dir)
            .iter()
            .map(|p| p.to_string_lossy().into_owned())
            .collect();

        let sql = r#"
            SELECT
                array_agg(job_id ORDER BY job_id) AS jobs,
                arrow_cast(array_agg(job_id ORDER BY job_id), 'LargeList(Utf8View)') AS large_jobs,
                arrow_cast([min(job_id), max(job_id)], 'FixedSizeList(2, Utf8View)') AS bounds,
                named_struct(
                    'first_job', min(job_id),
                    'jobs', array_agg(job_id ORDER BY job_id)
                ) AS detail,
                map([min(job_id)], [max(job_id)]) AS span_map,
                json_get(tags, 'gh_issue') AS gh_issue
            FROM "iris.controller_db__job_config"
            WHERE tags IS NOT NULL
            GROUP BY gh_issue
            ORDER BY gh_issue
        "#;

        let provider =
            NamespaceProvider::build_with_local_artifacts(Arc::clone(&schema), &paths).unwrap();
        let ctx = make_ctx();
        let result = run_query_over(
            &ctx,
            vec![RegisteredProvider {
                name: "iris.controller_db__job_config".to_string(),
                provider,
            }],
            sql,
        )
        .await
        .unwrap();

        for field in result.schema.fields() {
            assert!(
                !contains_utf8_view(field.data_type()),
                "field {} leaked Utf8View: {:?}",
                field.name(),
                field.data_type()
            );
        }

        let wire = encode_ipc(&result.schema, &result.batches).unwrap();
        let reader = StreamReader::try_new(std::io::Cursor::new(&wire), None).unwrap();
        let wire_schema = reader.schema();
        for field in wire_schema.fields() {
            assert!(
                !contains_utf8_view(field.data_type()),
                "wire field {} leaked Utf8View: {:?}",
                field.name(),
                field.data_type()
            );
        }
        let wire_batches: Vec<RecordBatch> = reader.map(|b| b.unwrap()).collect();
        let decoded = concat_batches(&wire_schema, &wire_batches).unwrap();
        assert_eq!(decoded.num_rows(), 2);

        let strings_of = |values: &datafusion::arrow::array::ArrayRef| -> Vec<String> {
            values
                .as_string::<i32>()
                .iter()
                .map(|v| v.unwrap().to_string())
                .collect()
        };

        let jobs = decoded
            .column_by_name("jobs")
            .unwrap()
            .as_any()
            .downcast_ref::<ListArray>()
            .unwrap();
        assert_eq!(strings_of(&jobs.value(0)), vec!["job-a", "job-b"]);
        assert_eq!(strings_of(&jobs.value(1)), vec!["job-c"]);

        let large_jobs = decoded
            .column_by_name("large_jobs")
            .unwrap()
            .as_any()
            .downcast_ref::<LargeListArray>()
            .unwrap();
        assert_eq!(strings_of(&large_jobs.value(0)), vec!["job-a", "job-b"]);

        let bounds = decoded
            .column_by_name("bounds")
            .unwrap()
            .as_any()
            .downcast_ref::<FixedSizeListArray>()
            .unwrap();
        assert_eq!(strings_of(&bounds.value(0)), vec!["job-a", "job-b"]);

        let detail = decoded
            .column_by_name("detail")
            .unwrap()
            .as_any()
            .downcast_ref::<StructArray>()
            .unwrap();
        assert_eq!(
            detail
                .column_by_name("first_job")
                .unwrap()
                .as_string::<i32>()
                .value(0),
            "job-a"
        );
        let detail_jobs = detail
            .column_by_name("jobs")
            .unwrap()
            .as_any()
            .downcast_ref::<ListArray>()
            .unwrap();
        assert_eq!(strings_of(&detail_jobs.value(0)), vec!["job-a", "job-b"]);

        let span_map = decoded
            .column_by_name("span_map")
            .unwrap()
            .as_any()
            .downcast_ref::<MapArray>()
            .unwrap();
        assert_eq!(span_map.keys().as_string::<i32>().value(0), "job-a");
        assert_eq!(span_map.values().as_string::<i32>().value(0), "job-b");

        let gh_issue = decoded
            .column_by_name("gh_issue")
            .unwrap()
            .as_string::<i32>();
        assert_eq!(gh_issue.value(0), "101");
        assert_eq!(gh_issue.value(1), "202");

        // An empty result still emits the normalized typed-empty schema on the wire.
        let empty_provider =
            NamespaceProvider::build_with_local_artifacts(Arc::clone(&schema), &paths).unwrap();
        let empty = run_query_over(
            &ctx,
            vec![RegisteredProvider {
                name: "iris.controller_db__job_config".to_string(),
                provider: empty_provider,
            }],
            r#"SELECT array_agg(job_id) AS jobs FROM "iris.controller_db__job_config" WHERE FALSE"#,
        )
        .await
        .unwrap();
        let empty_wire = encode_ipc(&empty.schema, &empty.batches).unwrap();
        let empty_reader = StreamReader::try_new(std::io::Cursor::new(&empty_wire), None).unwrap();
        assert!(!contains_utf8_view(
            empty_reader.schema().field(0).data_type()
        ));

        // Union types (which arrow::compute::cast does not cast directly) also
        // normalize nested Utf8View children cleanly.
        use datafusion::arrow::array::StringViewArray;
        use datafusion::arrow::buffer::{OffsetBuffer, ScalarBuffer};
        use datafusion::arrow::datatypes::UnionMode;

        let union_fields = UnionFields::try_new(
            vec![0, 1],
            vec![
                Arc::new(Field::new("str", DataType::Utf8View, true)),
                Arc::new(Field::new("num", DataType::Int64, true)),
            ],
        )
        .unwrap();
        let union_array = UnionArray::try_new(
            union_fields.clone(),
            ScalarBuffer::from(vec![0_i8, 1_i8]),
            None,
            vec![
                Arc::new(StringViewArray::from(vec![Some("job-u"), None])) as ArrayRef,
                Arc::new(Int64Array::from(vec![None, Some(7)])) as ArrayRef,
            ],
        )
        .unwrap();
        let list_union_item = Arc::new(Field::new(
            "item",
            DataType::Union(union_fields, UnionMode::Sparse),
            true,
        ));
        let list_union = ListArray::try_new(
            Arc::clone(&list_union_item),
            OffsetBuffer::new(ScalarBuffer::from(vec![0_i32, 2_i32])),
            Arc::new(union_array),
            None,
        )
        .unwrap();
        let union_schema: SchemaRef = Arc::new(ArrowSchema::new(vec![Field::new(
            "items",
            list_union.data_type().clone(),
            false,
        )]));
        let union_batch =
            RecordBatch::try_new(Arc::clone(&union_schema), vec![Arc::new(list_union)]).unwrap();
        let (norm_union_schema, norm_union_batches) =
            normalize_result(&union_schema, vec![union_batch]).unwrap();
        assert!(!contains_utf8_view(norm_union_schema.field(0).data_type()));
        let norm_union_list = norm_union_batches[0].column(0).as_list::<i32>();
        let norm_union = norm_union_list
            .values()
            .as_any()
            .downcast_ref::<UnionArray>()
            .unwrap();
        assert_eq!(norm_union.child(0).as_string::<i32>().value(0), "job-u");

        std::fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn compat_udfs_resolve_in_sql() {
        let ctx = make_ctx();
        let batches = ctx
            .sql("SELECT prefix('/a/b', '/a') AS p, regexp_matches('/x/y', 'x/.*') AS r, contains('100% done', '100%') AS c")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        use datafusion::arrow::array::BooleanArray;
        for (i, expected) in [true, true, true].iter().enumerate() {
            let col = batches[0]
                .column(i)
                .as_any()
                .downcast_ref::<BooleanArray>()
                .unwrap();
            assert_eq!(col.value(0), *expected, "col {i}");
        }
    }

    #[tokio::test]
    async fn prefix_fetch_returns_exactly_the_prefix_rows() {
        // End-to-end guard for the PREFIX key-range rewrite: keys chosen to
        // straddle the half-open range [P, succ(P)) for P = "/a/". A wrong
        // successor would drop "/a/*" rows or leak "/ab/1" / "/b/1"; "/a" sits
        // just below the lower bound. The result set (not the SQL) is asserted.
        use crate::proto::finelog::logging::MatchScope;
        use crate::query::provider::NamespaceProvider;
        use crate::store::log_read::build_log_predicates;
        use crate::store::segment::{discover_segments, write_segment_to_dir};
        use datafusion::arrow::array::{Int32Array, Int64Array, StringArray};
        use datafusion::arrow::datatypes::DataType;

        let dir = std::env::temp_dir().join(format!(
            "finelog_prefix_fetch_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();

        let keys = ["/a", "/a/1", "/a/2", "/ab/1", "/b/1"];
        let schema: SchemaRef = Arc::new(ArrowSchema::new(vec![
            Field::new("seq", DataType::Int64, false),
            Field::new("key", DataType::Utf8, false),
            Field::new("source", DataType::Utf8, false),
            Field::new("data", DataType::Utf8, false),
            Field::new("epoch_ms", DataType::Int64, false),
            Field::new("level", DataType::Int32, false),
        ]));
        let n = keys.len() as i64;
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from_iter_values(1..=n)),
                Arc::new(StringArray::from(keys.to_vec())),
                Arc::new(StringArray::from(vec!["stdout"; keys.len()])),
                Arc::new(StringArray::from(vec!["line"; keys.len()])),
                Arc::new(Int64Array::from_iter_values(1..=n)),
                Arc::new(Int32Array::from(vec![2; keys.len()])),
            ],
        )
        .unwrap();
        write_segment_to_dir(&dir, 1, 1, &batch).unwrap();
        let paths: Vec<String> = discover_segments(&dir)
            .iter()
            .map(|p| p.to_string_lossy().into_owned())
            .collect();

        let provider = NamespaceProvider::build_with_local_artifacts(schema, &paths).unwrap();
        let preds = build_log_predicates("/a/", 0, MatchScope::MATCH_SCOPE_PREFIX).unwrap();
        let ctx = make_ctx();
        let rows = fetch_log_rows(
            &ctx,
            provider,
            &preds.where_parts,
            preds.include_key,
            true,
            100,
        )
        .await
        .unwrap();
        let mut got: Vec<String> = rows.into_iter().filter_map(|r| r.key).collect();
        got.sort();
        assert_eq!(got, vec!["/a/1".to_string(), "/a/2".to_string()]);

        std::fs::remove_dir_all(&dir).ok();
    }

    /// The real store-form `log` arrow schema (single source of truth), so these
    /// tests track any column change instead of hand-copying the layout.
    fn log_arrow() -> SchemaRef {
        crate::store::schema::schema_to_arrow(&crate::store::schema::with_implicit_seq(
            crate::store::store::log_registered_schema(),
        ))
    }

    /// The same schema minus the `cluster` column — the layout of a segment
    /// written before the column was added, expressed as a derivation rather than
    /// a duplicated literal.
    fn log_arrow_pre_cluster() -> SchemaRef {
        let fields: Vec<Field> = log_arrow()
            .fields()
            .iter()
            .filter(|f| f.name() != "cluster")
            .map(|f| f.as_ref().clone())
            .collect();
        Arc::new(ArrowSchema::new(fields))
    }

    #[tokio::test]
    async fn cluster_filter_namespaces_mixed_old_and_new_segments() {
        // The read filter namespaces a global finelog by server-stamped origin
        // across the realistic production mix: new segments carry the `cluster`
        // column; a pre-evolution segment lacks it and null-fills on read. A
        // `cluster = <peer>` filter returns exactly that peer's rows (excluding
        // other peers and the null-filled legacy rows); an empty filter returns
        // every origin — the local single-cluster read behavior.
        use crate::proto::finelog::logging::MatchScope;
        use crate::query::provider::NamespaceProvider;
        use crate::store::log_read::{add_cluster_filter, build_log_predicates};
        use crate::store::segment::{discover_segments, write_segment_to_dir};
        use datafusion::arrow::array::{Int32Array, Int64Array, StringArray};

        let dir = unique_dir("cluster_mixed");
        let full = log_arrow();

        // A post-evolution segment stamped for two federated peers.
        let new_batch = RecordBatch::try_new(
            Arc::clone(&full),
            vec![
                Arc::new(Int64Array::from_iter_values(1..=2)),
                Arc::new(StringArray::from(vec!["/job/alpha", "/job/bravo"])),
                Arc::new(StringArray::from(vec!["stdout"; 2])),
                Arc::new(StringArray::from(vec!["line"; 2])),
                Arc::new(Int64Array::from_iter_values(1..=2)),
                Arc::new(Int32Array::from(vec![2; 2])),
                Arc::new(StringArray::from(vec!["alpha", "bravo"])),
            ],
        )
        .unwrap();
        write_segment_to_dir(&dir, 1, 1, &new_batch).unwrap();

        // A pre-evolution segment with no `cluster` column at all.
        let legacy_batch = RecordBatch::try_new(
            log_arrow_pre_cluster(),
            vec![
                Arc::new(Int64Array::from_iter_values(3..=3)),
                Arc::new(StringArray::from(vec!["/job/legacy"])),
                Arc::new(StringArray::from(vec!["stdout"; 1])),
                Arc::new(StringArray::from(vec!["line"; 1])),
                Arc::new(Int64Array::from_iter_values(3..=3)),
                Arc::new(Int32Array::from(vec![2; 1])),
            ],
        )
        .unwrap();
        write_segment_to_dir(&dir, 1, 3, &legacy_batch).unwrap();

        let paths: Vec<String> = discover_segments(&dir)
            .iter()
            .map(|p| p.to_string_lossy().into_owned())
            .collect();
        let ctx = make_ctx();

        // Read every `/job/` key visible under the given cluster filter, sorted.
        let read_keys = |cluster: &str| {
            let mut preds =
                build_log_predicates("/job/", 0, MatchScope::MATCH_SCOPE_PREFIX).unwrap();
            add_cluster_filter(&mut preds.where_parts, cluster);
            NamespaceProvider::build_with_local_artifacts(Arc::clone(&full), &paths)
                .map(|provider| (provider, preds))
                .unwrap()
        };
        let sorted_keys = |mut rows: Vec<crate::store::log_read::LogRow>| {
            rows.sort_by(|a, b| a.key.cmp(&b.key));
            rows.into_iter()
                .filter_map(|r| r.key)
                .collect::<Vec<String>>()
        };

        // Filtered to one peer → only that peer's row.
        let (provider, preds) = read_keys("alpha");
        let rows = fetch_log_rows(
            &ctx,
            provider,
            &preds.where_parts,
            preds.include_key,
            false,
            100,
        )
        .await
        .unwrap();
        assert_eq!(sorted_keys(rows), vec!["/job/alpha".to_string()]);

        // Empty filter → every origin, including the null-filled legacy row.
        let (provider, preds) = read_keys("");
        let rows = fetch_log_rows(
            &ctx,
            provider,
            &preds.where_parts,
            preds.include_key,
            false,
            100,
        )
        .await
        .unwrap();
        assert_eq!(
            sorted_keys(rows),
            vec![
                "/job/alpha".to_string(),
                "/job/bravo".to_string(),
                "/job/legacy".to_string(),
            ]
        );

        std::fs::remove_dir_all(&dir).ok();
    }
}
