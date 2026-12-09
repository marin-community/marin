//! `finelog.stats.StatsService` trait impl.
//!
//! Handlers return OWNED response messages (JSON-codec safety) and wrap the
//! blocking rusqlite-backed `Store` calls in `spawn_blocking`. The store call
//! result is decoded into proto messages back on the async side. The wire
//! `effective_schema` strips the implicit `seq` column.

use std::collections::HashSet;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use buffa::MessageField;
use connectrpc::{ConnectError, RequestContext, ServiceRequest, ServiceResult};
use datafusion::error::DataFusionError;

use crate::errors::StatsError;
use crate::policies::{managed_storage_policy_for, registration_namespace_for};
use crate::proto::finelog::stats::{
    AbortTableMigrationRequest, AbortTableMigrationResponse, DropTableRequest, DropTableResponse,
    GetTableSchemaRequest, GetTableSchemaResponse, GetTableStatusRequest, GetTableStatusResponse,
    ListNamespacesRequest, ListNamespacesResponse, ListRelayStatusRequest, ListRelayStatusResponse,
    NamespaceInfo, QueryRequest, QueryResponse, RegisterTableRequest, RegisterTableResponse,
    ReportRelayNamespaceStatus, ReportRelayStatusRequest, ReportRelayStatusResponse, StatsService,
    WriteRowsRequest, WriteRowsResponse,
};
use crate::query::{
    make_ctx, query_namespaces, query_timeout, run_query_over, run_within_query_timeout,
    slow_query_log_ms, truncate_sql_for_log,
};
use crate::server::auth::{request_identity, AuthIdentity};
use crate::server::relay_status::RelayStatusRegistry;
use crate::server::MAX_QUERY_RESULT_BYTES;
use crate::store::catalog::SpecLifecycle;
use crate::store::ipc::encode_ipc;
use crate::store::policy::StoragePolicy;
use crate::store::schema::{
    ignored_forwarded_schema_columns, schema_from_proto_view, schema_to_proto_owned, Schema,
};
use crate::store::store::ForwardedWrite;
use crate::store::table::ingest::DEFAULT_PERSIST_TIMEOUT;
use crate::store::table_spec::ValidatedTableSpec;
use crate::store::Store;
use crate::telemetry_policy::{is_forwarded_telemetry_namespace, TELEMETRY_NAMESPACE};

/// A per-destination durability wait above this is worth naming in the log:
/// it points at the table whose flush cadence is holding acks up.
const SLOW_PERSIST_WARN_THRESHOLD: std::time::Duration = std::time::Duration::from_secs(5);

pub struct StatsServiceImpl {
    store: Arc<Store>,
    ignored_forwarded_telemetry_columns: Mutex<HashSet<String>>,
    relay_status: RelayStatusRegistry,
}

struct RegistrationOutcome {
    namespace: String,
    schema: Schema,
    policy: StoragePolicy,
    ignored_columns: Vec<String>,
    spec_lifecycle: SpecLifecycle,
    object_backed: bool,
}

impl StatsServiceImpl {
    pub fn new(store: Arc<Store>) -> Self {
        Self {
            store,
            ignored_forwarded_telemetry_columns: Mutex::new(HashSet::new()),
            relay_status: RelayStatusRegistry::default(),
        }
    }

    fn report_ignored_forwarded_telemetry_columns(&self, columns: Vec<String>) {
        let mut seen = self.ignored_forwarded_telemetry_columns.lock().unwrap();
        let new_columns: Vec<String> = columns
            .into_iter()
            .filter(|column| seen.insert(column.clone()))
            .collect();
        if !new_columns.is_empty() {
            tracing::warn!(
                namespace = TELEMETRY_NAMESPACE,
                columns = ?new_columns,
                "finelog hub: ignoring candidate-only nullable telemetry columns",
            );
        }
    }
}

fn is_forwarded_telemetry(ctx: &RequestContext, namespace: &str) -> bool {
    is_forwarded_telemetry_namespace(namespace)
        && matches!(request_identity(ctx), Some(AuthIdentity::Jwt { .. }))
}

/// Run a blocking store closure on the blocking pool, mapping a JoinError to
/// an internal ConnectError and a StatsError to its mapped code.
async fn run_blocking<T, F>(f: F) -> Result<T, ConnectError>
where
    F: FnOnce() -> Result<T, StatsError> + Send + 'static,
    T: Send + 'static,
{
    match tokio::task::spawn_blocking(f).await {
        Ok(Ok(v)) => Ok(v),
        Ok(Err(e)) => Err(e.into()),
        Err(join) => Err(ConnectError::internal(format!(
            "store task panicked: {join}"
        ))),
    }
}

/// The origin cluster to stamp on a WriteRows batch, bound to the credential
/// that carried it — the stats-plane analogue of the log plane's
/// `authorized_cluster`. A forwarding JWT names exactly one cluster, so its rows
/// are attributed to it regardless of what the batch carried; this is what makes
/// cross-cluster attribution independent of whether the sender's local schema
/// held the implicit origin column (the federation gap where forwarded `iris.*`
/// stats from a finelog whose namespace predates that column arrive unstamped).
/// A trusted-network writer carries no per-writer identity and names its own
/// origin (empty for a local write), so its batch is left as supplied.
fn write_origin_cluster(ctx: &RequestContext) -> Result<Option<String>, ConnectError> {
    match request_identity(ctx) {
        Some(AuthIdentity::Jwt { cluster }) => Ok(Some(cluster.clone())),
        Some(AuthIdentity::Network) => Ok(None),
        None => Err(ConnectError::internal(
            "finelog: request reached a handler with no auth identity",
        )),
    }
}

fn relay_cluster(ctx: &RequestContext) -> Result<String, ConnectError> {
    match request_identity(ctx) {
        Some(AuthIdentity::Jwt { cluster }) => Ok(cluster.clone()),
        _ => Err(ConnectError::permission_denied(
            "relay status requires a forwarding JWT",
        )),
    }
}

/// Map a DataFusion query error to the right Connect status: a SQL parse /
/// plan / schema / catalog / unsupported fault is a client error ->
/// `invalid_argument`; `ResourcesExhausted` -> `resource_exhausted`; anything
/// else (IO, execution-time, internal) is a server fault -> `internal`. Reading
/// a server bug back as `invalid_argument` would wrongly blame the client.
///
/// `find_root` unwraps `Context`/`External`/`Shared` wrappers so a plan error
/// buried under context still classifies as `invalid_argument`.
fn map_query_error(e: DataFusionError) -> ConnectError {
    let msg = format!("query failed: {e}");
    if crate::query::is_read_deadline(&e) {
        return ConnectError::deadline_exceeded(msg);
    }
    match e.find_root() {
        DataFusionError::SQL(..)
        | DataFusionError::Plan(_)
        | DataFusionError::SchemaError(..)
        | DataFusionError::NotImplemented(_) => ConnectError::invalid_argument(msg),
        DataFusionError::ResourcesExhausted(_) => ConnectError::resource_exhausted(msg),
        _ => ConnectError::internal(msg),
    }
}

// Naming the concrete `ServiceResult<T>` return type (per the connectrpc
// cookbook) refines the trait's `impl Encodable<T> + Send`; that is intentional.
#[allow(refining_impl_trait)]
impl StatsService for StatsServiceImpl {
    async fn register_table(
        &self,
        ctx: RequestContext,
        request: ServiceRequest<'_, RegisterTableRequest>,
    ) -> ServiceResult<RegisterTableResponse> {
        let namespace = request
            .namespace
            .ok_or_else(|| ConnectError::invalid_argument("namespace required"))?
            .to_string();
        let schema_view = request
            .schema
            .as_option()
            .ok_or_else(|| ConnectError::invalid_argument("schema required"))?;
        let schema: Schema = schema_from_proto_view(schema_view)?;
        let requested_policy = StoragePolicy::from_proto_view(request.storage_policy.as_option());
        // Managed namespaces own their storage policy; validate the table spec
        // against the managed policy, not the client's copy, which may lag the
        // current policy rules (e.g. a legacy table registered under an older
        // cap). An explicit conflicting local_cache in the spec still fails.
        let ns = registration_namespace_for(&namespace)?;
        let policy = managed_storage_policy_for(&ns)?.unwrap_or(requested_policy);
        let validated_table_spec = request
            .table_spec
            .as_option()
            .map(|view| ValidatedTableSpec::from_view(view, &schema, &policy))
            .transpose()?;
        let forwarded_telemetry = is_forwarded_telemetry(&ctx, &namespace);

        let store = Arc::clone(&self.store);
        let outcome = run_blocking(move || {
            if forwarded_telemetry {
                if validated_table_spec.is_some() {
                    return Err(StatsError::SchemaValidation(
                        "forwarded telemetry registration cannot change table_spec".to_string(),
                    ));
                }
                match store.get_table_schema(&ns) {
                    Ok(effective) => {
                        let ignored = ignored_forwarded_schema_columns(&schema, &effective)?;
                        let effective_policy = store.get_policy(&ns)?;
                        let spec_lifecycle = store.spec_lifecycle(&ns)?;
                        return Ok(RegistrationOutcome {
                            namespace: ns,
                            schema: effective,
                            policy: effective_policy,
                            ignored_columns: ignored,
                            spec_lifecycle,
                            object_backed: false,
                        });
                    }
                    Err(StatsError::NamespaceNotFound(_)) => {}
                    Err(error) => return Err(error),
                }
            }
            if let Some(validated) = validated_table_spec {
                if validated.cache_policy != policy {
                    return Err(StatsError::SchemaValidation(
                        "table_spec local_cache does not match the server-managed storage policy"
                            .to_string(),
                    ));
                }
                let registration = store.register_versioned_table(&ns, validated)?;
                return Ok(RegistrationOutcome {
                    namespace: ns,
                    schema: registration.schema,
                    policy: registration.policy,
                    ignored_columns: Vec::new(),
                    spec_lifecycle: registration.spec_lifecycle,
                    object_backed: registration.object_backed,
                });
            }
            let effective = store.register_table(&ns, schema, policy)?;
            let effective_policy = store.get_policy(&ns)?;
            let spec_lifecycle = store.spec_lifecycle(&ns)?;
            // Under object-store acknowledgement a new table starts object-backed
            // and is published like a versioned registration.
            let object_backed = store.namespace_uses_object_state(&ns)?;
            Ok(RegistrationOutcome {
                namespace: ns,
                schema: effective,
                policy: effective_policy,
                ignored_columns: Vec::new(),
                spec_lifecycle,
                object_backed,
            })
        })
        .await?;
        self.report_ignored_forwarded_telemetry_columns(outcome.ignored_columns);
        if outcome.object_backed {
            self.store
                .publish_object_catalog(&outcome.namespace)
                .await?;
        }

        connectrpc::Response::ok(RegisterTableResponse {
            effective_schema: MessageField::some(schema_to_proto_owned(&outcome.schema)),
            effective_policy: MessageField::some(outcome.policy.to_proto_owned()),
            active_table_spec_version: Some(outcome.spec_lifecycle.active_version()),
            desired_table_spec_version: Some(outcome.spec_lifecycle.desired_version()),
            transition_phase: Some(outcome.spec_lifecycle.phase.into()),
            ..Default::default()
        })
    }

    async fn write_rows(
        &self,
        ctx: RequestContext,
        request: ServiceRequest<'_, WriteRowsRequest>,
    ) -> ServiceResult<WriteRowsResponse> {
        let namespace = request
            .namespace
            .ok_or_else(|| ConnectError::invalid_argument("namespace required"))?
            .to_string();
        // Resolve the origin cluster from the credential before the blocking
        // hop so a forwarding writer's rows are stamped with its cluster.
        let origin_cluster = write_origin_cluster(&ctx)?;
        let forwarded_telemetry =
            origin_cluster.is_some() && is_forwarded_telemetry_namespace(&namespace);
        let request = request.to_owned_message();

        let store = Arc::clone(&self.store);
        let ns = namespace.clone();
        let outcome = run_blocking(move || {
            // The bytes field shares the decoded request body across this blocking hop.
            let arrow_ipc = request.arrow_ipc.as_deref().unwrap_or(&[]);
            if forwarded_telemetry {
                return store.write_forwarded_telemetry_rows(
                    &ns,
                    arrow_ipc,
                    origin_cluster
                        .as_deref()
                        .expect("forwarded telemetry has an origin cluster"),
                );
            }
            store.write_ingestion_rows(&ns, arrow_ipc, origin_cluster.as_deref())
        })
        .await?;
        let ForwardedWrite {
            rows_written,
            persisted_targets,
            ignored_columns,
        } = outcome;
        self.report_ignored_forwarded_telemetry_columns(ignored_columns);

        // The server does not auto-cancel on the client deadline; enforce the
        // durability await ourselves, bounded by the remaining budget (falling
        // back to DEFAULT_PERSIST_TIMEOUT). A forwarded telemetry batch fans
        // out to many namespaces whose flushes run independently, so the waits
        // run concurrently: the ack costs the slowest destination, not the sum.
        let budget = ctx.time_remaining().unwrap_or(DEFAULT_PERSIST_TIMEOUT);
        let waits = persisted_targets
            .into_iter()
            .map(|(destination, last_seq)| {
                let store = Arc::clone(&self.store);
                async move {
                    let started = std::time::Instant::now();
                    store
                        .await_persisted(&destination, last_seq, budget)
                        .await?;
                    Ok::<_, StatsError>((destination, started.elapsed()))
                }
            });
        let waited = futures::future::try_join_all(waits).await?;
        if let Some((destination, wait)) = waited.iter().max_by_key(|(_, wait)| *wait) {
            if *wait > SLOW_PERSIST_WARN_THRESHOLD {
                tracing::warn!(
                    namespace = %destination,
                    waited_ms = wait.as_millis() as u64,
                    "write ack waited on this destination's flush"
                );
            }
        }

        connectrpc::Response::ok(WriteRowsResponse::default().with_rows_written(rows_written))
    }

    async fn query(
        &self,
        ctx: RequestContext,
        request: ServiceRequest<'_, QueryRequest>,
    ) -> ServiceResult<QueryResponse> {
        let request_started = Instant::now();
        let sql = request.sql.unwrap_or("").to_string();
        let query_ctx = make_ctx();
        crate::query::bind_read_deadline(
            &query_ctx,
            ctx.time_remaining()
                .map(|remaining| tokio::time::Instant::now() + remaining),
        );
        let admission = query_ctx
            .copied_config()
            .get_extension::<crate::store::object_store::QueryCacheAdmission>()
            .unwrap();
        let names = query_namespaces(&query_ctx, &sql).map_err(map_query_error)?;

        // DataFusion opens legacy Parquet files during collect(), so keep the
        // visibility guard through the scan. Legacy replacement and drop_table
        // can unlink those files after the guard is released.
        let visibility_started = Instant::now();
        let _read_guard = if names.is_empty() {
            None
        } else {
            Some(self.store.query_visibility().read().await)
        };
        let visibility_wait = visibility_started.elapsed();

        // Plan only referenced namespaces from their pinned state (schema, bounds,
        // partitions, exact object references) on the blocking pool. Objects are
        // localized later, and only for the segments the scan selects.
        let store = Arc::clone(&self.store);
        let provider_started = Instant::now();
        let providers = run_blocking(move || store.query_providers(&names)).await?;
        let provider_elapsed = provider_started.elapsed();
        // Object-backed tables bound the read themselves; that bound cannot be
        // configured away.
        let table_bound = crate::query::snapshot_deadline(&providers)
            .map(|deadline| deadline.saturating_duration_since(tokio::time::Instant::now()));
        let fills = admission.cancel_on_drop(query_timeout(ctx.time_remaining(), table_bound));

        // DataFusion schedules its own CPU tasks; await sql()/collect() directly
        // (no spawn_blocking). Errors map by variant: parse/plan/schema/catalog
        // faults are client errors, IO/execution faults are server errors.
        //
        // Bound execution by the earlier of the server ceiling and the caller's
        // remaining budget. On elapse the query future is dropped (aborting the
        // scan), so a timed-out caller cannot leave CPU work behind.
        let query = run_query_over(&query_ctx, providers, &sql);
        let result = run_within_query_timeout(
            query_timeout(ctx.time_remaining(), table_bound),
            query,
            |timeout| {
                tracing::warn!(
                    deadline_ms = timeout.as_millis() as u64,
                    sql = %truncate_sql_for_log(&sql),
                    "query aborted: exceeded deadline",
                );
                ConnectError::deadline_exceeded(format!(
                    "query exceeded deadline of {} ms",
                    timeout.as_millis()
                ))
            },
            map_query_error,
        )
        .await?;

        let row_count: i64 = result.batches.iter().map(|b| b.num_rows() as i64).sum();
        // The schema is captured from the planned DataFrame, so an empty result
        // still emits the correct typed schema (the typed-empty contract).
        let encode_started = Instant::now();
        let buf = encode_ipc(&result.schema, &result.batches)
            .map_err(|e| ConnectError::internal(format!("encode query result: {e}")))?;
        let encode = encode_started.elapsed();
        // No server-side row cap; the result-size limit maps to resource_exhausted.
        if buf.len() > MAX_QUERY_RESULT_BYTES {
            return Err(ConnectError::resource_exhausted(format!(
                "query result {} bytes exceeds {MAX_QUERY_RESULT_BYTES} message limit",
                buf.len()
            )));
        }
        let total = request_started.elapsed();
        if total.as_millis() >= slow_query_log_ms() {
            tracing::warn!(
                total_ms = total.as_millis() as u64,
                visibility_wait_ms = visibility_wait.as_millis() as u64,
                provider_ms = provider_elapsed.as_millis() as u64,
                logical_plan_ms = result.timings.logical_plan.as_millis() as u64,
                physical_plan_ms = result.timings.physical_plan.as_millis() as u64,
                execution_ms = result.timings.execution.as_millis() as u64,
                normalize_ms = result.timings.normalize.as_millis() as u64,
                encode_ms = encode.as_millis() as u64,
                rows = row_count,
                response_bytes = buf.len(),
                sql = %truncate_sql_for_log(&sql),
                "slow Query RPC stage breakdown",
            );
        }
        fills.complete();
        connectrpc::Response::ok(
            QueryResponse::default()
                .with_arrow_ipc(buf)
                .with_row_count(row_count),
        )
    }

    async fn drop_table(
        &self,
        _ctx: RequestContext,
        request: ServiceRequest<'_, DropTableRequest>,
    ) -> ServiceResult<DropTableResponse> {
        let namespace = request
            .namespace
            .ok_or_else(|| ConnectError::invalid_argument("namespace required"))?
            .to_string();
        // Structural mutation: take the query-visibility WRITE guard so no
        // in-flight query/FetchLogs scan is reading the segment files we are
        // about to unlink. New readers block until the drop completes.
        let _write_guard = self.store.query_visibility().write().await;
        let store = Arc::clone(&self.store);
        run_blocking(move || store.drop_table(&namespace)).await?;
        connectrpc::Response::ok(DropTableResponse::default())
    }

    async fn list_namespaces(
        &self,
        _ctx: RequestContext,
        _request: ServiceRequest<'_, ListNamespacesRequest>,
    ) -> ServiceResult<ListNamespacesResponse> {
        let store = Arc::clone(&self.store);
        let entries = run_blocking(move || store.list_namespaces_with_stats()).await?;
        let namespaces: Vec<NamespaceInfo> = entries
            .into_iter()
            .map(|(name, schema, stats, policy)| {
                let info = NamespaceInfo::default()
                    .with_namespace(name)
                    .with_row_count(stats.row_count)
                    .with_byte_size(stats.byte_size)
                    .with_min_seq(stats.min_seq)
                    .with_max_seq(stats.max_seq)
                    .with_segment_count(stats.segment_count);
                NamespaceInfo {
                    segment_count_by_level: stats.segment_count_by_level,
                    schema: MessageField::some(schema_to_proto_owned(&schema)),
                    storage_policy: MessageField::some(policy.to_proto_owned()),
                    ..info
                }
            })
            .collect();
        connectrpc::Response::ok(ListNamespacesResponse {
            namespaces,
            ..Default::default()
        })
    }

    async fn get_table_schema(
        &self,
        _ctx: RequestContext,
        request: ServiceRequest<'_, GetTableSchemaRequest>,
    ) -> ServiceResult<GetTableSchemaResponse> {
        let namespace = request
            .namespace
            .ok_or_else(|| ConnectError::invalid_argument("namespace required"))?
            .to_string();
        let store = Arc::clone(&self.store);
        let schema = run_blocking(move || store.get_table_schema(&namespace)).await?;
        connectrpc::Response::ok(GetTableSchemaResponse {
            schema: MessageField::some(schema_to_proto_owned(&schema)),
            ..Default::default()
        })
    }

    async fn get_table_status(
        &self,
        _ctx: RequestContext,
        request: ServiceRequest<'_, GetTableStatusRequest>,
    ) -> ServiceResult<GetTableStatusResponse> {
        let namespace = request
            .namespace
            .ok_or_else(|| ConnectError::invalid_argument("namespace required"))?
            .to_string();
        let store = Arc::clone(&self.store);
        let blocked_error = store.blocked_migration_error(&namespace);
        let status = run_blocking(move || store.spec_lifecycle(&namespace)).await?;
        connectrpc::Response::ok(GetTableStatusResponse {
            migration_blocked: Some(blocked_error.is_some()),
            migration_error: Some(blocked_error.unwrap_or_default()),
            active_table_spec: status
                .active
                .map(MessageField::some)
                .unwrap_or_else(MessageField::none),
            desired_table_spec: status
                .desired
                .map(MessageField::some)
                .unwrap_or_else(MessageField::none),
            migration: status
                .migration
                .map(MessageField::some)
                .unwrap_or_else(MessageField::none),
            catalog_generation: Some(status.catalog_generation),
            ..Default::default()
        })
    }

    async fn abort_table_migration(
        &self,
        _ctx: RequestContext,
        request: ServiceRequest<'_, AbortTableMigrationRequest>,
    ) -> ServiceResult<AbortTableMigrationResponse> {
        let namespace = request
            .namespace
            .ok_or_else(|| ConnectError::invalid_argument("namespace required"))?
            .to_string();
        let status = self.store.abort_table_migration(&namespace).await?;
        connectrpc::Response::ok(AbortTableMigrationResponse {
            catalog_generation: Some(status.catalog_generation),
            active_table_spec_version: Some(status.active_version()),
            ..Default::default()
        })
    }

    async fn report_relay_status(
        &self,
        ctx: RequestContext,
        request: ServiceRequest<'_, ReportRelayStatusRequest>,
    ) -> ServiceResult<ReportRelayStatusResponse> {
        let cluster = relay_cluster(&ctx)?;
        let namespaces = request
            .namespaces
            .iter()
            .map(|namespace| ReportRelayNamespaceStatus {
                namespace: namespace.namespace.map(str::to_string),
                visible_high_water: namespace.visible_high_water,
                published_high_water: namespace.published_high_water,
                settled_cursor: namespace.settled_cursor,
                ..Default::default()
            })
            .collect();
        let report = ReportRelayStatusRequest {
            boot_id: request.boot_id.map(str::to_string),
            report_sequence: request.report_sequence,
            target: request.target.map(str::to_string),
            namespaces,
            ..Default::default()
        };
        let received_at_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_err(|error| {
                ConnectError::internal(format!("system clock is before unix epoch: {error}"))
            })?
            .as_millis() as i64;
        let received_at_ms = self
            .relay_status
            .report(cluster, report, received_at_ms)
            .map_err(ConnectError::invalid_argument)?;
        connectrpc::Response::ok(ReportRelayStatusResponse {
            received_at_ms: Some(received_at_ms),
            ..Default::default()
        })
    }

    async fn list_relay_status(
        &self,
        _ctx: RequestContext,
        _request: ServiceRequest<'_, ListRelayStatusRequest>,
    ) -> ServiceResult<ListRelayStatusResponse> {
        connectrpc::Response::ok(ListRelayStatusResponse {
            senders: self.relay_status.list(),
            ..Default::default()
        })
    }
}

#[cfg(test)]
mod tests {
    use axum::http::{Extensions, HeaderMap};

    use super::*;

    fn ctx_with(identity: Option<AuthIdentity>) -> RequestContext {
        let mut extensions = Extensions::new();
        if let Some(identity) = identity {
            extensions.insert(identity);
        }
        RequestContext::new(HeaderMap::new()).with_extensions(extensions)
    }

    fn jwt(cluster: &str) -> RequestContext {
        ctx_with(Some(AuthIdentity::Jwt {
            cluster: cluster.to_string(),
        }))
    }

    #[test]
    fn a_forwarding_jwt_stamps_the_cluster_its_key_authenticates() {
        // The stats-plane twin of the log path's `authorized_cluster`: a WriteRows
        // batch's origin is bound to the credential that carried it. The function reads
        // no caller-supplied cluster at all, so a spoofed origin in the batch cannot
        // influence the stamp — `stamp_cluster_column` then overwrites the batch column
        // with this value. That is what makes attribution independent of whether the
        // sender's local schema even held the origin column (the cross-cluster
        // forwarding gap, where a forwarded batch arrives without the column).
        assert_eq!(
            write_origin_cluster(&jwt("cw-rno2a")).unwrap(),
            Some("cw-rno2a".to_string())
        );
    }

    #[test]
    fn a_trusted_network_writer_stamps_nothing() {
        // A local write (admitted by the loopback/VPC cidr rule) carries no per-writer
        // identity, so its batch is left as supplied — empty for a store writing its own
        // rows. Nothing is stamped, so an empty/NULL origin denotes the local cluster.
        let network = ctx_with(Some(AuthIdentity::Network));
        assert_eq!(write_origin_cluster(&network).unwrap(), None);
    }

    #[test]
    fn a_write_with_no_auth_identity_is_refused() {
        // Unreachable through the interceptor, which admits nothing without recording an
        // identity. Refusing rather than defaulting fails closed: an unauthenticated
        // write can never silently become a hub-local row.
        assert!(write_origin_cluster(&ctx_with(None)).is_err());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_registration_without_a_spec_is_published_before_it_returns() {
        use crate::proto::finelog::stats::ColumnType;
        use crate::store::object_store::build_remote_object_store;
        use crate::store::schema::Column;
        use crate::store::state_store::object::ObjectTableStateStore;
        use crate::store::table::AckDurability;
        use crate::store::{ServeMode, Store};
        use buffa::{view::HasMessageView, Message};

        let data_dir = crate::test_support::unique_dir("unversioned_registration_data");
        let remote_dir = crate::test_support::unique_dir("unversioned_registration_remote");
        let store = Arc::new(
            Store::new(
                Some(data_dir.clone()),
                remote_dir.to_string_lossy().into_owned(),
                crate::indices::cache::DEFAULT_INDEX_CACHE_MB,
                ServeMode::Shadow,
            )
            .unwrap(),
        );
        store
            .configure_ack_durability(AckDurability::ObjectStore)
            .unwrap();
        let schema = Schema::new(
            vec![
                Column::new("worker_id", ColumnType::COLUMN_TYPE_STRING, false),
                Column::new("timestamp_ms", ColumnType::COLUMN_TYPE_INT64, false),
            ],
            "",
        );
        let request = RegisterTableRequest {
            namespace: Some("iris.worker".to_string()),
            schema: MessageField::some(schema_to_proto_owned(&schema)),
            ..Default::default()
        };
        let body = bytes::Bytes::from(request.encode_to_vec());
        let view = RegisterTableRequest::decode_view(&body).unwrap();

        let response = StatsServiceImpl::new(Arc::clone(&store))
            .register_table(
                ctx_with(Some(AuthIdentity::Network)),
                ServiceRequest::from_parts(&view, &body),
            )
            .await
            .unwrap()
            .body;

        assert_eq!(response.active_table_spec_version, Some(1));
        let states = ObjectTableStateStore::new(Arc::new(
            build_remote_object_store(remote_dir.to_str().unwrap())
                .unwrap()
                .unwrap(),
        ));
        assert!(
            states.load("iris.worker").await.unwrap().is_some(),
            "the registration is in object storage when the call returns"
        );
        store.shutdown(std::time::Duration::from_secs(1)).await;
        std::fs::remove_dir_all(data_dir).ok();
        std::fs::remove_dir_all(remote_dir).ok();
    }

    #[test]
    fn only_a_forwarding_jwt_can_report_relay_status() {
        assert_eq!(relay_cluster(&jwt("cw-a")).unwrap(), "cw-a");
        assert!(relay_cluster(&ctx_with(Some(AuthIdentity::Network))).is_err());
        assert!(relay_cluster(&ctx_with(None)).is_err());
    }
}
