# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Record the pre-versioned Atlas schema on existing and fresh installations."""

from sqlalchemy import Connection, text

# Existing staging tools use this baseline DDL. Evolve the installed schema in later migrations.
SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS atlas_review_batches (
    load_id TEXT NOT NULL,pipeline_key TEXT NOT NULL,batch_key TEXT NOT NULL,record JSONB NOT NULL,
    chunk_count INTEGER NOT NULL DEFAULT 0,PRIMARY KEY(load_id,pipeline_key,batch_key)
);
ALTER TABLE atlas_review_batches ADD COLUMN IF NOT EXISTS chunk_count INTEGER NOT NULL DEFAULT 0;
CREATE TABLE IF NOT EXISTS atlas_review_batch_chunks (
    load_id TEXT NOT NULL,pipeline_key TEXT NOT NULL,batch_key TEXT NOT NULL,chunk_index INTEGER NOT NULL,
    payload TEXT NOT NULL,PRIMARY KEY(load_id,pipeline_key,batch_key,chunk_index),
    FOREIGN KEY(load_id,pipeline_key,batch_key) REFERENCES atlas_review_batches(load_id,pipeline_key,batch_key)
);
CREATE TABLE IF NOT EXISTS atlas_review_batch_tasks (
    load_id TEXT NOT NULL,pipeline_key TEXT NOT NULL,task_id TEXT NOT NULL,batch_key TEXT NOT NULL,
    PRIMARY KEY(load_id,pipeline_key,task_id),
    FOREIGN KEY(load_id,pipeline_key,batch_key) REFERENCES atlas_review_batches(load_id,pipeline_key,batch_key)
);
CREATE TABLE IF NOT EXISTS atlas_rollout_sets (
    measurement_id TEXT PRIMARY KEY, metadata JSONB NOT NULL
);
CREATE TABLE IF NOT EXISTS atlas_rollout_attempts (
    measurement_id TEXT NOT NULL, attempt_id TEXT NOT NULL, task_id TEXT NOT NULL,
    summary JSONB NOT NULL, detail JSONB NOT NULL,
    PRIMARY KEY (measurement_id,attempt_id)
);
CREATE INDEX IF NOT EXISTS atlas_rollout_task_order
    ON atlas_rollout_attempts (measurement_id,task_id,attempt_id);
CREATE TABLE IF NOT EXISTS atlas_review_current (
    load_id TEXT NOT NULL, source_id TEXT NOT NULL, pipeline_key TEXT NOT NULL,
    receipt JSONB NOT NULL, PRIMARY KEY (load_id,source_id)
);
CREATE TABLE IF NOT EXISTS atlas_raw_reviews (
    load_id TEXT NOT NULL, pipeline_key TEXT NOT NULL, task_id TEXT NOT NULL,
    record JSONB NOT NULL, reviewer JSONB, PRIMARY KEY (load_id,pipeline_key,task_id)
);
CREATE TABLE IF NOT EXISTS atlas_derived_contracts (
    source_id TEXT NOT NULL,receipt_id TEXT NOT NULL,receipt JSONB NOT NULL,
    PRIMARY KEY (source_id,receipt_id)
);
CREATE TABLE IF NOT EXISTS atlas_difficulty (
    measurement_id TEXT PRIMARY KEY, source_id TEXT NOT NULL,
    protocol_id TEXT NOT NULL, created_at TIMESTAMPTZ NOT NULL,
    measurement JSONB NOT NULL
);
CREATE INDEX IF NOT EXISTS atlas_difficulty_source ON atlas_difficulty (source_id, protocol_id);
CREATE TABLE IF NOT EXISTS atlas_difficulty_seals (
    snapshot_id TEXT PRIMARY KEY, manifest_uri TEXT NOT NULL, manifest_sha256 TEXT NOT NULL,
    manifest JSONB NOT NULL
);
CREATE TABLE IF NOT EXISTS atlas_difficulty_seal_cells (
    snapshot_id TEXT NOT NULL REFERENCES atlas_difficulty_seals(snapshot_id), source_id TEXT NOT NULL,
    solver TEXT NOT NULL, registry_revision TEXT NOT NULL, cell JSONB NOT NULL,
    PRIMARY KEY (snapshot_id,source_id,solver)
);
CREATE TABLE IF NOT EXISTS atlas_difficulty_seal_loads (
    load_id TEXT PRIMARY KEY, snapshot_id TEXT NOT NULL REFERENCES atlas_difficulty_seals(snapshot_id)
);
CREATE TABLE IF NOT EXISTS atlas_difficulty_coverage (
    load_id TEXT PRIMARY KEY, coverage JSONB NOT NULL
);
CREATE TABLE IF NOT EXISTS atlas_loads (
    load_id TEXT PRIMARY KEY, catalog_root TEXT NOT NULL,
    snapshot_id TEXT NOT NULL, created_at TIMESTAMPTZ NOT NULL,
    loaded_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE TABLE IF NOT EXISTS atlas_current (
    name TEXT PRIMARY KEY, load_id TEXT
);
ALTER TABLE atlas_loads ADD COLUMN IF NOT EXISTS review_completeness_version INTEGER NOT NULL DEFAULT 0;
ALTER TABLE atlas_loads ADD COLUMN IF NOT EXISTS display_policy TEXT NOT NULL DEFAULT 'strict';
INSERT INTO atlas_current (name) VALUES ('latest') ON CONFLICT DO NOTHING;
CREATE TABLE IF NOT EXISTS curriculum_loads (
    load_id TEXT PRIMARY KEY, release_id TEXT NOT NULL, release_uri TEXT NOT NULL,
    manifest JSONB NOT NULL, loaded_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE TABLE IF NOT EXISTS curriculum_current (
    name TEXT PRIMARY KEY, load_id TEXT, previous_load_id TEXT
);
INSERT INTO curriculum_current (name) VALUES ('latest') ON CONFLICT DO NOTHING;
CREATE TABLE IF NOT EXISTS curriculum_sources (
    load_id TEXT NOT NULL, source_id TEXT NOT NULL, declaration JSONB NOT NULL,
    family TEXT NOT NULL, alignment JSONB,
    PRIMARY KEY (load_id, source_id)
);
CREATE TABLE IF NOT EXISTS curriculum_nodes (
    load_id TEXT NOT NULL, subject_id TEXT NOT NULL, node_id TEXT NOT NULL,
    parent_id TEXT, kind TEXT NOT NULL, name TEXT NOT NULL, description TEXT NOT NULL,
    PRIMARY KEY (load_id, subject_id, node_id)
);
CREATE TABLE IF NOT EXISTS curriculum_ancestors (
    load_id TEXT NOT NULL, subject_id TEXT NOT NULL, node_id TEXT NOT NULL, ancestor_id TEXT NOT NULL,
    PRIMARY KEY (load_id, subject_id, node_id, ancestor_id)
);
CREATE TABLE IF NOT EXISTS curriculum_tasks (
    load_id TEXT NOT NULL, source_id TEXT NOT NULL, task_id TEXT NOT NULL,
    content_hash TEXT NOT NULL, description_status TEXT NOT NULL, description TEXT NOT NULL,
    detail JSONB NOT NULL,
    PRIMARY KEY (load_id, source_id, task_id),
    FOREIGN KEY (load_id, source_id) REFERENCES curriculum_sources (load_id, source_id)
);
CREATE TABLE IF NOT EXISTS curriculum_matches (
    load_id TEXT NOT NULL, source_id TEXT NOT NULL, task_id TEXT NOT NULL,
    subject_id TEXT NOT NULL, capability_id TEXT NOT NULL, facet TEXT NOT NULL,
    membership_similarity DOUBLE PRECISION NOT NULL, capability_similarity DOUBLE PRECISION NOT NULL,
    PRIMARY KEY (load_id, source_id, task_id, subject_id),
    FOREIGN KEY (load_id, source_id, task_id) REFERENCES curriculum_tasks (load_id, source_id, task_id)
);
CREATE INDEX IF NOT EXISTS curriculum_match_area
    ON curriculum_matches (load_id, subject_id, capability_id, source_id, task_id);
CREATE TABLE IF NOT EXISTS curriculum_statistics (
    load_id TEXT NOT NULL, source_id TEXT NOT NULL, metric TEXT NOT NULL,
    subject_id TEXT NOT NULL, node_id TEXT NOT NULL, instances BIGINT NOT NULL,
    PRIMARY KEY (load_id, source_id, metric, subject_id, node_id),
    FOREIGN KEY (load_id, source_id) REFERENCES curriculum_sources (load_id, source_id)
);
CREATE TABLE IF NOT EXISTS curriculum_source_areas (
    load_id TEXT NOT NULL, source_id TEXT NOT NULL, version INTEGER NOT NULL, area JSONB,
    PRIMARY KEY (load_id,source_id)
);
CREATE TABLE IF NOT EXISTS curriculum_confidence (
    load_id TEXT NOT NULL, scope_id TEXT NOT NULL, metric TEXT NOT NULL,
    subject_id TEXT NOT NULL, node_id TEXT NOT NULL, instances BIGINT[] NOT NULL,
    PRIMARY KEY (load_id, scope_id, metric, subject_id, node_id)
);
CREATE TABLE IF NOT EXISTS atlas_sources (
    load_id TEXT NOT NULL, id TEXT NOT NULL, declaration JSONB NOT NULL,
    assessment_key TEXT, latest_attempt_key TEXT, latest_attempt_status TEXT NOT NULL,
    reason TEXT, curation JSONB, diagnostics JSONB NOT NULL,
    PRIMARY KEY (load_id, id)
);
CREATE TABLE IF NOT EXISTS atlas_published_releases (
    manifest_sha256 TEXT PRIMARY KEY,
    release_id TEXT NOT NULL,
    applet_id TEXT NOT NULL,
    revision INTEGER NOT NULL,
    catalog_load_id TEXT NOT NULL,
    curriculum_load_id TEXT NOT NULL,
    manifest_ref JSONB NOT NULL,
    UNIQUE(applet_id,revision)
);
CREATE TABLE IF NOT EXISTS atlas_publication_current (
    applet_id TEXT PRIMARY KEY,
    manifest_sha256 TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS atlas_source_count_evidence (
    load_id TEXT NOT NULL,
    id TEXT NOT NULL,
    record JSONB NOT NULL,
    PRIMARY KEY(load_id,id)
);
CREATE TABLE IF NOT EXISTS atlas_lifecycle_loads (
    load_id TEXT PRIMARY KEY,
    input_sha256 TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS atlas_source_lifecycle (
    load_id TEXT NOT NULL, id TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('Available','Pending','Excluded','Deprecated')),
    stage TEXT, record JSONB NOT NULL,
    PRIMARY KEY (load_id,id),
    CHECK ((status='Pending' AND stage IS NOT NULL) OR (status<>'Pending' AND stage IS NULL))
);
ALTER TABLE atlas_sources ADD COLUMN IF NOT EXISTS backend_verification_pending JSONB;
ALTER TABLE atlas_sources ADD COLUMN IF NOT EXISTS sample_pin_stale JSONB;
ALTER TABLE atlas_sources ADD COLUMN IF NOT EXISTS method_variants JSONB;
ALTER TABLE atlas_sources ADD COLUMN IF NOT EXISTS source_fingerprint JSONB;
ALTER TABLE atlas_sources ADD COLUMN IF NOT EXISTS duplicate_group JSONB;
ALTER TABLE atlas_sources ADD COLUMN IF NOT EXISTS review_completeness JSONB;
CREATE TABLE IF NOT EXISTS atlas_identity_surveys (
    load_id TEXT PRIMARY KEY, survey_id TEXT NOT NULL, metadata JSONB NOT NULL
);
CREATE TABLE IF NOT EXISTS atlas_duplicate_reviews (
    load_id TEXT NOT NULL, left_source TEXT NOT NULL, right_source TEXT NOT NULL, review JSONB NOT NULL,
    PRIMARY KEY (load_id, left_source, right_source)
);
CREATE TABLE IF NOT EXISTS atlas_identity_measurements (
    load_id TEXT NOT NULL, measurement_id TEXT NOT NULL, metadata JSONB NOT NULL,
    PRIMARY KEY (load_id,measurement_id)
);
CREATE TABLE IF NOT EXISTS atlas_identity_measurement_reviews (
    load_id TEXT NOT NULL, measurement_id TEXT NOT NULL, left_source TEXT NOT NULL,
    right_source TEXT NOT NULL, review JSONB NOT NULL,
    PRIMARY KEY (load_id,measurement_id,left_source,right_source)
);
CREATE TABLE IF NOT EXISTS atlas_identity_measurement_current (
    load_id TEXT PRIMARY KEY, measurement_id TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS atlas_assessments (
    load_id TEXT NOT NULL, pipeline_key TEXT NOT NULL, source_id TEXT NOT NULL,
    scope TEXT NOT NULL, model JSONB NOT NULL, rubric TEXT NOT NULL,
    curation JSONB NOT NULL, curation_uri TEXT NOT NULL, traces JSONB NOT NULL,
    PRIMARY KEY (load_id, pipeline_key)
);
CREATE TABLE IF NOT EXISTS atlas_populations (
    load_id TEXT NOT NULL, pipeline_key TEXT NOT NULL, cohort TEXT NOT NULL,
    population BIGINT NOT NULL, sample_count BIGINT NOT NULL,
    PRIMARY KEY (load_id, pipeline_key, cohort)
);
CREATE TABLE IF NOT EXISTS atlas_cohort_summaries (
    load_id TEXT NOT NULL, pipeline_key TEXT NOT NULL, cohort TEXT NOT NULL,
    version INTEGER NOT NULL, summary JSONB NOT NULL,
    PRIMARY KEY (load_id,pipeline_key,cohort),
    FOREIGN KEY (load_id,pipeline_key,cohort)
        REFERENCES atlas_populations (load_id,pipeline_key,cohort) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS atlas_items (
    load_id TEXT NOT NULL, pipeline_key TEXT NOT NULL, task_id TEXT NOT NULL,
    cohort TEXT NOT NULL, status TEXT NOT NULL, verdict TEXT NOT NULL,
    explanation TEXT NOT NULL, evidence_ids JSONB NOT NULL, packet_uri TEXT NOT NULL,
    has_task BOOLEAN NOT NULL, omissions JSONB NOT NULL, exclusion_reason TEXT,
    PRIMARY KEY (load_id, pipeline_key, task_id)
);
ALTER TABLE atlas_items ADD COLUMN IF NOT EXISTS confidence TEXT;
ALTER TABLE atlas_items ADD COLUMN IF NOT EXISTS reference_status TEXT;
ALTER TABLE atlas_items ADD COLUMN IF NOT EXISTS defects JSONB;
CREATE INDEX IF NOT EXISTS atlas_items_cohort ON atlas_items (load_id, pipeline_key, cohort);
ALTER TABLE atlas_items ADD COLUMN IF NOT EXISTS provenance TEXT;
ALTER TABLE atlas_items ADD COLUMN IF NOT EXISTS replaced_task_sha256 TEXT;
ALTER TABLE atlas_items ADD COLUMN IF NOT EXISTS repair_advisories JSONB;
-- Whole-population FULL reviews make atlas_items far larger than SAMPLE panels;
-- the browse pages order, filter and count through these indexes.
CREATE INDEX IF NOT EXISTS atlas_items_cohort_order ON atlas_items (load_id, pipeline_key, cohort, task_id);
CREATE INDEX IF NOT EXISTS atlas_items_verdict ON atlas_items (load_id, pipeline_key, verdict);
CREATE INDEX IF NOT EXISTS atlas_items_defects ON atlas_items USING GIN (defects);
CREATE TABLE IF NOT EXISTS atlas_audit_samples (
    sample_id TEXT PRIMARY KEY, source_id TEXT NOT NULL, pipeline_key TEXT NOT NULL,
    load_id TEXT NOT NULL, strategy TEXT NOT NULL, seed TEXT NOT NULL,
    sample_size INTEGER NOT NULL, strata JSONB NOT NULL,
    created_by TEXT NOT NULL, created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE TABLE IF NOT EXISTS atlas_audit_sample_tasks (
    sample_id TEXT NOT NULL, task_id TEXT NOT NULL, verdict TEXT NOT NULL, defects JSONB NOT NULL,
    PRIMARY KEY (sample_id, task_id),
    FOREIGN KEY (sample_id) REFERENCES atlas_audit_samples (sample_id)
);
CREATE TABLE IF NOT EXISTS atlas_audit_judgments (
    sample_id TEXT NOT NULL, task_id TEXT NOT NULL, user_id TEXT NOT NULL,
    agree BOOLEAN NOT NULL, corrected_verdict TEXT, corrected_defects JSONB,
    note TEXT, created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(), updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (sample_id, task_id, user_id)
);
CREATE TABLE IF NOT EXISTS atlas_packets (
    load_id TEXT NOT NULL, pipeline_key TEXT NOT NULL, task_id TEXT NOT NULL,
    packet TEXT NOT NULL,
    PRIMARY KEY (load_id, pipeline_key, task_id)
);
CREATE INDEX IF NOT EXISTS atlas_packets_pipeline_task ON atlas_packets (pipeline_key,task_id);
CREATE TABLE IF NOT EXISTS atlas_backend_surveys (
    load_id TEXT PRIMARY KEY, survey_id TEXT NOT NULL, survey JSONB NOT NULL
);
CREATE TABLE IF NOT EXISTS atlas_backend_sources (
    load_id TEXT NOT NULL, source_id TEXT NOT NULL, capabilities JSONB NOT NULL,
    PRIMARY KEY (load_id, source_id)
);
CREATE TABLE IF NOT EXISTS atlas_backend_cells (
    load_id TEXT NOT NULL, backend TEXT NOT NULL, requirement TEXT NOT NULL, cell JSONB NOT NULL,
    PRIMARY KEY (load_id, backend, requirement)
);
"""


PROJECTION_REFRESH_SEAL_SQL = """
CREATE TABLE IF NOT EXISTS atlas_projection_refresh_seals (
    name TEXT PRIMARY KEY, load_id TEXT NOT NULL, audit JSONB NOT NULL,
    sealed_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
"""

SCHEMA_SQL += PROJECTION_REFRESH_SEAL_SQL

# Each curriculum load adds about a tenth of these tables' rows, below Postgres's
# default 10% autoanalyze threshold, so a new load could stay unanalyzed and be planned
# from stale statistics (R40: its load was estimated at 3.4% of curriculum_tasks and
# served 11.5%, and its sample-pool pages hit the gateway timeout). A 1% threshold
# analyzes the tables after every load.
CURRICULUM_ANALYZED_TABLES = (
    "curriculum_sources",
    "curriculum_nodes",
    "curriculum_ancestors",
    "curriculum_tasks",
    "curriculum_matches",
    "curriculum_statistics",
)
CURRICULUM_ANALYZE_SETTINGS = tuple(
    f"ALTER TABLE {table} SET (autovacuum_analyze_scale_factor = 0.01)" for table in CURRICULUM_ANALYZED_TABLES
)
SCHEMA_SQL += "".join(statement + ";\n" for statement in CURRICULUM_ANALYZE_SETTINGS)

SCHEMA_SQL += """
CREATE OR REPLACE VIEW atlas_cohort_summary AS WITH counts AS (

SELECT p.load_id, p.pipeline_key, p.cohort, p.population, p.sample_count,
    COUNT(i.task_id) FILTER (WHERE i.status = 'reviewed') AS reviewed,
    COUNT(i.task_id) FILTER (WHERE NOT i.has_task) AS missing_evidence,
    COUNT(i.task_id) FILTER (WHERE jsonb_array_length(i.omissions) > 0) AS packets_with_omissions,
    jsonb_build_object(
        'good', COUNT(i.task_id) FILTER (WHERE i.verdict = 'good'),
        'some_issues', COUNT(i.task_id) FILTER (WHERE i.verdict = 'some_issues'),
        'bad', COUNT(i.task_id) FILTER (WHERE i.verdict = 'bad'),
        'unknown', COUNT(i.task_id) FILTER (WHERE i.verdict = 'unknown')
    ) AS verdict_counts,
    jsonb_build_object(
        'missing_context', COUNT(i.task_id) FILTER (WHERE i.defects @> '["missing_context"]'::jsonb),
        'ambiguity', COUNT(i.task_id) FILTER (WHERE i.defects @> '["ambiguity"]'::jsonb),
        'wrong_reference', COUNT(i.task_id) FILTER (WHERE i.defects @> '["wrong_reference"]'::jsonb),
        'answer_leakage', COUNT(i.task_id) FILTER (WHERE i.defects @> '["answer_leakage"]'::jsonb),
        'malformed', COUNT(i.task_id) FILTER (WHERE i.defects @> '["malformed"]'::jsonb),
        'rubric_mismatch', COUNT(i.task_id) FILTER (WHERE i.defects @> '["rubric_mismatch"]'::jsonb)
    ) AS defect_counts,
    jsonb_build_object(
        'high', COUNT(i.task_id) FILTER (WHERE i.confidence = 'high'),
        'medium', COUNT(i.task_id) FILTER (WHERE i.confidence = 'medium'),
        'low', COUNT(i.task_id) FILTER (WHERE i.confidence = 'low'),
        'unrecorded', COUNT(i.task_id) FILTER (WHERE i.confidence IS NULL)
    ) AS confidence_counts,
    COUNT(i.task_id) AS item_count,
    COUNT(i.task_id) FILTER (
        WHERE i.status = 'reviewed'
        AND (
            (i.has_task AND i.verdict = 'good')
            OR (
                a.scope = 'full' AND NOT i.has_task AND i.confidence IS DISTINCT FROM 'low'
                AND i.verdict = 'good' AND COALESCE(jsonb_array_length(i.defects), 0) = 0
                AND i.reference_status IS DISTINCT FROM 'conflict'
            )
        )
    ) AS good_count,
    COUNT(i.task_id) FILTER (
        WHERE i.status = 'reviewed'
        AND (
            (i.has_task AND i.verdict <> 'unknown')
            OR (
                a.scope = 'full' AND NOT i.has_task AND i.confidence IS DISTINCT FROM 'low'
                AND (
                    i.verdict <> 'unknown'
                    OR COALESCE(jsonb_array_length(i.defects), 0) > 0
                    OR i.reference_status = 'conflict'
                )
            )
        )
    ) AS conclusive_count
FROM atlas_populations p JOIN atlas_assessments a USING (load_id, pipeline_key)
LEFT JOIN atlas_items i
    ON i.load_id = p.load_id AND i.pipeline_key = p.pipeline_key AND i.cohort = p.cohort


GROUP BY p.load_id, p.pipeline_key, p.cohort, p.population, p.sample_count
)

SELECT load_id, pipeline_key, cohort, population, sample_count, reviewed,
    missing_evidence, packets_with_omissions, verdict_counts,
    CASE
        WHEN sample_count = 0 OR item_count <> sample_count OR conclusive_count = 0 THEN 'unknown'
        WHEN 2 * (conclusive_count - good_count) >= conclusive_count THEN 'bad'
        WHEN 10 * (conclusive_count - good_count) <= conclusive_count THEN 'good'
        ELSE 'some_issues'
    END AS grade,
    good_count::double precision / NULLIF(conclusive_count, 0) AS good_fraction,
    CASE
        WHEN sample_count = 0 THEN 'No sample available'
        WHEN item_count <> sample_count THEN 'Sample coverage is incomplete'
        WHEN conclusive_count = 0 THEN 'No conclusive reviewed tasks'
        WHEN 2 * (conclusive_count - good_count) >= conclusive_count THEN 'At least 50% of reviewed tasks have issues'
        WHEN 10 * (conclusive_count - good_count) <= conclusive_count THEN 'At least 90% of reviewed tasks are clean'
        ELSE 'More than 10% and fewer than 50% of reviewed tasks have issues'
    END AS grade_reason,
    conclusive_count AS result_reviewed,
    conclusive_count - good_count AS issue_count,
    (conclusive_count - good_count)::double precision / NULLIF(conclusive_count, 0) AS issue_rate,
    reviewed - conclusive_count AS uncertain_count,
    sample_count - reviewed AS unavailable_count,
    -- Appended after the retained column prefix: Postgres refuses CREATE OR REPLACE VIEW
    -- when an existing column changes name or position.
    defect_counts,
    confidence_counts
FROM counts;
"""


def upgrade(connection: Connection) -> None:
    """Install the baseline DDL, which also accepts the legacy schema in place."""
    for statement in SCHEMA_SQL.split(";"):
        if statement.strip():
            connection.execute(text(statement))
    connection.execute(text("DROP TABLE IF EXISTS curation_catalog"))
    connection.execute(
        text(
            """
            CREATE TABLE IF NOT EXISTS catalog_reviews (
                id TEXT PRIMARY KEY, source_id TEXT NOT NULL,
                collection JSONB NOT NULL, updated_at TIMESTAMPTZ NOT NULL
            )
            """
        )
    )
    connection.execute(
        text(
            """
            CREATE TABLE IF NOT EXISTS review_artifacts (
                review_id TEXT NOT NULL, path TEXT NOT NULL, content TEXT NOT NULL,
                sha256 TEXT NOT NULL, PRIMARY KEY (review_id, path)
            )
            """
        )
    )
