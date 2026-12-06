-- Difficulty v2 PostgreSQL schema. Mirrors db.py metadata, including the live seal contract.
CREATE TABLE IF NOT EXISTS atlas_difficulty_panels (
	panel_id TEXT NOT NULL,
	source_id TEXT NOT NULL,
	tasks_sha256 TEXT NOT NULL,
	sample_size INTEGER NOT NULL CHECK (sample_size > 0),
	seed INTEGER NOT NULL,
	task_keys_json JSONB NOT NULL,
	created_at TIMESTAMP WITH TIME ZONE NOT NULL,
	PRIMARY KEY (panel_id),
	UNIQUE (source_id, tasks_sha256, sample_size, seed)
);

CREATE TABLE IF NOT EXISTS atlas_difficulty_seals (
	snapshot_id TEXT NOT NULL,
	manifest_uri TEXT NOT NULL,
	manifest_sha256 TEXT NOT NULL,
	created_at TIMESTAMP WITH TIME ZONE NOT NULL,
	PRIMARY KEY (snapshot_id)
);

CREATE TABLE IF NOT EXISTS atlas_difficulty_cell_locks (
	panel_id TEXT NOT NULL,
	solver_id TEXT NOT NULL,
	run_id TEXT NOT NULL,
	iris_job_id TEXT,
	lease_expires_at TIMESTAMP WITH TIME ZONE NOT NULL,
	PRIMARY KEY (panel_id, solver_id),
	FOREIGN KEY(panel_id) REFERENCES atlas_difficulty_panels (panel_id)
);

CREATE TABLE IF NOT EXISTS atlas_difficulty_seal_cells (
	snapshot_id TEXT NOT NULL,
	source_id TEXT NOT NULL,
	solver TEXT NOT NULL,
	cell JSONB NOT NULL,
	PRIMARY KEY (snapshot_id, source_id, solver),
	FOREIGN KEY(snapshot_id) REFERENCES atlas_difficulty_seals (snapshot_id)
);

CREATE TABLE IF NOT EXISTS atlas_difficulty_seal_loads (
	load_id TEXT NOT NULL,
	snapshot_id TEXT NOT NULL,
	PRIMARY KEY (load_id),
	FOREIGN KEY(snapshot_id) REFERENCES atlas_difficulty_seals (snapshot_id)
);

CREATE TABLE IF NOT EXISTS atlas_difficulty_trials (
	panel_id TEXT NOT NULL,
	task_key TEXT NOT NULL,
	solver_id TEXT NOT NULL,
	attempt_idx INTEGER NOT NULL CHECK (attempt_idx >= 0),
	solver_fingerprint TEXT NOT NULL,
	status TEXT NOT NULL CHECK (status IN ('scored','infra_error','invalid_task')),
	reward FLOAT,
	gap_reason TEXT CHECK (gap_reason IS NULL OR gap_reason IN ('AWAITING_SCORED_COVERAGE','PROTOCOL_INPUT_BUDGET_EXCEEDED','PROVIDER_CAPACITY_WAIT','DAYTONA_SNAPSHOT_PREFLIGHT_PENDING','DAYTONA_TASK_SPEC_FACTORY_PENDING','DAYTONA_RUNTIME_QUALIFICATION_PENDING','PRODUCTION_HARBOR_TRIALS_PENDING','EXECUTABILITY_ADMISSION_PENDING','FILTRATION_FINDINGS_ADMISSION_PENDING','JUDGE_QUALIFICATION_PENDING','NO_QUALIFIED_MEASUREMENT_RECORDED','MATH_VERIFIER_DEADLINE','HOSTED_NATIVE_CONTEXT_UNQUALIFIED','HOSTED_TIMEOUT_GRADES_UNQUALIFIED','HOSTED_DISPATCH_INTERRUPTED','HOSTED_JUDGE_CANARY_INTERRUPTED','HOSTED_UNSERVED_RAW_ZERO_GRADES','ENVIRONMENT_ARTIFACT_MISSING','UNSUPPORTED_COMPOSE_DOCUMENT','NETWORK_POLICY_VIOLATION','NO_EXECUTABLE_GRADER','STATE_CAPTURE_REQUIRED','TOOL_PROVIDER_REQUIRED','SHARED_EXECUTOR_REQUIRED','PROVIDER_CONTRACT_INVALID','UNRESOLVED_DOCKER_BUILD','JUDGE_ROUTE_UNQUALIFIED','JUDGE_API_UNQUALIFIED','INVALID_REFERENCE')),
	trace_uri TEXT NOT NULL,
	trace_sha256 TEXT NOT NULL,
	prompt_tokens INTEGER NOT NULL,
	completion_tokens INTEGER NOT NULL,
	latency_ms INTEGER NOT NULL,
	created_at TIMESTAMP WITH TIME ZONE NOT NULL,
	PRIMARY KEY (panel_id, task_key, solver_id, attempt_idx),
	CHECK ((status = 'scored' AND reward >= 0 AND reward <= 1 AND reward IS NOT NULL AND gap_reason IS NULL) OR (status <> 'scored' AND reward IS NULL AND gap_reason IS NOT NULL)),
	FOREIGN KEY(panel_id) REFERENCES atlas_difficulty_panels (panel_id)
);
