ALTER TABLE atlas_ledger.command_receipt ADD UNIQUE (request_id, command);

CREATE TABLE atlas_ledger.start_work_result (
    request_id UUID PRIMARY KEY,
    command TEXT NOT NULL DEFAULT 'start_work' CHECK (command = 'start_work'),
    execution_id UUID NOT NULL REFERENCES atlas_ledger.execution,
    run_id UUID NOT NULL REFERENCES atlas_ledger.run,
    work_item_id UUID NOT NULL REFERENCES atlas_ledger.work_item,
    lease_event_id UUID NOT NULL REFERENCES atlas_ledger.transition,
    FOREIGN KEY (request_id, command) REFERENCES atlas_ledger.command_receipt (request_id, command)
);

CREATE TABLE atlas_ledger.register_output_result (
    request_id UUID PRIMARY KEY,
    command TEXT NOT NULL DEFAULT 'register_output' CHECK (command = 'register_output'),
    registration_id UUID NOT NULL REFERENCES atlas_ledger.output_registration,
    FOREIGN KEY (request_id, command) REFERENCES atlas_ledger.command_receipt (request_id, command)
);

CREATE TABLE atlas_ledger.finish_stage_result (
    request_id UUID PRIMARY KEY,
    command TEXT NOT NULL DEFAULT 'finish_stage' CHECK (command = 'finish_stage'),
    completion_id UUID NOT NULL REFERENCES atlas_ledger.stage_completion,
    FOREIGN KEY (request_id, command) REFERENCES atlas_ledger.command_receipt (request_id, command)
);

CREATE TABLE atlas_ledger.record_measurement_result (
    request_id UUID PRIMARY KEY,
    command TEXT NOT NULL DEFAULT 'record_measurement' CHECK (command = 'record_measurement'),
    measurement_id UUID NOT NULL REFERENCES atlas_ledger.measurement,
    selection_id UUID REFERENCES atlas_ledger.measurement_selection,
    selection_reason TEXT NOT NULL,
    FOREIGN KEY (request_id, command) REFERENCES atlas_ledger.command_receipt (request_id, command)
);

CREATE TABLE atlas_ledger.transition_source_result (
    request_id UUID PRIMARY KEY,
    command TEXT NOT NULL DEFAULT 'transition_source' CHECK (command = 'transition_source'),
    decision_id UUID NOT NULL REFERENCES atlas_ledger.transition_decision,
    selection_id UUID REFERENCES atlas_ledger.source_selection,
    lifecycle_revision BIGINT NOT NULL CHECK (lifecycle_revision > 0),
    selection_revision BIGINT CHECK (selection_revision > 0),
    CHECK ((selection_id IS NULL) = (selection_revision IS NULL)),
    FOREIGN KEY (request_id, command) REFERENCES atlas_ledger.command_receipt (request_id, command)
);

CREATE TABLE atlas_ledger.seal_release_result (
    request_id UUID PRIMARY KEY,
    command TEXT NOT NULL DEFAULT 'seal_release' CHECK (command = 'seal_release'),
    seal_id UUID NOT NULL REFERENCES atlas_ledger.release_seal,
    revision BIGINT NOT NULL CHECK (revision > 0),
    FOREIGN KEY (request_id, command) REFERENCES atlas_ledger.command_receipt (request_id, command)
);

CREATE TABLE atlas_ledger.publish_release_result (
    request_id UUID PRIMARY KEY,
    command TEXT NOT NULL DEFAULT 'publish_release' CHECK (command = 'publish_release'),
    release_id UUID NOT NULL REFERENCES atlas_ledger.release_publication,
    revision BIGINT NOT NULL CHECK (revision > 0),
    FOREIGN KEY (request_id, command) REFERENCES atlas_ledger.command_receipt (request_id, command)
);

CREATE FUNCTION atlas_ledger.require_command_result() RETURNS TRIGGER LANGUAGE plpgsql AS $$
DECLARE
    present BOOLEAN;
BEGIN
    EXECUTE format('SELECT EXISTS (SELECT 1 FROM atlas_ledger.%I WHERE request_id=$1)',
        NEW.command || '_result') INTO present USING NEW.request_id;
    IF NOT present THEN
        RAISE EXCEPTION 'missing typed command result for %',NEW.command USING ERRCODE='23514';
    END IF;
    RETURN NULL;
END;
$$;

CREATE CONSTRAINT TRIGGER command_result AFTER INSERT ON atlas_ledger.command_receipt
    DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION atlas_ledger.require_command_result();

ALTER TABLE atlas_ledger.execution ADD FOREIGN KEY (policy_id)
    REFERENCES atlas_ledger.policy_definition DEFERRABLE INITIALLY DEFERRED;
ALTER TABLE atlas_ledger.command_receipt ADD FOREIGN KEY (policy_id)
    REFERENCES atlas_ledger.policy_definition DEFERRABLE INITIALLY DEFERRED;
ALTER TABLE atlas_ledger.run ADD FOREIGN KEY (output_contract_id)
    REFERENCES atlas_ledger.output_contract_definition DEFERRABLE INITIALLY DEFERRED;
ALTER TABLE atlas_ledger.artifact ADD FOREIGN KEY (output_contract_id)
    REFERENCES atlas_ledger.output_contract_definition DEFERRABLE INITIALLY DEFERRED;
ALTER TABLE atlas_ledger.population ADD FOREIGN KEY (selection_definition_id)
    REFERENCES atlas_ledger.sampling_definition;

CREATE FUNCTION atlas_ledger.check_completion_chain() RETURNS TRIGGER LANGUAGE plpgsql AS $$
DECLARE
    prior atlas_ledger.stage_completion%ROWTYPE;
BEGIN
    IF NEW.supersedes_id IS NULL THEN RETURN NEW; END IF;
    SELECT * INTO STRICT prior FROM atlas_ledger.stage_completion WHERE id=NEW.supersedes_id;
    IF (prior.execution_id,prior.stage_key,prior.generation+1)
        IS DISTINCT FROM (NEW.execution_id,NEW.stage_key,NEW.generation) THEN
        RAISE EXCEPTION 'completion supersedes another stage or generation' USING ERRCODE='23514';
    END IF;
    RETURN NEW;
END;
$$;

CREATE TRIGGER stage_completion_chain BEFORE INSERT ON atlas_ledger.stage_completion
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.check_completion_chain();

ALTER TABLE atlas_ledger.task_identity ADD FOREIGN KEY (identity_definition_id)
    REFERENCES atlas_ledger.protocol_definition;
