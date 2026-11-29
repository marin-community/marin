-- Seal a fact's typed children in its creation transaction. This marker survives
-- dump/restore; no xmin, wall-clock comparison or transaction-ID reuse is involved.
CREATE TABLE atlas_ledger.fact_seal (
    parent_table TEXT NOT NULL,
    parent_id UUID NOT NULL,
    PRIMARY KEY (parent_table,parent_id)
);

CREATE FUNCTION atlas_ledger.seal_fact() RETURNS TRIGGER LANGUAGE plpgsql AS $$
DECLARE
    parent_key UUID;
BEGIN
    parent_key := (to_jsonb(NEW)->>TG_ARGV[0])::UUID;
    INSERT INTO atlas_ledger.fact_seal VALUES (TG_TABLE_NAME,parent_key) ON CONFLICT DO NOTHING;
    RETURN NULL;
END;
$$;

CREATE FUNCTION atlas_ledger.check_fact_child() RETURNS TRIGGER LANGUAGE plpgsql AS $$
DECLARE
    parent_key UUID;
BEGIN
    parent_key := (to_jsonb(NEW)->>TG_ARGV[1])::UUID;
    -- Taking the same parent lock as the sealing transaction closes races with
    -- an uncommitted parent or a concurrently sealed release manifest.
    EXECUTE format('SELECT 1 FROM atlas_ledger.%I WHERE %I=$1 FOR UPDATE',TG_ARGV[0],TG_ARGV[2])
        USING parent_key;
    IF EXISTS (SELECT 1 FROM atlas_ledger.fact_seal s
        WHERE s.parent_table=TG_ARGV[0] AND s.parent_id=parent_key) THEN
        RAISE EXCEPTION 'fact children are already sealed: %',TG_ARGV[0] USING ERRCODE='55000';
    END IF;
    RETURN NEW;
END;
$$;

DO $$
DECLARE
    parent TEXT;
    child TEXT;
    mapping TEXT[];
BEGIN
    FOREACH parent IN ARRAY ARRAY['definition','source_version','population','run','measurement',
        'decision','evidence','stage_completion','backup_receipt','release_prepare','catalog_snapshot'] LOOP
        EXECUTE format('CREATE CONSTRAINT TRIGGER seal_children AFTER INSERT ON atlas_ledger.%I '
            'DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION atlas_ledger.seal_fact(''id'')',parent);
    END LOOP;
    FOREACH mapping SLICE 1 IN ARRAY ARRAY[
        ['definition','definition_id','output_contract_definition,converter_definition,environment_image_definition,grader_definition,rubric_definition,backend_profile_definition,reviewer_definition,solver_definition,judge_definition,policy_definition,taxonomy_definition,config_definition,protocol_definition,sampling_definition,policy_requirement,taxonomy_node'],
        ['source_version','source_version_id','source_file,version_definition'],
        ['population','population_id','task_index,task_occurrence,task_facet'],
        ['run','run_id','run_binding'],
        ['decision','decision_id','transition_decision,admission_decision,exclusion_claim_decision,claim_clearance_decision,license_decision,privacy_decision,waiver_decision,inclusion_obligation_decision,frozen_version_authorization_decision,repair_outcome_decision,correction_decision,decision_citation,decision_evidence'],
        ['evidence','evidence_id','receipt_evidence,license_evidence,privacy_evidence,exclusion_evidence,receipt_output'],
        ['stage_completion','completion_id','stage_output,stage_evidence'],
        ['backup_receipt','receipt_id','backup_table_count,backup_invariant'],
        ['release_prepare','prepare_id','prepared_release_member,prepared_release_artifact'],
        ['catalog_snapshot','snapshot_id','catalog_entry'],
        ['release','release_id','release_member,release_artifact']
    ] LOOP
        FOREACH child IN ARRAY string_to_array(mapping[3],',') LOOP
            EXECUTE format('CREATE TRIGGER frozen_parent BEFORE INSERT ON atlas_ledger.%I '
                'FOR EACH ROW EXECUTE FUNCTION atlas_ledger.check_fact_child(%L,%L,''id'')',
                child,mapping[1],mapping[2]);
        END LOOP;
    END LOOP;
    FOREACH child IN ARRAY ARRAY['census_measurement','dedup_measurement','overlap_measurement',
        'oracle_control_measurement','contamination_measurement','qc_measurement','difficulty_measurement',
        'curriculum_measurement','backend_qualification_measurement','drift_check_measurement',
        'measurement_evidence','measurement_import','census_count','dedup_task','overlap_match',
        'oracle_observation','lexical_summary','lexical_match','qc_observation','qc_issue',
        'difficulty_score','curriculum_match','backend_probe','drift_observation'] LOOP
        EXECUTE format('CREATE TRIGGER frozen_parent BEFORE INSERT ON atlas_ledger.%I '
            'FOR EACH ROW EXECUTE FUNCTION atlas_ledger.check_fact_child(''measurement'',''measurement_id'',''id'')',child);
    END LOOP;
END;
$$;

CREATE FUNCTION atlas_ledger.seal_release_manifest() RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    PERFORM 1 FROM atlas_ledger.release WHERE id=NEW.release_id FOR UPDATE;
    INSERT INTO atlas_ledger.fact_seal VALUES ('release',NEW.release_id) ON CONFLICT DO NOTHING;
    RETURN NEW;
END;
$$;
CREATE TRIGGER seal_manifest BEFORE INSERT ON atlas_ledger.release_seal
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.seal_release_manifest();
