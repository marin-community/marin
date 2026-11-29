ALTER TABLE atlas_ledger.qc_measurement ADD COLUMN qualification_passed BOOLEAN;
CREATE FUNCTION atlas_ledger.check_qc_qualification() RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM atlas_ledger.reviewer_definition r
        WHERE r.definition_id=NEW.reviewer_definition_id AND r.rubric_definition_id=NEW.rubric_definition_id) THEN
        RAISE EXCEPTION 'QC rubric differs from reviewer definition' USING ERRCODE='23514';
    END IF;
    IF NEW.scope<>'canary' AND NOT EXISTS (
        SELECT 1 FROM atlas_ledger.qc_measurement q
        WHERE q.measurement_id=NEW.qualification_measurement_id
            AND q.scope='canary' AND q.reviewer_definition_id=NEW.reviewer_definition_id
            AND q.rubric_definition_id=NEW.rubric_definition_id
    ) THEN
        RAISE EXCEPTION 'QC qualification must be canary for same reviewer' USING ERRCODE='23514';
    END IF;
    RETURN NULL;
END;
$$;
CREATE CONSTRAINT TRIGGER qc_qualification AFTER INSERT ON atlas_ledger.qc_measurement
    DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION atlas_ledger.check_qc_qualification();

CREATE FUNCTION atlas_ledger.check_measurement_subject() RETURNS TRIGGER LANGUAGE plpgsql AS $$
DECLARE
    subject_column TEXT;
    subject_id UUID;
BEGIN
    subject_column := CASE NEW.kind
        WHEN 'dedup' THEN 'input_population_id' WHEN 'overlap' THEN 'left_population_id'
        WHEN 'contamination' THEN 'input_population_id' WHEN 'drift_check' THEN 'source_version_id'
        ELSE 'population_id' END;
    EXECUTE format('SELECT %I FROM atlas_ledger.%I WHERE measurement_id=$1',
        subject_column,NEW.kind || '_measurement') INTO STRICT subject_id USING NEW.id;
    IF subject_id IS DISTINCT FROM COALESCE(NEW.subject_population_id,NEW.subject_version_id)
       OR (NEW.kind='drift_check')<>(NEW.subject_version_id IS NOT NULL) THEN
        RAISE EXCEPTION 'measurement child subject mismatch' USING ERRCODE='23514';
    END IF;
    IF NEW.supersedes_id IS NOT NULL AND NOT EXISTS (
        SELECT 1 FROM atlas_ledger.measurement m WHERE m.id=NEW.supersedes_id AND
            (m.kind,m.subject_population_id,m.subject_version_id,m.protocol_definition_id)
            IS NOT DISTINCT FROM (NEW.kind,NEW.subject_population_id,NEW.subject_version_id,NEW.protocol_definition_id)
    ) THEN
        RAISE EXCEPTION 'measurement supersedes a different subject or protocol' USING ERRCODE='23514';
    END IF;
    RETURN NULL;
END;
$$;
CREATE CONSTRAINT TRIGGER measurement_subject AFTER INSERT ON atlas_ledger.measurement
    DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION atlas_ledger.check_measurement_subject();

CREATE FUNCTION atlas_ledger.check_measurement_selection() RETURNS TRIGGER LANGUAGE plpgsql AS $$
DECLARE
    candidate atlas_ledger.measurement%ROWTYPE;
    prior atlas_ledger.measurement_selection%ROWTYPE;
BEGIN
    PERFORM 1 FROM atlas_ledger.authority_head WHERE singleton FOR UPDATE;
    SELECT * INTO STRICT candidate FROM atlas_ledger.measurement WHERE id=NEW.measurement_id;
    IF candidate.outcome<>'measured' OR NOT candidate.verified
       OR (candidate.subject_population_id,candidate.subject_version_id,candidate.protocol_definition_id)
          IS DISTINCT FROM (NEW.population_id,NEW.source_version_id,NEW.protocol_definition_id)
       OR NOT EXISTS (SELECT 1 FROM atlas_ledger.aggregate_head WHERE aggregate_type='measurement'
            AND aggregate_id=candidate.id AND state='verified') THEN
        RAISE EXCEPTION 'measurement is not verified and eligible for subject/protocol' USING ERRCODE='23514';
    END IF;
    IF NEW.supersedes_id IS NOT NULL THEN
        SELECT * INTO STRICT prior FROM atlas_ledger.measurement_selection WHERE id=NEW.supersedes_id;
        IF (prior.population_id,prior.source_version_id,prior.protocol_definition_id)
            IS DISTINCT FROM (NEW.population_id,NEW.source_version_id,NEW.protocol_definition_id) THEN
            RAISE EXCEPTION 'measurement selection supersedes a different subject or protocol' USING ERRCODE='23514';
        END IF;
    END IF;
    IF EXISTS (SELECT 1 FROM atlas_ledger.definition_retirement
        WHERE definition_id IN (candidate.protocol_definition_id,NEW.policy_id)) THEN
        RAISE EXCEPTION 'measurement uses retired definition' USING ERRCODE='23514';
    END IF;
    IF candidate.kind='qc' AND EXISTS (
        SELECT 1 FROM atlas_ledger.qc_measurement q
        LEFT JOIN atlas_ledger.qc_measurement c ON c.measurement_id=q.qualification_measurement_id
        LEFT JOIN atlas_ledger.measurement m ON m.id=c.measurement_id
        LEFT JOIN atlas_ledger.aggregate_head h ON h.aggregate_type='measurement' AND h.aggregate_id=m.id
        WHERE q.measurement_id=candidate.id AND q.scope<>'canary'
            AND (c.qualification_passed IS NOT TRUE OR m.verified IS NOT TRUE
                OR m.outcome<>'measured' OR h.state IS DISTINCT FROM 'verified')
    ) THEN
        RAISE EXCEPTION 'reviewer has no valid qualification' USING ERRCODE='23514';
    END IF;
    RETURN NEW;
END;
$$;
CREATE TRIGGER measurement_selection_chain BEFORE INSERT ON atlas_ledger.measurement_selection
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.check_measurement_selection();
CREATE VIEW atlas_ledger.current_measurement AS
    SELECT s.* FROM atlas_ledger.measurement_selection s
    JOIN atlas_ledger.measurement m ON m.id=s.measurement_id AND m.verified AND m.outcome='measured'
    JOIN atlas_ledger.aggregate_head h ON h.aggregate_type='measurement' AND h.aggregate_id=m.id AND h.state='verified'
    WHERE NOT EXISTS (SELECT 1 FROM atlas_ledger.measurement_selection n WHERE n.supersedes_id=s.id);

CREATE FUNCTION atlas_ledger.check_qc_observations() RETURNS TRIGGER LANGUAGE plpgsql AS $$
DECLARE
    q atlas_ledger.qc_measurement%ROWTYPE;
    observed BIGINT;
    returned BIGINT;
    conclusive BIGINT;
BEGIN
    IF NEW.kind<>'qc' OR NOT NEW.verified THEN RETURN NULL; END IF;
    SELECT * INTO STRICT q FROM atlas_ledger.qc_measurement WHERE measurement_id=NEW.id;
    SELECT count(*),count(*) FILTER (WHERE o.response_status='returned'),
        count(*) FILTER (WHERE o.conclusive) INTO observed,returned,conclusive
        FROM atlas_ledger.qc_observation o WHERE measurement_id=NEW.id;
    IF observed IS DISTINCT FROM q.attempted_count OR returned IS DISTINCT FROM q.returned_count OR conclusive IS DISTINCT FROM q.conclusive_count
       OR EXISTS (SELECT 1 FROM atlas_ledger.qc_observation o
            WHERE o.measurement_id=NEW.id AND o.population_id<>q.population_id) THEN
        RAISE EXCEPTION 'corrupt or missing QC observations' USING ERRCODE='23514';
    END IF;
    RETURN NULL;
END;
$$;
CREATE CONSTRAINT TRIGGER qc_observations AFTER INSERT ON atlas_ledger.measurement
    DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION atlas_ledger.check_qc_observations();

CREATE FUNCTION atlas_ledger.check_source_promotion() RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM atlas_ledger.transition_decision d
        JOIN atlas_ledger.decision p ON p.id=d.decision_id
        WHERE d.decision_id=NEW.decision_id AND d.source_version_id=NEW.source_version_id
            AND p.source_id=NEW.source_id AND d.to_state='Admitted') THEN
        RAISE EXCEPTION 'selection requires matching Admitted transition' USING ERRCODE='23514';
    END IF;
    RETURN NEW;
END;
$$;
CREATE TRIGGER source_promotion BEFORE INSERT ON atlas_ledger.source_selection
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.check_source_promotion();

CREATE FUNCTION atlas_ledger.check_release_backup() RETURNS TRIGGER LANGUAGE plpgsql AS $$
DECLARE
    prepared atlas_ledger.release_prepare%ROWTYPE;
    authority BIGINT;
BEGIN
    SELECT revision INTO STRICT authority FROM atlas_ledger.authority_head WHERE singleton FOR UPDATE;
    SELECT * INTO STRICT prepared FROM atlas_ledger.release_prepare WHERE id=NEW.prepare_id;
    IF prepared.release_id<>NEW.release_id OR prepared.authority_revision<>authority
       OR NEW.authority_revision<>authority OR prepared.operation<>
            (CASE WHEN TG_TABLE_NAME='release_seal' THEN 'seal' ELSE 'publish' END)
       OR NOT EXISTS (SELECT 1 FROM atlas_ledger.backup_receipt r
            JOIN atlas_ledger.backup_intent i ON i.id=r.intent_id
            JOIN atlas_ledger.artifact a ON a.id=r.dump_artifact_id AND a.sha256=r.dump_sha256
            JOIN atlas_ledger.aggregate_head h ON h.aggregate_type='artifact'
                AND h.aggregate_id=a.id AND h.state='verified'
            WHERE r.id=NEW.backup_receipt_id AND i.prepare_id=prepared.id AND i.private_only
                AND i.authority_revision=authority
                AND (i.code_revision,i.code_tree_sha256,i.code_clean)
                    =(prepared.code_revision,prepared.code_tree_sha256,prepared.code_clean)
                AND EXISTS (SELECT 1 FROM atlas_ledger.backup_table_count c WHERE c.receipt_id=r.id)
                AND EXISTS (SELECT 1 FROM atlas_ledger.backup_invariant c WHERE c.receipt_id=r.id)) THEN
        RAISE EXCEPTION 'stale prepare or missing verified private backup' USING ERRCODE='40001';
    END IF;
    IF EXISTS (SELECT 1 FROM atlas_ledger.privacy_evidence e
            WHERE e.evidence_destination='incompatible'
                OR (e.evidence_destination='unresolved' AND NOT EXISTS (
                    SELECT 1 FROM atlas_ledger.decision d
                    JOIN atlas_ledger.privacy_decision p ON p.decision_id=d.id
                    JOIN atlas_ledger.decision_evidence c ON c.decision_id=d.id AND c.evidence_id=e.evidence_id
                    WHERE d.source_id=e.source_id AND d.source_version_id IS NULL
                        AND p.evidence_destination='private_hf' AND p.applies_to_history
                        AND NOT EXISTS (SELECT 1 FROM atlas_ledger.decision n WHERE n.supersedes_id=d.id)
                )))
       OR EXISTS (SELECT 1 FROM atlas_ledger.privacy_decision p
            WHERE p.evidence_destination<>'private_hf' AND NOT EXISTS (
                SELECT 1 FROM atlas_ledger.decision n WHERE n.supersedes_id=p.decision_id)) THEN
        RAISE EXCEPTION 'evidence restriction blocks self-contained private HF backup' USING ERRCODE='23514';
    END IF;
    IF EXISTS (SELECT 1 FROM atlas_ledger.prepared_release_member m
        JOIN atlas_ledger.source_version v ON v.id=m.source_version_id
        JOIN atlas_ledger.decision d ON d.source_id=v.source_id
        JOIN atlas_ledger.privacy_decision p ON p.decision_id=d.id
        WHERE m.prepare_id=prepared.id AND p.restriction='private_always'
            AND (d.source_version_id IS NULL OR d.source_version_id=v.id OR p.applies_to_history)
            AND NOT EXISTS (SELECT 1 FROM atlas_ledger.decision n WHERE n.supersedes_id=d.id)) THEN
        RAISE EXCEPTION 'private_always payload cannot enter a release' USING ERRCODE='23514';
    END IF;
    IF TG_TABLE_NAME='release_publication' THEN
        IF NOT EXISTS (SELECT 1 FROM atlas_ledger.release_seal s
            WHERE s.id=NEW.seal_id AND s.release_id=NEW.release_id
                AND s.membership_sha256=prepared.membership_sha256) THEN
            RAISE EXCEPTION 'publication membership differs from sealed release' USING ERRCODE='23514';
        END IF;
    ELSE
        IF NEW.membership_sha256<>prepared.membership_sha256 THEN
            RAISE EXCEPTION 'seal membership differs from backup prepare' USING ERRCODE='23514';
        END IF;
    END IF;
    RETURN NEW;
END;
$$;
CREATE TRIGGER seal_backup BEFORE INSERT ON atlas_ledger.release_seal
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.check_release_backup();
CREATE TRIGGER publish_backup BEFORE INSERT ON atlas_ledger.release_publication
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.check_release_backup();

-- A measurement is sealed by verification; later observations require a new attempt.
CREATE FUNCTION atlas_ledger.reject_sealed_measurement_child() RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    IF EXISTS (SELECT 1 FROM atlas_ledger.aggregate_head WHERE aggregate_type='measurement'
        AND aggregate_id=NEW.measurement_id AND revision>0) THEN
        RAISE EXCEPTION 'measurement evidence is already sealed' USING ERRCODE='55000';
    END IF;
    RETURN NEW;
END;
$$;
DO $$
DECLARE
    child TEXT;
BEGIN
    FOREACH child IN ARRAY ARRAY[
        'census_measurement','dedup_measurement','overlap_measurement','oracle_control_measurement',
        'contamination_measurement','qc_measurement','difficulty_measurement','curriculum_measurement',
        'backend_qualification_measurement','drift_check_measurement','measurement_evidence',
        'measurement_import','census_count','dedup_task','overlap_match','oracle_observation',
        'lexical_summary','lexical_match','qc_observation','qc_issue','difficulty_score',
        'curriculum_match','backend_probe','drift_observation'
    ] LOOP
        EXECUTE format('CREATE TRIGGER sealed_measurement BEFORE INSERT ON atlas_ledger.%I '
            'FOR EACH ROW EXECUTE FUNCTION atlas_ledger.reject_sealed_measurement_child()',child);
    END LOOP;
END;
$$;


CREATE FUNCTION atlas_ledger.check_transition_subject() RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM atlas_ledger.decision d WHERE d.id=NEW.decision_id
        AND d.source_id=NEW.source_id AND d.source_version_id IS NOT DISTINCT FROM NEW.source_version_id) THEN
        RAISE EXCEPTION 'transition subject differs from decision' USING ERRCODE='23514';
    END IF;
    RETURN NULL;
END;
$$;
CREATE CONSTRAINT TRIGGER transition_subject AFTER INSERT ON atlas_ledger.transition_decision
    DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION atlas_ledger.check_transition_subject();

CREATE FUNCTION atlas_ledger.check_admission_subject() RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM atlas_ledger.decision d
        JOIN atlas_ledger.population p ON p.id=NEW.population_id AND p.source_version_id=d.source_version_id
        JOIN atlas_ledger.source_version v ON v.id=p.source_version_id AND v.source_id=d.source_id
        WHERE d.id=NEW.decision_id) THEN
        RAISE EXCEPTION 'admission receipt differs from population subject' USING ERRCODE='23514';
    END IF;
    RETURN NULL;
END;
$$;
CREATE CONSTRAINT TRIGGER admission_subject AFTER INSERT ON atlas_ledger.admission_decision
    DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION atlas_ledger.check_admission_subject();
