ALTER TABLE atlas_ledger.dedup_measurement ADD UNIQUE (measurement_id,input_population_id);
ALTER TABLE atlas_ledger.dedup_task ADD FOREIGN KEY (measurement_id,population_id)
    REFERENCES atlas_ledger.dedup_measurement (measurement_id,input_population_id);
ALTER TABLE atlas_ledger.overlap_measurement ADD UNIQUE (measurement_id,left_population_id,right_population_id);
ALTER TABLE atlas_ledger.overlap_match ADD FOREIGN KEY (measurement_id,left_population_id,right_population_id)
    REFERENCES atlas_ledger.overlap_measurement (measurement_id,left_population_id,right_population_id);
ALTER TABLE atlas_ledger.oracle_control_measurement ADD UNIQUE (measurement_id,population_id);
ALTER TABLE atlas_ledger.oracle_observation ADD FOREIGN KEY (measurement_id,population_id)
    REFERENCES atlas_ledger.oracle_control_measurement (measurement_id,population_id);
ALTER TABLE atlas_ledger.contamination_measurement ADD UNIQUE (measurement_id,input_population_id);
ALTER TABLE atlas_ledger.lexical_match ADD FOREIGN KEY (measurement_id,population_id)
    REFERENCES atlas_ledger.contamination_measurement (measurement_id,input_population_id);
ALTER TABLE atlas_ledger.lexical_match ADD FOREIGN KEY (measurement_id,corpus)
    REFERENCES atlas_ledger.lexical_summary;
ALTER TABLE atlas_ledger.qc_measurement ADD UNIQUE (measurement_id,population_id);
ALTER TABLE atlas_ledger.qc_observation ADD FOREIGN KEY (measurement_id,population_id)
    REFERENCES atlas_ledger.qc_measurement (measurement_id,population_id);
ALTER TABLE atlas_ledger.difficulty_measurement ADD UNIQUE (measurement_id,population_id,solver_definition_id);
ALTER TABLE atlas_ledger.difficulty_score ADD FOREIGN KEY (measurement_id,population_id,solver_definition_id)
    REFERENCES atlas_ledger.difficulty_measurement (measurement_id,population_id,solver_definition_id);
ALTER TABLE atlas_ledger.curriculum_measurement ADD UNIQUE (measurement_id,population_id,taxonomy_definition_id);
ALTER TABLE atlas_ledger.curriculum_match ADD COLUMN taxonomy_definition_id UUID NOT NULL;
ALTER TABLE atlas_ledger.curriculum_match ADD FOREIGN KEY (measurement_id,population_id,taxonomy_definition_id)
    REFERENCES atlas_ledger.curriculum_measurement (measurement_id,population_id,taxonomy_definition_id);
ALTER TABLE atlas_ledger.curriculum_match ADD FOREIGN KEY (taxonomy_definition_id,taxonomy_node)
    REFERENCES atlas_ledger.taxonomy_node;

CREATE TABLE atlas_ledger.oracle_control_count (
    measurement_id UUID NOT NULL REFERENCES atlas_ledger.oracle_control_measurement,
    control TEXT NOT NULL CHECK (control IN ('oracle','noop')),
    checked_count BIGINT NOT NULL CHECK (checked_count>=0),
    expected_count BIGINT NOT NULL CHECK (expected_count BETWEEN 0 AND checked_count),
    infra_count BIGINT NOT NULL CHECK (infra_count BETWEEN 0 AND checked_count),
    unavailable_count BIGINT NOT NULL CHECK (unavailable_count BETWEEN 0 AND checked_count),
    inapplicable_count BIGINT NOT NULL CHECK (inapplicable_count BETWEEN 0 AND checked_count),
    PRIMARY KEY (measurement_id,control),
    CHECK (expected_count+infra_count+unavailable_count+inapplicable_count<=checked_count)
);
CREATE TRIGGER frozen_parent BEFORE INSERT ON atlas_ledger.oracle_control_count
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.check_fact_child('measurement','measurement_id','id');
CREATE TRIGGER sealed_measurement BEFORE INSERT ON atlas_ledger.oracle_control_count
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.reject_sealed_measurement_child();

CREATE FUNCTION atlas_ledger.check_oracle_counts() RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    IF NEW.kind<>'oracle_control' OR NOT NEW.verified THEN RETURN NULL; END IF;
    IF EXISTS (
        SELECT 1 FROM atlas_ledger.oracle_control_count c FULL JOIN (
            SELECT measurement_id,control,count(*) AS checked_count,
                count(*) FILTER (WHERE outcome=CASE control WHEN 'oracle' THEN 'pass' ELSE 'fail' END) AS expected_count,
                count(*) FILTER (WHERE outcome='infra') AS infra_count,
                count(*) FILTER (WHERE outcome='unavailable') AS unavailable_count,
                count(*) FILTER (WHERE outcome='inapplicable') AS inapplicable_count
            FROM atlas_ledger.oracle_observation WHERE measurement_id=NEW.id GROUP BY measurement_id,control
        ) o USING (measurement_id,control)
        WHERE COALESCE(c.measurement_id,o.measurement_id)=NEW.id
            AND (c.checked_count,c.expected_count,c.infra_count,c.unavailable_count,c.inapplicable_count)
                IS DISTINCT FROM (o.checked_count,o.expected_count,o.infra_count,o.unavailable_count,o.inapplicable_count)
    ) OR NOT EXISTS (SELECT 1 FROM atlas_ledger.oracle_control_count WHERE measurement_id=NEW.id) THEN
        RAISE EXCEPTION 'oracle and noop counts differ from observations' USING ERRCODE='23514';
    END IF;
    RETURN NULL;
END;
$$;
CREATE CONSTRAINT TRIGGER oracle_counts AFTER INSERT ON atlas_ledger.measurement
    DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION atlas_ledger.check_oracle_counts();
