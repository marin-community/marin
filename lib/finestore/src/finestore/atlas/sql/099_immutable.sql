DO $$
DECLARE
    item RECORD;
BEGIN
    FOR item IN SELECT tablename FROM pg_tables WHERE schemaname='atlas_ledger'
        AND tablename NOT IN ('aggregate_head','authority_head')
    LOOP
        EXECUTE format('CREATE TRIGGER immutable_fact BEFORE UPDATE OR DELETE ON atlas_ledger.%I '
            'FOR EACH ROW EXECUTE FUNCTION atlas_ledger.reject_mutation()',item.tablename);
    END LOOP;
END;
$$;
