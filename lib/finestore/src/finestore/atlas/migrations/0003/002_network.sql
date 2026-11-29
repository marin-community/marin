ALTER TABLE atlas_ledger.dispatch_descriptor DROP CONSTRAINT dispatch_descriptor_network_mode_check;
ALTER TABLE atlas_ledger.dispatch_descriptor ADD CHECK (network_mode IN ('enabled','disabled','cluster'));
