// Copyright The Marin Authors
// SPDX-License-Identifier: Apache-2.0

use rusqlite::Connection;

use crate::errors::StatsError;

/// Record sequence positions with durable hub receipts, even if no local segment owns them.
pub(super) fn apply(conn: &Connection) -> Result<(), StatsError> {
    conn.execute_batch(
        "ALTER TABLE table_heads ADD COLUMN hub_delivered_seq INTEGER NOT NULL DEFAULT 0;",
    )
    .map_err(|error| {
        StatsError::Internal(format!(
            "apply catalog migration 0008_relay_hub_delivery: {error}"
        ))
    })
}
