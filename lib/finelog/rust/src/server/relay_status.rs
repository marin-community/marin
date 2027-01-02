// Copyright The Marin Authors
// SPDX-License-Identifier: Apache-2.0

//! Hub-resident relay heartbeat state.

use std::collections::{HashMap, HashSet};
use std::sync::Mutex;

use crate::proto::finelog::stats::{
    RelayNamespaceStatus, RelaySenderStatus, ReportRelayStatusRequest,
};
use crate::server::forwarding::RELAY_STATUS_INTERVAL;

/// A report from a retired boot is accepted again once the current boot has had no report
/// accepted for two report intervals, so it missed at least one. The retired boot's next
/// report then comes within one more interval, about 90 s after the current boot's last
/// one, inside the two-minute heartbeat limit of the `FinelogRelayStalled` alert.
const RETIRED_BOOT_SILENCE_MS: i64 = 2 * RELAY_STATUS_INTERVAL.as_millis() as i64;

#[derive(Default)]
pub struct RelayStatusRegistry {
    senders: Mutex<HashMap<String, SenderState>>,
}

#[derive(Clone)]
struct SenderState {
    status: RelaySenderStatus,
    /// The last accepted report sequence of each boot that a newer boot retired.
    retired_boot_sequences: HashMap<String, u64>,
}

impl RelayStatusRegistry {
    /// Record a complete sender snapshot and return its stored receipt time.
    ///
    /// A stale sequence or a report from a retired boot keeps the prior receipt
    /// time so rejected reports cannot refresh the sender heartbeat. A retired boot
    /// becomes current again with a report newer than its last accepted one once the
    /// current boot has been silent for [`RETIRED_BOOT_SILENCE_MS`], so a second relay
    /// that stops cannot hide the relay that keeps reporting.
    pub fn report(
        &self,
        cluster: String,
        report: ReportRelayStatusRequest,
        received_at_ms: i64,
    ) -> Result<i64, String> {
        let boot_id = required_nonempty(report.boot_id, "boot_id")?;
        let report_sequence = report
            .report_sequence
            .filter(|sequence| *sequence > 0)
            .ok_or_else(|| "report_sequence must be greater than zero".to_string())?;
        let target = required_nonempty(report.target, "target")?;
        let mut namespace_names = HashSet::new();
        let mut namespaces = Vec::with_capacity(report.namespaces.len());

        let mut senders = self.senders.lock().unwrap();
        let previous = senders.get(&cluster);
        if let Some(previous) = previous {
            let previous_received_at_ms = previous.status.received_at_ms.unwrap_or(received_at_ms);
            if let Some(&retired_sequence) = previous.retired_boot_sequences.get(&boot_id) {
                if received_at_ms - previous_received_at_ms < RETIRED_BOOT_SILENCE_MS
                    || report_sequence <= retired_sequence
                {
                    return Ok(previous_received_at_ms);
                }
            }
            if previous.status.boot_id.as_deref() == Some(boot_id.as_str())
                && previous.status.report_sequence.unwrap_or_default() >= report_sequence
            {
                return Ok(previous_received_at_ms);
            }
        }

        for namespace in report.namespaces {
            let name = required_nonempty(namespace.namespace, "namespace")?;
            if !namespace_names.insert(name.clone()) {
                return Err(format!("duplicate namespace {name:?}"));
            }
            let visible_high_water = namespace
                .visible_high_water
                .ok_or_else(|| format!("visible_high_water required for {name:?}"))?;
            let published_high_water = namespace
                .published_high_water
                .ok_or_else(|| format!("published_high_water required for {name:?}"))?;
            let prior = previous.and_then(|sender| {
                sender
                    .status
                    .namespaces
                    .iter()
                    .find(|namespace| namespace.namespace.as_deref() == Some(name.as_str()))
            });
            let publication_progress_at_ms = progress_time(
                prior.and_then(|status| status.published_high_water),
                published_high_water,
                prior.and_then(|status| status.publication_progress_at_ms),
                received_at_ms,
            );
            let cursor_progress_at_ms = optional_progress_time(
                prior.and_then(|status| status.settled_cursor),
                namespace.settled_cursor,
                prior.and_then(|status| status.cursor_progress_at_ms),
                received_at_ms,
            );
            namespaces.push(RelayNamespaceStatus {
                namespace: Some(name),
                visible_high_water: Some(visible_high_water),
                published_high_water: Some(published_high_water),
                settled_cursor: namespace.settled_cursor,
                publication_progress_at_ms: Some(publication_progress_at_ms),
                cursor_progress_at_ms: Some(cursor_progress_at_ms),
                ..Default::default()
            });
        }
        namespaces.sort_by(|left, right| left.namespace.cmp(&right.namespace));

        let mut retired_boot_sequences = previous
            .map(|state| state.retired_boot_sequences.clone())
            .unwrap_or_default();
        retired_boot_sequences.remove(&boot_id);
        if let Some(previous_status) = previous.map(|state| &state.status) {
            if let Some(previous_boot_id) = previous_status.boot_id.as_ref() {
                if previous_boot_id != &boot_id {
                    retired_boot_sequences.insert(
                        previous_boot_id.clone(),
                        previous_status.report_sequence.unwrap_or_default(),
                    );
                }
            }
        }
        senders.insert(
            cluster.clone(),
            SenderState {
                status: RelaySenderStatus {
                    cluster: Some(cluster),
                    boot_id: Some(boot_id),
                    report_sequence: Some(report_sequence),
                    target: Some(target),
                    received_at_ms: Some(received_at_ms),
                    namespaces,
                    ..Default::default()
                },
                retired_boot_sequences,
            },
        );
        Ok(received_at_ms)
    }

    pub fn list(&self) -> Vec<RelaySenderStatus> {
        let mut statuses: Vec<_> = self
            .senders
            .lock()
            .unwrap()
            .values()
            .map(|state| state.status.clone())
            .collect();
        statuses.sort_by(|left, right| left.cluster.cmp(&right.cluster));
        statuses
    }
}

fn required_nonempty(value: Option<String>, field: &str) -> Result<String, String> {
    value
        .filter(|value| !value.is_empty())
        .ok_or_else(|| format!("{field} required"))
}

fn progress_time(previous: Option<i64>, current: i64, prior_time: Option<i64>, now: i64) -> i64 {
    if previous.is_some_and(|value| current <= value) {
        return prior_time.unwrap_or(now);
    }
    now
}

fn optional_progress_time(
    previous: Option<i64>,
    current: Option<i64>,
    prior_time: Option<i64>,
    now: i64,
) -> i64 {
    if current.is_some_and(|value| previous.is_none_or(|prior| value > prior)) {
        return now;
    }
    prior_time.unwrap_or(now)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::proto::finelog::stats::ReportRelayNamespaceStatus;

    fn report(
        boot_id: &str,
        sequence: u64,
        published: i64,
        cursor: Option<i64>,
    ) -> ReportRelayStatusRequest {
        ReportRelayStatusRequest {
            boot_id: Some(boot_id.to_string()),
            report_sequence: Some(sequence),
            target: Some("https://hub".to_string()),
            namespaces: vec![ReportRelayNamespaceStatus {
                namespace: Some("telemetry_v1.node_agent".to_string()),
                visible_high_water: Some(published + 1),
                published_high_water: Some(published),
                settled_cursor: cursor,
                ..Default::default()
            }],
            ..Default::default()
        }
    }

    #[test]
    fn progress_times_only_move_when_watermarks_advance() {
        let registry = RelayStatusRegistry::default();
        registry
            .report("cw-a".to_string(), report("a", 1, 10, None), 100)
            .unwrap();
        registry
            .report("cw-a".to_string(), report("a", 2, 10, None), 200)
            .unwrap();
        let unchanged = registry.list().pop().unwrap().namespaces.pop().unwrap();
        assert_eq!(unchanged.publication_progress_at_ms, Some(100));
        assert_eq!(unchanged.cursor_progress_at_ms, Some(100));

        registry
            .report("cw-a".to_string(), report("a", 3, 11, Some(8)), 300)
            .unwrap();
        let advanced = registry.list().pop().unwrap().namespaces.pop().unwrap();
        assert_eq!(advanced.publication_progress_at_ms, Some(300));
        assert_eq!(advanced.cursor_progress_at_ms, Some(300));
    }

    #[test]
    fn stale_reports_and_retired_boots_do_not_refresh_the_heartbeat() {
        let registry = RelayStatusRegistry::default();
        registry
            .report("cw-a".to_string(), report("a", 2, 10, Some(8)), 100)
            .unwrap();
        assert_eq!(
            registry.report("cw-a".to_string(), report("a", 1, 12, Some(9)), 200),
            Ok(100)
        );
        registry
            .report("cw-a".to_string(), report("b", 1, 12, Some(9)), 300)
            .unwrap();
        assert_eq!(
            registry.report("cw-a".to_string(), report("a", 3, 13, Some(10)), 400),
            Ok(300)
        );
        assert_eq!(registry.list()[0].received_at_ms, Some(300));
    }

    #[test]
    fn a_relay_that_reports_once_and_stops_does_not_hide_the_live_relay() {
        let registry = RelayStatusRegistry::default();
        let interval = RELAY_STATUS_INTERVAL.as_millis() as i64;
        registry
            .report("cw-a".to_string(), report("live", 1, 10, Some(8)), 0)
            .unwrap();
        // The temporary relay of a relay swap reports once between two reports of the
        // live relay, then stops.
        let next_at = interval / 2;
        registry
            .report("cw-a".to_string(), report("next", 1, 4, Some(4)), next_at)
            .unwrap();

        // Within two intervals of its report, "next" may still be running.
        assert_eq!(
            registry.report("cw-a".to_string(), report("live", 2, 11, Some(9)), interval),
            Ok(next_at)
        );
        assert_eq!(
            registry.report(
                "cw-a".to_string(),
                report("live", 3, 12, Some(10)),
                2 * interval
            ),
            Ok(next_at)
        );
        let shown_again_at = 3 * interval;
        assert_eq!(
            registry.report(
                "cw-a".to_string(),
                report("live", 4, 13, Some(11)),
                shown_again_at
            ),
            Ok(shown_again_at)
        );
        let status = registry.list().pop().unwrap();
        assert_eq!(status.boot_id.as_deref(), Some("live"));
        assert_eq!(status.report_sequence, Some(4));

        // "next" is now the retired boot.
        assert_eq!(
            registry.report(
                "cw-a".to_string(),
                report("next", 2, 4, Some(4)),
                shown_again_at + 1
            ),
            Ok(shown_again_at)
        );
    }

    #[test]
    fn a_retired_boot_cannot_return_with_a_report_the_hub_already_accepted() {
        let registry = RelayStatusRegistry::default();
        let interval = RELAY_STATUS_INTERVAL.as_millis() as i64;
        registry
            .report("cw-a".to_string(), report("old", 10, 10, Some(8)), 0)
            .unwrap();
        registry
            .report("cw-a".to_string(), report("new", 1, 12, Some(12)), interval)
            .unwrap();

        // A delayed copy of the retired boot's last accepted report arrives after the
        // current boot has gone quiet.
        let quiet_at = interval + RETIRED_BOOT_SILENCE_MS;
        assert_eq!(
            registry.report("cw-a".to_string(), report("old", 10, 10, Some(8)), quiet_at),
            Ok(interval)
        );
        assert_eq!(registry.list()[0].boot_id.as_deref(), Some("new"));

        assert_eq!(
            registry.report("cw-a".to_string(), report("old", 11, 11, Some(9)), quiet_at),
            Ok(quiet_at)
        );
        let status = registry.list().pop().unwrap();
        assert_eq!(status.boot_id.as_deref(), Some("old"));
        assert_eq!(status.report_sequence, Some(11));
    }

    #[test]
    fn a_retired_boot_stays_hidden_while_the_newer_boot_keeps_reporting() {
        let registry = RelayStatusRegistry::default();
        let interval = RELAY_STATUS_INTERVAL.as_millis() as i64;
        let new_offset = 10_000;
        registry
            .report("cw-a".to_string(), report("old", 1, 10, Some(8)), 0)
            .unwrap();
        registry
            .report(
                "cw-a".to_string(),
                report("new", 1, 12, Some(12)),
                new_offset,
            )
            .unwrap();

        // Both processes keep reporting for five intervals, longer than
        // RETIRED_BOOT_SILENCE_MS. The old snapshots run ahead, so accepting any of them
        // would move the progress times.
        for step in 1..=5 {
            let now = step * interval;
            let sequence = 1 + step as u64;
            assert_eq!(
                registry.report(
                    "cw-a".to_string(),
                    report("old", sequence, 20 + step, Some(20 + step)),
                    now
                ),
                Ok(now - interval + new_offset)
            );
            registry
                .report(
                    "cw-a".to_string(),
                    report("new", sequence, 12, Some(12)),
                    now + new_offset,
                )
                .unwrap();
        }
        let status = registry.list().pop().unwrap();
        assert_eq!(status.boot_id.as_deref(), Some("new"));
        assert_eq!(status.report_sequence, Some(6));
        assert_eq!(status.received_at_ms, Some(5 * interval + new_offset));
        let namespace = &status.namespaces[0];
        assert_eq!(namespace.publication_progress_at_ms, Some(new_offset));
        assert_eq!(namespace.cursor_progress_at_ms, Some(new_offset));
    }

    #[test]
    fn complete_snapshot_removes_namespaces_missing_from_the_next_report() {
        let registry = RelayStatusRegistry::default();
        registry
            .report("cw-a".to_string(), report("a", 1, 10, Some(8)), 100)
            .unwrap();
        let empty = ReportRelayStatusRequest {
            boot_id: Some("a".to_string()),
            report_sequence: Some(2),
            target: Some("https://hub".to_string()),
            ..Default::default()
        };
        registry.report("cw-a".to_string(), empty, 200).unwrap();
        assert!(registry.list()[0].namespaces.is_empty());
    }
}
