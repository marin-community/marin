# TEMPORARY SHIM (user-authorized 2026-12-22) pending #13727 rollout to Marina runtime. Delete once the runtime includes these finestore symbols.  # noqa: E501
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Vendored ``finestore.rl`` modules the Marina runtime's ``finestore`` predates.

``marina.oa.dev`` builds ``rl_data_catalog`` against ``origin/main``'s ``lib/finestore``,
which has no ``finestore.rl.lifecycle``, no ``ConsumerReason``/``consumer_blockers``/
``consumer_decision_status``, an older status taxonomy without ``Drifted``/``Removed``,
pending claims, ``SourceMethod`` or ``taxonomy_tables``, and a ``LicenseBan`` without
the typed ``exception`` field the served ban registry carries. The sibling modules here
are verbatim copies of the versions in ``#13727``, so the app serves the same status page
against either finestore revision.

Only ``finestore.rl`` modules whose content differs between the two revisions are copied;
``finestore.rl.difficulty`` and ``finestore.sft`` stay on the installed package.

The whole shim goes away once the runtime's finestore carries these symbols; every
``rl_data_catalog.server`` import of a vendored module then returns to the installed
package.
"""
