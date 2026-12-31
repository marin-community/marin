# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Cleared long-context ordinality RL tasks (``marin-logbooks#195``), train and held-out eval.

``marin-community/marin-logbooks`` builds these rows over decontaminated ``#162`` documents at
commit ``48f94a37b21``. Each row pairs one generated long-context document with a question about an
ordinal position or a counted item list, the accepted answer(s), and whether case is ignored. The
released files are pinned per split by SHA-256; both carry the ``openmdw-1.1`` license recorded on
the release's build report.
"""
