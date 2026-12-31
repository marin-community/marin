# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Harbor's installed OpenCode agent as a RolloutEngine harness.

The agent, its provider configuration, its model limits, its command line and its failure classification are
adapted from Harbor (https://github.com/laude-institute/harbor, vendored in Marin as ``vendor/harbor`` from
marin-community/harbor@9d099696), licensed under the Apache License 2.0. The task machine replaces Harbor's
environment, the harness's ``complete`` replaces the host-authenticated model endpoint behind Harbor's relay,
and a pinned npm bundle replaces Harbor's in-image ``npm install`` for a task image that ships no OpenCode.
"""
