#!/usr/bin/env bash
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
#
# Reconcile the Loom deployment manifest against the running CoreWeave pod.
set -euo pipefail

KUBE_CONTEXT="${LOOM_KUBE_CONTEXT:?LOOM_KUBE_CONTEXT is required}"
NAMESPACE="${LOOM_NAMESPACE:?LOOM_NAMESPACE is required}"
DEPLOYMENT="${LOOM_DEPLOYMENT_NAME:-loom}"
CONTAINER="${LOOM_CONTAINER_NAME:-loom}"

kubectl --context "$KUBE_CONTEXT" -n "$NAMESPACE" \
  rollout status "deployment/${DEPLOYMENT}" --timeout=300s

kubectl --context "$KUBE_CONTEXT" -n "$NAMESPACE" \
  exec "deployment/${DEPLOYMENT}" -c "$CONTAINER" -- \
  sh /etc/loom/deployment/reconcile.sh
