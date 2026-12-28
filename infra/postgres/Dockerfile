# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
#
# Minimal PostgreSQL 16 + pgvector image for CloudNativePG (`marin-postgres`).
# Build and push for CoreWeave amd64 control-plane nodes:
#   docker build --platform linux/amd64 \
#     -t ghcr.io/marin-community/postgres-pgvector:16 \
#     -f infra/postgres/Dockerfile infra/postgres
FROM ghcr.io/cloudnative-pg/postgresql:16-minimal-bookworm

USER root
RUN apt-get update \
    && apt-get install -y --no-install-recommends postgresql-16-pgvector \
    && rm -f /etc/ssl/private/ssl-cert-snakeoil.key /etc/ssl/certs/ssl-cert-snakeoil.pem \
    && rm -rf /var/lib/apt/lists/*
USER 26
