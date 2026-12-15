# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
#
# Sourced by entrypoint.sh. Grafana's JWT login accepts only tokens that the
# Cloudflare Access team signed for the Grafana application. Both values come
# from the control-plane stack outputs. Exit on a missing or malformed value,
# because Grafana would then refuse every login without saying why.

access_team_domain="${CF_ACCESS_TEAM_DOMAIN:-}"
access_audience="${CF_ACCESS_AUDIENCE:-}"
if ! [[ "${access_team_domain}" =~ ^[a-z0-9-]+\.cloudflareaccess\.com$ ]]; then
  echo "entrypoint: CF_ACCESS_TEAM_DOMAIN must be <team>.cloudflareaccess.com, got '${access_team_domain}'" >&2
  exit 1
fi
if ! [[ "${access_audience}" =~ ^[0-9a-f]{64}$ ]]; then
  echo "entrypoint: CF_ACCESS_AUDIENCE must be the 64-hex audience of the Grafana Access application, got '${access_audience}'" >&2
  exit 1
fi
export GF_AUTH_JWT_JWK_SET_URL="https://${access_team_domain}/cdn-cgi/access/certs"
export GF_AUTH_JWT_EXPECT_CLAIMS="{\"aud\": \"${access_audience}\", \"iss\": \"https://${access_team_domain}\"}"
