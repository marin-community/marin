#!/usr/bin/env bash
# Reconcile the small host-side shell around the Pulumi-built Loom image.
set -euo pipefail

META=http://metadata.google.internal/computeMetadata/v1
meta() { curl -fsS -H "Metadata-Flavor: Google" "${META}/$1"; }

PROJECT="$(meta project/project-id)"
LOOM_DOMAIN="$(meta instance/attributes/loom-domain)"
LOOM_IMAGE="$(meta instance/attributes/loom-image)"
DOTENV_SECRET_VERSION="$(meta instance/attributes/dotenv-secret-version)"
DOTENV_SECRET_ID="$(meta instance/attributes/dotenv-secret-id)"
LOOM_PORT="$(meta instance/attributes/loom-port)"
RUNTIME_DIR=/opt/loom
COMPOSE_FILE="${RUNTIME_DIR}/docker-compose.yml"
SESSION_SLICE="$(meta instance/attributes/loom-session-slice-name)"
DOCKER_CONFIG=/etc/docker/daemon.json
MPTCP_SYSCTL_CONFIG=/etc/sysctl.d/99-loom-mptcp.conf
HEALTH_URL="http://127.0.0.1:${LOOM_PORT}/api/health"
STARTUP_SUCCESS=/run/loom-startup-succeeded

echo "== loom startup-script: ${LOOM_DOMAIN} =="
rm -f "$STARTUP_SUCCESS"
if [[ "$LOOM_IMAGE" != *@sha256:* ]]; then
  echo "loom startup-script: Pulumi did not supply an immutable image" >&2
  exit 1
fi

install -o root -g root -m 0644 /dev/stdin "$MPTCP_SYSCTL_CONFIG" <<'EOF'
net.mptcp.enabled = 0
EOF
sysctl -p "$MPTCP_SYSCTL_CONFIG" >/dev/null

packages=()
add_apt_repository() {
  local key_url="$1"
  local key_path="$2"
  local repository="$3"
  local source_path="$4"

  install -m 0755 -d /etc/apt/keyrings
  curl -fsSL "$key_url" -o "$key_path"
  chmod a+r "$key_path"
  echo "$repository" >"$source_path"
}

if ! command -v docker >/dev/null 2>&1; then
  # shellcheck disable=SC1091
  release="$(. /etc/os-release && echo "$VERSION_CODENAME")"
  add_apt_repository \
    https://download.docker.com/linux/debian/gpg \
    /etc/apt/keyrings/docker.asc \
    "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/debian ${release} stable" \
    /etc/apt/sources.list.d/docker.list
  packages+=(docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin)
fi

if ! command -v gcloud >/dev/null 2>&1; then
  add_apt_repository \
    https://packages.cloud.google.com/apt/doc/apt-key.gpg \
    /etc/apt/keyrings/cloud.google.asc \
    "deb [signed-by=/etc/apt/keyrings/cloud.google.asc] https://packages.cloud.google.com/apt cloud-sdk main" \
    /etc/apt/sources.list.d/google-cloud-sdk.list
  packages+=(google-cloud-cli)
fi
if [ "${#packages[@]}" -gt 0 ]; then
  apt-get update
  apt-get install -y --no-install-recommends "${packages[@]}"
fi

mkdir -p /etc/docker
desired_daemon_config="$(meta instance/attributes/docker-daemon-config)"
if [ ! -f "$DOCKER_CONFIG" ] || [ "$(cat "$DOCKER_CONFIG")" != "$desired_daemon_config" ]; then
  printf '%s\n' "$desired_daemon_config" >"$DOCKER_CONFIG"
  docker_config_changed=true
else
  docker_config_changed=false
fi
systemctl enable --now docker
if [ "${docker_config_changed:-false}" = true ]; then
  systemctl restart docker
fi

install -d -m 0755 "$RUNTIME_DIR"
meta instance/attributes/loom-compose >"$COMPOSE_FILE"
meta instance/attributes/loom-caddyfile >"${RUNTIME_DIR}/Caddyfile"
meta instance/attributes/loom-session-slice >"${RUNTIME_DIR}/${SESSION_SLICE}"
install -o root -g root -m 0644 "${RUNTIME_DIR}/${SESSION_SLICE}" "/etc/systemd/system/${SESSION_SLICE}"
systemctl daemon-reload
systemctl start "$SESSION_SLICE"

# An active slice can retain device limits after systemd reloads its unit.
slice_iops="$(systemctl show --property=IOReadIOPSMax --property=IOWriteIOPSMax --value "$SESSION_SLICE")"
slice_cgroup="$(systemctl show --property=ControlGroup --value "$SESSION_SLICE")"
slice_io_max="/sys/fs/cgroup${slice_cgroup}/io.max"
if [[ -z "$slice_iops" && -n "$slice_cgroup" && -f "$slice_io_max" ]]; then
  while read -r device limits; do
    if [[ "$limits" =~ (riops|wiops)=[0-9]+ ]]; then
      printf '%s riops=max wiops=max\n' "$device" >"$slice_io_max"
    fi
  done <<<"$(cat "$slice_io_max")"
fi

ENV_FILE="${RUNTIME_DIR}/.env"
umask 077
gcloud secrets versions access "$DOTENV_SECRET_VERSION" \
  --project="$PROJECT" --secret="$DOTENV_SECRET_ID" >"$ENV_FILE"
required_config=(
  LOOM_OWNER_GITHUB
  LOOM_GITHUB_APP_ID
  LOOM_GITHUB_APP_SLUG
  LOOM_GITHUB_APP_PRIVATE_KEY
  LOOM_GITHUB_WEBHOOK_SECRET
  LOOM_GITHUB_CLIENT_ID
  LOOM_GITHUB_CLIENT_SECRET
)
for key in "${required_config[@]}"; do
  grep -Eq "^${key}=.+" "$ENV_FILE" || {
    echo "loom startup-script: secret version ${DOTENV_SECRET_VERSION} is missing ${key}" >&2
    exit 1
  }
done
sed -i -E '/^(LOOM_DOMAIN|LOOM_IMAGE|LOOM_PORT|DOCKER_GID)=/d' "$ENV_FILE"
{
  printf '\n'
  printf 'LOOM_IMAGE=%s\nLOOM_PORT=%s\nDOCKER_GID=%s\n' \
    "$LOOM_IMAGE" "$LOOM_PORT" "$(getent group docker | cut -d: -f3)"
  printf 'LOOM_DOMAIN=%s\n' "$LOOM_DOMAIN"
} >>"$ENV_FILE"
chmod 0600 "$ENV_FILE"

registry="${LOOM_IMAGE%%/*}"
gcloud auth configure-docker "$registry" --quiet
docker compose -f "$COMPOSE_FILE" pull
docker compose -f "$COMPOSE_FILE" up -d

for _ in $(seq 1 60); do
  curl -fsS "$HEALTH_URL" >/dev/null && break
  sleep 2
done
curl -fsS "$HEALTH_URL" >/dev/null

DEPLOYMENT_FILE=/run/loom-deployment.json
meta instance/attributes/loom-deployment >"$DEPLOYMENT_FILE"
docker compose -f "$COMPOSE_FILE" exec -T loom \
  curl -fsS -H 'Content-Type: application/json' \
    --data-binary @- "http://127.0.0.1:${LOOM_PORT}/api/deployment/reconcile" \
    <"$DEPLOYMENT_FILE" >/dev/null
rm -f "$DEPLOYMENT_FILE"
touch "$STARTUP_SUCCESS"
echo "== loom startup-script done =="
