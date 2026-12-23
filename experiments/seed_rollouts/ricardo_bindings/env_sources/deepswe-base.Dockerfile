# deepswe-base: the shared image every repo environment of the DeepSWE-style pipeline builds FROM (#708).
# Toolchains for the pool's languages (Python, TypeScript/JavaScript, Go, Rust) plus standard CLI tools. A repo
# environment adds only its clone at a pinned commit and its dependency install (network at build time only).
FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive LANG=C.UTF-8 LC_ALL=C.UTF-8 TZ=Etc/UTC

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl wget git openssh-client rsync \
        tmux vim nano less tree file procps psmisc lsof iproute2 netcat-openbsd dnsutils \
        unzip zip xz-utils bzip2 zstd patch diffutils bc gawk jq sqlite3 ripgrep \
        build-essential make cmake pkg-config gdb libssl-dev zlib1g-dev libffi-dev \
        python3 python3-pip python3-venv python3-dev python-is-python3 \
        time xxd bsdextrautils \
    && rm -rf /var/lib/apt/lists/*

# Python: system 3.12 plus uv (other interpreters come from `uv python install` in a repo layer when a repo needs one).
RUN python3 -m pip install --no-cache-dir --break-system-packages uv pytest

# Go: the current stable release.
ENV GOPATH=/go PATH=/usr/local/go/bin:/go/bin:$PATH
RUN set -eux; v="$(curl -fsSL 'https://go.dev/VERSION?m=text' | head -n1)"; \
    curl -fsSL "https://go.dev/dl/${v}.linux-amd64.tar.gz" | tar -C /usr/local -xz; \
    ln -sf ../go/bin/go /usr/local/bin/go; ln -sf ../go/bin/gofmt /usr/local/bin/gofmt; \
    mkdir -p /go; go version

# Node: the latest LTS, with corepack (pnpm, yarn; from npm, since Node 25 no longer bundles it), bun and deno.
RUN set -eux; v="$(curl -fsSL https://nodejs.org/dist/index.json | jq -r 'first(.[] | select(.lts != false)) | .version')"; \
    curl -fsSL "https://nodejs.org/dist/${v}/node-${v}-linux-x64.tar.xz" | tar -C /usr/local --strip-components=1 -xJ; \
    npm install -g corepack bun; corepack enable; \
    curl -fsSL -o /tmp/deno.zip https://dl.deno.land/release/"$(curl -fsSL https://dl.deno.land/release-latest.txt)"/deno-x86_64-unknown-linux-gnu.zip; \
    unzip -q /tmp/deno.zip -d /usr/local/bin; rm /tmp/deno.zip; \
    node --version; npm --version; bun --version; deno --version

# Rust: stable via rustup (minimal profile plus rustfmt/clippy).
ENV RUSTUP_HOME=/usr/local/rustup CARGO_HOME=/usr/local/cargo PATH=/usr/local/cargo/bin:$PATH
RUN set -eux; curl -fsSL https://sh.rustup.rs | sh -s -- -y --no-modify-path --profile minimal --default-toolchain stable \
        --component rustfmt --component clippy; \
    for t in cargo rustc rustup rustfmt cargo-clippy; do ln -sf ../cargo/bin/$t /usr/local/bin/$t; done; \
    rustc --version

WORKDIR /app
