FROM python:3.12.13-bookworm
RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential ca-certificates curl \
 && rm -rf /var/lib/apt/lists/*
ENV RUSTUP_HOME=/root/.rustup CARGO_HOME=/root/.cargo
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs -o /tmp/rustup-init.sh \
 && sh /tmp/rustup-init.sh -y --no-modify-path --profile minimal --default-toolchain 1.84.0 \
 && rm /tmp/rustup-init.sh
ENV PATH=/root/.cargo/bin:${PATH}
RUN rustup toolchain install 1.71.0 1.72.0 1.73.0 1.74.0 1.75.0 1.76.0 1.77.0 1.78.0 1.79.0 1.80.0 1.81.0 1.82.0 1.83.0 1.84.0 --profile minimal --no-self-update
RUN set -eux; \
    for toolchain in /root/.rustup/toolchains/*/; do \
        rm -f "${toolchain}bin/rustdoc" "${toolchain}bin/cargo" "${toolchain}bin/rustfmt" "${toolchain}bin/rust-gdb"; \
    done
RUN rm -rf /root/.rustup/downloads /root/.rustup/tmp /root/.cargo/registry /root/.cargo/git
RUN chmod -R 0777 /root/.rustup
RUN du -sh /root/.rustup
