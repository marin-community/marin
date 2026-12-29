FROM python:3.12.13-bookworm
RUN apt-get update \
 && apt-get install -y --no-install-recommends fpc \
 && rm -rf /var/lib/apt/lists/*
