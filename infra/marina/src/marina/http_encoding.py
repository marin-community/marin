# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Content encoding negotiation for applet responses and static assets."""

API_GZIP_MIN_BYTES = 1024


def accepts_encoding(header: str, encoding: str) -> bool:
    """Whether an HTTP Accept-Encoding value permits one named encoding."""
    qualities: dict[str, float] = {}
    encoding = encoding.lower()
    for item in header.split(","):
        name, *parameters = item.split(";")
        name = name.strip().lower()
        if name not in {encoding, "*"}:
            continue
        quality = next((value for value in parameters if value.strip().lower().startswith("q=")), "q=1")
        try:
            qualities[name] = float(quality.split("=", 1)[1])
        except ValueError:
            qualities[name] = 0
    return qualities.get(encoding, qualities.get("*", 0)) > 0
