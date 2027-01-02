# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import os

from huggingface_hub import HfApi
from rigging.secrets import get_secret

tok = get_secret("HF_TOKEN")
os.environ["HF_TOKEN"] = tok or ""
print("hf_token_present:", bool(tok), flush=True)
try:
    info = HfApi().whoami()
    print("whoami_ok:", bool(info), "type:", info.get("type"), "auth:", str(info.get("auth", {}))[:200], flush=True)
except Exception as error:  # noqa: BLE001
    print("whoami_error:", type(error).__name__, str(error)[:300], flush=True)
