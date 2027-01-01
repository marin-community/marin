# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import os
import shutil

from rigging.secrets import get_secret, list_secret_names

print("secret_names:", list_secret_names(), flush=True)
print("hf_token_present:", bool(get_secret("HF_TOKEN")), flush=True)
print("git:", shutil.which("git"), "git_lfs:", shutil.which("git-lfs"), flush=True)
print("HF_HUB_DISABLE_XET:", os.environ.get("HF_HUB_DISABLE_XET"), flush=True)
