# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Upload the selected Packed Snowball Arm A Doom+RLVR HF export privately to open-athena."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import HfApi, hf_hub_download
from levanter.compat.hf_generation_config import GENERATION_CONFIG_FILENAME, export_generation_config
from marin.inference.generation_config import MARIN_GENERATION_CONFIG_DEFAULTS
from rigging.log_setup import configure_logging
from rigging.secrets import require_secret
from transformers import AutoTokenizer

logger = logging.getLogger(__name__)

DEFAULT_S3_EXPORT = (
    "s3://marin-rno2a/marin/experiments/sftscale134/arm-a-rlvr/"
    "users/benfeuer/checkpoints/snowdoom-rlvr/"
    "rlvr-long-8043fe3ac45-in-749efbb9-resume-step-32/2026.11.25/exports/global_step_40/policy"
)
DEFAULT_REPO_ID = "open-athena/snowball-arm-a-doom-rlvr-step40"
LICENSE_PATH = Path(__file__).resolve().parent / "LICENSE.OpenMDW-1.1"
LICENSE_SHA256 = "2ab44b68365473c112f5092211a38f231cb23e50de68b75a13369adbd76a74df"

RESEARCH_WARNING = (
    "Research artifact. This model has not been properly tested or evaluated and is not necessarily secure. "
    "Use at your own risk in production settings."
)
RESPONSIBLE_USE = (
    "We release our tools to the public with the intent that they are used safely, ethically, and responsibly. "
    "They are meant to contribute to the public's understanding of science, and aid in its advancement. "
    "By using this Marin model, you agree to comply with all applicable law."
)

MODEL_CARD = f"""---
license: openmdw-1.1
library_name: transformers
pipeline_tag: text-generation
---

# Snowball Arm A — Dr. Doom FTPO + Multi-Domain RLVR (Step 40)

{RESEARCH_WARNING}

{RESPONSIBLE_USE}

## Overview

Selected checkpoint (**global step 40**) from the 50-step multi-domain RLVR run (`marin-community/marin-logbooks#134`
Step 5) initialized from the de-looped Packed Snowball Arm A Dr. Doom FTPO Stage 2 step-15 checkpoint.

- **Starting SFT checkpoint (Arm A):** `s3://marin-rno2a/marin/checkpoints/snowball/packed-longctx-swap-262k-16node/2026.12.19.1/hf/step-654`
- **Step 4 Dr. Doom FTPO selected checkpoint:** Stage 2 Step 15 (`math16k` exact `tail_loop` `0.59%`, `-97.1%` vs
  baseline `20.12%`; `panel32k` `5.73%`, `-77.1%` vs baseline `25.00%`)
- **Step 5 Multi-Domain RLVR (50 steps, 256 H100s on `cw-rno2a`):**
  - Tasks: `arm-a-rlvr@2026.12.22.1` (`POLARIS-53K`, `Nemotron:reasoning_gym` v11, `#13485`-fixed `Dolci Precise IF`,
    and `SWE-Smith` base-only)
  - Structure-closure sidecar: `#115` `closure_compiler` (`reasoning_span.penalty=0.0`)
  - Selection criterion: highest cumulative in-run eval score across all 12 `eval/*` tasks over all 24 evaluated
    checkpoints (Steps 2-50; ties go to later step)
  - **Step 40 selection metrics:** Cumulative sum = **7.9655** (`+1.8928` vs Step 2 `6.0727`), `eval/all` = **0.780**
    (`+9.0 pp`), length-stop rate = **10.0%**, `MATH-500` = **97.1%**, `BFCL-Parity` = **80.0%**, `HumanEval+` =
    **91.7%**, `SWE-Bench Verified` = **33.3%**, `OpenThoughts-TBLite` = **22.1%**, `IFBench` = **50.0%**, `IFEval` =
    **66.7%**.
- **Source S3 HF export:** `{DEFAULT_S3_EXPORT}`
"""


def _verify_card_and_license(card_text: str, license_bytes: bytes) -> None:
    if "license: openmdw-1.1" not in card_text:
        raise ValueError("Model card missing `license: openmdw-1.1` YAML metadata")
    if card_text.count(RESEARCH_WARNING) != 1:
        raise ValueError("Model card must contain exactly one copy of the research-artifact warning")
    if card_text.count(RESPONSIBLE_USE) != 1:
        raise ValueError("Model card must contain exactly one copy of the responsible-use paragraph")
    actual_sha = hashlib.sha256(license_bytes).hexdigest()
    if actual_sha != LICENSE_SHA256:
        raise ValueError(f"OpenMDW 1.1 LICENSE SHA-256 mismatch: {actual_sha} != {LICENSE_SHA256}")


def _ensure_generation_config(stage_dir: Path) -> None:
    gen_path = stage_dir / GENERATION_CONFIG_FILENAME
    if gen_path.exists():
        data = json.loads(gen_path.read_text(encoding="utf-8"))
        eos = data.get("eos_token_id")
        if (
            data.get("do_sample") is True
            and data.get("temperature") == 0.6
            and data.get("top_p") == 0.95
            and isinstance(eos, list)
            and len(eos) >= 1
        ):
            logger.info("Existing generation_config.json verified: %s", data)
            return
        logger.warning("Existing generation_config.json incomplete (%s); regenerating", data)
    tokenizer = AutoTokenizer.from_pretrained(str(stage_dir), trust_remote_code=False)
    gen_cfg = export_generation_config(tokenizer, MARIN_GENERATION_CONFIG_DEFAULTS)
    gen_cfg.save_pretrained(str(stage_dir))
    written = json.loads(gen_path.read_text(encoding="utf-8"))
    logger.info("Wrote generation_config.json: %s", written)


def main() -> int:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--s3-export", default=DEFAULT_S3_EXPORT)
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--card-path", default=None)
    parser.add_argument("--stage-dir", default=None)
    args = parser.parse_args()

    card_text = Path(args.card_path).read_text(encoding="utf-8") if args.card_path else MODEL_CARD
    license_bytes = LICENSE_PATH.read_bytes()
    _verify_card_and_license(card_text, license_bytes)

    token = require_secret("HF_RESTRICTED_WRITE_TOKEN")
    api = HfApi(token=token)
    api.create_repo(repo_id=args.repo_id, repo_type="model", private=True, exist_ok=True)
    info = api.model_info(repo_id=args.repo_id)
    if not info.private:
        raise RuntimeError(f"Refusing to upload to non-private repo {args.repo_id}")
    logger.info("Verified private HF repo: %s", args.repo_id)

    def _run_in_dir(stage_dir: Path) -> None:
        logger.info("Syncing %s -> %s via fsutil cp -r", args.s3_export, stage_dir)
        subprocess.run(["uv", "run", "fsutil", "cp", "-r", args.s3_export, str(stage_dir)], check=True)
        # fsutil cp -r <src>/policy <dst> may nest under <dst>/policy; flatten if needed
        nested = stage_dir / Path(args.s3_export).name
        if nested.is_dir() and (nested / "config.json").exists():
            stage_root = nested
        else:
            stage_root = stage_dir
        if not (stage_root / "config.json").exists():
            raise FileNotFoundError(f"config.json not found under {stage_root}")

        _ensure_generation_config(stage_root)
        (stage_root / "LICENSE").write_bytes(license_bytes)
        (stage_root / "README.md").write_text(card_text, encoding="utf-8")
        _verify_card_and_license(
            (stage_root / "README.md").read_text(encoding="utf-8"),
            (stage_root / "LICENSE").read_bytes(),
        )

        logger.info("Uploading %s -> %s via upload_large_folder", stage_root, args.repo_id)
        api.upload_large_folder(
            repo_id=args.repo_id,
            repo_type="model",
            folder_path=str(stage_root),
            num_workers=8,
        )

        # Post-upload verification per upload-hf-model skill
        final_info = api.model_info(repo_id=args.repo_id)
        if not final_info.private:
            raise RuntimeError(f"Uploaded repo {args.repo_id} is not private!")
        with TemporaryDirectory() as verify_dir:
            readme_dl = Path(
                hf_hub_download(repo_id=args.repo_id, filename="README.md", token=token, local_dir=verify_dir)
            )
            license_dl = Path(
                hf_hub_download(repo_id=args.repo_id, filename="LICENSE", token=token, local_dir=verify_dir)
            )
            gen_dl = Path(
                hf_hub_download(
                    repo_id=args.repo_id, filename=GENERATION_CONFIG_FILENAME, token=token, local_dir=verify_dir
                )
            )
            _verify_card_and_license(readme_dl.read_text(encoding="utf-8"), license_dl.read_bytes())
            logger.info("Verified remote generation_config.json: %s", gen_dl.read_text(encoding="utf-8").strip())

        print(f"HF_UPLOAD_COMPLETE repo_id={args.repo_id} revision={final_info.sha} private={final_info.private}")

    if args.stage_dir:
        stage_path = Path(args.stage_dir)
        stage_path.mkdir(parents=True, exist_ok=True)
        _run_in_dir(stage_path)
    else:
        with TemporaryDirectory(prefix="snowball-hf-upload-") as tmp:
            _run_in_dir(Path(tmp))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
