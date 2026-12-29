# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Write the registration requests for declared SFT sources that have no receipt yet.

A registration request names the source's registry key, identity, repository and
revision, plus the shared tokenizer and chat-template pins the audit reads. The
repository and revision come from the source's own download step, so a request
cannot name a pin the pipeline no longer ingests, and the identity is derived from
the registry key rather than typed per source. The pins are read from a completed
registration's receipt, which is the only place they are pinned.

Run beside the source bucket; ``--out-prefix`` receives one request per source.
"""

import argparse
import json
import re

from finestore.sft import SftPreparationReceipt
from marin.datakit.sft_sources import all_sft_registrations, all_sft_sources
from rigging.filesystem.storage_path import StoragePath, prefix_join

from experiments.datakit.register_sft import SftRegistrationRequest, registration_plan_from_receipt

REQUEST_PREFIX = "SFT-REQUEST "
DEFAULT_OUT = "s3://marin-us-east-02a/marin/scratch/atlas-manager/sft-251-backfill/20261229/requests"


def request_slug(registry_source: str) -> str:
    """The file name one source's request uses."""
    return re.sub(r"[^a-z0-9]+", "-", registry_source.lower()).strip("-")


def registration_request(registry_source: str, template: SftRegistrationRequest) -> SftRegistrationRequest:
    """The request one declared source registers under, reusing the shared tokenizer and template pins."""
    registrations = all_sft_registrations()
    if registry_source in registrations:
        raise ValueError(f"A registered source needs no new request: {registry_source}")
    source = all_sft_sources()[registry_source]
    plan = template.model_copy(
        update={
            "registry_source": registry_source,
            "source_id": f"Datakit:{registry_source}",
            "repository": source.chat_normalized.hash_attrs.get("hf_dataset_id", ""),
            "revision": source.chat_normalized.hash_attrs.get("revision", ""),
        }
    )
    return plan


def pins_from_receipt(receipt_uri: str) -> SftRegistrationRequest:
    """The tokenizer and chat-template pins a completed registration recorded."""
    receipt = SftPreparationReceipt.model_validate_json(StoragePath(receipt_uri).read_bytes())
    plan = registration_plan_from_receipt(receipt)
    return SftRegistrationRequest(
        registry_source=receipt.registry_source,
        source_id=receipt.input.source_id,
        variant_id=receipt.input.variant_id,
        repository=receipt.input.repository,
        revision=receipt.input.revision,
        task_specs_sha256=receipt.input.task_specs_sha256,
        tokenizer=plan.tokenizer,
        chat_template=plan.chat_template,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", nargs="+", required=True, help="Registry sources to emit requests for.")
    parser.add_argument(
        "--pins-from",
        required=True,
        help="Receipt URI of a completed registration whose tokenizer/template pins travel.",
    )
    parser.add_argument("--out-prefix", default=DEFAULT_OUT)
    parser.add_argument("--variant-id", default=None, help="Variant id for every request; defaults to the pin's prefix.")
    args = parser.parse_args(argv)

    template = pins_from_receipt(args.pins_from)
    requests = []
    for name in args.sources:
        request = registration_request(name, template)
        if args.variant_id is not None:
            request = request.model_copy(update={"variant_id": args.variant_id})
        else:
            request = request.model_copy(update={"variant_id": request.revision[:12]})
        if not request.repository or not request.revision:
            raise ValueError(f"Source declares no single pinned repository: {name}")
        destination = StoragePath(prefix_join(args.out_prefix, f"{request_slug(name)}.json"))
        destination.parent.mkdirs()
        destination.write_text(request.model_dump_json(indent=2) + "\n")
        print(REQUEST_PREFIX + json.dumps(request.model_dump(mode="json"), sort_keys=True), flush=True)
        requests.append({"registry_source": name, "uri": str(destination)})
    print(REQUEST_PREFIX + json.dumps({"requests": requests}, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
