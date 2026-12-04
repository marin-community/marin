# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Preserve a checked upstream dataset grant in new private publication cards."""

import hashlib
import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from urllib.parse import quote, urlsplit

import yaml
from finestore.rl.licenses import (
    LicenseEvidence,
    LicenseReceipt,
    LicenseSourcePin,
    LicenseVerdict,
    check_license,
    license_verdict,
    require_license,
)
from huggingface_hub import DatasetCard, HfApi, hf_hub_download
from huggingface_hub.hf_api import RepoFile

from experiments.post_training.task_curation.license_binding import (
    LICENSE_RECEIPT_INDEX,
    read_license_receipts,
)
from experiments.post_training.task_curation.license_resolution import (
    LICENSE_FILENAME,
    MAX_EVIDENCE_BYTES,
    LicenseTarget,
    _fetch,
    resolve_license,
)
from infra.marina.apps.rl_data_catalog.server.licensing import require_unbanned, source_license_ban

NOTICE_FILENAME = re.compile(r"^(?:notice|attribution|copyright)(?:[._-].*)?$", re.IGNORECASE)
LICENSE_FIELDS = ("license", "license_name", "license_link")
# The identifiers the Hub's dataset-card schema accepts in the ``license``
# field (https://huggingface.co/docs/hub/repositories-licenses). An identifier
# outside this taxonomy becomes "other" in the card metadata — the hub rejects
# unknown ids outright (the OpenSWE taskspec publication's bsd-2-clause-patent
# evidence) — while the checked receipt and the card body keep the exact set.
HUB_LICENSE_IDS = frozenset(
    {
        "afl-3.0",
        "agpl-3.0",
        "apache-2.0",
        "apple-amlr",
        "apple-ascl",
        "artistic-2.0",
        "bigcode-openrail-m",
        "bigscience-bloom-rail-1.0",
        "bigscience-openrail-m",
        "bsd",
        "bsd-2-clause",
        "bsd-3-clause",
        "bsd-3-clause-clear",
        "bsl-1.0",
        "c-uda",
        "cc",
        "cc-by-2.0",
        "cc-by-2.5",
        "cc-by-3.0",
        "cc-by-4.0",
        "cc-by-nc-2.0",
        "cc-by-nc-3.0",
        "cc-by-nc-4.0",
        "cc-by-nc-nd-3.0",
        "cc-by-nc-nd-4.0",
        "cc-by-nc-sa-2.0",
        "cc-by-nc-sa-3.0",
        "cc-by-nc-sa-4.0",
        "cc-by-nd-4.0",
        "cc-by-sa-3.0",
        "cc-by-sa-4.0",
        "cc0-1.0",
        "cdla-permissive-1.0",
        "cdla-permissive-2.0",
        "cdla-sharing-1.0",
        "creativeml-openrail-m",
        "deepfloyd-if-license",
        "ecl-2.0",
        "epl-1.0",
        "epl-2.0",
        "etalab-2.0",
        "eupl-1.1",
        "eupl-1.2",
        "fair-noncommercial-research-license",
        "gemma",
        "gfdl",
        "gpl",
        "gpl-2.0",
        "gpl-3.0",
        "grok2-community",
        "h-research",
        "intel-research",
        "isc",
        "lgpl",
        "lgpl-2.1",
        "lgpl-3.0",
        "lgpl-lr",
        "llama2",
        "llama3",
        "llama3.1",
        "llama3.2",
        "llama3.3",
        "llama4",
        "lppl-1.3c",
        "mit",
        "mpl-2.0",
        "ms-pl",
        "ncsa",
        "odbl",
        "odc-by",
        "ofl-1.1",
        "openmdw-1.0",
        "openmdw-1.1",
        "openrail",
        "osl-3.0",
        "other",
        "pddl",
        "postgresql",
        "unknown",
        "unlicense",
        "wtfpl",
        "zlib",
    }
)


def hub_license_card_value(identifiers: list[str]) -> str | list[str]:
    """The card's ``license`` value for a checked identifier set.

    Recognized Hub identifiers ride verbatim; anything outside the Hub's
    taxonomy becomes ``other`` (the repo carries the upstream LICENSE notice
    file, which is the hub's requirement for that spelling). The checked
    receipt keeps the exact identifiers; only the card summary maps.
    """
    known = sorted(identifier for identifier in identifiers if identifier in HUB_LICENSE_IDS)
    if not known:
        return "other"
    if len(known) != len(identifiers) and "other" not in known:
        known.append("other")
    return known[0] if len(known) == 1 else known


@dataclass(frozen=True)
class LicensePublication:
    metadata: dict
    notice_files: tuple[Path, ...]
    attribution: str
    license_table: tuple[dict[str, str], ...] = ()


@dataclass(frozen=True)
class PreparedPrivateDataset:
    source_id: str
    repo: str
    use: str
    folder: Path
    file_hashes: dict[str, str]
    lineage: dict | None = None
    license_source: dict | None = None


@dataclass(frozen=True)
class PublishedPrivateDataset:
    revision: str
    license_check: dict


def prepare_private_dataset(
    source_id: str,
    repo: str,
    folder: Path,
    files: tuple[str, ...],
    license_receipt: LicenseReceipt,
    *,
    use: str,
    lineage: dict | None = None,
    license_source: dict | None = None,
) -> PreparedPrivateDataset:
    """Validate the input grant and freeze upload bytes without repository writes."""
    require_publication_license(license_receipt, source_id, license_receipt.dataset_id, use)
    check_publication(source_id, license_receipt.dataset_id, license_receipt.revision, use, lineage=lineage)
    if "README.md" not in files or len(files) != len(set(files)):
        raise ValueError("Private publication needs one card and a unique file inventory")
    if any(Path(name).name != name for name in files):
        raise ValueError("Private publication files must be immediate children of the upload folder")
    hashes = {}
    for name in files:
        with (folder / name).open("rb") as stream:
            hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return PreparedPrivateDataset(source_id, repo, use, folder, hashes, lineage, license_source)


def publish_private_dataset(
    prepared: PreparedPrivateDataset, *, expected_parent: str | None = None
) -> PublishedPrivateDataset:
    """Write a prepared private dataset and check every uploaded byte and its grant."""
    for name, digest in prepared.file_hashes.items():
        with (prepared.folder / name).open("rb") as stream:
            observed = hashlib.file_digest(stream, "sha256").hexdigest()
        if observed != digest:
            raise ValueError(f"Prepared private publication changed before creation: {name}")
    api = HfApi()
    try:
        api.create_repo(repo_id=prepared.repo, repo_type="dataset", private=True, exist_ok=False)
    except Exception as error:
        # A prior attempt of this same frozen campaign may have created the repo before
        # its gate stopped; reuse it only when its inventory is exactly this publication's.
        existing = {
            entry.path
            for entry in api.list_repo_tree(prepared.repo, repo_type="dataset", recursive=True)
            if getattr(entry, "path", None)
        }
        # The Hub creates .gitattributes on repo creation; platform boilerplate is not
        # publication content, and a create-only attempt (the first upload died) leaves
        # the repo empty — both adopt. Anything outside this publication fails the reuse.
        existing.discard(".gitattributes")
        expected = set(prepared.file_hashes)
        if existing - expected:
            raise ValueError(f"Private publication repo already exists with other content: {prepared.repo}") from error
        existing_private = api.repo_info(prepared.repo, repo_type="dataset")
        if not existing_private.private:
            raise ValueError("Private publication destination is not private") from error
        if "README.md" in existing and prepared.license_source is not None:
            # A different population must never overwrite this repo's card: the reused
            # destination may only carry this publication's declared licence pin.
            existing_card = Path(
                hf_hub_download(prepared.repo, "README.md", repo_type="dataset", revision=existing_private.sha)
            ).read_bytes()
            declared = DatasetCard(existing_card.decode()).data.to_dict().get("license_source")
            if declared is not None and (
                declared.get("dataset_id"),
                declared.get("revision"),
            ) != (prepared.license_source["dataset_id"], prepared.license_source["revision"]):
                raise ValueError(
                    f"Private publication repo declares another licence source: {prepared.repo}; "
                    f"use a new version name for this population"
                ) from error
        logging.info("PUBLICATION_REPO_REUSED repo=%s files=%d", prepared.repo, len(existing))
    initial = api.repo_info(prepared.repo, repo_type="dataset")
    if not initial.private:
        raise ValueError("Private publication destination is not private")
    if expected_parent is not None and initial.sha != expected_parent:
        raise ValueError(f"Publication parent changed: expected {expected_parent}, observed {initial.sha}")
    commit = api.upload_folder(
        repo_id=prepared.repo,
        repo_type="dataset",
        folder_path=prepared.folder,
        allow_patterns=list(prepared.file_hashes),
        parent_commit=initial.sha,
        commit_message="Publish verified private dataset",
    )
    if not api.repo_info(prepared.repo, repo_type="dataset", revision=commit.oid).private:
        raise ValueError("Uploaded publication is not private")
    for name, digest in prepared.file_hashes.items():
        local = hf_hub_download(prepared.repo, name, repo_type="dataset", revision=commit.oid)
        with Path(local).open("rb") as stream:
            observed = hashlib.file_digest(stream, "sha256").hexdigest()
        if observed != digest:
            raise ValueError(f"Private publication readback changed: {name}")
    gate = check_publication(prepared.source_id, prepared.repo, commit.oid, prepared.use, lineage=prepared.lineage)
    return PublishedPrivateDataset(commit.oid, gate)


@dataclass(frozen=True)
class PublishedLicensedPopulation:
    """A published revision carrying its source's ingest-time licence record."""

    source_id: str
    repo: str
    revision: str
    ingest_record: tuple[str, str]
    license_source: dict
    license_check: dict
    file_hashes: dict[str, str]


def publish_licensed_population(
    source_id: str,
    repo: str,
    folder: Path,
    files: tuple[str, ...],
    *,
    body: str,
    pretty_name: str,
    use: str,
    lineage: dict | None = None,
    index_path: Path = LICENSE_RECEIPT_INDEX,
    expected_parent: str | None = None,
) -> PublishedLicensedPopulation:
    """Publish a revision of an ingested source; its ingest licence record governs.

    A licence is ingest-time provenance (user ruling 2026-11-27): the publication looks
    the licence up by source_id, the card's ``license_source`` declares the ingest
    record's upstream provenance (its permissive licence set, for a source repaired at
    ingest), the upload is byte-frozen, read back and private, and the new pin passes
    the publication gate on the record — no per-pin re-resolution, no per-revision
    receipt, and nothing is written to the receipts registry. A source without a record
    refuses: it is licensed once, at ingest, before any revision publishes.
    """
    ingest = read_license_receipts(index_path).get(source_id)
    if ingest is None:
        raise ValueError(
            f"{source_id}: no ingest licence record; a source is licensed once at ingest — "
            "register its receipt before publishing any revision"
        )
    publication = prepare_license_publication(ingest, folder, use=use, lineage=lineage)
    license_source = publication.metadata["license_source"]
    (folder / "README.md").write_text(licensed_dataset_card(body, publication, pretty_name=pretty_name))
    upload_files = tuple(dict.fromkeys((*files, "README.md", *(notice.name for notice in publication.notice_files))))
    prepared = prepare_private_dataset(
        source_id,
        repo,
        folder,
        upload_files,
        ingest,
        use=use,
        lineage=lineage,
        license_source=license_source,
    )
    published = publish_private_dataset(prepared, expected_parent=expected_parent)
    return PublishedLicensedPopulation(
        source_id=source_id,
        repo=repo,
        revision=published.revision,
        ingest_record=(ingest.dataset_id, ingest.revision),
        license_source=license_source,
        license_check=published.license_check,
        file_hashes=prepared.file_hashes,
    )


def _package_wheel_url(receipt: LicenseReceipt, evidence: LicenseEvidence) -> tuple[str, bytes]:
    """Locate the checked wheel's release URL inside the pinned package metadata."""
    content = _fetch(evidence.url)
    if hashlib.sha256(content).hexdigest() != evidence.sha256:
        raise ValueError(f"Checked package metadata changed since its license check: {evidence.url}")
    document = json.loads(content)
    release = next(
        (
            item
            for item in document["urls"]
            if item["filename"] == receipt.dataset_id and item["digests"]["sha256"] == receipt.revision
        ),
        None,
    )
    if release is None:
        raise ValueError(f"Package metadata does not bind the checked wheel: {receipt.dataset_id}")
    url = release["url"]
    parts = urlsplit(url)
    if parts.hostname != "files.pythonhosted.org" or not parts.path.endswith(".whl"):
        raise ValueError(f"Checked package release is not a pythonhosted wheel: {url}")
    return url, content


def _prepare_package_publication(receipt: LicenseReceipt, evidence: LicenseEvidence, output: Path) -> LicensePublication:
    """Carry a checked package grant into the release card without reinterpreting it.

    A package grant's checked evidence is the pinned PyPI metadata document bound to the
    wheel SHA-256. The release card declares the same package pin, so the new pin's
    exact check resolves the identical grant; the checked document is preserved beside
    the card.
    """
    identifiers = sorted(set(evidence.license_ids) - {"missing"})
    if license_verdict(tuple(identifiers)) is not LicenseVerdict.ALLOWED:
        raise ValueError("Checked package grant supplies no publishable permissive license identifier")
    wheel_url, content = _package_wheel_url(receipt, evidence)
    # HF's card schema accepts its own lowercase identifier spellings.
    identifiers = [identifier.lower() for identifier in identifiers]
    metadata = {
        "license": hub_license_card_value(identifiers),
        "license_source": {"dataset_id": receipt.dataset_id, "revision": receipt.revision, "url": wheel_url},
        "license_evidence_urls": [evidence.url],
        "license_input": {"dataset_id": receipt.dataset_id, "revision": receipt.revision},
    }
    output.mkdir(parents=True, exist_ok=True)
    destination = output / "UPSTREAM_PACKAGE_METADATA.json"
    destination.write_bytes(content)
    provenance = [{"filename": destination.name, "source_url": evidence.url, "sha256": evidence.sha256}]
    record = output / "publication-provenance.json"
    record.write_text(
        json.dumps({"metadata": metadata, "documents": provenance, "receipt": receipt.model_dump(mode="json")}, indent=2)
        + "\n"
    )
    attribution = (
        f"License source: [{receipt.dataset_id}@{receipt.revision}]({wheel_url}). "
        "The checked package metadata is preserved in the accompanying upstream file.\n"
    )
    return LicensePublication(metadata, (destination, record), attribution)


def _prepare_non_huggingface_publication(
    receipt: LicenseReceipt, source: LicenseSourcePin, output: Path
) -> LicensePublication:
    """Carry a checked non-Hugging Face upstream grant into the release card.

    A ruled non-HF upstream (for example the Stack Exchange Creative Commons Data
    Dump statement at archive.org) pins its grant with the declaration's checked
    evidence document — the receipt item whose url and sha256 the declaration
    names. The declaration's bytes are the at-check-time pin; the live page can
    drift, so publication never re-fetches it. Exactly one checked item must name
    that document, its grant must be publishable, and the provenance records the
    receipt verbatim beside the card.
    """
    pinned = [item for item in receipt.evidence if item.url == source.declaration.url]
    if len(pinned) != 1:
        raise ValueError(
            "Non-Hugging Face resolved source must name exactly one checked evidence document: "
            f"{source.declaration.url}"
        )
    if pinned[0].sha256 != source.declaration.sha256:
        raise ValueError("Non-Hugging Face resolved source declaration differs from its checked evidence")
    identifiers = sorted(set(pinned[0].license_ids) - {"missing"})
    if license_verdict(tuple(identifiers)) is not LicenseVerdict.ALLOWED:
        raise ValueError("Checked non-Hugging Face upstream grant supplies no publishable permissive license identifier")
    # HF's card schema accepts its own lowercase identifier spellings.
    identifiers = [identifier.lower() for identifier in identifiers]
    metadata = {
        "license": hub_license_card_value(identifiers),
        "license_source": {
            "dataset_id": source.dataset_id,
            "revision": source.revision,
            "url": source.url,
        },
        "license_evidence_urls": [pinned[0].url],
        "license_input": {"dataset_id": receipt.dataset_id, "revision": receipt.revision},
    }
    output.mkdir(parents=True, exist_ok=True)
    record = output / "publication-provenance.json"
    record.write_text(
        json.dumps(
            {
                "metadata": metadata,
                "documents": [pinned[0].model_dump(mode="json")],
                "receipt": receipt.model_dump(mode="json"),
            },
            indent=2,
        )
        + "\n"
    )
    return LicensePublication(metadata, (record,), _non_huggingface_attribution(source, pinned[0], receipt))


def _non_huggingface_attribution(source: LicenseSourcePin, evidence: LicenseEvidence, receipt: LicenseReceipt) -> str:
    """The card's attribution line for a ruled non-HF upstream pin."""
    return (
        f"License source: [{source.dataset_id}@{source.revision}]({source.url}). "
        f"The checked grant is pinned by evidence {evidence.sha256} "
        f"({evidence.url}); the full license receipt is preserved in publication-provenance.json.\n"
    )


def require_publication_license(
    receipt: LicenseReceipt | None, source_id: str, dataset_id: str | None, use: str
) -> None:
    """Check current source and upstream registry bans, then the source's licence record.

    The record is the source's ingest-time licence (ruling 2026-11-27); the dataset id
    feeds the registry ban lookup, and the record's own verdict governs.
    """
    require_unbanned(source_id, dataset_id, receipt, use)
    require_license(receipt, source_id, use, ban=None)


def lineage_folder_identifiers(record: dict, *, use: str) -> tuple[str, ...]:
    """Read a folder's identifiers from typed evidence under the shared policy."""
    receipt = LicenseReceipt.model_validate(record)
    require_publication_license(receipt, receipt.source_id, receipt.dataset_id, use)
    return receipt.license_ids


def lineage_folder_identifier(record: dict, *, use: str = "train") -> str:
    """Read the single grant required by older folder-publication callers."""
    identifiers = lineage_folder_identifiers(record, use=use)
    if len(identifiers) != 1:
        raise ValueError("Single-grant publication requires one license identifier")
    return identifiers[0]


@dataclass(frozen=True)
class FolderLicenseAttribution:
    identifiers: tuple[str, ...]
    evidence_urls: tuple[str, ...]
    rows: tuple[dict, ...]


def folder_license_attribution(lineage: dict, folders: list[str] | None, *, use: str) -> FolderLicenseAttribution:
    included = folders if folders is not None else sorted(lineage)
    if not included:
        raise ValueError("Folder-lineage publication includes no folders")
    rows, identifiers, evidence_urls = [], set(), set()
    for folder in included:
        record = lineage.get(folder)
        if record is None or record.get("source_id") != folder:
            raise ValueError(f"Folder license receipt is missing or names another source: {folder}")
        accepted = lineage_folder_identifiers(record, use=use)
        identifiers.update(identifier.lower() for identifier in accepted)
        rows.append(
            {
                "folder": folder,
                "upstream": f"{record.get('dataset_id')}@{record.get('revision')}",
                "identifier": accepted[0] if len(accepted) == 1 else list(accepted),
                "receipt_sha256": hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest(),
            }
        )
        evidence_urls.update(
            url for decision in record.get("decisions", []) for url in decision.get("evidence_urls", [])
        )
        evidence_urls.update(
            item["url"] for item in record["evidence"] if item["url"].startswith("https://huggingface.co/")
        )
    return FolderLicenseAttribution(tuple(sorted(identifiers)), tuple(sorted(evidence_urls)), tuple(rows))


def prepare_license_publication(
    receipt: LicenseReceipt, output: Path, *, use: str, lineage: dict | None = None, folders: list[str] | None = None
) -> LicensePublication:
    """Archive the pinned grant and notices after validating the exact input receipt.

    Upstreams resolve three ways: a Hugging Face dataset (the receipt's checked
    evidence under its ``resolve/{revision}/`` prefix), a PyPI package (a pinned
    metadata document), or a ruled non-Hugging Face source (the declaration's
    single checked evidence document, never re-fetched). Folder lineage is
    publication provenance, never a grant.
    """
    require_publication_license(receipt, receipt.source_id, receipt.dataset_id, use)
    package_evidence = [
        item
        for item in receipt.evidence
        if item.kind == "package_metadata" and urlsplit(item.url).hostname == "pypi.org"
    ]
    if receipt.resolved_source is None and package_evidence:
        if len(package_evidence) != 1:
            raise ValueError("Package grants require exactly one checked package metadata document")
        return _prepare_package_publication(receipt, package_evidence[0], output)
    if receipt.resolved_source is not None and urlsplit(receipt.resolved_source.url).hostname != "huggingface.co":
        return _prepare_non_huggingface_publication(receipt, receipt.resolved_source, output)
    source = receipt.resolved_source
    dataset_id = source.dataset_id if source is not None else receipt.dataset_id
    revision = source.revision if source is not None else receipt.revision
    url = source.url if source is not None else f"https://huggingface.co/datasets/{dataset_id}/tree/{revision}"
    prefix = f"https://huggingface.co/datasets/{dataset_id}/resolve/{revision}/"
    source_evidence = [
        item for item in receipt.evidence if item.url.startswith(prefix) and item.kind != "task_license_file"
    ]
    evidence_urls = {item.url for item in source_evidence}
    if not source_evidence:
        raise ValueError("Publication has no checked evidence for its upstream license source")
    output.mkdir(parents=True, exist_ok=True)
    metadata, notices, provenance = {}, [], []
    # Folder-lineage upstreams keep their license documents in per-dataset subfolders
    # (e.g. endless_v2/README.md), so the listing must be recursive and the preserved
    # destinations must not collide across folders.
    for entry in HfApi().list_repo_tree(dataset_id, repo_type="dataset", revision=revision, recursive=True):
        if not isinstance(entry, RepoFile):
            continue
        filename = entry.path
        basename = PurePosixPath(filename).name
        if (
            basename != "README.md"
            and not LICENSE_FILENAME.fullmatch(basename)
            and not NOTICE_FILENAME.fullmatch(basename)
        ):
            continue
        if entry.size > MAX_EVIDENCE_BYTES:
            raise ValueError(f"Upstream license metadata exceeds the bounded read: {filename}")
        downloaded = Path(hf_hub_download(dataset_id, filename, repo_type="dataset", revision=revision))
        content = downloaded.read_bytes()
        digest = hashlib.sha256(content).hexdigest()
        evidence_url = prefix + quote(filename, safe="/")
        if any(item.sha256 != digest for item in source_evidence if item.url == evidence_url):
            raise ValueError(f"Upstream license metadata differs from its checked receipt: {filename}")
        if "/" in filename:
            # Subfolder license documents keep their folder identity in the name.
            destination = output / ("UPSTREAM_" + filename.replace("/", "_"))
        else:
            destination = output / ("UPSTREAM_README.md" if filename == "README.md" else filename)
        if destination.exists() and destination.read_bytes() != content:
            raise ValueError(f"Publication notice destination already contains different bytes: {destination}")
        destination.write_bytes(content)
        notices.append(destination)
        provenance.append({"filename": destination.name, "source_url": evidence_url, "sha256": digest})
        if filename == "README.md":
            card = DatasetCard(content.decode()).data.to_dict()
            metadata.update({field: card[field] for field in LICENSE_FIELDS if field in card})
    observed = {item["source_url"] for item in provenance}
    if evidence_urls - observed:
        raise ValueError("Publication did not preserve every checked upstream license document")
    if lineage is not None:
        folders_checked = folder_license_attribution(lineage, folders, use=use)
        identifiers = list(folders_checked.identifiers)
        metadata["license"] = hub_license_card_value(identifiers) if len(identifiers) == 1 else "other"
        metadata["license_evidence_urls"] = list(folders_checked.evidence_urls)
        license_table = folders_checked.rows
    else:
        identifiers = sorted(
            {
                identifier.lower()
                for item in source_evidence
                if license_verdict(tuple(item.license_ids)) is LicenseVerdict.ALLOWED
                for identifier in item.license_ids
            }
            - {"missing"}
        )
        if not identifiers:
            raise ValueError("Publication has no checked permissive license evidence for its resolved source")
        metadata["license"] = hub_license_card_value(identifiers)
        metadata["license_evidence_urls"] = sorted(
            {
                item.url
                for item in source_evidence
                if item.license_ids and license_verdict(tuple(item.license_ids)) is LicenseVerdict.ALLOWED
            }
        )
        license_table = ()
    # HF's card schema accepts its own lowercase identifier spellings.
    if isinstance(metadata.get("license"), str):
        metadata["license"] = metadata["license"].lower()
    elif isinstance(metadata.get("license"), list):
        metadata["license"] = [str(item).lower() for item in metadata["license"]]
    metadata["license_source"] = {"dataset_id": dataset_id, "revision": revision, "url": url}
    if not metadata.get("license_evidence_urls"):
        raise ValueError("Publication must retain pinned evidence URLs for its dataset grant")
    metadata["license_input"] = {"dataset_id": receipt.dataset_id, "revision": receipt.revision}
    record = output / "publication-provenance.json"
    record.write_text(
        json.dumps({"metadata": metadata, "documents": provenance, "receipt": receipt.model_dump(mode="json")}, indent=2)
        + "\n"
    )
    notices.append(record)
    attribution = (
        f"License source: [{dataset_id}@{revision}]({url}). "
        "Original notices and attribution are preserved in the accompanying upstream files.\n"
    )
    return LicensePublication(metadata, tuple(notices), attribution, tuple(license_table))


def licensed_dataset_card(body: str, publication: LicensePublication, *, pretty_name: str) -> str:
    metadata = {"pretty_name": pretty_name, **publication.metadata}
    return (
        "---\n"
        + yaml.safe_dump(metadata, sort_keys=False)
        + "---\n\n"
        + body.rstrip()
        + "\n\n"
        + publication.attribution
    )


def check_publication(source_id: str, dataset_id: str, revision: str, use: str, *, lineage: dict | None = None) -> dict:
    """Check the ingest record, or a new source's pinned evidence, under shared policy.

    Folder lineage is publication provenance and cannot override a failed check.
    """
    ingest = read_license_receipts(LICENSE_RECEIPT_INDEX).get(source_id)
    receipt = ingest
    if receipt is None:
        target = LicenseTarget(
            source_id, dataset_id, revision, f"https://huggingface.co/datasets/{dataset_id}/tree/{revision}"
        )
        receipt = resolve_license(target)
    require_publication_license(receipt, source_id, dataset_id, use)
    result = check_license(receipt, source_license_ban(source_id, dataset_id, receipt, use))
    evidence = {**result.model_dump(mode="json"), "receipt": receipt.model_dump(mode="json")}
    if ingest is not None:
        evidence["ingest_record"] = {"dataset_id": ingest.dataset_id, "revision": ingest.revision}
    if lineage is not None:
        evidence["lineage_sha256"] = hashlib.sha256(json.dumps(lineage, sort_keys=True).encode()).hexdigest()
    return evidence
