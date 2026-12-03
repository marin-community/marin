# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Pin campaign candidates to Atlas releases and publish their regional training pools."""

import csv
import hashlib
import json
import logging
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import get_hf_file_metadata, hf_hub_download, hf_hub_url
from iris.cluster.client.job_info import get_job_info
from marin.rl.curriculum import (
    PoolRow,
    SourcePin,
    validation_payload,
)
from rigging.filesystem.storage_path import StoragePath
from rigging.secrets import require_secret
from taskcompendium.identity import canonical_sha256
from taskcompendium.models import TaskSpec

from experiments.post_training.long_loop.exp3_data import PreparedPools
from experiments.post_training.long_loop.rl_terminal_evaluation import native_command
from experiments.post_training.task_curation.curriculum import (
    ServedCatalogSource,
    curriculum_entries,
    served_catalog_sources,
    weighted_curriculum,
)
from experiments.post_training.task_curation.lowered_envelope import LOWERED_TASK_SPEC_COLUMN, LoweredSpec

CAMPAIGN = Path(__file__).with_name("campaign")
SEED = 20261020
VALIDATION_SIZE = 0
CATALOG_LOAD_ID = "54405be9b4db4c2d9828549469abe759"
POOL_BATCH_SIZE = 64
RETAINED_SCHEMA = pa.schema(
    [
        pa.field("id", pa.string()),
        pa.field("path", pa.string()),
        pa.field("task_spec", pa.string()),
        pa.field("task_sha256", pa.string()),
        pa.field("runtime", pa.string()),
    ]
)
"""The retained-row schema every campaign cohort is verified and lowered through."""
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CampaignMix:
    id: str
    sources: dict[str, dict]
    candidates_sha256: str
    catalog_sha256: str

    @property
    def catalog_divergence(self) -> dict[str, dict]:
        return {
            label: {"status": pin["catalog_status"], "repo": pin["repo"], "revision": pin["revision"]}
            for label, pin in self.sources.items()
            if pin["catalog_status"] != "Available"
        }

    @property
    def weights(self) -> dict[str, float]:
        return {source: 1 / len(self.sources) for source in self.sources}

    @property
    def curriculum_catalog(self) -> dict[str, ServedCatalogSource]:
        return {
            label: ServedCatalogSource(
                pin["name"], pin["version"], SourcePin(pin["repo"], pin["revision"], pin["url"]), pin["recipe"]
            )
            for label, pin in self.sources.items()
        }


def load_mix(mix_id: str, directory: Path = CAMPAIGN) -> CampaignMix:
    """Resolve the exact candidate pins under the campaign's recorded admission policy."""
    generation, separator, identifier = mix_id.partition("-")
    if generation not in {"v2", "v3"} or not separator:
        raise ValueError("mix-id must start with v2- or v3-")
    pins_path = directory / "source_pins.json"
    catalog = json.loads(pins_path.read_text())
    if catalog["catalog_load"]["load_id"] != CATALOG_LOAD_ID:
        raise ValueError("Campaign requires the explicitly selected R40 served catalog load")
    candidates = directory / f"mix_candidates_{generation}.csv"
    content = candidates.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    if digest != catalog["candidate_sha256"][generation]:
        raise ValueError("Candidate CSV changed; publish a fresh catalog binding first")
    with candidates.open(newline="") as stream:
        matches = [
            row for row in csv.DictReader(stream) if row["mix_id"] == (identifier if generation == "v2" else mix_id)
        ]
    if len(matches) != 1:
        raise ValueError(f"Expected one candidate for {mix_id}, found {len(matches)}")
    row = matches[0]
    names = row["sources"].split(";")
    if len(names) != len(set(names)) or len(names) != int(row["k"]):
        raise ValueError("Candidate sources repeat or disagree with k")
    available = served_catalog_sources(
        {**catalog, "sources": {name: catalog["sources"][name] for name in names if name in catalog["sources"]}},
        admitted_statuses=tuple(catalog.get("admission_policy", {}).get("admitted_statuses", ["Available"])),
    )
    pending = {
        name: catalog["sources"].get(name, {}).get("status", "Missing") for name in names if name not in available
    }
    if pending:
        raise ValueError(f"Served R40 catalog cannot admit this mix: {pending}")
    entries = curriculum_entries(
        mix_id, CATALOG_LOAD_ID, weights={name: 1 / len(names) for name in names}, catalog=available
    )
    sources = {}
    for entry in sorted(entries, key=lambda entry: entry.label):
        source = catalog["sources"][entry.label]
        if source["pipeline"]["files"] != ["tasks.parquet"]:
            raise ValueError(f"Catalog source lacks the published TaskSpec cohort: {entry.label}")
        if not source["actor_census_input"] or source["route"] not in {"agentic", "nonagentic"}:
            raise ValueError(f"Catalog source lacks its measured population or actor route: {entry.label}")
        sources[entry.label] = {
            "catalog_status": source["status"],
            "name": entry.source,
            "version": entry.version,
            "repo": entry.pin.name,
            "revision": entry.pin.revision,
            "url": entry.pin.url,
            "recipe": entry.recipe,
            "count": source["actor_census_input"]["measured_tasks"],
            "route": source["route"],
            "catalog_load_id": CATALOG_LOAD_ID,
        }
    return CampaignMix(mix_id, sources, digest, hashlib.sha256(pins_path.read_bytes()).hexdigest())


def partition_mix(mix: CampaignMix, rows: dict[str, list[dict]], version: str) -> PreparedPools:
    """Keep every pinned source row trainable under the no-validation protocol."""
    identities = {
        label: tuple(
            PoolRow(json.loads(row["task_spec"])["id"], canonical_sha256(json.loads(row["task_spec"])))
            for row in records
        )
        for label, records in rows.items()
    }
    training = {label: [{**row, "teacher_route": label} for row in records] for label, records in rows.items()}
    curriculum = weighted_curriculum(
        f"rl-data-campaign/{mix.id}",
        version,
        weights=mix.weights,
        seed=SEED,
        validation_size=VALIDATION_SIZE,
        pool_rows=identities,
        catalog=mix.curriculum_catalog,
    )
    return PreparedPools(curriculum, training, [])


def publish_parquet(destination: StoragePath, name: str, local: Path) -> str:
    """Copy a completed parquet and verify its content without reading it all at once."""
    with local.open("rb") as source:
        expected = hashlib.file_digest(source, "sha256").hexdigest()
    target = destination / name
    target.parent.mkdirs(exist_ok=True)
    with local.open("rb") as source, target.open("wb") as output:
        while chunk := source.read(8 * 1024 * 1024):
            output.write(chunk)
    with target.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != expected:
            raise ValueError(f"Pool readback changed: {target}")
    return expected


def retained_task(row: dict, label: str) -> TaskSpec:
    """Verify the catalog's hash of the literal retained TaskSpec JSON bytes."""
    encoded = row["task_spec"]
    task = TaskSpec.model_validate_json(encoded)
    if hashlib.sha256(encoded.encode()).hexdigest() != row["task_sha256"]:
        raise ValueError(f"Task checksum changed: {label}/{task.id}")
    return task


def retained_cohort(local: Path, output: Path, label: str) -> Path:
    """Normalize a published cohort to the retained schema: envelope releases included.

    A rebuilt cohort publishes one ``lowered_task_spec`` envelope row per task instead of the
    retained ``task_spec``/``task_sha256``/``runtime`` columns. The envelope is read through
    ``LoweredSpec`` and rewritten once at the publication boundary, so verification, lowering
    and pool publication consume one schema for every cohort.
    """
    source = pq.ParquetFile(local)
    if LOWERED_TASK_SPEC_COLUMN in source.schema_arrow.names:
        if "task_spec" in source.schema_arrow.names:
            raise ValueError(f"Cohort declares both retention schemas: {label}")
        with pq.ParquetWriter(output, RETAINED_SCHEMA, compression="zstd") as writer:
            for batch in source.iter_batches(batch_size=POOL_BATCH_SIZE, columns=[LOWERED_TASK_SPEC_COLUMN, "path"]):
                rows = []
                for row in batch.to_pylist():
                    document = json.loads(row[LOWERED_TASK_SPEC_COLUMN])
                    task = LoweredSpec.from_document(document).task
                    encoded = task.model_dump_json()
                    rows.append(
                        {
                            "id": task.id,
                            "path": row["path"],
                            "task_spec": encoded,
                            "task_sha256": hashlib.sha256(encoded.encode()).hexdigest(),
                            "runtime": json.dumps(document.get("runtime") or {}),
                        }
                    )
                if rows:
                    writer.write_table(pa.Table.from_pylist(rows, schema=RETAINED_SCHEMA))
        return output
    return local


def partition_parquets(mix: CampaignMix, paths: dict[str, Path], version: str, destination: StoragePath) -> dict:
    """Publish every literal source row for training, without a validation holdout."""
    identities = {}
    for label, path in paths.items():
        records = []
        for batch in pq.ParquetFile(path).iter_batches(batch_size=POOL_BATCH_SIZE, columns=["task_spec", "task_sha256"]):
            for row in batch.to_pylist():
                task = retained_task(row, label)
                records.append(PoolRow(task.id, canonical_sha256(json.loads(row["task_spec"]))))
        identities[label] = tuple(records)
    curriculum = weighted_curriculum(
        f"rl-data-campaign/{mix.id}",
        version,
        weights=mix.weights,
        seed=SEED,
        validation_size=VALIDATION_SIZE,
        pool_rows=identities,
        catalog=mix.curriculum_catalog,
    )
    files, training_files, train_composition = {}, {}, {}
    with tempfile.TemporaryDirectory() as temporary:
        for index, (label, path) in enumerate(paths.items()):
            source = pq.ParquetFile(path)
            schema = source.schema_arrow
            field = pa.field("teacher_route", pa.string())
            column = schema.get_field_index("teacher_route")
            schema = schema.set(column, field) if column >= 0 else schema.append(field)
            local = Path(temporary) / "train.parquet"
            count = 0
            with pq.ParquetWriter(local, schema, compression="zstd") as writer:
                for batch in source.iter_batches(batch_size=POOL_BATCH_SIZE):
                    training = [{**row, "teacher_route": label} for row in batch.to_pylist()]
                    if training:
                        writer.write_table(pa.Table.from_pylist(training, schema=schema))
                        count += len(training)
            if not count:
                raise ValueError(f"Empty training pool: {label}")
            name = f"source-{index}/train.parquet"
            files[name] = publish_parquet(destination, name, local)
            training_files[label] = name
            train_composition[label] = count
    definition = asdict(curriculum)
    definition.pop("fingerprint")
    payload = json.dumps(definition, indent=2).encode()
    (destination / "curriculum.json").write_bytes(payload)
    files["curriculum.json"] = hashlib.sha256(payload).hexdigest()
    return {
        "catalog_divergence": mix.catalog_divergence,
        "curriculum": curriculum.identity,
        "curriculum_definition": definition,
        "validation": validation_payload(curriculum.validation),
        "composition": {label: len(records) for label, records in identities.items()},
        "train_composition": train_composition,
        "training_files": training_files,
        "files": files,
        "routes": {label: pin["route"] for label, pin in mix.sources.items()},
        "sources": mix.sources,
        "mix": asdict(mix),
    }


def prepare_source(label: str, pin: dict, lowered: Path, launch_document: str) -> dict:
    """Verify and lower one pinned cohort with bounded payload memory."""
    logger.info("Reading campaign cohort %s at %s@%s", label, pin["repo"], pin["revision"])
    token = require_secret("HF_TOKEN")
    metadata = get_hf_file_metadata(
        hf_hub_url(pin["repo"], "tasks.parquet", revision=pin["revision"], repo_type="dataset"),
        token=token,
        retry_on_errors=True,
    )
    if metadata.etag is None or len(metadata.etag) != 64:
        raise ValueError(f"Published cohort lacks an immutable SHA256 blob: {label}")
    local = Path(
        hf_hub_download(pin["repo"], "tasks.parquet", revision=pin["revision"], repo_type="dataset", token=token)
    )
    with local.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != metadata.etag:
            raise ValueError(f"Atlas release changed: {label}")
    retained = retained_cohort(local, lowered.with_suffix(".retained.parquet"), label)
    source = pq.ParquetFile(retained)
    if source.metadata.num_rows != pin["count"]:
        raise ValueError(f"Atlas population changed: {label}")
    for batch in source.iter_batches(batch_size=POOL_BATCH_SIZE, columns=["task_spec", "task_sha256"]):
        for row in batch.to_pylist():
            retained_task(row, label)
    logger.info("Verified campaign cohort %s: %d rows and exact parquet SHA", label, pin["count"])
    settings = lowered.with_suffix(".yaml")
    settings.write_text(launch_document)
    native_command(
        [
            "python",
            "-m",
            "experiments.post_training.long_loop.campaign_runtime",
            str(retained),
            str(lowered),
            str(settings),
        ]
    )
    if pq.ParquetFile(lowered).metadata.num_rows != pin["count"]:
        raise ValueError(f"Native lowering changed population: {label}")
    logger.info("Lowered campaign cohort %s through the native runtime", label)
    return {"parquet_sha256": metadata.etag, "rows": pin["count"], "catalog_pin": pin}


def prepare_pools(*, output: str, mix: CampaignMix, pool_version: str, launch_document: str) -> None:
    """Read the pinned retained cohorts only inside the destination region's CPU job."""
    if get_job_info() is None or not output.startswith("s3://marin-us-east-08a/"):
        raise ValueError("Campaign pools must be materialized inside an 08a Iris CPU job")
    destination = StoragePath(output)
    with tempfile.TemporaryDirectory() as temporary:
        paths = {label: Path(temporary) / f"source-{index}.parquet" for index, label in enumerate(mix.sources)}
        source_readbacks = {
            label: prepare_source(label, pin, paths[label], launch_document) for label, pin in mix.sources.items()
        }
        document = partition_parquets(mix, paths, pool_version, destination)
    document["source_readbacks"] = source_readbacks
    (destination / "manifest.json").write_text(json.dumps(document, indent=2))
    logger.info(
        "Campaign pools published: %s, holdout=%d, training=%d",
        output,
        VALIDATION_SIZE,
        sum(document["train_composition"].values()),
    )
