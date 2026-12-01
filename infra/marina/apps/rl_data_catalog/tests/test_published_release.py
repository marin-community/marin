# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Publication history binds the verified cut while another load is in flight."""

from dataclasses import replace
from pathlib import Path
from uuid import uuid4

import pytest
from marina.applets import validate_query
from shellbox.machine import Backend
from shellbox.requirements import Requirement, Support
from shellbox.survey import CapabilityCell
from sqlalchemy import create_engine, text
from taskcompendium.backend_requirements import BackendSourceMap, BackendSurvey, backend_schema_sha256
from taskcompendium.identity import canonical_sha256
from taskcompendium.source_fingerprints import SourceIdentitySurvey

from experiments.post_training.task_curation.catalog_identity import backend_survey_payload, identity_survey_payload
from experiments.post_training.task_curation.release_stages import published_release
from experiments.post_training.task_curation.release_stages.exposure_probe import seal
from experiments.post_training.task_curation.release_stages.live_applet import LiveApplet
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref
from experiments.post_training.task_curation.release_stages.published_release import (
    CanonicalEvidence,
    FrozenPriorPublication,
    PublicationChecks,
    PublicLocation,
    PublishedReleaseInputs,
    read_current_publication,
    run_published_release,
)
from infra.marina.apps.rl_data_catalog.load import ensure_tables


@pytest.fixture
def publication(tmp_path, monkeypatch):
    monkeypatch.setattr(published_release, "live_applet", lambda service, applet: LiveApplet(version=1, mode="public"))

    def artifact(name, document):
        return seal(str(tmp_path / name), document)

    declarations = artifact(
        "declarations.json",
        {
            "Marin:measured": {"actor_census_input": {"pin": "current"}},
            "Marin:unmeasured": {"actor_census_input": None},
        },
    )
    census = artifact(
        "census.json",
        {
            "sources": 2,
            "results": [
                {"source_id": "Marin:measured", "inventory": {"retained_tasks": 3}},
                {"source_id": "Marin:unmeasured", "inventory": None},
            ],
        },
    )
    counts = artifact("counts.json", {"sources": [{"source_id": "Marin:measured", "input": {"pin": "current"}}]})
    release = artifact(
        "curriculum.json",
        {"release_id": "aligned", "task_count": 3, "inventory": [{"id": "Marin:measured"}, {"id": "Marin:unmeasured"}]},
    )
    coverage = artifact("coverage.json", {"alignment_release_id": "aligned", "task_count": 3})
    identity = SourceIdentitySurvey(
        catalog_root="fixture",
        snapshot_id="published",
        generated_at="2026-11-28",
        fingerprints={"Marin:measured": None, "Marin:unmeasured": None},
        reviews=[],
        groups=[],
        judge=None,
    )
    backend = BackendSurvey(
        catalog_root="fixture",
        snapshot_id="published",
        generated_at="2026-11-28",
        git_revision="c" * 40,
        schema_sha256=backend_schema_sha256(),
        runtime_defaults={},
        deployment_limits={},
        matrix=[
            CapabilityCell(
                backend=backend,
                requirement=requirement,
                support=Support.PARTIAL,
                evidence=("Unmeasured fixture",),
                note="Fixture only",
            )
            for backend in sorted({backend.value for backend in Backend} | {"iris"})
            for requirement in Requirement
        ],
        sources=[
            BackendSourceMap(
                source_id=source_id,
                basis="unassessed",
                reason="Fixture only",
                task_count=0,
                inputs={},
                demands={},
                resource_ranges={},
                backends={},
                role_backend_assignments={},
                grading_environment=None,
            )
            for source_id in ("Marin:measured", "Marin:unmeasured")
        ],
    )
    canonical = CanonicalEvidence(
        declarations=declarations,
        census=census,
        source_counts=counts,
        identity=artifact("identity.json", identity.model_dump(mode="json")),
        backend=artifact("backend.json", backend.model_dump(mode="json")),
        composed_release=release,
        composed_coverage=coverage,
    )
    package_provenance = {"source_revision": "c" * 40}
    public = PublicLocation(root="https://public.example/v/1/", revision=1, applet_id="fixture-app")
    package = artifact(
        "package.json",
        {
            "release_id": "fixture-release",
            "source_revision": "f" * 40,
            "code_revision": "c" * 40,
            "census": census.model_dump(mode="json"),
            "source_counts": counts.model_dump(mode="json"),
        },
    )
    checks = {}
    for phase in ("preflight", "hosted", "postpublish"):
        checker = artifact(
            f"{phase}-checker.json",
            {
                "phase": phase,
                "passed": True,
                "revision": 1,
                "sealed_loads": phase != "preflight",
                "target": {"id": public.applet_id},
                "package": package_provenance if phase == "preflight" else None,
                "inputs": {"proposed_catalog_load_id": "proposed-is-not-the-actual-import"},
                "browser": {"scope": "full", "errors": [], "readability": {"violations": []}},
                "evidence_after": {
                    "selected": {"load_id": "published-load", "snapshot_id": "published"},
                    "curriculum": [{"name": "latest", "load_id": "published-curriculum"}],
                },
            },
        )
        checks[phase] = artifact(
            f"{phase}.json",
            {
                "phase": phase,
                "passed": True,
                "release_id": "fixture-release",
                "source_revision": "f" * 40,
                "dry_run": False,
                "checker_receipt": checker.model_dump(mode="json"),
            },
        )
    checks["strict_after"] = artifact(
        "strict.json",
        {
            "release_id": "fixture-release",
            "source_revision": "f" * 40,
            "phase": "after",
            "mismatches": {},
            "dry_run": False,
        },
    )
    checks["exposure"] = artifact(
        "exposure.json",
        {
            "status": "PASS",
            "anonymous": True,
            "revision": 1,
            "root": public.root,
            "sealed_at": "2026-11-28T00:00:00Z",
            "public_display_approvals": [{"source_id": "Marin:measured", "status": "verified"}],
        },
    )
    inputs = PublishedReleaseInputs(
        release_id="fixture-release",
        source_revision="f" * 40,
        snapshot_id="published",
        catalog_root="fixture",
        lifecycle_schema_version=0,
        canonical=canonical,
        public=public,
        checks=PublicationChecks(**checks),
        package=package,
        output_root=str(tmp_path / "publication"),
        service_url="https://unused.example",
    )
    return inputs, identity, backend


@pytest.fixture
def publication_query(database_url, publication):
    inputs, identity, backend = publication
    engine = create_engine(database_url)
    schema = "publication_" + uuid4().hex
    with engine.begin() as connection:
        connection.exec_driver_sql(f'CREATE SCHEMA "{schema}"')

    def query(sql, parameters):
        validate_query(sql)
        with engine.begin() as connection:
            connection.exec_driver_sql(f'SET LOCAL search_path TO "{schema}"')
            result = connection.execute(text(sql), parameters)
            return {"rows": [dict(row) for row in result.mappings()] if result.returns_rows else []}

    ensure_tables(
        query, ("atlas_loads", "atlas_current", "curriculum_loads", "atlas_identity_surveys", "atlas_backend_surveys")
    )
    query(
        "INSERT INTO atlas_loads(load_id,catalog_root,snapshot_id,created_at) "
        "VALUES ('published-load','fixture','published',NOW()) ON CONFLICT DO NOTHING",
        {},
    )
    query(
        "INSERT INTO atlas_current(name,load_id) VALUES ('latest','in-flight-load') "
        "ON CONFLICT(name) DO UPDATE SET load_id=EXCLUDED.load_id",
        {},
    )
    query(
        "INSERT INTO curriculum_loads(load_id,release_id,release_uri,manifest) "
        "VALUES ('published-curriculum','aligned',:uri,'{}') ON CONFLICT DO NOTHING",
        {"uri": inputs.canonical.composed_release.uri},
    )
    query(
        "INSERT INTO atlas_identity_surveys VALUES ('published-load',:sha,'{}') ON CONFLICT DO NOTHING",
        {"sha": canonical_sha256(identity_survey_payload(identity))},
    )
    query(
        "INSERT INTO atlas_backend_surveys VALUES ('published-load',:sha,'{}') ON CONFLICT DO NOTHING",
        {"sha": canonical_sha256(backend_survey_payload(backend))},
    )
    try:
        yield query
    finally:
        with engine.begin() as connection:
            connection.exec_driver_sql(f'DROP SCHEMA "{schema}" CASCADE')
        engine.dispose()


def test_read_only_publication_uses_actual_verified_imports_without_writing(publication, publication_query):
    inputs, _, _ = publication
    statements = []

    def readonly(sql, parameters):
        assert sql.startswith("SELECT"), sql
        statements.append(sql)
        return publication_query(sql, parameters)

    proof = run_published_release(inputs, dry_run=True, query=readonly)
    assert proof["sql_writes"] == 0 and len(statements) == 3
    assert proof["manifest"]["catalog_load_id"] == "published-load"
    assert proof["manifest"]["curriculum_load_id"] == "published-curriculum"
    assert not Path(inputs.output_root).exists()
    assert publication_query("SELECT load_id FROM atlas_current WHERE name='latest'", {})["rows"] == [
        {"load_id": "in-flight-load"}
    ]


def test_partial_census_cannot_be_recorded_as_a_complete_published_cut(publication, publication_query, tmp_path):
    inputs, _, _ = publication
    partial = seal(
        str(tmp_path / "partial.json"),
        {"sources": 1, "results": [{"source_id": "Marin:measured", "inventory": {"retained_tasks": 3}}]},
    )
    inputs = replace(inputs, canonical=inputs.canonical.model_copy(update={"census": partial}))
    with pytest.raises(ValueError, match="full declaration census"):
        run_published_release(inputs, dry_run=False, query=publication_query)
    assert not Path(inputs.output_root).exists()


@pytest.mark.parametrize("missing_check", ["full-browser", "attribution"])
def test_incomplete_browser_verification_cannot_select_a_publication(
    publication, publication_query, tmp_path, missing_check
):
    inputs, _, _ = publication
    if missing_check == "full-browser":
        wrapper = read_ref(inputs.checks.hosted)
        checker = read_ref(ArtifactRef.model_validate(wrapper["checker_receipt"]))
        checker["browser"]["scope"] = "representative"
        wrapper["checker_receipt"] = seal(str(tmp_path / "partial-checker.json"), checker).model_dump(mode="json")
        checks = inputs.checks.model_copy(update={"hosted": seal(str(tmp_path / "partial-hosted.json"), wrapper)})
        message = "full hosted browser sweep"
    else:
        exposure = read_ref(inputs.checks.exposure)
        exposure["public_display_approvals"][0]["status"] = "skipped"
        checks = inputs.checks.model_copy(
            update={"exposure": seal(str(tmp_path / "skipped-attribution.json"), exposure)}
        )
        message = "attribution browser check"
    with pytest.raises(ValueError, match=message):
        run_published_release(replace(inputs, checks=checks), dry_run=False, query=publication_query)
    assert not Path(inputs.output_root).exists()


def test_publication_retry_is_idempotent_and_cannot_replace_a_newer_selection(publication, publication_query):
    inputs, _, _ = publication
    first = run_published_release(inputs, dry_run=False, query=publication_query)
    assert run_published_release(inputs, dry_run=False, query=publication_query) == first
    selected = read_current_publication(publication_query, inputs.public.applet_id)
    assert selected.reference.model_dump(mode="json") == first["receipt"]
    assert selected.release.catalog_load_id == "published-load"
    assert selected.release.curriculum_load_id == "published-curriculum"
    publication_query(
        "UPDATE atlas_publication_current SET manifest_sha256='newer-publication' WHERE applet_id=:applet",
        {"applet": inputs.public.applet_id},
    )
    with pytest.raises(ValueError, match="selection moved"):
        run_published_release(inputs, dry_run=False, query=publication_query)
    assert publication_query(
        "SELECT manifest_sha256 FROM atlas_publication_current WHERE applet_id=:applet",
        {"applet": inputs.public.applet_id},
    )["rows"] == [{"manifest_sha256": "newer-publication"}]


def next_publication(publication, publication_query, tmp_path, monkeypatch):
    inputs, _, _ = publication
    first = run_published_release(inputs, dry_run=False, query=publication_query)
    prior = read_current_publication(publication_query, inputs.public.applet_id).release
    frozen = FrozenPriorPublication(
        release_id=prior.release_id,
        catalog_load_id=prior.catalog_load_id,
        curriculum_load_id=prior.curriculum_load_id,
        catalog_root=prior.catalog_root,
        **{
            name: getattr(prior.canonical, name)
            for name in ("declarations", "identity", "backend", "composed_release", "composed_coverage", "source_counts")
        },
    )
    checks = inputs.checks.model_dump()
    for phase in ("hosted", "postpublish"):
        wrapper = read_ref(getattr(inputs.checks, phase))
        checker = read_ref(ArtifactRef.model_validate(wrapper["checker_receipt"]))
        checker["revision"] = 2
        wrapper["checker_receipt"] = seal(str(tmp_path / f"next-{phase}-checker.json"), checker).model_dump(mode="json")
        checks[phase] = seal(str(tmp_path / f"next-{phase}.json"), wrapper)
    public = inputs.public.model_copy(update={"revision": 2, "root": "https://public.example/v/2/"})
    exposure = read_ref(inputs.checks.exposure)
    exposure.update(revision=2, root=public.root)
    checks["exposure"] = seal(str(tmp_path / "next-exposure.json"), exposure)
    monkeypatch.setattr(published_release, "live_applet", lambda service, applet: LiveApplet(version=2, mode="public"))
    return (
        replace(
            inputs,
            public=public,
            checks=PublicationChecks.model_validate(checks),
            output_root=str(tmp_path / "next-publication"),
            frozen_prior=frozen,
        ),
        first,
    )


def test_legacy_plan_derives_exact_prior_and_retry_preserves_manifest(
    publication, publication_query, tmp_path, monkeypatch
):
    inputs, first = next_publication(publication, publication_query, tmp_path, monkeypatch)
    proof = run_published_release(inputs, dry_run=False, query=publication_query)
    raw = Path(proof["receipt"]["uri"]).read_bytes()
    assert run_published_release(inputs, dry_run=False, query=publication_query) == proof
    assert Path(proof["receipt"]["uri"]).read_bytes() == raw
    binding = read_ref(ArtifactRef.model_validate(proof["prior_publication_binding"]))
    assert binding["publication"] == first["receipt"]
    assert (
        read_current_publication(publication_query, inputs.public.applet_id).reference.model_dump() == proof["receipt"]
    )


@pytest.mark.parametrize(
    "field",
    [
        "catalog_load_id",
        "curriculum_load_id",
        "release_id",
        "catalog_root",
        "declarations",
        "identity",
        "backend",
        "composed_release",
        "composed_coverage",
        "source_counts",
    ],
)
def test_legacy_prior_rejects_foreign_frozen_evidence(publication, publication_query, tmp_path, monkeypatch, field):
    inputs, first = next_publication(publication, publication_query, tmp_path, monkeypatch)
    value = (
        "foreign"
        if field.endswith("id") or field == "catalog_root"
        else seal(str(tmp_path / f"foreign-{field}.json"), {})
    )
    assert inputs.frozen_prior is not None
    inputs = replace(inputs, frozen_prior=inputs.frozen_prior.model_copy(update={field: value}))
    with pytest.raises((ValueError, KeyError)):
        run_published_release(inputs, dry_run=False, query=publication_query)
    assert not Path(inputs.output_root).exists()
    assert (
        read_current_publication(publication_query, inputs.public.applet_id).reference.model_dump() == first["receipt"]
    )


def test_legacy_prior_does_not_adopt_a_foreign_current_selection(publication, publication_query, tmp_path, monkeypatch):
    inputs, _ = next_publication(publication, publication_query, tmp_path, monkeypatch)
    publication_query(
        "UPDATE atlas_publication_current SET manifest_sha256='foreign-selection' WHERE applet_id=:applet",
        {"applet": inputs.public.applet_id},
    )
    with pytest.raises(ValueError, match="selection moved"):
        run_published_release(inputs, dry_run=False, query=publication_query)
    assert publication_query(
        "SELECT manifest_sha256 FROM atlas_publication_current WHERE applet_id=:applet",
        {"applet": inputs.public.applet_id},
    )["rows"] == [{"manifest_sha256": "foreign-selection"}]
