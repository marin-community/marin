# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The repaired-pin control launcher's submission contract."""

from experiments.post_training.task_curation.launch_repaired_pin_controls import submit_argv


def test_submit_argv_carries_the_daytona_and_ghcr_secret_references(monkeypatch):
    """The job spec must carry the Daytona verifier factory's org key and the GHCR
    auth: the factory reads the key from the task environment at construction, so a
    missing reference fails every row at setup (the smoke5 failure). The Daytona key
    resolves through rigging.secrets (the mounted bundle, not the shell) and rides
    the job's env vars; GHCR auth resolves from the GSM secret spec and rides the job's env vars."""

    def fake_require_secret(name: str) -> str:
        assert name == "DAYTONA_RL_API_KEY", name
        return "resolved-by-rigging-secrets"

    monkeypatch.setattr(
        "experiments.post_training.task_curation.launch_repaired_pin_controls.require_secret",
        fake_require_secret,
    )
    monkeypatch.setattr(
        "experiments.post_training.task_curation.launch_repaired_pin_controls.resolve_secret_spec",
        lambda spec: type("Resolved", (), {"value": "resolved-ghcr-pull-config"})(),
    )
    argv = submit_argv("atlas-rst-pin-controls-test-s0", "bash -c run-the-shard")
    joined = " ".join(argv)
    assert "--env-vars DAYTONA_RL_API_KEY resolved-by-rigging-secrets" in joined
    assert "--env-vars GHCR_AUTH resolved-ghcr-pull-config" in joined
    assert "--secret HF_TOKEN env:HF_TOKEN" in joined
    assert "--secret CW_KEY_ID env:CW_KEY_ID" in joined and "--secret CW_KEY_SECRET env:CW_KEY_SECRET" in joined
    assert argv[argv.index("--job-name") + 1] == "atlas-rst-pin-controls-test-s0"
    assert argv[-1] == "bash -c run-the-shard"
