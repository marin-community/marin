# Verify a fresh driver can resume Mochi training

Plan the one-rack probe with a fresh version from a temporary Marin prefix.

```bash
uv run python -m experiments.post_training.mochi_levanter.restart_probe --version "$version"
```

Run the same command with `--run` from a coordinator with 16 GB200x4 hosts reserved and automatic retries disabled.
Wait for `RestartInjected` after update 1. Check for `restart-1.json` and a latest checkpoint marker of 1.
Investigate any other error before retrying.

Repeat the run once with the same version, checkout and prefix. The driver checks the learner digest,
prompt order, sampling settings and saved group decisions before publishing step 1. In-flight prompts
may regenerate. Require a successful exit and a marker of 2. Check that `restored_attempt` and
`restored_state_sha256` in `restart-2.json` match `attempt_id` and `state_sha256` in the first receipt.
