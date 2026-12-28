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

## Import a committed training checkpoint

Ordinary recovery uses the same run and restores the rollout cursor. For an explicit import into
a new run, keep rolling admission and use `latest` with the source checkpoint path. The destination
can raise explicit in-flight and dispatch limits. A higher asynchronous age limit requires an explicit
dispatch window. Lower limits can invalidate saved work.

To change task families, pin both ordered lists of training URI and artifact identity pairs and their
group quotas with `marinskyrl.checkpoint_paths.mix_transition_digest`. Set `trainer.levanter_mix_transition`
to that digest for the import. Use the writer's latest committed checkpoint. The learner resumes at
the saved step, while the destination starts fresh family cursors. Check
`rollout/transition_discarded_ready` and `rollout/transition_discarded_retries_and_pending`.
Subsequent retries restore the destination ledger.
