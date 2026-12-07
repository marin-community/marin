"""speedrun_arm.wandb_run_id keeps the attempt stamp inside W&B's 64-character id (no training; string checks only)."""

from experiments.belay_loop import speedrun_arm as sa

LONG_TAG = "d512-softcap-tld-hlw-speedrun-m1-r1-i2.82843-tair-ff58bd33-c2-pinfamily-pr1.25-aamuonc-s408-n3030"


def test_long_tag_keeps_the_attempt_so_a_restart_opens_a_new_run():
    a = sa.wandb_run_id("r14007", LONG_TAG, "1206155012")
    b = sa.wandb_run_id("r14007", LONG_TAG, "1207004900")
    assert len(a) == len(b) == 64
    assert a.endswith("-1206155012") and b.endswith("-1207004900")
    assert a != b
    assert a.startswith("bs-r14007-d512-softcap")


def test_short_tag_is_unchanged_from_the_old_format():
    assert sa.wandb_run_id("r1", "d512-x", "gang") == "bs-r1-d512-x-gang"
    assert sa.wandb_run_id("r1", "a/b c", "0101") == "bs-r1-a-b-c-0101"


def test_gang_id_is_fixed_across_attempts():
    assert sa.wandb_run_id("r9", LONG_TAG, "gang") == sa.wandb_run_id("r9", LONG_TAG, "gang")
    assert sa.wandb_run_id("r9", LONG_TAG, "gang").endswith("-gang")
