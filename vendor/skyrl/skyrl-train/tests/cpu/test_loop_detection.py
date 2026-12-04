# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Behavior tests for the loop-detector family's identity and wait classification."""

import json

from skyrl_train.config.reward_shaping import LoopFamilyConfig
from skyrl_train.trajectory_runners.loop_detection import (
    TailLoop,
    action_identity,
    action_identities,
    detect_tail_loop,
    final_trainable_tail,
    has_periodic_cycle,
    has_periodic_run,
    near_duplicate_chain,
    ngram_degeneration_ratio,
    wait_only,
)


class TestNearDuplicateChain:
    def test_fires_on_three_similar_retries(self):
        identities = [
            "terminus\x1ecat /app/config.yaml",
            "terminus\x1ecat /app/config.yaml ",
            "terminus\x1ecat  /app/config.yaml",
            "terminus\x1ewrite new plan text",
        ]
        assert near_duplicate_chain(identities, window=8, chain=3, threshold=0.8)

    def test_no_fire_on_two_similar(self):
        identities = [
            "terminus\x1erun tests once with verbose output",
            "terminus\x1erun tests once again differently",
            "terminus\x1edeploy the artifact to production",
        ]
        assert not near_duplicate_chain(identities, window=8, chain=3, threshold=0.8)

    def test_no_fire_on_distinct_actions(self):
        verbs = [
            "install the package",
            "restart the daemon",
            "delete the cache",
            "fetch the logs",
            "write the report",
            "email the team",
        ]
        identities = [f"terminus\x1e{verb}" for verb in verbs]
        assert not near_duplicate_chain(identities, window=8, chain=3, threshold=0.8)

    def test_window_limits_the_scan(self):
        similar = ["cat /app/config.yaml", "cat /app/config.yaml ", "cat  /app/config.yaml"]
        assert near_duplicate_chain([*similar, "install packages", "restart services"], window=8, chain=3, threshold=0.8)
        older = [
            *similar,
            "install packages",
            "restart services",
            "fetch remote logs",
            "write the report",
            "email the team",
            "clean the cache",
            "rotate the keys",
        ]
        assert not near_duplicate_chain(older, window=8, chain=3, threshold=0.8)

    def test_too_few_turns_never_fires(self):
        assert not near_duplicate_chain(["same", "same"], window=8, chain=3, threshold=0.8)


class TestPeriodicCycle:
    def test_fires_on_abab(self):
        a = "read the config file again"
        b = "restart the service now"
        assert has_periodic_cycle([a, b, a, b], threshold=0.8)

    def test_no_fire_on_straight_repetition(self):
        action = "read the config file again"
        assert not has_periodic_cycle([action, action, action, action], threshold=0.8)

    def test_no_fire_below_span(self):
        assert not has_periodic_cycle(["a", "b", "a"], threshold=0.8)


class TestWaitOnly:
    def test_empty_terminus_keystrokes_wait(self):
        message = {"role": "assistant", "content": '{"commands": [{"keystrokes": ""}]}'}
        assert wait_only(message)

    def test_enter_only_keystroke_waits(self):
        # Pressing Enter on the running command's output acts on nothing.
        message = {"role": "assistant", "content": '{"commands": [{"keystrokes": "\\n"}]}'}
        assert wait_only(message)

    def test_typed_sleep_waits(self):
        # The parser's empty-commands warning recommends `sleep` for waiting, so a
        # sleep typed at the terminal is a wait, not a new action.
        message = {"role": "assistant", "content": '{"commands": [{"keystrokes": "sleep 30\\n"}]}'}
        assert wait_only(message)
        message = {"role": "assistant", "content": '{"commands": [{"keystrokes": "ps aux\\n"}]}'}
        assert wait_only(message)

    def test_acting_keystrokes_do_not_wait(self):
        for keystrokes in ("make -j8\\n", "rm -rf build\\n", "cat log | grep error\\n"):
            message = {"role": "assistant", "content": json.dumps({"commands": [{"keystrokes": keystrokes}]})}
            assert not wait_only(message), keystrokes

    def test_invalid_duration_falls_back_to_one(self):
        # The agent parser replaces unusable durations with 1.0; the shared
        # projection parser must not raise where that parser accepted the turn.
        message = {"role": "assistant", "content": '{"commands": [{"keystrokes": "ls\\n", "duration": "oops"}]}'}
        assert action_identity(message) == "terminus\x1els"
        message = {"role": "assistant", "content": '{"commands": [{"keystrokes": "ls\\n", "duration": null}]}'}
        assert action_identity(message) == "terminus\x1els"

    def test_recorded_duration_does_not_change_the_identity(self):
        message = {"role": "assistant", "content": '{"commands": [{"keystrokes": "ls\\n", "duration": 30}]}'}
        assert action_identity(message) == "terminus\x1els"

    def test_sleep_and_process_state_queries_wait(self):
        for command in ("sleep 30", "ps aux", "wait", "jobs"):
            message = {
                "role": "assistant",
                "tool_calls": [{"function": {"name": "shell", "arguments": f'{{"command": "{command}"}}'}}],
            }
            assert wait_only(message), command

    def test_acting_commands_do_not_wait(self):
        for command in ("make -j8", "rm -rf build", "cat log | grep error"):
            message = {
                "role": "assistant",
                "tool_calls": [{"function": {"name": "shell", "arguments": f'{{"command": "{command}"}}'}}],
            }
            assert not wait_only(message), command

    def test_empty_keystroke_batch_identity_is_terminus_only(self):
        message = {"role": "assistant", "content": '{"commands": [{"keystrokes": ""}]}'}
        assert action_identity(message) == "terminus\x1e"

    def test_plain_text_does_not_wait(self):
        assert not wait_only({"role": "assistant", "content": "I will wait for the build."})


class TestActionIdentities:
    def test_wait_only_polls_are_omitted(self):
        # A failed trajectory that started a long job and waited on it: every wait-only
        # turn — empty keystrokes, Enter-only, a typed sleep — canonicalizes to the
        # same wait-only form, so the projection must drop those turns before the
        # chain rule sees them.
        messages = [
            {"role": "assistant", "content": '{"commands": [{"keystrokes": "make -j8\\n"}]}'},
            {"role": "user", "content": "still building"},
            {"role": "assistant", "content": '{"commands": [{"keystrokes": ""}]}'},
            {"role": "user", "content": "still building"},
            {"role": "assistant", "content": '{"commands": [{"keystrokes": "sleep 30\\n"}]}'},
            {"role": "user", "content": "still building"},
            {"role": "assistant", "content": '{"commands": [{"keystrokes": "\\n"}]}'},
        ]
        assert action_identities(messages) == ["terminus\x1emake -j8"]

    def test_acting_turns_kept_in_order(self):
        messages = [
            {"role": "user", "content": "go"},
            {"role": "assistant", "content": '{"commands": [{"keystrokes": "ls\\n"}]}'},
            {"role": "user", "content": "out"},
            {"role": "assistant", "content": '{"commands": [{"keystrokes": "pwd\\n"}]}'},
        ]
        assert action_identities(messages) == ["terminus\x1els", "terminus\x1epwd"]


def test_detect_tail_loop_returns_original_token_positions():
    tokens = [0, 0, 0, 0] + [11, 12, 13] * 4
    mask = [0, 0, 0, 0] + [1] * 12
    assert detect_tail_loop(tokens, mask, max_period_tokens=64, tail_tokens=256, minimum_occurrences=4) == TailLoop(
        start=4, period=3, end=16
    )


class TestNgramDegeneration:
    def test_low_ratio_for_repetition(self):
        tokens = ([1, 2, 3, 4, 5, 6, 7, 8] * 20)[:160]
        ratio = ngram_degeneration_ratio(tokens, [1] * len(tokens), n=8, min_tokens=64)
        assert ratio is not None and ratio < 0.2

    def test_high_ratio_for_varied_text(self):
        tokens = list(range(200))
        ratio = ngram_degeneration_ratio(tokens, [1] * len(tokens), n=8, min_tokens=64)
        assert ratio == 1.0

    def test_none_below_min_tokens(self):
        assert ngram_degeneration_ratio([1, 2, 3], [1, 1, 1], n=8, min_tokens=64) is None

    def test_min_tokens_gates_long_repetitive_segments(self):
        # 63 tokens of pure repetition stay unjudged at min_tokens=64.
        tokens = ([1, 2, 3, 4, 5, 6, 7, 8] * 8)[:63]
        assert ngram_degeneration_ratio(tokens, [1] * len(tokens), n=8, min_tokens=64) is None
        tokens = [*tokens, 1]
        ratio = ngram_degeneration_ratio(tokens, [1] * len(tokens), n=8, min_tokens=64)
        assert ratio is not None and ratio < 0.2


class TestFinalTrainableTail:
    def test_returns_last_active_segment(self):
        ids = [1, 2, 3, 4, 5, 6]
        mask = [1, 1, 0, 1, 1, 1]
        assert final_trainable_tail(ids, mask, 4) == [4, 5, 6]

    def test_empty_without_active_tokens(self):
        assert final_trainable_tail([1, 2], [0, 0], 4) == []


class TestPeriodicRun:
    def test_fires_on_non_anchored_run(self):
        family = LoopFamilyConfig()
        tokens = [31, 32, 33, 34] * 4 + [35, 36, 37, 38]
        assert has_periodic_run(tokens, [1] * len(tokens), family)

    def test_replayed_history_is_not_detected(self):
        family = LoopFamilyConfig()
        history = [31, 32, 33, 34] * 4
        live = [101, 102, 103, 104, 105, 106, 107, 108]
        assert not has_periodic_run(history + live, [0] * len(history) + [1] * len(live), family)

    def test_window_is_independent_of_token_credit_tail(self):
        # The family reads its own periodic_* fields, so a narrow token-credit
        # tail must not shrink what the family can see.
        family = LoopFamilyConfig()
        tokens = [31, 32, 33, 34] * 4 + [35, 36, 37, 38]
        assert has_periodic_run(tokens, [1] * len(tokens), family)
