"""Guided capture cycles.

Hand-held recording reliably produced 13-27 second blocks -- about one WEARING and
one NOT_WEARING clip per scenario. With a single alternation, everything drifting
over those tens of seconds is confounded with the label. Guided mode takes the timing
away from the operator so the alternations are many and short, and records nothing
while the earbuds are actually being moved.
"""

from __future__ import annotations

import pytest

from earsonar.tools.capture import GuidedRunner


@pytest.fixture
def runner(monkeypatch):
    clock = {"t": 1000.0}
    monkeypatch.setattr("earsonar.tools.capture.time.monotonic", lambda: clock["t"])
    r = GuidedRunner(reps=3, prepare_s=4.0, record_s=4.0)
    r.clock = clock
    return r


def advance(runner, seconds):
    runner.clock["t"] += seconds
    runner.tick()


def test_starts_by_asking_you_to_put_them_in_and_records_nothing(runner):
    assert runner.label() is None
    assert "PUT THE EARBUDS IN" in runner.instruction()[0]


def test_nothing_is_recorded_while_the_buds_are_being_moved(runner):
    """The frames with hands at the ears must never enter the dataset."""
    for _ in range(8):
        advance(runner, 0.5)
        if runner.label() is None:
            assert (
                "PUT THE EARBUDS" in runner.instruction()[0] or "TAKE THE EARBUDS" in runner.instruction()[0]
            )


def test_cycle_order(runner):
    advance(runner, 4.1)
    assert runner.label() == "wearing"
    advance(runner, 4.1)
    assert runner.label() is None  # take them out
    assert "TAKE THE EARBUDS OUT" in runner.instruction()[0]
    advance(runner, 4.1)
    assert runner.label() == "not_wearing"
    advance(runner, 4.1)
    assert runner.label() is None  # back to putting them in


def test_produces_many_alternations_not_one_block(runner):
    """The whole point: several short clips per scenario, not one long one."""
    seen = []
    for _ in range(200):
        advance(runner, 0.5)
        seen.append(runner.label())
        if runner.done:
            break
    transitions = sum(1 for a, b in zip(seen, seen[1:], strict=False) if a != b)
    assert transitions >= 8, "too few label changes to support a clip-grouped split"
    assert "wearing" in seen and "not_wearing" in seen


def test_both_classes_get_equal_recording_time(runner):
    counts = {"wearing": 0, "not_wearing": 0}
    for _ in range(200):
        advance(runner, 0.5)
        label = runner.label()
        if label:
            counts[label] += 1
        if runner.done:
            break
    assert counts["wearing"] > 0
    assert abs(counts["wearing"] - counts["not_wearing"]) <= 2


def test_finishes_after_the_requested_reps(runner):
    for _ in range(400):
        advance(runner, 0.5)
        if runner.done:
            break
    assert runner.done
    assert runner.label() is None
    assert "COMPLETE" in runner.instruction()[0]


def test_reset_starts_a_fresh_scenario(runner):
    for _ in range(400):
        advance(runner, 0.5)
        if runner.done:
            break
    runner.reset()
    assert runner.done is False
    assert runner.rep == 0
    assert runner.label() is None


def test_remaining_counts_down(runner):
    first = runner.remaining()
    runner.clock["t"] += 1.0
    assert runner.remaining() == pytest.approx(first - 1.0, abs=1e-6)


# --- key handling ----------------------------------------------------------
#
# Regression: the guided branch was made the head of the same if/elif chain as the
# key handlers, so with --guided every elif was unreachable. Scenario switching,
# crop tuning and even quit silently stopped working.

from earsonar.tools.capture import KEY_ACTIONS, resolve_key  # noqa: E402


@pytest.mark.parametrize("char,action", sorted(KEY_ACTIONS.items()))
def test_navigation_keys_work_in_both_modes(char, action):
    assert resolve_key(ord(char), guided=True) == action
    assert resolve_key(ord(char), guided=False) == action


def test_quit_always_resolves():
    """Losing quit strands the operator with no way to save the session."""
    assert resolve_key(ord("q"), guided=True) == "quit"
    assert resolve_key(ord("q"), guided=False) == "quit"


def test_scenario_switching_works_under_guided():
    assert resolve_key(ord("]"), guided=True) == "next_scenario"
    assert resolve_key(ord("["), guided=True) == "prev_scenario"


@pytest.mark.parametrize("char", ["w", "n", "1", "2"])
def test_manual_labelling_keys_are_inert_under_guided(char):
    """Guided mode owns the labels; a stray keypress must not inject a different one."""
    assert resolve_key(ord(char), guided=True) is None
    assert resolve_key(ord(char), guided=False) is not None


@pytest.mark.parametrize("key", [255, -1, 0])
def test_no_keypress_resolves_to_nothing(key):
    assert resolve_key(key, guided=True) is None
    assert resolve_key(key, guided=False) is None


def test_unknown_key_is_ignored():
    assert resolve_key(ord("z"), guided=False) is None
