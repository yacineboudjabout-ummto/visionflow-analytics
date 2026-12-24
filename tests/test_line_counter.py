from collections.abc import Sequence

import pytest

from conftest import at, make_track
from visionflow.analytics.line_counter import LineCounter
from visionflow.config import LineConfig
from visionflow.types import CrossingEvent, Track

# Pointing up on screen, so the right-hand side (IN) is x > 100.
GATE = LineConfig(id="gate", name="Gate", start=(0.5, 1.0), end=(0.5, 0.0))


def walk(
    counter: LineCounter,
    xs: Sequence[float],
    track_id: int = 1,
    y: float = 50,
    start: float = 0.0,
    dt: float = 0.1,
    name: str = "person",
    cooldown_s: float = 0.0,
) -> list[CrossingEvent]:
    events = []
    for i, x in enumerate(xs):
        now = at(start + i * dt)
        events += counter.update([make_track(track_id, x, y, name)], now, 0.0, 200, 100, 0.03, cooldown_s)
    return events


def test_counts_each_direction_and_class() -> None:
    counter = LineCounter([GATE])
    assert [e.direction for e in walk(counter, [80, 95, 110, 120])] == ["IN"]
    assert [e.direction for e in walk(counter, [120, 105, 90], track_id=2, name="car")] == ["OUT"]
    stats = counter.stats()[0]
    assert (stats.in_count, stats.out_count, stats.total) == (1, 1, 2)
    assert stats.by_class == {"person": {"in": 1, "out": 0}, "car": {"in": 0, "out": 1}}


def test_event_describes_the_crossing() -> None:
    event = walk(LineCounter([GATE]), [90, 110], track_id=7)[0]
    assert (event.line_id, event.track_id, event.position) == ("gate", 7, (0.55, 0.5))


def test_jitter_on_the_line_is_not_counted() -> None:
    counter = LineCounter([GATE])
    assert walk(counter, [90, 99, 101, 98, 102, 99, 101, 99, 90]) == []
    assert len(walk(counter, [90, 99, 101, 98, 102, 101, 110], start=2)) == 1


def test_fast_object_is_counted_even_when_it_jumps_the_line() -> None:
    assert len(walk(LineCounter([GATE]), [10, 190])) == 1


def test_passing_beyond_the_end_of_a_line_is_not_a_crossing() -> None:
    short = LineConfig(id="s", name="Short", start=(0.5, 0.4), end=(0.5, 0.0))
    counter = LineCounter([short])
    assert walk(counter, [80, 120], y=90) == []
    # Going around the end and coming back *through* the line is one OUT.
    assert walk(counter, [120, 121], y=20, start=0.2) == []
    assert [e.direction for e in walk(counter, [120, 80], y=20, start=0.4)] == ["OUT"]


def test_crossing_inside_the_cooldown_is_deferred_not_lost() -> None:
    counter = LineCounter([GATE])
    events = walk(counter, [90, 110, 90, 88, 86, 84, 82], cooldown_s=0.35)
    assert [e.direction for e in events] == ["IN", "OUT"]
    assert events[1].timestamp_ns - events[0].timestamp_ns >= at(0.35)


def test_bounce_inside_the_cooldown_leaves_a_single_count() -> None:
    assert len(walk(LineCounter([GATE]), [90, 110, 90, 110, 112, 114, 116], cooldown_s=0.35)) == 1


def test_lines_and_tracks_are_independent() -> None:
    second = LineConfig(id="b", name="B", start=(0.75, 1.0), end=(0.75, 0.0))
    counter = LineCounter([GATE, second])

    def frame(x1: float, x2: float) -> list[Track]:
        return [make_track(1, x1, 50), make_track(2, x2, 50)]

    counter.update(frame(90, 170), at(0), 0, 200, 100, 0.03, 0)
    events = counter.update(frame(160, 130), at(0.1), 0, 200, 100, 0.03, 0)
    assert {(e.line_id, e.track_id, e.direction) for e in events} == {
        ("gate", 1, "IN"),
        ("b", 1, "IN"),
        ("b", 2, "OUT"),
    }


def test_stale_state_is_evicted_and_discontinuity_never_counts() -> None:
    counter = LineCounter([GATE], stale_s=1.0)
    walk(counter, [90])
    counter.update([], at(5), 0, 200, 100, 0.03, 0)
    assert counter._passages == {}
    walk(counter, [90], start=6)
    counter.forget_tracks()
    assert walk(counter, [110], start=6.1) == []


@pytest.mark.parametrize(("moved", "expected"), [(False, 1), (True, 0)])
def test_editing_lines_keeps_counts_only_for_unchanged_geometry(moved: bool, expected: int) -> None:
    counter = LineCounter([GATE])
    walk(counter, [90, 110])
    counter.set_lines([GATE.model_copy(update={"start": (0.4, 1.0)} if moved else {"name": "Renamed"})])
    assert counter.stats()[0].total == expected


def test_reset() -> None:
    counter = LineCounter([GATE])
    walk(counter, [90, 110])
    counter.reset()
    assert counter.stats()[0].to_dict() == {
        "id": "gate", "name": "Gate", "in": 0, "out": 0, "total": 0, "by_class": {},
    }  # fmt: skip
