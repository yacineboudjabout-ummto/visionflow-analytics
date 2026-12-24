import pytest

from conftest import at, make_track
from visionflow.analytics.engine import AnalyticsEngine
from visionflow.analytics.zone_monitor import ZoneMonitor
from visionflow.config import AnalyticsConfig, GeometryConfig, ZoneConfig
from visionflow.types import Track, ZoneTransition

SQUARE = ZoneConfig(id="sq", name="Square", polygon=((0.25, 0.25), (0.75, 0.25), (0.75, 0.75), (0.25, 0.75)))
IN, OUT = (50, 50), (5, 5)


def step(monitor: ZoneMonitor, t: float, *tracks: Track) -> list[ZoneTransition]:
    return monitor.update(tracks, at(t), 0.0, 100, 100, exit_grace_s=0.3, stale_s=1.0)


def test_entry_exit_and_dwell_time() -> None:
    monitor = ZoneMonitor([SQUARE])
    assert step(monitor, 0.0, make_track(1, *OUT)) == []
    assert [e.kind for e in step(monitor, 1.0, make_track(1, *IN))] == ["enter"]
    step(monitor, 4.0, make_track(1, *IN))
    assert step(monitor, 4.2, make_track(1, *OUT)) == []  # still within the grace period
    events = step(monitor, 4.5, make_track(1, *OUT))
    assert [(e.kind, e.dwell_s) for e in events] == [("exit", 3.0)]  # measured to the last moment inside
    stats = monitor.stats()[0]
    assert (stats.occupancy, stats.entries, stats.exits, stats.max_dwell_s) == (0, 1, 1, 3.0)


def test_jitter_on_the_boundary_is_a_single_visit() -> None:
    monitor = ZoneMonitor([SQUARE])
    for i in range(20):
        step(monitor, i * 0.1, make_track(1, 74 if i % 2 else 76, 50))
    assert monitor.stats()[0].entries == 1


def test_occupancy_and_peak() -> None:
    monitor = ZoneMonitor([SQUARE])
    step(monitor, 0, make_track(1, *IN), make_track(2, 40, 40, "car"), make_track(3, *OUT))
    assert monitor.stats()[0].by_class == {"person": 1, "car": 1}
    step(monitor, 0.1, make_track(1, *IN), make_track(2, *OUT))
    step(monitor, 0.5, make_track(1, *IN), make_track(2, *OUT))
    stats = monitor.stats()[0]
    assert (stats.occupancy, stats.peak_occupancy) == (1, 2)


def test_vanished_track_is_evicted_without_inflating_its_dwell() -> None:
    monitor = ZoneMonitor([SQUARE])
    step(monitor, 0, make_track(1, *IN))
    step(monitor, 2, make_track(1, *IN))
    assert step(monitor, 2.9) == []
    events = step(monitor, 3.1)
    assert events[0].dwell_s == 2.0
    assert monitor.stats()[0].occupancy == 0


def test_dwell_statistics_combine_finished_and_ongoing_visits() -> None:
    monitor = ZoneMonitor([SQUARE])
    for i, dwell in enumerate([1.0, 2.0, 3.0]):
        step(monitor, i * 10, make_track(i, *IN))
        step(monitor, i * 10 + dwell, make_track(i, *IN))
        step(monitor, i * 10 + 9)
    step(monitor, 30, make_track(9, *IN))
    step(monitor, 36, make_track(9, *IN))
    stats = monitor.stats()[0]
    assert stats.avg_dwell_s == pytest.approx(3.0)
    assert (stats.current_dwell_s, stats.max_dwell_s) == (6.0, 6.0)
    assert stats.p95_dwell_s == pytest.approx(5.55)


def make_engine(**zone: float) -> tuple[AnalyticsEngine, AnalyticsConfig]:
    config = AnalyticsConfig()
    return AnalyticsEngine(config, GeometryConfig(zones=(SQUARE.model_copy(update=zone),))), config


def test_occupancy_alert_fires_once_per_excess() -> None:
    engine, config = make_engine(max_occupancy=1)
    crowd = [make_track(1, *IN), make_track(2, *IN)]
    fired = []
    for i in range(30):
        fired += engine.update(crowd, at(i * 0.1), 100, 100, config).alerts
    assert [(a.rule, a.value, a.threshold) for a in fired] == [("zone_occupancy", 2, 1)]
    for i in range(30, 60):  # drops back under the limit, which re-arms the rule
        engine.update(crowd[:1], at(i * 0.1), 100, 100, config)
    assert not engine.update(crowd, at(6), 100, 100, config).alerts  # still cooling down
    assert engine.update(crowd, at(11), 100, 100, config).alerts


def test_dwell_alert_fires_once_per_visit() -> None:
    engine, config = make_engine(max_dwell_s=2.0)
    fired = []
    for i in range(60):
        fired += engine.update([make_track(4, *IN)], at(i * 0.1), 100, 100, config).alerts
    assert [(a.rule, a.track_id) for a in fired] == [("zone_dwell", 4)]
    assert fired[0].timestamp_ns == at(2.1)


def test_new_epoch_closes_visits_and_keeps_totals() -> None:
    engine, config = make_engine()
    engine.update([make_track(1, *IN)], at(0), 100, 100, config, epoch=1)
    engine.update([make_track(1, *IN)], at(1), 100, 100, config, epoch=1)
    events = engine.update([make_track(2, *IN)], at(1.1), 100, 100, config, epoch=2)
    assert [(e.kind, e.track_id) for e in events.transitions] == [("exit", 1), ("enter", 2)]
    snapshot = engine.snapshot()
    assert snapshot.unique_by_class == {"person": 2}
    assert snapshot.zones[0].entries == 2


def test_trails_are_bounded_and_resizable() -> None:
    engine, config = make_engine()
    for i in range(50):
        engine.update([make_track(1, i, 50)], at(i * 0.03), 100, 100, config)
    assert len(engine.trails[1].points) == 30
    short = config.model_copy(update={"trail_length": 5})
    engine.update([make_track(1, 50, 50)], at(1.6), 100, 100, short)
    assert [p[0] for p in engine.trails[1].points] == [46, 47, 48, 49, 50]
    engine.update([], at(10), 100, 100, short)
    assert engine.trails == {}


def test_reset_clears_everything() -> None:
    engine, config = make_engine()
    engine.update([make_track(1, *IN)], at(0), 100, 100, config)
    engine.reset()
    snapshot = engine.snapshot()
    assert (snapshot.active_tracks, snapshot.unique_by_class, snapshot.zones[0].entries) == (0, {}, 0)
    assert engine.heatmap.grid is None
