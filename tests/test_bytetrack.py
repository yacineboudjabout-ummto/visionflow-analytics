import numpy as np
import pytest

from conftest import at, make_detection
from visionflow.config import TrackerConfig
from visionflow.tracking.base import BaseTracker
from visionflow.tracking.bytetrack import ByteTracker, assign, iou_matrix
from visionflow.tracking.kalman import KalmanFilter
from visionflow.types import BBox, Detection, Track

HIGH = 0.35


def box(cx: float, cy: float = 200, w: float = 40, h: float = 100) -> BBox:
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def feed(tracker: ByteTracker, t: float, *detections: Detection) -> list[Track]:
    return tracker.update(detections, at(t), HIGH)


def test_implements_the_protocol() -> None:
    assert isinstance(ByteTracker(), BaseTracker)


def test_iou_matrix() -> None:
    a = np.array([[0, 0, 10, 10]], dtype=float)
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]], dtype=float)
    np.testing.assert_allclose(iou_matrix(a, b), [[1.0, 1 / 3, 0.0]])
    assert iou_matrix(a, b[:0]).shape == (1, 0)


def test_assignment_never_trades_a_valid_match_for_a_forbidden_pair() -> None:
    cost = np.array([[0.1, 0.9], [0.2, 0.9]])
    matches, free_rows, free_cols = assign(cost, cost < 0.5)
    assert len(matches) == 1
    assert len(free_rows) == len(free_cols) == 1


def test_kalman_learns_velocity_and_respects_dt() -> None:
    kf = KalmanFilter()
    mean, cov = kf.initiate(np.array([0.0, 100.0, 0.5, 100.0]))
    for i in range(1, 40):
        means, covs = kf.predict(mean[None], cov[None], 1.0)
        mean, cov = kf.update(means[0], covs[0], np.array([4.0 * i, 100.0, 0.5, 100.0]))
    assert mean[4] == pytest.approx(4.0, abs=0.1)
    ahead, _ = kf.predict(mean[None], cov[None], 5.0)
    assert ahead[0, 0] - mean[0] == pytest.approx(20.0, abs=0.5)
    np.testing.assert_allclose(cov, cov.T, atol=1e-9)
    assert np.linalg.eigvalsh(cov).min() > 0


def test_identity_is_stable_and_velocity_is_in_pixels_per_second() -> None:
    tracker = ByteTracker()
    for i in range(60):
        tracks = feed(tracker, i / 30, make_detection(box(100 + 4 * i)))
    assert [t.track_id for t in tracks] == [1]
    assert tracks[0].velocity[0] == pytest.approx(120, rel=0.05)
    assert tracks[0].age == 60


@pytest.mark.parametrize("fps", [30, 15, 8])
def test_velocity_does_not_depend_on_the_frame_rate(fps: int) -> None:
    tracker = ByteTracker()
    for i in range(fps * 3):
        tracks = feed(tracker, i / fps, make_detection(box(100 + 90 * i / fps)))
    assert [t.track_id for t in tracks] == [1]
    assert tracks[0].speed == pytest.approx(90, rel=0.05)


def test_low_confidence_boxes_keep_a_track_alive_but_never_start_one() -> None:
    tracker = ByteTracker()
    for i in range(10):
        feed(tracker, i / 30, make_detection(box(100 + 2 * i)))
    for i in range(10, 60):  # two seconds of heavy occlusion, longer than the lost buffer
        tracks = feed(tracker, i / 30, make_detection(box(100 + 2 * i), 0.15), make_detection(box(500), 0.2))
        assert [t.track_id for t in tracks] == [1]


def test_lost_track_recovers_its_identity_within_the_buffer_only() -> None:
    def gap(seconds: float) -> int:
        tracker = ByteTracker(TrackerConfig(lost_buffer_s=1.0))
        for i in range(30):
            feed(tracker, i / 30, make_detection(box(100 + 2 * i)))
        frames = int(seconds * 30)
        for i in range(30, 30 + frames):
            assert feed(tracker, i / 30) == []
        for i in range(30 + frames, 33 + frames):
            tracks = feed(tracker, i / 30, make_detection(box(100 + 2 * i)))
        return tracks[0].track_id

    assert gap(0.5) == 1
    assert gap(1.5) == 2


def test_single_frame_false_positive_never_becomes_a_track() -> None:
    tracker = ByteTracker()
    feed(tracker, 0, make_detection(box(100)))
    feed(tracker, 1 / 30, make_detection(box(100)), make_detection(box(400)))
    for i in range(2, 10):
        assert [t.track_id for t in feed(tracker, i / 30, make_detection(box(100)))] == [1]


def test_crossing_objects_keep_their_identities() -> None:
    tracker = ByteTracker()
    history: dict[int, list[float]] = {}
    for i in range(80):
        pair = [make_detection(box(100 + 5 * i, 200)), make_detection(box(500 - 5 * i, 230))]
        for track in feed(tracker, i / 30, *pair):
            history.setdefault(track.track_id, []).append(track.anchor[0])
    assert len(history) == 2
    assert history[1][-1] > 450
    assert history[2][-1] < 150


def test_identity_does_not_jump_between_object_groups() -> None:
    tracker = ByteTracker()
    for i in range(5):
        feed(tracker, i / 30, make_detection(box(100)))
    for i in range(5, 10):
        tracks = feed(tracker, i / 30, make_detection(box(100), name="car", class_id=2))
    assert [(t.track_id, t.class_name) for t in tracks] == [(2, "car")]


def test_class_flicker_is_voted_away() -> None:
    tracker = ByteTracker()
    names = ["car"] * 6 + ["truck", "car", "truck", "car"]
    for i, name in enumerate(names):
        tracks = feed(tracker, i / 30, make_detection(box(100), 0.6, name, 2 if name == "car" else 7))
        assert [(t.track_id, t.class_name) for t in tracks] == [(1, "car")]


def test_reset_never_reuses_identifiers() -> None:
    tracker = ByteTracker()
    feed(tracker, 0, make_detection(box(100)))
    tracker.reset()
    assert [t.track_id for t in feed(tracker, 0.1, make_detection(box(100)))] == [2]


def test_size_smoothing_dampens_box_flicker() -> None:
    def spread(alpha: float) -> float:
        tracker = ByteTracker(TrackerConfig(size_smoothing=alpha))
        heights = []
        for i in range(60):
            track = feed(tracker, i / 30, make_detection(box(100, h=100 + (10 if i % 2 else -10))))[0]
            heights.append(track.bbox[3] - track.bbox[1])
        return float(np.ptp(heights[20:]))

    assert spread(0.3) < 0.5 * spread(1.0)
