import cv2
import numpy as np
import pytest

from conftest import at
from visionflow.analytics.strip import CHUNK_COLUMNS, COLUMNS_PER_S, KEEP_S, ROWS, StripRecorder, column_at
from visionflow.config import LineConfig
from visionflow.types import CrossingEvent, Frame, Track

W, H = 320, 240
GATE = LineConfig(id="gate", name="Gate", start=(0.5, 0.95), end=(0.5, 0.4))


def scene(x: float) -> tuple[Frame, Track]:
    """A box 60 px long, white in front and red behind, driving right at 240 px/s with its nose at x."""
    frame = np.full((H, W, 3), 60, dtype=np.uint8)
    nose = round(x)
    cv2.rectangle(frame, (nose - 60, 140), (nose, 200), (0, 0, 255), -1)
    cv2.rectangle(frame, (nose - 20, 140), (nose, 200), (255, 255, 255), -1)
    return frame, Track(1, (x - 60, 140, x, 200), 0.9, 2, "car", (240.0, 0.0), 5, 0, 0)


def drive(recorder: StripRecorder, fps: int, seconds: float = 1.2) -> None:
    recorder.sync([GATE], W, H)
    for i in range(1, int(seconds * fps)):
        frame, track = scene(40 + 240 * i / fps)
        recorder.append(frame, [track], at(i / fps), epoch=1)


def picture(recorder: StripRecorder) -> tuple[int, Frame]:
    tail = recorder.tail("gate", -1)
    assert tail is not None
    return tail.first, tail.pixels


@pytest.mark.parametrize("fps", [10, 30, 60])
def test_a_passing_car_leaves_one_whole_portrait_at_any_frame_rate(fps: int) -> None:
    recorder = StripRecorder()
    drive(recorder, fps)
    _, strip = picture(recorder)
    row = strip[int(ROWS * 0.6)].astype(int)
    body = np.flatnonzero(row[:, 2] > 200)  # red and white both have a full red channel
    # 60 px at 240 px/s is a quarter of a second: 15 columns, in one piece.
    assert len(body) == pytest.approx(0.25 * COLUMNS_PER_S, abs=2)
    assert np.all(np.diff(body) == 1)
    # The nose arrives first, so it is the oldest (leftmost) part.
    assert row[body[1], 0] > 200
    assert row[body[-2], 0] < 60


def test_columns_are_placed_by_time_and_missing_frames_stay_visible() -> None:
    recorder = StripRecorder()
    recorder.sync([GATE], W, H)
    frame, _ = scene(-100)
    for t in (1.0, 1.125, 4.0, 4.125):
        recorder.append(frame, [], at(t), epoch=1)
    info = recorder.history("gate")
    assert info is not None
    assert info["spans"] == [[60, 68], [240, 248]]
    first, strip = picture(recorder)
    assert (strip[:, 100 - first] == 0).all()  # nobody filled the gap
    assert (strip[:, 243 - first] > 0).all()


def test_a_new_epoch_breaks_the_strip() -> None:
    recorder = StripRecorder()
    recorder.sync([GATE], W, H)
    frame, _ = scene(-100)
    recorder.append(frame, [], at(1.0), epoch=1)
    recorder.append(frame, [], at(1.1), epoch=2)
    assert recorder.history("gate")["spans"] == [[60, 61], [66, 67]]


def test_memory_is_bounded_and_old_chunks_expire() -> None:
    recorder = StripRecorder()
    recorder.sync([GATE], W, H)
    frame, _ = scene(-100)
    for i in range(0, KEEP_S + 60):
        recorder.append(frame, [], at(i), epoch=1)  # one frame a second: every one is its own span
        recorder.mark(crossing(i), i)
    info = recorder.history("gate")
    limit = KEEP_S * COLUMNS_PER_S // CHUNK_COLUMNS
    assert limit - 2 <= len(info["chunks"]) <= limit
    # Expiry works in whole chunks of two seconds.
    assert info["spans"][0][0] >= 58 * COLUMNS_PER_S
    assert info["marks"][0]["column"] >= 58 * COLUMNS_PER_S
    assert recorder.chunk("gate", info["rev"], 0) is None


def crossing(seconds: float, y: float = 0.95) -> CrossingEvent:
    return CrossingEvent("gate", "Gate", 7, "car", "IN", (0.5, y), 100.0, at(seconds), 1000.0 + seconds)


def test_chunks_decode_to_what_was_recorded() -> None:
    recorder = StripRecorder()
    drive(recorder, 30, seconds=3)
    info = recorder.history("gate")
    assert info["chunks"] == [0]
    assert info["live_from"] == CHUNK_COLUMNS
    image = cv2.imdecode(np.frombuffer(recorder.chunk("gate", info["rev"], 0), np.uint8), cv2.IMREAD_COLOR)
    assert image.shape == (ROWS, CHUNK_COLUMNS, 3)
    assert recorder.chunk("gate", info["rev"] + 1, 0) is None


def test_following_live_loses_and_repeats_nothing() -> None:
    recorder = StripRecorder()
    recorder.sync([GATE], W, H)
    frame, _ = scene(-100)
    last, seen = -1, []
    for i in range(1, 200):
        recorder.append(frame, [], at(i / 30), epoch=1)
        if i % 4 == 0:
            tail = recorder.tail("gate", last)
            seen += range(tail.first, tail.first + tail.info["count"])
            last = seen[-1]
    assert seen == list(range(seen[0], seen[-1] + 1))
    assert recorder.tail("gate", last + 100) is None


def test_marks_sit_where_and_when_the_object_crossed() -> None:
    recorder = StripRecorder()
    recorder.sync([GATE], W, H)
    recorder.mark(crossing(1.0, y=0.95), 11)
    recorder.mark(crossing(2.0, y=0.4), 12)
    near, far = recorder.history("gate")["marks"]
    assert (near["id"], near["track"], near["direction"]) == (11, 7, "IN")
    assert near["column"] == column_at(at(1.0))
    assert near["row"] == 1.0
    assert far["row"] == pytest.approx(recorder.history("gate")["far_end"], abs=0.002)


def test_only_lines_that_climb_the_picture_get_headroom() -> None:
    recorder = StripRecorder()
    flat = LineConfig(id="flat", name="Flat", start=(0.1, 0.5), end=(0.9, 0.5))
    edge = LineConfig(id="edge", name="Edge", start=(0.5, 1.0), end=(0.5, 0.0))
    recorder.sync([GATE, flat, edge], W, H)
    assert recorder.history("gate")["far_end"] > 0.1
    assert recorder.history("flat")["far_end"] == 0
    assert recorder.history("edge")["far_end"] == pytest.approx(0, abs=0.01)  # nothing above the frame


def test_renaming_keeps_the_strip_and_moving_the_line_starts_a_new_one() -> None:
    recorder = StripRecorder()
    drive(recorder, 30)
    before = recorder.history("gate")
    recorder.sync([GATE.model_copy(update={"name": "Exit"})], W, H)
    assert recorder.history("gate") == before
    recorder.sync([GATE.model_copy(update={"end": (0.6, 0.4)})], W, H)
    after = recorder.history("gate")
    assert after["rev"] != before["rev"]
    assert after["spans"] == []
    recorder.sync([], W, H)
    assert recorder.history("gate") is None
