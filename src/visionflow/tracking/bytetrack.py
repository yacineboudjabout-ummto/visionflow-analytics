"""ByteTrack: multi-object tracking by associating every detection box (Zhang et al., ECCV 2022).

Differences from the reference implementation, all aimed at live video:

* motion and track expiry use elapsed time rather than frame count, so dropped frames are harmless;
* association is gated by object group, so a pedestrian cannot inherit a car's identity;
* a track's class is a confidence-weighted vote, which removes car/truck flicker.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from enum import Enum, auto

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment

from visionflow.config import TrackerConfig
from visionflow.tracking.kalman import NOMINAL_HZ, KalmanFilter
from visionflow.types import NS_PER_S, BBox, Detection, Track

Array = NDArray[np.float64]

_GROUPS = {"person": 0, "bicycle": 1, "motorcycle": 1, "car": 2, "truck": 2, "bus": 2}
_CLASS_VOTE_DECAY = 0.95
_DUPLICATE_IOU = 0.85


def _group(class_name: str, class_id: int) -> int:
    return _GROUPS.get(class_name, 100 + class_id)


class TrackState(Enum):
    UNCONFIRMED = auto()
    TRACKED = auto()
    LOST = auto()
    REMOVED = auto()


def _to_xyah(bbox: BBox) -> Array:
    x1, y1, x2, y2 = bbox
    w, h = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    return np.array([x1 + w / 2, y1 + h / 2, w / h, h], dtype=np.float64)


def iou_matrix(a: Array, b: Array) -> Array:
    """Pairwise IoU of two ``N x 4`` / ``M x 4`` arrays of ``x1 y1 x2 y2`` boxes."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    lo = np.maximum(a[:, None, :2], b[None, :, :2])
    hi = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(hi - lo, 0, None), axis=2)
    area_a = np.prod(a[:, 2:] - a[:, :2], axis=1)
    area_b = np.prod(b[:, 2:] - b[:, :2], axis=1)
    return np.asarray(inter / np.maximum(area_a[:, None] + area_b[None] - inter, 1e-9))


def assign(cost: Array, allowed: NDArray[np.bool_]) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Optimal assignment over the ``allowed`` pairs: (matches, free rows, free columns)."""
    rows, cols = cost.shape
    if rows == 0 or cols == 0:
        return [], list(range(rows)), list(range(cols))
    # Forbidden pairs cost more than any full set of allowed ones, so they never displace a valid match.
    gated = np.where(allowed, cost, 1e3)
    matches = [(int(r), int(c)) for r, c in zip(*linear_sum_assignment(gated), strict=True) if allowed[r, c]]
    used_r, used_c = {r for r, _ in matches}, {c for _, c in matches}
    return matches, [r for r in range(rows) if r not in used_r], [c for c in range(cols) if c not in used_c]


class _STrack:
    __slots__ = (
        "_votes",
        "class_id",
        "class_name",
        "confidence",
        "covariance",
        "first_ns",
        "hits",
        "last_ns",
        "mean",
        "size",
        "state",
        "track_id",
    )

    def __init__(self, det: Detection, kf: KalmanFilter, now_ns: int) -> None:
        measurement = _to_xyah(det.bbox)
        self.mean, self.covariance = kf.initiate(measurement)
        self.size = np.array([measurement[2] * measurement[3], measurement[3]])
        self.track_id = 0
        self.state = TrackState.UNCONFIRMED
        self.hits = 1
        self.first_ns = self.last_ns = now_ns
        self._votes: defaultdict[tuple[int, str], float] = defaultdict(float)
        self._vote(det)

    def _vote(self, det: Detection) -> None:
        for key in self._votes:
            self._votes[key] *= _CLASS_VOTE_DECAY
        self._votes[(det.class_id, det.class_name)] += det.confidence
        self.class_id, self.class_name = max(self._votes, key=self._votes.__getitem__)
        self.confidence = det.confidence

    def correct(self, det: Detection, kf: KalmanFilter, now_ns: int, alpha: float) -> None:
        measurement = _to_xyah(det.bbox)
        self.mean, self.covariance = kf.update(self.mean, self.covariance, measurement)
        size = np.array([measurement[2] * measurement[3], measurement[3]])
        self.size = alpha * size + (1 - alpha) * self.size
        self.hits += 1
        self.last_ns = now_ns
        self._vote(det)

    @property
    def box(self) -> Array:
        """Predicted / corrected box used for association."""
        cx, cy, a, h = self.mean[:4]
        h = max(h, 1.0)
        w = max(a * h, 1.0)
        return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])

    def export(self) -> Track:
        cx, cy = self.mean[:2]
        w, h = self.size
        return Track(
            track_id=self.track_id,
            bbox=(float(cx - w / 2), float(cy - h / 2), float(cx + w / 2), float(cy + h / 2)),
            confidence=self.confidence,
            class_id=self.class_id,
            class_name=self.class_name,
            velocity=(float(self.mean[4] * NOMINAL_HZ), float(self.mean[5] * NOMINAL_HZ)),
            age=self.hits,
            first_seen_ns=self.first_ns,
            last_seen_ns=self.last_ns,
        )


class ByteTracker:
    """See the module docstring. Not thread-safe: owned by the inference thread."""

    def __init__(self, config: TrackerConfig | None = None) -> None:
        self._config = config or TrackerConfig()
        self._kf = KalmanFilter()
        self._next_id = 1
        self._tracks: list[_STrack] = []
        self._last_ns: int | None = None

    def reset(self) -> None:
        self._tracks = []
        self._last_ns = None

    @property
    def lost_count(self) -> int:
        return sum(t.state is TrackState.LOST for t in self._tracks)

    def update(
        self, detections: Sequence[Detection], timestamp_ns: int, high_threshold: float
    ) -> list[Track]:
        cfg = self._config
        first_frame = self._last_ns is None
        self._predict(timestamp_ns)

        high = [d for d in detections if d.confidence >= high_threshold]
        low = [d for d in detections if cfg.low_threshold <= d.confidence < high_threshold]
        confirmed = [t for t in self._tracks if t.state in (TrackState.TRACKED, TrackState.LOST)]
        unconfirmed = [t for t in self._tracks if t.state is TrackState.UNCONFIRMED]

        # Stage 1: confident boxes against every confirmed track, including recently lost ones.
        rest, high = self._associate(confirmed, high, cfg.match_threshold, timestamp_ns, fuse=True)

        # Stage 2: weak boxes only extend tracks that were visible a moment ago (typically occlusions).
        visible = [t for t in rest if t.state is TrackState.TRACKED]
        missed, _ = self._associate(visible, low, cfg.second_match_threshold, timestamp_ns, fuse=False)
        for track in missed:
            track.state = TrackState.LOST

        # Tentative tracks need a second confident hit, which filters one-frame false positives.
        rejected, high = self._associate(
            unconfirmed, high, cfg.unconfirmed_match_threshold, timestamp_ns, fuse=True
        )
        for track in rejected:
            track.state = TrackState.REMOVED

        birth_threshold = min(high_threshold + cfg.new_track_margin, 0.95)
        for det in high:
            if det.confidence >= birth_threshold:
                track = _STrack(det, self._kf, timestamp_ns)
                if first_frame:
                    self._confirm(track)
                self._tracks.append(track)

        lost_ns = int(cfg.lost_buffer_s * NS_PER_S)
        for track in self._tracks:
            if track.state is TrackState.LOST and timestamp_ns - track.last_ns > lost_ns:
                track.state = TrackState.REMOVED
        self._drop_duplicates()
        self._tracks = [t for t in self._tracks if t.state is not TrackState.REMOVED]
        return [t.export() for t in self._tracks if t.state is TrackState.TRACKED]

    # -- internals -------------------------------------------------------------------------

    def _confirm(self, track: _STrack) -> None:
        track.track_id = self._next_id
        self._next_id += 1
        track.state = TrackState.TRACKED

    def _predict(self, now_ns: int) -> None:
        if self._last_ns is not None and self._tracks:
            dt = min(max((now_ns - self._last_ns) / NS_PER_S * NOMINAL_HZ, 0.0), 2 * NOMINAL_HZ)
            means = np.stack([t.mean for t in self._tracks])
            for i, track in enumerate(self._tracks):
                if track.state is TrackState.LOST:
                    means[i, 7] = 0.0  # do not let the box grow or shrink while unobserved
            means, covs = self._kf.predict(means, np.stack([t.covariance for t in self._tracks]), dt)
            for track, mean, cov in zip(self._tracks, means, covs, strict=True):
                track.mean, track.covariance = mean, cov
        self._last_ns = now_ns

    def _associate(
        self,
        tracks: list[_STrack],
        detections: list[Detection],
        threshold: float,
        now_ns: int,
        *,
        fuse: bool,
    ) -> tuple[list[_STrack], list[Detection]]:
        """Match and update in place; returns the leftover tracks and detections."""
        if not tracks or not detections:
            return tracks, detections
        similarity = iou_matrix(
            np.stack([t.box for t in tracks]), np.array([d.bbox for d in detections], dtype=np.float64)
        )
        allowed = 1.0 - similarity <= threshold
        if fuse:  # confidence ranks the candidates; it must not disqualify a well-placed box
            similarity = similarity * np.array([d.confidence for d in detections])[None]
        cost = 1.0 - similarity
        track_groups = np.array([_group(t.class_name, t.class_id) for t in tracks])
        det_groups = np.array([_group(d.class_name, d.class_id) for d in detections])
        allowed &= track_groups[:, None] == det_groups[None]

        matches, free_tracks, free_dets = assign(cost, allowed)
        for ti, di in matches:
            track = tracks[ti]
            track.correct(detections[di], self._kf, now_ns, self._config.size_smoothing)
            if track.state is TrackState.UNCONFIRMED:
                self._confirm(track)
            else:
                track.state = TrackState.TRACKED
        return [tracks[i] for i in free_tracks], [detections[i] for i in free_dets]

    def _drop_duplicates(self) -> None:
        """When a lost track and a visible one cover the same object, keep the longer-lived identity."""
        tracked = [t for t in self._tracks if t.state is TrackState.TRACKED]
        lost = [t for t in self._tracks if t.state is TrackState.LOST]
        if not tracked or not lost:
            return
        overlaps = iou_matrix(np.stack([t.box for t in tracked]), np.stack([t.box for t in lost]))
        for ti, li in zip(*np.nonzero(overlaps > _DUPLICATE_IOU), strict=True):
            a, b = tracked[ti], lost[li]
            if _group(a.class_name, a.class_id) != _group(b.class_name, b.class_id):
                continue
            shorter = a if (a.last_ns - a.first_ns) < (b.last_ns - b.first_ns) else b
            shorter.state = TrackState.REMOVED
