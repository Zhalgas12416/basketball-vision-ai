"""Frame-level ball selection. The detector can read cached boxes or run inference."""

from collections.abc import Callable, Iterable
from math import isclose

from .base_tracker import Observation

BallDetector = Callable[[str, int, float], Iterable[Observation]]


def merge_ball(
    clip_id: str,
    frame_id: int,
    timestamp_s: float,
    observations: Iterable[Observation],
    detect_ball: BallDetector | None = None,
    *,
    min_confidence: float = 0.0,
) -> list[Observation]:
    """Preserve non-ball rows and append exactly one accepted ball or explicit gap.

    Pass one frame at a time, including frames with no detections. The callback
    receives (clip_id, frame_id, timestamp_s) only when this frame needs a ball.
    It must yield ball candidates with source="fallback".
    """
    if not 0 <= min_confidence <= 1:
        raise ValueError("min_confidence must be between 0 and 1")
    missing = Observation(clip_id, frame_id, timestamp_s, "basketball", None, "missing")
    others = []

    def choose(rows, *, from_detector=False):
        best = best_key = None
        for row in rows:
            if (row.clip_id != clip_id or row.frame_id != frame_id
                    or not isclose(row.timestamp_s, timestamp_s, rel_tol=0, abs_tol=1e-6)):
                raise ValueError("Observation belongs to another clip, frame or timestamp")
            if from_detector and row.source != "fallback":
                raise ValueError("The detector must return fallback basketball rows")
            if row.label != "basketball":
                others.append(row)
                continue
            if row.source == "missing":
                continue
            score = row.confidence
            if score is None:
                score = 1.0 if row.source in ("manual", "synthetic") else 0.0
            if score < min_confidence:
                continue
            # Prefer human annotations, then primary detections, then fallback.
            key = (row.source != "manual", row.source == "fallback", -score,
                   row.mask_rle is None, row.bbox_xyxy, row.temp_track_id or "")
            if best_key is None or key < best_key:
                best, best_key = row, key
        return best

    ball = choose(observations)
    if ball is None and detect_ball is not None:
        ball = choose(detect_ball(clip_id, frame_id, timestamp_s), from_detector=True)
    others.append(missing if ball is None else ball)
    return others
