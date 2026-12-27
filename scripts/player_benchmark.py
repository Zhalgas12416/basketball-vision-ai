"""Partial-reference metrics for player detections and temporary track IDs."""
from collections import Counter, defaultdict

import numpy as np

from adapters.player_motion import assignment
from adapters.player_recovery import iou


def score(frames, references):
    """Match labelled players first. Unlabelled detections cannot establish precision."""
    labels = defaultdict(list)
    for ref in references:
        bounds = tuple(float(ref[key]) for key in ("x1", "y1", "x2", "y2"))
        if not np.isfinite(bounds).all() or min(np.subtract(bounds[2:], bounds[:2])) <= 0:
            raise ValueError("Expected positive finite xyxy bounds")
        role = ref.get("role", "player")
        if role not in ("player", "other", "ignore"):
            raise ValueError("Invalid reference role")
        labels[int(ref["frame_id"])].append((role, bounds, ref.get("subject")))

    stats = Counter(frames=0, boxes=0, players=0, matched=0, known_other=0,
                    switches=0, fragments=0, links=0, stable_links=0)
    last = {}
    seen = {}
    previous = -1
    for fid, observations in frames:
        if fid <= previous:
            raise ValueError("Expected increasing frame IDs")
        previous = fid
        rows = [r for r in observations if r.label == "player"]
        ids = [r.temp_track_id for r in rows if r.temp_track_id is not None]
        if len(ids) != len(set(ids)):
            raise ValueError("Simultaneous duplicate track ID")
        stats.update(frames=1, boxes=len(rows))
        refs = labels.pop(fid, [])
        for role in ("player", "other"):
            group = [ref for ref in refs if ref[0] == role]
            costs = [[1-iou(box, r.bbox_xyxy) for r in rows] for _, box, _ in group]
            pairs = dict(assignment(costs, .5))
            if role == "other":
                stats["known_other"] += len(pairs)
                continue
            stats.update(players=len(group), matched=len(pairs))
            subjects = [s for _, _, s in group if s]
            if len(set(subjects)) != len(subjects):
                raise ValueError("Duplicate reference subject in frame")
            for i, (_, _, subject) in enumerate(group):
                if not subject:
                    continue
                key = rows[pairs[i]].temp_track_id if i in pairs else None
                if subject in last:
                    stats["links"] += 1
                    stats["stable_links"] += int(key is not None and last[subject] == key)
                if key is not None:
                    if subject in seen:
                        stats["fragments"] += int(last[subject] is None)
                        stats["switches"] += int(seen[subject] != key)
                    seen[subject] = key
                last[subject] = key
            used = set(pairs.values())
            rows = [r for j, r in enumerate(rows) if j not in used]
    if labels:
        raise ValueError("Reference frame absent from evaluation")
    return dict(stats)

def compare(images, references, limits=None):
    """Replay native images and raw proposals. Each item is (VideoFrame, mode -> boxes)."""
    from adapters.association import associate_players
    from adapters.base_tracker import Observation
    from adapters.continuity import associate_players as reconnect
    from adapters.multiscale import height_filter
    from configs import config

    if not images:
        raise ValueError("No frames")
    results = {}
    for mode in images[0][1]:
        for gated in ([False, True] if limits else [False]):
            frames = []
            for frame, proposals in images:
                boxes = proposals[mode]
                if gated:
                    boxes = height_filter(boxes, frame.image.height, limits)
                rows = [Observation("eval", frame.frame_id, frame.timestamp_s,
                                    "player", b[:4], "yolox", b[4]) for b in boxes]
                frames.append((frame, rows))
            name = mode + ("_height" if gated else "")
            for suffix, tracker in [("", associate_players), ("_rejoin", reconnect)]:
                stream = tracker(frames, person_score=config.PERSON_MIN_SCORE,
                                 appearance=True, kit_min_score=config.PERSON_MIN_SCORE)
                results[name+suffix] = score(((f.frame_id, rows) for f, rows in stream), references)
    return results


def main():
    """Evaluate one sequence of PNG stills with presentation times and CSV labels."""
    import argparse
    import csv
    import json
    from pathlib import Path
    from PIL import Image
    from adapters.multiscale import proposals
    from adapters.video import VideoFrame
    from adapters.yolox import _network

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("labels", type=Path)
    parser.add_argument("--height", type=float, nargs=2)
    parser.add_argument("--cached", action="store_true", help="Replay existing proposals only")
    args = parser.parse_args()
    times = json.loads((args.folder/"times.json").read_text())
    net = None if args.cached else _network()
    images = []
    for fid in sorted(map(int, times)):
        with Image.open(args.folder/f"{fid}.png") as src:
            frame = VideoFrame(fid, times[str(fid)], src.convert("RGB"))
        path = args.folder/f"{fid}.proposals.json"
        if args.cached:
            boxes = json.loads(path.read_text())
        else:
            boxes = proposals(net, np.asarray(frame.image))
            path.write_text(json.dumps(boxes))
        images.append((frame, boxes))
    with args.labels.open(encoding="utf-8-sig", newline="") as stream:
        refs = list(csv.DictReader(stream))
    print(json.dumps(compare(images, refs, args.height), indent=2))


if __name__ == "__main__":
    main()
