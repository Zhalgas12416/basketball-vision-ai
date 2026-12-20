"""Offline jersey recovery for dark and white/green kits on native boxes."""
from collections import defaultdict

import cv2
import numpy as np

from adapters.player_recovery import box, iou
from configs import config, player_recovery as cfg
from identification.light_jersey import read_light
from identification.recovery_identity import resolve
from identification.recovery_jersey import _candidate, _library
from identification.team_consensus import classify


def read_dark_pair(crop, templates, minimum=.82, margin=.04):
    """Expand the brightness search only for two aligned, complete glyphs."""
    h, w = crop.shape[:2]
    if h < 88 or w < 20:
        return None, 0., 0.
    gray = cv2.cvtColor(crop[:int(.55*h)], cv2.COLOR_BGR2GRAY)
    torso = gray[int(.14*h):int(.31*h), w//5:4*w//5]
    if np.median(gray) > 110 or np.percentile(torso, 98)-np.median(torso) < cfg.CONTRAST:
        return None, 0., 0.
    votes = [_candidate(gray, h, k, templates) for k in range(70, 165, 10)]
    # Oblique views can place both digits in overlapping axis-aligned boxes.
    for shear in (-.32, -.20, .20, .32):
        transform = np.float32([[1, shear, -shear*.24*h], [0, 1, 0]])
        upright = cv2.warpAffine(gray, transform, (w, len(gray)))
        votes.extend(_candidate(upright, h, k, templates) for k in range(100, 141, 10))
    pairs = [v for v in votes if v and len(v[2]) == 2 and v[0] >= minimum and v[1] >= margin]
    if len({v[2] for v in pairs}) != 1:
        return None, 0., 0.
    score, gap, digits = max(pairs)
    return digits, score, gap


def refine(rows, crops, minimum=config.JERSEY_MIN_VOTES):
    """Aligned N rows and N BGR arrays. Preserve input evidence and live identities."""
    if len({r["clip_id"] for r in rows}) != 1 or minimum < 2:
        raise ValueError("Expected one clip and at least two votes")
    if any(a["timestamp_s"] > b["timestamp_s"] for a, b in zip(rows, rows[1:])):
        raise ValueError("Expected chronological tracks")
    teams = classify(rows, crops)
    templates = _library()
    output, evidence = [], []
    peers = defaultdict(list)
    for row, team in zip(rows, teams):
        peers[row["frame_id"], team].append(row)
    for row, team, part in zip(rows, teams, crops, strict=True):
        official = row.get("role") in ("referee", "official")
        pid = row["temp_track_id"] if official else row["player_id"]
        result = dict(row, team=team, player_id=pid, kit_read=None, kit_score=None,
                      kit_margin=None, kit_vote=False, kit_share=None)
        output.append(result)
        crowded = any(other is not row and iou(box(row), box(other)) >= .25
                      for other in peers[row["frame_id"], team])
        result["kit_crowded"] = crowded
        item = dict(row, prior_id=pid, prior_team=team, number_read=None)
        evidence.append(item)
        if (crowded or team not in ("A", "B") or "#" in pid or
                row["provenance"] not in ("DETECTED", "RECOVERED")):
            continue
        digits, score, gap = read_dark_pair(part, templates) if team == "A" else read_light(part)
        if not digits:
            continue
        result.update(kit_read=digits, kit_score=score, kit_margin=gap)
        region = part[:len(part)//2] if team == "A" else part[:int(.72*len(part))]
        small = cv2.resize(region, (20, 24), interpolation=cv2.INTER_AREA)
        item["signature"] = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).tobytes()
        item.update(number_read=digits, read_score=score)

    resolve(evidence, minimum=minimum, floor=0., single_minimum=max(minimum, cfg.MIN_VOTES),
            all_windows=True)
    # A number may propagate in either direction within a continuous box sequence.
    # An abrupt jump needs fresh evidence, even if the tracker kept its ID.
    support = defaultdict(set)
    previous = {}
    segments = defaultdict(int)
    for r, item in zip(output, evidence):
        key = r["temp_track_id"]
        if key in previous and iou(box(r), box(previous[key])) < .5:
            segments[key] += 1
        previous[key] = r
        r["kit_segment"] = segments[key]
        r["kit_vote"] = item["vote"]
        if item["vote"]:
            support[key, segments[key]].add(f'{r["team"]}#{r["kit_read"]}')
    for result, item in zip(output, evidence):
        local = support[result["temp_track_id"], result["kit_segment"]]
        proposed = item["player_id"].split("-")[0]
        if (local == {proposed} and not result["kit_crowded"]
                and item["player_id"] != result["player_id"] and result["team"] == item["team"]):
            result.update(player_id=item["player_id"], kit_share=item["identity_confidence"])
    return output
