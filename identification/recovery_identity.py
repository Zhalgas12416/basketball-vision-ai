"""Timestamp-spaced evidence for unresolved tracks, preserving prior jersey decisions."""
from collections import Counter, defaultdict
from itertools import combinations
import numpy as np

from adapters.base_tracker import Observation
from adapters.player_recovery import box, iou
from configs import player_recovery as cfg
from identification.track_stitcher import Segment, plausible, split_track, stitch


def independent(a,b):
    x,y = (np.frombuffer(r["signature"],np.uint8).astype(float) for r in (a,b))
    return np.abs(x-y).mean() >= cfg.MIN_CHANGE


def contrast(row):
    if not row.get("signature"):
        return 0.
    upper = np.frombuffer(row["signature"],np.uint8).reshape(24,20)[5:15]
    return float(np.percentile(upper,98)-np.median(upper))


def resolve(rows, minimum=cfg.MIN_VOTES, weighted=True, distinct=True, floor=cfg.CONTRAST,
            single_minimum=None, all_windows=False, _joined_tracks=(), *, guarded_readers=False):
    tracks, lookup, occupied = defaultdict(list),{},set()
    for r in rows:
        pid = r["temp_track_id"]
        fid = r["frame_id"]
        r["team"] = r["prior_team"]
        original = r["prior_id"]
        r.update(player_id=original,live_id=original,identity_confidence=None,vote=False)
        if "#" in original:
            occupied.add((fid,original.split("-")[0]))
            continue
        tracks[pid].append(Observation(r["clip_id"],fid,r["timestamp_s"],"player",box(r),
                                       "manual",temp_track_id=pid))
        lookup[fid,pid] = r
    segments,audit,shares = [],[],{}
    for pid,obs in tracks.items():
        groups = [obs] if pid in _joined_tracks else split_track(obs)
        for group in groups:
            history,accepted = [],[]
            prior = set()
            full_reads = defaultdict(list)
            identities = set()
            for item in group:
                t = item.timestamp_s
                row = lookup[item.frame_id,pid]
                team = row["team"]
                history = [r for r in history if t-r["timestamp_s"]<=cfg.WINDOW]
                number = row["number_read"]
                if (number and team and contrast(row)>=floor and row["provenance"] in ("DETECTED","RECOVERED")
                        and (not history or t-history[-1]["timestamp_s"]>=cfg.VOTE_SPACING-1e-7)
                        and (not distinct or all(independent(row,r) for r in history))):
                    history.append(row)
                    prior.add(number)
                    row["vote"] = True
                    if guarded_readers and len(number) == 2:
                        full_reads[team, number].append(row)
                votes = Counter()
                reads = defaultdict(list)
                for r in history:
                    if team==r["team"]:
                        digits = r["number_read"]
                        votes[digits] += r["read_score"] if weighted else 1.
                        reads[digits].append(r)
                if not votes:
                    continue
                supported = set()
                for digits, hits in reads.items():
                    required = minimum
                    if len(digits) == 1:
                        required = single_minimum or minimum
                        if guarded_readers and any(r.get("reader_method") != "light" for r in hits):
                            required = max(required, minimum + 1)
                    if len(hits) >= required:
                        supported.add(digits)
                if len(supported) > 1:
                    identities.update((team, digits) for digits in supported)
                winner,value = votes.most_common(1)[0]
                share = value/sum(votes.values())
                if (winner in supported and share>=cfg.MIN_SHARE and
                        not any(winner in alt and winner!=alt for alt in prior)):
                    identities.add((team, winner))
                    if len(identities) == 1:
                        hits = reads[winner]
                        row["live_id"] = f"{team}#{winner}"
                        accepted.append((team,winner,hits[0]["frame_id"],hits[-1]["frame_id"],share))
            partial_conflicts = set()
            if len(identities)==1:
                team,number,first,last,share = accepted[-1]
                if len(number) == 1:
                    partial_conflicts = {
                        (observed_team, digits) for (observed_team, digits), hits in full_reads.items()
                        if observed_team == team and number in digits
                        and any(independent(a, b) for a, b in combinations(hits, 2))
                    }
            if len(identities)==1 and not partial_conflicts:
                anchors = {(first, last)}
                if all_windows:
                    anchors.update((a[2], a[3]) for a in accepted)
                times = {lookup[k,pid]["timestamp_s"] for pair in anchors for k in pair}
                support = [x for x in group if lookup[x.frame_id,pid]["team"] in (None,team) and
                           any(abs(x.timestamp_s-t)<=cfg.WINDOW for t in times)]
                for x in support:
                    shares[x.frame_id,pid] = share
                segments.append(Segment(support,team,number,first,last))
            audit.append(dict(temp_track_id=pid,first=group[0].frame_id,last=group[-1].frame_id,
                              evidence="partial_number_conflict" if partial_conflicts else
                              "conflict" if len(identities)>1 else
                              "supported" if identities else "abstain",
                              candidates=sorted(f"{k}#{n}" for k,n in identities | partial_conflicts)))
    mapping,conflicts = stitch(segments,tracks)
    simultaneous = Counter((r["frame_id"],r["live_id"].split("-")[0]) for r in rows)
    for key,r in lookup.items():
        if simultaneous[r["frame_id"],r["live_id"]]>1:
            r["live_id"] = r["prior_id"]
        if key in mapping and (key[0],mapping[key].split("-")[0]) not in occupied:
            r["player_id"] = mapping[key]
            r["team"] = mapping[key].split("#")[0]
            r["identity_confidence"] = shares[key]
    return audit,conflicts


def observed_separately(left, right, other):
    """Confirm that a competing track was a different visible person on both sides."""
    by_frame = {r.frame_id: r for r in other}
    witnesses = []
    for side, edge in ((left, left[-1]), (right, right[0])):
        overlaps = [
            by_frame[r.frame_id] for r in side if r.frame_id in by_frame
            and abs(r.timestamp_s - edge.timestamp_s) <= .12
            and iou(r.bbox_xyxy, by_frame[r.frame_id].bbox_xyxy) <= .25
        ]
        if len(overlaps) < 2:
            return False
        witnesses.append(overlaps)
    bounds = witnesses[0][-1].frame_id, witnesses[1][0].frame_id
    through_gap = [r for r in other if bounds[0] <= r.frame_id <= bounds[1]]
    return len(list(split_track(through_gap))) == 1


def bridge_short_gaps(rows, *, max_gap=.40, guarded_readers=False):
    """Supplement the offline identity result on a uniquely supported same-track gap."""
    audit, conflicts = resolve(rows, guarded_readers=guarded_readers)
    tracks = defaultdict(list)
    for row in rows:
        key = row["temp_track_id"]
        tracks[key].append(Observation(row["clip_id"], row["frame_id"], row["timestamp_s"],
                                       "player", box(row), "manual", temp_track_id=key))
    lookup = {(r["temp_track_id"], r["frame_id"]): r for r in rows}
    joined = set()
    for key, track in tracks.items():
        fragments = list(split_track(track))
        if len(fragments) != 2 or any("#" in lookup[key, r.frame_id]["player_id"] for r in track):
            continue
        left, right = fragments
        a, b = left[-1], right[0]
        if b.timestamp_s - a.timestamp_s > max_gap or not plausible(left, right):
            continue
        items = [[lookup[key, r.frame_id] for r in fragment] for fragment in fragments]
        reads = [{(r["team"], r["number_read"]) for r in group if r["vote"]} for group in items]
        if len(reads[0]) != 1 or reads[0] != reads[1] or any(sum(r["vote"] for r in g) < 2 for g in items):
            continue
        team, number = next(iter(reads[0]))
        if any(r["team"] not in (None, team) or r["number_read"] not in (None, "", number)
               for group in items for r in group):
            continue
        competitor = any(
            a.timestamp_s < r.timestamp_s < b.timestamp_s
            and lookup[other, r.frame_id]["team"] in (None, team)
            and plausible(left, [r]) and plausible([r], right)
            for other, observations in tracks.items()
            if other != key and not observed_separately(left, right, observations)
            for r in observations
        )
        if not competitor:
            joined.add(key)

    if not joined:
        return audit, conflicts, []
    candidate = [dict(row) for row in rows]
    _, candidate_conflicts = resolve(candidate, _joined_tracks=joined, guarded_readers=guarded_readers)
    occupied = {(r["frame_id"], r["player_id"].split("-")[0]) for r in rows if "#" in r["player_id"]}
    changes = defaultdict(list)
    for original, amended in zip(rows, candidate, strict=True):
        identity = amended["player_id"]
        if (original["temp_track_id"] in joined and "#" in identity
                and original["prior_team"] == identity.split("#", 1)[0]):
            changes[original["temp_track_id"]].append((original, amended))
    applied = []
    for key, pairs in sorted(changes.items()):
        claims = {(new["frame_id"], new["player_id"].split("-")[0]) for _, new in pairs}
        if len(claims) != len(pairs) or claims & occupied:
            continue
        occupied.update(claims)
        applied.append(dict(temp_track_id=key, offline_rows_added=len(pairs)))
        for original, amended in pairs:
            original["player_id"] = amended["player_id"]
            original["identity_confidence"] = amended["identity_confidence"]
    return audit, max(conflicts, candidate_conflicts), applied
