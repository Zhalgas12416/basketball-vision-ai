"""Timestamp-spaced evidence for unresolved tracks, preserving prior jersey decisions."""
from collections import Counter, defaultdict
import numpy as np

from adapters.base_tracker import Observation
from adapters.player_recovery import box
from configs import player_recovery as cfg
from identification.track_stitcher import Segment, split_track, stitch


def independent(a,b):
    x,y = (np.frombuffer(r["signature"],np.uint8).astype(float) for r in (a,b))
    return np.abs(x-y).mean() >= cfg.MIN_CHANGE


def contrast(row):
    if not row.get("signature"):
        return 0.
    upper = np.frombuffer(row["signature"],np.uint8).reshape(24,20)[5:15]
    return float(np.percentile(upper,98)-np.median(upper))


def resolve(rows, minimum=cfg.MIN_VOTES, weighted=True, distinct=True, floor=cfg.CONTRAST,
            single_minimum=None, all_windows=False):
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
        for group in split_track(obs):
            history,accepted = [],[]
            prior = set()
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
                votes = Counter()
                reads = defaultdict(list)
                for r in history:
                    if team==r["team"]:
                        digits = r["number_read"]
                        votes[digits] += r["read_score"] if weighted else 1.
                        reads[digits].append(r)
                if not votes:
                    continue
                supported = {
                    digits for digits, hits in reads.items()
                    if len(hits) >= (single_minimum if single_minimum and len(digits) == 1 else minimum)
                }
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
            if len(identities)==1:
                team,number,first,last,share = accepted[-1]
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
                              evidence="conflict" if len(identities)>1 else
                              "supported" if identities else "abstain",
                              candidates=sorted(f"{k}#{n}" for k,n in identities)))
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
