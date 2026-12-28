"""Offline C.2S acquisition evidence. No state or event writes."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from types import SimpleNamespace

import pyarrow.parquet as pq

from configs import config
from events.possession import ball_evidence


@dataclass(frozen=True)
class Person:
    temp: str
    team: str | None
    eligible: bool
    bbox_xyxy: tuple

    @property
    def temp_track_id(self):
        return self.temp

    @property
    def label(self):
        return "player" if self.eligible else "referee"


@dataclass(frozen=True)
class Tick:
    clip: str
    frame: int
    time: float
    anchor: str | None
    people: tuple
    xy: tuple | None
    source: str
    accepted: bool
    cut: bool = False
    assigned: bool = False


def measure(row):
    if len({p.temp for p in row.people}) != len(row.people):
        return "INVALID", None
    if row.xy is None and not row.accepted and row.source in ("MISSING", "PREDICTED"):
        return "GAP", None
    if (
        not row.accepted
        or row.source != "DETECTED"
        or row.xy is None
        or not all(map(isfinite, row.xy))
    ):
        return "INVALID", None
    # ball_evidence consumes only a centre. No inferred ball extent.
    return ball_evidence(row.people, SimpleNamespace(bbox_xyxy=row.xy * 2), ())


def continuous(window, owner):
    first = window[0]
    if not first.anchor or not 0 < window[-1].time - first.time <= 0.120000001:
        return False
    prior = team = box = None
    for row in window:
        player = next((p for p in row.people if p.temp == owner), None)
        if (
            not player
            or not player.eligible
            or player.team not in ("A", "B")
            or row.anchor != first.anchor
            or row.clip != first.clip
            or row.cut
            or row.assigned
        ):
            return False
        l, t, r, b = player.bbox_xyxy
        if prior and (
            row.frame != prior.frame + 1
            or not row.time > prior.time
            or player.team != team
            or max(box[0], l) >= min(box[2], r)
            or max(box[1], t) >= min(box[3], b)
        ):
            return False
        prior, team, box = row, player.team, player.bbox_xyxy
    return True


def proposals(rows):
    history = deque(maxlen=4)
    for row in rows:
        state, owner = measure(row)
        history.append((row, state, owner))
        if state != "NEAR" or not owner:
            continue
        for n in (3, 4):
            if len(history) < n:
                continue
            block = list(history)[-n:]
            if block[0][2] != owner:
                continue
            mid = block[1:-1]
            if n == 3 and mid[0][2] == owner:
                reason = "streak"
            elif all(state == "GAP" for _, state, _ in mid):
                reason = "gap"
            else:
                continue
            if continuous([r for r, _, _ in block], owner):
                yield (
                    row.frame,
                    owner,
                    next(p.team for p in row.people if p.temp == owner),
                    reason,
                )
                break


def require(ok, why):
    if not ok:
        raise ValueError(why)


def digest(f):
    with f.open("rb") as data:
        return hashlib.file_digest(data, "sha256").hexdigest()


def pinned(path, pin):
    require(path.suffix == ".json" and digest(path) == pin, "Wrong JSON pin")
    return json.loads(path.read_bytes().decode("utf-8-sig"))


def load(manifest, pin, analytics, perception):
    inputs = pinned(manifest, pin)["recording_and_cache_inputs"]

    def table(root, name, fields):
        file = (root / (name + ".parquet")).resolve()
        matches = [r for r in inputs if Path(r["path"]).resolve() == file]
        require(
            len(matches) == 1
            and file.stat().st_size == matches[0]["bytes"]
            and digest(file) == matches[0]["sha256"],
            "Unpinned cache",
        )
        return pq.read_table(file, columns=fields.split()).to_pylist()

    keys = "clip_id frame_id timestamp_s "
    boxes = keys + "temp_track_id team x1 y1 x2 y2 "
    timeline = table(analytics, "timeline", keys + "state controller")
    balls = table(
        analytics, "ball_trajectory", keys + "accepted raw_u raw_v provenance"
    )
    cameras = table(analytics, "camera_geometry", "frame_id timestamp_s anchor_id")
    players = table(analytics, "players", boxes + "persistent_id")
    roles = table(perception, "team_timeline", boxes + "active")

    def key(r):
        return r["clip_id"], r["frame_id"], r["timestamp_s"]

    def box(r):
        return tuple(r[k] for k in ("x1", "y1", "x2", "y2"))

    lookup = {(key(r), r["temp_track_id"]): r for r in players}
    require(len(lookup) == len(players), "Duplicate player")
    groups = defaultdict(dict)
    names = {}
    for r in roles:
        k = key(r)
        tid = r["temp_track_id"]
        require(tid and tid not in groups[k], "Duplicate/missing role ID")
        active = r["active"] is True
        p = lookup.pop((k, tid), None)
        team = r["team"] if r["team"] in ("A", "B") else None
        require(
            active == (p is not None)
            and (not active or (box(p) == box(r) and p["team"] == team)),
            "Role mismatch",
        )
        if active:
            names[r["frame_id"], tid] = p["persistent_id"]
        groups[k][tid] = Person(tid, team, active, box(r))
    require(not lookup, "Unmatched analytics players")
    ticks = []
    for r, b, c in zip(timeline, balls, cameras, strict=True):
        k = key(r)
        require(
            k == key(b) and k[1:] == (c["frame_id"], c["timestamp_s"]),
            "Misaligned clock",
        )
        xy = b["raw_u"], b["raw_v"]
        require((xy[0] is None) == (xy[1] is None), "Partial raw position")
        ticks.append(
            Tick(
                *k,
                c["anchor_id"],
                tuple(groups.pop(k, {}).values()),
                None if xy[0] is None else xy,
                b["provenance"],
                b["accepted"],
                assigned=r["controller"] is not None or r["state"] == "PLAYER_CONTROL",
            )
        )
    require(
        not groups
        and len({r.frame for r in ticks}) == len(ticks)
        and len({r.clip for r in ticks}) == 1,
        "Unexpected frame cohort",
    )
    return ticks, timeline, names


def evaluate(ticks, timeline, names, references, pin):
    require(
        (config.CONTROL_RADIUS, config.CONTROL_MARGIN, config.CONTROL_LOCK_FRAMES)
        == (0.32, 0.06, 5),
        "FSM drift",
    )
    before = json.dumps(timeline, sort_keys=True)
    reviews = {i: (owner, team, reason) for i, owner, team, reason in proposals(ticks)}
    require(before == json.dumps(timeline, sort_keys=True), "Baseline mutated")
    # Open the selected controls only after scanning the whole cache.
    samples = pinned(references, pin)["native_samples"]
    frozen = {r["frame_id"]: r for r in timeline}
    observed = {r.frame: r for r in ticks}
    require(
        len(samples) == len({r["frame_id"] for r in samples}), "Duplicate reference"
    )
    totals = Counter()
    for s in samples:
        i = s["frame_id"]
        r = frozen[i]
        tick = observed[i]
        require(
            s["state"] == r["state"]
            and s["assigned_control"] == tick.assigned
            and s["accepted_ball"] == tick.accepted,
            "Frozen sample mismatch",
        )
        label = s["identity_reference"]
        group = "loose" if label is None else r["state"]
        totals[group] += 1
        totals["assigned"] += int(tick.assigned)
        totals[group + "_reviews"] += int(i in reviews)
        totals["evidence_" + measure(tick)[0]] += 1
        if i in reviews and label:
            tid, team, reason = reviews[i]
            totals[reason] += 1
            totals["team_agreement"] += int(team == label.split("#")[0])
            name = names.get((i, tid))
            totals[
                "unnamed"
                if not name
                else "name_agreement"
                if name == label
                else "name_conflict"
            ] += 1
    require(
        [totals[k] for k in ("PENDING", "MISSING", "UNASSIGNED", "loose", "assigned")]
        == [3, 6, 3, 4, 0]
        and len(samples) == 16,
        "Unexpected frozen controls",
    )
    return {
        "timeline_rows": len(ticks),
        "assigned_rows": sum(r.assigned for r in ticks),
        "all_review_rows_ungraded": len(reviews),
        "selected": dict(totals),
        "sample_gate": totals["PENDING_reviews"] >= 1 and totals["loose_reviews"] == 0,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("manifest", "analytics", "perception", "references"):
        parser.add_argument("--" + arg, type=Path, required=True)
    for arg in ("manifest-sha256", "references-sha256"):
        parser.add_argument("--" + arg, required=True)
    args = parser.parse_args()
    data = load(args.manifest, args.manifest_sha256, args.analytics, args.perception)
    print(
        json.dumps(
            evaluate(*data, args.references, args.references_sha256),
            sort_keys=True,
            indent=2,
        )
    )
