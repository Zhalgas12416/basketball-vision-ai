"""Clip-local jersey routing over ordered (frame, temporary ID) -> RGB crop pairs."""
from collections import defaultdict
from dataclasses import dataclass, field
from time import perf_counter

from configs import config as c
from identification.jersey_ocr import template_evidence, vote
from identification.jersey_quality import assess
from identification.track_stitcher import segment, stitch


@dataclass(frozen=True)
class Policy:
    reader: str = "hybrid"
    detail: float = c.JERSEY_MIN_DETAIL
    correlation: float = c.JERSEY_MIN_CORRELATION
    margin: float = c.JERSEY_MIN_MARGIN
    floor: float = 0.
    temporal: str = "off"
    top: int = 0


@dataclass
class Evidence:
    readings: dict = field(default_factory=dict)
    recent: dict = field(default_factory=dict)
    confirmed: str | None = None
    last_seen: float | None = None
    last_support: float | None = None
    start: int = 0

    def check(self, now, occluded, mode):
        gap = self.last_seen is not None and now-self.last_seen > c.JERSEY_RECHECK_GAP_S
        self.last_seen = now
        if mode == "off":
            return "eligible"
        if gap or occluded:
            self.recent.clear()
            self.confirmed = None
            return "occlusion" if occluded else "gap"
        if self.confirmed is None:
            return "acquire"
        period = c.JERSEY_RECHECK_S
        if mode == "adaptive":
            count = sum(x == self.confirmed for x in self.recent.values())
            period = min(c.JERSEY_RECHECK_MAX_S, period * count / c.JERSEY_MIN_VOTES)
        if now-self.last_support < period - 1e-6:
            return "early_stop"
        self.confirmed = None
        self.recent.clear()
        return "expired"

    def observe(self, fid, now, digits, mode):
        if digits is None:
            return "abstain"
        if fid in self.readings:
            raise ValueError("Duplicate vote")
        prior = self.confirmed
        conflict = False
        if mode != "off":
            prior_winner = prior or vote(self.readings)
            if prior_winner is not None and prior_winner != digits:
                # A disputed prefix must not label the replacement player.
                self.readings.clear()
                self.recent.clear()
                self.start = fid
                conflict = True
        self.readings[fid] = digits
        self.recent[fid] = digits
        if mode != "off" and len(self.recent) > c.JERSEY_ROUTE_WINDOW:
            self.recent.pop(next(iter(self.recent)))
        self.confirmed = vote(self.recent)
        if self.confirmed == digits:
            self.last_support = now
        if conflict:
            return "conflict_reopen"
        if self.confirmed and self.confirmed != prior:
            return "confirmed"
        return "support" if self.confirmed else "pending"


def evidence(crops):
    return {key: (*template_evidence(*crop), assess(crop[0])[0])
            for key, crop in crops.items()}


def route(parts, teams, crops, policy, *, reader=None, cached=None, features=None,
          occlusions=(), timing=None, reserved=None):
    """Batch across fragments. Flush before the same fragment needs its next decision."""
    rows = {(r.frame_id, r.temp_track_id): (i, r.timestamp_s)
            for i, group in parts.items() for r in group}
    states = defaultdict(Evidence)
    if features is None:
        features = {} if policy.reader == "vlm" else evidence(crops)
    selected = set(crops)
    if policy.top:
        selected.clear()
        grouped = defaultdict(list)
        for k in crops:
            grouped[rows[k][0]].append(k)
        for group in grouped.values():
            selected.update(sorted(group, key=lambda k: (-features[k][3], k))[:policy.top])
    log, pending = {}, []
    batches = 0

    def finish(key, answer):
        i, now = rows[key]
        state = states[i]
        event = state.observe(key[0], now, answer, policy.temporal)
        log[key].update(answer=answer, event=event, confirmed=state.confirmed)

    def flush():
        nonlocal batches
        if not pending:
            return
        batches += 1
        answers = ([cached[k] for k in pending] if cached is not None
                   else reader([crops[k][0] for k in pending]))
        for k, answer in zip(pending, answers, strict=True):
            log[k].update(raw=answer, batch=batches, available_s=rows[pending[-1]][1])
            if policy.reader == "hybrid" and answer not in {d for d, _, _ in crops[k][2]}:
                log[k]["rejection"] = "outside_kit" if answer else "invalid_output"
                answer = None
            finish(k, answer)
        pending.clear()

    for key in crops:
        i, now = rows[key]
        if policy.temporal != "off" and any(rows[k][0] == i for k in pending):
            flush()
        new = i not in states
        status = states[i].check(now, key in occlusions, policy.temporal)
        best, corr, margin, detail = features.get(key, (None,)*4)
        item = log[key] = dict(segment=i, timestamp_s=now, available_s=now, new_segment=new,
                               check=status, candidate=best, correlation=corr, margin=margin,
                               detail=detail, batch=None, raw=None, rejection=None)
        answer = None
        if policy.reader == "vlm":
            item["action"] = "vlm"
        elif corr is not None and corr >= policy.correlation and margin >= policy.margin:
            item["action"] = "template"
            answer = best
        elif policy.reader == "template":
            item["action"] = "template_abstain"
        elif status == "early_stop":
            item["action"] = "skip_confirmed"
        elif key not in selected:
            item["action"] = "skip_rank"
        elif detail < policy.detail:
            item["action"] = "low_detail"
        elif (corr or 0.) < policy.floor:
            item["action"] = "weak_match"
        else:
            item["action"] = "fallback"
        if item["action"] in ("vlm", "fallback"):
            pending.append(key)
            if len(pending) >= c.JERSEY_BATCH_SIZE:
                flush()
        else:
            finish(key, answer)
    flush()
    if policy.temporal == "off":
        # Preserve legacy batching while replaying vote events in source order.
        states.clear()
        for k, item in log.items():
            finish(k, item["answer"])
    start = perf_counter()
    fragments = []
    for i, state in states.items():
        tail = [r for r in parts[i] if r.frame_id >= state.start]
        frag = segment(tail, teams[i], state.readings)
        if frag:
            fragments.append(frag)
    mapping, conflicts = stitch(fragments, reserved if reserved is not None else {k[1] for k in rows})
    for k, item in log.items():
        item["identity"] = mapping.get(k)
    if timing is not None:
        timing["final_vote_stitch_s"] = perf_counter() - start
    return log, mapping, conflicts

def interruptions(parts, crops):
    """Flag first observed sample after a player overlap, including intervening frames."""
    by_frame = defaultdict(list)
    for part, group in parts.items():
        for row in group:
            by_frame[row.frame_id].append((part, row))
    blocked, flags = set(), set()
    for fid in sorted(by_frame):
        group = by_frame[fid]
        for index, (part, row) in enumerate(group):
            x, y, r, b = row.bbox_xyxy
            for other, peer in group[index+1:]:
                l, t, u, v = peer.bbox_xyxy
                area = max(0, min(r, u)-max(x, l))*max(0, min(b, v)-max(y, t))
                if area > c.TEAM_MAX_IOU*((r-x)*(b-y)+(u-l)*(v-t)-area):
                    blocked.update((part, other))
        for part, row in group:
            key = fid, row.temp_track_id
            if key in crops and part in blocked:
                flags.add(key)
                blocked.remove(part)
    return flags
