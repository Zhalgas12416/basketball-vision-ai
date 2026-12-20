"""Local diagnostics for frozen primary-policy rows, including missed references."""
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from identification.team_metrics import TEAMS, STATES
from visualization.team_debug import BG, COLORS, GRID, INK, MUTED, RED, _save, _text

BLUE = (255, 174, 95)
GOLD = COLORS["B"]
GREEN = COLORS["A"]


def _points(box):
    x, y, r, b = np.rint(box).astype(int)
    return (x, y), (r, b)


def _frame(path, rows):
    src = cv2.imread(str(path))
    if src is None:
        raise ValueError(f"Missing or unreadable frame {path}")
    h, w = src.shape[:2]
    canvas = np.full((max(h+124, 115+len(rows)*27), w+690, 3), BG, np.uint8)
    panel = canvas[62:h+62, :w]
    panel[:] = src
    first = rows[0]
    _text(canvas, 24, 39, f"{first['clip_id']}    /    Frame {first['frame_id']}    /    {first.get('split')}", INK, .8)
    for dx, label in [(18,"No."), (68,"Ref."), (180,"Prediction"), (313,"Score"), (404,"Active"), (480,"Outcome")]:
        _text(canvas, w+dx, 38, label, MUTED, .56)
    _text(canvas, 20, h+100, "White = reference    /    Colour = detection    /    Yellow = uniform region    /    Red = error or missed player", INK, .63)
    for i, row in enumerate(rows, 1):
        ref, det = row.get("reference_box"), row.get("box")
        truth, pred = row.get("truth"), row.get("team") or "MISSING"
        issue = (truth in TEAMS and truth != pred) or (truth == "NONPLAYER" and pred in TEAMS)
        color = RED if issue else COLORS.get(pred, MUTED)
        if det is not None:
            cv2.rectangle(panel, *_points(det), color, 4)
        if ref is not None:
            if issue and det is None:
                cv2.rectangle(panel, *_points(ref), RED, 4)
            cv2.rectangle(panel, *_points(ref), INK, 1)
        if row.get("region") is not None:
            cv2.rectangle(panel, *_points(row["region"]), (10, 245, 255), 1)
        if det is not None or ref is not None:
            (x, y), _ = _points(det if det is not None else ref)
            y = max(22, y)
            cv2.rectangle(panel, (x, y-21), (x+31, y), BG, -1)
            _text(panel, x+3, y-5, i, color, .52)
        conf, active = row.get("confidence"), row.get("active")
        outcome = str(row.get("failure") or "-").replace("_", " ")
        cells = [(18, i), (68, truth or "-"), (180, pred),
                 (313, f"{conf:.0%}" if conf is not None else "-"),
                 (404, "-" if active is None else "yes" if active else "no"),
                 (480, outcome[:23])]
        for dx, value in cells:
            _text(canvas, w+dx, 52+27*i, value, color if issue or dx == 180 else INK, .47)
    return canvas


def _accuracy(rows, field="team"):
    values = [r.get(field) == r["truth"] for r in rows]
    return sum(values)/len(values) if values else None


def _bar(page, x, y, rate, color, width=230):
    cv2.rectangle(page, (x, y-13), (x+width, y), GRID, -1)
    if rate is None:
        _text(page, x+width+12, y, "-", MUTED)
        return
    if rate > 0:
        cv2.rectangle(page, (x, y-13), (x+round(width*rate), y), color, -1)
    _text(page, x+width+12, y, f"{rate:.1%}", color)


def _curve(page, x, y, title, axes, pairs, diagonal=False):
    w, h = 414, 226
    _text(page, x-28, y-26, title, INK, .67)
    for i in range(5):
        u, v = x+w*i//4, y+h*i//4
        cv2.line(page, (u, y), (u, y+h), GRID)
        cv2.line(page, (x, v), (x+w, v), GRID)
        _text(page, u-8, y+h+22, i*25, MUTED, .45)
        _text(page, x-38, v+5, 100-i*25, MUTED, .45)
    if diagonal:
        cv2.line(page, (x, y+h), (x+w, y), MUTED, 1, cv2.LINE_AA)
    for a, b in pairs:
        cv2.circle(page, (x+round(w*a), y+h-round(h*b)), 5, GREEN, -1, cv2.LINE_AA)
    if not pairs:
        _text(page, x+68, y+110, "No scored observations", MUTED)
    _text(page, x, y+h+50, axes, MUTED, .5)


def _curves(rows):
    # Only remove existing assignments at stricter cutoffs. Tied scores enter together.
    by_score, bins = defaultdict(list), defaultdict(list)
    for r in rows:
        if r.get("team") in TEAMS and r.get("confidence") is not None:
            by_score[r["confidence"]].append(r["team"] == r["truth"])
        if r.get("p_a") is not None:
            p = r["p_a"]
            bins[min(9, int(p*10))].append((p, r["truth"] == "A"))
    n = correct = 0
    curve = []
    for score in sorted(by_score, reverse=True):
        n += len(by_score[score])
        correct += sum(by_score[score])
        curve.append((n/len(rows), correct/n))
    reliability = [np.mean(group, axis=0) for group in bins.values()]
    return curve, reliability


def _summary(rows, split):
    players = [r for r in rows if r.get("truth") in TEAMS]
    matched = [r for r in players if r.get("box") is not None]
    games = sorted({r["clip_id"] for r in rows})
    failures = Counter(str(r.get("failure") or "unresolved") for r in players
                       if r.get("team") != r["truth"])
    page = np.full((max(1580, 1190+32*len(failures), 1350+42*max(len({r.get(k) for r in players}) for k in ("blur","visibility"))), 1680, 3), BG, np.uint8)
    _text(page, 45, 54, f"TEAM CLASSIFICATION    /    {split.upper()}    /    SKIN EXCLUSION", INK, .93)
    _text(page, 45, 92, f"{len(players)} player references    /    {len(matched)} matched    /    Fixed A and B labels    /    Abstentions count as misses", MUTED, .62)
    for x, title in [(45,"Game"),(248,"Matched / all"),(454,"Oracle accuracy"),(805,"Matched accuracy"),(1156,"End-to-end accuracy"),(1507,"Kit distance")]:
        _text(page, x, 146, title, MUTED, .59)
    for i, game in enumerate(games + [None]):
        sub = [r for r in players if game is None or r["clip_id"] == game]
        det = [r for r in sub if r.get("box") is not None]
        y = 184+37*i
        _text(page, 45, y, game or "Pooled")
        _text(page, 248, y, f"{len(det)} / {len(sub)}")
        _bar(page, 454, y, _accuracy(sub, "oracle_team"), BLUE)
        _bar(page, 805, y, _accuracy(det), GREEN)
        _bar(page, 1156, y, _accuracy(sub), GOLD)
        centers = next((r["prototypes"] for r in rows if r["clip_id"] == game and r.get("prototypes") is not None), None)
        if centers is not None:
            a, b = np.asarray(centers)
            _text(page, 1507, y, f"{np.linalg.norm(a-b):.3f}")
    _text(page, 45, 540, "Accuracy includes abstentions    |    Kit distance = Euclidean separation of the fitted HSV centres", MUTED, .56)
    precision, reliability = _curves(matched)
    _curve(page, 80, 632, "Retained assignments", "Coverage (%)   /   Precision (%)", precision)
    _curve(page, 634, 632, "Team A reliability", "Mean A score (%)   /   Observed A frequency (%)", reliability, True)
    _text(page, 1138, 606, "End-to-end accuracy by box height", INK, .67)
    for i, (lo, hi) in enumerate([(0,80), (80,120), (120,180), (180,250), (250,float("inf"))]):
        sub = [r for r in players if r.get("reference_box") is not None and lo <= r["reference_box"][3]-r["reference_box"][1] < hi]
        y = 659+i*46
        label = f"{lo} to <{hi}" if i<4 else "250+"
        _text(page, 1138, y, f"{label} px  ({len(sub)})", MUTED, .53)
        _bar(page, 1328, y, _accuracy(sub), GOLD, 198)
    _text(page, 45, 997, "Confusion matrix    /    Reference rows, prediction columns", INK, .66)
    for j, pred in enumerate((*STATES,"MISSING")):
        x = 190+j*140
        _text(page, x, 1045, pred, MUTED, .52)
        for i, truth in enumerate((*TEAMS,"NONPLAYER")):
            y = 1090+i*45
            sub = [r for r in rows if r.get("truth")==truth]
            count = sum((r.get("team") or "MISSING")==pred for r in sub)
            if not j:
                _text(page, 45, y, truth)
            _text(page, x, y, count, GREEN if pred==truth else RED if count else MUTED)
    _text(page, 1138, 997, "Player failures    /    Counts", INK, .66)
    for i,(cause,n) in enumerate(failures.most_common()):
        _text(page, 1138, 1045+32*i, cause.replace("_"," ")[:36], MUTED, .54)
        _text(page, 1560, 1045+32*i, n, RED)
    for x, key in [(45,"visibility"), (595,"blur")]:
        _text(page, x, 1270, "End-to-end accuracy by "+key, INK, .66)
        values = sorted({r.get(key) or "unknown" for r in players})
        for i, value in enumerate(values):
            y = 1320+42*i
            sub = [r for r in players if (r.get(key) or "unknown")==value]
            _text(page, x, y, f"{value} ({len(sub)})", MUTED, .52)
            _bar(page, x+182, y, _accuracy(sub), GOLD, 225)
    # Remove unused game rows on smaller per-split sheets.
    return np.vstack((page[:223+37*len(games)], page[500:]))


def render(out: Path, rows: list[dict], images: dict):
    """Write local comparison frames and pooled and split dashboards for evaluation rows."""
    frames, splits = defaultdict(list), defaultdict(list)
    for row in rows:
        frames[row["clip_id"],row["frame_id"]].append(row)
        splits[row.get("split") or "unassigned"].append(row)
    directory = Path(out)/"frames"
    directory.mkdir(exist_ok=True, parents=True)
    for key, group in frames.items():
        clip, fid = key
        _save(directory/f"{clip}_{fid}.jpg", _frame(images[key], group))
    for split, group in [("all",rows), *splits.items()]:
        _save(Path(out)/f"summary_{split}.png", _summary(group,split))
