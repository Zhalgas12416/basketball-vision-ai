"""Manual-only local drafts for the locked C.2I frame draw."""

import json
import os
import random
import tempfile
from collections import Counter
from copy import deepcopy
from pathlib import Path

from PIL import Image

from evaluation import prospective as p
from evaluation.prospective import require

ROLES = ("player", "referee", "bench", "spectator", "ambiguous")
SIZE = (1920, 1080)


class View:
    """Integer viewport over a 16:9 image. Pixel indices and box edges differ."""

    def __init__(self, w, h):
        self.w, self.h = w, h
        self.unit = max(1, min(w // 16, h // 9))
        self.width, self.height = 16 * self.unit, 9 * self.unit
        self.left, self.top = (w - self.width) // 2, (h - self.height) // 2
        self.x = self.y = 0
        self.factor = 1

    @property
    def crop(self):
        return (
            self.x,
            self.y,
            self.x + 1920 // self.factor,
            self.y + 1080 // self.factor,
        )

    def point(self, x, y, edge=False):
        dx, dy = x - self.left, y - self.top
        if not edge and not (0 <= dx < self.width and 0 <= dy < self.height):
            return None
        dx = max(0, min(self.width, dx))
        dy = max(0, min(self.height, dy))
        return self.x + dx * 120 // (self.unit * self.factor), self.y + dy * 120 // (
            self.unit * self.factor
        )

    def screen(self, u, v):
        k = self.unit * self.factor / 120
        return self.left + (u - self.x) * k, self.top + (v - self.y) * k

    def zoom(self, x, y, factor):
        pos = self.point(x, y)
        if pos is None:
            return
        factor = max(1, min(8, factor))
        self.factor = factor
        self.x = max(
            0,
            min(
                1920 - 1920 // factor,
                pos[0] - (x - self.left) * 120 // (self.unit * factor),
            ),
        )
        self.y = max(
            0,
            min(
                1080 - 1080 // factor,
                pos[1] - (y - self.top) * 120 // (self.unit * factor),
            ),
        )


def atomic(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        f.write(json.dumps(data, ensure_ascii=False, allow_nan=False).encode())
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def verify_game(path, sample, save):
    wanted = {f["frame"]: f["source_pts"] for f in sample["frames"]}
    count = 0
    for i, pts, tb, frame in p.video(path):
        require(i == count and tb == sample["time_base"], "Time base or frame drift")
        count += 1
        if i in wanted:
            require(pts == wanted.pop(i), "Source timestamp mismatch")
            im = frame.to_image()
            require(im.size == SIZE, "Unexpected frame dimensions")
            save(i, im)
    require(not wanted and count == sample["frame_count"], "Missing frames")
    require(p.digest(path) == sample["sha256"], "Recording changed during decoding")


def schedule(g, s, seed):
    # Verify only. Never change the draw, even if a frame is unlabelable.
    n, m = g["ball_frames"], g["player_frames"]
    lo, hi = p.D["player_frames_per_game"]
    require(
        type(n) is int
        and type(m) is int
        and lo <= m <= hi
        and m <= n <= s["frame_count"],
        "Invalid quotas",
    )
    order = random.Random(str(seed) + ":" + g["sha256"]).sample(
        range(s["frame_count"]), n
    )
    roles = set(order[:m])
    require(
        len(s["frames"]) == n
        and (s["width"], s["height"]) == SIZE
        and s["game_id"] == g["game_id"]
        and s["sha256"] == g["sha256"],
        "Wrong game",
    )
    last = None
    for i, f in zip(sorted(order), s["frames"], strict=True):
        require(
            set(f) == {"frame", "source_pts", "players"}
            and type(f["frame"]) is int
            and f["frame"] == i
            and f["players"] is (i in roles)
            and type(f["source_pts"]) is int
            and (last is None or f["source_pts"] > last),
            "Wrong draw or PTS",
        )
        last = f["source_pts"]


def validate(row, f):
    keys = {"frame", "source_pts"}
    require(all(row[k] == f[k] for k in keys), "Draft frame mismatch")
    if "state" in row:
        p.validate_ball(row)
        keys.add("state")
        if row["state"] in ("visible", "partial"):
            keys.update(("u", "v"))
    if f["players"]:
        keys.update(("truth", "exhaustive"))
        require(type(row["exhaustive"]) is bool, "Invalid review")
        p.validate_roles(row["truth"])
        for r in row["truth"]:
            allowed = {"box", "role"}
            if r["role"] == "player":
                allowed.update(("inbound", "boundary"))
            require(set(r) == allowed, "Unexpected role fields")
    require(set(row) == keys, "Unexpected draft fields")


def unlabelled(path, cfg):
    for game in cfg["games"]:
        require(
            not game.get("labels_sha256")
            and not (game.get("labels") and (path.parent / game["labels"]).exists()),
            "Existing labels. Use an unlabelled manifest.",
        )
        require(
            not {"predictions", "truth", "auto_labels", "proposals"}.intersection(game),
            "Unexpected predictions or labels",
        )


def sources(path):
    require(
        path.is_relative_to(Path("runs").resolve()), "Use an ignored manifest in runs/"
    )
    cfg = p.read(path)
    require(
        cfg["version"] in (1, 2)
        and type(cfg["seed"]) is int
        and len(cfg["games"]) >= p.D["new_games_min"],
        "Need three independent games",
    )
    unlabelled(path, cfg)
    if cfg["version"] == 2:
        p.registry(path.parent, cfg)
        return cfg
    for game in cfg["games"]:
        if not game.get("sha256"):
            game["sha256"] = p.digest(p.checked_path(path.parent, game["video"]))
    if not cfg.get("history_sha256") and cfg.get("history_complete") is True:
        cfg["history_sha256"] = p.digest(p.checked_path(path.parent, cfg["history"]))
    p.registry(path.parent, cfg)
    return cfg


def freeze(path):
    path = Path(path).resolve()
    cfg = sources(path)
    dest = (path.parent / cfg["selection"]).resolve()
    require(
        dest.is_relative_to(path.parent)
        and not dest.exists()
        and not cfg.get("selection_sha256"),
        "Refusing to replace an existing draw",
    )
    for game in cfg["games"]:
        require(not game.get("labels_sha256"), "Already labeled")
    # The unchanged official sampler reads a temporary, hash-completed copy.
    with tempfile.NamedTemporaryFile(
        dir=path.parent, suffix=".json", delete=False, mode="w", encoding="utf8"
    ) as f:
        json.dump(cfg, f)
    scratch = Path(f.name)
    try:
        p.prepare(scratch, planning=True)
    finally:
        scratch.unlink()


class Session:
    def __init__(self, path, annotator, progress=lambda _: None):
        self.path = Path(path).resolve()
        self.root = self.path.parent
        require(
            self.root.is_relative_to(Path("runs").resolve()),
            "Keep private inputs under runs/",
        )
        self.pin = p.digest(self.path)
        original = p.read(self.path, self.pin)
        progress("Checking source history and full-game hashes")
        self.cfg = cfg = sources(self.path)
        p.known(annotator)
        self.annotator = annotator
        self.selection = self.root / cfg["selection"]
        self.sha = p.digest(self.selection)
        require(
            cfg.get("selection_sha256") in (None, "", self.sha), "Changed selection"
        )
        frozen = p.read(self.selection, self.sha)
        require(
            frozen["protocol"] == p.protocol_id(cfg)
            and frozen["seed"] == cfg["seed"]
            and len(frozen["games"]) == len(cfg["games"]),
            "Wrong protocol or games",
        )
        self.games = frozen["games"]
        self.dest = self.root / (
            ("blind-v2-" if cfg["version"] == 2 else "blind-") + self.sha
        )
        self.dest.mkdir(exist_ok=True)
        require(self.dest.resolve().parent == self.root, "Unexpected draft path")
        self.frames, self.paths, self.rows = [], [], []
        self.index = 0
        self.history = []
        self.ready = False
        self.exported = False
        for j, (g, s) in enumerate(zip(cfg["games"], self.games, strict=True)):
            schedule(g, s, cfg["seed"])
            progress(f"Checking recording {j + 1} of {len(self.games)}")
            file = p.checked_path(self.root, g["video"])
            if original["games"][j].get("sha256"):
                require(p.digest(file) == g["sha256"], "Full-game SHA256 mismatch")
            self.paths.append(file)
            for f in s["frames"]:
                self.frames.append(dict(f, game=j))
                row = {"frame": f["frame"], "source_pts": f["source_pts"]}
                if f["players"]:
                    row.update(truth=[], exhaustive=False)
                self.rows.append(row)
        meta = {
            "manifest": self.pin,
            "selection": self.sha,
            "history": cfg.get("history_sha256"),
            "annotator": annotator,
            "mode": "blind",
        }
        file = self.dest / "session.json"
        if file.exists():
            require(
                p.read(file) == meta, "Draft belongs to another manifest or annotator"
            )
        else:
            p.write(file, meta)
        for i, f in enumerate(self.frames):
            file = self.draft(i)
            if file.exists():
                row = p.read(file)
                validate(row, f)
                self.rows[i] = row
        if (self.dest / "cursor.json").exists():
            self.index = p.read(self.dest / "cursor.json")
            require(
                type(self.index) is int and 0 <= self.index < len(self.frames),
                "Invalid cursor",
            )

    def draft(self, i):
        return self.dest / f"manual-{i}.json"

    def frame_path(self, i):
        return self.dest / f"frame-{i}.png"

    def prepare(self, progress=lambda _: None):
        self.hashes = {}
        for j, (file, s) in enumerate(zip(self.paths, self.games, strict=True)):
            ids = {f["frame"]: i for i, f in enumerate(self.frames) if f["game"] == j}
            receipt = self.dest / f"verified-{j}.json"
            if not receipt.exists():
                progress(f"Decoding game {j + 1} of {len(self.games)}")
                checks = {}

                def save(frame, im, ids=ids, checks=checks):
                    i = ids[frame]
                    dest = self.frame_path(i)
                    im.save(dest, compress_level=1)
                    checks[str(i)] = p.digest(dest)

                verify_game(file, s, save)
                atomic(receipt, {"selection": self.sha, "frames": checks})
            record = p.read(receipt)
            require(
                record["selection"] == self.sha
                and set(record["frames"]) == set(map(str, ids.values())),
                "Incomplete frame cache",
            )
            self.hashes.update(record["frames"])
        self.ready = True

    def image(self, i):
        require(self.ready, "Frames unverified")
        file = self.frame_path(i)
        require(p.digest(file) == self.hashes[str(i)], "Cached frame changed")
        with Image.open(file) as im:
            require(im.size == SIZE, "Invalid cache dimensions")
            return im.convert("RGB")

    def go(self, i):
        require(0 <= i < len(self.rows), "Outside draw")
        atomic(self.dest / "cursor.json", i)
        self.index = i

    def change(self, i, row, remember=True):
        require(not self.exported, "Session already exported")
        validate(row, self.frames[i])
        file = self.draft(i)
        if file.exists():
            require(
                p.read(file) == self.rows[i],
                "Another window changed this row. Reopen to resume.",
            )
        else:
            require(
                "state" not in self.rows[i]
                and not self.rows[i].get("truth")
                and not self.rows[i].get("exhaustive"),
                "Draft file missing",
            )
        atomic(file, row)
        if remember:
            self.history.append((i, self.rows[i]))
            self.history = self.history[-100:]
        self.rows[i] = row

    def undo(self):
        if self.history:
            i, row = self.history[-1]
            self.change(i, row, False)
            self.history.pop()
            self.go(i)

    def mark(self, i, state, point=None):
        row = {k: v for k, v in self.rows[i].items() if k not in ("u", "v", "state")}
        row["state"] = state
        if point is not None:
            row.update(u=point[0], v=point[1])
        self.change(i, row)

    def edit(self, i, fn):
        require(self.frames[i]["players"], "Ball-only frame")
        row = deepcopy(self.rows[i])
        fn(row["truth"])
        row["exhaustive"] = False
        self.change(i, row)

    def box(self, i, role, box, index=None):
        r = {"role": role, "box": list(box)}
        if role == "player":
            old = self.rows[i]["truth"][index] if index is not None else {}
            r.update(
                inbound=old.get("inbound", False), boundary=old.get("boundary", False)
            )
        self.edit(
            i, lambda t: t.append(r) if index is None else t.__setitem__(index, r)
        )

    def flag(self, i, index, key):
        require(
            key in ("inbound", "boundary")
            and self.rows[i]["truth"][index]["role"] == "player",
            "Select an active player",
        )

        def toggle(t):
            t[index][key] = not t[index][key]

        self.edit(i, toggle)

    def delete(self, i, index):
        self.edit(i, lambda t: t.pop(index))

    def review(self, i):
        require(self.frames[i]["players"], "Ball-only frame")
        self.change(i, dict(self.rows[i], exhaustive=True))

    def pending(self, i):
        r = self.rows[i]
        return "state" not in r or not r.get("exhaustive", True)

    def counts(self, game=None):
        c = Counter()
        for f, r in zip(self.frames, self.rows, strict=True):
            if game is not None and f["game"] != game:
                continue
            c[r.get("state", "missing_ball")] += 1
            c["missing_review"] += int(not r.get("exhaustive", True))
            if r.get("exhaustive"):
                c["players"] += sum(x["role"] == "player" for x in r["truth"])
        return c

    def export(self):
        unlabelled(self.path, self.cfg)
        require(self.ready and not self.exported, "No verified unexported session")
        require(
            not any(self.pending(i) for i in range(len(self.rows))),
            "Finish all missing labels and reviews",
        )
        require(
            p.digest(self.selection) == self.sha and p.digest(self.path) == self.pin,
            "Manifest or selection drift",
        )
        cfg = deepcopy(self.cfg)
        p.registry(self.root, cfg)
        cfg["selection_sha256"] = self.sha
        docs = []
        for j, (g, s) in enumerate(zip(cfg["games"], self.games, strict=True)):
            require(
                p.digest(self.paths[j]) == s["sha256"],
                "Recording changed before export",
            )
            labels = [
                r for f, r in zip(self.frames, self.rows, strict=True) if f["game"] == j
            ]
            doc = {
                "game_id": s["game_id"],
                "sha256": s["sha256"],
                "selection_sha256": self.sha,
                "time_base": s["time_base"],
                "width": 1920,
                "height": 1080,
                "mode": "blind",
                "blind": True,
                "annotator": self.annotator,
                "method": "manual",
                "model_assisted": False,
                "labels": labels,
            }
            p.validate_labels(dict(g, selection_sha256=self.sha), s, doc)
            docs.append(doc)
        for i, row in enumerate(self.rows):
            require(p.read(self.draft(i)) == row, "Draft changed in another session")
        out = Path(tempfile.mkdtemp(dir=self.dest, prefix="export-"))
        p.write(out / "manifest-before.json", p.read(self.path, self.pin))
        for j, (g, doc) in enumerate(zip(cfg["games"], docs, strict=True)):
            f = out / f"labels-{j + 1}.json"
            atomic(f, doc)
            g.update(
                labels=f.relative_to(self.root).as_posix(), labels_sha256=p.digest(f)
            )
        require(p.digest(self.path) == self.pin, "Manifest changed during export")
        atomic(self.path, cfg)
        self.exported = True
        return out
