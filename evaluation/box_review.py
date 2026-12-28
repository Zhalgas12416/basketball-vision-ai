"""Human review of local proposals, stored independently from source clicks."""

import hashlib
import json
import tkinter as tk
from tkinter import messagebox

from PIL import Image, ImageTk

from evaluation.annotation_studio import BG, GREEN, PANEL, button, label
from evaluation.box_proposals import WORK, bounded, image
from evaluation.box_sizing import estimate, nudge, resize
from evaluation.studio_session import save


class Decisions:
    def __init__(self, root=WORK):
        raw = (root / "queue.json").read_bytes()
        self.items = json.loads(raw)
        if not self.items or any(r["row"]["split"] != "dev" for r in self.items):
            raise ValueError("Expected development proposals only")
        self.path = root / "reviews.json"
        key = hashlib.sha256(raw).hexdigest()
        self.doc = {"schema": "ball.box.review.1", "queue_sha256": key, "reviews": {}}
        if self.path.exists():
            self.doc = json.loads(self.path.read_text())
            if self.doc["queue_sha256"] != key:
                raise ValueError("Review queue has changed")
        self.rev = self.version()
        self.history = []
        self.suggestions = [
            estimate(self.items, i, 2, 0.75, "drag") for i in range(len(self.items))
        ]

    def progress(self):
        records = self.doc["reviews"]
        fresh = [(int(k), v) for k, v in records.items() if v.get("controls") == 2]
        accepted = [(i, v) for i, v in fresh if v["decision"] == "accepted"]
        count = len(accepted)
        edits = sum(self.items[i]["box"] != v["xyxy"] for i, v in accepted)
        rate = (
            f"{edits}/{count} edited ({edits / count:.0%})"
            if count
            else "No new accepts"
        )
        return f"New reviews {len(fresh)}   /   {rate}"

    def version(self):
        return self.path.stat().st_mtime_ns if self.path.exists() else None

    def pending(self, start=0):
        n = len(self.items)
        return next(
            (
                i % n
                for i in range(start, start + n)
                if str(i % n) not in self.doc["reviews"]
            ),
            None,
        )

    def write(self, i, value):
        if self.rev != self.version():
            raise ValueError("Session changed. Reopen the review window.")
        records = self.doc["reviews"].copy()
        previous = records.pop(str(i), None)
        if value is not None:
            records[str(i)] = value
        updated = dict(self.doc, reviews=records)
        save(self.path, updated)
        self.rev = self.version()
        self.doc = updated
        return previous

    def decide(self, i, status, box):
        if status not in ("accepted", "rejected", "uncertain"):
            raise ValueError("Unknown decision")
        if status == "accepted" and (not box or bounded(box) != box):
            raise ValueError("Draw a valid box first")
        r = self.items[i]["row"]
        value = {
            "source": r["source"],
            "source_pts": r["source_pts"],
            "decision": status,
            "controls": self.doc["reviews"].get(str(i), {}).get("controls", 1)
            if str(i) in self.doc["reviews"]
            else 2,
            "xyxy": box if status == "accepted" else None,
        }
        self.history.append((i, self.write(i, value)))

    def undo(self):
        if self.history:
            i, old = self.history[-1]
            self.write(i, old)
            self.history.pop()
            return i


class Review:
    def __init__(self, app, directory=None, *, image_loader=image):
        self.store = Decisions() if directory is None else Decisions(directory)
        self.app = app
        self.image_loader = image_loader
        app.clear()
        root = app.root
        self.i = self.store.pending() or 0
        self.side = 200
        root.bind("<Key>", self.key)
        top = tk.Frame(root, bg=BG)
        top.pack(fill="x", padx=16, pady=10)
        label(top, "BALL BOXES   /   DEVELOPMENT", 11, GREEN, True).pack(side="left")
        self.header = label(top, "", 10)
        self.header.pack(side="left", padx=15)
        button(top, "Home", self.home).pack(side="right")
        panel = tk.Frame(root, bg=PANEL, padx=14, pady=12)
        panel.pack(side="right", fill="y", padx=10)
        self.scene = tk.Canvas(
            panel, width=256, height=144, bg=BG, highlightthickness=0
        )
        self.scene.pack()
        self.note = label(panel, "", 10, GREEN)
        self.note.pack(pady=3)
        self.stats = label(panel, "", 9)
        self.stats.pack(pady=2)
        for title, fn in [
            ("Accept    Enter", lambda: self.commit("accepted")),
            ("Uncertain    U", lambda: self.commit("uncertain")),
            ("Reject    R", lambda: self.commit("rejected")),
            ("Undo    Z", self.undo),
            ("Reset proposal    C", self.reset),
        ]:
            button(panel, title, fn, title.startswith("Accept")).pack(fill="x", pady=2)
        label(
            panel,
            "W / S   grow / shrink 10%\nArrows   move 1 px    A / D   browse\nG   try larger box when offered\nDrag inside to move or corners to size\nDrag outside to redraw   /   scroll zoom",
            9,
        ).pack(pady=3)
        self.c = tk.Canvas(root, bg=BG, highlightthickness=0, cursor="crosshair")
        self.c.pack(fill="both", expand=True, padx=10, pady=6)
        self.c.bind("<Configure>", lambda e: self.render())
        self.c.bind("<ButtonPress-1>", self.start)
        self.c.bind("<B1-Motion>", self.drag)
        self.c.bind("<MouseWheel>", self.zoom)
        self.show(self.i)

    def home(self):
        self.app.root.bind("<Key>", self.app.key)
        self.app.home()

    def show(self, i):
        item = self.store.items[i]
        row = item["row"]
        im = Image.fromarray(self.image_loader(row)[:, :, ::-1])
        self.i = i
        self.im = im
        self.pt = int(row["u"]), int(row["v"])
        reviews = self.store.doc["reviews"]
        rec = reviews.get(str(i), {})
        self.box = rec.get("xyxy") or item["box"]
        self.stats.config(text=self.store.progress())
        self.header.config(
            text=f"{i + 1} / {len(self.store.items)}     |     {len(reviews)} saved     |     {row['state']}    {rec.get('decision', '')}"
        )
        self.small = ImageTk.PhotoImage(im.resize((256, 144)))
        self.scene.delete("all")
        self.scene.create_image(0, 0, image=self.small, anchor="nw")
        x, y = [v * 256 / 1920 for v in self.pt]
        self.scene.create_oval(x - 8, y - 8, x + 8, y + 8, outline=GREEN, width=2)
        self.render()

    def render(self):
        w, h = self.c.winfo_width(), self.c.winfo_height()
        size = max(1, min(w, h))
        self.scale = size / self.side
        x, y = self.pt
        hside = self.side // 2
        self.x = (w - size) // 2 - (x - hside) * self.scale
        self.y = (h - size) // 2 - (y - hside) * self.scale
        im = self.im.crop((x - hside, y - hside, x + hside, y + hside))
        self.large = ImageTk.PhotoImage(im.resize((size, size)))
        self.c.delete("all")
        self.c.create_image(
            (w - size) // 2, (h - size) // 2, image=self.large, anchor="nw"
        )
        self.paint()

    def corners(self):
        a, b, c, d = self.box
        return [
            (self.x + x * self.scale, self.y + y * self.scale)
            for x, y in [(a, b), (c, b), (c, d), (a, d)]
        ]

    def paint(self):
        self.c.delete("rect")
        points = self.corners()
        self.c.create_rectangle(
            *points[0], *points[2], outline=GREEN, width=2, tags="rect"
        )
        for x, y in points:
            self.c.create_rectangle(x - 4, y - 4, x + 4, y + 4, fill=GREEN, tags="rect")
        a, b, c, d = self.box
        item = self.store.items[self.i]
        hint = (
            "   G: larger?"
            if self.box == item["box"] and self.store.suggestions[self.i] != self.box
            else ""
        )
        self.note.config(text=f"{c - a} x {d - b} px   /   {item['method']}{hint}")

    def coords(self, e):
        return round((e.x - self.x) / self.scale), round((e.y - self.y) / self.scale)

    def start(self, e):
        self.anchor = self.coords(e)
        self.base = self.box
        a, b, c, d = self.box
        x, y = self.anchor
        self.move = a < x < c and b < y < d
        pts = self.corners()
        for i, (u, v) in enumerate(pts):
            if abs(e.x - u) < 10 and abs(e.y - v) < 10:
                self.move = False
                self.anchor = [(c, d), (a, d), (a, b), (c, b)][i]
                break

    def drag(self, e):
        x, y = self.coords(e)
        u, v = self.anchor
        if self.move:
            a, b, c, d = self.base
            dx = max(-a, min(x - u, 1920 - c))
            dy = max(-b, min(y - v, 1080 - d))
            self.box = [a + dx, b + dy, c + dx, d + dy]
        else:
            self.box = bounded([min(x, u), min(y, v), max(x, u), max(y, v)]) or self.box
        self.paint()

    def zoom(self, e):
        self.side = max(64, min(800, self.side + (-32 if e.delta > 0 else 32)))
        self.render()

    def reset(self):
        self.box = self.store.items[self.i]["box"]
        self.paint()

    def commit(self, status):
        self.store.decide(self.i, status, self.box)
        nxt = self.store.pending(self.i + 1)
        if nxt is None:
            self.show(self.i)
            messagebox.showinfo("Saved", "All boxes reviewed. Training remains paused.")
        else:
            self.show(nxt)

    def undo(self):
        i = self.store.undo()
        if i is not None:
            self.show(i)

    def key(self, e):
        k = e.keysym.lower()
        if k in ("return", "u", "r"):
            self.commit({"return": "accepted", "u": "uncertain", "r": "rejected"}[k])
        elif k in ("a", "d"):
            self.show((self.i + (-1 if k == "a" else 1)) % len(self.store.items))
        elif k in ("w", "s", "left", "right", "up", "down", "g"):
            if k in ("w", "s"):
                self.box = resize(self.box, 1.1 if k == "w" else 0.9)
            elif k == "g":
                if self.box == self.store.items[self.i]["box"]:
                    self.box = self.store.suggestions[self.i]
            else:
                self.box = nudge(
                    self.box,
                    int(k == "right") - int(k == "left"),
                    int(k == "down") - int(k == "up"),
                )
            self.paint()
        elif k in ("z", "c", "escape"):
            {"z": self.undo, "c": self.reset, "escape": self.home}[k]()
        return "break"
