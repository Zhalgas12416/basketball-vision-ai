"""Run with python -m evaluation.annotation_studio."""

import math
import os
import queue
import threading
import tkinter as tk
from fractions import Fraction
from pathlib import Path
from tkinter import filedialog, messagebox

import av
from PIL import Image, ImageTk

from evaluation.studio_session import HOME, Session, prepare

BG, PANEL, TEXT, SUB, GREEN = "#0e131a", "#1b2431", "#f5f8fc", "#a6b7cc", "#7af0c0"


def label(parent, text, size=11, color=TEXT, bold=False):
    return tk.Label(
        parent,
        text=text,
        bg=parent["bg"],
        fg=color,
        font=("Segoe UI", size, "bold" if bold else "normal"),
    )


def button(parent, text, fn, primary=False):
    return tk.Button(
        parent,
        text=text,
        command=fn,
        relief="flat",
        bd=0,
        padx=13,
        pady=9,
        bg=GREEN if primary else "#28364a",
        fg=BG if primary else TEXT,
        cursor="hand2",
        activebackground="#b5f9dc",
        activeforeground=BG,
        font=("Segoe UI", 10, "bold"),
    )


def clock(seconds):
    m, s = divmod(seconds, 60)
    h, m = divmod(m, 60)
    return f"{int(h):02}:{int(m):02}:{s:06.3f}"


class Studio:
    def __init__(self, root):
        self.root = root
        root.title("Basketball Vision   /   Annotation Studio")
        root.configure(bg=BG)
        root.geometry("1160x760")
        root.minsize(940, 670)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.report_callback_exception = lambda typ, err, tb: messagebox.showerror(
            "Studio", str(err)
        )
        root.bind("<Key>", self.key)
        self.video = self.session = self.timer = self.cancel = None
        self.home()

    def close(self):
        if self.cancel:
            self.cancel.set()
        self.clear()
        self.root.destroy()

    def clear(self):
        self.pause()
        if self.video:
            self.video.close()
        self.video = self.session = None
        for widget in self.root.winfo_children():
            widget.destroy()

    def home(self):
        self.clear()
        card = tk.Frame(self.root, bg=PANEL, padx=34, pady=24)
        card.place(relx=0.5, rely=0.5, anchor="center")
        label(card, "BASKETBALL VISION    /    BLIND ANNOTATION", 10, GREEN, True).pack(
            anchor="w"
        )
        label(card, "Build a sample from a game", 23, TEXT, True).pack(
            anchor="w", pady=(6, 12)
        )
        self.file = None
        self.name = label(
            card, "Choose a local video. The original stays untouched.", 11, SUB
        )
        self.name.pack(anchor="w")

        def choose():
            path = filedialog.askopenfilename(
                title="Choose full game",
                filetypes=[
                    ("Video", "*.mp4 *.mkv *.mov *.avi *.webm *.m4v"),
                    ("All", "*.*"),
                ],
            )
            if path:
                self.file = path
                self.name.config(text=Path(path).name[:58])

        button(card, "Choose recording...", choose).pack(anchor="w", pady=10)
        fields = tk.Frame(card, bg=PANEL)
        fields.pack(fill="x", pady=10)
        self.fields = []
        for i, (title, value, limit) in enumerate(
            [
                ("Random clips", 5, 100),
                ("Seconds / clip", 3, 60),
                ("Every Nth frame", 6, 300),
            ]
        ):
            label(fields, title, 10, SUB).grid(row=0, column=i, sticky="w")
            box = tk.Spinbox(
                fields,
                width=10,
                from_=1,
                to=limit,
                relief="flat",
                font=("Segoe UI", 14),
                bg=BG,
                fg=TEXT,
                insertbackground=TEXT,
            )
            box.delete(0, "end")
            box.insert(0, str(value))
            box.grid(row=1, column=i, padx=(0, 24), pady=5, ipady=5)
            self.fields.append(box)
        label(
            card,
            "At 30 fps the defaults give about 75 clicks. Use 1 for every frame.",
            10,
            SUB,
        ).pack(anchor="w")
        label(
            card, "Lossless clips can use hundreds of MB. Audio is omitted.", 10, SUB
        ).pack(anchor="w")
        button(card, "Create random clips   >", self.start, True).pack(
            fill="x", pady=15
        )
        button(card, "Open annotations.json...", self.browse).pack(fill="x")
        button(card, "Review hard-negative patches...", self.review_hard_negatives).pack(fill="x", pady=(7, 0))
        button(card, "Review active-ball candidate roles...", self.review_ball_roles).pack(fill="x", pady=(7, 0))
        if (HOME.parent / "b3" / "queue.json").exists():
            button(card, "Review basketball boxes", self.review, True).pack(fill="x",pady=(7,0))
        if (HOME.parent / "b3_game3" / "queue.json").exists():
            button(card, "Review Game 3 boxes", self.review_game3, True).pack(fill="x", pady=(7, 0))
        recent = sorted(
            HOME.glob("*/annotations.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if recent:
            button(
                card,
                "Resume latest   /   " + recent[0].parent.name,
                lambda: self.open(recent[0]),
            ).pack(fill="x", pady=(7, 0))

    def review_hard_negatives(self, directory=None, queue_pin=None, receipt_pin=None):
        from evaluation.hard_negative_studio import HardNegativeReview
        if directory is None:
            directory = filedialog.askdirectory(title="Select pinned hard-negative review folder")
        if directory:
            HardNegativeReview(self, directory, queue_pin, receipt_pin)

    def review_ball_roles(self, directory=None, panel_pin=None, receipt_pin=None):
        from evaluation.active_ball_role import RoleView
        if directory is None:
            directory = filedialog.askdirectory(title="Select pinned candidate-role panel")
        if directory:
            RoleView(self, directory, panel_pin, receipt_pin)

    def review_game3(self):
        from evaluation.box_review import Review
        Review(self, HOME.parent / "b3_game3")

    def review(self):
        from evaluation.box_review import Review
        Review(self)

    def browse(self):
        p = filedialog.askopenfilename(
            initialdir=str(HOME if HOME.exists() else HOME.parent),
            filetypes=[("Session", "annotations.json")],
        )
        if p:
            self.open(p)

    def start(self):
        if not self.file:
            return messagebox.showinfo("Choose a game", "Select a recording first.")
        args = [self.file, *[int(box.get()) for box in self.fields]]
        self.clear()
        self.cancel = stop = threading.Event()
        messages = queue.SimpleQueue()
        status = label(self.root, "Preparing game...", 18)
        status.place(relx=0.5, rely=0.45, anchor="center")
        button(self.root, "Cancel", stop.set).place(
            relx=0.5, rely=0.55, anchor="center"
        )

        def notify(msg):
            if stop.is_set():
                raise InterruptedError()
            messages.put(msg)

        def work():
            try:
                messages.put(prepare(*args, notify=notify))
            except Exception as e:  # noqa: BLE001 - forward worker failures to Tk
                messages.put(e)

        def poll():
            while not messages.empty():
                item = messages.get()
                if isinstance(item, str):
                    status.config(text=item)
                    continue
                self.cancel = None
                self.home()
                if isinstance(item, Path):
                    self.open(item)
                elif not isinstance(item, InterruptedError):
                    messagebox.showerror("Could not prepare video", str(item))
                return
            self.root.after(100, poll)

        threading.Thread(target=work, daemon=False).start()
        poll()

    def open(self, path):
        session = Session(path)
        self.clear()
        self.session = session
        self.d = session.doc
        self.idx = session.first_open() or 0
        self.clip = None
        self.partial = False
        self.radius = 50
        self.image = None
        bar = tk.Frame(self.root, bg=BG)
        bar.pack(fill="x", padx=16, pady=10)
        label(bar, "VISION   /   BALL", 12, GREEN, True).pack(side="left")
        self.count = label(bar, "", 11)
        self.count.pack(side="left", padx=22)
        button(bar, "Games", self.home).pack(side="right")
        button(
            bar, "Show JSON folder", lambda: os.startfile(str(session.path.parent))
        ).pack(side="right", padx=8)
        foot = tk.Frame(self.root, bg=PANEL, padx=10, pady=10)
        foot.pack(side="bottom", fill="x")
        for text, fn in [
            ("<   A", lambda: self.move(-1)),
            ("D   >", lambda: self.move(1)),
            ("Undo   Z", self.undo),
            ("Play / pause", self.play),
            ("Target", self.show),
            ("Next blank", self.blank),
        ]:
            button(foot, text, fn).pack(side="left", padx=3)
        self.status = label(foot, "", 10, GREEN)
        self.status.pack(side="right", padx=8)
        pane = tk.Frame(self.root, bg=PANEL, padx=12, pady=10)
        pane.pack(side="right", fill="y", padx=(6, 14), pady=(0, 10))
        label(pane, "BALL CENTRE", 10, GREEN, True).pack(anchor="w")
        self.lens = tk.Canvas(pane, width=178, height=120, bg=BG, highlightthickness=0)
        self.lens.pack(pady=7)
        label(
            pane,
            "Click centre to save\nDrag centre to edge for size\nScroll to magnify",
            9,
            SUB,
        ).pack()
        self.mode = button(pane, "Partial   P", self.toggle)
        self.mode.pack(fill="x", pady=6)
        for text, state in [
            ("Occluded   O", "occluded"),
            ("Absent   N", "absent"),
            ("Unsure   U", "unresolved"),
        ]:
            button(pane, text, lambda s=state: self.mark(s)).pack(fill="x", pady=3)
        label(
            pane, "[  ]   inspect nearby frames\nSpace   play this clip", 9, SUB
        ).pack(pady=8)
        nav = tk.Frame(self.root, bg=BG)
        nav.pack(fill="x", padx=12, pady=(0, 5))
        button(nav, "< Clip", lambda: self.jump(-1)).pack(side="left")
        button(nav, "Clip >", lambda: self.jump(1)).pack(side="left", padx=4)
        self.info = label(nav, "", 10, SUB)
        self.info.pack(side="left", padx=8)
        self.canvas = c = tk.Canvas(
            self.root, bg="#06090e", highlightthickness=0, cursor="crosshair"
        )
        c.pack(fill="both", expand=True, padx=(14, 0), pady=(0, 10))
        c.bind("<Configure>", lambda e: self.draw())
        c.bind("<Motion>", self.magnify)
        c.bind("<MouseWheel>", self.zoom)
        c.bind("<ButtonPress-1>", self.down)
        c.bind("<ButtonRelease-1>", self.up)
        self.show()

    def read(self, i, j):
        clip = self.d["clips"][i]
        ticks = clip["source_pts"]
        if self.clip != i:
            if self.video:
                self.video.close()
            path = self.session.path.parent / clip["file"]
            if (
                path.resolve().parent != self.session.path.parent.resolve()
                or path.suffix != ".mp4"
            ):
                raise ValueError("Invalid clip path")
            self.video = av.open(str(path))
            self.clip = i
            self.last = -2
            track = self.video.streams.video[0]
            if (
                track.codec_context.width,
                track.codec_context.height,
                track.frames,
            ) != (
                self.d["width"],
                self.d["height"],
                len(ticks),
            ):
                self.clip = None
                raise ValueError("Clip does not match this session.")
        s = self.video.streams.video[0]
        expected = round(
            (ticks[j] - ticks[0]) * Fraction(*self.d["time_base"]) / s.time_base
        )
        if self.last + 1 != j:
            self.video.seek(expected, stream=s)
            self.frames = self.video.decode(s)
        frame = next(f for f in self.frames if f.pts >= expected)
        if frame.pts != expected:
            raise ValueError("Frame timestamp mismatch. Annotation disabled.")
        self.last = j
        return frame.to_image()

    def show(self, j=None):
        self.pause()
        self.anchor = None
        self.image = None
        self.canvas.delete("all")
        i, target = self.session.tasks[self.idx]
        self.partial = False
        self.mode.config(text="Partial   P", bg="#28364a", fg=TEXT)
        self.j = target if j is None else j
        self.image = self.read(i, self.j)
        d = self.d
        t = d["clips"][i]["source_pts"][self.j]
        self.time = float((t - d["origin_pts"]) * Fraction(*d["time_base"]))
        self.info.config(
            text=f"Clip {i + 1} / {len(d['clips'])}     Game {clock(self.time)}     Frame {self.j + 1}     Sample {self.idx + 1}"
        )
        n = len(d["labels"])
        total = len(self.session.tasks)
        self.count.config(text=f"{n} / {total} saved    |    {d['game'][:30]}")
        self.record = d["labels"].get(str(self.idx)) if target == self.j else None
        self.status.config(
            text="Preview only"
            if target != self.j
            else (
                "Complete   /   saved"
                if n == total
                else (self.record["state"] + "   /   saved" if self.record else "Ready")
            )
        )
        self.lens.delete("all")
        self.draw()

    def draw(self):
        if self.image is None:
            return
        c = self.canvas
        w, h = c.winfo_width(), c.winfo_height()
        iw, ih = self.image.size
        scale = min(w / iw, h / ih)
        self.w, self.h = max(1, round(iw * scale)), max(1, round(ih * scale))
        self.x, self.y = (w - self.w) // 2, (h - self.h) // 2
        self.photo = ImageTk.PhotoImage(
            self.image.resize((self.w, self.h), Image.Resampling.BILINEAR)
        )
        c.delete("all")
        c.create_image(self.x, self.y, image=self.photo, anchor="nw")
        if self.record and self.record["u"] is not None:
            x = self.x + (self.record["u"] + 0.5) * self.w / iw
            y = self.y + (self.record["v"] + 0.5) * self.h / ih
            r = (self.record["diameter"] or 18) * self.w / iw / 2
            c.create_oval(x - r, y - r, x + r, y + r, outline=GREEN, width=2)

    def xy(self, e):
        if self.image and 0 <= e.x - self.x < self.w and 0 <= e.y - self.y < self.h:
            return (
                int((e.x - self.x + 0.5) * self.image.width / self.w),
                int((e.y - self.y + 0.5) * self.image.height / self.h),
            )

    def zoom(self, e):
        self.radius = max(12, min(150, self.radius + (-6 if e.delta > 0 else 6)))
        self.magnify(e)

    def magnify(self, e):
        p = self.xy(e)
        if not p:
            return
        x, y = p
        r = self.radius
        crop = self.image.crop((x - r, y - r * 2 // 3, x + r + 1, y + r * 2 // 3 + 1))
        self.detail = ImageTk.PhotoImage(crop.resize((178, 120)))
        c = self.lens
        c.delete("all")
        c.create_image(0, 0, image=self.detail, anchor="nw")
        c.create_line(89, 0, 89, 120, fill=GREEN)
        c.create_line(0, 60, 178, 60, fill=GREEN)

    def down(self, e):
        self.anchor = self.xy(e)

    def up(self, e):
        p = self.xy(e)
        if p and self.anchor:
            dist = math.dist(self.anchor, p)
            self.mark(
                "partial" if self.partial else "visible",
                *self.anchor,
                round(2 * dist, 2) if dist >= 3 else None,
            )
        self.anchor = None

    def toggle(self):
        self.partial = not self.partial
        self.mode.config(
            text="Partial ON   P" if self.partial else "Partial   P",
            bg=GREEN if self.partial else "#28364a",
            fg=BG if self.partial else TEXT,
        )

    def mark(self, *args):
        if self.timer or not self.image or self.j != self.session.tasks[self.idx][1]:
            self.root.bell()
            return
        was_complete = len(self.d["labels"]) == len(self.session.tasks)
        self.session.mark(self.idx, *args)
        self.blank()
        if not was_complete and len(self.d["labels"]) == len(self.session.tasks):
            messagebox.showinfo(
                "All samples saved",
                f"Saved {len(self.session.tasks)} labels to\n{self.session.path}\n\nYou can still review and edit them.",
            )

    def blank(self):
        idx = self.session.first_open(self.idx)
        if idx is not None:
            self.idx = idx
        self.show()

    def undo(self):
        idx = self.session.undo()
        if idx is not None:
            self.idx = idx
            self.show()

    def jump(self, delta):
        c = self.session.tasks[self.idx][0] + delta
        if 0 <= c < len(self.d["clips"]):
            self.idx = self.session.tasks.index((c, 0))
            self.show()

    def move(self, delta):
        self.idx = max(0, min(len(self.session.tasks) - 1, self.idx + delta))
        self.show()

    def step(self, delta):
        self.show(
            max(
                0,
                min(len(self.d["clips"][self.clip]["source_pts"]) - 1, self.j + delta),
            )
        )

    def pause(self):
        if self.timer:
            self.root.after_cancel(self.timer)
            self.timer = None

    def play(self):
        if self.timer:
            self.pause()
            return

        def advance():
            self.timer = None
            ticks = self.d["clips"][self.clip]["source_pts"]
            if self.j + 1 >= len(ticks):
                return self.show()
            self.step(1)
            dt = (ticks[self.j] - ticks[self.j - 1]) * Fraction(*self.d["time_base"])
            self.timer = self.root.after(max(1, int(dt * 1000)), advance)

        advance()

    def key(self, e):
        if not self.session:
            return
        k = e.keysym.lower()
        if k in ("a", "left", "d", "right"):
            self.move(-1 if k in ("a", "left") else 1)
        elif k in ("bracketleft", "bracketright"):
            self.step(-1 if k == "bracketleft" else 1)
        elif k in ("n", "u", "o"):
            self.mark({"n": "absent", "u": "unresolved", "o": "occluded"}[k])
        elif k in ("z", "space", "p", "escape"):
            {"z": self.undo, "space": self.play, "p": self.toggle, "escape": self.show}[
                k
            ]()
        return "break"


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hard-negative-queue", type=Path)
    parser.add_argument("--active-ball-panel", type=Path)
    parser.add_argument("--panel-sha256")
    parser.add_argument("--queue-sha256")
    parser.add_argument("--receipt-sha256")
    args = parser.parse_args()
    if args.hard_negative_queue and args.active_ball_panel:
        parser.error("Select one review mode")
    if args.panel_sha256 and not args.active_ball_panel:
        parser.error("Panel pin requires --active-ball-panel")
    if args.queue_sha256 and not args.hard_negative_queue:
        parser.error("Queue pin requires --hard-negative-queue")
    if args.receipt_sha256 and not (args.hard_negative_queue or args.active_ball_panel):
        parser.error("Pins require --hard-negative-queue")
    root = tk.Tk()
    studio = Studio(root)
    if args.hard_negative_queue:
        studio.review_hard_negatives(args.hard_negative_queue, args.queue_sha256, args.receipt_sha256)
    if args.active_ball_panel:
        studio.review_ball_roles(args.active_ball_panel, args.panel_sha256, args.receipt_sha256)
    root.mainloop()
