"""Local C.2J annotator. Only frozen selections and this operator's drafts."""

import argparse
import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog

from PIL import Image, ImageTk

from evaluation.annotation_studio import BG, GREEN, PANEL, SUB, TEXT, button, label
from evaluation.blind_session import ROLES, Session, View
from evaluation.prospective import D

COLORS = ("#73edba", "#ffbc69", "#87bcff", "#cfa1ff", "#fb858e")


def quota(c):
    return (
        f"Players {c['players']}    Balls {c['visible'] + c['partial']}\n"
        f"Partial {c['partial']}    Absent {c['absent']}\n"
        f"Missing {c['missing_ball']} ball / {c['missing_review']} review"
    )


class Studio:
    def __init__(self, root):
        self.root = root
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.title("Basketball Vision   /   Blind review")
        root.geometry("1260x800")
        root.minsize(1020, 720)
        root.configure(bg=BG)
        root.report_callback_exception = lambda _t, e, _tb: messagebox.showerror(
            "Review stopped", str(e)
        )
        self.busy = False
        self.session = None
        self.photo = None
        self.start = None
        self.view = None
        self.banner = label(root, "Open the frozen C.2I manifest", 12, TEXT, True)
        self.banner.pack(fill="x", pady=10)
        self.footer = tk.Frame(root, bg=BG)
        self.footer.pack(side="bottom", fill="x", padx=10, pady=8)
        self.sidebar = tk.Frame(root, bg=PANEL, width=274)
        self.sidebar.pack(side="right", fill="y", padx=8)
        self.sidebar.pack_propagate(False)
        self.canvas = tk.Canvas(
            root, bg="#070d14", highlightthickness=0, cursor="crosshair"
        )
        self.canvas.pack(fill="both", expand=True, padx=8)
        self.canvas.bind("<Configure>", self.resize)
        self.canvas.bind("<MouseWheel>", self.zoom)
        self.canvas.bind("<Button-1>", self.down)
        self.canvas.bind("<B1-Motion>", self.drag)
        self.canvas.bind("<ButtonRelease-1>", self.up)
        self.canvas.bind("<Button-3>", self.select)
        root.bind("<KeyPress>", self.key)
        self.mode = label(self.sidebar, "Manual labels only", 12, GREEN, True)
        self.mode.pack(pady=6)
        self.hint = label(
            self.sidebar,
            "V  Visible click    P  Partial click\nN  Absent    O  Occluded\nU  Unresolved    0  Fit view",
            10,
        )
        self.hint.pack(pady=3)
        self.tools = []
        for i, name in enumerate(ROLES):
            b = button(
                self.sidebar, f"{i + 1}   {name.title()}", lambda i=i: self.tool(i)
            )
            b.configure(anchor="w", fg=COLORS[i], pady=3)
            b.pack(fill="x", padx=10, pady=1)
            self.tools.append(b)
        label(
            self.sidebar,
            "Drag to add   •   Right-click to select\nI  Inbound    B  Boundary\nR  Redraw   C  Role   Del  Remove",
            10,
            SUB,
        ).pack(pady=5)
        self.confirm = button(
            self.sidebar, "E   Reviewed all people", self.review, True
        )
        self.confirm.pack(fill="x", padx=10, pady=4)
        self.stats = label(self.sidebar, "", 10)
        self.stats.pack(pady=4)
        self.notice = label(self.footer, "", 10, GREEN)
        self.notice.pack(side="right", padx=6)
        self.controls = []
        for title, fn in [
            ("← Back", lambda: self.move(-1)),
            ("Next →", lambda: self.move(1)),
            ("Tab   Missing", self.pending),
            ("Undo", self.undo),
            ("Progress", self.progress),
            ("Export…", self.export),
        ]:
            b = button(self.footer, title, fn)
            b.pack(side="left", padx=2)
            self.controls.append(b)
        self.open_button = button(self.canvas, "Open frozen manifest…", self.open, True)
        self.open_button.place(relx=0.5, rely=0.5, anchor="center")
        self.enable(False)

    def close(self):
        if self.busy:
            messagebox.showinfo(
                "Please wait", "Still verifying or saving files. Close when complete."
            )
            return
        self.root.destroy()

    def enable(self, on):
        for b in self.controls + self.tools + [self.confirm]:
            b.configure(state="normal" if on else "disabled")

    def work(self, job, done):
        self.busy = True
        self.enable(False)
        self.open_button.configure(state="disabled")
        q = queue.Queue()

        def run():
            try:
                value = job(lambda msg: q.put(("progress", msg)))
                q.put(("ok", value))
            except Exception as exc:  # noqa: BLE001 - report worker failures to Tk
                q.put(("error", str(exc)))

        def poll():
            while not q.empty():
                state, value = q.get()
                if state == "progress":
                    self.banner.configure(text=value)
                    continue
                self.busy = False
                if state == "error":
                    self.open_button.configure(state="normal")
                    if self.session:
                        self.show()
                    else:
                        self.banner.configure(text="Could not verify this manifest")
                    messagebox.showerror("Stopped", value)
                else:
                    done(value)
                return
            self.root.after(80, poll)

        threading.Thread(target=run, daemon=True).start()
        poll()

    def open(self, path=None, who=None):
        path = path or filedialog.askopenfilename(
            title="Frozen C.2I manifest", filetypes=[("JSON", "*.json")]
        )
        if not path:
            return
        who = who or simpledialog.askstring(
            "Blind labels", "Your annotator ID (reuse it to resume)"
        )
        if not who:
            return

        def load(progress):
            s = Session(path, who, progress)
            s.prepare(progress)
            return s

        self.work(load, self.attach)

    def attach(self, s):
        self.session = s
        self.open_button.place_forget()
        self.show()

    def show(self):
        s = self.session
        self.start = self.selected = None
        self.redraw = False
        self.frame = s.frames[s.index]
        try:
            self.img = s.image(s.index)
        except Exception:
            self.canvas.delete("all")
            self.view = None
            self.session = None
            self.enable(False)
            self.banner.configure(
                text="Frame verification failed. Close and reopen after checking the cache."
            )
            raise
        self.tool_id = (
            0 if self.frame["players"] and "state" in s.rows[s.index] else "visible"
        )
        self.resize()
        self.refresh()

    def resize(self, event=None):
        if not self.session or not hasattr(self, "img"):
            return
        self.start = None
        self.view = View(self.canvas.winfo_width(), self.canvas.winfo_height())
        self.render()

    def zoom(self, e):
        if self.busy or not self.view or self.start:
            return
        k = self.view.factor
        self.view.zoom(e.x, e.y, k * 2 if e.delta > 0 else k // 2)
        self.render()

    def render(self):
        c, v = self.canvas, self.view
        c.delete("all")
        part = self.img.crop(v.crop).resize(
            (v.width, v.height), Image.Resampling.BILINEAR
        )
        self.photo = ImageTk.PhotoImage(part)
        c.create_image(v.left, v.top, image=self.photo, anchor="nw")
        self.paint()

    def paint(self):
        s, c, v = self.session, self.canvas, self.view
        row = s.rows[s.index]
        c.delete("labels")
        for j, r in enumerate(row.get("truth", [])):
            l, t, a, b = r["box"]
            color = COLORS[ROLES.index(r["role"])]
            x, y = v.screen(l, t)
            active = j == self.selected
            c.create_rectangle(
                x,
                y,
                *v.screen(a, b),
                outline="white" if active else color,
                width=3 if active else 2,
                tags="labels",
            )
            flags = (" I" if r.get("inbound") else "") + (
                " B" if r.get("boundary") else ""
            )
            c.create_text(
                x,
                y,
                anchor="sw",
                fill=color,
                text=f"{j + 1} {r['role']}{flags}",
                font=("Segoe UI", 10, "bold"),
                tags="labels",
            )
        if "u" in row:
            x, y = v.screen(row["u"], row["v"])
            c.create_oval(
                x - 8, y - 8, x + 8, y + 8, outline="#ffe64e", width=2, tags="labels"
            )

    def refresh(self):
        s = self.session
        f, row = self.frame, s.rows[s.index]
        self.enable(True)
        self.banner.configure(
            text=f"Game {f['game'] + 1}/{len(s.games)}    •    Sample {s.index + 1}/{len(s.rows)}    •    Frame {f['frame']}    •    PTS {f['source_pts']}    •    Ball {row.get('state', 'unmarked')}"
        )
        for j, b in enumerate(self.tools):
            b.configure(
                state="normal" if f["players"] else "disabled",
                bg="#3d576a" if self.tool_id == j else "#28364a",
            )
        self.confirm.configure(
            state="normal" if f["players"] else "disabled",
            text="✓ Reviewed"
            if row.get("exhaustive")
            else "E   Reviewed all people"
            if f["players"]
            else "Ball only",
        )
        mode = (
            "Redraw"
            if self.redraw
            else "Draw " + ROLES[self.tool_id]
            if isinstance(self.tool_id, int)
            else "Click " + self.tool_id
        )
        self.mode.configure(text=mode)
        self.stats.configure(
            text=f"This game\n{quota(s.counts(f['game']))}\n\nAll games\n{quota(s.counts())}"
        )
        self.notice.configure(
            text=f"{len(row.get('truth', []))} boxes   •   Wheel zoom"
        )
        self.paint()

    def tool(self, i):
        if isinstance(i, int) and not self.frame["players"]:
            return
        self.tool_id = i
        self.start = None
        self.redraw = False
        self.selected = None
        self.refresh()

    def down(self, e):
        if not self.busy and self.view:
            self.start = self.view.point(e.x, e.y)

    def drag(self, e):
        if self.start and isinstance(self.tool_id, int):
            self.canvas.delete("drag")
            self.canvas.create_rectangle(
                *self.view.screen(*self.start), e.x, e.y, outline=GREEN, tags="drag"
            )

    def up(self, e):
        if self.busy or self.start is None:
            return
        s = self.session
        x, y = self.start
        self.start = None
        self.canvas.delete("drag")
        if isinstance(self.tool_id, str):
            self.mark(self.tool_id, (x, y))
            return
        a, b = self.view.point(e.x, e.y, edge=True)
        if x == a or y == b:
            return
        idx = self.selected if self.redraw else None
        s.box(
            s.index,
            ROLES[self.tool_id],
            [min(x, a), min(y, b), max(x, a), max(y, b)],
            idx,
        )
        self.selected = idx if idx is not None else len(s.rows[s.index]["truth"]) - 1
        self.redraw = False
        self.refresh()

    def select(self, e):
        if self.busy or not self.view or not self.frame["players"]:
            return
        pos = self.view.point(e.x, e.y)
        if not pos:
            return
        x, y = pos
        rows = self.session.rows[self.session.index]["truth"]
        choices = [
            j
            for j, r in enumerate(rows)
            if r["box"][0] <= x <= r["box"][2] and r["box"][1] <= y <= r["box"][3]
        ]
        self.selected = (
            choices[(choices.index(self.selected) + 1) % len(choices)]
            if self.selected in choices
            else choices[-1]
            if choices
            else None
        )
        self.redraw = False
        self.refresh()

    def mark(self, state, point=None):
        s = self.session
        s.mark(s.index, state, point)
        if self.frame["players"] and not s.rows[s.index]["exhaustive"]:
            self.tool(0)
        else:
            self.move(1)

    def review(self):
        if self.frame["players"]:
            s = self.session
            if not s.rows[s.index]["truth"] and not messagebox.askyesno(
                "Review", "Confirm no people to label?"
            ):
                return
            s.review(s.index)
            if "state" in s.rows[s.index]:
                self.move(1)
            else:
                self.tool("visible")

    def move(self, delta):
        s = self.session
        i = s.index + delta
        if 0 <= i < len(s.rows):
            s.go(i)
            self.show()
        else:
            self.refresh()

    def pending(self):
        s = self.session
        for j in range(1, len(s.rows) + 1):
            i = (s.index + j) % len(s.rows)
            if s.pending(i):
                self.move(i - s.index)
                return
        self.notice.configure(text="All reviewed • Export when ready")

    def undo(self):
        self.session.undo()
        self.show()

    def progress(self):
        s = self.session
        lines = [
            f"Targets   {D['player_observations_min']} players, {D['ball_positives_min']} balls, {D['ball_absent_min']} absent, {D['partial_target']} partial (aim)",
            "Pooled\n" + quota(s.counts()),
        ]
        lines.extend(
            f"Game {j + 1}\n" + quota(s.counts(j)) for j in range(len(s.games))
        )
        messagebox.showinfo("Reviewed players and ball labels", "\n\n".join(lines))

    def export(self):
        s = self.session
        if any(s.pending(i) for i in range(len(s.rows))):
            self.pending()
            self.progress()
            return
        if not messagebox.askyesno(
            "Export blind labels",
            "Confirm manual review without predictions. Write versioned labels and update this manifest?",
        ):
            return

        def done(path):
            messagebox.showinfo(
                "Export saved",
                f"{path}\nRun C.2I preflight to check cohort eligibility.",
            )
            self.root.destroy()

        self.banner.configure(text="Verifying full games before export…")
        self.work(lambda progress: s.export(), done)

    def key(self, e):
        if self.busy or not self.session:
            return
        k = e.keysym.lower()
        s = self.session
        if k == "tab":
            self.pending()
            return "break"
        if k in ("left", "right"):
            self.move(1 if k == "right" else -1)
        elif k in ("v", "p"):
            self.tool("visible" if k == "v" else "partial")
        elif k in ("a", "o", "n", "u"):
            if k == "a":
                self.move(-1)
            else:
                self.mark({"n": "absent", "o": "occluded", "u": "unresolved"}[k])
        elif k in ("1", "2", "3", "4", "5"):
            self.tool(int(k) - 1)
        elif k == "0":
            self.resize()
        elif k == "e":
            self.review()
        elif k == "z" and e.state & 4:
            self.undo()
        elif self.selected is not None:
            j = self.selected
            if k == "delete":
                s.delete(s.index, j)
                self.selected = None
                self.redraw = False
            elif k in ("b", "i"):
                s.flag(s.index, j, "boundary" if k == "b" else "inbound")
            elif k == "c":
                item = s.rows[s.index]["truth"][j]
                new = (ROLES.index(item["role"]) + 1) % len(ROLES)
                s.box(s.index, ROLES[new], item["box"], j)
                self.tool_id = new
            elif k == "r":
                self.tool_id = ROLES.index(s.rows[s.index]["truth"][j]["role"])
                self.redraw = True
            self.refresh()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("manifest", nargs="?", type=Path)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument(
        "--freeze", action="store_true", help="Run the official sampler once"
    )
    mode.add_argument(
        "--check", action="store_true", help="Test Tk startup without data"
    )
    args = cli.parse_args()
    if args.freeze:
        from evaluation.blind_session import freeze

        if not args.manifest:
            cli.error("Specify the new manifest")
        freeze(args.manifest)
        return
    root = tk.Tk()
    if args.check:
        root.withdraw()
    app = Studio(root)
    if args.check:
        root.update()
        root.destroy()
        print("Blind Studio ready")
        return
    if args.manifest:
        root.after_idle(lambda: app.open(args.manifest))
    root.mainloop()


if __name__ == "__main__":
    main()
