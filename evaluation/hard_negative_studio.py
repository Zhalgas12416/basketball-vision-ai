"""Native Annotation Studio review mode for a frozen C.2W patch queue.

No model calls, original annotation changes, or automatic training labels.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile

from PIL import Image

from evaluation.hard_negative_queue import file_sha, overlay, queue_digest

STATES = ("verified_absent", "visible_ball", "uncertain")
DRAFT = "hard-negative-draft.json"
FINAL = "hard-negative-review.json"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def atomic_json(path, value):
    # A uniquely named temporary file avoids collisions between sessions.
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8",
                                     dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        json.dump(value, f, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


class ReviewStore:
    """One reviewer, explicit patch decisions, local resumable draft."""
    def __init__(self, root, expected_queue=None, expected_receipt=None):
        self.root = Path(root).resolve()
        self.queue = read(self.root/"queue.json")
        if not isinstance(self.queue, list) or not self.queue:
            raise ValueError("Queue is empty or invalid")
        self.pin = queue_digest(self.queue)
        if expected_queue is not None and self.pin != expected_queue:
            raise ValueError("Queue pin mismatch")
        self.receipt_pin = file_sha(self.root/"receipt.json")
        if expected_receipt is not None and self.receipt_pin != expected_receipt:
            raise ValueError("Receipt pin mismatch")
        self.names = [f"patch-{i:03d}.png" for i in range(len(self.queue))]
        self.check_media()
        self.draft_path = self.root/DRAFT
        self.final_path = self.root/FINAL
        self.history = []
        self.revision = self.version()
        self.final = self.final_path.exists()
        self.reviewer = ""
        self.decisions = {}
        if self.final or self.draft_path.exists():
            d = read(self.final_path if self.final else self.draft_path)
            if (d.get("queue_sha256") != self.pin
                    or not isinstance(d.get("reviewer"), str)
                    or not d["reviewer"].strip()
                    or not isinstance(d.get("decisions"), dict)):
                raise ValueError("Invalid review or wrong queue")
            if self.final:
                overlay(self.queue, d)
            elif d.get("draft") is not True:
                raise ValueError("Expected a draft")
            if any(k not in {str(i) for i in range(len(self.names))}
                   or v not in STATES for k,v in d["decisions"].items()):
                raise ValueError("Malformed patch decision")
            self.reviewer = d["reviewer"]
            self.decisions = d["decisions"]

    def check_media(self):
        if queue_digest(read(self.root/"queue.json")) != self.pin:
            raise ValueError("Queue changed")
        if file_sha(self.root/"receipt.json") != self.receipt_pin:
            raise ValueError("Receipt changed")
        receipt = read(self.root/"receipt.json")
        if receipt.get("queue_sha256") != self.pin:
            raise ValueError("Receipt queue pin mismatch")
        pins = receipt.get("patch_sha256")
        if not isinstance(pins,dict) or set(pins) != set(self.names):
            raise ValueError("Patch inventory mismatch")
        for name in self.names:
            p = self.root/name
            if p.resolve().parent != self.root or file_sha(p) != pins[name]:
                raise ValueError("Patch digest mismatch: "+name)
            with Image.open(p) as im:
                if im.size != (640,640) or im.mode != "RGB" or im.format != "PNG":
                    raise ValueError("Expected native RGB PNG")
                im.verify()

    def version(self):
        return file_sha(self.draft_path) if self.draft_path.exists() else None

    def check_write(self):
        if self.final or self.final_path.exists():
            raise ValueError("Final review exists; it is read-only")
        if self.revision != self.version():
            raise ValueError("Review changed in another window; reopen")

    def pending(self,start=0):
        n = len(self.names)
        return next((i%n for i in range(start,start+n)
                     if str(i%n) not in self.decisions),None)

    def document(self, decisions, reviewer, draft):
        result = dict(queue_sha256=self.pin, reviewer=reviewer, decisions=decisions)
        if draft:
            result["draft"] = True
        return result

    def write_draft(self, decisions, reviewer):
        self.check_write()
        atomic_json(self.draft_path,self.document(decisions,reviewer,True))
        self.revision = self.version()
        self.decisions, self.reviewer = decisions,reviewer

    def decide(self,i,value,reviewer):
        self.check_write()
        if type(i) is not int or not 0<=i<len(self.names) or value not in STATES:
            raise ValueError("Invalid patch decision")
        if not isinstance(reviewer,str) or not reviewer.strip():
            raise ValueError("Enter reviewer ID")
        reviewer=reviewer.strip()
        if self.decisions and reviewer!=self.reviewer:
            raise ValueError("Reviewer must match saved draft")
        old=self.decisions.get(str(i))
        self.write_draft(dict(self.decisions,**{str(i):value}),reviewer)
        self.history.append((i,old))

    def undo(self):
        if not self.history:
            return None
        i,old=self.history[-1]
        d=dict(self.decisions)
        if old is None:
            d.pop(str(i),None)
        else:
            d[str(i)]=old
        self.write_draft(d,self.reviewer)
        self.history.pop()
        return i

    def finalize(self):
        self.check_write()
        if self.pending() is not None:
            raise ValueError("Complete every patch before finalizing")
        self.check_media()
        d=self.document(dict(self.decisions),self.reviewer,False)
        overlay(self.queue,d)  # same downstream contract, fail closed
        with self.final_path.open("x",encoding="utf-8") as f:
            json.dump(d,f,indent=2,allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        self.final=True
        return self.final_path


class HardNegativeReview:
    def __init__(self, studio, directory, expected_queue=None, expected_receipt=None):
        import tkinter as tk
        from tkinter import messagebox
        from PIL import ImageTk
        from evaluation.annotation_studio import BG, PANEL, GREEN, TEXT, SUB, label, button

        self.store=ReviewStore(directory,expected_queue,expected_receipt)
        self.studio=studio
        self.root=studio.root
        self.tk,self.ImageTk,self.messagebox=tk,ImageTk,messagebox
        self.i=self.store.pending() or 0
        studio.clear()
        self.root.bind("<Key>",self.key)
        head=tk.Frame(self.root,bg=BG)
        head.pack(fill="x",padx=16,pady=10)
        label(head,"BASKETBALL VISION  /  HARD NEGATIVES",11,GREEN,True).pack(side="left")
        button(head,"Home",self.home).pack(side="right")
        self.state=label(head,"",11)
        self.state.pack(side="left",padx=16)
        panel=tk.Frame(self.root,bg=PANEL,padx=14,pady=12)
        panel.pack(side="right",fill="y",padx=(0,12),pady=8)
        label(panel,"Inspect the entire patch",13,TEXT,True).pack(anchor="w",pady=5)
        label(panel,"No visible basketball anywhere?\nUnsure means EXCLUDE. Do not guess.",10,SUB).pack(anchor="w",pady=8)
        label(panel,"Reviewer ID",10,SUB).pack(anchor="w")
        self.name=tk.Entry(panel,font=("Segoe UI",12))
        self.name.insert(0,self.store.reviewer)
        self.name.pack(fill="x",pady=(0,10))
        self.actions=[]
        for title,value in (("A  /  No basketball","verified_absent"),
                            ("R  /  Ball visible","visible_ball"),
                            ("U  /  Unsure","uncertain")):
            b=button(panel,title,lambda v=value:self.decide(v),value=="verified_absent")
            b.pack(fill="x",pady=3);self.actions.append(b)
        for title,fn in (("← Previous",lambda:self.move(-1)),("Next →",lambda:self.move(1)),
                         ("Z  /  Undo",self.undo),("Complete review",self.finish)):
            b=button(panel,title,fn)
            b.pack(fill="x",pady=3)
            if title in ("Z  /  Undo","Complete review"): self.actions.append(b)
        self.status=label(panel,"",10,GREEN)
        self.status.pack(pady=10)
        label(panel,"Draft auto-saves each decision.\nComplete review writes the final JSON.\nNo training is started.",9,SUB).pack(anchor="w")
        self.image=label(self.root,"")
        self.image.pack(fill="both",expand=True,padx=12,pady=4)
        self.draw()

    def draw(self):
        with Image.open(self.store.root/self.store.names[self.i]) as im:
            self.photo=self.ImageTk.PhotoImage(im.copy())
        self.image.config(image=self.photo)
        current=self.store.decisions.get(str(self.i),"pending").replace("_"," ")
        self.state.config(text=f"{self.i+1}/{len(self.store.names)}   |   {len(self.store.decisions)} saved   |   {current}")
        self.status.config(text="Final saved (read-only)" if self.store.final else
                           "All reviewed: complete review" if self.store.pending() is None else "Draft auto-saved on decisions")
        if self.store.final:
            for b in self.actions:b.config(state="disabled")

    def decide(self,value):
        self.store.decide(self.i,value,self.name.get())
        nxt=self.store.pending(self.i+1)
        if nxt is not None:self.i=nxt
        self.draw()

    def move(self,n):
        self.i=min(len(self.store.names)-1,max(0,self.i+n))
        self.draw()

    def undo(self):
        i=self.store.undo()
        if i is not None:self.i=i;self.draw()

    def finish(self):
        path=self.store.finalize()
        self.draw()
        self.messagebox.showinfo("Review saved",f"Saved final review:\n{path}\nNo training started.")

    def home(self):
        self.root.bind("<Key>",self.studio.key)
        self.studio.home()

    def key(self,event):
        if event.widget==self.name:
            return
        key=event.keysym.lower()
        if key in ("left","right"):
            self.move(-1 if key=="left" else 1)
        elif not self.store.final and key in ("a","r","u"):
            self.decide(dict(a="verified_absent",r="visible_ball",u="uncertain")[key])
        elif not self.store.final and key=="z":
            self.undo()
        else:
            return
        return "break"
