"""Contextual role review of the exact C.2W hard detector nominations.

Physical-ball patch labels remain unchanged; this panel labels candidate
points, not background training images and not box-score events.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from hashlib import sha256
from pathlib import Path
import re

import numpy as np
from PIL import Image

from evaluation.hard_negative_queue import canonical,queue_digest,overlay,file_sha,crop_origin,digest_bytes
from evaluation.hard_negative_studio import ReviewStore,atomic_json

ROLES=("active","inactive","not_ball","uncertain")


def panel_digest(p):
    return sha256(canonical(p)).hexdigest()


def read(p):return json.loads(p.read_text(encoding="utf-8-sig"))


def build_panel(queue,review,raw,manifest):
    overlay(queue,review)  # require full independently verified prior review
    dev=set(manifest["split_plan"]["development"]);test=set(manifest["split_plan"]["test"])
    if not dev or dev&test:raise ValueError("Source split overlap")
    cases=[]
    for i,r in enumerate(queue):
        if r["kind"]!="hard" or review["decisions"][str(i)]!="visible_ball":continue
        n=r["row"]
        if (r["source"] not in dev or manifest["excluded"].get(str(n))!="unverified_absence"
                or not 0<=n<len(raw)):
            raise ValueError("Candidate outside frozen development")
        clip,frame,hits,_=raw[n]
        if (str(clip),str(frame))!=(str(r["clip"]),str(r["frame"])):
            raise ValueError("Candidate row mismatch")
        possible=[h for h in hits if h is not None and h[2]>=.05]
        if not possible:raise ValueError("Hard candidate missing")
        u,v,s=max(possible,key=lambda h:h[2])
        if (s!=r["score"] or crop_origin(u,v)!=r["xy"]
                or not np.isfinite([u,v,s]).all() or not (0<=u<=1920 and 0<=v<=1080)):
            raise ValueError("Hard nomination provenance mismatch")
        key=f"role-{len(cases)+1:03d}"
        cases.append(dict(id=key,queue_index=i,row=n,source=r["source"],clip=r["clip"],frame=r["frame"],
                          array_sha256=r["array_sha256"],xy=r["xy"],point=[u,v],score=s,
                          scene=key+"-scene.png",patch=key+"-patch.png"))
    if not cases:raise ValueError("No eligible role cases")
    return dict(schema="active-ball-role-panel-v1",queue_sha256=queue_digest(queue),cases=cases)


def summarize(panel,review):
    if (review.get("draft") is True or review.get("panel_sha256")!=panel_digest(panel)
            or not isinstance(review.get("reviewer"),str) or not review["reviewer"].strip()):
        raise ValueError("Wrong panel, draft or missing reviewer")
    d=review.get("decisions")
    if not isinstance(d,dict) or set(d)!={c["id"] for c in panel["cases"]} or any(v not in ROLES for v in d.values()):
        raise ValueError("Complete all candidate roles")
    return dict(scope="Selected hard nominations in prior physical-ball-containing patches; not detector accuracy",
                counts=dict(Counter(d.values())),
                at_035=dict(Counter(d[c["id"]] for c in panel["cases"] if c["score"]>=.35)),
                at_042=dict(Counter(d[c["id"]] for c in panel["cases"] if c["score"]>=.42)),
                training_labels=[])


def prepare(a):
    if file_sha(a.manifest)!=a.manifest_sha256 or file_sha(a.complete)!=a.complete_sha256:
        raise ValueError("Manifest/collector pin mismatch")
    m=read(a.manifest);complete=read(a.complete)
    if file_sha(a.raw)!=complete["raw_sha256"] or file_sha(a.labels)!=m["inputs"]["labels.csv"]:
        raise ValueError("Frozen collector/labels mismatch")
    s=ReviewStore(a.queue_dir,a.queue_sha256,a.receipt_sha256)
    if not s.final or file_sha(s.final_path)!=a.review_sha256:raise ValueError("Prior human review pin mismatch")
    raw=[json.loads(l) for l in a.raw.read_text().splitlines()]
    with a.labels.open(encoding="utf-8-sig",newline="") as f:labels=list(csv.DictReader(f))
    if len(raw)!=len(labels) or len(raw)!=complete["count"]:raise ValueError("Collector alignment")
    p=build_panel(s.queue,read(s.final_path),raw,m)
    if len(p["cases"])!=19:raise ValueError("Unexpected fixed cohort")
    p["inputs"]=dict(manifest_sha256=a.manifest_sha256,complete_sha256=a.complete_sha256,
                     review_sha256=a.review_sha256,receipt_sha256=a.receipt_sha256)
    a.out.mkdir(parents=True,exist_ok=False)
    receipt={}
    for c in p["cases"]:
        row=labels[c["row"]]
        if any(str(row[k])!=str(c[k]) for k in ("source","clip","frame","array_sha256")):
            raise ValueError("Native label identity mismatch")
        if not re.fullmatch(r"[\w-]+",str(c["clip"])) or not re.fullmatch(r"\d+",str(c["frame"])):
            raise ValueError("Unsafe array path")
        path=(a.arrays/str(c["clip"])/(str(c["frame"])+".npy")).resolve()
        if not path.is_relative_to(a.arrays.resolve()):raise ValueError("Unsafe array path")
        im=np.load(path,allow_pickle=False)
        if im.shape!=(1080,1920,3) or im.dtype!=np.uint8 or digest_bytes(im)!=c["array_sha256"]:
            raise ValueError("Native frame hash mismatch")
        x,y=c["xy"];patch=im[y:y+640,x:x+640,::-1]
        old=s.root/s.names[c["queue_index"]]
        with Image.open(old) as orig:
            if not np.array_equal(np.asarray(orig),patch):raise ValueError("Prior reviewed patch differs")
        with (a.out/c["scene"]).open("xb") as f:Image.fromarray(im[:,:,::-1]).save(f,format="PNG")
        with (a.out/c["patch"]).open("xb") as f:Image.fromarray(patch).save(f,format="PNG")
        for name in (c["scene"],c["patch"]):receipt[name]=file_sha(a.out/name)
    (a.out/"panel.json").write_text(json.dumps(p,indent=2),encoding="utf-8")
    (a.out/"receipt.json").write_text(json.dumps(dict(panel_sha256=panel_digest(p),image_sha256=receipt),indent=2),encoding="utf-8")
    print(json.dumps(dict(panel_sha256=panel_digest(p),receipt_sha256=file_sha(a.out/"receipt.json"),
                          count=len(p["cases"]),at_035=sum(c["score"]>=.35 for c in p["cases"]),
                          at_042=sum(c["score"]>=.42 for c in p["cases"]))))


class RoleStore:
    def __init__(self,root,pin=None,receipt_pin=None):
        self.root=Path(root).resolve();self.panel=read(self.root/"panel.json")
        self.pin=panel_digest(self.panel);self.cases=self.panel["cases"]
        self.receipt_pin=file_sha(self.root/"receipt.json")
        if (pin is not None and pin!=self.pin) or (receipt_pin is not None and receipt_pin!=self.receipt_pin):
            raise ValueError("Role panel pin mismatch")
        self.check_media()
        self.draft=self.root/"active-ball-role-draft.json";self.final=self.root/"active-ball-role-review.json"
        self.done=self.final.exists();self.reviewer="";self.decisions={};self.history=[]
        self.rev=self.version()
        if self.done or self.draft.exists():
            d=read(self.final if self.done else self.draft)
            if d.get("panel_sha256")!=self.pin or not d.get("reviewer"):
                raise ValueError("Role review mismatch")
            self.reviewer=d["reviewer"];self.decisions=d["decisions"]
            if self.done:summarize(self.panel,d)
            elif d.get("draft") is not True or any(k not in {c["id"] for c in self.cases} or v not in ROLES for k,v in self.decisions.items()):
                raise ValueError("Invalid draft")

    def check_media(self):
        if panel_digest(read(self.root/"panel.json"))!=self.pin or file_sha(self.root/"receipt.json")!=self.receipt_pin:
            raise ValueError("Role panel changed")
        r=read(self.root/"receipt.json");pins=r["image_sha256"]
        expected={c[k] for c in self.cases for k in ("scene","patch")}
        if r["panel_sha256"]!=self.pin or set(pins)!=expected:raise ValueError("Role receipt mismatch")
        for c in self.cases:
            for kind,size in (("scene",(1920,1080)),("patch",(640,640))):
                name=c[kind];path=self.root/name
                if path.resolve().parent!=self.root or file_sha(path)!=pins[name]:
                    raise ValueError("Role image pin mismatch")
                with Image.open(path) as im:
                    if im.size!=size or im.mode!="RGB":raise ValueError("Role image geometry")
                    im.verify()

    def version(self):return file_sha(self.draft) if self.draft.exists() else None

    def check_write(self):
        if self.done or self.final.exists():raise ValueError("Final role review is read-only")
        if self.version()!=self.rev:raise ValueError("Review changed in another window")

    def pending(self,start=0):
        n=len(self.cases)
        return next((i%n for i in range(start,start+n) if self.cases[i%n]["id"] not in self.decisions),None)

    def write(self,d,reviewer):
        self.check_write();atomic_json(self.draft,dict(panel_sha256=self.pin,reviewer=reviewer,decisions=d,draft=True))
        self.decisions=d;self.reviewer=reviewer;self.rev=self.version()

    def decide(self,i,value,reviewer):
        self.check_write()
        if not 0<=i<len(self.cases) or value not in ROLES or not reviewer.strip():raise ValueError("Enter reviewer and explicit role")
        reviewer=reviewer.strip()
        if self.decisions and reviewer!=self.reviewer:raise ValueError("Reviewer must match draft")
        key=self.cases[i]["id"];old=self.decisions.get(key)
        self.write(dict(self.decisions,**{key:value}),reviewer);self.history.append((i,old))

    def undo(self):
        if not self.history:return None
        i,old=self.history[-1];key=self.cases[i]["id"];d=dict(self.decisions)
        if old is None:d.pop(key,None)
        else:d[key]=old
        self.write(d,self.reviewer);self.history.pop();return i

    def finish(self):
        self.check_write();self.check_media()
        doc=dict(panel_sha256=self.pin,reviewer=self.reviewer,decisions=self.decisions)
        summarize(self.panel,doc)
        with self.final.open("x",encoding="utf-8") as f:json.dump(doc,f,indent=2,allow_nan=False)
        self.done=True
        return self.final


class RoleView:
    def __init__(self,studio,root,pin=None,receipt_pin=None):
        import tkinter as tk
        from tkinter import messagebox
        from PIL import ImageTk
        from evaluation.annotation_studio import BG,PANEL,GREEN,SUB,label,button
        self.store=RoleStore(root,pin,receipt_pin);self.studio=studio
        self.root=studio.root;self.tk=tk;self.ImageTk=ImageTk;self.msg=messagebox
        self.i=self.store.pending() or 0;self.zoom=False
        studio.clear();self.root.geometry("1260x780");self.root.bind("<Key>",self.key)
        head=tk.Frame(self.root,bg=BG);head.pack(fill="x",padx=12,pady=8)
        label(head,"BASKETBALL VISION / CANDIDATE ROLE",11,GREEN,True).pack(side="left")
        self.status=label(head,"",11);self.status.pack(side="left",padx=12)
        button(head,"Home",self.home).pack(side="right")
        pane=tk.Frame(self.root,bg=PANEL,padx=10,pady=12);pane.pack(side="right",fill="y")
        label(pane,"What is circled?",13,GREEN,True).pack(pady=5)
        label(pane,"Use the full scene and patch.\nUnsure = U. Label the candidate,\nnot any other ball in the scene.",10,SUB).pack(pady=5)
        label(pane,"Reviewer ID",10,SUB).pack(anchor="w")
        self.name=tk.Entry(pane,font=("Segoe UI",12));self.name.insert(0,self.store.reviewer);self.name.pack(fill="x",pady=8)
        self.actions=[]
        for title,v in (("A  Game ball","active"),("S  Spare / inactive","inactive"),("N  Not a ball","not_ball"),("U  Unsure","uncertain")):
            b=button(pane,title,lambda v=v:self.decide(v));b.pack(fill="x",pady=3);self.actions.append(b)
        for title,fn in (("Space  Full / patch",self.toggle),("Previous",lambda:self.move(-1)),("Next",lambda:self.move(1)),("Z  Undo",self.undo),("Complete review",self.finish)):
            b=button(pane,title,fn);b.pack(fill="x",pady=3)
            if title in ("Z  Undo","Complete review"):self.actions.append(b)
        self.image=label(self.root,"");self.image.pack(fill="both",expand=True,padx=8)
        self.draw()

    def draw(self):
        from PIL import ImageDraw
        c=self.store.cases[self.i]
        with Image.open(self.store.root/c["patch" if self.zoom else "scene"]) as original:
            im=original.copy()
        u,v=c["point"]
        if self.zoom:
            u-=c["xy"][0];v-=c["xy"][1];radius=14
        else:
            im=im.resize((900,506));u*=900/1920;v*=506/1080;radius=10
        draw=ImageDraw.Draw(im);draw.ellipse((u-radius,v-radius,u+radius,v+radius),outline="#ff3840",width=3)
        self.photo=self.ImageTk.PhotoImage(im);self.image.config(image=self.photo)
        self.status.config(text=f"{self.i+1}/{len(self.store.cases)} | {len(self.store.decisions)} saved | {self.store.decisions.get(c['id'],'pending')}")
        if self.store.done:
            for b in self.actions:b.config(state="disabled")

    def decide(self,value):
        self.store.decide(self.i,value,self.name.get())
        nxt=self.store.pending(self.i+1)
        if nxt is not None:self.i=nxt;self.zoom=False
        self.draw()

    def move(self,n):
        self.i=max(0,min(len(self.store.cases)-1,self.i+n));self.zoom=False;self.draw()
    def toggle(self):self.zoom=not self.zoom;self.draw()
    def undo(self):
        i=self.store.undo()
        if i is not None:self.i=i;self.draw()
    def finish(self):
        path=self.store.finish();self.draw();self.msg.showinfo("Role review saved",str(path))
    def home(self):
        self.root.bind("<Key>",self.studio.key);self.studio.home()
    def key(self,event):
        if event.widget==self.name:return
        k=event.keysym.lower()
        if k=="space":self.toggle()
        elif k in ("left","right"):self.move(-1 if k=="left" else 1)
        elif not self.store.done and k in ("a","s","n","u"):
            self.decide(dict(a="active",s="inactive",n="not_ball",u="uncertain")[k])
        elif not self.store.done and k=="z":self.undo()
        else:return
        return "break"


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="mode",required=True)
    a=sub.add_parser("prepare")
    for n in ("manifest","complete","raw","labels","arrays","queue-dir","out"):a.add_argument("--"+n,type=Path,required=True)
    for n in ("manifest-sha256","complete-sha256","queue-sha256","receipt-sha256","review-sha256"):a.add_argument("--"+n,required=True)
    b=sub.add_parser("summarize");b.add_argument("--folder",type=Path,required=True)
    b.add_argument("--panel-sha256",required=True);b.add_argument("--receipt-sha256",required=True)
    b.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    if args.mode=="prepare":prepare(args)
    else:
        s=RoleStore(args.folder,args.panel_sha256,args.receipt_sha256)
        if not s.done:raise ValueError("No final role review")
        result=summarize(s.panel,read(s.final))
        with args.out.open("x",encoding="utf-8") as f:json.dump(result,f,indent=2)
        print(json.dumps(result))


if __name__=="__main__":main()
