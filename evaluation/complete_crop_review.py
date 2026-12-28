"""C.2AK: review complete physical-ball inventories on exact training crops."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

from PIL import Image
from evaluation.hard_negative_queue import file_sha,canonical
from evaluation.hard_negative_studio import atomic_json

DECISIONS=("single_confirmed","extra_or_wrong","uncertain")
SEED=5729


def choose(plan):
    """One-fold training-source pilot; all partials plus 10 visible/group."""
    selected=[]
    for g in (1,2):
        rows=[x for x in plan["old_positive"] if x["group"]==g]
        partial=[x for x in rows if x["state"]=="partial"]
        visible=[x for x in rows if x["state"]=="visible"]
        if len(visible)<10 or not partial:raise ValueError("Insufficient source stratum")
        visible.sort(key=lambda x:sha256(f"{SEED}/{g}/{x['index']}".encode()).hexdigest())
        selected.extend(dict(kind="old_positive",**x) for x in partial+visible[:10])
        selected.extend(dict(kind="new_positive",**x) for x in plan["new_positive"] if x["group"]==g)
    if any(x["group"]==0 for x in selected):raise ValueError("Held source included")
    return sorted(selected,key=lambda x:sha256(f"{SEED}/{x['kind']}/{x['index']}".encode()).hexdigest())


def prepare(base,out):
    # Lazy import: cloud review logic can be tested without PyTorch.
    from evaluation.trainable_ball_trial import Dataset,PLAN_SHA
    d=Dataset(base);selected=choose(d.plan)
    if len(selected)!=57:raise ValueError("Unexpected frozen pilot count")
    out.mkdir(parents=True,exist_ok=False)
    for i,row in enumerate(selected):
        img,_,r=d.get(row["kind"],row["index"])
        name=f"crop-{i:03}.png"
        with (out/name).open("xb") as f:Image.fromarray(img[:,:,::-1]).save(f,format="PNG")
        row.update(file=name,image_sha256=file_sha(out/name),box=r["box"],id=str(i))
    panel=dict(schema="complete-crop-review-v1",plan_sha256=PLAN_SHA,held_group=0,cases=selected)
    with (out/"panel.json").open("x",encoding="utf8") as f:json.dump(panel,f,indent=2,allow_nan=False)
    print(json.dumps(dict(count=len(selected),panel_sha256=file_sha(out/"panel.json"),
                          by_state=dict(Counter(x["state"] for x in selected)))))


def load_panel(folder,pin):
    if file_sha(folder/"panel.json")!=pin:raise ValueError("Panel changed")
    p=json.loads((folder/"panel.json").read_bytes())
    cases=p["cases"]
    if p["schema"]!="complete-crop-review-v1" or p["held_group"]!=0 or len(cases)!=57:
        raise ValueError("Unexpected panel")
    seen=set()
    for i,r in enumerate(cases):
        key=(r["kind"],r["index"])
        if (r["id"]!=str(i) or r["file"]!=f"crop-{i:03}.png" or r["group"] not in (1,2)
            or key in seen or r["state"] not in ("partial","visible")):raise ValueError("Invalid case identity")
        seen.add(key)
        path=(folder/r["file"]).resolve()
        if path.parent!=folder.resolve() or file_sha(path)!=r["image_sha256"]:raise ValueError("Image changed")
        with Image.open(path) as im:
            if (im.size,im.mode,im.format)!=((640,640),"RGB","PNG"):raise ValueError("Native crop changed")
            im.verify()
    return p


def summarize(panel,review,pin):
    if (review.get("panel_sha256")!=pin or not review.get("reviewer","").strip()
        or set(review["decisions"])!={r["id"] for r in panel["cases"]}
        or any(v not in DECISIONS for v in review["decisions"].values())):
        raise ValueError("Incomplete or mismatched human review")
    counts=Counter(review["decisions"].values());by=Counter();accepted=[]
    for r in panel["cases"]:
        d=review["decisions"][r["id"]];by[(r["kind"],r["group"],r["state"],d)]+=1
        if d=="single_confirmed":
            accepted.append({k:r[k] for k in ("kind","index","group","state","image_sha256","box")})
    return dict(status="REVIEW_ONLY",fit_authorized=False,counts=dict(counts),
                by_group=[dict(kind=k,group=g,state=s,decision=d,count=n) for (k,g,s,d),n in sorted(by.items())],
                complete_positive=accepted)


class Review:
    def __init__(self,root,folder,pin):
        import tkinter as tk
        from tkinter import messagebox
        from PIL import ImageTk
        self.root=root;self.folder=folder;self.pin=pin;self.panel=load_panel(folder,pin)
        self.path=folder/"reviews.json";self.revision=file_sha(self.path) if self.path.exists() else None
        self.doc=json.loads(self.path.read_bytes()) if self.revision else dict(panel_sha256=pin,reviewer="",decisions={})
        if self.doc["panel_sha256"]!=pin or any(k not in {r["id"] for r in self.panel["cases"]} or v not in DECISIONS for k,v in self.doc["decisions"].items()):
            raise ValueError("Wrong saved review")
        self.history=[];self.tk=tk;self.msg=messagebox;self.ImageTk=ImageTk
        root.title("Basketball Vision / Complete Crop Review");root.configure(bg="#172033")
        header=tk.Frame(root,bg="#172033");header.pack(fill="x",pady=6)
        self.status=tk.Label(header,text="",fg="white",bg="#172033",font=("Segoe UI",12,"bold"));self.status.pack(side="left",padx=10)
        tk.Label(header,text="Reviewer:",fg="white",bg="#172033").pack(side="right")
        self.reviewer=tk.StringVar(value=self.doc["reviewer"])
        tk.Entry(header,textvariable=self.reviewer,width=14).pack(side="right",padx=6)
        body=tk.Frame(root,bg="#172033");body.pack(fill="both",expand=True)
        self.canvas=tk.Canvas(body,width=640,height=640,bg="#111827",highlightthickness=0);self.canvas.pack(side="left",padx=10,pady=4)
        side=tk.Frame(body,bg="#172033");side.pack(side="left",fill="y",padx=8)
        tk.Label(side,fg="white",bg="#172033",justify="left",wraplength=260,text="Review the ENTIRE 640px crop.\n\nThe cyan box marks the previously labeled active ball. Confirm only if the box is correct AND there are no other visible physical basketballs anywhere in the crop. A spare ball still counts as a ball.\n\nIf additional ball, inaccurate box, or uncertainty, do not confirm.",font=("Segoe UI",11)).pack(pady=14)
        for title,fn in [("S — Only marked ball",lambda:self.decide(DECISIONS[0])),
                         ("M — Extra ball / wrong box",lambda:self.decide(DECISIONS[1])),
                         ("U — Unsure",lambda:self.decide(DECISIONS[2])),
                         ("Z — Undo",self.undo),("A / D — Previous / next",lambda:self.show(min(self.i+1,len(self.panel["cases"])-1)))]:
            tk.Button(side,text=title,command=fn,width=26,pady=7).pack(pady=4)
        root.bind("<Key>",self.key)
        self.show(next((i for i,r in enumerate(self.panel["cases"]) if r["id"] not in self.doc["decisions"]),0))
    def show(self,i):
        self.i=i;r=self.panel["cases"][i]
        with Image.open(self.folder/r["file"]) as im:self.photo=self.ImageTk.PhotoImage(im.copy())
        self.canvas.delete("all");self.canvas.create_image(0,0,anchor="nw",image=self.photo)
        x,y,w,h=r["box"];m=3
        self.canvas.create_rectangle(x-m,y-m,x+w+m,y+h+m,outline="#00fcff",width=2)
        self.status.config(text=f"{i+1}/57  |  {len(self.doc['decisions'])} saved  |  {self.doc['decisions'].get(r['id'],'unreviewed')}")
    def save(self):
        if self.revision!=(file_sha(self.path) if self.path.exists() else None):raise ValueError("Review changed in another window")
        atomic_json(self.path,self.doc);self.revision=file_sha(self.path)
    def decide(self,value):
        reviewer=self.reviewer.get().strip()
        if not reviewer or (self.doc["decisions"] and reviewer!=self.doc["reviewer"]):
            self.msg.showerror("Reviewer","Enter the same reviewer ID.");return
        r=self.panel["cases"][self.i];key=r["id"]
        self.history.append((self.i,self.doc["decisions"].get(key)))
        self.doc["reviewer"]=reviewer;self.doc["decisions"][key]=value;self.save()
        n=len(self.panel["cases"]);j=next((i%n for i in range(self.i+1,self.i+1+n) if str(i%n) not in self.doc["decisions"]),None)
        if j is None:
            self.show(self.i);self.msg.showinfo("Saved","All 57 choices saved. Close the window and tell Dot you're done.")
        else:self.show(j)
    def undo(self):
        if self.history:
            i,old=self.history.pop();key=str(i)
            if old is None:self.doc["decisions"].pop(key,None)
            else:self.doc["decisions"][key]=old
            self.save();self.show(i)
    def key(self,e):
        if isinstance(e.widget,self.tk.Entry):return
        k=e.keysym.lower()
        if k in ("s","m","u"):self.decide(DECISIONS[("s","m","u").index(k)])
        elif k=="z":self.undo()
        elif k in ("a","d"):self.show(max(0,min(len(self.panel["cases"])-1,self.i+(1 if k=="d" else -1))))


def main():
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest="mode",required=True)
    q=s.add_parser("prepare");q.add_argument("--base",type=Path,required=True);q.add_argument("--out",type=Path,required=True)
    for name in ("check","review","summarize"):
        q=s.add_parser(name);q.add_argument("--folder",type=Path,required=True);q.add_argument("--panel-sha256",required=True)
        if name=="summarize":q.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.mode=="prepare":prepare(a.base,a.out);return
    panel=load_panel(a.folder,a.panel_sha256)
    if a.mode=="check":print(json.dumps(dict(count=len(panel["cases"]),by_state=dict(Counter(x["state"] for x in panel["cases"])))))
    elif a.mode=="review":
        import tkinter as tk
        root=tk.Tk();Review(root,a.folder,a.panel_sha256);root.mainloop()
    else:
        doc=json.loads((a.folder/"reviews.json").read_bytes())
        r=summarize(panel,doc,a.panel_sha256)
        with a.out.open("x",encoding="utf8") as f:json.dump(r,f,indent=2,allow_nan=False)
        print(json.dumps(dict(counts=r["counts"],by_group=r["by_group"])))


if __name__=="__main__":main()
