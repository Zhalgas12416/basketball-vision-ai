"""Training-only hard-negative nominations from pinned cached observations."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256, file_digest
import json
from math import isfinite
from pathlib import Path
import re

import numpy as np
from PIL import Image

SEED=5729
FLOOR=.05
MIN_SPACING=.2
PER_CLIP=4
SIDE=640
WIDTH,HEIGHT=1920,1080
BACKGROUND_TILES=[(x,y) for y in (0,440) for x in (0,640,1280)]


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()


def queue_digest(queue):
    return sha256(canonical(queue)).hexdigest()


def digest_bytes(image):
    return sha256(image.tobytes()).hexdigest()


def file_sha(path):
    with path.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def crop_origin(u,v):
    return [max(0,min(WIDTH-SIDE,round(u-SIDE/2))),
            max(0,min(HEIGHT-SIDE,round(v-SIDE/2)))]


def rank(value):
    return sha256(canonical([SEED,value])).hexdigest()


def nominate(rows,raw,manifest,*,background_limit=25):
    if len(rows)!=len(raw) or type(background_limit) is not int or background_limit<0:
        raise ValueError("Invalid cached cohort")
    dev=set(manifest["split_plan"]["development"])
    held=set(manifest["split_plan"]["test"])
    if not dev or dev&held:
        raise ValueError("Development/test source overlap")
    hard=[]
    background=defaultdict(list)
    for k,reason in manifest["excluded"].items():
        if reason!="unverified_absence":
            continue
        i=int(k)
        if not 0<=i<len(rows):
            raise ValueError("Invalid development row")
        r=rows[i]
        if r["source"] not in dev or r["source"] in held:
            raise ValueError("Nomination outside approved development")
        if r["state"]!="absent" or r["uncertain"]!="0":
            raise ValueError("Expected previously annotated absence, not uncertain/occluded")
        clip,frame,hits,_=raw[i]
        if (clip,str(frame))!=(r["clip"],str(r["frame"])):
            raise ValueError("Prediction alignment mismatch")
        candidates=[]
        for h in hits:
            if h is None:
                continue
            u,v,s=h
            if not all(isfinite(x) for x in h) or not (0<=u<=WIDTH and 0<=v<=HEIGHT and 0<=s<=1):
                raise ValueError("Invalid cached candidate")
            if s>=FLOOR:
                candidates.append(h)
        base=dict(row=i,source=r["source"],clip=r["clip"],frame=str(r["frame"]),
                  pts=float(r["pts"]),array_sha256=r["array_sha256"])
        if candidates:
            u,v,s=max(candidates,key=lambda h:h[2])
            hard.append(dict(**base,kind="hard",score=s,xy=crop_origin(u,v)))
        else:
            tile=int(rank([r["source"],r["clip"],r["frame"]])[:8],16)%len(BACKGROUND_TILES)
            background[r["source"]].append(dict(**base,kind="background",score=None,
                                               xy=list(BACKGROUND_TILES[tile])))
    selected=[]
    times=defaultdict(list)
    counts=Counter()
    def add(row):
        key=row["source"],row["clip"]
        t=row["pts"]
        if not isfinite(t):
            raise ValueError("Invalid native time")
        if len(times[key])>=PER_CLIP or any(abs(t-v)<MIN_SPACING-1e-9 for v in times[key]):
            return False
        selected.append(row)
        times[key].append(t)
        counts[row["source"]]+=1
        return True
    for row in sorted(hard,key=lambda r:(-r["score"],rank(r["row"]))):
        add(row)
    for source,pool in background.items():
        pool.sort(key=lambda r:rank([source,r["row"]]),reverse=True)
    added=0
    while added<background_limit and any(background.values()):
        source=min((s for s,pool in background.items() if pool),key=lambda s:(counts[s],rank(s)))
        if add(background[source].pop()):
            added+=1
    # Randomized review order is frozen separately from ranking and provenance.
    return sorted(selected,key=lambda r:rank(["review",r["row"]]))


def extract_patches(queue,root,out):
    names=[]
    for i,row in enumerate(queue):
        clip,frame=row["clip"],row["frame"]
        if not re.fullmatch(r"[\w-]+",clip) or not re.fullmatch(r"\d+",frame):
            raise ValueError("Invalid cache path")
        path=(root/clip/(frame+".npy")).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError("Cache path escaped root")
        im=np.load(path,allow_pickle=False)
        if im.shape!=(HEIGHT,WIDTH,3) or im.dtype!=np.uint8 or digest_bytes(im)!=row["array_sha256"]:
            raise ValueError("Native array shape/hash mismatch")
        x,y=row["xy"]
        if type(x) is not int or type(y) is not int or not (0<=x<=WIDTH-SIDE and 0<=y<=HEIGHT-SIDE):
            raise ValueError("Invalid native crop bounds")
        name=f"patch-{i:03d}.png"
        with (out/name).open("xb") as f:
            Image.fromarray(im[y:y+SIDE,x:x+SIDE,::-1]).save(f,format="PNG")
        names.append(name)
    return names


def make_review_html(queue,names):
    if len(queue)!=len(names) or len(set(names))!=len(names):
        raise ValueError("Invalid image list")
    payload=json.dumps({"pin":queue_digest(queue),"images":names}).replace("<","\\u003c")
    return """<!doctype html><meta charset="utf-8"><title>Blind background patch review</title>
<style>body{font:16px system-ui;margin:20px auto;padding:0 14px;max-width:850px}img{max-width:100%;width:640px;height:auto;image-rendering:auto}button,input{font:inherit;padding:8px;margin:4px}#msg{color:#9d251d}</style>
<h2>Blind training-only background review</h2><p>Inspect the entire native 640 × 640 patch. Accept only if there is no visible basketball anywhere. If a visible ball or uncertain ball-like region exists, exclude this patch. Do not guess.</p>
<label>Reviewer ID <input id="reviewer"></label><span id="progress"></span><br><img id="pic" alt="Native unmarked patch"><br>
<button id="back">Back</button><button id="yes">A: verified no basketball</button><button id="no">R: visible basketball / exclude</button><button id="maybe">U: uncertain / exclude</button>
<br><button id="save">Export draft</button><button id="final">Export complete review</button>
<label>Restore <input id="restore" type="file" accept=".json"></label><div id="msg" role="alert"></div>
<script id="data" type="application/json">""" + payload + """</script>
<script>
const d=JSON.parse(document.getElementById("data").textContent), $=id=>document.getElementById(id);
let i=0, decisions={};
function draw(){$("pic").src=d.images[i];$("progress").textContent=(i+1)+"/"+d.images.length+" | reviewed "+Object.keys(decisions).length+" | "+(decisions[i]||"pending")}
function set(v){decisions[i]=v;const n=d.images.findIndex((_,j)=>j>i&&decisions[j]===undefined);const k=d.images.findIndex((_,j)=>decisions[j]===undefined);if(n>=0)i=n;else if(k>=0)i=k;draw()}
$("yes").onclick=()=>set("verified_absent");$("no").onclick=()=>set("visible_ball");$("maybe").onclick=()=>set("uncertain");$("back").onclick=()=>{if(i>0)i--;draw()};
document.addEventListener("keydown",e=>{if(e.target.tagName==="INPUT")return;if(e.key.toLowerCase()==="a")set("verified_absent");if(e.key.toLowerCase()==="r")set("visible_ball");if(e.key.toLowerCase()==="u")set("uncertain")});
function download(draft){const reviewer=$("reviewer").value.trim();if(!reviewer){$("msg").textContent="Enter reviewer ID";return}if(!draft&&Object.keys(decisions).length!==d.images.length){$("msg").textContent="Complete every patch";return}const x={queue_sha256:d.pin,reviewer,decisions};if(draft)x.draft=true;const link=document.createElement("a");link.href=URL.createObjectURL(new Blob([JSON.stringify(x,null,2)],{type:"application/json"}));link.download=draft?"hard-negative-draft.json":"hard-negative-review.json";link.click();setTimeout(()=>URL.revokeObjectURL(link.href),1000);$("msg").textContent="Local export saved."}
$("save").onclick=()=>download(true);$("final").onclick=()=>download(false);
$("restore").onchange=async e=>{try{const x=JSON.parse(await e.target.files[0].text());if(x.queue_sha256!==d.pin||!x.reviewer||!x.decisions)throw Error("Wrong review queue");for(const [k,v] of Object.entries(x.decisions)){if(!/^(0|[1-9][0-9]*)$/.test(k)||Number(k)>=d.images.length||!["verified_absent","visible_ball","uncertain"].includes(v))throw Error("Malformed decision")};if(Object.keys(decisions).length&&!confirm("Replace current decisions?"))return;decisions=x.decisions;$("reviewer").value=x.reviewer;const j=d.images.findIndex((_,k)=>decisions[k]===undefined);i=j>=0?j:0;draw()}catch(err){$("msg").textContent=String(err)}};draw();
</script>"""


def overlay(queue,review):
    if review.get("draft") is True or review.get("queue_sha256")!=queue_digest(queue):
        raise ValueError("Draft or wrong queue pin")
    reviewer=review.get("reviewer")
    if not isinstance(reviewer,str) or not reviewer.strip():
        raise ValueError("Independent reviewer required")
    decisions=review["decisions"]
    if set(decisions)!={str(i) for i in range(len(queue))}:
        raise ValueError("Incomplete review")
    if len({r["array_sha256"] for r in queue})!=len(queue):
        raise ValueError("Duplicate source array in frozen queue")
    accepted=[]
    for i,row in enumerate(queue):
        flag=decisions[str(i)]
        if flag=="verified_absent":
            accepted.append(dict(array_sha256=row["array_sha256"],xy=row["xy"],
                                 reason="human reviewed complete native patch: no visible basketball",
                                 reviewer=reviewer))
        elif flag not in ("visible_ball","uncertain"):
            raise ValueError("Unknown review decision")
    return {"schema":"hard-negative-overlay-v1","queue_sha256":queue_digest(queue),
            "negatives":accepted,"counts":dict(Counter(decisions.values()))}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    cmd=parser.add_subparsers(dest="mode",required=True)
    p=cmd.add_parser("prepare")
    for name in ("dataset","labels","raw","complete","arrays","out"):
        p.add_argument("--"+name,required=True,type=Path)
    for name in ("dataset-sha256","complete-sha256"):
        p.add_argument("--"+name,required=True)
    o=cmd.add_parser("overlay")
    for name in ("queue","review","out"):
        o.add_argument("--"+name,required=True,type=Path)
    o.add_argument("--queue-sha256",required=True)
    args=parser.parse_args()
    if args.mode=="overlay":
        queue=json.loads(args.queue.read_text(encoding="utf-8-sig"))
        review=json.loads(args.review.read_text(encoding="utf-8-sig"))
        if queue_digest(queue)!=args.queue_sha256:
            raise ValueError("Frozen queue pin mismatch")
        result=overlay(queue,review)
        with args.out.open("x",encoding="utf-8") as f:
            json.dump(result,f,indent=2)
        print(json.dumps(result["counts"]))
        return
    if file_sha(args.dataset)!=args.dataset_sha256 or file_sha(args.complete)!=args.complete_sha256:
        raise ValueError("Dataset/collector pin mismatch")
    m=json.loads(args.dataset.read_text(encoding="utf-8-sig"))
    c=json.loads(args.complete.read_text(encoding="utf-8-sig"))
    if file_sha(args.labels)!=m["inputs"]["labels.csv"] or file_sha(args.raw)!=c["raw_sha256"]:
        raise ValueError("Label or cached prediction pin mismatch")
    with args.labels.open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    raw=[json.loads(line) for line in args.raw.read_text(encoding="utf-8").splitlines()]
    if c["count"]!=len(rows):
        raise ValueError("Collector row count mismatch")
    queue=nominate(rows,raw,m)
    if not queue:
        raise ValueError("No usable nominations")
    args.out.mkdir(parents=True,exist_ok=False)
    names=extract_patches(queue,args.arrays,args.out)
    with (args.out/"queue.json").open("x",encoding="utf-8") as f:
        json.dump(queue,f,indent=2)
    (args.out/"review.html").write_text(make_review_html(queue,names),encoding="utf-8")
    (args.out/"receipt.json").write_text(json.dumps({"queue_sha256":queue_digest(queue),
        "dataset_sha256":args.dataset_sha256,"collector_sha256":args.complete_sha256,
        "patch_sha256":{n:file_sha(args.out/n) for n in names}},indent=2),encoding="utf-8")
    counts=Counter(x["kind"] for x in queue)
    print(json.dumps({"nominations":len(queue),"kind":dict(counts),"clips":len({x["clip"] for x in queue}),
                      "sources":len({x["source"] for x in queue}),"queue_sha256":queue_digest(queue)},indent=2))


if __name__=="__main__":
    main()
