"""Local-only adjudication of C.2U's frozen review queue. No stat credits."""
from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256, file_digest
import json
from math import isfinite
from pathlib import Path
import re

FPS=30
CONTEXT=90
ATTEMPT={"made","missed","shot_unknown"}
DECISIONS=ATTEMPT|{"duplicate","not_shot","uncertain"}


def digest(doc):
    return sha256(json.dumps(doc,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def file_sha(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path,value):
    with path.open("x",encoding="utf-8") as f:
        json.dump(value,f,indent=2,allow_nan=False)


def build_panel(queue,queue_pin,source_pin,first,last):
    if any(not isinstance(pin,str) or not re.fullmatch(r"[0-9a-f]{64}",pin)
           for pin in (queue_pin,source_pin)):
        raise ValueError("Expected SHA-256 pins")
    if type(first) is not int or type(last) is not int or not 0<=first<=last:
        raise ValueError("Bad native interval")
    rows=queue["review_queue"]
    if not isinstance(rows,list) or not rows:
        raise ValueError("Empty review queue")
    ids=set(); cases=[]
    for i,row in enumerate(rows,1):
        a,b=row["start_frame_id"],row["end_frame_id"]
        ident=row["event_id"]
        if (row["event_type"]!="SHOT_ATTEMPT" or row["status"]!="REVIEW"
                or row["outcome"]!="UNKNOWN"
                or any(row[k] is not None for k in ("team","player_id","recipient_id","points"))
                or type(a) is not int or type(b) is not int or not first<=a<=b<=last
                or not isinstance(ident,str) or not ident or ident in ids):
            raise ValueError("Invalid provisional shot or interval")
        ids.add(ident)
        key=f"shot-{i:03d}"
        cases.append(dict(id=key,clip=key+".mp4",candidate_id=ident,
                          evidence_first=a,evidence_last=b,
                          clip_first=max(first,a-CONTEXT),clip_last=min(last,b+CONTEXT)))
    return dict(schema="shot-adjudication-panel-v1",queue_sha256=queue_pin,
                source_sha256=source_pin,fps=FPS,first=first,last=last,cases=cases)


def validate_receipt(panel,receipt,root):
    if receipt.get("panel_sha256")!=digest(panel):
        raise ValueError("Panel receipt mismatch")
    cases=panel["cases"]; clips=receipt.get("clips")
    if (not isinstance(clips,dict) or set(clips)!={c["clip"] for c in cases}
            or len(clips)!=len(cases)):
        raise ValueError("Clip inventory mismatch")
    for c in cases:
        name=c["clip"]
        if not re.fullmatch(r"shot-\d+\.mp4",name):
            raise ValueError("Invalid clip name")
        p=root/name; r=clips[name]
        if (p.resolve().parent!=root.resolve() or file_sha(p)!=r.get("sha256")
                or r.get("frames")!=c["clip_last"]-c["clip_first"]+1):
            raise ValueError("Clip receipt mismatch")


def summarize(panel,review):
    if (review.get("draft") is True or review.get("panel_sha256")!=digest(panel)
            or not isinstance(review.get("reviewer"),str) or not review["reviewer"].strip()):
        raise ValueError("Draft, wrong panel or missing reviewer")
    labels=review.get("decisions"); ids={c["id"] for c in panel["cases"]}
    if not isinstance(labels,dict) or set(labels)!=ids:
        raise ValueError("Complete every candidate")
    counts=Counter()
    for i,x in labels.items():
        if not isinstance(x,dict) or set(x)!={"decision","duplicate_of"}:
            raise ValueError("Invalid decision")
        v,d=x["decision"],x["duplicate_of"]
        if v not in DECISIONS or (v!="duplicate" and d is not None):
            raise ValueError("Invalid decision or duplicate link")
        if v=="duplicate":
            if d==i or d not in ids or labels[d].get("decision") not in ATTEMPT:
                raise ValueError("Duplicate must directly identify a different unique reviewed attempt")
        counts[v]+=1
    seconds=review.get("review_seconds")
    if seconds is not None and (type(seconds) not in (int,float) or not isfinite(seconds) or seconds<0):
        raise ValueError("Invalid self-reported review duration")
    return dict(schema="shot-adjudication-summary-v1",panel_sha256=digest(panel),
                candidates=len(ids),unique_reviewed_attempts=sum(counts[v] for v in ATTEMPT),
                outcome_counts={v:counts[v] for v in ("made","missed","shot_unknown")},
                duplicate_count=counts["duplicate"],not_shot_count=counts["not_shot"],
                uncertain_count=counts["uncertain"],review_seconds=seconds,credits=[])


def render_clips(source,panel,out):
    """Decode only pinned windows, preserving exact 30 Hz native source times.

    Encode silent native-size H.264 review clips; verify contiguous output PTS,
    frame counts, dimensions and no audio. Never use them as ground truth
    detector inputs.
    """
    import av
    clips={}
    with av.open(str(source)) as src:
        st=src.streams.video[0]
        st.codec_context.thread_count=3
        if st.average_rate!=FPS or st.start_time!=0 or st.time_base is None:
            raise ValueError("Unexpected native cadence/origin")
        width,height=st.codec_context.width,st.codec_context.height
        for c in panel["cases"]:
            lo,hi=c["clip_first"],c["clip_last"]
            start=Fraction(lo,FPS)
            src.seek(int(start/st.time_base),stream=st,backward=True)
            path=out/c["clip"]; count=0
            with av.open(str(path),"w",options={"movflags":"+faststart"}) as dst:
                st_out=dst.add_stream("libx264",rate=FPS)
                st_out.width,st_out.height=width,height
                st_out.pix_fmt="yuv420p"
                st_out.codec_context.options={"preset":"veryfast","crf":"18","threads":"3"}
                for frame in src.decode(st):
                    if frame.pts is None or frame.time_base is None:
                        raise ValueError("Missing native clock")
                    pts=frame.pts*frame.time_base
                    if pts<start:
                        continue
                    if pts!=Fraction(lo+count,FPS):
                        raise ValueError("Source frame clock mismatch")
                    if (frame.width,frame.height)!=(width,height):
                        raise ValueError("Source dimensions changed")
                    native=frame.reformat(format="yuv420p")
                    native.pts=count;native.time_base=Fraction(1,FPS)
                    for packet in st_out.encode(native):dst.mux(packet)
                    count+=1
                    if lo+count>hi:break
                for packet in st_out.encode():dst.mux(packet)
            if count!=hi-lo+1:raise ValueError("Truncated native clip")
            with av.open(str(path)) as check:
                if check.streams.audio:raise ValueError("Unexpected audio")
                times=[]
                for f in check.decode(video=0):
                    if (f.width,f.height)!=(width,height):
                        raise ValueError("Unexpected clip dimensions")
                    times.append(f.pts*f.time_base)
                if times != [Fraction(i,FPS) for i in range(count)]:
                    raise ValueError("Output frame clock mismatch")
            clips[c["clip"]]=dict(sha256=file_sha(path),frames=count,width=width,height=height)
    return dict(panel_sha256=digest(panel),clips=clips)


def make_html(panel):
    cases=[dict(id=c["id"],clip=c["clip"],
                start=(c["evidence_first"]-c["clip_first"])/FPS,
                end=(c["evidence_last"]-c["clip_first"])/FPS) for c in panel["cases"]]
    payload=json.dumps(dict(pin=digest(panel),cases=cases)).replace("<","\\u003c")
    return """<!doctype html><meta charset="utf-8"><title>Shot review • development</title>
<style>body{font:16px system-ui;max-width:1150px;margin:18px auto;padding:0 16px}
video{max-height:58vh;width:100%;background:#151515}button,select,input{font:inherit;padding:6px;margin:4px}
#msg{color:#9a241a}header{display:flex;align-items:center;flex-wrap:wrap;gap:8px}</style>
<h2>Shot attempt review</h2>
<p>Watch the entire clip. The highlighted time is candidate evidence, not the exact release.
If a shot occurred, choose made, missed, or outcome unknown. If this is the same shot
as another candidate, link the single unique attempt. Use uncertain when unsure.
No score, team or player credit is inferred.</p>
<header><label>Reviewer <input id="reviewer"></label><span id="progress"></span>
<button id="back">Previous</button><button id="next">Next</button></header>
<video id="video" controls muted preload="metadata"></video><div id="evidence"></div>
<button id="cue">Jump to evidence</button><button id="slow">0.5×</button><button id="normal">1×</button>
<div><select id="decision"><option value="">Choose explicitly</option>
<option value="made">Unique shot — made</option><option value="missed">Unique shot — missed</option>
<option value="shot_unknown">Unique shot — outcome unknown</option><option value="duplicate">Duplicate of same shot</option>
<option value="not_shot">No shot</option><option value="uncertain">Unresolved</option></select>
<select id="duplicate"></select><button id="save">Save & next</button></div>
<label>Optional actual review seconds (exclude breaks) <input type="number" min="0" id="seconds"></label>
<div><button id="draft">Export draft</button><button id="final">Export complete review</button>
<label>Restore draft <input type="file" accept=".json" id="restore"></label></div>
<div id="msg" role="alert"></div><script type="application/json" id="data">""" + payload + """</script>
<script>
const d=JSON.parse(document.getElementById("data").textContent), $=x=>document.getElementById(x);
const unique=new Set(["made","missed","shot_unknown"]), all=new Set([...unique,"duplicate","not_shot","uncertain"]);
let labels={},i=0;
function msg(s){$("msg").textContent=s}
function draw(){const c=d.cases[i], prev=labels[c.id];
$("progress").textContent=(i+1)+"/"+d.cases.length+" | "+Object.keys(labels).length+" reviewed | "+c.id;
$("video").pause();$("video").src=c.clip;
$("evidence").textContent="Candidate evidence: "+c.start.toFixed(2)+"–"+c.end.toFixed(2)+" s within clip";
$("decision").value=prev?.decision||"";
$("duplicate").replaceChildren(new Option("Choose unique attempt",""));
for(const o of d.cases)if(o.id!==c.id)$("duplicate").add(new Option(o.id,o.id));
$("duplicate").value=prev?.duplicate_of||"";$("duplicate").disabled=$("decision").value!=="duplicate";}
$("decision").onchange=()=>{$("duplicate").disabled=$("decision").value!=="duplicate"};
$("cue").onclick=()=>{$("video").currentTime=d.cases[i].start};
$("slow").onclick=()=>{$("video").playbackRate=.5};$("normal").onclick=()=>{$("video").playbackRate=1};
$("back").onclick=()=>{i=Math.max(0,i-1); draw()};$("next").onclick=()=>{i=Math.min(d.cases.length-1,i+1);draw()};
function pending(){return d.cases.findIndex(c=>!labels[c.id])}
$("save").onclick=()=>{const v=$("decision").value, target=v==="duplicate"?$("duplicate").value:null;
if(!all.has(v)||v==="duplicate"&&!target){msg("Choose outcome and duplicate target if applicable");return}
labels[d.cases[i].id]={decision:v,duplicate_of:target};const n=pending();if(n>=0)i=n;draw();msg("")};
function validate(x,complete){if(x.panel_sha256!==d.pin||typeof x.reviewer!=="string"||!x.reviewer.trim()||!x.decisions)throw Error("Wrong panel/reviewer");
if(complete&&Object.keys(x.decisions).length!==d.cases.length)throw Error("Complete every candidate");
for(const [k,v] of Object.entries(x.decisions)){if(!d.cases.some(c=>c.id===k)||!all.has(v.decision))throw Error("Invalid decision");
if(v.decision==="duplicate"){if(k===v.duplicate_of||!d.cases.some(c=>c.id===v.duplicate_of))throw Error("Bad duplicate target");if(complete&&!unique.has(x.decisions[v.duplicate_of]?.decision))throw Error("Duplicate must link a unique shot")}else if(v.duplicate_of!==null)throw Error("Unexpected link")}}
function download(draft){try{const x={panel_sha256:d.pin,reviewer:$("reviewer").value.trim(),decisions:labels,
review_seconds:$("seconds").value===""?null:Number($("seconds").value)};if(draft)x.draft=true;validate(x,!draft);
if(x.review_seconds!==null&&(!Number.isFinite(x.review_seconds)||x.review_seconds<0))throw Error("Bad review duration");
const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([JSON.stringify(x,null,2)],{type:"application/json"}));
a.download=draft?"shot-adjudication-draft.json":"shot-adjudication-review.json";a.click();
setTimeout(()=>URL.revokeObjectURL(a.href),1000);msg("Local export saved")}catch(e){msg(String(e))}}
$("draft").onclick=()=>download(true);$("final").onclick=()=>download(false);
$("restore").onchange=async e=>{try{const x=JSON.parse(await e.target.files[0].text());validate(x,false);
if(Object.keys(labels).length&&!confirm("Replace in-memory review?"))return;
labels=x.decisions;$("reviewer").value=x.reviewer;$("seconds").value=x.review_seconds??"";i=Math.max(0,pending());draw();msg("Restored")}catch(e){msg(String(e))}};draw();
</script>"""


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest="mode",required=True)
    p=sub.add_parser("prepare")
    for name in ("queue","source","out"):p.add_argument("--"+name,type=Path,required=True)
    for name in ("queue-sha256","source-sha256"):p.add_argument("--"+name,required=True)
    for name in ("first","last"):p.add_argument("--"+name,type=int,required=True)
    s=sub.add_parser("summarize")
    for name in ("panel","review","out"):s.add_argument("--"+name,type=Path,required=True)
    s.add_argument("--panel-sha256",required=True)
    s.add_argument("--receipt-sha256",required=True)
    a=cli.parse_args()
    if a.mode=="prepare":
        if file_sha(a.queue)!=a.queue_sha256 or file_sha(a.source)!=a.source_sha256:
            raise ValueError("Input pin mismatch")
        panel=build_panel(read(a.queue),a.queue_sha256,a.source_sha256,a.first,a.last)
        a.out.mkdir(parents=True,exist_ok=False)
        receipt=render_clips(a.source,panel,a.out)
        validate_receipt(panel,receipt,a.out)
        write(a.out/"panel.json",panel);write(a.out/"receipt.json",receipt)
        (a.out/"review.html").write_text(make_html(panel),encoding="utf-8")
        print(json.dumps({"panel_sha256":digest(panel),"cases":len(panel["cases"]),
                          "frames":sum(r["frames"] for r in receipt["clips"].values())}))
    else:
        p=read(a.panel)
        if digest(p)!=a.panel_sha256:raise ValueError("Panel pin mismatch")
        receipt=a.panel.parent/"receipt.json"
        if file_sha(receipt)!=a.receipt_sha256:raise ValueError("Receipt pin mismatch")
        validate_receipt(p,read(receipt),a.panel.parent)
        result=summarize(p,read(a.review));write(a.out,result);print(json.dumps(result))


if __name__=="__main__":
    main()
