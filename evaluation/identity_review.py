"""Opt-in local-only human reference preparation for the frozen identity panel."""
from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import file_digest
import json
from pathlib import Path

from evaluation.identity_panel import panel_digest


def verify_pin(panel, expected):
    if panel_digest(panel) != expected:
        raise ValueError("Panel pin mismatch")


def extract_crops(panel, frames, folder):
    """Native RGB full-player crops; the same box/rounding as existing readers."""
    work = defaultdict(list)
    files = {}
    for case in panel["cases"]:
        for c in case["crops"]:
            i = c["crop_id"]
            if i in files:
                raise ValueError("duplicate crop ID")
            filename = f"crop-{len(files):04d}.png"
            files[i] = filename
            work[c["frame_id"]].append((c, filename))
    if not work:
        raise ValueError("Empty panel")
    for frame in frames:
        tasks = work.pop(frame.frame_id, None)
        if tasks is None:
            raise ValueError("Unexpected or duplicate source frame")
        for c, filename in tasks:
            if abs(frame.timestamp_s - c["timestamp_s"]) > 1e-6:
                raise ValueError("Source timestamp mismatch")
            x,y,r,b = map(round,c["box"])
            x,y = max(0,x), max(0,y)
            r,b = min(frame.image.width,r), min(frame.image.height,b)
            if r<=x or b<=y:
                raise ValueError("Empty source crop")
            with (folder/filename).open("xb") as output:
                frame.image.crop((x,y,r,b)).save(output,format="PNG")
    if work:
        raise ValueError("Source missing requested frame(s)")
    return files


def make_review_html(panel, files):
    # Only opaque case/crop IDs and local filenames: no prior reads, identities,
    # timestamps, tracking metadata, team, labels, or network resources.
    data = [{"id":c["case_id"],"crops":[
        {"id":x["crop_id"],"file":files[x["crop_id"]]} for x in c["crops"]
    ]} for c in panel["cases"]]
    payload = json.dumps({"pin":panel_digest(panel),"cases":data}).replace("<","\\u003c")
    return """<!doctype html><meta charset="utf-8">
<title>Blind jersey review</title>
<style>
body{font:16px system-ui,sans-serif;max-width:1100px;margin:24px auto;padding:0 18px;color:#171717}
header{position:sticky;top:0;background:white;border-bottom:1px solid #ddd;padding:10px 0}
button,input,select{font:inherit;padding:6px;margin:4px}
#crops{display:flex;flex-wrap:wrap;gap:16px}.card{padding:12px;border:1px solid #ccc;min-width:230px}
img{display:block;height:260px;max-width:280px;object-fit:contain;image-rendering:auto}
small{color:#555}#msg{color:#8b1d1d} .row{display:flex;align-items:center;flex-wrap:wrap}
</style>
<header><h2>Blind jersey review</h2>
<label>Reviewer ID <input id="reviewer" autocomplete="off"></label>
<button id="draft">Download draft</button><button id="final">Export complete reference</button>
<label>Restore draft <input id="restore" type="file" accept=".json"></label>
<div id="progress"></div><div id="msg" role="alert"></div></header>
<p>Read only a complete number that you can see. Partial number or no readable number = no digits.
If different people appear in this case, mark invalid; never replace a difficult case.</p>
<div class="row"><button id="back">Back</button><button id="next">Next unfinished</button>
<label><input type="checkbox" id="invalid">Invalid track</label><input id="reason" placeholder="Reason (if invalid)"></div>
<div id="crops"></div><button id="save">Save case and next</button>
<script id="data" type="application/json">""" + payload + """</script>
<script>
"use strict";
const d=JSON.parse(document.getElementById("data").textContent);
const byId=id=>document.getElementById(id);
const refs={};
let idx=0;
function msg(s){byId("msg").textContent=s}
function node(tag,props){const e=document.createElement(tag);Object.assign(e,props||{});return e}
function draw(){
  const c=d.cases[idx], prior=refs[c.id];
  byId("progress").textContent=(idx+1)+" / "+d.cases.length+" | "+Object.keys(refs).length+" reviewed";
  byId("invalid").checked=prior?.status==="invalid_track";
  byId("reason").value=prior?.reason||"";
  const box=byId("crops");box.replaceChildren();
  for(const crop of c.crops){
    const card=node("div",{className:"card"});
    const im=node("img",{src:crop.file,alt:"Native player crop"});
    const states=node("select",{className:"state"});
    for(const [v,t] of [["","Choose"],["readable","Complete readable"],["partial","Partial number"],["unreadable","Unreadable / absent"]])
      states.append(node("option",{value:v,textContent:t}));
    const num=node("input",{className:"number",placeholder:"0, 00, 1–99",autocomplete:"off",maxLength:2});
    const prev=prior?.crops?.[crop.id];states.value=prev?.state||"";num.value=prev?.number||"";
    function sync(){num.disabled=states.value!=="readable";if(num.disabled)num.value=""}
    states.addEventListener("change",sync);sync();
    card.append(im,states,num);box.append(card);
  }
}
function save(){
  const c=d.cases[idx], old=refs[c.id];
  if(byId("invalid").checked){
    const reason=byId("reason").value.trim();
    if(!reason){msg("Explain why this track is invalid.");return false}
    refs[c.id]={status:"invalid_track",reason};
  }else{
    const crops={}, numbers=new Set();
    const states=document.querySelectorAll(".state"), ns=document.querySelectorAll(".number");
    for(let j=0;j<c.crops.length;j++){
      const state=states[j].value, raw=ns[j].value.trim();
      if(!state || (state==="readable"&&!/^(00|0|[1-9][0-9]?)$/.test(raw))){msg("Complete all crop labels; readable numbers must be exact.");return false}
      const number=state==="readable"?raw:null;if(number!==null)numbers.add(number);
      crops[c.crops[j].id]={state,number};
    }
    if(numbers.size>1){msg("Conflicting numbers: mark invalid track if players differ.");return false}
    refs[c.id]={status:"ok",crops};
  }
  msg("");return true;
}
function next(){const n=d.cases.findIndex((c,i)=>i>idx&&!refs[c.id]);
  const m=d.cases.findIndex(c=>!refs[c.id]);if(n>=0)idx=n;else if(m>=0)idx=m;else msg("All cases reviewed.");draw()}
byId("save").onclick=()=>{if(save())next()};
byId("back").onclick=()=>{if(idx>0){idx--;draw()}};
byId("next").onclick=()=>next();
function download(isDraft){
  const reviewer=byId("reviewer").value.trim();
  if(!reviewer){msg("Enter your reviewer ID.");return}
  if(!isDraft&&Object.keys(refs).length!==d.cases.length){msg("Finish every case before final export.");return}
  const data={panel_sha256:d.pin,reviewer,cases:refs};if(isDraft)data.draft=true;
  const a=node("a",{href:URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:"application/json"})),download:isDraft?"identity-draft.json":"identity-reference.json"});
  a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);msg("Saved reviewed cases to local download.");
}
byId("draft").onclick=()=>download(true);
byId("final").onclick=()=>download(false);
byId("restore").onchange=async e=>{
  try{
    const x=JSON.parse(await e.target.files[0].text());
    if(x.panel_sha256!==d.pin||!x.reviewer||!x.cases)throw Error("Wrong panel or malformed reference");
    for(const k of Object.keys(x.cases))if(!d.cases.some(c=>c.id===k))throw Error("Unexpected case");
    for(const [id,label] of Object.entries(x.cases)){
      const c=d.cases.find(v=>v.id===id);
      if(label.status==="invalid_track"){if(typeof label.reason!=="string"||!label.reason.trim())throw Error("Invalid-track reason missing");continue}
      if(label.status!=="ok"||!label.crops||Object.keys(label.crops).length!==c.crops.length)throw Error("Incomplete case");
      const exact=new Set();for(const crop of c.crops){const v=label.crops[crop.id];if(!v||!["readable","partial","unreadable"].includes(v.state))throw Error("Invalid crop state");if(v.state==="readable"){if(typeof v.number!=="string"||!/^(00|0|[1-9][0-9]?)$/.test(v.number))throw Error("Invalid number");exact.add(v.number)}else if(v.number!==null)throw Error("Nonreadable crop must not have digits")}
      if(exact.size>1)throw Error("Conflicting reference numbers");
    }
    if(Object.keys(refs).length&&!confirm("Replace current in-memory review with the imported draft?"))return;
    for(const k of Object.keys(refs))delete refs[k];
    Object.assign(refs,x.cases);byId("reviewer").value=x.reviewer;next();msg("Restored draft; verify labels before export.");
  }catch(err){msg(String(err))}
};draw();
</script>"""


def file_sha(path):
    with path.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("panel","video","out"):
        parser.add_argument("--"+name,required=True,type=Path)
    parser.add_argument("--panel-sha256",required=True)
    parser.add_argument("--video-sha256",required=True)
    args=parser.parse_args()
    from adapters.video import iter_frames
    panel=json.loads(args.panel.read_text(encoding="utf-8-sig"))
    verify_pin(panel,args.panel_sha256)
    if file_sha(args.video)!=args.video_sha256:
        raise ValueError("Recording SHA-256 mismatch")
    # Never overwrite an existing directory.
    args.out.mkdir(parents=True,exist_ok=False)
    crops=[x for c in panel["cases"] for x in c["crops"]]
    frames=iter_frames(args.video, end_s=max(x["timestamp_s"] for x in crops)+.001,
                       frame_ids={x["frame_id"] for x in crops})
    files=extract_crops(panel,frames,args.out)
    (args.out/"review.html").write_text(make_review_html(panel,files),encoding="utf-8")
    (args.out/"receipt.json").write_text(json.dumps({
        "panel_sha256":args.panel_sha256,"source_sha256":args.video_sha256,
        "crop_count":len(files),
        "files":files, "crop_sha256":{i:file_sha(args.out/f) for i,f in files.items()}
    },indent=2),encoding="utf-8")
    print(json.dumps({"crop_count":len(files),"ready":True}))


if __name__=="__main__":
    main()
