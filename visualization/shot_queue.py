"""Offline shot review, with local decision export."""

import json


def page(rows):
    items = [
        {k: r[k] for k in ("event_id", "time", "clip", "end_timestamp_s")} for r in rows
    ]
    return """<!doctype html><html lang="en"><meta charset=utf-8>
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Shot review</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#10191f;color:#edf4ef;font:16px system-ui}
main{max-width:1200px;margin:auto;padding:3vw}header,footer{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}
h1{font-size:30px;margin:8px 0}small,p{color:#b9c7cf}section{display:grid;grid-template-columns:3fr 1fr;gap:18px;margin:22px 0}
video{width:100%;background:black;border-radius:10px}nav{display:flex;flex-direction:column;gap:5px;max-height:60vh;overflow:auto}
button{background:#263640;border:1px solid #405662;color:inherit;padding:12px;border-radius:7px;font:inherit;cursor:pointer}
button:hover,button:focus,button[aria-current=true]{border-color:#90edd0;background:#284b4d}
nav button{text-align:left;font-variant-numeric:tabular-nums}b{float:right;font-size:13px;color:#b7eede}
#yes{background:#91efc4;color:#10231b}#no{color:#ffb9ab}
@media(max-width:800px){section{grid-template-columns:1fr}nav{max-height:24vh}}
</style><main><header><div><small>BASKETBALL VISION AI</small><h1>Shot review</h1></div>
<button id="save">Export decisions (.json)</button></header>
<p id="status" aria-live="polite"></p>
<section><video id="film" controls playsinline muted loop></video><nav></nav></section>
<footer><div><button id="yes">A &nbsp; Attempt</button> <button id="no">R &nbsp; Reject</button>
<button id="skip">U &nbsp; Uncertain</button></div><button id="slow">Half speed</button></footer>
<p>Times refer to the source recording. Use the arrow keys to browse. Export your decisions before closing.</p>
</main><script>
const media=[],rows=ITEMS, el=id=>document.getElementById(id), film=el('film'), nav=document.querySelector('nav');
let index=0,rate=1;
function show(i){
 if(!rows.length){el('status').textContent='No proposals in this interval.';return}
 index=(i+rows.length)%rows.length;
 const current=rows[index];
 film.src=media[index]||current.clip;film.playbackRate=rate;film.play().catch(()=>{});
 el('status').textContent=rows.length+' proposals   /   '+rows.filter(r=>r.decision).length+' reviewed   /   '+rows.filter(r=>r.decision==='Attempt').length+' accepted';
 nav.replaceChildren();
 rows.forEach((r,j)=>{let b=document.createElement('button');b.textContent=r.event_id+'   '+r.time;
 let badge=document.createElement('b');badge.textContent=r.decision||'Review';b.append(badge);
 b.setAttribute('aria-current',j===index);b.onclick=()=>show(j);nav.append(b)});
 nav.children[index].scrollIntoView({block:'nearest'});
}
function decide(d){if(rows.length){rows[index].decision=d;show(index+1)}}
el('yes').onclick=()=>decide('Attempt');el('no').onclick=()=>decide('Reject');el('skip').onclick=()=>decide('Uncertain');
el('slow').onclick=()=>{rate=rate===1 ? 0.5 : 1;film.playbackRate=rate;el('slow').textContent=rate===1?'Half speed':'Normal speed'};
el('save').onclick=()=>{let a=document.createElement('a');a.download='shot_decisions.json';
a.href=URL.createObjectURL(new Blob([JSON.stringify(rows,null,2)],{type:'application/json'}));a.click();setTimeout(()=>URL.revokeObjectURL(a.href),5000)};
document.onkeydown=e=>{if(e.repeat||e.ctrlKey||e.metaKey||e.altKey)return;
const actions={a:'yes',r:'no',u:'skip'};let key=e.key.toLowerCase();
if(actions[key])el(actions[key]).click();
if(key==='arrowleft'||key==='arrowright'){e.preventDefault();show(index+(key==='arrowleft'?-1:1))}};
show(0);
</script></html>""".replace("ITEMS", json.dumps(items).replace("<", "\\u003c"))


def portable(folder, rows):
    """One shareable local page with the videos inside. No network calls."""
    import base64

    media = [
        "data:video/mp4;base64,"
        + base64.b64encode((folder / r["clip"]).read_bytes()).decode("ascii")
        for r in rows
    ]
    html = page(rows).replace("const media=[]", "const media=" + json.dumps(media), 1)
    (folder / "shot_review.html").write_text(html, encoding="utf8")
