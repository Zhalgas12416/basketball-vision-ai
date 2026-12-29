"""C2BC: fixed-gap oracle diagnostics. No inference, model changes or new footage."""
from collections import Counter
from contextlib import chdir
from pathlib import Path
import json
import math
import numpy as np
from evaluation import c2ar as ar,c2as as s,c2at as g,c2au as u,c2av as av,c2ay as ay

GAPS=(1,3,5,10)
TOLERANCE=16.
MAX_SPAN=.25
LOW_SHA='8206fef1a201fedc46c8325b8ba90ad6318ad9e0a656cc469af096a7260af660'


def center(b):return np.asarray(((b[0]+b[2])/2,(b[1]+b[3])/2),float)


def interpolate(left,right,alpha):
    if not 0<alpha<1:raise ValueError('Interior only')
    return np.asarray(left,float)+(np.asarray(right,float)-np.asarray(left,float))*alpha


def ball_oracle(refs,length):
    """Disjoint exact consecutive windows; only endpoint labels used for prediction."""
    ids=sorted(refs);ar.check(ids==list(range(1,len(ids)+1)), 'Dense reference timeline')
    err=[];norm=[];windows=0
    for left in range(1,len(ids)-length,length+2):
        right=left+length+1
        a=center(refs[left][10][1]);b=center(refs[right][10][1]);windows+=1
        for n in range(left+1,right):
            box=refs[n][10][1];p=interpolate(a,b,(n-left)/(right-left));e=float(np.linalg.norm(p-center(box)))
            err.append(e);norm.append(e/math.sqrt((box[2]-box[0])*(box[3]-box[1])))
    ar.check(len(err)==windows*length and windows>0,'Window coverage')
    return dict(gap_frames=length,span_seconds=(length+1)/30,windows=windows,withheld=len(err),hits_16=int(sum(e<=TOLERANCE for e in err)),hit_rate=float(np.mean(np.asarray(err)<=TOLERANCE)),median_px=float(np.median(err)),p95_px=float(np.percentile(err,95)),within_half_box_scale=float(np.mean(np.asarray(norm)<=.5)))


def player_oracle(times,truth,matched,kept):
    # Ground-truth identity and missed-frame eligibility are used ONLY for offline diagnosis.
    ids=tuple(times);ar.check(tuple(truth)==ids==tuple(matched)==tuple(kept),'Aligned player caches')
    byid={}
    for n in ids:
        for ident,box in matched[n].items():byid.setdefault(ident,[]).append(n)
    c=Counter();errors=[];eligible_gaps=Counter()
    for n in ids:
        for ident,(_,ref) in truth[n].items():
            if ident in matched[n]:continue
            c['missed']+=1
            anchors=byid.get(ident,[])
            before=[a for a in anchors if a<n];after=[b for b in anchors if b>n]
            if not before or not after:
                c['no_bracket']+=1;continue
            a,b=before[-1],after[0];dt=times[b]-times[a]
            if dt>MAX_SPAN+1e-12:
                c['span_too_long']+=1;continue
            # Guard ID presence in every sampled reference row; no invisible-track invention.
            if any(ident not in truth[k] for k in ids if a<=k<=b):
                c['missing_identity']+=1;continue
            c['eligible']+=1;eligible_gaps[str(b-a-1)]+=1
            alpha=(times[n]-times[a])/dt
            p=interpolate(matched[a][ident],matched[b][ident],alpha)
            ideal=interpolate(truth[a][ident][1],truth[b][ident][1],alpha)
            overlap=u.iou(p,ref);errors.append(overlap)
            c['ideal_endpoint_hit']+=u.iou(ideal,ref)>=.5
            if overlap<.5:continue
            c['actual_endpoint_hit']+=1
            if any(u.iou(p,box)>=.5 for box in kept[n]):c['hit_conflict']+=1
            else:c['hit_no_incumbent_conflict']+=1
    return dict(counts={k:int(v) for k,v in c.items()},eligible_native_gap_counts=dict(eligible_gaps),median_iou=float(np.median(errors)) if errors else None)


def run_player():
    root=Path('../c2as/runs/c2as');low=Path('../c2au/runs/c2au/low_predictions.json')
    sel=u.checked_json(root/'selection.json',g.SEL);old=u.checked_json(root/'predictions.json',g.PRED);alt=u.checked_json(low,LOW_SHA)
    ar.check(old['selection']==g.SEL and alt['freeze']==u.FREEZE and sel['clip']==s.S1,'Cache provenance')
    raw=(root/Path(s.S1).name).read_bytes();ar.verify_blob(s.S1,raw)
    allgt=ar.parse(raw.decode(),ar.Schema(1,0,'xywh',',',{('-1',)*4:'player'}));ids=ar.sample(allgt)
    ar.check(tuple(r[0] for r in sel['frames'])==ids,'Sample order')
    with chdir('../c2at'):h,_=g.calibration()
    gt={};found={};kept={};times={};total=Counter()
    for (key,n,orig),(key2,k,new) in zip(old['rows'],alt['rows'],strict=True):
        ar.check(key==key2==s.S1 and n==k,'Frame binding')
        boxes,_,idx,_=u.rescue(h,orig,new);c,links=u.assess(allgt[n],boxes,idx);total.update(c)
        gt[n]=allgt[n];found[n]={j:boxes[i][0] for j,i in links.items()};kept[n]=[boxes[j][0] for j in idx];times[n]=n*800/15984
    ar.check(tuple(gt)==ids and dict(total)==dict(tp=540,fp=32,fn=60),'Original paired benchmark')
    return player_oracle(times,gt,found,kept)


def main():
    out=Path('../c2av/runs/c2av');inside=Path('../c2ay/runs/c2ay')
    for f in ('roles.csv.download','gt_gt.txt.download'):ar.check(av.digest(out/f)==av.PINS[f],'Outdoor pin')
    ar.check(av.digest(inside/'roles.csv')==ay.PINS['roles.csv'],'Indoor pin')
    outdoors=av.truth((out/'roles.csv.download').read_text(),(out/'gt_gt.txt.download').read_text());indoors=ay.parse_roles((inside/'roles.csv').read_text())
    # No detector observations or absence/visibility adjudication in ball oracle.
    result=dict(ball_annotation_proxy={key:[ball_oracle(refs,n) for n in GAPS] for key,refs in [('outdoor',outdoors),('indoor',indoors)]},player_oracle=run_player())
    print(json.dumps(result,sort_keys=True))


if __name__=='__main__':main()
