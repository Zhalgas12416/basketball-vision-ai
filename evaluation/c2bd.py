"""C2BD: external synthetic FIBA perception-oracle test of possession FSM.
No GPU, real video, tuning, or production changes. Pose is publisher ground truth.
"""
from collections import Counter,defaultdict
from contextlib import nullcontext
from itertools import groupby
import hashlib
import json
import math
from pathlib import Path
import tarfile
from unittest.mock import patch
import pyarrow.parquet as pq
from adapters.base_tracker import Observation
from configs import config as cfg
from events import possession as fsm

SOURCE=Path('../c2bc/runs/sim2rim-research')
OUT=Path('runs/c2bd')
ARCHIVE_SHA='36f56069fb460bf785b4b06097ef2581da9a7c40005b734a031a001e40997e0a'
INDEX_SHA='25fdc52a64c3554a750ebbda3482a387652d71ce3d1dce5ceda061a33b9ea9f7'
PREREG_SHA='c0ac3a71ebc0cc003ea5c522ff7eb705679c9e2692b7f91a3a75113b836f2fc1'
IDS=('val_clip_0130004','val_clip_0140000','val_clip_0140003','val_clip_0140015')


def require(flag,why):
    if not flag:raise ValueError(why)


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def write(path,data):
    with path.open('x',encoding='utf8') as f:json.dump(data,f,sort_keys=True,allow_nan=False)


def load(path):return json.loads(path.read_text(encoding='utf8'))


def valid_box(b):
    return isinstance(b,(list,tuple)) and len(b)==4 and all(math.isfinite(x) for x in b) and 0<=b[0]<b[2]<=1280 and 0<=b[1]<b[3]<=720


def player_id(i):return f'P{i}'


def split_clip(cid,master,coco,events):
    require(len(master)==900 and [r['frame'] for r in master]==list(range(900)),'Native frame order')
    categories={c['id']:c for c in coco['categories']}
    require(categories[1]['name']=='player' and categories[2]['name']=='referee' and all(categories[i]['keypoints'][9:11]==['left_wrist','right_wrist'] for i in (1,2)),'COCO pose semantics')
    img={a['id']:a['frame_index'] for a in coco['images']};require(sorted(img.values())==list(range(900)),'COCO frame binding')
    humans=defaultdict(list)
    for a in coco['annotations']:
        if a['category_id'] not in (1,2) or a['iscrowd']!=0:continue
        n=img[a['image_id']];i=a['track_id'];l,t,w,h=a['bbox'];b=[l,t,l+w,t+h]
        require(valid_box(b) and type(i) is int and len(a['keypoints'])==51,'Human label')
        wrist=[a['keypoints'][3*j:3*j+2] for j in (9,10) if a['keypoints'][3*j+2]==2]
        wrist=[xy for xy in wrist if 0<=xy[0]<1280 and 0<=xy[1]<720]
        cat='player' if a['category_id']==1 else 'referee'
        team=a['team'] if cat=='player' else None
        require((cat=='player' and i in range(10) and team in (0,1)) or (cat=='referee' and i>=10),'Role identity')
        humans[n].append(dict(id=player_id(i),role=cat,team='AB'[team] if team is not None else None,box=b,wrists=wrist))
    obs=[];truth=[]
    for n,r in enumerate(master):
        require(abs(r['time']-n/30)<.002,'Native time')
        b=r['ball'];people=humans[n];require(len({p['id'] for p in people})==len(people),'Duplicate role identity')
        ball=b['bbox'] if b['visibility']==1 and b['in_frame'] and b['visible_pixels']>0 and valid_box(b['bbox']) else None
        obs.append(dict(clip=cid,frame=n,time=n/30,shot=r['camera']['shot_id'],people=people,ball=ball))
        game=r['game'];i=game['ball_holder'];valid=type(i) is int and i in range(10) and game['ball_state'] in ('held','dribble') and not game['dead_ball'];owner=player_id(i) if valid else None
        truth.append(dict(frame=n,owner=owner,state=game['ball_state'],ball_visible=ball is not None,owner_visible=owner is not None and any(p['id']==owner for p in people)))
    return obs,dict(frames=truth,events=events)


def acquire_inputs():
    archive=SOURCE/'val_shard_0001.tar.gz';index=SOURCE/'val.parquet';require(sha(archive)==ARCHIVE_SHA and sha(index)==INDEX_SHA and sha(SOURCE/'possession_prereg.json')==PREREG_SHA,'Publisher and freeze pins')
    rows=pq.read_table(index).to_pylist();chosen=[r for r in rows if r['court']=='fiba' and r['annotation_shard'].endswith('0001.tar.gz')];require(tuple(r['clip_id'] for r in chosen)==IDS and len({r['seed'] for r in chosen})==4,'FIBA cohort')
    events={r['clip_id']:json.loads(r['events_json']) for r in chosen};members={};done=set()
    with tarfile.open(archive,'r|gz') as t:
        for m in t:
            cid=m.name.split('/')[0]
            if cid not in IDS or not m.isfile():continue
            if m.name==cid+'/labels/master.jsonl':
                require(0<m.size<40_000_000,'Master size');members.setdefault(cid,{})['master']=[json.loads(line) for line in t.extractfile(m)]
            elif m.name==cid+'/labels/coco/instances_keypoints.json':
                require(0<m.size<40_000_000,'COCO size');members.setdefault(cid,{})['coco']=json.load(t.extractfile(m))
            if cid in members and set(members[cid])=={'master','coco'}:
                obs,truth=split_clip(cid,**members.pop(cid),events=events[cid]);write(OUT/(cid+'.inputs.json'),obs);write(OUT/(cid+'.truth.json'),truth);done.add(cid)
    require(done==set(IDS),'Selected archive members')


def wrist_evidence(people,ball,excluded,wrist_map):
    if ball.bbox_xyxy is None:return 'MISSING',None
    l,t,r,b=ball.bbox_xyxy;u,v=(l+r)/2,(t+b)/2;near=[]
    for p in people:
        x,y,z,w=p.bbox_xyxy;h=w-y
        chest=math.hypot(u-(x+z)/2,v-(y+.36*h))/h
        if p.label=='referee' or p.temp_track_id in excluded:
            if chest<=cfg.CONTROL_RADIUS:return 'EXCLUDED',None
            continue
        points=wrist_map.get((ball.frame_id,p.temp_track_id),[])
        if not points:continue
        d=min(math.hypot(u-a,v-b) for a,b in points)/h
        if d<=cfg.CONTROL_RADIUS:near.append((d,p.temp_track_id))
    if not near:return ('FREE' if people else 'UNOBSERVED'),None
    near.sort(key=lambda x:x[0])
    if near[0][1] is None or (len(near)>1 and near[1][0]-near[0][0]<cfg.CONTROL_MARGIN):return 'CONTESTED',None
    return 'NEAR',near[0][1]


def predict(obs,arm):
    require(arm in ('chest','wrist'),'Arm');team={p['id']:p['team'] for r in obs for p in r['people'] if p['team'] is not None};wrists={(r['frame'],p['id']):p['wrists'] for r in obs for p in r['people']}
    def sequence(rows):
        for r in rows:
            args=(r['clip'],r['frame'],r['time'])
            people=[Observation(*args,p['role'],tuple(p['box']),'synthetic',temp_track_id=p['id']) for p in r['people']]
            ball=Observation(*args,'basketball',tuple(r['ball']) if r['ball'] is not None else None,'synthetic' if r['ball'] is not None else 'missing')
            yield people,ball
    ctx=patch.object(fsm,'ball_evidence',lambda p,b,e:wrist_evidence(p,b,e,wrists)) if arm=='wrist' else nullcontext()
    with ctx:
        out=[row for _,seg in groupby(obs,key=lambda r:r['shot']) for row in fsm.possessions(sequence(seg),team)]
    require([r['frame_id'] for r in out]==[r['frame'] for r in obs],'Prediction coverage');return out


def possession_score(pred,truth):
    c=Counter();strata=defaultdict(Counter)
    for p,g in zip(pred,truth,strict=True):
        require(p['frame_id']==g['frame'],'Score alignment');want=g['owner'];got=p['controller']
        c['frames']+=1;c['emitted']+=got is not None;c['correct_emitted']+=got is not None and got==want
        if want is None:
            c['no_player']+=1;c['false_control']+=got is not None;continue
        c['positive']+=1;c['correct']+=got==want;c['wrong_id']+=got is not None and got!=want
        z=strata[g['state']];z['positive']+=1;z['correct']+=got==want
        if g['ball_visible'] and g['owner_visible']:
            c['visible_supported']+=1;c['visible_correct']+=got==want
            z['visible_supported']+=1;z['visible_correct']+=got==want
        else:c['not_supported']+=1;c['not_supported_correct']+=got==want
    return c,strata


def references(events):
    # A completed, same-team pass is a pass followed by actual matching catch, not intent.
    passes=[];turns=[];pending=[]
    for e in events:
        k=e['type'];n=e['frame'];p=e['player'];o=e['other'];team=e['team']
        if k=='pass' and team in (0,1) and type(p) is int and p in range(10) and type(o) is int and o in range(10):
            pending.append(e)
        elif k=='catch' and team in (0,1):
            ix=next((j for j in range(len(pending)-1,-1,-1) if pending[j]['team']==team and pending[j]['player']==o and pending[j]['other']==p and 0<=n-pending[j]['frame']<=round(30*cfg.PASS_MAX_S)),None)
            if ix is not None:
                rel=pending.pop(ix);passes.append(dict(frame=n,sender=player_id(o),recipient=player_id(p),handoff=rel['frame']==n))
        elif k=='turnover' and type(p) is int and p in range(10):turns.append(dict(frame=n,sender=player_id(p)))
    return passes,turns


def transfer_score(pred,refs):
    passes,turns=references(refs);cand=[r for r in pred if r['event']=='PASS_CANDIDATE'];opp=[r for r in pred if r['event']=='OPPONENT_CHANGE_CANDIDATE']
    def match(rows,labels,recipient):
        edges=[]
        for j,r in enumerate(rows):
            for k,g in enumerate(labels):
                distance=abs(r['frame_id']-g['frame'])
                if distance<=6 and r['from_id']==g['sender'] and (not recipient or r['controller']==g['recipient']):edges.append((distance,j,k))
        a=set();b=set()
        for _,j,k in sorted(edges):
            if j not in a and k not in b:a.add(j);b.add(k)
        return len(a)
    return Counter(pass_reference=len(passes),handoff_reference=sum(g['handoff'] for g in passes),pass_candidates=len(cand),pass_matched=match(cand,passes,True),turnover_reference=len(turns),opponent_candidates=len(opp),opponent_matched=match(opp,turns,False))


def metrics(c):
    def rate(k,d):return c[k]/c[d] if c[d] else None
    return dict(counts=dict(c),owner_recall=rate('correct','positive'),supported_recall=rate('visible_correct','visible_supported'),emitted_precision=rate('correct_emitted','emitted'),false_control_rate=rate('false_control','no_player'))


def main():
    OUT.mkdir(parents=True,exist_ok=True);require(not any(OUT.iterdir()),'No overwrite');acquire_inputs()
    for cid in IDS:
        obs=load(OUT/(cid+'.inputs.json'))
        for arm in ('chest','wrist'):write(OUT/(cid+'.'+arm+'.json'),predict(obs,arm))
    # Read truth only after every prediction cache has been persisted.
    out={}
    for arm in ('chest','wrist'):
        pooled=Counter();strata=defaultdict(Counter);per={};transfer=Counter()
        for cid in IDS:
            pred=load(OUT/(cid+'.'+arm+'.json'));g=load(OUT/(cid+'.truth.json'));c,z=possession_score(pred,g['frames']);pooled.update(c)
            for k,v in z.items():strata[k].update(v)
            tr=transfer_score(pred,g['events']);transfer.update(tr)
            per[cid]=metrics(c)
        out[arm]=dict(pooled=metrics(pooled),per_clip=per,strata={k:dict(v) for k,v in strata.items()},transfers=dict(transfer))
    a,b=out['chest']['pooled'],out['wrist']['pooled'];out['diagnostic_pass']=b['supported_recall']-a['supported_recall']>=.1 and b['emitted_precision']>=a['emitted_precision']-.01 and b['false_control_rate']<=a['false_control_rate']+.02
    write(OUT/'report.json',out);print(json.dumps(out,sort_keys=True))


def diagnose():
    """Post-hoc explanation of sealed results; no change to either arm."""
    require((OUT/'report.json').is_file(),'Completed original run')
    out={}
    for arm in ('chest','wrist'):
        c=Counter();false_states=Counter();runs=[];breakdown=defaultdict(Counter)
        for cid in IDS:
            obs=load(OUT/(cid+'.inputs.json'));g=load(OUT/(cid+'.truth.json'))['frames'];pred=load(OUT/(cid+'.'+arm+'.json'))
            wrists={(r['frame'],p['id']):p['wrists'] for r in obs for p in r['people']};bad=[]
            for o,t,s in zip(obs,g,pred,strict=True):
                args=(cid,o['frame'],o['time']);people=[Observation(*args,p['role'],tuple(p['box']),'synthetic',temp_track_id=p['id']) for p in o['people']]
                ball=Observation(*args,'basketball',tuple(o['ball']) if o['ball'] else None,'synthetic' if o['ball'] else 'missing')
                state,owner=(fsm.ball_evidence(people,ball,()) if arm=='chest' else wrist_evidence(people,ball,(),wrists))
                if t['owner'] and t['ball_visible'] and t['owner_visible']:
                    c['supported']+=1;c['instant_correct']+=owner==t['owner'];c['instant_wrong']+=owner is not None and owner!=t['owner'];c['instant_abstain']+=owner is None;c['lock_loss']+=owner==t['owner'] and s['controller']!=t['owner'];breakdown[t['state']][state]+=1
                b=t['owner'] is None and s['controller'] is not None;bad.append(b)
                if b:false_states[t['state']]+=1
            for key,group in groupby(bad):
                n=len(list(group))
                if key:runs.append(n)
        out[arm]=dict(candidates=dict(c),false_states=dict(false_states),false_run_count=len(runs),false_run_max=max(runs,default=0),strata={k:dict(v) for k,v in breakdown.items()})
    print(json.dumps(out,sort_keys=True))

if __name__=='__main__':
    import sys
    if sys.argv[1:]==['--diagnose']:diagnose()
    elif not sys.argv[1:]:main()
    else:raise SystemExit('Expected --diagnose or no arguments')
