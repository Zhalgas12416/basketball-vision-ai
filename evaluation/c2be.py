"""C2BE: synthetic shot evidence using visible oracle rim and ball geometry.
Two fixed possession arms isolate downstream bottlenecks; no outcome oracle.
"""
from collections import Counter
from itertools import groupby
import json
import math
from pathlib import Path
import tarfile
from evaluation import c2bd as d
from evaluation.event_replay import align
from events.basketball_events import recognize_events,review_rim_approaches
from geometry.moving_camera import rim_segments

DATA=Path('../c2bd/runs/c2bd')
SOURCE=d.SOURCE
OUT=Path('runs/c2be')
PRIOR_SHA='07503ec4c50bb88894d0a40520739a3b761c4c045603e67bb1f18ca2bc5923d7'
FREEZE=dict(scope='Four exposed external synthetic FIBA clips; isolated shot candidate diagnosis, no detector, no training',
            ids=d.IDS,source_sha=d.ARCHIVE_SHA,prior_sha=PRIOR_SHA,
            rim='one untruncated visible rim only; stabilize exact rim-center and width within camera shot/side, no floor projection',
            arms=['chest cached FSM','oracle visible possession'],
            score='ordered one-to-one interval overlap with simulator release-outcome; no oracle outcome or value fed; automatic REVIEW only',
            sparse_rim_review=False,pass_precedence=True)


def mid(b):return ((b[0]+b[2])/2,(b[1]+b[3])/2)


def similarity(current,anchor):
    a,b=mid(current);x,y=mid(anchor);r=(anchor[2]-anchor[0])/(current[2]-current[0])
    return [r,0,x-r*a,0,r,y-r*b,0,0,1]


def camera_geometry(rows):
    out=[];anchors={}
    for r in rows:
        rims=[h for h in r['hoops'] if h['category']=='rim' and h['truncation']<=.01 and h['visible_pixels']>0 and d.valid_box(h['bbox'])]
        if len(rims)!=1:
            out.append(dict(frame_id=r['frame'],rim=None,anchor_id=None,image_to_anchor=None));continue
        h=rims[0];b=h['bbox'];key=f"{r['camera']['shot_id']}:{h['side']}"
        a=anchors.setdefault(key,b)
        out.append(dict(frame_id=r['frame'],rim=b,anchor_id=key,image_to_anchor=similarity(b,a)))
    return out,anchors


def evidence(obs,states,oracle):
    rows=[];teams={p['id']:p['team'] for r in obs for p in r['people'] if p['role']=='player'}
    for r,s in zip(obs,states,strict=True):
        n=r['frame'];point=mid(r['ball']) if r['ball'] is not None else (None,None)
        if oracle:
            d.require(s['frame']==n,'Oracle frame');owner=s['owner'] if s['owner_visible'] and r['ball'] is not None else None
            state='PLAYER_CONTROL' if owner else 'MISSING' if point[0] is None else 'IN_FLIGHT' if s['state']=='flight' else 'EXCLUDED'
        else:
            d.require(s['frame_id']==n,'Chest frame');owner=s['controller'];state=s['state']
        rows.append(dict(clip_id=r['clip'],frame_id=n,timestamp_s=r['time'],state=state,controller=owner,controller_team=teams.get(owner),ball_u=point[0],ball_v=point[1],shot=r['shot']))
    return rows


def candidates(rows,camera,anchors):
    d.require(len(rows)==len(camera) and all(r['frame_id']==c['frame_id'] for r,c in zip(rows,camera,strict=True)),'Geometry alignment')
    passes=[e for _,seg in groupby(rows,key=lambda r:r['shot']) for e in recognize_events(seg) if e['event_type']=='PASS']
    shots=[];suppressed=0
    for segment,rim in rim_segments(rows,camera,anchors):
        events=list(recognize_events(segment,hoop=rim))
        events.extend(review_rim_approaches(segment,rim,events))
        for e in events:
            if e['event_type']!='SHOT_ATTEMPT':continue
            if any(p['start_frame_id']<=e['end_frame_id'] and p['end_frame_id']>=e['start_frame_id'] for p in passes):suppressed+=1;continue
            e.update(status='REVIEW',points=None,event_id=f'S{len(shots)}');shots.append(e)
    return dict(shots=shots,pass_suppressed=suppressed,pass_candidates=len(passes))


def shot_truth(events):
    result=[]
    for j,e in enumerate(events):
        if e['type']!='shot':continue
        t=e['frame'];actor=e['player'];team=e['team']
        d.require(type(actor) is int and actor in range(10) and team in (0,1),'Shot actor')
        expiry=min(899,t+75);outcome=None;end=expiry
        for r in events[j+1:]:
            if r['frame']>expiry or r['type']=='shot':break
            if r['type'] in ('made','missed') and r['player']==actor and r['team']==team:
                outcome=r['type'].upper();end=r['frame'];break
        result.append(dict(event_id=f'R{len(result)}',start_frame_id=t,end_frame_id=end,player_id=d.player_id(actor),team='AB'[team],outcome=outcome,shot_kind=e['attrs'].get('kind')))
    return result


def score(pred,truth,obs,geom):
    pairs=align(pred['shots'],truth);c=Counter(reference=len(truth),predicted=len(pred['shots']),matched=len(pairs),pass_suppressed=pred['pass_suppressed'])
    for s in truth:
        ids=range(s['start_frame_id'],s['end_frame_id']+1)
        c['reference_outcome_known']+=s['outcome'] is not None
        c['reference_with_rim']+=any(geom[i]['rim'] is not None for i in ids)
        c['reference_with_rim_and_ball']+=any(geom[i]['rim'] is not None and obs[i]['ball'] is not None for i in ids)
    for p,r in pairs:
        c['correct_actor']+=p['player_id']==r['player_id']
        c['unknown_actor']+=p['player_id'] is None
        if r['outcome'] is not None:
            c['matched_outcome_known']+=1
            if p['outcome'] in ('MADE','MISSED'):
                c['correct_outcome' if p['outcome']==r['outcome'] else 'wrong_outcome']+=1
            else:c['unknown_outcome']+=1
    return dict(c)


def main():
    d.require(d.sha(DATA/'report.json')==PRIOR_SHA and d.sha(SOURCE/'val_shard_0001.tar.gz')==d.ARCHIVE_SHA,'Prior and source pins')
    OUT.mkdir(parents=True,exist_ok=True);d.require(not any(OUT.iterdir()),'No overwrite');d.write(OUT/'prereg.json',FREEZE)
    found=set()
    with tarfile.open(SOURCE/'val_shard_0001.tar.gz','r|gz') as tar:
        for m in tar:
            cid=m.name.split('/')[0]
            if cid not in d.IDS or m.name!=cid+'/labels/master.jsonl':continue
            d.require(m.isfile() and 0<m.size<40_000_000,'Master size')
            rows=[json.loads(line) for line in tar.extractfile(m)];d.require([r['frame'] for r in rows]==list(range(900)),'Dense master')
            geom,anchors=camera_geometry(rows);d.write(OUT/(cid+'.geometry.json'),dict(rows=geom,anchors=anchors));found.add(cid)
    d.require(found==set(d.IDS),'Selected source')
    for cid in d.IDS:
        obs=d.load(DATA/(cid+'.inputs.json'));g=d.load(OUT/(cid+'.geometry.json'))
        chest=d.load(DATA/(cid+'.chest.json'))
        # Oracle arm sees holder/state only, not outcomes, points or event records.
        t=d.load(DATA/(cid+'.truth.json'))['frames']
        for key,states,oracle in [('chest',chest,False),('oracle',t,True)]:
            pred=candidates(evidence(obs,states,oracle),g['rows'],g['anchors']);d.write(OUT/(cid+'.'+key+'.json'),pred)
    out={}
    for key in ('chest','oracle'):
        total=Counter();per={}
        for cid in d.IDS:
            obs=d.load(DATA/(cid+'.inputs.json'));g=d.load(OUT/(cid+'.geometry.json'));truth=shot_truth(d.load(DATA/(cid+'.truth.json'))['events']);pred=d.load(OUT/(cid+'.'+key+'.json'))
            x=score(pred,truth,obs,g['rows']);total.update(x);per[cid]=x
        out[key]=dict(pooled=dict(total),per_clip=per)
    d.write(OUT/'report.json',out);print(json.dumps(out,sort_keys=True))


def diagnose():
    """Visibility support for missed oracle candidates, from completed caches only."""
    d.require((OUT/'report.json').is_file(),'Completed original run')
    misses=[]
    for cid in d.IDS:
        g=d.load(DATA/(cid+'.truth.json'));obs=d.load(DATA/(cid+'.inputs.json'));geom=d.load(OUT/(cid+'.geometry.json'))['rows'];truth=shot_truth(g['events']);pred=d.load(OUT/(cid+'.oracle.json'))['shots']
        found={r['event_id'] for _,r in align(pred,truth)}
        for r in truth:
            if r['event_id'] in found:continue
            s,e=r['start_frame_id'],r['end_frame_id'];joint=[obs[n]['ball'] is not None and geom[n]['rim'] is not None for n in range(s,e+1)]
            runs=[len(list(v)) for k,v in groupby(joint) if k]
            misses.append(dict(clip=cid,kind=r['shot_kind'],outcome=r['outcome'],duration=e-s+1,joint=sum(joint),longest=max(runs,default=0),release_joint=joint[0],outcome_joint=joint[-1]))
    print(json.dumps(misses,sort_keys=True))

if __name__=='__main__':
    import sys
    if sys.argv[1:]==['--diagnose']:diagnose()
    elif not sys.argv[1:]:main()
    else:raise SystemExit('Expected --diagnose or no arguments')
