"""C2BB: fresh public PlayOn one-game blind temporal heatmap diagnostic.

Source-only, isolated, no fitting or deployment. Not the full WASB ensemble.
"""
import base64
from collections import Counter
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import subprocess
from time import perf_counter
from types import SimpleNamespace
import cv2
import numpy as np

ROOT = Path('../c2ba/runs/wasb-research')
DATA = ROOT/'playon'
OUT = Path('runs/c2bb')
UP = ROOT/'upstream'
MODEL = ROOT/'wasb_basketball_best.pth.tar'
MODEL_SHA='8d1ba9870d0a6ab37b06ab82bed593c6c09133e713810bac475d0c000bb7e948'
MODEL_CODE='656c03770e1d7c4442f6f7431ca1f50a674042ac75ff6ba3cd120a2316e74688'
CONFIG_SHA='547fd086f8f8fcff54bb960e01f67cac6e66088067b2159b3a6e6678c9ff3fdc'
UP_SHA='923462cacdeb3353b84ddebdedb3f4b7a8553b0f'
PINS={'prereg.json':'a216b477b9339fcf0cf942f614d7874c66ec6f7cef1bade8ed3dadf52b2c95b3',
      'extension.json':'53ffa0c42388f2f0efae2a63c0b28fe6acb6010b95a56f4a116120cb72fbd095',
      'frame_manifest.json':'92e58900c72fdaae79620de1da2d5f2d7c38a97320973564f63714283b6019e3',
      'extension_frame_manifest.json':'d9f942fe34e5190c828b0bf786fbb3a48bd059837811bdcbc46326e0f0f9e7e5',
      'blind_labels.json':'7090ce171157a9830e259003b9496ed900dd2a0861cecb2382a63c4f1152a79b',
      'paired_comparator.json':'f58d6bd60b086089f175c1a4ceef60947faa406f2825db86c1f7d3d105365dda'}
ORIGINAL=(180,348,516,685,853,1022); EXTENSION=(240,408,600)
CENTERS=(50,75,100); GRID=tuple((x,y) for y in (0,440) for x in (0,512,1024,1280))
AL='17deac915d8e6770164d4effd544014f5839732255633af567ff30d5d36dcc95'


def require(flag,why):
    if not flag:raise ValueError(why)


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def write(p,data):
    with p.open('x',encoding='utf8') as f:json.dump(data,f,allow_nan=False,sort_keys=True)


class AttrMap(dict):
    __getattr__=dict.__getitem__


def attr(x):return AttrMap({k:attr(v) for k,v in x.items()}) if isinstance(x,dict) else x


def prep(frames):
    require(len(frames)==3,'Three adjacent frames')
    mean=np.asarray([.485,.456,.406],np.float32);std=np.asarray([.229,.224,.225],np.float32)
    out=[]
    # Official affine transform for exact 1920x1080 to 512x288, center-aligned.
    matrix=np.array([[512/1920,0,0],[0,512/1920,0]],dtype=np.float64)
    for f in frames:
        require(f.shape==(1080,1920,3) and f.dtype==np.uint8,'RGB native shape')
        im=cv2.warpAffine(f,matrix,(512,288),flags=cv2.INTER_LINEAR)
        out.append(((im.astype(np.float32)/255-mean)/std).transpose(2,0,1))
    return np.ascontiguousarray(np.concatenate(out)[None])


def components(prob):
    require(prob.shape==(288,512) and prob.dtype==np.float32 and np.isfinite(prob).all() and np.logical_and(prob>=0,prob<=1).all(),'Heatmap')
    n,labels=cv2.connectedComponents((prob>.5).astype(np.uint8))
    results=[]
    for i in range(1,n):
        yy,xx=np.where(labels==i);w=prob[yy,xx].astype(np.float64);s=w.sum()
        results.append([float((xx*w).sum()/s*3.75),float((yy*w).sum()/s*3.75),float(s)])
    return results


def box_proposals(raw,x,y):
    require(raw.shape==(8400,6) and raw.dtype==np.float32 and np.isfinite(raw).all(),'AL tensor')
    xy,wh,pc=raw[:,:2],raw[:,2:4],raw[:,4:]
    require(((pc>=0)&(pc<=1)).all(),'Probability range')
    valid=((xy>=0)&(xy<640)&(wh>0)&(wh<=640)).all(1)
    score=pc[:,0]*pc[:,1]
    return [[float(xy[j,0])+x,float(xy[j,1])+y,float(score[j])] for j in np.flatnonzero(valid & (score>=np.float32(.35)))]


def score(rows,labels):
    c=Counter();err=[];radii=Counter();unknown_emits=0
    for row in rows:
        k=(row['segment'],row['frame']);g=labels[k];p=row['winner'];present=g['status'] in ('visible','partial')
        if g['status']=='unknown':
            c['unknown']+=1;unknown_emits+=p is not None;continue
        if not present:
            require(g['status']=='absent','Status')
            c['absent']+=1;c['absent_alarm']+=p is not None;continue
        c[g['status']]+=1
        if p is None:c['missing']+=1
        else:
            d=math.dist(p[:2],g['center']);err.append(d)
            c['hit' if d<=16 else 'wrong']+=1
            for r in (8,16,32):radii[r]+=d<=r
        c['oracle_hit']+=any(math.dist(v[:2],g['center'])<=16 for v in row['candidates'])
    n=c['visible']+c['partial'];emit=c['hit']+c['wrong']+c['absent_alarm']
    return dict(counts=dict(c),hits={str(r):radii[r] for r in (8,16,32)},
                positive_hit_rate=c['hit']/n if n else None,
                emitted_hit_precision=c['hit']/emit if emit else None,
                absent_alarm_rate=c['absent_alarm']/c['absent'] if c['absent'] else None,
                median_emitted_positive_error=float(np.median(err)) if err else None,
                unknown_emits=unknown_emits,gate_sample=n>=12 and c['absent']>=3,
                diagnostic_pass=n>=12 and c['absent']>=3 and c['hit']/n>=.8 and emit and c['hit']/emit>=.8)


def sample_stream(manifests):
    import av
    for item in manifests:
        i=item['index'];src=DATA/f'segment_{i}.mp4'
        require(sha(src)==item['sha'],'Segment pin')
        pins={r[0]:tuple(r[1:]) for r in item['frames']};seen={}
        with av.open(str(src)) as v:
            s=v.streams.video[0]
            require((s.codec_context.width,s.codec_context.height)==(1920,1080) and s.average_rate==25,'Video geometry')
            for n,f in enumerate(v.decode(s)):
                if n not in pins:continue
                rgb=f.to_ndarray(format='rgb24')
                require(pins[n]==(f.pts,str(f.time_base),hashlib.sha256(rgb.tobytes()).hexdigest()),'Pixel pin')
                seen[n]=rgb
        require(set(seen)==set(pins)=={n+d for n in CENTERS for d in (-1,0,1)},'Selected frame coverage')
        for n in CENTERS:yield i,n,[seen[n-1],seen[n],seen[n+1]]


def winner(c):return max(c,key=lambda r:r[2]) if c else None


def wasb(manifests,torch):
    import yaml
    code=UP/'src/models/hrnet.py';cfg=UP/'src/configs/model/wasb.yaml'
    for p,h in [(code,MODEL_CODE),(cfg,CONFIG_SHA),(MODEL,MODEL_SHA)]:require(sha(p)==h,'Model pin')
    require(subprocess.check_output(['git','-C',str(UP),'rev-parse','HEAD'],text=True).strip()==UP_SHA,'Upstream pin')
    free,total=torch.cuda.mem_get_info();require(free>=4*2**30,'GPU free')
    torch.cuda.set_per_process_memory_fraction(min(6*2**30,free-int(1.5*2**30))/total);torch.cuda.reset_peak_memory_stats()
    spec=importlib.util.spec_from_file_location('wasb_pinned_hrnet',code);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    m=mod.HRNet(attr(yaml.safe_load(cfg.read_text())));state=torch.load(MODEL,map_location='cpu',weights_only=True)['model_state_dict'];m.load_state_dict(state,strict=True);del state
    t=perf_counter();rows=[]
    try:
        m.eval().cuda()
        for i,n,frames in sample_stream(manifests):
            require(perf_counter()-t<180,'WASB time budget')
            x=torch.from_numpy(prep(frames)).cuda()
            with torch.inference_mode():
                raw=m(x);require(set(raw)=={0} and tuple(raw[0].shape)==(1,3,288,512),'Output')
                prob=raw[0][0,1].float().sigmoid().cpu().numpy()
            c=components(prob)
            rows.append(dict(segment=i,frame=n,candidates=c,winner=winner(c),heatmap_b64=base64.b64encode(prob.astype('<f4').tobytes()).decode('ascii')))
            del x,raw,prob
            require(torch.cuda.mem_get_info()[0]>=int(1.5*2**30) and torch.cuda.max_memory_reserved()<=6*2**30,'Memory guard')
        require(len(rows)==27,'WASB call cap')
        return dict(rows=rows,calls=len(rows),seconds=perf_counter()-t,peak_mib=torch.cuda.max_memory_reserved()/2**20)
    finally:del m;torch.cuda.empty_cache()


def al(manifests,torch):
    from evaluation import c2aq,trainable_ball_trial as trial
    src=Path('../c2al/runs/c2al/trial/complete.pt');base=Path('../c2aj/runs/c2aj/yolox_s.pth');up=Path('../c2aj/runs/c2aj/upstream')
    require(sha(src)==AL and sha(base)==trial.WEIGHTS_SHA,'AL checkpoint/base pin')
    deps=SimpleNamespace(trial=trial,torch=torch,device=torch.device('cuda'),upstream=up,base=base,checkpoint_bytes=lambda _:src.read_bytes())
    b=c2aq._Backend('AL-complete',deps);rows=[];calls=0;t=perf_counter()
    try:
        b.start()
        for i,n,frames in sample_stream(manifests):
            c=[];img=frames[1][:,:,::-1]
            for x,y in GRID:
                require(perf_counter()-t<180,'AL time budget')
                c.extend(box_proposals(b.decode(img[y:y+640,x:x+640].transpose(2,0,1).astype(np.float32)),x,y));calls+=1
            rows.append(dict(segment=i,frame=n,candidates=c,winner=winner(c)))
        require(len(rows)==27 and calls==216,'AL call cap')
        return dict(rows=rows,calls=calls,seconds=perf_counter()-t,peak_mib=torch.cuda.max_memory_reserved()/2**20)
    finally:b.close()


def main():
    import torch
    for f,h in PINS.items():require(sha(DATA/f)==h,'Blind data pin')
    manifests=load(DATA/'frame_manifest.json')+load(DATA/'extension_frame_manifest.json')
    require(tuple(r['index'] for r in manifests)==ORIGINAL+EXTENSION,'Cohort pin')
    require(torch.cuda.is_available(),'CUDA unavailable')
    OUT.mkdir(parents=True,exist_ok=True)
    require(not any(OUT.iterdir()),'No rerun or overwrite')
    write(OUT/'prereg.json',dict(input_pins=PINS,model_sha=MODEL_SHA,upstream_sha=UP_SHA,al_sha=AL,wasb_calls=27,al_calls=216,
                               scope='Fresh source, same game, non-game absence labels, one blind annotator, descriptive only'))
    for name,model in [('wasb',wasb),('al',al)]:
        result=model(manifests,torch);write(OUT/(name+'.json'),result)
    labels={(x['segment'],x['frame']):x for x in load(DATA/'blind_labels.json')['labels']}
    require(len(labels)==27,'Label set')
    out={}
    for name in ('wasb','al'):
        p=OUT/(name+'.json');d=load(p);rows=d['rows'];require(set((r['segment'],r['frame']) for r in rows)==set(labels),'Cache coverage')
        out[name]=dict(original=score(rows[:18],labels),extension=score(rows[18:],labels),combined=score(rows,labels),
          calls=d['calls'],seconds=d['seconds'],peak_mib=d['peak_mib'],cache_sha=sha(p))
    write(OUT/'report.json',out);print(json.dumps(out,sort_keys=True))


if __name__=='__main__':main()
