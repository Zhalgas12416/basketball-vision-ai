"""C.2X fixed, local-only development comparison. No tracker or parameter search."""
import argparse
import csv
import hashlib
import io
import json
import math
import runpy
from collections import Counter
from fractions import Fraction
from pathlib import Path
from time import perf_counter as clock

import cv2
import numpy as np

REV = "923462cacdeb3353b84ddebdedb3f4b7a8553b0f"
WEIGHT = "8d1ba9870d0a6ab37b06ab82bed593c6c09133e713810bac475d0c000bb7e948"
ROOT = Path("runs/c2x")
DEV_GAMES = ("0", "3")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def pinned(path, digest):
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == digest, path.name)
    return data


def component(hm, pixel_scale):
    # Official concomp with heatmap mass, first-frame online selection.
    require(hm.shape == (288, 512) and np.isfinite(hm).all(), "heatmap")
    n, ids = cv2.connectedComponents((hm > .5).astype(np.uint8))
    best, point = 0, None
    for i in range(1, n):
        y, x = np.where(ids == i)
        w = hm[y, x]
        mass = w.sum()
        if mass > best:
            best = mass
            point = [float(np.sum(axis * w) / mass * pixel_scale) for axis in (x, y)]
    return best, point


def peak(hm):
    return component(hm, 3.75)[1]


def native(raw, regions):
    require(len(raw) == len(regions) == 9, "views")
    best = None
    for a, (x, y, side) in zip(raw[3:], regions[3:]):
        require(side == 640, "native view")
        xy, wh = a[:, :2], a[:, 2:4]
        score = a[:, 4] * a[:, 5]
        mask = ((xy >= 0) & (xy < 640) & (wh > 0) & (wh <= 640)).all(1)
        idx = np.flatnonzero(mask & (a[:, 5:].argmax(1) == 0) & (score >= .42))
        if len(idx):
            j = idx[np.argmax(score[idx])]
            if best is None or score[j] > best[0]:
                edges = [np.clip((xy[j] + sign * wh[j]/2)/640, 0, 1) * np.array([640, 640])
                         for sign in (-1, 1)]
                best = (score[j], ((edges[0]+edges[1])/2 + [x, y]).tolist())
    return None if best is None else best[1]


def triplet(j, ticks, step):
    require(j >= 0 and j % 3 == 0 and j+2 < len(ticks), "step-3 alignment")
    values = ticks[j:j+3]
    require(values == [ticks[j]+k*step for k in range(3)], "native cadence")
    return values


def prepare(root, transform=None):
    import av
    cache = root / "c2c-dot-topk-20261227-2321"
    spec = json.loads(pinned(cache/"sample.json", "9d55fa654815e8228a5e7389bdd1dfb8419f6a408c84f7a4697642f16a66f698"))
    hashes = json.loads(pinned(cache/"complete.json", "1a7d765313eda9affcd5cfb1195d74b110b85fc2b943c43550fe2e7e2872f9d2"))["raw_hashes"]
    # The pinned sample binds the complete label table, including source hashes.
    table = pinned(root/"studio_eval/arrays/labels.csv", spec["labels"])
    rows = {(l["clip"], l["frame"]): l for l in csv.DictReader(io.StringIO(table.decode()))
            if l["split"] == "dev" and l["game"] in DEV_GAMES}
    out, seen, clips = [], set(), {}
    for i, v in enumerate(spec["sample"]):
        if v["split"] != "dev":
            continue
        key = v["clip"], v["frame"]
        l = rows[key]
        g = l["game"]
        require(key not in seen and all(l[k] == val for k, val in v.items()), "sample")
        seen.add(key)
        folder = root/"studio"/l["session"]
        doc = json.loads(pinned(folder/"annotations.json", l["annotation_sha256"]))
        require(doc["sha256"] == l["source"] and doc["mode"] == "blind", "source")
        ann = doc["labels"][str(int(l["sample"])-1)]
        clip = doc["clips"][ann["clip"]]
        j, ticks = int(l["frame"]), clip["source_pts"]
        tb = Fraction(*doc["time_base"])
        require(j == ann["clip_frame"] and ticks[j] == int(l["source_pts"]) == ann["source_pts"]
                and abs(float(l["pts"])-float(ticks[j]*tb)) < 1e-8, "source time")
        values = triplet(j, ticks, 512 if g == "0" else 256)
        require(tb == Fraction(1, 15360) and clip["file"] == f"clip_{ann['clip']+1:03d}.mp4", "clip")
        name = f"raw_{i:03d}.npy"
        raw = np.load(io.BytesIO(pinned(cache/name, hashes[name])), allow_pickle=False)
        row = dict(game=g, state=l["state"], native=native(raw, spec["regions"]),
                   target=None if l["state"] == "absent" else [float(l["u"]), float(l["v"])])
        out.append(row)
        clips.setdefault(folder/clip["file"], []).append((row, ticks, values, tb, l["array_sha256"]))
    require(Counter(x["state"] for x in out) == dict(visible=53, partial=7, absent=14), "cohort")
    require(Counter(x["game"] for x in out) == {"0":32, "3":42}, "games")
    scale = np.array([[512/1920, 0, 0], [0, 288/1080, 0]])
    for path, jobs in clips.items():
        with av.open(str(path)) as video:
            s = video.streams.video[0]
            s.codec_context.thread_count = 3
            for row, ticks, values, tb, digest in jobs:
                require((s.codec_context.width,s.codec_context.height,s.frames)==(1920,1080,len(ticks)), "dimensions")
                times = [(t-ticks[0])*tb for t in values]
                video.seek(int(times[0]/s.time_base), stream=s)
                seq = []
                for f in video.decode(s):
                    pts = f.pts*s.time_base
                    if pts < times[0]:
                        continue
                    require(pts == times[len(seq)], "decoded PTS")
                    img = f.to_ndarray(format="bgr24")
                    if not seq:
                        require(hashlib.sha256(img).hexdigest() == digest, "pixel parity")
                    seq.append(transform(img) if transform else cv2.warpAffine(img, scale, (512,288), flags=cv2.INTER_LINEAR)[:,:,::-1])
                    if len(seq)==3:
                        break
                require(len(seq)==3, "incomplete")
                row["input"] = np.stack(seq)
    return out

def status(row, method, radius):
    p = row[method]
    if row["state"] == "absent":
        return "tn" if p is None else "alarm"
    require(row["state"] in ("visible", "partial"), "unscorable state")
    if p is None:
        return "missing"
    return "hit" if math.dist(p, row["target"]) <= radius else "wrong"


def compare(rows, radius):
    report = {}
    for method in ("native", "wasb"):
        c = Counter(status(x, method, radius) for x in rows)
        report[method] = dict(tp=c["hit"], fp=c["wrong"]+c["alarm"], fn=c["wrong"]+c["missing"],
                              wrong=c["wrong"], absent_fp=c["alarm"], tn=c["tn"])
    pairs = [(status(x,"native",radius)=="hit", status(x,"wasb",radius)=="hit") for x in rows]
    return dict(**report, gained=pairs.count((False,True)), lost=pairs.count((True,False)))


def gate(m):
    a,b = m["native"],m["wasb"]
    return (b["tp"]-a["tp"] >= 6 and b["tp"] >= 4*b["fp"]
            and b["absent_fp"] <= a["absent_fp"])


class Config(dict):
    __getattr__ = dict.__getitem__


def infer(rows, times, accept, guard=None):
    t = clock()
    import torch
    import yaml
    src = ROOT/"upstream"/("WASB-SBDT-"+REV)/"src"
    cfg = json.loads(json.dumps(yaml.safe_load(pinned(src/"configs/model/wasb.yaml",
        "cab434199852e2c6b50aeb9881c0032931d3d2b16492afade6eb8b8866ab07f0"))), object_hook=Config)
    pinned(src/"models/hrnet.py", "862ce90279a44ad19dd0590e073a8089c1cf4bd79eca0930189dda9106fa83f5")
    scope = runpy.run_path(str(src/"models/hrnet.py"))

    model = scope["HRNet"](cfg)
    weights = pinned(ROOT/"wasb_basketball_best.pth.tar", WEIGHT)
    model.load_state_dict(torch.load(io.BytesIO(weights),map_location="cpu",weights_only=True)["model_state_dict"])
    torch.cuda.set_per_process_memory_fraction(.85,0)
    torch.cuda.reset_peak_memory_stats()
    model.eval().cuda()
    torch.cuda.synchronize()
    times["setup"] = clock()-t
    mean = torch.tensor([.485,.456,.406])[:,None,None]
    std = torch.tensor([.229,.224,.225])[:,None,None]
    with torch.inference_mode():
        for i in range(0,len(rows),2):
            if guard:
                guard()
            batch = rows[i:i+2]
            t = clock()
            x = torch.from_numpy(np.stack([r["input"] for r in batch])).permute(0,1,4,2,3)
            x = ((x.float()/255-mean)/std).reshape(len(batch),9,288,512).cuda()
            torch.cuda.synchronize()
            times["normalize_h2d"] += clock()-t
            t = clock()
            logits = model(x)[0]
            torch.cuda.synchronize()
            times["forward" if i else "cold_forward"] += clock()-t
            t = clock()
            for r, hm in zip(batch, logits[:,0].sigmoid().cpu().numpy(),strict=True):
                accept(r, hm)
            times["post"] += clock()-t
    if guard:
        guard()
    result = {}
    result["gpu_mib"] = [torch.cuda.max_memory_allocated()/2**20,torch.cuda.max_memory_reserved()/2**20]
    result["device"] = torch.cuda.get_device_name()
    return result


def accept_full(row, hm):
    row["wasb"] = peak(hm)


def run(root):
    start = clock()
    rows = prepare(root)
    require(Counter(status(x,"native",16) for x in rows) ==
            dict(hit=27, wrong=1, missing=32, alarm=1, tn=13), "C2D parity")
    times = Counter(prepare=clock()-start)
    print("Verified 74 native targets and 222 timestamps", flush=True)
    gpu = infer(rows, times, accept_full)
    t = clock()
    result = {str(n):compare(rows,n) for n in (8,16,32)}
    for group in ("0","3","visible","partial","absent"):
        result[group] = compare([r for r in rows if group in (r["game"],r["state"])],16)
    result["pass"] = gate(result["16"])
    times["score"] = clock()-t
    result.update(gpu)
    primitive = [{k:v for k,v in r.items() if k not in ("input","target")} for r in rows]
    (ROOT/"predictions.json").write_text(json.dumps(primitive))
    times["wall"] = clock()-start
    result["seconds"] = dict(times)
    print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, required=True)
    run(parser.parse_args().runs)
