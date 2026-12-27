"""Prepare a local CPU-only frozen replay independently of all annotations."""
from pathlib import Path
import hashlib
import json
import platform
import shutil
import subprocess
import sys
from time import perf_counter

import av
import cv2
import numpy as np
import PIL
import pyarrow
from PIL import Image

from adapters.multiscale import proposals
from adapters.yolox import _network, SHA256
from configs import config, team_classification
from scripts.team_data import sources, records
from scripts.team_run import policies, dump

BASE = "ac44417c4b041a67cd8c01b9c45119663b398607"
METHODS = ("region=skin", "candidate", "histogram_BC", "legacy")
SPLITS = ("train", "validation", "test")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def dataset(root):
    clips, splits = {}, {}
    for split in SPLITS:
        for key, frames in sources(root/f"{split}_frames.csv").items():
            if key in clips:
                raise ValueError("Game in multiple splits")
            if [r[2] for _,r in sorted(frames.items())] != [True]*2+[False]*10:
                raise ValueError("Expected two calibration and ten evaluation images")
            times = [r[0] for _,r in sorted(frames.items())]
            if not np.isfinite(times).all() or any(a>=b for a,b in zip(times,times[1:])):
                raise ValueError("Invalid presentation timestamps")
            clips[key], splits[key] = frames, split
    return clips, splits


def prepare(root, cache):
    clips, splits = dataset(root)
    frozen = ["adapters", "configs", "identification", "team_data.py", "team_run.py"]
    tracked = subprocess.check_output(["git","ls-tree","-r","--name-only",BASE,"--",*frozen],
                                      text=True).splitlines()
    # Only the dependency-injection hook is permitted in the frozen classifier.
    path = "identification/team_prototypes.py"
    original = subprocess.check_output(["git","show",BASE+":"+path],text=True)
    current = Path(path).read_text().replace("minimum=0., discover_fn=discover):","minimum=0.):")
    current = current.replace("discover_fn(calibration, spec, method, aggregation)",
                              "discover(calibration, spec, method, aggregation)")
    if current != original:
        raise ValueError("Frozen team classifier changed")
    tracked.remove(path)
    # Compare the relocated runners with their original paths in the frozen tree.
    for runner in ("team_data.py", "team_run.py"):
        expected = subprocess.check_output(["git", "show", BASE + ":" + runner], text=True)
        expected = expected.replace("from team_data import ", "from scripts.team_data import ")
        if (Path("scripts") / runner).read_text(encoding="utf-8") != expected:
            raise ValueError(f"Frozen team runner changed: {runner}")
        tracked.remove(runner)
    subprocess.run(["git","diff","--exit-code","--quiet",BASE,"--",*tracked],check=True)
    cv2.setNumThreads(4)
    cache.mkdir(parents=True,exist_ok=True)
    freeze = dict(base=BASE, detector=SHA256, seed=0, primary=METHODS[0], iou=.5,
                  sensitivity=[.3,.7], mode="tiles", splits=splits,
                  policy={k:dict(policies())[k] for k in METHODS},
                  thresholds={k:v for mod in (config,team_classification) for k,v in vars(mod).items()
                              if k.isupper() and isinstance(v,(str,int,float,tuple,bool))},
                  platform=platform.platform(),cpu=platform.processor(),python=sys.version,
                  numpy=np.__version__,pillow=PIL.__version__,opencv=cv2.__version__,
                  arrow=pyarrow.__version__,av=av.__version__,threads=cv2.getNumThreads(),device="CPU")
    dump(cache/"frozen_experiment_config.json",freeze)
    net = None
    hashes, signatures, timings = {}, {}, {}
    for clip, frames in clips.items():
        folder = cache/clip
        folder.mkdir(exist_ok=True)
        for fid,(time,src,flag) in frames.items():
            key = f"{clip}/{fid}"
            frame = folder/f"{fid}.png"
            dest = frame.with_suffix(".proposals.json")
            h = digest(src)
            if not frame.exists() or digest(frame)!=h:
                shutil.copyfile(src,frame)
            hashes[key] = h
            with Image.open(frame) as image:
                rgb = np.asarray(image.convert("RGB"))
                small = np.asarray(image.convert("L").resize((17,16)))
            signatures[key] = np.packbits(small[:,1:]>small[:,:-1]).tobytes()
            result = json.loads(dest.read_text()) if dest.exists() else {}
            if result.get("identity") != [BASE,h,SHA256]:
                if net is None:
                    net = _network()
                start = perf_counter()
                result = proposals(net,rgb,modes=("tiles",))
                result.update(identity=[BASE,h,SHA256],seconds=perf_counter()-start)
                tmp = dest.with_suffix(".tmp")
                dump(tmp,result)
                tmp.replace(dest)
            timings[key] = result["seconds"]
            frames[fid] = time,frame,flag
        print("Cached",clip,len(frames),flush=True)
    near = []
    for a,x in signatures.items():
        for b,y in signatures.items():
            if a>=b:
                continue
            distance = sum((i^j).bit_count() for i,j in zip(x,y))
            if distance<=12:
                near.append([a,b,distance])
    info = records(root/"reviewed.csv")
    audit = dict(games=info, frames=hashes, duplicate_png=len(hashes)-len(set(hashes.values())),
                 near_pairs_dhash256_le12=near, detector_original_seconds=timings,
                 video_sha256={r["video_id"]:digest(root/r["clip"]) for r in info})
    dump(cache/"dataset_audit.json",audit)
    return clips,splits,freeze,audit


if __name__ == "__main__":
    prepare(Path("data/games_01"),Path("runs/team_cache_01"))
