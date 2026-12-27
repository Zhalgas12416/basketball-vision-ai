"""Causal sensitivity replay. Only targets scored. Legacy fitting uses the entire replay."""
import json
from pathlib import Path
from time import perf_counter

import av
import numpy as np

from adapters.multiscale import proposals
from adapters.yolox import _network
from evaluation.team_cache import prepare, digest, BASE, SHA256
from scripts.team_run import dump


def extend(clips, audit, root, cache):
    net = None
    for row in audit["games"]:
        clip = row["video_id"]
        frames = clips[clip]
        folder = cache/clip
        step = round(int(row["frames"])/120*.15)
        wanted = {fid-step*i for fid in frames for i in (1,2,3)}
        pending = set()
        for fid in wanted:
            image = folder/f"{fid}.png"
            dest = image.with_suffix(".proposals.json")
            key = [BASE,SHA256,audit["video_sha256"][clip],fid]
            if image.exists() and dest.exists():
                obj = json.loads(dest.read_text())
                if obj.get("context")==key and digest(image)==obj["image"]:
                    frames[fid] = obj["time"], image, False
                    continue
            pending.add(fid)
        if pending:
            if net is None:
                net = _network()
            with av.open(str(root/row["clip"])) as media:
                for fid, frame in enumerate(media.decode(video=0)):
                    if fid==0:
                        first = frame.time
                    if fid not in pending:
                        continue
                    image = folder/f"{fid}.png"
                    rgb = frame.to_image()
                    rgb.save(image,compress_level=1)
                    start = perf_counter()
                    obj = proposals(net,np.asarray(rgb),modes=("tiles",))
                    obj.update(context=[BASE,SHA256,audit["video_sha256"][clip],fid],
                               time=frame.time-first,seconds=perf_counter()-start,image=digest(image))
                    tmp = image.with_suffix(".tmp")
                    dump(tmp,obj)
                    tmp.replace(image.with_suffix(".proposals.json"))
                    frames[fid] = obj["time"], image, False
                    pending.remove(fid)
                    if not pending:
                        break
            if pending:
                raise ValueError("Incomplete context")
        print("Context",clip,len(frames),flush=True)


if __name__ == "__main__":
    root,cache = Path("data/games_01"),Path("runs/team_cache_01")
    clips,_,_,audit = prepare(root,cache)
    extend(clips,audit,root,cache)
