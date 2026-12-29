"""C2AS: approved, incomplete S1-only diagnostic after two Drive quota failures."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
from time import perf_counter

from evaluation import c2ar as ar
from evaluation.c2ar import check

ROOT = Path("runs/c2as")
S1 = next(iter(ar.CLIPS))
VIDEO = "8af3f89ccd3549f885f24223d6265044965c7a5f5a4d16b773d7b0ae8a85eaad"
MODEL = Path("../basketball-vision-ai/weights/object_detection_yolox_2022nov.onnx")
DRIVE = "1ONVOjVBPmNdpQWQ_9WJCNYte__4NJ5Ol"


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def annotations():
    truth = {}
    for clip, count in zip(ar.CLIPS, (168, 30, 62), strict=True):
        raw = (ROOT/Path(clip).name).read_bytes()
        ar.verify_blob(clip, raw)
        rows = ar.parse(raw.decode(), ar.Schema(1, 0, "xywh", ",", {("-1",)*4: "player"}))
        check(sorted(rows) == list(range(count)) and
              all(set(r) == set(range(1, 7)) for r in rows.values()), "Incomplete indoor MOT")
        truth[clip] = rows
    return truth


def frames(path, selected):
    import av
    from adapters.video import VideoFrame

    check(digest(path.read_bytes()) == VIDEO, "Wrong S1 video")
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        check(stream.frames == 168 and str(stream.time_base) == "1/15984", "Stream mismatch")
        count = 0
        for i, f in enumerate(container.decode(stream)):
            check((f.width, f.height, f.pts, f.time_base) == (1280, 720, i*800, stream.time_base),
                  "Native timeline mismatch")
            count += 1
            if i in selected:
                yield VideoFrame(i, float(f.pts*f.time_base), f.to_image())
        check(count == 168, "Truncated video")


def prepare():
    truth = annotations()
    ids = ar.sample(truth[S1])
    batch = list(frames(ROOT/"basket_S1T1_pre.mp4", ids))
    check(tuple(f.frame_id for f in batch) == ids, "Wrong decode order")
    record = dict(scope="S1 only, incomplete", revision=ar.REVISION, blobs=ar.CLIPS,
                  model=ar.MODEL_SHA256, confidence=ar.PERSON, nms=ar.NMS, match=ar.MATCH,
                  drive=DRIVE, video=VIDEO, clip=S1, time_base=[1,15984], dimensions=[1280,720],
                  unavailable=list(ar.CLIPS)[1:], frames=[
                      [f.frame_id, f.frame_id*800, digest(f.image.tobytes())] for f in batch])
    return truth[S1], batch, json.dumps(record, sort_keys=True, separators=(",", ":")).encode()


def partial_score(rows, predictions):
    # Independent module namespace for the explicitly approved subset only.
    # The original three-clip registry and strict scorer remain unchanged.
    local = runpy.run_path(ar.__file__)
    check(local["CLIPS"] == ar.CLIPS, "Registry mismatch")
    for key in tuple(local["CLIPS"])[1:]:
        del local["CLIPS"][key]
    complete = {(S1, i): set(rows[i]) == set(range(1, 7)) for i in ar.sample(rows)}
    return local["score"]({S1: rows}, complete, predictions)["per_clip"][S1]


def execute(pin=None):
    start = perf_counter()
    seal = ROOT/"selection.json"
    output = ROOT/"predictions.json"
    if pin is not None:
        check(not output.exists() and digest(seal.read_bytes()) == pin, "Already run or wrong seal")
    rows, batch, data = prepare()
    if pin is None:
        with seal.open("xb") as f:
            f.write(data)
        print("S1-only selection", digest(data), len(batch))
        return
    check(data == seal.read_bytes() and digest(data) == pin, "Selection changed")
    from adapters import yolox
    from configs import config
    from unittest.mock import patch
    check((yolox.SHA256, config.PERSON_MIN_SCORE, config.NMS_IOU) ==
          (ar.MODEL_SHA256, ar.PERSON, ar.NMS), "Detector settings")
    predictions = []
    with patch.object(yolox, "MODEL", MODEL):
        t = perf_counter()
        for frame, hits in yolox.detect_frames(batch, S1, person_threshold=ar.PERSON, player_views="full"):
            predictions.append([S1, frame.frame_id, [[list(h.bbox_xyxy), h.confidence]
                                                   for h in hits if h.label == "player"]])
        seconds = perf_counter()-t
    with output.open("x") as f:
        json.dump(dict(selection=pin, rows=predictions, seconds=seconds), f, allow_nan=False)
    cached = json.loads(output.read_bytes())
    check(cached["selection"] == pin and cached["rows"] == predictions, "Cache mismatch")
    print(partial_score(rows, cached["rows"]), seconds, perf_counter()-start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sealed-sha")
    execute(parser.parse_args().sealed_sha)
