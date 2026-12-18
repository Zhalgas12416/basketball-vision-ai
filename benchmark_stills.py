"""Compare cached court_02 views on identical frame IDs. No video or downloads."""

import argparse
import base64
from dataclasses import replace
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
from time import perf_counter

from PIL import Image

from adapters.ball_detector import merge_ball
from adapters.ball_evaluation import evaluate_ball
from adapters.basketball_yolox import load_specialist
from adapters.sam3_local_adapter import track_sam
from adapters.track_cache import read_tracks, write_tracks
from adapters.video import VideoFrame
from configs.config import BALL_MIN_CONFIDENCE
from visualization.review import read_review


REVIEW = Path("runs/court_02_cascade/review.html")
STILLS = Path("runs/ball_dev")
LABELS = Path("data/annotations/court_02_ball.csv")
CHECKPOINT = Path("weights/sam3.1_multiplex.pt")
ROI = (1130, 252, 1770, 892)  # original pixel edges
FULL = (0, 0, 2880, 1800)
VIEWS = ("preview", "preview_crop", "native_crop")


def require_disconnected():
    """Fail closed before trained inference. Never change network settings."""
    if sys.platform != "win32":
        raise RuntimeError("The offline adapter check requires Windows")
    result = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
         "[System.Net.NetworkInformation.NetworkInterface]::GetIsNetworkAvailable()"],
        capture_output=True, text=True, check=True, timeout=15)
    if result.stdout.strip() != "False":
        raise RuntimeError("Disconnect Wi-Fi and Ethernet before starting SAM. Stay offline until exit.")


def cached_views():
    review = read_review(REVIEW)
    if review["clip_id"] != "court_02" or review["image_size"] != list(FULL[2:]):
        raise ValueError("Unexpected recording or coordinate system")
    frames = {f["id"]: f for f in review["frames"]}
    views = {name: [] for name in VIEWS}
    for index in range(416, 1016, 12):
        f = frames[index]
        with Image.open(BytesIO(base64.b64decode(f["jpeg"]))) as image:
            preview = image.convert("RGB")
        with Image.open(STILLS / f"f{index}.png") as image:
            if preview.size != (960, 600) or image.size != (1500, 1150):
                raise ValueError(f"Unexpected cached image dimensions at frame {index}")
            # The lossless cache covers [650:2150, 100:1250] in (u,v) order.
            local = tuple(x - offset for x, offset in zip(ROI, (650, 100, 650, 100)))
            native = image.crop(local).convert("RGB")
        # Keep fractional edges during resampling, preserving exactly the same field of view.
        small = preview.resize((213, 213), Image.Resampling.BILINEAR,
                               box=tuple(x / 3 for x in ROI))
        for name, image in zip(VIEWS, (preview, small, native)):
            views[name].append(VideoFrame(index, f["t"], image))
    return views


def restore(row, size, region):
    """Restore accepted pixel edges to the source grid. The score cache stores boxes only."""
    if row.bbox_xyxy is None:
        return row
    l, t, r, b = region
    sx, sy = (r-l) / size[0], (b-t) / size[1]
    x1, y1, x2, y2 = row.bbox_xyxy
    return replace(row, bbox_xyxy=(l + sx*x1, t + sy*y1, l + sx*x2, t + sy*y2),
                   mask_rle=None)


def score(rows):
    with LABELS.open(encoding="utf-8-sig", newline="") as labels:
        return evaluate_ball(rows, labels, tolerance_px=16.0)


def run_view(frames, name, sam, fallback=None):
    size = frames[0].image.size
    region = FULL if name == "preview" else ROI
    metrics = {"input_size": size, "source_region": region}
    start = perf_counter()
    if sam:
        require_disconnected()
        metrics["gpu"] = {}
        stream = track_sam(frames, "court_02", CHECKPOINT, targets=("basketball",),
                           chunk_size=4, metrics=metrics["gpu"])
    else:
        detector = load_specialist((0, 0, *size), BALL_MIN_CONFIDENCE)
        stream = ((frame, detector("court_02", frame)) for frame in frames)
    primary, combined = [], []
    for frame, rows in stream:
        accepted = merge_ball("court_02", frame.frame_id, frame.timestamp_s, rows,
                              min_confidence=BALL_MIN_CONFIDENCE)[-1]
        row = restore(accepted, size, region)
        primary.append(row)
        if fallback is not None and row.bbox_xyxy is None:
            candidate = fallback[row.frame_id]
            if (candidate.clip_id, candidate.timestamp_s) != (row.clip_id, row.timestamp_s):
                raise ValueError("Fallback belongs to another clip or timestamp")
            row = candidate
        combined.append(row)
    metrics.update(seconds=perf_counter()-start, frames=len(primary), primary=score(primary))
    if fallback is not None:
        metrics["with_native_specialist"] = score(combined)
    return metrics, combined


def previous_specialist(folder, name, frames):
    """Validate a completed CPU pass before reusing it on the same recording."""
    report = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    result = report["specialist"][name]
    rows = list(read_tracks(folder / f"specialist_{name}.parquet"))
    expected = FULL if name == "preview" else ROI
    if (report["clip_id"] != "court_02" or report["stride"] != 12
            or report["threshold"] != BALL_MIN_CONFIDENCE or tuple(report["source_size"]) != FULL[2:]
            or tuple(result["input_size"]) != frames[0].image.size
            or tuple(result["source_region"]) != expected
            or result["frames"] != len(frames) or len(rows) != len(frames)
            or any(r.clip_id != "court_02" or r.label != "basketball"
                   or r.source not in ("fallback", "missing")
                   or (r.frame_id, r.timestamp_s) != (f.frame_id, f.timestamp_s)
                   for r, f in zip(rows, frames))
            or result["primary"] != score(rows)):
        raise ValueError(f"Incompatible saved specialist results for {name}")
    return result, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sam", action="store_true", help="Also benchmark SAM while disconnected")
    parser.add_argument("--reuse-specialist", type=Path, help="Reuse the CPU results of an earlier run")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.sam:
        require_disconnected()
    views = cached_views()
    args.out.mkdir(parents=True, exist_ok=False)
    report = {"clip_id": "court_02", "stride": 12, "threshold": BALL_MIN_CONFIDENCE,
              "source_size": FULL[2:], "specialist": {}}
    if args.reuse_specialist:
        report["specialist_reused_from"] = args.reuse_specialist.name

    def save():
        temporary = args.out / "summary.tmp"
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(args.out / "summary.json")

    for name, frames in views.items():
        if args.reuse_specialist:
            print("Checking cached YOLOX-M", name, flush=True)
            result, rows = previous_specialist(args.reuse_specialist, name, frames)
        else:
            print("YOLOX-M", name, flush=True)
            result, rows = run_view(frames, name, False)
        report["specialist"][name] = result
        if name == "native_crop":
            fallback = {r.frame_id: r for r in rows}
        write_tracks(args.out / f"specialist_{name}.parquet", rows)
        save()
    if args.sam:
        report["sam"] = {}
        try:
            run_sam(views, fallback, report, args.out, save)
        except (Exception, KeyboardInterrupt):
            report["status"] = "interrupted"
            (args.out / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
            save()
            raise
    report["status"] = "finished"
    save()
    print(json.dumps(report, indent=2))
    print("Finished.", args.out / "summary.json")


def run_sam(views, fallback, report, out, save):
    # Checkpoint progress before each GPU pass, including the first one.
    for name, frames in views.items():
        report["status"] = "sam_" + name
        save()
        print("SAM 3.1", name, flush=True)
        result, rows = run_view(frames, name, True, fallback)
        report["sam"][name] = result
        write_tracks(out / f"sam_{name}.parquet", rows)
        save()
    report["status"] = "three_prompts"
    save()
    require_disconnected()
    print("Checking all three prompts on four full-view previews", flush=True)
    gpu = {}
    totals = {"player": 0, "basketball": 0, "hoop": 0}
    for _, rows in track_sam(views["preview"][:4], "court_02", CHECKPOINT,
                             targets=tuple(totals), chunk_size=4, metrics=gpu):
        for row in rows:
            totals[row.label] += 1
    report["three_prompts"] = {"gpu": gpu, "observations": totals}
    save()


if __name__ == "__main__":
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                      HF_HUB_DISABLE_IMPLICIT_TOKEN="1", DO_NOT_TRACK="1")

    def block_network(event, _args):
        if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto", "socket.bind"}:
            raise PermissionError(f"Local benchmark blocked {event}")

    sys.addaudithook(block_network)
    main()
