"""Compare cached court_02 views on identical frame IDs. No video or downloads."""

import argparse
import base64
import csv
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

from adapters.ball_crop import BallCrop
from adapters.ball_detector import merge_ball
from adapters.ball_evaluation import evaluate_ball
from adapters.basketball_yolox import load_specialist
from adapters.sam3_local_adapter import track_sam
from adapters.track_cache import read_tracks, write_tracks
from adapters.video import VideoFrame
from configs.config import BALL_MIN_CONFIDENCE
from visualization.review import read_review, save_review


REVIEW = Path("runs/court_02_cascade/review.html")
STILLS = Path("runs/ball_dev")
LABELS = Path("data/annotations/court_02_ball.csv")
CHECKPOINT = Path("weights/sam3.1_multiplex.pt")
ROI = (1130, 252, 1770, 892)  # original pixel edges
FULL = (0, 0, 2880, 1800)
CACHED = (650, 100, 2150, 1250)  # native PNG extent in the original frame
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


def cached_views(roi=ROI):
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
            local = tuple(x - offset for x, offset in zip(roi, CACHED[:2] * 2))
            native = image.crop(local).convert("RGB")
        # Keep fractional edges during resampling, preserving exactly the same field of view.
        small = preview.resize((213, 213), Image.Resampling.BILINEAR,
                               box=tuple(x / 3 for x in roi))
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


def crop_coverage(trace_path):
    """Audit saved source-space windows only after inference has finished."""
    with trace_path.open(encoding="utf-8", newline="") as stream:
        windows = {int(r["frame_id"]): tuple(int(r[k]) for k in ("left", "top", "right", "bottom"))
                   for r in csv.DictReader(stream)}
    inside = 0
    outside = []
    with LABELS.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if not row["u"].strip():
                continue
            index = int(row["frame_id"])
            l, t, r, b = windows[index]
            if l <= float(row["u"]) < r and t <= float(row["v"]) < b:
                inside += 1
            else:
                outside.append(index)
    return {"visible_inside": inside, "outside_frame_ids": outside}


def run_view(frames, name, sam, fallback=None, *, roi=ROI):
    size = frames[0].image.size
    region = FULL if name == "preview" else roi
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


def previous_specialist(folder, name, frames, *, roi=ROI):
    """Validate a completed CPU pass before reusing it on the same recording."""
    report = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    result = report["specialist"][name]
    rows = list(read_tracks(folder / f"specialist_{name}.parquet"))
    expected = FULL if name == "preview" else roi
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


def save_dynamic_review(out, name, rows):
    review = read_review(REVIEW)
    previews = {f["id"]: f for f in review["frames"]}
    review["frames"] = []
    method = {"dynamic_sam": "SAM + YOLOX-M", "recovered": "SAM + YOLOX-M + offline color recovery",
              "dynamic_specialist": "YOLOX-M"}[name]
    review["tracker"] = f"{method} moving ball crop (yellow), cached player tracks"
    with (out / f"{name}.csv").open(newline="", encoding="utf-8") as file:
        for row, window in zip(rows, csv.DictReader(file), strict=True):
            frame = previews[row.frame_id]
            if row.frame_id != int(window["frame_id"]) or frame["t"] != row.timestamp_s:
                raise ValueError("Crop and preview timelines differ")
            frame["ball_roi"] = [int(window[k]) for k in ("left", "top", "right", "bottom")]
            frame["ball_source"] = window.get("recovery") or row.source
            frame["ball"] = None
            if row.bbox_xyxy is not None:
                l, t, r, b = row.bbox_xyxy
                frame["ball"] = [(l+r)/2, (t+b)/2]
            review["frames"].append(frame)
    save_review(out / f"{name}.html", review)


def run_dynamic(reference, sam, out, roi):
    """Replay moving native crops. Only the cached 1500 x 1150 raster is available."""
    offset = CACHED[:2] * 2
    seed = tuple(x - d for x, d in zip(roi, offset))
    size = CACHED[2] - CACHED[0], CACHED[3] - CACHED[1]
    crop = BallCrop(seed, size)
    detector = load_specialist(seed, BALL_MIN_CONFIDENCE)

    def frames():
        for f in reference:
            with Image.open(STILLS / f"f{f.frame_id}.png") as image:
                yield VideoFrame(f.frame_id, f.timestamp_s, image.convert("RGB"))

    name = "dynamic_sam" if sam else "dynamic_specialist"
    metrics = {"seed": roi, "available_region": CACHED}
    if sam:
        require_disconnected()
        metrics["gpu"] = {}
        stream = track_sam(frames(), "court_02", CHECKPOINT, targets=("basketball",),
                           chunk_size=4, metrics=metrics["gpu"], dynamic_crop=crop)
    else:
        stream = ((crop.plan((f,))[0], []) for f in frames())
    primary, combined = [], []
    start = perf_counter()
    with (out / f"{name}.csv").open("w", encoding="utf-8", newline="") as file:
        trace = csv.writer(file)
        trace.writerow(["frame_id", "timestamp_s", "mode", "left", "top", "right", "bottom", "source"])
        for frame, rows in stream:
            accepted = merge_ball("court_02", frame.frame_id, frame.timestamp_s, rows,
                                  min_confidence=BALL_MIN_CONFIDENCE)[-1]
            if sam:
                primary.append(restore(accepted, size, CACHED))
            if accepted.bbox_xyxy is None:
                candidates = detector("court_02", frame)
                if candidates:
                    accepted, = candidates
            window = tuple(x + d for x, d in zip(frame.ball_roi, offset))
            trace.writerow([frame.frame_id, frame.timestamp_s, crop.mode, *window, accepted.source])
            crop.observe(accepted)
            combined.append(restore(accepted, size, CACHED))
    metrics.update(seconds=perf_counter()-start, frames=len(combined),
                   primary=score(primary if sam else combined))
    metrics["coverage"] = crop_coverage(out / f"{name}.csv")
    if sam:
        metrics["with_native_specialist"] = score(combined)
    write_tracks(out / f"{name}.parquet", combined)
    save_dynamic_review(out, name, combined)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sam", action="store_true", help="Also benchmark SAM while disconnected")
    parser.add_argument("--dynamic-ball", action="store_true",
                        help="Compare fixed and moving native windows on cached PNGs")
    parser.add_argument("--seed-roi", type=int, nargs=4, metavar=("U1", "V1", "U2", "V2"),
                        help="Start both native windows at this 640 x 640 crop in source pixels")
    parser.add_argument("--reuse-specialist", type=Path, help="Reuse the CPU results of an earlier run")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    roi = tuple(args.seed_roi or ROI)
    l, t, r, b = roi
    if args.seed_roi and (not args.dynamic_ball or r-l != 640 or b-t != 640
                          or l < CACHED[0] or t < CACHED[1] or r > CACHED[2] or b > CACHED[3]):
        parser.error("--seed-roi requires --dynamic-ball and 640 x 640 inside the cached region")
    if args.sam:
        require_disconnected()
    views = cached_views(roi)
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
        if args.dynamic_ball and name != "native_crop":
            continue
        if args.reuse_specialist:
            print("Checking cached YOLOX-M", name, flush=True)
            result, rows = previous_specialist(args.reuse_specialist, name, frames, roi=roi)
        else:
            print("YOLOX-M", name, flush=True)
            result, rows = run_view(frames, name, False, roi=roi)
        report["specialist"][name] = result
        if name == "native_crop":
            fallback = {r.frame_id: r for r in rows}
        write_tracks(args.out / f"specialist_{name}.parquet", rows)
        save()
    if args.dynamic_ball:
        report["specialist"]["dynamic"] = run_dynamic(views["native_crop"], False, args.out, roi)
        save()
    if args.sam:
        report["sam"] = {}
        try:
            if args.dynamic_ball:
                report["status"] = "sam_dynamic"
                save()
                report["sam"]["dynamic"] = run_dynamic(views["native_crop"], True, args.out, roi)
            else:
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
