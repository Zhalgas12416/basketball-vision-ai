"""Offline second pass over an existing dynamic SAM stills benchmark. No model loads."""

import argparse
import csv
from functools import lru_cache
from io import StringIO
import json
from pathlib import Path
from time import perf_counter

from PIL import Image

from adapters.ball_evaluation import evaluate_ball
from adapters.ball_recovery import recover_ball
from adapters.base_tracker import Observation
from adapters.track_cache import read_tracks, write_tracks
from scripts.benchmark_stills import CACHED, FULL, LABELS, STILLS, save_dynamic_review, score


def load_run(folder):
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    if (summary["status"] != "finished" or summary["clip_id"] != "court_02"
            or tuple(summary["source_size"]) != FULL[2:] or summary["stride"] != 12
            or tuple(summary["sam"]["dynamic"]["available_region"]) != CACHED):
        raise ValueError("Expected a finished court_02 dynamic SAM run")
    rows = list(read_tracks(folder / "dynamic_sam.parquet"))
    with (folder / "dynamic_sam.csv").open(encoding="utf-8", newline="") as file:
        trace = list(csv.DictReader(file))
    windows = {}
    for index, row, entry in zip(range(416, 1016, 12), rows, trace, strict=True):
        if (row.clip_id != "court_02" or index != row.frame_id or index != int(entry["frame_id"])
                or row.timestamp_s != float(entry["timestamp_s"]) or row.source != entry["source"]):
            raise ValueError("Mismatched crop trace and track cache")
        l, t, r, b = (int(entry[k]) for k in ("left", "top", "right", "bottom"))
        if not (CACHED[0] <= l < r <= CACHED[2] and CACHED[1] <= t < b <= CACHED[3]
                and r-l == b-t == 640):
            raise ValueError("Crop outside native still or wrong size")
        windows[index] = (l, t, r, b)

    @lru_cache(maxsize=24)
    def image_crop(index):
        window = windows[index]
        local = tuple(x-offset for x, offset in zip(window, CACHED[:2]*2))
        with Image.open(STILLS / f"f{index}.png") as image:
            if image.size != (CACHED[2]-CACHED[0], CACHED[3]-CACHED[1]):
                raise ValueError("Unexpected native still dimensions")
            return image.crop(local).convert("RGB"), window[:2]

    return rows, trace, lambda row: image_crop(row.frame_id)


def mask_check(rows, read_crop):
    """Withhold one original measurement per trial. The online crop trace stays fixed."""
    predictions = []
    for i, row in enumerate(rows):
        if row.bbox_xyxy is None:
            continue
        masked = rows.copy()
        masked[i] = Observation(row.clip_id, row.frame_id, row.timestamp_s, "basketball", None, "missing")
        revised, _ = recover_ball(masked, read_crop)
        predictions.append(revised[i])
    ids = {r.frame_id for r in predictions}
    subset = StringIO()
    with LABELS.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        writer = csv.DictWriter(subset, fieldnames=reader.fieldnames)
        writer.writeheader()
        labelled = [r for r in reader if int(r["frame_id"]) in ids]
        writer.writerows(labelled)
    subset.seek(0)
    return evaluate_ball(predictions, subset) if labelled else None


def run(folder, out, check=False):
    if out.exists():
        raise ValueError("Choose a new output directory to preserve the baseline")
    rows, trace, read_crop = load_run(folder)
    start = perf_counter()
    revised, decisions = recover_ball(rows, read_crop)
    seconds = perf_counter() - start
    recovered = [r.frame_id for old, r in zip(rows, revised) if old.source == "missing"
                 and r.bbox_xyxy is not None]
    summary = dict(baseline=folder.name, frames=len(rows), recovery_seconds=seconds,
                   recovered_frame_ids=recovered, before=score(rows), after=score(revised))
    if check:
        summary["masked_originals"] = mask_check(rows, read_crop)
    out.mkdir(parents=True)
    write_tracks(out / "recovered.parquet", revised)
    with (out / "recovered.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[*trace[0], "recovery"])
        writer.writeheader()
        for entry, row in zip(trace, revised):
            reason = decisions[row.frame_id]["reason"] if row.frame_id in recovered else ""
            writer.writerow(dict(entry, source=row.source, recovery=reason))
    save_dynamic_review(out, "recovered", revised)
    for name, data in (("decisions", decisions), ("summary", summary)):
        (out / f"{name}.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n",
                                          encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mask-check", action="store_true", help="Test on hidden original detections")
    args = parser.parse_args()
    print(json.dumps(run(args.folder, args.out, args.mask_check), indent=2))
