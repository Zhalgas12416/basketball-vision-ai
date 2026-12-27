"""Run a frozen, crop-only team attribution pilot on E-BARD."""

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image

from evaluation.team_appearance import CONTROL, HARD_SKIN, SAME_CROP, variants
from evaluation.team_cache import digest
from identification.team_metrics import evaluate
from identification.uniform_features import extract, swatch
from scripts.team_run import dump, sweep


SOURCE = "https://huggingface.co/datasets/GabrieleGiudici/E-BARD-TeamAttribution"
REVISION = "6e1436694da204da7afdb26e6b9fa591c8efba65"


def manifest(archive):
    """Join the publisher's row splits by filename, then group by source game."""
    games = defaultdict(lambda: defaultdict(list))
    labels = {}
    for split in ("train", "valid", "test"):
        rows = archive.read(f"{split}_labels.csv").decode("utf-8-sig").splitlines()
        for r in csv.DictReader(rows):
            path = PurePosixPath(r["image_path"])
            game, frame, _ = path.stem.rsplit("_", 2)
            name = path.as_posix()
            if name in labels:
                raise ValueError(f"Repeated crop across publisher splits: {name}")
            labels[name] = r["label"]
            games[game][int(frame)].append(name)
    return games, labels


def run(path, out):
    cv2.setNumThreads(4)
    out.mkdir(parents=True, exist_ok=False)
    options = {
        name: dict(policy, gate=False, temporal="raw")
        for name, policy in variants()
        if name in (CONTROL, HARD_SKIN, SAME_CROP, "space=dominant")
    }
    specs = {(p["region"], p["space"]) for p in options.values()}
    with ZipFile(path) as archive:
        games, labels = manifest(archive)
        eligible = [g for g, frames in games.items() if len(frames) >= 3]
        cohort = sorted(eligible, key=lambda game: sha256(f"ebard-pilot-v1:{game}".encode()).digest())[:8]
        if len(cohort) != 8:
            raise ValueError("Expected at least eight games with three or more annotated frames")
        calibration = {game: sorted(games[game])[:2] for game in cohort}
        frozen = out / "frozen.json"
        dump(frozen, dict(source=SOURCE, revision=REVISION, archive_sha256=digest(path), games=cohort,
                          calibration_frames=calibration, policies=options, purpose="external crop-only pilot"))
        rows = []
        for game in cohort:
            for index, (frame, names) in enumerate(sorted(games[game].items())):
                for name in sorted(names):
                    with Image.open(BytesIO(archive.read(name))) as image:
                        rgb = np.asarray(image.convert("RGB"))
                    h, w = rgb.shape[:2]
                    bbox = (0, 0, w, h)
                    features = {(region, space): extract(rgb, bbox, region=region, space=space)
                                for region, space in specs}
                    # The archive provides order, not presentation times or track IDs.
                    rows.append(dict(clip_id=game, frame_id=frame, timestamp_s=index, temp_track_id=name,
                                     box=bbox, rgb=swatch(rgb, bbox), vectors=features, active=True,
                                     active_score=1., active_reason="provided_player_crop",
                                     calibration=frame in calibration[game]))
        predictions = {name: list(sweep(rows, policy)) for name, policy in options.items()}
        # Join reference colors only after every policy has made its predictions.
        teams = {}
        for game in cohort:
            colors = json.loads(archive.read(f"colors/{game}_color.json"))
            if len(colors) != 2 or len(set(colors.values())) != 2:
                raise ValueError(f"Expected two distinct team colors for {game}")
            teams[game] = {colors["1"]: "A", colors["2"]: "B"}
    results = {}
    for name, predicted in predictions.items():
        paired = []
        excluded = 0
        for row in predicted:
            if row["calibration"]:
                continue
            truth = teams[row["clip_id"]].get(labels[row["temp_track_id"]])
            if truth is None:
                excluded += 1
                continue
            paired.append(dict(clip_id=row["clip_id"], truth=truth, team=row["team"], p_a=row["p_a"],
                               descriptor_valid=row["feature"] is not None))
        summary = evaluate(paired)
        for field in ("track", "physical", "switches", "subject_bootstrap"):
            del summary[field]
        summary["aligned_correct"] = sum(max(m["correct"], m["wrong"]) for m in summary["per_clip"].values())
        results[name] = dict(
            metrics=summary, excluded_unmapped_colors=excluded,
            invalid_descriptors=sum(not r["descriptor_valid"] for r in paired),
            initialized_games=len({r["clip_id"] for r in predicted if r["prototypes"] is not None}),
        )
    dump(out / "results.json", dict(frozen_sha256=digest(frozen), results=results,
                                   timing="Frame order only. No tracking or timing metrics are applicable."))
    for name, result in results.items():
        m = result["metrics"]
        print(name, m["aligned_correct"], m["labelled"], result["invalid_descriptors"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    run(args.archive, args.out)
