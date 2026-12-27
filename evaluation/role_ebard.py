"""Evaluate frozen role gates on E-BARD's supplied player and referee boxes."""

import argparse
from collections import Counter, defaultdict
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image

from adapters.active_player import cues, decide
from adapters.base_tracker import Observation
from adapters.player_cues import MotionSupport
from evaluation.team_cache import digest
from identification.role_classifier import role_features, score_role
from scripts.team_run import dump


SOURCE = "https://huggingface.co/datasets/GabrieleGiudici/E-BARD-detection"
REVISION = "00563215490c9a9642797b1495ea178535b3f59c"
ROLES = {"2": "player", "3": "referee"}


def read_boxes(archive, name, size, invalid):
    """Convert publisher YOLO normalized center boxes to native-pixel xyxy."""
    w, h = size
    for line in archive.read(name).decode("utf8").splitlines():
        category, x, y, width, height = line.split()
        if category not in ROLES:
            continue
        x, y, width, height = map(float, (x, y, width, height))
        box = ((x-width/2)*w, (y-height/2)*h, (x+width/2)*w, (y+height/2)*h)
        if not np.isfinite(box).all():
            raise ValueError(f"Invalid box in {name}")
        clipped = (max(0., box[0]), max(0., box[1]), min(w, box[2]), min(h, box[3]))
        if clipped[0] >= clipped[2] or clipped[1] >= clipped[3]:
            invalid[ROLES[category]] += 1
            continue
        yield ROLES[category], clipped


def frames_from_archive(archive, games, calibration):
    classes = archive.read("yolo/data.yaml").decode("utf8").splitlines()
    if [line[2:] for line in classes if line.startswith("- ")] != ["basketball", "hoop", "player", "referee"]:
        raise ValueError("Unexpected E-BARD class order")
    frames = {}
    for name in sorted(archive.namelist()):
        path = PurePosixPath(name)
        if path.suffix != ".txt" or path.parent.name != "labels" or path.parts[0] != "yolo":
            continue
        game, index = path.stem.rsplit("_", 1)
        frame = int(index)
        if game not in games or frame in calibration.get(game, ()):
            continue
        if (game, frame) in frames:
            raise ValueError(f"Duplicate annotated image for {game}, frame {frame}")
        frames[game, frame] = path
    return frames


def read_frame(archive, label_path, invalid):
    image_path = label_path.parent.parent / "images" / label_path.with_suffix(".jpg").name
    with Image.open(BytesIO(archive.read(image_path.as_posix()))) as src:
        image = src.convert("RGB")
    return image, list(read_boxes(archive, label_path.as_posix(), image.size, invalid))


def run(path, cohort, policy_path, out):
    cv2.setNumThreads(4)
    out.mkdir(parents=True, exist_ok=False)
    cohort_spec = json.loads(cohort.read_text(encoding="utf8"))
    games = set(cohort_spec["games"])
    calibration = cohort_spec["calibration_frames"]
    saved = json.loads(policy_path.read_text(encoding="utf-8-sig"))
    role_gate = saved["policy"]["role_threshold"]
    assignment = saved["assignment_role_gate"]
    freeze = out / "frozen.json"
    dump(freeze, dict(source=SOURCE, revision=REVISION, archive_sha256=digest(path),
                      cohort_sha256=digest(cohort), policy_sha256=digest(policy_path),
                      games=sorted(games), role_threshold=role_gate,
                      referee_threshold=assignment["threshold"]))
    counts = defaultdict(lambda: defaultdict(Counter))
    invalid = Counter()
    with ZipFile(path) as archive:
        frames = frames_from_archive(archive, games, calibration)
        for (game, frame), label_path in frames.items():
            image, truth = read_frame(archive, label_path, invalid)
            if not truth:
                continue
            people = [Observation(game, frame, 0., "player", box, "manual", temp_track_id=str(i))
                      for i, (_, box) in enumerate(truth)]
            # Sparse source frames have no continuous track histories or court calibration.
            signals = cues(image, image.size, people, 0., MotionSupport())
            rgb = np.asarray(image)
            features = np.stack([role_features(rgb, person.bbox_xyxy, signal)
                                 for person, signal in zip(people, signals, strict=True)])
            base = score_role(saved["role_model"], features) >= role_gate
            referee = score_role(assignment["model"], features) >= assignment["threshold"]
            legacy = [decide(signal)[1] for signal in signals]
            for label, admitted in (("legacy", legacy), ("combined", base), ("referee_gate", base & referee)):
                for (role, _), keep in zip(truth, admitted, strict=True):
                    counts[label][game][f"{role}_{'kept' if keep else 'rejected'}"] += 1
    if {game for game, _ in frames} != games:
        raise ValueError("Detection archive does not cover all frozen cohort games")
    results = {label: dict(total=dict(sum(per_game.values(), Counter())), by_game=dict(per_game))
               for label, per_game in counts.items()}
    dump(out / "results.json", dict(frozen_sha256=digest(freeze), frames=len(frames), results=results,
                                   invalid_boxes_excluded=dict(invalid)))
    for label, result in results.items():
        print(label, result["total"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--cohort", required=True, type=Path, help="frozen.json from evaluation.team_ebard")
    cli.add_argument("--policy", required=True, type=Path, help="Frozen local team and referee policy")
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    run(args.archive, args.cohort, args.policy, args.out)
