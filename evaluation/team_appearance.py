"""Replay native uniform descriptors and prototype methods on frozen detections."""

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

import cv2

from evaluation.team_cache import BASE, SHA256, digest
from evaluation.team_role_improvement import frozen_inputs, scoring
from identification.team_metrics import TEAMS
from scripts.team_run import dump, export, peak_mib, policies, sweep


CONTROL = "candidate"  # Adaptive torso, circular HSV, GMM, fixed role gate.
HARD_SKIN = "region=skin"
SAME_CROP = "region=fixed"


def variants():
    """One factor at a time. The detector, activity gate and temporal vote are shared."""
    for name, policy in policies():
        if name == CONTROL or name.startswith(("region=", "space=", "method=")) or name == "histogram_BC":
            yield name, policy


def evaluate_split(root, cache, split, options):
    specs = {(policy["region"], policy["space"]) for policy in options.values()}
    clips, refs, rows, cost = frozen_inputs(root, cache, split, sorted(specs))
    results, descriptor_states = {}, {}
    for name, policy in options.items():
        start = perf_counter()
        predictions = list(sweep(rows, policy))
        classifier_s = perf_counter() - start
        paired, metrics = scoring(predictions, refs, clips, split)
        valid = {(r["clip_id"], r["frame_id"], r["temp_track_id"]): r["feature"] is not None
                 for r in predictions}
        player_states = {
            (r["clip_id"], r["frame_id"], r["temp_track_id"]):
                valid[r["clip_id"], r["frame_id"], r["temp_track_id"]]
            for r in paired if r["truth"] in TEAMS and r["box"] is not None
        }
        starts = {
            clip: min(t for t, _, calibration in frames.values() if calibration)
            for clip, frames in clips.items()
        }
        first_assignment = {}
        initialized = set()
        for row in predictions:
            clip = row["clip_id"]
            if row["prototypes"] is not None:
                initialized.add(clip)
            if not row["calibration"] and row["team"] in TEAMS:
                first_assignment.setdefault(clip, row["timestamp_s"] - starts[clip])
        results[name] = dict(
            metrics=metrics, invalid_matched_player_descriptors=sum(not v for v in player_states.values()),
            initialized_games=sorted(initialized), first_post_calibration_assignment_s=first_assignment,
            descriptor_s=cost[policy["region"], policy["space"]], classifier_s=classifier_s,
            prediction_rows=len(predictions),
        )
        descriptor_states[name] = player_states
    mask_losses = Counter()
    if HARD_SKIN in options and SAME_CROP in options:
        masked, unmasked = descriptor_states[HARD_SKIN], descriptor_states[SAME_CROP]
        if masked.keys() != unmasked.keys():
            raise ValueError("Mask comparison changed the matched observations")
        for key, valid in masked.items():
            if not valid and unmasked[key]:
                mask_losses[key[0]] += 1
    return dict(results=results, invalid_with_hard_mask_only_by_game=dict(mask_losses),
                peak_process_mib=peak_mib())


def choose(results):
    """Require improvement in aligned correctness without more assigned nonplayers or declines by game."""
    baseline = results[CONTROL]["metrics"]

    def eligible(name):
        m = results[name]["metrics"]
        return (m["aligned_correct"] > baseline["aligned_correct"]
                and m["other_assigned"] <= baseline["other_assigned"]
                and m["correct"] >= baseline["correct"]
                and all(max(m["per_clip"][game]["correct"], m["per_clip"][game]["wrong"])
                        >= max(scores["correct"], scores["wrong"])
                        for game, scores in baseline["per_clip"].items()))

    def rank(name):
        m = results[name]["metrics"]
        return (-m["aligned_correct"], m["other_assigned"], -m["correct"], name)

    return min((name for name in results if eligible(name)), key=rank, default=CONTROL)


def run(root, cache, out):
    cv2.setNumThreads(4)
    out.mkdir(parents=True, exist_ok=False)
    options = dict(variants())
    development = evaluate_split(root, cache, "train", options)
    selected = choose(development["results"])
    frozen_path = out / "frozen.json"
    dump(frozen_path, dict(detector_base=BASE, detector_sha256=SHA256, selected=selected,
                           policies=options, scored_splits=["train", "validation"],
                           selection="Improve aligned correctness without per-game loss or added nonplayers"))
    frozen_hash = digest(frozen_path)
    dump(out / "development.json", development)
    diagnostics = dict.fromkeys((CONTROL, HARD_SKIN, SAME_CROP, selected))
    regression = evaluate_split(root, cache, "validation", {name: options[name] for name in diagnostics})
    dump(out / "regression.json", dict(regression, frozen_sha256=frozen_hash))
    table = []
    for split, report in (("development", development), ("historical_validation", regression)):
        for name, row in report["results"].items():
            m = row["metrics"]
            table.append(dict(split=split, policy=name, correct=m["correct"], aligned_correct=m["aligned_correct"],
                              matched=m["matched"], reference_players=m["players"], assigned=m["assigned"],
                              nonplayers_assigned=m["other_assigned"], precision=m["precision"],
                              coverage=m["coverage"], macro_f1=m["macro_f1"], ece=m["ece"],
                              invalid_descriptors=row["invalid_matched_player_descriptors"],
                              initialized_games=len(row["initialized_games"]),
                              descriptor_s=row["descriptor_s"], classifier_s=row["classifier_s"]))
    export(out / "comparison.csv", table)
    print(f"Frozen selection {selected} ({frozen_hash})")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path("data/games_01"))
    cli.add_argument("--cache", type=Path, default=Path("runs/team_cache_01"))
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    run(args.data, args.cache, args.out)
