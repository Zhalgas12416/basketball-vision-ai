"""Compare opt-in role gates using development games before regression replay."""

from collections import Counter, defaultdict
from functools import partial
from pathlib import Path
from time import perf_counter
import argparse
import csv
from hashlib import sha256
import json

import cv2
import numpy as np

from configs.team_classification import CANDIDATE
from evaluation.team_role_improvement import cross_role, inputs, scoring
from evaluation.team_statistics import match
from identification.robust_team_prototypes import discover
from identification.role_classifier import score_role
from identification.team_policy import abstain_team_assignments, predict_rows
from identification.team_prototypes import classify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/games_01"))
    parser.add_argument("--cache", type=Path, default=Path("runs/team_cache_01"))
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    root, cache = args.data, args.cache
    cv2.setNumThreads(4)
    baseline_policy = dict(feature="core_shorts", method="supported_pair",
                           gate="role", role_threshold=.25)
    adaptive_policy = dict(feature="adaptive", method="gmm", gate="legacy",
                           role_threshold=.25)
    specs = [{"name": "opt_in"}, {"name": "adaptive"}]
    for cutoff in (.26, .27, .28, .29, .30, .35, .40, .45, .50, .55, .60, .65):
        for name in ("joint", "calibration", "assignment", "both_role_veto", "either_role_veto", "geometry_veto",
                     "referee_veto", "offcourt_veto", "either_subtype_veto"):
            specs.append({"name": name, "cutoff": cutoff})
    specs.append({"name": "weighted_calibration"})

    def gates(rows, scores, spec):
        name = spec["name"]
        if name == "adaptive":
            return predict_rows(rows, adaptive_policy)
        if name in {"opt_in", "joint"}:
            p = dict(baseline_policy, role_threshold=spec.get("cutoff", .25))
            return predict_rows(rows, p, scores["combined"])
        if name == "weighted_calibration":
            return predict_rows(rows, dict(baseline_policy, method="supported_pair_weighted"),
                                scores["combined"])

        cutoff = spec["cutoff"]
        if name == "calibration":
            def filtered_fit(calibration, vectors, method, aggregation):
                eligible = [r for r in calibration if r["active_score"] >= cutoff]
                return discover(eligible, vectors, method, aggregation)

            groups = {}
            for row, role in zip(rows, scores["combined"]):
                local_row = dict(row, vectors={("adaptive", "hsv"): row["vectors"]["core_shorts", "hsv"]},
                                 active=bool(role >= .25), active_score=float(role),
                                 active_reason="role_probability")
                groups.setdefault(row["clip_id"], []).append(local_row)
            settings = dict(CANDIDATE, method="supported_pair", discover_fn=filtered_fit)
            return [r for group in groups.values() for r in classify(group, **settings)]

        pred = predict_rows(rows, baseline_policy, scores["combined"])
        # Abstain after the frozen colour fit and team history. Role models never
        # consume the team assignment, jersey result, or reference labels.
        if name == "both_role_veto":
            veto_score = np.maximum(scores["combined"], scores["appearance"])
        elif name == "either_role_veto":
            veto_score = np.minimum(scores["combined"], scores["appearance"])
        elif name == "geometry_veto":
            veto_score = scores["geometry"]
        elif name == "referee_veto":
            veto_score = scores["referee"]
        elif name == "offcourt_veto":
            veto_score = scores["offcourt"]
        elif name == "either_subtype_veto":
            veto_score = np.minimum(scores["referee"], scores["offcourt"])
        else:
            veto_score = scores["combined"]
        return abstain_team_assignments(rows, pred, veto_score, cutoff)

    def evaluate(rows, scores, refs, clips, split, spec):
        start = perf_counter()
        pred = gates(rows, scores, spec)
        elapsed = perf_counter() - start
        assert [(r["clip_id"], r["frame_id"], r["temp_track_id"], r["box"]) for r in pred] == [
            (r["clip_id"], r["frame_id"], r["temp_track_id"], r["box"]) for r in rows]
        paired, m = scoring(pred, refs, clips, split)
        if spec["name"] == "calibration":
            # The shared scorer counts the generic active flag. This ablation
            # uses a different cutoff for actual prototype fit inputs.
            keys = defaultdict(list)
            for r in pred:
                if r["calibration"] and r["active"] and r["feature"] is not None and r["active_score"] >= spec["cutoff"]:
                    keys[r["clip_id"], r["frame_id"]].append(r)
            m["fit_input_roles"] = dict(Counter(
                a["truth"] if a else "unmatched"
                for key, boxes in keys.items() for a, b, _ in match(refs[key], boxes) if b))
        record = {key: m[key] for key in (
            "correct", "aligned_correct", "assigned", "matched", "players", "other_assigned",
            "referee_assigned", "referee_matched", "fit_input_roles", "precision")}
        record["game_aligned"] = {game: max(item["correct"], item["wrong"])
                                  for game, item in m["per_clip"].items()}
        record["game_fixed"] = {game: item["correct"] for game, item in m["per_clip"].items()}
        record["nonplayer_roles"] = dict(Counter(
            r["role"] for r in paired if r["truth"] == "NONPLAYER" and r["team"] in ("A", "B")))
        record["role_false_reject"] = sum(r["active"] is False for r in paired if r["truth"] in ("A", "B"))
        record["replay_ms"] = round(elapsed * 1000, 2)
        return dict(spec=spec, **record), paired

    def save(name, obj):
        (out / name).write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf8")

    pair_fields = ("clip_id", "frame_id", "temp_track_id", "truth", "role", "reference_box", "box")
    opposite = {"A": "B", "B": "A"}

    def paired_changes(original, candidate):
        counts = defaultdict(Counter)
        for row in original:
            if row["truth"] in opposite and row["team"] in opposite:
                counts[row["clip_id"]][row["truth"] == row["team"]] += 1
        flipped = {game for game, count in counts.items() if count[False] > count[True]}
        changes, losses = [], Counter()
        for before, after in zip(original, candidate, strict=True):
            if any(before[key] != after[key] for key in pair_fields):
                raise ValueError("Paired observations differ")
            if before["team"] == after["team"]:
                continue
            game, truth = before["clip_id"], before["truth"]
            aligned = opposite[truth] if truth in opposite and game in flipped else truth
            lost = truth in opposite and before["team"] in (truth, aligned)
            if lost:
                losses[game] += 1
            changes.append(dict({key: before[key] for key in pair_fields},
                                before=before["team"], after=after["team"],
                                lost_correct=lost))
        return changes, dict(losses)

    def save_transitions(name, changes):
        with (out / name).open("w", newline="", encoding="utf8") as stream:
            writer = csv.DictWriter(stream, (*pair_fields, "before", "after", "lost_correct"))
            writer.writeheader()
            writer.writerows(changes)

    clips, refs, rows, X, y, timings = inputs(root, cache, "train")
    train_scores, models = {}, {}
    for variant in ("combined", "appearance", "geometry"):
        train_scores[variant], models[variant] = cross_role(rows, X, y, variant, .03)
    # Split the catch-all negative label. Officials share court geometry with
    # players, while bench/staff/spectator differences can use geometry.
    by_frame = defaultdict(list)
    for i, r in enumerate(rows):
        by_frame[r["clip_id"], r["frame_id"]].append(dict(r, index=i))
    referee = np.zeros(len(rows), dtype=bool)
    for key, boxes in by_frame.items():
        for a, b, _ in match(refs[key], boxes):
            if a and b and a["truth"] == "NONPLAYER" and a["role"] == "referee":
                referee[b["index"]] = True
    for name, include in (("referee", referee), ("offcourt", ~referee)):
        labels = np.where((y == 0) & ~include, -1, y)
        train_scores[name], models[name] = cross_role(rows, X, labels, "combined", .03)
    score_train = partial(evaluate, rows, train_scores, refs, clips, "train")
    reference, paired_development = score_train(specs[0])
    reference["lost_correct_by_game"] = {}
    development = [reference]
    for spec in specs[1:]:
        result, paired = score_train(spec)
        _, losses = paired_changes(paired_development, paired)
        development.append(dict(result, lost_correct_by_game=losses))
    candidates = [item for item in development[2:] if
                  not item["lost_correct_by_game"] and
                  item["correct"] >= reference["correct"] and
                  item["aligned_correct"] >= reference["aligned_correct"] and
                  all(item["game_aligned"].get(game, 0) >= n
                      for game, n in reference["game_aligned"].items()) and
                  item["other_assigned"] < reference["other_assigned"]]
    # One primary choice. Prefer fewer false assignments, then more correct
    # player assignments, then the simpler/less restrictive gate.
    def rank(r):
        return (r["other_assigned"], -r["aligned_correct"], -r["correct"], specs.index(r["spec"]))

    winner = min(candidates, key=rank) if candidates else reference
    representatives = []
    for name in dict.fromkeys(s["name"] for s in specs[2:]):
        possible = [r for r in development if r["spec"]["name"] == name]
        admissible = [r for r in possible if r in candidates]
        if admissible:
            representatives.append(min(admissible, key=rank)["spec"])
        else:
            nearest = min(possible, key=lambda r: (
                sum(max(0, n-r["game_aligned"].get(g, 0)) for g,n in reference["game_aligned"].items()),
                max(0, reference["correct"]-r["correct"]), *rank(r)))
            representatives.append(nearest["spec"])
    frozen = {"winner": winner["spec"], "diagnostic_representatives": representatives,
              "selection": "Fewest known nonplayer assignments with every originally correct row retained"}
    save("development.json", {"results": development, "timings": timings})
    save("frozen.json", frozen)
    frozen_path = out / "frozen.json"
    frozen_hash = sha256(frozen_path.read_bytes()).hexdigest()
    selected_dev, selected_development = score_train(winner["spec"])
    changes, losses = paired_changes(paired_development, selected_development)
    assert not losses and selected_dev["other_assigned"] == winner["other_assigned"]
    save_transitions("development_transitions.csv", changes)
    if winner["spec"]["name"] == "referee_veto":
        save("referee_policy.json", {"policy": baseline_policy, "role_model": models["combined"],
             "assignment_role_gate": {"model": models["referee"], "threshold": winner["spec"]["cutoff"]},
             "criterion": frozen["selection"]})
    print("Frozen", frozen_hash, json.dumps(frozen), flush=True)

    clips, refs, rows, X, _, timings = inputs(root, cache, "validation")
    val_scores = {v: score_role(model, X) for v, model in models.items()}
    score_val = partial(evaluate, rows, val_scores, refs, clips, "validation")
    baseline, paired_baseline = score_val(specs[0])
    selected, paired_selected = score_val(json.loads(frozen_path.read_text(encoding="utf8"))["winner"])
    diagnostics = [score_val(spec)[0] for spec in [specs[1], *representatives]]
    transitions, losses = paired_changes(paired_baseline, paired_selected)
    save_transitions("validation_transitions.csv", transitions)
    assert sha256(frozen_path.read_bytes()).hexdigest() == frozen_hash
    save("validation.json", dict(baseline=baseline, winner=selected, lost_correct_by_game=losses,
                                 frozen_sha256=frozen_hash,
                                 diagnostics=diagnostics, timings=timings))
    for row in (reference, winner, baseline, selected, *diagnostics):
        print(row["spec"], row["correct"], row["aligned_correct"], row["other_assigned"], flush=True)


if __name__ == "__main__":
    main()
