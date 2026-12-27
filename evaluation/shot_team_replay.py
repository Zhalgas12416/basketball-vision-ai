"""Replay team classification on SHOT with paired tracking and calibration controls."""

import argparse
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from adapters.active_player import cues
from adapters.player_cues import MotionSupport
from adapters.yolox import SHA256
from configs.team_classification import CANDIDATE
from evaluation.continuous_detector_replay import POLICIES, STRONG, references, tracked_frames
from evaluation.role_detector_replay import read_json
from evaluation.team_cache import digest
from evaluation.team_statistics import match
from identification.foreground_features import extract
from identification.robust_team_prototypes import discover
from identification.role_classifier import role_features, score_role
from identification.role_forest import forest_score, load_forest
from identification.role_texture import texture_features
from identification.team_calibration import classify_with_calibration_retry
from identification.team_policy import abstain_team_assignments
from identification.team_prototypes import classify
from identification.uniform_features import swatch
from scripts.team_run import dump


TEAMS = ("A", "B")
SPEC = ("adaptive", "hsv")
SETTINGS = dict(CANDIDATE, method="supported_pair", discover_fn=discover)


def features(video, cached, anchors, mode, cfg, forest):
    rows, old, texture = [], [], []
    motion = MotionSupport()
    for frame, people in tracked_frames(video, cached, mode):
        signals = cues(frame.image, frame.image.size, people, frame.timestamp_s, motion)
        rgb = np.asarray(frame.image)
        for person, signal in zip(people, signals, strict=True):
            box = person.bbox_xyxy
            row = dict(clip_id="clip", frame_id=frame.frame_id, timestamp_s=frame.timestamp_s,
                       temp_track_id=person.temp_track_id, box=box, rgb=swatch(rgb, box),
                       calibration=frame.frame_id in anchors and person.confidence >= STRONG,
                       vectors={SPEC: extract(rgb, box, variant="core_shorts")})
            rows.append(row)
            old.append(role_features(rgb, box, signal))
            texture.append(texture_features(rgb, box))
    x, texture = np.asarray(old), np.asarray(texture)
    active_scores = score_role(cfg["role_model"], x)
    for row, active in zip(rows, active_scores, strict=True):
        row.update(active=bool(active >= cfg["policy"]["role_threshold"]), active_score=float(active),
                   active_reason="role_probability")
    assignment = score_role(cfg["assignment_role_gate"]["model"], x)
    guard = forest_score(forest, np.c_[x, texture])
    return rows, assignment, guard


def predictions(inputs, cfg, frozen=None, *, retry=False):
    rows, assignment, guard = inputs
    settings = SETTINGS if frozen is None else dict(SETTINGS, discover_fn=lambda *_: frozen)
    classify_clip = classify_with_calibration_retry if retry else classify
    grouped = classify_clip(rows, **settings)
    grouped = abstain_team_assignments(rows, grouped, assignment, cfg["assignment_role_gate"]["threshold"])
    return abstain_team_assignments(rows, grouped, guard, cfg["detector_referee_guard"]["threshold"],
                                    score_field="referee_guard_score", reason="referee_guard_abstention")


def evaluate(predicted, refs):
    hypotheses = {}
    for row in predicted:
        hypotheses.setdefault(row["frame_id"], []).append(row)
    result = {}
    for frame, labels in sorted(refs.items()):
        for label, proposal, _ in match(labels, hypotheses.get(frame, [])):
            if label is not None:
                subject = int(label["subject"])
                team = "A" if subject <= 5 else "B"
                result[frame, subject] = dict(reference=team, prediction=proposal["team"] if proposal else "MISSING",
                                              box=proposal["box"] if proposal else None,
                                              reason=proposal["reason"] if proposal else None,
                                              reference_box=label["box"])
    return result


def stats(rows, flip):
    result = Counter(annotations=len(rows))
    for row in rows.values():
        team = row["prediction"]
        result["matched"] += team != "MISSING"
        result["assigned"] += team in TEAMS
        result["correct"] += is_correct(row, flip)
    return result


def is_correct(row, flip):
    ref = row["reference"]
    if flip:
        ref = "B" if ref == "A" else "A"
    return row["prediction"] == ref


def asset(clip):
    video, = clip.glob("*.mp4")
    cache = clip / "proposals.json"
    manifest = read_json(clip / "verified-final" / "verified.json")
    verified = clip / "verified-final" / "references.csv"
    cached = read_json(cache)
    if (digest(video) != manifest["video_sha256"] or
            manifest["video_sha256"] != cached["video_sha256"] or cached["detector_sha256"] != SHA256 or
            digest(verified) != manifest["references_sha256"] or
            manifest["frames"] != cached["last"] - cached["first"] + 1):
        raise ValueError("SHOT frame cache and independently verified references differ")
    refs = references(verified, cached["first"], cached["last"])
    anchors = sorted(refs)[:2]
    if len(refs) < 3:
        raise ValueError("Need at least three labeled keyframes")
    for frame in anchors:
        del refs[frame]
    return video, cached, anchors, refs


def with_unchanged_originals(original, supplemental):
    keys = {(r["frame_id"], tuple(r["box"])) for r in original}
    return original + [r for r in supplemental if (r["frame_id"], tuple(r["box"])) not in keys]


def run(public, policy_path, out):
    cv2.setNumThreads(4)
    plan = read_json(public / "frozen.json")
    cfg = read_json(policy_path)
    if (cfg["policy"]["feature"], cfg["policy"]["method"], cfg["policy"]["gate"]) != ("core_shorts", "supported_pair", "role"):
        raise ValueError("Expected the frozen role-gated supported-pair policy")
    if cfg["policy"].get("retry_calibration") or "detector_referee_guard" not in cfg:
        raise ValueError("Expected the detector referee guard without calibration retry")
    forest = load_forest(cfg["detector_referee_guard"]["forest"])
    summaries, changed, timing = {}, {}, {}
    paths = [public / Path(item).name for item in plan["clips"]]
    clip_inputs = {p.name: dict(
        proposals_sha256=digest(p / "proposals.json"),
        verified_labels_sha256=digest(p / "verified-final" / "verified.json"),
        references_sha256=digest(p / "verified-final" / "references.csv"),
    ) for p in paths}
    out.mkdir(parents=True, exist_ok=False)
    dump(out / "frozen.json", dict(cohort_sha256=digest(public / "frozen.json"), policy_sha256=digest(policy_path),
                                  calibration="first two annotated frames, strong proposals only",
                                  scored_conditions=["full", "continue_weak", "start_weak"],
                                  feature=cfg["policy"]["feature"], clip_inputs=clip_inputs,
                                  calibration_retry="unchanged opt-in retry on original full-frame proposals",
                                  protected_diagnostic="Use original decisions and append weak continuations",
                                  combined_diagnostic="Retry a failed original fit; otherwise append weak continuations"))
    for item in plan["clips"]:
        game = Path(item).name
        video, cached, anchors, refs = asset(public / game)
        candidate_inputs = {mode: features(video, cached, anchors, mode, cfg, forest) for mode in POLICIES}
        before = predictions(candidate_inputs["full"], cfg)
        base = evaluate(before, refs)
        fixed_fit = discover([r for r in candidate_inputs["full"][0] if r["calibration"] and r["active"]], SPEC)
        flip = stats(base, True)["correct"] > stats(base, False)["correct"]
        summaries[game] = {}
        changed[game] = {}
        retry = predictions(candidate_inputs["full"], cfg, retry=True)
        identity = ("frame_id", "timestamp_s", "temp_track_id", "box", "calibration")
        decision = ("team", "confidence", "p_a", "reason", "prototypes", "evidence", "version")
        for original, amended in zip(before, retry, strict=True):
            if any(original[k] != amended[k] for k in identity):
                raise ValueError("Retry changed an original track observation")
            if fixed_fit[0] is not None or amended["prototypes"] is None:
                if any(original[k] != amended[k] for k in decision):
                    raise ValueError("Retry altered an initialized game or rewrote earlier decisions")
        timing[game] = dict(
            final_anchor=anchors[-1],
            original_first_assignment=next((r["frame_id"] for r in before if r["team"] in TEAMS), None),
            retry_first_assignment=next((r["frame_id"] for r in retry if r["team"] in TEAMS), None),
            retry_first_assignment_s=next((r["timestamp_s"] for r in retry if r["team"] in TEAMS), None),
        )
        conditions = [(mode, fit) for mode in POLICIES for fit in ("refit", "frozen_full")]
        conditions.extend((("continue_weak", "unchanged_originals"), ("full", "retry"),
                           ("continue_weak", "protected_or_retry")))
        for mode, fit in conditions:
            if fit == "retry" or (fit == "protected_or_retry" and fixed_fit[0] is None):
                selected = retry
            else:
                locked = fixed_fit if fit != "refit" else None
                selected = predictions(candidate_inputs[mode], cfg, locked)
                if fit in ("unchanged_originals", "protected_or_retry"):
                    selected = with_unchanged_originals(before, selected)
            paired = evaluate(selected, refs)
            if set(base) != set(paired) or any(base[key]["reference_box"] != paired[key]["reference_box"] for key in base):
                raise ValueError("Comparison changed the independently labeled observations")
            key = f"{mode}_{fit}"
            if mode == "full" and (fit != "retry" or fixed_fit[0] is not None) and paired != base:
                raise ValueError("Fixed original prototypes did not reproduce the full detector policy")
            report = dict(stats(paired, flip), own_aligned=max(stats(paired, True)["correct"], stats(paired, False)["correct"]),
                          initialized=any(r["prototypes"] is not None for r in selected))
            report["correct_lost"] = sum(is_correct(row, flip) and not is_correct(paired[k], flip) for k, row in base.items())
            report["correct_gained"] = sum(not is_correct(row, flip) and is_correct(paired[k], flip) for k, row in base.items())
            summaries[game][key] = report
            changed[game][key] = [dict(frame=frame, subject=subject, before=row, candidate=paired[frame, subject])
                                  for (frame, subject), row in sorted(base.items()) if row != paired[frame, subject]]
    totals = {key: dict(sum((Counter(game[key]) for game in summaries.values()), Counter()))
              for key in next(iter(summaries.values()))}
    dump(out / "results.json", dict(frozen_sha256=digest(out / "frozen.json"), total=totals, per_clip=summaries, initialization=timing))
    dump(out / "changed_rows.json", changed)
    print(totals, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("cohort", "policy", "out"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    run(args.cohort, args.policy, args.out)
