"""Fit on the original E-BARD games, calibrate on separate games, and test once."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import cv2
import numpy as np

from adapters.active_player import cues
from adapters.base_tracker import Observation
from adapters.player_cues import MotionSupport
from evaluation.role_ebard import frames_from_archive, read_frame
from evaluation.team_cache import digest
from identification.role_classifier import fit_role, role_features, score_role
from scripts.team_run import dump


MARGIN = .03
CALIBRATION_GAMES = 16


def load_boxes(archive, games, calibration):
    """Return aligned native-box feature rows, player flags, and source games."""
    invalid = Counter()
    features = []
    is_player = []
    game_ids = []
    frames = frames_from_archive(archive, set(games), calibration)
    for (game, frame), path in frames.items():
        image, truth = read_frame(archive, path, invalid)
        people = [Observation(game, frame, 0., "player", box, "manual", temp_track_id=str(i))
                  for i, (_, box) in enumerate(truth)]
        signals = cues(image, image.size, people, 0., MotionSupport())
        rgb = np.asarray(image)
        for (role, box), signal in zip(truth, signals, strict=True):
            features.append(role_features(rgb, box, signal))
            is_player.append(role == "player")
            game_ids.append(game)
    if set(game_ids) != set(games):
        raise ValueError("Some requested games are missing scored player or referee boxes")
    return np.asarray(features), np.asarray(is_player), np.asarray(game_ids), len(frames), dict(invalid)


def split_games(archive, original):
    games = set()
    for name in archive.namelist():
        path = PurePosixPath(name)
        if path.parts[0] == "yolo" and path.parent.name == "labels" and path.suffix == ".txt":
            games.add(path.stem.rsplit("_", 1)[0])
    fresh = sorted(games - set(original), key=lambda game: sha256(f"ebard-role-v2:{game}".encode()).digest())
    if len(original) != 8 or len(fresh) <= CALIBRATION_GAMES:
        raise ValueError("Expected eight original games and a separate calibration and final cohort")
    return dict(development=sorted(original), calibration=fresh[:CALIBRATION_GAMES],
                final=fresh[CALIBRATION_GAMES:])


def baseline_scores(policy, X):
    referee = policy["assignment_role_gate"]
    combined_score = score_role(policy["role_model"], X)
    referee_score = score_role(referee["model"], X)
    keep = ((combined_score >= policy["policy"]["role_threshold"]) &
            (referee_score >= referee["threshold"]))
    return keep, {"combined_threshold": combined_score, "referee_threshold": referee_score}


def score_gate(base, candidate, y, games):
    def counts(mask):
        return dict(player_total=int((mask & y).sum()), referee_total=int((mask & ~y).sum()),
                    baseline_players_kept=int((mask & y & base).sum()),
                    candidate_players_kept=int((mask & y & candidate).sum()),
                    baseline_referees_kept=int((mask & ~y & base).sum()),
                    candidate_referees_kept=int((mask & ~y & candidate).sum()),
                    baseline_players_lost=int((mask & y & base & ~candidate).sum()))
    return dict(total=counts(np.ones(len(y), dtype=bool)),
                per_game={game: counts(games == game) for game in sorted(set(games))})


def fit_variants(X, y, games):
    models, held_out = {}, {}
    for variant in ("geometry", "appearance", "combined"):
        for penalty in (.0005, .002, .01, .03, .10):
            name = f"retrained_{variant}_{penalty:g}"
            models[name] = fit_role(X, y, variant, penalty)
            scores = np.empty(len(y))
            for game in sorted(set(games)):
                fit = games != game
                scores[~fit] = score_role(fit_role(X[fit], y[fit], variant, penalty), X[~fit])
            held_out[name] = scores
    return models, held_out


def select(dev, tune, policy):
    X, y, games, _, _ = dev
    X_cal, y_cal, games_cal, _, _ = tune
    base, dev_scores = baseline_scores(policy, X)
    base_cal, cal_scores = baseline_scores(policy, X_cal)
    if (int((base & y).sum()), int((base & ~y).sum()), len(y)) != (1805, 268, 2273):
        raise ValueError("Original E-BARD gate did not reproduce 1,805 players and 268 referees")
    models, held_out = fit_variants(X, y, games)
    dev_scores.update(held_out)
    cal_scores.update({name: score_role(model, X_cal) for name, model in models.items()})
    results = {}
    for name, scores in dev_scores.items():
        cal = cal_scores[name]
        cutoff = max(0., min(scores[base & y].min(), cal[base_cal & y_cal].min()) - MARGIN)
        results[name] = dict(
            threshold=float(cutoff),
            development=score_gate(base, base & (scores >= cutoff), y, games),
            calibration=score_gate(base_cal, base_cal & (cal >= cutoff), y_cal, games_cal),
        )
    viable = {
        name: row for name, row in results.items()
        if not any(row[s]["total"]["baseline_players_lost"] for s in ("development", "calibration"))
        and row["calibration"]["total"]["candidate_referees_kept"] < row["calibration"]["total"]["baseline_referees_kept"]
    }
    winner = min(viable, key=lambda name: (viable[name]["calibration"]["total"]["candidate_referees_kept"],
                                          viable[name]["development"]["total"]["candidate_referees_kept"],
                                          name), default=None)
    selected = None if winner is None else dict(name=winner, threshold=results[winner]["threshold"],
                                                model=models.get(winner))
    return selected, results


def run(path, cohort, policy_path, out):
    cv2.setNumThreads(4)
    out.mkdir(parents=True, exist_ok=False)
    original = json.loads(cohort.read_text(encoding="utf8"))
    policy = json.loads(policy_path.read_text(encoding="utf-8-sig"))
    with ZipFile(path) as archive:
        games = split_games(archive, original["games"])
        dump(out / "split.json", dict(games=games, incumbent_sha256=digest(policy_path),
                                     archive_sha256=digest(path), safety_margin=MARGIN))
        dev = load_boxes(archive, games["development"], original["calibration_frames"])
        tune = load_boxes(archive, games["calibration"], {})
        selected, trials = select(dev, tune, policy)
        dump(out / "trials.json", trials)
        frozen = out / "frozen.json"
        dump(frozen, dict(split_sha256=digest(out / "split.json"), gate=selected))
        X, y, ids, frames, invalid = load_boxes(archive, games["final"], {})
        base, scores = baseline_scores(policy, X)
        candidate = base.copy()
        if selected is not None:
            score = (score_role(selected["model"], X) if selected["model"] is not None
                     else scores[selected["name"]])
            candidate &= score >= selected["threshold"]
    final = score_gate(base, candidate, y, ids)
    current = final["total"]
    promote = (selected is not None and current["baseline_players_lost"] == 0
               and current["candidate_referees_kept"] < current["baseline_referees_kept"])
    dump(out / "final.json", dict(frozen_sha256=digest(frozen), frames=frames, invalid=invalid,
                                  promote=promote, results=final))
    if promote:
        model = selected["model"]
        if model is None:
            model = (policy["role_model"] if selected["name"] == "combined_threshold"
                     else policy["assignment_role_gate"]["model"])
        dump(out / "guarded_policy.json",
             dict(policy, referee_guard=dict(model=model, threshold=selected["threshold"])))
    print(None if selected is None else (selected["name"], selected["threshold"]), current, promote)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--cohort", required=True, type=Path)
    cli.add_argument("--policy", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    run(args.archive, args.cohort, args.policy, args.out)
