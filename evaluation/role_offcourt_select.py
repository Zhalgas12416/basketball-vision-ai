"""Choose a post-assignment off-court veto using development games only."""

from collections import Counter, defaultdict
import json
import argparse
from pathlib import Path

import cv2
import numpy as np
from evaluation.team_role_improvement import inputs, cross_role, scoring
from evaluation.team_statistics import match
from evaluation.role_detector_replay import fit_forest, fit_linear, serialize_forest, sigmoid
from identification.role_forest import forest_score
from identification.role_classifier import GEOMETRY_DIM, features_for_rows
from identification.team_policy import abstain_team_assignments, predict_rows
from evaluation.team_cache import digest
from scripts.team_run import dump


def select(root, cache, policy, out):
    cv2.setNumThreads(1)
    clips, refs, rows, x, y, _ = inputs(root, cache, "train")
    _, texture = features_for_rows(rows, clips, include_texture=True)
    games = np.asarray([r["clip_id"] for r in rows])
    by_frame = defaultdict(list)
    for i, r in enumerate(rows):
        by_frame[r["clip_id"], r["frame_id"]].append(dict(r, index=i))
    roles = np.full(len(x), "unmatched", dtype=object)
    for frame, detections in by_frame.items():
        for a, b, _ in match(refs[frame], detections):
            if a and b:
                roles[b["index"]] = a["role"]
    positive = y == 1
    negative = y == 0
    folds = sorted(clips)
    scores = {}
    for name, variant in (("combined", "combined"), ("referee", "combined")):
        train_y = y if name == "combined" else np.where(negative & (roles != "referee"), -1, y)
        scores[name], _ = cross_role(rows, x, train_y, variant, .03)
    cfg = json.loads(policy.read_text(encoding="utf-8-sig"))
    p = predict_rows(rows, cfg["policy"], scores["combined"])
    p = abstain_team_assignments(rows, p, scores["referee"], cfg["assignment_role_gate"]["threshold"])
    paired, summary = scoring(p, refs, clips, "train")
    by_id = {(r["clip_id"],r["frame_id"],r["temp_track_id"]): i for i,r in enumerate(rows)}
    accept = np.zeros(len(rows), dtype=bool)
    target = np.zeros(len(rows), dtype=bool)
    for r in paired:
        if r["team"] in ("A","B") and r["temp_track_id"] is not None:
            i = by_id[r["clip_id"],r["frame_id"],r["temp_track_id"]]
            accept[i] = True
            if r["truth"] == "NONPLAYER" and r["role"] not in ("unknown", "referee"):
                target[i] = True
    protect = accept & positive
    if not target.any() or not protect.any():
        raise ValueError("Development games need accepted players and off-court nonplayers")
    trials = []
    specs = {}
    for population, eligible in {
        "offcourt": positive | (negative & (roles != "referee") & (roles != "unknown")),
        "bench_spectator": positive | (negative & np.isin(roles,("bench","spectator"))),
        "all_known": positive | (negative & (roles != "unknown")),
    }.items():
        for group, features in {"geometry":x[:, :GEOMETRY_DIM], "combined":x, "combined_texture":np.c_[x,texture]}.items():
            for model, options in (("logit",(.01,.03,.1)),("forest",(3,6))):
                for param in options:
                    full_scores = np.empty(len(x))
                    def fit(mask):
                        if model=="logit":
                            return fit_linear(features[mask],positive[mask],param)
                        return fit_forest(features[mask],positive[mask],param)
                    def score(m,f):
                        if model=="forest":
                            return forest_score(m,f)
                        weights=np.asarray(m["weights"])
                        return sigmoid((f-m["mean"])/m["scale"]@weights[1:]+weights[0])
                    for game in folds:
                        same=games==game
                        full_scores[same]=score(fit(eligible & ~same),features[same])
                    name=f"{population}_{group}_{model}_{param:g}"
                    for margin in (.05,.03,.02,0.):
                        cutoff=float(max(0.,full_scores[protect].min()-margin))
                        drop=accept & (full_scores<cutoff)
                        row=dict(name=name,margin=margin,cutoff=cutoff,player_lost=int((drop & protect).sum()),
                                 nonplayers_removed=int((drop & negative).sum()),offcourt_removed=int((drop & target).sum()),
                                 roles=dict(Counter(roles[drop & negative])),
                                 per_game={g:dict(player_lost=int((drop & protect & (games==g)).sum()),
                                                  offcourt_removed=int((drop & target & (games==g)).sum()),
                                                  nonplayers_removed=int((drop & negative & (games==g)).sum())) for g in folds})
                        trials.append(row)
                    full=fit(eligible)
                    specs[name]=dict(algorithm=model,matrix=group,model=serialize_forest(full) if model=="forest" else full)
    trials.sort(key=lambda r:(-r["offcourt_removed"],-r["nonplayers_removed"],r["name"]))
    winner=next((r for r in trials if r["margin"]==.03 and r["offcourt_removed"]>0 and r["player_lost"]==0), None)
    out.mkdir(exist_ok=False,parents=True)
    dump(out/"development.json",dict(control=summary,matched_role_support=dict(Counter(roles[y>=0])),accepted_offcourt=int(target.sum()),protected_players=int(protect.sum()),trials=trials))
    dump(out/"frozen.json",dict(winner=winner, spec=specs[winner["name"]] if winner else None,
                                  fitting_policy_sha256=digest(policy), development_games=folds,
                                  train_manifest_sha256=digest(root / "train_frames.csv"),
                                  train_label_sha256={f"pair{i}.csv": digest(root / "annotations" / f"pair{i}.csv")
                                                      for i in range(2, 5)}))
    print(dict(protected_players=int(protect.sum()), accepted_offcourt=int(target.sum()),winner=winner))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/games_01"))
    parser.add_argument("--cache", type=Path, default=Path("runs/team_cache_01"))
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    select(args.data, args.cache, args.policy, args.out)
