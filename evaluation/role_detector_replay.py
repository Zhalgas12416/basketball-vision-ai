"""Compare role policies on the same YOLOX proposals and independent box labels."""

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np

from evaluation.role_gate_validation import baseline_scores, fit_variants
from evaluation.team_cache import digest
from identification.role_classifier import GEOMETRY_DIM, fit_role, score_role
from identification.role_forest import forest_score, load_forest
from scripts.team_run import dump


PENALTIES = (.002, .01, .03, .10)
MARGIN = .02


@dataclass
class Boxes:
    features: np.ndarray
    texture: np.ndarray
    confidence: np.ndarray
    role: np.ndarray
    game: np.ndarray
    keys: list
    truth: dict
    frames: int


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def verify_cache(path, split):
    if path.name != f"{split}.jsonl":
        raise ValueError(f"Expected {split}.jsonl")
    directory = path.parent
    manifest = directory / "manifest.json"
    metadata = read_json(directory / f"{split}-meta.json")
    proposals = read_json(directory / f"{split}-proposals-meta.json")
    if (digest(path) != metadata["sha256"]
            or metadata["proposals_sha256"] != proposals["sha256"]
            or digest(manifest) != proposals["manifest_sha256"]):
        raise ValueError(f"{split} cache checksum mismatch")
    return digest(manifest), set(read_json(manifest)["games"][split])


def load_boxes(path):
    features, texture, confidence, roles, games, keys = [], [], [], [], [], []
    truth = {}
    frames = set()
    with path.open(encoding="utf8") as source:
        for line in source:
            frame = json.loads(line)
            game, fid = frame["game"], frame["frame"]
            if (game, fid) in frames:
                raise ValueError(f"Duplicate frame {(game, fid)}")
            frames.add((game, fid))
            labels = frame["truth"]
            truth.setdefault(game, Counter()).update(row["role"] for row in labels)
            matched = [d["truth_index"] for d in frame["detections"] if d["truth_index"] is not None]
            if len(matched) != len(set(matched)):
                raise ValueError(f"Duplicate match in {(game, fid)}")
            if not all(type(i) is int and 0 <= i < len(labels) for i in matched):
                raise ValueError(f"Invalid match in {(game, fid)}")
            if any(label["role"] not in ("player", "referee") for label in labels):
                raise ValueError(f"Unexpected reference role in {(game, fid)}")
            for index, row in enumerate(frame["detections"]):
                match = row["truth_index"]
                label = "unmatched" if match is None else labels[match]["role"]
                if label not in ("player", "referee", "unmatched"):
                    raise ValueError(f"Unexpected role {label}")
                features.append(row["features"])
                texture.append(row.get("texture", []))
                confidence.append(row["confidence"])
                roles.append(label)
                games.append(game)
                keys.append(dict(game=game, frame=fid, detection=index, box=row["box"],
                                 confidence=row["confidence"], truth_index=match, iou=row["iou"],
                                 role=label))
    if not frames or not roles:
        raise ValueError(f"Empty replay: {path}")
    return Boxes(np.asarray(features), np.asarray(texture), np.asarray(confidence),
                 np.asarray(roles), np.asarray(games), keys, truth, len(frames))


def summarize(boxes, gates, reference):
    def counts(mask, game_ids):
        labels = sum((boxes.truth[g] for g in game_ids), Counter())
        result = {}
        for role in ("player", "referee", "unmatched"):
            select = mask & (boxes.role == role)
            result[role] = dict(proposals=int(select.sum()),
                                accepted={name: int((keep & select).sum()) for name, keep in gates.items()},
                                lost_vs_reference={name: int((reference & select & ~keep).sum())
                                                   for name, keep in gates.items()})
            if role != "unmatched":
                result[role]["annotated"] = labels[role]
                result[role]["missed_by_detector"] = labels[role] - int(select.sum())
        confusion = {}
        for name in gates:
            tp = result["player"]["accepted"][name]
            fp = result["referee"]["accepted"][name]
            confusion[name] = dict(
                tp=tp, fp=fp, fn=labels["player"] - tp, tn=labels["referee"] - fp,
                matched_fn=result["player"]["proposals"] - tp,
                matched_tn=result["referee"]["proposals"] - fp,
                matched_precision=tp / (tp + fp) if tp + fp else None,
                player_recall=tp / labels["player"] if labels["player"] else None,
            )
        return dict(result, confusion=confusion)
    return dict(frames=boxes.frames, total=counts(np.ones(len(boxes.keys), dtype=bool), boxes.truth),
                per_game={game: counts(boxes.game == game, [game]) for game in sorted(boxes.truth)})


def frozen_gates(policy, prior, boxes):
    incumbent, scores = baseline_scores(policy, boxes.features)
    score = score_role(prior["model"], boxes.features)
    return {"detector": np.ones(len(score), dtype=bool),
            "combined": scores["combined_threshold"] >= policy["policy"]["role_threshold"],
            "referee_gate": incumbent,
            "appearance_guard": incumbent & (score >= prior["threshold"])}


def matrix(boxes, name):
    appearance = boxes.features[:, GEOMETRY_DIM:]
    if name == "detector_geometry":
        return np.c_[boxes.features[:, :GEOMETRY_DIM], boxes.confidence]
    if name == "combined":
        return boxes.features
    if name == "combined_and_texture":
        return np.c_[boxes.features, boxes.texture]
    if name == "texture":
        return boxes.texture
    if name == "texture_and_appearance":
        return np.c_[appearance, boxes.texture]
    if name == "all":
        return np.c_[boxes.features, boxes.confidence, boxes.texture]
    raise ValueError(f"Unknown features {name}")


def fit_linear(x, y, penalty):
    mean = x.mean(0)
    scale = np.maximum(x.std(0), .01)
    z = np.c_[np.ones(len(x)), (x - mean) / scale]
    reg = np.r_[0., np.full(z.shape[1] - 1, penalty)]
    w = np.zeros(z.shape[1])
    for _ in range(40):
        p = sigmoid(z @ w)
        derivative = z.T @ (p - y) / len(z) + reg * w
        curvature = (z.T * (p * (1 - p))) @ z / len(z) + np.diag(reg + 1e-8)
        step = np.linalg.solve(curvature, derivative)
        w -= step
        if np.linalg.norm(step) < 1e-8:
            break
    return dict(mean=mean.tolist(), scale=scale.tolist(), weights=w.tolist())


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -40, 40)))


def fit_forest(x, y, depth):
    cv2.setRNGSeed(912)
    model = cv2.ml.RTrees_create()
    model.setMaxDepth(depth)
    model.setMinSampleCount(15)
    model.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER, 128, 0.))
    if not model.train(x.astype(np.float32), cv2.ml.ROW_SAMPLE, y.astype(np.int32)):
        raise ValueError("Role forest fit failed")
    return model


def serialize_forest(model):
    storage = cv2.FileStorage(".yml", cv2.FileStorage_WRITE | cv2.FileStorage_MEMORY)
    model.write(storage)
    return storage.releaseAndGetString()


def evaluate_score(boxes, spec):
    name = spec["features"]
    if name == "detector_confidence":
        return boxes.confidence
    if name == "role":
        return score_role(spec["model"], boxes.features)
    x = matrix(boxes, name)
    if "forest" in spec:
        return forest_score(load_forest(spec["forest"]), x)
    model = spec["model"]
    w = np.asarray(model["weights"])
    return sigmoid((x - model["mean"]) / model["scale"] @ w[1:] + w[0])


def variants(dev):
    known = dev.role != "unmatched"
    y = dev.role == "player"
    role_models, held = fit_variants(dev.features[known], y[known], dev.game[known])
    yield "detector_confidence", dict(features="detector_confidence"), dev.confidence
    for name, model in role_models.items():
        scores = np.empty(len(y))
        scores[known] = held[name]
        for game in sorted(dev.truth):
            fit = known & (dev.game != game)
            unmatched = ~known & (dev.game == game)
            fold_model = fit_role(dev.features[fit], y[fit], model["variant"], model["regularization"])
            scores[unmatched] = score_role(fold_model, dev.features[unmatched])
        yield name, dict(features="role", model=model), scores
    for name in ("detector_geometry", "texture", "texture_and_appearance", "all"):
        x = matrix(dev, name)
        if x.shape[1] == 0:
            continue
        for penalty in PENALTIES:
            scores = np.zeros(len(y))
            for game in sorted(dev.truth):
                fit = known & (dev.game != game)
                fold = dev.game == game
                model = fit_linear(x[fit], y[fit], penalty)
                w = np.asarray(model["weights"])
                scores[fold] = sigmoid((x[fold] - model["mean"]) / model["scale"] @ w[1:] + w[0])
            yield f"{name}_{penalty:g}", dict(features=name, model=fit_linear(x[known], y[known], penalty)), scores

    for name in ("combined", "combined_and_texture", "texture"):
        x = matrix(dev, name)
        if x.shape[1] == 0:
            continue
        for depth in (3, 6):
            scores = np.zeros(len(y))
            for game in sorted(dev.truth):
                fit = known & (dev.game != game)
                fold = dev.game == game
                scores[fold] = forest_score(fit_forest(x[fit], y[fit], depth), x[fold])
            forest = serialize_forest(fit_forest(x[known], y[known], depth))
            yield f"forest_{name}_{depth}", dict(features=name, forest=forest), scores


def load_policies(policy, guard):
    original = json.loads(policy.read_text(encoding="utf-8-sig"))
    guarded = json.loads(guard.read_text(encoding="utf-8-sig"))
    prior = guarded.pop("referee_guard")
    if guarded != original:
        raise ValueError("Expected the same policy with only an added referee guard")
    return original, prior


def select(dev_path, cal_path, policy_path, guard_path, out):
    cv2.setNumThreads(1)
    policy, prior = load_policies(policy_path, guard_path)
    manifest, dev_games = verify_cache(dev_path, "development")
    cal_manifest, cal_games = verify_cache(cal_path, "calibration")
    dev, cal = load_boxes(dev_path), load_boxes(cal_path)
    if manifest != cal_manifest or set(dev.truth) != dev_games or set(cal.truth) != cal_games:
        raise ValueError("Development and calibration caches do not cover the same frozen split")
    if dev_games & cal_games:
        raise ValueError("Games overlap between development and calibration")
    dev_gates, cal_gates = (frozen_gates(policy, prior, boxes) for boxes in (dev, cal))
    dev_base, cal_base = (gates["referee_gate"] for gates in (dev_gates, cal_gates))
    d_player, c_player = dev.role == "player", cal.role == "player"
    d_ref, c_ref = dev.role == "referee", cal.role == "referee"
    candidates = []
    development_scores = {}
    for name, spec, dev_scores in variants(dev):
        cal_scores = evaluate_score(cal, spec)
        development_scores[name] = dev_scores
        floor = min(dev_scores[dev_base & d_player].min(), cal_scores[cal_base & c_player].min())
        for margin in (MARGIN, 0.):
            cutoff = float(max(0., floor - margin))
            d_cut = dev_base & (dev_scores < cutoff)
            c_cut = cal_base & (cal_scores < cutoff)
            candidates.append(dict(name=name, margin=margin, threshold=cutoff,
                                   dev_players_lost=int((d_cut & d_player).sum()),
                                   cal_players_lost=int((c_cut & c_player).sum()),
                                   dev_referees_removed=int((d_cut & d_ref).sum()),
                                   cal_referees_removed=int((c_cut & c_ref).sum()), **spec))
    viable = [r for r in candidates if r["margin"] == MARGIN and r["cal_referees_removed"] > 0
              and r["dev_players_lost"] == r["cal_players_lost"] == 0]
    def rank(row):
        return -row["cal_referees_removed"], -row["dev_referees_removed"], row["name"]

    winner = min(viable, key=rank, default=None)
    appearance = min((r for r in viable if r["name"].startswith("retrained_appearance_")),
                     key=rank, default=None)
    selected = {"candidate": winner}
    if appearance is not None and appearance is not winner:
        selected["appearance_refit"] = appearance
    for name, spec in selected.items():
        if spec is not None:
            threshold = spec["threshold"]
            dev_gates[name] = dev_base & (development_scores[spec["name"]] >= threshold)
            cal_gates[name] = cal_base & (evaluate_score(cal, spec) >= threshold)
    out.mkdir(parents=True, exist_ok=False)
    dump(out / "trials.json", [dict((k, v) for k, v in row.items() if k not in ("model", "forest")) for row in candidates])
    dump(out / "development.json", summarize(dev, dev_gates, dev_base))
    dump(out / "calibration.json", summarize(cal, cal_gates, cal_base))
    dump(out / "frozen.json", dict(policies=selected, manifest_sha256=manifest, development_sha256=digest(dev_path),
                                  calibration_sha256=digest(cal_path), policy_sha256=digest(policy_path),
                                  guard_sha256=digest(guard_path), previous_games=sorted(dev.truth | cal.truth)))
    print({k: v for k, v in winner.items() if k not in ("model", "forest")} if winner else "No viable candidate")


def replay(final_path, policy_path, guard_path, frozen, out):
    manifests = json.loads(frozen.read_text(encoding="utf8"))
    if manifests["policy_sha256"] != digest(policy_path) or manifests["guard_sha256"] != digest(guard_path):
        raise ValueError("Policies differ from selection")
    policy, prior = load_policies(policy_path, guard_path)
    manifest, final_games = verify_cache(final_path, "final")
    final = load_boxes(final_path)
    if manifest != manifests["manifest_sha256"] or set(final.truth) != final_games:
        raise ValueError("Final cache does not match the frozen detector settings and split")
    if set(final.truth) & set(manifests["previous_games"]):
        raise ValueError("Final games overlap development or calibration")
    gates = frozen_gates(policy, prior, final)
    base = gates["referee_gate"]
    for name, spec in manifests["policies"].items():
        if spec is not None:
            gates[name] = base & (evaluate_score(final, spec) >= spec["threshold"])
    result = summarize(final, gates, base)
    changes = {}
    for name, keep in gates.items():
        if name in ("detector", "combined", "referee_gate"):
            continue
        changes[name] = [row for row, dropped in zip(final.keys, base & ~keep, strict=True) if dropped]
    previous = gates["appearance_guard"]
    for name in manifests["policies"]:
        if name not in gates:
            continue
        current = gates[name]
        changes[f"{name}_vs_appearance_guard"] = [
            dict(row, previous_accepted=bool(before), candidate_accepted=bool(after))
            for row, before, after in zip(final.keys, previous, current, strict=True)
            if before != after
        ]
    result.update(frozen_sha256=digest(frozen), final_cache_sha256=digest(final_path))
    out.mkdir(parents=True, exist_ok=False)
    dump(out / "result.json", result)
    dump(out / "changed_rows.json", changes)
    winner = manifests["policies"]["candidate"]
    if (winner is not None and winner["features"] == "combined_and_texture"
            and "forest" in winner
            and result["total"]["player"]["lost_vs_reference"]["candidate"] == 0
            and result["total"]["referee"]["lost_vs_reference"]["candidate"] > 0):
        guard = {key: winner[key] for key in ("forest", "threshold")}
        dump(out / "guarded_policy.json", dict(policy, detector_referee_guard=guard))
    print(result["total"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    subs = cli.add_subparsers(dest="command", required=True)
    for action in ("select", "replay"):
        sub = subs.add_parser(action)
        sub.add_argument("--policy", type=Path, required=True)
        sub.add_argument("--guard", type=Path, required=True)
        sub.add_argument("--out", type=Path, required=True)
        if action == "select":
            sub.add_argument("--development", type=Path, required=True)
            sub.add_argument("--calibration", type=Path, required=True)
        else:
            sub.add_argument("--final", type=Path, required=True)
            sub.add_argument("--frozen", type=Path, required=True)
    args = cli.parse_args()
    if args.command == "select":
        select(args.development, args.calibration, args.policy, args.guard, args.out)
    else:
        replay(args.final, args.policy, args.guard, args.frozen, args.out)
