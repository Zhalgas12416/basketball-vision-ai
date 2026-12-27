"""C.1 diagnostic replay only. No optimization or production inference changes."""

import csv
import hashlib
import json
import tempfile
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import PIL

from adapters import yolox
from configs import config
from evaluation.multigame import git, read_json, save, verify
from evaluation.role_detector_cache import match_detections
from evaluation.role_ebard import frames_from_archive, read_frame
from evaluation.team_cache import digest


class Capture:
    """Record the actual tensor passed to the production decoder."""

    def __init__(self, net):
        self.net = net

    def setInput(self, blob):
        self.net.setInput(blob)

    def forward(self):
        self.raw = self.net.forward()
        return self.raw


def cache_key(cfg):
    identity = {
        "archive": cfg["sha256"]["detection"],
        "proposals": cfg["sha256"]["proposals"],
        "detector": yolox.SHA256,
        "adapter": digest(Path(yolox.__file__)),
        "opencv": cv2.__version__,
        "numpy": np.__version__,
        "pillow": PIL.__version__,
        "threads": 4,
        "format": "raw-f32-v1",
    }
    return hashlib.sha256(
        json.dumps(identity, sort_keys=True).encode()
    ).hexdigest(), identity


def scored_frames(path, skip=2):
    with path.open(encoding="utf8") as stream:
        records = sorted(map(json.loads, stream), key=lambda r: (r["game"], r["frame"]))
    seen = Counter()
    for record in records:
        seen[record["game"]] += 1
        if seen[record["game"]] > skip:
            yield record


def validate_raw(raw, record):
    w, h = record["size"]
    scale = 640 / max(w, h)
    resized = (max(1, round(w * scale)), max(1, round(h * scale)))
    detections = [
        {"box": box, "confidence": score}
        for label, box, score in yolox.decode(
            raw, (w, h), resized, config.PERSON_MIN_SCORE, config.BALL_MIN_CONFIDENCE
        )
        if label == "player"
    ]
    actual = match_detections(record["truth"], detections)
    for a, b in zip(actual, record["detections"], strict=True):
        if (
            a["truth_index"] != b["truth_index"]
            or not np.allclose(a["box"], b["box"], rtol=0, atol=1e-4)
            or abs(a["confidence"] - b["confidence"]) > 1e-6
        ):
            raise ValueError(
                f"Detector disagreement at {record['game']} {record['frame']}"
            )
    return resized


def extract(cfg):
    paths, games, _ = verify(cfg)
    return extract_cohort(cfg, paths, games, 2)


def extract_cohort(cfg, paths, games, skip, excluded=None):
    cv2.setNumThreads(4)
    key, identity = cache_key(cfg)
    root = Path(cfg["output"]).expanduser() / "detection_budget" / key
    root.mkdir(parents=True, exist_ok=True)
    print(root, flush=True)
    capture = None
    count = Counter()
    with ZipFile(paths["detection"]) as archive:
        frames = frames_from_archive(archive, games, excluded or {})
        hashes = {}
        for record in scored_frames(paths["proposals"], skip):
            game, fid = record["game"], record["frame"]
            if (game, fid) not in frames:
                raise ValueError("Frame outside selected cohort")
            filename = f"{game}_{fid}.npy"
            if Path(filename).name != filename or filename in hashes:
                raise ValueError("Invalid frame identifier")
            file = root / filename
            checksum = file.with_suffix(".sha256")
            if checksum.exists() and file.exists():
                if digest(file) != checksum.read_text():
                    raise ValueError(f"Corrupted cache {file}")
                raw = np.load(file, allow_pickle=False)
            else:
                if capture is None:
                    capture = Capture(yolox._network())
                image, truth = read_frame(archive, frames[game, fid], Counter())
                if tuple(record["size"]) != image.size or truth != [
                    (r["role"], tuple(r["box"])) for r in record["truth"]
                ]:
                    raise ValueError("Native reference mismatch")
                yolox._infer(
                    capture, image, config.PERSON_MIN_SCORE, config.BALL_MIN_CONFIDENCE
                )
                raw = capture.raw
                np.save(file, raw, allow_pickle=False)
                checksum.write_text(digest(file))
            if raw.dtype != np.float32:
                raise ValueError("Unexpected raw precision")
            validate_raw(raw, record)
            hashes[filename] = checksum.read_text()
            count[game] += 1
            if len(hashes) % 100 == 0:
                print(len(hashes), flush=True)
    if set(count) != games or len(hashes) != len(frames) - skip * len(games):
        raise ValueError("Scored frames incomplete")
    save(root / "raw.json", {"identity": identity, "files": hashes})
    return root, paths["proposals"]


def ious(box, boxes):
    """IoU of one native xyxy box against (N,4) boxes."""
    boxes = np.asarray(boxes).reshape(-1, 4)
    a = np.maximum(
        0, np.minimum(box[2:], boxes[:, 2:]) - np.maximum(box[:2], boxes[:, :2])
    ).prod(axis=1)
    return a / (
        np.prod(box[2:] - box[:2]) + (boxes[:, 2:] - boxes[:, :2]).prod(axis=1) - a
    )


def sample_misses(path):
    missed = []
    for r in scored_frames(path):
        taken = {d["truth_index"] for d in r["detections"]}
        for i, t in enumerate(r["truth"]):
            if t["role"] == "player" and i not in taken:
                missed.append((r["game"], r["frame"], i))
    return [
        missed[j]
        for j in np.random.default_rng(731).choice(len(missed), 144, replace=False)
    ]


def probe(cfg, root, path):
    """Paired diagnostic on a uniform sample of misses, with the same privileged crop location."""
    from PIL import Image, ImageDraw

    sample = sample_misses(path)
    records = {(r["game"], r["frame"]): r for r in scored_frames(path)}
    net = yolox._network()
    cv2.setNumThreads(4)
    rows = []
    with ZipFile(Path(cfg["root"]).expanduser() / cfg["detection"]) as archive:
        paths = frames_from_archive(archive, {g for g, f in records}, {})
        for j, (g, f, i) in enumerate(sample):
            if j % 48 == 0:
                sheet = Image.new("RGB", (8 * 150, 6 * 192))
            image, truth = read_frame(archive, paths[g, f], Counter())
            box = np.array(truth[i][1])
            w, h = image.size
            x, y = np.clip(
                np.rint((box[:2] + box[2:]) / 2 - 320).astype(int),
                0,
                [w - 640, h - 640],
            )
            if min(w, h) < 640:
                raise ValueError("Native frame too small for the paired probe")
            crop = np.array(image.crop((x, y, x + 640, y + 640)))
            local = box - [x, y, x, y]
            preview = Image.fromarray(crop)
            draw = ImageDraw.Draw(preview)
            draw.rectangle(tuple(local), outline="yellow", width=2)
            cx, cy = (local[:2] + local[2:]) / 2
            s = max(150, (local[3] - local[1]) * 1.35, (local[2] - local[0]) * 1.6)
            tile = preview.crop(
                (cx - s * 0.4, cy - s * 0.5, cx + s * 0.4, cy + s * 0.5)
            ).resize((150, 188))
            ImageDraw.Draw(tile).text(
                (3, 1), str(j), fill="white", stroke_width=2, stroke_fill="black"
            )
            sheet.paste(tile, (150 * (j % 8), 192 * ((j % 48) // 8)))
            if j % 48 == 47:
                sheet.save(root / f"review-{j // 48}.jpg", quality=94)
            side = round(640 * 640 / max(w, h))
            reduced = cv2.resize(cv2.resize(crop, (side, side)), (640, 640))
            row = {
                "index": j,
                "game": g,
                "frame": f,
                "truth_index": i,
                "clipped": bool((local[:2] < 0).any() or (local[2:] > 640).any()),
            }
            for name, pixels in [("native", crop), ("reduced", reduced)]:
                hits = yolox._infer(
                    net,
                    Image.fromarray(pixels),
                    config.PERSON_MIN_SCORE,
                    config.BALL_MIN_CONFIDENCE,
                )
                boxes = [b for label, b, _ in hits if label == "player"]
                row[name] = float(ious(local, boxes).max(initial=0))
            rows.append(row)
    save(root / "probe.json", rows)
    return rows


def maximum(edges):
    """Maximum one-to-one player matches. Reassign earlier matches if needed."""
    owners = {}

    def augment(i, seen):
        for j in edges[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in owners or augment(owners[j], seen):
                owners[j] = i
                return True
        return False

    return sum(augment(i, set()) for i in range(len(edges)))


def attribute(overlaps, person, obj, score, post, cut):
    """Walk backwards from the final assignment to the earliest failed gate."""
    at = overlaps >= 0.5
    people = at & person
    if post >= 0.5:
        return "assignment_competition"
    if np.any(people & (score >= cut)):
        return "nms"
    if np.any(people & (obj >= cut)):
        return "joint_confidence"
    if people.any():
        return "objectness"
    if at.any():
        return "class"
    return "localization" if overlaps.max(initial=0) >= 0.3 else "no_near_box"


def diagnose(r, raw, oracle):
    p = raw[0]
    size = np.array(r["size"])
    scale = size / np.maximum(1, np.rint(size * (640 / max(size))))
    centers = (p[:, :2] + yolox.GRID) * yolox.STRIDES * scale
    half = np.exp(p[:, 2:4].clip(-16, 16)) * yolox.STRIDES * scale / 2
    lo = (centers - half).clip(0, size)
    hi = (centers + half).clip(0, size)
    valid = ((hi - lo) >= 1).all(axis=1)
    boxes = np.column_stack((lo[valid], hi[valid]))
    p = p[valid]
    person = p[:, 5:].argmax(axis=1) == 0
    obj = p[:, 4]
    score = obj * p[:, 5]
    cut = config.PERSON_MIN_SCORE
    kept = [d["box"] for d in r["detections"]]
    matched = {d["truth_index"] for d in r["detections"]}
    refs = np.array([t["box"] for t in r["truth"]])
    players = [i for i, t in enumerate(r["truth"]) if t["role"] == "player"]
    if not players:
        return
    matrix = np.stack([ious(refs[i], boxes) for i in players])
    after = np.stack([ious(refs[i], kept) for i in players])
    for threshold in (0.3, 0.5, 0.75):
        edges = matrix >= threshold
        for name, mask in [
            ("geometry", edges),
            ("person", edges & person),
            ("objectness", edges & person & (obj >= cut)),
            ("pre_nms", edges & person & (score >= cut)),
            ("post_nms", after >= threshold),
        ]:
            oracle[str(threshold)][name] += maximum(
                [np.flatnonzero(row).tolist() for row in mask]
            )
    for k, i in enumerate(players):
        box = refs[i]
        crowd = np.delete(ious(box, refs), i).max(initial=0)
        overlap = matrix[k]
        post = after[k].max(initial=0)
        near = overlap >= 0.5
        eligible = near & person
        cause = (
            "matched"
            if i in matched
            else attribute(overlap, person, obj, score, post, cut)
        )
        yield {
            "game": r["game"],
            "frame": r["frame"],
            "truth_index": i,
            "cause": cause,
            "height_input": (box[3] - box[1]) / scale[1],
            "max_person_overlap": crowd,
            "best_iou": overlap.max(initial=0),
            "post_iou": post,
            "best_person_score": score[eligible].max(initial=0),
            "best_person_objectness": obj[eligible].max(initial=0),
            "overlaps_other": bool(crowd > 0),
            "crowded": bool(crowd >= 0.3),
            "small": bool((box[3] - box[1]) / scale[1] < 64),
            "no_qualified_geometry": bool(not near.any()),
            "no_person_top_class": bool(near.any() and not eligible.any()),
            "wrong_class_high_objectness": bool(np.any(near & ~person & (obj >= cut))),
            "class_only_veto": bool(
                np.any(near & ~person & (score >= cut))
                and not np.any(eligible & (score >= cut))
            ),
            "objectness_blocks_all_classes": bool(
                near.any() and not np.any(near & (obj >= cut))
            ),
            "confidence_blocks_person": bool(
                eligible.any() and not np.any(eligible & (score >= cut))
            ),
            "weak_localization_after_nms": bool(0.3 <= post < 0.5),
        }


def summarize(rows):
    missed = [r for r in rows if r["cause"] != "matched"]
    groups = {}
    for field in (
        "small",
        "crowded",
        "overlaps_other",
        "no_qualified_geometry",
        "no_person_top_class",
        "wrong_class_high_objectness",
        "class_only_veto",
        "objectness_blocks_all_classes",
        "confidence_blocks_person",
        "weak_localization_after_nms",
    ):
        groups[field] = {
            "missed": sum(r[field] for r in missed),
            "all": sum(r[field] for r in rows),
        }
    return {
        "references": len(rows),
        "missed": len(missed),
        "exclusive": Counter(r["cause"] for r in missed),
        "overlap": groups,
    }


def analyze(root, path, cfg):
    manifest = read_json(root / "raw.json")
    if manifest["identity"] != cache_key(cfg)[1]:
        raise ValueError("Cache provenance mismatch")
    oracle = {str(t): Counter() for t in (0.3, 0.5, 0.75)}
    rows = []
    for r in scored_frames(path):
        file = root / f"{r['game']}_{r['frame']}.npy"
        if digest(file) != manifest["files"][file.name]:
            raise ValueError("Raw tensor changed")
        raw = np.load(file, allow_pickle=False)
        rows.extend(diagnose(r, raw, oracle))
    result = summarize(rows)
    if (result["references"], result["missed"]) != (8584, 2317):
        raise ValueError("Reference totals differ from 7ac81a8")
    result["oracle"] = oracle
    result["confidence_quantiles"] = {}
    for category in ("matched", "objectness", "joint_confidence", "nms"):
        scores = [r["best_person_score"] for r in rows if r["cause"] == category]
        if scores:
            result["confidence_quantiles"][category] = np.quantile(
                scores, [0.1, 0.5, 0.9]
            ).tolist()
    result["games"] = len({r["game"] for r in rows})
    result["frames"] = len(manifest["files"])
    with (root / "observations.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save(root / "budget.json", result)
    return result


def paired_results(rows):
    if len(rows) != 144 or any(r["clipped"] for r in rows):
        raise ValueError("Unexpected paired sample or clipped target")
    counts = Counter()
    for r in rows:
        a, b = r["native"] >= 0.5, r["reduced"] >= 0.5
        counts[("neither", "reduced_only", "native_only", "both")[2 * a + b]] += 1
    return counts


def run(config_path):
    cfg = read_json(config_path)
    root, path = extract(cfg)
    result = analyze(root, path, cfg)
    out = Path(tempfile.mkdtemp(dir=root, prefix="report-"))
    rows = probe(cfg, out, path)
    result["paired_probe"] = paired_results(rows)
    result["revision"] = git("rev-parse", "HEAD")
    result["changes"] = git("status", "--porcelain")
    result["raw_manifest_sha256"] = digest(root / "raw.json")
    result["person_min_score"] = config.PERSON_MIN_SCORE
    result["nms_iou"] = config.NMS_IOU
    save(out / "config.json", cfg)
    save(out / "complete.json", result)
    print(out)
    print(json.dumps(result, indent=2))
