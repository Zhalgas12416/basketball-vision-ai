"""Score a completed queue against the frozen Milestone A interval."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import av

from evaluation.event_replay import evaluate


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def check(root, out):
    lock = read(root / "reference-lock.json")
    for name, sha in lock.items():
        if (
            hashlib.sha256((root / Path(*name.split("\\"))).read_bytes()).hexdigest()
            != sha
        ):
            raise ValueError(f"Changed reference input {name}")
    summary = read(out / "summary.json")
    if summary["camera_sha256"] != lock["frozen\\camera.parquet"]:
        raise ValueError("Wrong geometry")
    proposals = read(out / "events.json")
    baseline = read(root / "frozen/run/events/events.json")
    for r in proposals:
        with av.open(str(out / r["clip"])) as src:
            times = [f.time for f in src.decode(video=0)]
        if (
            len(times) != r["clip_frames"]
            or not times
            or any(b <= a for a, b in itertools.pairwise(times))
            or abs(times[-1] - (r["clip_end_s"] - r["clip_start_s"])) > 0.05
        ):
            raise ValueError("Truncated or mistimed video")
    result = {}
    for ref in ("primary", "second"):
        truth = read(root / (ref + ".json"))
        if summary["source_sha256"] != truth["source_sha256"] or (
            summary["first"],
            summary["last"],
        ) != (truth["first_frame_id"], truth["last_frame_id"]):
            raise ValueError("Wrong interval")
        result[ref] = {}
        for name, rows in (("baseline", baseline), ("current", proposals)):
            metrics = evaluate(rows, truth)["per_type"]["SHOT_ATTEMPT"][
                "including_review"
            ]
            matches = metrics["matched_events"]
            missed = [
                [e["start_frame_id"], e["end_frame_id"]]
                for e in truth["events"]
                if e["event_type"] == "SHOT_ATTEMPT"
                and e["event_id"] not in {m["reference"] for m in matches}
            ]
            result[ref][name] = {
                **{
                    k: metrics[k]
                    for k in (
                        "predicted",
                        "matched",
                        "reference",
                        "precision",
                        "recall",
                        "f1",
                    )
                },
                "false_positives": metrics["predicted"] - len(matches),
                "missed": missed,
                "pairs": matches,
            }
            print(ref, name, len(matches), metrics["predicted"], metrics["f1"])
    (out / "comparison.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("milestone", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    check(args.milestone, args.output)
