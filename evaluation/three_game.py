"""Prepare the former validation game separately. Export only after review."""

import argparse
import tempfile
from collections import Counter
from pathlib import Path

import cv2

from evaluation import ball_dataset as ds
from evaluation.box_proposals import ROOT, image, model, propose
from evaluation.box_queue import choose

EXTRA = ROOT / "b3_game3"


def partition(rows):
    groups = {
        k: sorted({r["source"] for r in rows if r["split"] == k})
        for k in ("dev", "validation", "test")
    }
    sources = groups["dev"] + groups["validation"] + groups["test"]
    ds.require(
        [len(g) for g in groups.values()] == [2, 1, 1]
        and len(set(sources)) == 4
        and all(r["split"] in groups for r in rows),
        "Expected four distinct games",
    )
    train = sources[:3]
    plan = {
        "schema": "three-games.1",
        "development": train,
        "test": groups["test"],
        "folds": [
            {"train": [s for s in train if s != held], "validation": [held]}
            for held in train
        ],
    }
    added = {
        i: dict(r, split="dev")
        for i, r in enumerate(rows)
        if r["split"] == "validation"
    }
    return plan, added


def prepare(rows):
    plan, added = partition(rows)
    ds.require(not EXTRA.exists(), "Review directory already exists")
    model.verify_model()
    cv2.setNumThreads(6)
    net = cv2.dnn.readNetFromONNX(str(model.MODEL))
    items = []
    for r in added.values():
        if r["u"] and r["uncertain"] == "0" and r["state"] in ("visible", "partial"):
            boxes = propose(image(r), r, net)
            method, box = choose(r, boxes)
            items.append({"row": r, "boxes": boxes, "method": method, "box": box})
    ds.require(bool(items), "No additional positives")
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        folder = Path(tmp) / "stage"
        folder.mkdir()
        ds.write(folder / "split.json", plan)
        ds.write(folder / "queue.json", items)
        folder.rename(EXTRA)
    print(len(items), Counter(item["method"] for item in items))


def combine(rows):
    plan, added = partition(rows)
    ds.require(ds.read(EXTRA / "split.json") == plan, "Game split changed")
    reviews = ds.reviewed(rows)
    ds.require((EXTRA / "reviews.json").exists(), "Complete Game 3 box review first")
    new = ds.reviewed(list(added.values()), EXTRA)
    keys = list(added)
    reviews.update({keys[j]: rec for j, rec in new.items()})
    return [added.get(i, r) for i, r in enumerate(rows)], reviews, plan


def export(rows):
    dest = ROOT / "datasets" / "ball-v2"
    ds.require(not dest.exists(), "Version exists")
    merged, reviews, plan = combine(rows)
    pairs = ds.duplicates(merged)
    ds.require(
        all(merged[i]["source"] == merged[j]["source"] for i, j, _ in pairs),
        "Inspect duplicates across games before splitting",
    )
    dest.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "stage"
        stage.mkdir()
        ds.export(stage, merged, reviews, pairs)
        manifest = ds.read(stage / "manifest.json")
        ds.require(
            {item["source"] for item in manifest["items"]} == set(plan["development"]),
            "Missing training game",
        )
        manifest["split_plan"] = plan
        manifest["game3_inputs"] = {
            p.name: ds.digest(p)
            for p in (
                EXTRA / "queue.json",
                EXTRA / "reviews.json",
                EXTRA / "split.json",
                Path(__file__),
            )
        }
        ds.write(stage / "manifest.json", manifest)
        ds.verify(stage, merged, reviews)
        stage.rename(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "export"])
    args = parser.parse_args()
    (prepare if args.action == "prepare" else export)(ds.frozen_rows())
