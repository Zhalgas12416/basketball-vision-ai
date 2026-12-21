"""Render examples of gate decisions and annotation matches for local review."""

import argparse
from collections import Counter
import json
from pathlib import Path
from zipfile import ZipFile

from PIL import Image, ImageDraw

from evaluation.role_detector_replay import frozen_gates, load_boxes, load_policies, read_json, verify_cache
from evaluation.role_ebard import frames_from_archive, read_frame
from evaluation.team_cache import digest


def render(archive_path, final_path, policy_path, guard_path, changed_path, out):
    verify_cache(final_path, "final")
    if digest(archive_path) != read_json(final_path.parent / "manifest.json")["archive_sha256"]:
        raise ValueError("Example archive differs from detector cache")
    boxes = load_boxes(final_path)
    policy, prior = load_policies(policy_path, guard_path)
    gates = frozen_gates(policy, prior, boxes)
    changed = json.loads(changed_path.read_text(encoding="utf8"))
    def key(row):
        return row["game"], row["frame"], row["detection"]

    candidate_changes = changed.get("candidate", [])
    by_key = {key(row): row for row in boxes.keys}
    if not all(by_key.get(key(row)) == row for row in candidate_changes):
        raise ValueError("Example rows differ from detector cache")
    veto = {key(row) for row in candidate_changes}
    groups = {
        "Candidate veto, referee": [r for r in changed.get("candidate", []) if r["role"] == "referee"],
        "Candidate veto, player": [r for r in changed.get("candidate", []) if r["role"] == "player"],
        "Referee still accepted": [r for r, kept in zip(boxes.keys, gates["referee_gate"], strict=True)
                                    if r["role"] == "referee" and kept and key(r) not in veto],
        "Player still accepted": [r for r, kept in zip(boxes.keys, gates["referee_gate"], strict=True)
                                   if r["role"] == "player" and kept and key(r) not in veto],
    }
    selected = []
    for group, rows in groups.items():
        examples = {}
        for row in rows:
            examples.setdefault(row["game"], row)
        selected.extend((group, row) for row in list(examples.values())[:3])
    if not selected:
        raise ValueError("No examples found")
    width, height = 280, 220
    sheet = Image.new("RGB", (width * 3, height * ((len(selected) + 2) // 3)), "#12171d")
    draw = ImageDraw.Draw(sheet)
    with ZipFile(archive_path) as archive:
        frames = frames_from_archive(archive, {r["game"] for _, r in selected}, {})
        for i, (group, row) in enumerate(selected):
            image, truth = read_frame(archive, frames[row["game"], row["frame"]], Counter())
            overlay = ImageDraw.Draw(image)
            label_box = truth[row["truth_index"]][1]
            overlay.rectangle(label_box, outline="#5bfe94", width=2)
            overlay.rectangle(row["box"], outline="#ffac4f", width=2)
            left, top, right, bottom = row["box"]
            pad = max(right-left, bottom-top)
            image = image.crop((max(0, left-pad), max(0, top-pad),
                                min(image.width, right+pad), min(image.height, bottom+pad)))
            image.thumbnail((width-12, height-46))
            x, y = i % 3 * width, i // 3 * height
            sheet.paste(image, (x+(width-image.width)//2, y+36))
            draw.text((x+6, y+5), group, fill="white")
            draw.text((x+6, y+20), f'{row["game"]}, frame {row["frame"]}, IoU {row["iou"]:.2f}',
                      fill="#bed1e4")
    with out.open("xb") as file:
        sheet.save(file, format="PNG")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "final", "policy", "guard", "changes", "out"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    render(args.archive, args.final, args.policy, args.guard, args.changes, args.out)
