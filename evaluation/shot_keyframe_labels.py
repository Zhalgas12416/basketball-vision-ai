"""Verify SHOT keyframe alignment and export player observations for replay."""

import argparse
import csv
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from PIL import Image

from adapters.video import iter_frames
from evaluation.team_cache import digest
from scripts.team_run import dump


def thumbnail(image):
    return np.asarray(image.resize((96, 54)), dtype=np.float32)


def xml_root(path):
    raw = path.read_bytes()
    try:
        return ElementTree.fromstring(raw.decode("utf-8-sig"))
    except UnicodeDecodeError:
        return ElementTree.fromstring(raw.decode("gb18030"))


def convert(sample, out):
    videos = list(sample.glob("*.mp4"))
    if len(videos) != 1:
        raise ValueError("Expected exactly one SHOT clip")
    video = videos[0]
    thumbnails, sizes = [], []
    for frame in iter_frames(video):
        thumbnails.append(thumbnail(frame.image))
        sizes.append(frame.image.size)
    thumbnails = np.asarray(thumbnails)
    rows, provenance, clipped_count = [], {}, 0
    keyframes = {img.stem: img for img in (sample / "keyframes").glob("*.jpg")}
    labels = {path.stem: path for path in (sample / "labels").glob("*.xml")}
    if not keyframes or set(keyframes) != set(labels):
        raise ValueError("Expected an XML annotation for every keyframe")
    for name in sorted(labels, key=lambda s: int(s.rsplit("_", 1)[-1])):
        index = int(name.rsplit("_", 1)[-1])
        root = xml_root(labels[name])
        with Image.open(keyframes[name]) as image:
            if not 0 <= index < len(sizes) or sizes[index] != image.size:
                raise ValueError(f"Native keyframe dimensions differ at frame {index}")
            errors = np.abs(thumbnails - thumbnail(image.convert("RGB"))).mean(axis=(1, 2, 3))
        if int(errors.argmin()) != index or errors[index] > 3:
            raise ValueError(f"Video does not reproduce the labeled keyframe at frame {index}")
        if (int(root.findtext("size/width")), int(root.findtext("size/height"))) != sizes[index]:
            raise ValueError(f"XML dimensions differ at frame {index}")
        seen = set()
        width, height = sizes[index]
        for person in root.findall("object"):
            subject = int(person.findtext("name").rsplit("-", 1)[-1])
            if subject in seen or not 1 <= subject <= 10:
                raise ValueError(f"Unexpected SHOT player ID at frame {index}")
            seen.add(subject)
            x, y, r, b = (int(person.findtext(f"bndbox/{k}")) for k in ("xmin", "ymin", "xmax", "ymax"))
            clipped = (max(0, x), max(0, y), min(width, r), min(height, b))
            truncated = clipped != (x, y, r, b) or person.findtext("truncated") == "1"
            clipped_count += clipped != (x, y, r, b)
            x, y, r, b = clipped
            if not (0 <= x < r <= width and 0 <= y < b <= height):
                raise ValueError(f"Invalid reference box at frame {index}")
            rows.append((index, subject, x, y, r, b,
                         "partial" if truncated else "visible", "publisher"))
        provenance[index] = dict(mean_rgb_error=float(errors[index]), label_sha256=digest(labels[name]),
                                 keyframe_sha256=digest(keyframes[name]))
    out.mkdir(parents=True, exist_ok=False)
    with (out / "references.csv").open("w", encoding="utf8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("frame_id", "subject", "x1", "y1", "x2", "y2", "visibility", "uncertainty"))
        writer.writerows(rows)
    dump(out / "verified.json", dict(video_sha256=digest(video), frames=len(sizes), observations=len(rows),
                                    keyframes=provenance, clipped_boxes=clipped_count, references_sha256=digest(out / "references.csv")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    convert(args.sample, args.out)
