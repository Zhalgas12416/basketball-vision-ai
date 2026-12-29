"""C2AP synthetic-only sequential collection contract. No media or model loaders."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
from tempfile import NamedTemporaryFile

import numpy as np

from evaluation import c2ao as a

ROOT = Path(__file__).resolve().parents[1] / "runs/c2ap"
SCOPE = "C2AP-v1/synthetic-only"
SHAPE = (1080, 1920, 3)
require = a.require


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fixture():
    plan, labels, _ = a.fixture()
    # Unique synthetic BGR marker in the last pixel. Hash the common prefix
    # once for the manifest; collection independently hashes every full frame.
    prefix = hashlib.sha256(bytes(1080*1920*3 - 3))
    for n, game in enumerate(plan["games"]):
        for j, frame in enumerate(game["frames"]):
            h = prefix.copy()
            h.update(bytes([j, n, 255]))
            frame["pixel_sha256"] = h.hexdigest()
    for label in labels:
        label["selection_sha256"] = a.digest(plan)
    return plan, labels


def identities(plan):
    for g in plan["games"]:
        for frame in g["frames"]:
            yield dict(game_id=g["game_id"], sha256=g["sha256"],
                       time_base=g["time_base"], **frame)


class SyntheticFrames:
    """Repeatable stream. No arguments or file paths."""
    def frames(self):
        plan, _ = fixture()
        for n, game in enumerate(plan["games"]):
            image = np.zeros(SHAPE, dtype=np.uint8)
            for j, frame in enumerate(game["frames"]):
                image[-1, -1] = (j, n, 255)
                yield dict(game_id=game["game_id"], sha256=game["sha256"],
                           time_base=game["time_base"], **frame), image


class FakeBackend:
    """Exercise abstention and edge coordinates with fabricated decoded tensors."""
    def __init__(self, arm):
        self.arm = arm
        self.declared = a.CFG["arms"][arm]

    def start(self):
        self.raw = np.zeros((8400, 6), np.float32)

    def decode(self, tile):
        self.raw[0] = 0
        if tile[2, -1, -1] == 255 and tile[0, -1, -1] % 2:
            xy = 639 - a.ARMS.index(self.arm)
            self.raw[0] = (xy, xy, 4, 4, 1, .75)
        return self.raw

    def close(self):
        self.raw = None


def header(plan):
    expected, _ = fixture()
    require(a.digest(plan) == a.digest(expected), "Only the C2AP synthetic plan is allowed")
    return dict(scope=SCOPE, freeze=a.FREEZE, selection=a.digest(plan),
                ordered=a.digest(list(identities(plan))), arms=dict(a.CFG["arms"]),
                runtime=dict(python=platform.python_version(), numpy=np.__version__,
                             backend="fake-marker-v1", device="cpu", batch=1))


def destination(name):
    require(re.fullmatch("[a-z][a-z0-9_-]{0,47}", name), "Local run name required")
    require(not re.fullmatch(r"con|prn|aux|nul|(?:com|lpt)[0-9]", name), "Reserved output")
    require(not ROOT.is_symlink(), "Output link refused")
    return ROOT / (name + ".json")


def publish(path, cache):
    """Exclusive publish as in threshold_replay, including cleanup on write failure."""
    data = json.dumps(cache, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    f = NamedTemporaryFile(dir=path.parent, delete=False)
    tmp = Path(f.name)
    try:
        with f:
            if f.write(data) != len(data):
                raise OSError("Short cache write")
            f.flush()
            os.fsync(f.fileno())
        if sha(tmp.read_bytes()) != sha(data):
            raise OSError("Staged cache failed verification")
        if os.name == "nt":
            os.rename(tmp, path)  # Windows refuses an existing destination.
        else:
            os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return sha(data)


def collect(plan, provider, factory, name):
    require(type(provider) is SyntheticFrames and factory is FakeBackend,
            "Real providers and models disabled")
    path = destination(name)
    if os.path.lexists(path):
        raise FileExistsError(path)
    cache = header(plan)
    rows = [dict(game_id=g["game_id"], frame=dict(f), outputs={})
            for g in plan["games"] for f in g["frames"]]
    for arm in a.ARMS:
        backend = factory(arm)
        try:
            backend.start()
            require((backend.arm, backend.declared) == (arm, cache["arms"][arm]),
                    "Declared checkpoint mismatch")
            for expected, row, (meta, image) in zip(identities(plan), rows, provider.frames(), strict=True):
                require(a.digest(meta) == a.digest(expected), "Frame/source/order mismatch")
                require(type(image) is np.ndarray and image.shape == SHAPE
                        and image.dtype == np.uint8 and image.flags.c_contiguous, "Native BGR required")
                require(sha(image) == expected["pixel_sha256"], "Synthetic pixel mismatch")
                row["outputs"][arm] = a.select(
                    (origin, backend.decode(tile)) for origin, tile in a.tiles(image)
                )
        finally:
            backend.close()
        del backend
    cache["rows"] = rows
    return publish(path, dict(cache, payload_sha256=a.digest(cache)))


def replay(name, pin, plan):
    expected = header(plan)
    path = destination(name)
    require(path.is_file() and not path.is_symlink(), "Missing or linked cache")
    data = path.read_bytes()
    require(sha(data) == pin, "Cache digest mismatch")
    cache = json.loads(data)
    require(cache.pop("payload_sha256", None) == a.digest(cache), "Cache payload mismatch")
    require(set(cache) == set(expected) | {"rows"} and
            all(cache[k] == v for k, v in expected.items()), "Invalid cache header")
    for row, meta in zip(cache["rows"], identities(plan), strict=True):
        require(row["game_id"] == meta["game_id"] and set(row["outputs"]) == set(a.ARMS)
                and a.digest(row["frame"]) == a.digest({k: meta[k] for k in
                    ("frame", "source_pts", "pixel_sha256")}), "Corrupt row")
    return cache


def summarize(plan, labels, cache):
    # No reference labels are passed to the backend or tile selector.
    expected, truth = fixture()
    return a.score(plan, labels, cache, [a.digest(expected), a.digest(truth), a.digest(cache)], a.NOW)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("synthetic", "collect"))
    parser.add_argument("--name", default="smoke")
    args = parser.parse_args(argv)
    if args.action != "synthetic":
        parser.error("Real collection disabled. Separate approval required.")
    plan, labels = fixture()
    try:
        pin = collect(plan, SyntheticFrames(), FakeBackend, args.name)
        cache = replay(args.name, pin, plan)
        summary = summarize(plan, labels, cache)
    except (ValueError, OSError) as exc:
        parser.error(f"Collection refused ({type(exc).__name__}): {exc}")
    print(json.dumps(dict(scope=summary["scope"], games=len(summary["games"]),
                          frames=len(cache["rows"]), cache_sha256=pin,
                          score_sha256=a.digest(summary)), sort_keys=True))


if __name__ == "__main__":
    main()
