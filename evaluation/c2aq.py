"""C2AQ private adapter contracts. No live bindings, paths or activation flags."""
import argparse
from contextlib import nullcontext
from fractions import Fraction
from io import BytesIO
import re
from threading import Lock

UPSTREAM = "e1052df71842031413f6030723c3607b839c80ce"
HEAD = "2f6b9dc352768c7f089b832ace8d8f74e97555d115a732dd2f86af6c8af7a376"
BASE = "f55ded7181e1b0c13285c56e7790b8f0e8f8db590fe4edb37f0b7f345c913a30"
GIB = 1024**3
_SLOT = Lock()


def collect(*args, **kwargs):
    raise PermissionError("Real collection disabled. Separate reviewed integration required.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["collect"])
    parser.parse_args(argv)
    try:
        collect()
    except PermissionError as exc:
        parser.error(str(exc))


def _manifest(plan, pin):
    """The pin must come from an independent approval receipt, never the input."""
    from evaluation import c2ap as c

    c.require(plan["freeze"] == c.a.FREEZE and c.a.digest(plan) == pin, "Selection seal")
    seen = set()
    for game in plan["games"]:
        gid, sha = game["game_id"], game["sha256"]
        c.require(c.a.p.known(gid) not in seen and re.fullmatch("[0-9a-f]{64}", sha)
                  and sha not in seen, "Repeated or missing source")
        seen.update([c.a.p.known(gid), sha])
        tb = game["time_base"]
        c.require((game["width"], game["height"]) == (1920, 1080)
                  and type(game["frame_count"]) is int and game["frames"]
                  and len(tb) == 2 and all(type(x) is int and x > 0 for x in tb),
                  "Invalid stream metadata")
        last = None
        for f in game["frames"]:
            i, pts = f["frame"], f["source_pts"]
            c.require(type(i) is int and type(pts) is int and 0 <= i < game["frame_count"]
                      and (last is None or (i > last[0] and pts > last[1]))
                      and re.fullmatch("[0-9a-f]{64}", f["pixel_sha256"]), "Invalid frame pins")
            last = i, pts
    c.require(seen, "No sources")


class _Frames:
    """C2AP provider interface. Resolve game ID to (verified file SHA, decoder handle).

    In the future inject prospective.video as decode, with a separately
    approved immutable source resolver. Tests inject only memory doubles.
    """
    def __init__(self, plan, selection_pin, resolve, decode):
        self.plan, self.pin = plan, selection_pin
        self.resolve, self.decode = resolve, decode

    def frames(self):
        from evaluation import c2ap as c

        _manifest(self.plan, self.pin)
        expected = c.identities(self.plan)
        for g in self.plan["games"]:
            actual, handle = self.resolve(g["game_id"])
            c.require(actual == g["sha256"], "Source digest mismatch")
            stream = iter(self.decode(handle))
            j, count, last = 0, 0, None
            try:
                for i, pts, tb, f in stream:
                    c.require(type(i) is int and i == count < g["frame_count"]
                              and type(pts) is int and (last is None or pts > last)
                              and type(f.pts) is int and f.pts == pts
                              and tb == g["time_base"] and all(type(x) is int for x in tb)
                              and f.time_base == Fraction(*tb)
                              and (f.width, f.height) == (1920, 1080), "Decoded timeline")
                    count, last = count + 1, pts
                    if j == len(g["frames"]) or g["frames"][j]["frame"] != i:
                        continue
                    meta = next(expected)
                    c.require(pts == meta["source_pts"], "Selected PTS")
                    img = f.to_ndarray(format="bgr24")
                    c.require(type(img) is c.np.ndarray and img.shape == c.SHAPE
                              and img.dtype == c.np.uint8 and img.flags.c_contiguous
                              and c.sha(img) == meta["pixel_sha256"], "Decoded pixels")
                    j += 1
                    yield meta, img
                c.require(count == g["frame_count"] and j == len(g["frames"]), "Incomplete decode")
            finally:
                close = getattr(stream, "close", None)
                if close is not None:
                    close()


def _guard(cuda):
    free, total = cuda.mem_get_info()
    if not (1.5*GIB <= free <= total and cuda.max_memory_reserved() <= 6*GIB
            and total-free <= 8*GIB):
        raise RuntimeError("CUDA budget exceeded")


class _Backend:
    """C2AP start/decode/close interface. Dependencies have no live defaults."""
    def __init__(self, arm, deps):
        from evaluation import c2ao as a

        a.require(arm in a.ARMS, "Unknown checkpoint")
        self.arm, self.declared = arm, a.CFG["arms"][arm]
        self.deps = deps
        self.model = None
        self.active = self.gpu = False

    def start(self):
        from evaluation import c2ap as c

        if not _SLOT.acquire(blocking=False):
            raise RuntimeError("An adapter is already active")
        self.active = True
        try:
            d = self.deps
            tr, torch = d.trial, d.torch
            c.require(d.device.type in ("cpu", "cuda") and tr.torch is torch, "Runtime mismatch")
            c.require((tr.UPSTREAM, tr.HEAD_SHA, tr.WEIGHTS_SHA) == (UPSTREAM, HEAD, BASE),
                      "Factory pin drift")
            data = d.checkpoint_bytes(self.arm)
            c.require(type(data) is bytes and c.sha(data) == c.a.CFG["arms"][self.arm]
                      == self.declared, "Trained checkpoint pin")
            # Original factory verifies upstream git revision, YOLOXHead path,
            # source SHA and COCO bytes before its own strict base load.
            if d.device.type == "cuda":
                self.gpu = True
                _guard(torch.cuda)
                tr.init_gpu()
                _guard(torch.cuda)
            self.model = tr.create_model(d.upstream, d.base, full_positive=self.arm == "AL-complete")
            state = torch.load(BytesIO(data), map_location="cpu", weights_only=True)
            expected = self.model.state_dict()
            c.require(isinstance(state, dict) and state.keys() == expected.keys()
                      and all(torch.is_tensor(v) and v.shape == expected[k].shape
                              and v.dtype == expected[k].dtype for k, v in state.items()),
                      "Invalid trained state dictionary")
            self.model.load_state_dict(state, strict=True)
            del expected, state, data
            self.model.eval()
            self.model.to(d.device)
            if self.gpu:
                _guard(torch.cuda)
        except BaseException:
            self.close()
            raise

    def decode(self, tile):
        from evaluation import c2ap as c

        c.require(self.active and self.model is not None, "Inactive backend")
        c.require(tile.shape == (3, 640, 640) and tile.dtype == c.np.float32, "Expected CHW float32")
        torch = self.deps.torch
        if self.gpu:
            _guard(torch.cuda)
        with torch.no_grad():
            x = torch.from_numpy(c.np.ascontiguousarray(tile)).to(self.deps.device, dtype=torch.float32)[None]
            with (torch.autocast(device_type="cuda", dtype=torch.float16) if self.gpu else nullcontext()):
                batch = self.model(x)
            c.require(torch.is_tensor(batch) and tuple(batch.shape) == (1, 8400, 6), "Wrong batch shape")
            raw = batch[0].float().cpu().numpy()
        if self.gpu:
            _guard(torch.cuda)
        c.require(raw.dtype == c.np.float32 and c.np.isfinite(raw).all(), "Invalid decoded values")
        return raw

    def close(self):
        if not self.active:
            return
        self.active = False
        try:
            model, self.model = self.model, None
            del model
            if self.gpu:
                self.deps.torch.cuda.empty_cache()
        finally:
            self.gpu = False
            _SLOT.release()


if __name__ == "__main__":
    main()
