"""Predict a fixed-size search window using only earlier accepted ball centres."""

from dataclasses import replace
from math import ceil, hypot, isfinite

import numpy as np

from configs import config


class BallCrop:
    """One controller per clip. Plan a frame or SAM chunk, then observe its merged rows."""

    def __init__(self, seed, size):
        self.seed = tuple(seed)
        self.size = tuple(size)
        x, y, r, b = self.seed
        width, height = self.size
        if (any(type(n) is not int for n in self.seed + self.size)
                or not (0 <= x < r <= width and 0 <= y < b <= height)):
            raise ValueError("Initial ball crop must be inside the source frame")
        self.w, self.h = r - x, b - y
        self.last = None
        self.window = self.seed
        self.velocity = (0., 0.)
        self.started = None
        self.scan_index = 0
        self.mode = "seed"
        self.confirmed = False
        self.reference = None
        self.static_rejections = 0

    def filter_sam(self, frame, rows):
        """Suppress unchanged artwork before ranking candidates or deciding on fallback."""
        if self.reference is None:
            # Decoded frames are immutable here. Keep one CPU image for the clip.
            self.reference = frame.image
            return rows
        kept = []
        for row in rows:
            if row.source == "sam" and row.label == "basketball":
                # SAM boxes are already restored to integral source pixel edges.
                box = tuple(map(int, row.bbox_xyxy))
                current = np.asarray(frame.image.crop(box), dtype=np.int16)  # (h, w, 3)
                initial = np.asarray(self.reference.crop(box), dtype=np.int16)
                if np.abs(current - initial).mean() < config.CROP_MIN_RGB_CHANGE:
                    self.static_rejections += 1
                    continue
            kept.append(row)
        return kept

    def _recovery(self):
        # Alternate the starting play area with overlapping native-resolution tiles.
        width, height = self.size
        stride = 1 - config.CROP_TILE_OVERLAP
        nx = 1 + ceil((width - self.w) / (self.w * stride))
        ny = 1 + ceil((height - self.h) / (self.h * stride))
        index = self.scan_index
        self.scan_index += 1
        if index % 2 == 0:
            return self.seed
        j, i = divmod((index // 2) % (nx * ny), nx)
        x = round(i * (width - self.w) / max(1, nx - 1))
        y = round(j * (height - self.h) / max(1, ny - 1))
        return x, y, x + self.w, y + self.h

    def _predict(self, time):
        previous, u, v = self.last
        du, dv = self.velocity
        # Limit extrapolation to keep the last measurement inside the window.
        dt = min(time - previous, config.CROP_LEAD_S)
        dx = max(-self.w / 3, min(self.w / 3, du * dt))
        dy = max(-self.h / 3, min(self.h / 3, dv * dt))
        # A dead band avoids introducing camera motion for small detector jitter.
        left, top, right, bottom = self.window
        if (abs(u + dx - (left + right) / 2) <= self.w * config.CROP_CENTER_FRACTION / 2
                and abs(v + dy - (top + bottom) / 2) <= self.h * config.CROP_CENTER_FRACTION / 2):
            return self.window
        x = max(0, min(self.size[0] - self.w, round(u + dx - self.w / 2)))
        y = max(0, min(self.size[1] - self.h, round(v + dy - self.h / 2)))
        return x, y, x + self.w, y + self.h

    def plan(self, frames):
        """Freeze the forecast before inference. Never change tiles within a SAM session."""
        if not frames or any(f.image.size != self.size or not isfinite(f.timestamp_s) for f in frames):
            raise ValueError("Dynamic crop requires a fixed source size and finite timestamps")
        first = frames[0].timestamp_s
        if ((self.last and first <= self.last[0])
                or any(b.timestamp_s <= a.timestamp_s for a, b in zip(frames, frames[1:]))):
            raise ValueError("Dynamic crop forecasts require advancing timestamps")
        if self.started is None:
            self.started = first
        age = first - (self.last[0] if self.last else self.started)
        if age >= config.CROP_LOST_S:
            self.mode = "search"
            region = self._recovery()
        elif self.last is None:
            self.mode = "seed"
            region = self.seed
        elif len(frames) > 1 and not self.confirmed and self._inside_margin():
            # Don't move a whole chunk on one hit unless the ball is near an edge.
            self.mode = "hold"
            region = self.window
        else:
            self.mode = "follow"
            planned = []
            for f in frames:
                self.window = self._predict(f.timestamp_s)
                planned.append(replace(f, ball_roi=self.window))
            return tuple(planned)
        self.window = region
        return tuple(replace(f, ball_roi=region) for f in frames)

    def _inside_margin(self):
        _, u, v = self.last
        l, t, r, b = self.window
        return min((u-l)/self.w, (r-u)/self.w, (v-t)/self.h, (b-v)/self.h) > config.CROP_SINGLE_MARGIN

    def observe(self, ball):
        if ball.label != "basketball":
            raise ValueError("Expected one merged basketball observation")
        if ball.bbox_xyxy is None:
            return
        x, y, r, b = ball.bbox_xyxy
        u, v = (x + r) / 2, (y + b) / 2
        time = ball.timestamp_s
        self.velocity = (0., 0.)
        self.confirmed = False
        if self.last is not None:
            previous, px, py = self.last
            dt = time - previous
            if dt <= 0:
                raise ValueError("Ball measurements must advance in time")
            if dt < config.CROP_LOST_S:
                self.confirmed = True
                du, dv = (u - px) / dt, (v - py) / dt
                scale = config.CROP_MAX_SPEED_PX_S / max(config.CROP_MAX_SPEED_PX_S, hypot(du, dv))
                self.velocity = (du * scale, dv * scale)
        self.last = time, u, v
        self.scan_index = 0
