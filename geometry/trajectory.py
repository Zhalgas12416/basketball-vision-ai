"""Reconstruct a single image-space track without modifying its detections."""

import numpy as np

from configs.trajectory import BRIDGE_ACCEL, BRIDGE_SIGMA, DEFAULTS, MAX_BRIDGE_SPEED, METHODS


def _baseline(t, z, method, gap):
    pos = z.copy()
    valid = np.flatnonzero(np.isfinite(z[:, 0]))
    labels = np.where(np.isfinite(z[:, 0]), "DETECTED", "MISSING").astype("U12")
    vel = np.full_like(z, np.nan)
    acc = vel.copy()
    if method != "raw":
        for a, b in zip(valid, valid[1:]):
            dt = t[b] - t[a]
            if b > a + 1 and dt <= gap:
                frac = (t[a+1:b] - t[a]) / dt
                pos[a+1:b] = z[a] + frac[:, None] * (z[b] - z[a])
                labels[a+1:b] = "INTERPOLATED"

    rows = np.flatnonzero(np.isfinite(pos[:, 0]))
    cuts = np.flatnonzero((np.diff(rows) > 1) | (np.diff(t[rows]) > gap))
    for block in np.split(rows, cuts + 1):
        if len(block) < 2:
            continue
        edge = 2 if len(block) >= 3 else 1
        vel[block] = np.gradient(pos[block], t[block], axis=0, edge_order=edge)
        if len(block) >= 3:
            acc[block] = np.gradient(vel[block], t[block], axis=0, edge_order=edge)
        if method == "savgol":
            # Fit to actual observations, never count gap fills as new evidence.
            obs = block[np.isfinite(z[block, 0])]
            if len(obs) < 3:
                continue
            for i in block:
                left = np.clip(np.searchsorted(obs, i) - 3, 0, max(0, len(obs) - 7))
                ids = obs[left:left+7]
                u = t[ids] - t[i]
                design = np.column_stack((np.ones_like(u), u, u*u/2))
                pos[i], vel[i], acc[i] = np.linalg.lstsq(design, z[ids], rcond=None)[0]
            labels[obs] = "SMOOTHED"
    return pos, vel, acc, labels


def _motion(dt, order, process):
    # Integrated white acceleration (CV) or jerk (CA). CV velocity noise
    # scales over 1/30 s, CA acceleration noise over 1/3 s.
    d = dt
    if order == 2:
        f = np.array([[1., d], [0., 1.]])
        q = np.array([[d**3/3, d*d/2], [d*d/2, d]])
        return f, q * (process**2 / 30)
    f = np.array([[1., d, d*d/2], [0., 1., d], [0., 0., 1.]])
    q = np.array([[d**5/20, d**4/8, d**3/6],
                  [d**4/8, d**3/3, d*d/2],
                  [d**3/6, d*d/2, d]])
    return f, q * (process**2 * 3)


def _turns(t, z, sigma, gap):
    """Find supported changes in velocity without treating spikes as pivots."""
    turns = np.zeros(len(t), bool)
    a, b, c, d, e = np.lib.stride_tricks.sliding_window_view(
        np.flatnonzero(np.isfinite(z[:, 0])), 5
    ).T
    before = (z[b] - z[a]) * ((t[c] - t[b]) / (t[b] - t[a]))[:, None]
    after = (z[e] - z[d]) * ((t[d] - t[c]) / (t[e] - t[d]))[:, None]
    norm = lambda x: np.linalg.norm(x, axis=1)
    turns[c] = ((t[e] - t[a] <= 2 * gap)
                & (norm(z[b] + before - z[c]) < 5*sigma)
                & (norm(z[d] - after - z[c]) < 5*sigma)
                & (norm(before - after) > 5*sigma)
                & ((before * after).sum(axis=1) < 0.65 * norm(before) * norm(after)))
    return turns


def _filter(t, z, method, present, gap, sigma, process, gate, max_std):
    # Both image axes share isotropic noise, cadence and accept/reject decisions.
    # Store the same covariance once and solve the two state columns together.
    n = len(t)
    k = 2 if method == "cv" else 3
    x = np.full((n, k, 2), np.nan)
    p = np.full((n, k, k), np.nan)
    labels = np.full(n, "MISSING", dtype="U12")
    accepted = np.zeros(n, bool)
    turns = np.zeros(n, bool)
    if method == "hybrid" and present.sum() >= 5:
        turns = _turns(t, z, sigma, gap)
    initial = np.diag([sigma**2, 1500.**2, process**2][:k])
    last = None
    count = 0
    for i in range(n):
        if last is None or t[i] - t[last] > gap or turns[i]:
            if present[i]:
                x[i] = 0
                x[i, 0] = z[i]
                p[i] = initial
                accepted[i] = True
                labels[i] = "DETECTED"
                last, count = i, 1
            continue

        f, q = _motion(t[i] - t[i-1], k, process)
        x[i] = f @ x[i-1]
        p[i] = f @ p[i-1] @ f.T + q
        residual = z[i] - x[i, 0]
        s = p[i, 0, 0] + sigma**2
        if present[i] and residual @ residual <= gate*s:
            gain = p[i, :, 0] / s
            x[i] += gain[:, None] * residual
            p[i] -= np.outer(gain, p[i, 0])
            labels[i] = "SMOOTHED"
            accepted[i] = True
            last = i
            count += 1
        elif count >= 2 and p[i, 0, 0] <= max_std**2:
            labels[i] = "PREDICTED"

    if method in ("rts", "hybrid"):
        right = None
        for i in reversed(range(n)):
            if labels[i] == "MISSING":
                right = None
                continue
            start = labels[i] == "DETECTED"
            if right is not None and t[right] - t[i] <= gap:
                f, q = _motion(t[i+1] - t[i], k, process)
                prior = f @ p[i] @ f.T + q
                gain = np.linalg.solve(prior, f @ p[i]).T
                x[i] += gain @ (x[i+1] - f @ x[i])
                p[i] += gain @ (p[i+1] - prior) @ gain.T
                labels[i] = "SMOOTHED" if accepted[i] else "INTERPOLATED"
            elif not accepted[i]:
                right = None
            if accepted[i]:
                right = None if start else i

    missing = labels == "MISSING"
    x[missing] = np.nan
    variance = np.maximum(p[:, 0, 0], 0)
    variance[missing] = np.nan
    acc = x[:, 2] if k == 3 else np.full_like(z, np.nan)
    return x[:, 0], x[:, 1], acc, variance, labels, accepted


def reconstruct(t, xy, method="hybrid", *, max_gap=DEFAULTS["max_gap"],
                sigma=DEFAULTS["sigma"], process=DEFAULTS["process"],
                gate=DEFAULTS["gate"], max_std=DEFAULTS["max_std"]):
    """Map increasing seconds (N,) and native pixels (N,2) to aligned arrays.

    A nonfinite coordinate marks the whole observation missing. Derivatives use
    pixels/s and pixels/s². Covariance in pixels² describes model uncertainty,
    unavailable for baselines. CV does not estimate acceleration. RTS smooths
    CA estimates offline. Hybrid restarts that smoother at supported turns.
    """
    t = np.asarray(t, float)
    z = np.array(xy, dtype=float, copy=True)
    if t.ndim != 1 or z.shape != (len(t), 2):
        raise ValueError("expected times (N,) and coordinates (N,2)")
    if not np.isfinite(t).all() or (np.diff(t) <= 0).any():
        raise ValueError("timestamps must be finite and strictly increasing")
    if method not in METHODS:
        raise ValueError(f"unknown trajectory method {method!r}")
    if not all(np.isfinite(v) and v > 0 for v in (sigma, process, gate, max_std)):
        raise ValueError("sigma, process, gate and max_std must be finite and positive")
    if not np.isfinite(max_gap) or max_gap < 0:
        raise ValueError("max_gap must be finite and nonnegative")
    present = np.isfinite(z).all(axis=1)
    z[~present] = np.nan
    if method == "bridge":
        # Conditional variance with independent endpoint noise and a constant
        # unknown acceleration within the gap. No one-sided extrapolation.
        accepted = present
        variance = np.where(present, BRIDGE_SIGMA**2, np.nan)
        anchors = np.flatnonzero(present)
        filled = z.copy()
        for a, b in zip(anchors, anchors[1:]):
            dt = t[b]-t[a]
            if b == a+1 or dt > max_gap or np.linalg.norm(z[b]-z[a]) > MAX_BRIDGE_SPEED*dt:
                continue
            ids = np.arange(a+1, b)
            f = (t[ids]-t[a])/dt
            var = BRIDGE_SIGMA**2*((1-f)**2+f**2) + (.5*BRIDGE_ACCEL*dt**2*f*(1-f))**2
            if np.max(var) <= max_std**2:
                filled[ids] = z[a] + f[:, None]*(z[b]-z[a])
                variance[ids] = var
        pos, vel, acc, labels = _baseline(t, filled, "raw", max_gap)
        labels[~present & np.isfinite(variance)] = "INTERPOLATED"
    elif method in ("raw", "linear", "savgol"):
        pos, vel, acc, labels = _baseline(t, z, method, max_gap)
        variance = np.full(len(t), np.nan)
        accepted = present
    else:
        pos, vel, acc, variance, labels, accepted = _filter(
            t, z, method, present, max_gap, sigma, process, gate, max_std)
        if method == "gap_ca":
            # Use the CA state for derivatives and bounded coasting only.
            # A reported measurement has sensor variance, not posterior variance.
            pos[accepted] = z[accepted]
            variance[accepted] = sigma**2
            labels[accepted] = "DETECTED"
    return dict(xy=pos, velocity=vel, acceleration=acc,
                cov=variance[:, None, None] * np.eye(2),
                provenance=labels, accepted=accepted)
