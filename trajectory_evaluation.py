"""Frame-aligned scoring. Distances are conditional on coverage, hits are counts."""
from time import perf_counter

import numpy as np

from configs.trajectory import TOLERANCE

from geometry.trajectory import reconstruct


def _finite(xy):
    return np.isfinite(xy).all(axis=1)


def _rate(count, n):
    return float(count / n) if n else None


def _errors(pred, truth, mask):
    n = int(mask.sum())
    use = mask & _finite(pred)
    d = np.linalg.norm(pred[use] - truth[use], axis=1)
    return dict(n=n, covered=len(d), coverage=_rate(len(d), n),
                hits=int((d <= TOLERANCE).sum()),
                mean_px=float(d.mean()) if d.size else None,
                median_px=float(np.median(d)) if d.size else None,
                p95_px=float(np.percentile(d, 95)) if d.size else None,
                rmse_px=float(np.sqrt(np.mean(d**2))) if d.size else None)


def _holdout(valid, continuous, length):
    """Hide disjoint runs with two measured anchors and six frames between runs."""
    mask = np.zeros_like(valid)
    start = 1
    while start + length < len(mask):
        end = start + length
        if valid[start-1:end+1].all() and continuous[start-1:end].all():
            mask[start:end] = True
            start = end + 6
        else:
            start += 1
    return mask


def _paired(t, delta):
    """Resample one-second blocks, weighting each scored frame equally."""
    result = dict(paired_n=len(delta), paired_mean_delta_px=None,
                  delta_low_px=None, delta_high_px=None)
    if not len(delta):
        return result
    result['paired_mean_delta_px'] = float(delta.mean())
    _, ids = np.unique(np.floor(t), return_inverse=True)
    counts = np.bincount(ids)
    if len(counts) >= 4:
        sums = np.bincount(ids, weights=delta)
        draws = np.random.default_rng(7).integers(len(counts), size=(500, len(counts)))
        means = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
        low, high = np.percentile(means, [2.5, 97.5])
        result.update(delta_low_px=float(low), delta_high_px=float(high))
    return result


def _calibration(diff, cov):
    valid = np.isfinite(cov).all(axis=(1, 2))
    diff, cov = diff[valid], cov[valid]
    positive = np.linalg.eigvalsh(cov)[:, 0] > 0
    diff, cov = diff[positive], cov[positive]
    # A 95% Gaussian ellipse has squared Mahalanobis radius chi2(2).ppf(.95).
    z = np.linalg.solve(cov, diff[..., None])[..., 0]
    d2 = (diff * z).sum(axis=1)
    return dict(cov_n=len(d2), ellipse95_coverage=_rate((d2 <= 5.991465).sum(), len(d2)),
                mean_mahalanobis_sq=float(d2.mean()) if len(d2) else None)


def evaluate(t, xy, truth, methods, options):
    """Return one flat row per method. All coverage rates are fractions.

    Input coordinates are N x 2 with missing values represented by NaN.
    Only the original reconstruction is timed. Replays never see hidden xy.
    """
    t, xy, truth = (np.asarray(a, dtype=float) for a in (t, xy, truth))
    if t.ndim != 1 or xy.shape != (len(t), 2) or truth.shape != xy.shape:
        raise ValueError("expected t (N,), xy and truth (N,2)")
    dt = np.diff(t)
    if not np.isfinite(t).all() or (dt <= 0).any():
        raise ValueError("timestamps must be finite and strictly increasing")
    labeled, seen = _finite(truth), _finite(xy)
    observed = labeled & seen
    raw_error = np.linalg.norm(xy - truth, axis=1)
    bad = observed & (raw_error > TOLERANCE)
    good = observed & ~bad
    continuous = dt <= 1.5 * np.median(dt) if len(dt) else np.zeros(0, bool)
    gaps = {k: _holdout(observed, continuous, k) for k in (1, 3, 6)}
    # Measure the displacement from constant-velocity extrapolation at the turn.
    abrupt = np.zeros_like(labeled)
    velocity = np.diff(truth, axis=0) / dt[:, None]
    jump = np.linalg.norm(np.diff(velocity, axis=0), axis=1) * dt[1:]
    abrupt[1:-1] = continuous[1:] & continuous[:-1] & (jump > 8)

    times = {method: [] for method in methods}
    results = {}
    for _ in range(5):
        for method in times:
            start = perf_counter()
            result = reconstruct(t, xy, method, **options)
            times[method].append(perf_counter() - start)
            results[method] = result

    rows = []
    for method, result in results.items():
        pred = result['xy']
        accepted = result['accepted']
        covered = labeled & _finite(pred)
        common = covered & seen
        err = np.linalg.norm(pred - truth, axis=1)
        elapsed = float(np.median(times[method]))
        row = dict(method=method, **_errors(pred, truth, labeled),
                   raw_coverage=_rate(observed.sum(), labeled.sum()),
                   misplaced=int((covered & (err > TOLERANCE)).sum()),
                   raw_outliers=int(bad.sum()), rejected_outliers=int((bad & ~accepted).sum()),
                   outlier_rejection_rate=_rate((bad & ~accepted).sum(), bad.sum()),
                   misplacement_rate=_rate((covered & (err > TOLERANCE)).sum(), covered.sum()),
                   good_rejection_rate=_rate((good & ~accepted).sum(), good.sum()),
                   rejected_good=int((good & ~accepted).sum()),
                   elapsed_ms=elapsed * 1000, fps=_rate(len(t), elapsed),
                   min_ms=min(times[method]) * 1000, max_ms=max(times[method]) * 1000)
        row.update(_paired((t - t[:1])[common], err[common] - raw_error[common]))
        row.update(_calibration((pred - truth)[covered], result['cov'][covered]))
        for key in ('velocity', 'acceleration'):
            a = result[key]
            use = continuous & _finite(a)[1:] & _finite(a)[:-1]
            change = np.linalg.norm(np.diff(a, axis=0)[use], axis=1)
            row[key + '_step_n'] = len(change)
            row[key + '_step_p95'] = float(np.percentile(change, 95)) if len(change) else None
        for name, mask in [('natural', labeled & ~seen), ('abrupt', abrupt),
                           ('outlier', bad), ('good', good)]:
            row.update({f'{name}_{k}': v for k, v in _errors(pred, truth, mask).items()})
        for length, mask in gaps.items():
            masked = xy.copy()
            masked[mask] = np.nan
            replay = reconstruct(t, masked, method, **options)['xy'] if mask.any() else pred
            row.update({f'gap{length}_{k}': v for k, v in _errors(replay, truth, mask).items()})
        rows.append(row)
    return rows


def synthetic(methods, options):
    """Deterministic 30 Hz parabolic arcs with impacts, noise, misses and false detections."""
    frames = np.arange(181)
    t = frames / 30
    phase = frames % 30
    truth = np.column_stack((100 + frames * 5, 540 - .45 * phase * (30 - phase)))
    xy = truth + np.random.default_rng(13).normal(0, 2, truth.shape)
    xy[[18, 59, 60, 61, 105, 106, 107, 108, 109, 110]] = np.nan
    xy[[12, 42, 89, 132, 171]] += [90, -65]
    return evaluate(t, xy, truth, methods, options)
