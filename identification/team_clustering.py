"""Discover two unordered kit prototypes from a matrix of appearance vectors."""

import numpy as np


METHODS = ("kmeans", "robust", "gmm", "spectral", "density", "extra")


def _matrix(x):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or not x.shape[1] or not np.isfinite(x).all():
        raise ValueError("Expected finite (N,D) features")
    return x


def distances(X, centers, metric="euclidean", samples=None):
    """Return (N,2) dissimilarities. Supply calibration samples for Mahalanobis."""
    x, c = _matrix(X), _matrix(centers)
    if c.shape != (2, x.shape[1]):
        raise ValueError("Expected two prototypes in the same feature space")
    if metric == "euclidean":
        return np.linalg.norm(x[:, None] - c, axis=2)
    if metric == "cosine":
        norms = np.outer(np.linalg.norm(x, axis=1), np.linalg.norm(c, axis=1))
        sim = np.divide(x @ c.T, norms, out=np.zeros_like(norms), where=norms > 0)
        return 1 - np.clip(sim, -1, 1)
    if metric == "bhattacharyya":
        def roots(a):
            mass = a.sum(axis=1, keepdims=True)
            if np.any(a < 0) or np.any(mass <= 0):
                raise ValueError("Expected nonnegative histograms with positive mass")
            return np.sqrt(a / mass)
        return -np.log(np.clip(roots(x) @ roots(c).T, 1e-15, 1))
    if metric == "mahalanobis":
        training = x if samples is None else _matrix(samples)
        if training.shape[1] != x.shape[1]:
            raise ValueError("Calibration feature dimensions differ")
        # Within-team covariance avoids penalizing the axis separating the kits.
        labels = distances(training, c).argmin(axis=1)
        residual = training - c[labels]
        cov = residual.T @ residual / max(1, len(training))
        cov += np.eye(len(cov)) * max(1e-8, .05 * np.trace(cov) / len(cov))
        chol = np.linalg.cholesky(cov)
        delta = (x[:, None] - c).reshape(-1, x.shape[1])
        return np.linalg.norm(np.linalg.solve(chol, delta.T), axis=0).reshape(-1, 2)
    raise ValueError(f"Unknown distance {metric}")


def _lloyd(x, k=2, trim=False):
    """Seed with squared-distance sampling, refit on the closest retained rows."""
    rng = np.random.default_rng(0)
    best, cost = None, np.inf
    count = max(2*k, int(.85*len(x))) if trim else len(x)
    # An isolated outlier can monopolize the second K-means++ draw.
    # Restrict half of the robust starts to the central sample by median radius.
    pool = x
    if trim:
        radius = np.linalg.norm(x - np.median(x, axis=0), axis=1)
        pool = x[radius <= np.partition(radius, count-1)[count-1]]
    for attempt in range(8):
        seeds = pool if attempt < 4 else x
        centers = [seeds[rng.integers(len(seeds))]]
        while len(centers) < k:
            sq = ((seeds[:, None] - centers)**2).sum(axis=2).min(axis=1)
            if sq.sum() == 0:
                break
            centers.append(seeds[rng.choice(len(seeds), p=sq/sq.sum())])
        if len(centers) < k:
            continue
        centers = np.array(centers)
        for _ in range(40):
            sq = ((x[:, None] - centers)**2).sum(axis=2)
            errors = sq.min(axis=1)
            labels = sq.argmin(axis=1)
            if trim:
                labels[errors > np.partition(errors, count-1)[count-1]] = -1
            groups = [x[labels == i] for i in range(k)]
            if any(len(group) == 0 for group in groups):
                break
            updated = np.array([group.mean(axis=0) for group in groups])
            if np.allclose(centers, updated):
                loss = np.sort(errors)[:count].sum()
                if loss < cost and sum(len(g) >= 2 for g in groups) >= 2:
                    best, cost = labels, loss
                break
            centers = updated
    return best


def _mixture(x, labels):
    """Two-component diagonal Gaussian EM with a per-channel variance floor."""
    weights = np.eye(2)[labels]
    floor = np.maximum(1e-8, .001*x.var(axis=0))
    for _ in range(50):
        mass = weights.sum(axis=0)
        if mass.min() < 1.5:
            return None
        centers = (weights.T @ x) / mass[:, None]
        sq = (x[:, None] - centers)**2
        var = np.maximum(floor, (weights[..., None]*sq).sum(axis=0)/mass[:, None])
        logp = np.log(mass) - .5*(sq/var + np.log(var)).sum(axis=2)
        p = np.exp(logp - logp.max(axis=1, keepdims=True))
        updated = p / p.sum(axis=1, keepdims=True)
        if np.allclose(updated, weights):
            break
        weights = updated
    return centers


def _graph_labels(x, spectral):
    # Bound dense eigensolve and neighbourhood storage for long clips.
    gram = x @ x.T
    norms = gram.diagonal()
    sq = np.maximum(0., norms[:, None]+norms[None, :]-2*gram)
    neighbors = np.partition(sq, 1, axis=1)[:, 1]
    radius2 = max(1e-12, 4*np.quantile(neighbors, .75))
    if spectral:
        kernel = np.exp(-.5*sq/radius2)
        degree = np.sqrt(kernel.sum(axis=1))
        _, vectors = np.linalg.eigh(kernel / np.outer(degree, degree))
        embedding = vectors[:, -2:]
        return _lloyd(embedding/np.maximum(np.linalg.norm(embedding, axis=1, keepdims=True), 1e-12))

    # Radius-connected components, equivalent to DBSCAN with min_samples=2.
    near = sq <= radius2
    labels = np.full(len(x), -1, dtype=int)
    for start in range(len(x)):
        if labels[start] >= 0 or near[start].sum() < 2:
            continue
        labels[start] = start
        stack = [start]
        while stack:
            new = np.flatnonzero(near[stack.pop()] & (labels < 0))
            labels[new] = start
            stack.extend(new)
    return labels


def fit(X, method="robust"):
    """Fit (N,D) vectors to (2,D) centers, or abstain without repeated support.

    Callers control track weighting and alignment with previous prototypes.
    The extra-cluster method keeps the two most populated groups.
    """
    if method not in METHODS:
        raise ValueError(f"Unknown clustering method {method}")
    if np.asarray(X).size == 0:
        return None
    x = _matrix(X)
    if len(x) < 4:
        return None
    if method in ("spectral", "density"):
        if len(x) > 384:
            x = x[np.linspace(0, len(x)-1, 384, dtype=int)]
        labels = _graph_labels(x, method == "spectral")
    else:
        labels = _lloyd(x, k=3 if method == "extra" else 2, trim=method == "robust")
    if labels is None:
        return None
    if method == "gmm":
        centers = _mixture(x, labels)
    else:
        keys, sizes = np.unique(labels[labels >= 0], return_counts=True)
        if (sizes >= 2).sum() < 2:
            return None
        winners = keys[np.argsort(-sizes, kind="stable")[:2]]
        centers = np.array([x[labels == i].mean(axis=0) for i in winners])
    if centers is None or np.allclose(*centers):
        return None
    return centers
