"""Map points between a flat court and a fixed camera view.

Coordinates are (X, Y) on the floor or (u, v) on the full image. Each H
maps its source plane to its destination plane using column vectors.
"""

import numpy as np


def _rows(values, width, name):
    rows = np.asarray(values, dtype=np.float64)
    if rows.ndim != 2 or rows.shape[1] != width or not np.isfinite(rows).all():
        raise ValueError(f"{name} must be a finite (N, {width}) array")
    return rows


def _matrix(H):
    H = np.asarray(H, dtype=np.float64)
    if H.shape != (3, 3) or not np.isfinite(H).all():
        raise ValueError("H must be a finite (3, 3) matrix")
    if np.linalg.matrix_rank(H) < 3:
        raise ValueError("H is singular or poorly conditioned")
    return H


def project_points(points, H):
    """Return (N, 2) destination coordinates, rejecting points near infinity."""
    points = _rows(points, 2, "points")
    H = _matrix(H)
    H = H / np.max(np.abs(H))  # Remove arbitrary global scale before multiplying.
    points_h = np.column_stack((points, np.ones(len(points))))  # (N, 3)
    projected_h = points_h @ H.T                              # (N, 3)
    w = projected_h[:, 2:3]                                   # (N, 1)
    # A relative cutoff gives the same decision for H and any scaled copy.
    scale = np.max(np.abs(projected_h), axis=1, keepdims=True)
    if not np.isfinite(projected_h).all() or np.any(np.abs(w) <= 1e-12 * scale):
        raise ValueError("Projection is undefined at or near the horizon")
    return projected_h[:, :2] / w                             # (N, 2)


def invert_homography(H):
    """Reverse the direction of the mapping, e.g. image pixels to floor metres."""
    return np.linalg.inv(_matrix(H))


def _normalize(points):
    """Move the centroid to zero and set mean distance to the origin to sqrt(2)."""
    center = points.mean(axis=0)                      # (2,)
    shifted = points - center                         # (N, 2)
    if np.linalg.matrix_rank(shifted) < 2:
        raise ValueError("Landmarks must span a plane")
    scale = np.sqrt(2) / np.hypot(shifted[:, 0], shifted[:, 1]).mean()
    T = np.array([[scale, 0, -scale * center[0]],
                  [0, scale, -scale * center[1]],
                  [0, 0, 1]])                         # (3, 3)
    return shifted * scale, T


def estimate_homography(src, dst):
    """Fit a source-to-destination H by normalized direct linear transformation.

    Pair at least four distinct landmarks by row. All pairs enter the fit.
    Keep independent points for checking the result with reprojection_errors.
    """
    src = _rows(src, 2, "src")
    dst = _rows(dst, 2, "dst")
    n = len(src)
    if n < 4 or len(dst) != n:
        raise ValueError("Supply at least four matched pairs of landmarks")
    if len(np.unique(src, axis=0)) != n or len(np.unique(dst, axis=0)) != n:
        raise ValueError("Landmarks must be distinct in each plane")

    xy, T_src = _normalize(src)
    uv, T_dst = _normalize(dst)
    p = np.column_stack((xy, np.ones(n)))             # (N, 3)
    # Each pair contributes h1.p - u*h3.p = 0 and h2.p - v*h3.p = 0.
    A = np.zeros((2 * n, 9))
    A[0::2, :3] = p
    A[1::2, 3:6] = p
    A[0::2, 6:] = -uv[:, 0:1] * p
    A[1::2, 6:] = -uv[:, 1:2] * p

    # With only eight rows, reduced SVD would drop the ninth right vector.
    _, singular, Vt = np.linalg.svd(A, full_matrices=(n == 4))
    if singular[7] <= 1e-12 * singular[0]:
        raise ValueError("Landmarks give fewer than eight independent constraints")
    H_normal = Vt[-1].reshape(3, 3)
    H = np.linalg.solve(T_dst, H_normal @ T_src)      # T_dst^-1 H_normal T_src
    # A valid homography may have a zero bottom-right entry.
    pivot = H.flat[np.argmax(np.abs(H))]
    divisor = H[2, 2] if abs(H[2, 2]) > 1e-12 * abs(pivot) else pivot
    return _matrix(H / divisor)


def reprojection_errors(src, dst, H):
    """Return the Euclidean error per pair, in destination units, shape (N,)."""
    predicted = project_points(src, H)                # (N, 2)
    dst = _rows(dst, 2, "dst")
    if predicted.shape != dst.shape:
        raise ValueError("Each source point needs one destination point")
    return np.linalg.norm(predicted - dst, axis=1)


def foot_points(boxes):
    """Estimate floor contact as the bottom centre of each (u1, v1, u2, v2) box."""
    boxes = _rows(boxes, 4, "boxes")
    if np.any(boxes[:, 2:] <= boxes[:, :2]):
        raise ValueError("Boxes must have positive width and height")
    middle = (boxes[:, 0] + boxes[:, 2]) / 2         # (N,)
    return np.column_stack((middle, boxes[:, 3]))     # (N, 2)
