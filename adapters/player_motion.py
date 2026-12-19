"""Native-image recovery primitives for player boxes, motion and appearance."""
import cv2
import numpy as np

from adapters.association import _assign


def assignment(costs, limit):
    """Gate (tracks, proposals) before maximizing matches then minimizing cost."""
    cost = np.asarray(costs, dtype=float)
    if not cost.size:
        return []
    if cost.ndim != 2 or np.isnan(limit):
        raise ValueError("Expected a cost matrix and a numeric gate")
    allowed = np.isfinite(cost) & (cost <= limit)
    if not allowed.any():
        return []
    # Scale valid costs to [0,2]. One miss then costs more than all valid links.
    viable = cost[allowed]
    scaled = viable / max(1., np.max(np.abs(viable)))
    matrix = np.full_like(cost, np.inf)
    matrix[allowed] = scaled - scaled.min()
    pairs = _assign(matrix, 2*len(cost)+1)  # proposal -> track
    return sorted((i,j) for j,i in pairs.items())


def _measurement(box):
    xy = np.asarray(box, dtype=float)
    if xy.shape != (4,) or not np.isfinite(xy).all() or (xy[2:] <= xy[:2]).any():
        raise ValueError("Expected finite xyxy with positive size")
    return np.r_[(xy[:2]+xy[2:])*.5, xy[2:]-xy[:2]]


class KalmanBox:
    """Independent position/velocity filters for cx, cy, width and height.

    All state and covariance blocks have shape (4,). Units are pixels and seconds.
    A missed detection only calls predict. A match then calls update at that time.
    """
    def __init__(self, box, t):
        if not np.isfinite(t):
            raise ValueError("Invalid time")
        self.t = t
        self.x = _measurement(box)
        self.velocity = np.zeros(4)
        self.xx = self._noise()
        self.xv = np.zeros(4)
        self.vv = (self.x[3]*np.array([2., 2., .6, .6]))**2

    def _noise(self):
        return np.maximum(1., self.x[3]*np.array([.035, .035, .06, .06]))**2

    def predict(self, t):
        dt = t-self.t
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("Timestamps must increase")
        self.t = t
        # F = [[1,dt],[0,1]]. Integrate white acceleration over the actual gap.
        q = (self.x[3]*np.array([2., 2., .6, .6]))**2
        self.xx += 2*dt*self.xv + dt**2*self.vv + q*dt**3/3
        self.xv += dt*self.vv + q*dt**2/2
        self.vv += q*dt
        self.x += self.velocity*dt
        self.x[2:] = np.maximum(self.x[2:], 1.)
        center, half = self.x[:2], self.x[2:]/2
        return np.r_[center-half, center+half].tolist()

    def mahalanobis(self, box):
        """Squared innovation distance in four measurement coordinates."""
        error = _measurement(box)-self.x
        return float(np.sum(error**2/(self.xx+self._noise())))

    def update(self, box):
        error = _measurement(box)-self.x
        variance = self.xx+self._noise()
        gain = self.xx/variance
        self.x += gain*error
        self.velocity += self.xv/variance*error
        self.vv -= self.xv**2/variance
        self.xv *= 1-gain
        self.xx *= 1-gain


def flow_box(prev_gray, gray, box):
    """Translate a box from consistent bidirectional LK points without extrapolation."""
    if (prev_gray.shape != gray.shape or gray.ndim != 2
            or gray.dtype != np.uint8 or prev_gray.dtype != np.uint8):
        raise ValueError("Expected aligned uint8 grayscale frames")
    x, y, w, h = _measurement(box)
    height, width = gray.shape
    pad = max(32, .4*h)
    left, top = max(0, int(x-w/2-pad)), max(0, int(y-h/2-pad))
    right, bottom = min(width, int(x+w/2+pad)), min(height, int(y+h/2+pad))
    if right-left < 16 or bottom-top < 16:
        return None, 0.
    prev = prev_gray[top:bottom, left:right]
    curr = gray[top:bottom, left:right]
    # Avoid background near box edges and nonrigid motion of legs.
    mask = np.zeros_like(prev)
    mask[max(0, int(y-.44*h)-top):max(0, int(y+.22*h)-top),
         max(0, int(x-.38*w)-left):max(0, int(x+.38*w)-left)] = 255
    seeds = cv2.goodFeaturesToTrack(prev, 40, .01, 5, mask=mask)  # (K,1,2)
    if seeds is None or len(seeds) < 5:
        return None, 0.
    opts = dict(winSize=(21, 21), maxLevel=2)
    points, ok, _ = cv2.calcOpticalFlowPyrLK(prev, curr, seeds, None, **opts)
    back, valid, _ = cv2.calcOpticalFlowPyrLK(curr, prev, points, None, **opts)
    error = np.linalg.norm((back-seeds)[:, 0], axis=1)
    keep = (ok[:, 0] == 1) & (valid[:, 0] == 1) & (error <= 1.5)
    if keep.sum() < 5:
        return None, 0.
    delta = (points-seeds)[keep, 0]
    residual = np.linalg.norm(delta-np.median(delta, axis=0), axis=1)
    inliers = delta[residual <= max(2., .03*h)]
    quality = len(inliers)/len(seeds)
    if len(inliers) < 5 or quality < .4:
        return None, 0.
    shift = np.median(inliers, axis=0)
    if np.linalg.norm(shift) > .4*h:
        return None, 0.
    result = np.asarray(box)+np.tile(shift, 2)
    if (result[:2] < 0).any() or (result[2:] > [width, height]).any():
        return None, 0.
    return result.tolist(), quality


def appearance(crop_bgr):
    """Return torso HSV histogram, grayscale template and ORB descriptors."""
    if crop_bgr.ndim != 3 or crop_bgr.shape[2] != 3 or crop_bgr.dtype != np.uint8 or not crop_bgr.size:
        raise ValueError("Expected nonempty uint8 BGR crop")
    image = cv2.resize(crop_bgr, (64, 128), interpolation=cv2.INTER_AREA)
    torso = image[19:83, 10:54]
    hsv = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [12, 4, 4], [0, 180, 0, 256, 0, 256])
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    orb = cv2.ORB_create(nfeatures=64, edgeThreshold=7, patchSize=15, nlevels=3)
    _, descriptors = orb.detectAndCompute(gray, None)
    return hist/hist.sum(), gray, descriptors


def distance(a, b, mode="hsv"):
    """Visual dissimilarity in [0, 1]. Missing ORB evidence abstains at cost 1."""
    if mode == "hsv":
        return cv2.compareHist(a[0], b[0], cv2.HISTCMP_BHATTACHARYYA)
    if mode == "template":
        if np.array_equal(a[1], b[1]):
            return 0.
        score = cv2.matchTemplate(a[1], b[1], cv2.TM_SQDIFF_NORMED)[0, 0]
        return float(np.clip(score, 0., 1.))
    if mode == "orb":
        left, right = a[2], b[2]
        if left is None or right is None:
            return 1.
        matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(left, right)
        return 1.-sum(m.distance <= 48 for m in matches)/max(len(left), len(right))
    raise ValueError("Expected hsv, template or orb")
