"""Conservative bright-print reader for dark jerseys. No footage-derived templates."""

import cv2
import numpy as np


def _normalize(image):
    vector = cv2.resize(image.astype(np.float32), (16, 28)).ravel()
    vector -= vector.mean()
    return vector / max(float(np.linalg.norm(vector)), 1e-6)


def _library():
    glyphs = []
    for digit in range(10):
        for font in (cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX):
            for stroke in (8, 14, 20):
                ink = np.zeros((100, 100), np.uint8)
                cv2.putText(ink, str(digit), (15, 80), font, 3, 255, stroke, cv2.LINE_AA)
                for skew in (-.34, -.22, -.12, 0., .12, .22, .34):
                    transform = np.float32([[1, skew, -50*skew], [0, 1, 0]])
                    slanted = cv2.warpAffine(ink, transform, (100, 100))
                    # Blur models a narrow oblique glyph after width normalization.
                    for sigma in (4., 8.):
                        patch = cv2.GaussianBlur(slanted, (33, 19), sigma, sigmaY=4.)
                        x, y, w, h = cv2.boundingRect(np.uint8(patch > 85))
                        glyphs.append(_normalize(patch[y:y+h, x:x+w]))
    return np.stack(glyphs)


def _candidate(gray, height, level, templates):
    width = gray.shape[1]
    stats = cv2.connectedComponentsWithStats(np.uint8(gray > level))[2][1:]
    digits = []
    for x, y, w, h, area in stats.tolist():
        if not (max(10, .064*height) < h < .15*height and .13 < w/h < .90
                and .14*width < x+w/2 < .86*width and .11*height < y+h/2 < .30*height
                and .15 < area/(w*h) < .95):
            continue
        patch = gray[y:y+h, x:x+w]
        scores = np.einsum("ij,j->i", templates, _normalize(patch)).reshape(10, -1).max(1)
        runner, winner = scores.argsort()[-2:]
        digits.append((x, y, w, h, str(winner), float(scores[winner]),
                       float(scores[winner]-scores[runner])))
    if not 1 <= len(digits) <= 2:
        return None
    digits.sort()
    if len(digits) == 1:
        x, y, w, h = digits[0][:4]
        pad = round(.48*h)
        if min(x, width-x-w) < pad or w < 9 or h < 20 or w/h < .32:
            return None
        sides = np.hstack((gray[y:y+h, x-pad:x], gray[y:y+h, x+w:x+w+pad]))
        if (sides > level).mean() > .09:
            return None
    else:
        x, y, w, h = digits[0][:4]
        a, b, _, k = digits[1][:4]
        if not (-.15*h <= a-x-w <= .42*h and .7 < k/h < 1.4 and abs(y-b) <= .25*h):
            return None
    return min(d[5] for d in digits), min(d[6] for d in digits), "".join(d[4] for d in digits)


def build_reader(minimum=.86, margin=.05):
    """Read a native BGR (H,W,3) player crop. Confidence is a correlation."""
    templates = _library()

    def read(crop):
        height, width = crop.shape[:2]
        result = dict(number=None, confidence=0., method="synthetic_font", margin=0.)
        if height < 88 or width < 20:
            return result
        gray = cv2.cvtColor(crop[:int(.52*height)], cv2.COLOR_BGR2GRAY)
        if np.median(gray) > 110:
            return result
        votes = [_candidate(gray, height, k, templates) for k in (90, 100, 110, 120, 140)]
        candidates = [v for v in votes if v and v[0] >= minimum and v[1] >= margin]
        if len({v[2] for v in candidates}) == 1:
            score, gap, number = max(candidates)
            result.update(number=number, confidence=score, margin=gap)
        return result

    return read
