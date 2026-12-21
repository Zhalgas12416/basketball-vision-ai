"""Independent active-player probability proxy. No team or jersey evidence."""
import cv2
import numpy as np

from identification.uniform_features import region_box

CUES = ("floor", "perspective", "court", "scale", "motion", "uniform")
GEOMETRY_DIM = 13
VARIANTS = ("geometry", "appearance", "combined")


def _cue_values(signals, keys):
    return [float(signals[k]) if signals.get(k) is not None else .5 for k in keys] + [
        float(signals.get(k) is None) for k in keys]


def _image_features(rgb, box):
    """Scale-independent descriptors from the same native shirt and shorts bands."""
    patches = []
    h, w = rgb.shape[:2]
    for region in ("adaptive", "shorts"):
        x, y, r, b = region_box(box, region)
        x, y, r, b = max(0, x), max(0, y), min(w, r), min(h, b)
        if r-x < 4 or b-y < 4:
            patches.append(None)
        else:
            patches.append(cv2.cvtColor(rgb[y:b, x:r], cv2.COLOR_RGB2HSV))
    result = []
    for patch in patches:
        if patch is None:
            result.extend([.5]*7+[1.])
            continue
        sat, val = patch[:, :, 1].astype(float)/255., patch[:, :, 2].astype(float)/255.
        result.extend([float(sat.mean()), float(val.mean()), float(val.std()),
                       float((val < .20).mean()), float(((val > .72) & (sat < .20)).mean()),
                       float(((sat < .22) & (val > .20)).mean()), float((sat > .35).mean()), 0.])
    # Directional contrast and spatial repetition in an achromatic torso.
    # A vertical stripe changes intensity along x, but remains coherent along y.
    top = patches[0]
    if top is None:
        return result+[0., 0., 0., 0.]
    gray = top[:, :, 2].astype(float)/255.
    gray = cv2.resize(gray, (24, 32), interpolation=cv2.INTER_AREA)
    xdiff, ydiff = np.diff(gray, axis=1), np.diff(gray, axis=0)
    profile = gray.mean(axis=0)
    span = np.quantile(profile, .9)-np.quantile(profile, .1)
    repeat = float(np.abs(np.diff(profile)).mean())
    return result+[float(np.abs(xdiff).mean()), float(np.abs(ydiff).mean()),
                   float(span), repeat]


def role_features(rgb, box, signals):
    """(H,W,3) RGB + native xyxy and optional cue dict -> (D,) finite vector."""
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("Expected uint8 RGB image")
    signals = {} if signals is None else signals
    x, y, r, b = map(float, box)
    if not np.isfinite((x,y,r,b)).all() or r-x <= 0 or b-y <= 0:
        raise ValueError("Invalid xyxy")
    geometry = _cue_values(signals, CUES[:-1])+[
        (b-y)/rgb.shape[0], min(2., (r-x)/(b-y)), b/rgb.shape[0]]
    appearance = _cue_values(signals, CUES[-1:])+_image_features(rgb, box)
    return np.asarray(geometry+appearance, dtype=float)


def _columns(variant, dimension):
    if variant not in VARIANTS:
        raise ValueError("Unknown role feature variant")
    if dimension != GEOMETRY_DIM+22:
        raise ValueError("Unexpected role feature dimension")
    if variant == "geometry":
        return np.arange(GEOMETRY_DIM)
    if variant == "appearance":
        return np.arange(GEOMETRY_DIM, dimension)
    return np.arange(dimension)


def _sigmoid(v):
    return 1/(1+np.exp(-np.clip(v, -40, 40)))


def fit_role(X, y, variant="combined", regularization=.1):
    """Fit regularized logistic regression. X is (N,D), y is (N,) binary."""
    X, y = np.asarray(X,float), np.asarray(y,float)
    if X.ndim!=2 or y.shape!=(len(X),) or set(y)!={0.,1.} or not np.isfinite(X).all():
        raise ValueError("Need finite observations from both roles")
    if regularization <= 0 or not np.isfinite(regularization):
        raise ValueError("Expected positive regularization")
    columns = _columns(variant, X.shape[1])
    x = X[:,columns]
    mean, scale = x.mean(0), np.maximum(.05, x.std(0))
    z = np.c_[np.ones(len(x)),(x-mean)/scale]
    penalty = np.r_[0.,np.full(len(columns),regularization)]
    w = np.zeros(z.shape[1])
    for _ in range(50):
        p = _sigmoid(z@w)
        gradient = z.T@(p-y)/len(z)+penalty*w
        hessian = (z.T*(p*(1-p)))@z/len(z)+np.diag(penalty+1e-8)
        step = np.linalg.solve(hessian,gradient)
        w -= step
        if np.linalg.norm(step)<1e-8:
            break
    return dict(variant=variant, columns=columns.tolist(), mean=mean.tolist(),
                scale=scale.tolist(), weights=w.tolist(), regularization=regularization)


def score_role(model, X):
    """JSON-safe fitted model and (N,D) feature matrix -> (N,) scores."""
    x = np.asarray(X,float)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("Expected finite feature matrix")
    columns = _columns(model["variant"],x.shape[1])
    if not np.array_equal(columns,model["columns"]):
        raise ValueError("Role model feature mismatch")
    z = (x[:,columns]-model["mean"])/model["scale"]
    w = np.asarray(model["weights"])
    return _sigmoid(w[0]+z@w[1:])



def features_for_rows(rows, clips, *, include_texture=False):
    """Aligned role matrix for the original team_data.load_rows observations."""
    from collections import defaultdict
    from PIL import Image
    from adapters.active_player import cues
    from adapters.base_tracker import Observation
    from adapters.player_cues import MotionSupport

    if include_texture:
        from identification.role_texture import texture_features

    frames = defaultdict(list)
    for i,r in enumerate(rows):
        frames[r["clip_id"],r["frame_id"]].append(i)
    features = [None]*len(rows)
    texture = [None]*len(rows) if include_texture else None
    for clip,clip_frames in clips.items():
        motion = MotionSupport()
        for fid,(timestamp,path,_) in sorted(clip_frames.items()):
            indices=frames.get((clip,fid),[])
            people = [Observation(clip,fid,timestamp,"player",rows[i]["box"],
                                  "yolox",temp_track_id=rows[i]["temp_track_id"]) for i in indices]
            if not people:
                motion.update(timestamp,[],[])
                continue
            with Image.open(path) as source:
                image=source.convert("RGB")
            rgb=np.asarray(image)
            signals=cues(image,image.size,people,timestamp,motion)
            for i,p,signal in zip(indices,people,signals):
                features[i]=role_features(rgb,p.bbox_xyxy,signal)
                if texture is not None:
                    texture[i] = texture_features(rgb, p.bbox_xyxy)
    if any(x is None for x in features):
        raise ValueError("Missing role frame")
    if texture is not None:
        return np.asarray(features), np.asarray(texture)
    return np.asarray(features)
