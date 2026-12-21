"""Opt-in foreground descriptors that preserve uniform-coloured pixels.

Accept native RGB (H,W,3) and xyxy box. Return circular HSV (3,) or None.
Weights reduce evidence; they never equate a particular colour with skin.
"""
import cv2
import numpy as np

from identification.uniform_features import region_box

VARIANTS = ("spatial_median", "soft_skin", "soft_background", "soft_joint", "core_shorts")


def _weighted_median(values, weights):
    # values (N,3), weights (N,). Independent weighted median of each channel.
    order = np.argsort(values, axis=0)
    cumulative = np.cumsum(weights[order], axis=0)
    idx = (cumulative >= .5*weights.sum()).argmax(axis=0)
    return values[order[idx, np.arange(3)], np.arange(3)]


def _descriptor(rgb, box, region, variant):
    x, y, r, b = region_box(box, region)
    if x < 0 or y < 0 or r > rgb.shape[1] or b > rgb.shape[0] or min(b-y, r-x) < 4:
        return None
    patch = rgb[y:b, x:r]
    h, w = patch.shape[:2]
    # Broad Gaussian core attenuates edges while retaining all colour classes.
    u = (np.arange(w)+.5)/w-.5
    v = (np.arange(h)+.5)/h-.5
    spatial = np.exp(-.5*((u[None,:]/.25)**2+(v[:,None]/.4)**2))
    weights = .1 + .9*spatial
    if variant in ("soft_skin", "soft_joint"):
        _, cr, cb = cv2.split(cv2.cvtColor(patch, cv2.COLOR_RGB2YCrCb))
        skin = (cr>=133)&(cr<=173)&(cb>=77)&(cb<=127)
        weights *= np.where(skin,.5,1.)
    if variant in ("soft_background", "soft_joint"):
        # Compare appearance to an interior and a lateral sample within the person box.
        l, _, right, _ = map(round, box)
        left_side = rgb[y:b,max(0,l):x]
        right_side = rgb[y:b,r:min(rgb.shape[1],right)]
        sides = np.hstack((left_side,right_side)) # (H,Woutside,3)
        if sides.size:
            core = patch[:,w//4:w-w//4].astype(float)
            fg = np.median(core,axis=(0,1))
            bg = np.median(sides,axis=(0,1))
            dfg = np.linalg.norm(patch-fg,axis=2)
            dbg = np.linalg.norm(patch-bg,axis=2)
            # Equal foreground/background colour => neutral factor. Never zero.
            weights *= .25+.75/(1+np.exp(np.clip((dfg-dbg)/25.,-25,25)))
    hsv = cv2.cvtColor(patch,cv2.COLOR_RGB2HSV).reshape(-1,3).astype(float)
    hue,saturation,value = hsv.T/255.
    radians = hue*255.*np.pi/90
    vecs = np.column_stack((saturation*np.cos(radians),saturation*np.sin(radians),value))
    return _weighted_median(vecs,weights.ravel())


def extract(rgb, box, variant="spatial_median"):
    """Preserve colour support at all valid crop resolutions and optionally fuse shorts."""
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("Expected H x W x 3 uint8 RGB")
    if variant not in VARIANTS:
        raise ValueError(f"Unknown foreground variant {variant}")
    chest = _descriptor(rgb,box,"adaptive",variant)
    if variant != "core_shorts" or chest is None:
        return chest
    shorts = _descriptor(rgb,box,"shorts","spatial_median")
    return chest if shorts is None else .75*chest+.25*shorts
