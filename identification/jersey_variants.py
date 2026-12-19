import cv2
import numpy as np
from PIL import Image, ImageFilter

from identification.jersey_quality import central, detail_map


def foreground(patch):
    """GrabCut estimate for box-only data. No detector masks are inferred as truth."""
    rgb = np.asarray(patch)
    h, w = rgb.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    mask[:, w//10:w-w//10] = cv2.GC_PR_FGD
    mask[h//3:2*h//3, 2*w//5:3*w//5] = cv2.GC_FGD
    cv2.setRNGSeed(17)
    cv2.grabCut(rgb, mask, None, None, None, 2, cv2.GC_INIT_WITH_MASK)
    return mask % 2 == 1


def features(patch):
    gray = np.asarray(patch.convert("L"), np.float32)
    h, w = gray.shape
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    energy = dx**2 + dy**2
    detail = detail_map(patch)
    return dict(laplacian=central(lap).var(), sobel=central(energy).mean(),
                contrast=central(gray).std(), brightness=central(gray).mean(),
                detail=central(detail).mean(), concentration=central(detail).mean()/(1+detail.mean()),
                edges=(central(energy) > 80**2).mean(), resolution=h,
                balance=central(np.minimum(abs(dx), abs(dy))).mean())


def variant(patch, kind):
    w, h = patch.size
    if kind == "native":
        return patch
    if kind == "adaptive":
        # Center the window at the strongest band of local detail near the middle.
        detail = detail_map(patch)
        width = min(w, max(w//2, round(.85*h)))
        sums = np.convolve(detail.mean(0), np.ones(width), "valid")
        centers = (np.arange(len(sums))+width/2)/w
        x = int(np.argmax(sums * (1-abs(centers-.5))))
        return patch.crop((x, 0, x+width, h))
    if kind == "masked":
        return Image.composite(patch, Image.new("RGB", patch.size, "gray"),
                               Image.fromarray(foreground(patch)))
    if kind == "upscale":
        return patch.resize((2*w, 2*h), Image.Resampling.BICUBIC)
    if kind == "sharpen":
        return patch.filter(ImageFilter.UnsharpMask(radius=1.5, percent=130, threshold=3))
    if kind == "clahe":
        lab = cv2.cvtColor(np.asarray(patch), cv2.COLOR_RGB2LAB)
        lab[:, :, 0] = cv2.createCLAHE(2., (4, 4)).apply(lab[:, :, 0])
        return Image.fromarray(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB))
    raise ValueError(kind)
