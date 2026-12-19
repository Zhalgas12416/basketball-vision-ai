"""Read one number per torso. Never use a track ID as a jersey label."""

from collections import Counter, defaultdict
import re

import cv2
import numpy as np
from PIL import Image

from adapters.base_tracker import decode_mask
from configs import config


def number(text):
    """Reject prose, partial matches and guesses with punctuation. Preserve 00."""
    text = text.strip()
    return text if re.fullmatch(r"[0-9]{1,2}", text) else None


def vote(readings, *, minimum=None):
    """Input is a mapping from distinct frame IDs to accepted digit strings."""
    minimum = config.JERSEY_MIN_VOTES if minimum is None else minimum
    counts = Counter(readings.values())
    if not counts:
        return None
    best, n = counts.most_common(1)[0]
    if (n < minimum or n / len(readings) < config.JERSEY_MIN_AGREEMENT
            or any(v >= minimum for k, v in counts.items() if k != best)):
        return None
    return best


def torso(image, region, row, size):
    """Map source xyxy to the local raster. Reject partial crops at cache edges."""
    l, t, r, b = region
    x, y, u, v = row.bbox_xyxy
    h = v - y
    top, bottom = y + .16*h, y + .46*h
    if x < l or u > r or top < t or bottom > b:
        return None
    sx, sy = image.width / (r-l), image.height / (b-t)
    box = (round((x-l)*sx), round((top-t)*sy), round((u-l)*sx), round((bottom-t)*sy))
    patch = image.crop(box)
    if min(patch.size) < 16:
        return None
    if row.mask_rle is not None:
        mask = Image.fromarray(decode_mask(row.mask_rle))
        if mask.size != tuple(size):
            raise ValueError("Jersey mask and source dimensions differ")
        use = mask.crop(region).resize(image.size, Image.Resampling.NEAREST).crop(box)
        if np.asarray(use).mean() < 1/3:
            return None
        patch = Image.composite(patch, Image.new("RGB", patch.size, "gray"), use)
    return patch, h*sy


def load_templates(folder):
    """Each PNG is a tightly cropped complete number at team/number/frame.png."""
    templates = defaultdict(list)
    for path in sorted(folder.glob("*/*/*.png")):
        team, digits = path.parts[-3:-1]
        if team not in ("A", "B") or number(digits) != digits or not path.stem.isdecimal():
            raise ValueError(f"Expected team/number/frame.png in {folder}")
        with Image.open(path) as im:
            data = np.asarray(im.convert("L"))  # (h, w)
        if min(data.shape) < 5 or data.std() < 4:
            raise ValueError(f"Template too small or flat: {path.name}")
        templates[team].append((digits, int(path.stem), data))
    if not templates:
        raise ValueError("No jersey templates found")
    return templates


def template_evidence(patch, height, examples):
    """Max normalized correlation per number, across position, size and pose."""
    gray = np.asarray(patch.convert("L"))  # (H, W)
    scores = defaultdict(float)
    for digits, _, template in examples:
        for fraction in config.JERSEY_HEIGHTS:
            h = round(fraction * height)
            for scale in config.JERSEY_WIDTH_SCALES:
                w = round(scale * h * template.shape[1] / template.shape[0])
                if min(w, h) < 5 or w > patch.width or h > patch.height:
                    continue
                ref = cv2.resize(template, (w, h))
                if ref.std() < 4:
                    continue
                response = cv2.matchTemplate(gray, ref, cv2.TM_CCOEFF_NORMED)  # (H-h+1, W-w+1)
                scores[digits] = max(scores[digits], float(response.max()))
    if not scores:
        return None, None, None
    best = max(scores, key=scores.get)
    runner = max((v for k, v in scores.items() if k != best), default=0.)
    score = scores[best]
    return best, score, score - runner


def match_template(patch, height, examples):
    best, score, margin = template_evidence(patch, height, examples)
    if score is None or score < config.JERSEY_MIN_CORRELATION or margin < config.JERSEY_MIN_MARGIN:
        return None, score
    return best, score


DEFAULT_PROMPT = ("Read the central player's jersey number. "
                  "Return only one or two digits, or ? if obscured, ambiguous or unreadable.")


def load_smolvlm(folder, *, diagnostics=None, single_tile=False):
    """Local-only 4-bit inference in a separate process from the perception pass."""
    if not folder.is_dir():
        raise ValueError("Expected a local SmolVLM2 model directory")
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise RuntimeError("4-bit jersey inference requires CUDA")
    processor = AutoProcessor.from_pretrained(folder, local_files_only=True)
    processor.tokenizer.padding_side = "left"
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForImageTextToText.from_pretrained(
        folder, local_files_only=True, use_safetensors=True, quantization_config=quant,
        dtype=torch.float16, device_map={"": 0}).eval()
    if diagnostics is not None:
        from bitsandbytes.nn import Linear4bit
        layers = [m for m in model.modules() if isinstance(m, Linear4bit)]
        if (not model.is_loaded_in_4bit or not layers or
                any(m.weight.device.type != "cuda" or m.weight.quant_state is None for m in layers)):
            raise RuntimeError("Expected quantized CUDA weights")
        diagnostics.update(cuda_4bit_layers=len(layers), gpu=torch.cuda.get_device_name(),
                           device_mib=torch.cuda.get_device_properties(0).total_memory / 2**20)
    if single_tile:
        processor.image_processor.do_image_splitting = False
        processor.image_processor.size = {"longest_edge": 512}

    @torch.inference_mode()
    def read(patches, *, instruction=DEFAULT_PROMPT):
        prompt = processor.apply_chat_template([{"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": instruction}
        ]}], add_generation_prompt=True, tokenize=False)
        batch = processor(text=[prompt]*len(patches), images=[[p] for p in patches],
                          padding=True, return_tensors="pt").to(model.device, dtype=torch.float16)
        length = batch["input_ids"].shape[1]  # (batch, padded prompt length)
        ids = model.generate(**batch, do_sample=False, max_new_tokens=5)
        answers = processor.batch_decode(ids[:, length:], skip_special_tokens=True)
        return [number(answer) for answer in answers]

    return read
