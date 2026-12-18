"""Local Meta SAM 3.1, one prompt session at a time on a single shared model.

Targets facebookresearch/sam3 revision a922b94a49a24e442a452361d1cc661bd969d2f4.
The person prompt also finds spectators and referees. IDs have chunk scope.
"""

from contextlib import closing, contextmanager
import gc
import hashlib
from itertools import batched
from pathlib import Path
from time import perf_counter

import numpy as np

from configs import config
from .base_tracker import Observation, encode_mask


PROMPTS = {"player": "person", "basketball": "basketball", "hoop": "basketball hoop"}
CHECKPOINT_NAME = "sam3.1_multiplex.pt"
# facebook/sam3.1 revision daa63191845a41281374e725f4c9e51c7a824460
CHECKPOINT_SHA256 = "0567debeec80ba4ac6369540c6c248025283cb3ff2b92827509e57e2b3541cb6"


def checkpoint_digest(path):
    """Reject partial or mismatched official downloads before allocating GPU memory."""
    path = Path(path)
    if path.name == CHECKPOINT_NAME and path.stat().st_size != 3_502_755_717:
        raise ValueError("Unexpected SAM 3.1 checkpoint size. Check for an incomplete download")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if path.name == CHECKPOINT_NAME and digest != CHECKPOINT_SHA256:
        raise ValueError("Unexpected SAM 3.1 checkpoint SHA-256")
    return digest


def check_runtime(checkpoint):
    """Exercise BF16 and compiled torchvision CUDA operations without touching footage."""
    from importlib.resources import files
    import torch
    import torchvision
    from sam3.model_builder import build_sam3_predictor
    from sam3.model.sam3_multiplex_tracking import Sam3MultiplexTrackingWithInteractivity

    if not callable(build_sam3_predictor) or not hasattr(Sam3MultiplexTrackingWithInteractivity,
                                                       "propagate_in_video"):
        raise RuntimeError("Incompatible SAM multiplex API")
    if not files("sam3").joinpath("assets/bpe_simple_vocab_16e6.txt.gz").is_file():
        raise RuntimeError("Missing SAM text tokenizer vocabulary")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA and BF16 support are required")
    x = torch.ones((128, 128), device="cuda", dtype=torch.bfloat16)
    if (x @ x)[0, 0].item() != 128:
        raise RuntimeError("BF16 multiplication failed")
    boxes = torch.tensor([[0., 0., 2., 2.], [0., 0., 2., 2.]], device="cuda")
    if torchvision.ops.nms(boxes, torch.tensor([1., .5], device="cuda"), .5).tolist() != [0]:
        raise RuntimeError("Torchvision CUDA NMS failed")
    free, total = torch.cuda.mem_get_info()
    return {"device": torch.cuda.get_device_name(), "torch": str(torch.__version__),
            "torchvision": str(torchvision.__version__), "cuda": torch.version.cuda,
            "free_mib": free // 2**20, "total_mib": total // 2**20,
            "bf16_matmul": True, "cuda_nms": True, "multiplex_import": True,
            "checkpoint_present": checkpoint.is_file() and checkpoint.stat().st_size > 0,
            "checkpoint_sha256": checkpoint_digest(checkpoint) if checkpoint.is_file() else None}


def _observations(output, frame, clip_id, first_id, label, region):
    left, top, right, bottom = region
    width, height = right - left, bottom - top
    ids = np.asarray(output["out_obj_ids"])                   # (N,)
    scores = np.asarray(output["out_probs"])                 # (N,)
    boxes = np.asarray(output["out_boxes_xywh"], dtype=float)  # (N, 4) normalized
    masks = np.asarray(output["out_binary_masks"])           # (N, H, W)
    if ids.shape == (0,) and scores.size == boxes.size == masks.size == 0:
        return []
    if ids.ndim != 1 or ids.dtype.kind not in "iu" or len(np.unique(ids)) != len(ids):
        raise ValueError("SAM must return distinct integer IDs per frame")
    n = len(ids)
    if (scores.shape != (n,) or boxes.shape != (n, 4) or masks.shape != (n, height, width)
            or not np.isfinite(boxes).all() or np.any(boxes < 0)
            or np.any(boxes[:, :2] + boxes[:, 2:] > 1 + 1e-6)):
        raise ValueError("Invalid SAM result dimensions or normalized boxes")

    # SAM normalizes the inclusive extrema from masks_to_boxes. Convert the
    # final pixel index into the exclusive upper edge used by our array slices.
    edges = boxes * [width, height, width, height]
    edges[:, 2:] += edges[:, :2]
    edges = np.rint(edges)
    edges[:, 2:] += 1
    edges[:, 2:] = np.minimum(edges[:, 2:], [width, height])
    edges += [left, top, left, top]  # (N, 4) original pixel edges
    prefix = "sam" if label == "player" else f"sam-{label}"
    rows = []
    for track_id, score, box, mask in zip(ids, scores, edges, masks):
        if not mask.any():
            continue
        if (width, height) != frame.image.size:
            # Place a local mask at its source offset before column-major RLE.
            full = np.zeros((frame.image.height, frame.image.width), dtype=bool)
            full[top:bottom, left:right] = mask
            mask = full
        rows.append(Observation(clip_id, frame.frame_id, frame.timestamp_s, label, box, "sam",
                                score, f"{prefix}-{first_id}-{track_id}", encode_mask(mask)))
    return rows


@contextmanager
def decoder_attention(torch):
    """Allow PyTorch SDPA fallbacks when the pinned SAM decoder forces FlashAttention."""
    if torch.backends.cuda.is_flash_attention_available() and torch.backends.cuda.flash_sdp_enabled():
        yield "flash"
        return

    from sam3.model import decoder
    from torch.nn.attention import SDPBackend

    # use_fa3=False still enters the decoder's flash-only PyTorch context.
    # Override just its local import during this single-threaded prompt session.
    original = decoder.sdpa_kernel

    def compatible_kernel(backends, *args, **kwargs):
        if backends == SDPBackend.FLASH_ATTENTION:
            backends = [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
        return original(backends, *args, **kwargs)

    decoder.sdpa_kernel = compatible_kernel
    try:
        yield "efficient_or_math"
    finally:
        decoder.sdpa_kernel = original


def _sessions(model, frames, clip_id, prompts, chunk_size, ball_roi, metrics, torch, dynamic_crop):
    cuda = torch.cuda
    for chunk in batched(frames, chunk_size):
        if dynamic_crop is not None:
            chunk = dynamic_crop.plan(chunk)
        first = chunk[0]
        if any(f.image.size != first.image.size for f in chunk):
            raise ValueError("SAM frames in the same session must have equal resolution")
        full = (0, 0, *first.image.size)
        if ball_roi and (ball_roi[2] > full[2] or ball_roi[3] > full[3]):
            raise ValueError("SAM ball crop extends outside the source frame")
        rows = [[] for _ in chunk]
        # A new text prompt can replace an earlier one in the same state.
        # Share weights, but finish and release each concept before starting the next.
        for label, prompt in prompts.items():
            regions = [(f.ball_roi or ball_roi or full) if label == "basketball" else full
                       for f in chunk]
            if metrics is not None:
                cuda.synchronize()
                start = perf_counter()
            images = [f.image if roi == full else f.image.crop(roi)
                      for f, roi in zip(chunk, regions)]
            state = model.init_state(resource_path=images, offload_video_to_cpu=True,
                                     async_loading_frames=False)
            try:
                with decoder_attention(torch) as policy:
                    if metrics is not None:
                        metrics["decoder_attention_policy"] = policy
                    model.add_prompt(inference_state=state, frame_idx=0, text_str=prompt)
                    stream = model.propagate_in_video(
                        inference_state=state, start_frame_idx=0,
                        max_frame_num_to_track=len(chunk), reverse=False,
                    )
                    with closing(stream):
                        for index, (frame, result) in enumerate(zip(chunk, stream, strict=True)):
                            local_id, output = result
                            if local_id != index:
                                raise ValueError("SAM output does not match the input frame order")
                            rows[index].extend(_observations(output, frame, clip_id, first.frame_id,
                                                             label, regions[index]))
                            del output, result
            finally:
                state.clear()
                del images, state
            if metrics is not None:
                cuda.synchronize()
                metrics["session_seconds"][label] += perf_counter() - start
        if metrics is not None:
            metrics["frames"] += len(chunk)
            metrics["chunks"] += 1
        for frame, candidates in zip(chunk, rows):
            if dynamic_crop is not None:
                candidates = dynamic_crop.filter_sam(frame, candidates)
                if metrics is not None:
                    metrics["static_ball_rejections"] = dynamic_crop.static_rejections
                    metrics["min_rgb_change"] = config.CROP_MIN_RGB_CHANGE
                    metrics["single_margin"] = config.CROP_SINGLE_MARGIN
            yield frame, candidates


def track_sam(frames, clip_id, checkpoint, *, prompt="person", chunk_size=8,
              targets=("player",), ball_roi=None, metrics=None, dynamic_crop=None):
    """Yield (VideoFrame, observations). Close the generator on early exit.

    Provide a local merged SAM 3.1 checkpoint and CUDA PyTorch with BF16 support.
    Smaller chunks trade context for memory. No session spans a chunk boundary.
    """
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("A nonempty player prompt is required")
    if (not targets or len(set(targets)) != len(targets)
            or any(label not in PROMPTS for label in targets)):
        raise ValueError("Choose distinct SAM targets from player, basketball and hoop")
    prompts = {k: prompt.strip() if k == "player" else PROMPTS[k] for k in targets}
    if dynamic_crop is not None and ("basketball" not in targets or ball_roi is not None):
        raise ValueError("Dynamic SAM crops require a basketball target and no fixed crop")
    if ball_roi is not None:
        if ("basketball" not in targets or len(ball_roi) != 4
                or any(type(v) is not int for v in ball_roi)
                or not (0 <= ball_roi[0] < ball_roi[2] and 0 <= ball_roi[1] < ball_roi[3])):
            raise ValueError("SAM ball crop requires a basketball target and valid pixel edges")
        ball_roi = tuple(ball_roi)
    if not checkpoint or not Path(checkpoint).is_file():
        raise FileNotFoundError(f"Missing local SAM 3.1 checkpoint: {checkpoint}")
    digest = checkpoint_digest(checkpoint)
    try:
        import torch
        from sam3.model_builder import build_sam3_predictor
    except ImportError as exc:
        raise ValueError(f"Install CUDA PyTorch and Meta SAM 3.1 to use this tracker ({exc})") from exc
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise ValueError("The SAM 3.1 multiplex predictor requires a BF16-capable CUDA device")

    matmul, cudnn = torch.backends.cuda.matmul, torch.backends.cudnn
    previous = matmul.allow_tf32, cudnn.allow_tf32
    if metrics is not None:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        metrics.update(device=torch.cuda.get_device_name(), torch_version=str(torch.__version__),
                       checkpoint_sha256=digest,
                       frames=0, chunks=0, session_seconds=dict.fromkeys(prompts, 0.0))
        start = perf_counter()
    try:
        predictor = build_sam3_predictor(
            version="sam3.1", checkpoint_path=str(checkpoint), use_fa3=False,
            compile=False, warm_up=False, async_loading_frames=False,
        )
        try:
            # The upstream defaults batch 16 frames at a time, costly at 2880 x 1800.
            predictor.model.postprocess_batch_size = 1
            predictor.model.use_batched_grounding = False
            if metrics is not None:
                torch.cuda.synchronize()
                metrics["load_seconds"] = perf_counter() - start
            yield from _sessions(predictor.model, frames, clip_id, prompts, chunk_size,
                                 ball_roi, metrics, torch, dynamic_crop)
        finally:
            # Upstream enters two process-lifetime autocasts in its constructors.
            # Restore the caller's CUDA context in reverse order before the next pass.
            outer = predictor.model.tracker.bf16_context
            inner = predictor.bf16_context
            try:
                predictor.shutdown()
            finally:
                inner.__exit__(None, None, None)
                outer.__exit__(None, None, None)
            del predictor
    finally:
        matmul.allow_tf32, cudnn.allow_tf32 = previous
        if metrics is not None:
            metrics["peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
            metrics["peak_reserved_mib"] = torch.cuda.max_memory_reserved() / 2**20
        gc.collect()
        torch.cuda.empty_cache()
