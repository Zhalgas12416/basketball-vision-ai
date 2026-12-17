"""Local player proposals from Meta SAM 3.1, one short tracking session at a time.

Targets facebookresearch/sam3 revision a922b94a49a24e442a452361d1cc661bd969d2f4.
The person prompt also finds spectators and referees. IDs have chunk scope.
"""

from contextlib import closing
import gc
from itertools import batched
from pathlib import Path

import numpy as np

from .base_tracker import Observation, encode_mask


def _players(output, frame, clip_id, first_id):
    width, height = frame.image.size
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
    return [
        Observation(clip_id, frame.frame_id, frame.timestamp_s, "player", box, "sam",
                    score, f"sam-{first_id}-{track_id}", encode_mask(mask))
        for track_id, score, box, mask in zip(ids, scores, edges, masks)
        if mask.any()  # Overlap suppression may empty a previously valid mask.
    ]


def _sessions(model, frames, clip_id, prompt, chunk_size):
    for chunk in batched(frames, chunk_size):
        first = chunk[0]
        if any(f.image.size != first.image.size for f in chunk):
            raise ValueError("SAM frames in the same session must have equal resolution")
        # Use the same model methods as SAM's own evaluation loop. The pinned
        # base predictor passes offload_state_to_cpu, unsupported by multiplex.
        state = model.init_state(resource_path=[f.image for f in chunk],
                                 offload_video_to_cpu=True, async_loading_frames=False)
        try:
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
                    yield frame, _players(output, frame, clip_id, first.frame_id)
        finally:
            state.clear()  # Release this session's feature cache and mask history.


def track_sam(frames, clip_id, checkpoint, *, prompt="person", chunk_size=24):
    """Yield (VideoFrame, player observations). Close the generator on early exit.

    Provide a local merged SAM 3.1 checkpoint and CUDA PyTorch with BF16 support.
    Smaller chunks trade context for memory. No session spans a chunk boundary.
    """
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("A nonempty player prompt is required")
    if not checkpoint or not Path(checkpoint).is_file():
        raise FileNotFoundError(f"Missing local SAM 3.1 checkpoint: {checkpoint}")
    try:
        import torch
        from sam3.model_builder import build_sam3_predictor
    except ImportError as exc:
        raise ValueError(f"Install CUDA PyTorch and Meta SAM 3.1 to use this tracker ({exc})") from exc
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise ValueError("The SAM 3.1 multiplex predictor requires a BF16-capable CUDA device")

    matmul, cudnn = torch.backends.cuda.matmul, torch.backends.cudnn
    previous = matmul.allow_tf32, cudnn.allow_tf32
    try:
        predictor = build_sam3_predictor(
            version="sam3.1", checkpoint_path=str(checkpoint), use_fa3=False,
            compile=False, warm_up=False, async_loading_frames=False,
        )
        try:
            # The upstream defaults batch 16 frames at a time, costly at 2880 x 1800.
            predictor.model.postprocess_batch_size = 1
            predictor.model.use_batched_grounding = False
            yield from _sessions(predictor.model, frames, clip_id, prompt.strip(), chunk_size)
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
        gc.collect()
        torch.cuda.empty_cache()
