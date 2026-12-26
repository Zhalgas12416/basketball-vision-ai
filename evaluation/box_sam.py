"""Local development-only SAM point prompt probe."""

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from adapters.sam3_local_adapter import checkpoint_digest, decoder_attention


def main():
    import torch
    from sam3.model_builder import build_sam3_predictor

    root = Path("runs/studio_eval/arrays")
    work = Path("runs/b3")
    with (root / "labels.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "dev" and r["u"]]
    path = Path("weights/sam3.1_multiplex.pt")
    checkpoint_digest(path)
    p = build_sam3_predictor(
        version="sam3.1",
        checkpoint_path=str(path),
        use_fa3=False,
        compile=False,
        warm_up=False,
        async_loading_frames=False,
    )
    p.model.postprocess_batch_size = 1
    p.model.use_batched_grounding = False
    boxes = {}
    with torch.inference_mode(), decoder_attention(torch):
        for key in json.loads((work / "reference.json").read_text()):
            r = rows[int(key)]
            im = np.load(root / r["clip"] / (r["frame"] + ".npy"))
            u, v = int(r["u"]), int(r["v"])
            x, y = max(0, min(u - 128, 1664)), max(0, min(v - 128, 824))
            img = Image.fromarray(im[y : y + 256, x : x + 256, ::-1])
            state = p.model.init_state(
                resource_path=[img],
                offload_video_to_cpu=True,
                async_loading_frames=False,
            )
            try:
                _, pred = p.model.add_prompt(
                    state,
                    0,
                    points=torch.tensor(
                        [
                            [(u - x + a) / 256, (v - y + b) / 256]
                            for a, b in [(0, 0), (-45, 0), (45, 0), (0, -45), (0, 45)]
                        ]
                    ),
                    point_labels=torch.tensor([1, 0, 0, 0, 0], dtype=torch.int32),
                    obj_id=1,
                )
                masks = pred["out_binary_masks"]
                boxes[key] = None
                if len(masks):
                    yy, xx = np.where(masks[0])
                    if len(xx):
                        boxes[key] = [
                            int(x + xx.min()),
                            int(y + yy.min()),
                            int(x + xx.max() + 1),
                            int(y + yy.max() + 1),
                        ]
                (work / "sam.json").write_text(json.dumps(boxes))
                print(
                    key,
                    boxes[key],
                    torch.cuda.max_memory_reserved() / 2**20,
                    flush=True,
                )
            finally:
                del state
    p.shutdown()


if __name__ == "__main__":
    main()
