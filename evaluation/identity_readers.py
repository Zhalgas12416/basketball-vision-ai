"""Local paired reader adapter. Explicit mode, frozen panel, no labels or downloads."""
from __future__ import annotations
import argparse
import gc
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from time import perf_counter

from PIL import Image

from evaluation.identity_panel import panel_digest, validate_number
from evaluation.identity_review import file_sha, verify_pin


def check_receipt(panel, receipt, folder):
    ids=[c["crop_id"] for case in panel["cases"] for c in case["crops"]]
    if not ids or len(ids)!=len(set(ids)):
        raise ValueError("Invalid panel crop IDs")
    if receipt.get("panel_sha256")!=panel_digest(panel):
        raise ValueError("Receipt panel pin mismatch")
    files, hashes=receipt["files"],receipt["crop_sha256"]
    if set(ids)!=set(files) or set(ids)!=set(hashes) or receipt["crop_count"]!=len(ids):
        raise ValueError("Receipt crop coverage mismatch")
    if len({v for v in files.values()})!=len(ids):
        raise ValueError("Duplicate crop file")
    paths=[]
    for i in ids:
        name=files[i]
        if not isinstance(name,str) or re.fullmatch(r"crop-[0-9]{4}\.png",name) is None:
            raise ValueError("Invalid crop file name")
        path=(folder/name).resolve()
        if path.parent!=folder.resolve() or not path.is_file():
            raise ValueError("Invalid crop file path")
        if file_sha(path)!=hashes[i]:
            raise ValueError("Crop hash mismatch")
        paths.append((i,path))
    return paths


def run_predictions(panel, receipt, folder, read_batch, *, batch_size=2):
    if type(batch_size) is not int or not 1<=batch_size<=2:
        raise ValueError("Reader batch size must be 1 or 2")
    paths=check_receipt(panel,receipt,folder)
    predictions,raw_outputs={},{}
    invalid=0
    for j in range(0,len(paths),batch_size):
        items=paths[j:j+batch_size]
        patches=[]
        for _,path in items:
            with Image.open(path) as im:
                patches.append(im.convert("RGB"))
        answers=list(read_batch(patches))
        if len(answers)!=len(items):
            raise ValueError("Reader batch result length mismatch")
        for (i,_),answer in zip(items,answers,strict=True):
            # For SmolVLM2 this is the existing adapter return value, not raw tokens.
            if answer is not None and not isinstance(answer,str):
                raise ValueError("Reader must return a string or null")
            raw_outputs[i]=answer
            try:
                predictions[i]=validate_number(answer)
            except ValueError:
                predictions[i]=None
                invalid+=1
    return {"panel_sha256":panel_digest(panel),"predictions":predictions,
            "raw_outputs":raw_outputs,"invalid_outputs":invalid,
            "returned":sum(x is not None for x in predictions.values())}


def guarded_template_read(image,dark,light):
    import cv2
    import numpy as np
    crop=cv2.cvtColor(np.asarray(image),cv2.COLOR_RGB2BGR)
    if min(crop.shape[:2])==0:
        return None
    result=dark(crop)["number"]
    return result if result else light(crop)[0]


def torso_patch(image):
    # Native crop (no manual upscaling) with the existing torso fraction.
    patch=image.crop((0,round(.16*image.height),image.width,round(.46*image.height)))
    return patch if min(patch.size)>=16 else None


def model_digest(folder):
    if not folder.is_dir():
        raise ValueError("Expected local model directory")
    files=sorted(p for p in folder.rglob("*") if p.is_file())
    if not files:
        raise ValueError("Empty model directory")
    records=[(p.relative_to(folder).as_posix(),p.stat().st_size,file_sha(p)) for p in files]
    return sha256(json.dumps(records,separators=(",",":"),ensure_ascii=True).encode()).hexdigest()


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--print-model-pin",type=Path)
    cli.add_argument("--mode",choices=("baseline","candidate"))
    for name in ("panel","receipt","crops","out","model"):
        cli.add_argument("--"+name,type=Path)
    for name in ("panel-sha256","video-sha256","model-sha256"):
        cli.add_argument("--"+name)
    args=cli.parse_args()
    if args.print_model_pin:
        if args.mode is not None:
            cli.error("Print model pin separately from prediction")
        print(model_digest(args.print_model_pin))
        return
    if not all(getattr(args,k) is not None for k in
               ("mode","panel","receipt","crops","out","panel_sha256","video_sha256")):
        cli.error("Require mode, panel, receipt, crops, output and both source/panel pins")
    if args.out.exists():
        raise ValueError("Refusing to overwrite predictions")
    panel=json.loads(args.panel.read_text(encoding="utf-8-sig"))
    receipt=json.loads(args.receipt.read_text(encoding="utf-8-sig"))
    verify_pin(panel,args.panel_sha256)
    if receipt.get("source_sha256")!=args.video_sha256:
        raise ValueError("Receipt source pin mismatch")
    check_receipt(panel,receipt,args.crops)  # before loading reader/model
    begin=perf_counter()
    diagnostics={}
    if args.mode=="baseline":
        if args.model is not None or args.model_sha256 is not None:
            cli.error("CPU baseline does not use model weights")
        from identification.recovery_jersey import build_reader
        from identification.light_jersey import read_light
        dark=build_reader()
        reader=lambda patches:[guarded_template_read(im,dark,read_light) for im in patches]
    else:
        if args.model is None or args.model_sha256 is None:
            cli.error("Candidate requires local model directory and frozen SHA-256 tree pin")
        if model_digest(args.model)!=args.model_sha256:
            raise ValueError("Local model tree differs from frozen pin")
        os.environ["HF_HUB_OFFLINE"]="1"
        os.environ["TRANSFORMERS_OFFLINE"]="1"
        from identification.jersey_ocr import load_smolvlm
        vlm=load_smolvlm(args.model,diagnostics=diagnostics,single_tile=True)
        def reader(patches):
            rois=[torso_patch(im) for im in patches]
            good=[i for i,roi in enumerate(rois) if roi is not None]
            results=[None]*len(patches)
            if good:
                for i,v in zip(good,vlm([rois[i] for i in good]),strict=True):
                    results[i]=v
            return results
    try:
        result=run_predictions(panel,receipt,args.crops,reader)
        result.update(mode=args.mode,seconds=perf_counter()-begin,
                      model_sha256=args.model_sha256,diagnostics=diagnostics)
        with args.out.open("x",encoding="utf-8") as output:
            json.dump(result,output,indent=2,sort_keys=True,allow_nan=False)
    finally:
        if args.mode=="candidate":
            del reader,vlm
            gc.collect()
            import torch
            torch.cuda.empty_cache()
    print(json.dumps({k:v for k,v in result.items() if k not in
                      ("raw_outputs","predictions")},indent=2))


if __name__=="__main__":
    main()
