"""Local basketball video trial. Run python main.py --help from the checkout."""

import argparse
from contextlib import ExitStack, closing
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from adapters.template_tracker import track_players
from adapters.video import iter_frames, read_reference
from configs import config
from geometry.calibration import fit_calibration
from pipeline import export_positions, run_trial, save_json
from visualization.review import save_overlay


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    evaluation = commands.add_parser("evaluate", help="Replay frozen multi-game role and team benchmarks")
    evaluation.add_argument("--config", type=Path, help="Override the selected experiment JSON")
    evaluation.add_argument("--diagnostic", choices=["detection-budget", "confidence", "nms-scale", "c2-selection", "prospective"],
                            help="Run a detection diagnostic instead of the standard regression")
    evaluation.add_argument("--stage", choices=["sample", "preflight", "collect", "score"],
                            help="Prospective diagnostic only (default preflight)")
    commands.add_parser("fetch-yolox", help="Download and verify OpenCV Zoo YOLOX-S weights")
    commands.add_parser("fetch-basketball", help="Download verified basketball YOLOX-M weights")
    check = commands.add_parser("sam-check", help="Check SAM imports, CUDA and local weights")
    check.add_argument("--checkpoint", type=Path, default=Path("weights/sam3.1_multiplex.pt"))
    evaluate = commands.add_parser("evaluate-ball", help="Check cached ball centres against a CSV")
    evaluate.add_argument("cache", type=Path)
    evaluate.add_argument("labels", type=Path)
    evaluate.add_argument("--tolerance-px", type=float, default=config.BALL_DIAMETER_PX / 2)
    ref = commands.add_parser("reference", help="Extract a full-resolution PNG and timing metadata")
    ref.add_argument("video", type=Path)
    ref.add_argument("--at", type=float, default=config.REFERENCE_TIME_S)

    fit = commands.add_parser("calibrate", help="Fit court landmarks and inspect the reprojection")
    fit.add_argument("image", type=Path)
    fit.add_argument("landmarks", type=Path)

    demo = commands.add_parser("demo", help="Run a small known-camera test without a video file")
    track = commands.add_parser("track", help="Track people over a fixed view")
    track.add_argument("video", type=Path)
    track.add_argument("landmarks", type=Path)
    track.add_argument("--tracker", choices=("template", "flow", "yolox", "sam"), default="template")
    track.add_argument("--player-views", choices=("full", "halves", "tiles", "supported"),
                       default="full", help="Optional overlapping YOLOX person crops")
    track.add_argument("--player-height", type=float, nargs=2, metavar=("MIN", "MAX"),
                       help="Optional player height range as fractions of image height")
    track.add_argument("--rejoin-players", action="store_true",
                       help="Reconnect unambiguous YOLOX track fragments across short gaps")
    track.add_argument("--person-score", type=float, default=config.PERSON_MIN_SCORE)
    track.add_argument("--player-gap", type=float, default=config.PLAYER_MAX_GAP_S,
                       help="Maximum seconds since a strong player detection for YOLOX or SAM")
    track.add_argument("--checkpoint", type=Path, help="Local SAM 3.1 multiplex checkpoint")
    track.add_argument("--chunk-size", type=int, default=8)
    track.add_argument("--sam-targets", nargs="+", choices=("player", "basketball", "hoop"),
                       help="Run these SAM concepts sequentially (default all three)")
    track.add_argument("--sam-ball-roi", type=int, nargs=4, metavar=("U1", "V1", "U2", "V2"),
                       help="Restrict only the SAM basketball session to a source pixel crop")
    track.add_argument("--dynamic-ball", action="store_true",
                       help="Move the initial SAM, color or specialist crop using accepted ball centres")
    track.add_argument("--ball-labels", type=Path,
                       help="Evaluate accepted primary and final ball centres against this private CSV")
    track.add_argument("--tolerance-px", type=float, default=config.BALL_DIAMETER_PX / 2)
    track.add_argument("seeds", nargs="?", type=Path, help="JSON object mapping player IDs to xyxy boxes")
    track.add_argument("--end", type=float, required=True, help="Exclusive end time in seconds")
    track.add_argument("--every", type=int, default=config.FRAME_STRIDE)
    track.add_argument("--min-score", type=float, default=config.TEMPLATE_MIN_SCORE)
    track.add_argument("--radius", type=int, default=config.SEARCH_RADIUS_PX)
    fallback = track.add_mutually_exclusive_group()
    track.add_argument("--specialist-roi", type=int, nargs=4, metavar=("U1", "V1", "U2", "V2"),
                       help="Run basketball YOLOX-M on gaps, optionally after the color filter")
    fallback.add_argument("--ball-roi", type=int, nargs=4, metavar=("U1", "V1", "U2", "V2"),
                          help="Search this full-resolution rectangle with YOLOX on ball gaps")
    fallback.add_argument("--ball-model", type=Path, help="Local raw YOLOv8 ONNX export")
    fallback.add_argument("--ball-color-roi", type=int, nargs=4, metavar=("U1", "V1", "U2", "V2"),
                          help="Search a crop for a dark orange ball on CPU")
    track.add_argument("--ball-diameter", type=int, default=config.BALL_DIAMETER_PX,
                       help="Expected ball diameter in original pixels for --ball-color-roi")
    track.add_argument("--ball-class", type=int, default=0, help="Ball index in that model")
    track.add_argument("--ball-size", type=int, default=640)
    track.add_argument("--ball-threshold", type=float, default=config.BALL_MIN_CONFIDENCE)
    replay = commands.add_parser("reproject", help="Apply edited landmarks to a saved track cache")
    replay.add_argument("cache", type=Path)
    replay.add_argument("landmarks", type=Path)
    analyze = commands.add_parser("analyze", help="Estimate team colours and control from cached runs")
    analyze.add_argument("run", type=Path, help="Run folder containing player tracks and preview")
    analyze.add_argument("--ball-run", type=Path, help="Take the ball from a synchronized run")
    analyze.add_argument("--exclude-tracks", nargs="+", default=[], help="Officials or mixed IDs")
    retrack = commands.add_parser("retrack", help="Reassign player IDs from cached YOLOX or SAM detections")
    retrack.add_argument("run", type=Path)
    retrack.add_argument("--player-gap", type=float, default=config.PLAYER_MAX_GAP_S)
    for command in (track, retrack):
        command.add_argument("--appearance", action="store_true",
                             help="Use clear jersey samples to help match YOLOX or SAM players")
    identify = commands.add_parser("identify", help="Read jerseys and link cached player tracks")
    identify.add_argument("run", type=Path)
    reader = identify.add_mutually_exclusive_group(required=True)
    reader.add_argument("--templates", type=Path, help="Local team/number/frame.png examples")
    reader.add_argument("--smolvlm", type=Path, help="Local SmolVLM2 directory for 4-bit CUDA OCR")
    identify.add_argument("--fallback-smolvlm", type=Path,
                          help="With --templates, ask a local VLM only about template misses")
    identify.add_argument("--routing", choices=("off", "fixed", "adaptive", "top3"), default="off",
                          help="Opt-in hybrid routing. Uses the quality gate on template misses")
    identify.add_argument("--active-filter", choices=("off", "audit", "filter"), default="off",
                          help="Log or skip unlikely active players before jersey inference")
    identify.add_argument("--static-court", action="store_true",
                          help="Use a verified fixed-camera full-court metric calibration")
    identify.add_argument("--quality-filter", action="store_true",
                          help="Reject low-detail torsos before OCR and save local audit sheets")
    identify.add_argument("--single-tile", action="store_true",
                          help="Use one 512-pixel SmolVLM2 image tile per crop")
    identify.add_argument("--native", type=Path, help="Optional cache of f<frame_id>.png stills")
    identify.add_argument("--region", type=int, nargs=4, metavar=("U1", "V1", "U2", "V2"),
                          help="Source pixel edges of the native stills")
    for command in (ref, fit, demo, track, replay, analyze, retrack, identify):
        command.add_argument("--out", type=Path, required=True, help="New output folder")
    return parser


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def execute(args, out):
    if args.command == "identify":
        from scripts.identify_run import identify
        return identify(args.run, out, templates=args.templates, smolvlm=args.smolvlm,
                        native=args.native, region=args.region, single_tile=args.single_tile,
                        quality_filter=args.quality_filter, fallback_smolvlm=args.fallback_smolvlm,
                        routing=args.routing, active_filter=args.active_filter,
                        static_court=args.static_court)

    if args.command == "retrack":
        from pipeline import retrack_players
        return retrack_players(args.run, out, args.player_gap, appearance=args.appearance)

    if args.command == "analyze":
        from scripts.analysis_run import analyze
        return analyze(args.run, args.ball_run, set(args.exclude_tracks), out)

    if args.command == "reference":
        frame = read_reference(args.video, args.at)
        frame.image.save(out / "reference.png")
        info = {"frame_id": frame.frame_id, "timestamp_s": frame.timestamp_s,
                "image_size": list(frame.image.size)}
        save_json(out / "reference.json", info)
        return info

    if args.command == "demo":
        from configs.demo import demo_ball, demo_frames, demo_inputs
        spec, seeds = demo_inputs()
        save_json(out / "landmarks.json", spec)
        save_json(out / "seeds.json", seeds)
        stream = track_players(demo_frames(), spec["clip_id"], seeds)
        return run_trial(stream, fit_calibration(spec), out, detect_ball=demo_ball,
                         settings={"synthetic": True})

    model = fit_calibration(read_json(args.landmarks))
    spec = model["reference"]
    if args.command == "calibrate":
        with Image.open(args.image) as image:
            save_overlay(out / "overlay.png", image, model)
        save_json(out / "calibration.json", model)
        return {k: model[k] for k in ("fit_rms_px", "check_rms_px")}

    if args.command == "reproject":
        count = export_positions(args.cache, model, out / "positions.csv")
        save_json(out / "calibration.json", model)
        return {"positions": count, "units": spec["units"]}

    seeded = args.tracker in ("template", "flow")
    if seeded and args.appearance:
        raise ValueError("--appearance requires YOLOX or SAM player association")
    if seeded != (args.seeds is not None):
        raise ValueError("Provide a seed file only for the template and flow trackers")
    if (args.tracker == "sam") != (args.checkpoint is not None):
        raise ValueError("--checkpoint is required only for SAM")
    if args.tracker != "sam" and (args.sam_targets or args.sam_ball_roi):
        raise ValueError("SAM options require --tracker sam")
    if args.specialist_roi and (args.ball_model or args.ball_roi):
        raise ValueError("Only --ball-color-roi can precede --specialist-roi")
    dynamic_crop = None
    sam_ball = args.tracker == "sam" and (not args.sam_targets or "basketball" in args.sam_targets)
    if args.dynamic_ball:
        from adapters.ball_crop import BallCrop
        regions = {tuple(roi) for roi in (args.sam_ball_roi, args.ball_color_roi, args.specialist_roi)
                   if roi is not None}
        if args.ball_roi or args.ball_model or len(regions) != 1:
            raise ValueError("Use one shared initial crop with --sam-ball-roi, --ball-color-roi "
                             "or --specialist-roi for --dynamic-ball")
        if args.sam_ball_roi and not sam_ball:
            raise ValueError("--sam-ball-roi requires a SAM basketball target")
        dynamic_crop = BallCrop(regions.pop(), spec["image_size"])
    seeds = read_json(args.seeds) if seeded else None
    detector = None
    if args.ball_model is not None:
        from adapters.onnx_ball import load_ball_detector
        detector = load_ball_detector(args.ball_model, class_id=args.ball_class,
                                      input_size=args.ball_size)
    elif args.ball_roi is not None:
        from adapters.yolox import load_ball_roi
        detector = load_ball_roi(args.ball_roi, args.ball_threshold)
    elif args.ball_color_roi is not None:
        from adapters.color_ball import load_color_ball
        detector = load_color_ball(args.ball_color_roi, args.ball_diameter, args.ball_threshold)
    settings = {"tracker": args.tracker, "every": args.every, "end_s": args.end,
                "ball_model": args.ball_model.name if args.ball_model else None}
    if dynamic_crop is not None:
        settings["dynamic_ball"] = dict(seed=dynamic_crop.seed, lead_s=config.CROP_LEAD_S,
                                        max_speed_px_s=config.CROP_MAX_SPEED_PX_S,
                                        lost_s=config.CROP_LOST_S, overlap=config.CROP_TILE_OVERLAP,
                                        center_fraction=config.CROP_CENTER_FRACTION)
    if args.ball_roi:
        from adapters.yolox import SHA256
        settings.update(ball_roi=args.ball_roi, ball_model="yolox", ball_model_sha256=SHA256)
    if args.specialist_roi:
        from adapters.basketball_yolox import load_specialist, SHA256
        settings.update(specialist_roi=args.specialist_roi, specialist_sha256=SHA256,
                        ball_model="basketball-yolox-m", specialist_counts={"calls": 0, "boxes": 0})
        detector = load_specialist(args.specialist_roi, args.ball_threshold,
                                   color_filter=detector, counts=settings["specialist_counts"])
    if args.ball_model:
        settings.update(ball_size=args.ball_size, ball_class=args.ball_class)
    if args.ball_color_roi:
        settings.update(ball_model="color", ball_roi=args.ball_color_roi,
                        ball_diameter=args.ball_diameter, acquire_score=config.COLOR_ACQUIRE_SCORE,
                        memory_s=config.COLOR_MEMORY_S, speed_diameters_s=config.COLOR_SPEED_DIAMETERS_S,
                        red_excess=config.COLOR_RED_EXCESS, red_fade=config.COLOR_RED_FADE,
                        green_fade=config.COLOR_GREEN_FADE)
    clip = spec["clip_id"]
    with ExitStack() as stack:
        frames = stack.enter_context(closing(iter_frames(args.video, spec["timestamp_s"], args.end,
                                                         every=args.every)))
        if args.tracker != "yolox" and (args.player_views != "full" or args.player_height
                                         or args.rejoin_players):
            raise ValueError("Player crop and rejoin options require --tracker yolox")
        if args.tracker == "yolox":
            from adapters.yolox import detect_frames, SHA256
            low = min(args.person_score, config.PERSON_LOW_SCORE)
            settings.update(person_score=args.person_score, person_low_score=low, model_sha256=SHA256)
            settings.update(player_views=args.player_views, player_height=args.player_height,
                            rejoin_players=args.rejoin_players)
            stream = detect_frames(frames, clip, person_threshold=low, ball_threshold=args.ball_threshold,
                                   player_views=args.player_views, player_height=args.player_height)
        elif args.tracker == "sam":
            from adapters.sam3_local_adapter import PROMPTS, track_sam
            targets = args.sam_targets or list(PROMPTS)
            settings.update(checkpoint=args.checkpoint.name, chunk_size=args.chunk_size,
                            prompts={k: PROMPTS[k] for k in targets},
                            sam_ball_roi=args.sam_ball_roi, gpu={})
            stream = track_sam(frames, clip, args.checkpoint, chunk_size=args.chunk_size,
                               targets=targets, ball_roi=None if dynamic_crop else args.sam_ball_roi,
                               dynamic_crop=dynamic_crop if sam_ball else None, metrics=settings["gpu"])
        elif args.tracker == "flow":
            from adapters.flow_tracker import track_flow
            settings.update(seeds=seeds)
            stream = track_flow(frames, clip, seeds)
        else:
            settings.update(seeds=seeds, min_score=args.min_score, radius=args.radius)
            stream = track_players(frames, clip, seeds, min_score=args.min_score,
                                   search_radius=args.radius)
        stack.enter_context(closing(stream))
        if args.tracker in ("yolox", "sam"):
            if args.rejoin_players:
                from adapters.continuity import associate_players
            else:
                from adapters.association import associate_players
            settings["association"] = {"max_gap_s": args.player_gap}
            stream = associate_players(stream, max_gap_s=args.player_gap, person_score=args.person_score,
                                       link_sam=args.tracker == "sam", metrics=settings["association"],
                                       appearance=args.appearance)
        result = run_trial(stream, model, out, detect_ball=detector, settings=settings,
                           ball_threshold=args.ball_threshold, dynamic_crop=dynamic_crop)
    if args.ball_labels:
        from adapters.ball_evaluation import compare_ball
        with args.ball_labels.open(encoding="utf-8-sig", newline="") as labels:
            result["ball_evaluation"] = compare_ball(out / "tracks.parquet", labels,
                                                      args.tolerance_px)
        save_json(out / "summary.json", result)
    return result


def main(argv=None):
    parser = arguments()
    args = parser.parse_args(argv)
    if args.command == "evaluate":
        if args.diagnostic == "prospective":
            from evaluation.prospective import main as prospective
            try:
                return prospective([args.stage or "preflight", str(args.config or "configs/prospective.empty.json")])
            except (OSError, KeyError, ValueError, TypeError, IndexError) as exc:
                parser.error(str(exc))
        if args.stage:
            parser.error("--stage requires --diagnostic prospective")
        default = Path("configs/multigame.json")
        if args.diagnostic == "c2-selection":
            from evaluation.c2_selection import run as evaluate
            default = Path("configs/c2_selection.json")
        elif args.diagnostic == "nms-scale":
            from evaluation.nms_scale import run as evaluate
            default = Path("configs/nms_scale.json")
        elif args.diagnostic == "confidence":
            from evaluation.confidence import run as evaluate
            default = Path("configs/confidence.json")
        elif args.diagnostic == "detection-budget":
            from evaluation.detection_budget import run as evaluate
        else:
            from evaluation.multigame import run as evaluate
        try:
            evaluate(args.config or default)
        except (OSError, KeyError, ValueError, TypeError) as exc:
            parser.error(str(exc))
        return
    if args.command == "sam-check":
        from adapters.sam3_local_adapter import check_runtime
        try:
            print(json.dumps(check_runtime(args.checkpoint), indent=2))
        except (ImportError, OSError, RuntimeError, AttributeError, ValueError) as exc:
            parser.error(str(exc))
        return
    if args.command == "evaluate-ball":
        from adapters.ball_evaluation import evaluate_ball
        from adapters.track_cache import read_tracks
        try:
            with args.labels.open(encoding="utf-8-sig", newline="") as labels:
                result = evaluate_ball(read_tracks(args.cache), labels, args.tolerance_px)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    if args.command in ("fetch-yolox", "fetch-basketball"):
        if args.command == "fetch-basketball":
            from adapters.basketball_yolox import fetch_model, MODEL
        else:
            from adapters.yolox import fetch_model, MODEL
        try:
            fetch_model()
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        print(f"Verified {MODEL}")
        return
    if args.out.exists():
        parser.error(f"{args.out} already exists. Select a new output folder")
    try:
        # Build alongside the destination. Failed runs cannot look like complete caches.
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.out.parent) as scratch:
            result = execute(args, Path(scratch))
            Path(scratch).rename(args.out)
    except (OSError, TypeError, ValueError, RuntimeError, ImportError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))
    print(f"Saved {args.out.resolve()}")


if __name__ == "__main__":
    main()
