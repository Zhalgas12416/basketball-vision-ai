"""Assign clip-local identities from cached player observations and jersey images."""

import base64
from collections import Counter, defaultdict
import csv
from dataclasses import replace
from io import BytesIO
from itertools import groupby
import json
from statistics import median

import numpy as np
from PIL import Image

from adapters.track_cache import read_tracks, write_tracks
from scripts.analysis_run import frame_groups
from configs import config
from adapters.active_player import cues, decide, metric_court
from adapters.player_cues import MotionSupport
from identification.jersey_ocr import load_smolvlm, load_templates, match_template, torso
from identification.jersey_quality import assess
from identification.jersey_router import Policy, interruptions, route
from identification.teams import clean_torsos, cluster_teams
from identification.track_stitcher import segment, split_track, stitch
from pipeline import export_positions, save_json
from visualization.jersey_quality import save_sheet, tile
from visualization.review import read_review, save_review


def preview_image(frame):
    with Image.open(BytesIO(base64.b64decode(frame["jpeg"], validate=True))) as image:
        return image.convert("RGB")


def check_still(image, preview, region, size):
    """Catch wrong clips, frame offsets and crop origins before voting."""
    sx, sy = preview.width/size[0], preview.height/size[1]
    box = tuple(a*b for a, b in zip(region, (sx, sy, sx, sy)))
    shape = (min(192, round(box[2]-box[0])), min(144, round(box[3]-box[1])))
    if min(shape) < 1:
        raise ValueError("Native region is smaller than a preview pixel")
    native = image.resize(shape, Image.Resampling.BILINEAR)
    saved = preview.resize(shape, Image.Resampling.BILINEAR, box=box)
    diff = np.abs(np.asarray(native, float) - np.asarray(saved))  # (H, W, 3)
    if np.quantile(diff, .99) > config.JERSEY_MAX_PREVIEW_ERROR:
        raise ValueError("Native image does not match the preview region")


def identify(run, out, *, templates=None, smolvlm=None, native=None, region=None,
             single_tile=False, quality_filter=False, fallback_smolvlm=None, routing="off",
             active_filter="off", static_court=False):
    if (templates is None) == (smolvlm is None):
        raise ValueError("Choose one jersey reader")
    hybrid = fallback_smolvlm is not None
    if routing != "off" and (not hybrid or native is None):
        raise ValueError("Routing requires native crops, templates and a fallback model")
    if hybrid:
        if templates is None:
            raise ValueError("--fallback-smolvlm requires --templates")
        smolvlm = fallback_smolvlm
    if single_tile and smolvlm is None:
        raise ValueError("--single-tile requires a SmolVLM2 reader")
    if (native is None) != (region is None):
        raise ValueError("Provide --native and --region together")
    model = json.loads((run / "calibration.json").read_text(encoding="utf-8"))
    if active_filter not in ("off", "audit", "filter") or (static_court and active_filter == "off"):
        raise ValueError("Select audit or filter for static court screening")
    H, bounds = metric_court(model) if static_court else (None, None)
    motion = MotionSupport()
    activity = {}
    skipped = 0
    ref = model["reference"]
    review = read_review(run / "review.html")
    size = ref["image_size"]
    if review["clip_id"] != ref["clip_id"] or review["image_size"] != size:
        raise ValueError("Jersey preview and calibration differ")
    previews = {p["id"]: p for p in review["frames"]}
    if not previews or len(previews) != len(review["frames"]):
        raise ValueError("Expected distinct preview frames")
    region = region or [0, 0, *size]
    x, y, u, v = region
    if not (0 <= x < u <= size[0] and 0 <= y < v <= size[1]):
        raise ValueError("Invalid native still region")
    tracks, features = defaultdict(list), {}
    seen, reserved = set(), set()
    times = []
    for people, ball in frame_groups(run, ref):
        times.append(ball.timestamp_s)
        players = [p for p in people if p.label == "player"]
        reserved.update(p.temp_track_id for p in people)
        for p in players:
            if p.temp_track_id is None:
                raise ValueError("Assign temporary IDs before identifying players")
            tracks[p.temp_track_id].append(replace(p, mask_rle=None))
        frame = previews.get(ball.frame_id)
        if frame is None:
            continue
        if (abs(frame["t"] - ball.timestamp_s) > 1e-6 or
                [(p.temp_track_id, p.bbox_xyxy) for p in players] !=
                [(a["id"], tuple(a["box"])) for a in frame["players"]]):
            raise ValueError("Preview and cached player observations differ")
        seen.add(ball.frame_id)
        preview = preview_image(frame)
        if active_filter != "off":
            values = cues(preview, size, players, ball.timestamp_s, motion, H, bounds)
            for person, signals in zip(players, values, strict=True):
                probability, keep, reason = decide(signals)
                activity[ball.frame_id, person.temp_track_id] = dict(
                    frame_id=ball.frame_id, timestamp_s=ball.timestamp_s,
                    temp_track_id=person.temp_track_id, **signals, probability=probability,
                    retain=keep, reason=reason, skipped=False)
        for i, feature in clean_torsos(preview, players, size, range(len(players))):
            features[ball.frame_id, players[i].temp_track_id] = feature
    if seen != previews.keys():
        raise ValueError("Preview outside the track timeline")

    # Infer the kit separately for each motion-continuous fragment.
    cadence = median(np.diff(times)) if len(times) > 1 else 0.
    parts = [part for track in tracks.values() for part in split_track(track, cadence)]
    samples, lookup = {}, {}
    for i, part in enumerate(parts):
        samples[i] = []
        for row in part:
            key = row.frame_id, row.temp_track_id
            lookup[key] = i
            if key in features:
                samples[i].append(features[key])
    teams = {i: rec["team"] for i, rec in cluster_teams(samples).items()}
    examples = load_templates(templates) if templates is not None else {}
    seeds = {k for group in examples.values() for _, k, _ in group}
    roster = {team: {d for d, _, _ in group} for team, group in examples.items()}
    diagnostics = {}
    reader = (load_smolvlm(smolvlm, diagnostics=diagnostics, single_tile=single_tile)
              if smolvlm is not None else None)
    reads, scores, last = defaultdict(dict), {}, {}
    batch = []
    images = 0
    tiles, page, decisions = [], 0, Counter()
    candidates = {}

    def flush():
        if batch:
            diagnostics["inputs"] = diagnostics.get("inputs", 0) + len(batch)
            answers = reader([patch for _, _, patch in batch])
            for (i, fid, _), answer in zip(batch, answers, strict=True):
                if answer is not None and (not hybrid or answer in roster[teams[i]]):
                    reads[i][fid] = answer
            batch.clear()

    for fid, group in groupby(read_tracks(run / "tracks.parquet"), lambda r: r.frame_id):
        if fid not in previews or fid in seeds:
            continue
        if native is not None:
            path = native / f"f{fid}.png"
            if not path.is_file():
                continue
            with Image.open(path) as im:
                if im.size != (u-x, v-y):
                    raise ValueError(f"Native region and image differ at frame {fid}")
                image = im.convert("RGB")
            check_still(image, preview_image(previews[fid]), region, size)
        else:
            image = preview_image(previews[fid])
        images += 1
        for row in group:
            key = fid, row.temp_track_id
            if row.label != "player" or key not in features or key not in lookup:
                continue
            i = lookup[key]
            team = teams[i]
            if team is None or (templates is not None and team not in examples):
                continue
            if row.timestamp_s - last.get(i, -1) < config.JERSEY_INTERVAL_S - 1e-6:
                continue
            crop = torso(image, region, row, size)
            if crop is None:
                continue
            patch, height = crop
            if active_filter == "filter" and not activity[key]["retain"]:
                activity[key]["skipped"] = True
                skipped += 1
                continue
            last[i] = row.timestamp_s
            if routing != "off":
                candidates[key] = patch, height, examples[team]
                continue
            if hybrid:
                answer, scores[key] = match_template(patch, height, examples[team])
                if answer is not None:
                    reads[i][fid] = answer
                    continue
            if quality_filter:
                quality, reason = assess(patch)
                decisions[reason] += 1
                tiles.append(tile(patch, key, quality, reason))
                if len(tiles) == 25:
                    save_sheet(out, tiles, page)
                    page += 1
                if reason != "accepted":
                    continue
            scores.setdefault(key, None)
            if reader is None:
                answer, scores[key] = match_template(patch, height, examples[team])
                if answer is not None:
                    reads[i][fid] = answer
            else:
                batch.append((i, fid, patch))
                if len(batch) >= config.JERSEY_BATCH_SIZE:
                    flush()
    flush()
    if tiles:
        save_sheet(out, tiles, page)
    if not images:
        raise ValueError("No matching non-template images on the preview timeline")
    if routing == "off":
        segments = [s for i, part in enumerate(parts) if (s := segment(part, teams[i], reads[i]))]
        mapping, conflicts = stitch(segments, reserved)
        confirmed_count = len(segments)-conflicts
    else:
        groups = dict(enumerate(parts))
        policy = (Policy(top=config.JERSEY_TOP_K) if routing == "top3"
                  else Policy(temporal=routing))
        log, mapping, conflicts = route(groups, teams, candidates, policy, reader=reader,
                                        occlusions=interruptions(groups, candidates),
                                        reserved=reserved)
        confirmed_count = len({lookup[k] for k in mapping})
        diagnostics["inputs"] = sum(e["batch"] is not None for e in log.values())
        with (out / "routing.jsonl").open("w", encoding="utf-8") as audit:
            for key, event in log.items():
                scores[key] = event["correlation"]
                if event["answer"] is not None:
                    reads[event["segment"]][key[0]] = event["answer"]
                decisions[event["action"]] += 1
                audit.write(json.dumps(dict(frame_id=key[0], temp_track_id=key[1], **event))+"\n")
                if quality_filter and event["action"] != "template":
                    tiles.append(tile(candidates[key][0], key, *assess(candidates[key][0])))
                    if len(tiles) == 25:
                        save_sheet(out, tiles, page)
                        page += 1
        if tiles:
            save_sheet(out, tiles, page)
    counts = Counter(mapping.values())
    for frame in previews.values():
        for p in frame["players"]:
            p["id"] = mapping.get((frame["id"], p["id"]), p["id"])
    review["tracker"] += " / jersey identities"
    save_review(out / "review.html", review)
    save_json(out / "calibration.json", model)

    def revised(writer):
        for fid, group in groupby(read_tracks(run / "tracks.parquet"), lambda r: r.frame_id):
            used = set()
            for row in group:
                if row.label != "player":
                    yield row
                    continue
                key = fid, row.temp_track_id
                i = lookup.get(key)
                identity = mapping.get(key, row.temp_track_id)
                if identity in used:
                    raise ValueError(f"Duplicate player identity at frame {fid}")
                used.add(identity)
                writer.writerow([fid, row.timestamp_s, row.temp_track_id, i, teams.get(i),
                                 key in scores, scores.get(key), reads.get(i, {}).get(fid), identity])
                yield replace(row, temp_track_id=identity)

    cache = out / "tracks.parquet"
    with (out / "identities.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["frame_id", "timestamp_s", "temp_track_id", "segment", "team",
                         "sampled", "correlation", "number_read", "player_id"])
        total = write_tracks(cache, revised(writer))
    positions = export_positions(cache, model, out / "positions.csv")
    result = dict(clip_id=ref["clip_id"], frames=len(times), rows=total, positions=positions,
                  reader="templates" if templates else "smolvlm", region=region, images=images,
                  excluded_seed_frames=sorted(seeds), sampled=len(scores),
                  number_reads=sum(map(len, reads.values())), confirmed_segments=confirmed_count,
                  conflicts=conflicts, links=confirmed_count-len(counts),
                  identified_observations=counts,
                  settings={k: v for k, v in vars(config).items()
                            if k.startswith(("JERSEY_", "SEGMENT_", "STITCH_"))})
    if active_filter != "off":
        with (out / "active_players.jsonl").open("w", encoding="utf-8") as log:
            for record in activity.values():
                log.write(json.dumps(record, allow_nan=False)+"\n")
        result["active_filter"] = dict(mode=active_filter, static_court=static_court,
                                       scored=len(activity), skipped_crops=skipped,
                                       would_reject=sum(not a["retain"] for a in activity.values()))
    if hybrid:
        result["reader"] = "hybrid"
    if routing != "off":
        result["routing"] = dict(mode=routing, actions=dict(decisions))
    elif quality_filter:
        result["quality_filter"] = dict(decisions)
    if smolvlm is not None:
        result["smolvlm"] = dict(single_tile=single_tile, **diagnostics)
    save_json(out / "summary.json", result)
    return result
