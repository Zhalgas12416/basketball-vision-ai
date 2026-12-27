"""Join an identified player cache to a native-pixel ball stream, one frame at a time."""
import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import replace
from hashlib import file_digest
from itertools import product, zip_longest
import json
from pathlib import Path
import re
from time import perf_counter

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from adapters.base_tracker import Observation
from adapters.player_recovery import iou
from scripts.analysis_run import aligned_frames, frame_groups
from configs import trajectory as cfg
from events.possession import possessions
from geometry.calibration import fit_calibration
from geometry.court_homography import foot_points, project_points
from geometry.trajectory import reconstruct
from identification.lower_leg_role import lower_leg_vetoes
from scripts.trajectory_evaluation import evaluate, synthetic


def finite(x):
    return float(x) if np.isfinite(x) else None


def records(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        yield from csv.DictReader(f)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def key(row):
    return dict(clip_id=row.clip_id, frame_id=row.frame_id, timestamp_s=row.timestamp_s)


def calibration(run, landmarks=None):
    saved = json.loads((run/"calibration.json").read_text())
    spec = saved["reference"]
    if landmarks:
        new = json.loads(landmarks.read_text())
        if any(new[k] != spec[k] for k in ("clip_id", "frame_id", "image_size", "timestamp_s")):
            raise ValueError("Landmarks must describe the same source frame")
        spec = new
    model = fit_calibration(spec)
    h = np.asarray(model["image_to_court"])
    if not landmarks and not np.allclose(h, saved["image_to_court"]):
        raise ValueError("Saved homography differs from its landmarks")
    model["condition_number_image_to_court"] = float(np.linalg.cond(h))
    model["check_points"] = sum(r["check"] for r in model["residuals"])
    model["fit_points"] = len(model["residuals"])-model["check_points"]
    return model


def referee_intervals(path, ref):
    officials = defaultdict(list)
    if path:
        for row in records(path):
            first, last = int(row["first"]), int(row["last"])
            if row["clip_id"] != ref["clip_id"] or row["role"] != "referee" or first > last:
                raise ValueError("Invalid role interval")
            officials[row["temp_track_id"]].append((first, last))
    return officials


def join(run, ball_run, model, roles=None):
    ref = model["reference"]
    identities, used = {}, set()
    for item in records(run/"identities.csv"):
        k = int(item["frame_id"]), item["player_id"]
        old = k[0], item["temp_track_id"]
        if k in identities or old in used or not k[1] or not old[1]:
            raise ValueError("Non-unique or empty identity")
        identities[k] = item
        used.add(old)
    officials = referee_intervals(roles, ref)
    sequence, players, teams = [], [], {}
    for people, ball in aligned_frames(run, ball_run, ref):
        fid = ball.frame_id
        if fid != ref["frame_id"] + len(sequence):
            raise ValueError("Sparse timeline. Supply every frame, including explicit gaps")
        corrected = []
        for person in people:
            pid = person.temp_track_id
            if person.label == "referee":
                corrected.append(person)
                continue
            item = identities.pop((fid, pid), None)
            if item is None or not np.isclose(float(item["timestamp_s"]), ball.timestamp_s,
                                              rtol=0, atol=1e-6):
                raise ValueError(f"Missing or misaligned identity at {fid}")
            tid = item["temp_track_id"]
            official = any(a <= fid <= b for a, b in officials.get(tid, ()))
            if official:
                corrected.append(replace(person, label="referee"))
                continue
            team = item["team"] or None
            players.append(project_player(person, ball, model, tid, item["segment"] or None, team, teams))
            corrected.append(person)
        sequence.append((corrected, ball))
    if identities:
        raise ValueError("Unmatched player identity rows")
    return sequence, players, teams

PERSISTENT_ID = re.compile(r"([AB])#([0-9]{1,2})(?:-[0-9]+)?")


def project_player(person, ball, model, track, segment, team, teams, geometry=None):
    pid = person.temp_track_id
    match = PERSISTENT_ID.fullmatch(pid)
    if match and match[1] != team:
        raise ValueError("Stitched team mismatch")
    if pid not in teams:
        teams[pid] = team
    elif teams[pid] != team:
        teams[pid] = None
    x1, y1, x2, y2 = person.bbox_xyxy
    foot = foot_points([person.bbox_xyxy])
    matrix = model["image_to_court"] if geometry is None else geometry["image_to_court"]
    x = y = None
    if geometry is None:
        x, y = project_points(foot, matrix)[0]
    elif matrix is not None:
        matrix = np.reshape(matrix, (3, 3))
        projected = matrix @ [*foot[0], 1.]
        if np.isfinite(projected).all() and abs(projected[2]) > 1e-6:
            x, y = (float(value/projected[2]) for value in projected[:2])
    ref = model["reference"]
    left, bottom, right, top = ref["region"]
    return dict(**key(ball), player_id=pid, temp_track_id=track, segment=segment, team=team,
                persistent_id=pid if match else None, jersey=match[2] if match else None,
                player_source=person.source, player_score=person.confidence,
                x1=x1, y1=y1, x2=x2, y2=y2, foot_u=float(foot[0, 0]), foot_v=float(foot[0, 1]),
                X=None if x is None else float(x), Y=None if y is None else float(y), units=ref["units"],
                inside_region=None if x is None else bool(left <= x <= right and bottom <= y <= top))


def reference_role_vetoes(roles, reference_run, ref, frames, by_frame):
    """Transfer known referees by unique native-box overlap on the same frame."""
    intervals = referee_intervals(roles, ref)
    vetoes = set()
    for people, anchor in frame_groups(reference_run, ref):
        fid = anchor.frame_id
        if fid not in frames:
            continue
        if abs(frames[fid]["timestamp_s"] - anchor.timestamp_s) > 1e-6:
            raise ValueError(f"Role reference timestamp differs at frame {fid}")
        claims = Counter()
        for person in people:
            if not any(a <= fid <= b for a, b in intervals.get(person.temp_track_id, ())):
                continue
            overlaps = sorted((iou(person.bbox_xyxy, row["box"]), row["temp_track_id"])
                              for row in by_frame[fid])
            if not overlaps or overlaps[-1][0] < .90:
                continue
            if len(overlaps) > 1 and overlaps[-1][0] - overlaps[-2][0] < .20:
                continue
            claims[overlaps[-1][1]] += 1
        vetoes.update((fid, track) for track, count in claims.items() if count == 1)
    return vetoes


def join_experimental(run, ball_run, model, *, role_video=None, roles=None, role_reference=None, camera=None):
    """Join the complete ball interval to a covering experimental player run."""
    metadata = pq.read_table(run/"frames.parquet").to_pylist()
    frames = {f["frame_id"]: f for f in metadata}
    if not frames or len(frames) != len(metadata):
        raise ValueError("Empty or duplicate experimental frame metadata")
    moving = {}
    if camera is not None:
        for frame, row in zip(metadata, camera, strict=True):
            if (frame["frame_id"] != row["frame_id"]
                    or abs(frame["timestamp_s"] - row["timestamp_s"]) > 1e-6):
                raise ValueError("Moving geometry differs from the native frame timeline")
            moving[row["frame_id"]] = row
    by_frame = defaultdict(list)
    for row in pq.read_table(run/"team_timeline.parquet").to_pylist():
        frame = frames.get(row["frame_id"])
        if frame is None or not np.isclose(row["timestamp_s"], frame["timestamp_s"], rtol=0, atol=1e-6):
            raise ValueError("Experimental player row has no matching native frame")
        by_frame[row["frame_id"]].append(row)
    vetoes = lower_leg_vetoes(frames, by_frame, role_video) if role_video else set()
    sequence, players, teams = [], [], {}
    ref = model["reference"]
    reference_vetoes = reference_role_vetoes(roles, role_reference, ref, frames, by_frame) if role_reference else set()
    for _, ball in frame_groups(ball_run, ref):
        fid = ball.frame_id
        frame = frames.get(fid)
        if fid != ref["frame_id"] + len(sequence) or frame is None or not np.isclose(
                frame["timestamp_s"], ball.timestamp_s, rtol=0, atol=1e-6):
            raise ValueError(f"Experimental and ball caches differ at native frame {fid}")
        width, height = frame["width"], frame["height"]
        if [width, height] != ref["image_size"]:
            raise ValueError(f"Experimental and ball image sizes differ at frame {fid}")
        people, seen_tracks, seen_ids = [], set(), set()
        for row in by_frame[fid]:
            track = row["temp_track_id"]
            if not track or track in seen_tracks:
                raise ValueError(f"Duplicate or empty temporary track at frame {fid}")
            seen_tracks.add(track)
            team = row["team"]
            box = tuple(row["box"])
            if not (0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height):
                raise ValueError(f"Experimental player box outside raster at frame {fid}")
            if team == "NONPLAYER":
                # The possession engine uses this role to prevent a nearby
                # excluded person from granting control to a legitimate player.
                people.append(Observation(ball.clip_id, fid, ball.timestamp_s, "referee", box,
                                          row["original_source"], temp_track_id=track))
                continue
            pid = row.get("player_id") or track
            match = PERSISTENT_ID.fullmatch(pid)
            if match and match[1] != team:
                # Offline recovery can span a frame without supporting team evidence.
                pid = track
            if pid in seen_ids:
                raise ValueError(f"Duplicate experimental player identity at frame {fid}")
            seen_ids.add(pid)
            person = Observation(ball.clip_id, fid, ball.timestamp_s, "player", box,
                                 row["original_source"], confidence=row["confidence_detector"],
                                 temp_track_id=pid)
            player = project_player(person, ball, model, track, None, team if team in ("A", "B") else None,
                                    teams, moving.get(fid))
            if role_video:
                player["possession_role_veto"] = (fid, track) in vetoes
            if role_reference:
                player["reference_role_veto"] = (fid, track) in reference_vetoes
            if (fid, track) in vetoes or (fid, track) in reference_vetoes:
                person = replace(person, label="referee")
            players.append(player)
            people.append(person)
        sequence.append((people, ball))
    if not sequence:
        raise ValueError("Empty experimental analytics interval")
    return sequence, players, teams

def arrays(sequence):
    t = np.array([b.timestamp_s for _, b in sequence])
    xy = np.full((len(t), 2), np.nan)
    for i, (_, ball) in enumerate(sequence):
        if ball.bbox_xyxy is not None:
            xy[i] = np.asarray(ball.bbox_xyxy).reshape(2, 2).mean(axis=0)
    return t, xy


def labels_for(path, sequence):
    truth = np.full((len(sequence), 2), np.nan)
    states = {}
    ref = sequence[0][1]
    for row in records(path):
        fid = int(row["frame_id"])
        i = fid-ref.frame_id
        if row["clip_id"] != ref.clip_id or not 0 <= i < len(sequence) or fid in states:
            raise ValueError("Unpaired label")
        states[fid] = row["state"]
        if row["u"] or row["v"]:
            truth[i] = float(row["u"]), float(row["v"])
            if not np.isfinite(truth[i]).all():
                raise ValueError("Use blank coordinates for occluded observations")
    return truth, states


def ball_rows(sequence, z, result):
    rows = []
    for i, (_, raw) in enumerate(sequence):
        u, v = result["xy"][i]
        vu, vv = result["velocity"][i]
        au, av = result["acceleration"][i]
        cov = result["cov"][i]
        rows.append(dict(**key(raw), raw_u=finite(z[i, 0]), raw_v=finite(z[i, 1]),
                         ball_source=raw.source, ball_confidence=raw.confidence,
                         accepted=bool(result["accepted"][i]), u=finite(u), v=finite(v),
                         vu=finite(vu), vv=finite(vv), au=finite(au), av=finite(av),
                         cov_uu=finite(cov[0, 0]), cov_uv=finite(cov[0, 1]),
                         cov_vv=finite(cov[1, 1]), provenance=str(result["provenance"][i])))
    return rows


def controls(sequence, rows, teams):
    """Only accepted detections may advance the FSM. Coast an existing owner briefly."""
    def direct():
        for (people, ball), row in zip(sequence, rows, strict=True):
            if not row["accepted"]:
                yield people, replace(ball, source="missing", bbox_xyxy=None, confidence=None,
                                      mask_rle=None, temp_track_id=None)
            else:
                # Shift the measured box to the filtered centre, retaining its dimensions.
                dx, dy = row["u"]-row["raw_u"], row["v"]-row["raw_v"]
                x, y, r, b = ball.bbox_xyxy
                box = max(0., x+dx), max(0., y+dy), r+dx, b+dy
                yield people, replace(ball, bbox_xyxy=box)

    last = None
    for (people, _), row, state in zip(sequence, rows, possessions(direct(), teams), strict=True):
        if state["controller"]:
            last = state
        elif state["state"] != "MISSING":
            last = None
        elif last:
            owner = last["controller"]
            if (row["u"] is not None and row["cov_uu"] is not None
                    and max(row["cov_uu"], row["cov_vv"]) <= cfg.CONTROL_MAX_STD**2
                    and row["timestamp_s"]-last["timestamp_s"] <= cfg.CONTROL_COAST_S
                    and any(p.label == "player" and p.temp_track_id == owner for p in people)):
                state.update(state="CONTROL_GRACE", controller=owner, team=last["team"])
            else:
                last = None
        yield state


def possession_metrics(timeline, labels, prefix=""):
    counts = Counter()
    changes, delays = [], []
    previous = None
    for i, row in enumerate(timeline):
        truth = labels.get(row["frame_id"], "UNKNOWN")
        if truth == "UNKNOWN":
            previous = None
            continue
        # This measures control vs no player control, not player identity accuracy.
        expected = truth == "CONTROL"
        active = row[prefix+"controller"] is not None
        known = row[prefix+"state"] not in ("MISSING", "TRACK_GAP", "UNOBSERVED", "PENDING",
                                             "CONTESTED", "CONTROL_GRACE")
        counts["frames"] += 1
        counts["positive"] += int(expected)
        counts["decided"] += int(known)
        counts["correct"] += int(known and active == expected)
        counts["false_control"] += int(active and not expected)
        counts["correct_control"] += int(active and expected and known)
        if previous is not None and previous != expected:
            delay = None
            for other in timeline[i:]:
                if labels.get(other["frame_id"]) != truth:
                    break
                if other[prefix+"state"] in ("PLAYER_CONTROL", "EXCLUDED", "UNASSIGNED", "IN_FLIGHT"):
                    if (other[prefix+"controller"] is not None) == expected:
                        delay = other["timestamp_s"]-row["timestamp_s"]
                        delays.append(delay)
                        break
            changes.append(dict(frame_id=row["frame_id"], observed_delay_s=delay))
        previous = expected
    return dict(counts, accuracy=counts["correct"]/counts["frames"] if counts["frames"] else None,
                decided_accuracy=counts["correct"]/counts["decided"] if counts["decided"] else None,
                transitions=changes, detected_changes=len(delays))


def assemble(sequence, players, teams, z, result):
    balls = ball_rows(sequence, z, result)
    timeline = []
    for base, after in zip(possessions(sequence, teams), controls(sequence, balls, teams), strict=True):
        row = {k: after[k] for k in ("clip_id", "frame_id", "timestamp_s", "state", "controller")}
        row.update(raw_state=base["state"], raw_controller=base["controller"],
                   controller_team=after["team"])
        timeline.append(row)
    grouped = defaultdict(list)
    for person in players:
        grouped[person["frame_id"]].append(person)
    flat = []
    for frame, ball in zip(timeline, balls, strict=True):
        group = grouped[frame["frame_id"]]
        frame["player_count"] = len(group)
        frame["possession"] = (frame["controller"] if frame["state"] == "PLAYER_CONTROL"
                               else frame["state"])
        for player in group or [{}]:
            flat.append({**frame, **player, **ball})
    return timeline, balls, flat


def tuning(t, z, truth):
    trials = []
    for sigma, process, gate in product(cfg.SIGMAS, cfg.PROCESSES, cfg.GATES):
        options = dict(cfg.LIMITS, sigma=sigma, process=process, gate=gate)
        out = reconstruct(t, z, "rts", **options)
        errors = np.linalg.norm(out["xy"]-truth, axis=1)
        if np.isfinite(errors).any():
            trials.append(dict(options=options, hits=int((errors <= cfg.TOLERANCE).sum()),
                               misplaced=int((errors > cfg.TOLERANCE).sum()),
                               mean_px=float(np.nanmean(errors))))
    if not trials:
        raise ValueError("Calibration needs visible labelled observations")
    return sorted(trials, key=lambda x: (-x["hits"], x["misplaced"], x["mean_px"]))


def peak_memory():
    import sys
    if sys.platform == "win32":
        import ctypes as ct
        class Counters(ct.Structure):
            _fields_ = [("size", ct.c_ulong), ("faults", ct.c_ulong),
                        ("peak", ct.c_size_t), ("other", ct.c_size_t*7)]
        stats = Counters()
        stats.size = ct.sizeof(stats)
        handle = ct.windll.kernel32.GetCurrentProcess()
        if ct.windll.psapi.GetProcessMemoryInfo(ct.c_void_p(handle), ct.byref(stats), stats.size):
            return stats.peak/2**20
        return None
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(2**20 if sys.platform == "darwin" else 1024)


def process(args):
    start = perf_counter()
    experimental = getattr(args, "experimental_players", None)
    players_path = experimental or args.players
    role_veto = getattr(args, "dark_lower_leg_veto", False)
    if role_veto and (not experimental or not args.video):
        raise ValueError("Dark lower-leg veto requires --experimental-players and --video")
    role_reference = getattr(args, "role_reference", None)
    if role_reference and (not experimental or not args.roles):
        raise ValueError("Role reference requires --experimental-players and --roles")
    if experimental and args.roles and not role_reference:
        raise ValueError("Experimental role annotations require their original --role-reference cache")
    model = calibration(args.ball if experimental else players_path, args.landmarks)
    ref = model["reference"]
    if experimental:
        if args.video:
            saved = json.loads((experimental/"summary.json").read_text(encoding="utf-8"))
            with args.video.open("rb") as video:
                if file_digest(video, "sha256").hexdigest() != saved["video_sha256"]:
                    raise ValueError("Render video differs from the experimental source")
        sequence, players, teams = join_experimental(experimental, args.ball, model,
                                                     role_video=args.video if role_veto else None,
                                                     roles=args.roles, role_reference=role_reference)
    else:
        sequence, players, teams = join(players_path, args.ball, model, args.roles)
    t, z = arrays(sequence)
    truth, states = labels_for(args.labels, sequence)
    first = sequence[0][1].frame_id
    cut = args.split-first
    if not 0 < cut < len(t) or not np.isfinite(truth[cut:]).any():
        raise ValueError("Invalid evaluation split")
    prep = perf_counter()-start
    trials = tuning(t[:cut], z[:cut], truth[:cut])
    options = trials[0]["options"]
    methods = cfg.METHODS
    comparison = []
    audit = {}
    for path in [args.ball, *args.compare]:
        if path == args.ball:
            raw = z
        else:
            compared = frame_groups(path, ref) if experimental else aligned_frames(players_path, path, ref)
            compared = list(compared)
            for (_, expected), (_, other) in zip(sequence, compared, strict=True):
                if expected.frame_id != other.frame_id or abs(expected.timestamp_s - other.timestamp_s) > 1e-6:
                    raise ValueError("Comparison ball stream differs from the native interval")
            _, raw = arrays(compared)
        audit[path.name] = dict(observations=int(np.isfinite(raw[:, 0]).sum()))
        for name, s in [("calibration", slice(0, cut)), ("evaluation", slice(cut, None))]:
            for row in evaluate(t[s], raw[s], truth[s], methods, options):
                comparison.append(dict(source=path.name, period=name, **row))
    for row in synthetic(methods, options):
        comparison.append(dict(source="synthetic", period="simulation", **row))
    tick = perf_counter()
    result = reconstruct(t, z, args.method, **options)
    timeline, balls, flat = assemble(sequence, players, teams, z, result)
    args.out.mkdir(parents=True, exist_ok=False)
    for name, rows in (("timeline", timeline), ("players", players), ("ball_trajectory", balls)):
        pq.write_table(pa.Table.from_pylist(rows), args.out/(name+".parquet"))
    write_csv(args.out/"unified_timeline.csv", flat)
    write_csv(args.out/"reconstruction_comparison.csv", comparison)
    elapsed = prep + perf_counter()-tick
    # Reset both reconstructor and FSM at the boundary for scoring.
    ev = reconstruct(t[cut:], z[cut:], args.method, **options)
    evaluated, _, _ = assemble(sequence[cut:], [], teams, z[cut:], ev)
    raw_count = int(np.isfinite(z[:, 0]).sum())
    history = defaultdict(list)
    for p in players:
        history[p["temp_track_id"]].append((p["frame_id"], p["player_id"]))
    pairs = [(a, b) for h in history.values() for a, b in zip(h, h[1:])]
    report = dict(temporary_tracks=len(history),
                  track_gaps=sum(b[0] > a[0]+1 for a, b in pairs),
                  identity_label_changes=sum(a[1] != b[1] for a, b in pairs),
                  persistent_rows=sum(p["persistent_id"] is not None for p in players),
                  evaluation=next(r for r in comparison if r["source"] == args.ball.name
                                  and r["period"] == "evaluation" and r["method"] == args.method),
                  clip_id=ref["clip_id"], first=first, last=sequence[-1][1].frame_id,
                  split=args.split, frames=len(t), player_rows=len(players), flat_rows=len(flat),
                  players=players_path.name, source=args.ball.name, sources=audit,
                  raw_detections=raw_count, raw_coverage=raw_count/len(t),
                  method=args.method, provenance=dict(Counter(str(v) for v in result["provenance"])),
                  coverage=float(np.isfinite(result["xy"][:, 0]).mean()),
                  measurement_rejections=raw_count-int(result["accepted"].sum()),
                  calibration=model, tuning=trials, tolerance_px=cfg.TOLERANCE,
                  timing_s=elapsed, fps=len(t)/elapsed, peak_rss_mib=peak_memory(),
                  device="CPU", cuda_allocated_mib=0,
                  raw_control=possession_metrics(evaluated, states, "raw_"),
                  reconstructed_control=possession_metrics(evaluated, states),
                  player_rows_outside_region=sum(not p["inside_region"] for p in players),
                  observed_states=dict(Counter(r["state"] for r in timeline)),
                  role_exclusions=sum(p.label == "referee" for group, _ in sequence for p in group))
    if experimental:
        report["player_cache"] = "experimental_offline"
        report["experimental_frames_outside_interval"] = pq.read_metadata(experimental/"frames.parquet").num_rows - len(t)
    if role_reference:
        report["role_reference"] = role_reference.name
        report["reference_role_veto_rows"] = sum(p["reference_role_veto"] for p in players)
    if role_veto:
        report["dark_lower_leg_veto_rows"] = sum(p["possession_role_veto"] for p in players)
    if args.video:
        from visualization.timeline import render
        labels = {first+i: tuple(point) for i, point in enumerate(truth) if np.isfinite(point).all()}
        tick = perf_counter()
        render(args.video, args.out, timeline, players, balls, ref, labels)
        report.update(render_s=perf_counter()-tick, peak_with_video_mib=peak_memory())
    (args.out/"trajectory_metrics.json").write_text(json.dumps(report, allow_nan=False, indent=2))
    print(args.out, report["frames"], report["provenance"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    player_source = parser.add_mutually_exclusive_group(required=True)
    player_source.add_argument("--players", type=Path)
    player_source.add_argument("--experimental-players", type=Path,
                               help="scripts/experimental_pipeline.py result directory with role and optional jersey IDs")
    for arg in ("ball", "out", "labels", "landmarks", "roles", "video"):
        parser.add_argument("--"+arg, type=Path, required=arg in ("ball", "out", "labels"))
    parser.add_argument("--role-reference", type=Path,
                        help="cache holding the original boxes and track IDs used by --roles")
    parser.add_argument("--dark-lower-leg-veto", action="store_true",
                        help="screen sustained dark lower legs for experimental possession only")
    parser.add_argument("--compare", nargs="*", type=Path, default=[])
    parser.add_argument("--split", type=int, required=True)
    parser.add_argument("--method", choices=cfg.METHODS, default="gap_ca")
    process(parser.parse_args())
