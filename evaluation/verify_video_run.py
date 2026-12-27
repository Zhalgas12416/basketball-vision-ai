"""Verify native evidence and box-score attribution in a completed video run."""

import argparse
from collections import Counter, defaultdict
from hashlib import file_digest
import json
from math import isfinite
from pathlib import Path

import av
import pyarrow.parquet as pq

from scripts.basketball_run import box_scores, evidence_playback, review_provenance, review_queue


def source_frames(video, start, end):
    with av.open(str(video)) as stream:
        for index, frame in enumerate(stream.decode(video=0)):
            if frame.time is None:
                raise ValueError(f"Source frame {index} has no timestamp")
            if index == 0:
                origin = frame.time
            seconds = round(frame.time - origin, 9)
            if end is not None and seconds >= end:
                break
            if seconds >= start:
                yield index, seconds, frame.width, frame.height


def check_outside_rim(analytics, perception, source, events, supplements, details, report):
    from adapters.rebound_foreground import recover_rebound_gaps
    from events.rim_exit import outside_exit, rebound_after_exit

    geometry = {row["frame_id"]: row for row in pq.read_table(analytics/"camera_geometry.parquet").to_pylist()}
    balls = pq.read_table(analytics/"ball_trajectory.parquet").to_pylist()
    original = {row["frame_id"]: row for row in balls}
    foreground = {row["frame_id"]: row for row in supplements}
    exits, rebounds = {}, {}
    for event in events:
        proof = [row for row in event["evidence"] if row["kind"].startswith("outside_rim_")]
        if not proof:
            continue
        if event["event_type"] == "REBOUND":
            key = event["shot_event_id"]
            if key in rebounds:
                raise ValueError("Multiple review rebounds claimed one outside-rim exit")
            rebounds[key] = event
        elif event["event_type"] == "SHOT_ATTEMPT" and event["outcome"] == "MISSED":
            if outside_exit(event, geometry, original, foreground) != proof:
                raise ValueError("Outside-rim evidence differs from the native observations")
            exits[event["event_id"]] = (event, proof[-1])
        else:
            raise ValueError("Unexpected outside-rim evidence")
    recovered = {int(key): rows for key, rows in details["observations"].items()}
    expected_report = dict(outside_exits=len(exits), rebound_candidates=len(rebounds),
                           searched_gaps=details["searched_gaps"], recovered_centers=sum(map(len, recovered.values())))
    if (not set(recovered) <= {exit_end["frame_id"] for _, exit_end in exits.values()}
            or not set(rebounds) <= exits.keys()):
        raise ValueError("Outside-rim report differs from the event ledger")
    for exit_frame, rows in recovered.items():
        for row in rows:
            fid, left, right = (row[k] for k in ("frame_id", "before_frame_id", "after_frame_id"))
            if (not exit_frame <= left < fid < right or not original[left]["accepted"] or not original[right]["accepted"]
                    or original[fid]["raw_u"] is not None or row["timestamp_s"] != original[fid]["timestamp_s"]
                    or not all(isfinite(row[k]) for k in ("raw_u", "raw_v", "foreground_score"))):
                raise ValueError("Invalid rebound foreground provenance")
    if source is not None:
        replay, searched = recover_rebound_gaps(source, geometry, original, [end for _, end in exits.values()])
        if replay != recovered or searched != details["searched_gaps"]:
            raise ValueError("Rebound foreground measurements differ from the source video")
    paired, players = [], []
    if exits:
        people = defaultdict(list)
        for row in pq.read_table(perception/"team_timeline.parquet").to_pylist():
            people[row["frame_id"]].append(row)
        players = pq.read_table(analytics/"players.parquet").to_pylist()
        by_key = {(p["frame_id"], p["temp_track_id"]): p for p in players}
        for key, (shot, end) in exits.items():
            expected = rebound_after_exit(shot, end, balls, recovered.get(end["frame_id"], ()), people, by_key)
            actual = rebounds.get(key)
            if bool(expected) != bool(actual):
                raise ValueError("Outside-rim rebound coverage differs from the possession replay")
            if expected is not None:
                paired.append((expected, actual))

    blue_team = details.get("rebound_blue_team")
    if blue_team is not None:
        from events.rebound_identity import attribute_rebound_jerseys, rebound_identity, rebound_identity_window

        if blue_team not in ("A", "B"):
            raise ValueError("Invalid rebound jersey team")
        unresolved = [(expected, actual) for expected, actual in paired if expected["player_id"] is None]
        if source is not None:
            sampled = attribute_rebound_jerseys(source, [expected for expected, _ in unresolved], players, blue_team)
        else:
            by_track, by_frame = defaultdict(list), defaultdict(list)
            for player in players:
                by_track[player["temp_track_id"]].append(player)
                by_frame[player["frame_id"]].append(player)
            targets = set()
            for expected, actual in unresolved:
                if expected["team"] != blue_team:
                    continue
                track = expected["temporary_track_id"]
                window = rebound_identity_window(by_track[track], expected)
                targets.update((row["frame_id"], track) for row in window if row["frame_id"] % 3 == 0)
                votes = [row for row in actual["evidence"] if row["kind"] == "rebound_jersey"]
                name = rebound_identity(window, votes, by_frame, expected)
                if name is not None:
                    expected["player_id"] = name
                    expected["evidence"].extend(votes)
            sampled = len(targets)
        expected_report.update(rebound_jersey_sampled_crops=sampled,
                               rebound_jersey_attributed=sum(expected["player_id"] is not None
                                                             for expected, _ in unresolved))
    if report != expected_report:
        raise ValueError("Outside-rim report differs from the event ledger")
    for expected, actual in paired:
        if (any(actual[field] != value for field, value in expected.items() if field not in ("status", "evidence"))
                or [row for row in actual["evidence"] if row["kind"] != "reviewed_native_frame"] != expected["evidence"]):
            raise ValueError("Outside-rim rebound differs from the possession replay")


def check_autonomous_export(event_export, status, events):
    """Check exported provenance without making a claim about the source pixels."""
    if ("scoreboard" in status or (event_export/"scoreboard.json").exists()):
        raise ValueError("Autonomous validation requires an export without scoreboard inputs")
    if status.get("input_mode") != "automatic" or status.get("reviewed_events") != 0:
        raise ValueError("Autonomous validation requires an automatic summary with zero reviewed events")
    for event in events:
        assisted = any(row["kind"].startswith(("scoreboard", "reviewed_", "oracle_"))
                       or row["kind"] == "matching_annotated_outcome" for row in event["evidence"])
        if event.get("input_mode") != "automatic" or "review_source" in event or assisted:
            raise ValueError(f"Event {event['event_id']} contains assisted or oracle provenance")


def check(run, perception_cache=None, source_video=None, *, event_export=None, require_autonomous=False):
    def load(path):
        return json.loads(path.read_text(encoding="utf-8"))

    perception = perception_cache or run/"perception"
    event_export = event_export or run/"events"
    timing = pq.read_table(perception/"frames.parquet").to_pylist()
    if not timing:
        raise ValueError("Empty native timeline")
    native = {r["frame_id"]: r["timestamp_s"] for r in timing}
    summary = load(run/"summary.json")
    if source_video is not None:
        with source_video.open("rb") as file:
            if file_digest(file, "sha256").hexdigest() != summary["video_sha256"]:
                raise ValueError("Source video differs from the capture")
        interval = json.loads((perception/"summary.json").read_text(encoding="utf-8"))
        actual = source_frames(source_video, interval["start"], interval["end"])
        for row, (index, seconds, width, height) in zip(timing, actual, strict=True):
            if (row["frame_id"] != index or abs(row["timestamp_s"] - seconds) > 1e-6
                    or (row["width"], row["height"]) != (width, height)):
                raise ValueError(f"Capture differs from the source video at native frame {index}")
    for name in ("timeline", "ball_trajectory"):
        rows = pq.read_table(run/f"analytics/{name}.parquet", columns=["frame_id", "timestamp_s"]).to_pylist()
        if [(r["frame_id"], r["timestamp_s"]) for r in rows] != list(native.items()):
            raise ValueError(f"{name} differs from the native frame timeline")
    if len(native) != len(timing) or len(native) != summary["frames"]:
        raise ValueError("Native frame count mismatch")
    if "moving_camera" in summary:
        path = run/"analytics/camera_geometry.parquet"
        camera = pq.read_table(path)
        if (camera.schema.metadata or {}).get(b"video_sha256") != summary["video_sha256"].encode():
            raise ValueError("Moving geometry belongs to a different source")
        projected = {}
        rims = 0
        for row, frame in zip(camera.to_pylist(), timing, strict=True):
            if row["frame_id"] != frame["frame_id"] or abs(row["timestamp_s"] - frame["timestamp_s"]) > 1e-6:
                raise ValueError("Moving geometry differs from the native timeline")
            projected[row["frame_id"]] = row["image_to_court"] is not None
            rims += row["rim"] is not None
            if not projected[row["frame_id"]] and row["rim"] is not None:
                raise ValueError("Unregistered frame contains a rim")
        metrics = dict(registered_frames=sum(projected.values()), visible_rim_frames=rims)
        if summary["moving_camera"] != metrics:
            raise ValueError("Moving geometry coverage differs from the report")
        for row in pq.read_table(run/"analytics/players.parquet", columns=["frame_id","X","Y"]).to_pylist():
            if not projected[row["frame_id"]] and (row["X"] is not None or row["Y"] is not None):
                raise ValueError("Unregistered frame contains a projected player")
    events = load(event_export/"events.json")
    ids = {e["event_id"] for e in events}
    origin = timing[0]["timestamp_s"]
    for event in events:
        points = [(event["start_frame_id"], event["timestamp_s"]),
                  (event["end_frame_id"], event["end_timestamp_s"])]
        points.extend((r["frame_id"], r["timestamp_s"]) for r in event["evidence"])
        if any(native.get(frame) != time for frame, time in points):
            raise ValueError(f"Event {event['event_id']} has misaligned native evidence")
        if "evidence_playback" in event and event["evidence_playback"] != evidence_playback(event, origin):
            raise ValueError(f"Event {event['event_id']} has misaligned playback evidence")
        if any(event[k] not in ids for k in ("shot_event_id", "pass_event_id") if k in event):
            raise ValueError(f"Event {event['event_id']} refers to a missing event")
    scores = box_scores(events)
    if scores != load(event_export/"box_score.json"):
        raise ValueError("Box score differs from the event ledger")
    if review_queue(events, scores, origin) != load(event_export/"review_queue.json"):
        raise ValueError("Review queue differs from the event ledger")
    status_path = event_export/"summary.json"
    status = load(status_path) if status_path.exists() else {}
    if require_autonomous:
        check_autonomous_export(event_export, status, events)
    if "by_event_input_mode" in status and status["by_event_input_mode"] != review_provenance(events, scores):
        raise ValueError("Event provenance totals differ from the event ledger")
    if "scoreboard" in status:
        from adapters.scoreboard import score_updates

        board = load(event_export/"scoreboard.json")
        readings = board["readings"]
        reading_ids = [row["frame_id"] for row in readings]
        if (reading_ids != sorted(set(reading_ids))
                or any(native.get(row["frame_id"]) != row["timestamp_s"] for row in readings)
                or list(score_updates(readings)) != board["updates"]):
            raise ValueError("Scoreboard updates differ from the native score readings")
        changes = {change["frame_id"]: change for change in board["updates"]}
        used = set()
        shooter_events = []
        for event in events:
            for item in event["evidence"]:
                if item["kind"] != "scoreboard_increase":
                    continue
                frame = item["frame_id"]
                if (frame in used or changes.get(frame) != item or event["team"] != item["team"]
                        or event["points"] != item["points"] or event["status"] != "CONFIRMED"
                        or event["outcome"] != "MADE"):
                    raise ValueError("Scoreboard evidence differs from the credited team scoring")
                used.add(frame)
                if event["player_id"] is not None or any(row["kind"] == "shooter_release" for row in event["evidence"]):
                    shooter_events.append(event)
        if status["scoreboard"] != dict(readings=len(readings), updates=len(changes), corroborated=len(used)):
            raise ValueError("Scoreboard totals differ from the replay report")
        if sum(event["player_id"] is not None for event in shooter_events) != status.get("shot_attribution", {}).get("attributed", 0):
            raise ValueError("Scoreboard player credit lacks an attribution report")
        if shooter_events or "shot_launch_recovery" in status:
            from events.shot_attribution import (DARK_ZERO_METHOD, _identity, flight_support, identity_rows,
                                                 release_support, with_recovered_launch)

            balls = pq.read_table(run/"analytics/ball_trajectory.parquet").to_pylist()
            players = pq.read_table(run/"analytics/players.parquet").to_pylist()
            by_frame = defaultdict(dict)
            by_track = defaultdict(list)
            for player in players:
                by_frame[player["frame_id"]][player["temp_track_id"]] = player
                by_track[player["temp_track_id"]].append(player)
            recovered = {}
            if "shot_launch_recovery" in status:
                recovered = load(event_export/"shot_launch_recovery.json")
                if status["shot_launch_recovery"] != dict(requests=len(recovered), observations=sum(map(len,recovered.values()))):
                    raise ValueError("Launch recovery totals differ from the replay report")
                original = {row["frame_id"]: row for row in balls}
                shot_starts = {str(event["start_frame_id"]) for event in events if event["event_type"] == "SHOT_ATTEMPT"}
                for key, measurements in recovered.items():
                    ids = [row["frame_id"] for row in measurements]
                    if (key not in shot_starts or ids != sorted(set(ids))
                            or any(original[row["frame_id"]]["raw_u"] is not None
                                   or native[row["frame_id"]] != row["timestamp_s"] or not row["accepted"]
                                   or not all(isfinite(row[field]) for field in ("raw_u", "raw_v", "foreground_score"))
                                   for row in measurements)):
                        raise ValueError("Invalid launch observations on the native shot timeline")
            dark_crops = defaultdict(list)
            for event in shooter_events:
                observations = recovered.get(str(event["start_frame_id"]), ())
                shot_balls = with_recovered_launch(balls, observations)
                release = release_support(event, shot_balls, by_frame, sustained=bool(observations))
                observations = [row for row in event["evidence"] if row["kind"] == "shooter_release"]
                if (release is None or release[0] != event.get("shooter_track_id")
                        or [(row["frame_id"], row["raw_u"], row["raw_v"]) for row in release[1]]
                        != [(row["frame_id"], row["ball_u"], row["ball_v"]) for row in observations]):
                    raise ValueError("Credited shooter lacks the observed release evidence")
                track, frames = release
                center = frames[1]
                shooter = by_frame[center["frame_id"]][track]
                flight = flight_support(event, shot_balls, frames, shooter["y2"]-shooter["y1"])
                observed_flight = [row for row in event["evidence"] if row["kind"] == "shooter_flight"]
                if (not flight
                        or [(row["frame_id"], row["raw_u"], row["raw_v"]) for row in flight[1:]]
                        != [(row["frame_id"], row["ball_u"], row["ball_v"]) for row in observed_flight]):
                    raise ValueError("Credited shooter lacks observed flight between release and rim")
                if event["player_id"] is None:
                    continue
                votes = [row for row in event["evidence"] if row["kind"] == "shooter_jersey"]
                dark = any(row.get("method") == DARK_ZERO_METHOD for row in votes)
                local_track = identity_rows(by_track[track], shooter, dark_zero=dark)
                allowed = {row["frame_id"] for row in local_track}
                if (len({row["frame_id"] for row in votes}) != len(votes)
                        or any(row["frame_id"] not in allowed for row in votes)
                        or _identity(local_track, votes, event["team"]) != event["player_id"]):
                    raise ValueError("Credited shooter lacks consistent track identity evidence")
                if dark:
                    for vote in votes:
                        if (vote.get("method") != DARK_ZERO_METHOD or vote["digit"] != "0"
                                or vote["frame_id"] % 3 or not isinstance(vote.get("glyph"), list)
                                or len(vote["glyph"]) != 6):
                            raise ValueError("Invalid bright zero evidence")
                        dark_crops[vote["frame_id"]].append((track, vote["glyph"]))
            if dark_crops and source_video is not None:
                import numpy as np
                from adapters.video import iter_frames
                from identification.bright_jersey import read_bright_zero

                start, end = native[min(dark_crops)], native[max(dark_crops)]
                pending = set(dark_crops)
                for frame in iter_frames(source_video, start, end + 1e-7, frame_ids=dark_crops):
                    pending.remove(frame.frame_id)
                    for track, glyph in dark_crops[frame.frame_id]:
                        row = by_frame[frame.frame_id][track]
                        box = tuple(round(row[field]) for field in ("x1", "y1", "x2", "y2"))
                        if read_bright_zero(np.asarray(frame.image.crop(box).convert("L"))) != glyph:
                            raise ValueError("Bright zero evidence differs from the native crop")
                if pending:
                    raise ValueError("Source does not cover the bright zero evidence")
    if "rim_foreground" in status:
        foreground = load(event_export/"rim_foreground.json")
        if {key: len(value) for key, value in foreground.items()} != status["rim_foreground"]:
            raise ValueError("Rim foreground totals differ from the replay report")
        raw = {row["frame_id"]: row for row in pq.read_table(
            run/"analytics/ball_trajectory.parquet", columns=["frame_id", "raw_u", "accepted"]).to_pylist()}
        allowed = set()
        for request in foreground["requests"]:
            before, after = request["before_frame_id"], request["after_frame_id"]
            duration = native[after] - native[before]
            backward = request["reason"] == "observed_below_rim_descent"
            lateral = request["reason"] == "observed_lateral_exit"
            if ((lateral and ("rim_lateral_recovery" not in status or not .18 <= duration <= .60))
                    or request["reason"] not in ("observed_below_rim_descent", "observed_rim_bracket", "observed_lateral_exit")
                    or not .12 < duration <= (.48 + 1e-9 if backward else .66)
                    or not raw[after]["accepted"] or (not backward and not raw[before]["accepted"])):
                raise ValueError("Rim foreground request lacks a valid observed bracket")
            frames = set(range(before if backward else before + 1, after))
            if allowed & frames or (not lateral and any(raw[i]["raw_u"] is not None for i in frames)):
                raise ValueError("Rim foreground request repeats or overwrites an observation")
            allowed.update(frames)
        supplements = {}
        for observation in foreground["observations"]:
            frame = observation["frame_id"]
            if (frame not in allowed or frame in supplements or native[frame] != observation["timestamp_s"]
                    or raw[frame]["raw_u"] is not None
                    or not all(isfinite(observation[key]) for key in ("ball_u", "ball_v", "foreground_score"))):
                raise ValueError("Invalid native rim foreground observation")
            supplements[frame] = observation
        for event in events:
            for item in event["evidence"]:
                if item["kind"] == "rim_foreground" and supplements.get(item["frame_id"]) != item:
                    raise ValueError("Event rim foreground evidence differs from its observation")
        if status.get("rim_lateral_recovery"):
            import numpy as np
            from adapters.rim_foreground import recover, request_lateral_gaps

            camera = pq.read_table(run/"analytics/camera_geometry.parquet").to_pylist()
            balls = pq.read_table(run/"analytics/ball_trajectory.parquet", columns=["raw_u", "raw_v", "accepted"]).to_pylist()
            coordinates = np.asarray([(row["raw_u"], row["raw_v"]) for row in balls], dtype=float)
            accepted = [row["accepted"] for row in balls]
            first_id = camera[0]["frame_id"]
            ordinary = [row for row in foreground["requests"] if row["reason"] != "observed_lateral_exit"]
            excluded = {i-first_id for row in ordinary for i in range(
                row["before_frame_id"] + (row["reason"] == "observed_rim_bracket"), row["after_frame_id"])}
            gaps = request_lateral_gaps(camera, coordinates, accepted, excluded, budget=12-len(ordinary))
            expected = [(camera[gap.before]["frame_id"], camera[gap.after]["frame_id"]) for gap in gaps]
            actual = [(row["before_frame_id"], row["after_frame_id"]) for row in foreground["requests"]
                      if row["reason"] == "observed_lateral_exit"]
            if expected != actual:
                raise ValueError("Lateral rim requests differ from the frozen detector and camera observations")
            if source_video is not None and actual:
                _, hits = recover(source_video, camera, coordinates, accepted, lateral=True,
                                  backfill=any(row["reason"] == "observed_below_rim_descent" for row in ordinary))
                for gap in gaps:
                    for i in gap.missing():
                        replay = hits.get(i)
                        item = supplements.get(camera[i]["frame_id"])
                        if item is not None and (replay is None or
                                (replay.u, replay.v, replay.foreground_score) !=
                                (item["ball_u"], item["ball_v"], item["foreground_score"])):
                            raise ValueError("Lateral foreground differs from the source crop")
    if "outside_rim_review" in status:
        if "rim_foreground" not in status:
            raise ValueError("Outside-rim review requires native rim foreground evidence")
        check_outside_rim(run/"analytics", perception, source_video, events, foreground["observations"],
                          load(event_export/"outside_rim_review.json"), status["outside_rim_review"])
    video = event_export/"annotated_tracking.mp4"
    rendered_frames = maximum_error_s = None
    if video.exists():
        rendered_frames, maximum_error_s = 0, 0.
        with av.open(str(video)) as stream:
            video_stream = stream.streams.video[0]
            tolerance_s = float(video_stream.time_base) + 1e-9
            for row, frame in zip(timing, stream.decode(video=0), strict=True):
                if frame.time is None:
                    raise ValueError("Annotated video frame has no playback timestamp")
                error = abs(frame.time - (row["timestamp_s"] - origin))
                if error > tolerance_s:
                    raise ValueError(f"Annotated playback timestamp differs at native frame {row['frame_id']}")
                maximum_error_s = max(maximum_error_s, error)
                rendered_frames += 1
    result = dict(source_video_verified=source_video is not None, native_frames=len(native), rendered_frames=rendered_frames,
                  maximum_playback_timestamp_error_s=maximum_error_s,
                  duration_s=timing[-1]["timestamp_s"] - timing[0]["timestamp_s"],
                  event_status=dict(Counter(e["status"] for e in events)), box_score_matches_events=True)
    if require_autonomous:
        result["autonomous_event_provenance_verified"] = True
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--perception-cache", type=Path)
    parser.add_argument("--event-export", type=Path, help="verify a separate replay of the run's saved analytics")
    parser.add_argument("--video", type=Path, help="verify coverage against the original local recording")
    parser.add_argument("--require-autonomous", action="store_true",
                        help="require event provenance without scoreboard, review or oracle inputs")
    args = parser.parse_args()
    print(json.dumps(check(args.run, args.perception_cache, args.video, event_export=args.event_export,
                           require_autonomous=args.require_autonomous), indent=2))
