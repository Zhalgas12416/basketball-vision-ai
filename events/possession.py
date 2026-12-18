"""Conservative, image-space player control from ordered frame observations."""

from math import hypot

from configs import config


def ball_evidence(people, ball, excluded):
    """Compare a ball centre to the chest of every person, including officials."""
    if ball.bbox_xyxy is None:
        return "MISSING", None
    l, t, r, b = ball.bbox_xyxy
    u, v = (l + r) / 2, (t + b) / 2
    nearby = []
    for person in people:
        x1, y1, x2, y2 = person.bbox_xyxy
        height = y2 - y1
        x, y = (x1 + x2) / 2, y1 + 0.36 * height
        distance = hypot(u - x, v - y) / height
        if distance <= config.CONTROL_RADIUS:
            if person.label == "referee" or person.temp_track_id in excluded:
                return "EXCLUDED", None
            nearby.append((distance, person.temp_track_id))
    if not nearby:
        return ("FREE" if people else "UNOBSERVED"), None
    nearby.sort(key=lambda pair: pair[0])
    if nearby[0][1] is None or (len(nearby) > 1 and
                               nearby[1][0] - nearby[0][0] < config.CONTROL_MARGIN):
        return "CONTESTED", None
    return "NEAR", nearby[0][1]


def possessions(frames, teams, excluded=()):
    """Yield a state for every frame. Only uninterrupted evidence links players."""
    last_time = None
    candidate = owner = None
    count = flight = 0
    release = last_control = None
    for people, ball in frames:
        now = ball.timestamp_s
        if last_time is not None and now - last_time > config.CONTROL_MAX_STEP_S:
            candidate = owner = release = None
            count = flight = 0
        last_time = now
        state, nearest = ball_evidence(people, ball, excluded)
        event = sender = controller = None
        if release is not None and now - release > config.PASS_MAX_S:
            owner = release = None
            flight = 0
        # A lost person box alone cannot establish that the ball was released.
        # Allow only that same ID to resume immediately, with fresh ball evidence.
        owner_visible = owner is not None and any(p.temp_track_id == owner for p in people)
        if owner is not None and not flight:
            recent = now - last_control <= config.CONTROL_TRACK_GRACE_S
            if state in ("FREE", "UNOBSERVED") and not owner_visible and recent:
                state = "TRACK_GAP"
            elif candidate is None and nearest == owner and recent:
                candidate, count = owner, config.CONTROL_LOCK_FRAMES - 1
            elif candidate is None or not owner_visible:
                owner = None
        if state == "NEAR":
            if nearest != candidate:
                # A different intervening candidate breaks an observed transfer.
                if candidate is not None:
                    owner = release = None
                    flight = 0
                count = 0
            candidate = nearest
            count += 1
            state = "PENDING"
            if count >= config.CONTROL_LOCK_FRAMES:
                state, controller = "PLAYER_CONTROL", candidate
                if (owner is not None and owner != controller
                        and flight >= config.PASS_MIN_FLIGHT_FRAMES
                        and teams.get(owner) and teams.get(controller)
                        and owner_visible):
                    sender = owner
                    event = ("PASS_CANDIDATE" if teams[owner] == teams[controller]
                             else "OPPONENT_CHANGE_CANDIDATE")
                owner, release, flight = controller, None, 0
                last_control = now
        else:
            if state == "FREE" and owner is not None and (candidate is None or not flight):
                if release is None:
                    release = now
                flight += 1
                state = "IN_FLIGHT"
            elif state != "TRACK_GAP":
                owner = release = None
                flight = 0
                if state == "FREE":
                    state = "UNASSIGNED"
            candidate, count = None, 0
        yield {"clip_id": ball.clip_id, "frame_id": ball.frame_id, "timestamp_s": now,
               "state": state, "candidate": candidate, "controller": controller,
               "team": teams.get(controller), "event": event, "from_id": sender}
