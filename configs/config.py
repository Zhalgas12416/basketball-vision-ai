"""Defaults for the CPU run. The landmark file sets the court dimensions and units."""

REFERENCE_TIME_S = 7.0
TEMPLATE_MIN_SCORE = 0.65
SEARCH_RADIUS_PX = 48
BALL_MIN_CONFIDENCE = 0.35
# Dynamic crop motion in original pixels and presentation seconds.
CROP_LEAD_S = 0.20
CROP_MAX_SPEED_PX_S = 1600.0
CROP_LOST_S = 0.75
CROP_TILE_OVERLAP = 0.25
CROP_CENTER_FRACTION = 0.5  # hold the window while the forecast stays in its central half
CROP_SINGLE_MARGIN = 0.125  # only chase an unconfirmed point near a chunk's crop edge
CROP_MIN_RGB_CHANGE = 8.0  # mean absolute 8-bit difference from fixed-camera reference
# Fixed-view dark orange ball. Thresholds are image scores, not probabilities.
BALL_DIAMETER_PX = 32
COLOR_ACQUIRE_SCORE = 0.56
COLOR_MEMORY_S = 0.06
COLOR_SPEED_DIAMETERS_S = 24.0
# Offline gap recovery for the fixed-view dark orange ball.
RECOVERY_BRIDGE_S = 0.5
RECOVERY_RADIUS_DIAMETERS = 1.5
RECOVERY_BRIDGE_SCORE = 0.30
RECOVERY_EDGE_S = 0.65
RECOVERY_EDGE_SCORE = 0.45
RECOVERY_PAIR_S = 0.25
RECOVERY_MIN_MOTION_DIAMETERS = 0.25
# R-G ramps up, plateaus and falls. R and G fade above the darker ball tones.
COLOR_RED_EXCESS = (9, 24, 42, 55)
COLOR_RED_FADE = (90, 120)
COLOR_GREEN_FADE = (60, 85)
FRAME_STRIDE = 1
PERSON_MIN_SCORE = 0.5
PERSON_LOW_SCORE = 0.2  # continuation only, never starts a new track
PLAYER_MAX_GAP_S = 0.4
PLAYER_VELOCITY_TAU_S = 0.08
PLAYER_SPEED_HEIGHTS_S = 5.0
PLAYER_BOX_TAU_S = 0.06
PLAYER_MISS_COST = 1.65
PLAYER_WEAK_IOU = 0.25
PLAYER_WEAK_MAX_GAP_S = 0.2
PLAYER_KIT_HISTORY = 7  # most recent clean, strong torso samples
PLAYER_KIT_MIN_SAMPLES = 2
PLAYER_KIT_NOISE = 0.12  # tolerate small changes in light and pose
PLAYER_KIT_CONFLICT = 0.40
PLAYER_KIT_PENALTY = 1.70
NMS_IOU = 0.5
PREVIEW_HZ = 10

# Team assignment on the saved preview grid
TORSO_FRACTIONS = (0.22, 0.21, 0.78, 0.50)
TEAM_MAX_IOU = 0.15
TEAM_MIN_BLUR_VARIANCE = 8.0
TEAM_MIN_SAMPLES = 3
TEAM_MIN_AGREEMENT = 0.80
TEAM_MIN_SEPARATION = 0.18

# Offline jersey readings and tracklet association. Times are presentation seconds.
JERSEY_MIN_DETAIL = 9.725  # calibrated on native torso crops, 8-bit gray units
JERSEY_INTERVAL_S = 0.15
JERSEY_MIN_VOTES = 2
JERSEY_MIN_AGREEMENT = 0.75
JERSEY_MIN_CORRELATION = 0.78
JERSEY_MIN_MARGIN = 0.08
JERSEY_HEIGHTS = (0.10, 0.12, 0.14, 0.16)  # fractions of player height
JERSEY_WIDTH_SCALES = (0.70, 0.85, 1.0, 1.05)
JERSEY_BATCH_SIZE = 2
JERSEY_MAX_PREVIEW_ERROR = 20  # 99th percentile of downsampled RGB differences
SEGMENT_MAX_GAP_S = 0.16
SEGMENT_JITTER = 0.25  # player heights
STITCH_MAX_GAP_S = 1.5
STITCH_SPEED = 2.0  # player heights per second
STITCH_MAX_TAIL_S = 0.25

# Provisional possession, in original pixels scaled by each player's height
CONTROL_RADIUS = 0.32
CONTROL_MARGIN = 0.06
CONTROL_LOCK_FRAMES = 5
CONTROL_MAX_STEP_S = 0.12
CONTROL_TRACK_GRACE_S = 0.08
PASS_MIN_FLIGHT_FRAMES = 2
PASS_MAX_S = 1.25

# Opt-in temporal routing. Durations use presentation seconds.
JERSEY_RECHECK_S = 0.8
JERSEY_RECHECK_MAX_S = 1.6
JERSEY_RECHECK_GAP_S = 0.55
JERSEY_ROUTE_WINDOW = 6
JERSEY_TOP_K = 3
JERSEY_DETAIL_SWEEP = (6., 8., 11., 13., 15.)
JERSEY_CORRELATION_SWEEP = (.70, .74, .82, .86)
JERSEY_MARGIN_SWEEP = (.04, .12, .16)
JERSEY_AMBIGUOUS_FLOOR = .55
JERSEY_ROUTE_DETAIL = 11.0  # calibration candidate
