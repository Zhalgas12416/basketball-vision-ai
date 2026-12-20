"""Opt-in, CPU-only team discovery. Existing identification defaults are unchanged."""
CANDIDATE = dict(region="adaptive", space="hsv", method="gmm", metric="euclidean",
                 temporal="decay", threshold=.60, gate=True, aggregation="track",
                 adapt=False, minimum=0.)
MAX_RELATIVE_DISTANCE = 1.2
UPDATE_SCORE = .85
UPDATE_INTERVAL_S = 1.
UPDATE_WEIGHT = .2
MIN_UPDATE_SAMPLES = 2
GAP_S = .6
WINDOW_S = 1.2
HALF_LIFE_S = .35
MIN_HSV_DISTANCE = .05  # Low separation guard, not a calibrated probability.
