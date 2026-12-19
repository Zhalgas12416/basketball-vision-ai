"""Native pixels, body heights and seconds. Experimental, not league constants."""
RADIUS = .32
MARGIN = .06
RELEASE = .42
LOCK_S = .033
GRACE_S = .20
MAX_STEP = .12
HALF_LIFE = .24
MAX_SIGMA = 10.
PATCH_MIN = .72
PATCH_S = .65
MAX_COST = 2.
FEATURES = ("chest", "box", "boundary", "hand", "wrist", "fixed_px", "uncertainty",
            "velocity", "acceleration", "direction", "correlation", "separation", "proximity")
POLICIES = ("time", "asymmetric", "decay", "uncertain", "dribble", "hmm", "viterbi", "patch", "flow")
