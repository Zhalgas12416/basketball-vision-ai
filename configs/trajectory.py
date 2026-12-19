"""Trajectory defaults for native image coordinates. Tune on held-out sequences."""

METHODS = ("raw", "linear", "savgol", "cv", "ca", "rts", "hybrid", "bridge", "gap_ca")
DEFAULTS = dict(
    max_gap=0.25,  # seconds since last accepted observation
    sigma=4.0,     # observation standard deviation, pixels per axis
    process=3000.0,  # characteristic acceleration, pixels/s²
    gate=16.0,     # squared Mahalanobis distance in two dimensions
    max_std=50.0,  # maximum position prediction standard deviation, pixels
)

# Development sweep on frames before the evaluation split.
SIGMAS = (3., 6., 9.)
PROCESSES = (3000., 9000., 18000.)
GATES = (9., 25.)
LIMITS = dict(max_gap=.15, max_std=15.)
BRIDGE_SIGMA = 6.
BRIDGE_ACCEL = 5000.
MAX_BRIDGE_SPEED = 2000.
CONTROL_COAST_S = .06
CONTROL_MAX_STD = 10.
TOLERANCE = 16.0
