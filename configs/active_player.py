"""Experimental screening parameters. Preserve ambiguous players by default."""
# L2-regularized logistic fit on 27 matched active players and 52 matched
# nonplayers from four development frames. Scores have not been calibrated
# against the prevalence of active players in other games.
INTERCEPT = -1.63541944
WEIGHTS = {"scale": 1.96075612, "floor": 1.72526184, "perspective": .37744947}
MIN_PROBABILITY = .10
MOTION_RESCUE = .65
SCALE_RESCUE = .70
HEIGHT_CENTER = .20
LOG_HEIGHT_WIDTH = .52
