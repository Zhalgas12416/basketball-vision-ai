"""Experimental recovery gates. Pixel distances are measured in source coordinates."""
MIN_HITS = 3
MAX_AGE = .80
MAX_FORECAST = .12
WEAK = .10
REGIONAL = .35
OVERLAP = .48
LIMIT = .72
GATE = 36.
VOTE_SPACING = .05
MIN_VOTES = 4
WINDOW = 1.5
MIN_CHANGE = 6.
MIN_SHARE = .72
MODES = ("baseline","weak","hungarian","kalman","predict","flow","regional",
         "hsv","orb","template","combined")
CONTRAST = 50.
