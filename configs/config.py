"""Defaults for the CPU run. The landmark file sets the court dimensions and units."""

REFERENCE_TIME_S = 7.0
TEMPLATE_MIN_SCORE = 0.65
SEARCH_RADIUS_PX = 48
BALL_MIN_CONFIDENCE = 0.35
# Fixed-view dark orange ball. Thresholds are image scores, not probabilities.
BALL_DIAMETER_PX = 32
COLOR_ACQUIRE_SCORE = 0.56
COLOR_MEMORY_S = 0.06
COLOR_SPEED_DIAMETERS_S = 24.0
# R-G ramps up, plateaus and falls. R and G fade above the darker ball tones.
COLOR_RED_EXCESS = (9, 24, 42, 55)
COLOR_RED_FADE = (90, 120)
COLOR_GREEN_FADE = (60, 85)
FRAME_STRIDE = 1
PERSON_MIN_SCORE = 0.5
NMS_IOU = 0.5
PREVIEW_HZ = 10
