"""Render an inspection frame with all source pixels at their original coordinates."""

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from geometry.court_homography import invert_homography, project_points


INK, PAPER, MUTED = "#102231", "#F2F8FA", "#B0C5CE"
COURT, OBSERVED, PLAYER, BALL = "#49DFD3", "#FFCF62", "#B6F48B", "#FF8148"


def _dot(draw, xy, radius, color):
    x, y = xy
    draw.ellipse((x - radius, y - radius, x + radius, y + radius),
                 fill=color, outline=INK, width=max(1, radius // 3))


def _fit(text, font, width):
    """Keep long names out of the next column."""
    if font.getlength(text) <= width:
        return text
    while text and font.getlength(text + "...") > width:
        text = text[:-1]
    return text + "..."


def _tag(draw, xy, text, font, color, right):
    x, y = xy
    text = _fit(str(text), font, font.size * 7)
    gap = font.size * 0.5
    flip = x + gap + font.getlength(text) > right
    draw.text((x - gap if flip else x + gap, y), text, font=font, anchor="rm" if flip else "lm",
              fill=color, stroke_width=max(1, font.size // 10), stroke_fill=INK)


def render_overlay(image, court_to_image, court_size, *, landmarks=(), players=(),
                   ball=None, title="Court calibration", units="", region=None):
    """Return an RGB copy with a side panel, without changing the source.

    court_size is (length, width) in the units used to calibrate the court.
    landmarks contains (name, (X, Y), (u, v)) triples. players contains
    (track_id, (u, v)) pairs at floor contact. ball is an optional image (u, v).
    region can restrict calibration to a rectangle (x1, y1, x2, y2) on the map.
    """
    length, width = map(float, court_size)
    if not np.isfinite([length, width]).all() or min(length, width) <= 0:
        raise ValueError("Court dimensions must be finite and positive")

    frame = image.convert("RGB")
    draw = ImageDraw.Draw(frame)
    unit = max(13, round(image.height / 43))
    line = max(1, unit // 8)
    radius = max(4, unit // 3)
    font = ImageFont.load_default(size=unit)
    small = ImageFont.load_default(size=round(0.84 * unit))
    heading = ImageFont.load_default(size=round(1.4 * unit))

    # Project only measured boundaries. A partial court need not include midcourt.
    x1, y1, x2, y2 = (0, 0, length, width) if region is None else map(float, region)
    if not (0 <= x1 < x2 <= length and 0 <= y1 < y2 <= width):
        raise ValueError("Calibration region must have positive area within the map")
    lines = [[(x1, y1), (x2, y1), (x2, y2), (x1, y2), (x1, y1)]]
    if region is None:
        lines.append([(length / 2, 0), (length / 2, width)])
    for points in lines:
        path = [tuple(point) for point in project_points(points, court_to_image)]
        draw.line(path, fill=INK, width=line + 2, joint="curve")
        draw.line(path, fill=COURT, width=line, joint="curve")

    residuals = []
    for index, (name, xy, observed) in enumerate(landmarks, start=1):
        if np.shape(observed) != (2,) or not np.isfinite(observed).all():
            raise ValueError("A landmark must have a finite image point")
        predicted = project_points([xy], court_to_image)[0]  # (2,)
        error = np.linalg.norm(predicted - observed)
        residuals.append((f"{index:02}   {name}", f"{error:.2f} px"))
        draw.line([tuple(predicted), tuple(observed)], fill=OBSERVED, width=line)
        _dot(draw, predicted, radius + 2 * line, PAPER)
        _dot(draw, observed, radius, OBSERVED)
        _tag(draw, observed, f"{index:02}", font, OBSERVED, image.width)

    # Only foot points are constrained to the floor. A ball may be in the air.
    players = list(players)
    floor_players = []
    if players:
        feet = [foot for _, foot in players]  # (N, 2)
        positions = project_points(feet, invert_homography(court_to_image))
        for (track_id, foot), (x, y) in zip(players, positions):
            _dot(draw, foot, radius, PLAYER)
            _tag(draw, foot, track_id, font, PLAYER, image.width)
            if 0 <= x <= length and 0 <= y <= width:
                floor_players.append((track_id, x, y))
    if ball is not None:
        if np.shape(ball) != (2,) or not np.isfinite(ball).all():
            raise ValueError("The ball must have a finite image point")
        _dot(draw, ball, radius + line, BALL)

    # Keep the legend, map and residuals off the footage, even in small frames.
    panel = 23 * unit
    extra = 3 if region is not None else 0
    height = max(image.height, round((25 + extra + 1.55 * len(residuals)) * unit))
    output = Image.new("RGB", (image.width + panel, height), INK)
    output.paste(frame)
    draw = ImageDraw.Draw(output)
    left, right = image.width + unit, output.width - unit
    draw.text((left, unit), _fit(title, heading, right - left), font=heading, fill=PAPER, anchor="lt")
    dimensions = f"{length:g} x {width:g} {units}".rstrip()
    draw.text((left, 3 * unit), f"{dimensions}    /    +X right    +Y up",
              font=small, fill=MUTED, anchor="lt")

    # Equal scale on both axes. Pillow's vertical direction is opposite to +Y.
    scale = min((right - left) / length, 11 * unit / width)
    x0 = (left + right - length * scale) / 2
    y0 = 5 * unit + width * scale
    draw.rectangle((x0, 5 * unit, x0 + length * scale, y0), fill="#193A48",
                   outline=COURT if region is None else "#53727E", width=line)
    if region is None:
        middle = (left + right) / 2
        draw.line((middle, 5 * unit, middle, y0), fill=COURT, width=line)
    else:
        draw.rectangle((x0 + x1 * scale, y0 - y2 * scale, x0 + x2 * scale, y0 - y1 * scale),
                       fill="#23565F", outline=COURT, width=line)
        draw.text((left, y0 + 1.4 * unit), "The outlined zone is calibrated.",
                  font=small, fill=COURT, anchor="lm")
        draw.text((left, y0 + 2.6 * unit), "Positions outside it are extrapolated.",
                  font=small, fill=MUTED, anchor="lm")
    for track_id, x, y in floor_players:
        point = (x0 + x * scale, y0 - y * scale)
        _dot(draw, point, radius, PLAYER)
        _tag(draw, point, track_id, small, PLAYER, right)

    legend = [(OBSERVED, "Marked point"), (PAPER, "Projection"),
              (PLAYER, "Foot contact"), (BALL, "Ball in image")]
    legend_top = y0 + extra * unit
    for i, (color, caption) in enumerate(legend):
        x = left + (i % 2) * panel / 2
        y = legend_top + (1.5 + (i // 2) * 1.7) * unit
        _dot(draw, (x + radius, y), radius, color)
        draw.text((x + unit, y), caption, font=small, fill=PAPER, anchor="lm")

    y = legend_top + 5 * unit
    draw.line((left, y, right, y), fill="#365464", width=line)
    draw.text((left, y + 1.6 * unit), "Reprojection error", font=font, fill=PAPER, anchor="lm")
    if not residuals:
        draw.text((left, y + 3.2 * unit), "No landmarks supplied", font=small,
                  fill=MUTED, anchor="lm")
    for i, (label, error) in enumerate(residuals):
        row = y + (3.2 + 1.55 * i) * unit
        label = _fit(label, small, right - left - small.getlength(error) - unit)
        draw.text((left, row), label, font=small, fill=MUTED, anchor="lm")
        draw.text((right, row), error, font=small, fill=PAPER, anchor="rm")
    return output
