"""A tiny single-stroke letter set for the whiteboard task, written by hand for this project.

Concepts used: single-stroke ("plotter" / engraving) lettering, where each letter is a few pen-down polylines
instead of filled outlines; the general idea is the one behind the Hershey vector fonts (A. V. Hershey, 1967).
No font file was used or copied: every letter below is my own set of points on a unit grid.

Letter frame: x to the right, y up, the letter box is WIDTH x 1 (cap height 1), origin at the bottom-left.
Each letter is a list of strokes; each stroke is an (n, 2) array of points the pen tip passes through while it
touches the board. Curves are sampled arcs, so a stroke is always a polyline.
"""

from __future__ import annotations

import numpy as np

WIDTH = 0.66          # letter width / cap height
GAP = 0.30            # space between letters / cap height


def _arc(cx, cy, rx, ry, a0, a1, n=14):
    """Points on an ellipse arc from angle a0 to a1 [deg] (counter-clockwise if a1 > a0)."""
    a = np.radians(np.linspace(a0, a1, n))
    return np.column_stack([cx + rx * np.cos(a), cy + ry * np.sin(a)])


def _line(*pts):
    return np.array(pts, float)


def _join(*parts):
    out = [np.asarray(parts[0], float)]
    for p in parts[1:]:
        p = np.asarray(p, float)
        if np.linalg.norm(out[-1][-1] - p[0]) < 1e-9:
            p = p[1:]
        out.append(p)
    return np.vstack(out)


W = WIDTH
LETTERS = {
    "H": [_line((0, 1), (0, 0)), _line((W, 1), (W, 0)), _line((0, 0.52), (W, 0.52))],
    "E": [_line((W * 0.95, 1), (0, 1), (0, 0), (W * 0.95, 0)), _line((0, 0.52), (W * 0.75, 0.52))],
    "L": [_line((0, 1), (0, 0), (W * 0.9, 0))],
    "O": [_arc(W / 2, 0.5, W / 2, 0.5, 90, 450, 28)],
    "I": [_line((W / 2, 1), (W / 2, 0))],
    "T": [_line((0, 1), (W, 1)), _line((W / 2, 1), (W / 2, 0))],
    # R: spine down-up, bowl, then the leg from the bowl's end
    "R": [_line((0, 0), (0, 1)),
          _join(_line((0, 1), (W * 0.55, 1)), _arc(W * 0.55, 0.76, W * 0.42, 0.24, 90, -90, 12),
                _line((W * 0.55, 0.52), (0, 0.52))),
          _line((W * 0.38, 0.52), (W, 0))],
    # B: spine, upper bowl, lower (slightly wider) bowl
    "B": [_line((0, 0), (0, 1)),
          _join(_line((0, 1), (W * 0.5, 1)), _arc(W * 0.5, 0.765, W * 0.42, 0.235, 90, -90, 12),
                _line((W * 0.5, 0.53), (0, 0.53))),
          _join(_line((0, 0.53), (W * 0.55, 0.53)), _arc(W * 0.55, 0.265, W * 0.45, 0.265, 90, -90, 12),
                _line((W * 0.55, 0), (0, 0)))],
    "A": [_line((0, 0), (W / 2, 1), (W, 0)), _line((W * 0.2, 0.4), (W * 0.8, 0.4))],
    "N": [_line((0, 0), (0, 1), (W, 0), (W, 1))],
}


def word_strokes(word, height, origin=(0.0, 0.0), slant=0.0):
    """Strokes of a word in board coordinates [m]: origin = bottom-left of the first letter, letters `height`
    tall. Returns a list of (n, 2) arrays (pen-down polylines), in writing order."""
    out = []
    x = 0.0
    for ch in word.upper():
        if ch == " ":
            x += (WIDTH + GAP) * 0.7
            continue
        for s in LETTERS[ch]:
            p = s.copy()
            p[:, 0] += x + slant * p[:, 1]
            out.append(np.asarray(origin, float) + p * height)
        x += WIDTH + GAP
    return out


def word_width(word, height):
    n = len(word)
    return (n * WIDTH + (n - 1) * GAP) * height


def resample(stroke, step):
    """Points every `step` [m] along a polyline (the first and last points kept)."""
    seg = np.linalg.norm(np.diff(stroke, axis=0), axis=1)
    cum = np.r_[0, np.cumsum(seg)]
    if cum[-1] < 1e-9:
        return stroke[:1].copy()
    s = np.linspace(0, cum[-1], max(2, int(np.ceil(cum[-1] / step)) + 1))
    return np.column_stack([np.interp(s, cum, stroke[:, k]) for k in range(2)])


def path_length(strokes):
    return float(sum(np.linalg.norm(np.diff(s, axis=0), axis=1).sum() for s in strokes))


if __name__ == "__main__":
    for w in ("HELLO", "ROBOT", "HI"):
        st = word_strokes(w, 0.06)
        print(w, len(st), "strokes", f"{path_length(st) * 100:.1f} cm of ink, {word_width(w, 0.06) * 100:.1f} cm wide")
