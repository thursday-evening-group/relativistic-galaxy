"""The four-way grid shared by scenes 3 to 6, in scene 6's geometry and look, with columns that can fill in and
morph as the speed rises from rest to eta = 2 (each row on its own clock)."""
from functools import lru_cache

import numpy as np

import gcore
import gvtk as V
from gvtk import ramp, FG, MUTED, ACCENT, LINE, VEL, MATCH

ETA = 2.0
COLS = [("nothing", "", "nothing"), ("contraction only", "", "contraction"),
        ("latency only", "the Rømer view", "latency"), ("both", "the camera view", "camera")]
ROWS = [("the ball", "ball"), ("disc facing us", "toward the observer"), ("disc side-on", "along the motion")]
PW, PH, GX, GY, X0, Y0 = 360, 236, 26, 44, 330, 140
KPC_PX = 0.2
R_BALL = 88
EQ = 0.025                                  # morph steps in rapidity


def cx(c):
    return X0 + c * (PW + GX)


def ry(r):
    return Y0 + r * (PH + GY)


@lru_cache(None)
def exposure():
    im = gcore.galaxy_panel(0.0, "toward the observer", "nothing", PW, PH, KPC_PX)
    return float(np.log(0.8 / np.percentile(im.max(axis=2), 99.5)))


@lru_cache(None)
def panel(r, c, eta_q=ETA):
    """Row r, column c at rapidity eta_q (each column's switches; seen beside us)."""
    mode = COLS[c][2]
    if ROWS[r][1] == "ball":
        return gcore.ball_panel(float(np.tanh(eta_q)), mode, PW, PH, R_BALL, bg=V.SKY)
    lin = gcore.galaxy_panel(eta_q, ROWS[r][1], mode, PW, PH, KPC_PX, ln_exposure=exposure())
    return gcore.tone(lin)


def q(eta):
    return float(round(round(eta / EQ) * EQ, 4))


def arrow(ov, x, y, length, color, alpha, width=4, head=24):
    if alpha <= 0:
        return
    s = 1 if length > 0 else -1
    ov.line((x, y, x + length - s * (head - 6), y), color, alpha, width)
    ov.d.polygon([(x + length, y), (x + length - s * head, y - head // 2), (x + length - s * head, y + head // 2)],
                 fill=tuple(color) + (int(255 * alpha),))


def bracket(ov, r, c1, c2, label, alpha, color=MATCH):
    if alpha <= 0:
        return
    y = ry(r) - GY + 12
    x1, x2 = cx(c1) + PW // 2, cx(c2) + PW // 2
    ov.line((x1, ry(r) - 4, x1, y, x2, y, x2, ry(r) - 4), color, alpha, 3)
    tw, _ = ov.textsize(label, 24, "SemiBold")
    xm = (x1 + x2) // 2
    ov.box((xm - tw / 2 - 14, y - 17, xm + tw / 2 + 14, y + 17), fill=V.PANEL, outline=color, alpha=alpha, radius=10, width=2)
    ov.text((xm, y), label, 24, "SemiBold", color, alpha, anchor="mm")


def draw(img, ov, a, title_a=(1, 1, 1, 1), slot_a=(1, 1, 1, 1), fill=None, row_a=(1, 1, 1), dim=(0, 0, 0),
         accent=None, header=True):
    """The grid at overall opacity a.
    title_a[c]: column titles; slot_a[c]: the empty panel frames; fill[c][r] = (alpha, eta) of each picture
    (default: shown, at eta = 2); row_a[r]: row labels and frames; dim[r]: 0..1 dimming; accent: a column to outline."""
    if a <= 0:
        return
    for c, (title, sub, _) in enumerate(COLS):
        ta = a * title_a[c]
        col = ACCENT if c == accent else FG
        ov.text((cx(c) + PW // 2, Y0 - 62), title, 32, "SemiBold", col, ta, anchor="mm")
        if sub:
            ov.text((cx(c) + PW // 2, Y0 - 26), sub, 24, "Regular", MUTED, ta, anchor="mm")
    for r, (label, _) in enumerate(ROWS):
        rd = 1 - 0.7 * dim[r]
        ov.text((X0 - 28, ry(r) + PH // 2), label, 30, "Medium", FG, a * row_a[r] * rd, anchor="rm")
        for c in range(4):
            sa = a * row_a[r] * slot_a[c] * rd
            if sa <= 0:
                continue
            V.paste(img, np.ones((PH, PW, 3)) * V.SKY, cx(c), ry(r), sa)
            fa, eta = (1.0, ETA) if fill is None else fill[c][r]
            if fa > 0:
                V.paste(img, panel(r, c, q(eta)), cx(c), ry(r), sa * fa)
            hl = ACCENT if c == accent else LINE
            ov.box((cx(c) - 1, ry(r) - 1, cx(c) + PW + 1, ry(r) + PH + 1), fill=None, outline=hl, alpha=sa, radius=6, width=2)
    if header:
        ov.text((X0 - 28, 40), "96% of light,\nseen beside us", 22, "Regular", MUTED, a, anchor="ra", spacing=6)
        arrow(ov, X0 - 178, 112, 150, VEL, a, width=3)
        ov.text((X0 - 28, 138), "Doppler shift off", 22, "Regular", MUTED, a, anchor="ra")


def morph(t, t0, dur=2.5):
    """Rapidity rising from 0 to 2 over dur seconds from t0, and the picture's opacity."""
    u = ramp(t, t0, t0 + dur)
    return (ramp(t, t0 - 0.6, t0), ETA * u)
