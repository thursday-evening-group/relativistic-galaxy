"""Scene 6, Both together. The grid's last column fills in, its ball seen from close by (large on the sky); the
close-up: that ball at rest and with contraction and latency on, round but turned and unevenly stretched; then the
fly-by of the tilted galaxy with both effects on (Doppler off), running on a little after the narration."""
import os
from functools import lru_cache

import numpy as np

import gcore
import gridview as G
import gvtk as V
from gvtk import W, H, ramp, window, Overlay, caption, FG, MUTED, ACCENT, LINE

os.environ["MODE"] = "camera"                # the fly-by with contraction and latency on
import test_pass as FLY                      # noqa: E402

PARAS = [
    "Now let’s see what happens with both contraction and latency. The two effects combine in such a way that the "
    "ball once again has recovered its circular outline, but its grid has rotated and deformed. The grid is now "
    "compressed on one side and stretched on the other.",
    "Similarly, our simulated galaxy also appears both rotated and deformed.",
]
NARR = V.Narration("6", PARAS)
C = NARR.cue
T = dict(
    both=C("see what happens with both"), combine=C("The two effects combine"), outline=C("once again has recovered"),
    deformed=C("but its grid has rotated"), compressed=C("The grid is now compressed"),
    galaxy=C("our simulated galaxy"),
)
T["fly"] = T["galaxy"] - 0.8                  # the fly-by starts as the sentence begins
T["end"] = max(NARR.duration, T["fly"] + FLY.DUR + 1.0)
NARR.duration = T["end"]                      # the picture runs on after the voice

BETA = float(np.tanh(G.ETA))
R_BIG = 300                                   # the close-up balls' radius on screen
ANG = 40.0                                    # the ball as seen from close by: 40 degrees across


@lru_cache(None)
def big(v, R, bg="sky"):
    return gcore.big_ball_panel(v, 2 * R + 40, 2 * R + 40, R, ang_diam_deg=ANG, bg=V.SKY if bg == "sky" else V.BG)


# the grid's ball in the last column is the close-by ball, as in the close-up
_panel = G.panel


def _panel_close(r, c, eta_q=G.ETA):
    if G.ROWS[r][1] == "ball" and c == 3:
        im = big(float(np.tanh(eta_q)), G.R_BALL)
        y0, x0 = (im.shape[0] - G.PH) // 2, (im.shape[1] - G.PW) // 2
        out = np.ones((G.PH, G.PW, 3)) * V.SKY
        ys, xs = max(0, -y0), max(0, -x0)
        sub = im[max(0, y0):max(0, y0) + G.PH, max(0, x0):max(0, x0) + G.PW]
        out[ys:ys + sub.shape[0], xs:xs + sub.shape[1]] = sub
        return out
    return _panel(r, c, eta_q)


G.panel = _panel_close


def grid(img, ov, t, a):
    if a <= 0:
        return
    st = [ramp(t, T["both"] + 0.6 + 0.5 * r, T["both"] + 1.6 + 0.5 * r) for r in range(3)]
    fill = [[(1.0, G.ETA)] * 3 for _ in range(3)] + [[(st[r], G.ETA) for r in range(3)]]
    G.draw(img, ov, a, title_a=(1, 1, 1, ramp(t, T["both"] + 0.3, T["both"] + 1.0)), fill=fill, accent=3)


def closeup(img, ov, t, a):
    if a <= 0:
        return
    xs = (W // 2 - 480, W // 2 + 480)
    cy = 560
    for k, (v, title) in enumerate(((0.0, "at rest"), (BETA, "contraction and latency on"))):
        im = big(v, R_BIG, "page")
        V.paste(img, im, xs[k] - im.shape[1] // 2, cy - im.shape[0] // 2, a)
        ov.text((xs[k], cy - R_BIG - 60), title, 36, "SemiBold", ACCENT if k else FG, a, anchor="mm")
    ov.text((W // 2, 120), "a ball seen from close by: 40° across", 28, "Medium", MUTED, a, anchor="mm")
    x1 = xs[1]
    # the outline: still a perfect circle
    oa = a * window(t, T["outline"], T["galaxy"], 0.5)
    if oa > 0:
        ov.d.ellipse((x1 - R_BIG - 8, cy - R_BIG - 8, x1 + R_BIG + 8, cy + R_BIG + 8),
                     outline=tuple(ACCENT) + (int(255 * oa),), width=3)
    # the two sides
    la = a * ramp(t, T["deformed"], T["deformed"] + 0.6)
    if la > 0:
        for k, (rgb, s) in enumerate(((gcore.FRONT, "facing us at rest"), (gcore.BACK, "its far side"))):
            y = cy + R_BIG + 50 + 34 * k
            ov.d.rectangle((W // 2 - 120, y - 10, W // 2 - 100, y + 10), fill=tuple(int(255 * v) for v in rgb) + (int(255 * la),))
            ov.text((W // 2 - 88, y), s, 24, "Regular", FG, la, anchor="lm")
    # crowded on one side, stretched out on the other
    ca = a * window(t, T["compressed"] + 0.3, T["galaxy"], 0.5)
    if ca > 0:
        d = 0.72 * R_BIG
        ov.text((x1 - d - 10, cy + d + 14), "crowded", 28, "SemiBold", ACCENT, ca, anchor="rt")
        ov.text((x1 + d + 10, cy + d + 14), "stretched out", 28, "SemiBold", ACCENT, ca, anchor="lt")


def frame(t):
    if t >= T["fly"] + 0.6:                                           # the fly-by, full frame
        return FLY.frame(min(t - T["fly"], FLY.DUR))
    img = V.blank()
    ov = Overlay()
    a_grid = 1 - ramp(t, T["outline"] - 0.8, T["outline"] - 0.1)
    a_close = window(t, T["outline"] - 0.3, T["fly"] + 0.6, 0.6)
    grid(img, ov, t, a_grid)
    closeup(img, ov, t, a_close)
    caption(ov, t, T["compressed"] + 0.3, T["fly"], "Round outline; grid turned, and unevenly stretched", color=ACCENT)
    out = ov.apply(img)
    if t >= T["fly"]:                                                 # cross-fade into the fly-by
        f = ramp(t, T["fly"], T["fly"] + 0.6)
        out = ((1 - f) * out + f * FLY.frame(t - T["fly"])).astype(np.uint8)
    return out


if __name__ == "__main__":
    import sys
    import scene06 as me                       # the render workers import the scene by name
    V.render(me, sys.argv[1])
