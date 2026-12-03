"""Scene 4, Contraction alone: the picture nobody can take. The contraction switch turns on and the grid's second
column fills in, each object as it is named, the speed rising from rest to 96% of light; then the rulers along the
path, each recording the part of the galaxy beside it at the same instant; then back to the grid."""
from functools import lru_cache

import numpy as np

import gcore
import gridview as G
import gvtk as V
import planview as P
from gvtk import W, H, ramp, window, Overlay, caption, FG, MUTED, ACCENT, LINE, VEL

PARAS = [
    "First, let's consider Lorentz contraction acting alone. The ball is squeezed to about a quarter of its width. So "
    "is the galaxy facing us. The galaxy seen side-on doesn't change at all: it's already thin along its direction of "
    "motion, so there's nothing to squeeze.",
    "This is what most of us expect a photograph of a fast-moving object to look like. It's also exactly what you'd "
    "find if you lined the galaxy's path with rulers, and had every ruler record, at the same instant, the part of the "
    "galaxy beside it. It shows where the galaxy is at one instant, as if its light reached us with no delay at all.",
    "The contraction is real. Every ruler agrees on it. But no camera can take this picture, because a camera doesn't "
    "record where things are at one instant. It records the light that arrives at one instant. Which brings us to our "
    "second effect.",
]
NARR = V.Narration("4", PARAS)
C = NARR.cue
T = dict(
    first=C("First, let's consider"), ball=C("The ball is squeezed"), facing=C("So is the galaxy"),
    sideon=C("The galaxy seen side-on"), nothing=C("so there's nothing"), expect=C("This is what most"),
    rulers=C("It's also exactly"), instant=C("at the same instant"), shows=C("It shows where"), real=C("The contraction is real"),
    agrees=C("Every ruler agrees"), nocamera=C("But no camera"), records=C("It records the light"), brings=C("Which brings us"),
    end=NARR.duration,
)
GAMMA = float(np.cosh(G.ETA))
SWITCH_X, SWITCH_Y = 1180, 968


def switches(ov, a, con=1.0, dl=0.0):
    """A compact strip of the two geometric switches, under the grid."""
    if a <= 0:
        return
    for k, (name, on) in enumerate((("Lorentz contraction", con), ("light-travel delay (latency)", dl))):
        x = 560 + 520 * k
        ov.box((x, SWITCH_Y - 20, x + 34, SWITCH_Y + 14), fill=None, outline=(150, 158, 175), alpha=a, radius=6, width=3)
        if on > 0:
            ov.box((x, SWITCH_Y - 20, x + 34, SWITCH_Y + 14), fill=ACCENT, alpha=a * on, radius=6)
            ov.line((x + 8, SWITCH_Y - 3, x + 15, SWITCH_Y + 5, x + 27, SWITCH_Y - 12), (20, 22, 30), a * on, 4)
        ov.text((x + 52, SWITCH_Y - 3), name, 30, "Medium", FG if on > 0.5 else MUTED, a, anchor="lm")


@lru_cache(None)
def band(squeeze):
    """The galaxy seen from above, as a plan view shows it: the disc that faces us is a thin band along the path.
    (The Latency Method's galaxy with its axis across the plan, at 1 px = 143 light-years.)"""
    import gridview
    w, h = 1320, 240
    lin = gcore.galaxy_panel(0.0, "across", "nothing", w, h, KPC_PX_R, ln_exposure=gridview.exposure() + 2 * np.log(KPC_PX_R / G.KPC_PX))
    rgb = gcore.tone(lin * 2.0, 40.0)
    yy, xx = np.mgrid[0:h, 0:w]
    edge = np.clip(np.minimum(np.minimum(xx, w - 1 - xx) / (0.25 * w), np.minimum(yy, h - 1 - yy) / (0.3 * h)), 0, 1)
    a = np.clip(rgb.max(axis=2) * 1.6, 0, 1) * edge ** 1.5          # faded toward the picture's edges
    from PIL import Image
    im = Image.fromarray((np.dstack([rgb, a]) * 255).astype(np.uint8), "RGBA")
    return im.resize((max(2, int(round(w * squeeze))), h), Image.LANCZOS)


SCALE_R = 7e-3                                  # px per light-year in the ruler view
KPC_PX_R = 1 / (SCALE_R * gcore.KPC)


def rulers(img, ov, t, a):
    """The galaxy beside a row of rulers along its path, every ruler recording at the same instant."""
    if a <= 0:
        return
    sq = 1 / GAMMA
    y_path = 420
    half_rest = 26 * gcore.KPC * SCALE_R              # the bright disc's radius, about 26 kpc
    P.put_icon(ov, band(round(sq, 4)), W // 2, y_path, a)
    G.arrow(ov, W // 2 + 220, y_path - 140, 160, VEL, a)
    ov.text((W // 2 + 300, y_path - 175), "96% of light", 26, "Medium", VEL, a, anchor="mm")
    ov.text((W // 2, 150), "seen from above: the galaxy passing a row of rulers", 30, "Medium", FG, a, anchor="mm")
    n, span = 17, 1600
    flash = ramp(t, T["instant"], T["instant"] + 0.25) * (1 - ramp(t, T["instant"] + 0.25, T["instant"] + 1.6))
    rec = ramp(t, T["instant"] + 0.2, T["instant"] + 0.8)
    yr = y_path + 250
    ov.line((W // 2 - span // 2 - 20, yr, W // 2 + span // 2 + 20, yr), (120, 128, 145), a, 3)
    for k in range(n):
        x = W // 2 - span // 2 + k * span / (n - 1)
        beside = abs(x - W // 2) < half_rest * sq + 4
        col = ACCENT if (beside and rec > 0) else (150, 158, 175)
        ov.line((x, yr - 16, x, yr + 16), col, a, 3)
        ov.box((x - 32, yr + 26, x + 32, yr + 62), fill=V.PANEL, outline=col, alpha=a, radius=8, width=2)
        ov.text((x, yr + 44), "t = 0", 19, "Medium", FG, a, anchor="mm")
        if flash > 0:
            ov.d.ellipse((x - 14, yr - 14, x + 14, yr + 14), fill=(255, 230, 190, int(200 * a * flash)))
        if beside and rec > 0:
            ov.line((x, yr - 18, x, y_path + 40), ACCENT, a * rec * 0.7, 2)
    ov.text((W // 2, yr + 104), "every ruler's clock reads the same time", 28, "Regular", MUTED, a, anchor="mm")
    if rec > 0:
        x0, x1 = W // 2 - half_rest * sq, W // 2 + half_rest * sq
        yb = y_path + 150
        ov.line((x0, yb, x1, yb), ACCENT, a * rec, 4)
        for xx in (x0, x1):
            ov.line((xx, yb - 12, xx, yb + 12), ACCENT, a * rec, 4)
        ov.text((x1 + 24, yb), f"recorded: {sq:.2f} of its length at rest", 28, "SemiBold", ACCENT, a * rec, anchor="lm")
    ra = a * ramp(t, T["instant"] + 1.6, T["instant"] + 2.2)
    if ra > 0:
        x0, x1 = W // 2 - half_rest, W // 2 + half_rest
        yb = y_path + 105
        P.dashed(ov, (x0, yb), (x1, yb), MUTED, ra, width=2, dash=10, gap=8)
        for xx in (x0, x1):
            ov.line((xx, yb - 10, xx, yb + 10), MUTED, ra, 2)
        ov.text((x0 + 8, yb - 22), "its length at rest", 26, "Regular", MUTED, ra, anchor="ld")


CAP_Y = H - 38


def frame(t):
    img = V.blank()
    ov = Overlay()
    a_grid = 1 - ramp(t, T["rulers"] - 0.2, T["rulers"] + 0.5) + ramp(t, T["real"] - 0.3, T["real"] + 0.4)
    a_grid = float(np.clip(a_grid, 0, 1))
    a_rul = window(t, T["rulers"] + 0.4, T["real"] - 0.2, 0.5)
    # the second column: each object as it is named, the speed rising from rest
    fills = []
    for key in ("ball", "facing", "sideon"):
        fa, eta = G.morph(t, T[key], 2.2)
        fills.append((fa, eta))
    t2 = ramp(t, T["first"], T["first"] + 0.6)
    G.draw(img, ov, a_grid, title_a=(1, 0.85 + 0.15 * t2, 0.85, 0.85),
           fill=[[(1, 0.0)] * 3, fills, [(0, 0.0)] * 3, [(0, 0.0)] * 3],
           accent=1 if t < T["brings"] else 2)
    switches(ov, a_grid * (1 - ramp(t, T["brings"] + 1.0, T["brings"] + 1.6)), con=ramp(t, T["first"], T["first"] + 0.5))
    rulers(img, ov, t, a_rul)
    # the "no camera" mark on the second column
    na = a_grid * window(t, T["nocamera"], T["end"] + 1, 0.5)
    if na > 0:
        x = G.cx(1) + G.PW // 2
        ov.box((x - 150, G.Y0 - 100, x + 150, G.Y0 - 6), fill=V.PANEL, outline=(208, 69, 58), alpha=na, radius=12, width=3)
        ov.text((x, G.Y0 - 53), "no camera\ncan take this", 26, "SemiBold", (236, 122, 111), na, anchor="mm", spacing=4)

    caption(ov, t, T["ball"] + 0.6, T["sideon"] - 0.2, f"Squeezed to {1 / GAMMA:.2f} of the width", y=CAP_Y)
    caption(ov, t, T["nothing"] - 0.6, T["expect"] - 0.2, "Side-on, the disc is already thin along its motion: nothing to squeeze", y=CAP_Y)
    caption(ov, t, T["expect"], T["rulers"] - 0.2, "What most of us expect a photograph to look like", y=CAP_Y)
    caption(ov, t, T["shows"], T["real"] - 0.2, "Where the galaxy is at one instant, as if its light reached us at once", y=CAP_Y)
    caption(ov, t, T["real"] + 0.2, T["nocamera"] - 0.2, "The contraction is real: every ruler agrees on it", y=CAP_Y)
    caption(ov, t, T["records"], T["end"], "A camera records the light that arrives at one instant", color=ACCENT, y=CAP_Y)
    return ov.apply(img)


if __name__ == "__main__":
    import sys
    import scene04 as me
    if sys.argv[1] == "stills":
        V.render(me, "out/s04", frames=[float(x) for x in sys.argv[2:]])
    elif sys.argv[1] == "cues":
        for k, v in T.items():
            print(f"{k:10s} {v:7.2f}")
    else:
        V.render(me, sys.argv[1])
