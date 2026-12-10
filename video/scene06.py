"""Scene 6, Both together: turned, not squashed. The pilot of the galaxy video.

The four-way grid (columns: the switches that are on; rows: the gridded ball, the disc facing us, the disc side-on),
its last column filling in; then the Penrose-Terrell sweep (the side-on disc, seen beside us, as the rapidity rises
from 0 to 3); then the most rotation, in identity colours, beside the same galaxy at rest seen from the same
direction. Galaxies: the Latency Method's physics (gcore.galaxy_panel), 10^6 stars, 326 000 light-years away,
Doppler off. Ball: the star video's exact ray tracer (gcore.ball_panel), checked against the Latency Method's ball.
"""
from functools import lru_cache

import numpy as np

import gcore
import gvtk as V
from gvtk import W, H, ramp, window, Overlay, caption, FG, MUTED, ACCENT, LINE, PANEL, VEL, MATCH

PARAS = [
    "Now let us turn on both Lorentz contraction and latency, to see how they act in combination. The Doppler effect "
    "is still off: we will come to it shortly.",
    "Look at the ball. It is round again. It is no longer squashed or stretched. But its grid has rotated: we can see"
    " part of the far side of the ball, the side facing away from us. This is the prediction from our previous video."
    " In 1959, Roger Penrose and James Terrell showed that a fast-moving ball still looks round, but rotated. Here it"
    " is.",
    "The two effects play together in an interesting way. Lorentz contraction squeezes the ball, while latency acts "
    "to elongate it. The net result is that the ball retains its circular outline, but is rotated: by about "
    "seventy-five degrees at this speed.",
    "Now look at the two galaxies, because they can fool you. The galaxy facing us looks just as it did in the "
    "contraction-only picture, squeezed to a quarter of its width. You might think contraction alone was the answer. "
    "And the side-on galaxy looks just as it did in the Rømer view, swung round to face us. You might think light "
    "delay alone was the answer. But in fact both galaxies look almost as if they had been turned through the same "
    "seventy-five degrees as the ball. It isn't a true rotation, only an appearance, and because a galaxy spans a "
    "wide patch of sky, its two ends are turned by slightly different amounts. A flat disc turned toward edge-on "
    "looks exactly like a squashed disc, and a disc turned from edge-on to face-on just looks opened out.",
    "Watch the rotation grow with speed. At rest, the side-on galaxy is a thin line. As it speeds up, it swings round"
    " until, at ninety-nine and a half percent of the speed of light, we're looking at it almost face-on.",
    "And the rotation isn't always largest when the galaxy is beside us. Remember the angle of about forty degrees, "
    "where in our last video the moving star looked exactly like the Sun at rest? At that angle, the galaxy is turned"
    " the most: ninety-nine degrees. To make that visible, we've given each part of the disc its own fixed colour, "
    "like a colour wheel. Compared with the galaxy at rest, the colours now run the other way round. We're seeing the"
    " galaxy from behind.",
]
NARR = V.Narration("6", PARAS)
C = NARR.cue
T = dict(
    both=C("Now let us turn"), camera=C("to see how"), ball=C("Look at the ball"),
    turned=C("But its grid has rotated"), farside=C("far side of the"), y1959=C("In 1959"), here=C("Here it is"),
    fit=C("The two effects play"), rotation=C("The net result is"), outline=C("its circular outline"),
    galaxies=C("Now look at the two"), facing=C("The galaxy facing us"), contr=C("You might think contraction"),
    sideon=C("And the side-on galaxy"), delay=C("You might think light"), simply=C("But in fact both"),
    flat=C("A flat disc"), watch=C("Watch the rotation"), atrest=C("At rest, the side-on"),
    speeds=C("As it speeds up"), ninety9=C("ninety-nine and a half"), notalways=C("And the rotation isn't"),
    forty=C("Remember the angle"), most=C("the most: ninety-nine"), wheel=C("To make that visible"),
    otherway=C("Compared with the galaxy"), behind=C("We're seeing the galaxy"), end=NARR.duration,
)

ETA = 2.0
BETA = float(np.tanh(ETA))
ROT = float(np.degrees(np.arcsin(BETA)))                     # 74.6 deg, seen beside us
TH0 = float(np.degrees(np.arccos(np.tanh(ETA / 2))))         # 40.4 deg, rest-frame colours, most rotation
COLS = [("nothing", "", "nothing"), ("contraction only", "", "contraction"),
        ("latency only", "the Rømer view", "latency"), ("both", "the camera view", "camera")]
ROWS = [("the ball", "ball"), ("disc facing us", "toward the observer"), ("disc side-on", "along the motion")]
PW, PH, GX, GY, X0, Y0 = 360, 236, 26, 44, 330, 140
KPC_PX = 0.2                                                 # galaxy rows: kpc per pixel, the same in every column
R_BALL = 88


def cx(c):
    return X0 + c * (PW + GX)


def ry(r):
    return Y0 + r * (PH + GY)


@lru_cache(None)
def exposure():
    """One exposure for every galaxy panel: the face-on galaxy at rest's 99.5th percentile pixel at 0.8."""
    im = gcore.galaxy_panel(0.0, "toward the observer", "nothing", PW, PH, KPC_PX)
    return float(np.log(0.8 / np.percentile(im.max(axis=2), 99.5)))


def finish(lin, stretch=25.0):
    rgb = gcore.tone(lin, stretch)
    return rgb * (1 - 0.0) + 0 * V.SKY


@lru_cache(None)
def panel(r, c):
    mode = COLS[c][2]
    if ROWS[r][1] == "ball":
        return gcore.ball_panel(BETA, mode, PW, PH, R_BALL, bg=V.SKY)
    lin = gcore.galaxy_panel(ETA, ROWS[r][1], mode, PW, PH, KPC_PX, ln_exposure=exposure())
    return finish(lin)


@lru_cache(maxsize=64)
def sweep_panel(eta_q, w=860, h=560):
    lin = gcore.galaxy_panel(eta_q, "along the motion", "camera", w, h, 0.12, ln_exposure=exposure() + 2 * np.log(0.12 / KPC_PX))
    return finish(lin)


@lru_cache(None)
def most_panel(moving, w=700, h=520):
    kpp = 0.13
    lnE = exposure() + 2 * np.log(kpp / KPC_PX)
    if moving:
        lin = gcore.galaxy_panel(ETA, "along the motion", "camera", w, h, kpp, theta=TH0, colour="identity", ln_exposure=lnE)
    else:     # at rest, seen from the same direction: a vanishing speed, no relativistic effects
        lin = gcore.galaxy_panel(1e-9, "along the motion", "nothing", w, h, kpp, theta=TH0, colour="identity", ln_exposure=lnE)
    return finish(lin)


def arrow(ov, x, y, length, color, alpha, width=4):
    ov.line((x, y, x + length - 18, y), color, alpha, width)
    ov.d.polygon([(x + length, y), (x + length - 24, y - 11), (x + length - 24, y + 11)], fill=tuple(color) + (int(255 * alpha),))


def bracket(ov, r, c1, c2, label, alpha, color=MATCH):
    """A bracket in the gap above row r, linking the panels of columns c1 and c2."""
    if alpha <= 0:
        return
    y = ry(r) - GY + 12
    x1, x2 = cx(c1) + PW // 2, cx(c2) + PW // 2
    ov.line((x1, ry(r) - 4, x1, y, x2, y, x2, ry(r) - 4), color, alpha, 3)
    tw, th = ov.textsize(label, 24, "SemiBold")
    xm = (x1 + x2) // 2
    ov.box((xm - tw / 2 - 14, y - 17, xm + tw / 2 + 14, y + 17), fill=V.PANEL, outline=color, alpha=alpha, radius=10, width=2)
    ov.text((xm, y), label, 24, "SemiBold", color, alpha, anchor="mm")


def grid(img, ov, t, a):
    """The four-way grid at overall opacity a."""
    if a <= 0:
        return
    show4 = ramp(t, T["both"] + 0.6, T["both"] + 2.0)
    ball_focus = window(t, T["ball"], T["galaxies"], 0.6)           # the galaxies dim while we look at the ball
    gal_focus = ramp(t, T["galaxies"], T["galaxies"] + 0.6)          # the ball dims while we look at the galaxies
    for c, (title, sub, _) in enumerate(COLS):
        ca = a * (show4 if c == 3 else 1.0)
        ov.text((cx(c) + PW // 2, Y0 - 62), title, 32, "SemiBold", ACCENT if c == 3 else FG, ca, anchor="mm")
        if sub:
            ov.text((cx(c) + PW // 2, Y0 - 26), sub, 24, "Regular", MUTED, ca, anchor="mm")
    for r, (label, _) in enumerate(ROWS):
        dim = 1 - 0.7 * (ball_focus if r > 0 else gal_focus)
        ov.text((X0 - 28, ry(r) + PH // 2), label, 30, "Medium", FG, a * dim, anchor="rm")
        for c in range(4):
            stagger = ramp(t, T["both"] + 0.6 + 0.5 * r, T["both"] + 1.6 + 0.5 * r) if c == 3 else 1.0
            pa = a * dim * stagger
            V.paste(img, np.ones((PH, PW, 3)) * V.SKY, cx(c), ry(r), a * dim)
            V.paste(img, panel(r, c), cx(c), ry(r), pa)
            hl = ACCENT if (c == 3 and t < T["galaxies"]) else LINE
            ov.box((cx(c) - 1, ry(r) - 1, cx(c) + PW + 1, ry(r) + PH + 1), fill=None, outline=hl,
                   alpha=a * dim * (stagger if c == 3 else 1.0), radius=6, width=2)
    # the ball's round outline, traced
    oa = a * window(t, T["outline"], T["galaxies"], 0.5)
    if oa > 0:
        x, y = cx(3) + PW // 2, ry(0) + PH // 2
        ov.d.ellipse((x - R_BALL - 6, y - R_BALL - 6, x + R_BALL + 6, y + R_BALL + 6), outline=tuple(ACCENT) + (int(255 * oa),), width=3)
    # legend for the ball's two sides
    la = a * window(t, T["farside"], T["galaxies"], 0.5)
    if la > 0:
        y = ry(0) + PH // 2 + 44
        for k, (rgb, s) in enumerate(((gcore.FRONT, "facing us at rest"), (gcore.BACK, "its far side"))):
            yy = y + 34 * k
            ov.d.rectangle((X0 - 50, yy - 10, X0 - 30, yy + 10), fill=tuple(int(255 * v) for v in rgb) + (int(255 * la),))
            ov.text((X0 - 62, yy), s, 22, "Regular", FG, la, anchor="rm")
    # the matches
    bracket(ov, 1, 1, 3, "the same disc", a * window(t, T["facing"] + 0.3, T["watch"] + 0.2, 0.5))
    bracket(ov, 2, 2, 3, "the same disc", a * window(t, T["sideon"] + 0.3, T["watch"] + 0.2, 0.5))
    # speed and motion
    ov.text((X0 - 28, 40), "96% of light,\nseen beside us", 22, "Regular", MUTED, a, anchor="ra", spacing=6)
    arrow(ov, X0 - 178, 112, 150, VEL, a, width=3)
    ov.text((X0 - 28, 138), "Doppler shift off", 22, "Regular", MUTED, a, anchor="ra")


def sweep(img, ov, t, a):
    if a <= 0:
        return
    u = ramp(t, T["speeds"] - 0.3, T["ninety9"] + 1.2)
    eta = 3.0 * u
    eq = round(eta, 3)
    beta = float(np.tanh(eq))
    pw, ph = 860, 560
    x, y = 160, 190
    V.paste(img, np.ones((ph, pw, 3)) * V.SKY, x, y, a)
    V.paste(img, sweep_panel(eq, pw, ph), x, y, a)
    ov.box((x - 1, y - 1, x + pw + 1, y + ph + 1), fill=None, outline=LINE, alpha=a, radius=6, width=2)
    ov.text((x, y - 40), "the disc side-on, seen beside us", 30, "Medium", FG, a, anchor="lm")
    rx = 1140
    ov.text((rx, 300), "speed", 30, "Regular", MUTED, a, anchor="lm")
    ov.text((rx, 360), f"{100 * beta:.1f}% of light", 56, "SemiBold", FG, a, anchor="lm")
    ov.text((rx, 470), "apparent rotation", 30, "Regular", MUTED, a, anchor="lm")
    ov.text((rx, 530), f"{np.degrees(np.arcsin(beta)):.0f}°", 72, "SemiBold", ACCENT, a, anchor="lm")
    ov.text((rx, 640), "rapidity η", 26, "Regular", MUTED, a, anchor="lm")
    ov.text((rx + 160, 640), f"{eq:.2f}", 26, "Medium", FG, a, anchor="lm")
    arrow(ov, x, y + ph + 50, 160, VEL, a)
    ov.text((x + 180, y + ph + 50), "direction of motion", 24, "Regular", MUTED, a, anchor="lm")


def most(img, ov, t, a):
    if a <= 0:
        return
    pw, ph = 700, 520
    xl, xr, y = 190, W - 190 - pw, 210
    b = a * ramp(t, T["most"] - 0.4, T["most"] + 0.6)
    for x, moving, title, alpha in ((xl, False, "at rest, seen from the same direction", a),
                                    (xr, True, "moving at 96% of light, seen at 40°", b)):
        V.paste(img, np.ones((ph, pw, 3)) * V.SKY, x, y, alpha)
        V.paste(img, most_panel(moving, pw, ph), x, y, alpha)
        ov.box((x - 1, y - 1, x + pw + 1, y + ph + 1), fill=None, outline=ACCENT if moving else LINE, alpha=alpha, radius=6, width=2)
        ov.text((x + pw // 2, y - 40), title, 30, "Medium", ACCENT if moving else FG, alpha, anchor="mm")
    ov.text((xr + pw // 2, y + ph + 50), f"turned by {180 - 2 * TH0:.0f}°", 40, "SemiBold", ACCENT, b, anchor="mm")
    ca = window(t, T["otherway"] - 0.2, T["end"] + 1, 0.6)
    for x, ccw, alpha in ((xl, True, a * ca), (xr, False, b * ca)):
        curved_arrow(ov, x + pw // 2, y + ph // 2, 236, ccw, alpha)
        ov.text((x + pw - 24, y + 30), "colour order", 24, "Regular", MUTED, alpha, anchor="ra")
    ov.text((xl + pw // 2, y + ph + 50), "identity colours", 30, "Regular", MUTED, a, anchor="mm")


def curved_arrow(ov, x, y, r, ccw, alpha, span=110.0, mid=90.0):
    """An arc of radius r about (x, y), centred on screen angle `mid` (degrees, counter-clockwise from the right),
    with its head pointing counter-clockwise (ccw) or clockwise: the order in which the colours run."""
    if alpha <= 0:
        return
    a0, a1 = np.radians(mid - span / 2), np.radians(mid + span / 2)
    ang = np.linspace(a0, a1, 60) if ccw else np.linspace(a1, a0, 60)
    pts = [(x + r * np.cos(q), y - r * np.sin(q)) for q in ang]
    ov.line(pts[:-3], ACCENT, alpha, 4)
    (xe, ye), (xp, yp) = pts[-1], pts[-6]
    d = np.array([xe - xp, ye - yp]); d /= np.linalg.norm(d); nrm = np.array([-d[1], d[0]])
    tip = np.array([xe, ye]); base = tip - 22 * d
    ov.d.polygon([tuple(tip), tuple(base + 11 * nrm), tuple(base - 11 * nrm)], fill=tuple(ACCENT) + (int(255 * alpha),))


def frame(t):
    img = V.blank()
    ov = Overlay()
    a_grid = 1 - ramp(t, T["watch"] - 0.2, T["watch"] + 0.6)
    a_sweep = window(t, T["watch"] + 0.6, T["notalways"] + 0.3, 0.6)       # in after the grid has gone
    a_most = ramp(t, T["notalways"] + 0.3, T["notalways"] + 1.1)
    grid(img, ov, t, a_grid)
    sweep(img, ov, t, a_sweep)
    most(img, ov, t, a_most)

    # captions (bottom) and term cards (bottom left, compact)
    caption(ov, t, T["turned"], T["y1959"] - 0.2, "Round again, but turned: we see part of its far side", color=ACCENT)
    caption(ov, t, T["fit"] + 0.8, T["rotation"] - 0.2, "Contraction squeezes the ball; latency elongates it")
    caption(ov, t, T["rotation"], T["galaxies"] - 0.2, f"The net result: still a circle, but rotated by {ROT:.0f}°", color=ACCENT)
    caption(ov, t, T["simply"], T["watch"] - 0.2, f"Both galaxies look almost as if turned by the same {ROT:.0f}° as the ball", color=ACCENT)
    caption(ov, t, T["atrest"] - 0.3, T["notalways"] - 0.2, "The rotation grows with speed: at η = 3, 99.5% of light, it is 84°")
    caption(ov, t, T["otherway"], T["end"], "The colours run the other way round: we are seeing it from behind", color=ACCENT)
    V.term_card(ov, t, T["camera"], "Camera view", "What a camera actually records: contraction and light delay together.",
                dur=T["ball"] + 1.5 - T["camera"], x0=80, y0=H - 150) if False else None
    compact_card(ov, t, T["camera"], T["turned"] - 0.3, "Camera view", "what a camera records: contraction and light delay together")
    compact_card(ov, t, T["y1959"] + 0.3, T["fit"] - 0.3, "Penrose–Terrell rotation", "a fast-moving ball looks round, but turned (1959)")
    compact_card(ov, t, T["wheel"] + 0.5, T["otherway"] - 0.3, "Identity colours", "each part of the disc keeps a fixed colour, so we can tell front from back")
    return ov.apply(img)


def compact_card(ov, t, t0, t1, term, definition):
    """A term card for this grid scene: one line, in the band below the grid."""
    a = window(t, t0, t1, fade=0.45)
    if a <= 0:
        return
    s1, s2 = term, "  ·  " + definition
    w1, _ = ov.textsize(s1, 34, "SemiBold")
    w2, _ = ov.textsize(s2, 28)
    wtot = w1 + w2 + 70
    x0, y0 = (W - wtot) // 2, H - 112
    ov.box((x0, y0, x0 + wtot, y0 + 82), fill=PANEL, outline=LINE, alpha=a, radius=14)
    ov.box((x0, y0, x0 + 7, y0 + 82), fill=ACCENT, alpha=a, radius=4)
    ov.text((x0 + 36, y0 + 41), s1, 34, "SemiBold", ACCENT, a, anchor="lm")
    ov.text((x0 + 36 + w1, y0 + 41), s2, 28, "Regular", FG, a, anchor="lm")


if __name__ == "__main__":
    import sys
    import scene06 as me                      # by name, so that the render workers can import it too
    if sys.argv[1] == "stills":
        V.render(me, "out/s06", frames=[float(x) for x in sys.argv[2:]])
    elif sys.argv[1] == "cues":
        for k, v in T.items():
            print(f"{k:10s} {v:7.2f}")
    else:
        V.render(me, sys.argv[1])
