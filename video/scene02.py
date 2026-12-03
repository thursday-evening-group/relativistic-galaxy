"""Scene 2, How fast is fast?: the star video's speed scale with Andromeda (110 km/s) and our galaxy (96 %); the 1 g
trip to Andromeda with the ship's and Earth's clocks; the two kinds of motion (a galaxy moving across a fixed grid
beside two galaxies at rest on a stretching grid); the cosmic microwave background as a standard of rest (at rest,
the Sun's dipole, and at 96 % of light); colliding clusters at about 1 %."""
from functools import lru_cache

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
from matplotlib import cm

import gvtk as V
import planview as P
import gridview as G
import speedscale as S
from gvtk import W, H, ramp, window, Overlay, caption, FG, MUTED, ACCENT, LINE, VEL
from scene09 import ship

PARAS = [
    "First, how fast is ninety-six percent of the speed of light, for a galaxy? In reality, Andromeda is moving toward "
    "us, at about a hundred and ten kilometres per second. This sounds very fast, and in comparison with, say, the "
    "speed of a muscle car or airplane, it is indeed fast. But when we compare it to the speed of light, it is "
    "incredibly small: Andromeda's speed is actually about 2,700 times smaller than the speed of light. At that "
    "speed, relativistic changes in its appearance are too small to see with the naked eye.",
    "It doesn't matter whether the galaxy flies past us or we fly past it. Only the relative motion counts. So imagine "
    "a spaceship that accelerates at one g, the pull we feel on Earth, for half the way to Andromeda, then turns round "
    "and brakes for the other half. The crew would arrive after just under twenty-nine years on board. Back on Earth, "
    "two and a half million years would have passed. At the halfway point the ship would be moving so fast that its "
    "clocks run more than a million times slower than ours.",
    "And how fast do real galaxies move? Here we need to be careful, because galaxies move in two quite different "
    "ways. They can move through space, the way Andromeda is falling toward us. This motion is the type we are all "
    "familiar with. But there is also an unfamiliar type, which is detectable only at cosmological distances: this is "
    "the literal expansion of space itself. It is the root cause of the cosmological redshift we met in the last "
    "video. This second, cosmological type of motion can be enormous. Galaxies more than about fourteen billion "
    "light-years away are actually receding from us faster than light. This doesn't break any rule of relativity, "
    "because they aren't moving through space that fast. It is space itself that is expanding.",
    "How can we tell these two types of motion apart? The cosmic microwave background, which is the afterglow of the "
    "Big Bang, gives us a point of reference. Anything moving through space finds that this background is slightly "
    "warmer in the direction of motion, and slightly cooler behind. This method tells us that our Sun is moving "
    "through space at about three hundred and seventy kilometres per second. This makes the microwave background "
    "about three thousandths of a kelvin warmer in front of us, while behind us it is cooler by the same amount. "
    "Allowing for the Sun's own motion within our galaxy, our galaxy and its neighbours together are moving at about "
    "six hundred kilometres per second. In relativistic terms, we are moving through space quite slowly. If we were "
    "moving much faster, say ninety-six percent of the speed of light, the microwave background would be about twenty "
    "kelvin straight ahead, and less than half a kelvin straight behind. It is an interesting fact of nature that even "
    "the fastest galaxies we know of, in clusters of galaxies colliding with each other, move through space at only "
    "about one percent of the speed of light.",
    "That is the kind of motion this video is about: a galaxy moving through space at ninety-six percent of the speed "
    "of light. No galaxy that we know of comes anywhere close. So, just as with the relativistic star, this is a "
    "thought experiment, worked out exactly by a computer.",
]
NARR = V.Narration("2", PARAS)
C = NARR.cue
T = dict(
    first=C("First, how fast"), reality=C("In reality, Andromeda"), sounds=C("This sounds very"), compare=C("But when we"),
    times=C("is actually about"), naked=C("At that speed"),
    matter=C("It doesn't matter"), imagine=C("So imagine a"), half=C("for half the"), brakes=C("then turns round"),
    crew=C("The crew would"), earth=C("Back on Earth"), halfway=C("At the halfway"),
    real=C("And how fast"), careful=C("Here we need"), through=C("They can move"), unfamiliar=C("But there is"),
    expansion=C("the literal expansion"), root=C("It is the root"), enormous=C("This second, cosmological"),
    fourteen=C("Galaxies more than"), rule=C("This doesn't break"), space=C("It is space"),
    apart=C("How can we"), cmb=C("The cosmic microwave"), warmer=C("Anything moving through"), sun=C("This method tells"),
    mk=C("This makes the"), group=C("Allowing for the"), slowly=C("In relativistic terms"), faster=C("If we were"),
    clusters=C("It is an"), kind=C("That is the"), none=C("No galaxy that"), thought=C("So, just as"),
    end=NARR.duration,
)
C_KMS = S.C_KMS
SCALE_Y = 650


# ---------------------------------------------------------------- the speed scale
def scale(ov, t, a):
    if a <= 0:
        return
    dim = 0.45
    markers = [
        (T["first"] - 1.0, 230 / C_KMS, (255, 214, 140), "the Sun, orbiting\nour galaxy", "230 km/s", -150, dim),
        (T["first"] - 1.0, 1700 / C_KMS, (255, 214, 140), "the fastest star\nescaping it", "1 700 km/s", -260, dim),
        (T["first"] - 1.0, 7650 / C_KMS, (255, 214, 140), "S2, near the black\nhole at its centre", "about 3%", -150, dim),
        (T["first"] + 0.8, 0.964, ACCENT, "our imaginary galaxy", "96%", -260, 1.0),
        (T["reality"] + 1.0, 110 / C_KMS, (150, 190, 255), "Andromeda, falling\ntoward us", "110 km/s", -400, 1.0),
        (T["clusters"] + 2.0, 0.01, (150, 190, 255), "colliding clusters\nof galaxies", "about 1%", -400, 1.0),
    ]
    S.draw(ov, t, a, SCALE_Y, markers)
    ov.text((W // 2, 120), "How fast is fast?", 60, "SemiBold", FG, a, anchor="mm")
    ov.text((S.X0, SCALE_Y + 190), "faint: from our last video", 22, "Regular", MUTED, a * ramp(t, T["first"], T["first"] + 0.6), anchor="lm")
    m = a * window(t, T["times"], T["matter"] - 0.2, 0.4)
    if m > 0:
        xa, xb = S.xpos(110 / C_KMS), S.xpos(1.0)
        yy = SCALE_Y + 230
        ov.line((xa, yy, xb, yy), ACCENT, m, 3)
        ov.d.polygon([(xb, yy), (xb - 18, yy - 9), (xb - 18, yy + 9)], fill=tuple(ACCENT) + (int(255 * m),))
        ov.text(((xa + xb) / 2, yy + 34), "the speed of light: about 2 700 times faster", 30, "SemiBold", ACCENT, m, anchor="mm")


# ---------------------------------------------------------------- the 1 g trip
G_LY = 9.80665 * (365.25 * 86400) ** 2 / 9.4607304725808e15       # 1 g in light-years per year squared
D_LY = 2.5e6
GAM_HALF = 1 + G_LY * D_LY / 2
T_TOT = 2 / G_LY * np.sqrt(GAM_HALF ** 2 - 1)                         # Earth years for the whole trip
TAU_TOT = 2 / G_LY * np.arccosh(GAM_HALF)                             # the ship's years


def trip_state(te):
    """Earth time te (years) -> position (ly), ship time (years), gamma, 1 - v/c."""
    half = T_TOT / 2
    s_ = te if te <= half else T_TOT - te
    gt = G_LY * s_
    sq = np.sqrt(1 + gt * gt)
    x = (sq - 1) / G_LY
    tau = np.arcsinh(gt) / G_LY
    if te > half:
        x, tau = D_LY - x, TAU_TOT - tau
    eps = 1 / (sq * (sq + gt))
    return x, tau, sq, eps


def fmt_speed(eps):
    if eps > 0.999:
        return "0 (at rest)"
    if eps > 1e-3:
        return f"{100 * (1 - eps):.1f}% of light"
    n = int(np.ceil(-np.log10(eps * 100))) + 1
    return f"{100 * (1 - eps):.{n}f}% of light"


def fmt_big(x, unit):
    if x < 1000:
        return f"{x:,.1f} {unit}".replace(",", " ")
    return f"{x:,.0f} {unit}".replace(",", " ")


def trip(ov, t, a):
    if a <= 0:
        return
    t0, t1 = T["half"], T["earth"] + 1.5
    p = ramp(t, t0, t1)
    p = p * p * (3 - 2 * p)
    te = p * T_TOT
    x, tau, gam, eps = trip_state(te)
    xl, xr, yt = 200, W - 200, 330
    ov.line((xl, yt, xr, yt), (70, 78, 95), a, 3)
    P.put_icon(ov, P.earth(56), xl, yt, a)
    ov.text((xl, yt + 56), "Earth", 26, "Medium", FG, a, anchor="mm")
    P.put_icon(ov, P.galaxy_icon(110), xr, yt, a)
    ov.text((xr, yt + 70), "Andromeda", 26, "Medium", FG, a, anchor="mm")
    xm = (xl + xr) / 2
    ov.line((xm, yt - 20, xm, yt + 20), MUTED, a, 2)
    ov.text((xm, yt + 48), "halfway: turn round, brake", 22, "Regular", MUTED, a, anchor="mm")
    sx = xl + (xr - xl) * x / D_LY
    ship(ov, sx, yt - 40, 26, a, direction=1 if te < T_TOT / 2 else -1)
    ov.text((W // 2, 150), "accelerating at 1 g, the pull we feel on Earth", 32, "Medium", MUTED, a, anchor="mm")
    # the two clocks
    for k, (title, val, col) in enumerate((("the ship's clock", fmt_big(tau, "years"), ACCENT),
                                           ("Earth's clock", fmt_big(te, "years"), FG))):
        cx = W // 2 + (2 * k - 1) * 420
        ov.box((cx - 360, 470, cx + 360, 680), fill=V.PANEL, outline=col if k == 0 else LINE, alpha=a, radius=14, width=2)
        ov.text((cx, 520), title, 30, "Medium", MUTED, a, anchor="mm")
        ov.text((cx, 610), val, 60, "SemiBold", col, a, anchor="mm")
    ov.text((W // 2, 760), f"speed {fmt_speed(eps)}   ·   the ship's clocks run {fmt_big(gam, '').strip()} times slower" if gam > 1.5 else
            f"speed {fmt_speed(eps)}", 30, "Medium", FG, a, anchor="mm")
    ha = a * ramp(t, T["halfway"], T["halfway"] + 0.6)
    if ha > 0:
        ov.box((300, 830, W - 300, 930), fill=(40, 34, 22), outline=ACCENT, alpha=ha, radius=12, width=2)
        ov.text((W // 2, 880), f"at the halfway point: the ship's clocks run {GAM_HALF / 1e6:.2f} million times slower than ours",
                32, "SemiBold", ACCENT, ha, anchor="mm")


# ---------------------------------------------------------------- the two kinds of motion
def grid_panel(ov, a, x0, x1, cy, cell, half_h):
    cx = (x0 + x1) / 2
    half_w = (x1 - x0) / 2 - 30
    k = int(half_w / cell) + 1
    for i in range(-k, k + 1):
        x = cx + i * cell
        if abs(x - cx) <= half_w:
            ov.d.line((x, cy - half_h, x, cy + half_h), fill=tuple(LINE) + (int(255 * a),), width=2)
    for j in range(-8, 9):
        y = cy + j * cell
        if abs(y - cy) <= half_h:
            ov.d.line((cx - half_w, y, cx + half_w, y), fill=tuple(LINE) + (int(255 * a),), width=2)


def two_motions(ov, t, a):
    if a <= 0:
        return
    cy, half_h = 600, 240
    # left: motion through space
    la = a * ramp(t, T["through"], T["through"] + 0.6)
    x0, x1 = 80, W // 2 - 40
    grid_panel(ov, la, x0, x1, cy, 70, half_h)
    gx = x0 + 120 + 70 * ((t - T["through"]) % 9.0)
    if la > 0:
        P.put_icon(ov, P.galaxy_icon(80), gx, cy, la)
        G.arrow(ov, gx + 46, cy, 70, VEL, la, width=3, head=16)
    ov.text(((x0 + x1) / 2, 250), "motion through space", 40, "SemiBold", FG, la, anchor="mm")
    ov.text(((x0 + x1) / 2, 300), "the galaxy moves across a fixed grid", 28, "Regular", MUTED, la, anchor="mm")
    # right: the expansion of space
    ra = a * ramp(t, T["unfamiliar"] + 1.0, T["unfamiliar"] + 1.6)
    x0, x1 = W // 2 + 40, W - 80
    u = ramp(t, T["expansion"], T["fourteen"] + 6.0)
    sc = 1.0 + 1.3 * u
    grid_panel(ov, ra, x0, x1, cy, 70 * sc, half_h)
    cx = (x0 + x1) / 2
    if ra > 0:
        for gx2 in (cx - 2.5 * 70 * sc, cx + 2.5 * 70 * sc):
            if abs(gx2 - cx) <= (x1 - x0) / 2 - 30:
                P.put_icon(ov, P.galaxy_icon(80), gx2, cy, ra)
    ov.text((cx, 250), "the expansion of space", 40, "SemiBold", FG, ra, anchor="mm")
    ov.text((cx, 300), "two galaxies at rest on a grid that stretches", 28, "Regular", MUTED, ra, anchor="mm")


# ---------------------------------------------------------------- the cosmic microwave background
MW_, MH_ = 1300, 650
T0 = 2.72548


@lru_cache(None)
def sky_dirs():
    """Mollweide map: the direction of motion at the centre; returns (cos theta from the motion, inside mask)."""
    yy, xx = np.mgrid[0:MH_, 0:MW_].astype(float)
    X = (xx + 0.5 - MW_ / 2) / (MW_ / 2) * 2 * np.sqrt(2)
    Y = -(yy + 0.5 - MH_ / 2) / (MH_ / 2) * np.sqrt(2)
    inside = (X / (2 * np.sqrt(2))) ** 2 + (Y / np.sqrt(2)) ** 2 <= 1
    th = np.arcsin(np.clip(Y / np.sqrt(2), -1, 1))
    lat = np.arcsin(np.clip((2 * th + np.sin(2 * th)) / np.pi, -1, 1))
    lon = np.pi * X / (2 * np.sqrt(2) * np.cos(th) + 1e-12)
    cosang = np.cos(lat) * np.cos(lon)
    return cosang, inside


@lru_cache(None)
def cmb_map(kind):
    cosang, inside = sky_dirs()
    cmap = matplotlib.colormaps["RdBu_r"]
    if kind == "rest":
        v = np.full_like(cosang, 0.5)
    elif kind == "sun":
        beta = 369.82 / C_KMS
        dT = T0 * beta * cosang                                   # kelvin, first order
        v = 0.5 + 0.5 * dT / 0.0034
    else:
        beta, gamma = np.tanh(2.0), np.cosh(2.0)
        Tm = T0 / (gamma * (1 - beta * cosang))
        v = (np.log(Tm) - np.log(T0 * np.exp(-2.0))) / (4.0)       # log scale: e^-2 T0 .. e^2 T0
    rgb = cmap(np.clip(v, 0, 1))[..., :3]
    rgb[~inside] = V.BG if hasattr(V, "BG") else np.array([11, 14, 20]) / 255
    return rgb


def cmb(img, ov, t, a):
    if a <= 0:
        return
    x, y = (W - MW_) // 2, 200
    a_rest = a * (1 - ramp(t, T["warmer"] + 1.5, T["warmer"] + 2.3))
    a_sun = a * ramp(t, T["warmer"] + 1.5, T["warmer"] + 2.3) * (1 - ramp(t, T["faster"] + 2.0, T["faster"] + 2.8))
    a_fast = a * ramp(t, T["faster"] + 2.0, T["faster"] + 2.8)
    for kind, al in (("rest", a_rest), ("sun", a_sun), ("fast", a_fast)):
        if al > 0:
            V.paste(img, cmb_map(kind), x, y, al)
    ov.text((W // 2, 120), "the cosmic microwave background, over the whole sky", 34, "SemiBold", FG, a, anchor="mm")
    cx, cy = W // 2, y + MH_ // 2
    if a_rest > 0:
        ov.text((W // 2, y + MH_ + 50), "seen at rest: 2.725 K in every direction", 30, "Medium", FG, a_rest, anchor="mm")
    if a_sun > 0:
        G.arrow(ov, cx - 70, cy, 140, (255, 255, 255), a_sun, width=5, head=22)
        ov.text((cx, cy - 40), "the Sun: 370 km/s", 28, "SemiBold", (255, 255, 255), a_sun, anchor="mm")
        ma = a_sun * ramp(t, T["mk"], T["mk"] + 0.5)
        ov.text((cx, cy + 46), "+3.4 mK straight ahead", 26, "SemiBold", (255, 255, 255), ma, anchor="mm")
        ov.text((x + 60, cy), "−3.4 mK\nbehind", 26, "SemiBold", (255, 255, 255), ma, anchor="lm", spacing=4)
        ov.text((x + MW_ - 60, cy), "−3.4 mK\nbehind", 26, "SemiBold", (255, 255, 255), ma, anchor="rm", spacing=4)
        ga = a_sun * ramp(t, T["group"] + 2.0, T["group"] + 2.6)
        ov.text((cx, y + MH_ - 60), "our galaxy and its neighbours: about 620 km/s", 26, "SemiBold", (20, 22, 30), ga, anchor="mm")
        ov.text((W // 2, y + MH_ + 50), "the direction of motion at the centre · colours: ±3.4 thousandths of a kelvin", 28, "Medium", FG, a_sun, anchor="mm")
    if a_fast > 0:
        ov.text((cx, cy), "20.1 K\nstraight ahead", 30, "SemiBold", (255, 255, 255), a_fast, anchor="mm", spacing=4)
        ov.text((x + 70, cy), "0.37 K\nbehind", 26, "SemiBold", (255, 255, 255), a_fast, anchor="lm", spacing=4)
        ov.text((x + MW_ - 70, cy), "0.37 K\nbehind", 26, "SemiBold", (255, 255, 255), a_fast, anchor="rm", spacing=4)
        ov.text((W // 2, y + MH_ + 50), "moving at 96% of light: from 20 K ahead to under half a kelvin behind", 30, "Medium", ACCENT, a_fast, anchor="mm")


def frame(t):
    img = V.blank()
    ov = Overlay()
    a_scale = window(t, T["first"] - 1.2, T["matter"] - 0.2, 0.6) + window(t, T["clusters"] + 0.2, T["end"] + 5, 0.6)
    scale(ov, t, min(1.0, a_scale))
    trip(ov, t, window(t, T["matter"] + 0.2, T["real"] - 0.2, 0.6))
    two_motions(ov, t, window(t, T["real"] + 0.2, T["apart"] - 0.2, 0.6))
    cmb(img, ov, t, window(t, T["apart"] + 0.2, T["clusters"] - 0.1, 0.6))
    cy = H - 38
    caption(ov, t, T["naked"], T["matter"] - 0.2, "At that speed, relativistic changes are far too small to see", y=cy)
    caption(ov, t, T["matter"] + 0.3, T["imagine"] - 0.1, "Only the relative motion counts", y=cy)
    caption(ov, t, T["crew"], T["halfway"] - 0.1, "28.6 years on board; 2.5 million years on Earth", y=cy, color=ACCENT)
    caption(ov, t, T["fourteen"], T["space"] + 3.0, "Beyond about 14 billion light-years, galaxies recede faster than light: space itself is expanding", y=cy, size=32)
    caption(ov, t, T["slowly"], T["faster"] - 0.1, "In relativistic terms, we move through space quite slowly", y=cy)
    caption(ov, t, T["kind"] + 0.3, T["thought"] - 0.1, "No galaxy we know of comes anywhere close", y=cy)
    caption(ov, t, T["thought"], T["end"] + 1, "A thought experiment, worked out exactly by a computer", y=cy, color=ACCENT)
    V.term_card(ov, t, T["through"] + 3.0, "Peculiar motion", "A galaxy's motion through space, measured against the cosmic microwave background.",
                dur=T["unfamiliar"] - T["through"] - 3.2, y0=H - 220)
    V.term_card(ov, t, T["expansion"] + 1.5, "Cosmic expansion", "Galaxies carried apart as space itself stretches.",
                dur=T["fourteen"] - T["expansion"] - 1.7, y0=H - 220)
    return ov.apply(img)


if __name__ == "__main__":
    import sys
    import scene02 as me
    if sys.argv[1] == "stills":
        V.render(me, "out/s02", frames=[float(x) for x in sys.argv[2:]])
    elif sys.argv[1] == "cues":
        for k, v in T.items():
            print(f"{k:10s} {v:7.2f}")
        print("trip: tau", TAU_TOT, "earth", T_TOT, "gamma half", GAM_HALF)
    else:
        V.render(me, sys.argv[1])
