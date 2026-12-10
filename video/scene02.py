"""Scene 2, How fast is fast?: the star video's speed scale with Andromeda (110 km/s) and our galaxy (96 %); the 1 g
trip to Andromeda with the ship's and Earth's clocks; the two kinds of motion (a galaxy moving across a fixed grid
beside two galaxies at rest on a stretching grid); the cosmic microwave background as a standard of rest (at rest,
the Sun's dipole, and at 96 % of light); the fastest galaxies we know of, still slow."""
from functools import lru_cache

import os
import numpy as np
from pathlib import Path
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
    "And now let's try to gain some perspective on what it means to move at truly relativistic speed. At this moment,"
    " Andromeda is moving toward us, at roughly one hundred kilometres per second. This sounds very fast, and in "
    "comparison with any Earthbound object such as an airplane, it is very fast indeed. But when we compare it to the"
    " speed of light, it is still tiny: Andromeda's speed is roughly 3,000 times smaller than the speed of light. At "
    "this tiny speed, relativistic changes in its appearance are too subtle to discern with the naked eye.",
    "Say we want to travel to Andromeda in a spaceship. To make it comfortable for the crewmembers, it is set to "
    "accelerate at exactly 1 g for the first half of the journey, and then turns about and decelerates at 1 g for the"
    " second half. This has some interesting consequences. According to the crew's clock, the journey takes about 29 "
    "years. This does not seem all that unreasonable. But an Earthbound clock tells a different story. According to "
    "its reading, the journey takes two and a half million years.",
    "And how fast do real galaxies move? Here we need to be careful, because motion actually comes in two quite "
    "different forms. First there is the form we are all familiar with in everyday life. This is what astronomers "
    "call \"peculiar motion\".",
    "But there is another type, which is not a factor in everyday life. It is due to the expansion of space itself. "
    "It is called \"cosmological motion\", and it becomes important only at cosmological distances, much larger than "
    "the distance to Andromeda. Cosmological motion can be enormous. Galaxies that are more than about fourteen "
    "billion light-years away are actually moving away from us faster than the speed of light. But this doesn't break"
    " any rule of relativity, because it results from the expansion of space.",
    "So you may argue that relativistic galaxies are actually quite common. But there is a catch. This is not the "
    "type of motion we are simulating today. We are just simulating the more boring, everyday type of motion, though "
    "at quite un-boring speeds.",
    "The question is, how do we distinguish between these two types of motion? It is actually quite simple. We can "
    "measure our speed relative to the cosmic microwave background, which is the afterglow of the Big Bang. And we "
    "can do so to high precision. When we move relative to this background radiation, it appears measurably warmer in"
    " front of us, and cooler behind. This is how astronomers define peculiar motion. Here on Earth, our own peculiar"
    " motion, roughly four hundred kilometres per second, causes the microwave background to appear about three "
    "thousandths of a degree kelvin warmer in front of us, and three thousandths of a kelvin cooler in back. In "
    "relativistic terms, this speed is minuscule. Astronomers have found that even the very fastest galaxies move "
    "slowly in comparison with light speed.",
    "Once again, what we will be simulating is the purely hypothetical case of relativistic peculiar motion, where "
    "the expansion of space does not come into play.",
]
# PART=b renders the re-recorded closing paragraphs ("The question is, how can we distinguish..." to the end) as a
# clip of their own, scene02b, for Peter to splice over the first recording's version in iMovie.
PART = os.environ.get("PART", "")
NARR = V.Narration("2b", PARAS[-2:]) if PART == "b" else V.Narration("2", PARAS)


def C(*phrases):
    """The first of the phrases that occurs in the narration (the first recording used older wording). In the
    closing-paragraphs clip, cues from earlier paragraphs fall before its start, so their visuals are long over."""
    for p in phrases:
        try:
            return NARR.cue(p)
        except KeyError:
            pass
    if PART == "b":
        return -1000.0
    raise KeyError(phrases)
T = dict(
    first=C("And now let's try"), reality=C("At this moment, Andromeda"), sounds=C("This sounds very"), compare=C("But when we"),
    times=C("Andromeda's speed is roughly"), naked=C("At this tiny speed"),
    matter=C("Say we want to"), imagine=C("To make it"), half=C("for the first half"), brakes=C("and then turns about"),
    crew=C("According to the crew's"), earth=C("But an Earthbound clock"), halfway=C("According to its reading"),
    real=C("And how fast"), careful=C("Here we need"), through=C("First there is the form"), unfamiliar=C("But there is"),
    expansion=C("It is due to"), root=C("It is called"), enormous=C("Cosmological motion can"),
    fourteen=C("Galaxies that are more"), rule=C("But this doesn't"), space=C("But this doesn't"),
    catch=C("So you may argue"), boring=C("We are just simulating"),
    apart=C("The question is", "How can we"), cmb=C("We can measure", "The cosmic microwave"), warmer=C("When we move relative"), sun=C("Here on Earth", "This method tells"),
    mk=C("to appear about", "This makes the"), slowly=C("in relativistic terms"),
    clusters=C("even the very fastest", "Even the fastest"), kind=C("Once again, what", "In this video", "What this video"),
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


def _run_time(t, spans, ease=0.6):
    """Animation clock that runs only inside the given (start, end) spans, easing in and out."""
    tot = 0.0
    for a, b in spans:
        if t <= a:
            continue
        ts = np.linspace(a, min(t, b + ease), 200)
        sp = np.minimum(np.clip((ts - a) / ease, 0, 1), np.clip((b + ease - ts) / ease, 0, 1))
        tot += float(np.trapezoid(sp, ts))
    return tot


def _focus(t, spans, dim=0.35):
    """1 while the narration is about this panel, `dim` otherwise."""
    on = max([window(t, a, b, 0.5) for a, b in spans] + [0.0])
    return dim + (1 - dim) * on


CYCLE = 9.0     # seconds per loop of each animation


def _loop_fade(ph):
    """Fade an animation out and back in around the moment its loop restarts."""
    return min(1.0, ph / 0.5, (CYCLE - ph) / 0.5)


def two_motions(ov, t, a):
    if a <= 0:
        return
    cy, half_h = 600, 240
    # Each panel animates, at full brightness, only while the narration is about it; the other waits, dimmed.
    left_spans = ((T["real"] + 0.4, T["unfamiliar"]), (T["boring"], T["apart"]))
    right_spans = ((T["unfamiliar"] + 1.0, T["boring"]),)
    # left: peculiar motion
    la = a * ramp(t, T["real"] + 0.4, T["real"] + 1.0)
    lf = _focus(t, left_spans)
    x0, x1 = 80, W // 2 - 40
    grid_panel(ov, la * lf, x0, x1, cy, 70, half_h)
    ph = _run_time(t, left_spans) % CYCLE
    gx = x0 + 120 + 70 * ph
    if la > 0:
        ga = la * lf * _loop_fade(ph)
        P.put_icon(ov, P.galaxy_icon(80), gx, cy, ga)
        G.arrow(ov, gx + 46, cy, 70, VEL, ga, width=3, head=16)
    ov.text(((x0 + x1) / 2, 250), "peculiar motion", 40, "SemiBold", FG, la * lf, anchor="mm")
    ov.text(((x0 + x1) / 2, 300), "the galaxy moves across a fixed grid", 28, "Regular", MUTED, la * lf, anchor="mm")
    # right: the expansion of space; the grid stretches exponentially, carrying the galaxies apart
    ra = a * ramp(t, T["unfamiliar"] + 1.0, T["unfamiliar"] + 1.6)
    rf = _focus(t, right_spans)
    x0, x1 = W // 2 + 40, W - 80
    ph = _run_time(t, right_spans) % CYCLE
    sc = 3.4 ** (ph / CYCLE)
    fade = _loop_fade(ph) if _run_time(t, right_spans) > 0.5 else 1.0
    grid_panel(ov, ra * rf * fade, x0, x1, cy, 70 * sc, half_h)
    cx = (x0 + x1) / 2
    if ra > 0:
        for gx2 in (cx - 1.5 * 70 * sc, cx + 1.5 * 70 * sc):
            if abs(gx2 - cx) <= (x1 - x0) / 2 - 30:
                P.put_icon(ov, P.galaxy_icon(80), gx2, cy, ra * rf * fade)
    ov.text((cx, 250), "the expansion of space", 40, "SemiBold", FG, ra * rf, anchor="mm")
    ov.text((cx, 300), "two galaxies at rest on a grid that stretches", 28, "Regular", MUTED, ra * rf, anchor="mm")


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


def sky_vectors():
    """Unit vectors for the Mollweide grid (x along the direction of motion), for the ripple field."""
    yy, xx = np.mgrid[0:MH_, 0:MW_].astype(float)
    X = (xx + 0.5 - MW_ / 2) / (MW_ / 2) * 2 * np.sqrt(2)
    Y = -(yy + 0.5 - MH_ / 2) / (MH_ / 2) * np.sqrt(2)
    th = np.arcsin(np.clip(Y / np.sqrt(2), -1, 1))
    lat = np.arcsin(np.clip((2 * th + np.sin(2 * th)) / np.pi, -1, 1))
    lon = np.pi * X / (2 * np.sqrt(2) * np.cos(th) + 1e-12)
    return np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)


@lru_cache(None)
def ripples():
    """A simulated sky of primordial ripples, unit rms: a sum of random plane waves on the sphere, with wavenumbers
    spread over 8-90 (features of a degree to several degrees), weighted to give the mottled look of the familiar maps.
    Not the real data: the video labels it as simulated. Cached on disk, since it takes a while."""
    path = Path(__file__).resolve().parent / "assets/cmb_ripples.npy"
    if path.exists():
        return np.load(path)
    rng = np.random.default_rng(1965)                       # the year the background was discovered
    nx, ny, nz = sky_vectors()
    field = np.zeros_like(nx)
    n = 1500
    k = np.exp(rng.uniform(np.log(8), np.log(90), n))
    d = rng.normal(size=(n, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True)
    ph = rng.uniform(0, 2 * np.pi, n)
    amp = k ** -0.35
    for i in range(n):
        field += amp[i] * np.cos(k[i] * (d[i, 0] * nx + d[i, 1] * ny + d[i, 2] * nz) + ph[i])
    field = (field / field.std()).astype(np.float32)
    path.parent.mkdir(exist_ok=True)
    np.save(path, field)
    return field


V_SUN = 369.82                                              # km/s
RIPPLE_RMS = 70e-6                                          # kelvin: the real ripples' typical size
SCALE = 0.0034                                              # colours run over +-3.4 mK
EXAG0 = 15.0                                                # ripples shown 15x stronger while at rest


def ramp_state(t):
    """Speed (km/s) and ripple exaggeration at time t: at rest with the ripples exaggerated, then the speed rises
    smoothly to the Sun's 370 km/s while the exaggeration falls to 1 (the ripples' true size)."""
    u = ramp(t, T["warmer"] + 0.4, T["sun"] + 0.6)
    return V_SUN * u, EXAG0 ** (1 - u)


def cmb_rgb(v_kms, exag):
    cosang, inside = sky_dirs()
    dT = T0 * (v_kms / C_KMS) * cosang + exag * RIPPLE_RMS * ripples()
    rgb = matplotlib.colormaps["RdBu_r"](np.clip(0.5 + 0.5 * dT / SCALE, 0, 1))[..., :3]
    rgb[~inside] = np.array([11, 14, 20]) / 255
    return rgb


def cmb(img, ov, t, a):
    if a <= 0:
        return
    x, y = (W - MW_) // 2, 200
    v, exag = ramp_state(t)
    V.paste(img, cmb_rgb(v, exag), x, y, a)
    ov.text((W // 2, 112), "the cosmic microwave background, over the whole sky", 34, "SemiBold", FG, a, anchor="mm")
    cx, cy = W // 2, y + MH_ // 2
    a_rest = a * (1 - ramp(t, T["warmer"] + 0.2, T["warmer"] + 0.8))
    a_move = a * ramp(t, T["warmer"] + 0.2, T["warmer"] + 0.8)
    if a_rest > 0:
        ov.text((W // 2, y + MH_ + 50), "seen at rest: 2.725 K in every direction, apart from tiny ripples left by the early universe",
                26, "Medium", FG, a_rest, anchor="mm")
        ov.text((W // 2, y + MH_ + 88), f"(a simulated sky; ripples shown {EXAG0:.0f} times stronger than they are)", 22, "Regular",
                MUTED, a_rest, anchor="mm")
    if a_move > 0:
        ov.text((W // 2, 168), f"our speed through it: {v:,.0f} km/s".replace(",", " "), 30, "SemiBold", ACCENT, a_move, anchor="mm")
        G.arrow(ov, cx - 70, cy, 140, (255, 255, 255), a_move * min(1.0, v / 60), width=5, head=22)
        ma = a_move * ramp(t, T["mk"], T["mk"] + 0.5)
        ov.text((cx, cy + 46), "+3.4 mK straight ahead", 26, "SemiBold", (255, 255, 255), ma, anchor="mm")
        ov.text((x + 60, cy), "−3.4 mK\nbehind", 26, "SemiBold", (255, 255, 255), ma, anchor="lm", spacing=4)
        ov.text((x + MW_ - 60, cy), "−3.4 mK\nbehind", 26, "SemiBold", (255, 255, 255), ma, anchor="rm", spacing=4)
        ov.text((W // 2, y + MH_ + 50), "the direction of motion at the centre · colours: ±3.4 thousandths of a kelvin", 28, "Medium",
                FG, a_move, anchor="mm")
        ra = a_move * ramp(t, T["sun"] + 0.8, T["sun"] + 1.4)
        ov.text((W // 2, y + MH_ + 88), "the ripples, now at their true size, are swamped by the effect of our motion", 22, "Regular",
                MUTED, ra, anchor="mm")


def frame(t):
    img = V.blank()
    ov = Overlay()
    a_scale = window(t, T["first"] - 1.2, T["matter"] - 0.2, 0.6) + window(t, T["clusters"] + 0.2, T["end"] + 5, 0.6)
    scale(ov, t, min(1.0, a_scale))
    trip(ov, t, window(t, T["matter"] + 0.2, T["real"] - 0.2, 0.6))
    two_motions(ov, t, window(t, T["real"] + 0.2, T["apart"] - 0.2, 0.6))
    cmb(img, ov, t, window(t, T["apart"] + 0.2, T["clusters"] - 0.1, 0.6))
    cy = H - 38
    caption(ov, t, T["naked"], T["matter"] - 0.2, "At this tiny speed, relativistic changes are far too subtle to see", y=cy)
    caption(ov, t, T["matter"] + 0.3, T["imagine"] - 0.1, "A trip to Andromeda, at a steady 1 g", y=cy, color=ACCENT)
    caption(ov, t, T["crew"], T["real"] - 0.3, "28.6 years on board; 2.5 million years on Earth", y=cy, color=ACCENT)
    caption(ov, t, T["real"] + 0.4, T["through"] - 0.1, "How fast do real galaxies move? There are two quite different kinds of motion", y=cy, size=34)
    caption(ov, t, T["fourteen"], T["catch"] - 0.2, "Beyond about 14 billion light-years, galaxies recede faster than light: space itself is expanding", y=cy, size=32)
    caption(ov, t, T["catch"] + 0.3, T["boring"] - 0.2, "That is cosmological motion: not the kind we simulate", y=cy)
    caption(ov, t, T["boring"], T["apart"] - 0.2, "We simulate the everyday kind, peculiar motion, at very un-everyday speeds", y=cy, color=ACCENT)
    caption(ov, t, T["slowly"], T["clusters"] - 0.1, "In relativistic terms, this speed is tiny", y=cy)
    V.term_card(ov, t, T["through"] + 3.0, "Peculiar motion", "A galaxy's motion relative to the cosmic rest frame, in which the microwave background looks the same all round.",
                dur=T["unfamiliar"] - T["through"] - 3.2, y0=H - 220)
    V.term_card(ov, t, T["expansion"] + 1.5, "Cosmological motion", "Galaxies carried apart as space itself stretches.",
                dur=T["fourteen"] - T["expansion"] - 1.7, x0=W // 2 + 80, y0=H - 220)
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
