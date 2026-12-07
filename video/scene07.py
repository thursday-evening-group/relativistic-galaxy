"""Scene 7, Add the Doppler shift: the light. All three switches on; the Fly-by preset's pass (eta = 2, the disc facing
us, b = 326 000 ly) in the telescope view, pausing at 15 deg, 40 deg and beside us, with the readouts; then the galaxy
at rest beside the receding galaxy (the stars sorted by temperature); then the three pictures of the recipe."""
from functools import lru_cache

import numpy as np

import gcore
import gvtk as V
import demo_ui as U
from gvtk import W, H, ramp, window, Overlay, caption, FG, MUTED, ACCENT, LINE

A = gcore.A
PARAS = [
    "Up to now, the experiments that we have been doing have been unphysical. In each case, at least one physical "
    "effect was turned off. In an actual experiment, this would be impossible. Let us now see what happens when all "
    "the relevant physics effects are turned on and operating in combination. The scenario we will now consider "
    "violates no known physical law.",
    "The final ingredient is the Doppler effect. Each star in the galaxy changes colour and brightness by the same "
    "rule as the single star in our previous video, according to its speed relative to us, and its direction of "
    "motion relative to our line of sight.",
    "Let us now watch the whole pass. Far away and approaching, the galaxy is blue-white. At this point, a star like "
    "our Sun, at nearly six thousand degrees kelvin, would appear to have a temperature of over twenty thousand "
    "kelvin. And its brightness peaks around the moment it's actually closest, though we still see it well back along"
    " its path.",
    "At about forty degrees, the galaxy has its ordinary colours again, just like the star in our last video: the "
    "blueshift from approaching is exactly cancelled by the redshift from time dilation. This is also the point where"
    " its apparent rotation peaks.",
    "By the time we see it beside us, it's thousands of times fainter. In fact, most of it appears to have vanished. "
    "At this point, a star like our Sun would seem to have a temperature of only fifteen hundred degrees kelvin.",
    "In this scenario, our galaxy exhibits an effect that can't be seen with a single star. A galaxy is a mixture of "
    "stars. The old stars that fill the bulge are cool and yellow. The young stars along the spiral arms are hot and "
    "blue. When the light is redshifted, the cool stars slide out of the visible spectrum first, and become "
    "effectively invisible. What remains are the young stars. The hot young blue stars that lie in the spiral arms "
    "and the bright ring partway out in the disc, now shine with the colour of ordinary sunlight. In effect, the "
    "motion has sorted the galaxy's stars by temperature.",
    "And so we now have the whole recipe. Lorentz contraction and latency govern the shape: the galaxy appears mostly"
    " rotated rather than squashed. In turn, the temperature and Doppler shift of each star govern its colour and "
    "brightness. All these effects, working in combination, make the picture a camera would actually record.",
]
NARR = V.Narration("7", PARAS)
C = NARR.cue
T = dict(
    upnow=C("Up to now"), nolaw=C("The scenario we"), add=C("The final ingredient"), each=C("Each star in"), watch=C("Let us now watch"), far=C("Far away and"), point=C("At this point"),
    sun=C("a star like our Sun, at"), brightest=C("And its brightness"), still=C("though we still"), forty=C("At about forty"),
    cancel=C("the blueshift from"), rotated=C("This is also"), beside=C("By the time we"), sunlike=C("A star like our Sun would"),
    scenario=C("In this scenario"), mixture=C("A galaxy is a"), old=C("The old stars"), young=C("The young stars"),
    red=C("When the light"), left=C("What remains are"), sorted=C("In effect, the"), recipe=C("And so we"),
    shape=C("Contraction and latency"), dopp=C("In turn, the"), all3=C("All these effects"), end=NARR.duration,
)
ETA, AXIS, B = 2.0, "toward the observer", 100 * gcore.KPC
BETA, GAMMA = float(np.tanh(ETA)), float(np.cosh(ETA))
FOV = 30.0
VX, VY, VW, VH = 60, 70, 1180, 780
TH0 = float(np.degrees(np.arccos(np.tanh(ETA / 2))))


def t_of(th):
    return A.t_of_theta(np.radians(th), B, BETA)


T5, T15, T40, T90 = t_of(5.0), t_of(15.0), t_of(TH0), t_of(90.0)
# the playback: (screen time, observer time) breakpoints; steady pace between them, holds at the pauses
PLAY = [(T["watch"], T5), (T["point"] - 0.2, T15), (T["still"] + 2.0, T15), (T["forty"] - 0.2, T40),
        (T["beside"] - 4.2, T40), (T["beside"] + 0.4, T90)]


def observer_time(t):
    xs, ys = zip(*PLAY)
    return float(np.interp(t, xs, ys))


@lru_cache(maxsize=6)
def view(t_q, doppler=True, mode="camera", w=VW, h=VH):
    con, dl = gcore.MODES[mode]
    return gcore.telescope_view(ETA if mode != "rest" else 0.0, AXIS, t_q, w, h, FOV, b_kpc=100.0,
                                contraction=con, delay=dl, doppler=doppler, log_e="pixels")


@lru_cache(None)
def rest_view(w=VW, h=VH):
    return gcore.telescope_view(0.0, AXIS, 0.0, w, h, FOV, b_kpc=100.0, doppler=False, log_e="pixels")


@lru_cache(maxsize=512)
def visible_ratio(t_q):
    """Total visible light received, compared with the same galaxy at rest at the distance of closest approach b."""
    g, tab = gcore.galaxy(), gcore.table()
    rho = (g.xyz_kpc @ A.disc_basis(*A.AXIS_PRESETS[AXIS])) * gcore.KPC
    r_e, _ = A.scene_positions(rho, t_q, B, BETA, True, True)
    d = np.linalg.norm(r_e, axis=1); D = A.doppler(r_e, BETA)
    F = np.exp(g.lnA[:, None] - 2 * np.log(d)[:, None] + tab(g.lnT + np.log(D))).sum()
    r0 = np.linalg.norm(rho + np.array([0, 0, B]), axis=1)
    F0 = np.exp(g.lnA[:, None] - 2 * np.log(r0)[:, None] + tab(g.lnT)).sum()
    return float(F / F0)


def fmt_ratio(r):
    if r >= 1:
        return f"× {r:.1f}"
    return f"× 1/{1 / r:,.0f}".replace(",", " ")


def switches3(ov, x, y, a, dop):
    if a <= 0:
        return
    for k, (name, on) in enumerate((("Lorentz contraction", 1.0), ("light-travel delay (latency)", 1.0), ("Doppler shift", dop))):
        yy = y + 46 * k
        ov.box((x, yy - 16, x + 30, yy + 14), fill=None, outline=(150, 158, 175), alpha=a, radius=6, width=3)
        if on > 0:
            ov.box((x, yy - 16, x + 30, yy + 14), fill=ACCENT, alpha=a * on, radius=6)
            ov.line((x + 7, yy - 1, x + 13, yy + 6, x + 24, yy - 9), (20, 22, 30), a * on, 4)
        ov.text((x + 46, yy - 1), name, 26, "Medium", FG if on > 0.5 else MUTED, a, anchor="lm")


def pass_view(img, ov, t, a):
    if a <= 0:
        return
    tt = observer_time(t)
    tq = float(round(tt / 200) * 200)                  # 200-year steps: smooth on screen, cacheable at the holds
    dop = ramp(t, T["each"] - 0.6, T["each"])
    im, info = view(tq, doppler=dop > 0.5)
    V.paste(img, np.ones((VH, VW, 3)) * V.SKY, VX, VY, a)
    V.paste(img, im, VX, VY, a)
    ov.box((VX - 1, VY - 1, VX + VW + 1, VY + VH + 1), fill=None, outline=LINE, alpha=a, radius=8, width=2)
    ov.text((VX + 18, VY + 16), f"telescope · Visible · field {FOV:.0f}° · auto exposure", 22, "Regular", (154, 163, 181), a, anchor="la")
    # readouts
    th, _ = A.centre_seen(tq, B, BETA)
    D = 1 / (GAMMA * (1 - BETA * np.cos(th)))
    hl = set()
    if t > T["add"] + 1.0:
        hl.add("Doppler factor D")
    if window(t, T["sun"], T["brightest"], 0.1) > 0 or window(t, T["sunlike"], T["end"], 0.1) > 0:
        hl.add("Sun-like star seen at")
    if window(t, T["brightest"], T["forty"], 0.1) > 0 or window(t, T["beside"] + 0.4, T["sunlike"], 0.1) > 0:
        hl.add("visible brightness")
    rows = [("time t", U.fmt_years(tq) if abs(tq) > 500 else "0"), ("seen at θ", f"{np.degrees(th):.1f}°"),
            ("Doppler factor D", f"{D:.3f}" if dop > 0.5 else "—"), ("Sun-like star seen at", U.fmt_k(D * 5778) if dop > 0.5 else "5 778 K"),
            ("visible brightness", fmt_ratio(visible_ratio(tq)) if dop > 0.5 else "× 1")]
    U.readouts(ov, 1290, 90, rows, a, highlight=hl, w=570, rowh=58, title="READOUTS")
    ov.text((1290 + 285, 470), "visible brightness: all the light we receive,\ncompared with the galaxy at rest 326 000 ly away", 20, "Regular", MUTED, a, anchor="ma", spacing=4)
    switches3(ov, 1310, 610, a, dop)
    tl = U.Timeline(VX + 10, 965, VW - 20, eta=ETA, b_ly=B)
    tl.draw(ov, a, t_now=tq, scale=0.9)


def populations(img, ov, t, a):
    """The galaxy at rest beside the receding galaxy, seen beside us."""
    if a <= 0:
        return
    w, h = 860, 620
    xl, xr, y = 70, W - 70 - w, 150
    rest, _ = rest_view(w, h)
    rec, _ = view(float(round(T90 / 200) * 200), True, "camera", w, h)
    for x, im, title, al in ((xl, rest, "at rest", a), (xr, rec, "seen beside us, moving at 96% of light", a * ramp(t, T["red"] - 0.3, T["red"] + 0.5))):
        V.paste(img, np.ones((h, w, 3)) * V.SKY, x, y, al)
        V.paste(img, im, x, y, al)
        ov.box((x - 1, y - 1, x + w + 1, y + h + 1), fill=None, outline=LINE, alpha=al, radius=8, width=2)
        ov.text((x + w // 2, y - 36), title, 30, "Medium", FG, al, anchor="mm")
    # labels on the galaxy at rest
    cx, cy = xl + w // 2, y + h // 2
    oa = a * ramp(t, T["old"], T["old"] + 0.5)
    ov.line((cx + 20, cy - 10, cx + 230, cy - 200), (255, 214, 150), oa, 3)
    ov.box((cx + 228, cy - 262, cx + 520, cy - 160), fill=(14, 16, 24), alpha=oa * 0.75, radius=8)
    ov.text((cx + 240, cy - 212), "the bulge: old stars,\ncool and yellow", 26, "SemiBold", (255, 214, 150), oa, anchor="lm", spacing=6)
    ya = a * ramp(t, T["young"], T["young"] + 0.5)
    ov.line((cx - 150, cy + 120, cx - 270, cy + 250), (150, 190, 255), ya, 3)
    ov.box((cx - 292, cy + 212, cx - 0, cy + 312), fill=(14, 16, 24), alpha=ya * 0.75, radius=8)
    ov.text((cx - 280, cy + 262), "the arms: young stars,\nhot and blue", 26, "SemiBold", (150, 190, 255), ya, anchor="lm", spacing=6)
    ra = a * ramp(t, T["left"], T["left"] + 0.5)
    ov.text((xr + w // 2, y + h + 44), "the cool stars have moved out of the visible portion", 26, "SemiBold", ACCENT, ra, anchor="mm")
    ov.text((xr + w // 2, y + h + 78), "of the electromagnetic spectrum; the arms remain", 26, "SemiBold", ACCENT, ra, anchor="mm")


def recipe(img, ov, t, a):
    if a <= 0:
        return
    w, h = 560, 520
    xs = [70, (W - w) // 2, W - 70 - w]
    y = 200
    T90q = float(round(T90 / 200) * 200)
    pics = [(rest_view(w, h)[0], "nothing switched on", "", T["recipe"]),
            (view(T90q, False, "camera", w, h)[0], "contraction + latency", "the shape: turned, not squashed", T["shape"]),
            (view(T90q, True, "camera", w, h)[0], "+ the Doppler shift", "the colour and the brightness", T["dopp"])]
    for x, (im, title, sub, t0) in zip(xs, pics):
        al = a * ramp(t, t0, t0 + 0.6)
        V.paste(img, np.ones((h, w, 3)) * V.SKY, x, y, al)
        V.paste(img, im, x, y, al)
        ov.box((x - 1, y - 1, x + w + 1, y + h + 1), fill=None, outline=ACCENT if t0 == T["dopp"] else LINE, alpha=al, radius=8, width=2)
        ov.text((x + w // 2, y - 40), title, 32, "SemiBold", ACCENT if t0 == T["dopp"] else FG, al, anchor="mm")
        if sub:
            ov.text((x + w // 2, y + h + 44), sub, 28, "Regular", MUTED, al, anchor="mm")
    ov.text((W // 2, 80), "seen beside us, moving at 96% of light", 28, "Regular", MUTED, a, anchor="mm")


def frame(t):
    img = V.blank()
    ov = Overlay()
    a_pass = 1 - ramp(t, T["scenario"] - 0.3, T["scenario"] + 0.4)
    a_pop = window(t, T["scenario"] + 0.4, T["recipe"] - 0.2, 0.6)
    a_rec = ramp(t, T["recipe"] + 0.2, T["recipe"] + 0.8)
    pass_view(img, ov, t, a_pass)
    populations(img, ov, t, a_pop)
    recipe(img, ov, t, a_rec)
    cy = H - 38
    caption(ov, t, T["upnow"] + 0.4, T["nolaw"] - 0.2, "Until now, at least one effect was always switched off", y=cy)
    caption(ov, t, T["nolaw"], T["add"] - 0.2, "Now all of them: nothing here breaks any known law of physics", y=cy, color=ACCENT)
    caption(ov, t, T["each"] + 0.4, T["watch"] - 0.1, "Every star: colour and brightness by the star video's rule", y=cy)
    caption(ov, t, T["far"], T["point"] - 0.1, "Far away and approaching: blue-white", y=cy)
    caption(ov, t, T["forty"], T["beside"] - 0.3, "At about 40°: its ordinary colours again (D = 1)", y=cy, color=ACCENT)
    caption(ov, t, T["beside"] + 0.6, T["scenario"] - 0.3, "Beside us: thousands of times fainter", y=cy)
    caption(ov, t, T["sorted"], T["recipe"] - 0.2, "The motion has sorted the galaxy's stars by temperature", y=cy, color=ACCENT)
    caption(ov, t, T["all3"], T["end"] + 1, "All the effects together: the picture a camera would actually record", y=cy, color=ACCENT)
    V.term_card(ov, t, T["mixture"] + 0.4, "Stellar populations",
                "Old stars, cool and yellow, fill the bulge; young stars, hot and blue, trace the spiral arms.",
                dur=T["red"] - T["mixture"] - 0.6, y0=H - 220)
    return ov.apply(img)


if __name__ == "__main__":
    import sys
    import scene07 as me
    if sys.argv[1] == "stills":
        V.render(me, "out/s07", frames=[float(x) for x in sys.argv[2:]])
    elif sys.argv[1] == "cues":
        for k, v in T.items():
            print(f"{k:10s} {v:7.2f}")
    else:
        V.render(me, sys.argv[1])
