"""Scene 3, Three ingredients. The plan view of the pass (the observer at rest, the straight path 326 000 light-years
away, the velocity, the clock reading zero at closest approach); the Latency Method's Effects panel, each switch
highlighted as it is named; all three switched off; the grid's first column, one object at a time."""
import numpy as np

import gcore
import gridview as G
import gvtk as V
import planview as P
from gvtk import W, H, ramp, window, Overlay, caption, FG, MUTED, ACCENT, LINE, VEL

PARAS = [
    "Now let us consider a particular scenario with our simulation. We remain stationary, here on Earth, while the "
    "galaxy moves past us, in a straight line, at ninety-six percent of the speed of light. At its closest, it is "
    "about three hundred thousand light-years away. Our clock is set to read zero at the moment of closest approach.",
    "Three effects govern what our camera records, and the simulation lets us switch each one on and off.",
    "The first is Lorentz contraction. Measured by us, a moving object is shorter along its direction of motion. At "
    "this speed, the galaxy is only about a quarter of its rest length.",
    "The second is latency. Light takes time to reach us, so we see things as they were when their light was emitted."
    " And remember how a camera works. It records only those rays of light which arrive simultaneously, at the "
    "instant the camera's shutter is open. When the camera images a galaxy, it is recording rays that were emitted at"
    " very different times. A ray from the far side of the galaxy must be sent out thousands of years before a ray "
    "from the near side, if they are to reach our camera at the same instant of time. For a galaxy at rest, this "
    "makes no visible difference. But for a galaxy moving at nearly the speed of light, the difference is "
    "considerable.",
    "The third is the Doppler effect, which modifies both the colour and brightness of every star.",
    "But what about stellar aberration? It is a good question. The short answer is that it actually does not need its"
    " own switch in this simulation. So hold that thought, and we will explain it in detail further on.",
    "We begin with all three effects off. This is what the camera would image if light travelled with infinite speed,"
    " in which case none of these three effects would exist.",
    "The display shows three different objects: the gridded ball from our last video, the galaxy with its disc facing"
    " us, and the galaxy turned side-on. Now let's turn the effects on, one at a time.",
]
NARR = V.Narration("3", PARAS)
C = NARR.cue
T = dict(
    exp=C("Now let us consider"), stationary=C("We remain stationary"), flies=C("while the galaxy moves"), closest=C("At its closest"),
    clock=C("Our clock is set"), approach=C("moment of closest approach"), three=C("Three effects govern"),
    onoff=C("switch each one"), first=C("The first is"), measured=C("Measured by us"), quarter=C("At this speed, the"),
    second=C("The second is"), light=C("Light takes time"), shutter=C("And remember how"), rays=C("It records only those"),
    farside=C("A ray from the far"), nearside=C("before a ray from the near"), galaxy=C("For a galaxy"), third=C("The third is"), colour=C("which modifies both"), aberr=C("But what about stellar"), off=C("We begin with all"),
    image=C("This is what the camera"), shapes=C("The display shows"), ball=C("the gridded ball"), facing=C("the galaxy with its"),
    sideon=C("the galaxy turned"), oneatatime=C("Now let's turn"), end=NARR.duration,
)
BETA = float(np.tanh(G.ETA))
PL = P.Plan(ex=1300, ey=840)
X_START = -1.15e6                                   # where the galaxy is when it appears on the path (ly)


def galaxy_x(t):
    """The galaxy's position along the path: from X_START at 'flies' to 0 at 'moment of closest approach', then on."""
    t0, t1 = T["flies"], T["approach"] + 0.6
    return X_START * (1 - (t - t0) / (t1 - t0))


def plan(img, ov, t, a):
    if a <= 0:
        return
    ta = a * ramp(t, T["exp"], T["exp"] + 0.8)
    ov.text((W // 2, 80), "Our scenario", 48, "SemiBold", FG, ta, anchor="mm")
    ov.text((W // 2, 132), "one galaxy, one straight path, one observer", 28, "Regular", MUTED, ta * ramp(t, T["exp"] + 1.2, T["exp"] + 2.0), anchor="mm")
    ea = a * ramp(t, T["stationary"], T["stationary"] + 0.6)
    P.put_icon(ov, P.earth(64), *PL.xy(0, 0), ea)
    ov.text((PL.xy(0, 0)[0], PL.xy(0, 0)[1] + 56), "us, at rest", 28, "Medium", FG, ea, anchor="mm")
    pa = a * ramp(t, T["flies"] - 0.2, T["flies"] + 0.6)
    P.dashed(ov, PL.xy(-1.3e6, P.B_LY), PL.xy(0.6e6, P.B_LY), MUTED, pa)
    ov.text(PL.xy(-1.28e6, P.B_LY + 60e3), "the galaxy's path", 26, "Regular", MUTED, pa, anchor="ld")
    if t > T["flies"] - 0.2:
        x = galaxy_x(t)
        gx, gy = PL.xy(x, P.B_LY)
        P.put_icon(ov, P.galaxy_icon(), gx, gy, pa)
        G.arrow(ov, gx + 120, gy, 140, VEL, pa)
        ov.text((gx + 190, gy - 30), "96% of light", 26, "Medium", VEL, pa, anchor="mm")
    da = a * ramp(t, T["closest"], T["closest"] + 0.6)
    P.dimension(ov, PL.xy(0, P.B_LY - 110e3), PL.xy(0, 70e3), "closest approach:\n326 000 light-years", da)
    ca = a * ramp(t, T["clock"] - 0.3, T["clock"] + 0.4)
    if ca > 0:
        ty = galaxy_x(t) / BETA
        P.clock(ov, 100, 90, ty, ca)
        if abs(ty) < 4e3:
            ov.box((96, 86, 524, 190), fill=None, outline=ACCENT, alpha=ca, radius=16, width=3)


def frame(t):
    img = V.blank()
    ov = Overlay()
    a_plan = 1 - ramp(t, T["three"] - 0.4, T["three"] + 0.3)
    plan(img, ov, t, a_plan)

    # the Effects panel
    a_fx = window(t, T["three"] + 0.1, T["image"] + 0.2, 0.5)
    hl = (window(t, T["first"], T["second"] - 0.1, 0.3), window(t, T["second"], T["third"] - 0.1, 0.3),
          window(t, T["third"], T["aberr"] - 0.1, 0.3))
    chk = tuple(1 - ramp(t, T["off"] + 0.5 + 0.45 * k, T["off"] + 0.75 + 0.45 * k) for k in range(3))
    P.effects_panel(ov, 560, 260, a_fx, checked=chk, highlight=hl)
    # small illustrations beside the panel
    ia = a_fx * window(t, T["measured"], T["second"] - 0.1, 0.4)
    if ia > 0:
        sq = 1 - (1 - 1 / np.cosh(G.ETA)) * ramp(t, T["quarter"] - 0.2, T["quarter"] + 1.2)
        icon = P.galaxy_icon(300, squeeze=round(sq, 3), kpc_px=0.17)
        P.put_icon(ov, icon, 1600, 420, ia)
        ov.text((1600, 590), f"length × {sq:.2f}", 30, "Medium", FG, ia, anchor="mm")
        G.arrow(ov, 1530, 650, 140, VEL, ia)
    # the camera's instant: rays from the near and far sides arriving together
    ra = a_fx * window(t, T["rays"], T["third"] - 0.1, 0.4)
    if ra > 0:
        cam = (1600, 690)
        ov.d.rectangle((cam[0] - 60, cam[1], cam[0] + 60, cam[1] + 14), fill=tuple(FG) + (int(255 * ra),))
        ov.text((cam[0], cam[1] + 44), "the camera, at one instant", 24, "Regular", MUTED, ra, anchor="mm")
        far, near = (1480, 300), (1720, 470)
        late = ramp(t, T["nearside"] + 0.6, T["nearside"] + 1.4)
        P.ray(ov, far, cam, ra, color=(255, 200, 150), width=3)
        P.ray(ov, near, cam, ra * late, width=3)
        ov.text((far[0] - 10, far[1] - 30), "far side:\nsets out first", 24, "Medium", (255, 200, 150), ra, anchor="mm", spacing=6)
        ov.text((near[0] + 20, near[1] - 40), "near side:\nsets out later", 24, "Medium", ACCENT, ra * late, anchor="mm", spacing=6)
    # the Doppler shift: one star's colour, then shifted
    dpa = a_fx * window(t, T["colour"] - 0.3, T["aberr"] - 0.1, 0.4)
    if dpa > 0:
        for k, (rgb, s) in enumerate((((1.0, 0.93, 0.82), "at rest"), ((0.72, 0.82, 1.0), "approaching"), ((1.0, 0.6, 0.3), "receding"))):
            xx = 1480 + 120 * k
            ov.d.ellipse((xx - 34, 420 - 34, xx + 34, 420 + 34), fill=tuple(int(255 * c) for c in rgb) + (int(255 * dpa),))
            ov.text((xx, 490), s, 22, "Regular", MUTED, dpa, anchor="mm")

    # the grid's first column, one object at a time
    a_grid = ramp(t, T["image"] + 0.1, T["image"] + 0.8)
    row_a = tuple(ramp(t, T["image"] + 0.3 + 0.35 * r, T["image"] + 0.8 + 0.35 * r) for r in range(3))
    rest = ramp(t, T["oneatatime"], T["oneatatime"] + 0.8)
    G.draw(img, ov, a_grid, title_a=(1, rest * 0.85, rest * 0.85, rest * 0.85), slot_a=(1, rest, rest, rest),
           fill=[[(1, 0.0)] * 3] + [[(0, 0.0)] * 3] * 3, row_a=row_a)
    # each object outlined as it is named
    names = (T["ball"], T["facing"], T["sideon"], T["oneatatime"])
    for r in range(3):
        na = a_grid * window(t, names[r], names[r + 1] + 0.3, 0.3)
        if na > 0:
            ov.box((G.cx(0) - 4, G.ry(r) - 4, G.cx(0) + G.PW + 4, G.ry(r) + G.PH + 4), fill=None, outline=ACCENT,
                   alpha=na, radius=8, width=4)

    caption(ov, t, T["clock"], T["three"] - 0.4, "Our clock reads zero at closest approach")
    caption(ov, t, T["onoff"], T["first"] - 0.1, "Three effects, each with its own switch")
    caption(ov, t, T["light"], T["rays"] - 0.1, "We see things as they were when their light set out")
    caption(ov, t, T["rays"], T["third"] - 0.1, "A camera records rays that arrive together, not rays that set out together", size=36)
    caption(ov, t, T["aberr"] + 0.3, T["off"] - 0.2, "Stellar aberration? Hold that thought")
    caption(ov, t, T["image"] + 0.4, T["shapes"] - 0.1, "All three off: what the camera would record if light travelled infinitely fast", size=36)
    V.term_card(ov, t, T["first"] + 0.4, "Lorentz contraction",
                "A moving object is shorter along its direction of motion, more so the faster it goes.",
                dur=T["second"] - T["first"] - 0.6, y0=H - 220)
    V.term_card(ov, t, T["second"] + 0.6, "Latency (light-travel delay)", "We see each part of an object as it was when its light set out.",
                dur=T["rays"] - T["second"] - 0.8, y0=H - 220)
    V.term_card(ov, t, T["third"] + 0.4, "Doppler shift", "A change in wavelength caused by motion.",
                dur=T["aberr"] - T["third"] - 0.6, y0=H - 220)
    return ov.apply(img)


if __name__ == "__main__":
    import sys
    import scene03 as me
    if sys.argv[1] == "stills":
        V.render(me, "out/s03", frames=[float(x) for x in sys.argv[2:]])
    elif sys.argv[1] == "cues":
        for k, v in T.items():
            print(f"{k:10s} {v:7.2f}")
    else:
        V.render(me, sys.argv[1])
