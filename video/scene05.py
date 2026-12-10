"""Scene 5, Light delay: a photograph made of many moments. Contraction off, light delay on. The plan view at t = 0:
the galaxy truly beside us, its light arriving from where it was 1.2 million years ago, the telescope swinging round;
time runs on until it is seen beside us. The grid's third column fills in. The flashes: light from the far and near
sides of the side-on disc sets out at different times and arrives together. The Rømer view. The 3D view of the
apparent positions, with the ghost of the true galaxy and the rays converging on the small Earth."""
from functools import lru_cache

import numpy as np

import gcore
import gridview as G
import gvtk as V
import planview as P
from gvtk import W, H, ramp, window, Overlay, caption, FG, MUTED, ACCENT, LINE, VEL
from scene04 import switches, no_camera_tag

A = gcore.A
PARAS = [
    "Now let's try a different experiment. We will turn Lorentz contraction off and turn on latency, which is the "
    "light-travel delay.",
    "The first surprise is the galaxy's apparent position. At this moment, its true position is the point of closest "
    "approach. But that's not what we see. The light reaching us now set out more than a million years ago, when the "
    "galaxy was much further back along its path. So that is where we see it, off in the direction it's coming from. "
    "We will have to wait three hundred thousand years to see it at the point of closest approach.",
    "The second surprise is its shape. To compare like with like, let's wait those three hundred thousand years, "
    "until we see the galaxy beside us, just where we saw it in the first two pictures. The ball is now elongated in "
    "the direction of motion, and lopsided. The galaxy facing us hasn't changed. But the galaxy we saw side-on has "
    "opened out until we're looking at it almost face-on.",
    "The reason is latency. Light from the far side of the disc has to travel further to reach us, so it has to set "
    "out earlier, when that part of the galaxy was further back along its path. So in our picture the far side "
    "appears shifted back. Every photograph of a moving object is assembled from light that set out at different "
    "times: it's a photograph made of many moments. Depth gets turned into width, and a disc we should see edge-on "
    "swings round to face us.",
    "We call this the Rømer view. It is named after the Danish astronomer who first showed that light takes finite "
    "time to travel, by timing the moons of Jupiter. This is what a camera would show if light took time to travel "
    "but there were no relativity. But that is not our world. In our universe, a moving object is always Lorentz "
    "contracted. So, just as with the previous picture, no real camera could take this one, though for a different "
    "reason.",
    "The simulation can also step outside the camera and show us where every star was when its light was emitted: its"
    " apparent position in three dimensions. This arrangement is what the camera imaged. The orange lines are rays of"
    " light, all arriving at our camera at the same moment, each one from a different time.",
]
NARR = V.Narration("5", PARAS)
C = NARR.cue
T = dict(
    turn=C("We will turn Lorentz"), surprise=C("The first surprise"), truly=C("At this moment"), notwhere=C("But that's not"),
    setout=C("The light reaching us"), soweseeit=C("So that is where"), wont=C("We will have to wait"), second=C("The second surprise"),
    compare=C("To compare like"), ball=C("The ball is now"), facing=C("The galaxy facing us"), sideon=C("But the galaxy we"),
    why=C("The reason is"), far=C("Light from the far"), earlier=C("so it has to set"), shifted=C("So in our picture"),
    every=C("Every photograph"), depth=C("Depth gets turned"), romer=C("We call this"), named=C("It is named"),
    relativity=C("This is what a camera"), notour=C("But that is not our world"), step=C("The simulation can"), apparent=C("apparent position in"),
    really=C("This arrangement is"), onitsway=C("This arrangement is"), orange=C("The orange lines"), end=NARR.duration,
)
ETA = G.ETA
BETA, GAMMA = float(np.tanh(ETA)), float(np.cosh(ETA))
B = P.B_LY
PL = P.Plan(ex=1500, ey=850)


def centre(t_ly):
    """The centre's true and apparent positions (x along the path, ly) at observer time t, light delay on."""
    c_e, c_p = A.scene_positions(np.zeros((1, 3)), t_ly, B, BETA, False, True)
    return c_p[0][0], c_e[0][0]


def plan(img, ov, t, a):
    if a <= 0:
        return
    # observer time: 0, then running to t = b (seen beside us) after "We won't see"
    tt = B * ramp(t, T["wont"] + 0.8, T["wont"] + 5.0)
    xt, xa = centre(tt)
    P.dashed(ov, PL.xy(-1.45e6, B), PL.xy(0.42e6, B), MUTED, a)
    P.put_icon(ov, P.earth(64), *PL.xy(0, 0), a)
    ov.text((PL.xy(0, 0)[0], PL.xy(0, 0)[1] + 56), "us", 28, "Medium", FG, a, anchor="mm")
    # the galaxy truly here, now
    ta = a * ramp(t, T["truly"], T["truly"] + 0.6)
    gx, gy = PL.xy(xt, B)
    P.put_icon(ov, P.galaxy_icon(), gx, gy, ta)
    G.arrow(ov, gx + 110, gy, 120, VEL, ta)
    ov.text((gx, gy - 120), "truly here, now", 28, "SemiBold", FG, ta, anchor="mm")
    # where its light set out: the apparent position, and the ray from there
    sa = a * ramp(t, T["setout"], T["setout"] + 0.8)
    ax, ay = PL.xy(xa, B)
    P.put_icon(ov, P.galaxy_icon(), ax, ay, sa * 0.75)
    look = abs(xa - 0) / 1e6
    label = "seen here: its light set out\n1.2 million years ago" if tt < 1e3 else \
            f"seen here: its light set out\n{np.hypot(xa, B) / 1e3:,.0f} thousand years ago".replace(",", " ")
    ov.text((ax, ay - 150), label, 28, "SemiBold", ACCENT, sa, anchor="mm", spacing=6)
    pulse = ramp(t, T["setout"] + 0.2, T["soweseeit"] - 0.2) if t < T["soweseeit"] else None
    P.ray(ov, (ax, ay), PL.xy(0, 0), sa, pulse=pulse)
    # the telescope: up at first, then round to the light
    ang_true = 90.0
    ang_seen = float(np.degrees(np.arctan2(B, xa)))
    s = ramp(t, T["soweseeit"], T["soweseeit"] + 1.5)
    P.telescope(ov, *PL.xy(0, 0), ang_true + (ang_seen - ang_true) * s, a * ramp(t, T["truly"], T["truly"] + 0.6))
    # the clock
    P.clock(ov, 100, 90, tt, a * ramp(t, T["truly"], T["truly"] + 0.6))
    if tt > 0.999 * B:
        ov.text((PL.xy(0, B)[0], PL.xy(0, B)[1] + 120), "now seen beside us", 28, "SemiBold", ACCENT, a, anchor="mm")


# ---------------------------------------------------------------- the flashes: seen from above, the side-on disc
FD = dict(x0=620, yf=210, yn=560, ycam=860, v=BETA)          # far end, near end, camera line (px); c = 1 px per unit


def flashes(img, ov, t, a):
    if a <= 0:
        return
    D = FD["yn"] - FD["yf"]
    L = FD["ycam"] - FD["yn"]
    s = (D + L) * ramp(t, T["far"] + 0.3, T["shifted"] - 0.2, ) if True else 0
    s = (D + L) * float(np.clip((t - (T["far"] + 0.3)) / (T["shifted"] - 0.4 - T["far"]), 0, 1))
    xd = FD["x0"] + FD["v"] * s                                    # the disc's position now
    ov.text((W // 2, 110), "seen from above: the side-on disc, moving", 30, "Medium", FG, a, anchor="mm")
    # the camera line
    ov.d.rectangle((300, FD["ycam"], 1620, FD["ycam"] + 10), fill=tuple(FG) + (int(255 * a),))
    ov.text((1640, FD["ycam"] + 5), "the camera:\nall the light arriving\nat one instant", 24, "Regular", MUTED, a, anchor="lm", spacing=6)
    # the disc then (when the far-side light set out) and now
    if s > 4:
        ov.line((FD["x0"], FD["yf"], FD["x0"], FD["yn"]), MUTED, a * 0.6, 4)
        ov.text((FD["x0"] - 20, FD["yf"] - 30), "then", 26, "Regular", MUTED, a, anchor="rm")
    glow = (255, 214, 160)
    ov.line((xd, FD["yf"], xd, FD["yn"]), glow, a, 8)
    ov.d.ellipse((xd - 16, (FD["yf"] + FD["yn"]) / 2 - 16, xd + 16, (FD["yf"] + FD["yn"]) / 2 + 16), fill=glow + (int(255 * a),))
    ov.text((xd + 30, FD["yf"] - 30), "now" if s > 4 else "", 26, "Medium", FG, a, anchor="lm")
    G.arrow(ov, xd + 60, (FD["yf"] + FD["yn"]) / 2, 120, VEL, a)
    ov.text((xd + 40, FD["yf"] + 20), "far side", 24, "Regular", MUTED, a, anchor="lm")
    ov.text((xd + 40, FD["yn"] - 20), "near side", 24, "Regular", MUTED, a, anchor="lm")
    # the far-side flash: sets out at s = 0 from (x0, yf); the near-side flash: at s = D from (x0 + v D, yn)
    far_y = FD["yf"] + s
    xn = FD["x0"] + FD["v"] * D
    if s > 0:
        ov.line((FD["x0"], FD["yf"], FD["x0"], min(far_y, FD["ycam"])), (255, 200, 150), a, 3)
        if far_y < FD["ycam"]:
            ov.d.ellipse((FD["x0"] - 11, far_y - 11, FD["x0"] + 11, far_y + 11), fill=(255, 200, 150, int(255 * a)))
        ov.text((FD["x0"] - 24, FD["yf"] + 70), "sets out first", 24, "Medium", (255, 200, 150), a, anchor="rm")
    if s > D:
        near_y = FD["yn"] + (s - D)
        ov.line((xn, FD["yn"], xn, min(near_y, FD["ycam"])), ACCENT, a, 3)
        if near_y < FD["ycam"]:
            ov.d.ellipse((xn - 11, near_y - 11, xn + 11, near_y + 11), fill=tuple(ACCENT) + (int(255 * a),))
        ov.text((xn + 24, FD["yn"] + 60), "sets out later", 24, "Medium", ACCENT, a, anchor="lm")
    # arrival together, and the picture: depth turned into width
    if s >= D + L - 0.5:
        ov.text(((FD["x0"] + xn) / 2, FD["ycam"] + 50), "both arrive together", 28, "SemiBold", FG, a, anchor="mm")
        wa = a * ramp(t, T["shifted"], T["shifted"] + 0.6)
        ov.line((FD["x0"], FD["ycam"] - 22, xn, FD["ycam"] - 22), ACCENT, wa, 6)
        for xx in (FD["x0"], xn):
            ov.line((xx, FD["ycam"] - 34, xx, FD["ycam"] - 10), ACCENT, wa, 4)
        ov.text(((FD["x0"] + xn) / 2, FD["ycam"] - 56), "depth turned into width", 28, "SemiBold", ACCENT,
                a * ramp(t, T["depth"], T["depth"] + 0.6), anchor="mm")
    # the resulting picture, as the grid shows it
    pa = a * ramp(t, T["depth"] + 0.4, T["depth"] + 1.2)
    if pa > 0:
        x, y = 1500, 200
        V.paste(img, np.ones((G.PH, G.PW, 3)) * V.SKY, x, y, pa)
        V.paste(img, G.panel(2, 2), x, y, pa)
        ov.box((x - 1, y - 1, x + 1 + G.PW, y + 1 + G.PH), fill=None, outline=ACCENT, alpha=pa, radius=6, width=2)
        ov.text((x + G.PW // 2, y - 30), "the side-on disc, latency only", 26, "Medium", ACCENT, pa, anchor="mm")


# ---------------------------------------------------------------- the 3D view
TH3 = 40.0                                     # the centre seen at 40 degrees: on its way in
CAM = dict(el=-28, zoom=1.8, tx=-320e3, w=W, h=900)     # from below the plane of the path, behind us


@lru_cache(maxsize=8)
def view(az_q):
    t_ly = gcore.t_seen(TH3, B, BETA, True)
    return gcore.view3d(ETA, "toward the observer", "latency", t_ly, CAM["w"], CAM["h"], az=az_q, el=CAM["el"],
                        zoom=CAM["zoom"], tx=CAM["tx"])


def threed(img, ov, t, a):
    if a <= 0:
        return
    az = -16 + 12 * ramp(t, T["step"], T["end"])
    im, geo = view(round(az, 2))
    y0 = 60
    V.paste(img, im, 0, y0, a)
    cam = geo["cam"]
    P0 = lambda q: gcore.project3d(np.atleast_2d(q), cam, CAM["w"], CAM["h"])
    # dashed path, rays, the observer
    xs = np.linspace(-1.2e6, 0.5e6, 2)
    px, py, ok = P0(np.stack([xs, np.zeros(2), np.full(2, B)], 1))
    P.dashed(ov, (px[0], py[0] + y0), (px[1], py[1] + y0), (142, 151, 169), a)
    ex, ey, _ = P0([0.0, 0.0, 0.0])
    ra = a * ramp(t, T["orange"] - 0.5, T["orange"] + 0.5) * 0 + a * 0.75
    for q in geo["rays"]:
        qx, qy, qok = P0(q)
        if qok[0]:
            ov.line((qx[0], qy[0] + y0, ex[0], ey[0] + y0), ACCENT, ra * (0.5 + 0.5 * ramp(t, T["orange"], T["orange"] + 0.6)), 2)
    P.put_icon(ov, P.earth(40), ex[0], ey[0] + y0, a)
    ov.text((ex[0] + 26, ey[0] + y0 + 30), "us", 26, "Medium", FG, a, anchor="lm")
    # labels
    cx_, cy_, _ = P0(geo["c_e"]); tx_, ty_, _ = P0(geo["c_p"])
    la = a * ramp(t, T["apparent"], T["apparent"] + 0.6)
    ov.text((cx_[0], cy_[0] + y0 - 110), "where the light now arriving set out:\nthe apparent positions", 28, "SemiBold", ACCENT, la, anchor="mm", spacing=6)
    ga = a * ramp(t, T["onitsway"] + 1.0, T["onitsway"] + 1.6)
    ov.text((tx_[0], ty_[0] + y0 - 90), "the galaxy truly, now", 28, "SemiBold", (200, 205, 215), ga, anchor="mm")
    G.arrow(ov, tx_[0] + 120, ty_[0] + y0, 110, VEL, ga, width=3)


def frame(t):
    img = V.blank()
    ov = Overlay()
    a_open = 1 - ramp(t, T["turn"] + 2.6, T["turn"] + 3.2)            # scene 4's grid, while the switches change
    a_plan = window(t, T["turn"] + 3.2, T["second"] - 0.1, 0.6)
    a_grid = max(window(t, T["second"], T["why"] + 0.2, 0.6), window(t, T["romer"] - 0.3, T["step"] + 0.2, 0.6))
    a_fl = window(t, T["why"] + 0.3, T["romer"] - 0.4, 0.6)
    a_3d = ramp(t, T["step"] + 0.4, T["step"] + 1.2)

    # the switches, at the start: contraction off, light delay on
    G.draw(img, ov, a_open, title_a=(1, 1, 0.85, 0.85), fill=[[(1, 0.0)] * 3, [(1, ETA)] * 3, [(0, 0.0)] * 3, [(0, 0.0)] * 3], accent=2)
    sa = 1 - ramp(t, T["surprise"], T["surprise"] + 0.6)
    switches(ov, sa, con=1 - ramp(t, T["turn"] + 0.6, T["turn"] + 1.0), dl=ramp(t, T["turn"] + 1.8, T["turn"] + 2.2))
    plan(img, ov, t, a_plan)
    fills = [G.morph(t, T[k], 2.2) for k in ("ball", "facing", "sideon")]
    G.draw(img, ov, a_grid, title_a=(1, 1, 1, 0.85), fill=[[(1, 0.0)] * 3, [(1, ETA)] * 3, fills, [(0, 0.0)] * 3], accent=2)
    switches(ov, a_grid * (1 - window(t, T["romer"], T["relativity"], 0.4)), con=0.0, dl=1.0)   # out of the card's way
    # the red tags: scene 4's on the contraction-only column, and now one on the latency-only column
    no_camera_tag(ov, 1, a_grid)
    no_camera_tag(ov, 2, a_grid * ramp(t, T["notour"] + 0.2, T["notour"] + 0.8), "no real camera\ncan take this")
    flashes(img, ov, t, a_fl)
    threed(img, ov, t, a_3d)

    cy = H - 38
    caption(ov, t, T["notwhere"], T["setout"] - 0.1, "But that's not where we see it", y=cy)
    caption(ov, t, T["soweseeit"], T["wont"] - 0.1, "We see it off in the direction it's coming from", y=cy)
    caption(ov, t, T["wont"] + 0.8, T["second"] - 0.2, "Only 326 000 years later do we see it at closest approach", y=cy, color=ACCENT)
    caption(ov, t, T["ball"] + 0.6, T["facing"] - 0.1, f"The ball: elongated along its motion ({np.sqrt(1 + BETA ** 2):.2f}), and lopsided", y=cy)
    caption(ov, t, T["facing"] + 0.6, T["sideon"] - 0.1, "The disc facing us: unchanged", y=cy)
    caption(ov, t, T["sideon"] + 0.8, T["why"] - 0.1, "The side-on disc: opened out, almost face-on", y=cy, color=ACCENT)
    caption(ov, t, T["every"], T["depth"] - 0.1, "Every photograph of a moving object is made of many moments", y=cy)
    caption(ov, t, T["relativity"], T["notour"] - 0.1, "What a camera would show if light took time to travel, but there were no relativity", y=cy, size=34)
    caption(ov, t, T["notour"] + 0.2, T["step"] - 0.1, "In our world, motion always brings contraction: no real camera can take this either", y=cy, size=34, color=ACCENT)
    caption(ov, t, T["orange"], T["end"] + 1, "Rays of light arriving at our camera together, each from a different time", y=cy)
    V.compact_card(ov, t, T["romer"] + 0.3, T["relativity"] - 0.2, "Rømer view",
                   "named after Ole Rømer, who first showed that light takes time to travel (1676)")
    V.term_card(ov, t, T["apparent"] + 0.8, "Apparent position", "Where a star was when the light we now see set out.",
                dur=T["onitsway"] - T["apparent"] - 0.6, y0=H - 220)
    return ov.apply(img)


if __name__ == "__main__":
    import sys
    import scene05 as me
    if sys.argv[1] == "stills":
        V.render(me, "out/s05", frames=[float(x) for x in sys.argv[2:]])
    elif sys.argv[1] == "cues":
        for k, v in T.items():
            print(f"{k:10s} {v:7.2f}")
    else:
        V.render(me, sys.argv[1])
