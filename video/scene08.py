"""Scene 8, The pass in time: the timeline of the whole pass on our clock (the marks crowded at the start), a sky dial
with the galaxy rushing then crawling, the bunching of the light, the freeze at t = 0 (the image at 3.6 c), and the
Crescent preset (eta = 5, b = 50 000 ly, seen beside us), with the light delay on, off, and on again."""
from functools import lru_cache

import numpy as np

import gcore
import gvtk as V
import demo_ui as U
import planview as P
import gridview as G
from gvtk import W, H, ramp, window, Overlay, caption, FG, MUTED, ACCENT, LINE, VEL

A = gcore.A
PARAS = [
    "Now let's look at our galactic fly-by as a whole, as it unfolds according to the observer's clock. The marks "
    "along the top of the timeline show where we see the galaxy. At the start, they're crowded together very closely."
    " The entire approach, from far away to beside us, occurs very quickly, in astronomical terms. Going from ten "
    "degrees to ninety takes less than four hundred thousand years. On the other hand, going from ninety degrees to a"
    " hundred and seventy takes about three and a half million years.",
    "Once again, the reason is latency. As the galaxy approaches, it's chasing its own light. Light from each new "
    "position has slightly less distance to travel than the light that was emitted before, so it arrives bunched "
    "together, and the approach seems to operate in fast forward. As the galaxy recedes, the opposite happens, and "
    "the departure plays out in slow motion.",
    "There is another interesting consequence of latency. On the way in, the galaxy's image races across our sky at "
    "an apparent speed that is more than three times the speed of light. Nothing is really moving that fast. It's an "
    "illusion, made by this same bunching of the light. Astronomers observe this effect in the jets of M87, the "
    "galaxy we met in our last video: blobs of gas that appear to be moving several times faster than light.",
    "One last picture, from the far end of our speed range: ninety-nine point nine nine percent of the speed of "
    "light, passing just fifty thousand light-years away. The galaxy is now so strongly redshifted that a star like "
    "our Sun would appear to have a temperature of only about eighty degrees kelvin. Even the hottest stars would now"
    " appear to be only a few hundred kelvin, far too cool to glow visibly. We can see them only by turning our "
    "camera's exposure up about a trillion trillion times, and even then they show as a deep red. The disc is turned almost "
    "edge-on, so it appears as a thin line. But the line is now bent into an arc.",
    "That arc is another effect of latency, the finite speed of light. The ends of the disc are farther from us than "
    "its middle, so their light was emitted earlier, when the galaxy was further back along its path. So the ends "
    "trail behind. If we turn off the latency, the arc turns into a straight line. And because the ends are seen a "
    "little closer to the direction the galaxy is coming from, they're blueshifted a bit more, which makes them "
    "noticeably brighter: the net result is a crescent with glowing horns.",
]
NARR = V.Narration("8", PARAS)
C = NARR.cue
T = dict(
    whole=C("Now let's look"), marks=C("The marks along"), crowded=C("At the start, they're"), over=C("The entire approach"),
    ten=C("Going from ten"), ninety=C("going from ninety"),
    reason=C("Once again, the"), chasing=C("As the galaxy approaches"), bunched=C("so it arrives bunched"),
    ff=C("and the approach seems"), recedes=C("As the galaxy recedes"), slow=C("in slow motion"),
    another=C("There is another"), infact=C("On the way in"), nothing=C("Nothing is really"), illusion=C("It's an illusion"), m87=C("Astronomers observe"),
    last=C("One last picture"), passing=C("passing just fifty"), red=C("The galaxy is now"), hottest=C("Even the hottest"),
    arc=C("But the line"), bend=C("That arc is"), ends=C("The ends of the"), trail=C("So the ends"),
    off=C("If we turn"), because=C("And because the"), brighter=C("which makes them"), horns=C("the net result"),
    end=NARR.duration,
)
ETA, B = 2.0, 100 * gcore.KPC
BETA, GAMMA = float(np.tanh(ETA)), float(np.cosh(ETA))


def t_of(th, b=B, beta=BETA):
    return A.t_of_theta(np.radians(th), b, beta)


def theta_at(t, b=B, beta=BETA):
    return float(np.degrees(A.centre_seen(t, b, beta)[0]))


T5, T170 = t_of(5.0), t_of(170.0)


# ---------------------------------------------------------------- part 1: the timeline and the sky dial
TL = U.Timeline(110, 930, W - 220, eta=ETA, b_ly=B, th0=5.0, th1=170.0, ticks=(5, 10, 15, 20, 30, 40, 60, 90, 120, 150, 170))
DIAL = (W // 2, 730, 380)          # centre (us) and radius


def playhead(t):
    """Our clock, at a steady pace from 5 deg to 170 deg."""
    t0, t1 = T["over"] - 0.4, T["ninety"] + 5.0
    return T5 + (T170 - T5) * float(np.clip((t - t0) / (t1 - t0), 0, 1))


def dial(ov, t, a, t_now):
    if a <= 0:
        return
    x0, y0, R = DIAL
    pts = [(x0 - R * np.cos(np.radians(th)), y0 - R * np.sin(np.radians(th))) for th in np.linspace(0, 180, 181)]
    ov.line(sum(pts, ()), (70, 78, 95), a, 3)
    for th in (10, 40, 90, 120, 150, 170):
        c, s = np.cos(np.radians(th)), np.sin(np.radians(th))
        ov.line((x0 - (R - 12) * c, y0 - (R - 12) * s, x0 - (R + 12) * c, y0 - (R + 12) * s), MUTED, a, 2)
        ov.text((x0 - (R + 44) * c, y0 - (R + 44) * s), f"{th}°", 24, "Medium", MUTED, a, anchor="mm")
    ov.text((x0 - R - 70, y0 - 4), "the direction it\ncomes from", 24, "Regular", MUTED, a, anchor="rm", spacing=4)
    ov.text((x0 + R + 40, y0 - 4), "the direction it\nis going", 24, "Regular", MUTED, a, anchor="lm", spacing=4)
    G.arrow(ov, x0 - 160, y0 - R - 70, 320, VEL, a, width=3)
    ov.text((x0, y0 - R - 100), "its motion", 24, "Medium", VEL, a, anchor="mm")
    P.put_icon(ov, P.earth(56), x0, y0, a)
    ov.text((x0, y0 + 48), "us", 26, "Medium", FG, a, anchor="mm")
    th = theta_at(t_now)
    c, s = np.cos(np.radians(th)), np.sin(np.radians(th))
    gx, gy = x0 - R * c, y0 - R * s
    ov.line((x0, y0, gx, gy), ACCENT, a * 0.6, 2)
    P.put_icon(ov, P.galaxy_icon(70), gx, gy, a)
    ov.text((gx, gy - 52), f"seen at {th:.0f}°", 26, "SemiBold", ACCENT, a, anchor="mm")
    ov.text((W - 120, 120), U.fmt_years(t_now) if abs(t_now) > 500 else "0", 44, "SemiBold", FG, a, anchor="ra")
    ov.text((W - 120, 176), "on our clock", 24, "Regular", MUTED, a, anchor="ra")


def span(ov, t0_, t1_, label, a, y=1010):
    if a <= 0:
        return
    x1, x2 = TL.X(t0_), TL.X(t1_)
    ov.line((x1, y - 20, x1, y, x2, y, x2, y - 20), ACCENT, a, 3)
    tw, _ = ov.textsize(label, 28, "SemiBold")
    xm = min(max((x1 + x2) / 2, 120 + tw / 2), W - 120 - tw / 2)
    ov.box((xm - tw / 2 - 16, y + 8, xm + tw / 2 + 16, y + 54), fill=V.PANEL, outline=ACCENT, alpha=a, radius=10)
    ov.text((xm, y + 31), label, 28, "SemiBold", ACCENT, a, anchor="mm")


def part1(img, ov, t, a):
    if a <= 0:
        return
    tn = playhead(t)
    dial(ov, t, a, tn)
    TL.draw(ov, a, t_now=tn, scale=1.0)
    ca = a * window(t, T["crowded"], T["ten"] - 0.2, 0.4)
    if ca > 0:
        x1, x2 = TL.X(t_of(5)), TL.X(t_of(90))
        ov.box((x1 - 14, TL.y - 80, x2 + 14, TL.y - 6), fill=None, outline=ACCENT, alpha=ca, radius=10, width=3)
        ov.text((x1 - 14, TL.y - 104), "5° to 90°: all crowded into the start", 26, "SemiBold", ACCENT, ca, anchor="lm")  # above the tick labels
    span(ov, t_of(10), t_of(90), "10° → 90°: about 370 000 years", a * ramp(t, T["ten"], T["ten"] + 0.5))
    span(ov, t_of(90), t_of(170), "90° → 170°: 3.5 million years", a * ramp(t, T["ninety"], T["ninety"] + 0.5), y=1010)


# ---------------------------------------------------------------- part 2: the bunching of the light
WF = dict(y=470, x0=360, x1=1560, c=110.0, dt=1.0, obs_l=120, obs_r=1800)


def part2(img, ov, t, a):
    if a <= 0:
        return
    y, c, dt = WF["y"], WF["c"], WF["dt"]
    v = BETA * c
    t0 = T["chasing"] - 0.5
    tau = max(0.0, t - t0)
    dur = (WF["x1"] - WF["x0"]) / v
    ts = min(tau, dur)
    xs = WF["x0"] + v * ts
    ov.line((WF["x0"] - 40, y, WF["x1"] + 40, y), (60, 66, 80), a, 2)
    # wavefronts: one flash every dt, while moving
    for k in range(int(ts // dt) + 1):
        te = k * dt
        r = c * (tau - te)
        if r <= 0:
            continue
        xe = WF["x0"] + v * te
        fa = a * (0.85 - 0.5 * min(1, r / 1400))
        ov.d.ellipse((xe - r, y - r, xe + r, y + r), outline=tuple(ACCENT) + (int(255 * fa),), width=2)
    P.put_icon(ov, P.galaxy_icon(70, squeeze=0.45), xs, y, a)
    G.arrow(ov, xs + 46, y, 90, VEL, a, width=3, head=18)
    # observers and their received flashes
    for xo, name, col, ty in ((WF["obs_r"], "ahead", ACCENT, T["bunched"]), (WF["obs_l"], "behind", (150, 190, 255), T["recedes"])):
        P.put_icon(ov, P.earth(44), xo, y, a)
        arr = [k * dt + abs(xo - (WF["x0"] + v * k * dt)) / c for k in range(int(dur // dt) + 1)]
        got = [ta for ta in arr if ta <= tau]
        sx = 80 if xo < W / 2 else W - 80 - 480
        ov.line((sx, y + 140, sx + 480, y + 140), (70, 78, 95), a, 3)
        ov.text((sx + 240, y + 100), f"flashes arriving {name}", 24, "Medium", MUTED, a, anchor="mm")
        if got:
            base = min(arr)
            for ta in got:
                xx = sx + (ta - base) / 24.0 * 480
                if xx <= sx + 480:
                    ov.line((xx, y + 124, xx, y + 156), col, a, 3)
    la = a * ramp(t, T["ff"], T["ff"] + 0.5)
    ov.text((W - 80 - 240, y + 200), "bunched together:\nfast forward", 30, "SemiBold", ACCENT, la, anchor="ma", spacing=6)
    ra = a * ramp(t, T["recedes"] + 0.5, T["recedes"] + 1.0)
    ov.text((80 + 240, y + 200), "spread out:\nslow motion", 30, "SemiBold", (150, 190, 255), ra, anchor="ma", spacing=6)
    ov.text((W // 2, 120), "flashes at regular intervals from the moving galaxy (96% of the speed of light)", 30, "Medium", FG, a, anchor="mm")
    ov.text((W // 2, 164), "each flash's light spreads out from where the galaxy was when it set out", 26, "Regular", MUTED, a, anchor="mm")


# ---------------------------------------------------------------- part 3: the freeze at t = 0, the image at 3.6 c
CAM3 = dict(el=-28, zoom=2.6, tx=-620e3, az=-6, w=W, h=860)


@lru_cache(None)
def view3():
    return gcore.view3d(ETA, "toward the observer", "camera", 0.0, CAM3["w"], CAM3["h"], az=CAM3["az"], el=CAM3["el"],
                        zoom=CAM3["zoom"], tx=CAM3["tx"])


def part3(img, ov, t, a):
    if a <= 0:
        return
    im, geo = view3()
    y0 = 60
    V.paste(img, im, 0, y0, a)
    cam = geo["cam"]
    P0 = lambda q: gcore.project3d(np.atleast_2d(q), cam, CAM3["w"], CAM3["h"])
    xs = np.array([-1.45e6, 0.35e6])
    px, py, _ = P0(np.stack([xs, np.zeros(2), np.full(2, B)], 1))
    P.dashed(ov, (px[0], py[0] + y0), (px[1], py[1] + y0), (142, 151, 169), a)
    ex, ey, _ = P0([0.0, 0.0, 0.0])
    cx_, cy_, _ = P0(geo["c_e"]); tx_, ty_, _ = P0(geo["c_p"])
    ov.line((cx_[0], cy_[0] + y0, ex[0], ey[0] + y0), ACCENT, a * 0.8, 3)
    P.put_icon(ov, P.earth(40), ex[0], ey[0] + y0, a)
    ov.text((ex[0] + 26, ey[0] + y0 + 30), "us", 26, "Medium", FG, a, anchor="lm")
    ov.text((cx_[0], cy_[0] + y0 - 120), "its image, where the light now\narriving set out (1.2 million years ago)", 28,
            "SemiBold", ACCENT, a, anchor="mm", spacing=6)
    ov.text((tx_[0], ty_[0] + y0 - 100), "the galaxy truly, now:\nat its closest", 28, "SemiBold", (200, 205, 215), a, anchor="mm", spacing=6)
    sa = a * ramp(t, T["infact"] + 1.5, T["infact"] + 2.1)
    G.arrow(ov, cx_[0] - 300, cy_[0] + y0 + 80, 320, ACCENT, sa, width=5)
    ov.text((cx_[0] - 140, cy_[0] + y0 + 122), f"image: {np.sinh(ETA):.1f} × the speed of light", 30, "SemiBold", ACCENT, sa, anchor="mm")
    G.arrow(ov, tx_[0] + 70, ty_[0] + y0 + 70, 88, VEL, sa, width=4)
    ov.text((tx_[0] + 110, ty_[0] + y0 + 110), f"galaxy: {BETA:.2f} × the speed of light", 28, "SemiBold", VEL, sa, anchor="mm")
    ov.text((80, 60), "at t = 0 on our clock", 30, "Medium", FG, a, anchor="la")


# ---------------------------------------------------------------- part 4: the Crescent
ETA_C, B_C = 5.0, 50e3
BETA_C, GAMMA_C = float(np.tanh(ETA_C)), float(np.cosh(ETA_C))
CW, CH, CFOV, CX, CY = 880, 940, 86.0, 110, 40
AIM_C = (np.sin(np.radians(10)), 0.0, np.cos(np.radians(10)))      # 10 deg toward the motion: the arc centred


@lru_cache(None)
def crescent(delay=True):
    return gcore.telescope_view(ETA_C, "toward the observer", B_C, CW, CH, CFOV, b_kpc=B_C / gcore.KPC, delay=delay,
                                log_e=24.0 if delay else "pixels")


@lru_cache(None)
def horns():
    im, _ = crescent(True)
    m = im.max(axis=2)
    ys, xs = np.nonzero(m > 0.25)
    lo, hi = np.percentile(ys, 4), np.percentile(ys, 96)
    top = (xs[ys <= lo].mean(), ys[ys <= lo].mean()); bot = (xs[ys >= hi].mean(), ys[ys >= hi].mean())
    mid = (xs[np.abs(ys - CH / 2) < 30].mean(), CH / 2)
    return top, bot, mid


def crescent_D():
    """The Doppler factor of the stars seen at the middle of the arc and at its horns."""
    g = gcore.galaxy()
    rho = (g.xyz_kpc @ A.disc_basis(*A.AXIS_PRESETS["toward the observer"])) * gcore.KPC
    r_e, _ = A.scene_positions(rho, B_C, B_C, BETA_C, True, True)
    return A.doppler(r_e, BETA_C), rho


def part4(img, ov, t, a):
    if a <= 0:
        return
    a_on = 1 - window(t, T["off"] + 0.2, T["because"] - 0.2, 0.5)
    a_off = 1 - a_on
    V.paste(img, np.zeros((CH, CW, 3)), CX, CY, a)
    if a_on > 0:
        V.paste(img, crescent(True)[0], CX, CY, a * a_on)
    if a_off > 0:
        V.paste(img, crescent(False)[0], CX, CY, a * a_off)
    ov.box((CX - 1, CY - 1, CX + CW + 1, CY + CH + 1), fill=None, outline=LINE, alpha=a, radius=8, width=2)
    note = "telescope · Visible · field 86° · exposure 10²⁴" if a_on >= 0.5 else \
        "light delay off · camera re-aimed at the true position · auto exposure"
    ov.text((CX + CW - 18, CY + 16), note, 22, "Regular", (154, 163, 181), a, anchor="ra")
    ov.text((1190, 960), "← the direction it comes from", 24, "Medium", MUTED, a, anchor="lm")
    G.arrow(ov, 1700, 960, 150, VEL, a, width=3, head=18)
    ov.text((1690, 960), "its motion", 24, "Medium", VEL, a, anchor="rm")
    rows = [("speed", "99.99% of light"), ("closest approach", "50 000 ly"), ("seen at θ", "90°"),
            ("Doppler factor D", f"{1 / GAMMA_C:.4f}"), ("Sun-like star seen at", f"{5778 / GAMMA_C:.0f} K"),
            ("light-travel delay", "on" if a_on >= 0.5 else "off")]
    hl = set()
    if window(t, T["red"], T["hottest"], 0.1) > 0:
        hl.add("Sun-like star seen at")
    if window(t, T["off"], T["because"], 0.1) > 0:
        hl.add("light-travel delay")
    if t < T["red"]:
        hl |= {"speed", "closest approach"} if t > T["last"] + 1.0 else set()
    U.readouts(ov, 1190, 90, rows, a, highlight=hl, w=660, rowh=58, title="THE CRESCENT PRESET")
    top, bot, mid = horns()
    # the ends trail behind
    ta = a * a_on * window(t, T["trail"] - 0.3, T["off"] + 0.2, 0.4)
    if ta > 0:
        for (hx, hy) in (top, bot):
            G.arrow(ov, CX + hx + 10, CY + hy, -110, (150, 190, 255), ta, width=3, head=16)
        ov.text((CX + mid[0] - 40, CY + mid[1]), "the middle:\nnearest to us", 24, "SemiBold", FG, ta, anchor="rm", spacing=4)
        ov.text((1190 + 330, 560), "the ends trail behind:\ntheir light set out earlier", 30, "SemiBold", (150, 190, 255), ta, anchor="ma", spacing=6)
    la = a * a_on * ramp(t, T["brighter"], T["brighter"] + 0.5)
    if la > 0:
        for (hx, hy), dy in ((top, -50), (bot, 50)):
            ov.d.ellipse((CX + hx - 60, CY + hy - 60, CX + hx + 60, CY + hy + 60), outline=tuple(ACCENT) + (int(255 * la),), width=3)
        ov.text((1190 + 330, 560), "the horns: seen a little closer\nto the direction it comes from,\nso blueshifted a bit more,\nand brighter",
                30, "SemiBold", ACCENT, la, anchor="ma", spacing=6)


def frame(t):
    img = V.blank()
    ov = Overlay()
    a1 = window(t, T["whole"] - 0.4, T["reason"] - 0.2, 0.6)
    a2 = window(t, T["reason"] + 0.3, T["another"] - 0.2, 0.6)
    a3 = window(t, T["another"] + 0.3, T["last"] - 0.2, 0.6)
    a4 = ramp(t, T["last"] + 0.3, T["last"] + 0.9)
    part1(img, ov, t, a1)
    part2(img, ov, t, a2)
    part3(img, ov, t, a3)
    part4(img, ov, t, a4)
    cy = H - 38
    caption(ov, t, T["over"], T["ten"] - 0.2, "The entire approach is over very quickly", y=110)
    caption(ov, t, T["reason"] + 0.5, T["chasing"] - 0.1, "The reason: latency", y=cy)
    caption(ov, t, T["chasing"] + 0.3, T["recedes"] - 0.1, "Approaching, the galaxy chases its own light", y=cy)
    caption(ov, t, T["recedes"] + 0.3, T["another"] - 0.2, "Receding, the light is stretched out", y=cy)
    caption(ov, t, T["nothing"], T["m87"] - 0.1, "Nothing moves that fast: an illusion of the bunched light", y=cy)
    caption(ov, t, T["m87"] + 0.3, T["last"] - 0.2, "Seen in the jet of M87: blobs that appear to move several times faster than light", y=cy, size=34)
    caption(ov, t, T["hottest"], T["arc"] - 0.1, "Far too cool to glow: seen only with the exposure turned up 10²⁴ times", y=cy)
    caption(ov, t, T["arc"], T["bend"] - 0.1, "A thin line, bent into an arc", y=cy, color=ACCENT)
    caption(ov, t, T["off"] + 0.6, T["because"] - 0.2, "Light delay off: a straight line", y=cy)
    caption(ov, t, T["horns"], T["end"] + 1, "A crescent with glowing horns", y=cy, color=ACCENT)
    V.term_card(ov, t, T["illusion"] + 0.4, "Apparent faster-than-light motion",
                "An image that crosses the sky faster than light, although nothing moves that fast.",
                dur=T["m87"] - T["illusion"] - 0.2, y0=H - 220)
    return ov.apply(img)


if __name__ == "__main__":
    import sys
    import scene08 as me
    if sys.argv[1] == "stills":
        V.render(me, "out/s08", frames=[float(x) for x in sys.argv[2:]])
    elif sys.argv[1] == "cues":
        for k, v in T.items():
            print(f"{k:10s} {v:7.2f}")
    else:
        V.render(me, sys.argv[1])
