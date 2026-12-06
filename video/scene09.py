"""Scene 9, From the ship: the Aberration Method. The galaxy held still and the ship flying past (calculating in
the galaxy's frame instead of the observer's); the aberration sketch (the sky crowding forward as the speed rises);
the Passing by preset (truly at 90 deg, seen 15.4 deg from straight ahead); Approaching beside At rest (eta = 2);
the dive through the disc, ahead, then behind; then Receding (eta = 2) beside the other two."""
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
    "In the computer simulation that we have been using up to now, all calculations are performed in the observer's "
    "frame of reference, the frame in which the observer is at rest. This seems only natural, since measurements are "
    "always carried out in the rest frame of the instrument doing the measuring.",
    "But there is actually another way to do the analysis. We can equally well carry out the calculations within the "
    "galaxy's frame of reference, provided that, at the very end, we transform our results into the observer's frame."
    " We will now switch to a new simulation, which operates along these lines.",
    "In this alternative approach, the operative physical effects are different. Instead of Lorentz contraction and "
    "latency, we work in terms of an effect known as stellar aberration. (The Doppler shift remains operative in both"
    " cases.) According to the aberration picture, starlight arriving at the moving ship is tipped toward the "
    "direction the ship is travelling, just as falling rain seems to come at you from ahead when you run. At "
    "ninety-six percent of the speed of light, aberration crowds the whole sky forward. The display shows that, in "
    "reality, the galaxy is directly beside the ship, at ninety degrees to its motion. But because of aberration, the"
    " camera sees the galaxy in front of us, just fifteen degrees from straight ahead.",
    "Now let's try another experiment. In this case we will change our direction of motion, and fly directly at the "
    "galaxy. What we find is that the galaxy shrinks to one seventh of its size, and assumes a pale blue shade.",
    "As we continue on our collision course, our ship plunges into the galaxy's interior, and we see its centre rush "
    "toward us. Looking to the rear, the sky is stretched out, dim and red. Almost everything that is visible to our "
    "sensor is crowded into the front-facing view.",
    "As a final experiment with this alternative simulation, what if we go back to Earth and fly straight away from "
    "the galaxy? Now it grows seven times larger. The old stars become invisible to our sensor, and only the ring and"
    " the spiral arms remain, glowing orange. This is the same sorting we saw before, in the fly-by, but even more "
    "extreme.",
]
NARR = V.Narration("9", PARAS)
C = NARR.cue
T = dict(
    sofar=C("In the computer simulation"), natural=C("This seems only"), another=C("But there is"),
    hold=C("We can equally"), second=C("We will now switch"),
    stars=C("In this alternative approach"), aberr=C("an effect known"), dopp=C("The Doppler shift remains"),
    tipped=C("starlight arriving at"), rain=C("just as falling"), crowds=C("At ninety-six percent"),
    beside=C("The display shows"), camera=C("But because of"),
    at=C("Now let's try another"), shrinks=C("the galaxy shrinks"), blue=C("and assumes a"),
    dive=C("As we continue"), watch=C("we see its"), back=C("Looking to the rear"), crowded=C("Almost everything that"),
    final=C("As a final experiment"), away=C("Now it grows"), old=C("The old stars"), sorting=C("the same sorting"),
    end=NARR.duration,
)
ETA = 2.0
BETA, GAMMA = float(np.tanh(ETA)), float(np.cosh(ETA))
SHIP = (235, 238, 245)


def ship(ov, x, y, size, a, direction=1):
    """A small spaceship pointing along +x (direction 1) or -x (-1)."""
    if a <= 0:
        return
    s, d = size, direction
    body = [(x + d * s, y), (x - d * 0.6 * s, y - 0.42 * s), (x - d * 0.35 * s, y), (x - d * 0.6 * s, y + 0.42 * s)]
    ov.d.polygon(body, fill=SHIP + (int(255 * a),))
    ov.d.polygon([(x - d * 0.42 * s, y - 0.16 * s), (x - d * 0.95 * s, y), (x - d * 0.42 * s, y + 0.16 * s)],
                 fill=(255, 170, 90, int(200 * a)))


# ---------------------------------------------------------------- part 1: hold the galaxy still, fly the ship
def part1(img, ov, t, a):
    if a <= 0:
        return
    yg, yp = 380, 760
    swap = ramp(t, T["hold"], T["hold"] + 1.2)
    # before: the galaxy moves right past Earth; after: the galaxy stays, the ship moves left
    prog = np.clip((t - T["sofar"]) / max(1.0, T["hold"] - T["sofar"]), 0, 1)
    gx = 300 + (W // 2 - 300) * prog              # the galaxy drifts to the centre, where it stops when held still
    icon = P.galaxy_icon(240)
    P.dashed(ov, (80, yg), (W - 80, yg), (142, 151, 169), a * (1 - swap))
    P.put_icon(ov, icon, gx, yg, a)
    if swap < 1:
        G.arrow(ov, gx + 150, yg, 110, VEL, a * (1 - swap), width=4, head=20)
        P.put_icon(ov, P.earth(60), W // 2, yp, a * (1 - swap))
        ov.text((W // 2, yp + 56), "us, still", 28, "Medium", FG, a * (1 - swap), anchor="mm")
        ov.text((gx, yg - 150), "the galaxy, moving at 96% of light", 28, "Medium", VEL, a * (1 - swap), anchor="mm")
    if swap > 0:
        ts = np.clip((t - T["hold"]) / max(1.0, T["stars"] - T["hold"]), 0, 1)
        sx = W - 200 - (W - 400) * ts
        P.dashed(ov, (80, yp), (W - 80, yp), (142, 151, 169), a * swap)
        ship(ov, sx, yp, 44, a * swap, direction=-1)
        G.arrow(ov, sx - 60, yp, -110, VEL, a * swap, width=4, head=20)
        ov.text((sx, yp + 60), "the ship, moving at 96% of light", 28, "Medium", VEL, a * swap, anchor="mm")
        ov.text((gx, yg - 150), "the galaxy, at rest", 28, "Medium", FG, a * swap, anchor="mm")
    ta = a * ramp(t, T["second"], T["second"] + 0.6)
    ov.text((W // 2, 110), "Relativistic Galaxy: Aberration Method", 46, "SemiBold", FG, ta, anchor="mm")
    ov.text((W // 2, 166), "Calculated in the galaxy's rest frame, with the aberration of light.", 30, "Regular", MUTED, ta, anchor="mm")


# ---------------------------------------------------------------- part 2: the aberration sketch
SK = (W // 2, 560, 285)


def dop_colour(D):
    x = np.clip(np.log(D) / 2.0, -1, 1)
    white = np.array([245, 240, 230.0])
    blue, red = np.array([140, 185, 255.0]), np.array([255, 130, 70.0])
    c = white + (blue - white) * x if x > 0 else white + (red - white) * (-x)
    return tuple(int(v) for v in c)


def sketch(ov, t, a):
    if a <= 0:
        return
    cx, cy, R = SK
    eta = 1.2 * ramp(t, T["tipped"] + 0.5, T["tipped"] + 2.5) + 0.8 * ramp(t, T["crowds"] - 0.4, T["crowds"] + 2.4)
    beta = np.tanh(eta)
    ov.d.ellipse((cx - R, cy - R, cx + R, cy + R), outline=(60, 66, 82, int(255 * a)), width=2)
    for k in range(24):
        th = np.radians(7.5 + 15 * k)
        cp = (np.cos(th) + beta) / (1 + beta * np.cos(th))
        thp = np.arccos(np.clip(cp, -1, 1)) * (1 if np.sin(th) >= 0 else -1)
        D = np.cosh(eta) * (1 + beta * np.cos(th))
        sx, sy = cx + R * np.cos(thp), cy - R * np.sin(thp)
        col = dop_colour(D)
        ov.line((sx, sy, cx + 0.22 * (sx - cx), cy + 0.22 * (sy - cy)), col, a * 0.55, 2)
        ov.d.ellipse((sx - 9, sy - 9, sx + 9, sy + 9), fill=col + (int(255 * a),))
    # the star truly beside us, followed from 90 deg to arccos(beta)
    thp = np.arccos(beta)
    hx, hy = cx + R * np.cos(thp), cy - R * np.sin(thp)
    ov.d.ellipse((hx - 11, hy - 11, hx + 11, hy + 11), fill=tuple(ACCENT) + (int(255 * a),))
    ha = a * ramp(t, T["beside"], T["beside"] + 0.5)
    if ha > 0:
        ov.d.ellipse((hx - 20, hy - 20, hx + 20, hy + 20), outline=tuple(ACCENT) + (int(255 * ha),), width=4)
        P.dashed(ov, (cx, cy), (cx, cy - R), MUTED, ha)
        ov.text((cx, cy - R - 30), "truly beside the ship: 90°", 28, "Medium", MUTED, ha, anchor="mm")
        ov.text((hx + 34, hy - 10), f"seen at {np.degrees(thp):.1f}°", 30, "SemiBold", ACCENT, ha, anchor="lm")
    ship(ov, cx, cy, 40, a)
    G.arrow(ov, cx + 60, cy, 140, VEL, a, width=4, head=20)
    ov.text((cx + 130, cy + 34), "its motion", 26, "Medium", VEL, a, anchor="mm")
    ov.text((W // 2, 110), "the sky as seen from the ship", 34, "SemiBold", FG, a, anchor="mm")
    ov.text((W // 2, 158), f"speed {np.tanh(eta) * 100:.0f}% of light · 24 stars, evenly spread at rest", 28, "Regular", MUTED, a, anchor="mm")


# ---------------------------------------------------------------- the Passing by preset
PW, PH, PX, PY = 1200, 800, 60, 120


@lru_cache(maxsize=3)
def passing():
    O, vh = gcore.b_state(2.0, 90.0, 60.0, -90.0, 90.0)
    im, info = gcore.ship_view(2.0, O, vh, PW, PH, 60.0, aim="motion")
    toC = -O / np.linalg.norm(O)
    cC, _ = gcore.b_aberrate(toC[None], vh, 2.0)
    f, right, up, _, _ = gcore.b_camera(vh)
    u = cC[0]; cz, cxx, cyy = u @ f, u @ right, u @ up
    rho = np.hypot(cxx, cyy); psi = np.arctan2(rho, cz)
    sc = (PW / 2) / np.radians(30.0)
    gx, gy = PW / 2 + sc * psi * cxx / rho, PH / 2 - sc * psi * cyy / rho
    return im, info, (gx, gy)


def passing_view(img, ov, t, a):
    if a <= 0:
        return
    im, info, (gx, gy) = passing()
    V.paste(img, im, PX, PY, a)
    ov.box((PX - 1, PY - 1, PX + PW + 1, PY + PH + 1), fill=None, outline=LINE, alpha=a, radius=8, width=2)
    ov.text((PX + 18, PY + 16), "camera aimed straight ahead · Visible · field 60° · auto exposure", 22, "Regular", (154, 163, 181), a, anchor="la")
    cx, cy = PX + PW / 2, PY + PH / 2
    ov.line((cx - 18, cy, cx + 18, cy), MUTED, a, 2); ov.line((cx, cy - 18, cx, cy + 18), MUTED, a, 2)
    ov.text((cx, cy + 40), "straight ahead", 24, "Medium", MUTED, a, anchor="mm")
    ca = a * ramp(t, T["camera"], T["camera"] + 0.5)
    ov.line((cx, cy, PX + gx, PY + gy), ACCENT, ca, 3)
    ov.text(((cx + PX + gx) / 2, (cy + PY + gy) / 2 + 36), f"{info['theta']:.1f}°", 32, "SemiBold", ACCENT, ca, anchor="mm")
    hl = {"truly at, galaxy frame"} if t < T["camera"] else {"seen at θ"}
    rows = [("speed", "96% of light"), ("truly at, galaxy frame", f"{info['theta_true']:.0f}°"), ("seen at θ", f"{info['theta']:.2f}°"),
            ("Doppler factor D", f"{info['D']:.3f}"), ("Sun-like star seen at", U.fmt_k(info["D"] * 5778))]
    U.readouts(ov, 1320, 140, rows, a, highlight=hl, w=540, rowh=58, title="PASSING BY, η = 2")
    ov.text((1320 + 270, 520), "the galaxy 90 kpc away (294 000 ly),\nbeside the ship in the galaxy's frame", 22, "Regular", MUTED, a, anchor="ma", spacing=4)


# ---------------------------------------------------------------- Approaching, At rest, Receding
TW, TH_ = 560, 420
TX = [60, (W - TW) // 2, W - 60 - TW]
TY = 230


@lru_cache(None)
def three(which, w=TW, h=TH_):
    th, fov = {"app": (0.0, 4.6), "rest": (0.0, 4.6), "rec": (180.0, 30.0), "app_zoom": (0.0, 4.6 / np.exp(2.0))}[which]
    eta = 0.0 if which == "rest" else 2.0
    O, vh = gcore.b_state(eta, 765.0, 77.0, -90.0, th)
    if eta == 0:
        vh = np.array([1.0, 0, 0])
    return gcore.ship_view(eta, O, vh, w, h, fov, aim="galaxy")


def three_view(img, ov, t, a):
    if a <= 0:
        return
    items = [("app", "Approaching, η = 2", T["shrinks"], "field 4.6°", "D = 7.39 · Sun-like star 42 700 K", "a seventh of the size"),
             ("rest", "At rest", T["at"], "field 4.6°", "D = 1 · Sun-like star 5 778 K", "seen from where Earth is"),
             ("rec", "Receding, η = 2", T["away"], "field 30°", "D = 0.135 · Sun-like star 782 K", "seven times larger")]
    for x, (k, title, t0, fld, dline, size) in zip(TX, items):
        al = a * ramp(t, t0, t0 + 0.6)
        if al <= 0:
            continue
        im, info = three(k)
        V.paste(img, im, x, TY, al)
        ov.box((x - 1, TY - 1, x + TW + 1, TY + TH_ + 1), fill=None, outline=ACCENT if k != "rest" else LINE, alpha=al, radius=8, width=2)
        ov.text((x + TW // 2, TY - 40), title, 32, "SemiBold", FG, al, anchor="mm")
        ov.text((x + 14, TY + 14), f"{fld} · auto exposure", 20, "Regular", (154, 163, 181), al, anchor="la")
        ov.text((x + TW // 2, TY + TH_ + 36), dline, 26, "Medium", FG, al, anchor="mm")
        ov.text((x + TW // 2, TY + TH_ + 76), size, 26, "SemiBold", ACCENT if k != "rest" else MUTED, al, anchor="mm")
        if k == "rec":
            bw, bh = TW * 4.6 / 30, TH_ * 4.6 / 30
            cxx, cyy = x + TW / 2, TY + TH_ / 2
            for p0, p1 in (((cxx - bw / 2, cyy - bh / 2), (cxx + bw / 2, cyy - bh / 2)), ((cxx + bw / 2, cyy - bh / 2), (cxx + bw / 2, cyy + bh / 2)),
                           ((cxx + bw / 2, cyy + bh / 2), (cxx - bw / 2, cyy + bh / 2)), ((cxx - bw / 2, cyy + bh / 2), (cxx - bw / 2, cyy - bh / 2))):
                P.dashed(ov, p0, p1, (200, 205, 215), al * ramp(t, T["away"] + 1.0, T["away"] + 1.6), dash=8, gap=6)
            ov.text((x + 14, TY + TH_ - 18), "dashed: the 4.6° field of the other two", 20, "Regular", (200, 205, 215), al * ramp(t, T["away"] + 1.0, T["away"] + 1.6), anchor="lm")
        if k == "app":
            za = al * ramp(t, T["blue"], T["blue"] + 0.6)
            if za > 0:
                zw, zh = 200, 150
                zi, _ = three("app_zoom", zw, zh)
                zx, zy = x + TW - zw - 12, TY + TH_ - zh - 12
                V.paste(img, zi, zx, zy, za)
                ov.box((zx - 1, zy - 1, zx + zw + 1, zy + zh + 1), fill=None, outline=(150, 190, 255), alpha=za, radius=6, width=2)
                ov.text((zx + zw // 2, zy - 16), "magnified 7.4×", 20, "Medium", (150, 190, 255), za, anchor="mm")


# ---------------------------------------------------------------- the dive
DW, DH, DX, DY = 1240, 800, 50, 110
ETA_D = 1.5
BETA_D = float(np.tanh(ETA_D))
O0, VH = gcore.b_state(ETA_D, 45.0, 32.0, -70.0, 0.0)
RATE = 10 ** 1.3                         # the preset's pace: galaxy-frame kyr per second
STOP = 3.0                               # paused 3 kpc before the centre


def dive_left(t):
    """kpc still to go to the centre, at the preset's pace from the 'dive' cue."""
    tg = RATE * max(0.0, t - T["dive"])
    return max(STOP, 45.0 - BETA_D * tg / gcore.KYR_PER_KPC)


@lru_cache(maxsize=4)
def dive_img(left_q, aim, w=DW, h=DH):
    return gcore.ship_view(ETA_D, O0 + VH * (45.0 - left_q), VH, w, h, 150.0, aim=aim)


def sup(x):
    s = f"{x:.1f}".replace("-", "−")
    return s.translate(str.maketrans("0123456789.−", "⁰¹²³⁴⁵⁶⁷⁸⁹·⁻"))


def dive_view(img, ov, t, a):
    if a <= 0:
        return
    left = round(dive_left(t), 2)
    a_back = window(t, T["back"], T["final"], 0.5)
    a_split = ramp(t, T["crowded"], T["crowded"] + 0.6)
    if a_split < 1:
        aa = a * (1 - a_split)
        im, info = dive_img(left, "motion")
        V.paste(img, im, DX, DY, aa * (1 - a_back))
        if a_back > 0:
            imb, infob = dive_img(left, "behind")
            V.paste(img, imb, DX, DY, aa * a_back)
        ov.box((DX - 1, DY - 1, DX + DW + 1, DY + DH + 1), fill=None, outline=LINE, alpha=aa, radius=8, width=2)
        lab = "looking behind" if a_back >= 0.5 else "looking ahead"
        ov.text((DX + 18, DY + 16), f"{lab} · Visible · field 150° · auto exposure", 22, "Regular", (154, 163, 181), aa, anchor="la")
    if a_split > 0:
        w2, h2 = 900, 640
        for k, (aim, title, x) in enumerate((("behind", "behind", 50), ("motion", "ahead", W - 50 - w2))):
            im2, inf2 = dive_img(STOP, aim, w2, h2)
            V.paste(img, im2, x, 190, a * a_split)
            ov.box((x - 1, 189, x + w2 + 1, 190 + h2 + 1), fill=None, outline=ACCENT if aim == "motion" else LINE, alpha=a * a_split, radius=8, width=2)
            ov.text((x + w2 // 2, 150), f"looking {title}", 32, "SemiBold", FG, a * a_split, anchor="mm")
            ov.text((x + w2 // 2, 190 + h2 + 34), f"auto exposure 10{sup(inf2['log_e'])}", 26, "Medium", MUTED, a * a_split, anchor="mm")
        ratio = 10 ** (dive_img(STOP, 'behind', w2, h2)[1]['log_e'] - dive_img(STOP, 'motion', w2, h2)[1]['log_e'])
        k = 10 ** np.floor(np.log10(ratio)); r1 = round(ratio / k) * k
        ov.text((W // 2, 920), f"behind needs about {r1:,.0f} times the exposure".replace(",", " "), 30, "SemiBold", ACCENT, a * a_split, anchor="mm")
        return
    _, ia = dive_img(left, "motion")
    rows = [("speed", f"{BETA_D * 100:.1f}% of light"), ("distance from centre", f"{left * gcore.KPC / 1e3:,.0f} 000 ly".replace(",", " ") if left * gcore.KPC >= 1e4 else f"{left * gcore.KPC:,.0f} ly".replace(",", " ")),
            ("looking", "behind" if a_back >= 0.5 else "ahead"), ("D straight ahead", f"{np.exp(ETA_D):.2f}"), ("D straight behind", f"{np.exp(-ETA_D):.3f}")]
    hl = {"distance from centre"} if t < T["back"] else {"looking", "D straight behind"}
    U.readouts(ov, 1360, 140, rows, a * (1 - a_split), highlight=hl, w=500, rowh=58, title="DIVE THROUGH THE DISC")


def frame(t):
    img = V.blank()
    ov = Overlay()
    a1 = window(t, T["sofar"] - 0.4, T["stars"] - 0.3, 0.6)
    a2 = window(t, T["stars"] + 0.2, T["beside"] + 2.2, 0.6)
    a2b = window(t, T["beside"] + 2.6, T["at"] - 0.2, 0.6)
    a3 = window(t, T["at"] + 0.1, T["dive"] - 0.2, 0.6) + ramp(t, T["final"] + 0.1, T["final"] + 0.7)
    a4 = window(t, T["dive"] + 0.1, T["final"] - 0.1, 0.6)
    part1(img, ov, t, a1)
    sketch(ov, t, a2)
    passing_view(img, ov, t, a2b)
    three_view(img, ov, t, min(1.0, a3))
    dive_view(img, ov, t, a4)
    cy = H - 38
    caption(ov, t, T["sofar"] + 0.5, T["hold"] - 0.1, "So far: every calculation in the observer's rest frame", y=cy)
    caption(ov, t, T["hold"] + 0.3, T["second"] - 0.1, "Or: calculate in the galaxy's rest frame, then transform to the observer's", y=cy, size=34)
    caption(ov, t, T["stars"] + 0.6, T["dopp"] - 0.1, "Instead of contraction and latency: stellar aberration", y=cy)
    caption(ov, t, T["dopp"], T["tipped"] - 0.1, "The Doppler shift applies in both methods", y=cy)
    caption(ov, t, T["rain"], T["crowds"] - 0.1, "like rain that seems to come from ahead when you run", y=cy)
    caption(ov, t, T["crowds"] + 0.4, T["beside"] - 0.1, "At 96% of light the whole sky crowds forward", y=cy, color=ACCENT)
    caption(ov, t, T["blue"], T["dive"] - 0.2, "a seventh of the size, and pale blue all over", y=cy)
    caption(ov, t, T["watch"], T["back"] - 0.1, "The centre rushes toward us", y=cy)
    caption(ov, t, T["back"] + 0.5, T["crowded"] - 0.1, "Behind: stretched out, dim and red", y=cy)
    caption(ov, t, T["crowded"] + 0.6, T["final"] - 0.2, "Almost everything we can see is crowded into the view ahead", y=cy, color=ACCENT)
    caption(ov, t, T["old"], T["sorting"] - 0.1, "Only the ring and the arms remain, glowing orange", y=cy)
    caption(ov, t, T["sorting"], T["end"] + 1, "The same sorting as in the fly-by, even more extreme", y=cy, color=ACCENT)
    V.term_card(ov, t, T["aberr"] + 0.3, "Aberration",
                "The change in the direction of light when it is transformed from one reference frame to another: a moving observer sees everything shifted toward the direction of travel.",
                dur=T["dopp"] - T["aberr"] - 0.4, y0=H - 220)
    return ov.apply(img)


if __name__ == "__main__":
    import sys
    import scene09 as me
    if sys.argv[1] == "stills":
        V.render(me, "out/s09", frames=[float(x) for x in sys.argv[2:]])
    elif sys.argv[1] == "cues":
        for k, v in T.items():
            print(f"{k:10s} {v:7.2f}")
    else:
        V.render(me, sys.argv[1])
