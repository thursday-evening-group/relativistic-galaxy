"""Silent test: the whole pass with one set of switches, the camera view beside the 3D view.

MODE (env, default latency): nothing | contraction | latency | camera (both). Doppler off throughout.
The pass is driven by the direction we see the galaxy's centre in (12 to 168 degrees from straight ahead), with an
eased pace; our clock shows the observer time that goes with each direction."""
import os
from functools import lru_cache

import numpy as np

import gcore
import gridview as G
import gvtk as V
import planview as P
from gvtk import W, H, ramp, Overlay, caption, FG, MUTED, ACCENT, VEL

A = gcore.A
MODE = os.environ.get("MODE", "latency")
AXIS = (45.0, 0.0)                     # the disc tilted 45 degrees: each switch setting looks clearly different
ETA = G.ETA
BETA = float(np.tanh(ETA))
B = 100 * gcore.KPC
CON, DL = gcore.MODES[MODE]
DUR = float(os.environ.get("DUR", "20"))
TH_A, TH_B = 14.0, 166.0
FOV = 40.0
PW, PH = 700, 760                       # the camera panel
P3W = 1060                              # the 3D panel, wider: it holds the whole path
LX, RX, PY = 60, W - 60 - 1060, 160
ZOOM3 = float(os.environ.get("ZOOM3", "2.6"))


class _N:                               # silent: gvtk.render only needs a duration
    duration, recorded, scene = DUR, False, "test"


NARR = _N()
SUBTITLES = {"nothing": "contraction off, latency off, Doppler off", "contraction": "contraction on, latency off, Doppler off",
             "latency": "contraction off, latency on, Doppler off", "camera": "contraction on, latency on, Doppler off"}


def theta_at(t):
    """Direction of the centre as seen (degrees), eased in and out over the clip, with a short hold at each end."""
    u = np.clip((t - 1.0) / (DUR - 2.0), 0, 1)
    u = u * u * (3 - 2 * u)
    return TH_A + (TH_B - TH_A) * u


def obs_time(th):
    return gcore.t_seen(th, B, BETA, DL)


@lru_cache(maxsize=4)
def cam_view(th_q):
    im, info = gcore.telescope_view(ETA, AXIS, obs_time(th_q), PW, PH, FOV, contraction=CON, delay=DL,
                                    doppler=False, log_e="pixels")
    return im


def centre_x(th):
    """x of the centre where the light now arriving set it out (the true centre when latency is off)."""
    c_e, _ = A.scene_positions(np.zeros((1, 3)), obs_time(th), B, BETA, CON, DL)
    return float(c_e[0, 0])


@lru_cache(maxsize=4)
def view3(th_q):
    """The 3D view, from below the plane of the path and behind us, held fixed: we stay put, the galaxy goes by."""
    return gcore.view3d(ETA, AXIS, MODE, obs_time(th_q), P3W, PH, az=0.0, el=-30.0, zoom=ZOOM3, ghost=0.22,
                        tx=0.0, ss=2)


def clip_seg(p, q, box):
    """Liang-Barsky: the part of segment p-q inside box (x0, y0, x1, y1), or None."""
    (x0, y0, x1, y1), (px, py), (qx, qy) = box, p, q
    dx, dy = qx - px, qy - py
    t0, t1 = 0.0, 1.0
    for pp, qq in ((-dx, px - x0), (dx, x1 - px), (-dy, py - y0), (dy, y1 - py)):
        if pp == 0:
            if qq < 0:
                return None
            continue
        r = qq / pp
        if pp < 0:
            t0 = max(t0, r)
        else:
            t1 = min(t1, r)
    if t0 > t1:
        return None
    return (px + t0 * dx, py + t0 * dy), (px + t1 * dx, py + t1 * dy)


def fmt_years(t):
    if abs(t) < 500:
        return "t = 0"
    s = "−" if t < 0 else "+"
    return f"t = {s}{abs(t) / 1e3:,.0f} thousand years".replace(",", " ")


@lru_cache(maxsize=4)
def strip3(th_q):
    """The whole path, held fixed with us: a wide strip across the top."""
    return gcore.view3d(ETA, AXIS, MODE, obs_time(th_q), SW, SH, az=0.0, el=-50.0, zoom=3.5, ghost=0.22,
                        tx=0.0, ss=2)


@lru_cache(maxsize=4)
def close3(th_q):
    """A close-up that follows the galaxy as seen: the same view direction as the strip, aimed at the galaxy."""
    orig = gcore.cam3d

    def cam_on_path(b_ly, az=0.0, el=10.0, zoom=1.0, tx=0.0):
        target = np.array([tx, 0.0, b_ly])
        R = 2.2 * max(b_ly, 40 * gcore.KPC) * zoom
        a, e = np.radians(az), np.radians(el)
        pos = target + R * np.array([np.cos(e) * np.sin(a), -np.cos(e) * np.cos(a), np.sin(e)])
        f, right, up = A.look_basis(target - pos, A.ZHAT)
        return pos, f, right, up
    gcore.cam3d = cam_on_path
    try:
        return gcore.view3d(ETA, AXIS, MODE, obs_time(th_q), CW, CH, az=0.0, el=-50.0, zoom=0.6, ghost=0.22,
                            tx=centre_x(th_q))
    finally:
        gcore.cam3d = orig


SX, SY, SW, SH = 60, 128, 1800, 380            # the strip
CY = 590                                        # the lower row
VW_, CH = 600, 440                              # the camera view (left, lower row)
CX, CW = 60 + 600 + 40, 1800 - 600 - 40         # the close-up (right, lower row)


def overlay3d(ov, geo, x1, y0, w, h, labels=True, rays=True):
    box = (x1, y0, x1 + w, y0 + h)
    cam = geo["cam"]

    def P0(q):
        px, py, ok = gcore.project3d(np.atleast_2d(np.asarray(q, float)), cam, w, h)
        return x1 + px[0], y0 + py[0], bool(ok[0])

    a_, b_ = P0([-4.0e6, 0, B]), P0([4.0e6, 0, B])
    sg = clip_seg(a_[:2], b_[:2], box)
    if sg:
        P.dashed(ov, sg[0], sg[1], (142, 151, 169), 0.8)
    E = P0([0.0, 0.0, 0.0])
    if DL and rays:
        for q in geo["rays"]:
            Q = P0(q)
            sg = clip_seg(Q[:2], E[:2], box)
            if sg:
                ov.line((sg[0][0], sg[0][1], sg[1][0], sg[1][1]), ACCENT, 0.45, 2)
    inside = lambda X: box[0] + 16 < X[0] < box[2] - 16 and box[1] + 16 < X[1] < box[3] - 16
    if inside(E):
        P.put_icon(ov, P.earth(34), E[0], E[1], 1)
        ov.text((E[0] + 24, E[1] + 24), "Earth", 24, "Medium", FG, 1, anchor="lm")
    elif labels:
        if E[0] < box[0]:
            ov.text((box[0] + 50, box[3] - 22), "← Earth", 24, "Medium", FG, 0.9, anchor="mm")
        elif E[0] > box[2]:
            ov.text((box[2] - 50, box[3] - 22), "Earth →", 24, "Medium", FG, 0.9, anchor="mm")
        else:
            ov.text((min(max(E[0], box[0] + 50), box[2] - 50), box[3] - 22), "Earth ↓", 24, "Medium", FG, 0.9, anchor="mm")
    if DL and labels:
        T_ = P0(geo["c_p"])
        if inside(T_):
            ov.text((T_[0], T_[1] - 50), "truly, now", 24, "Medium", (200, 205, 215), 0.9, anchor="mm")
        elif T_[0] > box[2]:
            ov.text((box[2] - 20, box[3] - 56), "truly, now →", 24, "Medium", (200, 205, 215), 0.9, anchor="rm")


def frame(t):
    img = V.blank()
    ov = Overlay()
    th = round(float(theta_at(t)), 2)
    ov.text((W // 2, 40), "Galaxy fly-by", 40, "SemiBold", FG, 1, anchor="mm")
    ov.text((W // 2, 80), SUBTITLES[MODE], 26, "Regular", MUTED, 1, anchor="mm")
    frame_box = lambda x, y, w, h: ov.box((x - 1, y - 1, x + w + 1, y + h + 1), fill=None, outline=(60, 66, 80), alpha=1, radius=6, width=2)
    # top: the whole path, fixed with us
    ims, gs = strip3(th)
    V.paste(img, ims, SX, SY, 1); frame_box(SX, SY, SW, SH)
    overlay3d(ov, gs, SX, SY, SW, SH)
    ov.text((SX + 16, SY + 22), "3D apparent positions view", 26, "SemiBold", FG, 1, anchor="lm")
    ov.text((SX + SW - 16, SY + 22), "our clock:  " + fmt_years(obs_time(th)), 26, "Medium", FG, 1, anchor="rm")
    # lower left: the camera view
    V.paste(img, cam_view_small(th), 60, CY, 1); frame_box(60, CY, VW_, CH)
    ov.text((60 + VW_ // 2, CY - 24), "camera image", 28, "SemiBold", FG, 1, anchor="mm")
    ov.text((76, CY + CH - 22), f"seen at {th:.0f}°  (0° head-on, 90° beside Earth)", 24, "Medium", ACCENT, 1, anchor="lm")
    # lower right: the 3D close-up, following the galaxy
    imc, gc = close3(th)
    V.paste(img, imc, CX, CY, 1); frame_box(CX, CY, CW, CH)
    overlay3d(ov, gc, CX, CY, CW, CH)
    ov.text((CX + CW // 2, CY - 24), "3D apparent positions, close-up", 28, "SemiBold", FG, 1, anchor="mm")
    return ov.apply(img)


@lru_cache(maxsize=4)
def cam_view_small(th_q):
    im, info = gcore.telescope_view(ETA, AXIS, obs_time(th_q), VW_, CH, FOV, contraction=CON, delay=DL,
                                    doppler=False, log_e="pixels")
    return im


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 2 and sys.argv[2] == "stills":
        V.render(sys.modules[__name__], sys.argv[1], frames=[float(x) for x in sys.argv[3:]])
    else:
        V.render(sys.modules[__name__], sys.argv[1])
