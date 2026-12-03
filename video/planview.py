"""The plan view: the scene seen from above. The observer (the small Earth) at the bottom, the galaxy's straight path
above it at the closest-approach distance b, and positions along the path in light-years. Lengths: 1 Mly = SCALE px."""
from functools import lru_cache

import numpy as np
from PIL import Image

import gcore
import gvtk as V
from gvtk import FG, MUTED, ACCENT, LINE, VEL

A = gcore.A
B_LY = 100 * gcore.KPC                   # 326 000 light-years
SCALE = 1000 / 1e6                       # px per light-year


class Plan:
    def __init__(self, ex=1400, ey=830, scale=SCALE):
        self.ex, self.ey, self.s = ex, ey, scale

    def xy(self, x_ly, z_ly):
        return (self.ex + x_ly * self.s, self.ey - z_ly * self.s)


@lru_cache(None)
def earth(size=56):
    icon = (A.earth_icon(80) * 255).astype(np.uint8)
    return Image.fromarray(icon, "RGBA").resize((size, size), Image.LANCZOS)


@lru_cache(None)
def galaxy_icon(size=200, squeeze=1.0, kpc_px=1e3 / gcore.KPC, gain=1.0):
    """A picture of the galaxy (face-on at rest) to the plan's scale (default 1 px = 1000 light-years), squeezed
    horizontally by `squeeze`; RGBA, alpha from brightness."""
    import gridview
    lin = gcore.galaxy_panel(0.0, "toward the observer", "nothing", size, size, kpc_px, ln_exposure=gridview.exposure())
    rgb = gcore.tone(lin * gain)
    a = np.clip(rgb.max(axis=2) * 1.6, 0, 1)
    im = Image.fromarray(np.dstack([rgb, a]).__mul__(255).astype(np.uint8), "RGBA")
    if squeeze != 1.0:
        im = im.resize((max(2, int(round(size * squeeze))), size), Image.LANCZOS)
    return im


def put_icon(ov, icon, x, y, alpha=1.0):
    if alpha <= 0.003:
        return
    if alpha < 1:
        icon = icon.copy()
        icon.putalpha(icon.getchannel("A").point(lambda v: int(v * alpha)))
    ov.layer.alpha_composite(icon, (int(round(x - icon.width / 2)), int(round(y - icon.height / 2))))


def dashed(ov, p0, p1, color, alpha, width=2, dash=14, gap=10):
    if alpha <= 0:
        return
    (x0, y0), (x1, y1) = p0, p1
    L = np.hypot(x1 - x0, y1 - y0)
    n = int(L // (dash + gap)) + 1
    for k in range(n):
        a0, a1 = k * (dash + gap) / L, min(1, (k * (dash + gap) + dash) / L)
        ov.line((x0 + (x1 - x0) * a0, y0 + (y1 - y0) * a0, x0 + (x1 - x0) * a1, y0 + (y1 - y0) * a1), color, alpha, width)


def ray(ov, p0, p1, alpha, color=ACCENT, width=4, pulse=None):
    """A light ray from p0 to p1 (arrowhead at p1); pulse in 0..1 draws a bright dot travelling along it."""
    if alpha <= 0:
        return
    (x0, y0), (x1, y1) = p0, p1
    d = np.array([x1 - x0, y1 - y0], float); L = np.linalg.norm(d); d /= L
    ov.line((x0, y0, x1 - 30 * d[0], y1 - 30 * d[1]), color, alpha, width)
    tip = np.array([x1, y1]) - 12 * d; base = tip - 22 * d; nrm = np.array([-d[1], d[0]])
    ov.d.polygon([tuple(tip), tuple(base + 10 * nrm), tuple(base - 10 * nrm)], fill=tuple(color) + (int(255 * alpha),))
    if pulse is not None and 0 <= pulse <= 1:
        px, py = x0 + (x1 - x0) * pulse, y0 + (y1 - y0) * pulse
        ov.d.ellipse((px - 9, py - 9, px + 9, py + 9), fill=(255, 220, 170, int(255 * alpha)))


def telescope(ov, x, y, angle_deg, alpha, length=70):
    """A telescope at (x, y) pointing along screen angle angle_deg (0 = right, 90 = up)."""
    if alpha <= 0:
        return
    a = np.radians(angle_deg)
    d = np.array([np.cos(a), -np.sin(a)]); n = np.array([-d[1], d[0]])
    p0 = np.array([x, y]) + 18 * d; p1 = p0 + length * d
    quad = [tuple(p0 + 9 * n), tuple(p1 + 13 * n), tuple(p1 - 13 * n), tuple(p0 - 9 * n)]
    ov.d.polygon(quad, fill=(180, 190, 210, int(255 * alpha)), outline=(90, 100, 120, int(255 * alpha)))


def clock(ov, x, y, t_years, alpha, label="our clock"):
    if alpha <= 0:
        return
    r = round(t_years / 1000) * 1000                          # in round thousands of years
    s = "0" if r == 0 else f"{'−' if r < 0 else '+'}{abs(r):,.0f}".replace(",", " ")
    ov.box((x, y, x + 420, y + 96), fill=V.PANEL, outline=LINE, alpha=alpha, radius=14)
    ov.text((x + 24, y + 26), label, 24, "Regular", MUTED, alpha, anchor="lm")
    ov.text((x + 24, y + 64), f"t = {s} years", 34, "SemiBold", FG, alpha, anchor="lm")


def dimension(ov, p_top, p_bot, label, alpha, color=MUTED):
    if alpha <= 0:
        return
    (x, y0), (_, y1) = p_top, p_bot
    ov.line((x, y0 + 8, x, y1 - 8), color, alpha, 2)
    for yy, s in ((y0, 1), (y1, -1)):
        ov.d.polygon([(x, yy), (x - 8, yy + 16 * s), (x + 8, yy + 16 * s)], fill=tuple(color) + (int(255 * alpha),))
    ov.text((x + 18, (y0 + y1) / 2), label, 26, "Medium", color, alpha, anchor="lm")


# ---------------------------------------------------------------- the Effects panel (as the Latency Method's)
EFFECTS = ["Lorentz contraction", "light-travel delay (latency)", "Doppler shift (colour and brightness)"]


def effects_panel(ov, x, y, alpha, checked=(1, 1, 1), highlight=(0, 0, 0), scale=1.0):
    """The Latency Method's Effects panel, drawn large. checked[k], highlight[k] in 0..1."""
    if alpha <= 0:
        return
    s = scale
    w, rowh = int(800 * s), int(78 * s)
    h = int(90 * s) + 3 * rowh
    ov.box((x, y, x + w, y + h), fill=V.PANEL, outline=LINE, alpha=alpha, radius=int(16 * s))
    ov.text((x + int(34 * s), y + int(44 * s)), "EFFECTS", int(24 * s), "SemiBold", MUTED, alpha, anchor="lm")
    for k, name in enumerate(EFFECTS):
        yy = y + int(90 * s) + k * rowh + rowh // 2
        hl = highlight[k]
        if hl > 0:
            ov.box((x + int(16 * s), yy - rowh // 2 + 6, x + w - int(16 * s), yy + rowh // 2 - 6), fill=(40, 34, 28),
                   outline=ACCENT, alpha=alpha * hl, radius=int(12 * s), width=3)
        bx = x + int(40 * s); bs = int(34 * s)
        c = checked[k]
        ov.box((bx, yy - bs // 2, bx + bs, yy + bs // 2), fill=None, outline=(150, 158, 175), alpha=alpha, radius=6, width=3)
        if c > 0:
            ov.box((bx, yy - bs // 2, bx + bs, yy + bs // 2), fill=ACCENT, alpha=alpha * c, radius=6)
            ov.line((bx + 0.22 * bs, yy + 0.02 * bs, bx + 0.42 * bs, yy + 0.24 * bs, bx + 0.8 * bs, yy - 0.26 * bs),
                    (20, 22, 30), alpha * c, max(3, int(5 * s)))
        ov.text((bx + bs + int(26 * s), yy), name, int(34 * s), "Medium", ACCENT if hl > 0.5 else FG, alpha, anchor="lm")
