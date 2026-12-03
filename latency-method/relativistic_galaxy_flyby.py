#!/usr/bin/env python3
"""
Relativistic Galaxy: Latency Method
===================================

Calculated in the observer's rest frame, with Lorentz contraction and light delay (latency).

A galaxy of a million stars (a synthetic Andromeda) flies past an observer
at relativistic speed. Everything is computed in the observer's own rest
frame, with the emission-time (latency) method:

  * in the observer's frame the galaxy is Lorentz contracted along its motion;
  * the light reaching the observer at time t left each star at an earlier
    time, found by solving the light-cone condition |p - v Delta| = Delta;
  * the camera sees each star where it was when its light set out, with the
    colour and brightness of the star demonstration: a blackbody at T is seen
    as a blackbody at D T, with D = 1 / [gamma (1 + v_r)], and its flux is
    pi (R / r_e)^2 B(D T), r_e being the distance at which the light set out.

Units: light-years and years, so c = 1 ly/yr. The observer sits at the origin;
the galaxy's centre moves along r_c(t) = b z + v t x and is at closest approach
(distance b) at observer time t = 0.

Views: the telescope view (what the observer photographs) and a 3D view of the
apparent positions in the observer's space. Effects: contraction and light
delay can be switched off separately (the "four views"), and so can the
Doppler shift.

Running
-------
    python3 -m pip install numpy matplotlib
    python3 relativistic_galaxy_flyby.py                 # interactive
    python3 relativistic_galaxy_flyby.py --stars 1000000 # all the stars (slower)
    python3 relativistic_galaxy_flyby.py --preset "Penrose-Terrell" --save pt.png

galaxy_model.py (the synthetic Andromeda, identical to the browser demo's) must
sit next to this file.
"""

import argparse
import sys

import numpy as np

# ---------------------------------------------------------------- constants

KPC_LY = 3261.56                       # light-years per kiloparsec
T_SUN = 5778.0
T_CMB = 2.7255                         # K; the CMB is taken to be at rest with the galaxy
DEG = np.pi / 180

H = 6.62607015e-34
C = 299792458.0
K_B = 1.380649e-23
LN_2HC2 = np.log(2 * H * C**2)
LN10 = np.log(10.0)

VISIBLE = (380e-9, 750e-9)
BANDS = {"X-ray": (1e-9, 10e-9), "UV": (10e-9, 380e-9), "Visible": VISIBLE,
         "Near-IR": (750e-9, 2.5e-6), "Thermal IR": (2.5e-6, 25e-6)}


# ---------------------------------------------------------------- Planck and the camera (from the star demonstration)

def ln_planck_lambda(lam, T):
    lam = np.asarray(lam, dtype=float)
    x = H * C / (lam * K_B * T)
    big = x > 30
    ln_em1 = np.where(big, x + np.log1p(-np.exp(-np.maximum(x, 30.0))),
                      np.log(np.expm1(np.minimum(x, 30.0))))
    return LN_2HC2 - 5 * np.log(lam) - ln_em1


_N = 48
_W = np.ones(_N + 1)
_W[1:-1:2], _W[2:-1:2] = 4, 2


def sub_band_edges(lmin, lmax):
    r = (lmax / lmin) ** (1 / 3)
    return np.array([lmin, lmin * r, lmin * r * r, lmax])


def ln_band_integral(a, b, T):
    """ln of the integral of B_lambda(T) over [a, b], for an array of temperatures."""
    T = np.atleast_1d(np.asarray(T, dtype=float))
    u = np.linspace(np.log(a), np.log(b), _N + 1)
    h = u[1] - u[0]
    terms = ln_planck_lambda(np.exp(u)[None, :], T[:, None]) + u[None, :] + np.log(_W * h / 3)[None, :]
    m = terms.max(axis=1, keepdims=True)
    return m[:, 0] + np.log(np.exp(terms - m).sum(axis=1))


class ChannelTable:
    """ln of the band integral in the R, G, B channels (long, middle, short thirds), tabulated in ln T."""
    N, LNT0, LNT1 = 2048, 0.0, np.log(1e9)

    def __init__(self, band):
        self.step = (self.LNT1 - self.LNT0) / (self.N - 1)
        T = np.exp(self.LNT0 + self.step * np.arange(self.N))
        e = sub_band_edges(*band)
        self.table = np.stack([ln_band_integral(e[k], e[k + 1], T) for k in (2, 1, 0)], axis=1)

    def __call__(self, lnT):
        x = np.clip((lnT - self.LNT0) / self.step, 0, self.N - 1.001)
        i = x.astype(np.int64)
        f = (x - i)[:, None]
        return self.table[i] * (1 - f) + self.table[i + 1] * f


def srgb_encode(x):
    x = np.asarray(x, dtype=float)
    return np.where(x < 0.0031308, 12.92 * x, 1.055 * np.power(np.maximum(x, 0), 1 / 2.4) - 0.055)


# ---------------------------------------------------------------- the observer's frame

XHAT = np.array([1.0, 0.0, 0.0])
YHAT = np.array([0.0, 1.0, 0.0])
ZHAT = np.array([0.0, 0.0, 1.0])

AXIS_PRESETS = {"along the motion": (0.0, 0.0), "toward the observer": (90.0, 0.0), "across": (90.0, 90.0)}


def disc_basis(tilt_deg, turn_deg):
    """Rest-frame orientation of the galaxy: its disc axis makes angle `tilt` with the motion (x)
    and is turned by `turn` about it, 0 = toward the observer's side of the path (-z)."""
    tl, tn = tilt_deg * DEG, turn_deg * DEG
    a = np.cos(tl) * XHAT + np.sin(tl) * (np.cos(tn) * -ZHAT + np.sin(tn) * YHAT)
    ref = YHAT if abs(a @ YHAT) < 0.9 else XHAT
    e1 = ref - a * (ref @ a)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(a, e1)
    return np.stack([e1, e2, a])            # rows: images of the model's x, y, z axes


def light_delay(p, beta):
    """Delta = t - t_e for points now at p moving with velocity beta x: the causal root of
    |p - v Delta| = Delta, in the form that avoids cancellation for either sign of v.p."""
    vp = beta * p[..., 0]
    p2 = np.einsum("...i,...i->...", p, p)
    one_m_v2 = 1 - beta * beta
    s = np.sqrt(vp * vp + one_m_v2 * p2)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(vp > 0, p2 / (vp + s), (s - vp) / one_m_v2)


def scene_positions(rho, t, b, beta, contraction=True, delay=True):
    """Apparent positions (where the light set out) and true positions at observer time t.

    rho: rest-frame offsets from the centre (ly)."""
    gamma = 1 / np.sqrt(1 - beta * beta)
    off = rho.copy()
    if contraction:
        off[:, 0] /= gamma                       # manuscript Eq. (1): contraction along the motion
    p = off + np.array([beta * t, 0.0, b])
    if not delay or beta == 0:
        return p, p
    d = light_delay(p, beta)
    r_e = p.copy()
    r_e[:, 0] -= beta * d
    return r_e, p


def doppler(r_e, beta):
    gamma = 1 / np.sqrt(1 - beta * beta)
    return 1 / (gamma * (1 + beta * r_e[:, 0] / np.linalg.norm(r_e, axis=1)))


def t_of_theta(theta, b, beta):
    """Observer time at which the centre is seen at angle theta (from its velocity to the
    direction toward the observer, as in the star demonstration)."""
    return b / np.sin(theta) * (1 - np.cos(theta) / beta)


def centre_seen(t, b, beta):
    """(theta, |r_e|) for the centre at observer time t."""
    r_e, _ = scene_positions(np.zeros((1, 3)), t, b, beta)
    r = np.linalg.norm(r_e[0])
    return np.arccos(np.clip(-r_e[0, 0] / r, -1, 1)), r


def rotation_angle(theta, beta):
    c = np.cos(theta)
    return np.arccos(np.clip((c - beta) / (1 - beta * c), -1, 1)) - theta


def apparent_speed(theta, beta):
    return beta * np.sin(theta) / (1 - beta * np.cos(theta))


# ---------------------------------------------------------------- formatting

def fmt(x, sig=4):
    if x == 0 or not np.isfinite(x):
        return f"{x:g}"
    e = int(np.floor(np.log10(abs(x))))
    if -3 <= e < 6:
        s = f"{x:.{max(sig - 1 - e, 0)}f}"
        return s.rstrip("0").rstrip(".") if "." in s else s
    m = x / 10**e
    return rf"{m:.{sig - 1}f}$\times10^{{{e}}}$"


def fmt_ly(x):
    ax = abs(x)
    if ax >= 1e6:
        return f"{fmt(x / 1e6, 4)} Mly"
    if ax >= 1e3:
        return f"{fmt(x / 1e3, 4)} kly"
    return f"{fmt(x, 4)} ly"


def fmt_yr(x):
    ax = abs(x)
    s = "−" if x < 0 else ""
    if ax >= 1e6:
        return f"{s}{fmt(ax / 1e6, 4)} Myr"
    if ax >= 1e3:
        return f"{s}{fmt(ax / 1e3, 4)} kyr"
    return f"{s}{fmt(ax, 4)} yr"


# ---------------------------------------------------------------- rendering

def _blur(img, sigma):
    """Separable Gaussian blur of an (H, W, 3) image."""
    r = max(1, int(np.ceil(3 * sigma)))
    k = np.exp(-np.arange(-r, r + 1) ** 2 / (2 * sigma * sigma))
    k /= k.sum()
    out = np.zeros_like(img)
    pad = np.pad(img, ((0, 0), (r, r), (0, 0)), mode="constant")
    for i, w in enumerate(k):
        out += w * pad[:, i:i + img.shape[1]]
    pad = np.pad(out, ((r, r), (0, 0), (0, 0)), mode="constant")
    out = np.zeros_like(img)
    for i, w in enumerate(k):
        out += w * pad[i:i + img.shape[0]]
    return out


def _box(img, n):
    """Box blur of width n along both axes, by cumulative sums."""
    if n <= 1:
        return img
    out = img
    for ax in (0, 1):
        c = np.cumsum(np.pad(out, [(n // 2 + 1, n - n // 2 - 1) if a == ax else (0, 0) for a in range(3)]), axis=ax)
        hi = np.take(c, np.arange(n, n + out.shape[ax]), axis=ax)
        lo = np.take(c, np.arange(0, out.shape[ax]), axis=ax)
        out = (hi - lo) / n
    return out


def halo_layer(img):
    """Light scattered around bright regions: four coarse levels of a 2x pyramid."""
    Hh, Ww, _ = img.shape
    src = np.minimum(img, 50.0)
    total = np.zeros_like(img)
    level = src
    for k, w in zip(range(1, 6), (0, 0.16, 0.24, 0.28, 0.32)):
        h2, w2 = (level.shape[0] + 1) // 2, (level.shape[1] + 1) // 2
        pad = np.pad(level, ((0, 2 * h2 - level.shape[0]), (0, 2 * w2 - level.shape[1]), (0, 0)), mode="edge")
        level = pad.reshape(h2, 2, w2, 2, 3).mean(axis=(1, 3))
        if w:
            f = 2 ** k
            up = np.repeat(np.repeat(level, f, axis=0), f, axis=1)[:Hh, :Ww]
            total += w * _box(_box(up, f), f)
    return total


def tone_map(img, stretch, halo):
    if halo:
        img = img + 0.06 * halo_layer(img)
    img = np.minimum(img, 1e6)
    I = img.mean(axis=2, keepdims=True)
    if stretch > 0:
        with np.errstate(divide="ignore", invalid="ignore"):
            f = np.where(I > 0, np.arcsinh(stretch * I) / (np.arcsinh(stretch) * I), 0.0)
        img = img * f
    m = img.max(axis=2, keepdims=True)
    img = np.where(m > 1, img / np.maximum(m, 1e-300), img)
    return np.clip(srgb_encode(np.clip(img, 0, 1)), 0, 1)


def splat(px, py, w, Ww, Hh):
    """Add weights w (n, 3) into an (Hh, Ww, 3) image at sub-pixel positions, bilinearly."""
    img = np.zeros((Hh * Ww, 3))
    x0 = np.floor(px).astype(np.int64)
    y0 = np.floor(py).astype(np.int64)
    fx = px - x0
    fy = py - y0
    for dx, dy, f in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        xi, yi = x0 + dx, y0 + dy
        ok = (xi >= 0) & (xi < Ww) & (yi >= 0) & (yi < Hh)
        idx = yi[ok] * Ww + xi[ok]
        for c in range(3):
            img[:, c] += np.bincount(idx, weights=w[ok, c] * f[ok], minlength=Hh * Ww)
    return img.reshape(Hh, Ww, 3)


def earth_icon(n=40):
    """A small Earth for the 3D view's observer marker, drawn procedurally as an RGBA array:
    shaded ocean, a few continents, polar caps and a thin bright rim."""
    y, x = (np.mgrid[0:n, 0:n] + 0.5 - n / 2) / (n / 2 - 1.5)
    r2 = x * x + y * y
    inside = r2 <= 1
    z = np.sqrt(np.clip(1 - r2, 0, 1))
    light = np.clip(0.35 + 0.65 * (-0.45 * x - 0.35 * y + 0.82 * z), 0.25, 1.0)  # lit from upper left
    blob = lambda cx, cy, sx, sy: np.exp(-(((x - cx) / sx) ** 2 + ((y - cy) / sy) ** 2))
    land = (blob(-0.35, -0.2, 0.28, 0.42) + blob(-0.15, 0.4, 0.2, 0.3) + blob(0.4, -0.3, 0.35, 0.22)
            + blob(0.45, 0.25, 0.18, 0.25)) > 0.55
    rgb = np.where(land[..., None], [0.30, 0.62, 0.28], [0.16, 0.42, 0.85])
    rgb = np.where((np.abs(y) > 0.82)[..., None], [0.95, 0.97, 1.0], rgb)
    rgb = rgb * light[..., None]
    rim = inside & (r2 > 0.86)
    rgb = np.where(rim[..., None], 0.5 * rgb + 0.5 * np.array([0.7, 0.85, 1.0]), rgb)
    edge = np.clip((1 - np.sqrt(r2)) * (n / 2), 0, 1)                             # anti-aliased edge
    return np.dstack([np.clip(rgb, 0, 1), edge]).astype(np.float32)


EARTH_ICON = earth_icon()


def look_basis(f, up_hint):
    """Camera basis: forward f, screen right and screen up, with right x up = -f."""
    f = f / np.linalg.norm(f)
    right = np.cross(f, up_hint)
    if np.linalg.norm(right) < 1e-9:
        right = np.cross(f, XHAT if abs(f @ XHAT) < 0.9 else YHAT)
    right /= np.linalg.norm(right)
    up = np.cross(right, f)
    return f, right, up


class Galaxy:
    """The synthetic Andromeda, with a random subset of its stars for interactive speed."""

    def __init__(self, n_stars):
        from galaxy_model import build_galaxy
        xyz, lnA, lnT, parts = build_galaxy(1_000_000)
        self.parts = parts
        rng = np.random.default_rng(7)
        if n_stars < len(lnT):
            idx = np.sort(rng.choice(len(lnT), n_stars, replace=False))
            lnA = lnA[idx] + np.log(len(lnT) / n_stars)      # keep the galaxy's total light
            xyz, lnT = xyz[idx], lnT[idx]
        self.xyz_kpc = xyz
        self.lnA = lnA                                        # ln(pi R^2), arbitrary units
        self.lnT = lnT
        az = (np.arctan2(xyz[:, 1], xyz[:, 0]) / (2 * np.pi)) % 1
        R = np.hypot(xyz[:, 0], xyz[:, 1])
        from matplotlib.colors import hsv_to_rgb
        self.identity = hsv_to_rgb(np.stack([az, np.full_like(az, 0.78), 0.55 + 0.45 * np.exp(-R / 8)], 1))
        self._ref = {}

    def ln_reference(self, table, key):
        """Exposure 1: the brightest 1 kpc square of the galaxy at rest, seen face-on, in its brightest channel."""
        if key not in self._ref:
            ln = self.lnA[:, None] + table(self.lnT)
            m = ln.max()
            w = np.exp(ln - m)
            bx = np.floor(self.xyz_kpc[:, 0]).astype(np.int64) + 64
            by = np.floor(self.xyz_kpc[:, 1]).astype(np.int64) + 64
            ok = (bx >= 0) & (bx < 128) & (by >= 0) & (by < 128)
            best = max(np.bincount(by[ok] * 128 + bx[ok], weights=w[ok, c], minlength=128 * 128).max() for c in range(3))
            self._ref[key] = m + np.log(best) - 2 * np.log(KPC_LY)
        return self._ref[key]


R_BALL_KPC = 20.0


def jround(x):
    """JavaScript's Math.round, so that the ball has the web page's points exactly."""
    return int(np.floor(x + 0.5))


class Ball:
    """A test object: an opaque sphere of radius 20 kpc with a latitude-longitude grid every 15 deg, poles along y
    (perpendicular to the plane of the pass), as points along the grid lines in the observer's axes, point for point
    as the web page. Each point carries its outward normal, so that the far side can be hidden (hidden_faces).
    Identity colours: the hemisphere facing away from the observer at rest (normal along +z) is orange.
    Sun-like light; total luminosity that of the galaxy."""

    def __init__(self, galaxy):
        STEP, PER_RAD = 15 * DEG, 650
        pts, lon = [], 0.0
        while lon < 2 * np.pi - 1e-9:                         # meridians, pole to pole
            n = jround(np.pi * PER_RAD)
            lat = -np.pi / 2 + np.pi * np.arange(n + 1) / n
            pts.append(np.stack([np.cos(lat) * np.sin(lon), np.sin(lat), np.cos(lat) * np.cos(lon)], 1))
            lon += STEP
        lat = -75 * DEG
        while lat < 76 * DEG:                                 # parallels
            n = max(8, jround(2 * np.pi * np.cos(lat) * PER_RAD))
            lo = 2 * np.pi * np.arange(n) / n
            pts.append(np.stack([np.cos(lat) * np.sin(lo), np.full(n, np.sin(lat)), np.cos(lat) * np.cos(lo)], 1))
            lat += STEP
        q = np.concatenate(pts)
        self.normal = q
        self.xyz_kpc = R_BALL_KPC * q
        n = len(q)
        self.lnT = np.full(n, np.log(T_SUN))
        self.lnA = np.full(n, -np.log(n) - 4 * np.log(T_SUN) + 4 * np.log(5000.0) + np.log(1e6))
        self.identity = np.where(q[:, 2:3] > 0, [1.0, 0.55, 0.14], [0.78, 0.82, 0.9])
        self.galaxy = galaxy

    def ln_reference(self, table, key):
        return self.galaxy.ln_reference(table, key)          # exposures in the galaxy's units


def hidden_faces(normal, r_e, beta, contraction, delay):
    """The ball's far side: a point is seen when its outward normal n (rest frame) faces the light that reaches us,
    as that light runs in the ball's own frame, n . k' > 0, k' the direction to us after aberration. Up to a positive
    factor n . k' = G n_x (k_x - beta) + n_y k_y + n_z k_z, with G = gamma and beta the speed when contraction and
    light delay are on; with either off it is the matching construction (G = 1: no contraction; beta = 0: no delay)."""
    G = np.cosh(np.arctanh(beta)) if contraction else 1.0
    omb = (1 - beta) if delay else 1.0
    k = -r_e / np.linalg.norm(r_e, axis=1)[:, None]
    kperp2 = k[:, 1] ** 2 + k[:, 2] ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        kxmb = np.where(k[:, 0] > 0, omb - kperp2 / (1 + k[:, 0]), k[:, 0] - (1 - omb))
    return G * normal[:, 0] * kxmb + normal[:, 1] * k[:, 1] + normal[:, 2] * k[:, 2] <= 0


# ---------------------------------------------------------------- the demo

DEFAULTS = {
    "eta": 0.0, "logb": np.log10(100 * KPC_LY), "tilt": 90.0, "turn": 0.0,
    "logfov": np.log10(30.0), "logE": 0.0, "logS": np.log10(25.0), "pass_s": 20.0,
}
EFFECTS = ["Lorentz contraction", "light-travel delay (latency)", "Doppler shift (colour and brightness)"]
VIEW_NAMES = {(True, True): "camera", (True, False): "contraction only", (False, True): "latency only (the Rømer view)",
              (False, False): "nothing (neither contraction nor latency)"}
# --mode: the switches by name; the earlier names (ruler, romer, newtonian) are still accepted
MODE_FLAGS = {"camera": (True, True), "contraction": (True, False), "latency": (False, True), "nothing": (False, False),
              "ruler": (True, False), "romer": (False, True), "newtonian": (False, False)}
THETA_START, THETA_END = 5.0, 150.0
THETA_TICKS = [5, 10, 15, 20, 30, 40, 60, 90, 120, 150]


def _theta0(eta):
    return float(np.degrees(np.arccos(np.tanh(eta / 2))))


PRESETS = {
    "At rest": {"eta": 0.0, "axis": "toward the observer", "logfov": np.log10(30.0)},
    "Fly-by": {"eta": 2.0, "axis": "toward the observer", "theta": THETA_START, "play": True, "auto": True},
    "Penrose-Terrell": {"eta": 2.0, "axis": "along the motion", "theta": 90.0, "doppler": False, "fit": True},
    "Faster than light": {"eta": 2.0, "axis": "toward the observer", "time": 0.0, "fit": True, "logE": -2.0},
    "Most rotation": {"eta": 2.0, "axis": "along the motion", "theta": _theta0(2.0), "fit": True},
    "Head-on": {"eta": 2.0, "axis": "toward the observer", "logb": np.log10(KPC_LY), "theta": 20.0, "view": "3D"},
    "Crescent": {"eta": 5.0, "axis": "toward the observer", "logb": np.log10(50e3), "theta": 90.0, "logE": 24.0, "fit": True},
    # through the disc: closest approach 1 kly, the path 32 deg from the disc axis, starting when the centre is 45 kpc away
    # in the galaxy's frame (t = -45 kpc / (gamma v)), looking ahead with a 150 deg field, as the Aberration Method's dive
    "Gridded ball": {"object": "ball", "eta": 2.0, "theta": 90.0, "doppler": False, "colour": "identity", "fit": True},
    "Fly-through": {"eta": 1.5, "tilt": 32.0, "turn": 0.0, "logb": 3.0, "time": -45 * KPC_LY / np.sinh(1.5),
                    "point": "ahead", "logfov": np.log10(150.0), "logE": -1.0, "pass_s": 180.0, "play": True},
}
POINTINGS = ["track the galaxy", "fixed (closest approach)", "ahead", "behind"]
B_SPAN = 40 * KPC_LY      # the timeline spans at least what a pass at this distance would, so a close pass fits in it
SOFT_LY = 0.03 * KPC_LY   # star softening, as the Aberration Method (30 pc)


class FlyBy:
    W, H = 840, 560

    def __init__(self, n_stars):
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Slider, Button, RadioButtons, CheckButtons
        self.plt = plt
        print("building the galaxy (a few seconds)...", flush=True)
        self.galaxy = Galaxy(n_stars)
        self.ball = Ball(self.galaxy)
        self.g = self.galaxy                                  # the object shown
        self.vis = None                                       # its points not hidden (the ball's near side), or None
        self.tables = {}
        self.state = {"theta": 90.0, "playing": False, "cam_az": 0.0, "cam_el": 10.0, "cam_zoom": 1.0}
        self.busy = False

        fig = plt.figure(figsize=(16, 9.8))
        self.fig = fig
        try:
            fig.canvas.manager.set_window_title("Relativistic Galaxy: Latency Method")
        except Exception:
            pass
        S, B = {}, {}
        self.S, self.B = S, B

        # ---------------- left column ----------------
        x0, w = 0.022, 0.112
        y = [0.975]

        def header(text, xx=x0):
            fig.text(xx - 0.01, y[0], text, fontsize=11.5, fontweight="bold", va="top")
            y[0] -= 0.03

        def slider(name, label, lo, hi, xx=x0, ww=w):
            fig.text(xx, y[0], label, fontsize=9.3, va="top")
            ax = fig.add_axes([xx, y[0] - 0.034, ww, 0.016])
            s = Slider(ax, "", lo, hi, valinit=DEFAULTS[name])
            s.valtext.set_fontsize(9)
            s.valtext.set_x(1.05)
            S[name] = s
            y[0] -= 0.052

        def radio(labels, active, height, xx=x0, ww=0.17):
            ax = fig.add_axes([xx - 0.008, y[0] - height, ww, height])
            ax.set_frame_on(False)
            r = RadioButtons(ax, labels, active=active)
            for t in r.labels:
                t.set_fontsize(9)
            y[0] -= height + 0.008
            return r

        def checks(labels, states, height, xx=x0, ww=0.17):
            ax = fig.add_axes([xx - 0.008, y[0] - height, ww, height])
            ax.set_frame_on(False)
            c = CheckButtons(ax, labels, states)
            for t in c.labels:
                t.set_fontsize(9)
            y[0] -= height + 0.008
            return c

        header("Motion")
        slider("eta", r"rapidity $\eta$", 0.0, 5.0)
        slider("logb", "closest approach b", np.log10(1e3), np.log10(3e7))
        header("Object")
        self.r_object = radio(["galaxy", "gridded ball"], 0, 0.045)
        fig.text(x0, y[0], "galaxy orientation", fontsize=9.3, va="top"); y[0] -= 0.012
        self.r_axis = radio(list(AXIS_PRESETS) + ["custom"], 1, 0.075)
        slider("tilt", "disc axis tilt from the motion (deg)", 0.0, 180.0)
        slider("turn", "disc axis turn about the motion (deg)", -180.0, 180.0)
        header("Effects")
        self.c_fx = checks(EFFECTS, [True, True, True], 0.065)
        fig.text(x0, y[0], "colour by", fontsize=9.3, va="top"); y[0] -= 0.012
        self.r_colour = radio(["light", "identity (azimuth in the disc)"], 0, 0.045)
        header("View")
        self.r_view = radio(["telescope", "3D (apparent positions)"], 0, 0.045)
        self.r_point = radio(["track the galaxy", "fixed (closest approach)", "ahead", "behind"], 0, 0.085)
        axb = fig.add_axes([x0 + 0.122, y[0] - 0.013, 0.035, 0.018]); B["fit"] = Button(axb, "Fit"); B["fit"].label.set_fontsize(8.5)
        slider("logfov", "telescope field of view", np.log10(0.5), np.log10(240.0))
        self.c_layers = checks(["3D: true positions now", "3D: light rays", "3D: path"], [False, True, True], 0.065)

        # ---------------- right column ----------------
        xr = 0.825
        y[0] = 0.975
        header("Detector band", xr)
        self.r_band = radio(list(BANDS), 2, 0.09, xr, 0.16)
        slider("logE", r"$\log_{10}$ exposure", -10.0, 30.0, xr, 0.12)
        slider("logS", "brightness stretch (0 = linear)", 0.0, 3.0, xr, 0.12)
        self.c_halo = checks(["halo", "auto exposure"], [False, False], 0.045, xr, 0.16)
        header("Readouts", xr)
        self.ax_info = fig.add_axes([xr - 0.01, y[0] - 0.4, 0.17, 0.4])
        self.ax_info.axis("off")
        self.info_rows = ["speed v", "γ", "contraction 1/γ", "time t", "seen at θ", "truly at", "look-back time",
                          "closest approach b", "light set out at", "distance now", "Doppler factor D",
                          "Sun-like star seen at", "CMB, hottest direction", "CMB behind the centre",
                          "surface brightness", "apparent rotation", "apparent speed", "3D depth stretch"]
        self.info_vals = []
        for i, lab in enumerate(self.info_rows):
            yy = 1 - i / (len(self.info_rows) - 1)
            self.ax_info.text(0.0, yy, lab, fontsize=8.6, va="center", color="#444")
            self.info_vals.append(self.ax_info.text(1.0, yy, "", fontsize=8.6, va="center", ha="right"))
        y[0] -= 0.43
        header("Try", xr)
        names = list(PRESETS)
        for i, name in enumerate(names):
            r_, c_ = divmod(i, 2)
            ax = fig.add_axes([xr - 0.008 + c_ * 0.083, y[0] - 0.03 - r_ * 0.037, 0.079, 0.03])
            B["preset:" + name] = Button(ax, name)
            B["preset:" + name].label.set_fontsize(8.3)
        r_, c_ = divmod(len(names), 2)                     # Reset: after the presets, styled apart from them
        ax = fig.add_axes([xr - 0.008 + c_ * 0.083, y[0] - 0.03 - r_ * 0.037, 0.079, 0.03])
        B["reset"] = Button(ax, "Reset", color="white", hovercolor="0.92")
        B["reset"].label.set_fontsize(8.3)
        B["reset"].label.set_fontweight("bold")

        # ---------------- view ----------------
        vx, vw = 0.205, 0.6
        vh = vw * (16 / 9.8) * self.H / self.W
        self.ax_view = fig.add_axes([vx, 0.965 - vh, vw, vh])
        self.ax_view.set_xticks([]); self.ax_view.set_yticks([])
        self.image = self.ax_view.imshow(np.zeros((self.H, self.W, 3)), interpolation="bilinear")
        self.ax_view.set_xlim(-0.5, self.W - 0.5); self.ax_view.set_ylim(self.H - 0.5, -0.5)
        self.tag = self.ax_view.text(10, 18, "", color="#9aa3b5", fontsize=8.5, family="monospace")
        self.overlays = []

        # ---------------- timeline ----------------
        ty = 0.965 - vh - 0.06
        self.ax_theta = fig.add_axes([vx, ty + 0.032, vw, 0.001])
        self.ax_tl = fig.add_axes([vx, ty, vw, 0.022])
        self.s_t = Slider(self.ax_tl, "", -1.0, 1.0, valinit=0.0, color="#b0560c")
        self.s_t.valtext.set_visible(False)
        self.ax_time = fig.add_axes([vx, ty - 0.004, vw, 0.001])
        for a in (self.ax_theta, self.ax_time):
            a.set_yticks([])
            for sp in ("left", "right", "top"):
                a.spines[sp].set_visible(False)
        self.ax_theta.xaxis.set_ticks_position("top")
        self.ax_theta.spines["bottom"].set_visible(False)
        self.tl_marks = []
        by = ty - 0.075
        for i, (key, label) in enumerate([("play", "Play"), ("start", "Start"), ("closest", "Truly closest (t = 0)"),
                                          ("colours", "Rest-frame colours (θ₀)"), ("abeam", "Seen abeam (90°)")]):
            widths = [0.05, 0.05, 0.11, 0.12, 0.1]
            xx = vx + sum(widths[:i]) + 0.006 * i
            ax = fig.add_axes([xx, by, widths[i], 0.03])
            B[key] = Button(ax, label); B[key].label.set_fontsize(9)
        y[0] = by + 0.022
        S["pass_s"] = None
        fig.text(vx + 0.47, by + 0.024, "one pass takes", fontsize=8.5, va="center")
        axp = fig.add_axes([vx + 0.47, by + 0.0, 0.085, 0.014])
        S["pass_s"] = Slider(axp, "", 5.0, 300.0, valinit=DEFAULTS["pass_s"])
        S["pass_s"].valtext.set_fontsize(9)
        fig.text(vx, by - 0.022, "Timeline: upper scale, the angle at which the centre is seen; lower scale, the observer's time (t = 0 at closest approach).\n"
                 "Marks: blue, truly at closest approach; green, rest-frame colours (θ₀); red, seen abeam.", fontsize=8.3, color="#555", va="top")
        self.note = fig.text(vx, by - 0.062, "", fontsize=8.5, color="#a0451a", va="top")

        # ---------------- wiring ----------------
        for k, s in S.items():
            if k == "pass_s":
                continue
            s.on_changed(lambda _v, k=k: self.on_slider(k))
        self.s_t.on_changed(lambda _v: self.on_time())
        S["pass_s"].on_changed(lambda _v: None)
        self.r_axis.on_clicked(self.on_axis)
        self.r_object.on_clicked(lambda _l: self.on_object())
        for wdg in (self.r_colour, self.r_view, self.r_point, self.r_band):
            wdg.on_clicked(lambda _l: self.update())
        for wdg in (self.c_fx, self.c_layers, self.c_halo):
            wdg.on_clicked(lambda _l: self.update())
        B["fit"].on_clicked(lambda _e: (self.fit_fov(), self.update()))
        B["play"].on_clicked(lambda _e: self.toggle_play())
        B["start"].on_clicked(lambda _e: self.jump(time=self.t_range()[0]))
        B["closest"].on_clicked(lambda _e: self.jump(time=0.0))
        B["colours"].on_clicked(lambda _e: self.jump(theta=_theta0(S["eta"].val)))
        B["abeam"].on_clicked(lambda _e: self.jump(theta=90.0))
        for name in PRESETS:
            B["preset:" + name].on_clicked(lambda _e, n=name: self.apply(PRESETS[n]))
        B["reset"].on_clicked(lambda _e: self.reset())
        fig.canvas.mpl_connect("button_press_event", self.on_press)
        fig.canvas.mpl_connect("motion_notify_event", self.on_drag)
        fig.canvas.mpl_connect("button_release_event", self.on_release)
        fig.canvas.mpl_connect("scroll_event", self.on_scroll)
        self.drag = None
        self.auto_E = None
        self.timer = fig.canvas.new_timer(interval=40)
        self.timer.add_callback(self.tick)
        self.last_tick = None
        fig._flyby = self                         # keep the widgets alive

        self.rescale_timeline()
        self.update()

    # ---------------- state ----------------
    def beta(self):
        return float(np.tanh(self.S["eta"].val))

    def b(self):
        return float(10 ** self.S["logb"].val)

    def moving(self):
        return self.beta() > 1e-4

    def flags(self):
        """(contraction, light delay) from the Effects switches."""
        s = self.c_fx.get_status()
        return s[0], s[1]

    def doppler_on(self):
        return self.c_fx.get_status()[2]

    def set_effects(self, contraction=True, delay=True, doppler=True):
        for i, on in enumerate((contraction, delay, doppler)):
            if self.c_fx.get_status()[i] != on:
                self.c_fx.set_active(i)

    def table(self):
        name = self.r_band.value_selected
        if name not in self.tables:
            self.tables[name] = ChannelTable(BANDS[name])
        return self.tables[name]

    def t_range(self):
        beta, b = self.beta(), max(self.b(), B_SPAN)
        return t_of_theta(THETA_START * DEG, b, beta), t_of_theta(THETA_END * DEG, b, beta)

    def rescale_timeline(self):
        """Set the timeline's range for the current speed and distance, keeping the angle seen."""
        self.busy = True
        if self.moving():
            lo, hi = self.t_range()
            t = float(np.clip(t_of_theta(self.state["theta"] * DEG, self.b(), self.beta()), lo, hi))
        else:
            lo, hi, t = -1.0, 1.0, 0.0
            self.state["theta"] = 90.0           # at rest the galaxy is shown at closest approach, seen abeam
        self.s_t.valmin, self.s_t.valmax = lo, hi
        self.ax_tl.set_xlim(lo, hi)
        self.s_t.set_val(t)
        for a in (self.ax_theta, self.ax_time):
            a.set_xlim(lo, hi)
        for m in self.tl_marks:
            m.remove()
        self.tl_marks = []
        if self.moving():
            beta, b = self.beta(), self.b()
            span = hi - lo
            xs = [t_of_theta(th * DEG, b, beta) for th in THETA_TICKS]
            labels, last = [], -np.inf        # on a close pass the marks crowd together: label only those with room
            for x, th in zip(xs, THETA_TICKS):
                if x - last > 0.035 * span:
                    labels.append(f"{th}°"); last = x
                else:
                    labels.append("")
            self.ax_theta.set_xticks(xs)
            self.ax_theta.set_xticklabels(labels, fontsize=8)
            step = 10 ** np.floor(np.log10(span / 4))
            step *= 2 if span / step > 12 else 1
            ticks = np.arange(np.ceil(lo / step) * step, hi + 1e-9, step)
            self.ax_time.set_xticks(ticks)
            self.ax_time.set_xticklabels([fmt_yr(x) for x in ticks], fontsize=8)
            self.tl_marks = [self.ax_tl.axvline(x, color=c, lw=1.5, alpha=0.7) for x, c in
                             ((0.0, "#3466c2"), (t_of_theta(np.arccos(np.tanh(self.S["eta"].val / 2)), b, beta), "#3f9a43"),
                              (b, "#d0453a"))]
        else:
            self.ax_theta.set_xticks([]); self.ax_time.set_xticks([])
        self.busy = False

    # ---------------- events ----------------
    def on_slider(self, k):
        if self.busy:
            return
        if k in ("eta", "logb"):
            self.rescale_timeline()
        if k in ("tilt", "turn"):
            self.busy = True
            self.r_axis.set_active(3)
            self.busy = False
        self.update()

    def on_object(self):
        if self.busy:
            return
        self.g = self.ball if self.r_object.value_selected == "gridded ball" else self.galaxy
        self.r_colour.labels[1].set_text("identity (far side orange)" if self.g is self.ball else "identity (azimuth in the disc)")
        self.update()

    def on_axis(self, label):
        if self.busy or label == "custom":
            return
        tilt, turn = AXIS_PRESETS[label]
        self.busy = True
        self.S["tilt"].set_val(tilt); self.S["turn"].set_val(turn)
        self.busy = False
        self.update()

    def on_time(self):
        if self.busy:
            return
        if self.moving():
            self.state["theta"] = float(np.degrees(centre_seen(self.s_t.val, self.b(), self.beta())[0]))
        self.update()

    def jump(self, theta=None, time=None):
        if not self.moving():
            return
        t = time if time is not None else t_of_theta(theta * DEG, self.b(), self.beta())
        lo, hi = self.t_range()
        self.s_t.set_val(float(np.clip(t, lo, hi)))

    def toggle_play(self, on=None):
        self.state["playing"] = (not self.state["playing"]) if on is None else on
        self.B["play"].label.set_text("Pause" if self.state["playing"] else "Play")
        if self.state["playing"]:
            if self.s_t.val >= self.s_t.valmax - 1e-9 * abs(self.s_t.valmax):
                self.jump(time=self.t_range()[0])
            self.last_tick = None
            self.timer.start()
        else:
            self.timer.stop()
        self.fig.canvas.draw_idle()

    def tick(self):
        import time
        now = time.time()
        dt = 0.0 if self.last_tick is None else min(now - self.last_tick, 0.5)
        self.last_tick = now
        lo, hi = self.s_t.valmin, self.s_t.valmax
        t = self.s_t.val + dt * (hi - lo) / self.S["pass_s"].val
        if t >= hi:
            t = hi
            self.toggle_play(False)
        self.s_t.set_val(t)

    def on_press(self, e):
        if e.inaxes is self.ax_view and self.r_view.value_selected.startswith("3D"):
            self.drag = (e.x, e.y, self.state["cam_az"], self.state["cam_el"])

    def on_drag(self, e):
        if self.drag is None or e.x is None:
            return
        x, y, az, el = self.drag
        self.state["cam_az"] = az - (e.x - x) * 0.4
        self.state["cam_el"] = float(np.clip(el - (e.y - y) * 0.4, -89, 89))
        self.update()

    def on_release(self, _e):
        self.drag = None

    def on_scroll(self, e):
        if e.inaxes is not self.ax_view:
            return
        if self.r_view.value_selected.startswith("3D"):
            self.state["cam_zoom"] *= 1.15 ** (-e.step)
            self.update()
        else:
            s = self.S["logfov"]
            s.set_val(float(np.clip(s.val - 0.05 * e.step, s.valmin, s.valmax)))

    def reset(self):
        """Back to the start-up state: every slider, switch and view setting, not only the preset ones."""
        self.toggle_play(False)
        self.busy = True
        for k, v in DEFAULTS.items():
            self.S[k].set_val(v)
        self.r_axis.set_active(list(AXIS_PRESETS).index("toward the observer"))
        for r in (self.r_object, self.r_colour, self.r_view, self.r_point):
            r.set_active(0)
        self.r_band.set_active(list(BANDS).index("Visible"))
        for cb, states in ((self.c_fx, (True, True, True)), (self.c_halo, (False, False)),
                           (self.c_layers, (False, True, True))):
            for i, on in enumerate(states):
                if cb.get_status()[i] != on:
                    cb.set_active(i)
        self.state.update(theta=90.0, cam_az=0.0, cam_el=10.0, cam_zoom=1.0)
        self.busy = False
        self.on_object()
        self.rescale_timeline()
        self.update()

    def apply(self, p):
        self.toggle_play(False)
        self.busy = True
        for k in ("eta", "logb", "logfov", "logE", "logS"):
            self.S[k].set_val(p.get(k, DEFAULTS[k]))
        if "pass_s" in p:                    # the pace stays unless the preset names it
            self.S["pass_s"].set_val(p["pass_s"])
        if "tilt" in p:
            self.S["tilt"].set_val(p["tilt"]); self.S["turn"].set_val(p.get("turn", 0.0))
            self.r_axis.set_active(len(AXIS_PRESETS))          # custom
        else:
            axis = p.get("axis", "toward the observer")
            tilt, turn = AXIS_PRESETS[axis]
            self.S["tilt"].set_val(tilt); self.S["turn"].set_val(turn)
            self.r_axis.set_active(list(AXIS_PRESETS).index(axis))
        self.set_effects(True, True, p.get("doppler", True))
        if self.c_halo.get_status()[1] != p.get("auto", False):
            self.c_halo.set_active(1)
        self.r_view.set_active(1 if p.get("view") == "3D" else 0)
        self.r_point.set_active(POINTINGS.index(p.get("point", "track the galaxy")))
        self.r_object.set_active(1 if p.get("object") == "ball" else 0)
        if "colour" in p:
            self.r_colour.set_active(1 if p["colour"] == "identity" else 0)
        self.state.update(cam_az=0.0, cam_el=10.0, cam_zoom=1.0)
        if self.moving():
            self.state["theta"] = p.get("theta", 90.0)
            if "time" in p:
                self.state["theta"] = float(np.degrees(centre_seen(p["time"], self.b(), self.beta())[0]))
        self.busy = False
        self.on_object()
        self.rescale_timeline()
        if self.moving() and "time" in p:
            self.jump(time=p["time"])
        if p.get("fit"):
            self.fit_fov()
        self.update()
        if p.get("play"):
            self.toggle_play(True)

    # ---------------- computing a frame ----------------
    def frame(self):
        beta, b = self.beta(), self.b()
        t = self.s_t.val if self.moving() else 0.0
        contraction, delay = self.flags()
        basis = np.eye(3) if self.g is self.ball else disc_basis(self.S["tilt"].val, self.S["turn"].val)
        rho = (self.g.xyz_kpc @ basis) * KPC_LY
        r_e, p = scene_positions(rho, t, b, beta, contraction, delay)
        self.vis = ~hidden_faces(self.ball.normal, r_e, beta, contraction, delay) if self.g is self.ball else None
        dist = np.linalg.norm(r_e, axis=1)
        D = doppler(r_e, beta) if beta > 0 else np.ones(len(dist))
        return beta, b, t, r_e, p, dist, D

    def fluxes(self, dist, D):
        """ln of each star's flux in the three channels, relative to the exposure reference."""
        tab = self.table()
        dop = self.doppler_on()
        lnF = self.g.lnA[:, None] - np.log(dist ** 2 + SOFT_LY ** 2)[:, None] + tab(self.g.lnT + (np.log(D) if dop else 0.0))
        if self.vis is not None:
            lnF[~self.vis] = -np.inf                          # the ball's far side
        name = self.r_band.value_selected
        return lnF - self.g.ln_reference(tab, name)

    def aim(self, r_e_c):
        sel = self.r_point.value_selected
        if sel.startswith("track"):
            return r_e_c / np.linalg.norm(r_e_c)
        if sel == "ahead":                 # along our motion relative to the galaxy: toward where it comes from
            return -XHAT.copy()
        if sel == "behind":
            return XHAT.copy()
        return ZHAT.copy()

    def fit_fov(self):
        beta, b, t, r_e, p, dist, D = self.frame()
        c_e = scene_positions(np.zeros((1, 3)), t, b, beta, *self.flags())[0][0]
        f = self.aim(c_e)
        u = r_e / dist[:, None]
        if self.vis is not None:
            # the ball: whole, in both directions of the view
            _, right, up = look_basis(f, -YHAT)
            u = u[self.vis]
            cz, cx, cy = u @ f, u @ right, u @ up
            rho = np.hypot(cx, cy)
            psi = np.degrees(np.arctan2(rho, cz))
            ok = rho > 0
            ext = psi[ok] * np.maximum(np.abs(cx[ok]), np.abs(cy[ok]) * self.W / self.H) / rho[ok]
            fov = float(np.clip(2.3 * ext.max(), 0.5, 240.0))
        else:
            ang = np.degrees(np.arccos(np.clip(u @ f, -1, 1)))
            fov = float(np.clip(2.3 * np.percentile(ang, 98), 0.5, 240.0))
        self.busy = True
        self.S["logfov"].set_val(np.log10(fov))
        self.busy = False

    def render_telescope(self, beta, b, t, r_e, dist, D, lnF, c_e):
        Ww, Hh = self.W, self.H
        f, right, up = look_basis(self.aim(c_e), -YHAT)
        u = r_e / dist[:, None]
        cz, cx, cy = u @ f, u @ right, u @ up
        rho = np.hypot(cx, cy)
        psi = np.arctan2(rho, cz)
        half = 0.5 * 10 ** self.S["logfov"].val * DEG
        scale = (Ww / 2) / half
        with np.errstate(invalid="ignore", divide="ignore"):
            px = Ww / 2 + scale * psi * np.where(rho > 0, cx / rho, 0)
            py = Hh / 2 - scale * psi * np.where(rho > 0, cy / rho, 0)
        pix = 2 * half / Ww
        sinc = np.where(psi > 1e-4, np.sin(psi) / np.maximum(psi, 1e-12), 1.0)
        lnw = lnF + self.S["logE"].val * LN10 - 2 * np.log(pix) - np.log(np.maximum(sinc, 1e-3))[:, None]
        inview = (px > -2) & (px < Ww + 1) & (py > -2) & (py < Hh + 1)
        if self.c_halo.get_status()[1] and inview.any():      # auto exposure: brightest stars' level
            top = np.percentile(lnw[inview].max(axis=1), 99.9)
            lnw = lnw - top + np.log(1.5)
            self.auto_E = (self.S["logE"].val * LN10 - top + np.log(1.5)) / LN10
        else:
            self.auto_E = None
        on = inview & (lnw.max(axis=1) > -25)                  # drop stars too faint to show, after exposure
        w = np.exp(np.minimum(lnw[on], 60.0))
        if self.r_colour.value_selected.startswith("identity"):
            w = w.mean(axis=1, keepdims=True) * self.g.identity[on]
        img = splat(px[on], py[on], w, Ww, Hh)
        img = _blur(img, 0.7)
        return tone_map(img, 10 ** self.S["logS"].val if self.S["logS"].val > 0.001 else 0.0, self.c_halo.get_status()[0])

    def cam3d(self, c_e):
        """3D camera, fixed in the observer's frame: aimed midway between the observer and the point
        of closest approach, so the observer stays put while the galaxy's image flies through."""
        b = self.b()
        target = np.array([0.0, 0.0, 0.5 * b])
        R = 2.2 * max(b, 40 * KPC_LY) * self.state["cam_zoom"]
        az, el = self.state["cam_az"] * DEG, self.state["cam_el"] * DEG
        pos = target + R * np.array([np.cos(el) * np.sin(az), -np.cos(el) * np.cos(az), np.sin(el)])
        f, right, up = look_basis(target - pos, ZHAT)
        return pos, f, right, up

    def project3d(self, pts, cam):
        pos, f, right, up = cam
        d = pts - pos
        z = d @ f
        k = (self.W / 2) / np.tan(32 * DEG)
        with np.errstate(divide="ignore", invalid="ignore"):
            px = self.W / 2 + k * (d @ right) / z
            py = self.H / 2 - k * (d @ up) / z
        return px, py, z > 1e-6 * np.linalg.norm(pos)

    def render_3d(self, r_e, p, lnF, c_e):
        cam = self.cam3d(c_e)
        vis = np.ones(len(r_e), bool) if self.vis is None else self.vis
        if self.r_colour.value_selected.startswith("identity"):
            col = self.g.identity
        else:
            col = np.zeros_like(lnF)
            col[vis] = np.exp(lnF[vis] - lnF[vis].max(axis=1, keepdims=True))
        lum = np.exp(self.g.lnA - self.g.lnA.max())
        lum = 0.25 + 0.75 * lum / (lum + np.median(lum))
        w = col * lum[:, None]
        px, py, ok = self.project3d(r_e, cam)
        ok = ok & vis
        img = splat(px[ok], py[ok], w[ok], self.W, self.H)
        if self.c_layers.get_status()[0]:
            gx, gy, gok = self.project3d(p, cam)
            img += 0.35 * splat(gx[gok], gy[gok], np.full((gok.sum(), 3), 0.6) * lum[gok, None], self.W, self.H)
        img = _blur(img, 0.6)
        nz = img.max(axis=2)
        scale = np.percentile(nz[nz > 0], 99.7) if np.any(nz > 0) else 1.0
        return tone_map(img / scale, 8.0, False), cam

    def draw_overlays(self, cam, beta, b, t, r_e, c_e, c_p):
        for a in self.overlays:
            a.remove()
        self.overlays = []
        ax = self.ax_view
        show_rays, show_path = self.c_layers.get_status()[1:]
        if show_path:
            span = max(abs(c_e[0]), abs(c_p[0]), 30 * KPC_LY) * 1.6
            xs = np.linspace(-span, span, 200)
            path = np.stack([xs, np.zeros_like(xs), np.full_like(xs, b)], 1)
            px, py, ok = self.project3d(path, cam)
            self.overlays += ax.plot(px[ok], py[ok], ls="--", color="#8e97a9", lw=0.8)
            if beta > 0:
                q = np.array([c_p, c_p + XHAT * 0.25 * span])
                qx, qy, qok = self.project3d(q, cam)
                if qok.all():
                    self.overlays.append(ax.annotate("", xy=(qx[1], qy[1]), xytext=(qx[0], qy[0]),
                                                     arrowprops=dict(arrowstyle="->", color="#8ea2cb", lw=1.4)))
        if show_rays:
            rng = np.random.default_rng(3)
            cand = np.arange(len(r_e)) if self.vis is None else np.flatnonzero(self.vis)
            pick = cand[rng.choice(len(cand), min(10, len(cand)), replace=False)]
            for i in pick:
                seg = np.array([r_e[i], [0.0, 0.0, 0.0]])
                sx, sy, sok = self.project3d(seg, cam)
                if sok.all():
                    self.overlays += ax.plot(sx, sy, color="#f1a24c", lw=0.6, alpha=0.7)
        ox, oy, ook = self.project3d(np.zeros((1, 3)), cam)
        if ook[0]:
            from matplotlib.offsetbox import OffsetImage, AnnotationBbox
            earth = AnnotationBbox(OffsetImage(EARTH_ICON, zoom=0.5), (ox[0], oy[0]), frameon=False, pad=0, zorder=5)
            ax.add_artist(earth)
            self.overlays.append(earth)
            self.overlays.append(ax.text(ox[0] + 8, oy[0] + 14, "observer", color="white", fontsize=8))

    def update(self):
        if self.busy:
            return
        beta, b, t, r_e, p, dist, D = self.frame()
        lnF = self.fluxes(dist, D)
        flags = self.flags()
        c_e, c_p = scene_positions(np.zeros((1, 3)), t, b, beta, *flags)
        c_e, c_p = c_e[0], c_p[0]
        if self.r_view.value_selected.startswith("3D"):
            img, cam = self.render_3d(r_e, p, lnF, c_e)
            self.image.set_data(img)
            self.draw_overlays(cam, beta, b, t, r_e, c_e, c_p)
            self.tag.set_text("3D view: where the light set out, in the observer's space   ·   drag to orbit, scroll to zoom")
        else:
            for a in self.overlays:
                a.remove()
            self.overlays = []
            self.image.set_data(self.render_telescope(beta, b, t, r_e, dist, D, lnF, c_e))
            band = self.r_band.value_selected
            self.tag.set_text(f"telescope · {band}{'' if band == 'Visible' else ' (false colour)'} · field "
                              f"{fmt(10 ** self.S['logfov'].val, 3)}°"
                              + ("" if self.auto_E is None else f" · auto exposure 10^{self.auto_E:.1f}"))
        view = VIEW_NAMES[flags]
        delay_on = flags[1]
        self.note.set_text("" if view == "camera" else
                           f"Showing {view}, a construction for comparison, not what a camera records"
                           + (f": at this observer time the {'ball' if self.g is self.ball else 'galaxy'} is drawn where it truly is now. "
                              if not delay_on else ". ")
                           + "The readouts always describe the camera view.")
        self.update_readouts(beta, b, t)
        self.fig.canvas.draw_idle()

    def update_readouts(self, beta, b, t):
        S = self.S
        gamma = float(np.cosh(S["eta"].val))
        rows = {"speed v": f"{beta:.6f} c", "γ": fmt(gamma, 5), "contraction 1/γ": fmt(1 / gamma, 4),
                "closest approach b": fmt_ly(b),
                # the CMB, at rest with the galaxy, is a blackbody at D T_CMB in every direction; hottest
                # (D = e^eta) in the direction the galaxy comes from
                "CMB, hottest direction": f"{fmt(T_CMB * np.exp(S['eta'].val), 4)} K"}
        if self.moving():
            th, re = centre_seen(t, b, beta)
            D = 1 / (gamma * (1 - beta * np.cos(th)))
            now = np.hypot(beta * t, b)
            truly = np.degrees(np.arccos(np.clip(-beta * t / now, -1, 1)))
            rows.update({"time t": fmt_yr(t), "seen at θ": f"{np.degrees(th):.2f}°", "truly at": f"{truly:.2f}°",
                         "look-back time": fmt_yr(re), "light set out at": fmt_ly(re), "distance now": fmt_ly(now),
                         "Doppler factor D": fmt(D, 5), "Sun-like star seen at": f"{fmt(D * T_SUN, 5)} K",
                         "CMB behind the centre": f"{fmt(D * T_CMB, 4)} K",
                         "surface brightness": f"× {fmt(D ** 4, 4)}",
                         "apparent rotation": f"{np.degrees(rotation_angle(th, beta)):.2f}°",
                         "apparent speed": f"{fmt(apparent_speed(th, beta), 4)} c", "3D depth stretch": f"× {fmt(D, 4)}"})
        else:
            rows.update({"time t": "at rest", "seen at θ": "—", "truly at": "—", "look-back time": fmt_yr(b),
                         "light set out at": fmt_ly(b), "distance now": fmt_ly(b), "Doppler factor D": "1",
                         "Sun-like star seen at": f"{fmt(T_SUN, 5)} K", "CMB behind the centre": f"{fmt(T_CMB, 4)} K",
                         "surface brightness": "× 1",
                         "apparent rotation": "0°", "apparent speed": "0", "3D depth stretch": "× 1"})
        for lab, txt in zip(self.info_rows, self.info_vals):
            txt.set_text(rows[lab])
        S["eta"].valtext.set_text(f"v = {beta:.5f} c")
        S["logb"].valtext.set_text(fmt_ly(b))
        S["tilt"].valtext.set_text(f"{S['tilt'].val:.0f}°")
        S["turn"].valtext.set_text(f"{S['turn'].val:.0f}°")
        S["logfov"].valtext.set_text(f"{fmt(10 ** S['logfov'].val, 3)}°")
        S["logE"].valtext.set_text(f"E = 10^{S['logE'].val:.1f}")
        S["logS"].valtext.set_text("linear" if S["logS"].val < 0.001 else f"asinh {fmt(10 ** S['logS'].val, 2)}")
        S["pass_s"].valtext.set_text(f"{S['pass_s'].val:.0f} s")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Relativistic Galaxy: Latency Method (observer-frame reference demo)")
    ap.add_argument("--stars", type=int, default=10_000, help="stars to draw (default 10000; up to 1000000, which is slower)")
    ap.add_argument("--preset", choices=list(PRESETS), help="start from a preset")
    ap.add_argument("--theta", type=float, help="moment at which the centre is seen at this angle (deg)")
    ap.add_argument("--time", type=float, help="observer time in years (0 = closest approach)")
    ap.add_argument("--view", choices=["telescope", "3D"])
    ap.add_argument("--mode", choices=list(MODE_FLAGS), help="which effects to apply (camera = both)")
    ap.add_argument("--object", choices=["galaxy", "ball"], help="the object: the galaxy (default) or the gridded ball")
    ap.add_argument("--save", help="render one frame of the whole window to this file and exit")
    a = ap.parse_args(argv)
    if a.save:
        import matplotlib
        matplotlib.use("Agg")
    demo = FlyBy(min(a.stars, 1_000_000))
    p = dict(PRESETS[a.preset]) if a.preset else {}
    p.pop("play", None) if a.save else None
    if a.view:
        p["view"] = a.view
    if a.theta is not None:
        p["theta"] = a.theta; p.pop("time", None)
    if a.time is not None:
        p["time"] = a.time
    if a.object:
        p["object"] = a.object
    if p:
        demo.apply(p)
    if a.mode:
        demo.busy = True
        demo.set_effects(*MODE_FLAGS[a.mode], demo.doppler_on())
        demo.busy = False
        demo.update()
    if a.save:
        demo.update()
        demo.fig.savefig(a.save, dpi=100)
        print("saved", a.save)
        return
    demo.plt.show()


if __name__ == "__main__":
    main()
