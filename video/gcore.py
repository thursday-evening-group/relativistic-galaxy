"""Galaxy video core: panels rendered with the Latency Method's own physics (relativistic_galaxy_flyby.py).

Every panel is a camera picture computed in the observer's frame: rest-frame offsets through the disc basis,
Lorentz contraction (switchable), light delay by the stable root (switchable), optional Doppler colour, then a
perspective projection about the direction of the galaxy's centre as seen. Lengths on the panel are given in kpc
at the distance of the centre as seen, so that panels of one row share one scale.
"""
import sys
from pathlib import Path
from functools import lru_cache

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "latency-method"))
import relativistic_galaxy_flyby as A           # noqa: E402

KPC = A.KPC_LY
MODES = {"nothing": (False, False), "contraction": (True, False), "latency": (False, True), "camera": (True, True)}


@lru_cache(None)
def galaxy():
    return A.Galaxy(1_000_000)


@lru_cache(None)
def table(band="Visible"):
    return A.ChannelTable(A.BANDS[band])


def t_seen(theta_deg, b, beta, delay):
    """Observer time at which the centre is seen at theta (with light delay) or truly is there (without)."""
    th = np.radians(theta_deg)
    if delay:
        return A.t_of_theta(th, b, beta)
    return -b / np.tan(th) / beta if beta > 0 else 0.0


def galaxy_panel(eta, axis, mode, w, h, kpc_per_px, b_kpc=100.0, theta=90.0, doppler=False, colour="light",
                 ln_exposure=0.0, ss=2, band="Visible", basis=None):
    """Linear RGB image (h, w, 3) of the galaxy; brightness is surface brightness times exp(ln_exposure)."""
    g, tab = galaxy(), table(band)
    beta = float(np.tanh(eta))
    contraction, delay = MODES[mode]
    b = b_kpc * KPC
    if basis is None:
        basis = A.disc_basis(*A.AXIS_PRESETS[axis])
    rho = (g.xyz_kpc @ basis) * KPC
    t = t_seen(theta, b, beta, delay) if beta > 0 else 0.0
    r_e, _ = A.scene_positions(rho, t, b, beta, contraction, delay)
    c_e = A.scene_positions(np.zeros((1, 3)), t, b, beta, contraction, delay)[0][0]
    dc = np.linalg.norm(c_e)
    f, right, up = A.look_basis(c_e / dc, -A.YHAT)
    dist = np.linalg.norm(r_e, axis=1)
    u = r_e / dist[:, None]
    cz = u @ f
    X = (u @ right) / cz * dc / KPC                       # kpc at the centre's distance
    Y = (u @ up) / cz * dc / KPC
    W2, H2 = w * ss, h * ss
    px = W2 / 2 + X / kpc_per_px * ss
    py = H2 / 2 - Y / kpc_per_px * ss
    D = A.doppler(r_e, beta) if beta > 0 else np.ones(len(dist))
    lnT = g.lnT + (np.log(D) if doppler else 0.0)
    lnF = g.lnA[:, None] + tab(lnT) - 2 * np.log(dist / dc)[:, None]
    ref = g.ln_reference(tab, band) + 2 * np.log(KPC)        # brightest 1 kpc square face-on at rest = 1
    lnw = lnF - ref + 2 * np.log(1.0 / kpc_per_px) * 0 + ln_exposure
    ok = (cz > 0) & (px > -2) & (px < W2 + 1) & (py > -2) & (py < H2 + 1)
    wgt = np.exp(np.minimum(lnw[ok], 60.0))
    if colour == "identity":
        wgt = wgt.mean(axis=1, keepdims=True) * g.identity[ok]
    img = A.splat(px[ok], py[ok], wgt, W2, H2)
    img = A._blur(img, 0.7 * ss)
    if ss > 1:
        img = img.reshape(h, ss, w, ss, 3).mean(axis=(1, 3))
    # per kpc^2 of sky: each pixel covers kpc_per_px^2
    return img / (kpc_per_px ** 2)


def tone(img, stretch=25.0):
    return A.tone_map(img, stretch, False)


# ---------------------------------------------------------------- the gridded ball (the star video's, in all four pictures)
FRONT = np.array([0.45, 0.62, 0.95])      # the side facing us at rest (as in the star video)
BACK = np.array([1.0, 0.62, 0.25])        # the far side
BG = np.array([11, 14, 20]) / 255


def ball_panel(v, mode, w, h, R_px, grid_deg=20.0, ss=3, bg=BG):
    """Exact picture of a distant ball (rest radius R) moving along +x (screen right) at speed v, camera far away
    along +z. A photon that reaches the image plane together with all the others left the surface at t_e = z
    (c = 1), when the centre was at x = v z (latency on); contraction scales x by 1/gamma (contraction on). The
    visible point behind image point (X, Y) is the nearer root z of  G^2 (X - V z)^2 + Y^2 + z^2 = R^2,
    G = gamma or 1, V = v or 0. Its rest-frame normal is (G (X - V z), Y, z) / R."""
    contraction, delay = MODES[mode]
    G = 1 / np.sqrt(1 - v * v) if contraction else 1.0
    V = v if delay else 0.0
    W2, H2, R = w * ss, h * ss, R_px * ss
    yy, xx = np.mgrid[0:H2, 0:W2].astype(float)
    X, Y = xx + 0.5 - W2 / 2, -(yy + 0.5 - H2 / 2)
    a = G * G * V * V + 1
    bq = -G * G * V * X
    c = G * G * X * X + Y * Y - R * R
    disc = bq * bq - a * c
    inside = disc >= 0
    z = (-bq + np.sqrt(np.clip(disc, 0, None))) / a
    nx, ny, nz = G * (X - V * z) / R, Y / R, z / R
    lat = np.degrees(np.arcsin(np.clip(ny, -1, 1)))
    lon = np.degrees(np.arctan2(nx, nz))                  # 0 = facing the camera at rest
    base = np.where((np.abs(lon) > 90)[..., None], BACK, FRONT)
    half = grid_deg / 2
    lw = 0.9 * grid_deg / 20                              # line width in degrees (the star video: 2 deg at 20 deg spacing)
    grid = (np.abs((lat + 90) % grid_deg - half) > half - lw) | (np.abs((lon + 180) % grid_deg - half) > half - lw)
    depth = np.sqrt(np.clip(disc, 0, None)) / np.sqrt(np.maximum(a * R * R - (a - 1) * 0, 1e-30))
    shade = 0.45 + 0.55 * np.clip(np.sqrt(np.clip(disc, 0, None) / (a * R * R)), 0, 1)
    col = base * shade[..., None] * np.where(grid[..., None], 0.55, 1.0)
    img = np.where(inside[..., None], col, bg)
    if ss > 1:
        img = img.reshape(h, ss, w, ss, 3).mean(axis=(1, 3))
    return img                                             # display (sRGB-like) values, as the star video's


def big_ball_panel(v, w, h, R_px, ang_diam_deg=40.0, grid_deg=20.0, ss=3, bg=BG):
    """Exact picture of a ball seen from close by, so large on the sky (ang_diam_deg across as WE see it), moving
    along +x at speed v (v = 0: at rest), its centre seen beside us. All effects on, Doppler left out. Method: the
    ball at rest in its own frame, seen from the observer's position there, each direction then aberrated into the
    observer's frame (the same picture contraction and latency give; see the aberration method). The outline stays
    exactly round (Penrose); the grid is turned and, for a large ball, unevenly stretched. Same colours and grid as
    ball_panel; the outline's radius on screen is R_px."""
    g = 1 / np.sqrt(1 - v * v)
    rho = np.radians(ang_diam_deg / 2)
    kp = np.array([-v, 0.0, -np.sqrt(1 - v * v)])     # from the centre towards us, in the ball's frame: beside us

    def to_obs(k):                                    # photon direction, ball's frame -> ours
        k0 = g * (1 + v * k[..., 0])
        return np.stack([g * (k[..., 0] + v), k[..., 1], k[..., 2]], -1) / k0[..., None]

    def outline(D):                                   # the outline as we see it: (axis, angular radius)
        a = np.arcsin(1 / D)
        e2 = np.array([0.0, 1.0, 0.0])
        e1 = np.cross(e2, kp)
        ph = np.linspace(0, 2 * np.pi, 72, endpoint=False)[:, None]
        d = -kp * np.cos(a) + np.sin(a) * (np.cos(ph) * e1 + np.sin(ph) * e2)   # edge rays, ball's frame
        sv = -to_obs(-d)
        sv /= np.linalg.norm(sv, axis=-1, keepdims=True)
        c0 = sv.mean(0)                               # a circle on the sky lies in a plane: its normal is the axis
        ax = np.linalg.svd(sv - c0)[2][-1]
        ax = ax if ax @ c0 > 0 else -ax
        return ax, float(np.arccos(np.clip(sv @ ax, -1, 1)).mean())
    lo, hi = 1.0001, 1e6
    for _ in range(90):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if outline(mid)[1] > rho else (lo, mid)
    D = np.sqrt(lo * hi)
    P = D * kp                                        # our position in the ball's frame (radius 1)
    f, _ = outline(D)                                 # aim at the outline's centre: then it is a centred circle
    right = np.cross(np.array([0.0, 1.0, 0.0]), f)
    right /= np.linalg.norm(right)
    up = np.cross(f, right)
    W2, H2 = w * ss, h * ss
    k_px = R_px * ss / np.tan(rho)                    # gnomonic: the round outline has radius R_px
    yy, xx = np.mgrid[0:H2, 0:W2].astype(float)
    X, Y = (xx + 0.5 - W2 / 2) / k_px, -(yy + 0.5 - H2 / 2) / k_px
    s = f + X[..., None] * right + Y[..., None] * up
    s /= np.linalg.norm(s, axis=-1, keepdims=True)
    k = -s                                            # photon direction, our frame; back to the ball's frame:
    k0 = g * (1 - v * k[..., 0])
    kb = np.stack([g * (k[..., 0] - v), k[..., 1], k[..., 2]], -1) / k0[..., None]
    sb = -kb / np.linalg.norm(kb, axis=-1, keepdims=True)
    bq = (sb * P).sum(-1)
    disc = bq * bq - ((P * P).sum() - 1.0)
    inside = disc > 0
    tt = -bq - np.sqrt(np.clip(disc, 0, None))
    n = P + tt[..., None] * sb                        # the visible point (= its rest-frame normal)
    lat = np.degrees(np.arcsin(np.clip(n[..., 1], -1, 1)))
    lon = np.degrees(np.arctan2(n[..., 0], -n[..., 2]))   # 0 = facing us at rest
    base = np.where((np.abs(lon) > 90)[..., None], BACK, FRONT)
    half = grid_deg / 2
    lw = 0.9 * grid_deg / 20
    grid = (np.abs((lat + 90) % grid_deg - half) > half - lw) | (np.abs((lon + 180) % grid_deg - half) > half - lw)
    shade = 0.45 + 0.55 * np.clip(-(n * sb).sum(-1), 0, 1)
    col = base * shade[..., None] * np.where(grid[..., None], 0.55, 1.0)
    img = np.where(inside[..., None], col, bg)
    if ss > 1:
        img = img.reshape(h, ss, w, ss, 3).mean(axis=(1, 3))
    return img


# ---------------------------------------------------------------- the 3D view (as the Latency Method's)
TAN3D = np.tan(np.radians(32))


def cam3d(b_ly, az=0.0, el=10.0, zoom=1.0, tx=0.0):
    """The Latency Method's 3D camera: fixed in the observer's frame, aimed at (tx, 0, b/2) from 2.2 max(b, 40 kpc)
    (the demo has tx = 0; the video may aim partway along the path)."""
    target = np.array([tx, 0.0, 0.5 * b_ly])
    R = 2.2 * max(b_ly, 40 * KPC) * zoom
    a, e = np.radians(az), np.radians(el)
    pos = target + R * np.array([np.cos(e) * np.sin(a), -np.cos(e) * np.cos(a), np.sin(e)])
    f, right, up = A.look_basis(target - pos, A.ZHAT)
    return pos, f, right, up


def project3d(pts, cam, w, h):
    pos, f, right, up = cam
    d = pts - pos
    z = d @ f
    k = (w / 2) / TAN3D
    with np.errstate(divide="ignore", invalid="ignore"):
        px = w / 2 + k * (d @ right) / z
        py = h / 2 - k * (d @ up) / z
    return px, py, z > 1e-6 * np.linalg.norm(pos)


def view3d(eta, axis, mode, t_ly, w, h, b_kpc=100.0, az=0.0, el=10.0, zoom=1.0, ghost=0.18, ss=1, band="Visible", tx=0.0):
    """The 3D view of the apparent positions (where the light now arriving set out), each star in its light colour times
    the Latency Method's luminosity weight, with the grey ghost of the true positions; scaled to the 99.7th percentile
    of lit pixels and tone-mapped with asinh 8, as the demo. Returns the image and the geometry for overlays."""
    g, tab = galaxy(), table(band)
    beta = float(np.tanh(eta))
    con, dl = MODES[mode]
    b = b_kpc * KPC
    tt = A.AXIS_PRESETS[axis] if isinstance(axis, str) else tuple(axis)          # a preset name or (tilt, turn)
    rho = (g.xyz_kpc @ A.disc_basis(*tt)) * KPC
    r_e, p = A.scene_positions(rho, t_ly, b, beta, con, dl)
    cam = cam3d(b, az, el, zoom, tx)
    lnc = tab(g.lnT)
    col = np.exp(lnc - lnc.max(axis=1, keepdims=True))
    lum = np.exp(g.lnA - g.lnA.max()); lum = 0.25 + 0.75 * lum / (lum + np.median(lum))
    from scipy.ndimage import gaussian_filter
    W2, H2 = w * ss, h * ss
    px, py, ok = project3d(r_e, cam, W2, H2)
    img = A.splat(px[ok], py[ok], (col * lum[:, None])[ok], W2, H2)
    img = gaussian_filter(img, (0.6 * ss, 0.6 * ss, 0))
    if ss > 1:
        img = img.reshape(h, ss, w, ss, 3).mean(axis=(1, 3))
    nz = img.max(axis=2)
    scale = np.percentile(nz[nz > 0], 99.7) if np.any(nz > 0) else 1.0      # from the apparent positions alone
    if ghost:
        gx, gy, gok = project3d(p, cam, W2, H2)
        gimg = A.splat(gx[gok], gy[gok], np.full((gok.sum(), 3), 1.0) * lum[gok, None], W2, H2)
        gimg = gaussian_filter(gimg, (0.6 * ss, 0.6 * ss, 0))
        if ss > 1:
            gimg = gimg.reshape(h, ss, w, ss, 3).mean(axis=(1, 3))
        gz = gimg.max(axis=2)
        gs = np.percentile(gz[gz > 0], 99.7) if np.any(gz > 0) else 1.0
        img = img + ghost * scale * gimg / gs                   # the ghost at a set fraction of the cloud's level
    c_e, c_p = A.scene_positions(np.zeros((1, 3)), t_ly, b, beta, con, dl)
    rng = np.random.default_rng(3)
    pick = rng.choice(len(r_e), 10, replace=False)
    return A.tone_map(img / scale, 8.0, False), dict(cam=cam, rays=r_e[pick], c_e=c_e[0], c_p=c_p[0], b=b, beta=beta)


# ---------------------------------------------------------------- the telescope view (as the Latency Method's)
def telescope_view(eta, axis, t_ly, w, h, fov_deg, b_kpc=100.0, contraction=True, delay=True, doppler=True,
                   log_e=None, band="Visible", stretch=25.0, aim=None, ss=1):
    """The Latency Method's telescope view: equidistant fisheye about the centre as seen (or `aim`), each star's flux
    pi (R/r_e)^2 B(D T) in the band's three channels, exposure 1 = the brightest 1 kpc square face-on at rest, auto
    exposure (log_e = None: the 99.9th percentile star in view at 1.5) or a fixed log10 exposure, asinh stretch, no halo.
    Returns the image and a dict: the auto exposure used (log10), D and theta of the centre."""
    g, tab = galaxy(), table(band)
    beta = float(np.tanh(eta))
    b = b_kpc * KPC
    tt = A.AXIS_PRESETS[axis] if isinstance(axis, str) else tuple(axis)          # a preset name or (tilt, turn)
    rho = (g.xyz_kpc @ A.disc_basis(*tt)) * KPC
    r_e, _ = A.scene_positions(rho, t_ly, b, beta, contraction, delay)
    c_e = A.scene_positions(np.zeros((1, 3)), t_ly, b, beta, contraction, delay)[0][0]
    dist = np.linalg.norm(r_e, axis=1)
    D = A.doppler(r_e, beta) if beta > 0 else np.ones(len(dist))
    lnF = g.lnA[:, None] - np.log(dist ** 2 + A.SOFT_LY ** 2)[:, None] + tab(g.lnT + (np.log(D) if doppler else 0.0))
    lnF -= g.ln_reference(tab, band)
    f = c_e / np.linalg.norm(c_e) if aim is None else np.asarray(aim, float)
    f, right, up = A.look_basis(f, -A.YHAT)
    u = r_e / dist[:, None]
    cz, cx, cy = u @ f, u @ right, u @ up
    rho_ = np.hypot(cx, cy)
    psi = np.arctan2(rho_, cz)
    half = 0.5 * np.radians(fov_deg)
    W2, H2 = w * ss, h * ss
    scale = (W2 / 2) / half
    with np.errstate(invalid="ignore", divide="ignore"):
        px = W2 / 2 + scale * psi * np.where(rho_ > 0, cx / rho_, 0)
        py = H2 / 2 - scale * psi * np.where(rho_ > 0, cy / rho_, 0)
    pix = 2 * half / W2
    sinc = np.where(psi > 1e-4, np.sin(psi) / np.maximum(psi, 1e-12), 1.0)
    lnw = lnF - 2 * np.log(pix) - np.log(np.maximum(sinc, 1e-3))[:, None]
    inview = (px > -2) & (px < W2 + 1) & (py > -2) & (py < H2 + 1)
    from scipy.ndimage import gaussian_filter
    pixel_auto = isinstance(log_e, str)                # "pixels": scale the image so its 99.5th percentile lit pixel is 0.9
    if log_e is None:
        top = np.percentile(lnw[inview].max(axis=1), 99.9)
        log_e = float((np.log(1.5) - top) / np.log(10))
    elif pixel_auto:
        ref = np.percentile(lnw[inview].max(axis=1), 99.9)
        log_e = float(-ref / np.log(10))               # provisional, refined from the pixels below
    lnw = lnw + log_e * np.log(10)
    on = inview & (lnw.max(axis=1) > -25 - (20 if pixel_auto else 0))
    wgt = np.exp(np.minimum(lnw[on], 60.0))
    img = A.splat(px[on], py[on], wgt, W2, H2)
    img = gaussian_filter(img, (0.7 * ss, 0.7 * ss, 0))
    if pixel_auto:
        m = img.max(axis=2)
        p = np.percentile(m[m > 1e-12 * m.max()], 99.5) if np.any(m > 0) else 1.0
        img *= 0.9 / p
        log_e += float(np.log10(0.9 / p))
    if ss > 1:
        img = img.reshape(h, ss, w, ss, 3).mean(axis=(1, 3))
    th, _ = A.centre_seen(t_ly, b, beta) if beta > 0 else (np.pi / 2, b)
    Dc = 1 / (np.cosh(eta) * (1 - beta * np.cos(th))) if beta > 0 else 1.0
    return A.tone_map(img, stretch, False), dict(log_e=log_e, D=Dc, theta=float(np.degrees(th)))


# ---------------------------------------------------------------- the Aberration Method (the galaxy's rest frame)
KYR_PER_KPC = 3.26156
B_ROLL = np.radians(35.0)


def b_dir(incl_deg, az_deg):
    i, a = np.radians(incl_deg), np.radians(az_deg)
    return np.array([np.sin(i) * np.cos(a), np.sin(i) * np.sin(a), np.cos(i)])


def b_camera(f, roll=B_ROLL):
    """The Aberration Method's cameraBasis: up from the model's z (the disc's axis), then rolled by 35 deg."""
    f = np.asarray(f, float) / np.linalg.norm(f)
    hint = np.array([0.0, 0.0, 1.0])
    if abs(hint @ f) > 0.995:
        hint = np.array([0.0, 1.0, 0.0])
    up0 = hint - f * (hint @ f); up0 /= np.linalg.norm(up0)
    right0 = np.cross(f, up0); right0 /= np.linalg.norm(right0)
    c, s = np.cos(roll), np.sin(roll)
    return f, right0 * c + up0 * s, -right0 * s + up0 * c, right0, up0


def b_state(eta, dist_kpc, incl_deg, az_deg, theta_deg):
    """The Aberration Method's observer position (kpc, model axes) and velocity direction from its sliders:
    theta measured from the direction toward the centre, tilted along the rest view's horizontal."""
    O = b_dir(incl_deg, az_deg) * dist_kpc
    toC = -O / np.linalg.norm(O)
    _, _, _, right0, _ = b_camera(toC, 0.0)
    th = np.radians(theta_deg)
    vh = toC * np.cos(th) + right0 * np.sin(th)
    return O, vh / np.linalg.norm(vh)


def b_aberrate(n, vh, eta):
    """The Aberration Method's shader in float64, its cancellation-free forms: directions n (galaxy frame, toward
    the stars) to the ship frame, and D = gamma (1 + beta mu)."""
    beta, gamma = np.tanh(eta), np.cosh(eta)
    omb = 2 / (np.exp(2 * eta) + 1)
    s1 = n + vh
    opm = 0.5 * np.einsum("ij,ij->i", s1, s1)
    mu = opm - 1
    q = omb + beta * opm
    D = gamma * q
    npr = vh * ((opm - omb) / q)[:, None] + (n - vh * mu[:, None]) / D[:, None]
    return npr, D


def ship_view(eta, O_kpc, vhat, w, h, fov_deg, aim="galaxy", doppler=True, log_e="pixels", band="Visible",
              stretch=25.0, roll=B_ROLL, ss=1, basis=None):
    """The Aberration Method's camera view: stars at rest in the galaxy's frame, the ship at O moving at beta vhat.
    Direction and D from the shader's forms; flux pi R^2 / (D r)^2 B(D T) (r softened by the Latency Method's 30 pc);
    drawn with the same fisheye, exposure reference, splats and tone map as telescope_view, so the two methods'
    pictures in the video are comparable. Returns the image and a dict (log_e, D and theta of the centre seen,
    true angle of the centre from the motion)."""
    g, tab = galaxy(), table(band)
    O = np.asarray(O_kpc, float) * KPC
    vh = np.asarray(vhat, float) / np.linalg.norm(vhat)
    d = g.xyz_kpc * KPC - O
    r2 = np.einsum("ij,ij->i", d, d)
    n = d / np.sqrt(r2)[:, None]
    if eta > 0:
        u, D = b_aberrate(n, vh, eta)
    else:
        u, D = n, np.ones(len(r2))
    lnF = g.lnA[:, None] - np.log(r2 + A.SOFT_LY ** 2)[:, None] - 2 * np.log(D)[:, None] + \
        tab(g.lnT + (np.log(D) if doppler else 0.0))
    lnF -= g.ln_reference(tab, band)
    toC = -O / np.linalg.norm(O)
    cC, DC = b_aberrate(toC[None], vh, eta) if eta > 0 else (toC[None], np.ones(1))
    if basis is not None:                                  # a given camera (f, right, up), model axes
        f, right, up = (np.asarray(x, float) for x in basis)
    else:
        f = {"galaxy": cC[0], "motion": vh, "behind": -vh}[aim] if isinstance(aim, str) else np.asarray(aim, float)
        f, right, up, _, _ = b_camera(f, roll)
    cz, cx, cy = u @ f, u @ right, u @ up
    rho_ = np.hypot(cx, cy)
    psi = np.arctan2(rho_, cz)
    half = 0.5 * np.radians(fov_deg)
    W2, H2 = w * ss, h * ss
    scale = (W2 / 2) / half
    with np.errstate(invalid="ignore", divide="ignore"):
        px = W2 / 2 + scale * psi * np.where(rho_ > 0, cx / rho_, 0)
        py = H2 / 2 - scale * psi * np.where(rho_ > 0, cy / rho_, 0)
    pix = 2 * half / W2
    sinc = np.where(psi > 1e-4, np.sin(psi) / np.maximum(psi, 1e-12), 1.0)
    lnw = lnF - 2 * np.log(pix) - np.log(np.maximum(sinc, 1e-3))[:, None]
    inview = (px > -2) & (px < W2 + 1) & (py > -2) & (py < H2 + 1)
    from scipy.ndimage import gaussian_filter
    pixel_auto = isinstance(log_e, str)
    if log_e is None or pixel_auto:
        top = np.percentile(lnw[inview].max(axis=1), 99.9)
        le = float((np.log(1.5) - top) / np.log(10)) if log_e is None else float(-top / np.log(10))
    else:
        le = float(log_e)
    lnw = lnw + le * np.log(10)
    on = inview & (lnw.max(axis=1) > -25 - (20 if pixel_auto else 0))
    img = A.splat(px[on], py[on], np.exp(np.minimum(lnw[on], 60.0)), W2, H2)
    img = gaussian_filter(img, (0.7 * ss, 0.7 * ss, 0))
    if pixel_auto:
        m = img.max(axis=2)
        p = np.percentile(m[m > 1e-12 * m.max()], 99.5) if np.any(m > 0) else 1.0
        img *= 0.9 / p
        le += float(np.log10(0.9 / p))
    if ss > 1:
        img = img.reshape(h, ss, w, ss, 3).mean(axis=(1, 3))
    info = dict(log_e=le, D=float(DC[0]), theta=float(np.degrees(np.arccos(np.clip(cC[0] @ vh, -1, 1)))),
                theta_true=float(np.degrees(np.arccos(np.clip(toC @ vh, -1, 1)))), dist_kpc=float(np.linalg.norm(O_kpc)))
    return A.tone_map(img, stretch, False), info
