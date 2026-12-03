"""Reference physics for the Relativistic Andromeda demo.

Units: c = 1, distances in kpc, temperatures in K.  The galaxy's stars are at
rest in the galaxy frame; the observer moves through that frame with velocity
beta * vhat.  The Planck and band-integral functions are copied from the star
demo's reference implementation (relativistic_star_demo.py / relstar_core.py),
so both demos share one camera model.
"""
import numpy as np

# ---------------------------------------------------------------- Planck (from the star demo)
H = 6.62607015e-34
C = 299792458.0
K_B = 1.380649e-23
LN_2HC2 = np.log(2 * H * C**2)
T_SUN = 5778.0
VISIBLE = (380e-9, 750e-9)
BANDS = {"X-ray": (1e-9, 10e-9), "UV": (10e-9, 380e-9), "Visible": VISIBLE,
         "Near-IR": (750e-9, 2.5e-6), "Thermal IR": (2.5e-6, 25e-6)}


def ln_planck_lambda(lam, T):
    lam = np.asarray(lam, dtype=float)
    x = H * C / (lam * K_B * T)
    big = x > 30
    ln_em1 = np.where(big, x + np.log1p(-np.exp(-np.maximum(x, 30.0))),
                      np.log(np.expm1(np.minimum(x, 30.0))))
    return LN_2HC2 - 5 * np.log(lam) - ln_em1


def logsumexp(a, axis=None):
    a = np.asarray(a, dtype=float)
    m = np.max(a, axis=axis, keepdims=True)
    return np.squeeze(m, axis=axis) + np.log(np.sum(np.exp(a - m), axis=axis))


_N = 48
_W = np.ones(_N + 1)
_W[1:-1:2], _W[2:-1:2] = 4, 2


def sub_band_edges(lmin, lmax):
    r = (lmax / lmin) ** (1 / 3)
    return np.array([lmin, lmin * r, lmin * r * r, lmax])


def ln_band_integral(a, b, T):
    """ln of the integral of B_lambda(lambda; T) over [a, b]; T may be an array."""
    T = np.atleast_1d(np.asarray(T, dtype=float))
    u = np.linspace(np.log(a), np.log(b), _N + 1)
    h = u[1] - u[0]
    terms = ln_planck_lambda(np.exp(u)[None, :], T[:, None]) + u[None, :] + np.log(_W * h / 3)[None, :]
    return logsumexp(terms, axis=1)


def ln_channels(T, band=VISIBLE):
    """ln band integral in the R, G, B channels (long, middle, short thirds), shape (len(T), 3)."""
    e = sub_band_edges(*band)
    return np.stack([ln_band_integral(e[k], e[k + 1], T) for k in (2, 1, 0)], axis=1)


# lookup table in ln T, as in the browser (2048 entries, 1 K to 1e9 K, linear interpolation)
LUT_N, LUT_LNT0, LUT_LNT1 = 2048, 0.0, np.log(1e9)


def build_lut(band=VISIBLE):
    lnT = np.linspace(LUT_LNT0, LUT_LNT1, LUT_N)
    return lnT, ln_channels(np.exp(lnT), band)


def lut_lookup(lut, lnT):
    grid, table = lut
    return np.stack([np.interp(lnT, grid, table[:, k]) for k in range(3)], axis=-1)


def srgb_encode(x):
    x = np.asarray(x, dtype=float)
    return np.where(x < 0.0031308, 12.92 * x, 1.055 * np.power(np.maximum(x, 0), 1 / 2.4) - 0.055)


# ---------------------------------------------------------------- kinematics
def rapidity_to(eta):
    return np.tanh(eta), np.cosh(eta)


def aberrate(n, vhat, beta, gamma):
    """Galaxy-frame direction n (unit vectors toward the stars, shape (..., 3)) to the
    observer-frame direction n', and the Doppler factor D = gamma (1 + beta n.vhat)."""
    mu = n @ vhat
    D = gamma * (1 + beta * mu)
    n_obs = (n + ((gamma - 1) * mu + gamma * beta)[..., None] * vhat) / D[..., None]
    return n_obs, D


def latency_method(star_pos, obs_pos, vhat, beta, gamma):
    """The observer-frame (latency) method of the manuscript, Eqs. (1) and (16).

    In the observer's frame the stars move with velocity -beta vhat.  At observer
    time t = 0 their positions are the galaxy-frame offsets, Lorentz contracted
    along vhat (Eq. 1).  Eq. (16), with t = 0, gives each star's emission time;
    the emission position is the apparent position.  Returns the emission
    positions (observer frame) and the star demo's Doppler factor for them."""
    d = star_pos - obs_pos
    r0 = d - (1 - 1 / gamma) * (d @ vhat)[:, None] * vhat           # Eq. (1)
    v = -beta * vhat
    dd = r0 @ v                                                       # d = r0 . v in Eq. (16)
    r0sq = np.einsum("ij,ij->i", r0, r0)
    te = gamma**2 * (dd - np.sqrt(dd**2 + r0sq / gamma**2))           # Eq. (16), causal root, t = 0
    re = r0 + te[:, None] * v
    # star demo: D = 1 / [gamma (1 + v_r)], v_r = V.P/|P| with P the emission position
    vr = (re @ v) / np.linalg.norm(re, axis=1)
    return re, 1 / (gamma * (1 + vr))


# ---------------------------------------------------------------- the galaxy snapshot
def load_galaxy(path):
    z = np.load(path)
    pos = z["pos"].astype(float)
    parts, start = [], 0
    for name, end in zip(z["part_names"], z["part_ends"]):
        parts.append((str(name), start, int(end)))
        start = int(end)
    return pos[:, :3], pos[:, 3], z["lnT"].astype(float), parts


def earth_direction():
    """Unit vector from the galaxy's centre toward Earth (inclination 77 deg, azimuth -90 deg)."""
    i, a = np.radians(77), np.radians(-90)
    return np.array([np.sin(i) * np.cos(a), np.sin(i) * np.sin(a), np.cos(i)])


def ln_star_channels(xyz, lnA, lnT, obs, vhat, eta, lut, soft=0.03):
    """ln of each star's flux in the three channels (arbitrary units): A D^-2 / r^2 times the band
    integral at D T.  Same formula as the browser's vertex shader."""
    beta, gamma = rapidity_to(eta)
    d = xyz - obs
    r2 = np.einsum("ij,ij->i", d, d)
    n = d / np.sqrt(r2)[:, None]
    n_obs, D = aberrate(n, vhat, beta, gamma)
    lnD = np.log(D)
    base = lnA - np.log(r2 + soft**2) - 2 * lnD
    return base[:, None] + lut_lookup(lut, lnT + lnD), n_obs, D
