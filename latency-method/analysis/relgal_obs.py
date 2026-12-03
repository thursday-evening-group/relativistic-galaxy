"""Observer-frame reference for the latency-method demonstration.

Everything here is in the observer's rest frame.  Units: c = 1, distances in
kpc (so times are in units of 3261.56 years).  The observer sits at the origin.
The galaxy's centre moves along the path r_c(t) = b z + beta t x, so it is at
closest approach (distance b) at observer time t = 0.  Each star has a
rest-frame offset rho from the centre; in the observer's frame it is Lorentz
contracted along the motion (the manuscript's Eq. 1).  The light reaching the
observer at time t left the star at the emission time given by the
manuscript's Eq. (16); the apparent position is the star's position then.
"""
import numpy as np

XHAT = np.array([1.0, 0.0, 0.0])
ZHAT = np.array([0.0, 0.0, 1.0])


def contract(rho, vhat, gamma, on=True):
    """Lorentz contraction along vhat (manuscript Eq. 1), applied to offsets from the centre."""
    if not on:
        return rho
    return rho - (1 - 1 / gamma) * (rho @ vhat)[..., None] * vhat


def light_delay(p, vel):
    """Delta = t - t_e for a point now at p moving with velocity vel (|vel| < 1).

    Solves |p - vel Delta| = Delta, the light-cone condition, for its causal root.
    The two algebraically equal forms are chosen by the sign of p.vel so that
    neither subtracts nearly equal numbers (important for v close to 1)."""
    p = np.asarray(p, float)
    vp = p @ vel
    p2 = np.einsum("...i,...i->...", p, p)
    one_m_v2 = 1 - vel @ vel
    s = np.sqrt(vp**2 + one_m_v2 * p2)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = p2 / (vp + s)                 # stable when vp > 0
        b = (s - vp) / one_m_v2           # stable when vp <= 0
    return np.where(vp > 0, a, b)


def positions(rho, t, b, beta, contraction=True, delay=True):
    """Return (emission position r_e, current position p, delay) for offsets rho at observer time t."""
    gamma = 1 / np.sqrt(1 - beta**2)
    vel = beta * XHAT
    p = b * ZHAT + beta * t * XHAT + contract(rho, XHAT, gamma, contraction)
    if not delay:
        return p, p, np.zeros(p.shape[:-1])
    dt = light_delay(p, vel)
    return p - dt[..., None] * vel, p, dt


def doppler(r_e, beta):
    """The star demonstration's D = 1/[gamma (1 + v_r)], with P = r_e and V = beta x."""
    gamma = 1 / np.sqrt(1 - beta**2)
    vr = beta * r_e[..., 0] / np.linalg.norm(r_e, axis=-1)
    return 1 / (gamma * (1 + vr))


# ---------------------------------------------------------------- the centre's pass, in closed form
def t_of_theta(theta, b, beta):
    """Observer time at which the centre is seen at angle theta (star-demo convention:
    angle between the velocity and the direction from the galaxy toward the observer)."""
    return b / np.sin(theta) * (1 - np.cos(theta) / beta)


def theta_of_t(t, b, beta):
    """Inverse of t_of_theta, by solving the light-cone condition for the centre."""
    r_e, _, _ = positions(np.zeros(3), t, b, beta)
    return np.arccos(-r_e[0] / np.linalg.norm(r_e))


def rotation_angle(theta, beta):
    """Penrose-Terrell apparent rotation of a small object seen at angle theta:
    theta_rest - theta, with cos theta_rest = (cos theta - beta) / (1 - beta cos theta)."""
    c = np.cos(theta)
    return np.arccos((c - beta) / (1 - beta * c)) - theta


def apparent_speed(theta, beta):
    """Apparent transverse speed across the sky, in units of c."""
    return beta * np.sin(theta) / (1 - beta * np.cos(theta))


# ---------------------------------------------------------------- visibility of an opaque sphere
def sphere_visible(N, r_e, beta, mode):
    """Is the point with rest-frame outward normal N seen by the observer?

    mode: 'none' (no delay, no contraction), 'ruler' (contraction only),
          'romer' (delay only, Galilean), 'camera' (both, relativistic)."""
    gamma = 1 / np.sqrt(1 - beta**2)
    u = -r_e / np.linalg.norm(r_e, axis=-1, keepdims=True)       # photon direction of travel, observer frame
    if mode == "none":
        return np.einsum("ij,ij->i", N, u) > 0
    if mode == "ruler":                                           # normal of the contracted ellipsoid
        Nc = N.copy(); Nc[:, 0] *= gamma
        return np.einsum("ij,ij->i", Nc, u) > 0
    if mode == "romer":                                           # Galilean: photon velocity in the sphere's frame
        return np.einsum("ij,ij->i", N, u - beta * XHAT) > 0
    up = u[:, 0]                                                  # relativistic: photon direction in the sphere's frame
    u_rest = (u + (((gamma - 1) * up - gamma * beta))[:, None] * XHAT) / (gamma * (1 - beta * up))[:, None]
    return np.einsum("ij,ij->i", N, u_rest) > 0
