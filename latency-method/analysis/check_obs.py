from pathlib import Path
import numpy as np
from relgal_core import load_galaxy, aberrate
from relgal_obs import *

xyz, lnA, lnT, parts = load_galaxy(str(Path(__file__).resolve().parents[2] / "latency-method/analysis/galaxy_snapshot.npz"))
eta = 2.0; beta, gamma = np.tanh(eta), np.cosh(eta)
rng = np.random.default_rng(0)
for b, t in [(300.0, 0.0), (300.0, 250.0), (60.0, -400.0), (30.0, 35.0)]:
    r_e, p, dt = positions(xyz, t, b, beta)
    cone = np.max(np.abs(np.linalg.norm(r_e, axis=1) / dt - 1))
    # manuscript Eq. (16) with general t, from positions at t = 0
    r0 = b * ZHAT + contract(xyz, XHAT, gamma); v = beta * XHAT; d = r0 @ v
    r0sq = np.einsum("ij,ij->i", r0, r0)
    te = gamma**2 * (t + d - np.sqrt(d**2 + 2 * d * t + beta**2 * t**2 + r0sq / gamma**2))
    eq16 = np.max(np.abs((t - te) / dt - 1))
    # galaxy-frame aberration: observer at (-gamma beta t, 0, -b) relative to the centre, moving with -beta x
    O = np.array([-gamma * beta * t, 0, -b])
    n = xyz - O; n /= np.linalg.norm(n, axis=1)[:, None]
    n_obs, Dg = aberrate(n, -XHAT, beta, gamma)
    u = r_e / np.linalg.norm(r_e, axis=1)[:, None]
    ang = np.max(np.linalg.norm(n_obs - u, axis=1))
    dD = np.max(np.abs(doppler(r_e, beta) / Dg - 1))
    print(f"b={b:5.0f} t={t:6.0f}: light cone {cone:.1e}, vs Eq.16 {eq16:.1e}, vs aberration: direction {ang:.1e}, D {dD:.1e}")

# centre's pass: closed form
th = np.radians(np.linspace(1, 179, 50))
tt = t_of_theta(th, 100.0, beta)
back = np.array([theta_of_t(x, 100.0, beta) for x in tt])
print("theta(t(theta)) max error (rad):", np.max(np.abs(back - th)))
th0 = np.arccos(np.tanh(eta / 2))
g = np.radians(np.linspace(0.01, 179.99, 200001))
rot = rotation_angle(g, beta)
print("max rotation (deg):", np.degrees(rot.max()), "at theta", np.degrees(g[rot.argmax()]), "| 180-2 theta0:", 180 - 2 * np.degrees(th0), "| at 90:", np.degrees(rotation_angle(np.pi / 2, beta)))
for e in (1, 3):
    bb = np.tanh(e); r = rotation_angle(g, bb); print(f"eta {e}: max rotation {np.degrees(r.max()):.2f} at {np.degrees(g[r.argmax()]):.2f}; abeam {np.degrees(rotation_angle(np.pi/2, bb)):.2f}")
sp = apparent_speed(g, beta)
print("max apparent speed", sp.max(), "sinh eta", np.sinh(eta), "at theta", np.degrees(g[sp.argmax()]), "arccos beta", np.degrees(np.arccos(beta)))
print("t at cos theta = beta:", t_of_theta(np.arccos(beta), 100, beta), " D there:", 1 / (gamma * (1 - beta * beta)), "gamma", gamma)
print("t when seen abeam, in units of b:", t_of_theta(np.pi / 2, 1, beta), "; t at theta0:", t_of_theta(th0, 1, beta))
