import numpy as np, matplotlib.pyplot as plt
from matplotlib.colors import hsv_to_rgb
from figstyle import *
from pathlib import Path
FIGS = Path(__file__).resolve().parents[2] / "writeups/latency-method/figs"
from relgal_core import load_galaxy
from relgal_obs import *

eta = 2.0; beta = np.tanh(eta); gamma = np.cosh(eta)
MODES = [("none", False, False, "Nothing\n(neither effect)"), ("ruler", True, False, "Contraction only"),
         ("romer", False, True, "Latency only\n(the Rømer view)"), ("camera", True, True, "Both\n(the camera view)")]

def project(r_e, aim):
    aim = aim / np.linalg.norm(aim)
    e1 = XHAT - aim * (aim @ XHAT); e1 /= np.linalg.norm(e1)
    e2 = np.cross(aim, e1)
    u = r_e / (r_e @ aim)[:, None]
    return u @ e1, u @ e2

# ---- sphere: latitude-longitude grid of points
lines = []
for lon in np.radians(np.arange(0, 360, 20)):
    la = np.radians(np.linspace(-90, 90, 181)); lines.append(np.stack([np.cos(la)*np.cos(lon), np.cos(la)*np.sin(lon), np.sin(la)], 1))
for lat in np.radians(np.arange(-80, 81, 20)):
    lo = np.radians(np.linspace(0, 360, 361)); lines.append(np.stack([np.cos(lat)*np.cos(lo), np.cos(lat)*np.sin(lo), np.full_like(lo, np.sin(lat))], 1))
N = np.vstack(lines)
# rest-frame orientation: the sphere's own z axis is the observer-facing pole at rest; colour the far hemisphere
b = 1000.0
far = N[:, 2] > 0                      # facing away from the observer (who is at -z from the sphere)

gal_xyz, lnA, lnT, parts = load_galaxy(str(Path(__file__).resolve().parents[2] / "latency-method/analysis/galaxy_snapshot.npz"))
keep = np.concatenate([np.arange(s, t) for (nm, s, t) in parts if nm in ("bulge", "nucleus", "old disc", "young population")])
rng = np.random.default_rng(3); keep = rng.choice(keep, 120000, replace=False)
g = gal_xyz[keep]
rho_g = np.stack([g[:, 2], g[:, 0], g[:, 1]], 1)     # disc axis (galaxy z) along the motion (+x): naively edge-on
rho_f = np.stack([g[:, 0], g[:, 1], g[:, 2]], 1)     # disc axis toward the observer (-z): face-on at rest
az = (np.arctan2(g[:, 1], g[:, 0]) / (2 * np.pi)) % 1
R = np.hypot(g[:, 0], g[:, 1])
col = hsv_to_rgb(np.stack([az, np.full_like(az, 0.75), np.clip(0.55 + 0.45 * np.exp(-R / 8), 0, 1)], 1))

fig, axs = plt.subplots(3, 4, figsize=(7.4, 4.75), gridspec_kw={"hspace": 0.05, "wspace": 0.06})
for k, (mode, con, dly, title) in enumerate(MODES):
    t = b if dly else 0.0                         # the centre is seen abeam (theta = 90 deg) in every panel
    # sphere
    r_e, p, _ = positions(N, t, b, beta, contraction=con, delay=dly)
    c_e, _, _ = positions(np.zeros((1, 3)), t, b, beta, contraction=con, delay=dly)
    vis = sphere_visible(N, r_e - c_e if False else r_e, beta, mode)
    X, Y = project(r_e, c_e[0]); d = np.linalg.norm(c_e[0])
    print(mode, "sphere width/height:", np.ptp(X[vis] * d) / np.ptp(Y[vis] * d), "far points seen:", (vis & far).sum())
    ax = axs[0, k]; ax.set_facecolor("#04060b")
    ax.scatter(X[vis & ~far] * d, Y[vis & ~far] * d, s=0.35, c="#c9d3ea", lw=0, rasterized=True)
    ax.scatter(X[vis & far] * d, Y[vis & far] * d, s=0.35, c="#f1a24c", lw=0, rasterized=True)
    tt = np.linspace(0, 2 * np.pi, 200); ax.plot(np.cos(tt), np.sin(tt), color="#5a6377", lw=0.5, ls=":")
    ax.set_xlim(-1.6, 1.6); ax.set_ylim(-1.15, 1.15); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_title(title, fontsize=9)
    # galaxy, 1 Mpc away, in two orientations
    bg = 1000.0
    for row, rho in ((1, rho_g), (2, rho_f)):
        r_e, p, _ = positions(rho, t, bg, beta, contraction=con, delay=dly)
        c_e, _, _ = positions(np.zeros((1, 3)), t, bg, beta, contraction=con, delay=dly)
        X, Y = project(r_e, c_e[0]); d = np.linalg.norm(c_e[0])
        ax = axs[row, k]; ax.set_facecolor("#04060b")
        ax.scatter(X * d, Y * d, s=0.12, c=col, lw=0, alpha=0.8, rasterized=True)
        ax.set_xlim(-34, 34); ax.set_ylim(-24.5, 24.5); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values(): s.set_visible(False)
        inner = R < 20
        print(mode, "row", row, "galaxy width/height (R<20):", np.ptp(X[inner]*d)/np.ptp(Y[inner]*d))
axs[0, 0].set_ylabel("sphere", fontsize=9); axs[1, 0].set_ylabel("disc axis along\nthe motion", fontsize=9); axs[2, 0].set_ylabel("disc axis toward\nthe observer", fontsize=9)
fig.savefig(str(FIGS / "fourways.pdf"), dpi=300)
