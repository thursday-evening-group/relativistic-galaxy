import numpy as np, matplotlib.pyplot as plt
from matplotlib.colors import hsv_to_rgb
from figstyle import *
from pathlib import Path
FIGS = Path(__file__).resolve().parents[2] / "writeups/latency-method/figs"
from relgal_core import load_galaxy
from relgal_obs import *

eta = 2.0; beta = np.tanh(eta); b = 60.0
xyz, lnA, lnT, parts = load_galaxy(str(Path(__file__).resolve().parents[2] / "latency-method/analysis/galaxy_snapshot.npz"))
keep = np.concatenate([np.arange(s, t) for (nm, s, t) in parts if nm in ("bulge", "old disc", "young population")])
rng = np.random.default_rng(5); keep = rng.choice(keep, 40000, replace=False)
g = xyz[keep]
rho = np.stack([g[:, 0], g[:, 2], g[:, 1]], 1)        # disc in the plane of the path and the observer (x-z)
az = (np.arctan2(g[:, 1], g[:, 0]) / (2 * np.pi)) % 1
col = hsv_to_rgb(np.stack([az, np.full_like(az, 0.8), np.full_like(az, 0.85)], 1))
fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.9), gridspec_kw={"wspace": 0.25})
for ax, th_deg in zip(axs, [20, 90, 160]):
    th = np.radians(th_deg); t = t_of_theta(th, b, beta)
    r_e, p, _ = positions(rho, t, b, beta)
    c_e, c_p, _ = positions(np.zeros((1, 3)), t, b, beta)
    D = doppler(c_e, beta)[0]
    ax.scatter(p[:, 0], p[:, 2], s=0.15, c="#b9bfcc", lw=0, alpha=0.6, rasterized=True)
    ax.scatter(r_e[:, 0], r_e[:, 2], s=0.15, c=col, lw=0, alpha=0.7, rasterized=True)
    ax.axhline(b, color=MUTED, lw=0.5, ls="--")
    ax.plot([0, c_e[0, 0]], [0, c_e[0, 2]], color=ACCENT, lw=0.8)
    ax.plot([0], [0], "k^", ms=5)
    xs = np.concatenate([r_e[:, 0], p[:, 0], [0]]); zs = np.concatenate([r_e[:, 2], p[:, 2], [0]])
    pad = 0.08 * max(np.ptp(xs), np.ptp(zs))
    W = 0.56 * max(np.ptp(xs), np.ptp(zs) / 0.8) + pad
    xc, zc = 0.5 * (xs.min() + xs.max()), 0.5 * (zs.min() + zs.max()) + pad
    ax.set_xlim(xc - W, xc + W); ax.set_ylim(zc - 0.8 * W, zc + 0.8 * W); ax.set_aspect("equal", adjustable="box")
    L = 0.6 * pad * 2
    ax.annotate("", xy=(c_p[0, 0] + L, zs.max() + 1.2 * pad), xytext=(c_p[0, 0] - L * 0.2, zs.max() + 1.2 * pad),
                arrowprops=dict(arrowstyle="->", color=REST, lw=1.1))
    ax.set_title(fr"seen at $\theta={th_deg}^\circ$" + "\n" + fr"$t={t*3.26156:.0f}$ kyr,  $D={D:.2f}$", fontsize=9)
    ax.set_xlabel("x (kpc)", fontsize=9); ax.tick_params(labelsize=8)
axs[0].set_ylabel("z (kpc)", fontsize=9)
fig.savefig(str(FIGS / "plan.pdf"), dpi=300)
for th_deg in [20, 90, 160]:
    th=np.radians(th_deg); print(th_deg, "t", t_of_theta(th,b,beta), "t in yr", t_of_theta(th,b,beta)*3261.56, "D", 1/(np.cosh(2)*(1-beta*np.cos(th))), "r_e", b/np.sin(th))
