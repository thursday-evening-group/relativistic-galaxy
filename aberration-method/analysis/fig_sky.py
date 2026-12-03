import numpy as np, matplotlib.pyplot as plt
from matplotlib.patches import Circle
from figstyle import *
from pathlib import Path
FIGS = Path(__file__).resolve().parents[2] / "writeups/aberration-method/figs"
from relgal_core import rapidity_to, aberrate, ln_channels, srgb_encode, T_SUN

rng = np.random.default_rng(7)
N = 2500
z = rng.uniform(-1, 1, N); ph = rng.uniform(0, 2 * np.pi, N); s = np.sqrt(1 - z * z)
n = np.stack([s * np.cos(ph), s * np.sin(ph), z], 1)     # forward = +z
vhat = np.array([0, 0, 1.0])
ln_rest = ln_channels(np.array([T_SUN]))[0].max()
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6))
for ax, eta in zip(axs, [0, 1, 2]):
    beta, gamma = rapidity_to(eta)
    nn, D = aberrate(n, vhat, beta, gamma)
    psi = np.degrees(np.arccos(np.clip(nn[:, 2], -1, 1))); az = np.arctan2(nn[:, 1], nn[:, 0])
    x, y = psi * np.cos(az), psi * np.sin(az)
    lnc = ln_channels(D * T_SUN)                         # identical Sun-like stars, seen at D T
    lnF = lnc + 2 * np.log(D)[:, None] - ln_rest         # point-source flux factor D^2, relative to a resting star
    peak = lnF.max(1)
    rgb = srgb_encode(np.exp(lnF - peak[:, None]))
    bright = np.exp(peak)
    size = np.clip(0.9 * bright**0.3, 0, 7)
    keep = size > 0.08
    ax.add_patch(Circle((0, 0), 180, fc="#04060b", ec="none"))
    o = np.argsort(bright[keep])
    ax.scatter(x[keep][o], y[keep][o], s=size[keep][o], c=np.clip(rgb[keep][o], 0, 1), lw=0)
    t = np.linspace(0, 2 * np.pi, 400)
    ax.plot(90 * np.cos(t), 90 * np.sin(t), color="#5a6377", lw=0.6)
    ax.plot(180 * np.cos(t), 180 * np.sin(t), color=MUTED, lw=0.7)
    if eta > 0:
        th0 = np.degrees(np.arccos(np.tanh(eta / 2)))
        ax.plot(th0 * np.cos(t), th0 * np.sin(t), color="#f1a24c", lw=0.8, ls="--")
    ax.set_xlim(-186, 186); ax.set_ylim(-186, 186); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(fr"$\eta={eta}$" + ("" if eta == 0 else fr",  $v={beta:.3f}$"), fontsize=10)
fig.savefig(str(FIGS / "sky.pdf"))
print("ok")
