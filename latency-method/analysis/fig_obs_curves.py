import numpy as np, matplotlib.pyplot as plt
from figstyle import *
from pathlib import Path
FIGS = Path(__file__).resolve().parents[2] / "writeups/latency-method/figs"
from relgal_core import *
from relgal_obs import *

# (1) rotation and apparent speed against the apparent angle
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"wspace": 0.3})
th = np.radians(np.linspace(0.05, 179.95, 1800))
for eta, colr in zip([0.5, 1, 2, 3], ETA_COLOURS[1:]):
    beta = np.tanh(eta)
    a.plot(np.degrees(th), np.degrees(rotation_angle(th, beta)), color=colr, lw=1.6, label=fr"$\eta={eta:g}$")
    th0 = np.arccos(np.tanh(eta / 2))
    a.plot([np.degrees(th0)], [np.degrees(rotation_angle(th0, beta))], "o", color=colr, ms=4.5)
    a.plot([90], [np.degrees(np.arcsin(beta))], "s", color=colr, ms=3.5, mfc="white")
    b.plot(np.degrees(th), apparent_speed(th, beta), color=colr, lw=1.6, label=fr"$\eta={eta:g}$")
    thm = np.arccos(beta); b.plot([np.degrees(thm)], [np.sinh(eta)], "o", color=colr, ms=4.5)
a.set_xlim(0, 180); a.set_ylim(0, 140); a.set_xticks(range(0, 181, 30))
a.set_xlabel(r"seen at angle $\theta$ (deg)"); a.set_ylabel("apparent rotation (deg)")
a.set_title("(a) Penrose–Terrell rotation", loc="left"); a.legend(frameon=False, loc="upper right")
b.axhline(1, color=MUTED, lw=0.6, ls=":")
b.set_xlim(0, 180); b.set_ylim(0, 11); b.set_xticks(range(0, 181, 30))
b.set_xlabel(r"seen at angle $\theta$ (deg)"); b.set_ylabel(r"apparent speed across the sky ($c$)")
b.set_title("(b) Apparent speed", loc="left")
fig.savefig(str(FIGS / "rotation_speed.pdf"))

# (2) a flyby: eta = 2, against observer time in units of b/c
eta = 2.0; beta, gamma = np.tanh(eta), np.cosh(eta)
xyz, lnA, lnT, parts = load_galaxy(str(Path(__file__).resolve().parents[2] / "latency-method/analysis/galaxy_snapshot.npz"))
lut = build_lut(VISIBLE)
Dg = np.exp(np.linspace(np.log(0.05), np.log(12), 120))
rest = lut_lookup(lut, lnT); m = (lnA[:, None] + rest).max()
F0 = np.exp(lnA[:, None] + rest - m).sum()
G = np.array([np.exp(lnA[:, None] + lut_lookup(lut, lnT + np.log(D)) - m).sum() / F0 for D in Dg])
np.save("visible_G.npy", np.stack([Dg, G]))
tt = np.linspace(-2.5, 6.0, 2000)
TH = np.array([theta_of_t(x, 1.0, beta) for x in tt])
D = 1 / (gamma * (1 - beta * np.cos(TH)))
re = 1 / np.sin(TH)
fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.7), gridspec_kw={"wspace": 0.42})
axs[0].plot(tt, np.degrees(TH), color=ACCENT, lw=1.6)
axs[0].set_ylabel(r"seen at $\theta$ (deg)"); axs[0].set_ylim(0, 180); axs[0].set_yticks(range(0, 181, 30))
axs[0].set_title("(a) Where it appears", loc="left")
axs[1].plot(tt, D, color=ACCENT, lw=1.6, label=r"$D$")
axs[1].plot(tt, apparent_speed(TH, beta), color=REST, lw=1.4, ls="--", label="apparent speed ($c$)")
axs[1].set_yscale("log"); axs[1].set_ylim(0.1, 10); axs[1].legend(frameon=False, fontsize=8, loc="lower left")
axs[1].set_title("(b) Doppler factor and speed", loc="left")
axs[2].plot(tt, D**4 / re**2, color=REST, lw=1.3, ls="--", label=r"bolometric")
axs[2].plot(tt, np.interp(D, Dg, G) * D**0 / re**2, color=ACCENT, lw=1.6, label="visible")
axs[2].set_yscale("log"); axs[2].set_ylim(1e-6, 1e3); axs[2].legend(frameon=False, fontsize=8, loc="upper right")
axs[2].set_title("(c) Flux", loc="left"); axs[2].set_ylabel("÷ at rest at distance $b$")
for ax in axs:
    ax.set_xlim(tt[0], tt[-1]); ax.set_xlabel(r"observer time $t$ ($b/c$)")
    for x0 in (0, 1): ax.axvline(x0, color=MUTED, lw=0.6, ls=":")
fig.savefig(str(FIGS / "flyby.pdf"))
k = np.argmax(np.interp(D, Dg, G) / re**2); kb = np.argmax(D**4 / re**2)
print("visible peak at t", tt[k], "theta", np.degrees(TH[k]), "value", (np.interp(D, Dg, G) / re**2)[k], "| bol peak t", tt[kb], np.degrees(TH[kb]), (D**4/re**2)[kb])
print("time from theta=10 to 90:", t_of_theta(np.pi/2,1,beta)-t_of_theta(np.radians(10),1,beta), " from 90 to 170:", t_of_theta(np.radians(170),1,beta)-t_of_theta(np.pi/2,1,beta))
print("G at D=gamma", np.interp(gamma, Dg, G), "at 1/gamma", np.interp(1/gamma, Dg, G))
