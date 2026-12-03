import numpy as np, matplotlib.pyplot as plt
from figstyle import *
from pathlib import Path
FIGS = Path(__file__).resolve().parents[2] / "writeups/aberration-method/figs"
from relgal_core import rapidity_to

fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw={"wspace": 0.32})
psi = np.radians(np.linspace(0, 180, 721))
for eta, col in zip([0, 0.5, 1, 2, 3], ETA_COLOURS):
    beta, gamma = rapidity_to(eta)
    mup = (np.cos(psi) + beta) / (1 + beta * np.cos(psi))
    a.plot(np.degrees(psi), np.degrees(np.arccos(mup)), color=col, lw=1.6, label=fr"$\eta={eta:g}$")
    # D against the apparent angle
    psip = psi
    D = 1 / (gamma * (1 - beta * np.cos(psip)))
    b.plot(np.degrees(psip), D, color=col, lw=1.6, label=fr"$\eta={eta:g}$")
    if eta > 0:
        th0 = np.degrees(np.arccos(np.tanh(eta / 2)))
        b.plot([th0], [1], "o", color=col, ms=4.5, zorder=5)
        p90 = np.degrees(np.arccos(beta))
        a.plot([90], [p90], "o", color=col, ms=4.5, zorder=5)
a.set_xlim(0, 180); a.set_ylim(0, 180); a.set_xticks(range(0, 181, 30)); a.set_yticks(range(0, 181, 30))
a.set_xlabel(r"true angle $\psi$ (deg)")
a.set_ylabel(r"apparent angle, $\psi'$ (deg)")
a.set_title("(a) Aberration", loc="left")
a.legend(frameon=False, loc="upper left")
b.set_yscale("log"); b.set_xlim(0, 180); b.set_xticks(range(0, 181, 30)); b.set_ylim(0.04, 25)
b.axhline(1, color=MUTED, lw=0.6, ls=":")
b.set_xlabel(r"apparent angle $\psi'$ (deg)")
b.set_ylabel(r"Doppler factor $D$")
b.set_title("(b) Doppler factor across the sky", loc="left")
fig.savefig(str(FIGS / "aberration.pdf"))
print("ok")
