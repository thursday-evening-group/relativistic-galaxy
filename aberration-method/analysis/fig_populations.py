import numpy as np, matplotlib.pyplot as plt
from figstyle import *
from pathlib import Path
FIGS = Path(__file__).resolve().parents[2] / "writeups/aberration-method/figs"
from relgal_core import *

xyz, lnA, lnT, parts = load_galaxy(str(Path(__file__).resolve().parents[2] / "latency-method/analysis/galaxy_snapshot.npz"))
e = earth_direction(); O = 765 * e
lut = build_lut(VISIBLE)
groups = {"bulge and nucleus": ["bulge", "nucleus"], "old disc": ["old disc"], "young population": ["young population"],
          "halo and clusters": ["stellar halo", "globular clusters"], "M32 and NGC 205": ["M32", "NGC 205"]}
gcol = {"bulge and nucleus": "#c08a2c", "old disc": ACCENT, "young population": "#3c6fd0", "halo and clusters": "#7a7f8c", "M32 and NGC 205": "#b8322a"}
idx = {g: np.concatenate([np.arange(s, t) for (n, s, t) in parts if n in names]) for g, names in groups.items()}

def channels(eta_signed):
    vhat = -e if eta_signed >= 0 else e
    lnF, _, D = ln_star_channels(xyz, lnA, lnT, O, vhat, abs(eta_signed), lut)
    m = lnF.max()
    F = np.exp(lnF - m)
    return {g: F[i].sum(0) * np.exp(m) for g, i in idx.items()}, D

etas = np.linspace(-4, 4, 81)
rest, _ = channels(0.0)
rest_tot = sum(v.sum() for v in rest.values())
share = {g: [] for g in groups}; sb = []; Dc = []; colour = []
for eta in etas:
    ch, D = channels(eta)
    tot = sum(v.sum() for v in ch.values())
    for g in groups: share[g].append(ch[g].sum() / tot)
    Dm = np.exp(np.mean(np.log(D)))
    Dc.append(Dm)
    sb.append(tot / rest_tot * Dm**2)       # surface brightness: flux / (solid angle shrinking as 1/D^2)
    rgb = sum(ch.values()); colour.append(rgb / rgb.max())
Dc = np.array(Dc); sb = np.array(sb)
np.savez("populations.npz", etas=etas, sb=sb, Dc=Dc, colour=np.array(colour), **{g.replace(" ", "_"): np.array(v) for g, v in share.items()})

fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"wspace": 0.3})
a.plot(etas, sb, color=ACCENT, lw=1.7, label="visible band (whole galaxy)")
a.plot(etas, Dc**4, color=REST, lw=1.2, ls="--", label=r"bolometric, $D^4$")
a.set_yscale("log"); a.set_xlim(-4, 4); a.set_ylim(1e-14, 1e8)
a.set_xlabel(r"rapidity $\eta$ (negative: receding)")
a.set_ylabel("surface brightness ÷ at rest")
a.set_title("(a) Brightness, head-on from Earth", loc="left")
a.legend(frameon=False, loc="lower right")
bottom = np.zeros_like(etas)
for g in groups:
    v = np.array(share[g]); b.fill_between(etas, bottom, bottom + v, color=gcol[g], alpha=0.85, lw=0, label=g); bottom += v
b.set_xlim(-4, 4); b.set_ylim(0, 1)
b.set_xlabel(r"rapidity $\eta$ (negative: receding)")
b.set_ylabel("share of visible light")
b.set_title("(b) Who supplies the light", loc="left")
b.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
# colour strip
for eta, c in zip(etas, colour):
    pass
fig.savefig(str(FIGS / "populations.pdf"))
for eta in [-4, -3, -2, -1, 0, 1, 2, 3, 4]:
    k = np.argmin(abs(etas - eta))
    print(f"eta {eta:+d}: D {Dc[k]:.4g}  SB {sb[k]:.3g}  D^4 {Dc[k]**4:.3g}  young {share['young population'][k]:.3f} bulge {share['bulge and nucleus'][k]:.3f} disc {share['old disc'][k]:.3f}  rgb {np.round(255*srgb_encode(colour[k]))}")
