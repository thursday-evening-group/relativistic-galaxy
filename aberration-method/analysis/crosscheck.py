from pathlib import Path
"""Cross-check: rest-frame aberration versus the manuscript's latency method, star by star."""
import numpy as np
from relgal_core import *

xyz, lnA, lnT, parts = load_galaxy(str(Path(__file__).resolve().parents[2] / "latency-method/analysis/galaxy_snapshot.npz"))
e = earth_direction()
def unit(a): a = np.asarray(a, float); return a / np.linalg.norm(a)
cases = [
    ("From Earth, approaching", e * 765, -e, 2.0),
    ("From Earth, receding", e * 765, e, 2.0),
    ("Passing by at 90 kpc", None, None, 2.0),
    ("Diving through the disc", None, None, 1.5),
    ("Inside the disc, oblique", np.array([8.0, -3.0, 0.4]), unit([-0.3, 1.0, 0.5]), 4.0),
    ("Slow, from Earth", e * 765, unit(-e + 0.3 * np.cross(e, [0, 0, 1])), 0.01),
]
def obs_from(incl, az, dist):
    i, a = np.radians(incl), np.radians(az)
    return dist * np.array([np.sin(i) * np.cos(a), np.sin(i) * np.sin(a), np.cos(i)])
# flyby preset: 90 kpc, incl 60, az -90, theta = 90 along the rest view's horizontal (cameraBasis right0)
def right0(f):
    hint = np.array([0, 0, 1.0]) if abs(f[2]) < 0.995 else np.array([0, 1.0, 0])
    up0 = unit(hint - f * (hint @ f)); return unit(np.cross(f, up0))
O = obs_from(60, -90, 90); toC = unit(-O); cases[2] = (cases[2][0], O, right0(toC), 2.0)
O = obs_from(32, -70, 45); toC = unit(-O); cases[3] = (cases[3][0], O, toC, 1.5)

print(f"{'case':28s} {'eta':>5s} {'max angle (rad)':>16s} {'max |dD|/D':>12s} {'max | |re|/(D r) - 1 |':>22s}")
rows = []
for name, O, vhat, eta in cases:
    beta, gamma = rapidity_to(eta)
    d = xyz - O; r = np.linalg.norm(d, axis=1); n = d / r[:, None]
    n_obs, D = aberrate(n, vhat, beta, gamma)
    re, D_lat = latency_method(xyz, O, vhat, beta, gamma)
    n_lat = re / np.linalg.norm(re, axis=1)[:, None]
    ang = np.arccos(np.clip(np.einsum("ij,ij->i", n_obs, n_lat), -1, 1))
    # better-conditioned small-angle measure
    ang = 2 * np.arcsin(np.clip(np.linalg.norm(n_obs - n_lat, axis=1) / 2, 0, 1))
    dD = np.abs(D_lat / D - 1)
    dr = np.abs(np.linalg.norm(re, axis=1) / (D * r) - 1)
    rows.append((name, eta, ang.max(), dD.max(), dr.max(), D.min(), D.max()))
    print(f"{name:28s} {eta:5.2f} {ang.max():16.2e} {dD.max():12.2e} {dr.max():22.2e}   D in [{D.min():.4g}, {D.max():.4g}]")
np.save("crosscheck_rows.npy", np.array(rows, dtype=object), allow_pickle=True)
