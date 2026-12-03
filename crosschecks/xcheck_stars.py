"""Star-by-star cross-check of the two galaxy demonstrations' telescope views.

A: Relativistic Galaxy Fly-By (observer frame): contraction + light delay, relativistic_galaxy_flyby.py.
B: Relativistic Andromeda (galaxy frame): aberration + Doppler, the vertex shader of relativistic_andromeda.html,
   transcribed line for line below, in float64 and in float32 (as the GPU computes it).

Bridge: A's observation event (observer at the origin, observer time t) is, in the galaxy's rest frame,
an observer at O = (-gamma v t, 0, -b) from the centre (A's axes), moving with velocity -v x.
A's disc orientation matrix M (rows: the model's x, y, z axes in A's axes) carries A's axes to the
model's: m = M a, and back: a = M^T m.
"""
from pathlib import Path as _P
_HERE = _P(__file__).resolve().parent
_REPO = _HERE.parent
(_HERE / "out").mkdir(exist_ok=True)
import sys
import numpy as np

sys.path.insert(0, str(_REPO / "latency-method"))
import relativistic_galaxy_flyby as A
from galaxy_model import build_galaxy

KPC = A.KPC_LY
SOFT2 = 0.03 ** 2                       # B's uSoft2, kpc^2

CASES = [  # name, eta, b (ly), tilt, turn, ("theta", deg) or ("time", yr)
    ("At rest",              0.0, 100 * KPC, 90.0, 0.0, ("time", 0.0)),
    ("Fly-by, seen at 25°",  2.0, 100 * KPC, 90.0, 0.0, ("theta", 25.0)),
    ("Penrose–Terrell",      2.0, 100 * KPC,  0.0, 0.0, ("theta", 90.0)),
    ("Faster than light",    2.0, 100 * KPC, 90.0, 0.0, ("time", 0.0)),
    ("Crescent",             5.0, 50e3,      90.0, 0.0, ("theta", 90.0)),
]


def setup(case):
    name, eta, b, tilt, turn, (kind, x) = case
    beta, gamma = np.tanh(eta), np.cosh(eta)
    t = 0.0 if eta == 0 else (x if kind == "time" else A.t_of_theta(np.radians(x), b, beta))
    M = A.disc_basis(tilt, turn)
    O_A = np.array([-gamma * beta * t, 0.0, -b])          # observer, galaxy rest frame, A's axes (ly)
    return dict(name=name, eta=eta, beta=beta, gamma=gamma, b=b, t=t, M=M,
                O_m=M @ O_A / KPC, vhat_m=M @ np.array([-1.0, 0.0, 0.0]))


def run_A(s, xyz, lnA, lnT, table):
    rho = (xyz @ s["M"]) * KPC
    r_e, p = A.scene_positions(rho, s["t"], s["b"], s["beta"])
    dist = np.linalg.norm(r_e, axis=1)
    D = A.doppler(r_e, s["beta"]) if s["beta"] > 0 else np.ones(len(dist))
    u = r_e / dist[:, None]
    lnF = lnA[:, None] - 2 * np.log(np.maximum(dist, 1.0))[:, None] + table(lnT + np.log(D))
    return u, D, lnF, dist


def run_B(s, xyz, lnA, lnT, table, dtype):
    """B's vertex shader: lines 618-633 of relativistic_andromeda.html."""
    f = lambda a: np.asarray(a, dtype=dtype)
    pos, uObs, uVhat = f(xyz), f(s["O_m"]), f(s["vhat_m"])
    uBeta, uGamma = f(s["beta"]), f(s["gamma"])
    d = pos - uObs
    r2 = np.einsum("ij,ij->i", d, d)
    n = d / np.sqrt(r2)[:, None]
    mu = n @ uVhat
    D = uGamma * (f(1) + uBeta * mu)
    npr = (n + ((uGamma - f(1)) * mu + uGamma * uBeta)[:, None] * uVhat) / D[:, None]
    lnD = np.log(D)
    lnBase = f(lnA) - np.log(r2 + f(SOFT2)) - f(2) * lnD
    lut = table.table.astype(np.float32) if dtype == np.float32 else table.table      # B's LUT is a Float32Array
    x = np.clip((f(lnT) + lnD - table.LNT0) / table.step, 0, table.N - 1.001)
    i = x.astype(np.int64); fr = (x - i)[:, None]
    lnF = lnBase[:, None] + lut[i] * (1 - fr) + lut[i + 1] * fr
    return np.asarray(npr, float), np.asarray(D, float), np.asarray(lnF, float), np.sqrt(np.asarray(r2, float))


def main():
    xyz, lnA, lnT, _ = build_galaxy(1_000_000)
    table = A.ChannelTable(A.VISIBLE)
    print(f"{len(lnT)} stars; visible band\n")
    hdr = f"{'case':22s} {'prec':>5s} {'max angle':>11s} {'median':>10s} {'max |dD/D|':>11s} {'max dlnF':>10s} {'max | |r_e|/(D r) - 1 |':>24s}"
    print(hdr); print("-" * len(hdr))
    rows = []
    for case in CASES:
        s = setup(case)
        uA, DA, lnFA, distA = run_A(s, xyz, lnA, lnT, table)
        for dtype, tag in ((np.float64, "f64"), (np.float32, "f32")):
            nB, DB, lnFB, rB = run_B(s, xyz, lnA, lnT, table, dtype)
            nB_A = nB @ s["M"]                                   # model axes -> A's axes
            nB_A /= np.linalg.norm(nB_A, axis=1)[:, None]
            ang = 2 * np.arcsin(np.clip(np.linalg.norm(uA - nB_A, axis=1) / 2, 0, 1))
            dD = np.abs(DA / DB - 1)
            # A's flux uses ly, B's kpc: the difference must be the constant -2 ln(KPC_LY)
            dlnF = np.abs(lnFA - lnFB + 2 * np.log(KPC))
            near = rB < 1.0                                       # stars within 1 kpc: B's softening matters
            dlnF_far = dlnF[~near].max()
            dr = np.abs(distA / (DB * rB * KPC) - 1)
            rows.append((s["name"], tag, ang.max(), np.median(ang), dD.max(), dlnF_far, dr.max()))
            print(f"{s['name']:22s} {tag:>5s} {ang.max():11.2e} {np.median(ang):10.2e} {dD.max():11.2e} {dlnF_far:10.2e} {dr.max():24.2e}"
                  + (f"   ({near.sum()} stars < 1 kpc excluded from dlnF)" if near.any() else ""))
        th = np.degrees(np.arccos(np.clip(-(uA @ [1, 0, 0]).mean(), -1, 1)))
        print(f"{'':22s}  (D from {DA.min():.4g} to {DA.max():.4g}; centre seen at "
              f"{np.degrees(A.centre_seen(s['t'], s['b'], s['beta'])[0]) if s['beta'] > 0 else 90:.2f} deg)")
    np.save(str(_HERE / "out" / "rows.npy"), np.array(rows, dtype=object), allow_pickle=True)


if __name__ == "__main__":
    main()
