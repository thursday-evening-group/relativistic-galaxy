"""Test a cancellation-free form of B's shader in float32.
D = gamma (1 + beta mu) = gamma [ (1 - beta) + beta (1 + mu) ],  1 + mu = |n + vhat|^2 / 2,
with 1 - beta = 2 / (e^{2 eta} + 1) computed in double precision and passed as a uniform.
Aberrated direction from its parallel and perpendicular parts:
n'_par = (mu + beta) / (1 + beta mu),  mu + beta = (1 + mu) - (1 - beta);  n'_perp = (n - mu vhat) / (gamma (1 + beta mu))."""
from pathlib import Path as _P
_HERE = _P(__file__).resolve().parent
_REPO = _HERE.parent
(_HERE / "out").mkdir(exist_ok=True)
import sys, numpy as np
sys.path.insert(0, str(_REPO / "latency-method")); sys.path.insert(0, str(_HERE))
import relativistic_galaxy_flyby as A
from galaxy_model import build_galaxy
from xcheck_stars import CASES, setup, run_A, KPC

def run_B_stable(s, xyz, lnA, lnT, table):
    f = lambda a: np.asarray(a, dtype=np.float32)
    pos, uObs, uVhat = f(xyz), f(s["O_m"]), f(s["vhat_m"])
    uBeta, uGamma, uOmb = f(s["beta"]), f(s["gamma"]), f(2.0 / (np.exp(2 * s["eta"]) + 1.0))
    d = pos - uObs
    r2 = np.einsum("ij,ij->i", d, d)
    n = d / np.sqrt(r2)[:, None]
    s1 = n + uVhat
    onePlusMu = f(0.5) * np.einsum("ij,ij->i", s1, s1)          # 1 + mu, accurate when n ~ -vhat
    mu = onePlusMu - f(1)
    q = uOmb + uBeta * onePlusMu                                  # 1 + beta mu, no cancellation
    D = uGamma * q
    par = (onePlusMu - uOmb) / q                                  # (mu + beta) / (1 + beta mu)
    perp = (n - mu[:, None] * uVhat) / D[:, None]
    npr = par[:, None] * uVhat + perp
    lnD = np.log(D)
    lnBase = f(lnA) - np.log(r2 + f(0.03 ** 2)) - f(2) * lnD
    lut = table.table.astype(np.float32)
    x = np.clip((f(lnT) + lnD - table.LNT0) / table.step, 0, table.N - 1.001)
    i = x.astype(np.int64); fr = (x - i)[:, None]
    lnF = lnBase[:, None] + lut[i] * (1 - fr) + lut[i + 1] * fr
    return np.asarray(npr, float), np.asarray(D, float), np.asarray(lnF, float), np.sqrt(np.asarray(r2, float))

xyz, lnA, lnT, _ = build_galaxy(1_000_000)
table = A.ChannelTable(A.VISIBLE)
print(f"{'case':22s} {'max angle':>11s} {'max |dD/D|':>11s} {'max dlnF':>10s}   (float32, stable form)")
for case in CASES:
    s = setup(case)
    uA, DA, lnFA, distA = run_A(s, xyz, lnA, lnT, table)
    nB, DB, lnFB, rB = run_B_stable(s, xyz, lnA, lnT, table)
    nB_A = nB @ s["M"]; nB_A /= np.linalg.norm(nB_A, axis=1)[:, None]
    ang = 2 * np.arcsin(np.clip(np.linalg.norm(uA - nB_A, axis=1) / 2, 0, 1))
    dlnF = np.abs(lnFA - lnFB + 2 * np.log(KPC))[rB >= 1.0]
    print(f"{s['name']:22s} {ang.max():11.2e} {np.abs(DA/DB-1).max():11.2e} {dlnF.max():10.2e}")
