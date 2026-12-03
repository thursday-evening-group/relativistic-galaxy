"""Python's hidden_faces against the rest-frame test, point by point: in the ball's frame the sphere is static and the
light runs straight from the point P' to the observer O' (at the reception event), so P' is seen iff n . (O' - P') > 0."""
from pathlib import Path as _P
_HERE = _P(__file__).resolve().parent
_REPO = _HERE.parent
(_HERE / "out").mkdir(exist_ok=True)
import sys, numpy as np
sys.path.insert(0, str(_REPO / "latency-method"))
import relativistic_galaxy_flyby as A
g = A.Galaxy(1000); ball = A.Ball(g)
KPC = A.KPC_LY
for eta in (0.5, 1.0, 2.0, 3.0, 5.0):
    beta, gam = np.tanh(eta), np.cosh(eta)
    for th in (10, 20, 40.4, 90, 130, 170):
        b = 100 * KPC
        t = A.t_of_theta(th * A.DEG, b, beta)
        r_e, p = A.scene_positions(ball.xyz_kpc * KPC, t, b, beta, True, True)
        hid = A.hidden_faces(ball.normal, r_e, beta, True, True)
        Oprime = np.array([-gam * beta * t, 0, 0]); C = np.array([0, 0, b])
        Pp = C + ball.xyz_kpc * KPC
        ref_hid = np.einsum("ij,ij->i", ball.normal, Oprime - Pp) <= 0
        mism = int((hid != ref_hid).sum())
        print(f"eta {eta}, seen at {th:5.1f} deg: visible {int((~hid).sum()):6d} of {len(hid)}, mismatches {mism}")
