"""Scene 10's comparisons: the Latency Method (telescope_view) against the Aberration Method (ship_view) through the
bridge O = (-gamma v t, 0, -b) in A's axes, velocity -v x, mapped to the model's axes by the disc basis M; A's camera
and exposure used for both."""
import numpy as np
import gcore
A = gcore.A; KPC = gcore.KPC


def pair(eta, b_ly, tilt, turn, t, aim_dir, fov, w, h):
    beta, gamma = np.tanh(eta), np.cosh(eta)
    M = A.disc_basis(tilt, turn)
    O_m = M @ np.array([-gamma * beta * t, 0.0, -b_ly]) / KPC
    v_m = M @ np.array([-1.0, 0, 0])
    _, i0 = gcore.telescope_view(eta, (tilt, turn), t, w, h, fov, b_kpc=b_ly / KPC, log_e="pixels", aim=aim_dir)
    if aim_dir is None:
        c_e = A.scene_positions(np.zeros((1, 3)), t, b_ly, beta, True, True)[0][0]; f = c_e / np.linalg.norm(c_e)
    else:
        f = np.asarray(aim_dir, float)
    f, r, u = A.look_basis(f, -A.YHAT)
    imA, iA = gcore.telescope_view(eta, (tilt, turn), t, w, h, fov, b_kpc=b_ly / KPC, log_e=i0["log_e"], aim=f)
    imB, iB = gcore.ship_view(eta, O_m, v_m, w, h, fov, log_e=i0["log_e"], basis=(M @ f, M @ r, M @ u))
    return imA, iA, imB, iB, dict(dist_kpc=float(np.linalg.norm(O_m)))


def stats(a, b):
    d = np.abs(a - b)
    return dict(max255=float(d.max() * 255), mean255=float(d.mean() * 255), corr=float(np.corrcoef(a.ravel(), b.ravel())[0, 1]))


if __name__ == "__main__":
    for name, args in [("closest approach", (2.0, 100 * KPC, 90, 0, 0.0, None, 30)),
                       ("fly-through t=-3 kyr ahead", (1.5, 1e3, 32, 0, -3e3, (-1, 0, 0), 150)),
                       ("fly-through t=-3 kyr behind", (1.5, 1e3, 32, 0, -3e3, (1, 0, 0), 150))]:
        a, ia, b, ib, x = pair(*args, 900, 600)
        print(name, {k: round(v, 6) for k, v in stats(a, b).items()}, "log_e", round(ia["log_e"], 2), "galaxy-frame distance kpc", round(x["dist_kpc"], 3))
