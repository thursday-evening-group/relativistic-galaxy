"""The video's ball (ray traced, far away) against the Latency Method's ball (relativistic_galaxy_flyby.Ball):
every grid point the Latency Method draws, projected, must land where the ray tracer finds that same surface point."""
import sys
import numpy as np, gcore as G
A = G.A
ball = A.Ball(A.Galaxy(1000))
for eta in (1.0, 2.0, 3.0):
    v = float(np.tanh(eta))
    for mode in ("nothing", "contraction", "latency", "camera"):
        con, dl = G.MODES[mode]
        b = 1e7 * G.KPC                          # far away: 10 Gpc, the ball 20 kpc
        t = G.t_seen(90.0, b, v, dl)
        r_e, _ = A.scene_positions(ball.xyz_kpc * G.KPC, t, b, v, con, dl)
        c_e = A.scene_positions(np.zeros((1, 3)), t, b, v, con, dl)[0][0]
        vis = ~A.hidden_faces(ball.normal, r_e, v, con, dl)
        dc = np.linalg.norm(c_e); f, right, up = A.look_basis(c_e / dc, -A.YHAT)
        u = r_e / np.linalg.norm(r_e, axis=1)[:, None]
        X = (u @ right) / (u @ f) * dc / G.KPC / 20.0     # in units of R; right = +x = the motion
        Y = (u @ up) / (u @ f) * dc / G.KPC / 20.0        # up = -y
        # ray tracer (units R = 1), camera along +z toward us: its normal (nx, ny, nz) with nz toward the camera
        Gm = np.cosh(eta) if con else 1.0; V = v if dl else 0.0
        a = Gm * Gm * V * V + 1; bq = -Gm * Gm * V * X; c = Gm * Gm * X * X + Y * Y - 1
        disc = bq * bq - a * c
        z = (-bq + np.sqrt(np.clip(disc, 0, None))) / a
        n_rt = np.stack([Gm * (X - V * z), Y, z], 1)
        # the Latency Method's normal in the same axes: x same, y -> screen up = -y, toward the camera = -z
        n_lm = np.stack([ball.normal[:, 0], -ball.normal[:, 1], -ball.normal[:, 2]], 1)
        err = np.linalg.norm(n_rt[vis] - n_lm[vis], axis=1)
        print(f"eta {eta}, {mode:12s}: {vis.sum():6d} visible points, outside the traced outline {int((disc[vis] < -1e-6).sum())}, "
              f"max normal mismatch {err.max():.1e}")
