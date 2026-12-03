"""The synthetic Andromeda, ported line for line from the browser demo's buildGalaxy().

The browser and Python versions draw the same random numbers in the same order
(mulberry32, seed 31), so they build the same galaxy, point for point, apart
from the last bits of floating-point rounding. Positions are in kiloparsecs, in
the galaxy's rest frame, with the disc in the x-y plane.
"""
import math
import numpy as np

DEG = math.pi / 180


class Mulberry32:
    """The browser's random-number generator, reproduced with 32-bit unsigned arithmetic."""

    def __init__(self, seed):
        self.seed = seed & 0xFFFFFFFF

    def __call__(self):
        self.seed = (self.seed + 0x6D2B79F5) & 0xFFFFFFFF
        s = self.seed
        t = ((s ^ (s >> 15)) * (1 | s)) & 0xFFFFFFFF
        t = ((t + (((t ^ (t >> 7)) * (61 | t)) & 0xFFFFFFFF)) & 0xFFFFFFFF) ^ t
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296.0


def _norm(a):
    n = math.sqrt(a[0] ** 2 + a[1] ** 2 + a[2] ** 2)
    return [a[0] / n, a[1] / n, a[2] / n]


def _camera_basis(f):
    hint = [0.0, 0.0, 1.0]
    if abs(sum(h * x for h, x in zip(hint, f))) > 0.995:
        hint = [0.0, 1.0, 0.0]
    d = sum(h * x for h, x in zip(hint, f))
    up0 = _norm([hint[i] - f[i] * d for i in range(3)])
    right0 = _norm([f[1] * up0[2] - f[2] * up0[1], f[2] * up0[0] - f[0] * up0[2], f[0] * up0[1] - f[1] * up0[0]])
    return f, right0, up0


def build_galaxy(N=1_000_000):
    """Return (xyz in kpc, ln A, ln T, parts) exactly as the browser builds them."""
    rnd = Mulberry32(31)
    log, exp, sqrt, cos, sin, pi = math.log, math.exp, math.sqrt, math.cos, math.sin, math.pi

    def gauss():
        u = 0.0
        while u == 0.0:
            u = rnd()
        return sqrt(-2 * log(u)) * cos(2 * pi * rnd())

    def laplace():
        sgn = 1 if rnd() < 0.5 else -1
        return sgn * -log(1 - rnd())

    def iso():
        z = 2 * rnd() - 1
        p = 2 * pi * rnd()
        s = sqrt(1 - z * z)
        return (s * cos(p), s * sin(p), z)

    def pareto(alpha, lo, hi):
        while True:
            L = lo * (1 - rnd()) ** (-1 / alpha)
            if L <= hi:
                return L

    def lognorm(s):
        return exp(s * gauss())

    def plummer(a):
        while True:
            u = rnd()
            r = 0.0 if u == 0.0 else a / sqrt(u ** (-2 / 3) - 1)     # JavaScript: a / Infinity = 0
            if r < 20 * a:
                return r

    X = np.zeros(N); Y = np.zeros(N); Z = np.zeros(N); lnT = np.zeros(N); L = np.zeros(N)
    st = {"n": 0}
    parts = []

    def put(x, y, z, T, lum):
        n = st["n"]
        if n >= N:
            return
        X[n], Y[n], Z[n], lnT[n], L[n] = x, y, z, log(T), lum
        st["n"] = n + 1

    def component(count, share, gen):
        start = st["n"]
        for _ in range(count):
            gen()
        s = L[start:st["n"]].sum()
        L[start:st["n"]] *= share / s

    def mark(name):
        parts.append((name, st["n"]))

    frac = lambda f: int(math.floor(f * N + 0.5))          # JavaScript's Math.round
    clampT = lambda T, lo, hi: min(hi, max(lo, T))

    inc, az = 77 * DEG, -90 * DEG
    earth_f, earth_right0, earth_up0 = _camera_basis(_norm([-sin(inc) * cos(az), -sin(inc) * sin(az), -cos(inc)]))

    # bulge
    def bulge():
        while True:
            s = sqrt(rnd())
            r = 0.85 * s / (1 - s)
            if not r > 10:
                break
        d = iso()
        giant = rnd() < 0.04
        T = 4380 + 200 * gauss() - 180 * exp(-r / 0.5)
        if giant:
            T = 3700 + 400 * rnd()
        put(r * d[0], 0.9 * r * d[1], 0.72 * r * d[2], clampT(T, 3400, 5400), lognorm(0.35) * (12 if giant else 1))
    component(frac(0.255), 0.36, bulge); mark("bulge")

    def nucleus():
        r = plummer(0.012)
        d = iso()
        put(r * d[0], r * d[1], 0.8 * r * d[2], clampT(4550 + 150 * gauss(), 4000, 5200), lognorm(0.3))
    component(frac(0.01), 0.012, nucleus); mark("nucleus")

    PITCH = math.tan(9 * DEG)
    arm_phase = lambda R: log(R / 4.5) / PITCH

    def old_disc():
        while True:
            prod = rnd() * rnd()
            if prod == 0.0:                                        # JavaScript: R = Infinity, rejected
                continue
            R = -5.0 * log(prod)
            if R > 28:
                continue
            phi = 2 * pi * rnd()
            arm = 1 + 0.28 * cos(2 * (phi - arm_phase(max(R, 1))))
            inner = 0.35 + 0.65 * R / 2.5 if R < 2.5 else 1
            if rnd() * 1.28 < arm * inner:
                break
        z = laplace() * (0.22 + 0.025 * R)
        if R > 17:
            z += 0.7 * (R - 17) / 10 * sin(phi + 0.6)
        giant = rnd() < 0.03
        T = 4300 + 2200 * rnd() ** 1.7 + 350 * (R / 20)
        if giant:
            T = 3600 + 500 * rnd()
        put(R * cos(phi), R * sin(phi), z, clampT(T, 3300, 8000), lognorm(0.4) * (10 if giant else 1))
    component(frac(0.44), 0.42, old_disc); mark("old disc")

    # young population: OB associations
    NCL, cl = 2200, []
    i = 0
    while i < NCL:
        u = rnd()
        if u < 0.45:
            phi = 2 * pi * rnd(); R = 10.2 + 0.9 * gauss()
            x = R * cos(phi) + 0.6; y = 0.92 * R * sin(phi) - 0.4
            if rnd() > 0.45 + 0.55 * (0.5 + 0.5 * cos(phi - 0.8)):
                continue
        elif u < 0.92:
            t = 2.8 * pi * rnd(); R = 4.5 * exp(PITCH * t); phi = t + (0 if rnd() < 0.5 else pi)
            x = R * cos(phi) + 0.45 * gauss(); y = R * sin(phi) + 0.45 * gauss()
            if R > 17:
                continue
        else:
            phi = 2 * pi * rnd(); R = 1.6 + 0.18 * gauss()
            x = R * cos(phi) + 0.25; y = 0.8 * R * sin(phi)
        size = 0.05 * lognorm(0.7)
        w = pareto(1.2, 1, 80)
        cl.append((x, y, size, w))
        i += 1
    cum = np.cumsum([c[3] for c in cl]); acc = float(cum[-1])

    def pick_cluster():
        t = rnd() * acc
        lo, hi = 0, NCL - 1
        while lo < hi:
            mid = (lo + hi) >> 1
            if cum[mid] < t:
                lo = mid + 1
            else:
                hi = mid
        return cl[lo]

    def young():
        c = pick_cluster()
        field = rnd() < 0.3
        s = 0.7 if field else c[2]
        x = c[0] + s * gauss(); y = c[1] + s * gauss(); z = 0.06 * gauss()
        u = rnd(); boost = 1
        if u < 0.66:
            T = 9000 * (28000 / 9000) ** rnd()
        elif u < 0.92:
            T = 6500 + 2500 * rnd()
        else:
            T = 3450 + 500 * rnd(); boost = 3
        put(x, y, z, T, pareto(1.7, 1, 400) * boost)
    component(frac(0.16), 0.17, young); mark("young population")

    def halo():
        while True:
            r = 2 * (1 - rnd()) ** -2
            if not r > 60:
                break
        d = iso()
        put(r * d[0], r * d[1], 0.8 * r * d[2], 4700 + 900 * rnd(), lognorm(0.5))
    component(frac(0.04), 0.025, halo); mark("stellar halo")

    NGC = 360; PER = max(4, int(math.floor(frac(0.0108) / NGC + 0.5)))
    start = st["n"]
    for _ in range(NGC):
        while True:
            r = 1.5 * (1 - rnd()) ** (-1 / 1.6)
            if not r > 35:
                break
        d = iso(); cx, cy, cz = r * d[0], r * d[1], 0.85 * r * d[2]
        lum = lognorm(0.7); T0 = 5200 + 350 * gauss()
        for _k in range(PER):
            rr = plummer(0.004); q = iso()
            put(cx + rr * q[0], cy + rr * q[1], cz + rr * q[2], clampT(T0 + 200 * gauss(), 4300, 6500), lum * lognorm(0.3))
    s = L[start:st["n"]].sum(); L[start:st["n"]] *= 0.008 / s
    mark("globular clusters")

    def sat(count, share, centre, a, axes, angle, Tm):
        ca, sa = cos(angle), sin(angle)
        ex = [earth_right0[k] * ca + earth_up0[k] * sa for k in range(3)]
        ey = [earth_right0[k] * -sa + earth_up0[k] * ca for k in range(3)]

        def gen():
            r = plummer(a); q = iso()
            p = [centre[k] + (ex[k] * (r * q[0] * axes[0]) + ey[k] * (r * q[1] * axes[1])) + earth_f[k] * (r * q[2] * axes[2])
                 for k in range(3)]
            put(p[0], p[1], p[2], clampT(Tm + 180 * gauss(), 3900, 5600), lognorm(0.35))
        component(count, share, gen)

    P32 = [earth_right0[k] * 1.5 + earth_up0[k] * -4.4 + earth_f[k] * -3 for k in range(3)]
    P205 = [earth_right0[k] * -2.6 + earth_up0[k] * 7.6 + earth_f[k] * 12 for k in range(3)]
    sat(frac(0.04), 0.025, P32, 0.11, [1, 0.78, 0.9], 0.3, 4550); mark("M32")
    sat(N - st["n"], 0.012, P205, 0.8, [1, 0.55, 0.8], -0.6, 4750); mark("NGC 205")

    n = st["n"]
    lnA = np.log(L[:n]) - 4 * lnT[:n] + 4 * log(5000) + log(1e6)
    xyz = np.stack([X[:n], Y[:n], Z[:n]], 1)
    return xyz, lnA, lnT[:n].copy(), parts
