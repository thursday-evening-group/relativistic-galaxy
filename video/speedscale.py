"""The star video's logarithmic speed scale (0.01 % to 100 % of light), redrawn for the galaxy video."""
import numpy as np

from gvtk import W, ramp, window, FG, MUTED, ACCENT

X0, X1 = 170, 1750
C_KMS = 299792.458


def xpos(frac):
    return X0 + (np.log10(frac) + 4) / 4 * (X1 - X0)


def draw(ov, t, a, Y, markers, grow=(None, None), hl_tick=None):
    """markers: (t_on, fraction of c, colour, label, km/s text, lift, dim) ; dim < 1 draws an earlier marker faintly."""
    if a <= 0:
        return
    g0, g1 = grow
    xe = X0 + (X1 - X0) * (ramp(t, g0, g1) if g0 is not None else 1.0)
    ov.d.line((X0, Y, xe, Y), fill=tuple(MUTED) + (int(255 * a),), width=4)
    for f, lab, kms in [(1e-4, "0.01%", "30 km/s"), (1e-3, "0.1%", "300 km/s"), (1e-2, "1%", "3 000 km/s"),
                        (1e-1, "10%", "30 000 km/s"), (1.0, "100%", "300 000 km/s")]:
        x = xpos(f)
        if x > xe + 1:
            continue
        hl = hl_tick(t, f) if hl_tick else 0
        col = ACCENT if hl > 0.5 else FG
        ov.d.line((x, Y - 14, x, Y + 14), fill=tuple(MUTED) + (int(255 * a),), width=3)
        ov.text((x, Y + 44), lab, 30, "SemiBold" if hl > 0.5 else "Medium", col, a, anchor="mm")
        ov.text((x, Y + 84), kms, 22, "Regular", MUTED, a, anchor="mm")
    ov.text((W // 2, Y + 135), "speed, as a percentage of the speed of light", 26, "Regular", MUTED, a, anchor="mm")
    for t_on, f, col, lab, kms, lift, dim in markers:
        m = a * ramp(t, t_on, t_on + 0.6) * dim
        if m <= 0:
            continue
        x = xpos(f)
        r = 14 if dim >= 1 else 9
        ov.d.ellipse((x - r, Y - r, x + r, Y + r), fill=tuple(col) + (int(255 * m),))
        ov.d.line((x, Y - r, x, Y + lift + 70), fill=tuple(col) + (int(150 * m),), width=2)
        ov.text((x, Y + lift + 30), lab, 26 if dim >= 1 else 22, "Medium", FG, m, anchor="mm", spacing=6)
        ov.text((x, Y + lift - 22 if "\n" in lab else Y + lift - 6), kms, 30 if dim >= 1 else 24, "SemiBold", col, m, anchor="mm")
