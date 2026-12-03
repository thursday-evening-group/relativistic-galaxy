"""The Latency Method's interface pieces, drawn for the video: the readouts panel and the timeline."""
import numpy as np

import gcore
import gvtk as V
from gvtk import FG, MUTED, ACCENT, LINE

A = gcore.A
M0, M1, M2 = (111, 151, 232), (108, 196, 111), (236, 122, 111)        # the timeline's marks, as the demo (dark)


def readouts(ov, x, y, rows, alpha, highlight=(), w=520, rowh=50, title=None):
    """A readouts panel: rows = [(label, value)]; labels in `highlight` are outlined and their values in accent."""
    if alpha <= 0:
        return
    h = 30 + rowh * len(rows) + (40 if title else 0)
    ov.box((x, y, x + w, y + h), fill=V.PANEL, outline=LINE, alpha=alpha, radius=14)
    yy = y + 20
    if title:
        ov.text((x + 26, yy + 12), title, 22, "SemiBold", MUTED, alpha, anchor="lm")
        yy += 40
    for label, value in rows:
        hl = label in highlight
        if hl:
            ov.box((x + 10, yy + 2, x + w - 10, yy + rowh - 4), fill=(40, 34, 28), outline=ACCENT, alpha=alpha, radius=10, width=2)
        ov.text((x + 26, yy + rowh / 2), label, 26, "Regular", FG if hl else MUTED, alpha, anchor="lm")
        ov.text((x + w - 26, yy + rowh / 2), value, 28, "SemiBold" if hl else "Medium", ACCENT if hl else FG, alpha, anchor="rm")
        yy += rowh


def fmt_k(T):
    return f"{T:,.0f} K".replace(",", " ")


def fmt_years(t):
    a = abs(t)
    s = "−" if t < 0 else ""
    if a >= 1e6:
        return f"{s}{a / 1e6:.2f} Myr"
    if a >= 1e3:
        return f"{s}{a / 1e3:.0f} kyr"
    return f"{s}{a:.0f} yr"


class Timeline:
    """The demo's timeline: upper scale the angle at which the centre is seen, lower scale the observer's time;
    marks at closest approach (blue), rest-frame colours (green), seen beside us (red)."""

    def __init__(self, x, y, w, eta=2.0, b_ly=100 * gcore.KPC, th0=5.0, th1=150.0,
                 ticks=(5, 10, 15, 20, 30, 40, 60, 90, 120, 150)):
        self.x, self.y, self.w = x, y, w
        self.beta = float(np.tanh(eta)); self.eta = eta; self.b = b_ly
        self.t0 = A.t_of_theta(np.radians(th0), b_ly, self.beta)
        self.t1 = A.t_of_theta(np.radians(th1), b_ly, self.beta)
        self.ticks = ticks

    def X(self, t):
        return self.x + (t - self.t0) / (self.t1 - self.t0) * self.w

    def t_of(self, theta):
        return A.t_of_theta(np.radians(theta), self.b, self.beta)

    def draw(self, ov, alpha, t_now=None, scale=1.0, big=False):
        if alpha <= 0:
            return
        s = scale
        y = self.y
        fs = int(22 * s)
        ov.line((self.x, y, self.x + self.w, y), (70, 78, 95), alpha, int(6 * s))
        if t_now is not None:
            ov.line((self.x, y, self.X(t_now), y), ACCENT, alpha, int(6 * s))
        last = -1e9
        for th in self.ticks:
            xx = self.X(self.t_of(th))
            ov.line((xx, y - 34 * s, xx, y - 20 * s), MUTED, alpha, 2)
            label = f"{th}°"
            tw, _ = ov.textsize(label, fs, "Medium")
            if xx - tw / 2 > last + 6:
                ov.text((xx, y - 46 * s), label, fs, "Medium", MUTED, alpha, anchor="mb")
                last = xx + tw / 2
        # time scale below
        span = self.t1 - self.t0
        step = 10 ** np.floor(np.log10(span / 4))
        step *= 2 if span / step > 12 else 1
        last = -1e9
        for tt in np.arange(np.ceil(self.t0 / step) * step, self.t1 + 1, step):
            xx = self.X(tt)
            ov.line((xx, y + 20 * s, xx, y + 32 * s), MUTED, alpha, 2)
            label = fmt_years(tt) if abs(tt) > 1 else "0 yr"
            tw, _ = ov.textsize(label, fs, "Regular")
            if xx - tw / 2 > last + 8:
                ov.text((xx, y + 44 * s), label, fs, "Regular", MUTED, alpha, anchor="mt")
                last = xx + tw / 2
        th0 = np.degrees(np.arccos(np.tanh(self.eta / 2)))
        for tt, col in ((0.0, M0), (self.t_of(th0), M1), (self.b, M2)):
            xx = self.X(tt)
            ov.line((xx, y - 16 * s, xx, y + 16 * s), col, alpha, int(4 * s))
        if t_now is not None:
            xx = self.X(t_now)
            ov.d.ellipse((xx - 12 * s, y - 12 * s, xx + 12 * s, y + 12 * s), fill=tuple(ACCENT) + (int(255 * alpha),))
