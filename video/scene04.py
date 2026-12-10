"""Scene 4, Contraction alone: the picture nobody can take. The contraction switch turns on and the grid's second
column fills in, each object as it is named, the speed rising from rest to 96% of light; then the column is marked
as a picture no camera can take."""
import numpy as np

import gridview as G
import gvtk as V
from gvtk import W, H, ramp, window, Overlay, caption, FG, MUTED, ACCENT, LINE

PARAS = [
    "OK, we will now switch on just one effect, the Lorentz contraction. We will leave latency off. We will also "
    "leave the Doppler effect switched off, so there will be no change in colour or brightness. What we see is that "
    "the ball is squeezed to roughly one quarter of its rest length. The same is true for the galaxy facing us. The "
    "galaxy seen side-on changes the least: its disc is already quite thin, and gets thinner.",
    "The contraction is real, but there is a hitch: no camera can take a picture of this type. A camera doesn't "
    "register where things are at one instant. What it registers is the light that arrives at its position at one "
    "instant, when the shutter is open.",
]
NARR = V.Narration("4", PARAS)
C = NARR.cue
T = dict(
    first=C("OK, we will now"), ball=C("the ball is squeezed"), facing=C("The same is true"),
    sideon=C("The galaxy seen side-on"), real=C("The contraction is real"),
    nocamera=C("no camera can"), register=C("A camera doesn't"), records=C("What it registers"), brings=C("when the shutter is open"),
    end=NARR.duration,
)
# Read straight off the 10 Dec take, where the recogniser's matching lands a word or two early.
T.update(sideon=30.4, register=48.3, records=52.6)
GAMMA = float(np.cosh(G.ETA))
SWITCH_X, SWITCH_Y = 1180, 968


def switches(ov, a, con=1.0, dl=0.0):
    """A compact strip of the switches under the grid: the two geometric ones, and the Doppler shift, off until scene 7."""
    if a <= 0:
        return
    for k, (name, on) in enumerate((("Lorentz contraction", con), ("light-travel delay (latency)", dl), ("Doppler shift", 0.0))):
        x = 560 + 520 * k
        ov.box((x, SWITCH_Y - 20, x + 34, SWITCH_Y + 14), fill=None, outline=(150, 158, 175), alpha=a, radius=6, width=3)
        if on > 0:
            ov.box((x, SWITCH_Y - 20, x + 34, SWITCH_Y + 14), fill=ACCENT, alpha=a * on, radius=6)
            ov.line((x + 8, SWITCH_Y - 3, x + 15, SWITCH_Y + 5, x + 27, SWITCH_Y - 12), (20, 22, 30), a * on, 4)
        ov.text((x + 52, SWITCH_Y - 3), name, 30, "Medium", FG if on > 0.5 else MUTED, a, anchor="lm")


CAP_Y = H - 38


def no_camera_tag(ov, col, a, text="no camera\ncan take this"):
    """A red tag over a grid column whose picture no real camera could take (scenes 4 and 5)."""
    if a <= 0:
        return
    x = G.cx(col) + G.PW // 2
    ov.box((x - 150, G.Y0 - 100, x + 150, G.Y0 - 6), fill=V.PANEL, outline=(208, 69, 58), alpha=a, radius=12, width=3)
    ov.text((x, G.Y0 - 53), text, 26, "SemiBold", (236, 122, 111), a, anchor="mm", spacing=4)


def frame(t):
    img = V.blank()
    ov = Overlay()
    a_grid = 1.0
    # the second column: each object as it is named, the speed rising from rest
    fills = []
    for key in ("ball", "facing", "sideon"):
        fa, eta = G.morph(t, T[key], 2.2)
        fills.append((fa, eta))
    t2 = ramp(t, T["first"], T["first"] + 0.6)
    G.draw(img, ov, a_grid, title_a=(1, 0.85 + 0.15 * t2, 0.85, 0.85),
           fill=[[(1, 0.0)] * 3, fills, [(0, 0.0)] * 3, [(0, 0.0)] * 3],
           accent=1 if t < T["brings"] else 2)
    switches(ov, a_grid * (1 - ramp(t, T["brings"] + 1.0, T["brings"] + 1.6)), con=ramp(t, T["first"], T["first"] + 0.5))
    # the "no camera" mark on the second column
    no_camera_tag(ov, 1, a_grid * window(t, T["nocamera"], T["end"] + 1, 0.5))

    caption(ov, t, T["ball"] + 0.6, T["sideon"] - 0.2, f"Squeezed to {1 / GAMMA:.2f} of the width", y=CAP_Y)
    caption(ov, t, T["sideon"] + 0.3, T["real"] - 0.2, "Side-on, the disc is already thin: it gets thinner still", y=CAP_Y)
    caption(ov, t, T["real"] + 0.2, T["nocamera"] - 0.4, "The contraction is real: it is what we would measure at one instant of our time", y=CAP_Y, size=34)
    caption(ov, t, T["register"], T["records"] - 0.2, "A camera doesn't register where things are at one instant", y=CAP_Y)
    caption(ov, t, T["records"], T["end"], "A camera records the light that arrives at one instant", color=ACCENT, y=CAP_Y)
    return ov.apply(img)


if __name__ == "__main__":
    import sys
    import scene04 as me
    if sys.argv[1] == "stills":
        V.render(me, "out/s04", frames=[float(x) for x in sys.argv[2:]])
    elif sys.argv[1] == "cues":
        for k, v in T.items():
            print(f"{k:10s} {v:7.2f}")
    else:
        V.render(me, sys.argv[1])
