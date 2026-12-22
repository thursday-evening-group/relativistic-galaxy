"""Scene 7, Add the Doppler shift. The cold open's pass, now explained: the tilted galaxy with contraction, latency
and Doppler all on, in the fly-by layout (the whole path in 3D, Earth fixed), with two camera images: exposure
adjusted to keep it visible, and one fixed exposure (as in the cold open). The pass holds at about 16 degrees
(blue-white), at 40.4 (D = 1: the colours as at rest; the apparent rotation at its peak) and beside us (the bulge
gone, the arms the colour of sunlight), where the galaxy at rest is set beside it; then it recedes, redder and fainter."""
import os
from functools import lru_cache

import numpy as np
from scipy.interpolate import PchipInterpolator

import gcore
import gvtk as V
from gvtk import W, H, ramp, window, Overlay, caption, FG, MUTED, ACCENT, LINE

os.environ["MODE"] = "camera"                # contraction and latency on; this scene adds the Doppler shift
import test_pass as FLY                      # noqa: E402

PARAS = [
    "Now add the final ingredient, which is the Doppler effect, and watch the whole fly-by. We are now simulating "
    "what a real, physical camera would actually register. It is the fly-by you saw at the very start of this video.",
    "As the galaxy approaches it is very bright, with a blue-white color.",
    "At about forty degrees, the galaxy appears cooler, and its color is the same as when it is at rest. At this "
    "point, what is happening is that the blue shift is cancelled by the time dilation. This is also the point where "
    "its apparent rotation peaks.",
    "At the point of closest approach, the galaxy appears much cooler and is tens of thousands of times fainter than "
    "it was at the start. In fact, many of its stars seem to have disappeared. The old stars that fill the bulge, "
    "which are cool and yellow, now appear so cool that their light has shifted into the infrared, out of sight. The "
    "young stars along the spiral arms, which are hot and blue ordinarily, now shine with the colour of ordinary "
    "sunlight. The extreme motion has sorted the galaxy's stars by temperature.",
    "As the galaxy recedes into the distance, it grows redder and dimmer still. Even its hottest young stars end up "
    "looking orange-red, at a few thousand kelvin, and the galaxy slowly fades from view. In fact this happens "
    "extremely slowly, because the light it sends us as it leaves is spread out in time by latency.",
]
NARR = V.Narration("7", PARAS)
C = NARR.cue
T = dict(
    add=C("Now add the final"), approaches=C("As the galaxy approaches"), forty=C("At about forty degrees"),
    peaks=C("This is also the point"), closest=C("At the point of closest"), bulge=C("The old stars that"),
    arms=C("The young stars along"), sorted_=C("The extreme motion has"), recedes=C("As the galaxy recedes"),
)
T["end"] = NARR.duration + 3.0
NARR.duration = T["end"]                      # the last picture holds a moment

ETA, BETA, B, AXIS = FLY.ETA, FLY.BETA, FLY.B, FLY.AXIS
GAMMA = float(np.cosh(ETA))
TH_D1 = float(np.degrees(np.arccos((1 - 1 / GAMMA) / BETA)))      # 40.4 degrees: D = 1
LOG_E = 3.8                                                        # the cold open's fixed exposure
SUN_K = 5772.0

# the pass: eased, holding where the narration dwells
_K = [(0.0, 10.0), (T["approaches"], 16.0), (T["forty"] - 0.4, 16.5), (T["forty"] + 2.6, TH_D1),
      (T["closest"] - 0.4, TH_D1 + 0.2), (T["closest"] + 2.6, 90.0), (T["recedes"] - 0.2, 90.2),
      (T["end"] - 3.0, 165.0), (T["end"], 166.0)]
_TH = PchipInterpolator([k[0] for k in _K], [k[1] for k in _K])


def theta_at(t):
    return round(float(_TH(np.clip(t, 0.0, T["end"]))), 2)


def doppler(th):
    return 1.0 / (GAMMA * (1 - BETA * np.cos(np.radians(th))))


LH = 440
CAMW = 1160                                                        # the camera image, lower row
SPW = 570                                                          # each half of the split (at rest | beside us)
LX0, LY = 60, 590
PX = LX0 + CAMW + 40                                               # the readout panel
PWID = W - 60 - PX
VFOV_TAN = np.tan(np.radians(10.0))                                # 20 degrees tall, whatever the width


def hfov(w):
    return float(2 * np.degrees(np.arctan(VFOV_TAN * w / LH)))


@lru_cache(maxsize=6)
def cam(th_q, w=CAMW):
    im, le = gcore.telescope_view(ETA, AXIS, FLY.obs_time(th_q), w, LH, hfov(w), doppler=True, log_e="pixels")
    return im, float(le["log_e"])


@lru_cache(None)
def at_rest(w=SPW):
    im, le = gcore.telescope_view(ETA, AXIS, FLY.obs_time(90.0), w, LH, hfov(w), contraction=False, delay=False,
                                  doppler=False, log_e="pixels")
    return im, float(le["log_e"])


LE_REST = at_rest(CAMW)[1]                                         # the exposure the galaxy at rest needs


def fmt_ratio(r):
    if 1 / 1.5 < r < 1.5:
        return "about the same"
    if r >= 1:
        return f"{r:,.0f} times brighter".replace(",", " ")
    return f"{1 / r:,.0f} times fainter".replace(",", " ")


def readouts(ov, th, D, le, a):
    if a <= 0:
        return
    x, y = PX + 24, LY + 30
    ov.box((PX, LY, PX + PWID, LY + LH), fill=V.PANEL, outline=LINE, alpha=a, radius=10, width=2)
    ov.text((x, y), f"seen at {th:.0f}°", 30, "SemiBold", FG, a, anchor="lt")
    ov.text((x, y + 54), "Doppler factor", 24, "Regular", MUTED, a, anchor="lt")
    ov.text((x, y + 84), f"D = {D:.2f}", 34, "SemiBold", ACCENT, a, anchor="lt")
    ov.text((x, y + 142), "a Sun-like star would look", 24, "Regular", MUTED, a, anchor="lt")
    ov.text((x, y + 172), f"{SUN_K * D:,.0f} K".replace(",", " "), 34, "SemiBold", FG, a, anchor="lt")
    r = 10 ** (LE_REST - le)                                       # brightness, compared with the galaxy at rest
    ov.text((x, y + 230), "brightness, compared with at rest", 24, "Regular", MUTED, a, anchor="lt")
    ov.text((x, y + 260), fmt_ratio(r), 30, "SemiBold", FG, a, anchor="lt")
    # a log meter, from 1/100 000 to 100
    bx0, bx1, by = x, PX + PWID - 24, y + 330
    lo, hi = -5.0, 2.0
    ov.line((bx0, by, bx1, by), LINE, a, 4)
    for e in range(int(lo), int(hi) + 1):
        xx = bx0 + (e - lo) / (hi - lo) * (bx1 - bx0)
        ov.line((xx, by - 8, xx, by + 8), LINE, a, 2)
        if e in (-4, -2, 0, 2):
            sup = {-4: "10⁻⁴", -2: "10⁻²", 0: "1", 2: "10²"}[e]
            ov.text((xx, by + 24), sup, 20, "Regular", MUTED, a, anchor="mt")
    xr = bx0 + (np.clip(np.log10(r), lo, hi) - lo) / (hi - lo) * (bx1 - bx0)
    ov.d.ellipse((xr - 9, by - 9, xr + 9, by + 9), fill=tuple(ACCENT) + (int(255 * a),))


def frame_box(ov, x, y, w, h, a=1.0, color=LINE):
    ov.box((x - 1, y - 1, x + w + 1, y + h + 1), fill=None, outline=color, alpha=a, radius=6, width=2)


def frame(t):
    img = V.blank()
    ov = Overlay()
    th = theta_at(t)
    D = doppler(th)
    ov.text((W // 2, 40), "Galaxy fly-by", 40, "SemiBold", FG, 1, anchor="mm")
    sub = ramp(t, T["add"] + 0.5, T["add"] + 1.5)
    ov.text((W // 2, 80), "contraction on, latency on, Doppler " + ("on" if sub > 0.5 else "off"), 26, "Regular",
            ACCENT if sub > 0.5 else MUTED, 1, anchor="mm")
    # top: the whole path in 3D, Earth fixed
    ims, gs = FLY.strip3(th)
    V.paste(img, ims, FLY.SX, FLY.SY, 1)
    frame_box(ov, FLY.SX, FLY.SY, FLY.SW, FLY.SH)
    FLY.overlay3d(ov, gs, FLY.SX, FLY.SY, FLY.SW, FLY.SH)
    ov.text((FLY.SX + 16, FLY.SY + 22), "3D apparent positions view", 26, "SemiBold", FG, 1, anchor="lm")
    ov.text((FLY.SX + FLY.SW - 16, FLY.SY + 22), "our clock:  " + FLY.fmt_years(FLY.obs_time(th)), 26, "Medium", FG, 1,
            anchor="rm")
    # lower row: the camera image, or (beside us) the galaxy at rest and as seen; readouts on the right
    a_split = window(t, T["bulge"] - 0.3, T["recedes"] - 0.4, 0.6)
    a_one = 1 - a_split
    im, le = cam(th)
    if a_one > 0:
        V.paste(img, im, LX0, LY, a_one)
        frame_box(ov, LX0, LY, CAMW, LH, a_one)
        ov.text((LX0 + CAMW // 2, LY - 24), "camera image (exposure adjusted to keep it visible)", 26, "SemiBold", FG,
                a_one, anchor="mm")
    if a_split > 0:
        xs = (LX0, LX0 + CAMW - SPW)
        V.paste(img, at_rest()[0], xs[0], LY, a_split)
        V.paste(img, cam(90.0, SPW)[0], xs[1], LY, a_split)
        for k in range(2):
            frame_box(ov, xs[k], LY, SPW, LH, a_split)
        ov.text((xs[0] + SPW // 2, LY - 24), "at rest", 28, "SemiBold", FG, a_split, anchor="mm")
        ov.text((xs[1] + SPW // 2, LY - 24), "seen beside us, at 96% of light", 28, "SemiBold", ACCENT, a_split,
                anchor="mm")
        b1 = a_split * ramp(t, T["bulge"] + 0.5, T["bulge"] + 1.3)
        b2 = a_split * ramp(t, T["arms"] + 0.3, T["arms"] + 1.1)
        y = LY + 22                                                # inside the panels, on a dark backing
        for xx in xs:
            ov.box((xx + 4, LY + 4, xx + SPW - 4, LY + 58), fill=(8, 10, 16), outline=None, alpha=0.7 * max(b1, b2))
        ov.text((xs[0] + 10, y), "bulge: old stars, cool and yellow", 24, "Medium", (240, 214, 150), b1, anchor="lm")
        ov.text((xs[0] + 10, y + 32), "spiral arms: young stars, hot and blue", 24, "Medium", (160, 190, 255), b2,
                anchor="lm")
        ov.text((xs[1] + 10, y), "bulge: shifted into the infrared", 24, "Medium", MUTED, b1, anchor="lm")
        ov.text((xs[1] + 10, y + 32), "spiral arms: the colour of sunlight", 24, "Medium", (255, 236, 200), b2,
                anchor="lm")
    readouts(ov, th, D, le, ramp(t, T["add"] + 1.0, T["add"] + 2.0))
    # captions
    cy = H - 30
    caption(ov, t, T["approaches"] + 0.3, T["forty"] - 0.3, "On the way in: very bright, and blue-white", y=cy)
    caption(ov, t, T["forty"] + 2.6, T["peaks"] - 0.2,
            "At 40°, D = 1: blue shift and time dilation cancel; the colours are as at rest", y=cy, color=ACCENT)
    caption(ov, t, T["peaks"] + 0.2, T["closest"] - 0.3, "Here the apparent rotation is at its peak: about 99°", y=cy)
    caption(ov, t, T["closest"] + 2.6, T["bulge"] - 0.4, "Beside us: tens of thousands of times fainter than on the way in", y=cy)
    caption(ov, t, T["sorted_"] + 0.3, T["recedes"] - 0.4, "The motion has sorted the stars by temperature", y=cy,
            color=ACCENT)
    caption(ov, t, T["recedes"] + 1.0, T["end"], "Receding: redder and fainter, and slowly, because of latency", y=cy)
    return ov.apply(img)


if __name__ == "__main__":
    import sys
    import scene07 as me                       # the render workers import the scene by name
    V.render(me, sys.argv[1])
