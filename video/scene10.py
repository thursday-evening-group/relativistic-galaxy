"""Scene 10, Two methods, one picture: the two methods side by side (what each computes); the moment of closest
approach computed both ways, side by side and then wiped into one another; the dive in both, ahead and behind;
both demos in a browser with the rapidity slider being dragged; the end card."""
from functools import lru_cache
import json

import numpy as np
from PIL import Image

import gcore
from pathlib import Path
ASSETS = Path(__file__).resolve().parent / "assets"     # made by make_assets.py
import gvtk as V
import planview as P
import gridview as G
from gvtk import W, H, ramp, window, Overlay, caption, FG, MUTED, ACCENT, LINE, VEL
from xcheck10 import pair, stats
from scene09 import ship

A = gcore.A
KPC = gcore.KPC
PARAS = [
    "We've now simulated the same system in two completely different ways. In the first simulation we operated almost"
    " entirely within the rest frame of the observer. At the very beginning, the galaxy itself was transformed into "
    "the observer's frame, where it was Lorentz contracted. Then we followed every star's light from the instant it "
    "was emitted. In this approach, the physical effects that govern what our camera records are Lorentz contraction,"
    " latency, and the Doppler effect.",
    "In the second, we worked in the rest frame of the galaxy until the very last step, where we transformed the "
    "light into the rest frame of the camera. That transformation is stellar aberration, which governs the light's "
    "apparent direction. Once again we used the Doppler shift to calculate changes in its colour and brightness. "
    "Contraction and light delay never explicitly enter into this calculation at all. Instead, they're built into "
    "aberration. Either way, what we finally see is the image collected in the camera's own rest frame. The first "
    "method transforms the galaxy into that frame; the second transforms the light.",
    "And so we have an important question: do the two simulations agree? Let's take a look. Here's the moment of "
    "closest approach, computed both ways. Both show the galaxy fifteen degrees from the direction it's coming from, "
    "with the same shape and the same colours. Across all million stars, the two pictures match pixel for pixel. And "
    "not just at this one moment: even diving straight through the galaxy, looking ahead or looking back, the two "
    "simulations draw the same picture. That isn't a coincidence. It's relativity holding together: two frames of "
    "reference, two descriptions, one measurement. One can do the calculation different ways, but the answer must "
    "always be the same. This is a beautiful fact about mathematics and science in general, and about relativity in "
    "particular.",
    "Everything you've seen in this video comes from these two interactive demonstrations, and you can try them "
    "yourself. The links are in the description. Fly past a galaxy, switch each effect on and off, or take a ship and"
    " dive straight through it. And if you'd like the full story, with the mathematics, there's a free write-up for "
    "each one.",
    "Thanks for watching.",
]
NARR = V.Narration("10", PARAS)
C = NARR.cue
T = dict(
    same=C("We've now simulated"), first=C("In the first"), words=C("we operated almost"), contracted=C("The galaxy itself"),
    effects=C("In this approach"), lorentz=C("are Lorentz contraction"), latency=C("latency, and the Doppler"),
    doppler1=C("and the Doppler effect"), second=C("In the second"), aberr=C("stellar aberration"),
    doppler2=C("Once again we used"), never=C("Contraction and light"), built=C("They're built into"), either=C("Either way, what"), firstm=C("The first method"),
    secondm=C("the second transforms"),
    question=C("And so we"), look=C("Let's take a"), closest=C("Here's the moment"), both=C("Both show the"),
    pixel=C("Across all million"), dive=C("And not just"), diving=C("even diving straight"), back=C("or looking back"),
    draw=C("draw the same"), coinc=C("That isn't a"), observers=C("two frames of reference"), calc=C("One can do"),
    beautiful=C("This is a"),
    everything=C("Everything you've seen"), links=C("The links are"), fly=C("Fly past a"), story=C("And if you'd"),
    thanks=C("Thanks for watching"), end=NARR.duration,
)
HOLD_END = 6.0                    # the end card stays up after the last word (silent draft; trim to the recording later)
NARR.duration = NARR.duration + HOLD_END
T["end"] = NARR.duration


# ---------------------------------------------------------------- part 1: the two methods
CW_, CH_ = 840, 760
CX_ = [100, W - 100 - CW_]
CY_ = 150


def method_card(ov, x, a, title, frame_line, items, t, t_hl):
    ov.box((x, CY_, x + CW_, CY_ + CH_), fill=V.PANEL, outline=LINE, alpha=a, radius=14, width=2)
    ov.text((x + 36, CY_ + 50), title, 34, "SemiBold", FG, a, anchor="lm")
    ov.text((x + 36, CY_ + 96), frame_line, 26, "Regular", MUTED, a, anchor="lm")
    y0 = CY_ + 480
    ov.text((x + 36, y0 - 46), "WHAT GOVERNS WHAT WE SEE", 20, "SemiBold", MUTED, a, anchor="lm")
    pos = {}
    for k, (name, cue) in enumerate(items):
        yy = y0 + 62 * k
        on = ramp(t, cue, cue + 0.4)
        hl = window(t, cue, cue + 2.4, 0.3)
        ov.box((x + 30, yy - 24, x + CW_ - 30, yy + 24), fill=(40, 34, 22) if hl > 0 else None, outline=ACCENT if hl > 0 else LINE,
               alpha=a * max(on * 0.4, hl), radius=8, width=2)
        ov.text((x + 54, yy), name, 30, "Medium", FG if on > 0 else MUTED, a * (0.35 + 0.65 * on), anchor="lm")
        pos[name] = (x + 54, yy)
    return pos


def part1(img, ov, t, a):
    if a <= 0:
        return
    ov.text((W // 2, 80), "The same system, simulated in two completely different ways", 36, "SemiBold", FG, a, anchor="mm")
    # left: the galaxy moves past us
    al = a * ramp(t, T["first"], T["first"] + 0.6)
    pl = method_card(ov, CX_[0], al, "Relativistic Galaxy: Latency Method", "in the observer's rest frame (the camera's)",
                     [("Lorentz contraction", T["lorentz"]), ("latency (light-travel delay)", T["latency"]), ("the Doppler shift", T["doppler1"])],
                     t, None)
    if al > 0:
        gx = CX_[0] + 160 + 70 * ((t - T["first"]) % 7.5)
        yl = CY_ + 230
        P.dashed(ov, (CX_[0] + 40, yl), (CX_[0] + CW_ - 40, yl), (142, 151, 169), al)
        P.put_icon(ov, P.galaxy_icon(120, squeeze=0.27 if t > T["contracted"] else 1.0), gx, yl, al)
        G.arrow(ov, gx + 50, yl, 70, VEL, al, width=3, head=16)
        P.put_icon(ov, P.earth(44), CX_[0] + CW_ // 2, CY_ + 350, al)
        ov.text((CX_[0] + CW_ // 2, CY_ + 392), "the observer's rest frame; the galaxy moves", 24, "Regular", MUTED, al, anchor="mm")
    # right: the ship moves past the galaxy
    ar = a * ramp(t, T["second"], T["second"] + 0.6)
    pr = method_card(ov, CX_[1], ar, "Relativistic Galaxy: Aberration Method", "in the galaxy's rest frame, then transformed to the camera's",
                     [("aberration: the light's direction", T["aberr"]), ("the Doppler shift: its colour and brightness", T["doppler2"])], t, None)
    if ar > 0:
        yl = CY_ + 230
        P.put_icon(ov, P.galaxy_icon(120), CX_[1] + CW_ // 2, yl, ar)
        sx = CX_[1] + CW_ - 120 - 70 * ((t - T["second"]) % 8.5)
        P.dashed(ov, (CX_[1] + 40, CY_ + 350), (CX_[1] + CW_ - 40, CY_ + 350), (142, 151, 169), ar)
        ship(ov, sx, CY_ + 350, 30, ar, direction=-1)
        ov.text((CX_[1] + CW_ // 2, CY_ + 392), "the galaxy stays still; the ship moves", 24, "Regular", MUTED, ar, anchor="mm")
    # contraction and light delay: built into aberration
    ba = a * ramp(t, T["never"], T["never"] + 0.6)
    if ba > 0:
        x1, y1 = CX_[1] + 54, pr["aberration: the light's direction"][1]
        for name in ("Lorentz contraction", "latency (light-travel delay)"):
            xs, ys = pl[name]
            ov.line((CX_[0] + CW_ - 40, ys, CX_[1] - 30, ys, CX_[1] - 30, y1, CX_[1] + 26, y1), ACCENT, ba, 3)
        G.arrow(ov, CX_[1] - 4, y1, 20, ACCENT, ba, width=3, head=14)
        ov.text((W // 2, CY_ + CH_ + 40), "contraction and light delay never enter the second calculation: they are built into aberration",
                28, "SemiBold", ACCENT, a * window(t, T["built"], T["either"] - 0.1, 0.4), anchor="mm")
    # either way: the camera's own rest frame
    ea = a * ramp(t, T["either"], T["either"] + 0.5)
    if ea > 0:
        ov.text((W // 2, CY_ + CH_ + 40), "what we finally see: the view in the camera's own rest frame", 30, "SemiBold", FG, ea, anchor="mm")
        for x, cue, line in ((CX_[0], T["firstm"], "transforms the galaxy into the camera's rest frame"),
                             (CX_[1], T["secondm"], "transforms the light into the camera's rest frame")):
            la = a * ramp(t, cue, cue + 0.5)
            ov.box((x + 30, CY_ + CH_ - 84, x + CW_ - 30, CY_ + CH_ - 30), fill=(40, 34, 22), outline=ACCENT, alpha=la, radius=8, width=2)
            ov.text((x + CW_ // 2, CY_ + CH_ - 57), line, 28, "SemiBold", ACCENT, la, anchor="mm")


# ---------------------------------------------------------------- part 2: do the two agree?
SW, SH = 860, 560
SX = [70, W - 70 - SW]
SY = 210
MW, MH = 1260, 820                 # the merged picture
MX, MY = (W - MW) // 2, 120


@lru_cache(None)
def closest(w, h):
    return pair(2.0, 100 * KPC, 90, 0, 0.0, None, 30.0, w, h)


@lru_cache(None)
def flythrough(aim, w=SW, h=SH):
    d = (-1, 0, 0) if aim == "ahead" else (1, 0, 0)
    return pair(1.5, 1e3, 32, 0, -3e3, d, 150.0, w, h)


def side_by_side(img, ov, a, imA, imB, titles, subs, reads):
    for x, im, ti, su, rd in zip(SX, (imA, imB), titles, subs, reads):
        V.paste(img, im, x, SY, a)
        ov.box((x - 1, SY - 1, x + SW + 1, SY + SH + 1), fill=None, outline=LINE, alpha=a, radius=8, width=2)
        ov.text((x + SW // 2, SY - 62), ti, 30, "SemiBold", FG, a, anchor="mm")
        ov.text((x + SW // 2, SY - 26), su, 26, "Italic", ACCENT, a, anchor="mm")
        ov.text((x + SW // 2, SY + SH + 40), rd, 28, "Medium", FG, a, anchor="mm")


def part2(img, ov, t, a):
    if a <= 0:
        return
    qa = a * window(t, T["question"], T["closest"] + 0.2, 0.4)
    ov.text((W // 2, H // 2 - 20), "Do the two agree?", 64, "SemiBold", FG, qa, anchor="mm")
    sa = a * window(t, T["closest"], T["pixel"] + 0.6, 0.5)
    if sa > 0:
        imA, iA, imB, iB, _ = closest(SW, SH)
        ov.text((W // 2, 64), "closest approach, at 96% of light (t = 0)", 30, "Medium", MUTED, sa, anchor="mm")
        side_by_side(img, ov, sa, imA, imB, ("Latency Method", "Aberration Method"),
                     ("the camera's rest frame: contraction + light delay", "the galaxy's rest frame, transformed to the camera's: aberration"),
                     (f"seen at θ = {iA['theta']:.2f}° · D = {iA['D']:.3f}", f"seen at θ = {iB['theta']:.2f}° · D = {iB['D']:.3f}"))
        ba = sa * ramp(t, T["both"], T["both"] + 0.5)
        ov.text((W // 2, SY + SH + 110), "θ: from the direction it comes from (left) · from straight ahead, the ship's motion (right)",
                24, "Regular", MUTED, ba, anchor="mm")
    wa = a * window(t, T["pixel"] + 0.6, T["dive"] - 0.1, 0.5)
    if wa > 0:
        imA, iA, imB, iB, _ = closest(MW, MH)
        tw = t - (T["pixel"] + 0.6)
        xw = int(MW * (0.5 + 0.42 * np.sin(2 * np.pi * tw / 6.0)))
        both = imA.copy(); both[:, xw:] = imB[:, xw:]
        V.paste(img, both, MX, MY, wa)
        ov.box((MX - 1, MY - 1, MX + MW + 1, MY + MH + 1), fill=None, outline=LINE, alpha=wa, radius=8, width=2)
        ov.line((MX + xw, MY, MX + xw, MY + MH), ACCENT, wa * 0.9, 3)
        ov.text((MX + xw - 14, MY + 30), "Latency Method", 24, "SemiBold", ACCENT, wa, anchor="rm")
        ov.text((MX + xw + 14, MY + 30), "Aberration Method", 24, "SemiBold", ACCENT, wa, anchor="lm")
        s = stats(imA, imB)
        ov.text((W // 2, MY + MH + 44), f"1 000 000 stars · largest difference between the two pictures: {s['max255']:.0e} of one brightness step".replace("e-0", " × 10^-").replace("^-", "⁻").replace("⁻6", "⁻⁶").replace("⁻5", "⁻⁵").replace("⁻7", "⁻⁷"),
                26, "Medium", FG, wa, anchor="mm")
    for aim, t0, t1 in (("ahead", T["dive"], T["back"]), ("behind", T["back"], T["coinc"] + 0.2)):
        da = a * window(t, t0 + 0.1, t1, 0.5)
        if da <= 0:
            continue
        imA, iA, imB, iB, x = flythrough(aim)
        ov.text((W // 2, 64), f"diving through the galaxy at 90.5% of light · {x['dist_kpc'] * KPC:,.0f} ly from the centre (galaxy frame) · looking {aim}".replace(",", " "),
                28, "Medium", MUTED, da, anchor="mm")
        s = stats(imA, imB)
        side_by_side(img, ov, da, imA, imB, ("Latency Method: Fly-through", "Aberration Method: the same dive"),
                     ("the camera's rest frame: contraction + light delay", "the galaxy's rest frame, transformed to the camera's: aberration"),
                     (f"field 150° · looking {aim}", f"field 150° · looking {aim}"))
        ov.text((W // 2, SY + SH + 110), f"the two pictures: correlation {s['corr']:.4f}", 26, "SemiBold", ACCENT, da, anchor="mm")
    oa = a * ramp(t, T["coinc"] + 0.3, T["coinc"] + 0.9)
    if oa > 0:
        imA, iA, imB, iB, _ = closest(MW, MH)
        V.paste(img, imA, MX, MY, oa * 0.55)
        ov.text((W // 2, H // 2 - 40), "Two frames of reference, two descriptions, one measurement", 50, "SemiBold", FG, oa * ramp(t, T["observers"], T["observers"] + 0.6), anchor="mm")
        ov.text((W // 2, H // 2 + 40), "the answer must always be the same", 36, "Medium", ACCENT, oa * ramp(t, T["calc"] + 1.5, T["calc"] + 2.1), anchor="mm")


# ---------------------------------------------------------------- part 3: both demos in a browser
BW = 1600
BS = BW / 1920
BH = int(1080 * BS)
BX, BY = (W - BW) // 2, 96
CAPFPS = 15


@lru_cache(maxsize=8)
def cap(name, i):
    return np.asarray(Image.open(ASSETS / f"browser/{name}/{i:04d}.png").convert("RGB").resize((BW, BH), Image.LANCZOS), float) / 255


@lru_cache(None)
def cursor(name):
    return json.load(open(ASSETS / f"browser/{name}/cursor.json"))


def pointer(ov, x, y, a):
    pts = [(x, y), (x, y + 28), (x + 7, y + 21), (x + 12, y + 33), (x + 17, y + 31), (x + 12, y + 19), (x + 21, y + 19)]
    ov.d.polygon(pts, fill=(255, 255, 255, int(255 * a)), outline=(20, 20, 20, int(255 * a)))


def browser(img, ov, t, a, name, t0, label):
    if a <= 0:
        return
    i = int(np.clip((t - t0) * CAPFPS, 0, 149))
    ov.box((BX - 2, BY - 44, BX + BW + 2, BY), fill=(38, 42, 52), outline=None, alpha=a, radius=12)
    ov.box((BX - 2, BY - 44, BX + BW + 2, BY + BH + 2), fill=None, outline=LINE, alpha=a, radius=12, width=2)
    for k, c in enumerate(((236, 95, 90), (240, 190, 70), (98, 196, 90))):
        ov.d.ellipse((BX + 18 + 26 * k, BY - 30, BX + 34 + 26 * k, BY - 14), fill=c + (int(255 * a),))
    ov.text((BX + BW // 2, BY - 22), label, 22, "Medium", (200, 205, 215), a, anchor="mm")
    V.paste(img, cap(name, i), BX, BY, a)
    x, y, v = cursor(name)[i]
    pointer(ov, BX + x * BS - 4, BY + y * BS - 2, a)


def part3(img, ov, t, a):
    t0, t1 = T["everything"], T["fly"] + 1.5
    browser(img, ov, t, a * window(t, t0, t1, 0.5), "latency", t0 + 0.2, "Relativistic Galaxy: Latency Method")
    browser(img, ov, t, a * window(t, t1 - 0.2, T["thanks"] - 0.2, 0.5), "aberration", t1, "Relativistic Galaxy: Aberration Method")


# ---------------------------------------------------------------- the end card
def end_card(ov, t, a):
    if a <= 0:
        return
    ov.text((W // 2, 200), "Thanks for watching", 64, "SemiBold", FG, a, anchor="mm")
    for k, (name, sub) in enumerate((("Relativistic Galaxy: Latency Method", "in the observer's rest frame (the camera's)"),
                                     ("Relativistic Galaxy: Aberration Method", "in the galaxy's rest frame, then transformed to the camera's"))):
        x = W // 2 + (k * 2 - 1) * 440
        ov.box((x - 400, 330, x + 400, 640), fill=V.PANEL, outline=LINE, alpha=a, radius=14, width=2)
        ov.text((x, 390), name, 32, "SemiBold", FG, a, anchor="mm")
        ov.text((x, 436), sub, 26, "Regular", MUTED, a, anchor="mm")
        ov.text((x, 520), "interactive demonstration", 28, "Medium", ACCENT, a, anchor="mm")
        ov.text((x, 570), "+ a free write-up, with the mathematics", 26, "Regular", FG, a, anchor="mm")
    ov.text((W // 2, 760), "Links in the description", 40, "SemiBold", ACCENT, a, anchor="mm")
    ov.text((W // 2, 830), "thursday-evening-group.github.io", 32, "Medium", MUTED, a, anchor="mm")


def frame(t):
    img = V.blank()
    ov = Overlay()
    part1(img, ov, t, window(t, T["same"] - 0.4, T["question"] - 0.2, 0.6))
    part2(img, ov, t, window(t, T["question"], T["everything"] - 0.2, 0.5))
    part3(img, ov, t, 1.0 if T["everything"] - 0.5 < t < T["thanks"] + 0.5 else 0.0)
    end_card(ov, t, ramp(t, T["thanks"] - 0.2, T["thanks"] + 0.5))
    cy = H - 38
    caption(ov, t, T["first"] + 0.3, T["second"] - 0.2, "First: almost entirely in the observer's rest frame", y=cy)
    caption(ov, t, T["second"] + 0.3, T["never"] - 0.2, "Second: the galaxy's rest frame, with the light transformed at the last step", y=cy)
    caption(ov, t, T["both"] + 0.4, T["pixel"] + 0.4, "the same shape and the same colours", y=cy)
    caption(ov, t, T["pixel"] + 0.8, T["dive"] - 0.2, "pixel for pixel", y=cy, color=ACCENT)
    caption(ov, t, T["draw"], T["coinc"] + 0.1, "the same picture", y=cy, color=ACCENT)
    caption(ov, t, T["fly"], T["story"] - 0.1, "Fly past a galaxy, switch each effect on and off, or take a ship and dive through it", y=cy, size=32)
    caption(ov, t, T["story"] + 0.2, T["thanks"] - 0.3, "A free write-up for each, with the mathematics", y=cy)
    return ov.apply(img)


if __name__ == "__main__":
    import sys
    import scene10 as me
    if sys.argv[1] == "stills":
        V.render(me, "out/s10", frames=[float(x) for x in sys.argv[2:]])
    elif sys.argv[1] == "cues":
        for k, v in T.items():
            print(f"{k:10s} {v:7.2f}")
    else:
        V.render(me, sys.argv[1])
