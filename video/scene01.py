"""Scene 1, Opening. A cold open on the real thing: the tilted galaxy passing us at 99.5 % of the speed of light
(faster than the 96 % of the later scenes: the colours run all the way from blue to red), as a camera would record it,
with every effect on, Doppler included, the exposure following the galaxy; the title; the star video's clip, slowed and looped, with captions on blackbody glow and the Doppler
effect; then the galaxy beside us with its colours, and the same galaxy at rest and at speed, shape only."""
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.interpolate import PchipInterpolator

import gcore
import gridview as G
import gvtk as V
from gvtk import W, H, ramp, window, Overlay, caption, FG, MUTED, ACCENT, LINE

ASSETS = Path(__file__).resolve().parent / "assets"
A = gcore.A

PARAS = [
    "Hello everyone.",
    "What you are looking at is something that no human being has ever seen before. Is it a fantasy? No. Does it "
    "violate any law of physics? No.",
    "What you are seeing is perfectly possible. It is just impractical. Very, very impractical.",
    "This is a galaxy, moving at nearly the speed of light. For some reason, no known galaxy moves this fast. And we "
    "do not know how to make a spaceship move this fast.",
    "What we are doing here is to take known physics to the limit. What you will see comes from hard physics, not a "
    "fantasy. We call it a computational thought experiment. It is the natural extension of an idea that Einstein "
    "came up with back in the day.",
    "In our last video, we observed a single star moving at nearly the speed of light. We found that its colour and "
    "brightness both change. This change can be very large, even many orders of magnitude. We also learned why. Every"
    " object in the universe has a tendency to glow: to give off electromagnetic radiation, similar to what we see in"
    " a glowing fireplace or a toaster. Physicists call this “thermal radiation” or “blackbody radiation”. And then "
    "there is the Doppler effect: a siren moving towards us is louder, and has a higher pitch, than a siren at rest "
    "or moving away. The same is true for light: a moving star changes in colour and in brightness.",
    "These two effects explain part of what you are seeing. But with a galaxy, which has many stars, other effects of"
    " relativity become visible. These additional effects operate mainly on the apparent shape of the galaxy.",
]
NARR = V.Narration("1", PARAS)
C = NARR.cue
T = dict(
    hello=C("Hello everyone"), looking=C("What you are looking"), possible=C("What you are seeing is"),
    galaxy=C("This is a galaxy"), limit=C("What we are doing here"), thought=C("We call it a computational"),
    einstein=C("It is the natural"), last=C("In our last video"), glow=C("Every object in"),
    thermal=C("Physicists call this"), doppler=C("And then there is the Doppler"), light=C("The same is true for light"),
    explains=C("These two effects explain"), newfx=C("But with a galaxy"), shape=C("These additional effects"),
    end=NARR.duration,
)
NARR.duration = NARR.duration + 3.0           # the last picture holds a moment
T["end"] = NARR.duration

ETA = 3.0                                     # 99.5 % of light, gamma = 10.07 (scenes 3 to 9: G.ETA = 2, 96 %)
BETA = float(np.tanh(ETA))
B = 100 * gcore.KPC
AXIS = (45.0, 0.0)                            # the galaxy tilted 45 degrees, as in the fly-bys
FOV = 50.0                                    # wide enough that the galaxy fits the frame when it is closest
SPEED = "99.5% of the speed of light"

# ---------------------------------------------------------------- the pass: direction seen, eased, beside us at "This is a galaxy"
# The galaxy starts and ends as a point: 0.25 and 179.75 degrees, some 23 Mpc (75 million light-years) off. The easing
# runs in s = ln tan(theta / 2), so that far away the picture grows, or shrinks, by equal factors in equal times.
T_PASS_END = T["limit"] + 1.0                 # a point again as the title comes up


def _s(th):
    return np.log(np.tan(np.radians(th) / 2))


_KNOTS = [(0.0, 0.25), (1.5, 0.32), (7.0, 5.0), (13.0, 15.5), (T["possible"], 40.0), (T["galaxy"], 86.0),
          (T["galaxy"] + 6.0, 126.0), (T["galaxy"] + 9.5, 155.0), (T_PASS_END, 179.75)]
_TH = PchipInterpolator([k[0] for k in _KNOTS], [_s(k[1]) for k in _KNOTS])


def theta_at(t):
    return float(np.degrees(2 * np.arctan(np.exp(_TH(np.clip(t, 0.0, T_PASS_END))))))


@lru_cache(None)
def _exposure():
    """log10 exposure against the angle seen: set from the picture itself at a few angles, smooth in between."""
    ths = np.array([0.25, 0.4, 0.7, 1.2, 2, 3.2, 5, 7, 10, 13, 16, 20, 25, 31, 38, 47, 58, 72, 90, 110, 130, 145, 159,
                    168, 174, 177, 178.3, 179.2, 179.75], float)
    le = [gcore.telescope_view(ETA, AXIS, gcore.t_seen(th, B, BETA, True), W, H, FOV, doppler=True,
                               log_e="pixels")[1]["log_e"] for th in ths]
    return PchipInterpolator(_s(ths), le)


@lru_cache(maxsize=4)
def pass_img(th_q):
    im, _ = gcore.telescope_view(ETA, AXIS, gcore.t_seen(th_q, B, BETA, True), W, H, FOV, doppler=True,
                                 log_e=float(_exposure()(_s(th_q))))
    return im


# ---------------------------------------------------------------- the star video's clip, slowed to half speed and looped
CLIP_W = 1500
CLIP_H = int(880 * CLIP_W / 1920)
CLIP_N = 330


@lru_cache(maxsize=6)
def clip_frame(i):
    im = Image.open(ASSETS / f"star_clip04/{i:04d}.png").convert("RGB").resize((CLIP_W, CLIP_H), Image.LANCZOS)
    return np.asarray(im, float) / 255


def star_clip(img, ov, t, a):
    if a <= 0:
        return
    u = max(0.0, t - (T["last"] + 0.6)) * 15.0                 # 15 frames a second: half speed
    cyc = 2 * CLIP_N + 40                                        # forward, a short hold, then back again
    k = u % cyc
    f = k if k < CLIP_N else (CLIP_N if k < CLIP_N + 40 else 2 * CLIP_N + 40 - k)
    i0 = int(np.clip(np.floor(f), 0, CLIP_N - 1)); fr = f - np.floor(f)
    im = clip_frame(i0 + 1) if fr < 0.01 else (1 - fr) * clip_frame(i0 + 1) + fr * clip_frame(min(i0 + 2, CLIP_N))
    x, y = (W - CLIP_W) // 2, 150
    V.paste(img, im, x, y, a)
    ov.box((x - 1, y - 1, x + CLIP_W + 1, y + CLIP_H + 1), fill=None, outline=LINE, alpha=a, radius=8, width=2)
    ov.text((W // 2, 95), "from our last video: The Relativistic Star", 32, "SemiBold", FG, a, anchor="mm")


# ---------------------------------------------------------------- the galaxy beside us: colours, then shape only
PW_, PH_ = 860, 640


TH_PAIR, MAG_PAIR = 20.0, 2.5                 # the crescent, on the way in, enlarged to compare its shape


@lru_cache(None)
def shape_only(mode, w=PW_, h=PH_):
    """The galaxy's shape without the Doppler effect: at rest beside us, or at speed as seen on the way in."""
    con, dl = gcore.MODES[mode]
    th, fov = (TH_PAIR, FOV / MAG_PAIR) if mode == "camera" else (90.0, FOV)
    im, _ = gcore.telescope_view(ETA, AXIS, gcore.t_seen(th, B, BETA, dl), w, h, fov, contraction=con, delay=dl,
                                 doppler=False, log_e="pixels")
    return im


def shapes(img, ov, t, a_full, a_pair):
    if a_full > 0:                                               # the colours: the cold open's picture beside us
        V.paste(img, pass_img(90.0), 0, 0, a_full)
    if a_pair <= 0:
        return
    for k, (mode, title, sub, t0) in enumerate((("nothing", "at rest", "", T["newfx"]),
                                                ("camera", "at 99.5% of light, on its way in", "enlarged 2.5 times; Doppler shift left out",
                                                 T["shape"]))):
        x = 80 + k * (PW_ + 80)
        al = a_pair * ramp(t, t0, t0 + 0.8)
        V.paste(img, shape_only(mode), x, 200, al)
        ov.box((x - 1, 199, x + PW_ + 1, 200 + PH_ + 1), fill=None, outline=LINE, alpha=al, radius=8, width=2)
        ov.text((x + PW_ // 2, 160), title, 34, "SemiBold", FG, al, anchor="mm")
        if sub:
            ov.text((x + PW_ // 2, 200 + PH_ + 36), sub, 26, "Medium", MUTED, al, anchor="mm")


def title_card(ov, a, sub_a):
    ov.box((0, 0, W, H), fill=(8, 10, 16), outline=None, alpha=a * 0.55)
    ov.text((W // 2, H // 2 - 40), "The Relativistic Galaxy", 84, "SemiBold", FG, a, anchor="mm")
    ov.text((W // 2, H // 2 + 50), "a computational thought experiment", 40, "Light", ACCENT, a * sub_a, anchor="mm")


def frame(t):
    img = V.blank()
    ov = Overlay()
    cy = H - 40
    # the cold open: the pass, full screen, from a point to a point; the title takes over
    a_pass = ramp(t, 0.0, 2.0) * (1 - ramp(t, T_PASS_END - 0.2, T_PASS_END + 0.8))
    if a_pass > 0:
        V.paste(img, pass_img(round(theta_at(t), 3)), 0, 0, a_pass)
    la = window(t, T["galaxy"] + 0.3, T["limit"] - 0.3, 0.6)
    ov.text((60, H - 50), f"a simulated galaxy passing us at {SPEED} · every star computed · exposure adjusted to keep it visible", 26,
            "Medium", MUTED, la, anchor="lm")
    title_card(ov, window(t, T["limit"] + 0.8, T["last"] - 0.5, 0.8), ramp(t, T["thought"], T["thought"] + 0.8))
    # the star video
    star_clip(img, ov, t, window(t, T["last"], T["explains"] - 0.3, 0.6))
    caption(ov, t, T["glow"] + 0.3, T["doppler"] - 0.2, "Thermal, or blackbody, radiation: every warm object glows", y=cy)
    caption(ov, t, T["doppler"] + 0.3, T["light"] - 0.2,
            "The Doppler effect: a siren coming towards us sounds higher, and louder", y=cy)
    caption(ov, t, T["light"] + 0.2, T["explains"] - 0.3, "For a star: a change of colour and of brightness", y=cy,
            color=ACCENT)
    # the galaxy beside us: its colours, then at rest and at speed, shape only
    a_full = window(t, T["explains"], T["newfx"] - 0.2, 0.6)
    a_pair = ramp(t, T["newfx"] - 0.4, T["newfx"] + 0.4)
    shapes(img, ov, t, a_full, a_pair)
    caption(ov, t, T["shape"] + 1.0, T["end"] + 1, "Other effects of relativity change the galaxy's apparent shape",
            y=cy, color=ACCENT)
    return ov.apply(img)


if __name__ == "__main__":
    import sys
    import scene01 as me                       # the render workers import the scene by name
    V.render(me, sys.argv[1])
