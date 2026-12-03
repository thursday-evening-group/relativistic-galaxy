"""Scene 1, Opening: Andromeda at rest seen from Earth (the Aberration Method's "At rest" view, 2.5 million
light-years), with a slow push in; the title; a clip from the star video (the star's colour as its direction
swings); the million point sources; a point of light beside the galaxy's traced outline; the gridded ball at rest and
at 96 % (turned, not squashed); the title again with its subtitle."""
from functools import lru_cache

import numpy as np
from PIL import Image

import gcore
from pathlib import Path
ASSETS = Path(__file__).resolve().parent / "assets"     # made by make_assets.py
import gvtk as V
from gvtk import W, H, ramp, window, Overlay, caption, FG, MUTED, ACCENT, LINE

PARAS = [
    "Hello, and welcome to another installment of the Thursday Evening Group. The title of this video is "
    "Relativistic Galaxy, and we should define what this actually means. A relativistic galaxy is a galaxy that moves "
    "through space at speeds which are a substantial fraction of the speed of light. We could equally well define it "
    "as a galaxy that we race past at such speeds: what we see depends only on the relative motion of the galaxy and "
    "the observer. Ironically, it turns out that the universe actually does have a natural standard of rest, even "
    "though, as Einstein taught us, the laws of physics give no way to detect motion through empty space itself. The "
    "idea is simple. We can measure speed relative to the local cosmic microwave background, the afterglow of the Big "
    "Bang that fills all of space, much as a sailor measures a ship's speed through the water. We will have more to "
    "say about this later on. Also, we will model the physics with two different methods, and show that the results "
    "are entirely consistent.",
    "What you are looking at is the Andromeda Galaxy, our nearest large neighbour: a great spiral of hundreds of "
    "billions of stars, about two and a half million light-years from Earth. The light reaching us at this moment set "
    "out long before our own species existed.",
    "In our last video, we asked what a single star would look like if it were moving at ninety-six percent of the "
    "speed of light. We found that its colour and brightness change, sometimes dramatically, and that a single number, "
    "the Doppler factor, determined by the speed and the direction of motion, explains it all.",
    "Today we're going to ask the same question about an entire galaxy. What would Andromeda look like if it flew past "
    "us at ninety-six percent of the speed of light?",
    "Our simulated Andromeda galaxy is made of a million point sources of light, and each one changes colour and "
    "brightness exactly as our single star did. But as soon as the number of stars increases beyond just one, two "
    "more effects of relativity become visible.",
    "These effects were already there in the star video, but were invisible. The star was shortened along its "
    "direction of motion, and we saw it where it was in the past, when its light was emitted, not where it was at the "
    "moment of detection. These effects are called Lorentz contraction, and latency. But because a distant star is "
    "just a point of light, neither effect could be seen. In this video, we will be looking at a galaxy with a great "
    "many stars, and the effects of Lorentz contraction and latency will be seen quite clearly.",
    "We ended the last video with a prediction: a fast-moving object doesn't appear squashed. In fact, it appears to "
    "have rotated. Today we will observe this directly, and see exactly how three effects work together to create the "
    "image a camera would actually record. Once again, we are doing a computational thought experiment: every image "
    "and every number comes from a rigorous calculation.",
]
NARR = V.Narration("1", PARAS)
C = NARR.cue
T = dict(
    hello=C("Hello, and welcome"), title=C("The title of"), define=C("A relativistic galaxy is"),
    equally=C("We could equally"), ironic=C("Ironically, it turns"), measure=C("We can measure"),
    sailor=C("much as a"), later=C("We will have"), methods=C("Also, we will"),
    looking=C("What you are"), light=C("The light reaching"),
    last=C("In our last"), found=C("We found that"), number=C("the Doppler factor"),
    today=C("Today we're going"), what=C("What would Andromeda"),
    million=C("Our simulated Andromeda"), but=C("But as soon"),
    already=C("These effects were"), shortened=C("The star was"), called=C("These effects are"),
    point=C("But because a"), many=C("In this video"),
    prediction=C("We ended the"), rotated=C("In fact, it"), observe=C("Today we will"), thought=C("Once again, we"),
    end=NARR.duration,
)
NARR.duration = NARR.duration + 3.0          # the title card holds a moment
T["end"] = NARR.duration


# ---------------------------------------------------------------- Andromeda at rest
GW, GH = 2880, 1620                          # rendered at field 6 deg; shown at 6 deg / zoom


@lru_cache(None)
def galaxy_img():
    im = np.load(ASSETS / "rest_6deg.npy")
    return Image.fromarray((np.clip(im, 0, 1) * 255).astype(np.uint8))


@lru_cache(None)
def zoom_img():
    return np.clip(np.load(ASSETS / "rest_zoom.npy").astype(float), 0, 1)


@lru_cache(None)
def outline():
    """An ellipse round the galaxy's disc, from the moments of its bright pixels (in the 2880 px frame)."""
    im = np.load(ASSETS / "rest_6deg.npy").max(axis=2)
    ys, xs = np.nonzero(im > 0.55)
    c = np.array([xs.mean(), ys.mean()])
    cov = np.cov(np.stack([xs - c[0], ys - c[1]]))
    w, v = np.linalg.eigh(cov)
    return c, 2.0 * np.sqrt(w[::-1]), np.arctan2(v[1, 1], v[0, 1])


def zoom(t):
    return 1.0 + 0.30 * ramp(t, T["hello"], T["light"] + 3.0)


def galaxy_view(img, t, a):
    if a <= 0:
        return
    z = zoom(t)
    cw, ch = GW / z, GH / z
    box = (int(GW / 2 - cw / 2), int(GH / 2 - ch / 2), int(GW / 2 + cw / 2), int(GH / 2 + ch / 2))
    fr = np.asarray(galaxy_img().crop(box).resize((W, H), Image.BILINEAR), float) / 255
    V.paste(img, fr, 0, 0, a)


def to_screen(p, t):
    z = zoom(t)
    s = (W / GW) * z
    return (p[0] - GW / 2) * s + W / 2, (p[1] - GH / 2) * s + H / 2


# ---------------------------------------------------------------- the star video's clip
CLIP_W = 1500
CLIP_H = int(880 * CLIP_W / 1920)


@lru_cache(maxsize=4)
def clip_frame(i):
    im = Image.open(ASSETS / f"star_clip04/{i:04d}.png").convert("RGB").resize((CLIP_W, CLIP_H), Image.LANCZOS)
    return np.asarray(im, float) / 255


def star_clip(img, ov, t, a):
    if a <= 0:
        return
    i = int(np.clip((t - (T["last"] + 1.0)) * 30, 0, 329)) + 1
    x, y = (W - CLIP_W) // 2, 170
    V.paste(img, clip_frame(i), x, y, a)
    ov.box((x - 1, y - 1, x + CLIP_W + 1, y + CLIP_H + 1), fill=None, outline=LINE, alpha=a, radius=8, width=2)
    ov.text((W // 2, 110), "from our last video: The Relativistic Star", 32, "SemiBold", FG, a, anchor="mm")


# ---------------------------------------------------------------- the gridded ball
@lru_cache(None)
def ball(v):
    return gcore.ball_panel(v, "camera" if v > 0 else "nothing", 520, 520, 220)


def balls(img, ov, t, a):
    if a <= 0:
        return
    for k, (v, title, sub, t0) in enumerate(((0.0, "at rest", "", T["prediction"]),
                                              (float(np.tanh(2.0)), "at 96% of light", "not squashed: turned", T["rotated"]))):
        x = W // 2 + (2 * k - 1) * 380 - 260
        al = a * ramp(t, t0, t0 + 0.6)
        V.paste(img, ball(round(v, 4)), x, 250, al)
        ov.text((x + 260, 200), title, 34, "SemiBold", FG, al, anchor="mm")
        if sub:
            ov.text((x + 260, 810), sub, 34, "SemiBold", ACCENT, al, anchor="mm")
    ov.text((W // 2, 110), "the gridded ball from our last video, as a camera would record it", 28, "Medium", MUTED, a, anchor="mm")


def title_card(ov, a, sub_a):
    ov.box((0, 0, W, H), fill=(8, 10, 16), outline=None, alpha=a * 0.55)
    ov.text((W // 2, H // 2 - 40), "The Relativistic Galaxy", 84, "SemiBold", FG, a, anchor="mm")
    ov.text((W // 2, H // 2 + 50), "a computational thought experiment", 40, "Light", ACCENT, a * sub_a, anchor="mm")


def frame(t):
    img = V.blank()
    ov = Overlay()
    # the galaxy: paragraphs 1-2, 4-6
    a_gal = 1 - window(t, T["last"] - 0.3, T["today"] - 0.3, 0.6)
    a_gal *= 1 - window(t, T["million"] + 1.5, T["but"] - 0.2, 0.6)
    a_gal *= 1 - ramp(t, T["prediction"] - 0.4, T["prediction"] + 0.2) * (1 - ramp(t, T["thought"], T["thought"] + 0.8))
    galaxy_view(img, t, a_gal * ramp(t, 0.0, 1.5))
    # the close-up of point sources
    za = window(t, T["million"] + 1.5, T["but"] - 0.2, 0.6)
    if za > 0:
        V.paste(img, zoom_img(), 0, 0, za)
        ov.box((40, H - 160, 1500, H - 80), fill=(8, 10, 16), outline=None, alpha=za * 0.8, radius=10)
        ov.text((60, H - 120), "a close-up of one spiral arm: each dot is a point source of light, a million in all", 30, "Medium", FG, za, anchor="lm")
    # labels on the galaxy
    la = window(t, T["looking"] + 0.5, T["last"] - 0.4, 0.5)
    ov.text((60, 70), "Andromeda (simulated) · 2.5 million light-years · seen from Earth", 28, "Medium", FG, la, anchor="lm")
    # a point of light beside the traced outline
    pa = window(t, T["already"], T["prediction"] - 0.4, 0.5)
    if pa > 0:
        (cx, cy), (ra, rb), ang = outline()
        frac = ramp(t, T["called"] - 1.0, T["point"] + 1.5)
        n = max(2, int(180 * frac))
        th = np.linspace(0, 2 * np.pi * frac, n)
        pts = [to_screen((cx + ra * np.cos(u) * np.cos(ang) - rb * np.sin(u) * np.sin(ang),
                          cy + ra * np.cos(u) * np.sin(ang) + rb * np.sin(u) * np.cos(ang)), t) for u in th]
        if frac > 0:
            ov.line(sum(pts, ()), ACCENT, pa, 4)
        sx, sy = W - 360, 300
        for r, al in ((26, 0.12), (14, 0.3), (6, 1.0)):
            ov.d.ellipse((sx - r, sy - r, sx + r, sy + r), fill=(255, 244, 225, int(255 * pa * al)))
        ov.text((sx, sy + 60), "a star: a point of light", 30, "SemiBold", FG, pa * ramp(t, T["point"], T["point"] + 0.5), anchor="mm")
        cxs, cys = to_screen((cx, cy + rb + 40), t)
        ov.text((cxs, min(cys + 70, H - 140)), "a galaxy: a shape", 30, "SemiBold", ACCENT, pa * ramp(t, T["many"], T["many"] + 0.5), anchor="mm")
    star_clip(img, ov, t, window(t, T["last"], T["today"] - 0.3, 0.6))
    balls(img, ov, t, window(t, T["prediction"], T["thought"] + 0.2, 0.6))
    # the title, twice
    ta = window(t, T["title"], T["define"] + 2.5, 0.8)
    ta2 = ramp(t, T["thought"] + 0.6, T["thought"] + 1.4)
    if ta > 0 or ta2 > 0:
        title_card(ov, max(ta, ta2), max(ta2, ramp(t, T["title"] + 1.5, T["title"] + 2.2)))
    cy = H - 38
    caption(ov, t, T["define"] + 2.6, T["equally"] - 0.1, "A relativistic galaxy: one moving at a substantial fraction of the speed of light", y=cy, size=34)
    caption(ov, t, T["equally"], T["ironic"] - 0.1, "What we see depends only on the relative motion of galaxy and observer", y=cy, size=34)
    caption(ov, t, T["measure"], T["later"] - 0.1, "A natural standard of rest: the cosmic microwave background", y=cy, color=ACCENT)
    caption(ov, t, T["methods"], T["looking"] - 0.2, "Two methods, entirely consistent", y=cy)
    caption(ov, t, T["light"], T["last"] - 0.4, "The light we see set out long before our species existed", y=cy)
    caption(ov, t, T["number"], T["today"] - 0.3, "One number explains it all: the Doppler factor, set by the speed and the direction", y=cy, size=34, color=ACCENT)
    caption(ov, t, T["what"], T["million"] - 0.2, "What would Andromeda look like, flying past us at 96% of the speed of light?", y=cy, size=36, color=ACCENT)
    caption(ov, t, T["but"], T["already"] - 0.2, "With more than one star, two more effects of relativity become visible", y=cy, size=34)
    caption(ov, t, T["called"], T["point"] - 0.1, "Lorentz contraction and latency", y=cy, color=ACCENT)
    caption(ov, t, T["many"] + 1.0, T["prediction"] - 0.4, "With a galaxy, both can be seen quite clearly", y=cy)
    caption(ov, t, T["observe"], T["thought"] - 0.1, "Three effects together: the image a camera would actually record", y=cy)
    return ov.apply(img)


if __name__ == "__main__":
    import sys
    import scene01 as me
    if sys.argv[1] == "stills":
        V.render(me, "out/s01", frames=[float(x) for x in sys.argv[2:]])
    elif sys.argv[1] == "cues":
        for k, v in T.items():
            print(f"{k:10s} {v:7.2f}")
    else:
        V.render(me, sys.argv[1])
