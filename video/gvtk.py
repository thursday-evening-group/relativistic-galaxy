"""Video toolkit for The Relativistic Galaxy: the star video's vtk.py (same frame size, palette, type, term cards and
captions), with one addition: a scene can be rendered silently, at an estimated narration pace, before the narration
is recorded. Once a recording exists (audio/final_clean/sceneN.wav and audio/timings/sceneN.json, as for the star
video), cue times come from its word timings instead and the audio is muxed in."""
import os
from pathlib import Path
import json, os, re, subprocess, sys
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1920, 1080, 30
AUDIO_DIR = str(Path(__file__).resolve().parent / "audio/final_clean")
TIMING_DIR = str(Path(__file__).resolve().parent / "audio/timings")

BG = np.array([11, 14, 20]) / 255
SKY = np.array([2, 3, 10]) / 255
PANEL = (19, 24, 35)
FG = (227, 230, 238)
MUTED = (142, 151, 169)
LINE = (38, 45, 59)
ACCENT = (241, 162, 76)
REST = (142, 162, 203)
VEL = (127, 178, 255)
MATCH = (111, 151, 232)
FONT_DIR = os.environ.get("INTER_FONT_DIR", "/usr/share/fonts/opentype/inter/").rstrip("/") + "/"


@lru_cache(None)
def font(size, weight="Regular", display=False):
    name = ("InterDisplay-" if display else "Inter-") + weight + ".otf"
    return ImageFont.truetype(FONT_DIR + name, size)


def ease(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3 - 2 * u)


def ramp(t, t0, t1):
    if t1 <= t0:
        return float(t >= t0)
    return float(ease((t - t0) / (t1 - t0)))


def window(t, t0, t1, fade=0.5):
    return min(ramp(t, t0, t0 + fade), 1 - ramp(t, t1 - fade, t1))


# ---------------------------------------------------------------- narration timing
class Narration:
    """Cue times for a scene. With a recording, from its word timings; without one, estimated from the script's
    text at `wps` words per second with `gap` seconds between paragraphs. cue("phrase") is the start of the first
    occurrence of the phrase (after an optional earlier cue)."""

    def __init__(self, scene, paragraphs, wps=2.45, gap=0.9, lead=0.8):
        self.scene = scene
        self.words, self.t = [], []
        tf = f"{TIMING_DIR}/scene{scene}.json"
        if os.path.exists(tf):
            for w in json.load(open(tf)):
                self.words.append(self.norm(w["word"])); self.t.append(float(w["start"]))
            self.duration = audio_duration(scene)
            self.recorded = True
        else:
            t = lead
            for p in paragraphs:
                for w in p.split():
                    self.words.append(self.norm(w)); self.t.append(t)
                    t += (1 + 0.6 * (w[-1] in ",;:") + 1.2 * (w[-1] in ".?!")) / wps
                t += gap
            self.duration = t + 1.5
            self.recorded = False

    @staticmethod
    def norm(w):
        return re.sub(r"[^a-z0-9%°'-]", "", w.lower().replace("’", "'"))

    def cue(self, phrase, after=0.0):
        ph = [self.norm(w) for w in phrase.split()]
        for i in range(len(self.words) - len(ph) + 1):
            if self.t[i] >= after and self.words[i:i + len(ph)] == ph:
                return self.t[i]
        raise KeyError(phrase)


def audio_duration(scene):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                          f"{AUDIO_DIR}/scene{scene}.wav"], capture_output=True, text=True).stdout
    return float(out)


# ---------------------------------------------------------------- drawing
def blank():
    return np.ones((H, W, 3)) * BG


def to_uint8(img):
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)


def paste(img, sub, x, y, alpha=1.0):
    h, w = sub.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + w), min(H, y + h)
    if x0 >= x1 or y0 >= y1 or alpha <= 0:
        return
    s = sub[y0 - y:y1 - y, x0 - x:x1 - x]
    img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - alpha) + s * alpha


class Overlay:
    def __init__(self):
        self.layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        self.d = ImageDraw.Draw(self.layer)

    def text(self, xy, s, size=40, weight="Regular", color=FG, alpha=1.0, anchor="la", display=False, spacing=10):
        if alpha <= 0.003:
            return
        c = tuple(int(v) for v in color) + (int(255 * alpha),)
        self.d.multiline_text(xy, s, font=font(size, weight, display), fill=c, anchor=anchor,
                              spacing=spacing, align="center" if anchor[0] == "m" else "left")

    def box(self, xyxy, fill=PANEL, outline=None, alpha=1.0, radius=18, width=2):
        if alpha <= 0.003:
            return
        f = None if fill is None else tuple(fill) + (int(235 * alpha),)
        o = None if outline is None else tuple(outline) + (int(255 * alpha),)
        self.d.rounded_rectangle(xyxy, radius=radius, fill=f, outline=o, width=width)

    def line(self, pts, color, alpha=1.0, width=3):
        if alpha > 0.003:
            self.d.line(pts, fill=tuple(color) + (int(255 * alpha),), width=width, joint="curve")

    def textsize(self, s, size, weight="Regular", display=False):
        b = self.d.multiline_textbbox((0, 0), s, font=font(size, weight, display))
        return b[2] - b[0], b[3] - b[1]

    def apply(self, img):
        base = Image.fromarray(to_uint8(img)).convert("RGBA")
        return np.asarray(Image.alpha_composite(base, self.layer).convert("RGB"))


def term_card(ov, t, t0, term, definition, dur=6.0, x0=90, y0=None):
    a = window(t, t0, t0 + dur, fade=0.45)
    if a <= 0:
        return
    slide = (1 - ramp(t, t0, t0 + 0.45)) * 30
    tw, _ = ov.textsize(term, 40, "SemiBold")
    dw, _ = ov.textsize(definition, 28)
    w = max(tw, dw) + 80
    x0, y0 = x0 - slide, (H - 250 if y0 is None else y0)
    ov.box((x0, y0, x0 + w, y0 + 150), fill=PANEL, outline=LINE, alpha=a)
    ov.box((x0, y0, x0 + 8, y0 + 150), fill=ACCENT, alpha=a, radius=4)
    ov.text((x0 + 40, y0 + 30), term, 40, "SemiBold", ACCENT, a)
    ov.text((x0 + 40, y0 + 88), definition, 28, "Regular", FG, a)


def compact_card(ov, t, t0, t1, term, definition):
    """A one-line term card in the band below the grid (scenes with the four-way grid)."""
    a = window(t, t0, t1, fade=0.45)
    if a <= 0:
        return
    s2 = "  ·  " + definition
    w1, _ = ov.textsize(term, 34, "SemiBold")
    w2, _ = ov.textsize(s2, 28)
    wtot = w1 + w2 + 70
    x0, y0 = (W - wtot) // 2, H - 112
    ov.box((x0, y0, x0 + wtot, y0 + 82), fill=PANEL, outline=LINE, alpha=a, radius=14)
    ov.box((x0, y0, x0 + 7, y0 + 82), fill=ACCENT, alpha=a, radius=4)
    ov.text((x0 + 36, y0 + 41), term, 34, "SemiBold", ACCENT, a, anchor="lm")
    ov.text((x0 + 36 + w1, y0 + 41), s2, 28, "Regular", FG, a, anchor="lm")


def caption(ov, t, t0, t1, s, y=H - 60, size=38, weight="SemiBold", color=FG):
    a = window(t, t0, t1, fade=0.4)
    ov.text((W // 2, y), s, size, weight, color, a, anchor="mm")


# ---------------------------------------------------------------- rendering
def render(mod, out, workers=2, frames=None):
    """Render mod.frame(t) over mod.NARR.duration; with the recording's audio when there is one."""
    n = int(round(mod.NARR.duration * FPS))
    if frames is not None:
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        for t in frames:
            Image.fromarray(mod.frame(t)).save(f"{out}_{t:06.2f}.png")
        return
    tmpdir = os.path.dirname(os.path.abspath(out))
    parts, procs = [], []
    chunk = (n + workers - 1) // workers
    here = os.path.dirname(os.path.abspath(__file__))
    for k in range(workers):
        a, b = k * chunk, min(n, (k + 1) * chunk)
        part = f"{tmpdir}/.part_{mod.__name__}_{k}.mp4"
        parts.append(part)
        procs.append(subprocess.Popen([sys.executable, "-c",
            f"import sys; sys.path.insert(0,{here!r}); import importlib, gvtk; "
            f"m=importlib.import_module({mod.__name__!r}); gvtk._render_range(m,{a},{b},{part!r})"]))
    for p in procs:
        if p.wait():
            sys.exit("render worker failed")
    lst = f"{tmpdir}/.parts_{mod.__name__}.txt"
    open(lst, "w").write("".join(f"file '{p}'\n" for p in parts))
    tmp = out[:-4] + ".tmp.mp4"
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst]
    if mod.NARR.recorded:
        # the picture may run on after the voice (a held last picture, a fly-by): pad the sound with silence
        cmd += ["-i", f"{AUDIO_DIR}/scene{mod.NARR.scene}.wav", "-map", "0:v", "-map", "1:a", "-c:v", "copy",
                "-af", "apad", "-c:a", "aac", "-b:a", "256k", "-t", f"{n / FPS:.3f}"]
    else:
        cmd += ["-c:v", "copy"]
    subprocess.run(cmd + ["-movflags", "+faststart", tmp], check=True)
    os.replace(tmp, out)
    for p in parts + [lst]:
        os.remove(p)


def _render_range(mod, a, b, part):
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
                           "-pix_fmt", "yuv420p", part], stdin=subprocess.PIPE)
    for i in range(a, b):
        ff.stdin.write(mod.frame(i / FPS).tobytes())
    ff.stdin.close()
    if ff.wait():
        sys.exit("ffmpeg failed")
