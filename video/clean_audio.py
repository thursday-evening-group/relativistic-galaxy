"""Clean the narration with as light a touch as possible.

Version 2 (2 November 2026). Version 1 used spectral noise reduction on every
scene, fairly fast compression and a 12% time-stretch; together they made the
voice sound echoey and harsh. This version:
  * declips only where the recording clipped (scene 8),
  * removes rumble below 75 Hz and the 60 Hz mains hum,
  * uses noise reduction only on scene 1 (a fan or furnace was running),
  * tames sibilance with a de-esser,
  * evens out the level with slow, gentle compression,
  * sets the loudness with a plain gain change plus a peak limiter,
  * shortens only the longest pauses, and never time-stretches speech.

Usage: python3 clean_audio.py [scene numbers]   (raw/sceneN.aifc -> clean/sceneN.wav)
"""
import subprocess, sys, os
import numpy as np

FS = 48000
RAW, OUT = "final", "final_clean"
TARGET_LUFS = -16.0             # spoken-word standard; leaves room for peaks without squashing them
PEAK = 10 ** (-1.5 / 20)        # limiter ceiling, -1.5 dBFS
MAX_PAUSE = 0.6                 # pauses longer than this (s) are shortened to it
NR = {}                          # galaxy video: none needed so far (noise floor about -59 dB)
DECLIP = set()                   # none needed: the clipped spots in scene 2 (10 Dec) are coughs, silenced below
MUTE = {"2": [(44.0, 46.6), (47.65, 48.10), (66.55, 67.10), (109.20, 109.78)]}  # coughs in pauses, -60 dB, timing kept
CUTS = {}                                       # no edits: the user edits in iMovie

BASE = "highpass=f=75:poles=2,highpass=f=75:poles=2,equalizer=f=60:t=q:w=8:g=-18"
DEESS = "deesser=i=0.4:m=0.5:f=0.5:s=o"
COMP = "acompressor=threshold=-20dB:ratio=1.8:attack=20:release=300:knee=6"


def ffmpeg_to_array(src, af):
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", src, "-af", af, "-f", "f32le",
                        "-ac", "1", "-ar", str(FS), "-"], capture_output=True)
    if r.returncode:
        sys.exit(r.stderr.decode())
    return np.frombuffer(r.stdout, np.float32).copy()


def loudness(x):
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-f", "f32le", "-ar", str(FS), "-ac", "1",
                        "-i", "-", "-af", "ebur128=framelog=quiet", "-f", "null", "-"],
                       input=x.tobytes(), capture_output=True, text=False)
    lines = [l for l in r.stderr.decode().splitlines() if l.strip().startswith("I:")]
    return float(lines[-1].split()[1])


def crossfade_cut(x, a, b, fade=0.010):
    ia, ib, fx = int(a * FS), int(b * FS), int(fade * FS)
    ramp = np.linspace(0, 1, fx, dtype=np.float32)
    return np.concatenate([x[:ia], x[ia:ia + fx] * (1 - ramp) + x[ib:ib + fx] * ramp, x[ib + fx:]])


def speech_mask(x, w=480):
    n = len(x) // w
    r = 20 * np.log10(np.sqrt((x[:n * w].reshape(n, w) ** 2).mean(1)) + 1e-12)
    return r > np.percentile(r, 5) + 15, w


def shorten_pauses(x):
    sp, w = speech_mask(x)
    cuts, s = [], None
    for k, q in enumerate(sp):
        if not q and s is None:
            s = k
        if q and s is not None:
            dur = (k - s) * w / FS
            if s > 0 and dur > MAX_PAUSE:              # inner pause: keep MAX_PAUSE/2 at each end
                cuts.append((s * w / FS + MAX_PAUSE / 2, k * w / FS - MAX_PAUSE / 2))
            s = None
    for a, b in reversed(cuts):
        x = crossfade_cut(x, a, b, fade=0.030)
    return x


def trim_edges(x, pad=0.35):
    sp, w = speech_mask(x)
    idx = np.where(sp)[0]
    s0 = max(0, idx[0] * w - int(pad * FS))
    s1 = min(len(x), (idx[-1] + 1) * w + int(pad * FS))
    x = x[s0:s1].copy()
    f = int(0.05 * FS)
    x[:f] *= np.linspace(0, 1, f)
    x[-f:] *= np.linspace(1, 0, f)
    return x


def limiter(x, ceiling=PEAK, release=0.050, lookahead=0.005):
    """Look-ahead peak limiter: smooth gain, so only the rare peaks are touched."""
    la = int(lookahead * FS)
    need = np.minimum(1.0, ceiling / np.maximum(np.abs(x), 1e-9))
    # look-ahead: gain at t is the minimum needed over the next `la` samples
    from numpy.lib.stride_tricks import sliding_window_view
    padded = np.concatenate([need, np.ones(la)])
    g = sliding_window_view(padded, la + 1).min(axis=1)[:len(x)]
    # release smoothing
    a = np.exp(-1.0 / (release * FS))
    out = np.empty_like(g)
    cur = 1.0
    for i, v in enumerate(g):
        cur = v if v < cur else v + (cur - v) * a
        out[i] = cur
    return x * out, float((out < 10 ** (-1 / 20)).mean()), float(-20 * np.log10(out.min()))


def process(i):
    src = f"{RAW}/scene{i}.aifc"
    chain = ",".join((["adeclip"] if i in DECLIP else []) + [BASE] + ([NR[i]] if i in NR else []) + [DEESS, COMP])
    if i in MUTE:                     # attenuate coughs in the raw take before the compressor sees them
        y = ffmpeg_to_array(src, "anull")
        fx = int(0.03 * FS); g = np.ones(len(y), np.float32)
        for a, b in MUTE[i]:
            ia, ib = int(a * FS), int(b * FS)
            g[ia:ib] = np.minimum(g[ia:ib], 0.001)
            g[ia - fx:ia] = np.minimum(g[ia - fx:ia], np.linspace(1, 0.001, fx))
            g[ib:ib + fx] = np.minimum(g[ib:ib + fx], np.linspace(0.001, 1, fx))
        src = f"/tmp/scene{i}_muted.wav"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(FS), "-ac", "1", "-i", "-",
                        "-c:a", "pcm_f32le", src], input=(y * g).astype(np.float32).tobytes(), check=True)
    x = ffmpeg_to_array(src, chain)
    for a, b in sorted(CUTS.get(i, []), reverse=True):
        x = crossfade_cut(x, a, b)
    # No pause shortening or trimming: the clips must keep the recording's timing
    # exactly, so the user can edit picture and sound together in iMovie.
    x *= 10 ** ((TARGET_LUFS - loudness(x)) / 20)
    x, limited, deepest = limiter(x)
    out = f"{OUT}/scene{i}.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(FS), "-ac", "1", "-i", "-",
                    "-c:a", "pcm_s24le", out], input=x.astype(np.float32).tobytes(), check=True)
    return len(x) / FS, limited, deepest


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for i in sys.argv[1:] or [str(k) for k in range(1, 11)]:
        d, lim, deep = process(i)
        print(f"scene{i}: {d:6.1f} s; limiter reduces by more than 1 dB on {100 * lim:.2f}% of samples, at most {deep:.1f} dB")
