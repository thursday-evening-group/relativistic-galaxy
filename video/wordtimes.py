"""Word timings for one scene: pocketsphinx recognition, then the script's words matched to the recognised ones
(difflib); script words with no match get times interpolated between their matched neighbours.
Usage: python3 wordtimes.py N   (reads final_clean/sceneN.wav, writes timings/sceneN.json and timings/sceneN_report.txt)"""
import json, re, subprocess, sys, difflib
import numpy as np
from pocketsphinx import Decoder

N = sys.argv[1]
AUD = "/home/claude/galvideo/audio"
narr = json.load(open("/home/claude/work/narr.json"  # per-scene narration, written by set_paras.py))[N]
norm = lambda w: re.sub(r"[^a-z0-9%°'-]", "", w.lower().replace("’", "'"))
script = [w for p in narr for w in p.split() if norm(w)]

pcm = subprocess.run(["ffmpeg", "-v", "error", "-i", f"{AUD}/final_clean/scene{N}.wav", "-ac", "1", "-ar", "16000",
                      "-f", "s16le", "-"], capture_output=True, check=True).stdout
dec = Decoder(samprate=16000)
dec.start_utt(); dec.process_raw(pcm, full_utt=True); dec.end_utt()
rec = []
fr = 100.0  # frames per second
for seg in dec.seg():
    w = re.sub(r"\(\d+\)$", "", seg.word)
    if w.startswith("<") or w.startswith("[") or w in ("<s>", "</s>", "<sil>"):
        continue
    rec.append((norm(w), seg.start_frame / fr, seg.end_frame / fr))

# spell numbers the way the recogniser hears them is not needed: matching is on the script's own words
A = [norm(w) for w in script]
B = [r[0] for r in rec]
sm = difflib.SequenceMatcher(None, A, B, autojunk=False)
t = [None] * len(A)
for a, b, n in sm.get_matching_blocks():
    for k in range(n):
        t[a + k] = rec[b + k][1]
matched = sum(x is not None for x in t)
# interpolate
idx = [i for i, x in enumerate(t) if x is not None]
dur = len(pcm) / 2 / 16000
for i in range(len(t)):
    if t[i] is None:
        lo = max([j for j in idx if j < i], default=None)
        hi = min([j for j in idx if j > i], default=None)
        if lo is None:
            t[i] = max(0.0, t[hi] - 0.4 * (hi - i))
        elif hi is None:
            t[i] = min(dur, t[lo] + 0.4 * (i - lo))
        else:
            t[i] = t[lo] + (t[hi] - t[lo]) * (i - lo) / (hi - lo)
json.dump([{"word": w, "start": round(x, 3)} for w, x in zip(script, t)], open(f"{AUD}/timings/scene{N}.json", "w"), indent=0)
with open(f"{AUD}/timings/scene{N}_report.txt", "w") as f:
    f.write(f"script words {len(A)}, recognised {len(B)}, matched {matched} ({100*matched/len(A):.0f}%)\n")
    f.write("recognised: " + " ".join(B) + "\n")
print(open(f"{AUD}/timings/scene{N}_report.txt").read()[:400])
