"""Report stretches of a clip where the picture is (nearly) empty: 2 frames a second, mean brightness above the background."""
import subprocess, sys, numpy as np
f = sys.argv[1]
w, h = 192, 108
raw = subprocess.run(["ffmpeg", "-v", "error", "-i", f, "-vf", f"fps=2,scale={w}:{h}", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                     capture_output=True).stdout
fr = np.frombuffer(raw, np.uint8).reshape(-1, h, w).astype(float)
bg = 14  # the background's grey level is about 14
content = ((fr - bg) > 18).mean(axis=(1, 2))     # fraction of pixels clearly above background
blank = content < 0.002
runs, s = [], None
for i, b in enumerate(list(blank) + [False]):
    if b and s is None: s = i
    if not b and s is not None:
        if (i - s) / 2 >= 2.0: runs.append((s / 2, i / 2))
        s = None
print(f, "blank stretches >= 2 s:", [(round(a, 1), round(b, 1)) for a, b in runs] or "none")
