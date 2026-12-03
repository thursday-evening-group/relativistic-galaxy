"""Make the pictures that scenes 1 and 10 read from assets/ (not kept in the repository):

  python3 make_assets.py galaxy              Andromeda at rest from Earth (field 6 deg, 2880 x 1620) and a close-up of an arm
  python3 make_assets.py star CLIP.mp4       frames 2-13 s of the star video's scene 4 (the direction sweep), above its caption
  python3 browser_capture.py                 the two demos in headless Chrome, with the rapidity slider dragged (scene 10)
"""
import subprocess
import sys
from pathlib import Path

import numpy as np

ASSETS = Path(__file__).resolve().parent / "assets"
ASSETS.mkdir(exist_ok=True)

if sys.argv[1] == "galaxy":
    import gcore
    O, _ = gcore.b_state(0.0, 765.0, 77.0, -90.0, 0.0)          # the Aberration Method's "At rest" view from Earth
    im, _ = gcore.ship_view(0.0, O, np.array([1.0, 0, 0]), 2880, 1620, 6.0, aim="galaxy")
    np.save(ASSETS / "rest_6deg.npy", im.astype(np.float32))
    d = np.array([9.0, 3.0, 0.0]) - O                            # a point in the disc, kpc, model axes
    im, _ = gcore.ship_view(0.0, O, np.array([1.0, 0, 0]), 1920, 1080, 0.6, aim=d / np.linalg.norm(d))
    np.save(ASSETS / "rest_zoom.npy", im.astype(np.float32))
elif sys.argv[1] == "star":
    out = ASSETS / "star_clip04"
    out.mkdir(exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", "2", "-t", "11", "-i", sys.argv[2],
                    "-vf", "fps=30,crop=1920:880:0:0", str(out / "%04d.png")], check=True)
