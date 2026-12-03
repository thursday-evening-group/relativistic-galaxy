"""Screen captures of the two demos (headless Chrome, SwiftShader WebGL 2, all 10^6 stars) for scene 10: a preset,
then the rapidity slider dragged with an eased motion. Frames at 15 fps; the slider thumb's position is saved
for the cursor drawn over the capture."""
import json, os
from pathlib import Path
DOCS = Path(__file__).resolve().parent.parent / "docs"
import numpy as np
from playwright.sync_api import sync_playwright

ARGS = ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"]
FPS, HOLD0, DRAG, HOLD1 = 15, 1.5, 6.0, 2.5
JOBS = [("latency", str(DOCS / "latency-method/index.html"), "Penrose–Terrell", 0.0, 2.5),
        ("aberration", str(DOCS / "aberration-method/index.html"), "Passing by, η = 2", 0.0, 2.0)]

with sync_playwright() as pw:
    br = pw.chromium.launch(executable_path="/usr/bin/google-chrome", args=ARGS)
    for name, path, preset, e0, e1 in JOBS:
        out = str(Path(__file__).resolve().parent / "assets" / "browser" / name); os.makedirs(out, exist_ok=True)
        pg = br.new_page(viewport={"width": 1600, "height": 900}, device_scale_factor=1.2)
        pg.goto("file://" + path); pg.wait_for_timeout(4000)
        pg.click(f'[data-preset="{preset}"]'); pg.wait_for_timeout(800)
        pg.evaluate("window.scrollTo(0, 0)"); pg.wait_for_timeout(300)
        n = int(round((HOLD0 + DRAG + HOLD1) * FPS)); cur = []
        for i in range(n):
            t = i / FPS
            s = np.clip((t - HOLD0) / DRAG, 0, 1); s = s * s * (3 - 2 * s)
            v = e0 + (e1 - e0) * s
            pg.evaluate("v => { const s = document.getElementById('eta'); s.value = v; s.dispatchEvent(new Event('input', {bubbles: true})); }", float(v))
            pg.wait_for_timeout(60)
            bb = pg.eval_on_selector("#eta", "e => { const r = e.getBoundingClientRect(); return [r.x, r.y, r.width, r.height]; }")
            x = (bb[0] + 8 + (bb[2] - 16) * v / 5.0) * 1.2; y = (bb[1] + bb[3] / 2) * 1.2
            cur.append([x, y, float(v)])
            pg.screenshot(path=f"{out}/{i:04d}.png")
        json.dump(cur, open(f"{out}/cursor.json", "w"))
        print(name, n, "frames")
    br.close()
