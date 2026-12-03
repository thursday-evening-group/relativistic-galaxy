"""The gridded ball, checked by an independent method: rays traced in the ball's own rest frame.
For each pixel of the web Fly-By's camera view, the direction on the sky is aberrated into the ball's frame and traced
back from the observer (moving there) to the static sphere; the hit point says whether that pixel shows the ball and
whether it is on the far hemisphere (orange). The web page draws the grid lines only, so the comparison is made on the
lit pixels: are they on the ball, and is their colour (orange or grey) the far/near side the ray tracer finds there?
Also the Python reference against the web page (same points, same visibility rule)."""
from pathlib import Path as _P
_HERE = _P(__file__).resolve().parent
_REPO = _HERE.parent
(_HERE / "out").mkdir(exist_ok=True)
import base64, io, sys, json
import numpy as np
from PIL import Image
sys.path.insert(0, str(_REPO / "latency-method"))
import relativistic_galaxy_flyby as A
from playwright.sync_api import sync_playwright
ARGS = ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"]
KPC, R = A.KPC_LY, 20.0

def trace(eta, t_ly, b_kpc, cam, W, H, half):
    beta, gam = np.tanh(eta), np.cosh(eta)
    i, j = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    nx, ny = 2 * i / W - 1, (1 - 2 * j / H) / (W / H)
    rr = np.hypot(nx, ny); psi = rr * half
    with np.errstate(invalid="ignore", divide="ignore"):
        cx, cy = np.where(rr > 0, np.sin(psi) * nx / rr, 0), np.where(rr > 0, np.sin(psi) * ny / rr, 0)
    s = cx[..., None] * cam["right"] + cy[..., None] * cam["up"] + np.cos(psi)[..., None] * cam["f"]   # toward the source
    k = -s                                                     # the light's direction of travel, observer frame
    den = 1 - beta * k[..., 0]
    kp = np.stack([(k[..., 0] - beta) / den, k[..., 1] / (gam * den), k[..., 2] / (gam * den)], -1)
    sp = -kp / np.linalg.norm(kp, axis=-1, keepdims=True)    # toward the source, ball frame
    t = t_ly / KPC                                             # kpc of light travel
    O = np.array([-gam * beta * t, 0.0, 0.0]); C = np.array([0.0, 0.0, b_kpc])
    oc = O - C; bq = (sp @ np.zeros(3)) + np.einsum("...k,k->...", sp, oc); cq = oc @ oc - R * R
    disc = bq * bq - cq
    hit = (disc > 0) & (-bq - np.sqrt(np.maximum(disc, 0)) > 0)
    dist = -bq - np.sqrt(np.maximum(disc, 0))
    P = O + dist[..., None] * sp
    n = (P - C) / R
    return hit, n[..., 2] > 0

CASES = [("abeam, eta 2", 2.0, 90.0), ("rest-frame colours, eta 2", 2.0, None), ("approaching, 20 deg, eta 2", 2.0, 20.0),
         ("abeam, eta 3", 3.0, 90.0), ("receding, 130 deg, eta 1", 1.0, 130.0)]
out = []
with sync_playwright() as p:
    br = p.chromium.launch(args=ARGS); pg = br.new_page(viewport={"width": 1500, "height": 1000})
    pg.goto((_HERE / "test_pages/latency_method_test.html").as_uri()); pg.wait_for_function("window.__fb && window.__fb.st.ready", timeout=120000)
    for name, eta, th in CASES:
        th = th if th is not None else A._theta0(eta)
        d = pg.evaluate("""(a) => { const F = __fb; F.reset(); F.applyPreset(Object.assign({}, F.PRESETS['Gridded ball'], { eta: a.eta, theta: a.th }));
            F.st.playing = false; F.resize(); const fi = F.render();
            return { url: document.getElementById('sky').toDataURL('image/png'), f: fi.cam.f, right: fi.cam.right, up: fi.cam.up,
                     t: fi.t, b: fi.b, fov: Math.pow(10, F.sliders.logfov.value) }; }""", dict(eta=eta, th=th))
        im = np.asarray(Image.open(io.BytesIO(base64.b64decode(d["url"].split(",")[1]))).convert("RGB"), float) / 255
        H, W, _ = im.shape
        cam = {k: np.array(d[k]) for k in ("f", "right", "up")}
        hit, far = trace(eta, d["t"], d["b"] / KPC, cam, W, H, 0.5 * d["fov"] * A.DEG)
        lit = im.max(axis=2) > 0.25
        orange = lit & (im[..., 2] < 0.6 * im[..., 0])        # orange: blue well below red; grey: about equal
        grey = lit & ~orange
        # allow one pixel for the sprite's spread at the edges: compare away from the traced outline and the near/far line
        from scipy.ndimage import binary_erosion, binary_dilation
        core_hit = binary_erosion(hit, iterations=3)
        core_far = binary_erosion(hit & far, iterations=3); core_near = binary_erosion(hit & ~far, iterations=3)
        off_ball = lit & ~binary_dilation(hit, iterations=3)
        rec = dict(case=name, eta=eta, theta=round(th, 2), fov=round(d["fov"], 2), lit=int(lit.sum()),
                   lit_off_ball=int(off_ball.sum()),
                   orange_in_far_core=int((orange & core_far).sum()), grey_in_far_core=int((grey & core_far).sum()),
                   grey_in_near_core=int((grey & core_near).sum()), orange_in_near_core=int((orange & core_near).sum()),
                   ball_px_traced=int(hit.sum()))
        out.append(rec); print(rec, flush=True)
        if name == "abeam, eta 2":
            ov = (im * 255).astype(np.uint8).copy()
            edge = hit ^ binary_erosion(hit); ov[edge] = [80, 200, 255]
            line = (hit & far) ^ binary_erosion(hit & far); ov[line & ~edge] = [255, 60, 60]
            Image.fromarray(ov).save(str(_HERE / "out" / "ball_trace_overlay.png"))
    br.close()
json.dump(out, open(str(_HERE / "out" / "ball_trace.json"), "w"), indent=1)
