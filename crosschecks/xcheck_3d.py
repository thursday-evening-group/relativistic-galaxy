"""The web Fly-By's 3D view against the Python Fly-By's 3D view (render_3d), 10^6 stars, 840 x 560."""
from pathlib import Path as _P
_HERE = _P(__file__).resolve().parent
_REPO = _HERE.parent
(_HERE / "out").mkdir(exist_ok=True)
import base64, io, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib
matplotlib.use("Agg")
sys.path.insert(0, str(_REPO / "latency-method"))
import relativistic_galaxy_flyby as A
from playwright.sync_api import sync_playwright

ARGS = ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"]
TH0 = A._theta0(2.0)
# name, preset, theta (None: preset's), camera (az, el, zoom), ghost, identity
CASES = [
    ("Head-on (preset)", "Head-on", None, (0, 10, 1), False, False),
    ("Fly-by at 25°", "Fly-by", 25.0, (0, 10, 1), False, False),
    ("Penrose–Terrell, orbited", "Penrose-Terrell", None, (40, 25, 1), False, False),
    ("Head-on + true positions", "Head-on", None, (0, 10, 0.6), True, False),
    ("At rest", "At rest", None, (-30, 30, 1), False, False),
    ("Identity, seen at 60°", "Fly-by", 60.0, (0, 10, 1), False, True),
    ("Crescent, eta 5", "Crescent", None, (20, 15, 1), False, False),
]

def py_render(demo, case):
    name, preset, theta, (az, el, zoom), ghost, ident = case
    demo.apply(A.PRESETS[preset]); demo.toggle_play(False)
    demo.r_view.set_active(1)
    demo.r_colour.set_active(1 if ident else 0)
    if demo.c_layers.get_status()[0] != ghost: demo.c_layers.set_active(0)
    if theta is not None: demo.jump(theta=theta)
    demo.state.update(cam_az=az, cam_el=el, cam_zoom=zoom)
    demo.update()
    img = np.asarray(demo.image.get_array(), float)
    demo.r_colour.set_active(0)
    if demo.c_layers.get_status()[0]: demo.c_layers.set_active(0)
    return img

def web_render(pg, case):
    name, preset, theta, (az, el, zoom), ghost, ident = case
    res = pg.evaluate("""(a) => {
        const F = window.__fb;
        F.reset(); F.applyPreset(F.PRESETS[a.preset]); F.st.playing = false;
        F.st.view = "3d"; F.st.colour = a.ident ? "identity" : "light"; F.checks.l3True.checked = a.ghost;
        if (a.theta !== null) { F.st.theta = a.theta; F.rescaleTimeline(); }
        F.st.az = a.az; F.st.el = a.el; F.st.zoom = a.zoom;
        F.resize(); const fi = F.render(); F.drawOverlays(fi); F.updateReadouts();
        const sky = document.getElementById("sky"), ov = document.getElementById("ov");
        const c = document.createElement("canvas"); c.width = sky.width; c.height = sky.height;
        const g = c.getContext("2d"); g.drawImage(sky, 0, 0); g.drawImage(ov, 0, 0, c.width, c.height);
        const rows = {}; F.ROWS.forEach((r, i) => rows[r] = document.getElementById("r" + i).innerText);
        return { sky: sky.toDataURL("image/png"), both: c.toDataURL("image/png"), scale: F.st.scale3, rows };
    }""", dict(preset=preset.replace("Penrose-Terrell", "Penrose–Terrell"), theta=theta, az=az, el=el, zoom=zoom, ghost=ghost, ident=ident))
    dec = lambda u: np.asarray(Image.open(io.BytesIO(base64.b64decode(u.split(",")[1]))).convert("RGB"), float) / 255
    return dec(res["sky"]), dec(res["both"]), res

def main():
    demo = A.FlyBy(1_000_000)
    css = ".viewport{width:840px!important;height:560px!important;aspect-ratio:auto!important}.main{min-width:840px}"
    out = []
    with sync_playwright() as pw:
        br = pw.chromium.launch(executable_path="/usr/bin/google-chrome", args=ARGS)
        pg = br.new_page(viewport={"width": 1700, "height": 1100}, device_scale_factor=1)
        errs = []; pg.on("console", lambda m: m.type in ("error", "warning") and errs.append(m.text)); pg.on("pageerror", lambda e: errs.append(str(e)))
        pg.goto((_HERE / "test_pages/latency_method_test.html").as_uri()); pg.add_style_tag(content=css)
        pg.wait_for_function("window.__fb", timeout=180000)
        for case in CASES:
            imgP = py_render(demo, case)
            imgW, both, res = web_render(pg, case)
            gP, gW = imgP.mean(2), imgW.mean(2)
            cor = np.corrcoef(gP.ravel(), gW.ravel())[0, 1]
            # correlation after a small blur, which is insensitive to the sprite-versus-splat difference
            from scipy.ndimage import gaussian_filter
            corb = np.corrcoef(gaussian_filter(gP, 1.5).ravel(), gaussian_filter(gW, 1.5).ravel())[0, 1]
            col = lambda im: (im.reshape(-1, 3)[im.mean(2).ravel() > 0.15]).mean(0)
            print(f"{case[0]:28s} corr {cor:.4f}  blurred {corb:.4f}  mean P {gP.mean():.4f} web {gW.mean():.4f}  "
                  f"colour P {np.round(col(imgP), 3)} web {np.round(col(imgW), 3)}  depth {res['rows']['3D depth stretch']}")
            out.append((case[0], imgP, both))
        print("console:", errs if errs else "clean")
        br.close()
    w, h = 420, 280
    sheet = Image.new("RGB", (2 * w + 30, len(out) * (h + 22) + 24), "white")
    d = ImageDraw.Draw(sheet); font = ImageFont.load_default()
    d.text((10 + 120, 6), "Python 3D view (no overlays)", fill="black", font=font)
    d.text((20 + w + 120, 6), "web 3D view (with overlays)", fill="black", font=font)
    for k, (name, a, b) in enumerate(out):
        y = 24 + k * (h + 22); d.text((10, y), name, fill="black", font=font)
        for j, im in enumerate((a, b)):
            sheet.paste(Image.fromarray((np.clip(im, 0, 1) * 255).astype(np.uint8)).resize((w, h), Image.LANCZOS), (10 + j * (w + 10), y + 14))
    sheet.save(str(_HERE / "out" / "web_3d_pairs.png"))

if __name__ == "__main__":
    main()
