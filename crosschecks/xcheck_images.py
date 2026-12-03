"""Render the five cases with each demonstration's own code and put the telescope views side by side.

A: relativistic_galaxy_flyby.py with all 10^6 stars, halo off, fixed exposure.
B: relativistic_andromeda.html (instrumented test copy) in headless Chrome, with B's state set from the
   bridge (observer position and velocity in the galaxy frame), A's camera roll, A's field of view, and the
   exposure converted between the two demos' references.
"""
from pathlib import Path as _P
_HERE = _P(__file__).resolve().parent
_REPO = _HERE.parent
(_HERE / "out").mkdir(exist_ok=True)
import base64, io, json, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib
matplotlib.use("Agg")

sys.path.insert(0, str(_REPO / "latency-method"))
sys.path.insert(0, str(_HERE))
import relativistic_galaxy_flyby as A
from xcheck_stars import CASES, setup

KPC = A.KPC_LY
LN10 = np.log(10.0)


def a_render(demo, case):
    name, eta, b, tilt, turn, (kind, x) = case
    p = {"eta": eta, "logb": np.log10(b), "axis": "custom"}
    demo.busy = True
    demo.S["eta"].set_val(eta); demo.S["logb"].set_val(np.log10(b))
    demo.S["tilt"].set_val(tilt); demo.S["turn"].set_val(turn)
    demo.set_effects(True, True, True)
    if demo.c_halo.get_status()[0]: demo.c_halo.set_active(0)
    demo.S["logS"].set_val(np.log10(25.0))
    demo.busy = False
    demo.rescale_timeline()
    if eta > 0:
        demo.jump(**({"theta": x} if kind == "theta" else {"time": x}))
    if name == "At rest" or name.startswith("Fly-by"):
        demo.busy = True; demo.S["logfov"].set_val(np.log10(30.0)); demo.busy = False
    else:
        demo.fit_fov()
    # exposure: let auto exposure choose a level, then fix it
    if not demo.c_halo.get_status()[1]: demo.c_halo.set_active(1)
    demo.update(); E = demo.auto_E
    demo.c_halo.set_active(1)
    demo.busy = True; demo.S["logE"].set_val(E); demo.busy = False
    demo.update()
    beta, bb, t, r_e, pp, dist, D = demo.frame()
    c_e = A.scene_positions(np.zeros((1, 3)), t, bb, beta)[0][0]
    f, right, up = A.look_basis(demo.aim(c_e), -A.YHAT)
    img = np.asarray(demo.image.get_array(), float)
    return img, dict(E=float(E), logfov=float(demo.S["logfov"].val), f=f, right=right, up=up,
                     lnRefA=float(demo.g.ln_reference(demo.table(), "Visible")))


def b_render(page, s, info):
    M = s["M"]
    to_m = lambda v: (M @ np.asarray(v)).tolist()
    E_B = info["E"] + (info["lnRefB"] - info["lnRefA"] - 2 * np.log(KPC)) / LN10
    args = dict(eta=s["eta"], O=s["O_m"].tolist(), vhat=s["vhat_m"].tolist() if s["eta"] > 0 else [0, 0, 1],
                right=to_m(info["right"]), up=to_m(info["up"]), logFov=info["logfov"], logE=E_B, logS=np.log10(25.0))
    res = page.evaluate("""(a) => {
        const x = window.__xc, S = x.sliders, C = x.checks;
        S.eta.value = a.eta; S.logFov.value = a.logFov; S.logE.value = a.logE; S.logS.value = a.logS;
        C.halo.checked = false; C.pt.checked = false; C.doppler.checked = true;
        x.st.O = a.O; x.st.vhat = a.vhat; x.st.aim = "galaxy"; x.st.playing = false;
        const sub = (p, q) => p.map((v, i) => v - q[i]), dot = (p, q) => p[0]*q[0] + p[1]*q[1] + p[2]*q[2];
        const nrm = p => { const l = Math.hypot(...p); return p.map(v => v / l); };
        window.__camOverride = f => {             // A's roll: Gram-Schmidt A's right and up against B's own f
            const right = nrm(sub(a.right, f.map(v => v * dot(a.right, f))));
            const up = nrm(sub(sub(a.up, f.map(v => v * dot(a.up, f))), right.map(v => v * dot(a.up, right))));
            return { f, right, up };
        };
        x.resize(); x.render();
        const v = x.view();
        return { W: x.W, H: x.H, url: document.getElementById("sky").toDataURL("image/png"),
                 logE: Number(S.logE.value), fB: v.cam.f, D: v.centre.D };
    }""", args)
    img = np.asarray(Image.open(io.BytesIO(base64.b64decode(res["url"].split(",")[1]))).convert("RGB"), float) / 255
    return img, res, E_B


def main():
    from playwright.sync_api import sync_playwright
    demo = A.FlyBy(1_000_000)
    with sync_playwright() as pw:
        br = pw.chromium.launch(executable_path="/usr/bin/google-chrome",
                                args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader",
                                      "--ignore-gpu-blocklist"])
        page = br.new_page(viewport={"width": 1500, "height": 1000}, device_scale_factor=1)
        page.goto((_HERE / "test_pages/aberration_method_test.html").as_uri())
        page.add_style_tag(content=".viewport{width:840px!important;height:560px!important;max-width:none!important;aspect-ratio:auto!important}")
        page.wait_for_function("window.__xc && window.__xc.ready", timeout=180000)
        ok = page.evaluate("(() => { const c = document.createElement('canvas').getContext('webgl2'); "
                           "return c ? [!!c.getExtension('EXT_color_buffer_float'), !!c.getExtension('EXT_float_blend')] : null; })()")
        print("WebGL2 extensions (color_buffer_float, float_blend):", ok)
        lnRefB = page.evaluate("window.__xc.st.lnRef")
        pairs, report = [], []
        for case in CASES:
            s = setup(case)
            imgA, info = a_render(demo, case)
            info["lnRefB"] = lnRefB
            imgB, res, E_B = b_render(page, s, info)
            fA_m = s["M"] @ info["f"]
            aim = np.degrees(np.arccos(np.clip(np.dot(fA_m, res["fB"]), -1, 1)))
            # brightness agreement: compare the two images' linear-ish intensity after the same tone map
            gA, gB = imgA.mean(axis=2), imgB.mean(axis=2)
            corr = np.corrcoef(gA.ravel(), gB.ravel())[0, 1]
            report.append((case[0], res["W"], res["H"], info["E"], E_B, aim, corr, gA.mean(), gB.mean()))
            print(f"{case[0]:22s} canvas {res['W']}x{res['H']}  exposure A 10^{info['E']:.2f} -> B 10^{E_B:.2f} "
                  f"(B slider reads {res['logE']:.2f})  aim difference {aim:.2e} deg  image correlation {corr:.4f}  "
                  f"mean level A {gA.mean():.4f} B {gB.mean():.4f}")
            pairs.append((case[0], imgA, imgB))
        br.close()
    # figure: one row per case, A left, B right
    w, h = 420, 280
    font = ImageFont.load_default()
    sheet = Image.new("RGB", (2 * w + 30, len(pairs) * (h + 26) + 26), "white")
    d = ImageDraw.Draw(sheet)
    d.text((10 + w // 2 - 60, 6), "A: observer frame (Python)", fill="black", font=font)
    d.text((20 + w + w // 2 - 60, 6), "B: galaxy frame (browser)", fill="black", font=font)
    for k, (name, ia, ib) in enumerate(pairs):
        y = 26 + k * (h + 26)
        d.text((10, y), name, fill="black", font=font)
        for j, im in enumerate((ia, ib)):
            sheet.paste(Image.fromarray((np.clip(im, 0, 1) * 255).astype(np.uint8)).resize((w, h), Image.LANCZOS), (10 + j * (w + 10), y + 14))
    sheet.save(str(_HERE / "out" / "telescope_pairs.png"))
    json.dump([list(map(lambda v: v if isinstance(v, str) else float(v), r)) for r in report], open(str(_HERE / "out" / "images.json"), "w"))


if __name__ == "__main__":
    main()
