"""The fly-through computed three ways: Python Fly-By (A), web Fly-By (A on the GPU), Relativistic Andromeda (B).
Fly-through preset: eta 1.5, closest approach 1 kly, disc axis 32 deg from the motion; pointing ahead or behind; field 150 deg.
Same camera, field and exposure in all three (A's auto exposure, then fixed); all 10^6 stars; halo off."""
from pathlib import Path as _P
_HERE = _P(__file__).resolve().parent
_REPO = _HERE.parent
(_HERE / "out").mkdir(exist_ok=True)
import base64, io, sys, json
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib
matplotlib.use("Agg")
sys.path.insert(0, str(_REPO / "latency-method")); sys.path.insert(0, str(_HERE))
import relativistic_galaxy_flyby as A
from xcheck_stars import setup
from playwright.sync_api import sync_playwright

KPC, LN10 = A.KPC_LY, np.log(10)
ARGS = ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"]
T0 = -45 * KPC / np.sinh(1.5)
CASES = [("start, ahead", T0, "ahead"), ("t = -15 kyr, ahead", -15e3, "ahead"), ("t = -3 kyr, ahead", -3e3, "ahead"),
         ("t = 0, ahead", 0.0, "ahead"), ("t = +3 kyr, ahead", 3e3, "ahead"), ("t = +3 kyr, behind", 3e3, "behind"),
         ("t = +20 kyr, behind", 20e3, "behind")]

def py_render(demo, t, point):
    p = dict(A.PRESETS["Fly-through"]); p.pop("play"); p["time"] = t; p["point"] = point
    demo.apply(p)
    if demo.c_halo.get_status()[0]: demo.c_halo.set_active(0)
    if not demo.c_halo.get_status()[1]: demo.c_halo.set_active(1)
    demo.update(); E = demo.auto_E
    demo.c_halo.set_active(1)
    demo.busy = True; demo.S["logE"].set_val(E); demo.busy = False
    demo.update()
    beta, b, tt, r_e, pp, dist, D = demo.frame()
    c_e = A.scene_positions(np.zeros((1, 3)), tt, b, beta)[0][0]
    f, right, up = A.look_basis(demo.aim(c_e), -A.YHAT)
    return np.asarray(demo.image.get_array(), float), dict(E=float(E), f=f, right=right, up=up, t=float(tt),
                                                          lnRefA=float(demo.g.ln_reference(demo.table(), "Visible")))

def web_render(pg, t, point, E):
    url = pg.evaluate("""(a) => { const F = __fb; F.reset(); const p = Object.assign({}, F.PRESETS['Fly-through'], { play: false, time: a.t, point: a.point });
        F.applyPreset(p); F.st.playing = false; F.sliders.logE.value = a.E; F.checks.auto.checked = false; F.checks.halo.checked = false;
        F.resize(); F.render(); return [document.getElementById('sky').toDataURL('image/png'), F.st.lnRef]; }""", dict(t=t, point=point, E=E))
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(url[0].split(",")[1]))).convert("RGB"), float) / 255, url[1]

def b_render(pg, s, info, aim, lnRefB):
    M = s["M"]; to_m = lambda v: (M @ np.asarray(v)).tolist()
    E_B = info["E"] + (lnRefB - info["lnRefA"] - 2 * np.log(KPC)) / LN10
    a = dict(eta=s["eta"], O=s["O_m"].tolist(), vhat=s["vhat_m"].tolist(), right=to_m(info["right"]), up=to_m(info["up"]),
             logFov=np.log10(150.0), logE=E_B, logS=np.log10(25.0), aim=aim)
    res = pg.evaluate("""(a) => {
        const x = window.__xc, S = x.sliders, C = x.checks;
        S.eta.value = a.eta; S.logFov.value = a.logFov; S.logE.value = a.logE; S.logS.value = a.logS;
        C.halo.checked = false; C.pt.checked = false; C.doppler.checked = true; C.auto.checked = false;
        x.st.O = a.O; x.st.vhat = a.vhat; x.st.aim = a.aim; x.st.playing = false;
        const sub = (p, q) => p.map((v, i) => v - q[i]), dot = (p, q) => p[0]*q[0] + p[1]*q[1] + p[2]*q[2];
        const nrm = p => { const l = Math.hypot(...p); return p.map(v => v / l); };
        window.__camOverride = f => { const right = nrm(sub(a.right, f.map(v => v * dot(a.right, f))));
            const up = nrm(sub(sub(a.up, f.map(v => v * dot(a.up, f))), right.map(v => v * dot(a.up, right)))); return { f, right, up }; };
        x.resize(); x.render(); const v = x.view();
        return { url: document.getElementById("sky").toDataURL("image/png"), fB: v.cam.f };
    }""", a)
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(res["url"].split(",")[1]))).convert("RGB"), float) / 255, res

def main():
    demo = A.FlyBy(1_000_000)
    css_w = ".viewport{width:840px!important;height:560px!important;aspect-ratio:auto!important}.main{min-width:840px}"
    css_b = ".viewport{width:840px!important;height:560px!important;max-width:none!important;aspect-ratio:auto!important}"
    out, rows = [], []
    with sync_playwright() as pw:
        br = pw.chromium.launch(executable_path="/usr/bin/google-chrome", args=ARGS)
        pw_w = br.new_page(viewport={"width": 1700, "height": 1100}); pw_w.goto((_HERE / "test_pages/latency_method_test.html").as_uri()); pw_w.add_style_tag(content=css_w)
        pw_b = br.new_page(viewport={"width": 1700, "height": 1100}); pw_b.goto((_HERE / "test_pages/aberration_method_test.html").as_uri()); pw_b.add_style_tag(content=css_b)
        errs = []; [p.on("pageerror", lambda e: errs.append(str(e))) for p in (pw_w, pw_b)]
        pw_w.wait_for_function("window.__fb", timeout=180000); pw_b.wait_for_function("window.__xc && window.__xc.ready", timeout=180000)
        lnRefB = pw_b.evaluate("window.__xc.st.lnRef")
        for name, t, point in CASES:
            imgA, info = py_render(demo, t, point)
            imgW, lnRefW = web_render(pw_w, t, point, info["E"])
            s = setup((name, 1.5, 1e3, 32.0, 0.0, ("time", t)))
            imgB, resB = b_render(pw_b, s, info, "motion" if point == "ahead" else "behind", lnRefB)
            fA_m = s["M"] @ info["f"]
            cor = lambda p, q: np.corrcoef(p.mean(2).ravel(), q.mean(2).ravel())[0, 1]
            r = dict(case=name, E=info["E"], aim_angle_deg=float(np.degrees(np.arccos(np.clip(np.dot(fA_m, resB["fB"]), -1, 1)))),
                     web_A=cor(imgW, imgA), web_B=cor(imgW, imgB), A_B=cor(imgA, imgB), mean_A=imgA.mean(), mean_web=imgW.mean(), mean_B=imgB.mean())
            rows.append(r)
            print(f"{name:22s} E 10^{r['E']:.2f}  aim A vs B {r['aim_angle_deg']:.1e} deg  corr web-B {r['web_B']:.4f}  web-A {r['web_A']:.4f}  A-B {r['A_B']:.4f}"
                  f"   mean A {r['mean_A']:.4f} web {r['mean_web']:.4f} B {r['mean_B']:.4f}")
            out.append((name, imgA, imgW, imgB))
        print("errors:", errs or "none")
        br.close()
    w, h = 300, 200; font = ImageFont.load_default()
    sheet = Image.new("RGB", (3 * w + 40, len(out) * (h + 24) + 26), "white"); d = ImageDraw.Draw(sheet)
    for j, lab in enumerate(["A: Python (observer frame)", "A: web, GPU (observer frame)", "B: Andromeda, GPU (galaxy frame)"]):
        d.text((10 + j * (w + 10) + 40, 6), lab, fill="black", font=font)
    for k, (name, *ims) in enumerate(out):
        y = 26 + k * (h + 24); d.text((10, y), name, fill="black", font=font)
        for j, im in enumerate(ims):
            sheet.paste(Image.fromarray((np.clip(im, 0, 1) * 255).astype(np.uint8)).resize((w, h), Image.LANCZOS), (10 + j * (w + 10), y + 12))
    sheet.save(str(_HERE / "out" / "flythrough_triples.png"))
    json.dump(rows, open(str(_HERE / "out" / "flythrough_rows.json"), "w"), default=float, indent=1)

if __name__ == "__main__":
    main()
