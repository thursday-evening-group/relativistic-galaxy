from pathlib import Path as _P
_HERE = _P(__file__).resolve().parent
_REPO = _HERE.parent
(_HERE / "out").mkdir(exist_ok=True)
import sys, numpy as np, matplotlib
matplotlib.use("Agg")
sys.path.insert(0, str(_REPO / "latency-method")); sys.path.insert(0, str(_HERE))
import relativistic_galaxy_flyby as A
import xcheck_images as XI, xcheck_web as XW
from xcheck_stars import CASES
from playwright.sync_api import sync_playwright
demo = A.FlyBy(1_000_000)
case = CASES[2]                                    # Penrose-Terrell: axis along the motion, abeam, eta 2
imgA0, info = XI.a_render(demo, case)
cor = lambda p, q: np.corrcoef(p.mean(2).ravel(), q.mean(2).ravel())[0, 1]
with sync_playwright() as pw:
    br = pw.chromium.launch(executable_path="/usr/bin/google-chrome", args=XW.ARGS)
    pg = XW.page_for(br, (_HERE / "test_pages/latency_method_test.html").as_uri(), ".viewport{width:840px!important;height:560px!important;aspect-ratio:auto!important}.main{min-width:840px}")
    pg.wait_for_function("window.__fb", timeout=180000)
    def web(js_extra):
        XW.web_render(pg, case, info)                  # base state
        return pg.evaluate("""(js) => { const F = window.__fb; (new Function("F", js))(F); F.resize(); F.render(); F.updateReadouts();
            return { url: document.getElementById("sky").toDataURL("image/png"), tag: document.getElementById("tag").innerText,
                     note: document.getElementById("note").innerText, autoE: F.st.autoE, fov: Number(F.sliders.logfov.value) }; }""", js_extra)
    import base64, io
    from PIL import Image

    def img(r): return np.asarray(Image.open(io.BytesIO(base64.b64decode(r["url"].split(",")[1]))).convert("RGB"), float) / 255
    def py(fn):
        XI.a_render(demo, case); fn(); demo.update(); return np.asarray(demo.image.get_array(), float)
    tests = [
        ("ruler view (contraction only)", "F.checks.fxD.checked = false;", lambda: demo.set_effects(True, False, True)),
        ("Rømer view (delay only)", "F.checks.fxC.checked = false;", lambda: demo.set_effects(False, True, True)),
        ("Newtonian (neither)", "F.checks.fxC.checked = false; F.checks.fxD.checked = false;", lambda: demo.set_effects(False, False, True)),
        ("Doppler off", "F.checks.fxS.checked = false;", lambda: demo.set_effects(True, True, False)),
        ("identity colours", "F.st.colour = 'identity';", lambda: demo.r_colour.set_active(1)),
        ("fixed pointing", "F.st.point = 'fixed';", lambda: demo.r_point.set_active(1)),
    ]
    for name, js, fn in tests:
        rW = web(js); iA = py(fn)
        print(f"{name:32s} corr web-Python {cor(img(rW), iA):.4f}   note: {rW['note'][:60]!r}")
        demo.set_effects(True, True, True); demo.r_colour.set_active(0); demo.r_point.set_active(0)
    # auto exposure and Fit, Fly-by preset moment
    rW = pg.evaluate("""() => { const F = window.__fb; F.applyPreset({ eta: 2, axis: "toward the observer", theta: 25, auto: true });
        F.resize(); F.render(); F.updateReadouts(); return { autoE: F.st.autoE, tag: document.getElementById("tag").innerText }; }""")
    demo.apply({"eta": 2.0, "axis": "toward the observer", "theta": 25.0, "auto": True}); demo.update()
    print(f"auto exposure, Fly-by at 25°: web 10^{rW['autoE']:.2f}   Python (1e6 stars) 10^{demo.auto_E:.2f}")
    rW = pg.evaluate("""() => { const F = window.__fb; F.applyPreset({ eta: 2, axis: "along the motion", theta: 90, fit: true });
        return 10 ** Number(F.sliders.logfov.value); }""")
    demo.apply({"eta": 2.0, "axis": "along the motion", "theta": 90.0, "fit": True})
    print(f"Fit, Penrose–Terrell: web {rW:.1f}°   Python {10 ** demo.S['logfov'].val:.1f}°")
    # X-ray band reference and Reset
    r = pg.evaluate("""() => { const F = window.__fb; F.setBand("X-ray"); const x = F.st.lnRef; F.setBand("Visible"); return x; }""")
    print(f"X-ray band reference: web {r:.6f}   Python {demo.g.ln_reference(A.ChannelTable(A.BANDS['X-ray']), 'X-ray-test') + 2 * np.log(A.KPC_LY):.6f}")
    r = pg.evaluate("""() => { const F = window.__fb; F.applyPreset({ eta: 5, axis: "along the motion", logb: 4, theta: 30, logE: 9, fit: true });
        F.checks.halo.checked = true; F.st.colour = "identity"; F.setBand("UV"); F.reset();
        const S = F.sliders; return { eta: S.eta.value, logb: S.logb.value, tilt: S.tilt.value, fov: S.logfov.value, E: S.logE.value, halo: F.checks.halo.checked,
                 colour: F.st.colour, band: F.st.band, theta: F.st.theta, t: document.getElementById("t").value }; }""")
    print("after Reset:", r)
    br.close()
