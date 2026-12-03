"""Relativistic Andromeda after the interface changes: presets, Reset, auto exposure, flight, readouts, layouts."""
from pathlib import Path as _P
_HERE = _P(__file__).resolve().parent
_REPO = _HERE.parent
(_HERE / "out").mkdir(exist_ok=True)
import sys, json, numpy as np
sys.path.insert(0, str(_REPO / "latency-method")); sys.path.insert(0, str(_HERE))
from playwright.sync_api import sync_playwright
ARGS = ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"]
STATE = """() => { const x = __xc; return JSON.stringify({ s: Object.fromEntries(Object.entries(x.sliders).map(([k, v]) => [k, +(+v.value).toFixed(6)])),
  c: Object.fromEntries(Object.entries(x.checks).map(([k, v]) => [k, v.checked])), aim: x.st.aim, band: x.st.band, O: x.st.O.map(v => +v.toFixed(6)), lnRef: +x.st.lnRef.toFixed(8) }); }"""
ROWS = "() => Object.fromEntries([...document.querySelectorAll('#info dt')].map(d => [d.textContent, d.nextElementSibling.innerText]))"
with sync_playwright() as pw:
    br = pw.chromium.launch(executable_path="/usr/bin/google-chrome", args=ARGS)
    pg = br.new_page(viewport={"width": 1500, "height": 1000}, device_scale_factor=1)
    errs = []; pg.on("pageerror", lambda e: errs.append(str(e))); pg.on("console", lambda m: m.type == "error" and errs.append(m.text))
    pg.goto((_HERE / "test_pages/aberration_method_test.html").as_uri()); pg.wait_for_function("window.__xc && window.__xc.ready", timeout=180000)
    pg.wait_for_timeout(500)
    fresh = pg.evaluate(STATE); img0 = pg.evaluate("document.getElementById('sky').toDataURL()")
    print("start tag:", pg.inner_text("#tag"), "|", pg.inner_text("#tag2"))
    pg.screenshot(path="b5_desktop.png", full_page=True)
    for name in pg.evaluate("Object.keys(__xc.PRESETS)"):
        pg.click(f"[data-preset='{name}']"); pg.wait_for_timeout(400)
        pg.evaluate("__xc.st.playing = false"); pg.evaluate("__xc.render(); __xc.updateReadouts()")
        mean = pg.evaluate("(() => { const c = document.getElementById('sky'), g = document.createElement('canvas'); g.width = 200; g.height = 133; const x = g.getContext('2d'); x.drawImage(c, 0, 0, 200, 133); const d = x.getImageData(0, 0, 200, 133).data; let s = 0; for (let i = 0; i < d.length; i += 4) s += d[i] + d[i+1] + d[i+2]; return s / (d.length / 4 * 3 * 255); })()")
        print(f"{name:24s} mean {mean:.4f}  tag: {pg.inner_text('#tag')}")
        pg.locator(".viewport").screenshot(path=f"b5_preset_{name[:6].replace(' ', '_').replace(',', '')}.png")
    # scramble, then Reset
    pg.evaluate("""() => { const x = __xc; for (const [k, s] of Object.entries(x.sliders)) s.value = (+s.min + +s.max) / 2 + 0.1; for (const c of Object.values(x.checks)) c.checked = !c.checked; x.st.aim = 'motion'; }""")
    pg.click("[data-band='Near-IR']"); pg.wait_for_timeout(200)
    pg.click("#reset"); pg.wait_for_timeout(500)
    after = pg.evaluate(STATE); img1 = pg.evaluate("document.getElementById('sky').toDataURL()")
    print("Reset restores state:", after == fresh, "| image identical:", img0 == img1)
    if after != fresh: print(json.loads(fresh)); print(json.loads(after))
    # presets leave the band and pace alone
    pg.click("[data-band='UV']"); pg.evaluate("__xc.sliders.rate.value = 4"); pg.click("[data-preset='Receding, η = 2']"); pg.wait_for_timeout(200)
    print("after preset: band UV kept:", pg.evaluate("__xc.st.band.map(v => v*1e9)"), "rate kept:", pg.evaluate("__xc.sliders.rate.value"))
    pg.click("#reset"); pg.wait_for_timeout(300)
    # flight: play, then Start
    pg.click("[data-preset='Approaching, η = 2']"); pg.wait_for_timeout(200)
    d0 = pg.evaluate("Math.hypot(...__xc.st.O)"); pg.click("#play"); pg.wait_for_timeout(1500); pg.click("#play")
    d1 = pg.evaluate("Math.hypot(...__xc.st.O)"); rows = pg.evaluate(ROWS)
    print(f"flight: {d0:.2f} -> {d1:.2f} kpc; clocks {rows['galaxy-frame time']} / {rows['your clock']}; play label {pg.inner_text('#play')}")
    pg.click("#rewind"); pg.wait_for_timeout(300); print("Start:", f"{pg.evaluate('Math.hypot(...__xc.st.O)'):.2f} kpc", pg.evaluate(ROWS)["galaxy-frame time"])
    # auto exposure: a few levels
    for name in ["At rest", "Approaching, η = 2", "Receding, η = 2"]:
        pg.click(f"[data-preset='{name}']"); pg.check("#auto"); pg.wait_for_timeout(300)
        print(f"auto exposure, {name}: 10^{pg.evaluate('__xc.st.autoE'):.2f}")
    pg.click("#reset"); pg.wait_for_timeout(300)
    print("rows at rest:", pg.evaluate(ROWS))
    pg.click("[data-preset='Passing by, η = 2']"); pg.wait_for_timeout(300); print("rows passing by:", pg.evaluate(ROWS))
    # phone, dark
    ph = br.new_page(viewport={"width": 390, "height": 844}, device_scale_factor=2, has_touch=True, color_scheme="dark")
    ph.on("pageerror", lambda e: errs.append(str(e)))
    ph.goto((_HERE / "test_pages/aberration_method_test.html").as_uri()); ph.wait_for_function("window.__xc && window.__xc.ready", timeout=180000); ph.wait_for_timeout(500)
    print("phone width:", ph.evaluate("document.documentElement.scrollWidth"))
    ph.screenshot(path="b5_phone.png", full_page=True)
    md = br.new_page(viewport={"width": 1100, "height": 900}); md.goto((_HERE / "test_pages/aberration_method_test.html").as_uri()); md.wait_for_function("window.__xc && window.__xc.ready", timeout=180000); md.wait_for_timeout(400)
    md.screenshot(path="b5_medium.png", full_page=True); print("1100 px width:", md.evaluate("document.documentElement.scrollWidth"))
    print("errors:", errs or "none")
    br.close()
