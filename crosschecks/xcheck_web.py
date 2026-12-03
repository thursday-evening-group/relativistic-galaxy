"""The web Fly-By (A on the GPU) against the Python Fly-By (A) and Relativistic Andromeda (B), five cases.
Same pointing, roll, field of view and exposure; all 10^6 stars; halo off."""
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
import xcheck_images as XI
from xcheck_stars import CASES, setup
from playwright.sync_api import sync_playwright

KPC = A.KPC_LY
ARGS = ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"]

def page_for(br, url, css):
    pg = br.new_page(viewport={"width": 1700, "height": 1100}, device_scale_factor=1)
    pg.goto(url); pg.add_style_tag(content=css)
    return pg

def web_render(pg, case, info):
    name, eta, b, tilt, turn, (kind, x) = case
    res = pg.evaluate("""(a) => {
        const F = window.__fb, S = F.sliders;
        F.reset();
        S.eta.value = a.eta; S.logb.value = Math.log10(a.b); S.tilt.value = a.tilt; S.turn.value = a.turn;
        S.logfov.value = a.logfov; S.logE.value = a.logE; S.logS.value = Math.log10(25);
        F.checks.halo.checked = false; F.checks.auto.checked = false;
        F.st.theta = a.kind === "theta" ? a.x : 90; F.rescaleTimeline();
        if (a.kind === "time" && a.eta > 0) F.setT(a.x);
        F.resize(); F.render(); F.updateReadouts();
        const rows = {}; F.ROWS.forEach((r, i) => rows[r] = document.getElementById("r" + i).innerText);
        return { url: document.getElementById("sky").toDataURL("image/png"), W: F.W, H: F.H, lnRef: F.st.lnRef, rows };
    }""", dict(eta=eta, b=b, tilt=tilt, turn=turn, logfov=info["logfov"], logE=info["E"], kind=kind, x=x))
    img = np.asarray(Image.open(io.BytesIO(base64.b64decode(res["url"].split(",")[1]))).convert("RGB"), float) / 255
    return img, res

def main():
    demo = A.FlyBy(1_000_000)
    css_web = ".viewport{width:840px!important;height:560px!important;aspect-ratio:auto!important}.main{min-width:840px}"
    css_b = ".viewport{width:840px!important;height:560px!important;max-width:none!important;aspect-ratio:auto!important}"
    out, rows = [], []
    with sync_playwright() as pw:
        br = pw.chromium.launch(executable_path="/usr/bin/google-chrome", args=ARGS)
        pw_web = page_for(br, (_HERE / "test_pages/latency_method_test.html").as_uri(), css_web)
        pw_b = page_for(br, (_HERE / "test_pages/aberration_method_test.html").as_uri(), css_b)
        pw_web.wait_for_function("window.__fb", timeout=180000); pw_b.wait_for_function("window.__xc && window.__xc.ready", timeout=180000)
        lnRefB = pw_b.evaluate("window.__xc.st.lnRef")
        for case in CASES:
            s = setup(case)
            imgA, info = XI.a_render(demo, case)
            info["lnRefB"] = lnRefB
            imgW, resW = web_render(pw_web, case, info)
            imgB, resB, _ = XI.b_render(pw_b, s, info)
            # Python readouts for the same state
            pyrows = {lab: txt.get_text() for lab, txt in zip(demo.info_rows, demo.info_vals)}
            gA, gW, gB = imgA.mean(2), imgW.mean(2), imgB.mean(2)
            cor = lambda p, q: np.corrcoef(p.ravel(), q.ravel())[0, 1]
            mism = [r for r in resW["rows"] if r in pyrows and resW["rows"][r].replace(" ", "").replace("×10", "×10") != pyrows[r].replace("$\\times10^{", "×10").replace("}$", "")]
            rows.append(dict(case=case[0], canvas=f"{resW['W']}x{resW['H']}", lnRef_web_minus_A=resW["lnRef"] - (info["lnRefA"] + 2 * np.log(KPC)),
                             corr_web_A=cor(gW, gA), corr_web_B=cor(gW, gB), corr_A_B=cor(gA, gB),
                             mean_A=gA.mean(), mean_web=gW.mean(), mean_B=gB.mean(), readout_mismatches=mism))
            r = rows[-1]
            print(f"{r['case']:22s} {r['canvas']}  lnRef diff {r['lnRef_web_minus_A']:+.2e}  corr web-A {r['corr_web_A']:.4f}  web-B {r['corr_web_B']:.4f}  A-B {r['corr_A_B']:.4f}"
                  f"   mean A {r['mean_A']:.4f} web {r['mean_web']:.4f} B {r['mean_B']:.4f}   readouts differing: {mism if mism else 'none'}")
            if mism:
                for m in mism: print("     ", m, "| web:", resW["rows"][m], "| python:", pyrows[m])
            out.append((case[0], imgA, imgW, imgB))
        br.close()
    w, h = 300, 200
    font = ImageFont.load_default()
    sheet = Image.new("RGB", (3 * w + 40, len(out) * (h + 24) + 26), "white")
    d = ImageDraw.Draw(sheet)
    for j, lab in enumerate(["A: Python (observer frame)", "A: web, GPU (observer frame)", "B: web, GPU (galaxy frame)"]):
        d.text((10 + j * (w + 10) + 40, 6), lab, fill="black", font=font)
    for k, (name, *ims) in enumerate(out):
        y = 26 + k * (h + 24)
        d.text((10, y), name, fill="black", font=font)
        for j, im in enumerate(ims):
            sheet.paste(Image.fromarray((np.clip(im, 0, 1) * 255).astype(np.uint8)).resize((w, h), Image.LANCZOS), (10 + j * (w + 10), y + 12))
    sheet.save(str(_HERE / "out" / "web_triples.png"))
    json.dump(rows, open(str(_HERE / "out" / "web_rows.json"), "w"), default=float, indent=1)

if __name__ == "__main__":
    main()
