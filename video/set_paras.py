"""Write each scene's narration (from the script doc's XML) into video/sceneNN.py as PARAS."""
import re, sys, html, textwrap, json
xmlf, vdir = sys.argv[1], sys.argv[2]
x = open(xmlf).read()
# PENDING-SAFE: the doc as it stands: drop proposed insertions (and whole proposed blocks), keep proposed deletions
x = re.sub(r"<ins s='\d+'>.*?</ins>", "", x, flags=re.S)
x = re.sub(r"<paragraph[^>]*suggest='ins'[^>]*>.*?</paragraph>", "", x, flags=re.S)
paras = re.findall(r"<paragraph([^>]*)>(.*?)</paragraph>", x, re.S)
cur = None; inN = False; narr = {}
for a, b in paras:
    t = html.unescape(re.sub(r"<[^>]+>", "", b))
    t = re.sub(r"\s+", " ", t).strip()
    if "heading='2'" in a:
        m = re.match(r"(\d+)\.", t); cur = m.group(1) if m else None; inN = False; continue
    if t.startswith("On screen:") or t.startswith("Term card"):
        inN = False
    if t == "Narration:":
        inN = True; continue
    if inN and cur and t:
        narr.setdefault(cur, []).append(t)
json.dump(narr, open("/home/claude/work/narr.json", "w"), indent=1, ensure_ascii=False)

def block(ps):
    out = ["PARAS = ["]
    for p in ps:
        chunks = textwrap.wrap(p, 112, drop_whitespace=False, break_on_hyphens=False)
        for i, c in enumerate(chunks):
            out.append("    " + json.dumps(c, ensure_ascii=False) + ("," if i == len(chunks) - 1 else ""))
    out.append("]")
    return "\n".join(out)

for s, ps in narr.items():
    f = f"{vdir}/scene{int(s):02d}.py"
    src = open(f).read()
    new, n = re.subn(r"^PARAS = \[\n.*?^\]$", lambda m: block(ps), src, count=1, flags=re.S | re.M)
    assert n == 1, f
    # check round trip
    ns = {}
    exec(re.search(r"^PARAS = \[\n.*?^\]$", new, re.S | re.M).group(0), ns)
    assert ns["PARAS"] == ps, f
    open(f, "w").write(new)
    print(s, len(ps), "paragraphs")
