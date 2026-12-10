"""Convert the Claude Doc XML of the video script to the repo's script.md layout."""
import re, sys, html
import xml.etree.ElementTree as ET

x = open(sys.argv[1]).read()
# PENDING-SAFE: the doc as it stands: drop proposed insertions (and whole proposed blocks), keep proposed deletions
x = re.sub(r"<ins s='\d+'>.*?</ins>", "", x, flags=re.S)
x = re.sub(r"<paragraph[^>]*suggest='ins'[^>]*>.*?</paragraph>", "", x, flags=re.S)
root = ET.fromstring(x)
BYLINE = "Peter Cramer and the Thursday Evening Group · December 2026"

def inline(el):
    out = []
    for ch in el:
        if ch.tag == "text":
            out.append(runs(ch))
        elif ch.tag in ("date", "mention"):
            out.append("\x00")
        else:
            out.append(inline(ch))
    return "".join(out)

def runs(t):
    # a text element holds either plain text or one nested mark element (bold/italic, possibly nested)
    s = t.text or ""
    for m in t:
        inner = runs(m)
        if m.tag == "bold":
            inner = f"**{inner}**"
        elif m.tag == "italic":
            inner = f"*{inner}*"
        s += inner + (m.tail or "")
    return s

def tidy(s):
    s = s.replace("****", "").replace("**", "\x01")
    # merge adjacent bold runs split across text elements: "\x01a\x01\x01b\x01" -> "\x01ab\x01"
    s = s.replace("\x01\x01", "")
    s = s.replace("\x01", "**")
    s = re.sub(r"\*(?!\*)([^*]*)\*(?!\*)\*(?!\*)", r"*\1", s)  # merge *a**b* italics
    return s

lines = []
for el in root:
    if el.tag == "paragraph":
        s = tidy(inline(el))
        h = el.get("heading")
        if "\x00" in s:
            lines.append(BYLINE); continue
        if h:
            lines.append("#" * int(h) + " " + s)
        else:
            lines.append(s)
    elif el.tag == "list":
        items = []
        for n, li in enumerate(el, 1):
            p = li.find("paragraph")
            mark = f"{n}." if el.get("kind") == "ordered" else "-"
            items.append(mark + " " + tidy(inline(p)))
        lines.append("\n".join(items))
    elif el.tag == "table":
        rows = []
        for i, row in enumerate(el):
            cells = [tidy(" ".join(inline(p) for p in c.findall("paragraph"))).replace("|", "\\|") for c in row]
            rows.append("| " + " | ".join(cells) + " |")
            if i == 0:
                rows.append("| " + " | ".join("---" for _ in cells) + " |")
        lines.append("\n".join(rows))
text = "\n\n".join(lines) + "\n"
text = "\n".join(re.sub(r"(?<=\S) {2,}", " ", l).rstrip() for l in text.split("\n")) + ""
open(sys.argv[2], "w").write(text)
