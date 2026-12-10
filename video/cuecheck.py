import re, sys, json
sys.path.insert(0, ".")
narr = json.load(open("/home/claude/work/narr.json"))
norm = lambda w: re.sub(r"[^a-z0-9%°'-]", "", w.lower().replace("’", "'"))
scenes = sys.argv[1:] or [str(i) for i in range(1, 11)]
for s in scenes:
    src = open(f"scene{int(s):02d}.py").read()
    words = [norm(w) for p in narr[s] for w in p.split()]
    def count(ph):
        p = [norm(w) for w in ph.split()]
        return sum(words[i:i+len(p)] == p for i in range(len(words)-len(p)+1))
    cues = re.findall(r"\b(?:C|cue)\(\s*\"([^\"]+)\"", src)
    bad = [c for c in dict.fromkeys(cues) if count(c) == 0]
    print(f"scene {s}: {len(set(cues))} cues, missing {len(bad)}: {bad}")
