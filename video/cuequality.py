import json, re, sys, difflib, subprocess
sys.path.insert(0, "/home/claude/gh/relativistic-galaxy/video")
N = sys.argv[1]
AUD = "/home/claude/galvideo/audio"
norm = lambda w: re.sub(r"[^a-z0-9%°'-]", "", w.lower().replace("’", "'"))
tim = json.load(open(f"{AUD}/timings/scene{N}.json"))
words = [norm(w["word"]) for w in tim]; ts = [w["start"] for w in tim]
rep = open(f"{AUD}/timings/scene{N}_report.txt").read().split("recognised: ")[1].split()
sm = difflib.SequenceMatcher(None, words, rep, autojunk=False)
matched = set()
for a, b, n in sm.get_matching_blocks():
    matched.update(range(a, a + n))
src = open(f"/home/claude/gh/relativistic-galaxy/video/scene{int(N.rstrip("b")):02d}.py").read()
cues = re.findall(r"(\w+)=C\(\"([^\"]+)\"", src)
for k, ph in cues:
    p = [norm(w) for w in ph.split()]
    i = next(i for i in range(len(words)) if words[i:i+len(p)] == p)
    ok = any(j in matched for j in range(i, i + len(p)))
    near = min((abs(j - i) for j in matched), default=99)
    print(f"{k:12s} {ts[i]:7.2f}  {'matched' if i in matched else ('phrase partly matched' if ok else f'interpolated (nearest match {near} words away)')}")
