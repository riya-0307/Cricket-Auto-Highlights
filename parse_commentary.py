"""Parse a saved Cricbuzz 'Highlights' page into events.csv (innings-agnostic: pass --team)."""
import re, html, csv, sys, argparse
ap = argparse.ArgumentParser(); ap.add_argument("html"); ap.add_argument("--team", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
s = open(a.html, encoding="utf-8", errors="ignore").read()
t = re.sub(r"<script.*?</script>|<style.*?</style>", "", s, flags=re.S)
t = html.unescape(re.sub(r"<[^>]+>", "\n", t)); t = re.sub(r"\n\s*\n+", "\n", t)
t = t[t.find("Dropped Catches\nUDRS\nOthers") + 27 : t.find("LATEST NEWS")]
lines = [l.strip() for l in t.split("\n") if l.strip()]
ev, i = [], 0
while i < len(lines):
    if re.fullmatch(r"\d{1,2}(\.\d)?", lines[i]):
        ov = lines[i]; i += 1
        tag = ""
        if i < len(lines) and re.fullmatch(r"[W46F]|\d", lines[i]): tag = lines[i]; i += 1
        body = []
        while i < len(lines) and not re.fullmatch(r"\d{1,2}(\.\d)?", lines[i]): body.append(lines[i]); i += 1
        txt = " ".join(body)
        m = re.match(r"(.+?) to (.+?),\s*(.*)", txt)
        bowler, batter, rest = (m.group(1), m.group(2), m.group(3)) if m else ("", "", txt)
        kind = ("WICKET" if tag == "W" or rest.startswith("out") else "SIX" if rest.startswith("SIX") else
                "FOUR" if rest.startswith("FOUR") else "REVIEW" if "review" in rest.lower() else "OTHER")
        if tag == "F": kind = "FOUR" if rest.startswith("FOUR") else "SIX" if rest.startswith("SIX") else kind
        miles = "FIFTY" if re.search(r"fifty|50", rest, re.I) and tag == "F" else ""
        # Cricbuzz shows "N" for the last ball of over N-1 (e.g. "3" = 2.6)
        o = float(ov)
        ball = f"{int(o)-1}.6" if "." not in ov else ov
        dis = re.search(r"\n?([A-Z][\w' .-]+ (?:c|b|lbw|run out|st)\b.*?\d+\(\d+\).*?)$", txt)
        ev.append(dict(team=a.team, over=ball, kind=kind, milestone=miles, bowler=bowler, batter=batter,
                       dismissal=dis.group(1) if dis and kind == "WICKET" else "", text=rest[:400]))
    else: i += 1
ev.sort(key=lambda e: tuple(map(int, e["over"].split("."))))
with open(a.out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(ev[0])); w.writeheader(); w.writerows(ev)
for e in ev: print(e["over"], e["kind"], e["milestone"], e["bowler"], "->", e["batter"], "|", e["dismissal"][:60])
print(len(ev), "events")
