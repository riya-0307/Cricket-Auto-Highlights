"""COMMENTARY AGENT (full ball-by-ball). Parses a saved Cricbuzz "Full Commentary" page (PDF or HTML print), one per
innings, into one row per delivery (wides / no-balls included, in bowling order):
  team, seq, over, legal, bowler, batter, outcome, runs, bat_runs, extras, kind (BALL|FOUR|SIX|WICKET), wide, noball,
  near_miss (strong|weak|''), near_miss_why, batter_score (runs off the bat so far), text
plus the events file the QA scripts already read (FOUR / SIX / WICKET / MILESTONE, same columns as parse_commentary.py).

  python parse_full_commentary.py <page.pdf|html> --team KKR --out data/full_KKR_M60.csv [--events data/events_KKR_M60.csv]

Near-miss labels (for training / T-16 truth), from the commentary words:
  strong: dropped, put down, spilled, missed stumping, missed run-out, review / DRS / umpire's call, survives, (half-)chance
  weak  : edge(d) not for a boundary, beaten, appeal, inches/just short/just wide of the fielder, close call
"""
import re, sys, argparse
import pandas as pd
from pathlib import Path

ap = argparse.ArgumentParser(); ap.add_argument("page"); ap.add_argument("--team", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--events"); a = ap.parse_args()

def page_text(p):
    p = Path(p)
    if p.suffix.lower() == ".pdf":
        import pypdf; return "\n".join(pg.extract_text() for pg in pypdf.PdfReader(str(p)).pages)
    from html import unescape
    t = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", p.read_text(errors="ignore"), flags=re.S)
    return unescape(re.sub(r"<br\s*/?>|</(div|p|li)>", "\n", t, flags=re.I)).replace("\xa0", " ")

T = page_text(a.page).replace("\xa0", " ")
T = re.sub(r"\n\d{2}/\d{2}/\d{4}, \d{1,2}:\d{2}[^\n]*\n", "\n", T)               # print header
T = re.sub(r"\nhttps?://\S+ \d+/\d+\n", "\n", T)                                    # print footer
# a ball entry starts at a line "O.B" (optionally followed by a lone badge line "4"/"6"/"W"/"1"...) then "X to Y, ..."
BALL = re.compile(r"(?m)^(\d{1,2}\.[1-6])\s*(?:\n\s*(?:[0-9A-Za-z]{1,3})\s*)?\n?\s*([A-Z][^\n,]{1,40}? to [A-Z][^\n,]{1,40}?),")
ms = list(BALL.finditer(T))
rows = []
for k, m in enumerate(ms):
    body = T[m.end():ms[k + 1].start() if k + 1 < len(ms) else len(T)]
    body = re.split(r"\n(?=[A-Z][^\n]{0,80}\|)|\n(?=Over \d|End of over)", body)[0]   # stop at interview / over summary
    body = " ".join(body.split())
    body = re.split(r"\s(?:Over Summary|Strategic [Tt]ime-?out|Drinks|Home Matches|Not once|Innings Break|-- )", body)[0]
    bowler, batter = [s.strip() for s in m.group(2).split(" to ", 1)]
    f = [x.strip() for x in body.split(",")]
    head = f[0].lower() if f else ""
    two = (f[0] + ", " + f[1]).lower() if len(f) > 1 else head
    wide = bool(re.match(r"(\d+ )?wides?\b", head)); noball = head.startswith("no ball") or "no-ball" in head
    bye = head.startswith("byes") or head.startswith("leg byes")
    out = head.startswith("out")
    runs = 0; bat = 0; extras = 0
    r = re.search(r"(\d+) runs?", two)
    if head.startswith("four"): runs = bat = 4
    elif head.startswith("six"): runs = bat = 6
    elif head.startswith("no run"): pass
    elif re.match(r"\d+ runs?", head): runs = bat = int(r.group(1))
    elif wide or noball or bye:
        n = int(r.group(1)) if r else (int(re.match(r"(\d+) wides", head).group(1)) if re.match(r"(\d+) wides", head) else (1 if (wide or noball) else 0))
        if "four" in two and bye: n = 4
        if wide: extras = n if n else 1; runs = extras
        elif noball:
            extras = 1; bat = 0 if "byes" in two else (4 if "four" in two else 6 if "six" in two else max(0, n - 1) if r else 0); runs = extras + bat
        else: extras = runs = n
    kind = "WICKET" if out else ("SIX" if head.startswith("six") or (noball and bat == 6) else "FOUR" if head.startswith("four") or (noball and bat == 4) else "BALL")
    txt = body.lower()[:320]                                   # the ball description, not the essay after it
    strong = re.findall(r"\b((?:dropped|drops)(?! (?:short|down|to |it short|in |at |the pace|pace|length|onto|on |a touch|slightly|fuller|wide))|put down|spilled|grassed|missed stumping|missed the stumping|missed run[- ]out|"
                        r"review(?:ed|s)?|drs|umpire's call|survives?|(?<!no )(?:half[- ])?chance(?! to| of| for)|fingertips?|got a hand to it|gets a hand to it)\b", txt)
    weak = re.findall(r"\b(edged?|edges|beaten|beats? the bat|appeal(?:s|ed)?|just short of|just wide of|inches|close call|"
                      r"falls short|lands short|miss(?:es|ed)? the stumps)\b", txt)
    if kind == "WICKET": strong = [s for s in strong if s.startswith("review") or s == "drs" or s == "umpire's call"]
    nm = "strong" if strong else ("weak" if weak and kind == "BALL" else "")
    rows.append(dict(team=a.team, over=m.group(1), legal=not (wide or noball), bowler=bowler, batter=batter, outcome=f[0][:40],
                     runs=runs, bat_runs=bat, extras=extras, kind=kind, wide=wide, noball=noball, near_miss=nm,
                     near_miss_why=";".join(sorted(set(strong or weak))) if nm else "", text=body[:600]))
D = pd.DataFrame(rows).iloc[::-1].reset_index(drop=True)          # page is newest-first
D.insert(1, "seq", range(1, len(D) + 1))
sc = {}; bs = []
for r in D.itertuples(): sc[r.batter] = sc.get(r.batter, 0) + r.bat_runs; bs.append(sc[r.batter])
D["batter_score"] = bs
Path(a.out).parent.mkdir(parents=True, exist_ok=True); D.to_csv(a.out, index=False)
leg = D[D.legal]; print(f"{a.team}: {len(D)} deliveries ({len(leg)} legal, last {D.over.iloc[-1]}), runs {D.runs.sum()}, "
                        f"wkts {(D.kind=='WICKET').sum()}, 4s {(D.kind=='FOUR').sum()}, 6s {(D.kind=='SIX').sum()}, "
                        f"near-miss strong {(D.near_miss=='strong').sum()} weak {(D.near_miss=='weak').sum()}")
if a.events:
    ev = []
    for r in D.itertuples():
        if r.kind != "BALL": ev.append(dict(team=a.team, over=float(r.over), kind=r.kind, milestone="", bowler=r.bowler, batter=r.batter, dismissal="", text=r.text[:300]))
        prev = r.batter_score - r.bat_runs
        for ms_ in (50, 100):
            if prev < ms_ <= r.batter_score: ev.append(dict(team=a.team, over=float(r.over), kind="MILESTONE", milestone=ms_, bowler=r.bowler, batter=r.batter, dismissal="", text=""))
    pd.DataFrame(ev).to_csv(a.events, index=False); print("events ->", a.events, len(ev))
