"""SHOT-TYPE LABELS from full ball-by-ball commentary (training / test truth only; never used at run time).
Per legal ball: the batting shot, the delivery length, a variation flag, and the bowler's type (pace / spin).

  python shot_labels.py bowlers                 # bowler -> PACE / SPIN table from all commentary -> data/shot/bowlers.csv
  python shot_labels.py balls <work> <match_id> # per ball: labels + video delivery time -> <work>/shot_balls.csv

Classes are deliberately coarse: commentary names a shot for ~60 % of balls, and finer names (cover vs straight
drive) are too rare per class to learn from 10 matches.
"""
import re, sys, glob
import numpy as np, pandas as pd
from pathlib import Path

H = Path(__file__).resolve().parent

# first matching rule wins; order matters (a "reverse sweep" is a SWEEP, a "slog sweep" is a SWEEP, "lofted drive" a LOFT)
SHOT = [
    ("SWEEP",     r"\b(reverse[- ]?sweep|slog[- ]?sweep|sweep(s|ing|ed)?|paddle[sd]?|scoop(s|ed)?|ramp(s|ed)?|switch[- ]hit)\b"),
    ("PULL",      r"\b(pull(s|ed|ing)?|hook(s|ed|ing)?|swat(s|ted)?)\b"),
    ("CUT",       r"\b(upper[- ]?cut|late[- ]?cut|cut(s|ting)?)\b(?![- ]?(ter|back))"),
    ("LOFT",      r"\b(lofted|lofts?|slog(s|ged)?|heave[sd]?|hoick(s|ed)?|launch(es|ed)?|swipe[sd]?|clears? the front leg|smoke[sd]?|biff(s|ed)?|tonk(s|ed)?|flat[- ]bats?)\b"),
    ("DRIVE",     r"\b(drive[sn]?|driving|punch(es|ed)?|chip(s|ped)?)\b"),
    ("FLICK",     r"\b(flick(s|ed)?|glance[sd]?|clip(s|ped)?|tuck(s|ed)?|whip(s|ped)?|nudge[sd]?|works? it|wrist(s|ed)?)\b"),
    ("DEFENCE",   r"\b(defend(s|ed)?|defence|defensive|block(s|ed)?|dead bat|leave[sd]?|lets? it go|shoulders? arms|pushe[sd]? (it )?(back|to))\b"),
    ("MISS",      r"\b(beaten|play(s|ed)? and miss(es|ed)?|swings? and miss(es|ed)?|misses|missed it|no shot|hits? (him )?on the pad)\b"),
]
LENGTH = [
    ("YORKER",    r"\b(yorker|block[- ]?hole|toe[- ]crusher|at the base)\b"),
    ("FULL_TOSS", r"\b(full[- ]?toss|low full[- ]?toss|high full[- ]?toss|beamer)\b"),
    ("BOUNCER",   r"\b(bouncer|bumper|short[- ]pitched|rises sharply|head height|short ball)\b"),
    ("SHORT",     r"\b(short|back of a length|short of a length|banged in|hard length)\b"),
    ("FULL",      r"\b(full|fuller|overpitched|half[- ]volley|pitched up|tossed up|flighted|over-?pitched)\b"),
    ("GOOD",      r"\b(good length|length ball|on a length|on length|good-length)\b"),
]
VARIATION = [
    ("SLOWER",    r"\b(slower|slow ball|knuckle ?ball|off[- ]?cutter|leg[- ]?cutter|cutter|back of the hand|change of pace|slow bouncer)\b"),
    ("GOOGLY",    r"\b(googly|wrong'?un|wrong one)\b"),
    ("CARROM",    r"\b(carrom)\b"),
    ("ARM_BALL",  r"\b(arm[- ]?ball|skidder|quicker one|quicker ball|slider)\b"),
]
# bowlers the text rule gets wrong or cannot decide (few balls / no describing words); checked by hand, 10 Dec 2026
BOWLER_FIX = {"Deepak Chahar": "PACE", "Azmatullah Omarzai": "PACE", "Romario Shepherd": "PACE",
              "Donovan Ferreira": "SPIN", "Aiden Markram": "SPIN"}
SPIN_W = r"\b(?:tossed up|flighted|flight|turn(?:s|ed|ing)?|spins?|spun|googly|carrom|arm ball|drift(?:s|ed)?|loop|off[- ]?break|leg[- ]?break|sweep)"
PACE_W = r"\b(?:bouncer|yorker|seam|swing|slower ball|off[- ]?cutter|knuckle|hard length|back of a length|kph|pace off)"


def first(rules, t):
    for k, rx in rules:
        if re.search(rx, t): return k
    return ""


def shot_text(t):
    """the part of a commentary line that describes the ball; drop trailing stats / scorecard text."""
    t = t.lower(); t = re.split(r"\b(most (ipl )?hundreds|most runs|\[\d|strategic|drinks|home matches|highest scores)\b", t)[0]
    # fielding positions and landing spots are not lengths: "short fine leg", "lands short of the fielder", "full marks"
    t = re.sub(r"\b(short|deep|wide|fine|square)[- ](fine[- ])?(leg|third( man)?|cover|mid-?wicket|mid-?on|mid-?off|extra[- ]cover|point|square)\b", " ", t)
    t = re.sub(r"\b(lands?|landed|falls?|fell|drops?|dropped|pitches|just) short\b|short of (the )?(fielder|man|him|diving)|\bfull marks\b|\bfull stretch\b|\bfull[- ]length dive\b", " ", t)
    return t[:400]


def all_commentary():
    fs = [f for f in glob.glob(str(H / "data/full/*.csv")) if "events" not in f and "truth" not in f]
    return pd.concat([pd.read_csv(f, dtype={"over": str}, keep_default_na=False).assign(match=Path(f).stem.rsplit("_", 1)[0]) for f in fs])


def cmd_bowlers():
    C = all_commentary(); C["t"] = C.text.map(shot_text); rows = []
    for b, g in C.groupby("bowler"):
        sp = g.t.str.contains(SPIN_W).mean(); pc = g.t.str.contains(PACE_W).mean()
        kph = [float(x) for t in g.t for x in re.findall(r"(\d{2,3}(?:\.\d)?)\s?kph", t)]
        mk = float(np.median(kph)) if kph else np.nan
        typ = "PACE" if (mk >= 112 if kph else sp <= pc + 0.1) else "SPIN"        # slower balls pull a seamer's median down
        typ = BOWLER_FIX.get(b, typ)
        rows.append(dict(bowler=b, balls=len(g), kph_median=mk, n_kph=len(kph), spin_words=round(sp, 3), pace_words=round(pc, 3), type=typ))
    D = pd.DataFrame(rows).sort_values("balls", ascending=False); (H / "data/shot").mkdir(parents=True, exist_ok=True)
    D.to_csv(H / "data/shot/bowlers.csv", index=False); print(D.to_string(index=False)); print(D.type.value_counts().to_dict())


def cmd_balls(w, mid):
    w = Path(w); B = pd.read_csv(H / "data/shot/bowlers.csv").set_index("bowler").type
    ds = pd.read_csv(w / "deliv_starts.csv", dtype={"over": str}); ds = ds.drop_duplicates(["team", "over"], keep="last")
    out = []
    for f in sorted(glob.glob(str(H / f"data/full/{mid}_*.csv"))):
        if "events" in f or "truth" in f: continue
        C = pd.read_csv(f, dtype={"over": str}, keep_default_na=False)
        C = C[C.legal.astype(str) == "True"].drop_duplicates(["team", "over"], keep="last")   # one legal ball per over.ball
        for r in C.itertuples():
            t = shot_text(r.text); d = ds[(ds.team == r.team) & (ds.over == r.over)]
            if d.empty: continue
            out.append(dict(team=r.team, over=r.over, t_deliv=float(d.start.iloc[0]), bowler=r.bowler, batter=r.batter, kind=r.kind,
                            shot=first(SHOT, t), length=first(LENGTH, t), variation=first(VARIATION, t), bowl_type=B.get(r.bowler, ""),
                            text=r.text[:160]))
    O = pd.DataFrame(out); O.to_csv(w / "shot_balls.csv", index=False)
    print(w.name, len(O), "balls;", "shot", O.shot.replace("", "-").value_counts().to_dict(), "| length", O.length.replace("", "-").value_counts().to_dict(),
          "| type", O.bowl_type.value_counts().to_dict())


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "bowlers": cmd_bowlers()
    elif c == "balls": cmd_balls(sys.argv[2], sys.argv[3])
