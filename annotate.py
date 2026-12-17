"""Attach the ball labels to every highlight clip: batting shot + pace/spin (shot_types.csv) and, for Mode 1, the
score-bar facts (over, score, batter, bowler). Adds columns shot, p_shot, bowl_type, caption; the caption is burnt into
the reel by render.py (e.g. "SIX  |  PULL  |  pace  |  16.3 KKR 154-6").
usage: python annotate.py <work dir> <clips.csv>          (rewrites clips.csv in place)"""
import sys, numpy as np, pandas as pd
from pathlib import Path

NAME = {"FIRST_BALL": "First ball", "NEAR_MISS": "Near miss", "MILESTONE_50": "Fifty", "MILESTONE_100": "Hundred"}
TOL = 3.0                                     # s: shot_types.csv balls come from Mode 2 delivery starts, Mode 1 from the bar


def annotate(w, clips):
    C = pd.read_csv(clips, keep_default_na=False); f = Path(w) / "shot_types.csv"
    S = pd.read_csv(f, keep_default_na=False) if f.exists() else pd.DataFrame(columns=["t_deliv", "shot", "p_shot", "bowl_type"])
    for col in ("shot", "p_shot", "bowl_type"):
        if col not in S: S[col] = ""
    sh, ps, bt, cap = [], [], [], []
    for r in C.itertuples():
        td = pd.to_numeric(getattr(r, "t_deliv", ""), errors="coerce"); i = None
        if len(S) and np.isfinite(td):
            d = (pd.to_numeric(S.t_deliv) - td).abs(); i = int(d.idxmin()) if d.min() <= TOL else None
        s = S.loc[i] if i is not None else {}
        sh.append(s.get("shot", "") if i is not None else ""); ps.append(s.get("p_shot", "") if i is not None else "")
        bt.append(s.get("bowl_type", "") if i is not None else "")
        kind = str(r.kind); parts = [NAME.get(kind, kind.split("_")[0].title())]
        if sh[-1]: parts.append(str(sh[-1]).title())
        if bt[-1]: parts.append(str(bt[-1]).lower())
        over, team, score = (str(getattr(r, k, "")) for k in ("over", "team", "score"))
        if over and score and "x" not in over: parts.append(f"{over}  {team} {score}".strip())
        cap.append("  |  ".join(parts))
    C["shot"], C["p_shot"], C["bowl_type"], C["caption"] = sh, ps, bt, cap
    C.to_csv(clips, index=False)
    print(f"annotated {len(C)} clips, {sum(1 for x in sh if x)} with a shot label")


if __name__ == "__main__":
    annotate(sys.argv[1], sys.argv[2])
