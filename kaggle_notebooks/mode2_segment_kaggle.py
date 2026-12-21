"""Kaggle GPU job: Mode 2 ball-start settings. When two candidate ball starts are closer than min_gap, the shipped rule
keeps the FIRST; 2 of the 7 held-out wickets are lost that way (the real delivery comes 13-20 s after a kept start).
Grid: min_gap {20, 15, 12} x keep {first, best (higher delivery probability)}, shipped models, no retraining.
Scored on val (KKR-GT, PBKS-DC: pick) and test (GT-SRH, KKR-RCB: confirm): fours/sixes/wickets found, false clips,
ball-start recall/precision (+-2 s vs the score-bar delivery starts).
Code: carried inside this notebook (build_notebook.py fills CODE). Inputs: dataset riya192/mode2-train-data (data only).
"""
import os, sys, json, shutil, tarfile, time
from pathlib import Path

IN, OUT = Path("/kaggle/input"), Path("/kaggle/working"); H = Path("/tmp/highlight")
VAL, TEST = ["kkrgt", "m55_pbks_dc"], ["t56_gt_srh", "t57_kkr_rcb"]
FULL_ID = {"t56_gt_srh": "m56_gt_srh", "t57_kkr_rcb": "m57_kkr_rcb"}
RANK = {"WICKET": 3, "SIX": 2, "FOUR": 1}
CODE = {}   # filled by kaggle_notebooks/build_notebook.py


def find(name):
    for r, d, f in os.walk(IN):
        if name in f or name in d: return Path(r) / name


def setup():
    H.mkdir(parents=True, exist_ok=True)
    for n, src in CODE.items(): (H / n).write_text(src)
    if not CODE:
        for n in ("mode2.py", "temporal_views.py"): shutil.copy(Path(__file__).resolve().parent.parent / n, H / n)
    tgz = find("mode2_train_data.tar.gz")
    if tgz and tgz.is_file(): tarfile.open(tgz).extractall("/tmp")
    root = Path("/tmp/m2data") if Path("/tmp/m2data").exists() else find("m2data")
    for sub in ("work", "models", "data"): shutil.copytree(root / sub, H / sub, dirs_exist_ok=True)
    sys.path.insert(0, str(H)); os.chdir(H)
    import mode2 as M
    for w in VAL + TEST:
        if not (H / "work" / w / "m2_balls.csv").exists(): M.cmd_balls(H / "work" / w, FULL_ID.get(w, w))


def score(works):
    import numpy as np, pandas as pd
    import mode2 as M
    agg = {k: [0, 0] for k in RANK}; clips = fp = 0; miss = []; seg = [0, 0, 0, 0]
    for wn in works:
        w = H / "work" / wn; T = pd.read_csv(w / "deliv_starts.csv"); E = pd.read_csv(w / "scorebar_events.csv"); truth = []
        for r in T.itertuples():
            k = None
            for kind in E[E.t_update == r.t_update].kind:
                b = kind.split("_")[0]
                if b in RANK and (k is None or RANK[b] > RANK[k]): k = b
            truth.append((r.start, k or "BALL"))
        B = pd.read_csv(w / "m2_balls.csv"); nm = list(B[B.label == "NEAR_MISS"].t_deliv)
        C, _ = M.run_range(w); starts = np.array(M.run_range.starts)
        cov = lambda td: C[(C.start_s <= td + 2) & (C.end_s >= td + 3)]
        for td, k in truth:
            if k in RANK:
                g = cov(td); agg[k][0] += 1; agg[k][1] += len(g) > 0
                if k == "WICKET" and not len(g): miss.append(f"{wn}@{td:.0f}")
        keyt = [td for td, k in truth if k in RANK] + nm
        for c in C.itertuples(): clips += 1; fp += not any(c.start_s <= td + 2 and c.end_s >= td + 3 for td in keyt)
        if starts is not None:
            ts = T.start.values; seg[0] += sum(bool((np.abs(starts - s) <= 2).any()) for s in ts); seg[1] += len(ts)
            seg[2] += sum(bool((np.abs(ts - s) <= 2).any()) for s in starts); seg[3] += len(starts)
    r = {f"{k}": f"{v[1]}/{v[0]}" for k, v in agg.items()} | dict(clips=clips, false=fp, wk_missed=" ".join(miss))
    if seg[1]: r |= dict(start_recall=round(seg[0] / seg[1], 3), start_precision=round(seg[2] / max(seg[3], 1), 3))
    return r


if __name__ == "__main__":
    import torch
    print("torch", torch.__version__, "cuda", torch.cuda.is_available(), flush=True)
    for i in range(torch.cuda.device_count()): print("CUDA device:", i, torch.cuda.get_device_name(i), flush=True)
    t0 = time.time(); setup()
    import mode2 as M
    rows = []
    for mg in (20.0, 15.0, 12.0):
        for keep in ("first", "best"):
            M.SEG.update(min_gap=mg, keep=keep)
            for split, ws in (("val", VAL), ("test", TEST)):
                r = dict(min_gap=mg, keep=keep, split=split) | score(ws); rows.append(r); print(json.dumps(r), flush=True)
    json.dump(rows, open(OUT / "segment_report.json", "w"), indent=1)
    print("DONE", round((time.time() - t0) / 60, 1), "min", flush=True)
