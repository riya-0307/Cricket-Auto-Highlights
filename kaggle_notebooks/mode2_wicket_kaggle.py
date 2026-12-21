"""Kaggle GPU job: can a Mode 2 moment model trained on MORE matches find more wickets?

The shipped moment model (models/outcome_gru.pt) was trained on 6 matches. On them it gives real wickets ~97 %
wicket probability; on the 4 held-out matches only ~3 %, so 7 of 35 held-out wickets are missed (28/35).
Test (every held-out pair is scored by a model that never saw it):
  fold "val"  : train on 6 train + 2 test matches -> score KKR-GT, PBKS-DC
  fold "test" : train on 6 train + 2 val matches  -> score GT-SRH, KKR-RCB
Variants x 3 seeds, trained in parallel on the 2 GPUs:
  base6   : 6 train matches only (same recipe as shipped; control for seed noise)
  more8   : 8 matches
  more8w2 : 8 matches, wicket class weighted x2
Then the best recipe is trained on all 10 matches -> /kaggle/working/outcome_gru_all10_s<seed>.pt
Code: carried INSIDE this notebook (kaggle_notebooks/build_notebook.py copies mode2.py + temporal_views.py into CODE).
Inputs: dataset riya192/mode2-train-data (data only: per-match features/labels + model weights).
Outputs: report.json, results.csv, logs, models.
"""
import os, sys, json, shutil, tarfile, time, glob
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

IN, OUT = Path("/kaggle/input"), Path("/kaggle/working"); H = Path("/tmp/highlight")
TRAIN = ["rcbmi", "m52_gt_srh", "m53_csk_lsg", "m58_pbks_mi", "m59_lsg_csk", "m63_csk_srh"]
VAL, TEST = ["kkrgt", "m55_pbks_dc"], ["t56_gt_srh", "t57_kkr_rcb"]
SEEDS = [0, 1, 2]
FULL_ID = {"t56_gt_srh": "m56_gt_srh", "t57_kkr_rcb": "m57_kkr_rcb"}
RANK = {"WICKET": 3, "SIX": 2, "FOUR": 1}


def find(name):
    for r, d, f in os.walk(IN):
        if name in f or name in d: return Path(r) / name


CODE = {}   # filled by kaggle_notebooks/build_notebook.py: {file name: source}; empty when run from the repo


def setup():
    H.mkdir(parents=True, exist_ok=True)
    for n, src in CODE.items(): (H / n).write_text(src)
    if not CODE:
        for n in ("mode2.py", "temporal_views.py"): shutil.copy(Path(__file__).resolve().parent.parent / n, H / n)
    tgz = find("mode2_train_data.tar.gz")
    if tgz and tgz.is_file(): tarfile.open(tgz).extractall("/tmp")
    root = Path("/tmp/m2data") if Path("/tmp/m2data").exists() else find("m2data")     # Kaggle auto-extracts the tar
    for sub in ("work", "models", "data"): shutil.copytree(root / sub, H / sub, dirs_exist_ok=True)
    sys.path.insert(0, str(H)); os.chdir(H)
    import mode2 as M
    for w in TRAIN + VAL + TEST:          # per-ball label table (score-bar outcome + commentary near-misses) where missing
        if not (H / "work" / w / "m2_balls.csv").exists(): M.cmd_balls(H / "work" / w, FULL_ID.get(w, w))
    for w in TRAIN + VAL + TEST: assert (H / "work" / w / "m2_balls.csv").exists(), f"missing data for {w}"
    sys.path.insert(0, str(H)); os.chdir(H)


def train(works, out, seed, dev, wkw=1.0, epochs=80):
    """mode2.cmd_train_outcome, on a GPU."""
    import numpy as np, torch
    from torch import nn
    import mode2 as M
    torch.manual_seed(seed); np.random.seed(seed); rng = np.random.default_rng(seed)
    X, Cc, Y, Ex = M.dataset([H / "work" / w for w in works]); cnt = np.bincount(Y.numpy(), minlength=len(M.CLS))
    wt = torch.tensor((cnt.sum() / np.maximum(cnt, 1)) ** 0.5, dtype=torch.float32); wt /= wt.mean(); wt[M.CLS.index("WICKET")] *= wkw
    X, Cc, Y, Ex = X.to(dev), Cc.to(dev), Y.to(dev), Ex.to(dev)
    m = M.OutcomeNet(ne=Ex.shape[1]).to(dev); opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=0.05)
    lossf = nn.CrossEntropyLoss(weight=wt.to(dev), label_smoothing=0.05)
    for ep in range(epochs):
        m.train(); perm = torch.randperm(len(X), device=dev)
        for i in range(0, len(X), 32):
            b = perm[i:i + 32]; sh = int(rng.integers(-3, 4))
            x = torch.roll(X[b], sh, 1); x = x + 0.1 * x.std() * torch.randn_like(x)
            e = Ex[b].clone()
            if e.shape[1] > 1: e[:, 1] = e[:, 1] * torch.empty(len(b), device=dev).uniform_(0.8, 1.2)
            loss = lossf(m(x, torch.roll(Cc[b], sh, 1), e), Y[b]); opt.zero_grad(); loss.backward(); opt.step()
    st = {k: v.cpu() for k, v in m.state_dict().items()}
    torch.save({"state": st, "trained_on": works, "classes": M.CLS, "counts": cnt.tolist(), "ne": int(Ex.shape[1]), "seed": seed, "wkw": wkw}, out)
    return cnt.tolist()


def score(model, works):
    """end-to-end Mode 2 (run_range) on whole matches vs the score-bar truth, like reports/mode2_keyword_rule/kw_eval.py."""
    import pandas as pd
    import mode2 as M
    os.environ["M2_OUTCOME"] = str(model); agg = {k: [0, 0, 0] for k in RANK}; clips = fp = 0; miss = []
    for wn in works:
        w = H / "work" / wn; T = pd.read_csv(w / "deliv_starts.csv"); E = pd.read_csv(w / "scorebar_events.csv"); truth = []
        for r in T.itertuples():
            k = None
            for kind in E[E.t_update == r.t_update].kind:
                b = kind.split("_")[0]
                if b in RANK and (k is None or RANK[b] > RANK[k]): k = b
            truth.append((r.start, k or "BALL"))
        nm = []
        B = pd.read_csv(w / "m2_balls.csv"); nm = list(B[B.label == "NEAR_MISS"].t_deliv)
        C, _ = M.run_range(w)
        cov = lambda td: C[(C.start_s <= td + 2) & (C.end_s >= td + 3)]
        for td, k in truth:
            if k in RANK:
                g = cov(td); agg[k][0] += 1; agg[k][1] += len(g) > 0; agg[k][2] += bool((g.kind == k).any())
                if k == "WICKET" and not len(g): miss.append(f"{wn}@{td:.0f}")
        keyt = [td for td, k in truth if k in RANK] + nm
        for c in C.itertuples(): clips += 1; fp += not any(c.start_s <= td + 2 and c.end_s >= td + 3 for td in keyt)
    r = {f"{k}_found": v[1] for k, v in agg.items()} | {f"{k}_truth": v[0] for k, v in agg.items()} | {f"{k}_typeok": v[2] for k, v in agg.items()}
    return r | dict(clips=clips, false=fp, wk_missed=" ".join(miss))


def job(spec, dev):
    name, works, wkw, seed, fold = spec
    p = OUT / "models" / f"{name}_{fold}_s{seed}.pt"; t0 = time.time()
    cnt = train(works, p, seed, dev, wkw)
    print(f"trained {p.name} on {dev} in {time.time() - t0:.0f}s counts {cnt}", flush=True)
    return spec, p


if __name__ == "__main__":
    import torch
    print("torch", torch.__version__, "cuda", torch.cuda.is_available(), flush=True)
    for i in range(torch.cuda.device_count()): print("CUDA device:", i, torch.cuda.get_device_name(i), flush=True)
    assert torch.cuda.is_available(), "NO GPU - stopping"
    t0 = time.time(); setup(); (OUT / "models").mkdir(exist_ok=True)
    import pandas as pd
    os.environ["M2_SEED"] = "0"
    # ---- smoke test: 2 epochs on 1 match, score 1 match (fails in ~1 min instead of after the grid)
    train(["rcbmi"], OUT / "models/smoke.pt", 0, "cuda:0", epochs=2); print("smoke score", score(OUT / "models/smoke.pt", ["kkrgt"]), flush=True)
    base = score(H / "models/outcome_gru.pt", VAL + TEST); print("SHIPPED", json.dumps(base), flush=True)
    folds = {"val": (VAL, TEST), "test": (TEST, VAL)}          # fold name -> (scored matches, extra training matches)
    variants = {"base6": (False, 1.0), "more8": (True, 1.0), "more8w2": (True, 2.0)}
    specs = [(v, TRAIN + (extra if more else []), wkw, s, f) for v, (more, wkw) in variants.items() for f, (_, extra) in folds.items() for s in SEEDS]
    devs = [f"cuda:{i}" for i in range(max(1, torch.cuda.device_count()))]
    with ThreadPoolExecutor(len(devs)) as ex: done = list(ex.map(lambda a: job(a[1], devs[a[0] % len(devs)]), enumerate(specs)))
    rows = []
    for (v, works, wkw, s, f), p in done:
        r = score(p, folds[f][0]); rows.append(dict(variant=v, fold=f, seed=s) | r); print(v, f, s, json.dumps(r), flush=True)
    R = pd.DataFrame(rows); R.to_csv(OUT / "results.csv", index=False)
    S = R.groupby(["variant", "seed"]).sum(numeric_only=True).reset_index()       # val + test fold = all 35 held-out wickets
    print(S.to_string(), flush=True)
    summ = S.groupby("variant")[["WICKET_found", "SIX_found", "FOUR_found", "clips", "false"]].mean().round(1)
    print(summ.to_string(), flush=True)
    # ---- final: best recipe (most wickets on average, then fewest false clips) on all 10 matches
    best = summ.sort_values(["WICKET_found", "false"], ascending=[False, True]).index[0]
    more, wkw = variants[best]
    fin = []
    if more:
        with ThreadPoolExecutor(len(devs)) as ex:
            fin = list(ex.map(lambda a: (a[1], train(TRAIN + VAL + TEST, OUT / "models" / f"outcome_gru_all10_{best}_s{a[1]}.pt", a[1], devs[a[0] % len(devs)], wkw)), enumerate(SEEDS)))
    rep = dict(shipped=base, per_run=rows, summary=summ.reset_index().to_dict("records"), best=best, final_models=[f"outcome_gru_all10_{best}_s{s}.pt" for s, _ in fin],
               minutes=round((time.time() - t0) / 60, 1))
    json.dump(rep, open(OUT / "report.json", "w"), indent=1)
    print("FINAL", json.dumps(dict(best=best, summary=rep["summary"], shipped=base)), flush=True)
    shutil.rmtree(H, ignore_errors=True); print("DONE", flush=True)
