"""DELIVERY-START MODEL trained on auto-labels from full matches (no hand labels).
For every legal ball the score bar gives t_update; the delivery shot is the last live shot that starts 3-45 s before
it and opens on a delivery view (BRD R-C1). Its first 2 s are positives; live frames >4 s from any delivery start and
all no-bar frames are negatives; the rest is ignored. A BiGRU over frozen EfficientNet-B0 features (+cut flag)
learns p_delivery per 0.5 s sample.

  python delivery_model.py feats <work>                     # EfficientNet features of <work>/frames -> feats_effb0.npz
  python delivery_model.py labels <work>                    # auto-labels -> deliv_labels.csv (+ deliv_starts.csv)
  python delivery_model.py train <work> [<work> ...]        # -> models/delivery_gru.pt
  python delivery_model.py predict <work>                   # -> views_deliv.csv (views.csv + p_delivery column)
"""
import sys, os, json
import numpy as np, pandas as pd, torch
from pathlib import Path
from torch import nn
from temporal_views import H, backbone, embed_dir, cut_flags, Head

P = dict(search_back=45, min_lead=3, p_deliv=0.35, head_s=2.0, neg_gap=4.0, prev_slack=10.0)


def cmd_feats(w):
    w = Path(w); out = w / "feats_effb0.npz"
    if out.exists(): print("cached", out); return
    m, C = backbone(); t, F, Pp = embed_dir(m, w / "frames")
    np.savez(out, t=t, feat=F, prob=Pp.astype(np.float32), classes=np.array(C)); print(out, len(t))


def delivery_starts(w):
    """pseudo-label: delivery shot per legal ball from the score bar + shots + frame-level run-up probability."""
    ev = pd.read_csv(w / "scorebar_events.csv"); st = pd.read_csv(w / "scorebar_state.csv"); sh = pd.read_csv(w / "shots.csv")
    d = np.load(w / "feats_effb0.npz"); t = d["t"]; C = list(d["classes"]); pr = d["prob"][:, C.index("bowler_runup")]
    live = np.zeros(int(st.sec.max()) + 2, bool); live[st.sec[st.live].astype(int)] = True
    def p_head(s): m = (t >= s) & (t < s + P["head_s"]); return float(pr[m].mean()) if m.any() else 0.0
    def lv(s, e): sec = np.arange(int(s), max(int(s) + 1, int(np.ceil(e)))); sec = sec[sec < len(live)]; return live[sec].mean() if len(sec) else 0
    sh["p"] = [p_head(s) for s in sh.start_s]; sh["live"] = [lv(s, e) for s, e in zip(sh.start_s, sh.end_s)]
    rows = []
    for r in ev.itertuples():
        if r.d_balls < 1: continue
        lo = max(r.t_prev + 1 - P["prev_slack"], r.t_update - P["search_back"]); hi = r.t_update - P["min_lead"]
        c = sh[(sh.start_s >= lo) & (sh.start_s <= hi) & (sh.p >= P["p_deliv"]) & (sh.live >= 0.5) & (sh.end_s - sh.start_s >= 1)]
        if len(c): rows.append(dict(team=r.team, over=r.over, t_update=r.t_update, start=float(c.iloc[-1].start_s), p=float(c.iloc[-1].p)))
    D = pd.DataFrame(rows, columns=["team", "over", "t_update", "start", "p"])
    # key balls (wicket / six / four): the bar often updates 50-230 s late (celebration, replays, new batter), beyond
    # search_back. Use the Mode-1 clip's delivery start (rules.py, T-7 100 % on the val match) when it found one.
    f = w / "clips_m1_labels.csv"
    if f.exists():
        M1 = pd.read_csv(f); M1 = M1[M1.deliv_found.astype(bool)].groupby("t_update").t_deliv.min()
        for r in ev[ev.kind.str.match(r"^(WICKET|SIX|FOUR)") & (ev.d_balls >= 1)].itertuples():
            if r.t_update not in M1.index: continue
            D = D[D.t_update != r.t_update]
            D = pd.concat([D, pd.DataFrame([dict(team=r.team, over=r.over, t_update=r.t_update, start=float(M1[r.t_update]), p=1.0)])])
        D = D.sort_values("start").drop_duplicates("t_update").reset_index(drop=True)
    return D, t, live


def cmd_labels(w):
    w = Path(w); D, t, live = delivery_starts(w)
    y = np.zeros(len(t), np.int64)                                   # 0 negative
    lv = live[np.minimum(t.astype(int), len(live) - 1)]
    near = np.zeros(len(t), bool)
    for s in D.start: near |= np.abs(t - s) <= P["neg_gap"]
    y[lv & near] = -1                                                  # ignore around a delivery start
    for s in D.start: y[(t >= s) & (t < s + P["head_s"])] = 1
    pd.DataFrame(dict(t=t, y=y)).to_csv(w / "deliv_labels.csv", index=False); D.to_csv(w / "deliv_starts.csv", index=False)
    print(w.name, "deliveries", len(D), "pos", int((y == 1).sum()), "neg", int((y == 0).sum()), "ignored", int((y == -1).sum()))


def seq(w):
    d = np.load(w / "feats_effb0.npz"); sh = pd.read_csv(w / "shots.csv")
    return d["t"], torch.tensor(d["feat"].astype(np.float32)), torch.tensor(cut_flags(d["t"], sh.start_s.values[1:]))


def cmd_train(works, epochs=30, seed=0):
    seed = int(os.environ.get("M2_SEED", seed)); torch.manual_seed(seed); rng = np.random.default_rng(seed); S = []
    for w in map(Path, works):
        t, F, c = seq(w); y = torch.tensor(pd.read_csv(w / "deliv_labels.csv").y.values); S.append((F, c, y))
    yy = torch.cat([s[2] for s in S]); npos, nneg = int((yy == 1).sum()), int((yy == 0).sum())
    m = Head(n=2); opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=0.05)
    lossf = nn.CrossEntropyLoss(weight=torch.tensor([1.0, (nneg / max(npos, 1)) ** 0.5]), ignore_index=-1); WIN, B = 160, 16
    for ep in range(epochs):
        m.train(); tot = 0
        for _ in range(60):
            fb, cb, yb = [], [], []
            for _ in range(B):
                F, c, y = S[rng.integers(len(S))]; s = rng.integers(0, len(F) - WIN)
                fb.append(F[s:s + WIN]); cb.append(c[s:s + WIN]); yb.append(y[s:s + WIN])
            fb = torch.stack(fb); fb = fb + 0.1 * fb.std() * torch.randn_like(fb)
            loss = lossf(m(fb, torch.stack(cb)).reshape(-1, 2), torch.stack(yb).reshape(-1))
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); tot += loss.item()
        if ep % 10 == 9: print("epoch", ep + 1, round(tot / 60, 4), flush=True)
    torch.save({"state": m.state_dict(), "trained_on": [Path(w).name for w in works], "P": P}, H / os.environ.get("M2_DELIVERY", "models/delivery_gru.pt"))
    print("saved", os.environ.get("M2_DELIVERY", "models/delivery_gru.pt"), dict(pos=npos, neg=nneg))


def cmd_predict(w):
    w = Path(w); t, F, c = seq(w); k = torch.load(H / os.environ.get("M2_DELIVERY", "models/delivery_gru.pt"), weights_only=False)
    m = Head(n=2); m.load_state_dict(k["state"]); m.eval()
    with torch.no_grad(): p = m(F[None], c[None]).softmax(-1)[0, :, 1].numpy()
    d = np.load(w / "feats_effb0.npz"); C = list(d["classes"]); P_ = d["prob"]
    df = pd.DataFrame(P_, columns=C); df.insert(0, "t", t); df.insert(1, "label", np.array(C)[P_.argmax(1)]); df.insert(2, "conf", P_.max(1))
    df["p_delivery"] = p; df.to_csv(w / "views_deliv.csv", index=False, float_format="%.3f")
    print(w / "views_deliv.csv", "trained on", k["trained_on"], "frames p>0.5:", int((p > 0.5).sum()))


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "feats": cmd_feats(sys.argv[2])
    elif c == "labels": cmd_labels(sys.argv[2])
    elif c == "train": cmd_train(sys.argv[2:])
    elif c == "predict": cmd_predict(sys.argv[2])
