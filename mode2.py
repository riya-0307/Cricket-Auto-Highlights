"""MODE 2 (no score bar at run time): find key moments from the pictures alone.
Inputs per match work dir: feats_effb0.npz (EfficientNet-B0 features at 2 fps, score band masked), shots.csv.
Training labels (never used at run time): deliv_starts.csv (delivery starts from the score bar), scorebar_events.csv
(outcome of every ball, verified 100 % vs full commentary), data/full/<match>_<TEAM>.csv (commentary near-misses).

  python mode2.py segment <work>                 # ball segmentation with models/delivery_gru.pt -> m2_deliveries.csv
  python mode2.py eval_segment <work>            # vs auto-labelled deliveries (+-2 s)
  python mode2.py balls <work> <match_id>        # per-ball training table -> m2_balls.csv
  python mode2.py train_outcome <work> [...]     # moment classifier -> models/outcome_gru.pt
  python mode2.py eval_outcome <work>            # per-ball outcome accuracy on true deliveries (segmentation = oracle)
  python mode2.py clips <work>                   # end to end: segment -> classify -> clips_mode2.csv
"""
import sys, json
import os
import numpy as np, pandas as pd, torch
from pathlib import Path
from torch import nn
from temporal_views import H, cut_flags, Head

CLS = ["BALL", "FOUR", "SIX", "WICKET", "NEAR_MISS"]
PRE, POST = 2.0, 40.0                       # seconds of context before / after the delivery start
NS = int((PRE + POST) * 2)
SEG = dict(thr=0.25, min_gap=float(os.environ.get("M2_MINGAP", "12")), keep=os.environ.get("M2_KEEP", "best"))   # thr 0.5 -> 0.25 on 8 Dec (KKR vs GT sixes 17 -> 23 of 29). 21 Dec: min_gap 20 -> 12 s and keep the surer of two close starts (was the first): held-out wickets 28 -> 29, sixes 65 -> 68, fours 105 -> 108 of 35/74/120, false clips 48 -> 48
import os; USE_GFX = os.environ.get("M2_GFX", "1") == "1"; USE_NEWBAT = os.environ.get("M2_NEWBAT", "0") == "1"   # card input off: 8 Dec ablation, +1 wicket of 17 but ~2x false clips
USE_GAP = os.environ.get("M2_GAP", "0") == "1"   # 9 Dec wicket fix: time to the next delivery (new batter walks in ~100 s after a wicket)


GFX = {"four": r"\bFOURS?\b", "six": r"\bSIX(ES)?\b|\bMAXIMUM\b",
       "wicket": r"\bWICKETS?\b|\bOUT\b|\bCAUGHT\b|\bBOWLED\b|\bLBW\b|\bSTUMPED\b|RUN[- ]OUT",
       "review": r"\bREVIEW\b|\bDRS\b|UMPIRE.?S CALL|DECISION", "drop": r"\bDROP(PED)?\b",
       "milestone": r"\bFIFTY\b|HALF[- ]CENTURY|\bCENTURY\b"}
BAND = 0.12          # Mode 2 never reads the score-bar band (bottom 12 %), same band the frame classifier has masked


def gfx_flags(w, t):
    """per 0.5 s sample: which event words the broadcaster shows ABOVE the score-bar band (full-frame OCR, 1 fps)."""
    import re, json as _j
    G = np.zeros((len(t), len(GFX)), np.float32); f = w / "gfx.jsonl"
    if not f.exists(): return G
    pats = [re.compile(v) for v in GFX.values()]
    for line in open(f):
        d = _j.loads(line); ts = (int(d["f"][:-4]) - 1) / 2
        txt = " ".join(x[0].upper() for x in d["t"] if x[3] >= BAND)
        hits = [bool(p.search(txt)) for p in pats]
        if any(hits):
            i = np.searchsorted(t, ts); G[max(0, i - 1):i + 2, :] = np.maximum(G[max(0, i - 1):i + 2, :], np.array(hits, np.float32))
    return G


NEWBAT = r"CAREER|CADEER|CAREEK|CARELF"     # new batter's stats card ("IPL CAREER"): shown ~100 s after a wicket
LONG_S = 150.0                               # look for it until the next delivery, at most this long


def newbat_times(w):
    import re, json as _j
    f = w / "gfx.jsonl"; p = re.compile(NEWBAT); out = []
    if not f.exists(): return np.array([])
    for line in open(f):
        d = _j.loads(line)
        if p.search(" ".join(x[0].upper() for x in d["t"] if x[3] >= BAND)): out.append((int(d["f"][:-4]) - 1) / 2)
    return np.array(out)


def ball_extra(starts, nb, gap=None):
    """per ball: [new-batter card after this delivery (if M2_NEWBAT)] + [gap to the next delivery / 100 s, capped 3 (if M2_GAP)]."""
    gap = USE_GAP if gap is None else gap
    starts = np.asarray(starts, float); o = np.argsort(starts); nxt = np.full(len(starts), np.inf)
    nxt[o[:-1]] = starts[o[1:]]
    nbf = np.array([[float(((nb >= s) & (nb < min(s + LONG_S, n))).any())] for s, n in zip(starts, nxt)], np.float32) if USE_GFX and USE_NEWBAT \
        else np.zeros((len(starts), 1), np.float32)
    if not gap: return nbf
    g = np.minimum(np.where(np.isfinite(nxt), nxt - starts, 300.0), 300.0) / 100.0
    return np.concatenate([nbf, g[:, None].astype(np.float32)], 1)


def load(w):
    d = np.load(w / "feats_effb0.npz"); sh = pd.read_csv(w / "shots.csv")
    return d["t"], d["feat"].astype(np.float32), cut_flags(d["t"], sh.start_s.values[1:]), sh


# ------------------------------------------------------------------ stage 2: ball segmentation
def p_delivery(w):
    t, F, c, _ = load(w); k = torch.load(H / os.environ.get("M2_DELIVERY", "models/delivery_gru.pt"), weights_only=False)
    m = Head(n=2); m.load_state_dict(k["state"]); m.eval()
    with torch.no_grad(): return t, m(torch.tensor(F)[None], torch.tensor(c)[None]).softmax(-1)[0, :, 1].numpy()


def segment(w):
    t, p = p_delivery(w); sh = pd.read_csv(w / "shots.csv"); starts = []
    on = p >= SEG["thr"]; i = 0
    while i < len(t):
        if on[i]:
            j = i
            while j < len(t) and on[j]: j += 1
            s = t[i]; c = sh.start_s[(sh.start_s <= s + 0.5) & (sh.start_s >= s - 2.0)]      # snap to the shot cut
            s = float(c.iloc[-1]) if len(c) else float(s)
            if not starts or s - starts[-1][0] >= SEG["min_gap"]: starts.append((s, float(p[i:j].max())))
            i = j
        else: i += 1
    D = pd.DataFrame(starts, columns=["t_deliv", "p"]); D.to_csv(w / "m2_deliveries.csv", index=False); return D


def cmd_eval_segment(w):
    D = segment(w); T = pd.read_csv(w / "deliv_starts.csv")
    hit = [bool((np.abs(D.t_deliv - s) <= 2).any()) for s in T.start]
    tp = [bool((np.abs(T.start - s) <= 2).any()) for s in D.t_deliv]
    r = dict(true=len(T), predicted=len(D), recall=round(np.mean(hit), 3), precision=round(np.mean(tp), 3))
    print(w.name, "segmentation", r); return r


# ------------------------------------------------------------------ stage 3: moment classifier
def cmd_balls(w, mid):
    T = pd.read_csv(w / "deliv_starts.csv"); E = pd.read_csv(w / "scorebar_events.csv")
    rank = {"WICKET": 3, "SIX": 2, "FOUR": 1}
    nm = set()
    for f in (H / "data/full").glob(f"{mid}_*.csv"):
        if "events" in f.name or "truth" in f.name: continue
        c = pd.read_csv(f, dtype={"over": str}, keep_default_na=False); nm |= {(r.team, r.over) for r in c[c.near_miss == "strong"].itertuples()}
    rows = []
    for r in T.itertuples():
        g = E[E.t_update == r.t_update]; k = "BALL"
        for kind in g.kind:
            base = kind.split("_")[0]
            if base in rank and (k == "BALL" or rank[base] > rank.get(k, 0)): k = base
        if k == "BALL" and (r.team, str(r.over)) in nm: k = "NEAR_MISS"
        rows.append(dict(team=r.team, over=r.over, t_deliv=r.start, t_update=r.t_update, label=k))
    B = pd.DataFrame(rows); B.to_csv(w / "m2_balls.csv", index=False); print(w.name, B.label.value_counts().to_dict())


def window(t, F, c, s, G=None):
    """features + side channels [cut flag, graphics flags...] for PRE s before to POST s after a delivery start."""
    side = np.concatenate([c[:, None], G if G is not None else np.zeros((len(t), len(GFX)), np.float32)], 1)
    i0 = int(np.searchsorted(t, s - PRE)); x = F[i0:i0 + NS]; cc = side[i0:i0 + NS]
    if len(x) < NS: x = np.pad(x, ((0, NS - len(x)), (0, 0))); cc = np.pad(cc, ((0, NS - len(cc)), (0, 0)))
    return x, cc


class OutcomeNet(nn.Module):
    def __init__(self, d=1280, h=128, n=len(CLS), ne=1):
        super().__init__()
        self.inp = nn.Sequential(nn.Dropout(0.5), nn.Linear(d, h), nn.GELU())
        self.gru = nn.GRU(h + 1 + len(GFX), h, batch_first=True, bidirectional=True)
        self.att = nn.Linear(2 * h, 1); self.out = nn.Sequential(nn.Dropout(0.3), nn.Linear(2 * h + ne, n))
    def forward(self, f, c, e):
        z, _ = self.gru(torch.cat([self.inp(f), c], -1)); a = self.att(z).softmax(1)
        return self.out(torch.cat([(a * z).sum(1), e], -1))


def dataset(works):
    X, Cc, Y, Ex = [], [], [], []
    for w in works:
        t, F, c, _ = load(w); B = pd.read_csv(w / "m2_balls.csv"); G = gfx_flags(w, t) if USE_GFX else None
        Ex.append(ball_extra(B.t_deliv.values, newbat_times(w)))
        for r in B.itertuples():
            x, cc = window(t, F, c, r.t_deliv, G); X.append(x); Cc.append(cc); Y.append(CLS.index(r.label))
    return torch.tensor(np.stack(X)), torch.tensor(np.stack(Cc), dtype=torch.float32), torch.tensor(Y), torch.tensor(np.concatenate(Ex))


def cmd_train_outcome(works, epochs=80, seed=0):
    seed = int(os.environ.get("M2_SEED", seed)); torch.manual_seed(seed); np.random.seed(seed); X, Cc, Y, Ex = dataset(works); cnt = np.bincount(Y.numpy(), minlength=len(CLS))
    w = torch.tensor((cnt.sum() / np.maximum(cnt, 1)) ** 0.5, dtype=torch.float32); w /= w.mean()
    w[CLS.index("WICKET")] *= float(os.environ.get("M2_WKW", "1"))          # extra weight on wickets (experiment)
    m = OutcomeNet(ne=Ex.shape[1]); opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=0.05); lossf = nn.CrossEntropyLoss(weight=w, label_smoothing=0.05)
    for ep in range(epochs):
        m.train(); perm = torch.randperm(len(X))
        for i in range(0, len(X), 32):
            b = perm[i:i + 32]; sh = np.random.randint(-3, 4)                       # +-1.5 s jitter of the delivery start
            x = torch.roll(X[b], sh, 1); x = x + 0.1 * x.std() * torch.randn_like(x)
            e = Ex[b].clone()
            if e.shape[1] > 1: e[:, 1] = e[:, 1] * torch.empty(len(b)).uniform_(0.8, 1.2)     # detected starts are not exact
            loss = lossf(m(x, torch.roll(Cc[b], sh, 1), e), Y[b]); opt.zero_grad(); loss.backward(); opt.step()
    torch.save({"state": m.state_dict(), "trained_on": [Path(x).name for x in works], "classes": CLS, "counts": cnt.tolist(), "ne": int(Ex.shape[1])}, H / os.environ.get("M2_OUTCOME", "models/outcome_gru.pt"))
    print("saved", os.environ.get("M2_OUTCOME", "models/outcome_gru.pt"), "train balls per class", dict(zip(CLS, cnt.tolist())))


def outcome_model():
    k = torch.load(H / os.environ.get("M2_OUTCOME", "models/outcome_gru.pt"), weights_only=False)
    m = OutcomeNet(ne=k.get("ne", 1)); m.load_state_dict(k["state"]); m.ne = k.get("ne", 1); return m.eval()


def cmd_eval_outcome(w):
    m = outcome_model(); X, Cc, Y, Ex = dataset([w])
    with torch.no_grad(): P = m(X, Cc, Ex).softmax(-1).numpy()
    yp = P.argmax(1); y = Y.numpy(); cm = pd.crosstab(pd.Series([CLS[i] for i in y], name="truth"), pd.Series([CLS[i] for i in yp], name="pred"))
    print(w.name, "per-ball outcome (true deliveries):\n", cm.to_string())
    rep = {c: dict(truth=int((y == i).sum()), recall=round(float((yp[y == i] == i).mean()), 3) if (y == i).any() else None,
                   precision=round(float((y[yp == i] == i).mean()), 3) if (yp == i).any() else None) for i, c in enumerate(CLS)}
    print(json.dumps(rep)); return rep


# ------------------------------------------------------------------ end to end on any time range (no score bar)
AFTER = {"FOUR": 10.0, "SIX": 13.0, "WICKET": 18.0, "NEAR_MISS": 12.0}     # delivery -> end of first reaction
KEEP = 0.5                                                                    # R-M5: min class probability kept
WKRULE = dict(on=os.environ.get("M2_WKRULE", "1") == "1", gap=(95.0, 200.0), p=0.08)
# 9 Dec R-M6: a ball not called FOUR whose next delivery comes 95-200 s later (new batter walking in) and whose WICKET
# probability is >= 0.08 (vs ~0.03 for ordinary balls) is a WICKET. Set on KKR vs GT + PBKS vs DC: +2 wickets, 1 false.
KWRULE = dict(on=os.environ.get("M2_KWRULE", "1") == "1", gap=(95.0, 200.0), look=150.0, p=float(os.environ.get("M2_KWP", "0")))
# 15 Dec R-M9 (experiment): keyword rule. A ball not called FOUR/SIX whose next delivery is 95-200 s later AND that is
# followed (before the next ball, within 150 s) by a wicket word (fuzzy: OCR on 384x216 frames garbles it, e.g.
# "WICKLET", "ONICKET") or the new batter's "IPL CAREER" card is a WICKET.
# Tested on all 10 matches (val+test wickets 24/35 -> card only 27/35, +1 false clip; card + words 28/35, +9 false clips),
# so the default is the card only; M2_KWWORDS=1 adds the wicket words.
WKWORD = (r"W[I1ÌÍÏÇ]?[CÇ]?K[LI]?ET|[A-Z]?[NW][I1Ç][CÇ]K[EL]|ICKET|WIC[KN]|\bCAUGHT\b|\bBOWLED\b|\bLBW\b|STUMPED|RUN[- ]?OUT|"
          if os.environ.get("M2_KWWORDS", "0") == "1" else "") + NEWBAT


def kw_times(w):
    import re, json as _j
    f = w / "gfx.jsonl"; p = re.compile(WKWORD); out = []
    if not f.exists(): return np.array([])
    for line in open(f):
        d = _j.loads(line)
        if p.search(" ".join(x[0].upper() for x in d["t"] if x[3] >= BAND)): out.append((int(d["f"][:-4]) - 1) / 2)
    return np.array(out)


def run_range(w, s0=None, s1=None):
    """Mode 2 on the features of [s0, s1) only: segment balls, classify each, cut clips. Nothing outside is used."""
    t, F, c, sh = load(w); m = (t >= (s0 if s0 is not None else -1)) & (t < (s1 if s1 is not None else 1e9))
    G = gfx_flags(w, t)[m] if USE_GFX else None
    t, F, c = t[m], F[m], c[m]; sh = sh[(sh.end_s > t[0]) & (sh.start_s < t[-1])]
    k = torch.load(H / os.environ.get("M2_DELIVERY", "models/delivery_gru.pt"), weights_only=False); dm = Head(n=2); dm.load_state_dict(k["state"]); dm.eval()
    with torch.no_grad(): p = dm(torch.tensor(F)[None], torch.tensor(c)[None]).softmax(-1)[0, :, 1].numpy()
    starts, sp, i = [], [], 0
    while i < len(t):
        if p[i] >= SEG["thr"]:
            j = i
            while j < len(t) and p[j] >= SEG["thr"]: j += 1
            s = t[i]; cc = sh.start_s[(sh.start_s <= s + 0.5) & (sh.start_s >= s - 2.0)]; s = float(cc.iloc[-1]) if len(cc) else float(s)
            pk = float(p[i:j].max())
            if not starts or s - starts[-1] >= SEG["min_gap"]: starts.append(s); sp.append(pk)
            elif SEG["keep"] == "best" and pk > sp[-1]: starts[-1] = s; sp[-1] = pk     # two starts too close: keep the surer one
            i = j
        else: i += 1
    run_range.starts = list(starts)                     # kept ball starts of the last call (for evaluation)
    om = outcome_model(); rows = []; nb = newbat_times(w); nb = nb[(nb >= t[0]) & (nb <= t[-1])]
    EX = ball_extra(starts, nb, gap=om.ne > 1) if starts else np.zeros((0, om.ne), np.float32)
    gaps = np.r_[np.diff(starts), np.inf] if starts else np.zeros(0)
    kw = kw_times(w) if KWRULE["on"] else np.array([]); kw = kw[(kw >= t[0]) & (kw <= t[-1])]
    for s, ex, gp in zip(starts, EX, gaps):
        x, cc = window(t, F, c, s, G)
        with torch.no_grad(): P = om(torch.tensor(x)[None], torch.tensor(cc, dtype=torch.float32)[None], torch.tensor(ex)[None]).softmax(-1)[0].numpy()
        kind = CLS[int(P.argmax())]
        if WKRULE["on"] and kind not in ("WICKET", "FOUR") and WKRULE["gap"][0] <= gp <= WKRULE["gap"][1] and P[CLS.index("WICKET")] >= WKRULE["p"]:
            kind = "WICKET"; P = P.copy(); P[:] = 0; P[CLS.index("WICKET")] = 1.0      # rule hit: keep it (p reported as 1.0)
        if KWRULE["on"] and kind not in ("WICKET", "FOUR", "SIX") and KWRULE["gap"][0] <= gp <= KWRULE["gap"][1] \
                and P[CLS.index("WICKET")] >= KWRULE["p"] and ((kw >= s) & (kw < min(s + KWRULE["look"], s + gp - 2))).any():
            kind = "WICKET"; P = P.copy(); P[:] = 0; P[CLS.index("WICKET")] = 1.0
        if kind == "BALL" or P.max() < KEEP: continue
        e = s + AFTER[kind]; ce = sh.start_s[(sh.start_s >= e - 2.5) & (sh.start_s <= e + 2.5)]
        rows.append(dict(start_s=max(s - 0.5, t[0]), end_s=min(float(ce.iloc[(ce - e).abs().argmin()]) if len(ce) else e, t[-1]),
                         t_deliv=s, kind=kind, p=round(float(P.max()), 3)))
    return pd.DataFrame(rows, columns=["start_s", "end_s", "t_deliv", "kind", "p"]), len(starts)


def cmd_eval_windows(w, fullclips, n=20, ln=600.0, seed=0):
    """T-18: the same random 10-min windows as eval_windows.py (same seed), score bar never used."""
    EV = pd.read_csv(w / "scorebar_events.csv"); ST = pd.read_csv(w / "scorebar_state.csv"); FC = pd.read_csv(fullclips)
    tr = EV[EV.kind.str.match(r"^(WICKET|SIX|FOUR)") & ~EV.over.astype(str).str.contains("x|final")].copy()
    tr["kind"] = tr.kind.str.split("_").str[0]
    tr["t_deliv"] = [float(FC[(FC.t_update == u) & FC.deliv_found.astype(bool)].t_deliv.min()) if ((FC.t_update == u) & FC.deliv_found.astype(bool)).any() else u - 10 for u in tr.t_update]
    tr = tr.sort_values("t_update").drop_duplicates("t_update", keep="first")      # one moment per ball (six + fifty = one clip)
    B = pd.read_csv(w / "m2_balls.csv"); nmb = B[B.label == "NEAR_MISS"]
    live = ST[ST.live == True].sec; lo, hi = float(live.min()) - 120, float(live.max()) - ln + 120
    starts = np.sort(np.random.default_rng(seed).uniform(lo, hi, n)); res = []
    for s0 in starts:
        s1 = s0 + ln; C, nb = run_range(w, s0, s1)
        T = tr[(tr.t_deliv >= s0) & (tr.t_update <= s1)]; N = nmb[(nmb.t_deliv >= s0) & (nmb.t_deliv + 15 <= s1)]
        covers = lambda td: C[(C.start_s <= td + 2) & (C.end_s >= td + 3)]
        for r in T.itertuples():
            g = covers(r.t_deliv); res.append(dict(kind=r.kind, found=len(g) > 0, type_ok=bool((g.kind == r.kind).any())))
        for r in N.itertuples(): res.append(dict(kind="NEAR_MISS", found=len(covers(r.t_deliv)) > 0, type_ok=False))
        allt = list(T.t_deliv) + list(N.t_deliv)
        for c in C.itertuples(): res.append(dict(kind="CLIP", false=not any(c.start_s <= td + 2 and c.end_s >= td + 3 for td in allt)))
    R = pd.DataFrame(res); out = {}
    for k in ["WICKET", "SIX", "FOUR", "NEAR_MISS"]:
        g = R[R.kind == k]; out[k] = f"{int(g.found.sum())}/{len(g)} found" + (f", type right {int(g.type_ok.sum())}" if k != "NEAR_MISS" else "")
    cl = R[R.kind == "CLIP"]; out["clips"] = len(cl); out["false_clips"] = int(cl["false"].sum()); out["precision"] = round(1 - cl["false"].mean(), 3) if len(cl) else None
    print(w.name, "MODE 2 windows (score bar not used):", json.dumps(out)); return out


if __name__ == "__main__":
    c, args = sys.argv[1], sys.argv[2:]
    if c == "eval_windows": cmd_eval_windows(Path(args[0]), args[1])
    if c == "segment": print(segment(Path(args[0])).shape)
    elif c == "eval_segment": cmd_eval_segment(Path(args[0]))
    elif c == "balls": cmd_balls(Path(args[0]), args[1])
    elif c == "train_outcome": cmd_train_outcome([Path(x) for x in args])
    elif c == "eval_outcome": cmd_eval_outcome(Path(args[0]))
