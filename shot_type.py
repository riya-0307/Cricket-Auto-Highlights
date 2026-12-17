"""SHOT-TYPE MODEL: per delivery, which shot the batter played and what the bowler bowled.
Input per ball: 32 DINOv2-small frame embeddings (8 s from the delivery start, centre crop; shot_clips.py).
One shared temporal encoder (BiGRU + attention) with four heads; a ball only trains the heads it has a label for.

  heads   shot      : DRIVE, PULL, CUT, SWEEP, FLICK, LOFT, DEFENCE, MISS     (commentary names a shot for ~63 % of balls)
          length    : YORKER, FULL_TOSS, FULL, GOOD, SHORT, BOUNCER
          bowl_type : PACE, SPIN                                             (per bowler, from commentary; every ball)
          slower    : NO, SLOWER                                             (pace bowlers only)

  python shot_type.py train  <work> ...                  # -> models/shot_heads.pt
  python shot_type.py eval   <work> ...                  # accuracy / macro-F1 / confusion per head vs commentary labels
  python shot_type.py predict <work> <video>             # Mode 2 ball starts -> <work>/shot_types.csv (no commentary, no bar)
"""
import sys, os, json
import numpy as np, pandas as pd, torch
from torch import nn
from pathlib import Path

H = Path(__file__).resolve().parent
HEADS = {"shot": ["DRIVE", "PULL", "CUT", "SWEEP", "FLICK", "LOFT", "DEFENCE", "MISS"],
         "length": ["YORKER", "FULL_TOSS", "FULL", "GOOD", "SHORT", "BOUNCER"],
         "bowl_type": ["PACE", "SPIN"],
         "slower": ["NO", "SLOWER"]}
MP = os.environ.get("SHOT_MODEL", "models/shot_heads.pt")
DEV = "cuda" if torch.cuda.is_available() else "cpu"


class ShotNet(nn.Module):
    def __init__(self, d=384, h=128):
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(d), nn.Dropout(0.3), nn.Linear(d, h), nn.GELU())
        self.gru = nn.GRU(h, h, batch_first=True, bidirectional=True); self.pos = nn.Parameter(torch.zeros(1, 32, h))
        self.att = nn.ModuleDict({k: nn.Linear(2 * h, 1) for k in HEADS})            # each head attends to its own moment
        self.out = nn.ModuleDict({k: nn.Sequential(nn.Dropout(0.3), nn.Linear(2 * h, len(v))) for k, v in HEADS.items()})
    def forward(self, x):
        z, _ = self.gru(self.inp(x) + self.pos[:, :x.shape[1]])
        return {k: self.out[k]((self.att[k](z).softmax(1) * z).sum(1)) for k in HEADS}


def labels(B):
    Y = {}
    for k, cls in HEADS.items():
        if k == "slower":
            v = np.where(B.bowl_type == "PACE", np.where(B.variation == "SLOWER", 1, 0), -1)
        else:
            col = B[k].fillna("").astype(str); v = np.array([cls.index(x) if x in cls else -1 for x in col])
        Y[k] = torch.tensor(v)
    return Y


def load(works):
    X, Ys, M = [], [], []
    for w in map(Path, works):
        d = np.load(w / "shot_feats.npz"); B = pd.read_csv(w / "shot_balls.csv", keep_default_na=False)
        X.append(torch.tensor(d["feat"].astype(np.float32))); Ys.append(labels(B)); M += [w.name] * len(B)
    return torch.cat(X), {k: torch.cat([y[k] for y in Ys]) for k in HEADS}, np.array(M)


def train(works, epochs=60, seed=0):
    seed = int(os.environ.get("SHOT_SEED", seed)); torch.manual_seed(seed); np.random.seed(seed)
    X, Y, _ = load(works); X = X.to(DEV); Y = {k: v.to(DEV) for k, v in Y.items()}; m = ShotNet().to(DEV); opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=0.05)
    loss = {}
    for k in HEADS:
        y = Y[k][Y[k] >= 0]; cnt = np.bincount(y.cpu().numpy(), minlength=len(HEADS[k]))
        w = torch.tensor((cnt.sum() / np.maximum(cnt, 1)) ** 0.5, dtype=torch.float32); w /= w.mean()
        loss[k] = nn.CrossEntropyLoss(weight=w.to(DEV), ignore_index=-1, label_smoothing=0.05)
    for ep in range(epochs):
        m.train(); perm = torch.randperm(len(X), device=DEV)
        for i in range(0, len(X), 32):
            b = perm[i:i + 32]; x = X[b]; sh = np.random.randint(-2, 3); x = torch.roll(x, sh, 1)   # +-0.5 s start jitter
            x = x + 0.05 * x.std() * torch.randn_like(x); o = m(x)
            l = sum(loss[k](o[k], Y[k][b]) for k in HEADS if (Y[k][b] >= 0).any())
            opt.zero_grad(); l.backward(); opt.step()
    torch.save({"state": {k: v.cpu() for k, v in m.state_dict().items()}, "heads": HEADS, "trained_on": [Path(w).name for w in works]}, H / MP)
    print("saved", MP, {k: int((Y[k] >= 0).sum()) for k in HEADS}, flush=True)


def model():
    k = torch.load(H / MP, weights_only=False, map_location="cpu"); m = ShotNet(); m.load_state_dict(k["state"]); return m.eval()


def evaluate(works):
    X, Y, M = load(works); m = model()
    with torch.no_grad(): P = {k: v.softmax(-1).numpy() for k, v in m(X).items()}
    rep = {}
    for k, cls in HEADS.items():
        y = Y[k].numpy(); ok = y >= 0; yp = P[k].argmax(1)
        if not ok.any(): continue
        acc = float((yp[ok] == y[ok]).mean()); base = float(np.bincount(y[ok]).max() / ok.sum())
        f1 = []
        for i in range(len(cls)):
            tp = ((yp == i) & (y == i) & ok).sum(); fp = ((yp == i) & (y != i) & ok).sum(); fn = ((yp != i) & (y == i) & ok).sum()
            if (y[ok] == i).any(): f1.append(2 * tp / max(2 * tp + fp + fn, 1))
        rep[k] = dict(n=int(ok.sum()), acc=round(acc, 3), majority_baseline=round(base, 3), macro_f1=round(float(np.mean(f1)), 3))
        cm = pd.crosstab(pd.Series([cls[i] for i in y[ok]], name="truth"), pd.Series([cls[i] for i in yp[ok]], name="pred"))
        print(f"\n== {k}: {rep[k]}\n{cm.to_string()}")
    print("\nSUMMARY", json.dumps(rep)); return rep


def predict(w, video):
    """no commentary, no score bar: ball starts from the Mode 2 delivery model, then
         batting shot : shot_pose.py model (RTMPose-l skeleton -> GCN-TCN, 6 shots; LOFT reported as DRIVE, no MISS)
                        when models/shot_pose.pt exists, else this model's shot head
         bowl_type (PACE / SPIN) : this model's head (when models/shot_heads.pt exists). Its length and slower heads are
                        NOT written: on held-out matches they scored below always guessing the commonest answer
                        (length 29 % vs 38-40 %, slower 70-89 % vs 92-93 %; Kaggle check 15 Dec 2026)"""
    import mode2 as M2
    w = Path(w); starts = M2.segment(w).t_deliv.values
    O = pd.DataFrame({"t_deliv": starts})
    if (H / MP).exists():
        import shot_clips as SC
        F = SC.run(w, video, starts); m = model()
        with torch.no_grad(): P = {k: v.softmax(-1).numpy() for k, v in m(torch.tensor(F.astype(np.float32))).items()}
        for k in ("shot", "bowl_type"):
            cls = HEADS[k]; O[k] = [cls[i] for i in P[k].argmax(1)]; O[f"p_{k}"] = P[k].max(1).round(3)
    import shot_pose as SP
    if (H / SP.MODEL).exists():
        S = SP.predict(w, video, starts); O["shot"], O["p_shot"] = S.shot.values, S.p_shot.values
    O.to_csv(w / "shot_types.csv", index=False); print("wrote", w / "shot_types.csv", len(O), "balls")


if __name__ == "__main__":
    c, a = sys.argv[1], sys.argv[2:]
    if c == "train": train(a)
    elif c == "eval": evaluate(a)
    elif c == "predict": predict(a[0], a[1])
