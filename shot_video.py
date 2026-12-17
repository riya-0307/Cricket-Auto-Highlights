"""SHOT-TYPE v2: an end-to-end video model on raw clips (no frame summaries).
Two branches, each an R(2+1)D-18 video network pre-trained on Kinetics-400 (torchvision), fine-tuned here:
  batter branch : striker crop (shot_clips2.py), 16 frames at 6 fps around the shot (0.0 - 2.7 s), 192 px -> SHOT head
  pitch branch  : pitch column, 16 frames at 3 fps over the whole delivery (0 - 5.3 s), 160 px -> LENGTH, PACE/SPIN, SLOWER
Labels: Cricbuzz commentary (shot_labels.py) per ball; a ball trains only the heads it has a label for.
Public data (licences checked, both allowed in a product):
  Cricket Coaching (CC0)      still photos of a batter -> batter branch (photo repeated as a still clip), shot head:
                              cut->CUT, cover/straight drive->DRIVE, pull->PULL, leg glance->FLICK (scoop not used)
  ActionBowl (CC BY 4.0)      broadcast delivery clips -> pitch branch, pace/spin head: fast->PACE, off/leg->SPIN
Augmentation: horizontal flip (mirrors a right-hander into a left-hander - the shot name is unchanged), small crop jitter,
brightness / contrast, +-2 frame time jitter.

  python shot_video.py train <out.pt> --train <clips_dir>:<work> ... [--public <coach_dir> <actionbowl_npy>] [--epochs 12]
  python shot_video.py eval  <model.pt> --val <clips_dir>:<work> ...
"""
import sys, os, json, argparse, time, glob
import numpy as np, pandas as pd, torch
from torch import nn
import torch.nn.functional as F
from pathlib import Path

HEADS = {"shot": ["DRIVE", "PULL", "CUT", "SWEEP", "FLICK", "LOFT", "DEFENCE", "MISS"],
         "length": ["YORKER", "FULL_TOSS", "FULL", "GOOD", "SHORT", "BOUNCER"],
         "bowl_type": ["PACE", "SPIN"],
         "slower": ["NO", "SLOWER"]}
BRANCH = {"shot": "bat", "length": "wide", "bowl_type": "wide", "slower": "wide"}
BAT_T0, NT = 2, 16                       # batter frames 2..17 of the 32 (6 fps); pitch frames 0,2,..,30
MEAN = torch.tensor([0.43216, 0.394666, 0.37645]).view(1, 3, 1, 1, 1)
STD = torch.tensor([0.22803, 0.22145, 0.216989]).view(1, 3, 1, 1, 1)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
COACH = {"0. Cut Shot": "CUT", "1. Cover Drive": "DRIVE", "2. Straight Drive": "DRIVE", "3. Pull Shot": "PULL",
         "4. Leg Glance Shot": "FLICK"}


def labels(B):
    Y = {}
    for k, cls in HEADS.items():
        if k == "slower":
            v = np.where(B.bowl_type == "PACE", np.where(B.variation == "SLOWER", 1, 0), -1)
        else:
            col = B[k].fillna("").astype(str); v = np.array([cls.index(x) if x in cls else -1 for x in col])
        Y[k] = v
    return Y


class Data(torch.utils.data.Dataset):
    """items: (kind, ref, labels). kind ours -> both clips from mmap npy; coach -> one photo; bowl -> pitch clip."""
    def __init__(self, train):
        self.items, self.train, self.paths, self.mm = [], train, {}, {}
    def arr(self, key):                                   # memory maps are opened lazily, inside each loader worker
        if key not in self.mm:
            p = self.paths[key]; self.mm[key] = tuple(np.load(x, mmap_mode="r") for x in p) if isinstance(p, tuple) else np.load(p, mmap_mode="r")
        return self.mm[key]
    def add_match(self, clips_dir, work):
        name = Path(work).name; B = pd.read_csv(Path(work) / "shot_balls.csv", keep_default_na=False); Y = labels(B)
        self.paths[name] = (f"{clips_dir}/{name}_batter.npy", f"{clips_dir}/{name}_wide.npy")
        for i in range(len(B)): self.items.append(("ours", (name, i), {k: int(Y[k][i]) for k in HEADS}))
    def add_coach(self, root):
        for d, lab in COACH.items():
            every = int(os.environ.get("SHOT_COACH_EVERY", "3"))        # 6 augmented copies of each photo: keep every 3rd
            for f in sorted(glob.glob(f"{root}/**/{d}/*.jpg", recursive=True))[::every]:
                self.items.append(("coach", f, {"shot": HEADS["shot"].index(lab), "length": -1, "bowl_type": -1, "slower": -1}))
    def add_bowl(self, npy, csv):
        self.paths["_bowl"] = npy; L = pd.read_csv(csv); mx = int(os.environ.get("SHOT_BOWL_MAX", "1200"))
        if len(L) > mx: L = L.sample(mx, random_state=0)
        for i, c in zip(L.i, L.cls): self.items.append(("bowl", int(i), {"shot": -1, "length": -1, "slower": -1,
                                                                       "bowl_type": 0 if c.startswith("fast") else 1}))
    def __len__(self): return len(self.items)
    def __getitem__(self, j):
        kind, ref, y = self.items[j]; jit = np.random.randint(-2, 3) if self.train else 0
        bat = wide = None
        if kind == "ours":
            b, w = self.arr(ref[0]); s = int(np.clip(BAT_T0 + jit, 0, 32 - NT))
            bat = np.asarray(b[ref[1], s:s + NT]); wide = np.asarray(w[ref[1], max(0, jit) % 2::2][:NT])
        elif kind == "coach":
            from PIL import Image
            im = np.asarray(Image.open(ref).convert("RGB").resize((192, 192))); bat = np.repeat(im[None], NT, 0)
        else:
            wide = np.asarray(self.arr("_bowl")[ref][::2][:NT])
        z = lambda s: np.zeros((NT, s, s, 3), np.uint8)
        return (torch.from_numpy(np.ascontiguousarray(bat if bat is not None else z(192))), bat is not None,
                torch.from_numpy(np.ascontiguousarray(wide if wide is not None else z(160))), wide is not None,
                torch.tensor([y[k] for k in HEADS]))


def prep(x, train):
    """uint8 (B,T,H,W,3) -> normalised float (B,3,T,H,W) with augmentation."""
    x = x.to(DEV, non_blocking=True).permute(0, 4, 1, 2, 3).float() / 255
    if train:
        n = len(x)
        flip = torch.rand(n, device=DEV) < 0.5; x[flip] = x[flip].flip(-1)
        x = x * (0.8 + 0.4 * torch.rand(n, 1, 1, 1, 1, device=DEV)) + 0.1 * (torch.rand(n, 1, 1, 1, 1, device=DEV) - 0.5)
        H = x.shape[-1]; c = int(H * 0.9); i, j = np.random.randint(0, H - c + 1, 2)
        x = F.interpolate(x[..., i:i + c, j:j + c].flatten(1, 2), size=(H, H), mode="bilinear", align_corners=False).view_as(x)
    return (x.clamp(0, 1) - MEAN.to(DEV)) / STD.to(DEV)


def backbone():
    from torchvision.models.video import r2plus1d_18, R2Plus1D_18_Weights
    m = r2plus1d_18(weights=R2Plus1D_18_Weights.KINETICS400_V1); m.fc = nn.Identity(); return m


class ShotVideo(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        if pretrained: self.bat, self.wide = backbone(), backbone()
        else:
            from torchvision.models.video import r2plus1d_18
            self.bat, self.wide = r2plus1d_18(), r2plus1d_18(); self.bat.fc = nn.Identity(); self.wide.fc = nn.Identity()
        self.heads = nn.ModuleDict({k: nn.Sequential(nn.Dropout(0.4), nn.Linear(512, len(v))) for k, v in HEADS.items()})
    def forward(self, xb, mb, xw, mw):
        n = len(mb); out = {}
        fb = torch.zeros(n, 512, device=DEV); fw = torch.zeros(n, 512, device=DEV)
        if mb.any(): fb[mb] = self.bat(xb[mb]).float()
        if mw.any(): fw[mw] = self.wide(xw[mw]).float()
        for k in HEADS: out[k] = self.heads[k](fb if BRANCH[k] == "bat" else fw)
        return out


def class_weights(ds):
    W = {}
    for i, (k, cls) in enumerate(HEADS.items()):
        y = np.array([it[2][k] for it in ds.items]); y = y[y >= 0]
        cnt = np.bincount(y, minlength=len(cls)); w = (cnt.sum() / np.maximum(cnt, 1)) ** 0.5; W[k] = torch.tensor(w / w.mean(), dtype=torch.float32, device=DEV)
    return W


def train(out, tr, public=None, epochs=12, bs=8, seed=0, log=print):
    torch.manual_seed(seed); np.random.seed(seed)
    ds = Data(True)
    for cd, w in tr: ds.add_match(cd, w)
    if public:
        ds.add_coach(public["coach"]); ds.add_bowl(public["bowl_npy"], public["bowl_csv"])
    W = class_weights(ds); crit = {k: nn.CrossEntropyLoss(weight=W[k], ignore_index=-1, label_smoothing=0.05) for k in HEADS}
    dl = torch.utils.data.DataLoader(ds, bs, shuffle=True, num_workers=2, drop_last=True, pin_memory=True, persistent_workers=True, multiprocessing_context="fork" if os.name != "nt" else None)
    m = ShotVideo().to(DEV)
    opt = torch.optim.AdamW(m.parameters(), 2e-4, weight_decay=0.05)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-4, total_steps=epochs * len(dl), pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=DEV == "cuda"); t0 = time.time()
    log(f"train items {len(ds)} ({sum(i[0] == 'ours' for i in ds.items)} ours) steps/epoch {len(dl)}")
    for ep in range(epochs):
        m.train(); tot = 0
        for xb, mb, xw, mw, y in dl:
            y = y.to(DEV); mb = mb.to(DEV); mw = mw.to(DEV)
            with torch.autocast("cuda", dtype=torch.float16, enabled=DEV == "cuda"):
                o = m(prep(xb, True), mb, prep(xw, True), mw)
            l = sum(crit[k](o[k].float(), y[:, i]) for i, k in enumerate(HEADS) if (y[:, i] >= 0).any())
            opt.zero_grad(set_to_none=True); scaler.scale(l).backward(); scaler.step(opt); scaler.update(); sch.step(); tot += float(l)
        log(f"epoch {ep + 1}/{epochs} loss {tot / len(dl):.3f} {time.time() - t0:.0f}s")
    torch.save({"state": m.state_dict(), "heads": HEADS, "trained_on": [Path(w).name for _, w in tr], "public": bool(public)}, out)
    return m


@torch.no_grad()
def predict(m, ds, bs=16):
    m.eval(); P = {k: [] for k in HEADS}; Y = []
    dl = torch.utils.data.DataLoader(ds, bs, shuffle=False, num_workers=2)
    for xb, mb, xw, mw, y in dl:
        with torch.autocast("cuda", dtype=torch.float16, enabled=DEV == "cuda"):
            o = m(prep(xb, False), mb.to(DEV), prep(xw, False), mw.to(DEV))
        for k in HEADS: P[k].append(o[k].float().softmax(-1).cpu().numpy())
        Y.append(y.numpy())
    return {k: np.concatenate(v) for k, v in P.items()}, np.concatenate(Y)


def evaluate(m, va, log=print):
    ds = Data(False)
    for cd, w in va: ds.add_match(cd, w)
    P, Y = predict(m, ds); rep = {}
    for i, (k, cls) in enumerate(HEADS.items()):
        y = Y[:, i]; ok = y >= 0; yp = P[k].argmax(1)
        if not ok.any(): continue
        acc = float((yp[ok] == y[ok]).mean()); base = float(np.bincount(y[ok]).max() / ok.sum()); f1 = []
        for c in range(len(cls)):
            tp = ((yp == c) & (y == c) & ok).sum(); fp = ((yp == c) & (y != c) & ok).sum(); fn = ((yp != c) & (y == c) & ok).sum()
            if (y[ok] == c).any(): f1.append(2 * tp / max(2 * tp + fp + fn, 1))
        rep[k] = dict(n=int(ok.sum()), acc=round(acc, 3), majority_baseline=round(base, 3), macro_f1=round(float(np.mean(f1)), 3))
        cm = pd.crosstab(pd.Series([cls[c] for c in y[ok]], name="truth"), pd.Series([cls[c] for c in yp[ok]], name="pred"))
        log(f"\n== {k}: {rep[k]}\n{cm.to_string()}")
    return rep


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("model")
    ap.add_argument("--train", nargs="*", default=[]); ap.add_argument("--val", nargs="*", default=[])
    ap.add_argument("--public", nargs=3, metavar=("COACH_DIR", "BOWL_NPY", "BOWL_CSV")); ap.add_argument("--epochs", type=int, default=12)
    a = ap.parse_args(); sp = lambda L: [tuple(x.split(":", 1)) for x in L]
    if a.cmd == "train":
        pub = dict(coach=a.public[0], bowl_npy=a.public[1], bowl_csv=a.public[2]) if a.public else None
        m = train(a.model, sp(a.train), pub, a.epochs)
        if a.val: print("SUMMARY", json.dumps(evaluate(m, sp(a.val))))
    elif a.cmd == "eval":
        m = ShotVideo(pretrained=False).to(DEV); m.load_state_dict(torch.load(a.model, map_location=DEV)["state"])
        print("SUMMARY", json.dumps(evaluate(m, sp(a.val))))
