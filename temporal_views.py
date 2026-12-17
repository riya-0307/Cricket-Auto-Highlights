"""Temporal view classification on top of EfficientNet-B0 (BRD M3 + temporal head).

Step 1  shot vote   : average EfficientNet probabilities over each TransNetV2 shot, one label per shot.
Step 2  temporal head: frozen EfficientNet features (1280-d, 2 fps) -> BiGRU over the sequence (+ cut flag) -> label
                       per sample. Optionally followed by the shot vote.

  python temporal_views.py feats                      # features for every train/val video (archive labels)
  python temporal_views.py shots                      # TransNetV2 cuts for the val videos
  python temporal_views.py train [--epochs 40]        # temporal head -> models/temporal_gru.pt
  python temporal_views.py eval                       # 4 variants -> archive evaluate.py (same frames as CLIP baseline)
  python temporal_views.py match <frames_dir> <shots.csv> <out_views.csv> [--mode vote|gru|gru_vote]
"""
import sys, json, subprocess, argparse, time, shutil
import numpy as np, pandas as pd, torch, timm, yaml
from pathlib import Path
from torch import nn
from PIL import Image
from torchvision import transforms as T

H = Path(__file__).resolve().parent; ROOT = H.parent; A = ROOT / "archive_frame_classifier"
PY = str(ROOT / ".venv/bin/python")
FF = str(next((ROOT / ".venv/lib").glob("python*/site-packages/imageio_ffmpeg/binaries/ffmpeg-*"), None) or shutil.which("ffmpeg"))   # Mac venv, else system (Kaggle)
FE = H / "work/temporal/feats"; SH = H / "work/temporal/shots"; PR = H / "work/temporal/preds"
dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"   # Kaggle GPU / Mac
norm = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
SPLIT = yaml.safe_load(open(A / "data/labels/splits.yaml")) if (A / "data/labels/splits.yaml").exists() else {}   # training only; absent on Kaggle
VAL_EVAL = ["P2_V16", "P4_V7"]                       # the val videos with human labels (same as the CLIP baseline)


def backbone(ckpt=H / "models/efficientnet_b0.pt"):
    ck = torch.load(ckpt, map_location="cpu")
    m = timm.create_model(ck["arch"], num_classes=len(ck["classes"])); m.load_state_dict(ck["state"]); return m.eval().to(dev), ck["classes"]


def prep(p):
    x = T.functional.to_tensor(Image.open(p).convert("RGB").resize((256, 144))); x[:, int(144 * .88):, :] = 0; return norm(x)


def embed_dir(m, fdir):
    """features + softmax probs for every jpg in fdir (frame k -> t = (k-1)/2)."""
    files = sorted(Path(fdir).glob("*.jpg")); F, P = [], []
    with torch.no_grad():
        for i in range(0, len(files), 256):
            x = torch.stack([prep(p) for p in files[i:i + 256]]).to(dev)
            f = m.forward_head(m.forward_features(x), pre_logits=True)
            F.append(f.cpu().numpy().astype(np.float16)); P.append(m.get_classifier()(f).softmax(1).cpu().numpy())
    t = np.array([(int(p.stem) - 1) * 0.5 for p in files])
    return t, np.concatenate(F), np.concatenate(P)


def cmd_feats():
    m, C = backbone(); FE.mkdir(parents=True, exist_ok=True)
    for v in SPLIT["train"] + SPLIT["val"]:
        out = FE / f"{v}.npz"
        if out.exists(): continue
        tmp = H / f"work/temporal/tmp_{v}"; tmp.mkdir(parents=True, exist_ok=True); t0 = time.time()
        subprocess.run([FF, "-v", "error", "-i", str(A / f"data/videos/{v}.mp4"), "-vf", "fps=2,scale=256:144", "-q:v", "3",
                        str(tmp / "%06d.jpg")], check=True)
        t, F, P = embed_dir(m, tmp); shutil.rmtree(tmp)
        np.savez(out, t=t, feat=F, prob=P.astype(np.float32), classes=np.array(C))
        print(v, len(t), f"{time.time()-t0:.0f}s", flush=True)


def cmd_shots():
    SH.mkdir(parents=True, exist_ok=True)
    for v in VAL_EVAL:
        if (SH / f"{v}.csv").exists(): continue
        raw = SH / f"{v}.rgb"
        subprocess.run([FF, "-v", "error", "-i", str(A / f"data/videos/{v}.mp4"), "-vf", "scale=48:27:flags=area",
                        "-f", "rawvideo", "-pix_fmt", "rgb24", str(raw)], check=True)
        subprocess.run([PY, str(H / "shots_transnet.py"), str(raw), "25", str(SH / f"{v}.csv"), "--parts", "4", "--threads", "2"], check=True)
        raw.unlink(); print(v, "shots", len(pd.read_csv(SH / f"{v}.csv")), flush=True)


# ---------------------------------------------------------------- data for the temporal head
def labels():
    L = pd.read_csv(A / "data/labels/labels.csv"); return L


def sample_labels(v, t, L, C, fps=25.0):
    y = np.full(len(t), -1, np.int64); g = L[L.video_id == v]; f = np.round(t * fps)
    for r in g.itertuples():
        if r.label in C: y[(f >= r.start_frame) & (f < r.end_frame)] = C.index(r.label)
    return y


def cut_flags(t, cuts):
    """1 where a cut falls between the previous sample and this one."""
    c = np.zeros(len(t), np.float32)
    if len(cuts): idx = np.searchsorted(t, np.asarray(cuts)); c[idx[(idx > 0) & (idx < len(t))]] = 1
    return c


def train_cuts(v):
    s = pd.read_csv(A / "data/shots/shots.csv"); return s[s.video_id == v].start_s.values[1:]   # detector cuts (archive)


class Head(nn.Module):
    def __init__(self, d_in=1280, n=12, h=128):
        super().__init__()
        self.inp = nn.Sequential(nn.Dropout(0.5), nn.Linear(d_in, h), nn.GELU())
        self.gru = nn.GRU(h + 1, h, batch_first=True, bidirectional=True)
        self.out = nn.Sequential(nn.Dropout(0.3), nn.Linear(2 * h, n))
    def forward(self, f, c):
        z = self.inp(f); z, _ = self.gru(torch.cat([z, c[..., None]], -1)); return self.out(z)


def cmd_train(epochs=40, seed=0):
    torch.manual_seed(seed); np.random.seed(seed)
    L = labels(); seqs = []
    for v in SPLIT["train"]:
        d = np.load(FE / f"{v}.npz"); C = list(d["classes"])
        seqs.append((torch.tensor(d["feat"].astype(np.float32)), torch.tensor(cut_flags(d["t"], train_cuts(v))),
                     torch.tensor(sample_labels(v, d["t"], L, C))))
    y_all = torch.cat([s[2] for s in seqs]); cnt = np.bincount(y_all[y_all >= 0].numpy(), minlength=len(C))
    w = torch.tensor((cnt.sum() / np.maximum(cnt, 1)) ** 0.5, dtype=torch.float32); w /= w.mean()
    m = Head(n=len(C)); opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=0.05)
    lossf = nn.CrossEntropyLoss(weight=w, ignore_index=-1, label_smoothing=0.1); WIN, B = 96, 16
    for ep in range(epochs):
        m.train(); tot = 0
        for _ in range(40):
            fb, cb, yb = [], [], []
            for _ in range(B):
                f, c, y = seqs[np.random.randint(len(seqs))]; s = np.random.randint(0, max(1, len(f) - WIN))
                fb.append(f[s:s + WIN]); cb.append(c[s:s + WIN]); yb.append(y[s:s + WIN])
            n = min(len(x) for x in fb); fb = torch.stack([x[:n] for x in fb]); cb = torch.stack([x[:n] for x in cb]); yb = torch.stack([x[:n] for x in yb])
            fb = fb + 0.1 * fb.std() * torch.randn_like(fb)              # feature noise: backbone saw these frames
            loss = lossf(m(fb, cb).reshape(-1, len(C)), yb.reshape(-1))
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); tot += loss.item()
        if ep % 10 == 9: print("epoch", ep + 1, round(tot / 40, 3), flush=True)
    torch.save({"classes": [str(c) for c in C], "state": m.state_dict()}, H / "models/temporal_gru.pt"); print("saved models/temporal_gru.pt")


def gru_probs(feat, cflag, ck=H / "models/temporal_gru.pt"):
    k = torch.load(ck); m = Head(n=len(k["classes"])); m.load_state_dict(k["state"]); m.eval()
    with torch.no_grad():
        return m(torch.tensor(feat.astype(np.float32))[None], torch.tensor(cflag)[None]).softmax(-1)[0].numpy()


def shot_vote(t, P, cuts):
    sid = np.searchsorted(np.sort(np.asarray(cuts)), t, side="right"); Q = P.copy()
    for s in np.unique(sid): Q[sid == s] = P[sid == s].mean(0)
    return Q


def write_preds(name, v, t, P, C, fps=25.0):
    """predictions.csv in the archive format: one row per native frame, label of the nearest 2 fps sample."""
    n = int(round((t[-1] + 0.5) * fps)); fr = np.arange(n); k = np.clip(np.round(fr / fps / 0.5).astype(int), 0, len(t) - 1)
    lab = np.array(C)[P.argmax(1)][k]; conf = P.max(1)[k]
    d = PR / name / v; d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(dict(video_id=v, frame=fr, timestamp_s=fr / fps, label=lab, confidence=conf.round(4), raw_label=lab,
                      raw_confidence=conf.round(4), shot_id=0)).to_csv(d / "predictions.csv", index=False)


def cmd_eval():
    res = {}
    for v in VAL_EVAL:
        d = np.load(FE / f"{v}.npz"); C = list(d["classes"]); t, F, P = d["t"], d["feat"], d["prob"]
        cuts = pd.read_csv(SH / f"{v}.csv").start_s.values[1:]; cf = cut_flags(t, cuts); G = gru_probs(F, cf)
        for name, Q in (("effb0_frame", P), ("effb0_vote", shot_vote(t, P, cuts)), ("effb0_gru", G), ("effb0_gru_vote", shot_vote(t, G, cuts))):
            write_preds(name, v, t, Q, C)
    for name in ("effb0_frame", "effb0_vote", "effb0_gru", "effb0_gru_vote"):
        subprocess.run([PY, "evaluate.py", "--config", "configs/cricket.yaml", "--videos", *VAL_EVAL, "--preds", str(PR / name),
                        "--name", f"hl_{name}"], cwd=A, check=True, capture_output=True)
        mj = json.load(open(A / f"reports/hl_{name}/metrics.json")); res[name] = dict(acc=round(mj["accuracy"], 4), macro_f1=round(mj["macro_f1"], 4))
    for b in ("v4_logreg_val", "temporal_bilstm", "temporal_tcn"):
        mj = json.load(open(A / f"reports/{b}/metrics.json")); res["clip_" + b] = dict(acc=round(mj["accuracy"], 4), macro_f1=round(mj["macro_f1"], 4))
    (H / "reports").mkdir(exist_ok=True); json.dump(res, open(H / "reports/temporal_views.json", "w"), indent=1)
    for k, r in res.items(): print(f"{k:24s} acc {r['acc']:.1%}  macro-F1 {r['macro_f1']:.3f}")


def cmd_match(fdir, shots_csv, out, mode):
    m, C = backbone(); t, F, P = embed_dir(m, fdir)
    cuts = pd.read_csv(shots_csv).start_s.values[1:]
    Q = {"frame": P, "vote": shot_vote(t, P, cuts)}.get(mode)
    if Q is None:
        G = gru_probs(F, cut_flags(t, cuts)); Q = shot_vote(t, G, cuts) if mode == "gru_vote" else G
    df = pd.DataFrame(Q, columns=C); df.insert(0, "t", t); df.insert(1, "label", np.array(C)[Q.argmax(1)]); df.insert(2, "conf", Q.max(1))
    df.to_csv(out, index=False, float_format="%.3f"); print(out, len(df), df.label.value_counts().to_dict())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("args", nargs="*")
    ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--mode", default="gru_vote"); a = ap.parse_args()
    if a.cmd == "feats": cmd_feats()
    elif a.cmd == "shots": cmd_shots()
    elif a.cmd == "train": cmd_train(a.epochs)
    elif a.cmd == "eval": cmd_eval()
    elif a.cmd == "match": cmd_match(*a.args, a.mode)
