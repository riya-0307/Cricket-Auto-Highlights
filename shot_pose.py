"""SHOT TYPE from the striker's SKELETON: RTMPose keypoints -> small GCN-TCN.  (batting shot only; pace/spin, length,
slower ball stay on shot_type.py)

  extract : per ball, 42 frames at 12 fps from 0.2 s before the delivery-shot start to 3.3 s after (run-up, release,
            shot). The striker is found as in shot_clips2.py (far-end person nearest the camera) and then followed frame to
            frame (person box closest to the last one). RTMPose-m (rtmlib, ONNX, COCO 17 keypoints) on that box.
            -> <work>/shot_pose.npz  kpts (N, 42, 17, 3) = x, y (pixels), score
  model   : keypoints centred on the hips, scaled by torso length; input per joint = x, y, score, dx, dy (motion).
            4 blocks of [graph conv over the skeleton  +  temporal conv (kernel 9)], then average pooling -> 8 shots.
            ~130 k weights. Augment: mirror (right <-> left-hander, shot name unchanged), small scale / shift, time jitter.

  python shot_pose.py extract <work> <video> [n]
  python shot_pose.py cv                                    # fold A, fold B and leave-one-match-out on the 10 matches
"""
import sys, os, json, time, subprocess, shutil
import numpy as np, pandas as pd, torch
from torch import nn
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

H = Path(__file__).resolve().parent
# SHOT_CLASSES=6: LOFT counted as DRIVE (same body action; the difference is where the ball goes) and MISS left out
CLASSES = os.environ.get("SHOT_CLASSES", "8")
SHOTS = ["DRIVE", "PULL", "CUT", "SWEEP", "FLICK", "LOFT", "DEFENCE", "MISS"] if CLASSES == "8" else \
        ["DRIVE", "PULL", "CUT", "SWEEP", "FLICK", "DEFENCE"]
MERGE = {} if CLASSES == "8" else {"LOFT": "DRIVE"}
label = lambda s: SHOTS.index(MERGE.get(s, s)) if MERGE.get(s, s) in SHOTS else -1
PRE, FPS, NF = 0.2, 12, 42
W0, H0 = 1920, 1080
# SHOT_POSE_MODEL=l: the larger RTMPose-l; its skeletons are saved as shot_pose_l.npz so both sets can live side by side
POSE_MODEL = os.environ.get("SHOT_POSE_MODEL", "m")
POSE_URL = "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/" + {
    "m": "rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.zip",
    "l": "rtmpose-l_simcc-body7_pt-body7_420e-256x192-4dba18fc_20230504.zip"}[POSE_MODEL]
POSE_NPZ = "shot_pose.npz" if POSE_MODEL == "m" else f"shot_pose_{POSE_MODEL}.npz"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
# COCO-17 skeleton (+ self loops in the adjacency)
EDGES = [(0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12),
         (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6)]
MIRROR = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]


# ------------------------------------------------------------------ extraction

def bounded_map(ex, fn, items, ahead):
    """like ex.map but decodes at most `ahead` items in advance (a full-HD ball is ~260 MB; unbounded map ran out of RAM)."""
    from collections import deque
    it, q = iter(items), deque()
    for x in it:
        q.append(ex.submit(fn, x))
        if len(q) >= ahead: break
    while q:
        f = q.popleft()
        for x in it:
            q.append(ex.submit(fn, x)); break
        yield f.result()

def decode(video, t):
    import shot_clips2 as C
    s0 = max(0.0, t - PRE)
    cmd = [str(C.FF), "-v", "error", "-ss", f"{max(0, s0 - 3):.3f}", "-i", str(video), "-ss", f"{min(3, s0):.3f}",
           "-t", f"{NF / FPS + 0.2:.2f}", "-vf", f"fps={FPS},scale={W0}:{H0}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    x = np.frombuffer(subprocess.run(cmd, capture_output=True).stdout, np.uint8).reshape(-1, H0, W0, 3)[:NF]
    if len(x) < NF: x = np.concatenate([x, np.zeros((NF - len(x), H0, W0, 3), np.uint8)])
    return x


def track(boxes, start):
    """follow the striker: in each frame the person box whose centre is nearest the previous one (max 8 % of width)."""
    out, cur = [], start
    for B in boxes:
        if len(B):
            c = (B[:, :2] + B[:, 2:]) / 2; p = (cur[:2] + cur[2:]) / 2; d = np.linalg.norm(c - p, axis=1)
            if d.min() < 0.08: cur = B[d.argmin()]
        out.append(cur.copy())
    return np.array(out)


def pose_clip(fr, det, pose, pick, det_frames):
    """frames (NF, H0, W0, 3) -> striker keypoints (NF, 17, 3) and boxes (NF, 4), or None when no striker is found."""
    boxes = []
    for j in range(0, NF, 14): boxes += det(fr[j:j + 14])                     # person boxes, every frame
    s = pick([boxes[k] for k in det_frames])
    if s is None: return None
    bx = track(boxes, s); K = np.zeros((NF, 17, 3), np.float32)
    for j in range(NF):
        if not fr[j].any(): continue                                          # padding frame
        kp, sc = pose(np.ascontiguousarray(fr[j][:, :, ::-1]), bboxes=[(bx[j] * [W0, H0, W0, H0]).tolist()])   # BGR
        K[j, :, :2] = kp[0]; K[j, :, 2] = sc[0]
    return K, bx


def extract(w, video, times, jobs=2, url=POSE_URL):
    import shot_clips2 as C
    from rtmlib import RTMPose
    det = C.detector()
    pose = RTMPose(url, model_input_size=(192, 256), backend="onnxruntime", device="cuda" if DEV == "cuda" else "cpu")
    n = len(times); K = np.zeros((n, NF, 17, 3), np.float32); BX = np.zeros((n, NF, 4), np.float32); found = np.zeros(n, bool)
    t0 = time.time()
    with ThreadPoolExecutor(jobs) as ex:
        for i, fr in enumerate(bounded_map(ex, lambda t: decode(video, t), times, jobs + 1)):
            r = pose_clip(fr, det, pose, C.striker, (4, 8, 12, 16))                # ~0.1 - 1.1 s: delivery view
            if r is None: continue
            found[i] = True; K[i], BX[i] = r
            if i % 25 == 0: print(f"{Path(w).name} {i}/{n} striker found {found[:i + 1].mean():.0%} {time.time() - t0:.0f}s", flush=True)
    return K, BX, found



# ------------------------------------------------------------------ public clips (CricShot10, research-only licence)
PUB_MAP = {"cover": "DRIVE", "straight": "DRIVE", "defense": "DEFENCE", "flick": "FLICK", "hook": "PULL", "pull": "PULL",
           "late_cut": "CUT", "square_cut": "CUT", "lofted": "LOFT", "sweep": "SWEEP"}


def decode_file(f):
    import shot_clips2 as C
    vf = f"fps={FPS},scale={W0}:{H0}:force_original_aspect_ratio=decrease,pad={W0}:{H0}:(ow-iw)/2:(oh-ih)/2"
    x = np.frombuffer(subprocess.run([str(C.FF), "-v", "error", "-i", str(f), "-vf", vf, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                                     capture_output=True).stdout, np.uint8).reshape(-1, H0, W0, 3)
    if len(x) >= NF: s0 = (len(x) - NF) // 2; return x[s0:s0 + NF]
    out = np.zeros((NF, H0, W0, 3), np.uint8); s0 = (NF - len(x)) // 2; out[s0:s0 + len(x)] = x; return out


def main_person(boxes_per_frame):
    """public clips are framed on the batter: the tallest person near the middle of the picture."""
    picks = []
    for B in boxes_per_frame:
        if not len(B): continue
        h = B[:, 3] - B[:, 1]; cx = (B[:, 0] + B[:, 2]) / 2; c = B[(cx > 0.25) & (cx < 0.75)]
        if len(c): picks.append(c[np.argmax(c[:, 3] - c[:, 1])])
    return np.median(np.array(picks), 0) if picks else None


def extract_public(root, out, jobs=2):
    import shot_clips2 as C
    from rtmlib import RTMPose
    files = sorted(f for f in Path(root).rglob("*") if f.suffix.lower() in (".avi", ".mp4", ".mov", ".mkv") and f.parent.name in PUB_MAP
                   and not f.name.startswith("._"))                        # macOS junk files in the archive
    det = C.detector(); pose = RTMPose(POSE_URL, model_input_size=(192, 256), backend="onnxruntime", device="cuda" if DEV == "cuda" else "cpu")
    n = len(files); K = np.zeros((n, NF, 17, 3), np.float32); found = np.zeros(n, bool); t0 = time.time()
    pick = lambda B: C.striker(B) if C.striker(B) is not None else main_person(B)   # broadcast view first, then close-up
    with ThreadPoolExecutor(jobs) as ex:
        for i, fr in enumerate(bounded_map(ex, decode_file, files, jobs + 1)):
            r = pose_clip(fr, det, pose, pick, (10, 16, 21, 26, 32))
            if r is not None: found[i] = True; K[i] = r[0]
            if i % 100 == 0: print(f"public {i}/{n} person found {found[:i + 1].mean():.0%} {time.time() - t0:.0f}s", flush=True)
    lab = np.array([PUB_MAP[f.parent.name] for f in files]); split = np.array([f.parent.parent.name for f in files])
    np.savez_compressed(out, kpts=K.astype(np.float16), found=found, shot=lab, split=split, fname=np.array([f.name for f in files]))
    print("saved", out, K.shape, "found", f"{found.mean():.0%}", dict(zip(*np.unique(lab, return_counts=True))), flush=True)


def load_public(npz, splits=None):
    d = np.load(npz, allow_pickle=False); ok = d["found"]
    if splits: ok = ok & np.isin(d["split"].astype(str), splits)
    y = np.array([label(s) for s in d["shot"]]); ok = ok & (y >= 0) & ~np.char.startswith(d["fname"].astype(str), "._")
    return torch.tensor(features(d["kpts"])[ok]), torch.tensor(y[ok])

# ------------------------------------------------------------------ model
def features(K):
    """(N,T,17,3) pixels -> (N,5,T,17): centred on the hips, scaled by torso length, + motion."""
    K = K.astype(np.float32)                                  # saved as float16: squares of pixel values overflow
    xy, sc = K[..., :2].copy(), K[..., 2:3]
    hip = (xy[:, :, 11] + xy[:, :, 12]) / 2; sh = (xy[:, :, 5] + xy[:, :, 6]) / 2
    torso = np.linalg.norm(sh - hip, axis=-1); scale = np.median(np.where(torso > 1, torso, np.nan), axis=1)
    scale = np.nan_to_num(scale, nan=100.0)[:, None, None, None]
    xy = (xy - hip[:, :, None]) / scale; xy[sc[..., 0] < 0.2] = 0
    mo = np.diff(xy, axis=1, prepend=xy[:, :1])
    return np.concatenate([xy, sc, mo], -1).transpose(0, 3, 1, 2).astype(np.float32)


def adjacency():
    A = np.eye(17)
    for a, b in EDGES: A[a, b] = A[b, a] = 1
    d = A.sum(1) ** -0.5; return torch.tensor(d[:, None] * A * d[None], dtype=torch.float32)


class Block(nn.Module):
    def __init__(self, ci, co, A, stride=1):
        super().__init__()
        self.register_buffer("A", A); self.B = nn.Parameter(torch.zeros_like(A))         # learnable extra links
        self.g = nn.Conv2d(ci, co, 1); self.t = nn.Sequential(nn.BatchNorm2d(co), nn.ReLU(), nn.Conv2d(co, co, (9, 1), (stride, 1), (4, 0)),
                                                              nn.BatchNorm2d(co), nn.Dropout(0.2))
        self.res = nn.Identity() if ci == co and stride == 1 else nn.Sequential(nn.Conv2d(ci, co, 1, (stride, 1)), nn.BatchNorm2d(co))
    def forward(self, x):                                     # x (N, C, T, V)
        y = torch.einsum("nctv,vw->nctw", self.g(x), self.A + self.B)
        return torch.relu(self.t(y) + self.res(x))


class GcnTcn(nn.Module):
    def __init__(self, c_in=5, n_cls=len(SHOTS)):
        super().__init__(); A = adjacency()
        self.bn = nn.BatchNorm1d(c_in * 17)
        self.blocks = nn.Sequential(Block(c_in, 48, A), Block(48, 48, A), Block(48, 96, A, 2), Block(96, 96, A))
        self.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(96, n_cls))
    def forward(self, x):
        n, c, t, v = x.shape
        x = self.bn(x.permute(0, 1, 3, 2).reshape(n, c * v, t)).reshape(n, c, v, t).permute(0, 1, 3, 2)
        return self.fc(self.blocks(x).mean((2, 3)))


def augment(x):
    x = x.clone(); n = len(x)
    m = torch.rand(n) < 0.5                                   # mirror: right-hander <-> left-hander
    x[m] = x[m][..., MIRROR]; x[m, 0] *= -1; x[m, 3] *= -1
    s = (0.9 + 0.2 * torch.rand(n, 1, 1, 1)); x[:, [0, 1, 3, 4]] *= s
    x[:, [0, 1]] += 0.05 * torch.randn(n, 2, 1, 1)
    return torch.roll(x, int(np.random.randint(-3, 4)), 2)


def load(works):
    X, Y, M = [], [], []
    for w in map(Path, works):
        d = np.load(w / POSE_NPZ); B = pd.read_csv(w / "shot_balls.csv", keep_default_na=False)
        y = np.array([label(s) for s in B["shot"].astype(str)])
        ok = d["found"] & (y >= 0)
        X.append(features(d["kpts"])[ok]); Y.append(y[ok]); M += [w.name] * int(ok.sum())
    return torch.tensor(np.concatenate(X)), torch.tensor(np.concatenate(Y)), np.array(M)


def train(works, epochs=80, seed=0, public=None):
    torch.manual_seed(seed); np.random.seed(seed)
    X, Y, _ = load(works)
    if public is not None:
        Xp, Yp = public; X, Y = torch.cat([X, Xp]), torch.cat([Y, Yp])
    m = GcnTcn().to(DEV)
    cnt = np.bincount(Y.numpy(), minlength=len(SHOTS)); w = (cnt.sum() / np.maximum(cnt, 1)) ** 0.5
    crit = nn.CrossEntropyLoss(weight=torch.tensor(w / w.mean(), dtype=torch.float32, device=DEV), label_smoothing=0.1)
    opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=0.01)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for ep in range(epochs):
        m.train(); perm = torch.randperm(len(X))
        for i in range(0, len(X), 32):
            b = perm[i:i + 32]
            if len(b) < 2: continue
            l = crit(m(augment(X[b]).to(DEV)), Y[b].to(DEV)); opt.zero_grad(); l.backward(); opt.step()
        sch.step()
    return m


@torch.no_grad()
def evaluate(m, works, show=False):
    X, Y, _ = load(works); return scores(m, X, Y, show)


@torch.no_grad()
def scores(m, X, Y, show=False):
    m.eval(); yp = m(X.to(DEV)).argmax(1).cpu().numpy(); y = Y.numpy()
    f1 = []
    for c in range(len(SHOTS)):
        if (y == c).any():
            tp = ((yp == c) & (y == c)).sum(); f1.append(2 * tp / max(2 * tp + ((yp == c) & (y != c)).sum() + ((yp != c) & (y == c)).sum(), 1))
    r = dict(n=len(y), acc=round(float((yp == y).mean()), 3), majority_baseline=round(float(np.bincount(y).max() / len(y)), 3),
             macro_f1=round(float(np.mean(f1)), 3))
    if show: print(pd.crosstab(pd.Series([SHOTS[c] for c in y], name="truth"), pd.Series([SHOTS[c] for c in yp], name="pred")).to_string())
    return r


# ------------------------------------------------------------------ shipping model (pipeline)
MODEL = os.environ.get("SHOT_POSE_FILE", "models/shot_pose.pt")


def predict(w, video, times=None):
    """batting shot per ball with the shipping model -> DataFrame t_deliv, shot, p_shot ('' when no striker was found).
    Ball starts default to the Mode 2 delivery model (same as shot_type.py)."""
    k = torch.load(H / MODEL, weights_only=False, map_location="cpu")
    m = GcnTcn(n_cls=len(k["shots"])); m.load_state_dict(k["state"]); m.eval()
    if times is None:
        import mode2 as M2; times = M2.segment(Path(w)).t_deliv.values
    K, _, found = extract(w, video, times, url=k["pose_url"])
    with torch.no_grad(): P = m(torch.tensor(features(K))).softmax(-1).numpy()
    O = pd.DataFrame({"t_deliv": times, "shot": [k["shots"][i] for i in P.argmax(1)], "p_shot": P.max(1).round(3)})
    O.loc[~found, ["shot", "p_shot"]] = ["", np.nan]
    return O


ALL = ["kkrgt", "rcbmi", "m52_gt_srh", "m53_csk_lsg", "m55_pbks_dc", "m58_pbks_mi", "m59_lsg_csk", "m63_csk_srh", "t56_gt_srh", "t57_kkr_rcb"]
FOLDS = {"A": ["kkrgt", "m55_pbks_dc"], "B": ["t56_gt_srh", "t57_kkr_rcb"]}

if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "extract":
        w, video = Path(sys.argv[2]), sys.argv[3]
        T = pd.read_csv(w / "shot_balls.csv").t_deliv.values
        if len(sys.argv) > 4: T = T[: int(sys.argv[4])]
        K, BX, found = extract(w, video, T)
        np.savez_compressed(w / POSE_NPZ, kpts=K.astype(np.float16), boxes=BX, found=found, t=T, pre=PRE, fps=FPS)
        print("saved", w / POSE_NPZ, K.shape, "striker found", f"{found.mean():.0%}")
    elif cmd == "extract_public":                      # python shot_pose.py extract_public <cricshot_root> <out.npz>
        extract_public(sys.argv[2], sys.argv[3])
    elif cmd == "cv":                                  # python shot_pose.py cv [public.npz]
        pub = load_public(sys.argv[2]) if len(sys.argv) > 2 else None
        if pub is not None: print("public clips used:", len(pub[1]), flush=True)
        wd = lambda L: [str(H / "work" / x) for x in L]; rep = {}
        for f, va in FOLDS.items():
            R = [evaluate(train(wd([x for x in ALL if x not in va]), seed=s, public=pub), wd(va), show=(s == 0)) for s in range(3)]
            rep[f] = {k: round(float(np.mean([r[k] for r in R])), 3) for k in ("acc", "majority_baseline", "macro_f1")}
            print("fold", f, rep[f], flush=True)
        L = [evaluate(train(wd([x for x in ALL if x != v]), public=pub), wd([v])) for v in ALL]
        rep["lomo"] = {k: round(float(np.mean([r[k] for r in L])), 3) for k in ("acc", "majority_baseline", "macro_f1")}
        print("SUMMARY", json.dumps(rep))
    elif cmd == "predict":                             # python shot_pose.py predict <work> <video> [n]  -> <work>/shot_pose_pred.csv
        w = Path(sys.argv[2]); T = None
        if len(sys.argv) > 4:
            import mode2 as M2; T = M2.segment(w).t_deliv.values[: int(sys.argv[4])]
        O = predict(w, sys.argv[3], T); O.to_csv(w / "shot_pose_pred.csv", index=False)
        print("wrote", w / "shot_pose_pred.csv", len(O), "balls", O.shot.value_counts().to_dict())
    elif cmd == "final":                               # python shot_pose.py final <public.npz> <out.pt>
        # shipping model: all 10 matches + CricShot10 train/val; CricShot10's own test split (never trained on) as a check
        tr, te = load_public(sys.argv[2], ("train", "val")), load_public(sys.argv[2], ("test",))
        m = train([str(H / "work" / x) for x in ALL], public=tr)
        r = scores(m, *te, show=True); print("CRICSHOT10 TEST", json.dumps(r), flush=True)
        torch.save(dict(state=m.cpu().state_dict(), shots=SHOTS, merge=MERGE, pose_model=POSE_MODEL, pose_url=POSE_URL,
                        pre=PRE, fps=FPS, nf=NF, cricshot10_test=r), sys.argv[3])
        print("saved", sys.argv[3], flush=True)
