"""Kaggle GPU job, two parts:
  1. smoke test of the pipeline's new batting-shot path: shot_pose.predict on 20 balls of one match (wiring check only:
     this match was in the model's training set)
  2. train shot_type.py (v1, DINOv2 + BiGRU) on all 10 matches for pace/spin, length and slower ball;
     fold A and fold B held out first as a check
Outputs (/kaggle/working): smoke.log, v1.log, shot_heads.pt"""
import os, sys, shutil, subprocess, tarfile
from pathlib import Path
IN, OUT, H = Path("/kaggle/input"), Path("/kaggle/working"), Path("/tmp/highlight")
ALL = ["kkrgt", "rcbmi", "m52_gt_srh", "m53_csk_lsg", "m55_pbks_dc", "m58_pbks_mi", "m59_lsg_csk", "m63_csk_srh", "t56_gt_srh", "t57_kkr_rcb"]
FOLDS = {"A": ["kkrgt", "m55_pbks_dc"], "B": ["t56_gt_srh", "t57_kkr_rcb"]}
def find(name):
    for r, d, f in os.walk(IN):
        if name in f or name in d: return Path(r) / name
if __name__ == "__main__":
    import torch
    for i in range(torch.cuda.device_count()): print("CUDA device:", i, torch.cuda.get_device_name(i), flush=True)
    pip = lambda *a: subprocess.run([sys.executable, "-m", "pip", *a], check=False)
    pip("install", "-q", "rtmlib"); pip("uninstall", "-y", "-q", "onnxruntime")
    pip("install", "-q", "--force-reinstall", "--no-deps", "onnxruntime-gpu"); pip("install", "-q", "onnxruntime-gpu[cuda,cudnn]")
    tgz = find("highlight.tar.gz")                       # Kaggle usually unpacks it into a folder
    if tgz and tgz.is_file(): H.mkdir(parents=True, exist_ok=True); tarfile.open(tgz).extractall(H)
    else: shutil.copytree(find("shot_labels.py").parent, H, dirs_exist_ok=True, ignore=shutil.ignore_patterns("feats_effb0.npz", "*.jsonl"))
    for f in ("shot_clips2.py", "shot_pose.py", "shot_type.py"): shutil.copy(find(f), H / f)
    (H / "models").mkdir(exist_ok=True); shutil.copy(find("shot_pose.pt"), H / "models" / "shot_pose.pt")
    code = ("import onnxruntime as ort\ntry: ort.preload_dlls()\nexcept Exception: pass\n"
            "import pandas as pd, numpy as np, time, shot_pose as P\nfrom pathlib import Path\n"
            "w = Path('work/m58_pbks_mi'); B = pd.read_csv(w / 'shot_balls.csv', keep_default_na=False).head(20)\n"
            f"t0 = time.time(); O = P.predict(w, {str(find('m58_pbks_mi.ts'))!r}, B.t_deliv.values)\n"
            "O['truth'] = B['shot'].astype(str).replace({'LOFT': 'DRIVE'}).values\n"
            "print(O.to_string()); ok = O.truth.isin(P.SHOTS[:5] + ['DEFENCE']) & (O.shot != '')\n"
            "print('SMOKE', len(O), 'balls', f'{time.time() - t0:.0f}s', 'labelled', int(ok.sum()), 'agree', int((O.shot == O.truth)[ok].sum()), flush=True)\n")
    r = subprocess.run([sys.executable, "-c", code], cwd=H, capture_output=True, text=True, env=dict(os.environ, PYTHONUNBUFFERED="1"))
    open(OUT / "smoke.log", "w").write(r.stdout + r.stderr); print(r.stdout[-5000:], r.stderr[-3000:], flush=True)
    shutil.copy(find("shot_type.py"), H / "shot_type.py")
    for f in find("kkrgt_shot_feats.npz").parent.glob("*_shot_feats.npz"):
        shutil.copy(f, H / "work" / f.name.replace("_shot_feats.npz", "") / "shot_feats.npz")
    log = open(OUT / "v1.log", "w")
    def run(args, model):
        r = subprocess.run([sys.executable, "shot_type.py", *args], cwd=H, capture_output=True, text=True,
                           env=dict(os.environ, SHOT_MODEL=model, PYTHONUNBUFFERED="1"))
        log.write(r.stdout + r.stderr); log.flush(); print(r.stdout[-3000:], r.stderr[-2000:], flush=True); return r.stdout
    for f, te in FOLDS.items():
        run(["train"] + [f"work/{w}" for w in ALL if w not in te], f"/tmp/fold{f}.pt")
        out = run(["eval"] + [f"work/{w}" for w in te], f"/tmp/fold{f}.pt")
        print("FOLD", f, [l for l in out.splitlines() if l.startswith("SUMMARY")], flush=True)
    run(["train"] + [f"work/{w}" for w in ALL], str(OUT / "shot_heads.pt"))
    print("DONE", (OUT / "shot_heads.pt").exists(), flush=True)
