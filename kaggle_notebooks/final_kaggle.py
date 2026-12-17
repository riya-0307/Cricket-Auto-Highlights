"""Kaggle GPU job: train the SHIPPING shot model (RTMPose-l skeletons -> GCN-TCN, 6 classes: LOFT counted as DRIVE, no MISS)
on all 10 matches + CricShot10 train/val, check it on CricShot10's own test split, save it.
Outputs (/kaggle/working): shot_pose_6cls_l.pt, final.log"""
import os, sys, shutil, subprocess, tarfile
from pathlib import Path
IN, OUT, H = Path("/kaggle/input"), Path("/kaggle/working"), Path("/tmp/highlight")

def find(name):
    for r, d, f in os.walk(IN):
        if name in f or name in d: return Path(r) / name

if __name__ == "__main__":
    import torch
    for i in range(torch.cuda.device_count()): print("CUDA device:", i, torch.cuda.get_device_name(i), flush=True)
    tgz = find("highlight.tar.gz")
    if tgz and tgz.is_file(): H.mkdir(parents=True, exist_ok=True); tarfile.open(tgz).extractall(H)
    else: shutil.copytree(find("shot_labels.py").parent, H, dirs_exist_ok=True, ignore=shutil.ignore_patterns("feats_effb0.npz", "*.jsonl"))
    for f in ("shot_clips2.py", "shot_pose.py"): shutil.copy(find(f), H / f)
    for f in find("kkrgt_shot_pose_l.npz").parent.glob("*_shot_pose_l.npz"):
        shutil.copy(f, H / "work" / f.name.replace("_shot_pose_l.npz", "") / "shot_pose_l.npz")
    env = dict(os.environ, SHOT_CLASSES="6", SHOT_POSE_MODEL="l", PYTHONUNBUFFERED="1")
    r = subprocess.run([sys.executable, "shot_pose.py", "final", str(find("cricshot_pose_l.npz")), str(OUT / "shot_pose_6cls_l.pt")],
                       cwd=H, env=env, capture_output=True, text=True)
    open(OUT / "final.log", "w").write(r.stdout + r.stderr); print(r.stdout[-4000:], r.stderr[-3000:], flush=True)
    print("DONE", flush=True)
