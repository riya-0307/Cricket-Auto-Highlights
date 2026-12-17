"""Kaggle GPU job: does CricShot10 (public, licence: product use cleared 15 Dec 2026) improve the pose shot model?
  1. download CricShot10 (Hugging Face rokmr/cricket-shot, 3,500 clip files, 10 shots) -> RTMPose skeletons (GPU)
  2. GCN-TCN cross-validation on our 10 matches, run side by side on the 2 GPUs:
       GPU0: our data only            GPU1: our data + CricShot10
     test sets are always OUR matches only (fold A, fold B, leave-one-match-out)
Outputs: cricshot_pose.npz, logs/, report_public.json
"""
import os, sys, json, shutil, subprocess, tarfile, time
from pathlib import Path

IN, OUT = Path("/kaggle/input"), Path("/kaggle/working"); H = Path("/tmp/highlight"); LOG = OUT / "logs"


def find(name):
    for r, d, f in os.walk(IN):
        if name in f or name in d: return Path(r) / name


def run(cmd, gpu, log):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1")
    return subprocess.Popen(cmd, cwd=H, env=env, stdout=open(log, "w"), stderr=subprocess.STDOUT)


if __name__ == "__main__":
    import torch
    print("torch", torch.__version__, "cuda", torch.cuda.is_available(), flush=True)
    for i in range(torch.cuda.device_count()): print("CUDA device:", i, torch.cuda.get_device_name(i), flush=True)
    pip = lambda *a: subprocess.run([sys.executable, "-m", "pip", *a], check=False)
    pip("install", "-q", "rtmlib"); pip("uninstall", "-y", "-q", "onnxruntime")
    pip("install", "-q", "--force-reinstall", "--no-deps", "onnxruntime-gpu"); pip("install", "-q", "onnxruntime-gpu[cuda,cudnn]")
    tgz = find("highlight.tar.gz")
    if tgz and tgz.is_file(): H.mkdir(parents=True, exist_ok=True); tarfile.open(tgz).extractall(H)
    else: shutil.copytree(find("shot_labels.py").parent, H, dirs_exist_ok=True, ignore=shutil.ignore_patterns("feats_effb0.npz", "*.jsonl"))
    for f in ("shot_clips2.py", "shot_pose.py"): shutil.copy(find(f), H / f)
    src = find("kkrgt_shot_pose.npz").parent
    for f in Path(src).glob("*_shot_pose.npz"): shutil.copy(f, H / "work" / f.name.replace("_shot_pose.npz", "") / "shot_pose.npz")
    LOG.mkdir(exist_ok=True); t0 = time.time()

    # ---- 1. CricShot10
    from huggingface_hub import hf_hub_download
    tar = hf_hub_download("rokmr/cricket-shot", "cricketshot.tar.gz", repo_type="dataset", local_dir="/tmp/cs")
    root = Path("/tmp/cs/x"); root.mkdir(exist_ok=True); tarfile.open(tar).extractall(root)
    vids = [f for f in root.rglob("*") if f.suffix.lower() in (".avi", ".mp4", ".mov", ".mkv")]
    print("cricshot clips", len(vids), "folders", sorted({f.parent.name for f in vids}), f"{time.time() - t0:.0f}s", flush=True)
    ours = run([sys.executable, "shot_pose.py", "cv"], 1, LOG / "cv_ours.log")      # GPU1 is free while GPU0 extracts
    p = run([sys.executable, "shot_pose.py", "extract_public", str(root), str(OUT / "cricshot_pose.npz")], 0, LOG / "extract_public.log"); p.wait()
    print(open(LOG / "extract_public.log").read()[-2500:], flush=True)
    if not (OUT / "cricshot_pose.npz").exists(): print("PUBLIC EXTRACTION FAILED - stopping", flush=True); ours.kill(); sys.exit(1)

    # ---- 2. side-by-side cross-validation
    P = [ours, run([sys.executable, "shot_pose.py", "cv", str(OUT / "cricshot_pose.npz")], 0, LOG / "cv_public.log")]
    for p in P: p.wait()
    rep = {}
    for k in ("ours", "public"):
        txt = open(LOG / f"cv_{k}.log").read(); print(f"===== {k}\n" + txt[-5000:], flush=True)
        line = [l for l in txt.splitlines() if l.startswith("SUMMARY")]
        rep[k] = json.loads(line[-1][8:]) if line else {"error": txt[-2000:]}
    json.dump(rep, open(OUT / "report_public.json", "w"), indent=1)
    print("FINAL", json.dumps(rep), f"{time.time() - t0:.0f}s", flush=True)
    shutil.rmtree(H, ignore_errors=True); print("DONE", flush=True)
