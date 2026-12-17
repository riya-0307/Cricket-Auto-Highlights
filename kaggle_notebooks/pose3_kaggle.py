"""Kaggle GPU job: can the pose shot model get more accurate?  (CricShot10: product use cleared 15 Dec 2026)
  A. tidier classes: 6 shots (LOFT counted as DRIVE, MISS left out) vs the usual 8
  B. bigger pose reader: RTMPose-l vs RTMPose-m (re-extract our 10 matches + CricShot10 with -l)
All runs train on our matches + CricShot10 and test only on OUR held-out matches (fold A, fold B, leave-one-match-out).
  0. setup + smoke test (RTMPose-l on 12 balls)
  1. GPU0: 5 matches then CricShot10 with RTMPose-l | GPU1: 5 matches with RTMPose-l, and meanwhile CV  m/6-class
  2. CV  l/8-class (GPU0)  and  l/6-class (GPU1)
Outputs (/kaggle/working): poses_l/, cricshot_pose_l.npz, logs/, report_pose3.json
"""
import os, sys, json, shutil, subprocess, time, tarfile
from pathlib import Path

IN, OUT = Path("/kaggle/input"), Path("/kaggle/working")
H = Path("/tmp/highlight"); LOG = OUT / "logs"
VID = {"kkrgt": "m60_kkr_gt.ts", "rcbmi": "m54_mi_rcb.ts", "m52_gt_srh": "m52_gt_srh.ts", "m53_csk_lsg": "m53_csk_lsg.ts",
       "m55_pbks_dc": "m55_pbks_dc.ts", "m58_pbks_mi": "m58_pbks_mi.ts", "m59_lsg_csk": "m59_lsg_csk.ts",
       "m63_csk_srh": "m63_csk_srh.ts", "t56_gt_srh": "m56_gt_srh.ts", "t57_kkr_rcb": "m57_kkr_rcb.ts"}
# known from the previous run (RTMPose-m, 8 classes, + CricShot10), kept for the comparison table
M8 = {"A": {"acc": 0.484, "majority_baseline": 0.262, "macro_f1": 0.446}, "B": {"acc": 0.494, "majority_baseline": 0.263, "macro_f1": 0.449},
      "lomo": {"acc": 0.481, "majority_baseline": 0.267, "macro_f1": 0.44}}


def find(name):
    for r, d, f in os.walk(IN):
        if name in f or name in d: return Path(r) / name


PRE_ORT = ("import onnxruntime as ort\n"
           "try: ort.preload_dlls()\n"
           "except Exception as e: print('preload_dlls:', e)\n"
           "print('onnxruntime', ort.__version__, ort.get_available_providers(), flush=True)\n")


def worker_code(pairs, n=None, cricshot=None):
    c = (PRE_ORT + "import numpy as np, pandas as pd, shot_pose as P, shutil\nfrom pathlib import Path\n"
         f"for w, v in {pairs}:\n"
         "    T = pd.read_csv(f'work/{w}/shot_balls.csv').t_deliv.values" + (f"[:{n}]" if n else "") + "\n"
         "    K, BX, found = P.extract(Path(w), v, T)\n"
         "    f = f'work/{w}/' + P.POSE_NPZ\n"
         "    np.savez_compressed(f, kpts=K.astype(np.float16), boxes=BX, found=found, t=T, pre=P.PRE, fps=P.FPS)\n"
         + ("" if n else f"    shutil.copy(f, '{OUT}/poses_l/' + w + '_' + P.POSE_NPZ)\n") +
         "    ok = K[found][..., 2]\n"
         "    print('POSE', w, K.shape, 'striker found', round(float(found.mean()), 3), 'mean kpt score', round(float(ok.mean()) if ok.size else 0, 3), flush=True)\n")
    if cricshot: c += f"P.extract_public({cricshot!r}, '{OUT}/cricshot_pose_l.npz')\n"
    return c


def run(code, gpu, log, env_extra, wait=True):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1", **env_extra)
    cmd = code if isinstance(code, list) else [sys.executable, "-c", code]
    p = subprocess.Popen(cmd, cwd=H, env=env, stdout=open(log, "w"), stderr=subprocess.STDOUT)
    if wait: p.wait()
    return p


def summary(log):
    txt = open(log).read(); line = [l for l in txt.splitlines() if l.startswith("SUMMARY")]
    print(f"===== {log.name}\n" + txt[-4000:], flush=True)
    return json.loads(line[-1][8:]) if line else {"error": txt[-2000:]}


if __name__ == "__main__":
    import torch
    print("torch", torch.__version__, "cuda", torch.cuda.is_available(), flush=True)
    for i in range(torch.cuda.device_count()): print("CUDA device:", i, torch.cuda.get_device_name(i), flush=True)
    if not torch.cuda.is_available(): print("WARNING: NO GPU", flush=True)
    pip = lambda *a: subprocess.run([sys.executable, "-m", "pip", *a], check=False)
    pip("install", "-q", "rtmlib"); pip("uninstall", "-y", "-q", "onnxruntime")
    pip("install", "-q", "--force-reinstall", "--no-deps", "onnxruntime-gpu"); pip("install", "-q", "onnxruntime-gpu[cuda,cudnn]")
    tgz = find("highlight.tar.gz")
    if tgz and tgz.is_file(): H.mkdir(parents=True, exist_ok=True); tarfile.open(tgz).extractall(H)
    else: shutil.copytree(find("shot_labels.py").parent, H, dirs_exist_ok=True, ignore=shutil.ignore_patterns("feats_effb0.npz", "*.jsonl"))
    for f in ("shot_clips2.py", "shot_pose.py"): shutil.copy(find(f), H / f)
    for f in find("kkrgt_shot_pose.npz").parent.glob("*_shot_pose.npz"):               # saved RTMPose-m skeletons
        shutil.copy(f, H / "work" / f.name.replace("_shot_pose.npz", "") / "shot_pose.npz")
    pub_m = find("cricshot_pose.npz"); assert pub_m, "missing cricshot_pose.npz"
    for w, v in VID.items(): assert find(v), f"missing video {v}"
    LOG.mkdir(exist_ok=True); (OUT / "poses_l").mkdir(exist_ok=True); t0 = time.time()
    L = {"SHOT_POSE_MODEL": "l"}

    # ---- 0. smoke test: RTMPose-l on 12 balls (fails fast)
    run(worker_code([("m58_pbks_mi", str(find(VID["m58_pbks_mi"])))], n=12), 0, LOG / "smoke.log", L)
    s = open(LOG / "smoke.log").read(); print("SMOKE\n" + s[-3000:], flush=True)
    if "POSE m58_pbks_mi" not in s: print("SMOKE TEST FAILED - stopping", flush=True); sys.exit(1)
    print(f"smoke ok {time.time() - t0:.0f}s", flush=True)

    # ---- 1. RTMPose-l skeletons; CV m/6-class alongside on GPU1 (small model, shares the GPU)
    from huggingface_hub import hf_hub_download
    tar = hf_hub_download("rokmr/cricket-shot", "cricketshot.tar.gz", repo_type="dataset", local_dir="/tmp/cs")
    root = Path("/tmp/cs/x"); root.mkdir(exist_ok=True); tarfile.open(tar).extractall(root)
    ws = list(VID)
    P = [run(worker_code([(w, str(find(VID[w]))) for w in ws[0::2]], cricshot=str(root)), 0, LOG / "pose_gpu0.log", L, wait=False),
         run(worker_code([(w, str(find(VID[w]))) for w in ws[1::2]]), 1, LOG / "pose_gpu1.log", L, wait=False),
         run([sys.executable, "shot_pose.py", "cv", str(pub_m)], 1, LOG / "cv_m6.log", {"SHOT_CLASSES": "6"}, wait=False)]
    for p in P: p.wait()
    for g in range(2): print(open(LOG / f"pose_gpu{g}.log").read()[-2500:], flush=True)
    missing = [w for w in VID if not (H / "work" / w / "shot_pose_l.npz").exists()]
    rep = {"m8": M8, "m6": summary(LOG / "cv_m6.log")}
    if missing or not (OUT / "cricshot_pose_l.npz").exists():
        print("RTMPose-l MISSING for", missing, "- reporting the class test only", flush=True)
    else:
        print(f"RTMPose-l skeletons done {time.time() - t0:.0f}s", flush=True)
        # ---- 2. CV with RTMPose-l skeletons, 8 and 6 classes side by side
        pub_l = str(OUT / "cricshot_pose_l.npz")
        P = [run([sys.executable, "shot_pose.py", "cv", pub_l], 0, LOG / "cv_l8.log", dict(L, SHOT_CLASSES="8"), wait=False),
             run([sys.executable, "shot_pose.py", "cv", pub_l], 1, LOG / "cv_l6.log", dict(L, SHOT_CLASSES="6"), wait=False)]
        for p in P: p.wait()
        rep["l8"], rep["l6"] = summary(LOG / "cv_l8.log"), summary(LOG / "cv_l6.log")
    json.dump(rep, open(OUT / "report_pose3.json", "w"), indent=1)
    print("FINAL", json.dumps(rep), f"{time.time() - t0:.0f}s", flush=True)
    print("DONE", flush=True)
