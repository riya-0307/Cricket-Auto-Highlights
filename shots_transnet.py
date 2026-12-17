"""SHOT AGENT: TransNetV2 cut probabilities on the 48x27 rgb24 stream (native fps).
CPU only (conv3d is not implemented on Apple MPS). Runs in N parallel parts.
usage: python shots_transnet.py <raw.rgb> <fps> <shots.csv> [--parts 4] [--threads 2]"""
import sys, argparse, subprocess, numpy as np, pandas as pd, time, os
ap = argparse.ArgumentParser(); ap.add_argument("raw"); ap.add_argument("fps", type=float); ap.add_argument("out")
ap.add_argument("--parts", type=int, default=4); ap.add_argument("--threads", type=int, default=2); ap.add_argument("--part", type=int, default=-1)
a = ap.parse_args()
v = np.memmap(a.raw, dtype=np.uint8, mode="r").reshape(-1, 27, 48, 3); n = len(v)
if a.part >= 0:                                   # worker: one slice, with 100 frames of context each side
    import torch
    from transnetv2_pytorch import TransNetV2
    torch.set_num_threads(a.threads)
    m = TransNetV2(device="cpu"); m.eval()
    lo, hi = n * a.part // a.parts, n * (a.part + 1) // a.parts
    pred = np.zeros(hi - lo, np.float32); CH, OV = 20000, 100; t0 = time.time()
    for s in range(lo, hi, CH):
        e = min(hi, s + CH); x0, x1 = max(0, s - OV), min(n, e + OV)
        with torch.no_grad():
            p, _ = m.predict_frames(torch.from_numpy(np.array(v[x0:x1])), quiet=True)
        pred[s - lo:e - lo] = p.numpy()[s - x0:s - x0 + e - s]
        print(f"part {a.part}: {e-lo}/{hi-lo} {time.time()-t0:.0f}s", flush=True)
    np.save(f"{a.out}.part{a.part}.npy", pred); sys.exit(0)
print("frames", n, "=", round(n / a.fps / 3600, 2), "h", flush=True)
procs = [subprocess.Popen([sys.executable, __file__, a.raw, str(a.fps), a.out, "--parts", str(a.parts), "--threads", str(a.threads), "--part", str(i)]) for i in range(a.parts)]
assert all(p.wait() == 0 for p in procs)
pred = np.concatenate([np.load(f"{a.out}.part{i}.npy") for i in range(a.parts)])
np.save(a.out.replace(".csv", ".npy"), pred)
for i in range(a.parts): os.remove(f"{a.out}.part{i}.npy")
pk = (pred > 0.5) & (pred >= np.roll(pred, 1)) & (pred >= np.roll(pred, -1))
cuts = np.where(pk)[0]; cuts = [c for i, c in enumerate(cuts) if i == 0 or c - cuts[i - 1] > 5]
b = [0] + [int(c) + 1 for c in cuts] + [n]
sh = pd.DataFrame({"start_frame": b[:-1], "end_frame": b[1:]}); sh = sh[sh.end_frame > sh.start_frame]
sh["start_s"] = sh.start_frame / a.fps; sh["end_s"] = sh.end_frame / a.fps
sh.to_csv(a.out, index_label="shot_id"); print("shots", len(sh), "=", round(len(sh) / (n / a.fps / 3600)), "per hour")
