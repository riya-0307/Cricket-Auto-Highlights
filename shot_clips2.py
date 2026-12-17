"""SHOT-TYPE v2 clips: two raw-pixel clips per ball for an end-to-end video model (shot_video.py).
  batter : a square crop around the STRIKER, cut from the full 1080p frame (high resolution), 32 frames x 192 px
  wide   : the pitch column (bowler, ball, batter end), 32 frames x 160 px - for length / pace-spin / slower ball
Window: 32 frames at 6 fps from 0.3 s before the delivery-shot start to 5 s after (release, shot, first follow).

Finding the striker (camera behind the bowler, the standard delivery view):
  people at the far end have their feet in the upper 55 % of the frame and stand in the middle column; the striker is
  the closest of them to the camera (lowest feet) - the keeper and slips stand behind (higher in the picture).
  Bowler, umpire and non-striker are near the camera (feet at 65-90 %) and are ignored.
  Detector: torchvision Faster R-CNN MobileNetV3 (COCO person), on 3 frames early in the delivery; median box.
  No striker found -> the match's median striker box is used.

  python shot_clips2.py <work> <video> [n]         # -> <work>/shot_clips2.npz (+ <work>/batter_sheet.jpg to check)
"""
import sys, os, shutil, subprocess, time
import numpy as np, pandas as pd, torch
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

H = Path(__file__).resolve().parent
FF = next((H.parent / ".venv/lib").glob("python*/site-packages/imageio_ffmpeg/binaries/ffmpeg-*"), None) or shutil.which("ffmpeg")
if FF is None:
    import imageio_ffmpeg; FF = imageio_ffmpeg.get_ffmpeg_exe()
PRE, FPS, NF, S = 0.3, 6, 32, 160
SB = 192                                              # batter crop size (striker ~100 px tall)
W0, H0 = 1920, 1080
DET_IDX = (3, 6, 9)                                   # frames used to find the striker (~0.2, 0.7, 1.2 s after start)
WIDE = (0.33, 0.04, 0.34, 0.84)                       # x, y, w, h of the pitch column (fractions of the frame)
DEV = "cuda" if torch.cuda.is_available() else "cpu"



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
    s0 = max(0.0, t - PRE)
    cmd = [str(FF), "-v", "error", "-ss", f"{max(0, s0 - 3):.3f}", "-i", str(video), "-ss", f"{min(3, s0):.3f}",
           "-t", f"{NF / FPS + 0.2:.2f}", "-vf", f"fps={FPS},scale={W0}:{H0}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.run(cmd, capture_output=True).stdout
    x = np.frombuffer(raw, np.uint8).reshape(-1, H0, W0, 3)[:NF]
    if len(x) < NF: x = np.concatenate([x, np.zeros((NF - len(x), H0, W0, 3), np.uint8)])
    return x


def detector():
    import torchvision
    from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn, FasterRCNN_MobileNet_V3_Large_FPN_Weights
    m = fasterrcnn_mobilenet_v3_large_fpn(weights=FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT, box_score_thresh=0.4).eval().to(DEV)
    def run(frames):                                   # frames (k, H, W, 3) uint8 -> list of person boxes (x0,y0,x1,y1) normalised
        with torch.no_grad():
            z = torch.from_numpy(np.ascontiguousarray(frames)).to(DEV).permute(0, 3, 1, 2).float() / 255
            out = m(list(z))
        return [o["boxes"][o["labels"] == 1].cpu().numpy() / [W0, H0, W0, H0] for o in out]
    return run


def striker(boxes_per_frame):
    picks = []
    for B in boxes_per_frame:
        if not len(B): continue
        h = B[:, 3] - B[:, 1]; cx = (B[:, 0] + B[:, 2]) / 2
        c = B[(h > 0.08) & (h < 0.3) & (cx > 0.38) & (cx < 0.62) & (B[:, 3] < 0.55)]   # far end only
        if len(c): picks.append(c[np.argmax(c[:, 3])])
    return np.median(np.array(picks), 0) if picks else None


def crop_resize(frames, x0, y0, x1, y1, out_hw):
    import torch.nn.functional as F
    X0, Y0, X1, Y1 = int(x0 * W0), int(y0 * H0), int(x1 * W0), int(y1 * H0)
    pad = max(0, -X0, -Y0, X1 - W0, Y1 - H0)
    f = frames
    if pad: f = np.pad(frames, ((0, 0), (pad, pad), (pad, pad), (0, 0))); X0 += pad; X1 += pad; Y0 += pad; Y1 += pad
    z = torch.from_numpy(np.ascontiguousarray(f[:, Y0:Y1, X0:X1])).permute(0, 3, 1, 2).float()
    z = F.interpolate(z, size=out_hw, mode="bilinear", antialias=True, align_corners=False)
    return z.round().clamp(0, 255).byte().permute(0, 2, 3, 1).numpy()


def batter_box(b):
    """square around the striker, 1.8x his height (bat swing, front foot), centred a little above his middle."""
    cx, cy, h = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b[3] - b[1]
    side = 1.8 * h * H0                                   # pixels
    x0 = cx - side / 2 / W0; y0 = cy - 0.1 * h - side / 2 / H0
    return x0, y0, x0 + side / W0, y0 + side / H0


def run(w, video, times, jobs=4):
    det = detector(); n = len(times)
    B = np.zeros((n, NF, SB, SB, 3), np.uint8); Wd = np.zeros((n, NF, S, S, 3), np.uint8)
    found = np.zeros(n, bool); boxes = np.zeros((n, 4), np.float32); t0 = time.time()
    x, y, ww, hh = WIDE
    with ThreadPoolExecutor(jobs) as ex:
        for i, fr in enumerate(bounded_map(ex, lambda t: decode(video, t), times, jobs + 1)):
            b = striker(det(fr[list(DET_IDX)]))
            Wd[i] = crop_resize(fr, x, y, x + ww, y + hh, (S, S))
            if b is not None: found[i] = True; boxes[i] = b; B[i] = crop_resize(fr, *batter_box(b), (SB, SB))
            if i % 50 == 0: print(f"{w.name} {i}/{n} striker found {found[:i + 1].mean():.0%} {time.time() - t0:.0f}s", flush=True)
    if found.any() and not found.all():                    # misses: re-decode, use the match's median striker box
        med = np.median(boxes[found], 0)
        for i in np.where(~found)[0]: B[i] = crop_resize(decode(video, times[i]), *batter_box(med), (SB, SB))
    return B, Wd, found, boxes


def sheet(B, Wd, path, k=12):
    from PIL import Image
    idx = np.linspace(0, len(B) - 1, min(k, len(B))).astype(int); rows = []
    for i in idx:
        rows.append(np.concatenate([np.concatenate(list(B[i, ::4, :S, :S]), 1), np.concatenate(list(Wd[i, ::4]), 1)], 1))
    Image.fromarray(np.concatenate(rows, 0)).save(path, quality=80)


if __name__ == "__main__":
    w, video = Path(sys.argv[1]), sys.argv[2]
    T = pd.read_csv(w / "shot_balls.csv").t_deliv.values
    if len(sys.argv) > 3: T = T[:: max(1, len(T) // int(sys.argv[3]))][: int(sys.argv[3])]
    B, Wd, found, boxes = run(w, video, T, int(os.environ.get("SHOT_DECODE_JOBS", "2")))
    np.savez(w / "shot_clips2.npz", batter=B, wide=Wd, found=found, boxes=boxes, t=T)
    sheet(B, Wd, w / "batter_sheet.jpg"); print("saved", w / "shot_clips2.npz", B.shape, "striker found", f"{found.mean():.0%}")


def actionbowl(root, out_npy, out_csv, jobs=4, limit=None):
    """ActionBowl (CC BY 4.0) broadcast delivery clips -> the same pitch-column crop, 32 frames at 6 fps (looped if short)."""
    files = sorted(f for f in Path(root).rglob("*") if f.suffix.lower() in (".avi", ".mp4"))[:limit]
    x, y, w, h = WIDE
    def one(f):
        cmd = [str(FF), "-v", "error", "-i", str(f), "-vf", f"fps={FPS},crop=iw*{w}:ih*{h}:iw*{x}:ih*{y},scale={S}:{S}",
               "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
        a = np.frombuffer(subprocess.run(cmd, capture_output=True).stdout, np.uint8).reshape(-1, S, S, 3)
        if not len(a): return None
        return np.resize(a, (NF, S, S, 3)) if len(a) < NF else a[:NF]       # np.resize repeats the clip from the start
    out = np.lib.format.open_memmap(out_npy, "w+", np.uint8, (len(files), NF, S, S, 3)); keep = []
    with ThreadPoolExecutor(jobs) as ex:
        for i, a in enumerate(ex.map(one, files)):
            if a is not None: out[i] = a; keep.append(i)
    out.flush()
    pd.DataFrame({"i": keep, "file": [files[i].name for i in keep], "cls": ["_".join(files[i].stem.split("_")[:2]) for i in keep]}).to_csv(out_csv, index=False)
    print("actionbowl", len(keep), "of", len(files), "clips ->", out_npy)
