"""SHOT-TYPE features: for every ball in <work>/shot_balls.csv (or any list of delivery times), decode an 8 s window
around the delivery (-1.5 s .. +6.5 s) at 4 fps, crop the centre of the frame (batter, bowler and pitch in the delivery
view; the score-bar band at the bottom is cut away), and embed each frame with DINOv2-small (timm, ImageNet-free
self-supervised features that keep body shape / pose). Output: <work>/shot_feats.npz with feat (N, 32, 384) float16.

  python shot_clips.py <work> <video>            # video = local .ts or the Google Drive path
"""
import sys, os, shutil, subprocess, numpy as np, pandas as pd, torch, timm, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

H = Path(__file__).resolve().parent
FF = next((H.parent / ".venv/lib").glob("python*/site-packages/imageio_ffmpeg/binaries/ffmpeg-*"), None) or shutil.which("ffmpeg")
if FF is None:
    import imageio_ffmpeg; FF = imageio_ffmpeg.get_ffmpeg_exe()
PRE, POST, FPS, S = 1.5, 6.5, 4, 224      # replays of the PREVIOUS ball sit just before a delivery: do not look back further
NF = int((PRE + POST) * FPS)
CROP = "crop=iw*0.6:ih*0.8:iw*0.2:ih*0.06"         # x 20-80 %, y 6-86 %: batter + pitch; bar band (bottom 12 %) excluded


def frames(video, t):
    s0 = max(0.0, t - PRE)
    cmd = [str(FF), "-v", "error", "-ss", f"{max(0, s0 - 3):.3f}", "-i", str(video), "-ss", f"{min(3, s0):.3f}", "-t", f"{PRE + POST}",
           "-vf", f"fps={FPS},{CROP},scale={S}:{S}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.run(cmd, capture_output=True).stdout
    x = np.frombuffer(raw, np.uint8).reshape(-1, S, S, 3)[:NF]
    if len(x) < NF: x = np.concatenate([x, np.zeros((NF - len(x), S, S, 3), np.uint8)])
    return x


def model():
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    m = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=S).eval().to(dev)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    def emb(x):
        with torch.no_grad():
            z = torch.from_numpy(x).to(dev).permute(0, 3, 1, 2).float() / 255
            return m((z - mean) / std).half().cpu().numpy()
    return emb


def run(w, video, times):
    emb = model(); out = np.zeros((len(times), NF, 384), np.float16); t0 = time.time()
    nj = int(os.environ.get("SHOT_DECODE_JOBS", "1"))          # parallel ffmpeg decodes (Kaggle: 4)
    with ThreadPoolExecutor(nj) as ex:
        for i, x in enumerate(ex.map(lambda t: frames(video, t), times)):
            out[i] = emb(x)
            if i % 50 == 0: print(f"{w.name} {i}/{len(times)} {time.time() - t0:.0f}s", flush=True)
    return out


if __name__ == "__main__":
    w, video = Path(sys.argv[1]), sys.argv[2]
    B = pd.read_csv(w / "shot_balls.csv")
    F = run(w, video, B.t_deliv.values)
    np.savez_compressed(w / "shot_feats.npz", feat=F, t=B.t_deliv.values, pre=PRE, fps=FPS)
    print("saved", w / "shot_feats.npz", F.shape)
