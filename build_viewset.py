"""Build an image dataset for the view classifier (EfficientNet / MobileNet) from the
project's human + extension labels (data/labels/labels.csv) at 1 fps.
Output: highlight/work/viewset/{train,val}/<label>/<video>_<sec>.jpg  (256x144)
Split comes from data/labels/splits.yaml (by video). Test videos are skipped (kept frozen)."""
import subprocess, sys, yaml, cv2, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
FF = next((ROOT / ".venv/lib").glob("python*/site-packages/imageio_ffmpeg/binaries/ffmpeg-*"))
OUT = ROOT / "highlight/work/viewset"; TMP = ROOT / "highlight/work/viewset_tmp"
lab = pd.read_csv(ROOT / "archive_frame_classifier/data/labels/labels.csv")
sp = yaml.safe_load(open(ROOT / "archive_frame_classifier/data/labels/splits.yaml"))
split = {v: "train" for v in sp["train"]} | {v: "val" for v in sp["val"]}
for vid, rows in lab.groupby("video_id"):
    if vid not in split: continue
    vp = ROOT / f"archive_frame_classifier/data/videos/{vid}.mp4"
    fps = cv2.VideoCapture(str(vp)).get(cv2.CAP_PROP_FPS) or 25
    td = TMP / vid; td.mkdir(parents=True, exist_ok=True)
    if not any(td.iterdir()):
        subprocess.run([str(FF), "-v", "error", "-i", str(vp), "-vf", "fps=1,scale=256:144", "-q:v", "3", str(td / "%06d.jpg")], check=True)
    n = 0
    for f in sorted(td.iterdir()):
        sec = int(f.stem) - 1 + 0.5          # fps filter frame k ~ centre of second k-1
        fr = sec * fps
        r = rows[(rows.start_frame <= fr) & (rows.end_frame > fr)]
        if r.empty: continue
        r = r.iloc[-1]
        d = OUT / split[vid] / r.label; d.mkdir(parents=True, exist_ok=True)
        tag = "R" if r.is_replay == 1 else "L"
        f.rename(d / f"{vid}_{int(sec):05d}_{tag}.jpg"); n += 1
    print(vid, split[vid], fps, n, flush=True)
