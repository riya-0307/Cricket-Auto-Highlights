"""Kaggle GPU job: FULL MATCH -> highlight reels, the Kaggle version of run_full.sh (no Mac needed).
Per match:
  1. decode (CPU ffmpeg): score-bar strip 1 fps, frames 2 fps 384x216, 48x27 stream for cut detection, 16 kHz audio
  2. TransNetV2 cut detection on the CPU, in the background while 3-6 run
  3. score bar: EasyOCR (GPU) -> bar.jsonl in the Apple Vision format -> scorebar.py
  4. view classifier + frame features (GPU) ; 5. audio excitement ; 6. graphics text: EasyOCR on the odd 2 fps frames
  7. Mode 1 rules -> clips_extended.csv ; Mode 2 -> clips_mode2.csv
  8. shot labels (GPU): batting shot (RTMPose-l + GCN-TCN) + pace/spin (v1) -> shot_types.csv, joined to every clip
     (annotate.py: shot, bowl_type, caption columns)
  9. render both reels (libx264), caption burnt in for the first 4 s of each clip
First a SMOKE TEST: the same steps on the first 20 minutes of the first match; the job stops if it fails.
Outputs (/kaggle/working/<OutputName>/): *_Mode1_ScoreBar_Highlights.mp4, *_Mode2_NoScoreBar_Highlights.mp4,
  *_clips_mode1.csv, *_clips_mode2.csv, *_scorebar_events.csv, *_shot_types.csv, run.log
To run other matches: attach the dataset holding the video and edit MATCHES.
Code is carried inside the notebook (CODE); the dataset riya192/highlight-models holds only the model weights.
"""
import os, sys, json, shutil, subprocess, time, tarfile, glob
from pathlib import Path

# (work id, video file name in an attached dataset, output name)
MATCHES = [("m56_gt_srh", "m56_gt_srh.ts", "GT_vs_SRH_IPL2026_M56")]
SMOKE_MIN = 20
CODE = {}   # pipeline source files {path: text}, filled in when the notebook is built (webapp/server.py, build_notebook.py)

IN, OUT = Path("/kaggle/input"), Path("/kaggle/working")
H = Path("/tmp/app"); WORK = Path("/tmp/work")
PY = sys.executable
PAD = 0.085                      # EasyOCR boxes carry ~8.5 % padding above and below vs Apple Vision (measured, 30k words)


def find(name):
    for r, d, f in os.walk(IN):
        if name in f or name in d: return Path(r) / name


def setup():
    pip = lambda *a: subprocess.run([PY, "-m", "pip", *a], check=False)
    pip("install", "-q", "easyocr", "transnetv2-pytorch", "rtmlib", "timm", "imageio-ffmpeg")
    pip("uninstall", "-y", "-q", "onnxruntime")                       # rtmlib pulls the CPU build, which hides the GPU one
    pip("install", "-q", "--force-reinstall", "--no-deps", "onnxruntime-gpu"); pip("install", "-q", "onnxruntime-gpu[cuda,cudnn]")
    if not shutil.which("ffmpeg"):                                    # render.py / shot code call the system ffmpeg
        import imageio_ffmpeg; os.symlink(imageio_ffmpeg.get_ffmpeg_exe(), "/usr/local/bin/ffmpeg")
    if CODE:                                                          # code carried inside this notebook
        for n, src in CODE.items(): (H / n).parent.mkdir(parents=True, exist_ok=True); (H / n).write_text(src)
        shutil.copytree(find("efficientnet_b0.pt").parent, H / "models", dirs_exist_ok=True)   # dataset highlight-models
    else:                                                             # older runs: code + models bundle dataset
        tgz = find("highlight_app.tar.gz")
        if tgz and tgz.is_file(): H.parent.mkdir(exist_ok=True); tarfile.open(tgz).extractall("/tmp"); shutil.move("/tmp/highlight_app", H)
        else: shutil.copytree(find("rules.py").parent, H, dirs_exist_ok=True)
    assert (H / "rules.py").exists() and (H / "models/shot_pose.pt").exists(), "code bundle not found"


# ---------------------------------------------------------------- EasyOCR in the Apple Vision (tools/ocr) format
def to_vision(res, W, Hh):
    out = []
    for box, txt, conf in res:
        xs = [p[0] for p in box]; ys = [p[1] for p in box]
        x0, x1, y0, y1 = min(xs) / W, max(xs) / W, min(ys) / Hh, max(ys) / Hh
        if y1 - y0 < 0.15: continue                                   # Vision ran with minimumTextHeight = 0.15
        pad = PAD * (y1 - y0); y0, y1 = y0 + pad, y1 - pad
        out.append([str(txt), float(conf), x0, 1 - y1, x1 - x0, y1 - y0])
    return out


def ocr_files(reader, files, out, bs):
    import cv2
    lines = []
    for i in range(0, len(files), bs):
        imgs = [cv2.imread(str(f)) for f in files[i:i + bs]]
        for f, img, r in zip(files[i:i + bs], imgs, reader.readtext_batched(imgs, batch_size=bs)):
            lines.append(json.dumps({"f": Path(f).name, "t": to_vision(r, img.shape[1], img.shape[0])}))
    Path(out).write_text("\n".join(lines) + "\n"); return len(files)


# ---------------------------------------------------------------- one match
def process(wid, video, name, out, limit_min=None):
    W = WORK / wid; shutil.rmtree(W, ignore_errors=True); (W / "bar").mkdir(parents=True); (W / "frames").mkdir()
    out.mkdir(parents=True, exist_ok=True); L = open(out / "run.log", "a"); t0 = time.time()
    def log(*a):
        m = f"{time.strftime('%H:%M:%S')} [{time.time() - t0:6.0f}s] " + " ".join(map(str, a)); print(m, flush=True); L.write(m + "\n"); L.flush()
    def sh(args, logname, check=True):
        r = subprocess.run(args, cwd=H, capture_output=True, text=True)
        (W / logname).write_text(r.stdout + r.stderr)
        if check and r.returncode: raise RuntimeError(f"{args[1]} failed:\n{(r.stdout + r.stderr)[-3000:]}")
        return r.stdout
    log("START", wid, video, f"(first {limit_min} min)" if limit_min else "(full match)")

    # 1. decode
    fc = "[0:v]split=3[a][b][c];[a]fps=1,crop=1920:105:0:945,scale=1920:105[bar];[b]fps=2,scale=384:216[fr];[c]scale=48:27:flags=area[tn]"
    cmd = ["ffmpeg", "-hide_banner", "-v", "error", "-threads", "0"] + (["-t", str(limit_min * 60)] if limit_min else []) + ["-i", str(video),   # input -t: limits every output
        "-filter_complex", fc, "-map", "[bar]", "-q:v", "3", f"{W}/bar/%06d.jpg", "-map", "[fr]", "-q:v", "4", f"{W}/frames/%06d.jpg",
        "-map", "[tn]", "-f", "rawvideo", "-pix_fmt", "rgb24", f"{W}/tn_48x27.rgb", "-map", "0:a:0", "-ac", "1", "-ar", "16000", f"{W}/audio16k.wav"]
    subprocess.run(cmd, check=True); log("DECODED", len(list((W / "bar").glob("*.jpg"))), "s")

    # 2. cut detection in the background (CPU, as on the Mac: it failed on the Kaggle GPU, 15 Dec)
    tn = subprocess.Popen([PY, "shots_transnet.py", f"{W}/tn_48x27.rgb", "25", f"{W}/shots.csv", "--parts", "4", "--threads", "1"],
                          cwd=H, stdout=open(W / "transnet.log", "w"), stderr=subprocess.STDOUT)

    # 3. score bar
    import easyocr
    reader = easyocr.Reader(["en"], gpu=True, verbose=False)
    ocr_files(reader, sorted((W / "bar").glob("*.jpg")), W / "bar.jsonl", 32)
    sb = subprocess.run([PY, "scorebar.py", f"{W}/bar.jsonl", f"{W}/"], cwd=H, capture_output=True, text=True)   # no score bar -> Mode 2 only
    (W / "scorebar.log").write_text(sb.stdout + sb.stderr)
    has_bar = sb.returncode == 0 and (W / "scorebar_events.csv").exists() and len(open(W / "scorebar_events.csv").readlines()) > 1
    log("SCOREBAR", sb.stdout.strip().splitlines()[-1:] if has_bar else "no score bar read - Mode 1 skipped, Mode 2 only")
    # 4. view classifier + frame features ; 5. audio ; 6. graphics text (odd 2 fps frames = 1 fps)
    sh([PY, "classify_views.py", "models/efficientnet_b0.pt", f"{W}/frames", f"{W}/views.csv"], "views.log")
    sh([PY, "delivery_model.py", "feats", str(W)], "feats.log")
    sh([PY, "audio_excite.py", f"{W}/audio16k.wav", f"{W}/audio.csv"], "audio.log")
    ocr_files(reader, [f for f in sorted((W / "frames").glob("*.jpg")) if int(f.stem) % 2 == 1], W / "gfx.jsonl", 64)
    del reader; shutil.rmtree(W / "bar"); shutil.rmtree(W / "frames"); (W / "audio16k.wav").unlink()
    log("PREP_DONE")
    tn.wait()
    if tn.returncode: raise RuntimeError("TransNetV2 failed:\n" + (W / "transnet.log").read_text()[-3000:])
    log("CUTS_DONE")

    # 7. Mode 1 + Mode 2
    if has_bar: sh([PY, "rules.py", str(W), "--cut", "extended", "--cfg", "configs/round3.json", "--out", f"{W}/clips_extended.csv"], "rules.log")
    log("MODE2", sh([PY, "-c", "import sys; sys.argv=['x']; import mode2 as M; from pathlib import Path; "
                     f"C,n=M.run_range(Path('{W}')); C.to_csv('{W}/clips_mode2.csv', index=False); print(len(C),'clips from',n,'ball starts')"],
                    "mode2.log").strip())
    import pandas as pd
    log("MODE1", f"{len(pd.read_csv(W / 'clips_extended.csv'))} clips" if has_bar else "skipped (no score bar)")
    # 8. shot labels
    sh([PY, "shot_type.py", "predict", str(W), str(video)], "shot_type.log")
    S = pd.read_csv(W / "shot_types.csv", keep_default_na=False)
    log("SHOTS", len(S), "balls", S.shot.value_counts().to_dict(), S.bowl_type.value_counts().to_dict())
    for csv in ("clips_extended.csv", "clips_mode2.csv"):               # shot + pace/spin per clip, caption for the reel
        if not (W / csv).exists(): continue
        log("ANNOTATE", csv, sh([PY, "annotate.py", str(W), f"{W}/{csv}"], f"annotate_{csv}.log").strip())
    # 9. reels + CSVs
    for csv, reel in (("clips_extended.csv", "Mode1_ScoreBar_Highlights"), ("clips_mode2.csv", "Mode2_NoScoreBar_Highlights")):
        if not (W / csv).exists() or len(pd.read_csv(W / csv)) == 0: log("no clips for", reel); continue
        sh([PY, "render.py", str(video), f"{W}/{csv}", f"{W}/{name}_{reel}.mp4"], f"render_{reel}.log")   # per-clip parts stay in /tmp
        shutil.move(f"{W}/{name}_{reel}.mp4", f"{out}/{name}_{reel}.mp4")
        log("CAPTIONS", (W / f"render_{reel}.log").read_text().strip().splitlines()[-2:-1])
        log("WROTE", f"{name}_{reel}.mp4", f"{(out / f'{name}_{reel}.mp4').stat().st_size / 1e6:.0f} MB")
    for f, dst in (("clips_extended.csv", "clips_mode1"), ("clips_mode2.csv", "clips_mode2"), ("scorebar_events.csv", "scorebar_events"),
                   ("shot_types.csv", "shot_types"), ("gfx.jsonl", "gfx_text")):
        if (W / f).exists(): shutil.copy(W / f, out / f"{name}_{dst}{Path(f).suffix}")
    log("REELS_DONE", name)


if __name__ == "__main__":
    import torch
    for i in range(torch.cuda.device_count()): print("CUDA device:", i, torch.cuda.get_device_name(i), flush=True)
    setup()
    wid, v, name = MATCHES[0]; video = find(v); assert video, f"missing video {v}"
    try:
        process(wid + "_smoke", video, name, Path("/tmp/smoke_out"), limit_min=SMOKE_MIN)
        shutil.copy("/tmp/smoke_out/run.log", OUT / "smoke_run.log")
    except Exception as e:
        print("SMOKE TEST FAILED - stopping\n", e, flush=True)
        for f in (WORK / (wid + "_smoke")).glob("*.log"): print(f"== {f.name}\n{f.read_text()[-1500:]}", flush=True)
        sys.exit(1)
    print("SMOKE OK", flush=True); shutil.rmtree(WORK / (wid + "_smoke"), ignore_errors=True)
    for wid, v, name in MATCHES:
        try: process(wid, find(v), name, OUT / name)
        except Exception as e:
            print("FAILED", wid, e, flush=True)
            for f in (WORK / wid).glob("*.log"): print(f"== {f.name}\n{f.read_text()[-1500:]}", flush=True)
    print("DONE", flush=True)
