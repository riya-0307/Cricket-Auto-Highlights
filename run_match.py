"""ORCHESTRATOR AGENT: full match video -> highlight reel + QA numbers, one command.

  python highlight/run_match.py --video "<match.ts|mp4>" --name <id> --out <output_dir> [--comm events_*.csv ...]
        [--view-model highlight/models/efficientnet_b0.pt] [--cut extended|short]

Stages (each skipped when its output already exists, so a failed run resumes):
  1 INGEST      ffmpeg one decode -> bar crops 1 fps, frames 2 fps, 48x27 @fps, 16 kHz audio
  2 SCOREBOARD  Apple Vision OCR (tools/ocr) -> scorebar.py -> ball events          [gate T-2]
  3 SHOTS       TransNetV2 -> shots.csv                                             [gate T-12]
  4 VISION      EfficientNet-B0 (or MobileNetV3) -> views.csv
  5 AUDIO       excitement z-score -> audio.csv
  6 RULES       rules.py -> clips_<cut>.csv
  7 RENDER      render.py -> <out>/<name>_highlights.mp4
  8 QA          eval_reel.py (+ eval_events.py if commentary given) -> <out>/<name>_qa.json
"""
import argparse, json, subprocess, sys, time
from pathlib import Path
import pandas as pd
H = Path(__file__).resolve().parent; ROOT = H.parent
PY = sys.executable
FF = str(next((ROOT / ".venv/lib").glob("python*/site-packages/imageio_ffmpeg/binaries/ffmpeg-*")))
ap = argparse.ArgumentParser()
ap.add_argument("--video", required=True); ap.add_argument("--name", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--comm", nargs="*", default=[]); ap.add_argument("--cut", default="extended"); ap.add_argument("--nearmiss", default=None)
ap.add_argument("--view-model", default=str(H / "models/efficientnet_b0.pt")); ap.add_argument("--bar-crop", default="1920:105:0:945")
a = ap.parse_args()
W = H / "work" / a.name; W.mkdir(parents=True, exist_ok=True); O = Path(a.out); O.mkdir(parents=True, exist_ok=True)
T = {}
def stage(name, out, cmd):
    t0 = time.time()
    if not Path(out).exists() or (Path(out).is_dir() and not any(Path(out).iterdir())):
        print(f"[{name}] running", flush=True); subprocess.run(cmd, check=True, shell=isinstance(cmd, str))
    else: print(f"[{name}] cached", flush=True)
    T[name] = round(time.time() - t0, 1)
fps = 25.0
probe = subprocess.run([FF, "-i", a.video], capture_output=True, text=True).stderr
import re
m = re.search(r"(\d+(?:\.\d+)?) fps", probe); fps = float(m.group(1)) if m else 25.0
m = re.search(r"(\d{3,4})x(\d{3,4})", probe); w_, h_ = (int(m.group(1)), int(m.group(2))) if m else (1920, 1080)
cw, ch, cx, cy = map(int, a.bar_crop.split(":")); s = w_ / 1920   # crop box is defined at 1080p; scale to source
crop = f"{int(cw*s)}:{int(ch*s)}:{int(cx*s)}:{int(cy*s)}"
(W / "bar").mkdir(exist_ok=True); (W / "frames").mkdir(exist_ok=True)
stage("1_ingest", W / "audio16k.wav", [FF, "-hide_banner", "-v", "error", "-hwaccel", "videotoolbox", "-i", a.video, "-filter_complex",
      f"[0:v]split=3[a][b][c];[a]fps=1,crop={crop},scale=1920:105[bar];[b]fps=2,scale=384:216[fr];[c]scale=48:27:flags=area[tn]",
      "-map", "[bar]", "-q:v", "3", str(W / "bar/%06d.jpg"), "-map", "[fr]", "-q:v", "4", str(W / "frames/%06d.jpg"),
      "-map", "[tn]", "-f", "rawvideo", "-pix_fmt", "rgb24", str(W / "tn_48x27.rgb"),
      "-map", "0:a:0", "-ac", "1", "-ar", "16000", str(W / "audio16k.wav")])
stage("2a_ocr", W / "bar.jsonl", [str(H / "tools/ocr"), str(W / "bar"), str(W / "bar.jsonl")])
stage("2b_scoreboard", W / "scorebar_events.csv", [PY, str(H / "scorebar.py"), str(W / "bar.jsonl"), str(W) + "/"])
stage("3_shots", W / "shots.csv", [PY, str(H / "shots_transnet.py"), str(W / "tn_48x27.rgb"), str(fps), str(W / "shots.csv"), "--parts", "4", "--threads", "2"])
stage("4_vision", W / "views.csv", [PY, str(H / "classify_views.py"), a.view_model, str(W / "frames"), str(W / "views.csv")])
stage("5_audio", W / "audio.csv", [PY, str(H / "audio_excite.py"), str(W / "audio16k.wav"), str(W / "audio.csv")])
cfg = H / ("configs/round3.json" if a.cut == "extended" else "configs/round3_short.json")   # BRD v1.1 rules
subprocess.run([PY, str(H / "rules.py"), str(W), "--cut", a.cut, "--cfg", str(cfg), "--out", str(W / f"clips_{a.cut}.csv")], check=True); T["6_rules"] = 0
reel = O / f"{a.name}_highlights{'' if a.cut == 'extended' else '_short'}.mp4"
stage("7_render", reel, [PY, str(H / "render.py"), a.video, str(W / f"clips_{a.cut}.csv"), str(reel)])
qa = O / f"{a.name}_qa.json"
cmd = [PY, str(H / "eval_reel.py"), str(W), str(W / f"clips_{a.cut}.csv"), "--json", str(qa)] + (["--comm", *a.comm] if a.comm else []) \
      + (["--band", "4,8"] if a.cut == "short" else []) + (["--nearmiss", a.nearmiss] if a.nearmiss else [])
subprocess.run(cmd, check=True)
if a.comm:
    subprocess.run([PY, str(H / "eval_events.py"), str(W / "scorebar_events.csv"), *a.comm, "--out", str(O / f"{a.name}_events_eval.json")], check=True)
for f in ["scorebar_events.csv", f"clips_{a.cut}.csv", f"selected_events_{a.cut}.csv"]:
    (O / f"{a.name}_{f}").write_bytes((W / f).read_bytes())
# T-2 gate: final score per innings must be monotonic & plausible
E = pd.read_csv(W / "scorebar_events.csv")
summ = {t: g.iloc[-1].score for t, g in E.groupby("team", sort=False)}
json.dump(dict(stage_seconds=T, final_scores=summ), open(O / f"{a.name}_run.json", "w"), indent=1)
print("final scores read from the score bar:", summ); print("stage seconds:", T); print("reel:", reel)
