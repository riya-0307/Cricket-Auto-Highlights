"""Render the highlight reel from clips.csv (start_s,end_s,label,...) cut from the source video.
Each clip: frame-accurate re-encode (libx264 CRF 20, AAC 160k), 0.25 s audio fade in/out,
0.2 s video fade from/to black only at innings changes; then lossless concat.  usage:
python render.py <source.ts> <clips.csv> <out.mp4>"""
import sys, subprocess, pandas as pd, tempfile, os, shutil
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
FF = str(next((ROOT / ".venv/lib").glob("python*/site-packages/imageio_ffmpeg/binaries/ffmpeg-*"), None) or shutil.which("ffmpeg"))   # Mac venv, else system (Kaggle)
src, clips, out = sys.argv[1], pd.read_csv(sys.argv[2], keep_default_na=False), Path(sys.argv[3])
FONT = next((f for f in ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
                         "/Library/Fonts/Arial Bold.ttf"] if os.path.exists(f)), None)
if FONT is None:                                                                  # Kaggle: no system fonts, use matplotlib's
    try: import matplotlib; FONT = str(Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans-Bold.ttf")
    except Exception: pass
def _has_drawtext(ff):
    try: return "drawtext" in subprocess.run([ff, "-hide_banner", "-filters"], capture_output=True, text=True).stdout
    except Exception: return False
if not _has_drawtext(FF):                                                         # system ffmpeg without libfreetype -> imageio's build
    try:
        import imageio_ffmpeg; _alt = imageio_ffmpeg.get_ffmpeg_exe()
        if _has_drawtext(_alt): FF = _alt
    except Exception: pass
CAPTION = os.environ.get("RENDER_CAPTION", "1") == "1" and FONT is not None and _has_drawtext(FF)      # caption column from annotate.py, first 4 s


def caption_vf(txt, t0):
    t = str(txt).replace("\\", "").replace("'", "").replace(":", "\\:").replace("%", "")
    return (f",drawtext=fontfile='{FONT}':text='{t}':fontsize=40:fontcolor=white:box=1:boxcolor=black@0.55:boxborderw=14"
            f":x=(w-text_w)/2:y=860:enable='between(t,{t0:.2f},{t0 + 4:.2f})'")      # filter clock starts at the pre-roll
tmp = out.parent / (out.stem + "_parts"); tmp.mkdir(parents=True, exist_ok=True)
lst = []
for i, c in clips.reset_index(drop=True).iterrows():
    d = c.end_s - c.start_s; p = tmp / f"{i:03d}.mp4"
    vf = "scale=1920:1080,format=yuv420p"
    if c.get("fade_in", 0): vf += ",fade=t=in:st=0:d=0.4"
    if c.get("fade_out", 0): vf += f",fade=t=out:st={d-0.4:.2f}:d=0.4"
    af = f"afade=t=in:st=0:d=0.25,afade=t=out:st={max(0,d-0.25):.2f}:d=0.25,aresample=48000"
    run = lambda v: subprocess.run([FF, "-v", "error", "-y", "-ss", f"{max(0, c.start_s - 3):.3f}", "-i", src, "-ss", f"{min(3, c.start_s):.3f}",
                        "-t", f"{d:.3f}", "-vf", v, "-af", af, "-r", "25", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                        "-g", "50", "-c:a", "aac", "-b:a", "160k", "-ac", "2", "-movflags", "+faststart", str(p)])
    if not p.exists():
        cap = str(c.get("caption", "") or "")
        if not (CAPTION and cap and run(vf + caption_vf(cap, min(3, c.start_s))).returncode == 0):     # no caption / no drawtext in this ffmpeg
            if run(vf).returncode: raise SystemExit(f"ffmpeg failed on clip {i}")
    lst.append(f"file '{p.resolve()}'")
(tmp / "list.txt").write_text("\n".join(lst) + "\n")
subprocess.run([FF, "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(tmp / "list.txt"), "-c", "copy", "-movflags", "+faststart", str(out)], check=True)
print("captions", "on" if CAPTION else "off (no font)", FONT); print("wrote", out, f"{clips.eval('end_s-start_s').sum()/60:.1f} min,", len(clips), "clips")
