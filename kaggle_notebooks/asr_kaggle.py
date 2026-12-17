"""Commentary speech-to-text for the 10 IPL matches (faster-whisper, word timestamps) -> /kaggle/working/asr/<work>.jsonl
Smoke test first (3 min of one match); then one worker thread per T4."""
import os, sys, json, time, subprocess, glob
from pathlib import Path
MATCHES = [("kkrgt","m60_kkr_gt.ts"),("rcbmi","m54_mi_rcb.ts"),("m52_gt_srh","m52_gt_srh.ts"),("m53_csk_lsg","m53_csk_lsg.ts"),
           ("m55_pbks_dc","m55_pbks_dc.ts"),("m58_pbks_mi","m58_pbks_mi.ts"),("m59_lsg_csk","m59_lsg_csk.ts"),("m63_csk_srh","m63_csk_srh.ts"),
           ("t56_gt_srh","m56_gt_srh.ts"),("t57_kkr_rcb","m57_kkr_rcb.ts")]
MODEL = "large-v3-turbo"; OUT = "/kaggle/working/asr"

def find(name):
    h = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    if not h: raise SystemExit(f"FAILED: {name} not found")
    return h[0]

def wav(video, out, limit=None):
    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y"] + (["-t", str(limit)] if limit else []) + ["-i", video, "-vn", "-ac", "1", "-ar", "16000", out]
    subprocess.run(cmd, check=True)

def preload_cuda_libs():
    """CTranslate2 dlopens libcublas.so.12 / libcudnn*.so.9; on Kaggle they sit in pip nvidia-* packages, off the loader path."""
    import ctypes, site
    roots = site.getsitepackages() + [site.getusersitepackages()]
    libs = lambda pat: sorted(f for r in roots for f in glob.glob(f"{r}/nvidia/*/lib/{pat}"))
    if not libs("libcublas.so.12"):
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "nvidia-cublas-cu12", "nvidia-cudnn-cu12==9.*"], check=False)
    done = []
    for pat in ("libcublasLt.so.12", "libcublas.so.12", "libcudnn*.so.9"):
        for f in libs(pat):
            try: ctypes.CDLL(f, mode=ctypes.RTLD_GLOBAL); done.append(Path(f).name)
            except OSError as e: print("preload failed", f, e, flush=True)
    print("preloaded", done, flush=True)


def transcribe(wid, video, gpu, limit=None, out_dir=OUT):
    from faster_whisper import WhisperModel, BatchedInferencePipeline
    os.makedirs(out_dir, exist_ok=True); t0 = time.time(); a = f"/tmp/{wid}.wav"; wav(video, a, limit); t1 = time.time()
    m = BatchedInferencePipeline(WhisperModel(MODEL, device="cuda", device_index=gpu, compute_type="float16"))
    from scipy.io import wavfile
    audio = wavfile.read(a)[1].astype("float32") / 32768.0          # our own 16 kHz PCM: Kaggle's PyAV is too old for faster-whisper's reader
    segs, info = m.transcribe(audio, batch_size=16, word_timestamps=True, beam_size=1)
    n = 0
    with open(f"{out_dir}/{wid}.jsonl", "w") as f:
        for s in segs:
            f.write(json.dumps(dict(s=round(s.start, 2), e=round(s.end, 2), text=s.text.strip(),
                                    w=[[round(x.start, 2), round(x.end, 2), x.word.strip(), round(x.probability, 2)] for x in (s.words or [])]), ensure_ascii=False) + "\n"); n += 1
    os.remove(a)
    print(f"DONE {wid} lang={info.language} p={info.language_probability:.2f} segments={n} audio_decode={t1-t0:.0f}s asr={time.time()-t1:.0f}s", flush=True)

if __name__ == "__main__":
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "faster-whisper>=1.1"], check=True)
    preload_cuda_libs()
    import torch; print("CUDA devices:", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], flush=True)
    t = time.time(); transcribe("smoke", find(MATCHES[0][1]), 0, limit=180, out_dir="/tmp/smoke")
    rows = [json.loads(l) for l in open("/tmp/smoke/smoke.jsonl")]
    print("SMOKE", f"{time.time()-t:.0f}s", len(rows), "segments; sample:", " / ".join(r["text"] for r in rows[:8])[:600], flush=True)
    if not rows: raise SystemExit("FAILED: smoke produced no text")
    ng = max(1, torch.cuda.device_count()); ids = [m[0] for m in MATCHES]
    import threading; vids = dict(MATCHES)
    def worker(g):
        for wid in ids[g::ng]:
            try: transcribe(wid, find(vids[wid]), g)
            except Exception as e: print(f"FAILED {wid}: {e!r}", flush=True)
    th = [threading.Thread(target=worker, args=(g,)) for g in range(ng)]
    for x in th: x.start()
    for x in th: x.join()
    print("ALL DONE", sorted(os.listdir(OUT)), flush=True)
