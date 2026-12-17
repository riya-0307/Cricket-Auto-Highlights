"""Kaggle GPU job: replace the Mac-only Apple Vision text reader with EasyOCR and measure what it does to accuracy.
For each of the 10 matches:
  1. decode the score-bar strip (1 fps, 1920x105) and the small frames for graphics (1 fps, 384x216) - same as run_full.sh
  2. EasyOCR on GPU -> bar.jsonl / gfx.jsonl in the SAME format as tools/ocr (Apple Vision)
  3. run the unchanged pipeline twice - A = Apple Vision text (from the Mac), E = EasyOCR text:
     scorebar.py -> rules.py (Mode 1) -> eval_full.py (every ball vs commentary) ; mode2.run_range (Mode 2) -> event score
Both GPUs are used: one worker process per T4, 5 matches each.
Outputs: /kaggle/working/ocr/<match>/{bar,gfx}.jsonl, results/<match>_{A,E}.json, ocr_report.json, ocr_report.md
"""
import os, sys, json, shutil, subprocess, time, tarfile, glob
from pathlib import Path
import multiprocessing as mp

IN, OUT = Path(os.environ.get("K_IN", "/kaggle/input")), Path(os.environ.get("K_OUT", "/kaggle/working"))
H = Path(os.environ.get("K_H", str(OUT / "highlight")))
VID = {"kkrgt": "m60_kkr_gt.ts", "rcbmi": "m54_mi_rcb.ts", "m52_gt_srh": "m52_gt_srh.ts", "m53_csk_lsg": "m53_csk_lsg.ts",
       "m55_pbks_dc": "m55_pbks_dc.ts", "m58_pbks_mi": "m58_pbks_mi.ts", "m59_lsg_csk": "m59_lsg_csk.ts",
       "m63_csk_srh": "m63_csk_srh.ts", "t56_gt_srh": "m56_gt_srh.ts", "t57_kkr_rcb": "m57_kkr_rcb.ts"}
FULL_ID = {"t56_gt_srh": "m56_gt_srh", "t57_kkr_rcb": "m57_kkr_rcb"}
SPLIT = {"train": ["rcbmi", "m58_pbks_mi", "m63_csk_srh", "m52_gt_srh", "m53_csk_lsg", "m59_lsg_csk"],
         "val": ["kkrgt", "m55_pbks_dc"], "test": ["t57_kkr_rcb", "t56_gt_srh"]}


def find(name):
    for r, d, f in os.walk(IN):
        if name in f or name in d: return Path(r) / name
    return None


def setup():
    if not (H / "rules.py").exists():
        tgz = find("highlight.tar.gz")
        if tgz and tgz.is_file():
            H.mkdir(parents=True, exist_ok=True); tarfile.open(tgz).extractall(H)
        else:
            shutil.copytree(find("rules.py").parent, H, dirs_exist_ok=True)
    assert (H / "rules.py").exists(), "code bundle not found"


def ff():
    return shutil.which("ffmpeg") or __import__("imageio_ffmpeg").get_ffmpeg_exe()


# ---------------------------------------------------------------- OCR worker (one per GPU)
PAD = 0.085                      # measured: median padding vs Apple Vision boxes on 30k matched words, 3 matches


def to_vision(res, W, Hh):
    """EasyOCR [(box, text, conf)] -> Apple Vision style [[text, conf, x, y, w, h]] (normalised, origin bottom-left)."""
    out = []
    for box, txt, conf in res:
        xs = [p[0] for p in box]; ys = [p[1] for p in box]
        x0, x1, y0, y1 = min(xs) / W, max(xs) / W, min(ys) / Hh, max(ys) / Hh
        if y1 - y0 < 0.15: continue                      # Vision ran with minimumTextHeight = 0.15
        pad = PAD * (y1 - y0); y0, y1 = y0 + pad, y1 - pad          # EasyOCR boxes carry ~8.5 % padding above and below
        out.append([str(txt), float(conf), x0, 1 - y1, x1 - x0, y1 - y0])
    return out


def ocr_dir(reader, d, names, out, bs):
    import cv2
    files = sorted(glob.glob(f"{d}/*.jpg")); lines = []
    for i in range(0, len(files), bs):
        imgs = [cv2.imread(f) for f in files[i:i + bs]]
        R = reader.readtext_batched(imgs, batch_size=bs)
        for f, img, r in zip(files[i:i + bs], imgs, R):
            k = int(Path(f).stem) - 1
            lines.append(json.dumps({"f": names(k), "t": to_vision(r, img.shape[1], img.shape[0])}))
    Path(out).write_text("\n".join(lines) + "\n")
    return len(files)


def worker(gpu, matches, log):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    import easyocr
    reader = easyocr.Reader(["en"], gpu=True, verbose=False)
    for w in matches:
        o = OUT / "ocr" / w; o.mkdir(parents=True, exist_ok=True)
        if (o / "gfx.jsonl").exists(): continue
        tmp = Path(f"/tmp/dec_{w}"); shutil.rmtree(tmp, ignore_errors=True); (tmp / "bar").mkdir(parents=True); (tmp / "fr").mkdir()
        t0 = time.time(); v = find(VID[w])
        fc = "[0:v]split=2[a][b];[a]fps=1,crop=1920:105:0:945,scale=1920:105[bar];[b]fps=1,scale=384:216[fr]"
        cmd = [ff(), "-hide_banner", "-v", "error", "-threads", "2", "-i", str(v), "-filter_complex", fc,
               "-map", "[bar]", "-q:v", "3", f"{tmp}/bar/%06d.jpg", "-map", "[fr]", "-q:v", "4", f"{tmp}/fr/%06d.jpg"]
        subprocess.run(cmd, check=True); t1 = time.time()
        nb = ocr_dir(reader, tmp / "bar", lambda k: f"{k + 1:06d}.jpg", o / "bar.jsonl.part", 32)
        ng = ocr_dir(reader, tmp / "fr", lambda k: f"{2 * k + 1:06d}.jpg", o / "gfx.jsonl.part", 64)  # = odd frames of the 2 fps set
        (o / "bar.jsonl.part").rename(o / "bar.jsonl"); (o / "gfx.jsonl.part").rename(o / "gfx.jsonl")
        shutil.rmtree(tmp, ignore_errors=True)
        with open(log, "a") as f:
            f.write(f"gpu{gpu} {w}: decode {t1 - t0:.0f}s, ocr {time.time() - t1:.0f}s, bar {nb} gfx {ng}\n")
        print(f"gpu{gpu} {w}: decode {t1 - t0:.0f}s ocr {time.time() - t1:.0f}s bar {nb} gfx {ng}", flush=True)


# ---------------------------------------------------------------- unchanged pipeline on A / E text
def mode2_score(apple_dir, clips, fid, teams):
    import pandas as pd
    st = pd.read_csv(apple_dir / "scorebar_state.csv"); st = st[st.live == True]      # truth timing: Apple bar (unchanged)
    cl = clips.copy(); cl["used"] = False
    ball = lambda o: int(str(o).split(".")[0]) * 6 + int(str(o).split(".")[1]); rows = []
    for t in teams:
        ev = pd.read_csv(H / f"data/full/{fid}_events_{t}.csv", dtype={"over": str}); ev = ev[ev.kind.isin(["FOUR", "SIX", "WICKET"])]
        S = st[st.team == t]
        for _, e in ev.iterrows():
            k = ball(e.over); g = S[S.balls == k]
            if g.empty: g = S[S.balls == k + 1]
            if g.empty: rows.append((e.kind, None)); continue
            tb = g.sec.min(); m = cl[(cl.t_deliv >= tb - 45) & (cl.t_deliv <= tb + 5)]
            if len(m):
                j = (m.t_deliv - (tb - 15)).abs().idxmin(); cl.loc[m.index, "used"] = True; rows.append((e.kind, cl.loc[j, "kind"]))
            else: rows.append((e.kind, None))
    R = {}
    for k in ["FOUR", "SIX", "WICKET"]:
        r = [p for tr, p in rows if tr == k]; R[k] = dict(truth=len(r), found=sum(p is not None for p in r), right=sum(p == k for p in r))
    R["clips"] = len(cl); R["precision"] = round(float(cl.used.mean()), 3) if len(cl) else None
    return R


def pipeline(w, src_dir, tag):
    """copy the Mac work folder, swap in this text, run scorebar -> rules -> eval_full -> mode2."""
    import pandas as pd
    sys.path.insert(0, str(H)); os.chdir(H)
    d = OUT / "runs" / tag / w; shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
    for f in (H / "work" / w).iterdir():
        if f.is_file(): (d / f.name).symlink_to(f) if f.suffix == ".npz" else shutil.copy(f, d / f.name)
    for f in ("bar.jsonl", "gfx.jsonl"):
        (d / f).unlink(missing_ok=True); shutil.copy(src_dir / f, d / f)
    for f in ("scorebar_state.csv", "scorebar_events.csv", "overlays.csv", "result.json", "eval_full.json", "clips_extended.csv", "clips_mode2.csv"):
        (d / f).unlink(missing_ok=True)
    PY = sys.executable; fid = FULL_ID.get(w, w)
    teams = sorted({Path(p).stem[len(fid) + 1:] for p in glob.glob(str(H / f"data/full/{fid}_*.csv"))} - set())
    teams = [t for t in teams if not t.startswith("events") and not t.startswith("near")]
    r = {"match": w, "text": tag}
    p = subprocess.run([PY, "scorebar.py", str(d / "bar.jsonl"), str(d) + "/"], capture_output=True, text=True)
    r["scorebar_log"] = (p.stdout + p.stderr)[-600:]
    subprocess.run([PY, "rules.py", str(d), "--cut", "extended", "--cfg", "configs/round3.json", "--out", str(d / "clips_extended.csv")],
                   capture_output=True, text=True)
    full = [str(H / f"data/full/{fid}_{t}.csv") for t in teams]; evs = [str(H / f"data/full/{fid}_events_{t}.csv") for t in teams]
    p = subprocess.run([PY, "eval_full.py", str(d), "--full", *full, "--events", *evs, "--out", str(d / "eval_full.json")],
                       capture_output=True, text=True)
    r["mode1"] = json.load(open(d / "eval_full.json")) if (d / "eval_full.json").exists() else {"error": (p.stdout + p.stderr)[-800:]}
    r["mode1_clips"] = len(pd.read_csv(d / "clips_extended.csv")) if (d / "clips_extended.csv").exists() else None
    code = (f"import sys; sys.argv=['x']; sys.path.insert(0,'.'); import mode2 as M; from pathlib import Path; "
            f"C,n=M.run_range(Path('{d}')); C.to_csv('{d}/clips_mode2.csv', index=False)")
    p = subprocess.run([PY, "-c", code], capture_output=True, text=True)
    if (d / "clips_mode2.csv").exists():
        r["mode2"] = mode2_score(OUT / "runs" / "A" / w if tag == "E" else d, pd.read_csv(d / "clips_mode2.csv"), fid, teams)
    else: r["mode2"] = {"error": (p.stdout + p.stderr)[-800:]}
    (OUT / "results").mkdir(exist_ok=True); json.dump(r, open(OUT / "results" / f"{w}_{tag}.json", "w"), indent=1)
    return r


def agree(w):
    """share of live seconds where the two readers give the same (team, runs, wkts, balls)."""
    import pandas as pd
    a = pd.read_csv(OUT / "runs/A" / w / "scorebar_state.csv"); e = pd.read_csv(OUT / "runs/E" / w / "scorebar_state.csv")
    k = ["team", "runs", "wkts", "balls"]; m = a[a.live == True].merge(e, on="sec", suffixes=("", "_e"))
    same = (m[k].astype(str).values == m[[c + "_e" for c in k]].astype(str).values).all(1)
    return dict(live_seconds=int((a.live == True).sum()), both_live=len(m), same_state=round(float(same.mean()), 4) if len(m) else None)


def summarise(R):
    S = {}
    for tag in ("A", "E"):
        t = dict(legal=0, seen=0, correct=0); ev = {}; m2 = {}
        for w in VID:
            r = R.get((w, tag));
            if not r or "error" in r.get("mode1", {}): continue
            for k, v in r["mode1"].items():
                if k.endswith("_T1b"): t["legal"] += v["legal_balls"]; t["seen"] += v["seen_on_bar"]; t["correct"] += v["correct"]
            for k, v in r["mode1"].get("events", {}).items():
                kind = k.split("_", 1)[1]; e = ev.setdefault(kind, dict(truth=0, found=0, extra=0))
                e["truth"] += v["truth"]; e["found"] += v["found"]; e["extra"] += v.get("extra", 0)
            for k in ("FOUR", "SIX", "WICKET"):
                if k in r.get("mode2", {}):
                    x = m2.setdefault(k, dict(truth=0, found=0, right=0))
                    for j in x: x[j] += r["mode2"][k][j]
        S[tag] = dict(balls=t, events=ev, mode2=m2)
    return S


if __name__ == "__main__":
    import torch
    print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.device_count(), flush=True)
    for i in range(torch.cuda.device_count()): print("CUDA device:", i, torch.cuda.get_device_name(i), flush=True)
    if not torch.cuda.is_available(): print("WARNING: NO GPU", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "easyocr"], check=False)
    setup(); print("ffmpeg:", ff(), flush=True)
    for w, v in VID.items(): assert find(v), f"missing video {v}"
    log = OUT / "ocr_timing.log"; ws = list(VID); ng = max(1, torch.cuda.device_count())
    ctx = mp.get_context("spawn"); P = [ctx.Process(target=worker, args=(g, ws[g::ng], str(log))) for g in range(ng)]
    for p in P: p.start()
    for p in P: p.join()
    print(open(log).read(), flush=True)
    R = {}
    for w in VID:
        if not (OUT / "ocr" / w / "gfx.jsonl").exists(): print("NO OCR for", w, flush=True); continue
        R[(w, "A")] = pipeline(w, H / "work" / w, "A")
        R[(w, "E")] = pipeline(w, OUT / "ocr" / w, "E")
        R[(w, "E")]["agree"] = agree(w)
        print(w, "A", json.dumps(R[(w, "A")].get("mode2")), "\n  E", json.dumps(R[(w, "E")].get("mode2")), R[(w, "E")]["agree"], flush=True)
    S = summarise(R); S["per_match"] = {f"{w}_{t}": {k: r.get(k) for k in ("mode1", "mode2", "agree", "mode1_clips")} for (w, t), r in R.items()}
    json.dump(S, open(OUT / "ocr_report.json", "w"), indent=1)
    print("FINAL", json.dumps({k: S[k] for k in ("A", "E")}, indent=1), flush=True)
    shutil.rmtree(OUT / "runs", ignore_errors=True); shutil.rmtree(H, ignore_errors=True)
    print("DONE", flush=True)
