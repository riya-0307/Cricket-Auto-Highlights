"""Cricket Highlights web app: upload a match video in the browser -> the full pipeline runs on Kaggle GPU
(kaggle_notebooks/full_kaggle.py) -> reels, key moments with shot type, and match stats in the page.

  .venv/bin/python highlight/webapp/server.py [--port 8790] [--host 127.0.0.1]

Only the standard library + pandas. Jobs run one at a time (one Kaggle kernel). State is kept in webapp/jobs/<id>/job.json,
so a restart resumes waiting on a running Kaggle job. Finished matches in Highlights_Output/*_kaggle are listed too.
"""
import argparse, json, mimetypes, os, re, shutil, subprocess, sys, threading, time, traceback, uuid
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlparse, parse_qs, unquote

import pandas as pd

APP = Path(__file__).resolve().parent
H = APP.parent                                   # highlight/
ROOT = H.parent                                  # Frame Classifier/
JOBS = APP / "jobs"; JOBS.mkdir(exist_ok=True)
CACHE = APP / "cache"; CACHE.mkdir(exist_ok=True)                 # single key-moment clips cut from the reels
LIB = ROOT / "Highlights_Output"
KAGGLE = str(ROOT / ".venv/bin/kaggle")
USER = json.load(open(Path.home() / ".kaggle/kaggle.json"))["username"]   # username only, never the key
KERNEL = f"{USER}/ocr-swap-gpu"                  # T4 x2, already set up in the Kaggle UI
UPLOADS = f"{USER}/highlight-uploads"            # private dataset that carries the uploaded video
VIDEOS = f"{USER}/ipl-match-videos"; MODELS = f"{USER}/highlight-models"   # model weights only; the code goes inside the notebook
SKIP_PY = {"tn_mps.py", "bakeoff_views.py", "shots_histdiff.py"}             # not part of the pipeline
STAGES = ["uploaded", "sending to Kaggle", "waiting for Kaggle", "processing on GPU", "downloading results", "done"]
LOCK = threading.Lock(); QUEUE = []; QCOND = threading.Condition()


# ------------------------------------------------------------------ jobs
def jload(jid):
    f = JOBS / jid / "job.json"
    return json.loads(f.read_text()) if f.exists() else None


def jsave(job):
    with LOCK:
        f = JOBS / job["id"] / "job.json"; tmp = f.with_suffix(".tmp"); tmp.write_text(json.dumps(job, indent=1)); tmp.replace(f)


def jlog(job, msg):
    job.setdefault("log", []).append(f"{time.strftime('%d %b %H:%M:%S')}  {msg}"); job["log"] = job["log"][-200:]; jsave(job)


def stage(job, s, msg=None):
    job["stage"] = s; job["stage_t"] = time.time(); jlog(job, msg or s)


def kg(*args, timeout=3600):
    r = subprocess.run([KAGGLE, *args], capture_output=True, text=True, timeout=timeout)
    return r.returncode, (r.stdout + r.stderr).strip()


def run_job(job):
    jid = job["id"]; d = JOBS / jid; video = Path(job["video"])
    # 1. the video goes to Kaggle as the only file of the private uploads dataset (a new version per job)
    if job["stage"] in ("uploaded", "sending to Kaggle"):
        stage(job, "sending to Kaggle", f"uploading {video.stat().st_size / 1e9:.2f} GB to Kaggle (private dataset)")
        up = JOBS / "_kaggle_upload"; shutil.rmtree(up, ignore_errors=True); up.mkdir()
        try: os.link(video, up / job["kfile"])
        except OSError: shutil.copy(video, up / job["kfile"])
        (up / "dataset-metadata.json").write_text(json.dumps({"title": "highlight uploads", "id": UPLOADS, "licenses": [{"name": "other"}]}))
        rc, out = kg("datasets", "status", UPLOADS, timeout=120)
        rc, out = kg("datasets", "version", "-p", str(up), "-m", f"job {jid}") if rc == 0 else kg("datasets", "create", "-p", str(up))
        shutil.rmtree(up, ignore_errors=True)
        if rc: raise RuntimeError("Kaggle upload failed: " + out[-500:])
        jlog(job, "upload done, waiting for Kaggle to index the file")
        for _ in range(120):                                             # the kernel must not start on the previous version
            rc, out = kg("datasets", "files", UPLOADS, timeout=120)
            if job["kfile"] in out: break
            time.sleep(30)
        else: raise RuntimeError("Kaggle never listed the uploaded file")
        # 2. the kernel: kaggle_notebooks/full_kaggle.py with this video as the only match
        kd = JOBS / "_kernel"; shutil.rmtree(kd, ignore_errors=True); kd.mkdir()
        src = (H / "kaggle_notebooks/full_kaggle.py").read_text()
        src = re.sub(r"^MATCHES = .*$", f"MATCHES = [({jid!r}, {job['kfile']!r}, {job['out_name']!r})]", src, count=1, flags=re.M)
        code = {p.name: p.read_text() for p in sorted(H.glob("*.py")) if p.name not in SKIP_PY}
        code |= {f"configs/{p.name}": p.read_text() for p in sorted((H / "configs").glob("*.json"))}
        assert "CODE = {}" in src; src = src.replace("CODE = {}", "CODE = " + repr(code), 1)
        (kd / "full_kaggle.py").write_text(src)
        (kd / "kernel-metadata.json").write_text(json.dumps({
            "id": KERNEL, "title": "ocr swap gpu", "code_file": "full_kaggle.py", "language": "python", "kernel_type": "script",
            "is_private": "true", "enable_gpu": "true", "enable_tpu": "false", "enable_internet": "true",
            "dataset_sources": [VIDEOS, MODELS, UPLOADS], "competition_sources": [], "kernel_sources": [], "model_sources": []}))
        stage(job, "waiting for Kaggle", "starting the GPU job")
        for _ in range(60):                                              # free tier: at most 2 GPU sessions
            rc, out = kg("kernels", "push", "-p", str(kd), timeout=600)
            if rc == 0 and "successfully" in out: break
            jlog(job, "Kaggle busy, retrying in 2 min: " + out.splitlines()[-1][:200]); time.sleep(120)
        else: raise RuntimeError("could not start the Kaggle job: " + out[-300:])
        shutil.rmtree(kd, ignore_errors=True)
        job["pushed_t"] = time.time(); jsave(job)
    # 3. wait (GPU time ~ 35 min per hour of video). Right after a push the status can still show the previous run,
    #    so COMPLETE only counts once this run was seen queued or running.
    if job["stage"] in ("waiting for Kaggle", "processing on GPU"):
        time.sleep(30)
        while True:
            rc, out = kg("kernels", "status", KERNEL, timeout=120)
            if "QUEUED" in out or "RUNNING" in out: job["seen_active"] = True; jsave(job)
            if "RUNNING" in out and job["stage"] != "processing on GPU": stage(job, "processing on GPU", "running on Kaggle T4 GPU")
            if "COMPLETE" in out and job.get("seen_active"): break
            if "ERROR" in out or "CANCEL" in out: raise RuntimeError("the Kaggle job stopped: " + out)
            time.sleep(90)
        stage(job, "downloading results")
    # 4. results
    if job["stage"] == "downloading results":
        ko = d / "kaggle_out"; shutil.rmtree(ko, ignore_errors=True)
        for _ in range(3):
            rc, out = kg("kernels", "output", KERNEL, "-p", str(ko), timeout=7200)
            if (ko / job["out_name"]).exists(): break
            time.sleep(60)
        res = ko / job["out_name"]
        if not any(res.glob("*_clips_mode*.csv")):
            log = next(ko.glob("*.log"), None)
            raise RuntimeError("no results came back. " + (tail_log(log) if log else out[-300:]))
        shutil.rmtree(d / "result", ignore_errors=True); shutil.move(str(res), d / "result")
        for f in ko.glob("*.log"): shutil.move(str(f), d / "result" / f.name)
        shutil.rmtree(ko, ignore_errors=True)
        if job.get("delete_upload", True): Path(job["video"]).unlink(missing_ok=True)   # the reels are cut on Kaggle; free disk
        stage(job, "done", "finished")


def tail_log(f):
    try:
        lines = [l for x in json.load(open(f)) for l in x.get("data", "").splitlines()]
        return " | ".join(l for l in lines if re.search(r"FAILED|Error|error", l))[-600:]
    except Exception: return ""


def worker():
    while True:
        with QCOND:
            while not QUEUE: QCOND.wait()
            jid = QUEUE.pop(0)
        job = jload(jid)
        try: run_job(job)
        except Exception as e:
            job = jload(jid); job["error"] = str(e); jlog(job, "FAILED: " + str(e)); traceback.print_exc()


def enqueue(jid):
    with QCOND: QUEUE.append(jid); QCOND.notify()


# ------------------------------------------------------------------ results -> JSON for the page
def library():
    out = []
    for d in sorted(JOBS.iterdir(), reverse=True):
        j = jload(d.name) if d.is_dir() and not d.name.startswith("_") else None
        if j: out.append(dict(id=j["id"], name=j["name"], status="failed" if j.get("error") else j["stage"], created=j["created"], source="upload"))
    if LIB.exists():
        for d in sorted(LIB.iterdir()):
            if d.is_dir() and any(d.glob("*_clips_mode*.csv")):
                out.append(dict(id="lib-" + d.name, name=d.name.replace("_kaggle", "").replace("_", " "), status="done",
                                created=time.strftime("%Y-%m-%d", time.localtime(d.stat().st_mtime)), source="library"))
    return out


def result_dir(rid):
    if rid.startswith("lib-"):
        d = LIB / rid[4:]
        return d if d.parent == LIB and d.is_dir() else None              # only folders that library() lists
    d = JOBS / rid / "result"
    return d if re.fullmatch(r"[0-9a-f]{12}", rid) and d.is_dir() else None


PRIO = ["FINISH", "WICKET", "SIX", "FOUR", "MILESTONE", "NEAR", "FIRST", "DECISION", "REPLAY", "RESULT"]
LABEL = {"FINISH": "Match finish", "WICKET": "Wicket", "SIX": "Six", "FOUR": "Four", "MILESTONE": "Fifty", "NEAR": "Near miss",
         "FIRST": "First ball", "DECISION": "Decision", "REPLAY": "Replay", "RESULT": "Result"}


def moment(kind):
    parts = [p for p in str(kind).split("+") if p]
    keys = []
    for p in parts:
        k = next((x for x in PRIO if p.startswith(x)), None)
        if k and k not in keys: keys.append(k)
    keys.sort(key=PRIO.index)
    main = keys[0] if keys else "OTHER"
    return dict(main=main, label=LABEL.get(main, str(kind).title()), tags=[LABEL[k] for k in keys[1:]])


def clean(v):
    if v is None or (isinstance(v, float) and v != v): return ""
    return v


def clips(f, has_offset):
    if not f: return []
    C = pd.read_csv(f, keep_default_na=False); out = []; t = 0.0
    for r in C.to_dict("records"):
        dur = float(r["end_s"]) - float(r["start_s"]); rs = float(r["reel_start"]) if has_offset and r.get("reel_start", "") != "" else t
        m = moment(r.get("kind", ""))
        out.append(dict(reel_t=round(rs, 2), dur=round(dur, 2), src_t=round(float(r["start_s"]), 1), kind=m["main"], label=m["label"], tags=m["tags"],
                        over=str(clean(r.get("over", ""))).split(",")[0], team=clean(r.get("team", "")), score=clean(r.get("score", "")),
                        batter=str(clean(r.get("batter", ""))).title(), bowler=str(clean(r.get("bowler", ""))).title(),
                        out_batter=str(clean(r.get("out_batter", ""))).title(), shot=str(clean(r.get("shot", ""))).title(),
                        p_shot=clean(r.get("p_shot", "")), bowl_type=str(clean(r.get("bowl_type", ""))).lower(), p=clean(r.get("p", ""))))
        t = rs + dur
    return out


NOT_BOWLER = re.compile(r"^(FOURS?|SIX(ES)?|RUNS?|TIMELINE|RECENT FORM|CURRENT.*|PARTNERSHIP|PROJECTED.*|TITANS|.*RUN RATE.*|REQ.*|NEED.*|EXTRAS|BOUNDAR.*|DOTS?|OVERS?|)$")
PHASES = [("Powerplay (1-6)", 0, 36), ("Middle (7-15)", 36, 90), ("Death (16-20)", 90, 999)]


def ball_table(ev):
    """score-bar events -> one row per update with batting team, over, bowler (cleaned), runs, wicket, legal balls."""
    E = pd.read_csv(ev, keep_default_na=False); E = E[~E.over.astype(str).str.contains("x|final")].copy()
    E["ov"] = E.over.astype(str).str.split(".").str[0].apply(lambda x: int(x) if x.isdigit() else -1)
    E["bowler"] = E.bowler.astype(str).str.strip().str.replace(r"\s+IMP$", "", regex=True)
    ok = ~E.bowler.str.match(NOT_BOWLER)
    best = E[ok].groupby(["team", "ov"]).bowler.agg(lambda x: x.value_counts().index[0])   # one bowler per over
    E["bowler_c"] = [best.get((t, o), "") for t, o in zip(E.team, E.ov)]
    E["balls"] = pd.to_numeric(E.balls, errors="coerce")
    for c in ("d_runs", "d_wkts", "d_balls"): E[c] = pd.to_numeric(E[c], errors="coerce").fillna(0).astype(int)
    E["k"] = E.kind.astype(str)
    return E


def stats(d):
    S = {}
    ev = next(d.glob("*_scorebar_events.csv"), None); st = next(d.glob("*_shot_types.csv"), None)
    T = pd.read_csv(st, keep_default_na=False) if st else None
    E = ball_table(ev) if ev else None
    if E is not None and len(E):
        order = list(E.sort_values("t_update").team.drop_duplicates()); teams = []
        for team in order:
            g = E[E.team == team]
            sc = g.score.astype(str).str.extract(r"(\d+)-(\d+)").astype(float).dropna()
            worm = [[int(bb), int(r)] for bb, r in zip(g.balls.loc[sc.index], sc[0]) if bb == bb]
            runs, wk = (int(sc[0].iloc[-1]), int(sc[1].iloc[-1])) if len(sc) else (0, 0)
            legal = int(g.balls.max()) if g.balls.notna().any() else 0
            per_over = g.groupby("ov").d_runs.sum(); best = per_over.idxmax() if len(per_over) else None
            phases = []
            for name, lo, hi in PHASES:
                q = g[(g.balls > lo) & (g.balls <= hi)]
                if len(q): phases.append(dict(phase=name, runs=int(q.d_runs.sum()), wickets=int(q.d_wkts.sum()), balls=int(q.d_balls.sum())))
            fours, sixes = int((g.k == "FOUR").sum()), int((g.k == "SIX").sum())
            teams.append(dict(team=team, score=str(g.score.iloc[-1]), runs=runs, wickets=wk, overs=str(g.over.iloc[-1]), balls=legal,
                              run_rate=round(runs / legal * 6, 2) if legal else 0, fours=fours, sixes=sixes,
                              boundary_pct=round((4 * fours + 6 * sixes) / runs * 100) if runs else 0,
                              dots=int(((g.d_runs == 0) & (g.d_balls >= 1) & (g.d_wkts == 0)).sum()),
                              extras=int(g[(g.d_balls == 0)].d_runs.sum()),
                              best_over=dict(over=int(best) + 1, runs=int(per_over.max())) if best is not None else None,
                              phases=phases, fifties=sorted({str(x).title() for x in g.milestone_batter if x}), worm=worm))
        S["teams"] = teams
        # bowling: the bowler belongs to the side NOT batting
        bow = []
        for team in order:
            g = E[(E.team == team) & (E.bowler_c != "")]
            other = next((t for t in order if t != team), "")
            for name, q in g.groupby("bowler_c"):
                lb = int(q.d_balls.sum()); r = int(q.d_runs.sum())
                bow.append(dict(team=other, bowler=name.title(), balls=lb, overs=f"{lb // 6}.{lb % 6}", runs=r, wickets=int(q.d_wkts.sum()),
                                econ=round(r / lb * 6, 2) if lb else None, dots=int(((q.d_runs == 0) & (q.d_balls >= 1) & (q.d_wkts == 0)).sum()),
                                fours=int((q.k == "FOUR").sum()), sixes=int((q.k == "SIX").sum()), first=float(q.t_update.min())))
        S["bowling"] = sorted(bow, key=lambda x: (order.index(x["team"]) if x["team"] in order else 9, x["first"]))
    if T is not None:
        T = T.sort_values("t_deliv").reset_index(drop=True)
        S["balls"] = len(T)
        S["shots"] = {k.title(): int(v) for k, v in T.shot[T.shot != ""].value_counts().items()}
        S["bowl"] = {k.lower(): int(v) for k, v in T.bowl_type[T.bowl_type != ""].value_counts().items()}
        # each detected ball -> the first score-bar update after it (same ball): runs, wicket, team, bowler
        rows = []
        if E is not None and len(E):
            U = E.sort_values("t_update").reset_index(drop=True); used = set(); j = 0
            for r in T.itertuples():
                while j < len(U) and U.t_update[j] <= r.t_deliv: j += 1
                if j < len(U) and U.t_update[j] - r.t_deliv <= 90 and j not in used:
                    u = U.loc[j]; used.add(j)
                    rows.append(dict(shot=str(r.shot).title(), bowl=str(r.bowl_type).lower(), team=u.team, bowler=u.bowler_c.title(),
                                     runs=int(u.d_runs), wkt=int(u.d_wkts), legal=int(u.d_balls >= 1), k=u.k))
        J = pd.DataFrame(rows)
        if len(J):
            S["shot_table"] = J.to_dict("records")
            # bowler type = majority of the pace/spin model over his balls
            bt = J[J.bowler != ""].groupby("bowler").bowl.agg(lambda x: x.value_counts().index[0]).to_dict()
            for b_ in S.get("bowling", []): b_["type"] = bt.get(b_["bowler"], "")
    return S


def result(rid):
    d = result_dir(rid)
    if not d: return None
    m1 = next(d.glob("*_clips_mode1.csv"), None); m2 = next(d.glob("*_clips_mode2.csv"), None)
    r1 = next(d.glob("*_Mode1_*.mp4"), None); r2 = next(d.glob("*_Mode2_*.mp4"), None)
    R = dict(id=rid, name=d.name.replace("_kaggle", "").replace("_", " ") if rid.startswith("lib-") else jload(rid)["name"],
             reels={}, stats=stats(d))
    if r1: R["reels"]["mode1"] = dict(url=f"/media/{rid}/{r1.name}", title="With score bar (Mode 1)", clips=clips(m1, True))
    if r2: R["reels"]["mode2"] = dict(url=f"/media/{rid}/{r2.name}", title="Pictures only (Mode 2)", clips=clips(m2, False))
    return R


def clip_file(rid, mode, i):
    """one key moment as its own mp4, cut from the reel (stream copy, cached)."""
    R = result(rid)
    if not R or mode not in R["reels"] or not (0 <= i < len(R["reels"][mode]["clips"])): return None
    c = R["reels"][mode]["clips"][i]; d = result_dir(rid); reel = d / R["reels"][mode]["url"].rsplit("/", 1)[1]
    slug = lambda x: re.sub(r"[^A-Za-z0-9]+", "_", str(x)).strip("_")
    out = CACHE / rid / mode / f"{i:03d}_{slug(c['label'])}{'_' + slug(c['over']) if c['over'] else ''}{'_' + slug(c['shot']) if c['shot'] else ''}.mp4"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        ff = str(next((ROOT / ".venv/lib").glob("python*/site-packages/imageio_ffmpeg/binaries/ffmpeg-*"), None) or shutil.which("ffmpeg"))
        tmp = out.with_suffix(".tmp.mp4")
        subprocess.run([ff, "-v", "error", "-y", "-ss", f"{c['reel_t']:.3f}", "-i", str(reel), "-t", f"{c['dur']:.3f}", "-c", "copy",
                        "-avoid_negative_ts", "make_zero", "-movflags", "+faststart", str(tmp)], check=True)
        tmp.replace(out)
    return out


def thumb_file(rid, mode, i):
    f = clip_file(rid, mode, i)
    if not f: return None
    out = f.with_suffix(".jpg")
    if not out.exists():
        ff = str(next((ROOT / ".venv/lib").glob("python*/site-packages/imageio_ffmpeg/binaries/ffmpeg-*"), None) or shutil.which("ffmpeg"))
        dur = result(rid)["reels"][mode]["clips"][i]["dur"]
        subprocess.run([ff, "-v", "error", "-y", "-ss", f"{dur / 3:.2f}", "-i", str(f), "-frames:v", "1", "-vf", "scale=480:-2", "-q:v", "4", str(out)], check=True)
    return out


# ------------------------------------------------------------------ HTTP
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def send_json(self, obj, code=200):
        b = json.dumps(obj).encode(); self.send_response(code)
        self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        self.dl_name = None; u = urlparse(self.path); p = unquote(u.path)
        if p in ("/", "/index.html"): return self.send_file(APP / "static/index.html")
        if p.startswith("/static/"):
            f = (APP / "static" / p[8:]).resolve()
            return self.send_file(f) if f.is_relative_to(APP / "static") else self.send_error(404)
        if p == "/api/library": return self.send_json(library())
        if p.startswith("/api/jobs/"):
            j = jload(p.split("/")[3]) if re.fullmatch(r"[0-9a-f]{12}", p.split("/")[3]) else None
            return self.send_json(dict(j, stages=STAGES, now=time.time())) if j else self.send_error(404)
        if p.startswith("/api/result/"):
            r = result(p.split("/")[3]); return self.send_json(r) if r else self.send_error(404)
        if p.startswith("/clip/") or p.startswith("/thumb/"):           # /clip/<rid>/<mode>/<i> , /thumb/<rid>/<mode>/<i>
            parts = p.split("/")
            if len(parts) != 5 or not parts[4].isdigit(): return self.send_error(404)
            try: f = (clip_file if parts[1] == "clip" else thumb_file)(parts[2], parts[3], int(parts[4]))
            except Exception: return self.send_error(500)
            if not f: return self.send_error(404)
            self.dl_name = f.name if "dl=1" in u.query else None; return self.send_file(f)
        if p.startswith("/media/"):
            _, _, rid, name = p.split("/", 3); d = result_dir(rid)
            f = (d / name) if d and "/" not in name else None
            return self.send_file(f) if f and f.is_file() else self.send_error(404)
        self.send_error(404)

    def do_POST(self):
        u = urlparse(self.path)
        if u.path != "/api/upload": return self.send_error(404)
        q = parse_qs(u.query); fname = Path(unquote(self.headers.get("X-Filename", "video.ts"))).name
        ext = Path(fname).suffix.lower()
        if ext not in (".ts", ".mp4", ".mkv", ".mov", ".m2ts", ".avi", ".webm"): return self.send_json(dict(error="unsupported file type " + ext), 400)
        n = int(self.headers.get("Content-Length", 0))
        if n <= 0: return self.send_json(dict(error="empty upload"), 400)
        name = (q.get("name", [""])[0].strip() or Path(fname).stem)[:80]
        jid = uuid.uuid4().hex[:12]; d = JOBS / jid; (d / "input").mkdir(parents=True)
        video = d / "input" / ("video" + ext); left = n
        with open(video, "wb") as f:
            while left > 0:
                b = self.rfile.read(min(8 << 20, left))
                if not b: break
                f.write(b); left -= len(b)
        if left: shutil.rmtree(d, ignore_errors=True); return self.send_json(dict(error="upload interrupted"), 400)
        out_name = re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_") or "match"
        job = dict(id=jid, name=name, file=fname, video=str(video), kfile=f"upload_{jid}{ext}", out_name=out_name,
                   created=time.strftime("%Y-%m-%d %H:%M"), stage="uploaded", stage_t=time.time(), log=[])
        jsave(job); jlog(job, f"received {fname} ({n / 1e9:.2f} GB)"); enqueue(jid)
        self.send_json(dict(id=jid))

    def send_file(self, f):
        if not f or not Path(f).is_file(): return self.send_error(404)
        size = f.stat().st_size; ctype = mimetypes.guess_type(str(f))[0] or "application/octet-stream"
        rng = re.match(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
        a, b = 0, size - 1
        if rng and (rng.group(1) or rng.group(2)):
            if rng.group(1): a = int(rng.group(1)); b = int(rng.group(2)) if rng.group(2) else size - 1
            else: a = max(0, size - int(rng.group(2)))
            b = min(b, size - 1)
            if a > b: self.send_response(416); self.send_header("Content-Range", f"bytes */{size}"); self.end_headers(); return
            self.send_response(206); self.send_header("Content-Range", f"bytes {a}-{b}/{size}")
        else: self.send_response(200)
        self.send_header("Content-Type", ctype); self.send_header("Accept-Ranges", "bytes")
        if getattr(self, "dl_name", None): self.send_header("Content-Disposition", f'attachment; filename="{self.dl_name}"'); self.send_header("Content-Length", str(b - a + 1))
        if ctype.startswith("text/html"): self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        try:
            with open(f, "rb") as fh:
                fh.seek(a); left = b - a + 1
                while left > 0:
                    chunk = fh.read(min(1 << 20, left))
                    if not chunk: break
                    self.wfile.write(chunk); left -= len(chunk)
        except (BrokenPipeError, ConnectionResetError): pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=8790); ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args()
    threading.Thread(target=worker, daemon=True).start()
    for d in sorted(JOBS.iterdir()):                                   # resume unfinished jobs after a restart
        j = jload(d.name) if d.is_dir() and not d.name.startswith("_") else None
        if j and j["stage"] != "done" and not j.get("error"):
            if j["stage"] == "waiting for Kaggle" and not j.get("pushed_t"): j["stage"] = "uploaded"; jsave(j)   # stopped before the push
            enqueue(j["id"])
    print(f"Cricket Highlights app on http://{a.host}:{a.port}", flush=True)
    ThreadingHTTPServer((a.host, a.port), Handler).serve_forever()
