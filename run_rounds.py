"""QA AGENT: run test rounds 1-3 (configs/round*.json) on a work dir, collect all test results -> rounds.json"""
import sys, json, subprocess, re
from pathlib import Path
H = Path(__file__).resolve().parent; W = Path(sys.argv[1]); out = Path(sys.argv[2]); PY = sys.executable
comm = [str(H / "data/events_MI.csv"), str(H / "data/events_RCB.csv")] if len(sys.argv) < 4 else sys.argv[3].split(",")
res = {}
for r in (1, 2, 3):
    clips = W / f"clips_round{r}.csv"
    o = subprocess.run([PY, str(H / "rules.py"), str(W), "--cfg", str(H / f"configs/round{r}.json"), "--out", str(clips)], capture_output=True, text=True, check=True).stdout
    m = re.search(r"(\d+) events -> (\d+) clips, ([\d.]+) min; delivery found (\d+)%", o)
    j = W / f"qa_round{r}.json"
    subprocess.run([PY, str(H / "eval_reel.py"), str(W), str(clips), "--json", str(j), "--nearmiss", str(H / "data/near_miss_truth.csv")]
                   + (["--comm", *comm] if comm and comm[0] else []), capture_output=True, check=True)
    d = json.load(open(j)); d.update(events=int(m.group(1)), clips=int(m.group(2)), delivery_found=int(m.group(4)) / 100, clips_file=str(clips))
    res[f"round{r}"] = d
res["clips_file"] = res["round3"]["clips_file"]
json.dump(res, open(out, "w"), indent=1)
for k in ["events", "clips", "delivery_found", "T6_delivery_in_clip", "T7_outcome_in_clip", "T8_ad_studio_share", "T9_edges_on_cut",
          "T10_duration_min", "EV_events_in_reel", "T3r_commentary_events_in_reel", "T16_near_miss_recall"]:
    print(f"{k:32s}", "  ".join(f"{res[f'round{r}'].get(k, float('nan')):8.3f}" for r in (1, 2, 3)))
