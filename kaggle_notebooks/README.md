# Kaggle GPU jobs

Each file is one Kaggle notebook (script type) that runs on 2 × Tesla T4. The pipeline code lives **inside the
notebook**: `build_notebook.py` copies the repo's `.py` files into the job's `CODE = {}` line before pushing. Kaggle
datasets hold only data and weights: `highlight-models` (the 5 production `.pt` files), `mode2-train-data` (Mode 2
features and labels), and the private match videos. Older jobs (below the full pipeline) still read the code from
the earlier `highlight_app.tar.gz` dataset.

```
python build_notebook.py full_kaggle.py /tmp/kfull riya192/<slug> "<title>" riya192/ipl-match-videos riya192/highlight-models --code ALL
kaggle kernels push -p /tmp/kfull
```

| Job | What it does | Used for |
|---|---|---|
| `full_kaggle.py` | **The full pipeline** on one or more matches: decode, EasyOCR, TransNetV2, features, Mode 1, Mode 2, shot type, pace/spin, captions, both reels | Production; the web app pushes this job for every upload |
| `ocr_kaggle.py` | EasyOCR in place of Apple Vision on all 10 matches, with accuracy | BRD section 6 (OCR choice) |
| `final_kaggle.py` | Trains the shipped batting-shot model (RTMPose-l → GCN-TCN, 6 shots) | `models/shot_pose.pt` |
| `pose3_kaggle.py` | Pose model variants (RTMPose-m vs -l, 6 vs 8 shots) | Model choice |
| `pub_kaggle.py` | Does the public CricShot10 set help the shot model? | Model choice |
| `smoke_v1_kaggle.py` | Shot-type v1 smoke test and pace/spin training | `models/shot_heads.pt` |
| `mode2_segment_kaggle.py` | Mode 2 ball-start settings (gap 20/15/12 s × keep first/best) on val + test | R-M1 change, 21 Dec (wickets 28 → 29 / 35) |
| `mode2_wicket_kaggle.py` | Retrains the Mode 2 moment model on 6 or 8 matches, 3 seeds | Test: no wicket gain (not adopted) |
| `asr_kaggle.py` | Commentary speech-to-text (faster-whisper) on 10 matches | Wicket-word test (rejected) |

Push one with the Kaggle CLI from a folder holding the script and a `kernel-metadata.json` (see `webapp/server.py`
for the metadata it writes). Kaggle's free tier allows 2 GPU jobs at a time and 30 GPU-hours a week.
