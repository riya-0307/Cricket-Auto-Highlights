# Kaggle GPU jobs

Each file is one Kaggle notebook (script type) that runs on 2 × Tesla T4. They read the pipeline code and models from
a Kaggle dataset made from this repo (`highlight_app.tar.gz`) and the match videos from a private dataset.

| Job | What it does | Used for |
|---|---|---|
| `full_kaggle.py` | **The full pipeline** on one or more matches: decode, EasyOCR, TransNetV2, features, Mode 1, Mode 2, shot type, pace/spin, captions, both reels | Production; the web app pushes this job for every upload |
| `ocr_kaggle.py` | EasyOCR in place of Apple Vision on all 10 matches, with accuracy | BRD section 6 (OCR choice) |
| `final_kaggle.py` | Trains the shipped batting-shot model (RTMPose-l → GCN-TCN, 6 shots) | `models/shot_pose.pt` |
| `pose3_kaggle.py` | Pose model variants (RTMPose-m vs -l, 6 vs 8 shots) | Model choice |
| `pub_kaggle.py` | Does the public CricShot10 set help the shot model? | Model choice |
| `smoke_v1_kaggle.py` | Shot-type v1 smoke test and pace/spin training | `models/shot_heads.pt` |
| `asr_kaggle.py` | Commentary speech-to-text (faster-whisper) on 10 matches | Wicket-word test (rejected) |

Push one with the Kaggle CLI from a folder holding the script and a `kernel-metadata.json` (see `webapp/server.py`
for the metadata it writes). Kaggle's free tier allows 2 GPU jobs at a time and 30 GPU-hours a week.
