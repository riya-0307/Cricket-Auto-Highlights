# Cricket auto-highlights

Turns a cricket broadcast into highlight reels of every key moment, in two modes:
**Mode 1** reads the score bar (OCR); **Mode 2** never reads it (frame classifier: delivery model + moment classifier).
Each clip is captioned with the moment, the batting shot (pose model) and pace/spin.

- **Project overview, pipeline diagram, models and results:** [`docs/BRD_Cricket_Auto_Highlights.pdf`](docs/BRD_Cricket_Auto_Highlights.pdf) (**BRD v3.0**)
- QA reports: `reports/v2_report/` (blind test), `reports/mode2_keyword_rule/`, `reports/shot_type/`

## Setup

The scripts expect a Python virtual environment **one folder above** this repo (`../.venv`), and use the ffmpeg
binary that ships with `imageio-ffmpeg`:

```bash
mkdir cricket && cd cricket
git clone <this repo> highlight
python3 -m venv .venv && .venv/bin/pip install -r highlight/requirements.txt
```

Match videos, working folders (`work/`), OCR/pose caches and training-only models are not in the repo.
On a Mac, build the Apple Vision text reader once: `swiftc -O tools/ocr.swift -o tools/ocr`
(`tools/pdfpages.swift` the same way, for PDF previews).

## Web app (upload a video, get reels, key moments and stats)

```bash
.venv/bin/python highlight/webapp/server.py --port 8790 --host 0.0.0.0
```

The server sends each upload to a Kaggle GPU job (`kaggle_notebooks/full_kaggle.py`) and needs a Kaggle account in
`~/.kaggle/kaggle.json`. A full T20 broadcast takes about 2¼ hours on 2 × T4.

## Inputs and outputs

| Folder | What is in it |
|---|---|
| `inputs/commentary/<match>/` | Full ball-by-ball commentary (Cricbuzz, one PDF per innings) for the 10 IPL 2026 matches; parsed into `data/full/*.csv` |
| `outputs/<match>/` | Results per match: `*_clips_mode1.csv` / `*_clips_mode2.csv` (every clip: source time, moment, over.ball, batter, bowler, shot, pace/spin, caption), `*_scorebar_events.csv` (ball-by-ball score read from the score bar), `*_shot_types.csv`, run logs, QA report PDFs |
| `outputs/*.pdf` | BRD versions and the QA report |

**Videos are not in git** (GitHub's 100 MB file limit, and IPL footage is copyrighted). They are in private
Kaggle datasets, visible only to the account owner and people it is shared with:

- Match broadcasts (10 full matches, ~36 GB): <https://www.kaggle.com/datasets/riya192/ipl-match-videos>
- Highlight reels (the final Mode 1 / Mode 2 reels for each match in `outputs/`, ~4.6 GB): <https://www.kaggle.com/datasets/riya192/cricket-highlight-reels>

## Kaggle GPU jobs

See [`kaggle_notebooks/README.md`](kaggle_notebooks/README.md).

## Run on a new match

```bash
cd highlight
../.venv/bin/python run_match.py --video "<full match .ts/.mp4>" --name <match_id> --out "<output folder>" \
    [--comm data/events_<team1>.csv data/events_<team2>.csv] [--cut extended|short]
```

- Commentary is optional: it is only used to score the run (T-3 to T-5). To make it from a saved Cricbuzz
  "Highlights" page (one per innings): `python parse_commentary.py page.html --team MI --out data/events_MI.csv`.
- Each stage is skipped when its output exists in `work/<match_id>/`, so a failed run resumes.
- Score-bar crop box is set for the IPL 2026 graphic (`--bar-crop 1920:105:0:945` at 1080p). Another broadcaster
  needs a new crop and a check of the score-bar rules (BRD 6.4).

## Run both modes on a full match (v2.1)

`work/queue_test.sh` is the end-to-end script used for the blind test: copy from Google Drive (the Drive app must be
running), decode, score-bar OCR, features, graphics OCR, TransNetV2, Mode 1 rules (`rules.py --cut extended`),
Mode 2 (`mode2.run_range`), and both reels with `render.py`. About 2 h per 5-hour broadcast on an M4 laptop.

Mode 2 alone on any work dir with `feats_effb0.npz`, `shots.csv`, `gfx.jsonl`:

```bash
../.venv/bin/python -c "import sys; sys.path.insert(0,'.'); import mode2 as M; from pathlib import Path; \
  C,n = M.run_range(Path('work/<id>')); C.to_csv('work/<id>/clips_mode2.csv', index=False)"
```

Switches (environment): `M2_WKRULE=0` turns off the wicket gap rule (BRD R-M8); `M2_GFX=0` drops graphics OCR;
`M2_NEWBAT=1` adds the new-batter card input (rejected); `M2_OUTCOME=<path>` picks another moment model.
Models used for the blind test are frozen in `models/frozen_v2_20261208/`.

Scoring against full commentary: `parse_full_commentary.py <pdf> --team X --out data/full/<id>_X.csv --events ...`,
then `eval_full.py` (Mode 1, every ball), `eval_windows.py` (Mode 1, 10-min windows), `mode2.py eval_windows` (Mode 2).

## Agents (one script each)

| Agent | Script | Output |
|---|---|---|
| Orchestrator | `run_match.py` | runs everything below |
| Ingest | (ffmpeg inside `run_match.py`) | bar crops 1 fps, frames 2 fps, 48x27 @fps, 16 kHz audio |
| Scoreboard | `tools/ocr` (Apple Vision, Swift) + `scorebar.py` | `scorebar_events.csv`, `overlays.csv`, `result.json` |
| Shots | `shots_transnet.py` (TransNetV2) | `shots.csv` |
| Vision | `train_views.py` (EfficientNet-B0), `classify_views.py` | `views.csv` |
| Audio | `audio_excite.py` | `audio.csv` |
| Commentary | `parse_commentary.py` | `data/events_*.csv` (ground truth) |
| Rules | `rules.py` + `configs/round3.json` (`round3_short.json` for the short cut) | `clips_<cut>.csv` |
| Render | `render.py` | MP4 |
| Mode 2 | `delivery_model.py` (M9 ball starts), `mode2.py` (M13 moment classifier, rules R-M1..R-M8) | `clips_mode2.csv` |
| Shot type | `shot_clips2.py` (Faster R-CNN batter crop), `shot_pose.py` (RTMPose-l → GCN-TCN), `shot_type.py` (pace/spin) | `shot_types.csv` |
| Captions | `annotate.py` | `clips_*_annotated.csv` |
| QA | `eval_full.py`, `eval_windows.py`, `eval_events.py`, `eval_reel.py`, `run_rounds.py`, `make_report.py`, `report_charts.py` | QA JSON + PDF report |

Helpers: `md2pdf.py` (Markdown to PDF), `sheet.py` (contact sheet of any time range), `tools/pdfpages` (PDF page preview),
`build_viewset.py` (training images from the earlier frame-classifier labels, not in this repo).

## Models (in `models/`)

| File | Model | Use |
|---|---|---|
| `efficientnet_b0.pt` | EfficientNet-B0, 12 camera views | picture features (both modes) |
| `delivery_gru.pt` | GRU | Mode 2 ball starts |
| `outcome_gru.pt` | GRU + attention | Mode 2 moment (four / six / wicket / near-miss) |
| `shot_pose.pt` | GCN-TCN on RTMPose-l keypoints | batting shot (6 classes) |
| `shot_heads.pt` | DINOv2-small + BiGRU | pace / spin |

TransNetV2 weights ship with the `transnetv2-pytorch` package (CPU only on Apple silicon: conv3d is not on MPS).
RTMPose and the Faster R-CNN person detector download their pretrained weights on first use.
