# Highlights QA Report: RCB vs MI, IPL 2026 Match 54

| | |
|---|---|
| Match | Royal Challengers Bengaluru vs Mumbai Indians, 54th Match, IPL 2026, Raipur, 10 May 2026 |
| Result | **RCB won by 2 wickets off the last ball** (MI 166-7, RCB 167-8). Read from the broadcast's own result graphic |
| Input | Full broadcast, 4 h 18 min, 1080p25 (3.9 GB .ts) + Cricbuzz highlights pages for both innings |
| Output | `RCB_vs_MI_Highlights_Extended.mp4` (15.2 min, 71 clips) and `RCB_vs_MI_Highlights_Short.mp4` (7.4 min) |
| Rules version | BRD v1.1 (after 3 test rounds) |
| Verdict | **All blocking tests pass on this match.** Blind test on 2 more matches is the remaining gate (BRD T-15) |
| Date | 7 Dec 2026 |

## 1. Summary for the reader in a hurry

- **Every wicket, six, four and fifty is in the reel**: 53 of 53 commentary events found from the score bar alone, 0 false events.
- **Every clip that shows a scoring event starts on the delivery and ends after the outcome** (T-6 100%, T-7 100%).
- **Adverts and studio:** 1.1% of the reel (limit 3%).
- **The last-ball finish**, which never appears on the score bar, is found from the result graphic and cut as two clips: the final delivery, then the decision and celebration.
- **Near-misses:** 4 of 5 found (the dropped sitter and 3 DRS reviews), from the broadcaster's own overlays. Audio excitement, the first idea, does not work in an IPL ground (section 5.3).
- **What still fails:** the view classifiers (EfficientNet / MobileNet) are weak on our older validation labels (~55% accuracy). They are good enough to place clip starts here, but they are the first thing to improve (section 7).

![Run worm of both innings with every wicket and six the pipeline found.](charts/worm.png)

## 2. What was delivered

| File | What it is |
|---|---|
| `RCB_vs_MI_Highlights_Extended.mp4` | Extended highlights, 15.2 min, every P1-P3 event (BRD R-D1) |
| `RCB_vs_MI_Highlights_Short.mp4` | Short cut, 7.4 min: wickets, sixes, fifties, finish; no replays (R-D2) |
| `BRD_Cricket_Auto_Highlights.pdf` | The requirements, rules and test plan (v1.1) |
| `RCB_vs_MI_events.csv` | Every ball event read from the score bar: over, kind, score, source time |
| `RCB_vs_MI_clips_extended.csv`, `RCB_vs_MI_clips_short.csv` | Every clip of each cut: source in/out, reel time, event, over |
| `Highlights_QA_Report.pdf` | This report |
| `highlight/` (in the project) | The pipeline: one command per match, `run_match.py` |

## 3. Reel contents (extended cut)

Reel time = position in the highlight video; source = time in the full broadcast. Names come from the commentary.

| Reel | Team | Over | Event | Batter | Bowler | Source | Len |
|---|---|---|---|---|---|---|---|
| 0:00 | MI | 0.1 | First ball |  |  | 0:04:02 | 6s |
| 0:05 | MI | 1.1 | Wicket | Ryan Rickelton | Bhuvneshwar Kumar | 0:09:27 | 10s |
| 0:16 | MI | 1.1 | replay |  |  | 0:09:47 | 8s |
| 0:24 | MI | 1.2 | Four | Rohit Sharma | Josh Hazlewood | 0:10:07 | 10s |
| 0:33 | MI | 1.5 | Six | Rohit Sharma | Josh Hazlewood | 0:12:12 | 14s |
| 0:47 | MI | 1.6 | Six | Rohit Sharma | Josh Hazlewood | 0:12:57 | 9s |
| 0:56 | MI | 2.4 | Four | Rohit Sharma | Bhuvneshwar Kumar | 0:16:44 | 10s |
| 1:05 | MI | 2.5 | Wicket | Rohit Sharma | Bhuvneshwar Kumar | 0:17:21 | 10s |
| 1:15 | MI | 2.6 | Wicket | Suryakumar Yadav | Bhuvneshwar Kumar | 0:19:43 | 12s |
| 1:28 | MI | 2.6 | replay | Suryakumar Yadav | Bhuvneshwar Kumar | 0:20:06 | 5s |
| 1:33 | MI | 3.5 | Four | Naman Dhir | Josh Hazlewood | 0:24:41 | 10s |
| 1:42 | MI | 4.5 | Four | Naman Dhir | Bhuvneshwar Kumar | 0:29:07 | 11s |
| 1:53 | MI | 5.1 | Four | Tilak Varma | Rasikh Salam Dar | 0:31:16 | 15s |
| 2:08 | MI | 5.3 | Four | Naman Dhir | Rasikh Salam Dar | 0:32:50 | 11s |
| 2:19 | MI | 5.5 | Dropped catch | Tilak Varma | Rasikh Salam Dar | 0:34:20 | 8s |
| 2:27 | MI | 5.5 | drop replay | Tilak Varma | Rasikh Salam Dar | 0:34:56 | 14s |
| 2:42 | MI | 8.4 | Six | Naman Dhir | Suyash Sharma | 0:50:00 | 15s |
| 2:57 | MI | 10.1 | Six | Naman Dhir | Romario Shepherd | 0:59:15 | 13s |
| 3:10 | MI | 11.2 | Six | Tilak Varma | Krunal Pandya | 1:04:35 | 13s |
| 3:23 | MI | 12.1 | Four | Naman Dhir | Rasikh Salam Dar | 1:07:38 | 11s |
| 3:34 | MI | 12.2 | Four | Naman Dhir | Rasikh Salam Dar | 1:08:16 | 5s |
| 3:39 | MI | 12.3 | Wicket + replay | Naman Dhir | Rasikh Salam Dar | 1:09:03 | 16s |
| 3:55 | MI | 12.6 | Four | Will Jacks | Rasikh Salam Dar | 1:12:14 | 10s |
| 4:05 | MI | 13.3 | Six | Tilak Varma | Suyash Sharma | 1:14:35 | 15s |
| 4:20 | MI | 15.2 | Wicket + replay | Will Jacks | Romario Shepherd | 1:24:32 | 20s |
| 4:40 | MI | 15.6 | Four | Raj Bawa | Romario Shepherd | 1:31:04 | 12s |
| 4:52 | MI | 16.2 | Four + Fifty | Tilak Varma | Rasikh Salam Dar | 1:32:41 | 18s |
| 5:10 | MI | 17.2 | Four | Tilak Varma | Bhuvneshwar Kumar | 1:37:44 | 12s |
| 5:22 | MI | 17.6 | Wicket + replay | Tilak Varma | Bhuvneshwar Kumar | 1:40:08 | 18s |
| 5:40 | MI | 18.6 | Wicket + replay | Raj Bawa | Josh Hazlewood | 1:47:08 | 16s |
| 5:56 | MI | 19.6 | DRS review | Deepak Chahar | Rasikh Salam Dar | 1:51:44 | 10s |
| 6:06 | MI | 19.6 | review decision | Deepak Chahar | Rasikh Salam Dar | 1:52:05 | 14s |
| 6:19 | RCB | 0.1 | Four + First ball | Jacob Bethell | Deepak Chahar | 2:08:56 | 7s |
| 6:27 | RCB | 0.2 | Four | Jacob Bethell | Deepak Chahar | 2:09:31 | 8s |
| 6:35 | RCB | 0.4 | Wicket | Virat Kohli | Deepak Chahar | 2:11:41 | 17s |
| 6:51 | RCB | 0.4 | replay | Virat Kohli | Deepak Chahar | 2:12:12 | 8s |
| 6:59 | RCB | 0.6 | Four | Devdutt Padikkal | Deepak Chahar | 2:13:54 | 11s |
| 7:10 | RCB | 2.5 | Six | Devdutt Padikkal | Deepak Chahar | 2:22:05 | 12s |
| 7:23 | RCB | 2.6 | Wicket + replay | Devdutt Padikkal | Deepak Chahar | 2:22:58 | 19s |
| 7:42 | RCB | 4.3 | Four | Rajat Patidar | Deepak Chahar | 2:31:20 | 9s |
| 7:51 | RCB | 5.1 | Wicket + replay | Rajat Patidar | Corbin Bosch | 2:34:44 | 18s |
| 8:09 | RCB | 5.4 | Six | Krunal Pandya | Corbin Bosch | 2:38:32 | 12s |
| 8:21 | RCB | 8.4 | Four | Krunal Pandya | Will Jacks | 2:53:20 | 9s |
| 8:30 | RCB | 9.4 | Four | Krunal Pandya | AM Ghazanfar | 2:59:53 | 9s |
| 8:39 | RCB | 9.5 | DRS review | Krunal Pandya | AM Ghazanfar | 3:00:25 | 12s |
| 8:51 | RCB | 9.5 | review decision | Krunal Pandya | AM Ghazanfar | 3:00:57 | 14s |
| 9:05 | RCB | 10.2 | Four | Krunal Pandya | Raj Bawa | 3:04:34 | 11s |
| 9:16 | RCB | 11.2 | Six | Krunal Pandya | AM Ghazanfar | 3:09:20 | 12s |
| 9:28 | RCB | 12.1 | Wicket | Jacob Bethell | Corbin Bosch | 3:12:38 | 18s |
| 9:47 | RCB | 12.1 | replay | Jacob Bethell | Corbin Bosch | 3:13:09 | 8s |
| 9:55 | RCB | 13.3 | Six | Jitesh Sharma | Raj Bawa | 3:20:11 | 14s |
| 10:08 | RCB | 13.5 | Four | Krunal Pandya | Raj Bawa | 3:22:10 | 11s |
| 10:19 | RCB | 14.1 | Four | Jitesh Sharma | Jasprit Bumrah | 3:28:55 | 12s |
| 10:31 | RCB | 14.5 | Fifty | Krunal Pandya | Jasprit Bumrah | 3:32:02 | 14s |
| 10:45 | RCB | 15.1 | Six | Krunal Pandya | Corbin Bosch | 3:33:47 | 12s |
| 10:58 | RCB | 15.4 | Six | Jitesh Sharma | Corbin Bosch | 3:35:52 | 13s |
| 11:10 | RCB | 15.5 | Wicket + replay | Jitesh Sharma | Corbin Bosch | 3:36:41 | 20s |
| 11:30 | RCB | 15.6 | Wicket | Tim David | Corbin Bosch | 3:38:52 | 19s |
| 11:49 | RCB | 15.6 | replay | Tim David | Corbin Bosch | 3:39:22 | 8s |
| 11:57 | RCB | 17.3 | Six | Krunal Pandya | AM Ghazanfar | 3:51:33 | 16s |
| 12:14 | RCB | 17.5 | Six | Krunal Pandya | AM Ghazanfar | 3:53:13 | 13s |
| 12:27 | RCB | 17.6 | Wicket | Krunal Pandya | AM Ghazanfar | 3:54:42 | 30s |
| 12:57 | RCB | 17.6 | replay | Krunal Pandya | AM Ghazanfar | 3:55:20 | 8s |
| 13:05 | RCB | 17.6 | decision / walk-off | Krunal Pandya | AM Ghazanfar | 3:55:40 | 7s |
| 13:12 | RCB | 18.4 | DRS review | Romario Shepherd | Jasprit Bumrah | 3:58:58 | 12s |
| 13:24 | RCB | 18.4 | review decision | Romario Shepherd | Jasprit Bumrah | 3:59:26 | 14s |
| 13:38 | RCB | 19.3 | Wicket | Romario Shepherd | Raj Bawa | 4:08:59 | 15s |
| 13:53 | RCB | 19.3 | replay | Romario Shepherd | Raj Bawa | 4:09:25 | 8s |
| 14:01 | RCB | 19.4 | Six | Bhuvneshwar Kumar | Raj Bawa | 4:11:05 | 11s |
| 14:13 | RCB | final ball | Final ball |  |  | 4:13:52 | 35s |
| 14:48 | RCB | result | Result |  |  | 4:15:50 | 21s |

![Where the clips come from in the 4.3-hour broadcast.](charts/timeline.png)

## 4. Does the reel satisfy every BRD rule?

| Rule | Requirement | How the pipeline meets it | Evidence | Status |
|---|---|---|---|---|
| R-E1 | Every wicket | Score-bar wickets +1, both innings | 15/15 wickets found, 0 false; all in reel | PASS |
| R-E2 | Every six | Team total +6/+7 on one ball, or skipped-ball decomposition | 15/15 sixes found, 0 false | PASS |
| R-E3 | Every four (extended) | Team total +4/+5 on one ball; byes boundaries excluded | 21/21 fours found, 0 false | PASS |
| R-E4 | 50s / 100s with celebration | Batter crosses 50 on a +1..+6 step; clip +14 s | Tilak Varma 50 (16.2), Krunal Pandya 50 (14.5) | PASS |
| R-E5 | Near-misses | First sighting of DROPPED / REVIEW overlays | 4/5 (missed: boundary-catch dispute at RCB 17.2, no overlay) | PASS (T-16 ≥ 75%) |
| R-E6 | First balls, final ball, result | First state per innings; unscored last ball + result graphic | Both first balls; final ball + "RCB WIN BY 2 WICKETS" | PASS |
| R-E7 | Clusters kept whole | Merge < 3 s, cap before merge | e.g. Bhuvneshwar's 2.4-2.6 (four, two wickets) is one story | PASS |
| R-E8 | No ads / studio / dead balls | Only events selected; bar-less graphics frames measured | 1.1% ads/studio-like frames | PASS |
| R-C1 | Start on the delivery | Last delivery-view shot (first 2 s) before outcome | T-6 100%; delivery shot found for 99% of clips | PASS |
| R-C2 | End after reaction | t_eff + per-event timings | T-7 100% | PASS |
| R-C3 | Snap to cuts | Nearest TransNetV2 cut ±2.5 s | 84% of edges on a cut | PASS (≥ 80%) |
| R-C4 | One wicket replay | First bar-less cricket shots after the wicket, ≤ 8 s | Replay clips in reel for wickets | PASS |
| R-C6/7 | Merge, length bounds | 5-30 s per event, before merging | mean clip 12.8 s | PASS |
| R-C8/9 | Order, fades | Chronological; 0.4 s video fade at innings change; 0.25 s audio fades | Rendered | PASS |
| R-C10 | Two-beat near-misses | Delivery + overlay clip | 4 near-misses, each two beats | PASS |
| R-C11 | Referred / late wickets | Delivery clip + replay + decision beat when the update is > 30 s after the ball | Krunal Pandya 17.6: catch, TV replay, OUT | PASS |
| R-D1 | Extended budget | 12-16 s per event, ≤ 16 min | 15.2 min for 60 events = 15.2 s/event | PASS |
| R-D2 | Short cut | P1 only, no replays, never drop P1, ≤ 8 min | 7.4 min | PASS |
| R-D3 | Format | H.264 1080p25, AAC 48 kHz, faststart | ffprobe of output | PASS |
| R-D4 | Sidecars | events.csv, clips.csv | Delivered | PASS |

## 5. Test results

### 5.1 Event detection against the commentary (T-3, T-4, T-5)

| Team | Event | Found / truth | Recall | False events | Over exact |
|---|---|---|---|---|---|
| MI | Wicket | 7/7 | 100% | 0 | 86% |
| MI | Six | 6/6 | 100% | 0 | 100% |
| MI | Four | 12/12 | 100% | 0 | 100% |
| MI | Milestone | 1/1 | 100% | 0 | 100% |
| RCB | Wicket | 8/8 | 100% | 0 | 100% |
| RCB | Six | 9/9 | 100% | 0 | 100% |
| RCB | Four | 9/9 | 100% | 0 | 100% |
| RCB | Milestone | 1/1 | 100% | 0 | 100% |

The one over-mismatch is MI's first wicket (0.6), dated 1.1 because the recording starts during the first over and the
bar's first clean reading is after the next ball. It is still in the reel.

**Round 0 (score-bar reading), how we got to 100%:**

| Step | Change (BRD rule) | Effect on MI innings |
|---|---|---|
| 0a | One regex over the bar text | 2,779 of 8,000 seconds readable; sixes 4/6 |
| 0b | Positional tokens, whole-number overs, Cyrillic fix (S-1, S-2) | 3,980 s readable; W 7/7, 6 6/6, 4 10/12, 2 false 50s |
| 0c | Segment-mode batter scores, residual runs in skipped balls (S-7, S-8) | 4 12/12, but 2 false boundaries from noisy batter panel |
| 0d | Boundaries from the team total (S-6) | MI 100% / 0 false |
| 0e | Implicit 0-0 start, 4+4 in skipped balls (S-5, S-7), RCB innings added | both innings 100% / 0 false |
| 0f | Date a state from its first reading (S-3) | median delivery-to-update 14.6 s → 10.1 s (clip timing) |

### 5.2 Clip tests, three rounds (TransNetV2 shots)

| Test | Pass mark | Round 1 (BRD v1.0) | Round 2 | Round 3 (v1.1) | Status |
|---|---|---|---|---|---|
| Delivery shot found | n/a | 53% | 87% | 99% | |
| T-6 delivery in clip | ≥ 95% | 87% | 98% | 100% | PASS |
| T-7 outcome in clip | 100% | 96% | 100% | 100% | PASS |
| T-8 ads/studio share | ≤ 3% | 1.9% | 1.4% | 1.1% | PASS |
| T-8 info: no-bar share | info | 13.1% | 9.6% | 12.1% | |
| T-9 edges on a cut | ≥ 80% | 46% | 81% | 84% | PASS |
| T-10 duration | ≤ 16 min | 15.4 | 13.5 | 15.2 | PASS |
| Events in reel | 100% | 98% | 100% | 100% | PASS |
| T-3r commentary events in reel | 100% | 98% | 100% | 100% | PASS |
| T-16 near-miss recall | ≥ 75% | 0% | 0% | 80% | PASS |
| T-13 repeatability | identical | | | identical clip list on re-run | PASS |

**Tests outside the clip rounds**

| Test | Pass mark | Result | Status |
|---|---|---|---|
| T-1 OCR accuracy (40 random live seconds, full-resolution crop checked by eye) | ≥ 99% | 40/40 parsed states are states the bar really showed; 37/40 at the exact sample time, 3 are the next ball's state within the same second (bar changed mid-second); no misread digits | PASS |
| T-2 score timeline | exact | MI 166-7 in 20 overs; RCB 165-8 after 19.5 + final ball from the result graphic (167-8); runs/wickets never decrease | PASS |
| T-11 view classifier vs CLIP baseline | EfficientNet ≥ CLIP | 55% vs 65% (different validation split, older labels) | FAIL (non-blocking) |
| T-12 TransNetV2 cut spot check (50 random cuts, frames before/after) | ≥ 90% real | 46 clearly real, 3 uncertain (similar outfield / crowd views), 1 false (graphic change on the same shot): ≥ 92% | PASS |
| T-14 runtime, 4-hour match on this Mac | ≤ 60 min | ~2 h 15 min end to end (TransNetV2 on CPU alone 71 min; jobs shared the machine with model training) | FAIL (non-blocking) |
| T-15 blind matches | all blocking pass | waiting for the 2 further matches | OPEN |

![Key tests by round.](charts/rounds.png)

**What each round changed, and why**

- **Round 1 → 2.** Delivery probability over the first 2 s of a shot (the camera follows the ball after the hit, so the
  whole-shot average was 0.25 on a clear delivery). No lead-in, so clips start on the cut. Outcome time `t_eff` for late
  score updates (the bar stayed hidden for 37 s after the 8.4 six). Length cap applied before merging (merged clips were
  being cut before their last event). A `snap()` bug that never moved clip ends was fixed.
- **Round 2 → 3.** Allow a delivery shot whose bar is hidden by a lower-third (the first balls). Allow the delivery up to
  10 s before a late previous update (the 17.3 six). Near-misses from overlays, with pending-ball reviews and two-beat
  clips. Snap window ±2.5 s. Tighter fours and replays to fit the budget.
- **Round 3.1 (end-to-end smoke test).** Running the one-command orchestrator on a 20-minute excerpt exposed two things:
  the orchestrator was calling the rules without the round-3 config (fixed), and a wicket whose score update came 52 s
  after the ball (long replay run) had its delivery outside the 45 s search. The search now widens to 90 s when nothing
  is found (R-C1). On the full match this also corrected Krunal Pandya's dismissal at 17.6: the old clip started inside
  the third-umpire replay and never showed the boundary catch. It is now three beats: delivery and catch, TV replay, and
  the OUT decision (R-C11). The table above is after round 3.1.

### 5.3 Model comparison

**Shot boundaries (M1)**

| Detector | Shots / hour | Runtime on this Mac | Agreement with the other (cuts within 0.2 s) |
|---|---|---|---|
| TransNetV2 (PyTorch, CPU, 4 workers) | 605 | 71 min | 78% of TransNetV2 cuts found by histogram |
| HSV-histogram difference (baseline) | 506 | 0.2 min | 93% of histogram cuts found by TransNetV2 |

On the same round-3 rules, reel results with the baseline detector: T-6 100%, T-9 84%, events in reel 100%.

**View classifiers (M2-M4)**, validation set = 4 held-out videos from the Frame Classifier project, older (v1) labels

| Model | Params | Val accuracy | Macro-F1 | Delivery-view F1 | CPU latency (1 frame)* | Throughput (M4 GPU, batch 64) | Delivery shot found in the pipeline |
|---|---|---|---|---|---|---|---|
| EfficientNet-B0 | 4.0 M | 55% | 0.49 | 0.47 | 82 ms | 278 fps | 99% |
| MobileNetV3-Large | 4.2 M | 56% | 0.52 | 0.41 | 143 ms | 540 fps | 79% |
| CLIP ViT-B/32 + LogReg (existing baseline, different val split) | 88 M (frozen) | 65% | 0.66 | n/a | n/a | n/a | n/a |

* measured while TransNetV2 used every CPU core; read as relative, not absolute.

**Decision:** on validation MobileNetV3 is a little better (F1 0.52 vs 0.49), but on this broadcast it found the delivery shot for only 79% of clips (T-6 93%, below the 95% gate) against EfficientNet's 99% (T-6 100%). **EfficientNet-B0 is the primary model**; MobileNet stays the edge/live option after the retraining in section 7.

Both CNNs confuse the delivery view with ball-in-air (both are wide green views) and never see `catch` / `pitch_view` in
validation. They are used only to find the start of the delivery shot; the events themselves come from the score bar, so
a weak classifier costs clip starts, not missing events.

**Audio excitement (M6):** rejected for near-miss detection (chart below).

![Audio peak per ball: ordinary balls, scoring balls and known near-misses overlap.](charts/audio.png)

### 5.4 Runtime (T-14)

| Stage | Time |
|---|---|
| Decode (one pass, 4 outputs) | ~20 min |
| Score-bar OCR (15,504 crops, Apple Vision) | ~19 min |
| TransNetV2 (387,600 frames, CPU) | 71 min |
| EfficientNet over 31,008 frames | ~20 min |
| Rules + tests | < 10 s |
| Render (extended + short) | 4 min |

These ran in parallel with model training, so a clean run is faster. TransNetV2 on CPU is the slowest step (conv3d is not
supported on the Apple GPU); on a CUDA machine it takes a few minutes.

## 6. What we missed

1. **The boundary-catch dispute at RCB 17.2** ("is that a six or not?", Tilak and Naman at the rope). No score change, no
   overlay, and audio does not stand out, so no rule catches it. It is in the reel only as part of the 17.3 six's lead-in.
2. **The run-out drama on the final ball** is shown, but the third-umpire replays (about 70 s) are skipped; the reel
   goes from the run to the result graphic. An editor might keep one angle of the run-out replay.
3. **MI's first wicket (0.6)** is dated one ball late because the recording starts mid-over; it is in the reel.
4. **The 9.5 review's ball** never had a clean score-bar reading; the over comes from the rule "the ball after the previous update".
5. **View classifiers are weak** on the project's older labels (~55%), worse than the CLIP baseline. Delivery detection
   works here because the rules lean on the score bar and the first 2 s of a shot, not on the classifier alone.
6. **Captions/graphics:** the reel carries the broadcaster's own graphics only; no title cards or player name supers.
7. **Only one match tested.** The rules were tuned on this match; the 2 blind matches (T-15) are the real test.
8. **The pipeline is tied to the IPL 2026 score-bar layout** (crop box, team codes). Another broadcaster needs a new crop and a check of S-1.

## 7. How to raise accuracy further

| Problem | Fix | Expected gain |
|---|---|---|
| Delivery view vs ball-in-air confusion | Self-label this broadcaster: every ball gives a delivery shot ~10 s before its score update. Fine-tune on these ~250 shots per match (no human labels) | Keeps delivery found at 99%+ on new broadcasters without hand labels |
| CNNs below the CLIP baseline | Re-label val under guideline v3.3; train with 3 frames per shot + shot-level vote; try EfficientNet-B2 / ConvNeXt-T | Fair comparison; +10-15 points |
| Near-misses without overlays | Train a small audio-event model (PANNs / YAMNet features) on crowd "oohs" and appeals; add a "player hands on head" pose cue | Catches drops/edges with no graphic |
| Review outcome | OCR `ORIGINAL DECISION - NOT OUT` / `OUT` / `UMPIRE'S CALL` to label the review clip and keep the decision frame | Better story for reviews |
| Final-ball replays | Keep 1 replay angle between the final delivery and the result (R-C4 for FINISH) | Editor-grade finish |
| TransNetV2 speed | Run on a CUDA worker or ONNX/CoreML export; or run only inside live windows | 71 min → ~3 min |
| Score-bar layouts | One config per broadcaster + a 30-second auto-calibration (find the band with the most stable digits) | New leagues without code |

## 8. Next steps

1. **Blind test (T-15):** run `run_match.py` on the 2 further matches without changing any rule, and report T-1 to T-16.
2. Fix whatever the blind test exposes; freeze BRD v1.2.
3. Self-labelled delivery detector (section 7, row 1) and the v3.3 re-label of the validation videos.
4. Live mode: the score-bar agent already works per second, so events can be cut within ~20 s of the ball for social media.
5. Vertical 9:16 cut for social (track the batter with the existing person detector), player reels, captions from commentary.
6. Move the pipeline behind the annotator as a job type, so an editor can review and nudge clip edges before publishing.
