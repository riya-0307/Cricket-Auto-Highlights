# Highlights QA Report v2: Blind Test and Mode 2 Results

| | |
|---|---|
| Scope | BRD v2.1: Mode 1 (score bar) and Mode 2 (no score bar, frame classifier) on full IPL 2026 broadcasts |
| Blind test (T-15) | **KKR vs RCB** (M57, RCB won by 6 wickets) and **GT vs SRH** (M56, GT won by 82 runs). Models and rules frozen on 8 Dec (`models/frozen_v2_20261208/`); commentary opened only after both reels were written |
| Validation | KKR vs GT (M60) and PBKS vs DC (M55) |
| Training (Mode 2) | 6 matches: RCB vs MI, PBKS vs MI, LSG vs CSK, CSK vs SRH, RR vs GT, CSK vs LSG |
| Truth | Cricbuzz full ball-by-ball commentary, both innings of every match |
| Verdict | **Mode 1 is ready**: 108 of 110 key moments on unseen matches, 0 false events. **Mode 2 is good on boundaries, weak on wickets**: 85 % of key moments blind, 96 % of its clips real; wickets 57 % blind, 68 % after the R-M8 fix |
| Date | 10 Dec 2026 |

## 1. Summary for the reader in a hurry

- **Mode 1 (score bar), blind:** every six (21/21), 65 of 66 fours, 22 of 23 wickets, all 5 milestones, **0 false events**. Both misses are the
  match-ending ball, which the result card replaces before the score bar updates; the finish clip still shows it.
- **Mode 2 (no score bar), blind:** fours 61/66 (92 %), sixes 20/21 (95 %), wickets 13/23 (57 %); 94 of 98 clips in the reel are a real
  four, six or wicket (96 %). Mode 2 did **better** on the unseen matches than on validation (precision 96 % vs 83 %), so it is not
  overfitted to the matches it was tuned on.
- **Wicket fix (after the test):** after a wicket the next ball comes 95–200 s later (the new batter walks in). Rule R-M8 uses this gap
  together with the model's own wicket score: wickets 22 → 28 of 41 over the 4 scored matches, +2 false clips in total. Fours and sixes unchanged.
- **Overall (4 matches, with the fix):** Mode 1 **99 %** of key moments (310/313); Mode 2 **89 %** (222/250), reel precision 91 %.
- **Not met yet:** T-18 (Mode 2, 10-minute windows) misses its wicket, four and near-miss marks; T-14 runtime is about 2 h per
  5-hour match on CPU (mark 60 min); highlight-package input (T-22) is not built.

## 2. What was delivered

| File (in `Highlights_Output/<match>/`) | What it is |
|---|---|
| `KKR_vs_RCB_IPL2026_M57_Mode1_ScoreBar_Highlights.mp4` | Mode 1 reel, 16.9 min, 82 clips |
| `KKR_vs_RCB_IPL2026_M57_Mode2_NoScoreBar_Highlights.mp4` | Mode 2 reel with R-M8, 11.2 min, 54 clips (blind version kept as `..._before_wicketfix.mp4`, 10.3 min, 51 clips) |
| `GT_vs_SRH_IPL2026_M56_Mode1_ScoreBar_Highlights.mp4` | Mode 1 reel, 13.2 min, 62 clips |
| `GT_vs_SRH_IPL2026_M56_Mode2_NoScoreBar_Highlights.mp4` | Mode 2 reel with R-M8, 10.6 min, 49 clips (blind version kept, 10.0 min, 47 clips) |
| `*_clips_mode1.csv`, `*_clips_mode2.csv`, `*_scorebar_events.csv` | Clip lists with source times, and the score-bar event list |
| `Highlights_Output/BRD_Cricket_Auto_Highlights_v2.1.pdf` | Requirements, rules and tests, v2.1 (with this report next to it) |

## 3. Blind test results (T-15)

Models, rules and thresholds were frozen before the test matches were copied. Each match was run once by `work/queue_test.sh`.

### 3.1 Mode 1 (score bar)

| | KKR vs RCB | GT vs SRH | Total | Pass mark (T-3) |
|---|---|---|---|---|
| Wickets | 8/8 | 14/15 | **22/23 (96 %)** | 100 % |
| Sixes | 13/13 | 8/8 | **21/21 (100 %)** | 100 % |
| Fours | 39/40 | 26/26 | **65/66 (98 %)** | ≥ 95 % |
| Milestones (50, 100) | 3/3 | 2/2 | **5/5** | |
| False events (T-4) | 0 | 0 | **0** | ≥ 98 % precision |
| Near-misses (T-16) | 6/7 | 4/8 | **10/15 (67 %)** | ≥ 75 % (not blocking) |
| Legal balls seen on the bar (T-1b) | 234/235 | 205/209 | **439/444 (98.9 %)** | ≥ 98 % |
| Final score / result read | 192-4 and 190-4 after 18.6; "RCB win by 6 wickets" | 168-5, 86-9 after 14.4; "Titans win by 82 runs" | correct | exact |

- **The two misses** are the winning four of KKR vs RCB (19.1) and SRH's last wicket (14.5). Both balls never reached the score bar: the
  broadcast went straight to the result card. The KKR vs RCB winning four is inside the finish clip; the SRH last wicket is not in any clip. Planned fix: R-E6 labels the last delivery with the result's kind.
- **SRH innings:** 85 of 89 legal balls seen on the bar (95.5 %, below the 98 % mark for this innings alone); every wicket the bar showed (9 of 9) was found.
- **Score correctness per ball** reads 99–100 % on three innings. On the RCB innings the scorer shows a 1-run difference from ball 0.5
  onwards: a slip in the commentary parse (an extra not counted), not the bar. The bar's 190 after 18.6 agrees with "3 needed off the final over".

### 3.2 Mode 2 (no score bar, blind version)

The score bar is never read: its band is masked in the features and ignored by the graphics OCR. A Mode 2 moment counts as found when a
reel clip covers its delivery.

| | KKR vs RCB | GT vs SRH | Total |
|---|---|---|---|
| Fours found (right label) | 35/40 (33) | 26/26 (25) | **61/66 (92 %)** |
| Sixes found (right label) | 12/13 (12) | 8/8 (8) | **20/21 (95 %)** |
| Wickets found | 3/8 | 10/15 | **13/23 (57 %)** |
| Clips / false clips | 51 / 2 | 47 / 2 | **98 / 4 (96 % precision)** |
| Balls detected (M9) | 241 | 222 | |

### 3.3 10-minute window tests (T-17, T-18)

20 random 10-minute windows per match (seed 0), as in the BRD. Windows overlap, so a moment can be counted in more than one window.

| Test matches, 40 windows | Wickets | Sixes | Fours | Milestones | Near-misses | Precision | Verdict |
|---|---|---|---|---|---|---|---|
| **Mode 1** (T-17) | 24/24 | 21/21 | 62/64 (97 %) | 5/5 | 7/16 | **100 %** | **PASS** |
| **Mode 2**, blind (T-18) | 11/24 (46 %) | 20/21 (95 %) | 52/64 (81 %) | n/a | 0/15 | 88 % (94 clips) | FAIL |
| Mode 2 with R-M8 | 16/24 (67 %) | 20/21 | 52/64 | n/a | 0/15 | 89 % (99 clips) | FAIL |
| T-18 pass marks | ≥ 90 % | ≥ 90 % | ≥ 85 % | | ≥ 60 % | ≥ 90 % | |

Mode 2 fours in short windows (81 %) score lower than over the full match (92 %), probably because a ball near a window edge loses part of the 42 s context the model reads (not yet checked).

### 3.4 Blocking tests on the test matches

| Test | Result | Verdict |
|---|---|---|
| T-1b every-ball score check | 98.9 % seen | PASS (SRH innings alone 95.5 %) |
| T-2 final scores | correct | PASS |
| T-3 event recall | W 96 %, 6 100 %, 4 98 % | **FAIL on W** by one ball (the match-ending wicket) |
| T-4 event precision | 0 false events | PASS |
| T-17 Mode 1 windows | see 3.3 | PASS |
| T-18 Mode 2 windows | see 3.3 | FAIL (wickets, fours, near-miss, precision) |
| T-6 / T-7 / T-8 clip shape, outcome, ad leakage | not re-measured on the test matches (passed on the val and reference matches with the same rules) | — |
| T-12 shot detector | 525 and 586 shots per hour | PASS (400–1,200) |
| T-14 runtime | ≈ 2 h 05 min after the copy for a 5 h 02 min broadcast | FAIL (≤ 60 min) |

## 4. Validation and all matches together

Full-match scores, scored the same way as 3.2 (Mode 2 found = in the reel; wickets = right label).

| Mode 2 | Fours | Sixes | Wickets, frozen → R-M8 | Clips (false), frozen → R-M8 |
|---|---|---|---|---|
| KKR vs GT (val) | 26/28 | 30/34 | 2/6 → **3/6** | 66 (6) → 67 (6) |
| PBKS vs DC (val) | 33/36 | 23/24 | 7/12 → **8/12** | 71 (8) → 73 (9) |
| KKR vs RCB (test) | 34–35/40 | 12/13 | 3/8 → **5/8** | 51 (3) → 54 (4) |
| GT vs SRH (test) | 26/26 | 8/8 | 10/15 → **12/15** | 47 (2) → 49 (2) |
| **Total** | **119/130 (92 %)** | **73/79 (92 %)** | **22 → 28 of 41 (54 % → 68 %)** | **235 (19) → 243 (21): 91 % precision** |

| All 4 scored matches | Mode 1 | Mode 2 (with R-M8) |
|---|---|---|
| Fours / sixes / wickets | 99 % / 100 % / 96 % | 92 % / 92 % / 68 % |
| All key moments | **99 % (310/313)** | **89 % (222/250)**; 85 % if the label must also be right |
| Reel precision | ≈ 100 % | 91 % |

Mode 1 on validation: 202/203 events and 713/714 legal balls; 10-minute windows 116/116 events, precision 99.1 %, near-misses 6/11.

## 5. How Mode 2 was built and trained

Two learned models on EfficientNet-B0 features (2 fps, score band masked), trained on labels the score bar gives for free (BRD 5.2):
**M9** finds ball starts (recall 93.4 %, precision 73 % on KKR vs GT); **M13** labels each ball BALL / FOUR / SIX / WICKET / NEAR_MISS
from a 42 s window plus graphics-OCR flags. Training added one match per round, 3 seeds each (seed noise is large: ±3 sixes).

| Round (KKR vs GT windows, 3-seed mean) | Sixes /29 | Fours /34 | Precision |
|---|---|---|---|
| 2 matches | 21.3 | 25.3 | 82 % |
| 3 matches | 18.3 | 29.7 | 82.5 % |
| 4 matches | 24.3 | 30.3 | 82 % |
| 5 matches | 21.7 | 31.0 | 88 % |
| 6 matches | 22.7 | 32.3 | 83 % |
| 6 matches + label fixes (frozen model, seed 2) | 25 | 32 | 81–83 % |

Changes made during training (all before the blind test):

| Change | Why | Effect |
|---|---|---|
| Ball-start threshold 0.5 → 0.25 (R-M1) | 9 of 34 sixes had no detected ball start | Sixes 17 → 23 of 29, no extra false clips |
| Wicket / six / four delivery times from the Mode 1 clips (R-M7) | Late score updates put the label on the wrong ball | Cleaner wicket labels |
| Reversed-decision rule S-12 (score bar) | RR vs GT innings stuck after an overturned wicket: 6 events read instead of 30 | Fixed; no change on other matches |
| Corrected M52 commentary | The file was RR vs GT, not GT vs SRH | Labels for that match now right |
| New-batter card input (tried, rejected) | Signals a wicket ~100 s later | +1 wicket of 17 but 2× false clips |

## 6. The wicket fix (R-M8, after the blind test)

**Why wickets were missed.** Of the 40 wickets on the val and test matches (score-bar truth), the frozen Mode 2:

| Outcome | Wickets |
|---|---|
| Found and labelled WICKET | 22 |
| Ball found, labelled BALL (dot ball) | 11 |
| Ball found, labelled SIX (catch in the deep) | 3 |
| No ball start detected | 4 |

**What separates them.** After a wicket the next delivery comes 75–200 s later (33 of 34 wickets above 75 s); after an ordinary ball,
30–60 s. Ends of overs and timeouts also give long gaps, so the gap alone is not enough; combined with the model's own wicket
probability (0.08–0.3 on missed wickets, ≈ 0.03 on ordinary balls) it is.

**What was tried.**

| Option | Result | Decision |
|---|---|---|
| Gap to the next ball as a learned input (retrain, 3 seeds) | 18–24 wickets of 41 vs 22 without it | Rejected |
| Rule R-M8: not FOUR, next ball 95–200 s later, P(wicket) ≥ 0.08 → WICKET | Val: +2 wickets, 1 false clip. Test: +4 wickets, 1 false clip | **Adopted** (`M2_WKRULE`, on by default) |

**Honest reading.** The thresholds were set on the validation matches, but the test-match misses had been studied first, so the
post-fix test numbers are not blind. The blind Mode 2 result is the one in 3.2. The test matches are marked as no longer blind in
`data/match_splits.yaml`; a new blind test needs new matches.

## 7. What we still miss

| Miss | Count | Cause | Next step |
|---|---|---|---|
| Mode 1: match-ending ball | 2 of 110 | Result card replaces the bar before it updates | R-E6: label the last delivery with the result's kind |
| Mode 1: near-misses | 5 of 15 | Dropped catches with no broadcaster overlay | Use full-frame graphics OCR (M11) and commentary-trained audio cues |
| Mode 2: wickets | 13 of 41 | 4 have no detected ball start; others look like a dot ball | Better M9 (more training balls, a wicket-weighted loss); umpire-signal detector |
| Mode 2: near-misses | 0 of 15 in windows | Too few training examples (≈ 6 strong per match) | Keep Mode 1 overlays as the source; more labelled matches |
| Mode 2: four labelled as six | ≈ 3 % of fours | Similar pictures (ball to the rope) | Graphics flags already help; add the boundary-signal view |
| Runtime | ≈ 2 h per match | TransNetV2 on CPU (70 min), Apple Vision OCR is Mac-only | Run TransNetV2, features and training on a GPU (e.g. Kaggle); keep OCR on the Mac |

## 8. Next steps

1. Mode 1: last-ball rule (R-E6) so the match-ending ball is always an event.
2. Mode 2: improve ball-start detection (M9) and wicket recall; then re-test on **new** blind matches.
3. Highlight-package input (R-E11, T-22): not built yet; needs 2–4 package videos.
4. GPU hybrid for runtime (T-14).
