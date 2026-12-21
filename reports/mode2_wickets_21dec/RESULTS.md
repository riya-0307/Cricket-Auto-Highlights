# Mode 2 wickets, 21 Dec 2026 (all runs on Kaggle 2 x T4)

Held-out = val (KKR-GT M60, PBKS-DC M55) + test (GT-SRH M56, KKR-RCB M57): 35 wickets, 74 sixes, 120 fours.
Truth = score-bar events (verified vs commentary). A moment is found when a Mode 2 clip covers its delivery.

## 1. The 7 missed wickets (shipped models: 28 / 35)

| Match @ s | Why missed |
|---|---|
| PBKS-DC @6856, @6931 | back-to-back wickets; next ball only ~75 s later (gap rule needs 95-200 s); wicket p 0.03-0.04 |
| PBKS-DC @8897 | ball start not kept: an earlier start 20 s before it was kept (min gap 20 s, first wins); that start was even called WICKET (p 0.55) but its clip ends before the dismissal |
| GT-SRH @8207 | ball start not detected (nearest start 13 s earlier) |
| PBKS-DC @11063 | gap 119 s fits the rule, but wicket p 0.033 < 0.08 and no new-batter card read |
| GT-SRH @10924, KKR-RCB @10846 | last wicket before a break (next start 33 s / 12 min later); p 0.03 |

On its 6 training matches the moment model gives real wickets ~0.97; on held-out ones ~0.03 outside the gap window.

## 2. More training matches (notebook `cricket-mode2-wicket-model`) - NOT adopted

Each held-out pair scored by a model that never saw it (val pair: trained on 6 train + 2 test; test pair: 6 train + 2 val).
Mean of 3 seeds:

| Recipe | Wickets /35 | Sixes /74 | Fours /120 | False clips |
|---|---|---|---|---|
| shipped (6 matches) | 28 | 65 | 105 | 48 |
| retrained, 6 matches (control) | 26.7 | 65.0 | 104.7 | 49.0 |
| 8 matches | 27.7 | 66.3 | 106.3 | 56.7 |
| 8 matches, wicket weight x2 | 28.0 | 64.7 | 107.7 | 62.3 |

No wicket gain, more false clips; every variant misses the same wickets. Per-run numbers: `retrain_results.csv`.

## 3. Ball-start de-duplication (notebook `cricket-mode2-ball-starts`) - ADOPTED

Two candidate starts closer than `min_gap`: the shipped rule kept the first; `best` keeps the one with the higher delivery probability.

| min_gap, keep | Wickets | Sixes | Fours | False clips | Start recall (val / test) |
|---|---|---|---|---|---|
| 20 s, first (shipped) | 28 | 65 | 105 | 48 | 0.885 / 0.863 |
| 20 s, best | 28 | 65 | 108 | 47 | 0.907 / 0.889 |
| 15 s, best | 29 | 66 | 108 | 47 | 0.915 / 0.907 |
| **12 s, best (new default)** | **29** | **68** | **108** | **48** | **0.922 / 0.909** |

Chosen on val (13/16 wickets, 49/54 sixes), confirmed on test (16/19 wickets, 19/20 sixes, 56/62 fours, false 17 -> 16).
`mode2.SEG`: `M2_MINGAP` (default 12), `M2_KEEP` (default best). Recovers PBKS-DC @8897.

## Result
Mode 2 held-out: wickets 28 -> **29 / 35 (83 %)**, sixes 65 -> **68 / 74 (92 %)**, fours 105 -> **108 / 120 (90 %)**, false clips 48 -> 48.

The remaining 6 wickets give the moment model no signal (p ~0.03, like an ordinary ball). Reaching 90 % needs a new cue
(e.g. the dismissal replay sequence or the batter walking off), not more of the same features or thresholds.
