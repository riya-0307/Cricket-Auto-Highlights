# Score-bar rule S-13: heaviest consistent chain (21 Dec 2026)

Mode 1 on all 10 matches, scored against full ball-by-ball commentary (wickets, sixes, fours, fifties).
Same OCR readings as the 11 Dec EasyOCR test (`data/easyocr/<match>/bar.jsonl`); only `scorebar.py` changed.

| Score-bar text | Before (greedy) | After (S-13) |
|---|---|---|
| EasyOCR (Kaggle, used by the web app) | 622 / 655 (95.0 %) | **636 / 655 (97.1 %)** |
| Apple Vision (Mac) | 639 / 655 (97.6 %) | 639 / 655 (97.6 %) |

| EasyOCR, by split | Before | After |
|---|---|---|
| train (6 matches) | 365 / 390 | 379 / 390 |
| val (2) | 144 / 150 | 144 / 150 |
| test (2) | 113 / 115 | 113 / 115 |

Every-ball check unchanged (balls seen 99.5 %, same correct count); over.ball exact 98.7 % → 99.1 %.

**Cause.** The old parser accepted a reading unless it went backwards from the last accepted one. One EasyOCR misread
(M63 CSK, overs "14" read as "16") was accepted, and every true reading after it was then "backwards": 4 overs,
13 key moments lost. S-13 keeps the chain of states that never goes backwards with the most seconds on screen, so a
1–3 second misread drops out.

**Tried and not kept.**
- Joining split runs/balls boxes in the batter panel ("40" + "24"): 634 (worse); the column also holds other numbers.
- Mapping look-alike letters to digits ("4o" → 40): no change for EasyOCR.

Remaining gap to Apple Vision (3 moments) is mostly fifties: EasyOCR reads the batter panel less often (70 % vs 86 % of seconds).
