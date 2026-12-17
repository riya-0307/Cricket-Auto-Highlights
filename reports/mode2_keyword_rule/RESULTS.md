# Mode 2 keyword rule (R-M9), 15 Dec 2026
Full-match Mode 2 on all 10 matches; truth = score-bar events (verified vs commentary). Val = M60 KKR-GT, M55 PBKS-DC; test = M56, M57 (no longer blind).

| Rule | Val+test wickets | Val+test false clips | Train false clips |
|---|---|---|---|
| off (before) | 25/35 | 48 | 38 |
| **new-batter "IPL CAREER" card + next ball 95-200 s later (default)** | **28/35** | **49** | 44 |
| card + fuzzy wicket words | 29/35 | 57 | 49 |
| words only | 29/35 | 56 | 46 |

Fours and sixes unchanged (their words already feed the outcome model). Switch: M2_KWRULE=0 turns it off, M2_KWWORDS=1 adds words.
Wicket words alone are weak: OCR runs on 384x216 frames, so "WICKET" reads as "WICKLET"/"ONICKET"; strict words fire on 146 balls, 19% right.
