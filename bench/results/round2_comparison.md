# Round 2 comparison (detector v2 severity classes)

Detector v2: `runaway` = token cap filled WITH repetition (the repro's failure mode);
`bounded_degenerate` = clean finish but heavy repetition (span>=200 or >=12 identical lines);
`mild` = plausible legitimate content (maze grids, queue drains, test boilerplate) — not counted.

| problem | baseline L (R/B) | post-edit L (R/B) | verdict |
|---|---|---|---|
| p01 | 3 (3/0) | 1 (1/0) | improved |
| p15 | 0 (0/0) | 1 (0/1) | REGRESSED |
| p16 | 2 (1/1) | 2 (2/0) | unchanged |
| p19 | 1 (1/0) | 0 (0/0) | FIXED |
| p30 | 1 (0/1) | 2 (0/2) | REGRESSED |
| p31 | 0 (0/0) | 2 (2/0) | REGRESSED |
| p38 | 0 (0/0) | 1 (1/0) | REGRESSED |
| p39 | 1 (0/1) | 0 (0/0) | FIXED |

**Totals**: baseline 8/120 (6.7%) -> post-edit 9/120 (7.5%); runaways 5 -> 6; mild (not counted) 4 -> 4
