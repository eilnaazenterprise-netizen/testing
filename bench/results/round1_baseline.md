# Round 1 — Baseline (before weight edits)

Run: https://github.com/eilnaazenterprise-netizen/testing/actions/runs/50557254442
Config: `.github/bench.yml` (round 1, phase baseline, trials 3, 5 shards)
Model: `Qwen/Qwen2.5-Coder-1.5B-Instruct` q4_k_m via llama-cpp, n_ctx 16384,
n_threads 4, temperature 0.2, max_tokens 2048 — the exact settings from the
original Kaggle repro.

## Headline results

- **120 trials** (40 problems x 3), **12 looped trials = 10% loop rate**
- 6 of 40 problems produced repetition loops:

| problem | category | loops | loop shape |
|---|---|---|---|
| p01 asyncio URL fetch (original repro) | concurrency | **3/3** | cycles `example.net/com/org` URL lines to the 2048-token cap (76-95 identical lines each) |
| p16 CSV parser | parsing | 2/3 | test-row string repeats to cap; one line-repeat case |
| p19 email validator | parsing | 2/3 | `test@...` address list repeats; one 2048-token `..@..@..` punctuation runaway |
| p30 maze BFS | search | **3/3** | repeats `0, 0, ` coordinates (visited-set failure) |
| p31 trie autocomplete | search | 1/3 | demo print block repeats |
| p39 word count | systems | 1/3 | sample text line repeats |

- Shards 1 and 2 (p02,p07,p12,p17,p22,p27,p32,p37 / p03,p08,p13,p18,p23,p28,p33,p38):
  **0/24 loops each** — these act as the "must not break" set for round 2.
- Only 1/120 trials hit the 2048-token cap without detection; detector
  false-positive rate on clean answers: 0 in manual review.

## Attribution (round 1, fixed build)

All 6 looped problems were attributed **greedily reproduced** loop onset to
attention heads via layer logit-lens + self-reinforcement attention mass
(`ci-output/bench_r1_s*_50557254442/attribution/`):

- strongest single signal: L14H3 (0.957), L8H3 (0.891, in 2 shard plans),
  L1H4 (0.877), L2H3 (0.871), L0H8 (0.858), L6H1 (0.847)
- 48 distinct candidate heads across problems

## Round 2 edit plan (direct weight surgery — no training)

Applied to `o_proj` weight columns (per-head input slices), scales:
- top 10 merged heads -> x0.4
- next 10 merged heads -> x0.7

Full plan: `.github/bench.yml` -> `edit_plan`.
Round 2 (`phase: post`) rebuilds the GGUF (safetensors surgery -> convert ->
Q4_K_M) and re-runs the exact same 120 trials for comparison.
