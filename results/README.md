# Results

Every `*_runs.csv` has one row per simulation run: workload, CPU count, map
scale, policy, seed, packets, fast-path fraction, modelled ns per packet,
evictions per map, and fast-path fraction per traffic class. Every
`*_summary.csv` holds the per-(workload, CPUs, map scale, policy) means and
95% CIs over seeds of the *paired* differences, written by
`src/run_experiments.py`.

Policy names: `kernel-v6.18` / `kernel-v5.14` (kernel LRU model, the baseline),
`exact-lru`, `lfu`, `V0-decay`, `V1-b{β}-a{α}` (idle-aware), `-adm` (admission
control), `V1-b2-a0.25-adm` = **V1 tuned** (final method), `V4-T{period}`
(deployable daemon form), `+fin` (delete filter entry on TCP FIN), `unlimited`
(maps never fill).

## Current results

| File | What it holds | Used in |
|---|---|---|
| `main_runs.csv`, `main_summary.csv` | Main suite: W1–W5 × 8 and 48 CPUs × 5 seeds, code's map sizes, all final policies including V1 tuned and V4 | DESIGN.md findings 1–6, 10 |
| `sweep_runs.csv`, `sweep_summary.csv` | β/α sweep and V4 at ¼×, ½×, 1× map sizes, 3 seeds, 8 CPUs | DESIGN.md findings 9–10, figures 5–6 |
| `kernel_lru_effective_capacity.csv` | How full a 4096-entry kernel LRU map gets under churn | Figure 1 |
| `elephants_mice_preview.csv` | Single-cache preview against the offline optimum (V1 here is before the zero-gap fix) | Figure 2 |
| `kernel_lru_validation.csv` | Model vs real Linux 6.18 kernel: 59 traces, all exact matches | DESIGN.md §10 |
| `bookkeeping_cost.csv` | Measured cost of V1/V4's per-lookup bookkeeping (if present) | Figure 8 |

## `archive/` — superseded runs, kept because DESIGN.md cites them

| File | Why it is superseded |
|---|---|
| `datapath_*` | First 5-seed main suite. V1 rows are from before the zero-gap fix; the other rows were reused (bit-identical) in `main_runs.csv` |
| `mapscale_*` | First map-size sweep, V1 with β = 1 before the fix (DESIGN.md finding 7) |
| `quarter_*` | Larger-sample and admission attempts at ¼× size, before the fix (finding 8) |
