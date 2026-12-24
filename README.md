# Value-Aware Cache Eviction for ONCache

A simulator that tests a better eviction policy for [ONCache](https://github.com/shengkai16/ONCache) (Lin et al., NSDI '25), a container-networking fast path built on eBPF caches.

ONCache keeps its fast-path state in fixed-size eBPF LRU maps. When the working set is larger than the maps, every eviction of a still-active flow sends its packets back to the slow path. This project asks how much per-packet processing the kernel's LRU policy wastes, and whether a policy that scores entries by their value can win it back.

**Result (simulated):** at the map sizes in ONCache's published code (8 and 48 CPUs), value-aware eviction ("V1 tuned") cuts modelled per-packet processing by **2.2–6.5 percentage points** against the kernel's LRU. That recovers **74–100%** of the gain that unlimited maps would give. A deployable version ("V4": a plain hash map with a 10 ms user-space evictor and deletion on TCP FIN) keeps almost all of it.

## Results

Change in modelled processing time per packet against kernel LRU (v6.18), in percentage points, at 48 CPUs. Means over 5 seeds; every 95% CI is ±0.06 or less.

| Workload | Unlimited maps (ceiling) | Exact LRU | **V1 tuned** | **V1 tuned + FIN** | Ceiling recovered |
|---|---:|---:|---:|---:|---:|
| W1 steady mix | +4.87 | +2.03 | **+4.85** | **+4.86** | 100% |
| W2 health-check storm | +4.49 | +1.31 | **+3.79** | **+4.48** | 84–100% |
| W3 pool turnover | +3.81 | +1.49 | **+3.12** | **+3.75** | 82–98% |
| W4 many hosts | +7.03 | +2.55 | **+5.66** | **+5.68** | 81% |
| W5 sparse UDP | +6.54 | +2.39 | **+6.50** | **+6.53** | 99–100% |

![Main results across workloads and CPU counts](figures/fig3_main_results.png)

- **Where the gain comes from:** long-lived, sparse connections (pooled TCP, sparse UDP). LRU evicts them because a stream of finished short flows looks more recent.
- **A kernel artefact matters too:** on many-core hosts the kernel's LRU strands free nodes on per-CPU lists. At 48 CPUs, exact LRU alone recovers 29–42% of the ceiling; value-aware eviction adds the rest.
- **The model is validated:** the kernel-LRU model matches a real Linux 6.18 `BPF_MAP_TYPE_LRU_HASH` map on all 59 test traces.

The full results for 8 and 48 CPUs, the map-size and parameter sweeps and every correction made along the way are in [`DESIGN.md`](DESIGN.md) §12.

## How it works

The simulator replays synthetic container traffic through a model of ONCache's datapath and charges each packet its cost from Table 2 of the paper: a cache hit saves 1,988 ns on egress and 2,554 ns on ingress.

| File | What it models |
|---|---|
| [`src/map_api.py`](src/map_api.py) | One eBPF-map-like interface (lookup, update, delete, kernel errno codes) shared by every policy |
| [`src/kernel_lru.py`](src/kernel_lru.py) | `BPF_MAP_TYPE_LRU_HASH`, ported function by function from the kernel's `bpf_lru_list.c` (v5.14 and v6.18) |
| [`src/cost_model.py`](src/cost_model.py) | Per-packet cost of each fast-path hit and miss |
| [`src/datapath.py`](src/datapath.py) | ONCache's four eBPF programs: three evicting maps, both directions, miss and established marks, conntrack |
| [`src/workload.py`](src/workload.py) | Flow generator and the five scenarios W1–W5 |
| [`src/policies.py`](src/policies.py) | Exact LRU, LFU, V0 (first formula), V1 (idle-aware value), admission control, V4 (daemon-evicted hash map) |
| [`src/run_experiments.py`](src/run_experiments.py) | Runs scenarios × CPUs × policies × seeds in parallel, with paired 95% CIs and `--resume` |
| [`src/compare_kernel_lru.py`](src/compare_kernel_lru.py) | Kernel map occupancy, and a long- vs short-flow preview |
| [`src/diagnose_evictions.py`](src/diagnose_evictions.py) | Checks each eviction against ground truth: was the flow really finished? |

## Project structure

```
.
├── src/                  # Simulator
├── tests/                # 48 unit tests
├── validation/           # Checks against a real Linux kernel (root, Linux only)
├── analysis/             # Builds figures/ from results/
├── results/              # Raw and summarised experiment output (see results/README.md)
├── figures/              # Figures and figure_data.json
├── DESIGN.md             # Full technical write-up
└── requirements.txt
```

## Requirements

- Python 3.10 or later. The simulator, tests and kernel validation use only the standard library.
- `matplotlib`, only to rebuild the figures (`pip install -r requirements.txt`).
- The original ONCache repository is not needed.

## Running

```sh
python -m unittest discover -s tests
python src/run_experiments.py --workloads W1 --cpus 8 --map-scale 0.5 --out quick   # quick run
python src/run_experiments.py --seeds 0 1 2 3 4 --out main                          # main suite, about 15 min on 6 workers
python analysis/make_figures.py
```

Real-kernel checks (Linux or WSL, as root):

```sh
sudo python3 -B validation/validate_kernel_lru.py         # model vs real LRU map: 59/59 traces match
sudo python3 -B validation/measure_bookkeeping.py         # cost of V1/V4's per-lookup bookkeeping
python3 -B validation/validate_kernel_lru.py --self-test  # harness only, no root needed
```

## Further reading

- [`DESIGN.md`](DESIGN.md): what is modelled and why (§2–§7), the real-kernel validation (§10) and all results (§12).
- The ONCache code we studied (commit `81ae09a`, read but not modified): https://github.com/shengkai16/ONCache
