# Simulator design: value-aware eviction for ONCache caches

Implemented and tested (48 unit tests):

- kernel LRU model
- cost model
- value policies
- ONCache datapath model (`src/datapath.py`)
- workload generator (`src/workload.py`)
- experiment runner (`src/run_experiments.py`), with seeds, a process pool and paired 95% CIs

Multi-seed datapath results are in §12.

## 1. Question

ONCache keeps its per-host fast-path state in eBPF maps of fixed size. When a
map is full, inserting a new entry evicts others. The paper sizes the maps so
this never happens (Appendix C: 150k / 5k / 110 / 1M entries). The published
code does not do that: it uses 1024–4096 entries per map (§2). So the
question becomes:

> When ONCache's maps are smaller than the working set, how much per-packet
> processing does the eviction policy cost or save, compared with the
> kernel's actual LRU?

The objective is **modelled processing time** (ns of kernel work per packet,
calibrated on Table 2). Hit rate is reported too, but it is not the
objective.

## 2. What we model from the ONCache code

Source: `Project_v1/ONCache/tc_prog/tc_prog_kern.c` (identical to GitHub master `81ae09a`).

| Map | Key | Size in code | Filled by | Looked up by |
|---|---|---|---|---|
| `policy_cache` (filter cache) | normalised 5-tuple (local/remote) | 4096 | EI-Prog sets `egress=1`, II-Prog sets `ingress=1` | E-Prog, I-Prog. A hit needs **both** bits set |
| `egressip_cache` (egress level 1) | container dIP → host IP | 4096 | EI-Prog | E-Prog; I-Prog (reverse check on saddr) |
| `egress_cache` (egress level 2) | host IP → outer headers | 1024 | EI-Prog | E-Prog |
| `ingress_cache` | local container IP | 1024 | **user-space daemon (static)** | E-Prog, I-Prog |
| `devmap` | ifindex | 8 | daemon (static) | I-Prog |

All of them are `BPF_MAP_TYPE_LRU_HASH`. `ingress_cache` and `devmap` never
evict in practice because the daemon fills them from the pod list. That leaves
**three dynamic caches**: `policy_cache`, `egressip_cache` and `egress_cache`.

Behaviours of the code that the model must reproduce:

1. **Lookup order with short-circuit.** E-Prog looks up policy → egressip →
   egress → ingress and stops at the first miss. So the later maps are not
   touched (no ref bit set, no value credited) when an earlier one misses.
2. **Learning needs both marks.** EI-Prog and II-Prog only insert when the
   packet carries both the miss mark (set by ONCache on the miss) and the est
   mark (set by Antrea's OVS flows for established conntrack state). TCP
   reaches est after the handshake; UDP only after a reply has been seen.
3. **A filter-cache entry is created half-valid.** The egress side inserts it
   with `egress=1, ingress=0`, and the ingress side flips its bit later. After
   an eviction, the flow needs at least one slow-path packet in *each*
   direction before either direction regains the fast path.
4. **Inserts use `BPF_NOEXIST` on every learning packet.** The kernel takes a
   free node *before* checking whether the key exists (`htab_lru_map_update_elem`),
   so even a failed (`-EEXIST`) insert can trigger a batch eviction. This is
   modelled and tested (`test_noexist_failure_can_still_evict`).

## 3. Kernel LRU model (`src/kernel_lru.py`)

A port of `kernel/bpf/bpf_lru_list.c`, function by function. Function names
match v6.18; it was diffed against v5.14. Key properties:

- **Lookups only set a `ref` bit.** Nothing moves on a hit.
- **Second chance.** Global ACTIVE/INACTIVE lists are rotated with second chance on the ref bit, scanning at most 128 nodes per rotation.
- **Per-CPU staging.** Each CPU has a local FREE list and a PENDING list for its new inserts.
- **Batch refill.** When a CPU's local free list is empty, it refills `target_free` nodes at once. If the global free list can't supply them, it evicts that many from the inactive tail.
  - v5.14: `target_free = 128`.
  - v6.18: `target_free = clamp(max_entries / ncpus / 2, 1, 128)`, after the patch "bpf: Adjust free target to avoid global starvation of LRU map".
- **Stealing.** A CPU only steals from other CPUs' local lists when nothing else is left. Free nodes parked on other CPUs are invisible to it, so the map **evicts before it is full**.

Preview result (`results/kernel_lru_effective_capacity.csv`): average
occupancy of a 4096-entry map (the `policy_cache` size) under churn.

| kernel | 1 CPU | 8 CPUs (your laptop) | 48 CPUs (paper testbed) |
|---|---|---|---|
| v5.14 (paper) | 98.4% | 87.6% | **50.2%** |
| v6.18 (WSL) | 98.4% | 87.6% | 75.9% |

On the paper's own testbed (Ubuntu 20.04, kernel 5.14, 48 hardware threads),
the 4096-entry filter cache holds only about 2k flows under churn. The
Appendix C sizing argument does not account for this. It is a finding in its
own right, and it is why the baseline has to be "kernel LRU", not textbook LRU.

The model is checked by unit tests (`tests/test_kernel_lru.py`): batch
eviction of the oldest 128 entries, second chance for referenced entries,
early eviction with many CPUs, and invariants under 30k random operations.
It also matches a real kernel operation for operation on every validation
trace (§10).

## 4. Cost model (`src/cost_model.py`)

Calibrated on the column sums of Table 2 (ns/packet; measurement error ±200 ns):

| | Antrea (miss path) | ONCache (hit path) | Δ = saved per hit |
|---|---|---|---|
| Egress | 7479 | 5491 | **Δe = 1988 ns** |
| Ingress | 7869 | 5315 | **Δi = 2554 ns** |

A miss costs `antrea + miss_lookup_ns`, because ONCache's failed lookups run
before the fallback path. `miss_lookup_ns` and `init_ns` (the map-update work
on learning packets) are not reported in the paper. Both are sensitivity
parameters with default 0, swept over 0–500 ns in the evaluation.

## 5. Value terms

### 5.1 The first formulation fails, and why

The proposal used `V_i = λ_i · ω_i` with λ estimated as a decayed access
count (`ValueAwareCache`, an LRFU-style score). The preview trace
(300 elephants at 50 pps and 30k three-packet mice per second, cache of 512)
shows the problem:

| policy | hit rate | elephant hit rate |
|---|---|---|
| exact LRU | 63.1% | 41.8% |
| kernel LRU v6.18, 8 CPUs | 61.2% | 28.2% |
| kernel LRU v5.14, 8 CPUs | 30.7% | 22.7% |
| LFU | 5.0% | 33.8% |
| decayed count, τ = 0.1 s | 15.5% | 82.9% |
| **idle-aware, β = 1 (refined, §5.2)** | **67.0%** | **69.3%** |
| Belady (offline optimum) | 71.3% | 99.5% |

A finished mouse keeps a count of 3 until it decays, while a new entry starts
at 1. Dead entries therefore outrank live new ones and fill the cache: the
classic LFU pollution problem. Elephants are protected, but everything else
loses.

A second lesson: for a fixed Δ, what matters is **saved time per unit of
cache space-time**, not flow lifetime. A mouse in mid-burst (1 ms gaps) is
worth more per slot-second than an elephant at 50 pps (20 ms gaps). Our
policy should favour "entries whose next hit is soon and likely", not
"long-lived flows" as such. The proposal's motivation section should be
reworded to match.

### 5.2 Refined formulation (`IdleAwareValueCache`)

```
V_i(t) = ρ_i · ω_i · λ_i · exp(-a_i / (β · g_i))
```

- **g_i**: EWMA of entry i's own inter-access gaps. λ_i = 1/g_i. A new entry
  uses a prior gap: the EWMA of first observed gaps across all entries.
  Repeated lookups at the same instant (a learning packet looks the filter
  entry up twice) count as one arrival, not as a zero gap (finding 9).
- **a_i**: time since entry i's last access. `exp(-a_i/(β·g_i))` estimates
  the probability that the flow is still alive. If a_i is many times g_i,
  the flow has probably ended. β is a slack factor; β = 1 performed best in
  the preview.
- **ω_i**: EWMA of the per-access saving: Δe or Δi, depending on which
  program did the lookup. For shared entries (`egressip_cache` and
  `egress_cache` are keyed by IP and serve many flows), λ already aggregates
  all the flows, because every fast-path packet looks the entry up.
- **ρ_i**: recovery multiplier. It is the slow-path cost of *re-installing*
  the entry after eviction, relative to one miss:
  - `egress_cache` / `egressip_cache`: ρ ≈ 1. One egress learning packet re-installs the entry (ingress packets in between also miss the reverse check).
  - `policy_cache`, TCP: ρ ≈ (Δe + Δi)/Δ. One slow packet is needed in each direction (§2, behaviour 3).
  - `policy_cache`, long-lived UDP: ρ can be larger. Hypothesis: the fast path bypasses conntrack, so the UDP conntrack entry may have expired (`nf_conntrack_udp_timeout_stream` = 120 s). Re-learning would then wait until a reply has crossed the slow path. **Needs testbed confirmation; ablate ρ on/off.**

The score changes over time differently for each entry, so eviction is
**sampled**: score k = 32 random residents and evict the minimum. This is
also the form that could actually be deployed (§6). In the preview (β = 4), an
exact full scan was only 0.3 percentage points better than k = 32, at
10× the run time.

### 5.3 Variants to evaluate (ablation)

| ID | Policy | Purpose |
|---|---|---|
| B1 | exact LRU | what the paper says |
| B2 | kernel LRU, v5.14 and v6.18, 8 and 48 CPUs | what actually runs |
| B3 | LFU | proposal baseline |
| B4 | Belady (offline) | upper bound on hit rate |
| V0 | decayed count (`ValueAwareCache`) | first formulation; negative result |
| V1 | idle-aware, ω = ρ = 1 | value of the idle-aware λ alone |
| V2 | V1 + ω (Δ per direction) | value of the Table 2 cost weights |
| V3 | V2 + ρ (recovery) | value of ONCache-specific re-init cost |
| V4 | V1 tuned's score, evicted by a user-space daemon (watermarks, period T); no admission | deployable form (§6, finding 10) |
| F | any policy + delete the filter entry on TCP FIN/RST | cheap, orthogonal improvement |

## 6. Deployability (for the discussion section)

eBPF cannot change how an LRU map chooses its victims. A real implementation would:

1. Switch the dynamic maps to `BPF_MAP_TYPE_HASH`, store `{t_last, gap, ω}` in
   each value and update them in E-Prog/I-Prog using `bpf_ktime_get_ns()`.
2. Let a user-space evictor keep occupancy below a high watermark: every T ms,
   read the entries (`bpf_map_lookup_batch`) and delete the lowest-V entries
   down to a low watermark. Inserts into a full map fail with `-E2BIG`, and
   the packet takes the slow path until the next sweep.

V4 (`DaemonEvictedHash` in `src/policies.py`) models exactly this, including
the lag of T ms, using V1 tuned's score (β = 2). It cannot do admission
control: the kernel accepts every insert while there is room. It is the
honest comparison against the kernel LRU, which needs no daemon. The model
assumes the daemon costs nothing and finishes instantly, and ignores races
between the daemon and the BPF programs. Results are in finding 10.

## 7. ONCache datapath model (`src/datapath.py`)

One host, both directions, all three dynamic maps (plus static ingress/devmap):

```
egress packet p of flow f (local -> remote), on CPU c_e(f):
    E-Prog: hit = policy[f].both_bits and egressip[dIP] and egress[hostIP(dIP)]
    if hit: cost += fast_e
    else:   cost += slow_e ; if est(f): EI-Prog inserts policy(egress bit),
            egress[hostIP], egressip[dIP]   (each insert may evict)

ingress packet p of flow f (remote -> local), on CPU c_i(f):
    I-Prog: hit = policy[f].both_bits and egressip[sIP]   (reverse check)
    if hit: cost += fast_i
    else:   cost += slow_i ; if est(f): II-Prog sets policy ingress bit
```

`est(f)` follows conntrack: TCP after the 3-way handshake; UDP after the
first reply. CPUs are assigned by a flow hash (RSS) per direction.

Implemented details from the code that the tests check (`tests/test_datapath.py`):

- **First packets.** A new TCP flow takes the slow path for exactly its
  first 3 packets, whichever side opens it. This matches the paper's CRR
  discussion ("ONCache relies on Antrea to handle the first 3 packets").
- **Re-learning after eviction.** After a filter entry is evicted, the flow
  needs one slow packet in each direction before it is fast again.
- **Pod not ready.** E-Prog's ingress_cache check (`smac[0]==0`) sends the
  packet to the slow path *without* the miss mark until II-Prog has learned
  the pod's MACs.
- **Reverse-check miss.** When I-Prog's reverse check fails (egressip
  evicted), the packet goes to the slow path without the miss mark. So
  ingress packets cannot re-learn; only the next egress packet does.
- **Conntrack bypass.** Conntrack only sees slow-path packets, and an entry
  times out per protocol (TCP 432000 s, UDP 120 s).
- **Variant F.** Optionally, the filter entry is deleted on TCP FIN.

## 8. Workloads

Flows have a start time, a size, a packet process, a direction mix and a
protocol. Destinations are drawn Zipf-distributed from N_hosts × pods_per_host
container IPs.

| ID | Scenario | Stresses |
|---|---|---|
| W1 | steady mix: mice (DNS, health checks), medium (HTTP), elephants (DB) | baseline |
| W2 | health-check / scan storm: bursts of one- or two-packet flows | LRU's weakness to scans |
| W3 | phase change: the heavy hitters change every few seconds | LFU staleness, choice of τ/β |
| W4 | many destination hosts and pods | `egressip_cache` / `egress_cache` |
| W5 | long-lived UDP with sparse replies | the ρ hypothesis |

Sweeps: map size (code defaults, ×0.25 to ×4), CPU count (8, 48), kernel
(v5.14, v6.18) and workload skew.

## 9. Metrics

- Total modelled processing time, and the saving relative to kernel LRU (main result).
- Fast-path fraction per direction and per flow class.
- Hit rate per map; evictions; failed inserts.
- Weighted effectiveness: saved ns ÷ saved ns with unlimited maps.
- Gap closed toward Belady.

## 10. Validating the kernel LRU model against a real kernel

Code: `validation/real_lru.py` and `validation/validate_kernel_lru.py`.
Results: `results/kernel_lru_validation.csv`.

**Method.** Each trace of (operation, key, CPU) is replayed in lockstep into
the model and into a real `BPF_MAP_TYPE_LRU_HASH` on kernel
6.18.33 (WSL2, 8 CPUs).

- Real map operations run inside a small `SCHED_CLS` BPF program through
  `BPF_PROG_TEST_RUN`, pinned to the requested CPU, so they use the same
  helpers as ONCache. This matters because `bpf_map_lookup_elem` from a
  program sets the ref bit, and a lookup through the `bpf()` syscall does not.
- The program is hand-assembled, so no clang is needed. Only root is.
- Every lookup's hit/miss and every update/delete return code must agree. The
  resident key sets are compared at 25 checkpoints per trace and at the end.

**Result: 59 of 59 traces match exactly, 4,807,271 operations with no
divergence.**

| Trace group | What it exercises |
|---|---|
| Churn and random op mixes, map sizes 2–4096 | every `target_free` regime (1–128) |
| Maps smaller than the CPU count | 161,234 steal-path calls, 77,877 failed inactive shrinks |
| W1, W2 + FIN delete, W4 from the datapath model, all three dynamic maps | realistic ONCache operation sequences (3 s of traffic, seed 0, 8 CPUs), with 170k evictions. W3 and W5 were not replayed |

**Negative controls.** The same harness detects wrong models, so an exact
match is meaningful:

| Wrong model | First divergence |
|---|---|
| Textbook LRU | op 4,011 |
| `target_free = 128` (the v5.14 rule) on v6.18 | op 981 |
| Lookups that don't set the ref bit | op 3,975 |

**What this does and does not establish:**

- **Not covered directly: 48 CPUs and kernel v5.14.** WSL exposes 8 CPUs and
  runs 6.18. The 48-CPU and v5.14 numbers rest on the validated mechanism
  plus the source diff of `bpf_lru_list.c` (between v5.14 and v6.18, the only
  eviction logic that changes there is the `target_free` rule), and sizes
  2–4096 exercise the v6.18 rule's whole range. The v5.14 rule itself never ran
  on a real v5.14 kernel.
- **Serial replay.** Operations run one at a time. Real traffic is concurrent,
  so per-CPU interleavings and lock contention (for example the bucket lock's
  `-EBUSY`) are not covered, by the model or by this validation.
- **Only the eviction mechanism is validated.** The datapath model, cost model
  and workloads are checked separately (§7, §4) or are assumptions (§8).

Rerun with:

```
wsl -d Ubuntu-24.04 -- sudo python3 -B validation/validate_kernel_lru.py
python3 -B validation/validate_kernel_lru.py --self-test     # harness only, no root
```

## 11. Running

```
cd Project_v1/oncache-value-aware-sim
python -m unittest discover -s tests
cd src && python compare_kernel_lru.py
python run_experiments.py --seeds 0 1 2 3 4      # full suite, ~15 min on 6 workers
python run_experiments.py --workloads W1 W3 W5 --cpus 8 --seeds 0 1 2 --map-scale 0.25 0.5 2 --out mapscale
```

## 12. Datapath results (5 seeds, 95% CIs)

Setup: 5 s runs of about 0.6–1M packets each, at the code's map sizes
(4096 filter, 4096 egressip, 1024 egress), 5 seeds per cell. Raw data:
`results/main_runs.csv`; summary: `results/main_summary.csv`. This table was
rerun after the zero-gap fix and the β/α sweep (finding 9). Rows for policies
that don't use V1 were reused from the first run
(`results/archive/datapath_runs.csv`); spot checks reproduce them exactly. Map-size
sweep (3 seeds, β = 1, before the fix): `results/archive/mapscale_*.csv`.

Metric: the change in modelled processing time per packet vs kernel LRU
v6.18 on the same seed and CPU count. Mean ± 95% CI of the per-seed paired
difference (Student t, 4 degrees of freedom). The CIs only cover workload
randomness (seeds). They do not cover cost-model uncertainty (Table 2's
±200 ns), so treat differences under about 0.5 points as "same".

"V1 tuned" is V1 with β = 2 and admission control, the setting chosen in
finding 9. "V1, β = 1" is the original V1, with the zero-gap fix.

| Workload | CPUs | headroom | exact LRU | kernel v5.14 | LFU | V1, β = 1 | **V1 tuned** | kernel + FIN | **V1 tuned + FIN** |
|---|---|---|---|---|---|---|---|---|---|
| W1 steady | 8 | +3.04% | +0.14 | 0.00 | −10.4 | +3.02 | **+3.02** | +1.99 | **+3.03** |
| W1 steady | 48 | +4.87% | +2.03 | −3.24 | −8.4 | +4.85 | **+4.85** | +1.01 | **+4.86** |
| W2 storm | 8 | +3.11% | −0.11 | 0.00 | −8.7 | +2.04 | **+2.41** | +2.20 | **+3.11** |
| W2 storm | 48 | +4.49% | +1.31 | −2.46 | −7.1 | +3.43 | **+3.79** | +1.11 | **+4.48** |
| W3 pool turnover | 8 | +2.90% | +0.55 | 0.00 | −16.2 | +1.93 | **+2.20** | +1.93 | **+2.84** |
| W3 pool turnover | 48 | +3.81% | +1.49 | −2.78 | −15.1 | +2.85 | **+3.12** | +1.65 | **+3.75** |
| W4 many hosts | 8 | +5.28% | +0.71 | −0.47 | −13.3 | +4.05 | **+3.88** | +2.10 | **+3.90** |
| W4 many hosts | 48 | +7.03% | +2.55 | −5.21 | −11.2 | +5.83 | **+5.66** | +1.00 | **+5.68** |
| W5 sparse UDP | 8 | +4.15% | −0.10 | 0.00 | −12.6 | +4.11 | **+4.12** | +2.68 | **+4.14** |
| W5 sparse UDP | 48 | +6.54% | +2.39 | −2.33 | −9.8 | +6.50 | **+6.50** | +1.05 | **+6.53** |

All values are percentage points of per-packet cost; every 95% CI is ±0.06
or less except kernel v5.14 (up to ±0.67) and LFU (up to ±0.25). The
"headroom" column is what unlimited maps gain over kernel LRU. V1 tuned
closes 74–100% of that headroom, and 74–100% with FIN deletion (98–100%
everywhere except W4). For scale, ONCache's own benefit over Antrea is 27%
(egress) / 32% (ingress) of per-packet time.

Scenario changes since v2:

- **W3** now turns over 3000 pooled connections every second. They live
  about 1 s, at about 10 pps.
- **W5** now has 3000 sparse UDP streams with replies about every 0.5 s,
  and the UDP conntrack timeout scaled from 120 s to 1 s. A stream evicted
  after sitting on the fast path for over 1 s must wait for a reply before
  it can be re-learned. This is checked by
  `test_udp_relearn_waits_for_reply_after_conntrack_expiry`.

Findings:

1. **Value-aware eviction beats the kernel's LRU everywhere the maps are
   under pressure.** V1 tuned saves 2.2–6.5 percentage points of per-packet
   processing time, with CIs of ±0.06 or less. Against *exact* LRU it saves
   1.65–4.21 points. That part is the policy's own contribution, independent
   of the kernel artefact. Compared with β = 1, the tuned setting gains
   +0.27 to +0.37 in W2 and W3 and loses 0.17 in W4 (large cluster), and is
   equal elsewhere.
2. **Where the gain comes from.** It comes from long-lived, sparse
   connections (pooled TCP, sparse UDP). LRU evicts them because a stream of
   finished short flows looks more recent. Short flows, web flows and bulk
   flows are unaffected.
3. **The kernel artefact is large on many-core hosts.** At 48 CPUs, exact
   LRU recovers 29–42% of the headroom just by not stranding free nodes on
   per-CPU lists. On the paper's kernel (v5.14), the stock LRU is a further
   2.3–5.2 points worse than on v6.18.
4. **ω and ρ have no measurable effect.** V1, V2 and V3 agree within
   ±0.1 points in every cell, including W5 with small maps, where ρ was
   supposed to matter:

   | W5, maps | ¼× | ½× | 1× |
   |---|---|---|---|
   | V3 − V1, paired | −0.10 ± 0.02 | +0.07 ± 0.05 | 0.00 |

   The Table 2 weights and recovery multipliers are almost constant within
   a map, so they don't change the ranking. **Recommendation:** present V1
   (idle-aware rate only) as the method, and ω/ρ as a negative ablation.
   The Table 2 cost model remains what turns hits into processing time.
5. **Deleting the filter entry on TCP FIN** gains +1.0 to +2.7 points with
   the stock kernel LRU, with no change to the eviction policy. In W2 at 8
   CPUs it beats V1 with β = 1 alone. Combined with V1 tuned it is the best
   or equal-best variant in every cell except W4, where V1 (β = 1) + FIN is
   0.17 points ahead.
6. **Frequency-based policies fail.** LFU loses 7–16 points and V0
   (decayed count) up to 1.4 points vs exact LRU, because finished flows
   keep high counts.
7. **Map-size sensitivity** (8 CPUs, 3 seeds; V1 with β = 1, before the
   zero-gap fix, vs kernel LRU; finding 9 has the post-fix sweep):

   | maps | ¼× | ½× | 1× | 2× |
   |---|---|---|---|---|
   | W1 | −0.32 ± 0.04 | +1.33 ± 0.05 | +3.01 ± 0.03 | +0.03 ± 0.00 |
   | W3 | −0.26 ± 0.05 | +0.96 ± 0.09 | +1.82 ± 0.03 | +0.78 ± 0.05 |
   | W5 | −0.39 ± 0.05 | +1.42 ± 0.07 | +4.11 ± 0.05 | +0.05 ± 0.02 |

   The gain peaks when the long-lived set *just* fits in the map but LRU's
   recency window does not. At ¼× (1024 filter entries for 3000 sparse
   flows), no policy can keep them, and V1 also loses about 1–3 points on the
   other classes. This is not sampling noise; see finding 8. At 2× there is
   no pressure.
8. **The ¼× regression (5 seeds, W1–W5, 8 and 48 CPUs; `results/archive/quarter_*`).**
   Change in per-packet cost vs kernel LRU v6.18, 8 CPUs, CIs ±0.03 or less
   (48 CPUs agrees except W4, which is 0.15–0.2 points worse there):

   | | exact LRU | V1 k=32 | k=64 | k=128 | k=256 | V1 + admission (k=32) | admission, k=128 |
   |---|---|---|---|---|---|---|---|
   | W1 | +0.09 | −0.32 | −0.49 | −0.63 | −0.72 | **−0.13** | −0.38 |
   | W2 | +0.05 | −0.46 | −0.63 | −0.75 | −0.84 | **−0.31** | −0.55 |
   | W3 | +0.09 | −0.26 | −0.41 | −0.53 | −0.62 | **−0.10** | −0.34 |
   | W4 | +0.30 | −0.31 | −0.51 | −0.67 | −0.78 | **−0.14** | −0.44 |
   | W5 | +0.07 | −0.39 | −0.57 | −0.72 | −0.81 | **−0.19** | −0.45 |

   - **Larger k makes it worse, at every step.** The closer V1 gets to evicting
     the true lowest score, the more it loses. So the score itself misranks
     entries at this size; our earlier explanation (sampling mistakes) was
     wrong. Random sampling was hiding part of the problem.
   - **Admission control helps but does not fix it.** It removes about a third (W2)
     to 60% (W3) of the loss at k=32, but every cell stays negative and exact
     LRU still beats it. It also needs a ghost table the size of the map.
   - **Where the loss falls (W1, 8 CPUs, fast-path share, kernel LRU → V1 k=32
     → k=256):** web 93.7% → 90.6% → 88.9%, mice 44.3% → 42.1% → 40.3%,
     elephants 99.9% → 98.9% → 98.0%. Pooled flows gain only 1.7% → 4.8% →
     5.2%, of a 92% ceiling.
   - The cause is found and partly fixed in finding 9. All numbers in this
     finding are from before the zero-gap fix.
9. **Cause of the ¼× loss, a bug fix, and the β/α sweep.**

   **Diagnosis.** `src/diagnose_evictions.py` checks every filter-cache
   eviction against the generator's ground truth: is the flow still alive,
   and how do V1's gap estimate and the flow's idle time compare with its
   true gap? In W1 at ¼× (β = 1, k = 32), the alive victims had gap estimates
   far below their true gap (median 0.12× for mice, 0.41× for web, 0.53× for
   elephants), and alive elephant and web victims had been idle for about 3–4
   true gaps. So both parts of the hypothesis hold: estimates biased low, and
   a survival term that is too steep for normal pauses.

   **Bug fix.** Part of the low bias was an estimator bug. A learning packet
   looks the filter entry up twice at the same timestamp (E-Prog, then
   EI-Prog after `-EEXIST`), and V1 recorded that as a gap of zero. Same-time
   lookups are now one arrival (`test_second_lookup_at_same_time_is_not_a_zero_gap`).
   - Effect at ¼× (W1, k = 32): −0.32 → −0.17 points.
   - Effect at 1×: at most 0.11 points in any scenario (W3 +1.82 → +1.93), so
     the main 5-seed table above stands.
   - The fix alone leaves a loss. Raising β removes it: in W1 at ¼×, evicted
     elephant flows that were still alive drop from 652 to 7, and web flows
     from 1,254 to 121.

   **Sweep** (all after the fix; 8 CPUs; 3 seeds; k = 32; W1–W5 at each size;
   `results/sweep_*`). Change in per-packet cost vs kernel LRU v6.18, averaged
   over the five scenarios, with the worst single cell out of the 15:

   | Setting | ¼× | ½× | 1× | mean | worst cell |
   |---|---|---|---|---|---|
   | exact LRU | +0.12 | +0.37 | +0.24 | +0.24 | −0.11 |
   | β = 1 (V1 as before) | −0.18 | **+1.32** | +3.02 | +1.39 | −0.30 |
   | β = 2 | −0.01 | +1.01 | +2.99 | +1.33 | −0.11 |
   | β = 4 | −0.01 | +0.64 | +2.94 | +1.19 | −0.05 |
   | β = 8 | −0.12 | +0.27 | +2.72 | +0.95 | −0.30 |
   | β = 1, α = 0.1 | −0.16 | +1.23 | +3.12 | +1.39 | −0.24 |
   | β = 1 + admission | −0.05 | +1.19 | **+3.20** | +1.45 | −0.18 |
   | **β = 4 + admission** | **+0.00** | **+1.45** | +2.94 | **+1.46** | −0.11 |

   - **β is a real trade-off.** Larger β stops the ¼× loss but gives up about
     half the ½× gain (β = 1: +1.32 → β = 4: +0.64). β = 8 is too lenient
     everywhere. At 1× every β ≤ 4 gives about +3.
   - **α barely matters** (within about 0.15 on average). The one exception is
     W2 at 1×, where α = 0.1 helps (+2.04 → +2.49).
   - **Admission control is worth keeping.** With β = 4 it makes ¼× neutral
     and gives the best ½× results, and with β = 1 it gives the best 1×
     results. Its largest single effect is in the storm scenario (W2 at 1×:
     +2.04 → +2.96), where it keeps one-off flows from displacing live ones.
   - **No single setting wins everywhere.** β = 4 + admission and β = 1 +
     admission tie on the mean (+1.46 vs +1.45) and differ in where they lose:
     β = 4 + admission at 1× in W2 (+1.65), β = 1 + admission at ¼× in W2
     (−0.18).
   - **At ¼×, exact LRU is still marginally best** (+0.05 to +0.30). Every V1
     setting is now within ±0.3 points of kernel LRU there, compared with
     −0.26 to −0.46 before.
   - **β = 2 + admission combines the two, and is the chosen setting
     ("V1 tuned").** Same grid, 3 seeds:

     | Setting | ¼× | ½× | 1× | mean | worst cell |
     |---|---|---|---|---|---|
     | **β = 2 + admission** | **+0.10** | +1.35 | +3.12 | **+1.53** | **−0.00** |

     It is the only setting never behind kernel LRU in any of the 15 cells.
     At ¼× it is level with exact LRU (+0.10 vs +0.12), and it is
     within 0.10 points of the best setting at ½× and 1×.

10. **V4, the deployable form (5 seeds, 1× maps; `results/main_*`).**
    Change in per-packet cost vs kernel LRU v6.18. Watermarks 95% / 85%
    unless stated; CIs ±0.06 or less except T = 100 ms (up to ±0.15) and the
    99/97 watermarks (up to ±0.23). Each cell is 8 CPUs / 48 CPUs.

    | | V1 tuned | V4, T = 1 ms | **V4, T = 10 ms** | V4, T = 100 ms | V4, T = 10 ms, 99/97 | V1 tuned + FIN | **V4 T = 10 ms + FIN** |
    |---|---|---|---|---|---|---|---|
    | W1 | +3.02 / +4.85 | +2.99 / +4.82 | **+2.98 / +4.81** | +0.45 / +2.33 | +2.75 / +4.59 | +3.03 / +4.86 | **+3.02 / +4.86** |
    | W2 | +2.41 / +3.79 | +1.54 / +2.94 | **+1.53 / +2.93** | −0.43 / +0.99 | +2.26 / +3.64 | +3.11 / +4.48 | **+3.10 / +4.48** |
    | W3 | +2.20 / +3.12 | +1.71 / +2.63 | **+1.73 / +2.66** | −4.96 / −3.98 | +0.45 / +1.38 | +2.84 / +3.75 | **+2.73 / +3.65** |
    | W4 | +3.88 / +5.66 | +3.77 / +5.55 | **+3.78 / +5.56** | −0.15 / +1.71 | +3.09 / +4.88 | +3.90 / +5.68 | **+3.83 / +5.61** |
    | W5 | +4.12 / +6.50 | +4.06 / +6.45 | **+4.05 / +6.44** | +0.83 / +3.30 | +3.77 / +6.17 | +4.14 / +6.53 | **+4.13 / +6.51** |

    - **At the code's map sizes, V4 keeps most of the gain.** With T = 10 ms
      it is within 0.1 points of V1 tuned in W1, W4 and W5, and still beats
      kernel LRU by 1.5–6.4 points everywhere.
    - **It loses 0.5–0.9 points in W2 and W3,** the scenarios where admission
      control mattered. In W2 (8 CPUs), pooled connections stay on the fast
      path for 70% of packets under V4 vs 82% under V1 tuned.
    - **FIN deletion closes that gap.** V4 + FIN is within 0.11 points of
      V1 tuned + FIN in every cell. **This is the recommended deployable
      design:** plain hash map, idle-aware score, a 10 ms evictor, and
      deleting filter entries on FIN.
    - **The period matters only once the map can fill between sweeps.** T = 1
      ms and T = 10 ms are the same (filling from 85% to 95% takes longer
      than 10 ms at these churn rates). At T = 100 ms the map sits full and
      rejects inserts for long stretches, and V4 is worse than kernel LRU in
      W2 (8 CPUs), W3 and W4 (8 CPUs); W3 loses 4–5 points.
    - **The watermarks are a trade-off.** Keeping 15% of the map free costs
      capacity; 99/97 keeps more entries (W2 improves) but leaves almost no
      room for bursts, so W3 drops to +0.45 / +1.38.
    - **Smaller maps hurt V4 much more than V1** (3 seeds, 8 CPUs, mean over
      W1–W5 vs kernel LRU; `results/sweep_*`):

      | maps | ¼× | ½× | 1× |
      |---|---|---|---|
      | exact LRU | +0.12 | +0.37 | +0.24 |
      | V1 tuned | +0.10 | +1.35 | +3.12 |
      | V4, T = 10 ms | **−1.96** (worst −3.00) | +0.39 (worst −0.01) | +2.81 |
      | V4, T = 10 ms, 99/97 | −5.57 | −1.94 | +2.45 |

      With 1024 filter entries, churn fills the free 10% within about one
      period, so inserts fail between sweeps. In that regime, kernel LRU is
      the better choice; a shorter period or larger free margin would be
      needed.
    - **The bookkeeping budget.** V1 and V4 also need the BPF programs to
      write a timestamp and a gap on every lookup, which the cost model does
      not include. That cost is per packet, so it subtracts directly: V4
      (T = 10 ms) stays ahead of kernel LRU as long as the bookkeeping costs
      less than 96 ns per packet in the worst cell (W2, 8 CPUs: 1.53% of
      6265 ns) and 112–421 ns in the others. For V1 tuned the worst-cell
      budget is 143 ns (W3, 8 CPUs).
    - **The bookkeeping cost, measured** (`validation/measure_bookkeeping.py`,
      `results/bookkeeping_cost.csv`, Linux 6.18 in WSL2). Four hand-assembled
      BPF programs, each run a million times through `BPF_PROG_TEST_RUN`, 7
      interleaved trials, medians, pinned to one CPU: LRU lookup 16 ns, HASH
      lookup 17 ns, HASH lookup + bookkeeping 30 ns, LRU lookup + bookkeeping
      31 ns. So the bookkeeping adds 13–15 ns per lookup, about 42 ns per packet
      for V4 and 45 ns for V1 (three lookups per fast-path packet) — inside
      both budgets. Net of it, V1 tuned saves 1.5–5.8 pp, V4 (T = 10 ms)
      0.9–5.8 pp and V4 + FIN 2.1–5.9 pp vs kernel LRU. Caveats: warm caches
      (a lower bound), and V1 tuned's ghost table was not measured.

Limitations and next steps:

- The kernel LRU model is validated on 6.18 at 8 CPUs (§10). Its 48-CPU and v5.14 results are not directly validated.
- V4 is a model. The daemon's own CPU cost and its races with the BPF
  programs are not measured. The bookkeeping cost was measured only in a
  warm-cache microbenchmark (finding 10).
- At ¼× map size, V1 tuned is level with exact LRU but not better. The β/α
  sweep used 3 seeds at 8 CPUs only; the main table uses 5 seeds at 8 and
  48 CPUs.
- In W4 (large cluster), admission costs about 0.17 points compared with
  β = 1. Not investigated.
- Packet costs are Table 2 means. Per-packet variance, CPU contention and
  the cost of the eBPF bookkeeping V1 would add are not modelled.
