# Inkling-2-Mini: shared lazy KV pool (TP1)

Branch `feature/inkling-kvpool-lazy` on AbsolomBane/veloGB10, on top of v0.8.1. It brings the Flash-Next EXL3
KV pool (`--kv-pool full|lazy`, `--kv-pool-gb`, `--fit-floor-gb`) to Inkling-2-Mini.

## Profile tested

```
--max-batch 4 --max-seq-len 1048576 --mtp on --inkling2-expert-act native --prefix-cache on
--kv-pool lazy --kv-pool-gb 40
```

Four lanes, each with the full 1,048,576-token window, share one 40 GB pool (~1.08M token positions with the
bundled MTP drafter, 36 KiB per token). Without the pool, one lane reserves ~36.8 GiB at 1M, so a GB10 fits a
single 1M lane.

## Why it matters, especially on smaller boxes

**The pool is what turns Inkling-2-Mini from a single-user model into a multi-user one.** Stock velo reserves the
whole window for every lane at boot, so memory decides the number of lanes before any request arrives: one 1M lane
costs ~36.8 GiB. With the pool, lanes pay only for the context they actually hold, and four 1M-window lanes share
what one used to take.

This matters most on machines with less memory than a 128 GB GB10, such as a 64 GB DGX Spark. With ~20 GB of
weights, a stock allocation leaves room for one lane with a modest window; a shared pool of ~15-20 GB would let
several lanes run side by side, each able to grow when the others are idle. That combination (a small, fast model
with vision and MTP, plus several concurrent users) is where Inkling-2-Mini fits best. *The 64 GB figures are an
estimate from the 128 GB measurements below; we have not run on a 64 GB box.*

## What moves to the pool

- 18 planes per lane: the 16 target full-attention planes and the 2 planes of the drafter's full layer.
- Sliding-window K/V, conv rings, the drafter's local layers and work buffers are allocated as before.
- Kernels and CUDA graphs see the same virtual layout; only physical backing changes.

Lazy mode rules:
- Admission checks the whole expanded prompt plus the first decode row (target and drafter) before any write.
- Prefill ensures each chunk; decode ensures `pos+1`; a speculative round ensures `pos+1+c` (c <= 7) before verify.
- An idle lane is trimmed to 4,096 rows; under pressure the smallest idle extents are evicted first, and the prefix
  entry is dropped before any row it covers is unmapped.
- A request that can never fit is refused; one that cannot fit yet waits, then gets a clean timeout;
  a running request that cannot grow ends with `finish=length`.
- `--kv-pool lazy` without `--kv-pool-gb` is refused. TP1 lazy serves up to 8 lanes (default 4). TP > 1 keeps the
  stock allocation.

## Correctness

- Greedy output byte-identical to stock and to `--kv-pool full` at 36, 64 and 200,006 prompt tokens
  (message, finish reason and usage), including a prefix-cache hit.
- Page and grid boundaries on the TC prefill and eager decode paths (1,023 to 4,097 prompt tokens), graph replay
  after unmap/remap, and forced exhaustion with a 1 GB pool: no device faults.
- CPU suite: 1,740 passed, 0 failed, 52 ignored. Teardown tests (partial boot failure, worker return, injected
  error and panic with queued graphs) pass.

## Pressure at boot profile (40 GB)

- Four simultaneous requests of 30k, 65k, 115k and 250k tokens all completed; minimum MemAvailable 34.2 GiB.
- A 1,048,575-token prompt reserved the full window; a second large prompt waited and got a clean timeout
  (~31 s) while the first kept prefilling; three idle lanes were evicted.
- With `--kv-pool-gb 55 --fit-floor-gb 17` (~1.49M positions) the same tests passed with a 20.3 GiB minimum.

## Throughput on the 4-lane profile (VeloBench 0.4.0, effort `low`)

Aggregate decode, concurrent requests on the same server and pool:

| Concurrent streams | Pure C code | Creative prose |
|---:|---:|---:|
| 1 | 75.3 tok/s | 29.2 tok/s |
| 2 | 113.0 tok/s | 52.2 tok/s |
| 4 | 177.0 tok/s | 103.1 tok/s |
| 8 ¹ | 233.2 tok/s | 125.8 tok/s |

¹ Same 40 GB pool with `--max-batch 8`. TP1 lazy now allows up to 8 lanes; 4 stays the default and the recommended
profile (the 6-hour soak ran on 4; 8 lanes were measured with VeloBench only). The pool and fit check needed no other change; MemAvailable at boot was ~33 GiB instead of ~36. Going from 4 to 8 streams adds
32% aggregate on code and 22% on prose, while each stream slows by about a third (code ~44 -> ~29 tok/s, prose
~26 -> ~16 tok/s) and time to first token roughly doubles (to ~1 s). Four lanes suit interactive and agent use;
eight suit batch work where only the total matters.

Cold prefill, one stream: 2,326 tok/s at 1.3k tokens, 2,690 at 10k, 1,865 at 82k. Time to first token with four
streams stayed under 1 s on these prompts.

## 6-hour soak (40 GB profile)

Four concurrent clients, reasoning effort `low`, contexts up to ~250k. Mix: short questions, growing multi-turn
conversations (prefix cache), needle-in-a-haystack at ~30k / ~100k / ~250k tokens with the needle at a random depth,
and 4K images. A greedy determinism probe every 30 minutes; memory and pool counters sampled every minute.

| | Result |
|---|---|
| Requests | 601, 0 errors, all `finish=stop` |
| Determinism probe | 12/12 identical |
| Images | 78/78 answered |
| Multi-turn / short | 160/160, 142/142 |
| Needle ~30k / ~100k / ~250k | 96/103, 74/75, 33/43 |
| MemAvailable minimum | 34.6 GiB |
| Pool mapped, maximum | 27.7 of 37.3 GiB |
| Evictions / waits / length ends | 0 / 0 / 0 |
| GPU temperature, maximum | 78 C |

Needle recall is a property of the model at that context length, not of the pool: the pool stores the same
K/V as the stock allocation (greedy byte-identical).

## Telemetry

Besides the shared `velogb10_kv_vmm_*` gauges (mode, pool, mapped, evictions, waits, length ends), Inkling now
exports the per-lane series used by the other servers: `velogb10_kv_lane_positions_{capacity,used,peak,cached}`
(a running lane's position; an idle lane's cached prefix).
