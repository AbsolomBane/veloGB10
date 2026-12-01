# Inkling-2-Mini: shared lazy KV pool (TP1)

Branch `feature/inkling-kvpool-v082` on AbsolomBane/veloGB10, on top of v0.8.2. It brings the Flash-Next EXL3
KV pool (`--kv-pool full|lazy`, `--kv-pool-gb`, `--fit-floor-gb`) to Inkling-2-Mini. The first version was built and
soaked on v0.8.1 (branch `feature/inkling-kvpool-lazy`); its results are kept below, after the v0.8.2 section.

## On v0.8.2 (this branch)

What changed in the port:
- v0.8.2 caps the drafter's full-attention layer at a 32,768-row ring, so no drafter plane is pooled: the pool backs
  the 16 target full-attention planes only (**32,768 B per token**, was 36,864). The same holds for DotH-DWarp.
- FP8 KV (`--kv-cache fp8`) and TP > 1 keep the per-lane allocation, with one notice (the pool backs FP16 KV).
  `--kv-cache auto` stays on FP16 when `--kv-pool lazy` is requested on one box: the lanes share the pool, so the
  stock "lanes x window would not fit" estimate does not apply.
- Before a speculative round (bundled MTP, DFlash2 or DWarp) the worker maps 16 rows ahead of every decoding lane
  (the most a round can write); if a lane cannot grow, the round is single-row for every proposer, copy drafts
  included. Piggybacked (Sarathi) decode rows are mapped before the fused forward. WFD is off in lazy mode.

Results (one GB10, same binary for every column):
- **Greedy parity:** stock (no pool), lazy 40 GB with the bundled MTP, and lazy 40 GB with DotH-DWarp-v1 give
  byte-identical receipts on the short, strict-prefix-hit and 200,006-token fixtures.
- **4 lanes x 1M, 40 GB pool:** four simultaneous 30k / 65k / 115k / 250k requests complete; mapped 15.4 GB;
  MemAvailable 48.0 GiB at ready and 46.9 GiB minimum (34.2 GiB on v0.8.1). Pressure: a 1,048,575-token prompt
  reserves its full window, a second 330k prompt waits and gets a clean timeout after ~31 s, no device fault,
  44.6 GiB minimum.
- CPU suite: 1,860 passed, 0 failed.

Aggregate decode, lazy 40 GB pool, 262k window, greedy C code (700 tokens per request) and prose (temperature 0.8):

| Streams (lanes) | Code: MTP | Code: DWarp | Prose: MTP | Prose: DWarp |
|---:|---:|---:|---:|---:|
| 1 (4) | 63 | 67 | 41 | 46 |
| 2 (4) | 120 | 128 | 58 | 64 |
| 4 (4) | 115 | 120 | 78 | 95 |
| 8 (8) | 184 | 214 | 106 | 133 |

Stock and lazy measure the same at every point (DWarp, 4 lanes: 120.3 vs 119.7 tok/s on code). With either drafter,
4 code streams give no more aggregate than 2 (drafts per round fall from ~6.2 to ~3.8, acceptance from ~0.79 to
~0.55); this is independent of the pool.

## KV spill

Inkling-2-Mini can spill idle prompt-end prefixes to NVMe with TP1, FP16 KV, a Lazy pool and prefix caching.
It supports plain decoding, bundled MTP and DWarp. An explicit spill directory is rejected at boot with TP > 1,
FP8 KV, non-Lazy KV, DFlash2 or disabled prefix caching. In those combinations, `--kv-spill auto` disables the
tier and emits one boot notice.

`--kv-spill off` is the default. Use `--kv-spill /path/to/dir` for NVMe or `--kv-spill auto` for
`/tmp/gb10_kv_spill`. Confirm that the chosen path is disk-backed before measuring. `--kv-spill-gb` sets
the retention cap in GiB, defaults to 64 and disables spill at zero. Each Inkling server needs its own
Inkling spill directory while running. EXL3 may share that directory because Inkling owns only
`conv<16hex>_rank0.iksp` and `.iksp.part` temporaries. Each family scans, adopts and sweeps its own extension.
Pre-merge experimental Inkling names stay outside the index.

Capture is attempted before an idle prefix is retired under pool pressure or displaced by another request.
The saved prefix must be deeper than the 4,096-row idle floor. The retention policy protects deeper entries
from shallower ones. The cost gate compares serial read and upload against re-prefill at 1,865 tok/s.
The worker fences the CUDA context and copies synchronously in chunks of at most 64 MiB. The existing background
writer persists the resulting independent buffer with temp-file sync and rename. The queue allows
max(cap/4, 10 GiB) pending bytes. Capture must also fit in Linux MemAvailable above the higher of the
Lazy fit floor and the memory watchdog floor, after reserving a 512 MiB margin and 64 MiB of staging.
If headroom drops during capture, the worker can abandon the copy before the next chunk.
The size is derived from the actual snapshot buffers. At boot the worker keeps that snapshot as the first lane's
spare, within the Lazy fit estimate.

On an in-RAM miss, the worker can restore the deepest compatible saved strict prefix to any idle lane.
Admission ensures the whole incoming prompt plus one row before upload. The record carries exact expanded token IDs
and image span tuples `(start, count, content_hash)`. The manifest digest covers the installed model and drafter,
ordered geometry, effective compute options and the kernel build ID. Host format changes use the payload version.
Checksums, sizes and identity are checked before upload. Restore budgets the read buffer and any missing snapshots
against the higher headroom floor. It samples headroom after a writer wait and again before upload.
Incompatible, missing or corrupt records and pre-copy refusals fall back to prefill. A CUDA copy error stops the
worker. A matching image must occupy the same span and have the same content hash. Features for any new images in
the suffix are generated normally. The disk policy retains a validated file after restore and skips capture when
the same key already has a durable file. Exact-prompt and truncated-prefix restores are outside this version.

A file is 92 B of headers, 32,772 B per cached token, 24 B per image and the fixed snapshot shown below.
The variable part is 16 target full-attention planes at 2,048 B per row plus one u32 ID. The fixed part
includes the target sliding and convolution snapshots and, when enabled, all drafter rings and conditioning
rows. Unused rows of partially filled drafter rings are zeroed in the record. The spill directory contains
prompt tokens and raw model state, so use a directory with appropriate local access controls.

| Fixed snapshot at context ≥ 32,768 | Bytes | Maximum text depth permitted by the file reader |
|---|---:|---:|
| Target only | 208,666,624 | 517,856 |
| Target + bundled MTP | 359,666,176 | 513,249 |
| Target + DWarp | 368,059,392 | 512,993 |

The 16 GiB payload limit applies at capture, boot adoption and restore. The context bound, images, writer
budget, disk cap and live MemAvailable can reduce the effective depth further. At 262,144 tokens one text file
is about 8.95 GB with MTP or 8.96 GB with DWarp.

### GPU acceptance plan

Use a fresh approved GPU window. Check that `:18301` and `:18391` have no listeners. Keep all test
spill directories and logs under this worktree and serve on `127.0.0.1:18391`. The two options for this
profile are bundled MTP or `--spec-source dwarp --draft-dir ~/models/inkling-2-mini-dotH-dwarp-v1`
in addition to the flags below.

```sh
cargo +1.98.0 build --release -j 4
cargo +1.98.0 test -j 8 --lib
target/release/gb10_inference --server --host 127.0.0.1 --port 18391 \
  --model-dir ~/models/inkling-2-mini --model-name inkling-spill-test \
  --max-batch 4 --max-seq-len 1048576 --mtp on --inkling2-expert-act native \
  --prefix-cache on --kv-pool lazy --kv-pool-gb 1 \
  --kv-spill "$PWD/target/spill-acceptance" --kv-spill-gb 64
```

1. **Pressure, parity and lane placement.** Use `/v1/tokenize` to fit the expanded prompt lengths below
   and to verify that an appended chat turn is a strict extension. On the same binary and drafter settings,
   collect each continuation from a cold `--kv-spill off` run. Fix the seed, use temperature 0 and keep the
   decode budget constant. Compare the complete response message, finish reason and aggregate token counts
   byte for byte. Check cache usage separately.

   Start each case with clean lane caches and a private empty test directory. Prime all four lanes with
   unrelated short prompts. Seed the prefix `p` on the least recently used lane
   with a one-token decode. Then submit an unrelated pressure prompt with a one-token decode. It chooses the
   next-oldest lane and needs all pool grid units beyond the other three floors. The seed must be evicted
   with a capture log showing `reason=eviction`. Confirm the file is durable before returning. For same-lane
   restore, submit the continuation to the newly empty lane. For cross-lane restore, repeat with fresh token
   identities and put a short unrelated prompt in the newly emptied lane before the continuation. Match
   capture and restore keys in the logs and check that the destination lane ID differs in the cross-lane case.
   Require a spill hit and `p` additional saved tokens in both cases for both drafters.

   | Seed depth | Pool (decimal GB) | Pressure prompt tokens | MTP file bytes | DWarp file bytes |
   |---:|---:|---:|---:|---:|
   | 4,097 | 1 | 16,383 | 493,933,152 | 502,326,368 |
   | 8,192 | 1 | 16,383 | 628,134,492 | 636,527,708 |
   | 32,768 | 2 | 45,055 | 1,433,539,164 | 1,441,932,380 |
   | 100,000 | 4 | 106,495 | 3,636,866,268 | 3,645,259,484 |
   | 260,000 | 10 | 290,815 | 8,880,386,268 | 8,888,779,484 |

2. **Four returning conversations.** Use a 16 GB pool. Seed unrelated 30,000, 65,000, 115,000 and
   250,000-token prefixes on separate lanes. Admit an unrelated 475,135-token pressure prompt, then wait
   for all four files to become durable. Return all four conversations simultaneously with short suffixes.
   Expect at least three pool evictions and four restored prefixes totaling 460,000 saved tokens. The first
   seed can be captured by take-over. Compare receipts and wall time to a spill-off cold run. Sample
   MemAvailable from launch through completion and require it to stay above the configured floor.
3. **Restart and foreign records.** Seed a durable record and add a sentinel named
   `conv0000000000000001_rank0.ksp` to the test directory. Restart the same binary and options on the same
   directory. Require the boot log to adopt the Inkling file, the sentinel's bytes to stay unchanged, and
   the continuation to restore. Confirm the Inkling file remains after the hit. Re-seed the same exact prompt
   and force another eviction. Confirm that the retained key has no new capture and its file remains unchanged.
   Repeat with a fresh seed and restart with `--inkling2-attn-single-pass` toggled. Require a spill miss and compare the result with a cold run under those changed flags.
   Test a truncated or checksum-corrupt Inkling file with the same fallback expectation.
4. **Images.** Include a small image before the seed's boundary and use `/v1/tokenize` to size the expanded
   prompt above the floor. Restore the continuation with the same image and compare it with a cold run.
   Repeat with a different image of the same dimensions while retaining the text and positions. The changed
   image must miss even when the expanded token IDs match. Also verify that an image newly added in the suffix
   is processed normally on a hit.
5. **Timing and disposition.** Per depth and drafter, report capture and restore `stall_ms`, cold re-prefill
   time to first token, and restore time to first token. Capture stall includes the fence, device readback and
   checksum. Restore stall includes the optional writer join, read, checksum, upload and snapshot restore.
   Check the eviction, spill writes, hits, misses and saved-token counters and inspect the server log for CUDA
   faults. Stop only the test process and leave `:18301` free.

## On v0.8.1 (first version)

### Profile tested

```
--max-batch 4 --max-seq-len 1048576 --mtp on --inkling2-expert-act native --prefix-cache on
--kv-pool lazy --kv-pool-gb 40
```

Four lanes, each with the full 1,048,576-token window, share one 40 GB pool (~1.08M token positions with the
bundled MTP drafter, 36 KiB per token). Without the pool, one lane reserves ~36.8 GiB at 1M, so a GB10 fits a
single 1M lane.

### Why it matters, especially on smaller boxes

**The pool is what turns Inkling-2-Mini from a single-user model into a multi-user one.** Stock velo reserves the
whole window for every lane at boot, so memory decides the number of lanes before any request arrives: one 1M lane
costs ~36.8 GiB. With the pool, lanes pay only for the context they actually hold, and four 1M-window lanes share
what one used to take.

This matters most on machines with less memory than a 128 GB GB10, such as a 64 GB DGX Spark. With ~20 GB of
weights, a stock allocation leaves room for one lane with a modest window; a shared pool of ~15-20 GB would let
several lanes run side by side, each able to grow when the others are idle. That combination (a small, fast model
with vision and MTP, plus several concurrent users) is where Inkling-2-Mini fits best. *The 64 GB figures are an
estimate from the 128 GB measurements below; we have not run on a 64 GB box.*

### What moves to the pool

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

### Correctness

- Greedy output byte-identical to stock and to `--kv-pool full` at 36, 64 and 200,006 prompt tokens
  (message, finish reason and usage), including a prefix-cache hit.
- Page and grid boundaries on the TC prefill and eager decode paths (1,023 to 4,097 prompt tokens), graph replay
  after unmap/remap, and forced exhaustion with a 1 GB pool: no device faults.
- CPU suite: 1,740 passed, 0 failed, 52 ignored. Teardown tests (partial boot failure, worker return, injected
  error and panic with queued graphs) pass.

### Pressure at boot profile (40 GB)

- Four simultaneous requests of 30k, 65k, 115k and 250k tokens all completed; minimum MemAvailable 34.2 GiB.
- A 1,048,575-token prompt reserved the full window; a second large prompt waited and got a clean timeout
  (~31 s) while the first kept prefilling; three idle lanes were evicted.
- With `--kv-pool-gb 55 --fit-floor-gb 17` (~1.49M positions) the same tests passed with a 20.3 GiB minimum.

### Throughput on the 4-lane profile (VeloBench 0.4.0, effort `low`)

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

### 6-hour soak (40 GB profile)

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

### Telemetry

Besides the shared `velogb10_kv_vmm_*` gauges (mode, pool, mapped, evictions, waits, length ends), Inkling now
exports the per-lane series used by the other servers: `velogb10_kv_lane_positions_{capacity,used,peak,cached}`
(a running lane's position; an idle lane's cached prefix).
