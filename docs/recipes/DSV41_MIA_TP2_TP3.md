# AbsolomBane DS4.1-Flash TP2-TP3: DeepSeek-V4.1-Flash (Mia EXL3 2.9 bpw + Engram) on two or three GB10 boxes, 1M context, 4 lanes

*AbsolomBane recipe, built on [veloGB10](https://github.com/sf-stav/veloGB10) by sf-stav and the Mia-AiLab EXL3 quantization.*

One build, two topologies, measured back to back on the same day with the same binary and the same benchmark:

- **TP=2 (two boxes):** full 1,048,576-token context, **4 concurrent lanes** sharing one KV page pool, prefix cache on every turn, and an **NVMe spill tier** for prefix states, on boxes that have only ~5–8 GB of free memory while serving.
- **TP=3 (three boxes, full mesh):** faster, with ~28–30 GB free per box. The same shared KV pool and NVMe spill now work at TP=3 too (branch `084-AB-ds41-tp3-kvpool`): by default 4 lanes × 1M from one 4M-token page pool.

The upstream guide runs this pack at TP=2 with two lanes at 64K context and recommends TP=3 or more for the full 1M window. This recipe serves 1M with four lanes on two boxes.

## 1. What this build adds compared with other recipes

Branch [`084-AB-ds41-tp2-kvspill`](https://github.com/AbsolomBane/veloGB10/tree/084-AB-ds41-tp2-kvspill) (commit `3121921`) = upstream v0.8.4 plus:

| Change | What it does |
|---|---|
| **Shared KV page pool at TP=2** (`--kv-pool lazy --dsv41-kv-pool-tokens 1048576`) | 2–4 lanes share one ~1M-token page budget instead of each lane reserving its own full window. A single lane can still use the whole 1M; extra requests wait in a queue instead of being cut. |
| **NVMe KV spill for prefix states** (`--dsv41-kv-spill-dir`, opt-in) | When the prefix pool must give a state back under memory pressure, the state is written to NVMe (O_DIRECT, the same key confirmed on both ranks) instead of being thrown away. The next turn of that conversation restores it from disk in ~1–2.5 s instead of recomputing a 160K–200K prefill (1–4.5 minutes). |
| **Memory admission and reserves for multi-lane TP=2** | The head reserves the tokenization transient, multi-lane graph growth and snapshot copies before it commits to them, and admits a prompt-end tail only when it fits. This keeps every rank at or above the governor line (watchdog floor + 1.5 GiB) with four 200K lanes. |
| **Node-memory governor** (from `084-AB-node-mem`) | The prefix-pool governor reads every rank's free memory and watchdog floor and budgets the pool by the tightest box. Before, it saw only the head while every rank holds a full copy of the pool. |
| **DS4.1 prefix cache at TP=2** (from `084-AB`) | The generic memory margin no longer evicts the DS4.1 pool between governor samples; `--dsv41-prefix-reserve-snap off` lets a TP=2 server keep a ~970K-token prefix state, with a live headroom check before every snapshot. |
| **TP=3 full-mesh fabric** (from `084-tp3-mesh`) | `--tp-fabric mesh` for three boxes where every pair is cabled directly. |
| **Shared KV pool and NVMe spill at TP=3** (branch [`084-AB-ds41-tp3-kvpool`](https://github.com/AbsolomBane/veloGB10/tree/084-AB-ds41-tp3-kvpool), commit `3df76a4` = `3121921` + 2 commits) | The pool and the spill tier run on every TP size from 2 up, not only on two boxes: page accounting, admission and the pressure guard read all ranks, and a spilled state is restored only after every rank confirms the same key. Greedy output is unchanged (same hashes with the pool off and on). |

Greedy output is deterministic: the same request gives byte-identical output on every run of a topology (checked at the start of every measured run below).

On `3121921` the KV pool and the spill tier run at TP=2 only; for them at TP=3 use `084-AB-ds41-tp3-kvpool` (section 8).

## 2. How we got to the memory settings

TP=2 is tight: each box holds about 98–100 GiB of weights out of 128 GB of unified memory. These are the steps, each one measured on hardware:

1. **Watchdog floor 5 GB → 4 GB → 3.5 GB.** The floor (`--mem-watchdog-gb`) is where the server exits to protect the box. At the 5 GB default the prefix pool had too little room to keep long conversations cached. At **3.5 GB** a one-lane server keeps a ~970K-token prefix state and serves turns 2 and 3 of a 970K conversation from cache.
2. **3 GB was tried and works, but leaves too little for the OS and desktop.** We stayed at 3.5 GB and made the server smarter instead of lowering the floor further.
3. **The governor line = floor + 1.5 GiB** (5.11 GB at a 3.5 GB floor). The server's memory governor lets the prefix pool keep states down to this line and gives them back below it. It is a target, not an alarm: under heavy load the minimum sits on the line within ~0.1 GB, and the 3.5 GB watchdog floor stays ~1.5 GB away.
4. **Shared KV pool and admission reserves** made 4 lanes fit at 1M: the lanes share pages instead of each reserving its own window, and the transients that used to push a rank under the line are reserved before they happen.
5. **NVMe spill** turned "the state was evicted" from a full recompute into a ~1–2.5 s restore.
6. **Engram row cache 512 MiB at TP=2** (see the table below). The velo default at TP=2 is 1024 MiB.

| `--engram-row-cache-mib` at TP=2, 4 lanes × 200K | Result |
|---|---|
| 1024 (velo default at TP=2) | All tests passed. With 4 × 200K agents the head dipped ~56 MB under the governor line, and all four prefix states went to NVMe for turn 2. |
| **512 (this recipe)** | All tests passed, the head stayed on the line (+32 MB), and **all four prefix states stayed in RAM** for turn 2. |
| 384 | All tests passed. No measurable memory gain over 512 (same line, −9 MB); one of four states went to NVMe. |
| 256 | One fatal Engram row-read timeout early in a benchmark run, right after boot, although the cache was not full. The cause has not been found, so we do not recommend it. |

Speed does not depend on the Engram row cache between 384 and 2048 MiB, at TP=2 or at TP=3 (decode, prefill and agents all within run-to-run noise). The memory it frees is used by the prefix pool.

At TP=3 the recipe keeps the velo default (2048 MiB): there is plenty of memory, and 512 measured the same speed.

## 3. Hardware and network

- **TP=2:** 2 × GB10 (128 GB unified memory each). Two direct QSFP cables, one per rail, between the ConnectX-7 ports that face each other. One /24 subnet per rail, **MTU 9000** on every RoCE interface. Each box passes the two RoCE devices that face its peer to `--rdma-dev` (find them with `ibdev2netdev`).
- **TP=3:** 3 × GB10 in a full mesh: every pair of boxes connected by two direct cables (one per rail, six cables in total), one subnet per link, MTU 9000. `--tp-fabric mesh` on every box.
- **Dual rail** (`--dsv41-dual-rail auto`, on by default when every box has both cables): exchanges of 16 KiB or more are split in two halves, one per rail. Measured against `off` on the same binary, same day:
  - **TP=3:** prefill **+4–6%** (VeloBench 8K / 64K: 4,093 / 4,233 vs 3,846 / 4,032 tok/s; cold 10K–307K prompts +2–3.5% on all ten runs, e.g. a 307K prompt in 83–85 s instead of 87–89 s); single-stream decode about the same to slightly better (code 120.1 vs 118.6 tok/s).
  - **TP=2:** prefill within ±3% (no measurable gain); single-stream decode about the same (code 89.0 vs 83.2 tok/s).
  - Greedy output is identical with dual rail on and off, at TP=2 and TP=3. Keep it on: it costs nothing. With `--dsv41-dual-rail off` the rail-2 cables carry no traffic and can be removed (with the server stopped).
- Disk: the head needs ~390 GiB for the model pack. Nodes keep their rank shards in `~/.cache/gb10_tp`. At TP=2 each box also needs room for the spill directory (`--dsv41-kv-spill-gb`, 10 GB in this recipe) on a local NVMe.

## 4. Box preparation (every box)

**GPU clock cap at 2200 MHz.** We cap the GPU clock on every box to keep temperatures down. **All numbers in this recipe were measured with this cap.** Prefill is GPU-bound, so an uncapped box will likely post higher prefill numbers than ours; that difference comes from the clock cap, not from the build or the flags.

```bash
sudo nvidia-smi -lgc 0,2200
```

Persistent across reboots, `/etc/systemd/system/gpu-clock-cap.service`:

```ini
[Unit]
Description=GB10 GPU clock cap 0-2200 MHz
After=nvidia-persistenced.service systemd-modules-load.service
Wants=nvidia-persistenced.service

[Service]
Type=oneshot
ExecStart=/usr/bin/nvidia-smi -lgc 0,2200
ExecStop=/usr/bin/nvidia-smi -rgc
RemainAfterExit=yes

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload && sudo systemctl enable --now gpu-clock-cap.service
```

**Keep the boxes cool.** The thermal guard paces GPU work from 85 °C. In a warm room it kicked in on one box during our 4-stream runs and cost ~25% of the aggregate speed, because at 4 streams every step waits for the slowest box. The same TP=3 run in a cooled room: 287.6 → 368.4 tok/s (code, 4 streams), with no change at 1–2 streams.

**Keep the thermal guard on** (the default). Do not pass `--thermal-guard off`.

**Keep the desktop light at TP=2.** Every GB counts; close the browser or force it to software rendering.

## 5. Build (one box with internet, then copy)

Rust 1.98.0 and CUDA 13.0 on aarch64:

```bash
git clone -b 084-AB-ds41-tp2-kvspill https://github.com/AbsolomBane/veloGB10.git
cd veloGB10
cargo +1.98.0 build --release --locked
./target/release/gb10_inference --version     # ... commit 31219214 ...
```

Copy the same binary to every box and check that the SHA-256 matches.

For the shared KV pool and spill at TP=3, build branch `084-AB-ds41-tp3-kvpool` (commit `3df76a4`) the same way.

## 6. Model

The ready-to-serve bundle (Mia-AiLab EXL3 2.9 bpw EAQ weights + stock FP8 Engram tables + precomputed manifests and hashes), on the head only:

```bash
hf download doth4580/DeepSeek-V4.1-Flash-1017-Mia-EXL3-2.9bpw-Engram \
  --local-dir ./DeepSeek-V4.1-Flash-1017-Mia-EXL3-2.9bpw-Engram
```

The first boot ships each node its weight segments and Engram heads over RDMA into its content-addressed cache. Warm restarts transfer nothing.

## 7. Launch: TP=2 (two boxes)

Node first (no model path; the head sends everything):

```bash
./gb10_inference --node --port 29500 \
  --rdma-dev <node-rail1-dev>,<node-rail2-dev> \
  --mem-watchdog-gb 3.5 \
  --dsv41-kv-spill-dir /path/on/node/nvme/spill --dsv41-kv-spill-gb 10 --dsv41-kv-spill-bounce-mb 32
```

Then the head:

```bash
./gb10_inference --server --port 18301 --model-name deepseek-v4.1-flash-mia \
  --model-dir ./DeepSeek-V4.1-Flash-1017-Mia-EXL3-2.9bpw-Engram \
  --tp 2 --nodes <node-rail1-ip>:29500 \
  --rdma-dev <head-rail1-dev>,<head-rail2-dev> \
  --max-batch 4 --kv-pool lazy --kv-pool-gb 1 --dsv41-kv-pool-tokens 1048576 \
  --max-seq-len 1048576 --max-tokens 131072 \
  --engram-row-cache-mib 512 --prefix-cache on \
  --mem-watchdog-gb 3.5 --dsv41-prefix-reserve-snap off \
  --dsv41-kv-spill-dir /path/on/head/nvme/spill --dsv41-kv-spill-gb 10 --dsv41-kv-spill-bounce-mb 32
```

| Flag | Why |
|---|---|
| `--max-batch 4 --kv-pool lazy` | four lanes draw their KV position pages from one shared physical pool |
| `--kv-pool-gb 1 --dsv41-kv-pool-tokens 1048576` | the pool's physical cap: at most 1 GB, trimmed to the pages of one 1M-token window. All four lanes share that budget, and one lane can still use all of it |
| `--max-seq-len 1048576` | the model's full trained window |
| `--engram-row-cache-mib 512` | half the TP=2 default; the freed memory keeps prefix states in RAM (section 2) |
| `--prefix-cache on` | reuse the computed prefix of earlier turns |
| `--mem-watchdog-gb 3.5` on **both** boxes | the floor is per box, and the governor budgets the pool by each box's own floor; a node left at the 5 GB default shrinks the cache for both |
| `--dsv41-prefix-reserve-snap off` | lets the pool hold very long prefix states, with a live headroom check before every snapshot |
| `--dsv41-kv-spill-dir` on **both** boxes | each rank writes its half of a prefix state to its own local NVMe; both ranks must confirm the same key before a restore |
| `--dsv41-kv-spill-gb 10 --dsv41-kv-spill-bounce-mb 32` | spill budget per box (default and maximum 10) and the pinned bounce buffer (default 32, maximum 64) |

## 8. Launch: TP=3 (three boxes, full mesh)

On each of the two nodes:

```bash
./gb10_inference --node --port 29500 --tp-fabric mesh --mem-watchdog-gb 3.5
```

Then the head:

```bash
./gb10_inference --server --port 18301 --model-name deepseek-v4.1-flash-mia \
  --model-dir ./DeepSeek-V4.1-Flash-1017-Mia-EXL3-2.9bpw-Engram \
  --tp 3 --tp-fabric mesh --nodes <node1-ip>:29500,<node2-ip>:29500 --dsv41-dual-rail auto \
  --max-batch 4 --max-seq-len 1048576 --max-tokens 131072 \
  --prefix-cache on --mem-watchdog-gb 3.5
```

This is the plain TP=3 recipe on `3121921`: each lane allocates its own KV. The Engram row cache stays at the velo default (2048 MiB).

**TP=3 with the shared KV pool (branch `084-AB-ds41-tp3-kvpool`, our default).** Same node command; on the head replace `--max-batch 4` with:

```bash
  --max-batch 4 --kv-pool lazy --kv-pool-gb 4
```

`--kv-pool-gb 4` is ~4.4M tokens of KV pages per box (1M tokens take ~0.96 GB at TP=3), so all four lanes can hold 1M at the same time. For more agents at once with a shared 1M budget, use `--max-batch 6 --kv-pool lazy --kv-pool-gb 1 --dsv41-kv-pool-tokens 1048576`: a lane that does not fit waits in the queue instead of being cut.

Optional NVMe spill at TP=3: add `--dsv41-kv-spill-dir <local nvme dir> --dsv41-kv-spill-gb 10 --dsv41-kv-spill-bounce-mb 32` on **every** box (head and both nodes).

The server speaks the OpenAI chat-completions API on the head's port. Set your client's context length to 1,048,576.

## 9. Check it

- **Determinism:** send the same greedy request twice; the outputs must be byte-identical.
- **Cache:** in a multi-turn chat, every turn after the first should report `cached` tokens equal to the previous prompt.
- **Memory (TP=2):** under load, the head's MemAvailable should settle at the governor line (floor + 1.5 GiB, about 5.1 GB at a 3.5 GB floor), never near the 3.5 GB floor.
- **Spill (TP=2):** the head log shows `dsv41 kv spill: ... spilled to <key> on every rank` when a state goes to NVMe, and restores are logged too.

## 10. Measured: TP=2 and TP=3 back to back

Same binary (`3121921`), same day, same VeloBench runner, GPU clock capped at 2200 MHz on every box, thermal guard on, cooled room (the thermal guard paced the GPUs only a few times per run). TP=2 with the flags of section 7 (Engram 512 MiB), TP=3 with the flags of section 8. Greedy determinism hashes matched at the start of every run.

### VeloBench, concurrent generation (aggregate tok/s)

| Test | TP=2 | TP=3 | TP=2 / TP=3 |
|---|---:|---:|---:|
| Code, 1 stream | 89.3 | 115.7 | 77% |
| Code, 2 streams | 170.4 | 222.7 | 77% |
| Code, 4 streams | 210–295 ¹ | 297–368 ¹ | — |
| Creative (sci-fi), 1 stream | 56.7 | 68.9 | 82% |
| Creative (sci-fi), 2 streams | 106.1 | 133.2 | 80% |
| Creative (sci-fi), 4 streams | 192.1 | 225.3 | 85% |

¹ Code at 4 streams varies a lot between runs of the same build and flags: on TP=2 224.7, 294.8 and 209.7 tok/s; on TP=3 297.2, 352.1, 365.1 and 368.4 tok/s in a cooled room (287.6 in a warm room with thermal pacing). The other cells were stable within a few percent.

### VeloBench, prefill and decode (single stream)

| Test | TP=2 | TP=3 |
|---|---:|---:|
| Prefill 8K | 3,277 tok/s | 4,022 tok/s |
| Prefill 64K | 3,354 tok/s (TTFT 21.8 s) | 4,165 tok/s (TTFT 17.6 s) |
| Prefill at ~33K | ~2,650 tok/s | ~3,280 tok/s |
| Decode at 8K depth | 60–68 tok/s | 88–92 tok/s |
| Decode at 32K depth | 58–65 tok/s | 83–96 tok/s |

### Four agents × ~200K tokens, two turns each

Four concurrent conversations of 160,690 / 171,353 / 188,128 / 195,494 tokens. Turn 1 starts cold; turn 2 appends a short question to the same conversation.

| | TP=2 | TP=3 |
|---|---:|---:|
| Turn 1, time to first token, first agent served | 60.4 s | 47.7 s |
| Turn 1, time to first token, last agent served | 266.1 s | 211.9 s |
| Turn 2, cached share of the prompt | 99.98% | 99.98% |
| Turn 2, time to first token | 1.4–2.3 s | 0.4–0.7 s |
| Lowest MemAvailable during the run | head 5.14 GB, node 6.10 GB | 28.3–30.8 GB per box |

At TP=2, when a turn-2 state had been moved to NVMe, the restore took 1.2–2.6 s end to end (the same as a RAM hit, within noise), and the spilled state was byte-identical on both ranks (same key, 150–182 MB per rank, written in 147–190 ms).

**TP=2 gives ~77–85% of TP=3's speed with two boxes instead of three**, while holding four 200K conversations at 1M context.

### TP=3 with the shared KV pool and NVMe spill (`3df76a4`)

Same boxes, clock cap and VeloBench runner. Greedy hashes were identical with the pool off and on, and with spill on.

| VeloBench (aggregate tok/s) | 1 stream | 2 streams | 4 streams | 6 streams |
|---|---:|---:|---:|---:|
| Code, 4 lanes, `--kv-pool-gb 4` | 115.3 | 221.8 | 290.6 | — |
| Code, 6 lanes, shared 1M | 114.3 | 221.1 | 375.9 | 272.3 |
| Sci-fi, 4 lanes, `--kv-pool-gb 4` | 69.4 | 131.9 | 164.5 | — |
| Sci-fi, 6 lanes, shared 1M | 69.4 | 132.3 | 227.2 | 269.8 |

Prefill with the pool: 8K ~4,000 tok/s, 64K ~4,160–4,180 tok/s, the same as without it. The 4-stream cells vary between runs (see note 1); one or two streams and prefill do not.

- **Six agents, shared 1M pool:** 1.28M prompt tokens in turn 1, so the sixth request waited in the queue while the pool was full, then ran; all six finished and turn 2 reused each previous prompt in full. Lowest free memory 27–31 GB per box.
- **Three turns at ~970K on one lane:** turns 2 and 3 reused 969,774 and 969,795 tokens and took 1.5 s each (TTFT ~0.3 s); all answers correct. Lowest free memory 18–22 GB per box.
- **NVMe spill at TP=3:** with the prefix memory budget set to 0, every state went to disk; the same 8 `.kv` files (4–33 MB) appeared on all three boxes, every restore was confirmed on every rank, and turn 2 of two 28.8K-token agents reused 100% of the prompt with TTFT 0.38 s (cold turn 1: 8.9–17.9 s).

## 11. Known limits

- At TP=2, under four long lanes, the head works on the governor line by design (about 5.1 GB free at a 3.5 GB floor). Do not run other memory-heavy programs on the TP=2 boxes.
- `--engram-row-cache-mib 256` at TP=2 hit one fatal Engram row-read timeout early in a benchmark run (not reproduced; cause not found). Use 512.
- Code at 4 streams varies a lot between runs, on TP=2 and TP=3 (see note 1). Repeat it before comparing builds.
- After switching to a newly built binary, the first boot can run noticeably slower for its first benchmark (we saw ~25% lower prefill on one TP=2 first boot; a second boot was back to normal). Do one warm-up boot before measuring.
- On `3121921` the KV pool and the spill tier are TP=2 only; use `084-AB-ds41-tp3-kvpool` for them at TP=3.
- DSpark verifies at most 24 rows per round, and each lane takes one row before its drafts. With more than four lanes each lane gets fewer drafts, so code throughput at 6 or 8 streams can be lower than at 4 (we measured 375.9 → 272.3 tok/s from 4 to 6 streams; sci-fi still rose, 227.2 → 269.8). The DS4.1 server runs at most 8 lanes.
- The recipe keeps the default FP32 TP wire. We measured `--dsv41-wire-bf16 on --dsv41-prefill-bf16-partials on` at TP=2: prefill within 0–4% of FP32, generation within run-to-run noise, and greedy output no longer deterministic (the same request gave different outputs twice). Not used.

## Credits

Thank you to everyone whose work this recipe stands on:

- **[sf-stav](https://github.com/sf-stav)**: author of the [veloGB10](https://github.com/sf-stav/veloGB10) engine, the EXL3 and DS4.1 runtime, Velo-Fabric TP, the prefix cache, the memory governor this build extends, and the VeloBench suite we measured with.
- **Mia-AiLab** ([Hugging Face](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw), [@MiaAI-Lab](https://github.com/MiaAI-Lab)): the EXL3 2.9 bpw EAQ quantization of DeepSeek-V4.1-Flash-1017 and the DS4.1 reference work that made TP=2 possible.
- **[DeepSeek-AI](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)**: the base model and the Engram tables.
- **[doth4580](https://huggingface.co/doth4580/DeepSeek-V4.1-Flash-1017-Mia-EXL3-2.9bpw-Engram)**: the ready-to-serve bundle with precomputed manifests and hashes.
- **Upstream contributors** whose work is in the path this recipe uses (details in the upstream [CREDITS.md](https://github.com/sf-stav/veloGB10/blob/main/CREDITS.md)):
  - [@vcruz305](https://github.com/vcruz305): the EXL3 implementation the engine's EXL3 path grew from;
  - [@seanlinmt](https://github.com/seanlinmt): TP network bring-up (RoCEv2 GID auto-detect, explicit CUDA device);
  - [@Morxi](https://github.com/Morxi): RDMA address discovery on point-to-point prefixes;
  - [@jeffpeng3](https://github.com/jeffpeng3): reused host buffers and io_uring shard streaming for faster EXL3 cold loads;
  - [@ablake4427](https://github.com/ablake4427): the TP=2 pairwise rendezvous fix before back-to-back agrees;
  - [@jetnet](https://github.com/jetnet): `--gpu-wait` on DSpark draft rounds;
  - [@ccgauvin94](https://github.com/ccgauvin94): serving the shared lazy KV pool on TP ranks, the base of the multi-lane work here;
  - and every contributor, reporter and benchmarker listed in the upstream CREDITS.md and on the NVIDIA developer forum.
- **[@AbsolomBane](https://github.com/AbsolomBane)**: this recipe, the DS4.1 prefix-cache, node-memory governor, multi-lane TP=2 admission and NVMe spill changes, and the shared KV pool (`--kv-pool`, upstream #43/#55).
