//! DSV4.1 TP (leg MEM1): the memory of a serving rank.
//!
//! On a GB10 the device allocations come out of the same unified memory as the host, and the memory watchdog
//! (`--mem-watchdog-gb`, default 5 GB of MemAvailable) exits the process before the box runs dry. At TP2 the head
//! holds ~99 GiB of weights, so everything else this rank keeps decides whether a long session survives. This file:
//!
//! * the formulas of what the forward allocates (`lane_bytes`, `arena_bytes`, `fixed_bytes`, `snap_bytes`, the MoE
//!   scratch estimate): `TpModel::new` and the snapshot use them, and the memory-fit check of the boot
//!   (`load::fit`) predicts with the same ones;
//! * the SCRATCH need: every linear / MoE call checks its scratch against the backend's own bound (`glue::linear`,
//!   `moe_ex`), so the scratch is the largest bound over every weight the forward calls, at the row classes it calls
//!   them at (decode / verify <= 32 rows, prefill up to the chunk), instead of a fixed 1 GiB;
//! * the LEDGER: what this rank holds by part and the box's MemAvailable at each boot phase (one boot line, one
//!   breakdown line at `--log-level debug`, `velogb10_dsv41_mem_*` on `/metrics`);
//! * TRIMS: freed device memory back to the box (`cuMemPoolTrimTo` on the default pool after a sync), freed host
//!   memory too (`malloc_trim`);
//! * the PRESSURE GOVERNOR of the head's lane loop: the prefix pool may hold its states plus what is free above
//!   `floor + reserve`; below that line it gives states back (least recently used first; every rank frees them with
//!   the next op) and the trims run. `reserve` = 1.5 GiB (the box's other processes, the transients of a call) plus one
//!   prefix state of the longest context (the snapshot is copied before the pool decides whether it keeps it).

use super::fwd::{TpLayer, TpModel, HEAD_MAX};
use crate::copy_span::copy_index_bytes_per_lane;
use crate::dsv41::config::Dsv41Config;
use crate::dsv41::weights::{BackendKind, DenseWeight};
use anyhow::{ensure, Context, Result};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::Mutex;
use std::time::{Duration, Instant};

pub const GIB: u64 = 1 << 30;
pub const MIB: u64 = 1 << 20;

/// Captured decode / verify / draft-step graphs one rank keeps at most (the least recently used one is destroyed
/// above it): with 4 lanes the keys are (active lanes, draft length, context class), more than a session needs at once.
pub const GRAPH_CAP: usize = 64;
/// A captured graph's device bytes before the boot measures one (the fit's estimate).
pub const GRAPH_EST: u64 = 4 * MIB;
/// The CUDA context, the loaded modules and the process's own host memory after the trims (tokenizer, census, the
/// lane loop): the fit's allowance (the boot ledger measures the real figure: `velogb10_dsv41_mem_bytes{part="process"}`).
pub const PROCESS_EST: u64 = 1280 * MIB;
/// The DSpark round's buffers and the penalty counts (the fit's estimate; the ledger has the real figure).
pub const SPEC_EST: u64 = 48 * MIB;
/// What the governor keeps free above the memwatch floor besides one prefix state.
pub const RESERVE: u64 = 3 * GIB / 2;
/// The per-token host copies a lane keeps at decode start: the full context, the lane history and the pool's
/// Entry.tokens (~4 B each), plus the sync's temporary full vector. The CopySpan index itself is bounded to the recent
/// window and charged per active lane by `copy_index_bytes_per_lane`.
pub const HOST_COPY_BYTES_PER_TOKEN: u64 = 16;
/// Host bytes a large prompt's tokenization transient costs per token: tokenizers 0.19 `Encoding` keeps
/// `tokens: Vec<String>` (a 24 B header plus a heap string per token), ids / type ids / offsets / masks and the
/// BPE merge scratch. Measured on the head: ~0.5 GB for ~1.05M tokens (470-600 B/token).
pub const TOK_TRANSIENT_PER_TOKEN: u64 = 640;
/// Text bytes per token the reservation estimate assumes, as `text_bytes * 2 / 9` (the fix2 extra phase's
/// ~4.7 MB texts tokenized to ~1.04-1.07M tokens).
pub const TOK_TEXT_BYTES_PER_TOKEN: u64 = 9;
/// Prompts below this estimated token count tokenize without a reservation. Leg PFX6: 64K, not 256K: in the fix4
/// hardware run three agents' 160-188K-token turns tokenized together, none reserved, and the head crossed the line by
/// 115 MB (host_anon +307 MB in 0.5 s). A reservation does not make a request wait while the box has room.
pub const TOK_RESERVE_MIN_TOKENS: u64 = 64 * 1024;
/// A CUDA graph instantiation's device bytes (measured 12-30 MB per capture in the fix2 multi-lane run).
pub const GRAPH_CAPTURE_EST: u64 = 24 * MIB;
/// The head keeps this much above the line when it evicts for a multi-lane graph growth (hysteresis).
pub const EVICT_MARGIN: u64 = 64 * MIB;
/// Snapshots at least this large trim the host heap and the pool's slack before allocating.
const SNAP_TRIM_MIN: u64 = 64 * MIB;
/// Charge factor for a snapshot allocation, in milli-units: measured 1.02x steady-state and 1.61x worst case.
static SNAP_COST_MILLI: AtomicU64 = AtomicU64::new(1600);
/// The Engram row cache's smallest size the fit caps it to.
pub const CACHE_FLOOR_MIB: u64 = 512;

fn b256(n: usize) -> u64 { n.max(256) as u64 }
fn a256(n: usize) -> usize { (n + 255) / 256 * 256 }

/// The two activation arenas' size each (layer l's outputs stay valid while layer l + 1 runs): 512 KiB per row of the
/// largest call, at least 256 MiB.
pub fn arena_bytes(max_rows: usize) -> usize { (256usize << 20).max(max_rows << 19) }

/// Device bytes of one TP lane (`TpModel::new_lane`, buffer for buffer): per layer the SWA ring and the call's linear
/// rows, per KV source the caches for `max_seq` positions, the frontier ring and the latent rows.
pub fn lane_bytes(cfg: &Dsv41Config, max_rows: usize, max_seq: usize) -> u64 {
    let hd = cfg.head_dim;
    let (slots, lin) = (cfg.swa_slots(), max_rows + cfg.window);
    let win = b256(slots * hd) + b256(slots * hd / 32) + b256(lin * hd) + b256(lin * hd / 32);
    let mut t = win * cfg.layers as u64;
    for &s in &cfg.kv_sources {
        let ratio = cfg.ratio(s);
        let cap = max_seq / ratio.max(1) as usize + 2;
        t += b256(cap * 288) + b256(cap * 64) + b256(cap * 4) + b256((max_rows + 1) * hd * 2);
        if ratio >= 2 { t += 2 * b256(cfg.frontier_rows(ratio) * hd * 4); }
    }
    t
}

/// The pieces of one prefix state of a lane at `pos` positions, in the order `TpModel::snapshot` copies them, as
/// (offset, bytes) inside its one allocation: per layer the ring (q, s), per KV source (ascending) its main KV,
/// index-K q / s planes up to its groups and (ratio >= 2) its two frontier planes.
pub fn snap_layout(cfg: &Dsv41Config, pos: usize) -> (Vec<(usize, usize)>, usize) {
    let hd = cfg.head_dim;
    let slots = cfg.swa_slots();
    let mut v = Vec::new();
    let mut off = 0usize;
    let mut put = |n: usize, v: &mut Vec<(usize, usize)>| { v.push((off, n)); off += a256(n); };
    for _ in 0..cfg.layers { put(slots * hd, &mut v); put(slots * hd / 32, &mut v); }
    let mut srcs = cfg.kv_sources.clone();
    srcs.sort_unstable();
    for s in srcs {
        let ratio = cfg.ratio(s);
        let n = pos / ratio.max(1) as usize;
        put(n * 288, &mut v); put(n * 64, &mut v); put(n * 4, &mut v);
        if ratio >= 2 { let rr = cfg.frontier_rows(ratio) * hd * 4; put(rr, &mut v); put(rr, &mut v); }
    }
    (v, off.max(256))
}

/// Device bytes of one prefix state at `pos` positions (`snap_layout`'s total).
pub fn snap_bytes(cfg: &Dsv41Config, pos: usize) -> u64 { snap_layout(cfg, pos).1 as u64 }

/// The forward's fixed buffers besides the arenas, the scratch and the lanes (`TpModel::finish_new`): the two frames
/// (hidden + mix rider + Engram rider per row), the embedding broadcast, the Engram output, the per-index-source
/// selections, the candidate union, the attention decode scratch, the head rows, positions and ids.
pub fn fixed_bytes(cfg: &Dsv41Config, max_rows: usize, n_own: usize) -> u64 {
    use super::frame::MIX_STRIDE;
    let h = cfg.hidden;
    let frame = b256(max_rows * (h + MIX_STRIDE + (cfg.hc + 1) * h) * 4);
    let (pp, cc) = crate::dsv41::gpu::attn::DecodeScratch::bytes(HEAD_MAX, cfg.heads, crate::dsv41::gpu::attn::MAX_SPLITS);
    let rows = HEAD_MAX.max(max_rows);
    2 * frame + b256(max_rows * h * 4) + b256(2 * max_rows.max(1) * n_own.max(1) * 256 * 2) + b256(rows * 4) + b256(pp) + b256(cc)
        + b256(rows * std::mem::size_of::<super::comm::TpRow>()) + b256(rows * std::mem::size_of::<super::comm::TpOut>()) + 2 * b256(max_rows * 4)
        + 4 * 256 + b256(super::fwd::MAX_ROW_BLOCKS * 8 * crate::dsv41::gpu::indexer::CAND_BLOCKS * 4) + 256
        + cfg.index_sources.len() as u64 * b256(max_rows * 512 * 4)
        + b256(max_rows)
}

/// The MoE scratch the prefill rows need before the weights are loaded (the fit; KE2 / PK2's wide layout: the routed
/// pairs plus the shared expert's rows, their gate / up f32, the activation fp16 and the down f32 at the rank's inner width).
pub fn moe_scratch_est(cfg: &Dsv41Config, world: usize, rows: usize) -> u64 {
    let rows = rows.min(16384);
    let p = rows * (cfg.top_k + 1);
    let inter_ld = (cfg.moe_inter / world.max(1)).div_ceil(128) * 128;
    (p * 2 * inter_ld * 4 + p * inter_ld * 2 + p * cfg.hidden * 4) as u64 + 16 * MIB
}

/// The Engram runtime's (pinned cache + slot tables, host index) bytes for a `cache_mib` cache (EIO's `RowCache`:
/// per slot key / refs / clock / free list, an open-addressed index of twice the slots).
pub fn engram_bytes(cache_mib: u64) -> (u64, u64) {
    let slots = (cache_mib * MIB / crate::dsv41::gpu::engram::SLOT_STRIDE as u64).max(1);
    (slots * crate::dsv41::gpu::engram::SLOT_STRIDE as u64 + 8 * MIB, slots * 17 + (2 * slots).next_power_of_two() * 12)
}

// ---------------------------------------------------------------------------------------------------------------------
// the scratch need
// ---------------------------------------------------------------------------------------------------------------------

fn lin_need(w: &(DenseWeight, BackendKind), rows: usize) -> usize { crate::dsv41::fwd::glue::backend(w.1).scratch_bytes(&w.0, rows) }

/// The scratch every linear / MoE call of `layers` needs at the rows the forward calls them at: trunk layers (index
/// < `n_trunk`) at 1..=32 rows (decode / verify) and 33..=`max_rows` (prefill, the wide family), DSpark stages at
/// <= 32 rows, the head at <= `HEAD_MAX` rows and at 33 (a prefill's head runs padded to the wide family).
pub fn scratch_need(layers: &[Option<TpLayer>], head: Option<&(DenseWeight, BackendKind)>, n_trunk: usize, max_rows: usize) -> Result<usize> {
    use crate::dsv41::weights::exl3::moe::{scratch_for, MoePath};
    let dec = [1usize, 2, 4, 8, 16, 24, 32];
    let mut need = 0usize;
    for (l, tl) in layers.iter().enumerate() {
        let Some(tl) = tl else { continue };
        let mut rows: Vec<usize> = dec.to_vec();
        if l < n_trunk && max_rows > 32 { rows.push(33); rows.push(max_rows); }
        for &r in &rows {
            match tl.w.moe.as_ref() {
                Some((mw, BackendKind::Exl3)) => need = need.max(scratch_for(mw, Some(&tl.shared), r, MoePath::Auto)?),
                Some((mw, BackendKind::Native)) => need = need.max(crate::dsv41::weights::native::moe::scratch_bytes(mw, r)),
                _ => {}
            }
            for w in tl.w.lin.values() { need = need.max(lin_need(w, r)); }
            need = need.max(lin_need(&tl.wq_b, r)).max(lin_need(&tl.wo_b, r));
            for e in &tl.engram { need = need.max(lin_need(&e.w, r)); }
        }
    }
    if let Some(h) = head { for r in (1..=HEAD_MAX).chain([33]) { need = need.max(lin_need(h, r)); } }
    Ok(need.div_ceil(1 << 20) << 20)
}

// ---------------------------------------------------------------------------------------------------------------------
// the box
// ---------------------------------------------------------------------------------------------------------------------

/// `/proc/meminfo` MemAvailable in bytes.
pub fn avail() -> Option<u64> { crate::uma_mem::avail() }

/// Sample local allocation events on each rank write-side, without another TP message or GPU fence.
pub(super) fn trace(model: &TpModel<'_>, event: &str, value: u64) {
    if !crate::boot_report::debug() || (model.world != 2 && model.kv_pool_bytes().is_none()) { return; }
    let time = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
    let available = avail().unwrap_or(0);
    let (reserved, used) = pool_mem(&model.f.g.dev);
    let (anon, shared) = rss();
    let graphs = model.graphs.as_ref().map_or(0, |g| g.bytes());
    crate::reprintln!("[dsv41-mem] time_ns={} rank={} event={event} value={value} available={available} cuda_reserved={reserved} cuda_used={used} host_anon={anon} host_shared={shared} graphs={graphs}",
        time.as_nanos(), model.rank);
}

/// Leg PFX4: a snapshot the engine refused, with the numbers. The head runs the admission; the node sees the
/// same evictions and frees, so this line is the receipt for both ranks.
pub fn trace_refused(model: &TpModel, reason: &str, est: u64, budget: u64, live: u64, is_tail: bool) {
    if !crate::boot_report::debug() || (model.world != 2 && model.kv_pool_bytes().is_none()) { return; }
    let time = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
    let available = avail().unwrap_or(0);
    let (reserved, used) = pool_mem(&model.f.g.dev);
    let (anon, shared) = rss();
    let graphs = model.graphs.as_ref().map_or(0, |g| g.bytes());
    crate::reprintln!("[dsv41-mem] time_ns={} rank={} event=snapshot-refused reason={reason} est={est} budget={budget} live={live} tail={} available={available} cuda_reserved={reserved} cuda_used={used} host_anon={anon} host_shared={shared} graphs={graphs}",
        time.as_nanos(), model.rank, is_tail as u8);
}

/// One `/proc/meminfo` field in bytes.
pub fn meminfo(key: &str) -> Option<u64> { crate::uma_mem::meminfo(key) }

/// The memwatch floor in bytes (`--mem-watchdog-gb`, default 5; 0 = the watchdog is off: no floor).
pub fn floor() -> u64 { crate::uma_mem::floor() }

/// What the kernel can give a new process besides MemAvailable: half of the box's anonymous and shared pages, as far as
/// the free swap holds them (other processes' idle pages move to swap when the weights load; GR's boot moved ~6 GB).
pub fn swap_reclaimable() -> u64 { crate::uma_mem::swap_reclaimable() }

/// This process's resident host memory: (anonymous, shared) bytes (`/proc/self/status`).
pub fn rss() -> (u64, u64) { crate::uma_mem::rss() }

/// The default memory pool of the device: (reserved, used) bytes (`cuMemPoolGetAttribute`).
pub fn pool_mem(dev: &cudarc::driver::CudaDevice) -> (u64, u64) { crate::uma_mem::pool_mem(dev) }

/// Freed memory back to the box: the device synchronised, the default pool trimmed to what is in use, the host heap's
/// free pages returned (`malloc_trim`). Never fails the caller (the trims are an optimisation).
pub fn trim(dev: &cudarc::driver::CudaDevice) {
    crate::uma_mem::trim(dev);
    TRIMS.fetch_add(1, Relaxed);
}

/// Return the host heap's free pages to the box without touching the device. The host-side decode / graph
/// preparation of a big context is dropped after the capture; its heap would otherwise stay resident until the next
/// 1 Hz upkeep trim.
pub fn host_trim() { crate::uma_mem::trim_host(); }

// ---------------------------------------------------------------------------------------------------------------------
// the head's pending host transients (tokenization) and the multi-lane graph reserve
// ---------------------------------------------------------------------------------------------------------------------

/// The head's pending tokenization reservations: the sum of the estimates, the host_anon / MemAvailable
/// baseline taken when the first reservation began, and the number of live reservations. The effective
/// charge is only the part that has not materialized yet: the encode's heap is already in MemAvailable,
/// so charging the full estimate would count the transient twice and evict the tail the request is about
/// to restore.
struct PendingState { sum: u64, base_anon: u64, base_avail: u64, count: usize }
static PENDING: Mutex<PendingState> = Mutex::new(PendingState { sum: 0, base_anon: 0, base_avail: 0, count: 0 });
static RESERVE_BYTES: AtomicU64 = AtomicU64::new(RESERVE);
static ACTIVE_LANES: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
static TEST_HOST_ANON: AtomicU64 = AtomicU64::new(0);

/// RssAnon from `/proc/self/status` (the same value the `[dsv41-mem]` ledger prints); 0 when unreadable.
fn host_anon() -> u64 {
    #[cfg(test)]
    {
        let t = TEST_HOST_ANON.load(Relaxed);
        if t != 0 { return t; }
    }
    rss().0
}

#[cfg(test)]
pub fn set_test_host_anon(bytes: u64) { TEST_HOST_ANON.store(bytes, Relaxed); }

/// The tokenization transient that has not materialized yet: the sum of the estimates minus the host_anon
/// growth since the first reservation began (or, if host_anon is unreadable, the MemAvailable drop since
/// that baseline). Device / snapshot allocations do not move host_anon, so they are not counted as
/// materialized.
pub fn transient_pending() -> u64 {
    let p = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    if p.sum == 0 { return 0; }
    let now = host_anon();
    let grown = if now > 0 && p.base_anon > 0 {
        now.saturating_sub(p.base_anon)
    } else {
        p.base_avail.saturating_sub(avail().unwrap_or(p.base_avail))
    };
    p.sum.saturating_sub(grown)
}

/// The reserve the governor currently keeps above the floor (published for the HTTP wait).
pub fn reserve_bytes() -> u64 { RESERVE_BYTES.load(Relaxed) }

/// Publish the governor's reserve so the HTTP side can wait for the same line the governor uses.
pub fn publish_reserve(bytes: u64) { RESERVE_BYTES.store(bytes, Relaxed); }

/// The engine's active lane count (0 while idle); the governor reserves graph growth for multi-lane calls.
pub fn set_active_lanes(n: usize) { ACTIVE_LANES.store(n as u64, Relaxed); }
pub fn active_lanes() -> usize { ACTIVE_LANES.load(Relaxed) as usize }

/// A pending host transient: add on creation, subtract and return the heap pages on drop. The first live
/// reservation takes the shared baseline; the last one resets it, so concurrent reservations are counted
/// together and released together.
pub struct TransientGuard { bytes: u64 }

impl TransientGuard {
    pub fn begin(bytes: u64) -> Self {
        let mut p = PENDING.lock().unwrap_or_else(|e| e.into_inner());
        if p.count == 0 {
            p.base_anon = host_anon();
            p.base_avail = avail().unwrap_or(0);
        }
        p.count += 1;
        p.sum = p.sum.saturating_add(bytes);
        drop(p);
        TransientGuard { bytes }
    }
}

impl Drop for TransientGuard {
    fn drop(&mut self) {
        let mut p = PENDING.lock().unwrap_or_else(|e| e.into_inner());
        p.count = p.count.saturating_sub(1);
        p.sum = p.sum.saturating_sub(self.bytes);
        if p.count == 0 {
            p.sum = 0;
            p.base_anon = 0;
            p.base_avail = 0;
        }
        drop(p);
        host_trim();
    }
}

/// Reserve a large prompt's tokenization transient before the encode. The estimate is conservative (640 B per
/// token, text bytes / 4.5); the caller waits at most 2 s for the governor to bring MemAvailable above
/// floor + reserve + the not-yet-materialized pending, then proceeds even if the engine is busy (never
/// deadlocks). `host_trim()` runs before the baseline so freed heap from earlier encodes cannot force an
/// eviction.
pub fn reserve_tokenization(text_bytes: usize) -> Option<TransientGuard> {
    let est_tokens = (text_bytes as u64).saturating_mul(2) / TOK_TEXT_BYTES_PER_TOKEN;
    if est_tokens < TOK_RESERVE_MIN_TOKENS { return None; }
    let bytes = est_tokens.saturating_mul(TOK_TRANSIENT_PER_TOKEN);
    host_trim();
    let g = TransientGuard::begin(bytes);
    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        let Some(a) = avail() else { break };
        let need = floor().saturating_add(reserve_bytes()).saturating_add(transient_pending());
        if a >= need || Instant::now() >= deadline { break; }
        std::thread::sleep(Duration::from_millis(10));
    }
    Some(g)
}

// ---------------------------------------------------------------------------------------------------------------------
// the ledger
// ---------------------------------------------------------------------------------------------------------------------

static PHASES: Mutex<Vec<(&'static str, u64)>> = Mutex::new(Vec::new());
static PARTS: Mutex<Vec<(&'static str, u64)>> = Mutex::new(Vec::new());
static TRIMS: AtomicU64 = AtomicU64::new(0);
static PREFIX_RECLAIM: AtomicU64 = AtomicU64::new(0);
static PREFIX_RECLAIM_GAIN: AtomicU64 = AtomicU64::new(0);
static FLOOR: AtomicU64 = AtomicU64::new(0);
static AVAIL: AtomicU64 = AtomicU64::new(0);
static ALLOWANCE: AtomicU64 = AtomicU64::new(0);
static PRESSURE_EVICTIONS: AtomicU64 = AtomicU64::new(0);
static PRESSURE_EVENTS: AtomicU64 = AtomicU64::new(0);
static ARENA_PEAK: AtomicU64 = AtomicU64::new(0);
static PREDICTED: AtomicU64 = AtomicU64::new(0);
static ON: AtomicU64 = AtomicU64::new(0);

/// Record the box's MemAvailable at a boot phase (the ledger's "free after ..." column).
pub fn phase(name: &'static str) {
    if let Some(a) = avail() { if let Ok(mut p) = PHASES.lock() { p.push((name, a)); } }
}

/// The fit's prediction of this rank's resident bytes (weights + serving state, the pool's budget excluded).
pub fn set_predicted(bytes: u64) { PREDICTED.store(bytes, Relaxed); }

/// Prefix states the governor gave back (`n`), one pressure event.
pub fn pressure_evicted(n: u64) { PRESSURE_EVENTS.fetch_add(1, Relaxed); PRESSURE_EVICTIONS.fetch_add(n, Relaxed); }

/// The forward's fixed device buffers (`fixed_bytes`, from the live objects).
fn fixed_dev(m: &TpModel) -> u64 {
    let mut t = (m.frames[0].bytes + m.frames[1].bytes + m.bcast.bytes + m.eout.bytes + m.ds.0.bytes + m.ds.1.bytes + m.rows_p.bytes + m.outs.bytes
                 + m.pos_buf.bytes + m.ids_buf.bytes + m.lane_buf.bytes + m.tiny.bytes + m.tick.bytes + m.kc_freq[0].bytes + m.kc_freq[1].bytes
                 + m.vl_mask_buf.bytes) as u64;
    if let Some((a, b)) = m.uni_bufs.as_ref() { t += (a.bytes + b.bytes) as u64; }
    t + m.sel_bufs.values().map(|b| b.bytes as u64).sum::<u64>()
}

/// The largest use either activation arena has seen.
pub fn arena_peak(m: &TpModel) -> usize { m.f.b.peak.max(m.spare.peak) }

/// The parts this rank holds on the device (bytes), from the live objects.
pub fn device_parts(m: &TpModel) -> Vec<(&'static str, u64)> {
    let mut v: Vec<(&'static str, u64)> = Vec::new();
    v.push(("weights", m.weights_bytes));
    v.push(("scratch", m.scr_buf.bytes as u64));
    v.push(("arenas", (m.f.b.base.bytes + m.spare.base.bytes) as u64));
    v.push(("fixed buffers", fixed_dev(m)));
    let shared = m.kv_pool_bytes();
    let lanes: u64 = m.lanes.iter().map(|ln| {
        ln.win.iter().map(|w| (w.ring_q.bytes + w.ring_s.bytes + w.lin_q.bytes + w.lin_s.bytes) as u64).sum::<u64>()
            + ln.src.values().map(|s| {
                let position = if shared.is_some() { 0 } else { s.kv_main.bytes + s.iq.bytes + s.is.bytes };
                (position + s.latent.bytes) as u64 + s.front.as_ref().map_or(0, |(a, b)| (a.bytes + b.bytes) as u64)
            }).sum::<u64>()
    }).sum();
    v.push(("lanes", lanes));
    if let Some((physical, _, _)) = shared { v.push(("kv pool (physical)", physical)); }
    if let Some(g) = m.graphs.as_ref() { v.push(("graphs", g.bytes())); }
    v
}

/// The boot ledger of this rank: the parts (device, Engram, prefix states, host), the box's MemAvailable at each
/// phase, the floor. Returns (one summary line, one breakdown line) and publishes the `/metrics` gauges.
pub fn ledger(dev: &cudarc::driver::CudaDevice, m: &TpModel, spec_bytes: u64, snaps: u64, rank: usize) -> (String, String) {
    let mut parts = device_parts(m);
    parts.push(("dspark round", spec_bytes));
    if let Some(io) = m.eio.as_ref() { let (p, h) = io.mem_bytes(); parts.push(("engram cache (pinned)", p)); parts.push(("engram index (host)", h)); }
    parts.push(("prefix states", snaps));
    let (pr, pu) = pool_mem(dev);
    parts.push(("pool slack", pr.saturating_sub(pu)));
    let (an, sh) = rss();
    parts.push(("process host", an + sh));
    let fl = floor();
    let av = avail().unwrap_or(0);
    FLOOR.store(fl, Relaxed);
    AVAIL.store(av, Relaxed);
    ON.store(1, Relaxed);
    ARENA_PEAK.store(arena_peak(m) as u64, Relaxed);
    let gib = |b: u64| b as f64 / GIB as f64;
    let w = parts.iter().find(|p| p.0 == "weights").map_or(0, |p| p.1);
    let rest: u64 = parts.iter().filter(|p| p.0 != "weights").map(|p| p.1).sum();
    let phases = PHASES.lock().map(|p| p.clone()).unwrap_or_default();
    let summary = format!("rank {rank}: memory: weights {:.2} GiB + serving state {:.2} GiB; the box has {:.1} GB free, {:.1} GB above the {:.1} GB memory-watchdog floor",
                          gib(w), gib(rest), av as f64 / 1e9, (av as f64 - fl as f64) / 1e9, fl as f64 / 1e9);
    let detail = format!("rank {rank}: memory ledger: {}; free at {}; fit predicted {:.2} GiB; arena peak {:.0} MiB",
                         parts.iter().map(|(n, b)| format!("{n} {:.3} GiB", gib(*b))).collect::<Vec<_>>().join(", "),
                         phases.iter().map(|(n, a)| format!("{n} {:.1} GB", *a as f64 / 1e9)).collect::<Vec<_>>().join(" / "),
                         gib(PREDICTED.load(Relaxed)), ARENA_PEAK.load(Relaxed) as f64 / MIB as f64);
    if let Ok(mut p) = PARTS.lock() { *p = parts; }
    (summary, detail)
}

/// Refresh the parts that change while serving (graphs, prefix states, pool slack, process host, arena peak).
pub fn refresh(dev: &cudarc::driver::CudaDevice, m: &TpModel, snaps: u64) {
    if ON.load(Relaxed) == 0 { return; }
    let (pr, pu) = pool_mem(dev);
    let (an, sh) = rss();
    let graphs = m.graphs.as_ref().map_or(0, |g| g.bytes());
    ARENA_PEAK.store(arena_peak(m) as u64, Relaxed);
    if let Ok(mut p) = PARTS.lock() {
        for e in p.iter_mut() {
            match e.0 { "graphs" => e.1 = graphs, "prefix states" => e.1 = snaps, "pool slack" => e.1 = pr.saturating_sub(pu), "process host" => e.1 = an + sh, _ => {} }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// the pressure governor
// ---------------------------------------------------------------------------------------------------------------------

/// What the prefix pool may hold now: its current bytes plus what is free above `floor + reserve`, never above `max`.
pub fn pool_allowance(pool_bytes: u64, avail: u64, floor: u64, reserve: u64, max: u64) -> u64 {
    let free = avail as i128 - floor.saturating_add(reserve) as i128;
    (pool_bytes as i128 + free).clamp(0, max as i128) as u64
}

/// The same allowance from the already-subtracted free bytes of the tightest rank.
pub fn pool_allowance_free(pool_bytes: u64, free: u64, reserve: u64, max: u64) -> u64 {
    pool_allowance_headroom(pool_bytes, free as i128, reserve, max)
}

fn pool_allowance_headroom(pool_bytes: u64, free: i128, reserve: u64, max: u64) -> u64 {
    (pool_bytes as i128 + free - reserve as i128).clamp(0, max as i128) as u64
}

/// Record one snapshot's measured MemAvailable cost (head rank only) and adapt the charge factor: the driver pool
/// rounds the request to 32 MiB segments and can add a one-off driver-side residual, so the nominal bytes underprice
/// the allocation. The EWMA starts at the measured worst case (1.6x) and settles toward the steady state (1.02x).
pub fn note_snap_cost(bytes: u64, before: u64, after: u64) {
    if bytes < SNAP_TRIM_MIN || before <= after { return; }
    let milli = ((before - after).saturating_mul(1000) / bytes).clamp(1000, 2000);
    let old = SNAP_COST_MILLI.load(Relaxed);
    SNAP_COST_MILLI.store(((old + milli) / 2).max(1050), Relaxed);
}

/// The snapshot charge factor in milli-units (tests and `/metrics` diagnostics).
pub fn snap_cost_milli() -> u64 { SNAP_COST_MILLI.load(Relaxed) }

/// Check the rank's actual headroom before committing the physical pages and again after boot.
/// A precommitted page belongs to this pool even when it is unmapped, and is already charged in MemAvailable.
pub(crate) fn pool_kv_boot_guard(pending_bytes: u64) -> Result<()> {
    check_kv_pool_headroom(avail(), floor(), pending_bytes)
}

fn check_kv_pool_headroom(available: Option<u64>, floor: u64, pending_bytes: u64) -> Result<()> {
    let available = available.context("DS4.1 KV pool: MemAvailable is unavailable")?;
    let required = floor.saturating_add(RESERVE).saturating_add(pending_bytes);
    ensure!(available >= required,
            "DS4.1 KV pool: {available} B available, need {required} B (floor {floor} B + reserve {RESERVE} B + pending {pending_bytes} B)");
    Ok(())
}

/// Per-rank memory samples the nodes report over the per-step control channel (rank 0 is the head).
static NODE_WORD: [AtomicU32; 8] = [const { AtomicU32::new(0) }; 8];
static NODE_STAMP: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
static PROBE_SEQ: AtomicU64 = AtomicU64::new(0);

/// Pack a node's (MemAvailable, floor) into the 32-bit word the agree channel carries:
/// avail in MiB (17 bits, up to 128 GiB), floor in GB (10 bits, up to 1023 GB).
pub fn pack_node_mem(avail: u64, floor: u64) -> u32 {
    let a = (avail >> 20).min(0x1FFFF) as u32;
    let f = (floor / 1_000_000_000).min(0x3FF) as u32;
    (a << 10) | f
}
pub fn unpack_node_mem(w: u32) -> (u64, u64) {
    (((w >> 10) as u64) << 20, ((w & 0x3FF) as u64) * 1_000_000_000)
}

// Keep the legacy packet unchanged. In the pooled TP path, round fractional floors upward.
// The low ten bits encode 0.25 GB units. All ones signals a missing reading or an unrepresentable floor.
const KV_FLOOR_UNIT: u64 = 250_000_000;

pub(crate) fn pack_node_mem_kv(avail: u64, floor: u64) -> u32 {
    let a = (avail >> 20).min(0x1FFFF) as u32;
    let f = floor.div_ceil(KV_FLOOR_UNIT);
    if a == 0 || f >= 0x3FF { return u32::MAX; }
    (a << 10) | f as u32
}

fn unpack_node_mem_kv(word: u32) -> Option<(u64, u64)> {
    (word != u32::MAX && word >> 10 != 0)
        .then(|| (((word >> 10) as u64) << 20, ((word & 0x3FF) as u64) * KV_FLOOR_UNIT))
}

/// The head records one node's sample; `seq` is the probe sequence it came from.
pub fn set_node_sample(rank: usize, word: u32, seq: u64) {
    if rank == 0 || rank >= 8 { return; }
    NODE_WORD[rank].store(word, Relaxed);
    NODE_STAMP[rank].store(seq, Relaxed);
}
pub fn next_probe_seq() -> u64 { PROBE_SEQ.fetch_add(1, Relaxed) + 1 }

/// The head's governor: samples MemAvailable at most every `every` and returns the pool's allowance.
pub struct Governor { pub floor: u64, pub reserve: u64, pub max: u64, reserve_snap: bool, world: usize, kv_pool_guard: bool, graphs_on: bool, active_lanes: usize, pending: u64, every: Duration, last: Option<Instant>, pub last_allowance: Option<u64>, trimmed: Option<Instant>, warned: Option<Instant>, unknown: bool }

impl Governor {
    /// `max` = the pool's asked budget; `snap_max` = one prefix state of the longest context.
    pub fn new(max: u64, snap_max: u64, reserve_snap: bool) -> Governor {
        let reserve = if reserve_snap { RESERVE + snap_max } else { RESERVE };
        Governor { floor: floor(), reserve, max, reserve_snap, world: 1, kv_pool_guard: false, graphs_on: false, active_lanes: 0, pending: 0, every: Duration::from_millis(250), last: None, last_allowance: None, trimmed: None, warned: None, unknown: false }
    }

    /// The TP world size: the allowance follows the tightest rank, not only the head.
    pub fn set_world(&mut self, world: usize) { self.world = world; }

    pub(crate) fn set_kv_pool_guard(&mut self, enabled: bool) { self.kv_pool_guard = enabled; }

    /// Whether this rank captures CUDA graphs (the multi-lane graph reserve only applies then).
    pub(crate) fn set_graphs_on(&mut self, on: bool) { self.graphs_on = on; }

    pub(super) fn reserve_bytes(&self) -> u64 { self.reserve }

    /// Pool pressure margin for graph captures between samples and allocator hysteresis.
    fn multi_lane_extra(&self) -> u64 {
        if !self.kv_pool_guard || self.world < 2 || self.active_lanes <= 1 { return 0; }
        let graphs = if self.graphs_on { GRAPH_CAPTURE_EST * self.active_lanes as u64 } else { 0 };
        EVICT_MARGIN + graphs
    }

    /// The head owns tokenization. In the pooled TP=2 recipe it also carries the graph margin.
    fn head_extra(&self) -> u64 { self.pending.saturating_add(self.multi_lane_extra()) }

    /// Whether the 250 ms sample is due (the caller sends one memory probe before polling).
    pub fn sample_due(&self) -> bool { self.last.map_or(true, |t| t.elapsed() >= self.every) }

    /// The node samples; `None` for a rank whose sample is missing or older than two probes (500 ms).
    fn node_samples(&self) -> Vec<Option<(u64, u64)>> {
        if self.world < 2 { return Vec::new(); }
        let seq = PROBE_SEQ.load(Relaxed);
        (1..self.world).map(|r| {
            let stamp = NODE_STAMP[r].load(Relaxed);
            if self.kv_pool_guard {
                if seq == 0 || stamp != seq { return None; }
                unpack_node_mem_kv(NODE_WORD[r].load(Relaxed))
            } else if seq != 0 && seq.saturating_sub(stamp) <= 2 {
                Some(unpack_node_mem(NODE_WORD[r].load(Relaxed)))
            } else {
                None
            }
        }).collect()
    }

    /// Strict headroom is unknown if any rank stopped reporting. Pooled multi-rank servers
    /// beyond the TP=2 recipe also reserve graph growth and hysteresis on every node.
    fn tightest_free(&mut self, head_avail: u64, nodes: &[Option<(u64, u64)>], head_extra: u64) -> Option<i128> {
        let strict = self.kv_pool_guard;
        if strict && head_avail == 0 { return None; }
        let headroom = |available: u64, floor: u64| {
            if strict { available as i128 - floor as i128 } else { available.saturating_sub(floor) as i128 }
        };
        let head = headroom(head_avail, self.floor) - head_extra as i128;
        let mut free = head;
        let node_extra = if self.world > 2 { self.multi_lane_extra() as i128 } else { 0 };
        for n in nodes {
            match n {
                Some((avail, floor)) => free = free.min(headroom(*avail, *floor) - node_extra),
                None => {
                    self.warn_once();
                    return (!strict).then_some(head);
                }
            }
        }
        Some(free)
    }

    fn warn_once(&mut self) {
        if self.warned.map_or(true, |t| t.elapsed() >= Duration::from_secs(60)) {
            if self.kv_pool_guard {
                crate::reprintln!("dsv41 prefix governor: a node's memory sample is missing or stale; withholding prefix allocation");
            } else {
                crate::reprintln!("dsv41 prefix governor: a node's memory sample is missing or stale; using the head-only allowance (a node may be over-committed)");
            }
            self.warned = Some(Instant::now());
        }
    }

    pub fn limits_pool(&self) -> bool { self.kv_pool_guard || self.floor > 0 || !self.reserve_snap }

    fn allowance(&mut self, pool_bytes: u64, available: u64, nodes: &[Option<(u64, u64)>], reserve: u64) -> u64 {
        let extra = self.head_extra();
        let free = self.tightest_free(available, nodes, extra);
        self.unknown = free.is_none();
        free.map_or(0, |free| pool_allowance_headroom(pool_bytes, free, reserve, self.max))
    }

    /// Leg PFX5: the last reading could not be taken (MemAvailable unreadable, or a node's sample missing or stale under
    /// the pool guard): its 0 is "unknown", not "no room", and must not drive evictions.
    pub fn reading_unknown(&self) -> bool { self.unknown }

    /// Reclaim allocator slack before committing to a cut. A tail that does not fit the last sample may
    /// request a fresh reading at the end of prefill. Both paths apply the same floor, reserve and cap.
    pub fn poll(&mut self, pool_bytes: u64, tail_bytes: Option<u64>, reclaim: Option<impl FnOnce()>) -> Option<u64> {
        let nodes = self.node_samples();
        self.poll_with_nodes(pool_bytes, tail_bytes, &nodes, avail, reclaim)
    }

    fn poll_with(&mut self, pool_bytes: u64, tail_bytes: Option<u64>, read: impl FnMut() -> Option<u64>,
                 reclaim: Option<impl FnOnce()>) -> Option<u64> {
        self.poll_with_nodes(pool_bytes, tail_bytes, &[], read, reclaim)
    }

    fn poll_with_nodes(&mut self, pool_bytes: u64, tail_bytes: Option<u64>, nodes: &[Option<(u64, u64)>],
                       mut read: impl FnMut() -> Option<u64>, reclaim: Option<impl FnOnce()>) -> Option<u64> {
        if tail_bytes.is_none() && self.last.is_some_and(|t| t.elapsed() < self.every) { return None; }
        self.last = Some(Instant::now());
        self.pending = transient_pending();
        self.active_lanes = active_lanes();
        let mut a = if self.kv_pool_guard { read().unwrap_or(0) } else { read()? };
        let reserve = self.reserve_bytes();
        publish_reserve(reserve);
        let mut al = if self.limits_pool() { self.allowance(pool_bytes, a, nodes, reserve) } else { self.max };
        let need = pool_bytes.max(tail_bytes.unwrap_or(0)).min(self.max);
        if let Some(reclaim) = reclaim {
            if al < need {
                if let Some(after) = self.reclaim_and_read(a, read, reclaim) {
                    a = after;
                    al = self.allowance(pool_bytes, a, nodes, reserve);
                }
            }
        }
        AVAIL.store(a, Relaxed);
        FLOOR.store(self.floor, Relaxed);
        ALLOWANCE.store(al, Relaxed);
        self.last_allowance = Some(al);
        Some(al)
    }

    /// The snapshot's copy limit. Price the measured allocation cost (the driver pool rounds to 32 MiB segments and
    /// can add a one-off driver-side residual: measured 1.02x steady-state, 1.61x worst case), reserve the host
    /// transient of the prompt's decode start (the bounded CopySpan index per active lane plus the per-token host
    /// copies, measured on every rank), and trim the host heap and the pool's slack before a large allocation so its
    /// dip stays above floor + reserve.
    pub(crate) fn snapshot_budget(&mut self, pool_bytes: u64, pos: usize, bytes: u64, lanes: usize,
                                 ratio_milli: u64, mut read: impl FnMut() -> Option<u64>, reclaim: impl FnOnce()) -> Option<u64> {
        if self.reserve_snap && !self.kv_pool_guard { return None; }
        self.pending = transient_pending();
        self.active_lanes = active_lanes();
        publish_reserve(self.reserve_bytes());
        self.unknown = false;
        let Some(mut free) = read() else { self.unknown = true; return Some(0); };
        let mut reclaim = Some(reclaim);
        if bytes >= SNAP_TRIM_MIN {
            match self.reclaim_and_read(free, || read(), reclaim.take().expect("one reclaim")) {
                Some(after) => free = after,
                // Leg PFX5: the re-read after the trim failed. Fail closed like the small-state branch: the pre-trim
                // reading must not authorize the copy nor size a retry's victim.
                None => { self.unknown = true; return Some(0); }
            }
        }
        let overhead = pos as u64 * 9 + 32 * MIB;
        let host_reserve = copy_index_bytes_per_lane().saturating_mul(lanes as u64)
            .saturating_add((pos as u64).saturating_mul(HOST_COPY_BYTES_PER_TOKEN));
        let reserve = self.reserve_bytes() + overhead + host_reserve;
        let nodes = self.node_samples();
        let extra = bytes.saturating_mul(ratio_milli.saturating_sub(1000)) / 1000;
        let budget = self.allowance(pool_bytes, free, &nodes, reserve).saturating_sub(extra);
        if budget >= bytes { return Some(budget); }
        match reclaim.take() {
            // a small state: one reclaim on a miss; a failed re-read is an unknown reading
            Some(r) => match self.reclaim_and_read(free, || read(), r) {
                Some(a) => Some(self.allowance(pool_bytes, a, &nodes, reserve).saturating_sub(extra)),
                None => { self.unknown = true; Some(0) }
            },
            // Leg PFX5: a large state already reclaimed above. The shortfall is real: report the budget, not 0, so the
            // prompt-end tail retry sizes its victim by the true deficit.
            None => Some(budget),
        }
    }

    fn reclaim_and_read(&mut self, before: u64, read: impl FnOnce() -> Option<u64>,
                        reclaim: impl FnOnce()) -> Option<u64> {
        if !self.trim_due(true, None) { return Some(before); }
        reclaim();
        PREFIX_RECLAIM.fetch_add(1, Relaxed);
        let after = read();
        PREFIX_RECLAIM_GAIN.store(after.map_or(0, |a| a.saturating_sub(before)), Relaxed);
        after
    }

    /// At most one pressure trim per second, or a trim after `idle_every` without one.
    pub fn trim_due(&mut self, pressure: bool, idle_every: Option<Duration>) -> bool {
        let since = self.trimmed.map_or(Duration::MAX, |t| t.elapsed());
        let due = (pressure && since >= Duration::from_secs(1)) || idle_every.map_or(false, |e| since >= e);
        if due { self.trimmed = Some(Instant::now()); }
        due
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// /metrics
// ---------------------------------------------------------------------------------------------------------------------

pub fn append(o: &mut String) {
    if ON.load(Relaxed) == 0 { return; }
    use std::fmt::Write as _;
    let _ = writeln!(o, "# HELP velogb10_dsv41_mem_bytes this rank's memory by part (device, Engram pinned / host, prefix states, host process)\n# TYPE velogb10_dsv41_mem_bytes gauge");
    if let Ok(p) = PARTS.lock() { for (n, b) in p.iter() { let _ = writeln!(o, "velogb10_dsv41_mem_bytes{{part=\"{n}\"}} {b}"); } }
    let g: [(&str, &str, &str, u64); 11] = [
        ("velogb10_dsv41_mem_floor_bytes", "gauge", "the memory watchdog's floor of MemAvailable (--mem-watchdog-gb)", FLOOR.load(Relaxed)),
        ("velogb10_dsv41_mem_available_bytes", "gauge", "the box's MemAvailable at the governor's last sample", AVAIL.load(Relaxed)),
        ("velogb10_dsv41_mem_pool_allowance_bytes", "gauge", "what the prefix pool may hold now (its states + free memory above floor + reserve, at most its budget)", ALLOWANCE.load(Relaxed)),
        ("velogb10_dsv41_mem_pressure_events_total", "counter", "times the prefix pool had to give states back because the box's free memory neared the floor", PRESSURE_EVENTS.load(Relaxed)),
        ("velogb10_dsv41_mem_pressure_evictions_total", "counter", "prefix states given back under memory pressure", PRESSURE_EVICTIONS.load(Relaxed)),
        ("velogb10_dsv41_mem_trims_total", "counter", "device pool + host heap trims (boot, after pressure, idle)", TRIMS.load(Relaxed)),
        ("velogb10_dsv41_mem_prefix_reclaim_total", "counter", "governor trims attempted before giving up prefix capacity", PREFIX_RECLAIM.load(Relaxed)),
        ("velogb10_dsv41_mem_prefix_reclaim_last_gain_bytes", "gauge", "positive change in MemAvailable across the latest governor trim (zero if unavailable)", PREFIX_RECLAIM_GAIN.load(Relaxed)),
        ("velogb10_dsv41_mem_arena_peak_bytes", "gauge", "the largest activation-arena use seen (per arena)", ARENA_PEAK.load(Relaxed)),
        ("velogb10_dsv41_mem_fit_predicted_bytes", "gauge", "the boot's memory-fit prediction of this rank's resident bytes (pool excluded)", PREDICTED.load(Relaxed)),
        ("velogb10_dsv41_mem_graphs_live", "gauge", "captured CUDA graphs this rank keeps", super::graph::live()),
    ];
    for (n, t, h, v) in g { let _ = writeln!(o, "# HELP {n} {h}\n# TYPE {n} {t}\n{n} {v}"); }
}

/// Tests that drive a `Governor` read process-wide state (pending tokenization bytes, the active-lane count, the snapshot
/// cost EWMA, node samples): they take this lock so a parallel test cannot change their inputs (the engine's trace tests
/// take it too).
#[cfg(test)]
pub(crate) static SNAP_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsv41::config::{test_config_json, Dsv41Config};

    fn cfg() -> Dsv41Config { Dsv41Config::from_value(&test_config_json(), None).unwrap() }

    #[test]
    fn dsv41_mem1_the_pool_gets_what_is_free_above_floor_plus_reserve() {
        let g = GIB;
        // 9 GB free, floor 5, reserve 1.5 -> 2.5 GB more than the pool holds now
        assert_eq!(pool_allowance(g, 9 * g, 5 * g, 3 * g / 2, 6 * g), g + 5 * g / 2);
        // below the line: the pool gives back exactly the shortfall
        assert_eq!(pool_allowance(2 * g, 6 * g, 5 * g, 3 * g / 2, 6 * g), 2 * g - g / 2);
        // never negative, never above its budget
        assert_eq!(pool_allowance(g, 4 * g, 5 * g, g, 6 * g), 0);
        assert_eq!(pool_allowance(0, 100 * g, 5 * g, g, 2 * g), 2 * g);
    }

    #[test]
    fn dsv41_mem1_lane_and_state_formulas_scale_with_context_and_rows() {
        let c = cfg();
        let (a, b) = (lane_bytes(&c, 1024, 16384), lane_bytes(&c, 1024, 262144));
        assert!(b > a, "{a} {b}");
        assert!(lane_bytes(&c, 2048, 16384) > a);
        // a state holds every layer's ring and the groups of its position: monotone in pos, 256-B aligned pieces
        let (l0, t0) = snap_layout(&c, 0);
        let (l1, t1) = snap_layout(&c, 100_000);
        assert_eq!(l0.len(), l1.len());
        assert!(t1 > t0 && t1 % 256 == 0);
        for w in l1.windows(2) { assert!(w[1].0 >= w[0].0 + w[0].1 && w[1].0 % 256 == 0); }
        assert_eq!(snap_bytes(&c, 100_000), t1 as u64);
        assert_eq!(arena_bytes(64), 256 << 20);
        assert_eq!(arena_bytes(2048), 1 << 30);
    }

    #[test]
    fn dsv41_mem1_the_engram_cache_and_its_index_shrink_together() {
        let (p2, h2) = engram_bytes(2048);
        let (p5, h5) = engram_bytes(512);
        assert!(p2 > 3 * p5 && h2 > 3 * h5, "{p2} {h2} {p5} {h5}");
        // 2 GiB: ~7.9 M slots; the host index ~335 MB
        assert!(h2 > 300 * MIB && h2 < 360 * MIB, "{h2}");
    }

    #[test]
    fn tp2_prefix_governor_trims_before_evicting_a_long_tail() {
        let _g = SNAP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let cfg = cfg();
        let tail = snap_bytes(&cfg, 969_774) + 3_932_160;
        let mut g = Governor::new(6 * GIB, snap_bytes(&cfg, 1_048_576), true);
        g.floor = 3_500_000_000;
        let before = 6_010_000_000;
        let after = 6_080_000_000;
        assert!(pool_allowance(tail, before, g.floor, g.reserve, g.max) < tail);

        let mut reads = [before, after].into_iter();
        let mut trims = 0;
        let allowance = g.poll_with(tail, None, || reads.next(), Some(|| trims += 1)).unwrap();
        assert_eq!(trims, 1);
        assert_eq!(allowance, pool_allowance(tail, after, g.floor, g.reserve, g.max));
        assert!(allowance >= tail);

        let later = g.poll_with(0, Some(tail), || Some(6_682_242_816), Some(|| panic!("trim rate limit"))).unwrap();
        assert_eq!(later, 635_474_944);
        assert!(later < tail, "a genuinely insufficient free budget remains binding");
    }

    #[test]
    fn node_mem_allowance_follows_the_tightest_rank() {
        let _g = SNAP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let cfg = cfg();
        let mut g = Governor::new(16 * GIB, snap_bytes(&cfg, 1_048_576), true);
        g.set_world(2);
        g.floor = 5_000_000_000;
        let head = 35_000_000_000u64;
        let a = g.poll_with_nodes(0, None, &[Some((16_000_000_000u64, 5_000_000_000u64))], || Some(head), None::<fn()>).unwrap();
        let head_only = pool_allowance(0, head, g.floor, g.reserve, g.max);
        assert!(a < head_only, "the node's 11 GB free must bind below the head's 30 GB: {a} vs {head_only}");
        assert_eq!(a, pool_allowance_free(0, 11_000_000_000, g.reserve, g.max));
    }

    #[test]
    fn node_mem_missing_sample_falls_back_to_head_only() {
        let _g = SNAP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let cfg = cfg();
        let mut g = Governor::new(16 * GIB, snap_bytes(&cfg, 1_048_576), true);
        g.set_world(2);
        g.floor = 5_000_000_000;
        let head = 35_000_000_000u64;
        let a = g.poll_with_nodes(0, None, &[None], || Some(head), None::<fn()>).unwrap();
        assert_eq!(a, pool_allowance(0, head, g.floor, g.reserve, g.max));
    }

    #[test]
    fn node_mem_stale_sample_falls_back_to_head_only() {
        // node_samples() maps a stale stamp to None; the policy is the same as a missing sample.
        let _g = SNAP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let cfg = cfg();
        let mut g = Governor::new(16 * GIB, snap_bytes(&cfg, 1_048_576), true);
        g.set_world(2);
        g.floor = 5_000_000_000;
        let head = 35_000_000_000u64;
        let a = g.poll_with_nodes(0, None, &[None], || Some(head), None::<fn()>).unwrap();
        assert_eq!(a, pool_allowance(0, head, g.floor, g.reserve, g.max));
    }

    #[test]
    fn tp2_opt_in_reserve_is_unchanged_with_node_samples() {
        let _g = SNAP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let cfg = cfg();
        let mut g = Governor::new(6 * GIB, snap_bytes(&cfg, 1_048_576), false);
        g.set_world(2);
        g.floor = 3_500_000_000;
        let a = g.poll_with_nodes(0, None, &[Some((16_000_000_000u64, 3_500_000_000u64))], || Some(35_000_000_000), None::<fn()>).unwrap();
        assert_eq!(g.reserve, RESERVE, "the TP2 single-lane opt-in keeps RESERVE only");
        assert_eq!(a, pool_allowance_free(0, 12_500_000_000, RESERVE, g.max));
    }

    #[test]
    fn node_mem_never_increases_the_head_only_allowance() {
        let _g = SNAP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let cfg = cfg();
        let mut g = Governor::new(16 * GIB, snap_bytes(&cfg, 1_048_576), true);
        g.set_world(3);
        g.floor = 5_000_000_000;
        let head = 35_000_000_000u64;
        let head_only = pool_allowance(0, head, g.floor, g.reserve, g.max);
        for nodes in [vec![Some((16_000_000_000u64, 5_000_000_000u64)), Some((40_000_000_000u64, 5_000_000_000u64))],
                      vec![Some((40_000_000_000u64, 5_000_000_000u64)), Some((40_000_000_000u64, 5_000_000_000u64))]] {
            g.last = None;
            let a = g.poll_with_nodes(0, None, &nodes, || Some(head), None::<fn()>).unwrap();
            assert!(a <= head_only, "{a} > {head_only}");
        }
    }

    #[test]
    fn shared_kv_boot_guard_prices_pending_physical_handles_once() {
        let floor = 3_500_000_000;
        let page = crate::kv_vmm::PAGE as u64;
        let pending = 1_000_000_000u64.div_ceil(page) * page;
        let required = floor + RESERVE + pending;
        assert!(check_kv_pool_headroom(Some(required - 1), floor, pending).is_err());
        assert!(check_kv_pool_headroom(None, floor, pending).is_err());
        assert!(check_kv_pool_headroom(Some(required), floor, pending).is_ok());
        assert!(check_kv_pool_headroom(Some(required - pending), floor, 0).is_ok());
    }

    #[test]
    fn shared_kv_node_memory_codec_keeps_fractional_floors_conservative() {
        let avail = 8 * GIB + MIB - 1;
        assert_eq!(unpack_node_mem_kv(pack_node_mem_kv(avail, 3_500_000_000)), Some((8 * GIB, 3_500_000_000)));
        assert_eq!(unpack_node_mem_kv(pack_node_mem_kv(avail, 3_500_000_001)), Some((8 * GIB, 3_750_000_000)));
        assert_eq!(unpack_node_mem_kv(pack_node_mem_kv(avail, u64::MAX)), None);
        assert_eq!(unpack_node_mem_kv(pack_node_mem_kv(0, 3_500_000_000)), None);
        assert_eq!(unpack_node_mem(pack_node_mem(avail, 3_500_000_000)), (8 * GIB, 3_000_000_000));
    }

    #[test]
    fn shared_kv_prefix_allowance_uses_tightest_rank_after_physical_commit() {
        let _g = SNAP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut g = Governor::new(6 * GIB, 0, true);
        let floor = 3_500_000_000;
        g.floor = floor;
        g.set_world(2);
        g.set_kv_pool_guard(true);
        let node = floor + RESERVE + 300 * MIB;
        let head = floor + RESERVE + GIB;
        let prev = 32 * MIB;
        assert_eq!(g.poll_with_nodes(prev, Some(0), &[Some((node, floor))], || Some(head), None::<fn()>),
                   Some(prev + 300 * MIB));
        assert_eq!(g.poll_with_nodes(prev, Some(0), &[None], || Some(head), None::<fn()>), Some(0));
        assert_eq!(g.poll_with_nodes(prev, Some(0), &[Some((node, floor))], || None, None::<fn()>), Some(0));

        // A node already below its watchdog floor must repay that deficit as well as the reserve.
        let prev = 2 * GIB;
        let node = floor - 64 * MIB;
        assert_eq!(g.poll_with_nodes(prev, Some(0), &[Some((node, floor))], || Some(head), None::<fn()>),
                   Some(prev - RESERVE - 64 * MIB));
    }

    #[test]
    fn dsv41_mem1_a_trim_is_due_after_evictions_or_idle_time() {
        let mut g = Governor::new(GIB, 0, true);
        assert!(g.trim_due(true, None));
        assert!(!g.trim_due(true, None), "at most once a second");
        assert!(!g.trim_due(false, Some(Duration::from_secs(120))));
    }

    #[test]
    fn dsv41_mem1_note_snap_cost_adapts_to_the_measured_delta() {
        let _g = SNAP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        SNAP_COST_MILLI.store(1600, Relaxed);
        // the 12:51:54 outlier: 866,022,400 B request cost 1,392,066,560 B of MemAvailable (1.61x)
        note_snap_cost(866_022_400, 6_143_045_632, 4_750_979_072);
        assert!((1600..=1610).contains(&snap_cost_milli()), "the outlier keeps the initial worst-case charge: {}",
                snap_cost_milli());
        // the steady state: the same request at 12:51:56 cost 885,858,304 B (1.02x)
        note_snap_cost(866_041_600, 7_207_280_640, 6_321_422_336);
        assert!(snap_cost_milli() < 1600 && snap_cost_milli() >= 1050, "{}", snap_cost_milli());
    }

    #[test]
    fn dsv41_mem1_snapshot_budget_reserves_the_prompt_host_transient() {
        let _g = SNAP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut g = Governor::new(6 * GIB, 0, true);
        g.floor = 3_500_000_000;
        g.set_world(1);
        g.set_kv_pool_guard(true);
        SNAP_COST_MILLI.store(1000, Relaxed);
        let (bytes, pool, free) = (866_022_400u64, 1_183_206_144u64, 6_143_045_632u64);
        let pos = 969_774usize;
        let with = g.snapshot_budget(pool, pos, bytes, 1, 1000, || Some(free), || {}).unwrap();
        let without = g.snapshot_budget(pool, 0, bytes, 1, 1000, || Some(free), || {}).unwrap();
        assert_eq!(without.saturating_sub(with), pos as u64 * (HOST_COPY_BYTES_PER_TOKEN + 9),
                   "the per-token host copies and the per-token overhead are charged: {without} vs {with}");
    }

    #[test]
    fn dsv41_mem1_snapshot_budget_trims_before_a_large_snapshot() {
        let _g = SNAP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut g = Governor::new(6 * GIB, 0, true);
        g.floor = 3_500_000_000;
        g.set_world(1);
        g.set_kv_pool_guard(true);
        SNAP_COST_MILLI.store(1000, Relaxed);
        let (bytes, pool) = (866_022_400u64, 1_183_206_144u64);
        let mut trims = 0;
        let mut reads = [6_143_045_632u64, 6_702_000_000u64].into_iter();
        let b = g.snapshot_budget(pool, 969_774, bytes, 1, 1000, || reads.next(), || trims += 1).unwrap();
        assert_eq!(trims, 1, "a large snapshot trims before allocating");
        let host = copy_index_bytes_per_lane() + 969_774u64 * HOST_COPY_BYTES_PER_TOKEN;
        let expect = pool_allowance_headroom(pool, (6_702_000_000u64 - g.floor) as i128,
                                             g.reserve + host + 969_774 * 9 + 32 * MIB, g.max);
        assert_eq!(b, expect, "the budget uses the post-trim MemAvailable");
    }

    #[test]
    fn dsv41_mem1_snapshot_budget_host_reserve_follows_the_tightest_rank() {
        let _g = SNAP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut g = Governor::new(6 * GIB, 0, true);
        g.floor = 3_500_000_000;
        g.set_world(2);
        g.set_kv_pool_guard(true);
        SNAP_COST_MILLI.store(1000, Relaxed);
        let seq = next_probe_seq();
        set_node_sample(1, pack_node_mem_kv(20_000_000_000, g.floor), seq);
        let (bytes, pool, head) = (866_022_400u64, 1_183_206_144u64, 6_143_045_632u64);
        let pos = 969_774usize;
        let b = g.snapshot_budget(pool, pos, bytes, 1, 1000, || Some(head), || {}).unwrap();
        let host = copy_index_bytes_per_lane() + pos as u64 * HOST_COPY_BYTES_PER_TOKEN;
        let expect = pool_allowance_headroom(pool, (head - g.floor) as i128,
                                             g.reserve + host + pos as u64 * 9 + 32 * MIB, g.max);
        assert_eq!(b, expect, "the host reserve is charged against the tightest rank");
    }

    #[test]
    fn pfx5_snapshot_budget_marks_a_missing_node_sample_unknown() {
        let _g = SNAP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut g = Governor::new(6 * GIB, 0, false);
        g.floor = 3_500_000_000;
        g.set_world(2);
        g.set_kv_pool_guard(true);
        let _ = next_probe_seq();   // whatever node 1 reported earlier is now stale: its sample is missing
        let head = g.floor + RESERVE + 2 * GIB;
        assert_eq!(g.snapshot_budget(GIB, 0, 32 * MIB, 1, 1000, || Some(head), || {}), Some(0));
        assert!(g.reading_unknown(), "a missing node sample is an unknown reading, not a full box");
        let seq = next_probe_seq();
        set_node_sample(1, pack_node_mem_kv(20_000_000_000, g.floor), seq);
        assert!(g.snapshot_budget(GIB, 0, 32 * MIB, 1, 1000, || Some(head), || {}).unwrap() > 0);
        assert!(!g.reading_unknown());
        assert_eq!(g.snapshot_budget(GIB, 0, 32 * MIB, 1, 1000, || None, || {}), Some(0));
        assert!(g.reading_unknown(), "an unreadable MemAvailable is unknown too");
    }

    #[test]
    fn pfx5_large_state_failed_reread_after_its_trim_is_unknown() {
        // Sol's review of fix5b: a state >= 64 MiB trims and re-reads MemAvailable before its estimate. A failed re-read
        // must fail closed (0, unknown) like the small-state branch, not reuse the pre-trim reading.
        let _g = SNAP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut g = Governor::new(6 * GIB, 0, false);
        g.floor = 3_500_000_000;
        g.set_world(1);
        g.set_kv_pool_guard(true);
        let avail = 9_000_000_000u64;   // plenty: the stale first reading alone would authorize the copy
        let mut reads = [Some(avail), None].into_iter();
        let mut trims = 0;
        let b = g.snapshot_budget(0, 315_498, 283_717_376, 1, 1000, || reads.next().flatten(), || trims += 1);
        assert_eq!(trims, 1, "the large state trims first");
        assert_eq!(b, Some(0), "a failed re-read after the trim must not reuse the pre-trim reading");
        assert!(g.reading_unknown());
        // within the trim's 1 s gap there is no re-read: the first reading stands and the state fits
        let b = g.snapshot_budget(0, 315_498, 283_717_376, 1, 1000, || Some(avail), || trims += 1).unwrap();
        assert_eq!(trims, 1);
        assert!(b >= 283_717_376 && !g.reading_unknown());
    }

    #[test]
    fn pfx5_snapshot_budget_reports_the_real_shortfall_of_a_large_state() {
        // A large state (>= 64 MiB) reclaims before the first estimate; when it still does not fit, the budget is the
        // real (short) value, not 0, so the tail retry can pick a victim that covers the true deficit.
        let _g = SNAP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut g = Governor::new(6 * GIB, 0, false);
        g.floor = 3_500_000_000;
        g.set_world(1);
        g.set_kv_pool_guard(true);
        let (bytes, pos, avail) = (283_717_376u64, 315_498usize, 5_465_001_984u64);
        let b = g.snapshot_budget(0, pos, bytes, 1, 1000, || Some(avail), || {}).unwrap();
        let host = copy_index_bytes_per_lane() + pos as u64 * HOST_COPY_BYTES_PER_TOKEN;
        let expect = pool_allowance_headroom(0, (avail - g.floor) as i128, g.reserve + host + pos as u64 * 9 + 32 * MIB, g.max);
        assert!(expect > 0 && expect < bytes, "the trace's case: a real, non-zero shortfall");
        assert_eq!(b, expect);
        assert!(!g.reading_unknown());
    }

    #[test]
    fn tp2_head_transient_is_charged_before_the_pool() {
        let _g = SNAP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut g = Governor::new(6 * GIB, 0, false);
        g.floor = 3_500_000_000;
        g.set_world(2);
        g.set_kv_pool_guard(true);
        set_test_host_anon(830 * MIB);
        let pending = TransientGuard::begin(600 * MIB);
        let pool = 866_000_000u64;
        let head = g.floor + RESERVE + 500 * MIB;
        let a = g.poll_with_nodes(pool, None, &[], || Some(head), None::<fn()>).unwrap();
        assert_eq!(a, pool_allowance(pool, head, g.floor, g.reserve + 600 * MIB, g.max));
        assert!(a < pool, "the pending tokenization transient must force an eviction: {a} vs {pool}");
        drop(pending);
        set_test_host_anon(0);
    }

    #[test]
    fn tp2_multi_lane_graph_growth_is_reserved() {
        let _g = SNAP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut g = Governor::new(6 * GIB, 0, false);
        g.floor = 3_500_000_000;
        g.set_world(2);
        g.set_kv_pool_guard(true);
        g.set_graphs_on(true);
        set_active_lanes(4);
        let pool = 866_000_000u64;
        let head = g.floor + RESERVE + 400 * MIB;
        let a = g.poll_with_nodes(pool, None, &[], || Some(head), None::<fn()>).unwrap();
        let extra = GRAPH_CAPTURE_EST * 4 + EVICT_MARGIN;
        assert_eq!(a, pool_allowance(pool, head, g.floor, g.reserve + extra, g.max));
        assert!(a > pool, "the graph reserve still leaves the pool room: {a} vs {pool}");
        set_active_lanes(0);
    }

    #[test]
    fn tp3_pool_prices_the_tightest_rank_and_rejects_an_incomplete_probe() {
        let _g = SNAP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut g = Governor::new(6 * GIB, 0, false);
        g.floor = 3_500_000_000;
        g.set_world(3);
        g.set_kv_pool_guard(true);
        g.set_graphs_on(true);
        g.active_lanes = 8;
        g.pending = 96 * MIB;
        let peer_extra = (8 * GRAPH_CAPTURE_EST + EVICT_MARGIN) as i128;
        let seq = next_probe_seq();
        let head = 9_000_000_000;
        let word = pack_node_mem_kv(6_000_000_000, g.floor);
        let (available, floor) = unpack_node_mem_kv(word).unwrap();

        // One node still has the previous sequence even though the other reported.
        set_node_sample(1, word, seq);
        assert_eq!(g.tightest_free(head, &g.node_samples(), g.head_extra()), None);
        set_node_sample(2, pack_node_mem_kv(8_000_000_000, g.floor), seq);
        let expected = Some(available as i128 - floor as i128 - peer_extra);
        assert_eq!(g.tightest_free(head, &g.node_samples(), g.head_extra()), expected);
        // Rank 2 binds just as rank 1 did. The head's tokenizer margin does not affect either.
        set_node_sample(1, pack_node_mem_kv(8_000_000_000, g.floor), seq);
        set_node_sample(2, word, seq);
        assert_eq!(g.tightest_free(head, &g.node_samples(), g.head_extra()), expected);
        set_node_sample(2, u32::MAX, seq);
        assert_eq!(g.tightest_free(head, &g.node_samples(), g.head_extra()), None);
    }

    #[test]
    fn tp1_and_single_lane_keep_the_exact_setpoint() {
        let _g = SNAP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut g = Governor::new(6 * GIB, 0, false);
        g.floor = 3_500_000_000;
        g.set_world(2);
        g.set_kv_pool_guard(true);
        g.set_graphs_on(true);
        set_active_lanes(1);
        let pool = 866_000_000u64;
        let head = g.floor + RESERVE + 400 * MIB;
        let a = g.poll_with_nodes(pool, None, &[], || Some(head), None::<fn()>).unwrap();
        assert_eq!(a, pool_allowance(pool, head, g.floor, g.reserve, g.max));
        g.set_world(1);
        set_active_lanes(4);
        g.last = None;
        let a = g.poll_with_nodes(pool, None, &[], || Some(head), None::<fn()>).unwrap();
        assert_eq!(a, pool_allowance(pool, head, g.floor, g.reserve, g.max));
        set_active_lanes(0);
    }

    #[test]
    fn tokenization_reservation_is_skipped_for_small_texts() {
        let _g = SNAP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        assert!(reserve_tokenization(64 * 1024).is_none());
        assert!(reserve_tokenization(256 * 1024).is_none(), "58K estimated tokens: below the threshold");
        // leg PFX6: a 160K-token agent turn (~0.6 MB of text) is reserved now
        let g = reserve_tokenization(600 * 1024).expect("a mid-size prompt reserves its transient");
        assert!(transient_pending() > 0);
        drop(g);
        assert_eq!(transient_pending(), 0);
    }

    #[test]
    fn tokenization_guard_counts_and_releases() {
        let _g = SNAP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        set_test_host_anon(830 * MIB);
        let before = transient_pending();
        let g = TransientGuard::begin(123 * MIB);
        assert_eq!(transient_pending(), before + 123 * MIB);
        drop(g);
        assert_eq!(transient_pending(), before);
        set_test_host_anon(0);
    }

    #[test]
    fn fix3b_turn2_pending_materializes_and_keeps_the_tail() {
        let _g = SNAP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut g = Governor::new(6 * GIB, 0, false);
        g.floor = 3_500_000_000;
        g.set_world(2);
        g.set_kv_pool_guard(true);
        let line = g.floor + RESERVE;
        let pool = 866_022_400u64 + 36 * MIB;
        set_test_host_anon(830 * MIB);
        let pending = TransientGuard::begin(486 * MIB);
        // step 1: host_anon 830 MB, head +692 MB
        let a = g.poll_with_nodes(pool, None, &[], || Some(line + 692 * MIB), None::<fn()>).unwrap();
        assert!(a >= pool, "turn 2 step 1 must keep the tail: {a} vs {pool}");
        // step 2: host_anon 1,000 MB (grown 170 MB), head +400 MB
        set_test_host_anon(1000 * MIB);
        g.last = None;
        let a = g.poll_with_nodes(pool, None, &[], || Some(line + 400 * MIB), None::<fn()>).unwrap();
        assert!(a >= pool, "turn 2 step 2 must keep the tail: {a} vs {pool}");
        // step 3: host_anon 1,305 MB (grown 475 MB), head +187 MB
        set_test_host_anon(1305 * MIB);
        g.last = None;
        let a = g.poll_with_nodes(pool, None, &[], || Some(line + 187 * MIB), None::<fn()>).unwrap();
        assert!(a >= pool, "turn 2 step 3 must keep the tail: {a} vs {pool}");
        drop(pending);
        set_test_host_anon(0);
    }

    #[test]
    fn fix3b_turn3_pending_materializes_and_keeps_the_tail() {
        let _g = SNAP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut g = Governor::new(6 * GIB, 0, false);
        g.floor = 3_500_000_000;
        g.set_world(2);
        g.set_kv_pool_guard(true);
        let line = g.floor + RESERVE;
        let pool = 866_022_400u64 + 36 * MIB;
        set_test_host_anon(830 * MIB);
        let pending = TransientGuard::begin(486 * MIB);
        // step 1: host_anon 830 MB, head +566 MB
        let a = g.poll_with_nodes(pool, None, &[], || Some(line + 566 * MIB), None::<fn()>).unwrap();
        assert!(a >= pool, "turn 3 step 1 must keep the tail: {a} vs {pool}");
        // step 2: host_anon 1,305 MB (grown 475 MB), head +158 MB
        set_test_host_anon(1305 * MIB);
        g.last = None;
        let a = g.poll_with_nodes(pool, None, &[], || Some(line + 158 * MIB), None::<fn()>).unwrap();
        assert!(a >= pool, "turn 3 step 2 must keep the tail: {a} vs {pool}");
        drop(pending);
        set_test_host_anon(0);
    }

    #[test]
    fn fix3b_ceiling_pending_forces_the_tail_eviction() {
        let _g = SNAP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut g = Governor::new(6 * GIB, 0, false);
        g.floor = 3_500_000_000;
        g.set_world(2);
        g.set_kv_pool_guard(true);
        let line = g.floor + RESERVE;
        let pool = 866_022_400u64 + 36 * MIB;
        set_test_host_anon(830 * MIB);
        let pending = TransientGuard::begin(668 * MIB);
        let a = g.poll_with_nodes(pool, None, &[], || Some(line + 245 * MIB), None::<fn()>).unwrap();
        assert!(a < pool, "the ceiling tokenize must evict the tail: {a} vs {pool}");
        drop(pending);
        set_test_host_anon(0);
    }

    #[test]
    fn fix3b_concurrent_reservations_share_the_base_and_reset() {
        let _g = SNAP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        set_test_host_anon(830 * MIB);
        let a = TransientGuard::begin(300 * MIB);
        let b = TransientGuard::begin(200 * MIB);
        assert_eq!(transient_pending(), 500 * MIB);
        set_test_host_anon(900 * MIB);
        assert_eq!(transient_pending(), 430 * MIB);
        drop(b);
        assert_eq!(transient_pending(), 230 * MIB);
        drop(a);
        assert_eq!(transient_pending(), 0);
        set_test_host_anon(830 * MIB);
        let c = TransientGuard::begin(100 * MIB);
        assert_eq!(transient_pending(), 100 * MIB);
        drop(c);
        assert_eq!(transient_pending(), 0);
        set_test_host_anon(0);
    }

    #[test]
    fn fix3b_stock_and_tp1_keep_the_setpoint() {
        let _g = SNAP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        set_test_host_anon(830 * MIB);
        let pending = TransientGuard::begin(486 * MIB);
        let mut g = Governor::new(6 * GIB, 0, false);
        g.floor = 3_500_000_000;
        g.set_world(1);
        g.set_kv_pool_guard(true);
        g.set_graphs_on(true);
        set_active_lanes(4);
        let pool = 866_022_400u64;
        let line = g.floor + RESERVE;
        let a = g.poll_with_nodes(pool, None, &[], || Some(line + 187 * MIB), None::<fn()>).unwrap();
        assert_eq!(a, pool_allowance(pool, line + 187 * MIB, g.floor, g.reserve + 486 * MIB, g.max));
        g.set_world(2);
        g.set_kv_pool_guard(false);
        g.last = None;
        let a = g.poll_with_nodes(pool, None, &[], || Some(line + 187 * MIB), None::<fn()>).unwrap();
        assert_eq!(a, pool_allowance(pool, line + 187 * MIB, g.floor, g.reserve + 486 * MIB, g.max));
        drop(pending);
        set_active_lanes(0);
        set_test_host_anon(0);
    }
}
