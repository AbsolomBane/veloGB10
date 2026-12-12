use super::*;
use super::super::forward::Snapshot;
use super::super::prefix::MIN_KEEP;
use crate::dsv41::{chat::special::{THINK_END_ID, THINK_START_ID}, config, tp::{mem, serve::tail_resume_ok, spec::TAP_ROWS}};
use crate::prefix_pool::{uma_pressure_deficit, UMA_PRESSURE_MARGIN_BYTES};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

const PROMPT_LEN: usize = 18_240;
const ASKED: u64 = 6 << 30;
const ALLOWANCE: u64 = 1_508_061_184;
const FLOOR: u64 = 5_000_000_000;
const AVAIL: u64 = 8_000_000_000;
const OPERATOR_FLOOR: u64 = 3_500_000_000;
const EMPTY_AFTER_DRIFT: u64 = 6_682_242_816;

struct TestMemory {
    governor: mem::Governor,
    empty_available: u64,
    live: Arc<AtomicU64>,
    copy_samples: VecDeque<Option<u64>>,
}

impl TestMemory {
    fn available(&self) -> u64 { self.empty_available - self.live.load(Relaxed) }
}

struct TestCopy { bytes: u64, live: Arc<AtomicU64> }

impl Drop for TestCopy {
    fn drop(&mut self) { self.live.fetch_sub(self.bytes, Relaxed); }
}

struct ForwardStub {
    managed: bool,
    samples: VecDeque<Option<u64>>,
    restores: Vec<usize>,
    truncates: Vec<usize>,
    flushes: usize,
    layout: Option<config::Dsv41Config>,
    tail_allowance: Option<u64>,
    captured: Vec<usize>,
    memory: Option<TestMemory>,
    refused: Vec<(&'static str, u64, u64, u64, bool)>,
}

impl ForwardStub {
    fn new(managed: bool, samples: Vec<Option<u64>>) -> Self {
        Self { managed, samples: samples.into(), restores: Vec::new(), truncates: Vec::new(), flushes: 0,
               layout: None, tail_allowance: None, captured: Vec::new(), memory: None, refused: Vec::new() }
    }

    fn long_tp() -> Self {
        let mut fwd = Self::new(true, Vec::new());
        fwd.layout = Some(config::Dsv41Config::from_value(&config::test_config_json(), None).unwrap());
        fwd
    }

    fn long_tp_with_memory(reserve_snap: bool) -> Self {
        let mut fwd = Self::long_tp();
        let snap_max = mem::snap_bytes(fwd.layout.as_ref().unwrap(), fwd.max_seq_len());
        let mut governor = mem::Governor::new(ASKED, snap_max, reserve_snap);
        governor.floor = OPERATOR_FLOOR;
        fwd.memory = Some(TestMemory {
            governor, empty_available: 8_200_000_000, live: Arc::default(), copy_samples: VecDeque::new(),
        });
        fwd
    }
}

impl Forward for ForwardStub {
    fn name(&self) -> &'static str { "cpu-prefix-governor-stub" }
    fn vocab(&self) -> usize { 129_280 }
    fn lanes(&self) -> usize { 1 }
    fn max_seq_len(&self) -> usize { if self.layout.is_some() { 1_048_576 } else { 524_288 } }
    fn has_tail_snaps(&self) -> bool { self.layout.is_some() }
    fn rounds(&self) -> bool { self.layout.is_some() }
    fn prefill(&mut self, _: usize, _: usize, _: &[u32]) -> anyhow::Result<RowOut> {
        assert!(self.layout.is_some(), "only the long-context stub prefills");
        Ok(RowOut::default())
    }
    fn step(&mut self, _: &[StepRow]) -> anyhow::Result<Vec<RowOut>> { unreachable!("admission only") }
    fn snapshot(&mut self, _: usize, pos: usize) -> anyhow::Result<Snapshot> {
        let bytes = self.state_bytes_for(pos, true).expect("only the long-context stub captures a state");
        self.captured.push(pos);
        let data: Box<dyn std::any::Any + Send> = if let Some(m) = &self.memory {
            m.live.fetch_add(bytes, Relaxed);
            Box::new(TestCopy { bytes, live: Arc::clone(&m.live) })
        } else {
            Box::new(())
        };
        Ok(Snapshot { pos, bytes, data, min_suffix: 0, tail: true })
    }
    fn restore(&mut self, _: usize, snap: &Snapshot) -> anyhow::Result<()> {
        self.restores.push(snap.pos);
        Ok(())
    }
    fn truncate(&mut self, _: usize, to: usize) -> anyhow::Result<()> {
        self.truncates.push(to);
        Ok(())
    }
    fn can_resume(&self, snap: &Snapshot, at: usize, total: usize) -> anyhow::Result<()> {
        anyhow::ensure!(tail_resume_ok(total, at, snap.tail.then_some(snap.pos)), "missing DSpark tail");
        Ok(())
    }
    fn release(&mut self, _: usize) {}
    fn has_prefix_pool_governor(&self) -> bool { self.managed }
    fn prioritizes_prefix_tail(&self) -> bool { self.layout.is_some() }
    fn refresh_prefix_tail_allowance(&mut self, _: u64, _: u64) -> Option<u64> {
        self.tail_allowance.take()
    }
    fn state_bytes_for(&self, pos: usize, tail: bool) -> Option<u64> {
        let cfg = self.layout.as_ref()?;
        let taps = if tail { pos.min(TAP_ROWS) * cfg.dspark_targets.len() * cfg.hidden * 2 } else { 0 };
        Some(mem::snap_bytes(cfg, pos) + taps as u64)
    }
    fn pool_allowance(&mut self, pool_bytes: u64, budget: u64) -> Option<u64> {
        if let Some(m) = &self.memory {
            return Some(mem::pool_allowance(pool_bytes, m.available(), m.governor.floor, m.governor.reserve, budget));
        }
        self.samples.pop_front().flatten()
    }
    fn prefix_snapshot_budget(&mut self, pool_bytes: u64, pos: usize, bytes: u64, _lanes: usize) -> Option<u64> {
        let m = self.memory.as_mut()?;
        let available = m.available();
        let samples = &mut m.copy_samples;
        // The engine tests exercise the snapshot/eviction logic with the nominal charge and no host reserve;
        // the new pricing is covered by the mem.rs tests.
        m.governor.snapshot_budget(pool_bytes, pos, bytes, 0, 1000, || samples.pop_front().unwrap_or(Some(available)), || {})
    }
    fn flush_frees(&mut self) -> anyhow::Result<()> {
        self.flushes += 1;
        Ok(())
    }
    fn snapshot_refused(&mut self, reason: &'static str, est: u64, budget: u64, live: u64, is_tail: bool) {
        self.refused.push((reason, est, budget, live, is_tail));
    }
}

fn job(prompt: Vec<u32>, tx: tokio::sync::mpsc::UnboundedSender<Out>) -> Job {
    Job {
        prompt, max_new: 64, min_tokens: 0, sampling: Sampling::default(), seed: 1, ignore_eos: false,
        starts_in_think: true, think_budget: None, schema: None, cancel: Arc::default(), tx, score: false,
        vl_types: Vec::new(), vl_images: Vec::new(), image_spans: Vec::new(),
    }
}

fn admit_cached(fwd: &mut dyn Forward, pool: &mut PrefixPool, prompt: Vec<u32>) -> usize {
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let job = job(prompt, tx);
    let mut cfg = EngineCfg::simple(1, vec![1]);
    cfg.prefix = Some((ASKED, MIN_KEEP));
    assert!(admit(fwd, Some(pool), &cfg, 0, job).is_ok());
    match rx.try_recv().expect("admission reports cached rows") {
        Out::Admitted { cached } => cached,
        other => panic!("expected admission, got {other:?}"),
    }
}

fn capture(pool: &mut PrefixPool, cfg: &config::Dsv41Config, tokens: &[u32], min_suffix: usize, tail: bool) {
    let pos = tokens.len();
    let taps = if tail { pos.min(TAP_ROWS) * cfg.dspark_targets.len() * cfg.hidden * 2 } else { 0 };
    assert!(pool.insert(tokens, Snapshot {
        pos, bytes: mem::snap_bytes(cfg, pos) + taps as u64, data: Box::new(()), min_suffix, tail,
    }));
}

fn live_deficit_at_8gb() -> u64 {
    uma_pressure_deficit(Some(AVAIL), FLOOR, UMA_PRESSURE_MARGIN_BYTES)
}

#[test]
fn tp2_governor_keeps_repeated_prompt_and_content_only_followup_between_samples() {
    let _l = mem::SNAP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut fwd = ForwardStub::new(true, vec![Some(ALLOWANCE), None, Some(ALLOWANCE), None]);
    let cfg = config::Dsv41Config::from_value(&config::test_config_json(), None).unwrap();
    let mut pool = PrefixPool::new(ASKED, MIN_KEEP);

    // Model the thinking-mode renderer's shared tokens through the assistant marker.
    // Turn 1 starts with <think>; the historical assistant on turn 2 starts with </think>.
    let mut first = vec![42; PROMPT_LEN - 1];
    first.push(THINK_START_ID);
    let mut fed = first.clone();
    fed.extend_from_slice(&[50, 51, THINK_END_ID, 52, 53]); // reasoning, close, assistant content
    let mut second = first[..PROMPT_LEN - 1].to_vec();
    second.extend_from_slice(&[THINK_END_ID, 52, 53, 1, 60, 61, THINK_START_ID]);

    govern_with(&mut fwd, &mut pool, ASKED, live_deficit_at_8gb);
    capture(&mut pool, &cfg, &first[..14_336], 2_541, false);
    capture(&mut pool, &cfg, &first, 0, true);
    capture(&mut pool, &cfg, &fed, 0, false);
    assert!(pool.bytes() > 16 << 20 && pool.bytes() < live_deficit_at_8gb());

    govern_with(&mut fwd, &mut pool, ASKED, live_deficit_at_8gb);
    let repeat = admit_cached(&mut fwd, &mut pool, first);
    govern_with(&mut fwd, &mut pool, ASKED, live_deficit_at_8gb);
    govern_with(&mut fwd, &mut pool, ASKED, live_deficit_at_8gb);
    let turn2 = admit_cached(&mut fwd, &mut pool, second);
    assert_eq!((repeat, turn2), (PROMPT_LEN - 1, PROMPT_LEN - 1),
               "cached rows for the identical prompt and the content-only turn 2");
    assert_eq!(fwd.restores, [PROMPT_LEN, PROMPT_LEN], "both hits use the prompt-end tail");
    assert_eq!(fwd.truncates, [PROMPT_LEN - 1, PROMPT_LEN - 1]);
    assert_eq!((pool.budget(), pool.evictions, fwd.flushes), (ALLOWANCE, 0, 0));

    let reserve = mem::RESERVE + mem::snap_bytes(&cfg, fwd.max_seq_len());
    let pressure_allowance = mem::pool_allowance(pool.bytes(), 5_500_000_000, FLOOR, reserve, ASKED);
    assert_eq!(pressure_allowance, 0, "the governor gives back states above the watchdog floor");
    fwd.samples.push_back(Some(pressure_allowance));
    govern_with(&mut fwd, &mut pool, ASKED, || panic!("a new TP allowance owns the budget"));
    assert_eq!((pool.budget(), pool.bytes(), pool.evictions, pool.tail_evictions, fwd.flushes), (0, 0, 3, 1, 1));
}

#[test]
fn forward_without_governor_still_applies_generic_uma_pressure() {
    let _l = mem::SNAP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut fwd = ForwardStub::new(false, Vec::new());
    let cfg = config::Dsv41Config::from_value(&config::test_config_json(), None).unwrap();
    let mut pool = PrefixPool::new(ASKED, MIN_KEEP);
    capture(&mut pool, &cfg, &vec![42; PROMPT_LEN], 0, true);

    govern_with(&mut fwd, &mut pool, ASKED, live_deficit_at_8gb);
    assert_eq!((pool.budget(), pool.bytes(), pool.tail_evictions, fwd.flushes), (0, 0, 1, 1));
}

const LONG: usize = 969_774;
const RECOVERED: u64 = 1_206_093_056;
const AFTER_TURN_3: u64 = 635_474_944;

#[test]
fn long_repeat_recaptures_a_tail_when_the_measured_allowance_recovers() {
    let _l = mem::SNAP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut fwd = ForwardStub::long_tp();
    let mut pool = PrefixPool::new(RECOVERED, MIN_KEEP);
    let prompt = vec![42; LONG];
    assert!(take_snapshot(&mut fwd, &mut pool, 0, &prompt, &[], true, true, 1, &[]).unwrap().is_some());
    assert_eq!(admit_cached(&mut fwd, &mut pool, prompt.clone()), LONG - 1);

    // Pressure was sampled during the hit. It is safe to evict the restored copy from the pool.
    fwd.samples.push_back(Some(AFTER_TURN_3));
    govern_with(&mut fwd, &mut pool, ASKED, || panic!("TP owns its allowance"));
    assert_eq!((pool.len(), pool.tail_evictions), (0, 1));

    // The last prefill call finished before the normal governor tick. A fresh reading can admit
    // a new prompt-end snapshot. Without the retry, prepare_insert refuses it under the stale cap.
    fwd.tail_allowance = Some(RECOVERED);
    assert!(take_snapshot(&mut fwd, &mut pool, 0, &prompt, &[], true, true, 1, &[]).unwrap().is_some());
    assert_eq!(admit_cached(&mut fwd, &mut pool, prompt.clone()), LONG - 1);

    // The same prompt with its tail still present is a duplicate, even with no room for a second copy.
    assert!(take_snapshot(&mut fwd, &mut pool, 0, &prompt, &[], true, true, 1, &[]).unwrap().is_none());
    assert_eq!(fwd.captured, [LONG, LONG]);
}

#[test]
fn content_only_long_turns_roll_the_tail_between_requests_with_room_for_one() {
    let _l = mem::SNAP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut fwd = ForwardStub::long_tp();
    let mut pool = PrefixPool::new(RECOVERED, MIN_KEEP);
    let mut prompt = vec![42; LONG];
    let expected_turns = [(LONG, 0), (969_795, LONG), (969_818, 969_795)];
    for (turn, (pos, cached)) in expected_turns.into_iter().enumerate() {
        prompt.resize(pos, 50 + turn as u32);
        assert_eq!(admit_cached(&mut fwd, &mut pool, prompt.clone()), cached);
        if turn == 1 {
            fwd.samples.push_back(Some(AFTER_TURN_3));
            govern_with(&mut fwd, &mut pool, ASKED, || panic!("TP owns its allowance"));
            fwd.tail_allowance = Some(RECOVERED);
        }
        assert!(take_snapshot(&mut fwd, &mut pool, 0, &prompt, &[], true, true, 1, &[]).unwrap().is_some());
        assert_eq!(pool.positions(), [pos]);
        assert_eq!(pool.bytes(), fwd.state_bytes_for(pos, true).unwrap());
        assert!(pool.bytes() <= pool.budget());
    }
    assert_eq!(admit_cached(&mut fwd, &mut pool, prompt), 969_817);
    assert_eq!(fwd.captured, [LONG, 969_795, 969_818]);
}

#[test]
fn tight_tp_keeps_small_mids_and_leaves_room_for_the_prompt_tail() {
    let _l = mem::SNAP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let fwd = ForwardStub::long_tp();
    let mut pool = PrefixPool::new(1_050_000_000, MIN_KEEP);
    assert!(keep_mid_checkpoint(&fwd, &pool, 131_072, LONG));
    assert!(!keep_mid_checkpoint(&fwd, &pool, 524_288, LONG));
    pool.set_budget(AFTER_TURN_3);
    assert!(keep_mid_checkpoint(&fwd, &pool, 524_288, LONG), "keep a fallback if the tail itself cannot fit");
}

#[test]
fn tp2_does_not_copy_a_near_full_checkpoint_that_the_tail_would_prune() {
    let _l = mem::SNAP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let fwd = ForwardStub::long_tp();
    let tail_bytes = fwd.state_bytes_for(LONG, true).unwrap();
    let near_tail = LONG - 3_120;
    let budget = tail_bytes * 3;
    let mut pool = PrefixPool::new(budget, MIN_KEEP);
    assert!(keep_mid_checkpoint(&fwd, &pool, 131_072, LONG));
    assert!(!keep_mid_checkpoint(&fwd, &pool, near_tail, LONG));

    pool.set_budget(tail_bytes - 1);
    assert!(keep_mid_checkpoint(&fwd, &pool, near_tail, LONG));
}


#[test]
fn refused_long_tail_leaves_its_best_mid_checkpoint() {
    let _l = mem::SNAP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut fwd = ForwardStub::long_tp();
    let mut pool = PrefixPool::new(AFTER_TURN_3, MIN_KEEP);
    let mut cfg = EngineCfg::simple(1, vec![1]);
    cfg.prefix = Some((ASKED, MIN_KEEP));
    let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
    let mut lane = admit(&mut fwd, None, &cfg, 0, job(vec![42; LONG], tx)).ok().unwrap();
    let mid = 600_000;
    let bytes = fwd.state_bytes_for(mid, false).unwrap();
    let id = pool.insert_id(&lane.job.prompt[..mid], Snapshot {
        pos: mid, bytes, data: Box::new(()), min_suffix: 2_541, tail: false,
    }).unwrap();
    lane.mid_snaps.push(id);
    lane.plan = vec![LONG];
    lane.pf_next = LONG - 1;

    let mut lanes = [Some(lane)];
    assert!(prefill_chunk(&mut fwd, Some(&mut pool), &cfg, &mut lanes, 0, true).unwrap().is_none());
    assert_eq!(pool.positions(), [mid], "a failed tail must leave the reusable mid");
    assert_eq!(pool.bytes(), bytes);
    assert!(fwd.captured.is_empty());
}

#[test]
fn refused_tail_in_a_batched_prefill_keeps_the_mid_checkpoint() {
    let _l = mem::SNAP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // Leg PFX5 (Sol's review of fix4): the batched short/tail prefill pruned the lane's unhit mids even when its tail was
    // refused; the single-lane path above keeps them. Same setup, through `prefill_batch_lanes`.
    let mut fwd = ForwardStub::long_tp();
    let mut pool = PrefixPool::new(AFTER_TURN_3, MIN_KEEP);
    let mut cfg = EngineCfg::simple(1, vec![1]);
    cfg.prefix = Some((ASKED, MIN_KEEP));
    let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
    let mut lane = admit(&mut fwd, None, &cfg, 0, job(vec![42; LONG], tx)).ok().unwrap();
    let mid = 600_000;
    let bytes = fwd.state_bytes_for(mid, false).unwrap();
    let id = pool.insert_id(&lane.job.prompt[..mid], Snapshot {
        pos: mid, bytes, data: Box::new(()), min_suffix: 2_541, tail: false,
    }).unwrap();
    lane.mid_snaps.push(id);
    lane.plan = vec![LONG];
    lane.pf_next = LONG - 1;

    let mut lanes = [Some(lane)];
    prefill_batch_lanes(&mut fwd, Some(&mut pool), &cfg, &mut lanes, &[0]).unwrap();
    assert_eq!(pool.positions(), [mid], "a refused tail must leave the reusable mid on the batched path too");
    assert_eq!(pool.bytes(), bytes);
    assert!(fwd.captured.is_empty());
}

#[test]
fn rollover_prefers_the_strict_ancestor_to_an_unrelated_tail() {
    let _l = mem::SNAP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut fwd = ForwardStub::long_tp();
    let mut pool = PrefixPool::new(RECOVERED, MIN_KEEP);
    let other = vec![73; 300_000];
    let mut prompt = vec![42; LONG];
    for tokens in [&other, &prompt] {
        assert!(take_snapshot(&mut fwd, &mut pool, 0, tokens, &[], true, true, 1, &[]).unwrap().is_some());
    }
    prompt.push(84);
    assert_eq!(admit_cached(&mut fwd, &mut pool, prompt.clone()), LONG);
    assert!(take_snapshot(&mut fwd, &mut pool, 0, &prompt, &[], true, true, 1, &[]).unwrap().is_some());
    assert_eq!(pool.positions(), [300_000, LONG + 1]);
    assert_eq!(pool.tail_evictions, 1);
    assert_eq!(fwd.flushes, 1, "the old tail must be freed before capture");
}

#[test]
fn tp2_970k_repeated_prompt_keeps_the_tail_after_the_hit() {
    let _l = mem::SNAP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut fwd = ForwardStub::long_tp_with_memory(false);
    let mut pool = PrefixPool::new(ASKED, MIN_KEEP);
    let prompt = vec![42; LONG];
    govern_with(&mut fwd, &mut pool, ASKED, || panic!("TP owns its allowance"));
    assert!(take_snapshot(&mut fwd, &mut pool, 0, &prompt, &[], true, true, 1, &[]).unwrap().is_some());
    assert_eq!(admit_cached(&mut fwd, &mut pool, prompt.clone()), LONG - 1);

    fwd.memory.as_mut().unwrap().empty_available = EMPTY_AFTER_DRIFT;
    govern_with(&mut fwd, &mut pool, ASKED, || panic!("TP owns its allowance"));
    assert_eq!(admit_cached(&mut fwd, &mut pool, prompt.clone()), LONG - 1);
    assert!(take_snapshot(&mut fwd, &mut pool, 0, &prompt, &[], true, true, 1, &[]).unwrap().is_none());
    assert_eq!(fwd.captured, [LONG]);
}

#[test]
fn tp2_970k_three_turn_chat_every_turn_cached() {
    let _l = mem::SNAP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut fwd = ForwardStub::long_tp_with_memory(false);
    let mut pool = PrefixPool::new(ASKED, MIN_KEEP);
    govern_with(&mut fwd, &mut pool, ASKED, || panic!("TP owns its allowance"));
    let mut prompt = vec![42; LONG];
    for (turn, (pos, cached)) in [(LONG, 0), (969_795, LONG), (969_818, 969_795)].into_iter().enumerate() {
        prompt.resize(pos, 50 + turn as u32);
        assert_eq!(admit_cached(&mut fwd, &mut pool, prompt.clone()), cached);
        if turn == 1 {
            // TP has not polled again. Its live copy limit still has to recycle the existing tail.
            fwd.memory.as_mut().unwrap().empty_available = EMPTY_AFTER_DRIFT;
        }
        assert!(take_snapshot(&mut fwd, &mut pool, 0, &prompt, &[], true, true, 1, &[]).unwrap().is_some());
        assert_eq!(pool.positions(), [pos]);
        assert!(fwd.memory.as_ref().unwrap().available() >= OPERATOR_FLOOR + mem::RESERVE);
        if turn > 0 {
            govern_with(&mut fwd, &mut pool, ASKED, || panic!("TP owns its allowance"));
            let fed_bytes = fwd.state_bytes_for(pos + 39, false).unwrap();
            assert!(!pool.room_for_kind(fed_bytes, false), "the generation-end snapshot yields to the tail");
        }
    }
}

#[test]
fn tp2_live_snapshot_guard_rechecks_after_eviction_and_refuses_missing_samples() {
    let _l = mem::SNAP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut fwd = ForwardStub::long_tp_with_memory(false);
    let mut pool = PrefixPool::new(ASKED, MIN_KEEP);
    let mut prompt = vec![42; LONG];
    fwd.memory.as_mut().unwrap().copy_samples.push_back(None);
    assert!(take_snapshot(&mut fwd, &mut pool, 0, &prompt, &[], true, true, 1, &[]).unwrap().is_none());
    assert!(take_snapshot(&mut fwd, &mut pool, 0, &prompt, &[], true, true, 1, &[]).unwrap().is_some());
    prompt.extend([50; 21]);

    // The projected budget permits replacement. The physically available bytes after the free and
    // trim still cannot pay for the copy, as during the 4.75 GB observation.
    let m = fwd.memory.as_mut().unwrap();
    m.empty_available = EMPTY_AFTER_DRIFT;
    m.copy_samples.extend([Some(m.available()), Some(5_620_000_000), Some(5_620_000_000)]);
    assert!(take_snapshot(&mut fwd, &mut pool, 0, &prompt, &[], true, true, 1, &[]).unwrap().is_none());
    assert_eq!(fwd.flushes, 1);
    assert_eq!(fwd.captured, [LONG]);
}


// ---- leg PFX4: the prompt-end tail must survive frees that return nothing -------------------------------

const TRACE_LINE: u64 = 5_110_612_736;
const TRACE_FLOOR: u64 = 3_500_000_000;
const TRACE_AVAIL: u64 = 5_465_001_984;          // line + 354,389,248 (19:16:34 trim-after)
const TRACE_AVAIL_ROOM: u64 = TRACE_LINE + 400_000_000;
const TRACE_TAIL: u64 = 283_717_376;             // A's prompt-end tail (315,498 tokens)
const TRACE_A_PROMPT: usize = 315_498;

/// A snapshot whose free is queued: `flush_frees` returns its bytes only when it owns whole 32 MiB pool
/// segments (the trace: 18 MB mids returned 0, the 273.8 MB end state returned 273.6 MB).
struct TraceFree { bytes: u64, q: Arc<std::sync::Mutex<Vec<u64>>> }
impl Drop for TraceFree {
    fn drop(&mut self) { self.q.lock().unwrap_or_else(|e| e.into_inner()).push(self.bytes); }
}

struct TraceStub {
    avail: u64,
    free_q: Arc<std::sync::Mutex<Vec<u64>>>,
    governor: mem::Governor,
    captured: Vec<usize>,
    flushes: usize,
    refused: Vec<(&'static str, u64, u64, u64, bool)>,
    /// Leg PFX5: a TP node's MemAvailable when the node is modelled. Its frees wait in `node_pending` and come back
    /// only on `trim_peers` (a real node trims on `Op::Free` at most once a second).
    node: Option<u64>,
    node_pending: Vec<u64>,
    peer_trims: usize,
    /// Leg PFX5: the memory probe with this number fails (the forward dies and reads 0, as `TpForward` does), or reads
    /// an unknown sample (a live forward, 0 bytes, `live_reading_known() == false`).
    probes: usize,
    die_at_probe: Option<usize>,
    unknown_at_probe: Option<usize>,
    dead: bool,
    unknown: bool,
}

impl TraceStub {
    fn new(avail: u64) -> Self {
        let mut governor = mem::Governor::new(ASKED, 0, false);
        governor.floor = TRACE_FLOOR;
        governor.set_kv_pool_guard(true);
        Self { avail, free_q: Arc::default(), governor, captured: Vec::new(), flushes: 0, refused: Vec::new(),
               node: None, node_pending: Vec::new(), peer_trims: 0, probes: 0, die_at_probe: None, unknown_at_probe: None,
               dead: false, unknown: false }
    }
    fn with_node(mut self, avail: u64) -> Self { self.node = Some(avail); self }
    fn entry(&self, pos: usize, bytes: u64, tail: bool) -> Snapshot {
        Snapshot { pos, bytes, data: Box::new(TraceFree { bytes, q: Arc::clone(&self.free_q) }), min_suffix: 0, tail }
    }
}

impl Forward for TraceStub {
    fn name(&self) -> &'static str { "cpu-pfx4-trace-stub" }
    fn vocab(&self) -> usize { 129_280 }
    fn lanes(&self) -> usize { 4 }
    fn max_seq_len(&self) -> usize { 1_048_576 }
    fn rounds(&self) -> bool { true }
    fn has_tail_snaps(&self) -> bool { true }
    fn prioritizes_prefix_tail(&self) -> bool { true }
    fn has_prefix_pool_governor(&self) -> bool { true }
    fn prefill(&mut self, _: usize, _: usize, _: &[u32]) -> anyhow::Result<RowOut> { unreachable!("admission only") }
    fn step(&mut self, _: &[StepRow]) -> anyhow::Result<Vec<RowOut>> { unreachable!("admission only") }
    fn snapshot(&mut self, _: usize, pos: usize) -> anyhow::Result<Snapshot> {
        let bytes = self.state_bytes_for(pos, true).expect("the trace's prompt-end tail");
        self.avail -= bytes;
        if let Some(n) = self.node.as_mut() { *n -= bytes; }
        self.captured.push(pos);
        Ok(self.entry(pos, bytes, true))
    }
    fn restore(&mut self, _: usize, _: &Snapshot) -> anyhow::Result<()> { Ok(()) }
    fn truncate(&mut self, _: usize, _: usize) -> anyhow::Result<()> { Ok(()) }
    fn release(&mut self, _: usize) {}
    fn state_bytes_for(&self, pos: usize, is_tail: bool) -> Option<u64> {
        match (pos, is_tail) {
            (TRACE_A_PROMPT, true) => Some(TRACE_TAIL),
            (304_362, false) => Some(273_806_080),
            (304_377, true) => Some(277_750_528),      // agent B's turn-2 prompt-end tail (fix4 run, 22:04:37)
            _ => None,
        }
    }
    fn prefix_snapshot_budget(&mut self, pool_bytes: u64, pos: usize, bytes: u64, lanes: usize) -> Option<u64> {
        if self.dead { return Some(0); }   // as `TpForward` reads a dead forward
        self.probes += 1;
        if self.die_at_probe == Some(self.probes) { self.dead = true; return Some(0); }
        self.unknown = self.unknown_at_probe == Some(self.probes);
        if self.unknown { return Some(0); }
        // the tightest rank sets the live check (the node, when modelled and lower)
        let available = self.node.map_or(self.avail, |n| n.min(self.avail));
        self.governor.snapshot_budget(pool_bytes, pos, bytes, lanes, 1000, || Some(available), || {})
    }
    fn flush_frees(&mut self) -> anyhow::Result<()> {
        self.flushes += 1;
        let freed: Vec<u64> = std::mem::take(&mut *self.free_q.lock().unwrap_or_else(|e| e.into_inner()));
        for b in freed {
            if b >= super::super::prefix::LIVE_FREE_SEGMENT { self.avail += b; }
            if self.node.is_some() { self.node_pending.push(b); }
        }
        Ok(())
    }
    fn trim_peers(&mut self) -> anyhow::Result<()> {
        self.peer_trims += 1;
        if let Some(n) = self.node.as_mut() {
            for b in self.node_pending.drain(..) {
                if b >= super::super::prefix::LIVE_FREE_SEGMENT { *n += b; }
            }
        }
        Ok(())
    }
    fn fatal(&self) -> bool { self.dead }
    fn live_reading_known(&self) -> bool { !self.dead && !self.unknown && !self.governor.reading_unknown() }
    fn snapshot_refused(&mut self, reason: &'static str, est: u64, budget: u64, live: u64, is_tail: bool) {
        self.refused.push((reason, est, budget, live, is_tail));
    }
}

/// The pool at 19:16:34 (lazy4/head.log 1596-1629): ids 86-111, 1,042,989,312 B. `111` is agent A's own
/// 32K fallback mid (its tokens are A's prompt prefix), `101` agent B's prompt-end tail, `107` B's
/// non-tail end-of-request state, the rest mid-prompt checkpoints.
fn trace_pool(fwd: &TraceStub) -> (PrefixPool, u64, u64) {
    let mut pool = PrefixPool::new(ASKED, MIN_KEEP);
    let mut tok = 7u32;
    let mut put = |pool: &mut PrefixPool, pos: usize, bytes: u64, tail: bool| -> Option<u64> {
        tok += 1;
        let t = vec![tok; pos];
        if tail { pool.insert_id(&t, fwd.entry(pos, bytes, true)) }
        else { assert!(pool.insert(&t, fwd.entry(pos, bytes, false))); None }
    };
    // Agent A's own 32K fallback mid (id 111 in the trace). It is inserted FIRST so that an unprotected
    // admission would evict it before the tail; the fix must keep it.
    let a_mid = pool.insert_id(&vec![42u32; 32_768], fwd.entry(32_768, 32_086_016, false)).unwrap();
    for (pos, bytes) in [(20_108, 18_097_152), (20_108, 18_097_152), (20_108, 18_097_152), (20_108, 18_097_152),
                         (5_272, 4_745_216), (7_297, 6_567_936), (9_322, 8_390_656), (11_348, 10_213_376),
                         (13_373, 12_036_096), (15_398, 13_858_816), (17_423, 15_681_536), (19_449, 17_504_256),
                         (35_651, 32_086_016), (68_055, 61_249_536), (132_862, 119_576_576)] {
        put(&mut pool, pos, bytes, false);
    }
    let b_tail = put(&mut pool, 304_356, 273_800_704, true).unwrap();
    for (pos, bytes) in [(5_272, 4_745_216), (7_297, 6_567_936), (9_322, 8_390_656), (11_348, 10_213_376),
                         (13_373, 12_036_096), (15_398, 13_858_816), (17_423, 15_681_536), (19_449, 17_504_256)] {
        put(&mut pool, pos, bytes, false);
    }
    let _b_end = put(&mut pool, 304_362, 273_806_080, false);
    assert_eq!(pool.bytes(), 1_042_989_312, "the trace's pool bytes");
    (pool, a_mid, b_tail)
}

#[test]
fn tp2_prompt_end_tail_survives_frees_that_return_nothing() {
    let _l = mem::SNAP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut fwd = TraceStub::new(TRACE_AVAIL);
    let (mut pool, a_mid, b_tail) = trace_pool(&fwd);
    let prompt = vec![42u32; TRACE_A_PROMPT];

    let id = take_snapshot(&mut fwd, &mut pool, 0, &prompt, &[], true, true, 1, &[a_mid]).unwrap();
    assert!(id.is_some(), "A's prompt-end tail must be admitted after evicting a state whose free returns memory");
    assert!(fwd.refused.is_empty(), "no refusal expected: {:?}", fwd.refused);
    assert_eq!(fwd.captured, [TRACE_A_PROMPT]);
    assert!(pool.snapshot(b_tail).is_some(), "B's tail must survive");
    assert!(pool.snapshot(a_mid).is_some(), "A's own fallback mid must survive");
    assert!(fwd.flushes >= 2, "the mids' frees and the retry's free are flushed");

    let mut turn2 = prompt.clone();
    turn2.extend(50..66);
    assert_eq!(pool.lookup(&turn2).map(|x| x.1), Some(TRACE_A_PROMPT),
               "A's turn-2 lookup must resume at its prompt end, not the 32K fallback");
}

#[test]
fn refused_tail_reports_its_reason_and_numbers() {
    let _l = mem::SNAP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut fwd = TraceStub::new(TRACE_AVAIL);
    let mut pool = PrefixPool::new(ASKED, MIN_KEEP);
    let a_mid = pool.insert_id(&vec![42u32; 32_768], fwd.entry(32_768, 32_086_016, false)).unwrap();
    let b_tail = pool.insert_id(&vec![9u32; 304_356], fwd.entry(304_356, 273_800_704, true)).unwrap();
    // Two 18.1 MB mids: the accounting pass evicts them (their frees return nothing), the live check
    // still fails, and no non-tail state is left for the retry.
    assert!(pool.insert(&vec![7u32; 20_108], fwd.entry(20_108, 18_097_152, false)));
    assert!(pool.insert(&vec![8u32; 20_108], fwd.entry(20_108, 18_097_152, false)));
    let prompt = vec![42u32; TRACE_A_PROMPT];

    let ev0 = pool.evictions;
    assert!(take_snapshot(&mut fwd, &mut pool, 0, &prompt, &[], true, true, 1, &[a_mid]).unwrap().is_none());
    assert_eq!(fwd.refused.len(), 1);
    let (reason, est, _budget, live, tail) = fwd.refused[0];
    // leg PFX6: only tails, the protected mid and two sub-segment mids remain, so no eviction can return the memory:
    // refused up front, before the accounting pass spends the two mids
    assert_eq!(reason, "live-budget", "no eviction could make room");
    assert_eq!(pool.evictions, ev0, "nothing is spent on a tail that cannot fit");
    assert_eq!((est, tail), (TRACE_TAIL, true));
    assert!(live < est, "the live free bytes are reported: {live} < {est}");
    assert!(pool.snapshot(b_tail).is_some() && pool.snapshot(a_mid).is_some());
}

#[test]
fn duplicate_tail_is_reported_not_captured() {
    let _l = mem::SNAP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut fwd = TraceStub::new(TRACE_AVAIL_ROOM);
    let mut pool = PrefixPool::new(ASKED, MIN_KEEP);
    let prompt = vec![42u32; TRACE_A_PROMPT];
    assert!(pool.insert(&vec![9u32; 304_356], fwd.entry(304_356, 273_800_704, true)));
    assert!(take_snapshot(&mut fwd, &mut pool, 0, &prompt, &[], true, true, 1, &[]).unwrap().is_some());
    assert!(take_snapshot(&mut fwd, &mut pool, 0, &prompt, &[], true, true, 1, &[]).unwrap().is_none());
    assert_eq!(fwd.captured, [TRACE_A_PROMPT]);
    assert_eq!(fwd.refused.last().map(|r| r.0), Some("duplicate"));
}

#[test]
fn short_prompt_reports_min_pos() {
    let _l = mem::SNAP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut fwd = TraceStub::new(TRACE_AVAIL);
    let mut pool = PrefixPool::new(ASKED, MIN_KEEP);
    assert!(take_snapshot(&mut fwd, &mut pool, 0, &vec![42u32; 100], &[], false, true, 1, &[]).unwrap().is_none());
    assert_eq!(fwd.refused.last().map(|r| r.0), Some("min-pos"));
}


#[test]
fn non_tail_snapshot_failing_the_live_check_is_refused_without_the_retry() {
    let _l = mem::SNAP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut fwd = TraceStub::new(TRACE_AVAIL);
    let (mut pool, _a_mid, b_tail) = trace_pool(&fwd);
    // A non-tail state at B's end position: the accounting pass makes room, the live check fails, and
    // fix4 must keep the c8d968c single check -- no further eviction, no snapshot.
    let tokens = vec![9u32; 304_362];
    let id = take_snapshot(&mut fwd, &mut pool, 0, &tokens, &[], false, true, 1, &[]).unwrap();
    assert!(id.is_none(), "a non-tail state keeps the c8d968c single live check");
    assert_eq!(fwd.refused.last().map(|r| r.0), Some("post-eviction"));
    assert_eq!(pool.evictions, 1, "only the accounting pass evicted; the live retry must not run");
    assert!(fwd.captured.is_empty());
    assert!(pool.snapshot(b_tail).is_some(), "B's tail must survive");
}

// ---- leg PFX5: the retry trims every rank before it re-checks, and stops on a dead forward --------------------------

#[test]
fn tp2_node_limited_retry_trims_the_peers_before_each_recheck() {
    let _l = mem::SNAP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // Sol's review of fix4: the head trims after its frees, a TP node at most once a second. When the node is the
    // tightest rank, a retry that does not make the peers trim reads the same node memory every round and runs out of
    // victims. Here the head has room and the node sits at the trace's +354 MB; node frees return only on `trim_peers`.
    let mut fwd = TraceStub::new(TRACE_LINE + 2_000_000_000).with_node(TRACE_AVAIL);
    let (mut pool, a_mid, b_tail) = trace_pool(&fwd);
    let prompt = vec![42u32; TRACE_A_PROMPT];
    let ev0 = pool.evictions;

    let id = take_snapshot(&mut fwd, &mut pool, 0, &prompt, &[], true, true, 1, &[a_mid]).unwrap();
    assert!(id.is_some(), "the node-limited tail is admitted once the peers trim: {:?}", fwd.refused);
    assert!(fwd.refused.is_empty(), "no refusal expected: {:?}", fwd.refused);
    assert_eq!(fwd.peer_trims, 2, "once after the accounting frees, once after the retry's free");
    assert_eq!(pool.evictions - ev0, 3, "two accounting mids and one retry victim, not a run through every candidate");
    assert!(pool.snapshot(b_tail).is_some(), "B's tail must survive");
    assert!(pool.snapshot(a_mid).is_some(), "A's own fallback mid must survive");
}

#[test]
fn retry_stops_on_a_dead_forward() {
    // A failed probe makes the TP forward dead, and a dead forward reads 0 free bytes: the retry must stop instead of
    // evicting states on that reading. Probe 1 is the estimate, probe 2 the post-eviction check.
    let _l = mem::SNAP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut fwd = TraceStub::new(TRACE_AVAIL);
    fwd.die_at_probe = Some(2);
    let (mut pool, a_mid, b_tail) = trace_pool(&fwd);
    let prompt = vec![42u32; TRACE_A_PROMPT];
    let ev0 = pool.evictions;

    assert!(take_snapshot(&mut fwd, &mut pool, 0, &prompt, &[], true, true, 1, &[a_mid]).unwrap().is_none());
    assert_eq!(fwd.refused.last().map(|r| (r.0, r.3)), Some(("post-eviction", 0)));
    assert_eq!(pool.evictions - ev0, 2, "only the accounting pass evicted");
    assert!(pool.snapshot(b_tail).is_some() && pool.snapshot(a_mid).is_some());
}

#[test]
fn retry_stops_on_an_unknown_reading() {
    // Sol's review of fix5: a live forward can read an unavailable node sample; the strict governor answers 0 for it,
    // which is "unknown", not "no room". The retry must refuse without evicting on it.
    let _l = mem::SNAP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut fwd = TraceStub::new(TRACE_AVAIL);
    fwd.unknown_at_probe = Some(2);
    let (mut pool, a_mid, b_tail) = trace_pool(&fwd);
    let prompt = vec![42u32; TRACE_A_PROMPT];
    let ev0 = pool.evictions;

    assert!(take_snapshot(&mut fwd, &mut pool, 0, &prompt, &[], true, true, 1, &[a_mid]).unwrap().is_none());
    assert!(!fwd.dead, "the forward is alive");
    assert_eq!(fwd.refused.last().map(|r| (r.0, r.3)), Some(("post-eviction", 0)));
    assert_eq!(pool.evictions - ev0, 2, "only the accounting pass evicted");
    assert!(pool.snapshot(b_tail).is_some() && pool.snapshot(a_mid).is_some());
}

// ---- leg PFX6: a prompt-end tail that cannot fit keeps the lane's own ancestor tail ---------------------------------

/// The fix4 hardware run at 22:04:37: agent A's tail and agent B's turn-1 tail (its ancestor) pooled with small mids, two
/// active lanes, and the head `margin_mib` MiB above (or below) what B's turn-2 tail needs beyond its charges.
fn pfx6_pool(fwd: &TraceStub) -> (PrefixPool, u64, u64) {
    let mut pool = PrefixPool::new(ASKED, MIN_KEEP);
    let a_tail = pool.insert_id(&vec![42u32; TRACE_A_PROMPT], fwd.entry(TRACE_A_PROMPT, TRACE_TAIL, true)).unwrap();
    let b_tail = pool.insert_id(&vec![9u32; 304_356], fwd.entry(304_356, 273_800_704, true)).unwrap();
    for i in 0..12u32 {
        assert!(pool.insert(&vec![100 + i; 20_108], fwd.entry(20_108, 18_097_152, false)));
    }
    assert_eq!(pool.bytes(), 774_683_904);
    (pool, a_tail, b_tail)
}

fn pfx6_avail(margin: i64) -> u64 {
    let pos = 304_377u64;
    let charges = pos * 9 + 32 * mem::MIB + 2 * crate::copy_span::copy_index_bytes_per_lane() + pos * mem::HOST_COPY_BYTES_PER_TOKEN;
    (TRACE_LINE as i64 + charges as i64 + margin) as u64
}

#[test]
fn pfx6_refused_tail_keeps_its_ancestor_when_no_eviction_can_make_room() {
    let _l = mem::SNAP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // 25 MiB short before any eviction; the ancestor (273.8 MB) is the only state whose free returns memory, and it is
    // not enough for the 277.75 MB tail. c8d968c..fix5c recycled the ancestor first and then refused: B kept nothing.
    let mut fwd = TraceStub::new(pfx6_avail(-25 * mem::MIB as i64));
    let (mut pool, a_tail, b_tail) = pfx6_pool(&fwd);
    let ev0 = pool.evictions;

    let turn2 = vec![9u32; 304_377];
    assert!(take_snapshot(&mut fwd, &mut pool, 0, &turn2, &[], true, true, 2, &[]).unwrap().is_none());
    assert_eq!(fwd.refused.last().map(|r| r.0), Some("live-budget"));
    assert_eq!(pool.evictions, ev0, "nothing is spent on a tail that cannot fit");
    assert!(pool.snapshot(b_tail).is_some(), "B keeps its turn-1 tail");
    assert!(pool.snapshot(a_tail).is_some());
    let turn3 = vec![9u32; 304_403];
    assert_eq!(pool.lookup(&turn3).map(|x| x.1), Some(304_356), "B's turn 3 resumes from its turn-1 tail");
}

#[test]
fn pfx6_tail_that_fits_after_recycling_its_ancestor_is_admitted() {
    let _l = mem::SNAP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // 10 MiB to spare once the ancestor's free returns: the dry-run lets the usual path run and the tail is admitted.
    let mut fwd = TraceStub::new(pfx6_avail(10 * mem::MIB as i64));
    let (mut pool, a_tail, b_tail) = pfx6_pool(&fwd);

    let turn2 = vec![9u32; 304_377];
    assert!(take_snapshot(&mut fwd, &mut pool, 0, &turn2, &[], true, true, 2, &[]).unwrap().is_some(), "{:?}", fwd.refused);
    assert!(fwd.refused.is_empty(), "{:?}", fwd.refused);
    assert!(pool.snapshot(b_tail).is_none(), "the ancestor was recycled for its extension");
    assert!(pool.snapshot(a_tail).is_some(), "the other agent's tail survives");
    assert_eq!(pool.lookup(&vec![9u32; 304_403]).map(|x| x.1), Some(304_377));
}
