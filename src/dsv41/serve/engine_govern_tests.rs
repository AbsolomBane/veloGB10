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
}

impl ForwardStub {
    fn new(managed: bool, samples: Vec<Option<u64>>) -> Self {
        Self { managed, samples: samples.into(), restores: Vec::new(), truncates: Vec::new(), flushes: 0,
               layout: None, tail_allowance: None, captured: Vec::new(), memory: None }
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
    let mut fwd = ForwardStub::long_tp();
    let mut pool = PrefixPool::new(RECOVERED, MIN_KEEP);
    let prompt = vec![42; LONG];
    assert!(take_snapshot(&mut fwd, &mut pool, 0, &prompt, &[], true, true, 1).unwrap().is_some());
    assert_eq!(admit_cached(&mut fwd, &mut pool, prompt.clone()), LONG - 1);

    // Pressure was sampled during the hit. It is safe to evict the restored copy from the pool.
    fwd.samples.push_back(Some(AFTER_TURN_3));
    govern_with(&mut fwd, &mut pool, ASKED, || panic!("TP owns its allowance"));
    assert_eq!((pool.len(), pool.tail_evictions), (0, 1));

    // The last prefill call finished before the normal governor tick. A fresh reading can admit
    // a new prompt-end snapshot. Without the retry, prepare_insert refuses it under the stale cap.
    fwd.tail_allowance = Some(RECOVERED);
    assert!(take_snapshot(&mut fwd, &mut pool, 0, &prompt, &[], true, true, 1).unwrap().is_some());
    assert_eq!(admit_cached(&mut fwd, &mut pool, prompt.clone()), LONG - 1);

    // The same prompt with its tail still present is a duplicate, even with no room for a second copy.
    assert!(take_snapshot(&mut fwd, &mut pool, 0, &prompt, &[], true, true, 1).unwrap().is_none());
    assert_eq!(fwd.captured, [LONG, LONG]);
}

#[test]
fn content_only_long_turns_roll_the_tail_between_requests_with_room_for_one() {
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
        assert!(take_snapshot(&mut fwd, &mut pool, 0, &prompt, &[], true, true, 1).unwrap().is_some());
        assert_eq!(pool.positions(), [pos]);
        assert_eq!(pool.bytes(), fwd.state_bytes_for(pos, true).unwrap());
        assert!(pool.bytes() <= pool.budget());
    }
    assert_eq!(admit_cached(&mut fwd, &mut pool, prompt), 969_817);
    assert_eq!(fwd.captured, [LONG, 969_795, 969_818]);
}

#[test]
fn tight_tp_keeps_small_mids_and_leaves_room_for_the_prompt_tail() {
    let fwd = ForwardStub::long_tp();
    let mut pool = PrefixPool::new(1_050_000_000, MIN_KEEP);
    assert!(keep_mid_checkpoint(&fwd, &pool, 131_072, LONG));
    assert!(!keep_mid_checkpoint(&fwd, &pool, 524_288, LONG));
    pool.set_budget(AFTER_TURN_3);
    assert!(keep_mid_checkpoint(&fwd, &pool, 524_288, LONG), "keep a fallback if the tail itself cannot fit");
}

#[test]
fn tp2_does_not_copy_a_near_full_checkpoint_that_the_tail_would_prune() {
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
fn rollover_prefers_the_strict_ancestor_to_an_unrelated_tail() {
    let mut fwd = ForwardStub::long_tp();
    let mut pool = PrefixPool::new(RECOVERED, MIN_KEEP);
    let other = vec![73; 300_000];
    let mut prompt = vec![42; LONG];
    for tokens in [&other, &prompt] {
        assert!(take_snapshot(&mut fwd, &mut pool, 0, tokens, &[], true, true, 1).unwrap().is_some());
    }
    prompt.push(84);
    assert_eq!(admit_cached(&mut fwd, &mut pool, prompt.clone()), LONG);
    assert!(take_snapshot(&mut fwd, &mut pool, 0, &prompt, &[], true, true, 1).unwrap().is_some());
    assert_eq!(pool.positions(), [300_000, LONG + 1]);
    assert_eq!(pool.tail_evictions, 1);
    assert_eq!(fwd.flushes, 1, "the old tail must be freed before capture");
}

#[test]
fn tp2_970k_repeated_prompt_keeps_the_tail_after_the_hit() {
    let mut fwd = ForwardStub::long_tp_with_memory(false);
    let mut pool = PrefixPool::new(ASKED, MIN_KEEP);
    let prompt = vec![42; LONG];
    govern_with(&mut fwd, &mut pool, ASKED, || panic!("TP owns its allowance"));
    assert!(take_snapshot(&mut fwd, &mut pool, 0, &prompt, &[], true, true, 1).unwrap().is_some());
    assert_eq!(admit_cached(&mut fwd, &mut pool, prompt.clone()), LONG - 1);

    fwd.memory.as_mut().unwrap().empty_available = EMPTY_AFTER_DRIFT;
    govern_with(&mut fwd, &mut pool, ASKED, || panic!("TP owns its allowance"));
    assert_eq!(admit_cached(&mut fwd, &mut pool, prompt.clone()), LONG - 1);
    assert!(take_snapshot(&mut fwd, &mut pool, 0, &prompt, &[], true, true, 1).unwrap().is_none());
    assert_eq!(fwd.captured, [LONG]);
}

#[test]
fn tp2_970k_three_turn_chat_every_turn_cached() {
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
        assert!(take_snapshot(&mut fwd, &mut pool, 0, &prompt, &[], true, true, 1).unwrap().is_some());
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
    let mut fwd = ForwardStub::long_tp_with_memory(false);
    let mut pool = PrefixPool::new(ASKED, MIN_KEEP);
    let mut prompt = vec![42; LONG];
    fwd.memory.as_mut().unwrap().copy_samples.push_back(None);
    assert!(take_snapshot(&mut fwd, &mut pool, 0, &prompt, &[], true, true, 1).unwrap().is_none());
    assert!(take_snapshot(&mut fwd, &mut pool, 0, &prompt, &[], true, true, 1).unwrap().is_some());
    prompt.extend([50; 21]);

    // The projected budget permits replacement. The physically available bytes after the free and
    // trim still cannot pay for the copy, as during the 4.75 GB observation.
    let m = fwd.memory.as_mut().unwrap();
    m.empty_available = EMPTY_AFTER_DRIFT;
    m.copy_samples.extend([Some(m.available()), Some(5_620_000_000), Some(5_620_000_000)]);
    assert!(take_snapshot(&mut fwd, &mut pool, 0, &prompt, &[], true, true, 1).unwrap().is_none());
    assert_eq!(fwd.flushes, 1);
    assert_eq!(fwd.captured, [LONG]);
}
