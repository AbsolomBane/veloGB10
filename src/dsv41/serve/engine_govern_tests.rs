use super::*;
use super::super::forward::Snapshot;
use super::super::prefix::MIN_KEEP;
use crate::dsv41::{chat::special::{THINK_END_ID, THINK_START_ID}, config, tp::{mem, serve::tail_resume_ok, spec::TAP_ROWS}};
use crate::prefix_pool::{uma_pressure_deficit, UMA_PRESSURE_MARGIN_BYTES};

const PROMPT_LEN: usize = 18_240;
const ASKED: u64 = 6 << 30;
const ALLOWANCE: u64 = 1_508_061_184;
const FLOOR: u64 = 5_000_000_000;
const AVAIL: u64 = 8_000_000_000;

struct ForwardStub {
    managed: bool,
    samples: VecDeque<Option<u64>>,
    restores: Vec<usize>,
    truncates: Vec<usize>,
    flushes: usize,
}

impl ForwardStub {
    fn new(managed: bool, samples: Vec<Option<u64>>) -> Self {
        Self { managed, samples: samples.into(), restores: Vec::new(), truncates: Vec::new(), flushes: 0 }
    }
}

impl Forward for ForwardStub {
    fn name(&self) -> &'static str { "cpu-prefix-governor-stub" }
    fn vocab(&self) -> usize { 129_280 }
    fn lanes(&self) -> usize { 1 }
    fn max_seq_len(&self) -> usize { 524_288 }
    fn prefill(&mut self, _: usize, _: usize, _: &[u32]) -> anyhow::Result<RowOut> { unreachable!("admission only") }
    fn step(&mut self, _: &[StepRow]) -> anyhow::Result<Vec<RowOut>> { unreachable!("admission only") }
    fn snapshot(&mut self, _: usize, _: usize) -> anyhow::Result<Snapshot> {
        unreachable!("the test seeds specific snapshots")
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
    fn pool_allowance(&mut self, _: u64, _: u64) -> Option<u64> {
        self.samples.pop_front().flatten()
    }
    fn flush_frees(&mut self) -> anyhow::Result<()> {
        self.flushes += 1;
        Ok(())
    }
}

fn admit_cached(fwd: &mut dyn Forward, pool: &mut PrefixPool, prompt: Vec<u32>) -> usize {
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let job = Job {
        prompt, max_new: 64, min_tokens: 0, sampling: Sampling::default(), seed: 1, ignore_eos: false,
        starts_in_think: true, think_budget: None, schema: None, cancel: Arc::default(), tx, score: false,
        vl_types: Vec::new(), vl_images: Vec::new(), image_spans: Vec::new(),
    };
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
