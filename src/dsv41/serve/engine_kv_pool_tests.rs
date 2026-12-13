use super::*;
use crate::dsv41::serve::forward::Snapshot;

const MAX_SEQ: usize = 128;
const PROMPT: usize = 24;
const INITIAL: usize = PROMPT + crate::dsv41::gpu::dspark::WIDE_RPL;

#[derive(Debug, PartialEq, Eq)]
enum Event {
    Wait,
    Map(usize, usize),
    Prefill(u32),
    Score,
    Release(usize),
}

struct TestKv {
    capacity: usize,
    rows: Vec<usize>,
    pos: Vec<usize>,
    events: std::cell::RefCell<Vec<Event>>,
}

impl TestKv {
    fn new(capacity: usize) -> Self {
        Self::with_lanes(capacity, 2)
    }

    fn with_lanes(capacity: usize, lanes: usize) -> Self {
        Self { capacity, rows: vec![0; lanes], pos: vec![0; lanes], events: std::cell::RefCell::default() }
    }

    fn fits(&self, lane: usize, rows: usize) -> bool {
        self.rows.iter().sum::<usize>() + rows.saturating_sub(self.rows[lane]) <= self.capacity
    }
}

impl Forward for TestKv {
    fn vocab(&self) -> usize { 128 }
    fn lanes(&self) -> usize { self.rows.len() }
    fn max_seq_len(&self) -> usize { MAX_SEQ }
    fn name(&self) -> &'static str { "test-kv-pool" }
    fn rounds(&self) -> bool { true }
    fn kv_pool_enabled(&self) -> bool { true }

    fn kv_pool_admission(&self, lane: usize, rows: usize) -> KvPoolAdmission {
        if rows > self.capacity {
            KvPoolAdmission::Impossible
        } else if self.fits(lane, rows) {
            KvPoolAdmission::Ready
        } else {
            self.events.borrow_mut().push(Event::Wait);
            KvPoolAdmission::Wait
        }
    }

    fn kv_pool_ensure(&mut self, lane: usize, rows: usize) -> anyhow::Result<bool> {
        if !self.fits(lane, rows) { return Ok(false); }
        self.rows[lane] = self.rows[lane].max(rows);
        self.events.borrow_mut().push(Event::Map(lane, rows));
        Ok(true)
    }

    fn release(&mut self, lane: usize) {
        self.rows[lane] = 0;
        self.pos[lane] = 0;
        self.events.borrow_mut().push(Event::Release(lane));
    }

    fn prefill(&mut self, lane: usize, from: usize, tokens: &[u32]) -> anyhow::Result<RowOut> {
        assert_eq!(self.pos[lane], from);
        assert!(self.rows[lane] >= from + tokens.len());
        self.pos[lane] += tokens.len();
        self.events.borrow_mut().push(Event::Prefill(tokens[0]));
        Ok(RowOut::default())
    }

    fn score(&mut self, lane: usize, tokens: &[u32]) -> anyhow::Result<Vec<f32>> {
        assert!(self.rows[lane] >= tokens.len());
        self.events.borrow_mut().push(Event::Score);
        Ok(vec![0.0; tokens.len() - 1])
    }

    fn start(&mut self, _: usize, _: &Sampling, _: u64) -> anyhow::Result<u32> { Ok(42) }

    fn round(&mut self, lanes: &[usize]) -> anyhow::Result<Vec<Vec<u32>>> {
        for &li in lanes {
            assert!(self.rows[li] >= kv_round_extent(self.pos[li], MAX_SEQ));
            self.pos[li] += 1;
        }
        Ok(vec![vec![42]; lanes.len()])
    }

    fn lane_pos(&self, lane: usize) -> Option<usize> { Some(self.pos[lane]) }
    fn step(&mut self, _: &[StepRow]) -> anyhow::Result<Vec<RowOut>> { unreachable!() }
    fn snapshot(&mut self, _: usize, _: usize) -> anyhow::Result<Snapshot> { unreachable!() }
    fn restore(&mut self, _: usize, _: &Snapshot) -> anyhow::Result<()> { unreachable!() }
    fn truncate(&mut self, _: usize, _: usize) -> anyhow::Result<()> { unreachable!() }
}

fn job(token: u32) -> (Job, tokio::sync::mpsc::UnboundedReceiver<Out>) {
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    (Job {
        prompt: vec![token; PROMPT], max_new: 2, min_tokens: 0, sampling: Sampling::default(), seed: 0,
        ignore_eos: false, starts_in_think: false, think_budget: None, schema: None, cancel: Arc::default(),
        tx, score: false, vl_types: Vec::new(), vl_images: Vec::new(), image_spans: Vec::new(),
    }, rx)
}

fn run_jobs(fwd: &mut TestKv, jobs: Vec<Job>) {
    let (handle, parts) = channel();
    for j in jobs { assert!(handle.submit(j).is_ok()); }
    drop(handle);
    let cfg = EngineCfg::simple(fwd.lanes(), vec![1]);
    run(fwd, cfg, parts.rx, parts.waiting.clone(), parts.preparing);
    assert_eq!(parts.waiting.load(Ordering::SeqCst), 0);
    assert!(fwd.rows.iter().all(|&rows| rows == 0));
}

fn drain(rx: &mut tokio::sync::mpsc::UnboundedReceiver<Out>) -> Vec<Out> {
    std::iter::from_fn(|| rx.try_recv().ok()).collect()
}

#[test]
fn shared_kv_queues_a_fitting_prompt_until_a_running_lane_releases_its_extent() {
    let mut fwd = TestKv::new(INITIAL);
    let (first, mut first_out) = job(3);
    let (second, mut second_out) = job(4);
    run_jobs(&mut fwd, vec![first, second]);

    assert!(fwd.events.borrow().iter().any(|e| *e == Event::Wait));
    for out in [&mut first_out, &mut second_out] {
        let out = drain(out);
        assert!(matches!(out.first(), Some(Out::Admitted { cached: 0 })));
        assert!(matches!(out.last(), Some(Out::Done { completion_tokens: 2, .. })));
    }
    let events = fwd.events.borrow();
    let before = events.iter().position(|e| *e == Event::Prefill(3)).unwrap();
    let after = events.iter().position(|e| *e == Event::Prefill(4)).unwrap();
    assert!(events[before + 1..after].contains(&Event::Release(0)));
}

#[test]
fn shared_kv_with_eight_lanes_queues_the_eighth_admission_until_pages_are_free() {
    let mut fwd = TestKv::with_lanes(7 * INITIAL, 8);
    let (jobs, outputs): (Vec<_>, Vec<_>) = (3..11).map(job).unzip();
    run_jobs(&mut fwd, jobs);
    let events = fwd.events.borrow();
    let wait = events.iter().position(|event| *event == Event::Wait).expect("one request waits");
    let eighth = events.iter().position(|event| *event == Event::Prefill(10)).unwrap();
    assert!(events[..wait].contains(&Event::Map(6, INITIAL)));
    assert!(events[wait..eighth].iter().any(|event| matches!(event, Event::Release(_))));
    for mut output in outputs {
        assert!(matches!(drain(&mut output).last(), Some(Out::Done { completion_tokens: 2, .. })));
    }
}

#[test]
fn shared_kv_rejects_an_impossible_prompt_and_maps_scoring_before_work() {
    let mut fwd = TestKv::new(PROMPT);
    let (impossible, mut impossible_out) = job(3);
    let (mut score, mut score_out) = job(4);
    score.score = true;
    score.max_new = 0;
    run_jobs(&mut fwd, vec![impossible, score]);

    assert!(matches!(impossible_out.try_recv(), Ok(Out::Failed(_))));
    assert!(drain(&mut score_out).iter().any(|e| matches!(e, Out::Scores(lp) if lp.len() == PROMPT - 1)));
    let events = fwd.events.borrow();
    let score = events.iter().position(|e| *e == Event::Score).unwrap();
    assert_eq!(events[score - 1], Event::Map(0, PROMPT));
}

fn rounds(fwd: &mut TestKv) -> (Vec<Option<Lane>>, tokio::sync::mpsc::UnboundedReceiver<Out>) {
    let cfg = EngineCfg::simple(2, vec![1]);
    let (a, _a_out) = job(3);
    let (b, b_out) = job(4);
    let mut lanes = vec![Some(admit(fwd, None, &cfg, 0, a).unwrap_or_else(|_| panic!("admit a"))),
                         Some(admit(fwd, None, &cfg, 1, b).unwrap_or_else(|_| panic!("admit b")))];
    for (li, lane) in lanes.iter_mut().enumerate() {
        let lane = lane.as_mut().unwrap();
        lane.pf_next = PROMPT;
        fwd.pos[li] = PROMPT + 1;
        fwd.rows[li] = INITIAL;
    }
    (lanes, b_out)
}

#[test]
fn shared_kv_keeps_blocked_decode_alive_when_another_lane_can_progress() {
    let mut fwd = TestKv::new(2 * INITIAL + 1);
    let (mut lanes, mut out) = rounds(&mut fwd);
    let mut dec = vec![(0, 0), (1, 0)];
    assert!(prepare_kv_round(&mut fwd, &mut lanes, &mut dec, MAX_SEQ));
    assert_eq!(dec, [(0, 0)]);
    assert!(lanes.iter().all(Option::is_some));
    assert_eq!(fwd.rows, [INITIAL + 1, INITIAL]);
    assert!(!drain(&mut out).iter().any(|e| matches!(e, Out::Done { .. })));
}

#[test]
fn shared_kv_breaks_a_decode_capacity_deadlock_with_one_explicit_length_finish() {
    let mut fwd = TestKv::new(2 * INITIAL);
    let (mut lanes, mut out) = rounds(&mut fwd);
    let mut dec = vec![(0, 0), (1, 0)];
    assert!(prepare_kv_round(&mut fwd, &mut lanes, &mut dec, MAX_SEQ));
    assert!(dec.is_empty());
    assert!(lanes[0].is_some() && lanes[1].is_none());
    assert_eq!(fwd.rows, [INITIAL, 0]);
    assert!(drain(&mut out).iter().any(|e| matches!(e, Out::Done { finish: Finish::Length, .. })));

    let mut dec = vec![(0, 0)];
    assert!(!prepare_kv_round(&mut fwd, &mut lanes, &mut dec, MAX_SEQ));
    assert_eq!(dec, [(0, 0)]);
    assert_eq!(fwd.rows, [INITIAL + 1, 0]);
}
