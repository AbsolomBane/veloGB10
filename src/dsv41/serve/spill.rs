//! KV spill, phase 1: the head's index of the states that live on NVMe (`--dsv41-kv-spill-dir`).
//!
//! Only rank 0 keeps this index; the nodes just execute the spill/restore ops. The index holds exactly what
//! the RAM tier holds for a state minus the device buffer: the tokens, the image spans, the attention rule,
//! the position, `min_suffix` and the tail flag — so the **same** hit policy (`prefix::hit_cap`,
//! `prefix::tail_resume_parts`, `prefix::spans_covering`) decides what a disk state covers. The two tiers can
//! never disagree about a hit.
//!
//! The index is bounded by the disk quota (10 GB per rank by default): at ~895 B/token on disk, the token
//! vectors of a full quota cost ~45 MB of head RAM.

use crate::dsv41::vision::preproc::ImageSpanKey;

use super::prefix::{attn_rule, hit_cap, spans_covering, tail_resume_parts, BLOCK};

/// One state on disk.
#[derive(Clone, Debug)]
pub struct SpillEntry {
    pub key: u64,
    /// the tokens the state covers (`tokens.len() == pos`)
    pub tokens: Vec<u32>,
    pub spans: Vec<ImageSpanKey>,
    pub rule: u8,
    pub pos: usize,
    pub min_suffix: usize,
    pub tail: bool,
    /// this rank's share of the state (the quota is per rank)
    pub bytes: u64,
    pub created: u64,
    pub used: u64,
}

/// The disk tier: states under a byte quota, LRU.
pub struct SpillTier {
    entries: Vec<SpillEntry>,
    bytes: u64,
    quota: u64,
    clock: u64,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
}

impl SpillTier {
    pub fn new(quota: u64) -> SpillTier {
        SpillTier { entries: Vec::new(), bytes: 0, quota, clock: 0, hits: 0, misses: 0, evictions: 0 }
    }

    pub fn bytes(&self) -> u64 { self.bytes }
    pub fn quota(&self) -> u64 { self.quota }
    pub fn len(&self) -> usize { self.entries.len() }
    pub fn is_empty(&self) -> bool { self.entries.is_empty() }
    pub fn get(&self, key: u64) -> Option<&SpillEntry> { self.entries.iter().find(|e| e.key == key) }

    /// The best disk state for `prompt`: `(key, resume position)`, without counting or touching the LRU (the pool
    /// counts the request's hit and touches the winner). Mirrors `PrefixPool::lookup_skip_vl` exactly (same cap,
    /// same `min_suffix` floor, same tail rule, same image-span rule, same attention rule).
    pub fn lookup_raw(&self, prompt: &[u32], spans: &[ImageSpanKey], skip: &[u64], keep: usize) -> Option<(u64, usize)> {
        let cap = hit_cap(prompt.len(), keep);
        let rule = attn_rule();
        let mut best: Option<(u64, usize)> = None;
        for e in self.entries.iter() {
            if skip.contains(&e.key) || e.rule != rule || e.tokens.len() < e.pos { continue; }
            let own_cap = prompt.len().saturating_sub(e.min_suffix.max(keep));
            let at = if e.pos >= BLOCK && e.pos <= cap && e.pos <= own_cap
                && e.tokens[..e.pos] == prompt[..e.pos]
                && spans_covering(&e.spans, e.pos) == spans_covering(spans, e.pos)
            {
                Some(e.pos)
            } else {
                tail_resume_parts(e.pos, e.tail, &e.tokens, &e.spans, prompt, spans)
            };
            let Some(at) = at else { continue };
            if best.map_or(false, |(_, b)| at <= b) { continue; }
            best = Some((e.key, at));
        }
        best
    }

    /// The best disk state for `prompt`: `(key, resume position)`. Counts a hit or a miss and touches the winner.
    pub fn lookup(&mut self, prompt: &[u32], spans: &[ImageSpanKey], skip: &[u64], keep: usize) -> Option<(u64, usize)> {
        match self.lookup_raw(prompt, spans, skip, keep) {
            Some((k, pos)) => { self.clock += 1; self.hits += 1; self.touch(k); Some((k, pos)) }
            None => { self.misses += 1; None }
        }
    }

    /// Insert a state and return the keys whose files must be deleted (the LRU victims over the quota, and
    /// the key itself when the state cannot fit the quota at all).
    pub fn insert(&mut self, e: SpillEntry) -> Vec<u64> {
        if e.bytes > self.quota { return vec![e.key]; }
        let mut out = Vec::new();
        if let Some(i) = self.entries.iter().position(|x| x.key == e.key) {
            self.bytes -= self.entries[i].bytes;
            self.entries.remove(i);
        }
        self.clock += 1;
        let mut e = e;
        e.created = self.clock;
        e.used = self.clock;
        self.bytes += e.bytes;
        self.entries.push(e);
        while self.bytes > self.quota {
            let Some((i, _)) = self.entries.iter().enumerate().min_by_key(|(_, x)| x.used) else { break };
            let old = self.entries.remove(i);
            self.bytes -= old.bytes;
            self.evictions += 1;
            out.push(old.key);
        }
        out
    }

    pub fn remove(&mut self, key: u64) -> bool {
        match self.entries.iter().position(|e| e.key == key) {
            Some(i) => { self.bytes -= self.entries[i].bytes; self.entries.remove(i); true }
            None => false,
        }
    }

    /// Refresh a state's LRU clock (a disk hit).
    pub fn touch(&mut self, key: u64) {
        self.clock += 1;
        if let Some(e) = self.entries.iter_mut().find(|e| e.key == key) { e.used = self.clock; }
    }

    /// Drop everything (a restart that could not rebuild the index).
    pub fn clear(&mut self) -> Vec<u64> {
        let keys = self.entries.iter().map(|e| e.key).collect();
        self.entries.clear();
        self.bytes = 0;
        keys
    }

    pub fn keys(&self) -> Vec<u64> { self.entries.iter().map(|e| e.key).collect() }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsv41::serve::prefix::{MIN_KEEP, TAIL_BACK};

    fn toks(n: usize) -> Vec<u32> { (0..n as u32).map(|i| i * 7 % 1000).collect() }

    fn entry(key: u64, tokens: Vec<u32>, pos: usize, tail: bool, bytes: u64) -> SpillEntry {
        SpillEntry { key, tokens, spans: Vec::new(), rule: 0, pos, min_suffix: 0, tail, bytes, created: 0, used: 0 }
    }

    #[test]
    fn dsv41_kvspill_disk_lookup_matches_the_ram_policy() {
        let mut t = SpillTier::new(1 << 30);
        let p = toks(3000);
        t.insert(entry(1, p[..512].to_vec(), 512, false, 100));
        t.insert(entry(2, p[..1024].to_vec(), 1024, false, 100));
        // a prompt sharing 700 tokens then diverging: the 512 state
        let mut q = p[..700].to_vec();
        q.extend((0..600u32).map(|i| 5000 + i));
        assert_eq!(t.lookup(&q, &[], &[], MIN_KEEP).map(|x| x.1), Some(512));
        // the whole conversation: the 1024 state, capped at L - 134
        assert_eq!(t.lookup(&p[..1200], &[], &[], MIN_KEEP).map(|x| x.1), Some(1024));
        assert_eq!(t.lookup(&p[..1100], &[], &[], MIN_KEEP).map(|x| x.1), Some(512));
        assert_eq!(t.lookup(&(0..900u32).map(|i| 9000 + i).collect::<Vec<_>>(), &[], &[], MIN_KEEP), None);
        assert_eq!((t.hits, t.misses), (3, 1));
    }

    #[test]
    fn dsv41_kvspill_a_disk_tail_state_resumes_a_near_identical_prompt() {
        let mut t = SpillTier::new(1 << 30);
        let p = toks(2000);
        t.insert(entry(7, p[..1000].to_vec(), 1000, true, 100));
        assert_eq!(t.lookup(&p[..1000], &[], &[], MIN_KEEP).map(|x| x.1), Some(999));
        let mut ed = p[..996].to_vec();
        ed.extend_from_slice(&[1, 2, 3, 4]);
        assert_eq!(t.lookup(&ed, &[], &[], MIN_KEEP).map(|x| x.1), Some(996));
        let mut ed7 = p[..993].to_vec();
        ed7.extend_from_slice(&[9; 7]);
        assert_eq!(t.lookup(&ed7, &[], &[], MIN_KEEP), None, "beyond TAIL_BACK = {TAIL_BACK}");
    }

    #[test]
    fn dsv41_kvspill_the_quota_evicts_the_least_recently_used_and_stays_under_the_limit() {
        let mut t = SpillTier::new(1000);
        assert!(t.insert(entry(1, toks(300), 256, false, 400)).is_empty());
        assert!(t.insert(entry(2, toks(300), 512, false, 400)).is_empty());
        assert_eq!(t.bytes(), 800);
        // touch 1 so 2 is the LRU
        t.touch(1);
        let gone = t.insert(entry(3, toks(300), 768, false, 400));
        assert_eq!(gone, vec![2]);
        assert_eq!(t.bytes(), 800);
        assert!(t.bytes() <= t.quota());
        assert!(t.get(1).is_some() && t.get(3).is_some() && t.get(2).is_none());
        assert_eq!(t.evictions, 1);
    }

    #[test]
    fn dsv41_kvspill_a_state_larger_than_the_quota_is_refused() {
        let mut t = SpillTier::new(1000);
        assert_eq!(t.insert(entry(9, toks(300), 256, false, 1001)), vec![9]);
        assert_eq!(t.len(), 0);
        assert_eq!(t.bytes(), 0);
    }

    #[test]
    fn dsv41_kvspill_a_state_from_another_attention_rule_is_a_miss() {
        let mut t = SpillTier::new(1 << 30);
        let p = toks(2000);
        let mut e = entry(1, p[..512].to_vec(), 512, false, 100);
        e.rule = 1 - attn_rule();
        t.insert(e);
        assert_eq!(t.lookup(&p[..700], &[], &[], MIN_KEEP), None);
    }

    #[test]
    fn dsv41_kvspill_a_skipped_key_is_not_offered_again() {
        let mut t = SpillTier::new(1 << 30);
        let p = toks(2000);
        t.insert(entry(1, p[..512].to_vec(), 512, false, 100));
        assert_eq!(t.lookup(&p[..700], &[], &[1], MIN_KEEP), None);
    }
}
