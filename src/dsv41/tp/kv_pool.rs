//! Stable virtual addresses for DS4.1's three position planes per KV source.
//! Window, frontier and latent buffers are ordinary, eagerly allocated device buffers.

use anyhow::{ensure, Context, Result};
use cudarc::driver::{sys, CudaDevice};
use std::sync::{atomic::Ordering::Relaxed, Arc};

use crate::dsv41::{config::Dsv41Config, fwd::dev::Buf};
use crate::kv_vmm::{self, KvVmm, Mode, PAGE};

const STRIDES: [usize; 3] = [288, 64, 4];

pub(crate) fn requested(world: usize) -> bool {
    world >= 2 && kv_vmm::requested_mode() == Some(Mode::Lazy)
}

pub(crate) fn configured_bytes(world: usize, cfg: &Dsv41Config) -> Result<Option<usize>> {
    if !requested(world) {
        return Ok(None);
    }
    let mut bytes = kv_vmm::pool_bytes_from_opts().context("DS4.1 TP --kv-pool lazy requires --kv-pool-gb")?;
    if let Some(value) = crate::opts::lookup("dsv41-kv-pool-tokens").and_then(crate::opts::get).filter(|v| v != "unset") {
        let rows: usize = value.parse().context("--dsv41-kv-pool-tokens must be a positive token count")?;
        ensure!(rows > 0 && rows <= cfg.max_pos, "--dsv41-kv-pool-tokens must be within 1..={}", cfg.max_pos);
        bytes = bytes.min(pages_for_tokens(cfg, rows) * PAGE);
    }
    Ok(Some(bytes))
}

fn plane_bytes(rows: usize, ratio: usize, stride: usize) -> usize {
    ((rows / ratio + 2) * stride).max(256)
}

pub(crate) fn position_bytes(cfg: &Dsv41Config, rows: usize) -> u64 {
    cfg.kv_sources.iter().map(|&s| {
        let ratio = cfg.ratio(s).max(1) as usize;
        STRIDES.iter().map(|&stride| plane_bytes(rows, ratio, stride) as u64).sum::<u64>()
    }).sum()
}

pub(crate) fn pages_for_tokens(cfg: &Dsv41Config, rows: usize) -> usize {
    if rows == 0 { return 0; }
    cfg.kv_sources.iter().map(|&s| {
        let ratio = cfg.ratio(s).max(1) as usize;
        STRIDES.iter().map(|&stride| plane_bytes(rows, ratio, stride).div_ceil(PAGE)).sum::<usize>()
    }).sum()
}

struct Plane {
    base: u64,
    ratio: usize,
    stride: usize,
    mapped_pages: usize,
}

impl Plane {
    fn pages(&self, rows: usize) -> usize {
        plane_bytes(rows, self.ratio, self.stride).div_ceil(PAGE)
    }

    /// Largest token end that can be used without mapping another page of this plane.
    fn covered_rows(&self) -> usize {
        let groups = self.mapped_pages * PAGE / self.stride;
        groups.saturating_sub(1).saturating_mul(self.ratio).saturating_sub(1)
    }
}

struct Lane {
    planes: Vec<Plane>,
    covered_rows: usize,
}

impl Lane {
    fn pages_needed(&self, rows: usize) -> usize {
        if rows <= self.covered_rows { return 0; }
        self.planes.iter().map(|p| p.pages(rows).saturating_sub(p.mapped_pages)).sum()
    }
}

pub(super) struct Pool {
    vmm: KvVmm,
    dev: Arc<CudaDevice>,
    lanes: Vec<Lane>,
    max_seq: usize,
}

impl Pool {
    pub(super) fn new(dev: &Arc<CudaDevice>, cfg: &Dsv41Config, max_seq: usize, lanes: usize,
                      bytes: usize) -> Result<Self> {
        ensure!(!cfg.kv_sources.is_empty(), "DS4.1 KV pool requires at least one KV source");
        let pool_bytes = bytes.div_ceil(PAGE) * PAGE;
        super::mem::pool_kv_boot_guard(pool_bytes as u64)?;
        dev.bind_to_thread()?;
        let mut vmm = KvVmm::new(Mode::Lazy, dev.ordinal(), Some(bytes))?;
        let mut layout = Vec::with_capacity(lanes);
        for _ in 0..lanes {
            let mut planes = Vec::with_capacity(cfg.kv_sources.len() * STRIDES.len());
            for &s in &cfg.kv_sources {
                let ratio = cfg.ratio(s).max(1) as usize;
                for stride in STRIDES {
                    let base = vmm.reserve(plane_bytes(max_seq, ratio, stride), true)?;
                    planes.push(Plane { base, ratio, stride, mapped_pages: 0 });
                }
            }
            layout.push(Lane { planes, covered_rows: 0 });
        }
        vmm.seal();
        kv_vmm::POOL_BYTES.store(vmm.pool_bytes() as u64, Relaxed);
        kv_vmm::MAPPED_BYTES.store(0, Relaxed);
        kv_vmm::RESERVED_BYTES.store(vmm.reserved_bytes() as u64, Relaxed);
        kv_vmm::note_engaged(Mode::Lazy);
        Ok(Self { vmm, dev: Arc::clone(dev), lanes: layout, max_seq })
    }

    pub(super) fn planes(&self, lane: usize, source: usize) -> [Buf; 3] {
        std::array::from_fn(|i| {
            let p = &self.lanes[lane].planes[source * STRIDES.len() + i];
            Buf::pool_view(p.base, plane_bytes(self.max_seq, p.ratio, p.stride))
        })
    }

    pub(super) fn pages_needed(&self, lane: usize, rows: usize) -> Result<usize> {
        let lane = self.lanes.get(lane).context("invalid KV pool lane")?;
        ensure!(rows <= self.max_seq, "KV pool extent {rows} exceeds context {}", self.max_seq);
        Ok(lane.pages_needed(rows))
    }

    pub(super) fn map(&mut self, li: usize, rows: usize) -> Result<()> {
        let needed = self.pages_needed(li, rows)?;
        if needed == 0 { return Ok(()); }
        let free = self.free_pages();
        ensure!(needed <= free, "DS4.1 KV pool needs {needed} pages but only {free} are free");
        self.dev.bind_to_thread()?;
        let lane = &mut self.lanes[li];

        for (i, p) in lane.planes.iter().enumerate() {
            let end = p.pages(rows);
            if end <= p.mapped_pages { continue; }
            let at = p.base + (p.mapped_pages * PAGE) as u64;
            if let Err(e) = self.vmm.ensure(at, (end - p.mapped_pages) * PAGE) {
                // A failed access or zero call can leave a newly mapped page behind.
                // Revert every attempted span, retaining any previously committed rows.
                for prior in &lane.planes[..=i] {
                    let n = prior.pages(rows).saturating_sub(prior.mapped_pages);
                    let at = prior.base + (prior.mapped_pages * PAGE) as u64;
                    self.vmm.drop_range(at, n * PAGE).with_context(|| format!("KV map failed: {e:#}; rollback failed"))?;
                }
                return Err(e);
            }
        }
        for p in &mut lane.planes { p.mapped_pages = p.mapped_pages.max(p.pages(rows)); }
        lane.covered_rows = lane.planes.iter().map(Plane::covered_rows).min().unwrap_or(self.max_seq).min(self.max_seq);
        Ok(())
    }

    pub(super) fn unmap(&mut self, li: usize) -> Result<()> {
        let lane = self.lanes.get_mut(li).context("invalid KV pool lane")?;
        if lane.covered_rows == 0 { return Ok(()); }
        sync(&self.dev)?;
        for p in &mut lane.planes {
            self.vmm.drop_range(p.base, p.mapped_pages * PAGE)?;
            p.mapped_pages = 0;
        }
        lane.covered_rows = 0;
        Ok(())
    }

    pub(super) fn free_pages(&self) -> usize { self.vmm.free_pages() }
    pub(super) fn mapped_rows(&self, li: usize) -> Option<usize> { self.lanes.get(li).map(|l| l.covered_rows) }
    pub(super) fn bytes(&self) -> (u64, u64, u64) {
        (self.vmm.pool_bytes() as u64, self.vmm.mapped_bytes() as u64, self.vmm.reserved_bytes() as u64)
    }
}

fn sync(dev: &CudaDevice) -> Result<()> {
    dev.bind_to_thread()?;
    let r = unsafe { sys::cuCtxSynchronize() };
    ensure!(r == sys::CUresult::CUDA_SUCCESS, "DS4.1 KV pool device sync failed: {r:?}");
    Ok(())
}

impl Drop for Pool {
    fn drop(&mut self) { let _ = sync(&self.dev); }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> Dsv41Config {
        let json = crate::dsv41::config::test_config_json();
        Dsv41Config::from_value(&json, None).unwrap()
    }

    #[test]
    fn one_decimal_gb_covers_a_full_context_with_page_rounding() {
        let cfg = cfg();
        assert_eq!(position_bytes(&cfg, 1_048_576), 933_235_488);
        let pages = pages_for_tokens(&cfg, 1_048_576);
        assert_eq!(pages * PAGE, 958_398_464);
        assert!(pages <= 1_000_000_000usize.div_ceil(PAGE));
        assert_eq!(pages_for_tokens(&cfg, 0), 0);
    }

    #[test]
    fn smaller_token_presets_reserve_proportionately_fewer_physical_pages() {
        let cfg = cfg();
        assert_eq!(pages_for_tokens(&cfg, 700_000), 304);
        assert_eq!(pages_for_tokens(&cfg, 800_000), 344);
        assert_eq!(pages_for_tokens(&cfg, 900_000), 385);
        assert_eq!(pages_for_tokens(&cfg, 969_774), 415);
        let mixed: usize = [200_000, 200_000, 200_000, 370_000].into_iter()
            .map(|rows| pages_for_tokens(&cfg, rows + 56))
            .sum();
        assert_eq!(mixed, 442);
        assert!(mixed <= pages_for_tokens(&cfg, 1_048_576));
    }

    #[test]
    fn tp3_page_accounting_agrees_for_eight_lanes_and_uneven_query_heads() {
        let cfg = cfg();
        let mk_lane = || Lane {
            planes: cfg.kv_sources.iter().flat_map(|&src| STRIDES.map(|stride| Plane {
                base: 0, stride, ratio: cfg.ratio(src).max(1) as usize, mapped_pages: 0,
            })).collect(),
            covered_rows: 0,
        };
        let mut ranks: [Vec<Lane>; 3] = std::array::from_fn(|_| (0..8).map(|_| mk_lane()).collect());
        let pool = pages_for_tokens(&cfg, 1_048_576);
        let mut free = [pool; 3];
        for (lane, end) in [200_056, 120_045, 160_327, 206_196].into_iter().enumerate() {
            for (rank, lanes) in ranks.iter_mut().enumerate() {
                let need = lanes[lane].pages_needed(end);
                assert_eq!(need, pages_for_tokens(&cfg, end));
                assert!(need <= free[rank]);
                free[rank] -= need;
                for p in &mut lanes[lane].planes { p.mapped_pages = p.pages(end); }
                lanes[lane].covered_rows = lanes[lane].planes.iter().map(Plane::covered_rows).min().unwrap();
                assert_eq!(lanes[lane].pages_needed(end), 0);
            }
            assert_eq!(free, [free[0]; 3]);
        }
        let fifth = ranks[0][4].pages_needed(300_056);
        assert!(fifth > free[0] && fifth <= pool);
        for (rank, lanes) in ranks.iter_mut().enumerate() {
            for lane in lanes {
                free[rank] += lane.planes.iter().map(|p| p.mapped_pages).sum::<usize>();
                *lane = mk_lane();
            }
        }
        assert_eq!(free, [pool; 3]);
        assert!(ranks.iter().all(|lanes| lanes[7].pages_needed(1_048_576) == pool));
    }

    #[test]
    fn mapped_extent_is_exact_across_group_and_page_boundaries() {
        for (ratio, stride) in [(1, 288), (2, 64), (2, 4)] {
            for mapped_pages in 1..=4 {
                let plane = Plane { base: 0, stride, ratio, mapped_pages };
                let end = plane.covered_rows();
                assert_eq!(plane.pages(end), mapped_pages);
                assert_eq!(plane.pages(end + 1), mapped_pages + 1);
            }
        }
    }
}
