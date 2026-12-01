use super::prefix::Snap;
use super::{GpuModel, Lane};
use crate::inkling2::mtp::serve::SpecSnap;
use crate::kv_spill::{self, CAPTURE_CHUNK_BYTES, HEADER_LEN, MAX_PAYLOAD_BYTES};
use anyhow::{ensure, Result};
use cudarc::driver::sys;

const MAGIC: &[u8; 8] = b"INK2KSP1";
const VERSION: u32 = 1;
const MANIFEST_BYTES: usize = 8 + 4 + 32 + 8 + 4;
const IMAGE_BYTES: usize = 24;
pub(super) type Image = (usize, usize, u64);
pub(super) type Snapshot = (Snap, Option<SpecSnap>);

/// One raw device span. Unused rows in a partially filled drafter ring are serialized as zeros.
pub(in crate::inkling2) struct Region {
    addr: u64,
    bytes: usize,
    initialized: usize,
}

impl Region {
    pub(in crate::inkling2) fn whole(addr: u64, bytes: usize) -> Self {
        Self { addr, bytes, initialized: bytes }
    }

    pub(in crate::inkling2) fn ring(addr: u64, bytes: usize, depth: usize, row_bytes: usize) -> Self {
        Self { addr, bytes, initialized: bytes.min(depth * row_bytes) }
    }
}

pub(super) struct Codec {
    pub(super) fingerprint: [u8; 32],
    ctx: usize,
    row_bytes: Vec<usize>,
    snapshot_bytes: Vec<usize>,
}

pub(super) struct Manifest {
    pub(super) depth: usize,
    images: usize,
    data_start: usize,
}

impl Codec {
    pub(super) fn new(fingerprint: [u8; 32], ctx: usize, row_bytes: Vec<usize>, snapshot_bytes: Vec<usize>) -> Self {
        Self { fingerprint, ctx, row_bytes, snapshot_bytes }
    }

    fn snapshot_size(&self) -> usize {
        self.snapshot_bytes.iter().sum()
    }

    pub(super) fn file_size(&self, depth: usize, images: usize) -> Result<usize> {
        ensure!(depth > 0 && depth < self.ctx.saturating_sub(1), "Inkling spill prefix has no room for a strict extension");
        ensure!(images <= depth && u32::try_from(images).is_ok(), "Inkling spill image count is out of range");
        let bytes = (4 + self.row_bytes.iter().sum::<usize>()).checked_mul(depth)
            .and_then(|n| n.checked_add(self.snapshot_size()))
            .and_then(|n| n.checked_add(MANIFEST_BYTES))
            .and_then(|n| images.checked_mul(IMAGE_BYTES).and_then(|i| n.checked_add(i)))
            .ok_or_else(|| anyhow::anyhow!("Inkling spill size overflow"))?;
        ensure!(bytes as u64 <= MAX_PAYLOAD_BYTES, "Inkling spill payload exceeds the 16 GiB reader limit");
        Ok(HEADER_LEN as usize + bytes)
    }

    pub(super) fn manifest(&self, header: &[u8], file_bytes: u64) -> Result<Manifest> {
        ensure!(header.len() >= MANIFEST_BYTES, "short Inkling spill manifest");
        ensure!(&header[..8] == MAGIC && header[8..12] == VERSION.to_le_bytes(), "Inkling spill format mismatch");
        ensure!(header[12..44] == self.fingerprint, "Inkling spill model, geometry or flags mismatch");
        let depth = usize::try_from(word(&header[44..52]))?;
        let images = u32::from_le_bytes(header[52..56].try_into().unwrap()) as usize;
        ensure!(self.file_size(depth, images)? as u64 == file_bytes, "Inkling spill file length mismatch");
        Ok(Manifest { depth, images, data_start: MANIFEST_BYTES + 4 * depth + IMAGE_BYTES * images })
    }

    fn boot_record(&self, path: &std::path::Path, len: u64) -> Option<kv_spill::Snap> {
        use std::io::Read;
        let mut file = std::fs::File::open(path).ok()?;
        let outer = kv_spill::read_envelope(&mut file, len).ok()?;
        let mut header = [0; MANIFEST_BYTES];
        file.read_exact(&mut header).ok()?;
        let manifest = self.manifest(&header, len).ok()?;
        if outer.tokens != manifest.depth as u64 { return None; }
        Some(kv_spill::Snap { tokens: outer.tokens, bytes: len, ..Default::default() })
    }

    fn key(&self, tokens: &[u32], images: &[Image]) -> u64 {
        use sha2::{Digest, Sha256};
        let mut digest = Sha256::new();
        digest.update(self.fingerprint);
        digest.update((tokens.len() as u64).to_le_bytes());
        digest.update(kv_spill::conv_key(tokens).to_le_bytes());
        for &(start, rows, hash) in images {
            digest.update((start as u64).to_le_bytes());
            digest.update((rows as u64).to_le_bytes());
            digest.update(hash.to_le_bytes());
        }
        word(&digest.finalize()[..8])
    }

    fn start_file(&self, tokens: &[u32], images: &[Image]) -> Result<Vec<u8>> {
        let bytes = self.file_size(tokens.len(), images.len())?;
        let mut data = Vec::new();
        data.try_reserve_exact(bytes)?;
        data.resize(HEADER_LEN as usize, 0);
        data.extend_from_slice(MAGIC);
        data.extend_from_slice(&VERSION.to_le_bytes());
        data.extend_from_slice(&self.fingerprint);
        data.extend_from_slice(&(tokens.len() as u64).to_le_bytes());
        data.extend_from_slice(&(images.len() as u32).to_le_bytes());
        for &t in tokens { data.extend_from_slice(&t.to_le_bytes()); }
        for &(start, rows, hash) in images {
            data.extend_from_slice(&(start as u64).to_le_bytes());
            data.extend_from_slice(&(rows as u64).to_le_bytes());
            data.extend_from_slice(&hash.to_le_bytes());
        }
        Ok(data)
    }

    pub(super) fn check(&self, payload: &[u8], outer_depth: u64, prompt: &[u32], images: &[Image]) -> Result<usize> {
        let m = self.manifest(payload, HEADER_LEN + payload.len() as u64)?;
        ensure!(outer_depth == m.depth as u64 && m.depth < prompt.len(), "Inkling spill needs a strict prefix");
        let ids = &payload[MANIFEST_BYTES..MANIFEST_BYTES + 4 * m.depth];
        ensure!(ids.chunks_exact(4).zip(prompt).all(|(bytes, id)| bytes == id.to_le_bytes()),
            "Inkling spill token identity mismatch");
        let img = &payload[MANIFEST_BYTES + 4 * m.depth..m.data_start];
        ensure!(m.images == images.len() && img.chunks_exact(IMAGE_BYTES).zip(images).all(|(bytes, &(start, rows, hash))|
            rows > 0 && start.checked_add(rows).is_some_and(|end| end <= m.depth)
                && word(&bytes[..8]) == start as u64 && word(&bytes[8..16]) == rows as u64 && word(&bytes[16..]) == hash),
            "Inkling spill image identity mismatch");
        Ok(m.depth)
    }

    fn regions(&self, lane: &Lane, snap: &Snap, spec: Option<&SpecSnap>, depth: usize) -> Result<Vec<Region>> {
        ensure!(lane.max_ctx == self.ctx && !lane.kv_fp8, "Inkling spill lane geometry mismatch");
        ensure!(lane.kc.iter().zip(&lane.cap).all(|(plane, cap)|
            !matches!(plane, super::KvPlane::Device(_)) || (*cap >= super::prefix::WIN && cap.is_power_of_two())),
            "Inkling spill has an incompatible sliding capacity");
        let mut regions = Vec::new();
        let mut planes = lane.pooled_planes();
        for &row in &self.row_bytes {
            let plane = planes.next().ok_or_else(|| anyhow::anyhow!("missing Inkling spill target plane"))?;
            ensure!(plane.row_bytes == row, "Inkling spill target row width mismatch");
            regions.push(Region::whole(plane.addr, depth * row));
        }
        ensure!(planes.next().is_none(), "extra Inkling spill target plane");
        let target_planes = regions.len();
        snap.spill_regions(&mut regions);
        if let Some(spec) = spec { spec.spill_regions(depth, &mut regions)?; }
        ensure!(regions[target_planes..].iter().map(|r| r.bytes).eq(self.snapshot_bytes.iter().copied()),
            "Inkling spill snapshot geometry mismatch");
        Ok(regions)
    }

    /// The caller owns an idle lane and has checked that its prefix rows are still mapped.
    fn capture(&self, g: &GpuModel, lane: &Lane, entry: &super::prefix::Entry, floor: u64)
                -> Result<Option<Vec<u8>>> {
        let plan = self.regions(lane, &entry.snap, entry.mtp.as_ref(), entry.toks.len())
            .and_then(|regions| Ok((self.start_file(&entry.toks, &entry.img)?, regions)));
        let (mut out, regions) = match plan {
            Ok(plan) => plan,
            Err(e) => {
                crate::rprintln!("Inkling KV spill: capture skipped before D2H: {e:#}");
                return Ok(None);
            }
        };
        synchronize(g)?;
        for region in regions {
            let start = out.len();
            for off in (0..region.bytes).step_by(CAPTURE_CHUNK_BYTES) {
                let take = (region.bytes - off).min(CAPTURE_CHUNK_BYTES);
                let available = crate::memwatch::mem_available_bytes().unwrap_or(0);
                if (take as u64) > kv_spill::host_capture_budget(available, floor) {
                    return Ok(None);
                }
                out.resize(start + off + take, 0);
                let initialized = region.initialized.saturating_sub(off).min(take);
                if initialized == 0 { continue; }
                let dst = out[start + off..].as_mut_ptr().cast();
                let status = unsafe { sys::cuMemcpyDtoH_v2(dst, region.addr + off as u64, initialized) };
                ensure!(status == sys::CUresult::CUDA_SUCCESS, "Inkling spill D2H: {status:?}");
            }
        }
        kv_spill::finalize_header(&mut out, entry.toks.len() as u64);
        Ok(Some(out))
    }

    fn upload_plan(&self, lane: &Lane, snap: &Snap, spec: Option<&SpecSnap>,
                   payload: &[u8], depth: usize) -> Result<(Vec<Region>, usize)> {
        let m = self.manifest(payload, HEADER_LEN + payload.len() as u64)?;
        ensure!(depth == m.depth, "Inkling spill restore depth mismatch");
        Ok((self.regions(lane, snap, spec, depth)?, m.data_start))
    }

    /// The plan has been validated and all destination rows are mapped. Any failure here is a CUDA
    /// failure and the caller stops the worker.
    fn upload(g: &GpuModel, regions: Vec<Region>, payload: &[u8], mut start: usize) -> Result<()> {
        synchronize(g)?;
        for region in regions {
            for (chunk, src) in payload[start..start + region.bytes].chunks(CAPTURE_CHUNK_BYTES).enumerate() {
                let addr = region.addr + (chunk * CAPTURE_CHUNK_BYTES) as u64;
                let status = unsafe { sys::cuMemcpyHtoD_v2(addr, src.as_ptr().cast(), src.len()) };
                ensure!(status == sys::CUresult::CUDA_SUCCESS, "Inkling spill H2D: {status:?}");
            }
            start += region.bytes;
        }
        synchronize(g)
    }
}

pub(in crate::inkling2) struct SpillConfig {
    dir: std::path::PathBuf,
    cap: u64,
}

impl SpillConfig {
    pub(in crate::inkling2) fn from_opts(
        tp: usize, fp8: bool, prefix: bool, spec: Option<&crate::inkling2::mtp::serve::SpecOpts>, announce: bool,
    ) -> Result<Option<Self>> {
        let mode = crate::opts::var(crate::opt!("kv-spill"))
            .unwrap_or_else(|_| crate::opt!("kv-spill").def().def.to_string());
        let cap = crate::opts::ranged(crate::opt!("kv-spill-gb"))
            .map_err(|e| anyhow::anyhow!("{e}"))? as u64;
        if mode == "off" || cap == 0 { return Ok(None); }
        let unsupported = if tp != 1 {
            Some("requires TP1")
        } else if fp8 {
            Some("requires FP16 KV")
        } else if !prefix {
            Some("requires --prefix-cache on")
        } else if crate::kv_vmm::requested_mode() != Some(crate::kv_vmm::Mode::Lazy) {
            Some("requires --kv-pool lazy")
        } else if spec.is_some_and(|o| o.dwarp.is_none() && o.draft_dir.is_some()) {
            Some("does not support DFlash2")
        } else {
            None
        };
        if let Some(reason) = unsupported {
            ensure!(mode == "auto", "Inkling --kv-spill {reason}");
            if announce {
                crate::boot_report::notice(&format!("Inkling --kv-spill auto {reason}, spill off"));
            }
            return Ok(None);
        }
        let dir = if mode == "auto" { "/tmp/gb10_kv_spill".into() } else { mode.into() };
        Ok(Some(Self { dir, cap: cap << 30 }))
    }
}

pub(super) struct SpillState {
    store: kv_spill::Store,
    policy: kv_spill::Policy,
    codec: Codec,
    floor: u64,
}

impl SpillState {
    pub(super) fn boot(
        cfg: SpillConfig, g: &GpuModel, lane: &Lane, spec: Option<&crate::inkling2::mtp::serve::SpecState>,
        spec_opts: Option<&crate::inkling2::mtp::serve::SpecOpts>, model_dir: &std::path::Path, fit_floor: u64,
    ) -> Result<(Self, Snapshot)> {
        use sha2::{Digest, Sha256};
        let row_bytes: Vec<_> = lane.pooled_planes().map(|p| p.row_bytes).collect();
        ensure!(!row_bytes.is_empty(), "Inkling spill needs pooled target planes");
        // Fit already budgets one snapshot per lane. Keep this actual snapshot as the first lane's
        // spare so boot and transfer use the same region list, even if a backend omits a ring.
        let target = g.new_snap(lane)?;
        let draft = spec.map(|spec| spec.new_snap(g, lane.id)).transpose()?;
        let mut regions = Vec::new();
        target.spill_regions(&mut regions);
        let kind = if let Some(draft) = &draft { draft.spill_regions(0, &mut regions)? } else { "plain" };
        let snapshot_bytes: Vec<_> = regions.into_iter().map(|region| region.bytes).collect();

        let mut digest = Sha256::new();
        // Bind the ordered geometry and effective compute options to the installed model and kernel build.
        // Host-only format changes can bump VERSION independently.
        let runtime = format!("{:?}|{}|{}|{}|{kind}|{:?}|{:?}|{:?}|{}|{}|{}|{}|{:?}|{:?}|{:?}|{spec_opts:?}",
            g.cfg, lane.max_ctx, super::SWA_CAP, super::prefix::WIN, lane.cap, row_bytes, snapshot_bytes,
            g.expert_native, g.attn_single_pass, g.decode_tc,
            crate::inkling2::gpu::head::lm_head_bf12(), g.attn_dtype,
            crate::inkling2::tp::kern::mr_tc_mode(), crate::kelly_sched::chunked_prefill_mode());
        digest.update(runtime);
        digest.update(env!("KERNEL_BUILD_ID").as_bytes());
        digest.update(crate::inkling2::gpu::moe::adamoe_mass().to_bits().to_le_bytes());
        digest.update(crate::inkling2::gpu::moe::tail_skip().to_bits().to_le_bytes());
        digest.update([u8::from(crate::inkling2::gpu::moe::mxfp8_to_nvfp4())]);
        pack_identity(&mut digest, model_dir)?;
        if let Some(dwarp) = spec_opts.and_then(|o| o.dwarp.as_ref()) {
            pack_identity(&mut digest, &dwarp.dir)?;
        }
        let codec = Codec::new(digest.finalize().into(), lane.max_ctx, row_bytes, snapshot_bytes);
        let max_pending = (cfg.cap / 4).max(10 << 30);
        let store = kv_spill::Store::spawn_inkling2(cfg.dir.clone(), max_pending)
            .map_err(|e| anyhow::anyhow!("Inkling --kv-spill cannot open {}: {e}", cfg.dir.display()))?;
        let mut policy = kv_spill::Policy::new(cfg.cap);
        let scan = store.boot_scan_with(0, |path, len| codec.boot_record(path, len));
        let report = store.boot_finish(&mut policy, 0, scan);
        let floor = fit_floor.max(crate::memwatch::watchdog_floor_bytes());
        crate::boot_report::notice(&format!(
            "Inkling KV spill: {} cap={} GiB, pending={} GiB, adopted={} ({} B), swept={}, evicted={}",
            cfg.dir.display(), cfg.cap >> 30, max_pending >> 30, report.adopted,
            report.adopted_bytes, report.swept, report.evicted));
        Ok((Self { store, policy, codec, floor }, (target, draft)))
    }
}

const PREFILL_TPS: f64 = 1865.0;
// Price a disk read and the H2D transfer serially at the reference bandwidth.
const RESTORE_BPS: u64 = kv_spill::NVME_READ_BPS / 2;

pub(super) struct Restore {
    key: u64,
    pub(super) depth: usize,
    payload: Vec<u8>,
    started: std::time::Instant,
}

impl SpillState {
    pub(super) fn capture(&mut self, g: &GpuModel, lane: &Lane, entry: &super::prefix::Entry,
                          reason: &str) -> Result<()> {
        let depth = entry.toks.len();
        let key = self.codec.key(&entry.toks, &entry.img);
        let Ok(total) = self.codec.file_size(depth, entry.img.len()) else { return Ok(()); };
        let bytes = total as u64;
        if self.store.is_pending(key)
            || (self.policy.snapshot_bytes(key) == Some(bytes)
                && self.store.has_durable_file(key, 0, bytes, depth as u64))
            || !self.policy.restore_wins(bytes, depth as u64, RESTORE_BPS, PREFILL_TPS)
            || !self.policy.would_admit(key, bytes, depth as u64)
        {
            return Ok(());
        }
        let available = crate::memwatch::mem_available_bytes().unwrap_or(0);
        let room = kv_spill::capture_byte_budget(
            self.store.pending.load(std::sync::atomic::Ordering::Relaxed), self.store.max_pending,
            available, self.floor,
        );
        if bytes > room {
            crate::drprintln!("Inkling KV spill: capture skipped depth={depth} bytes={bytes} budget={room}");
            return Ok(());
        }
        let started = std::time::Instant::now();
        let file = self.codec.capture(g, lane, entry, self.floor)?;
        let stall_ms = started.elapsed().as_secs_f64() * 1000.0;
        let Some(file) = file else {
            crate::rprintln!("Inkling KV spill: capture abandoned key={key:016x} lane={} depth={depth} stall_ms={stall_ms:.1}",
                lane.id);
            return Ok(());
        };
        match self.store.put_prebuilt(key, 0, file) {
            Ok(bytes) => {
                for victim in self.policy.put(key, bytes, depth as u64) {
                    self.store.remove(victim, 0);
                }
                crate::metrics::kv_spill_write(bytes, depth as u64);
                crate::rprintln!("Inkling KV spill: capture key={key:016x} lane={} depth={depth} bytes={bytes} reason={reason} stall_ms={stall_ms:.1}",
                    lane.id);
            }
            Err(e) => crate::rprintln!("Inkling KV spill: capture queue failed key={key:016x} depth={depth} stall_ms={stall_ms:.1}: {e}"),
        }
        Ok(())
    }

    pub(super) fn load(&mut self, prompt: &[u32], vision: Option<&crate::inkling2::vision::serve::VisionReq>,
                       floor_rows: usize, needs_snapshot: bool) -> Option<Restore> {
        let depths: std::collections::BTreeSet<usize> = self.policy.snapshots()
            .map(|s| s.tokens as usize)
            .filter(|&n| n > floor_rows && n < prompt.len())
            .collect();
        let allocation = if needs_snapshot { self.codec.snapshot_size() as u64 } else { 0 };
        for depth in depths.into_iter().rev() {
            let images = super::serve::img_sig(vision, depth);
            let key = self.codec.key(&prompt[..depth], &images);
            let Some(bytes) = self.policy.snapshot_bytes(key) else { continue; };
            if !self.policy.restore_wins(bytes, depth as u64, RESTORE_BPS, PREFILL_TPS) { continue; }

            let started = std::time::Instant::now();
            if self.store.is_pending(key) {
                let budget = self.policy.wait_budget_secs(bytes, depth as u64, RESTORE_BPS, PREFILL_TPS);
                let joined = self.store.await_durable(key, budget);
                crate::metrics::kv_spill_durability_wait(started.elapsed().as_micros() as u64, joined);
                if !joined { continue; }
            }
            // The writer wait may have changed unified-memory headroom. Sample immediately before
            // allocating the read buffer, using the same floor as capture.
            if bytes.saturating_add(allocation) > self.host_budget() { continue; }
            match self.store.get_expected(key, 0, bytes).map_err(anyhow::Error::from).and_then(|(outer, payload)| {
                let got_depth = self.codec.check(&payload, outer, prompt, &images)?;
                ensure!(got_depth == depth, "Inkling spill candidate changed depth");
                Ok(payload)
            }) {
                Ok(payload) => return Some(Restore { key, depth, payload, started }),
                Err(e) => {
                    self.remove(key);
                    crate::rprintln!("Inkling KV spill: restore miss key={key:016x} depth={depth}: {e:#}");
                }
            }
        }
        crate::metrics::kv_spill_miss_recompute();
        None
    }

    /// The caller has reserved the whole incoming prompt and retired any displaced RAM prefix.
    pub(super) fn restore(&mut self, g: &GpuModel, lane: &Lane,
                          spec: Option<&crate::inkling2::mtp::serve::SpecState>,
                          spare: &mut Option<Snapshot>, saved: Restore) -> Result<Option<usize>> {
        // Image staging or take-over capture can consume headroom since the read. The payload is
        // already resident, so charge only any still-missing snapshot allocation here.
        let needs_snapshot = spare.as_ref().is_none_or(|(_, draft)| spec.is_some() && draft.is_none());
        let allocation = if needs_snapshot { self.codec.snapshot_size() as u64 } else { 0 };
        if allocation.max(1) > self.host_budget() {
            crate::metrics::kv_spill_miss_recompute();
            crate::drprintln!("Inkling KV spill: restore skipped before H2D due to host headroom");
            return Ok(None);
        }
        let plan = (|| -> Result<_> {
            if spare.is_none() { *spare = Some((g.new_snap(lane)?, None)); }
            let (target, draft) = spare.as_mut().unwrap();
            if let Some(spec) = spec {
                if draft.is_none() { *draft = Some(spec.new_snap(g, lane.id)?); }
            }
            ensure!(match (spec, draft.as_ref()) {
                (Some(spec), Some(draft)) => spec.accepts_spill_snap(draft),
                (None, None) => true,
                _ => false,
            }, "Inkling spill drafter snapshot backend mismatch");
            self.codec.upload_plan(lane, target, draft.as_ref(), &saved.payload, saved.depth)
        })();
        let (regions, start) = match plan {
            Ok(plan) => plan,
            Err(e) => {
                crate::metrics::kv_spill_miss_recompute();
                crate::rprintln!("Inkling KV spill: restore skipped before H2D: {e:#}");
                return Ok(None);
            }
        };

        let (target, draft) = spare.as_ref().unwrap();
        Codec::upload(g, regions, &saved.payload, start)?;
        g.snap_restore(lane, target, saved.depth)?;
        if let (Some(spec), Some(draft)) = (spec, draft.as_ref()) {
            spec.snap_restore(g, lane.id, draft)?;
        }
        synchronize(g)?;
        crate::metrics::kv_spill_hit(saved.depth as u64);
        crate::rprintln!("Inkling KV spill: restore key={:016x} lane={} depth={} bytes={} stall_ms={:.1}",
            saved.key, lane.id, saved.depth, HEADER_LEN + saved.payload.len() as u64,
            saved.started.elapsed().as_secs_f64() * 1000.0);
        Ok(Some(saved.depth))
    }

    fn host_budget(&self) -> u64 {
        kv_spill::host_capture_budget(crate::memwatch::mem_available_bytes().unwrap_or(0), self.floor)
    }

    fn remove(&mut self, key: u64) {
        self.policy.remove(key);
        self.store.remove(key, 0);
    }
}

/// A spill is local to this installed pack. File identity metadata detects replacements and edits
/// without reading GiBs of weights at startup. Exact prompt tokens are still validated per restore.
fn pack_identity(digest: &mut sha2::Sha256, dir: &std::path::Path) -> Result<()> {
    use sha2::Digest;
    use std::os::unix::fs::MetadataExt;
    let mut files = std::collections::BTreeSet::new();
    for entry in std::fs::read_dir(dir)? {
        let name = std::path::PathBuf::from(entry?.file_name());
        if matches!(name.extension().and_then(|e| e.to_str()), Some("safetensors" | "json" | "jinja")) {
            files.insert(name);
        }
    }
    // A shard may live below the pack root. Include every file the safetensors index names.
    let index = dir.join("model.safetensors.index.json");
    if index.is_file() {
        let index: serde_json::Value = serde_json::from_slice(&std::fs::read(index)?)?;
        let weights = index["weight_map"].as_object()
            .ok_or_else(|| anyhow::anyhow!("Inkling spill pack index has no weight_map"))?;
        files.extend(weights.values().filter_map(|v| v.as_str().map(std::path::PathBuf::from)));
    }
    digest.update((files.len() as u64).to_le_bytes());
    for name in files {
        let m = dir.join(&name).metadata()?;
        let name = name.as_os_str().as_encoded_bytes();
        digest.update((name.len() as u64).to_le_bytes());
        digest.update(name);
        for n in [m.dev(), m.ino(), m.len(), m.mtime() as u64, m.mtime_nsec() as u64,
                  m.ctime() as u64, m.ctime_nsec() as u64] {
            digest.update(n.to_le_bytes());
        }
    }
    Ok(())
}

fn word(bytes: &[u8]) -> u64 { u64::from_le_bytes(bytes.try_into().unwrap()) }

pub(super) fn synchronize(g: &GpuModel) -> Result<()> {
    g.dev.bind_to_thread()?;
    let status = unsafe { sys::cuCtxSynchronize() };
    ensure!(status == sys::CUresult::CUDA_SUCCESS, "Inkling spill CUDA synchronization: {status:?}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    const ROW: usize = 2048;
    const LOCAL: usize = 2048 * ROW;
    const FULL: usize = 32_768 * ROW;
    const COND: usize = 2304 * 2;

    fn mini_codec(draft: &[usize]) -> Codec {
        let mut snapshot = vec![2 * 1024 * ROW; 40];
        snapshot.extend([32 * (2 * 1024 + 2 * 2304) * 4; 48]);
        snapshot.extend_from_slice(draft);
        Codec::new([1; 32], 1_048_576, vec![ROW; 16], snapshot)
    }

    fn mini_cases() -> [(Codec, usize, usize, usize, usize); 3] {
        let plain = mini_codec(&[]);
        let mtp = mini_codec(&[LOCAL, LOCAL, FULL, FULL, LOCAL, LOCAL, COND]);
        let dwarp = mini_codec(&[LOCAL, LOCAL, LOCAL, LOCAL, FULL, FULL, LOCAL, LOCAL, COND, COND]);
        [
            (plain, 88, 208_666_624, 8_799_649_884, 517_856),
            (mtp, 95, 359_666_176, 8_950_649_436, 513_249),
            (dwarp, 98, 368_059_392, 8_959_042_652, 512_993),
        ]
    }

    #[test]
    fn v082_mini_uses_target_rows_and_ordered_snapshot_sizes() -> Result<()> {
        for (c, regions, fixed, file_262k, _) in mini_cases() {
            assert_eq!(c.row_bytes, vec![ROW; 16]);
            assert_eq!(c.snapshot_bytes.len(), regions);
            assert_eq!(c.snapshot_size(), fixed);
            assert_eq!(c.file_size(262_144, 0)?, file_262k);
            assert_eq!(c.file_size(4097, 2)? - c.file_size(4097, 0)?, 48);
        }
        let short = Region::ring(0, FULL, 4097, ROW);
        let wrapped = Region::ring(0, FULL, 32_769, ROW);
        assert_eq!((short.bytes, short.initialized), (FULL, 4097 * ROW));
        assert_eq!((wrapped.bytes, wrapped.initialized), (FULL, FULL));
        Ok(())
    }

    #[test]
    fn reader_limit_is_enforced_before_allocation() -> Result<()> {
        for (c, _, _, _, last) in mini_cases() {
            assert!(c.file_size(last, 0)? as u64 - HEADER_LEN <= MAX_PAYLOAD_BYTES);
            assert!(c.file_size(last + 1, 0).is_err());
            assert!(c.file_size(1_048_575, 0).is_err());
            assert!(c.file_size(0, 0).is_err());
        }
        let shallow = Codec::new([1; 32], 8, vec![2, 2], vec![12]);
        assert!(shallow.file_size(6, 0).is_ok());
        assert!(shallow.file_size(7, 0).is_err());
        Ok(())
    }

    #[test]
    fn image_identity_checks_every_tuple() -> Result<()> {
        let c = Codec::new([1; 32], 64, vec![1], vec![4]);
        let prompt: Vec<u32> = (0..33).collect();
        let images: Vec<Image> = (0..12).map(|i| (i * 2, 2, i as u64)).collect();
        let key = c.key(&prompt[..32], &images);
        let mut file = c.start_file(&prompt[..32], &images)?;
        file.resize(c.file_size(32, images.len())?, 0);
        let payload = &file[HEADER_LEN as usize..];

        assert_eq!(c.check(payload, 32, &prompt, &images)?, 32);
        let mut changed = images.clone();
        changed[9].2 ^= 1;
        assert_ne!(key, c.key(&prompt[..32], &changed));
        assert!(c.check(payload, 32, &prompt, &changed).is_err());
        assert!(c.check(payload, 32, &prompt, &images[..11]).is_err());
        changed[9] = (32, 1, images[9].2);
        assert!(c.check(payload, 32, &prompt, &changed).is_err());
        Ok(())
    }

    #[test]
    fn manifest_and_raw_device_bytes_round_trip_through_store() -> Result<()> {
        let c = Codec::new([1; 32], 256, vec![2, 2], vec![12]);
        let ids = [8, 7, 6];
        let prompt = [8, 7, 6, 5];
        let img = [(1, 2, 19)];
        let mut file = c.start_file(&ids, &img)?;
        let data: [u8; 24] = std::array::from_fn(|i| i as u8);
        file.extend_from_slice(&data);
        kv_spill::finalize_header(&mut file, 3);

        let n = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let dir = std::env::temp_dir().join(format!("ink2-spill-test-{}-{n}", std::process::id()));
        let store = kv_spill::Store::spawn_inkling2(dir.clone(), 4 << 30)?;
        let exl3 = kv_spill::Store::spawn(dir.clone())?;
        let foreign_file = dir.join("conv000000000000002c_rank0.ksp");
        std::fs::write(&foreign_file, b"foreign namespace")?;
        let result = (|| -> Result<()> {
            let bytes = c.file_size(3, 1)? as u64;
            assert!(!store.has_durable_file(44, 0, bytes, 3));
            assert_eq!(store.put_prebuilt(44, 0, file)?, bytes);
            assert!(store.await_durable(44, 5.0));
            assert!(store.has_durable_file(44, 0, bytes, 3));
            assert!(!store.has_durable_file(44, 0, bytes, 4));
            assert!(store.get_expected(44, 0, bytes + 1).is_err());

            let inkling_temp = dir.join("conv000000000000002a_rank0.iksp.part");
            let exl3_temp = dir.join("conv000000000000002a_rank0.ksp.part");
            std::fs::write(&inkling_temp, b"stale Inkling temp")?;
            std::fs::write(&exl3_temp, b"EXL3 temp")?;
            let scan = store.boot_scan_with(0, |p, len| c.boot_record(p, len));
            assert_eq!(scan.adopted.len(), 1);
            assert_eq!(scan.adopted[0].conv, 44);
            assert_eq!(scan.swept, 1);
            assert!(foreign_file.exists() && exl3_temp.exists());
            assert!(!inkling_temp.exists());
            let inkling_file = dir.join("conv000000000000002c_rank0.iksp");
            assert_eq!(exl3.boot_sweep_all(0).swept, 2);
            assert!(inkling_file.exists());
            let (depth, payload) = store.get_expected(44, 0, bytes)?;
            assert_eq!(c.check(&payload, depth, &prompt, &img)?, 3);
            let m = c.manifest(&payload, HEADER_LEN + payload.len() as u64)?;
            assert_eq!(&payload[m.data_start..], &data);
            assert!(c.check(&payload, depth, &ids, &img).is_err());
            assert!(c.check(&payload, depth, &[8, 7, 2, 5], &img).is_err());
            assert!(c.check(&payload, depth, &prompt, &[(1, 2, 20)]).is_err());
            let foreign = Codec::new([2; 32], 256, vec![2, 2], vec![12]);
            assert!(foreign.check(&payload, depth, &prompt, &img).is_err());
            assert!(foreign.boot_record(&inkling_file, bytes).is_none());
            let incompatible_shape = Codec::new([1; 32], 256, vec![2, 2], vec![16]);
            assert!(incompatible_shape.boot_record(&inkling_file, bytes).is_none());
            assert!(incompatible_shape.check(&payload, depth, &prompt, &img).is_err());
            assert!(c.check(&payload[..payload.len() - 1], depth, &prompt, &img).is_err());
            Ok(())
        })();
        drop(store);
        drop(exl3);
        std::fs::remove_dir_all(dir)?;
        result
    }
}
