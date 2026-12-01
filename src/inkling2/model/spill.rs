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

    pub(super) fn file_size(&self, depth: usize, images: usize) -> Result<usize> {
        ensure!(depth > 0 && depth < self.ctx.saturating_sub(1), "Inkling spill prefix has no room for a strict extension");
        ensure!(images <= depth && u32::try_from(images).is_ok(), "Inkling spill image count is out of range");
        let bytes = (4 + self.row_bytes.iter().sum::<usize>()).checked_mul(depth)
            .and_then(|n| n.checked_add(self.snapshot_bytes.iter().sum()))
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
    pub(super) fn capture(&self, g: &GpuModel, lane: &Lane, snap: &Snap, spec: Option<&SpecSnap>,
                          tokens: &[u32], images: &[Image]) -> Result<Vec<u8>> {
        let mut out = self.start_file(tokens, images)?;
        let regions = self.regions(lane, snap, spec, tokens.len())?;
        synchronize(g)?;
        for region in regions {
            let start = out.len();
            for off in (0..region.initialized).step_by(CAPTURE_CHUNK_BYTES) {
                let take = (region.initialized - off).min(CAPTURE_CHUNK_BYTES);
                out.resize(start + off + take, 0);
                let dst = out[start + off..].as_mut_ptr().cast();
                let status = unsafe { sys::cuMemcpyDtoH_v2(dst, region.addr + off as u64, take) };
                ensure!(status == sys::CUresult::CUDA_SUCCESS, "Inkling spill D2H: {status:?}");
            }
            out.resize(start + region.bytes, 0);
        }
        kv_spill::finalize_header(&mut out, tokens.len() as u64);
        Ok(out)
    }

    /// Call only after identity validation and a successful ensure of the destination extent.
    /// After an upload error the caller must discard the lane state and stop the worker.
    pub(super) fn upload(&self, g: &GpuModel, lane: &Lane, snap: &Snap, spec: Option<&SpecSnap>,
                         payload: &[u8], depth: usize) -> Result<()> {
        let m = self.manifest(payload, HEADER_LEN + payload.len() as u64)?;
        ensure!(depth == m.depth, "Inkling spill restore depth mismatch");
        let regions = self.regions(lane, snap, spec, depth)?;
        synchronize(g)?;
        let mut start = m.data_start;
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

    const TARGET: usize = 40 * 2 * 1024 * 2048 + 48 * 32 * (2 * 1024 + 2 * 2304) * 4;
    const BUNDLED: usize = TARGET + (2 * 2048 + 32_768) * 2 * 2048 + 2304 * 2;
    const DWARP: usize = TARGET + (3 * 2048 + 32_768) * 2 * 2048 + 2304 * 2 * 2;

    #[test]
    fn v082_mini_files_fit_at_262k_but_not_full_window() {
        assert_eq!((TARGET, BUNDLED, DWARP), (208_666_624, 359_666_176, 368_059_392));
        for snapshot in [TARGET, BUNDLED, DWARP] {
            let c = Codec::new([1; 32], 1_048_576, vec![2048; 16], vec![snapshot]);
            assert_eq!(c.file_size(262_144, 0).unwrap(), 92 + 32_772 * 262_144 + snapshot);
            assert!(c.file_size(600_000, 0).is_err());
            assert!(c.file_size(1_048_575, 0).is_err());
        }
    }

    #[test]
    fn manifest_and_raw_device_bytes_round_trip_through_store() -> Result<()> {
        let c = Codec::new([1; 32], 256, vec![2, 2], vec![12]);
        let ids = [8, 7, 6];
        let prompt = [8, 7, 6, 5];
        let img = [(1, 2, 19)];
        let mut file = c.start_file(&ids, &img)?;
        let data = [42; 24];
        file.extend_from_slice(&data);
        kv_spill::finalize_header(&mut file, 3);

        let n = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let dir = std::env::temp_dir().join(format!("ink2-spill-test-{}-{n}", std::process::id()));
        let store = kv_spill::Store::spawn(dir.clone())?;
        let result = (|| -> Result<()> {
            assert_eq!(store.put_prebuilt(44, 0, file)?, c.file_size(3, 1)? as u64);
            assert!(store.await_durable(44, 5.0));
            let (depth, payload) = store.get(44, 0)?;
            assert_eq!(c.check(&payload, depth, &prompt, &img)?, 3);
            let m = c.manifest(&payload, HEADER_LEN + payload.len() as u64)?;
            assert_eq!(&payload[m.data_start..], &data);
            assert!(c.check(&payload, depth, &ids, &img).is_err());
            assert!(c.check(&payload, depth, &[8, 7, 2, 5], &img).is_err());
            assert!(c.check(&payload, depth, &prompt, &[(1, 2, 20)]).is_err());
            let foreign = Codec::new([2; 32], 256, vec![2, 2], vec![12]);
            assert!(foreign.check(&payload, depth, &prompt, &img).is_err());
            assert!(c.check(&payload[..payload.len() - 1], depth, &prompt, &img).is_err());
            Ok(())
        })();
        drop(store);
        std::fs::remove_dir_all(dir)?;
        result
    }
}
