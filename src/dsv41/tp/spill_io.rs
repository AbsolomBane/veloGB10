//! KV spill, phase 1: the per-rank NVMe tier for DS4.1 prefix states (`--dsv41-kv-spill-dir`).
//!
//! One file per state per rank, `dir/<key:016x>.kv`. The file is self-describing (header + metadata +
//! payload + trailer) so a restart can rebuild the head's index from the files, and a file from another
//! build, model or rank is a **miss**, never a wrong resume.
//!
//! The payload is streamed through ONE pinned bounce buffer (`--dsv41-kv-spill-bounce-mb`, <= 64 MiB) with
//! `O_DIRECT` on both directions: no page-cache copy, no full host copy. A spill of an evicted state reads
//! the state's own immutable device buffer; a spill on refusal reads the lane's live pages; a restore
//! writes straight into the lane's own buffers (no staging copy).
//!
//! Every region starts on a 4096-byte file offset and every chunk is a multiple of 4096 bytes, so
//! `O_DIRECT` is satisfied on both the offset and the length; the tail of a region is zero-padded in the
//! file and the padding is part of the checksum, so the file is deterministic.

use anyhow::{bail, ensure, Context, Result};
use std::fs::{File, OpenOptions};
use std::io;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
pub const MAGIC: &[u8; 8] = b"GB10KVS1";
pub const VERSION: u32 = 2;
pub const BLOCK: usize = 4096;
pub const MAX_BOUNCE: usize = 64 << 20;
pub const MAX_QUOTA_GB: u64 = 10;

/// FNV-1a, 64-bit (the repo's checksum for spilled payloads: `src/kv_spill.rs:140`).
pub fn fnv1a64(data: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

pub fn align(n: usize) -> usize { (n + BLOCK - 1) & !(BLOCK - 1) }

/// The fixed header block.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Header {
    /// the binary's own build identity (commit + kernel build): a file from another build is a miss
    pub build_key: u64,
    /// digest of (layers, head_dim, swa_slots, kv_sources, ratios, world, lanes)
    pub model_key: u64,
    pub rank: u32,
    pub world: u32,
    pub pos: u64,
    /// 0 = Full, 1 = Encoder (`StateKind`)
    pub kind: u8,
    pub tail: u8,
    pub full: u8,
    /// the attention split rule the state was made under (`prefix::attn_rule`)
    pub rule: u8,
    pub min_suffix: u64,
    /// Padded region bytes and the exact number of tail bytes.
    pub payload_bytes: u64,
    pub tail_bytes: u64,
    pub hist_len: u64,
    pub vl_len: u64,
    pub rings_len: u32,
    pub srcs_len: u32,
    pub spans_len: u32,
    /// digest of the region lengths in file order: a lane whose geometry differs is a miss
    pub geometry_digest: u64,
}

const H_CRC_AT: usize = 120;

impl Header {
    pub fn encode(&self) -> [u8; BLOCK] {
        let mut b = [0u8; BLOCK];
        b[0..8].copy_from_slice(MAGIC);
        b[8..12].copy_from_slice(&VERSION.to_le_bytes());
        b[12..16].copy_from_slice(&(BLOCK as u32).to_le_bytes());
        b[16..24].copy_from_slice(&self.build_key.to_le_bytes());
        b[24..32].copy_from_slice(&self.model_key.to_le_bytes());
        b[32..36].copy_from_slice(&self.rank.to_le_bytes());
        b[36..40].copy_from_slice(&self.world.to_le_bytes());
        b[40..48].copy_from_slice(&self.pos.to_le_bytes());
        b[48] = self.kind;
        b[49] = self.tail;
        b[50] = self.full;
        b[51] = self.rule;
        b[56..64].copy_from_slice(&self.min_suffix.to_le_bytes());
        b[64..72].copy_from_slice(&self.payload_bytes.to_le_bytes());
        b[72..80].copy_from_slice(&self.tail_bytes.to_le_bytes());
        b[80..88].copy_from_slice(&self.hist_len.to_le_bytes());
        b[88..96].copy_from_slice(&self.vl_len.to_le_bytes());
        b[96..100].copy_from_slice(&self.rings_len.to_le_bytes());
        b[100..104].copy_from_slice(&self.srcs_len.to_le_bytes());
        b[104..108].copy_from_slice(&self.spans_len.to_le_bytes());
        b[112..120].copy_from_slice(&self.geometry_digest.to_le_bytes());
        let crc = fnv1a64(&b[..H_CRC_AT]);
        b[H_CRC_AT..H_CRC_AT + 8].copy_from_slice(&crc.to_le_bytes());
        b
    }

    pub fn decode(b: &[u8]) -> Result<Header> {
        ensure!(b.len() >= BLOCK, "short header block");
        ensure!(&b[0..8] == MAGIC, "not a KV spill file (magic {:?})", &b[0..8]);
        let ver = u32::from_le_bytes(b[8..12].try_into().unwrap());
        ensure!(ver == VERSION, "KV spill file version {ver} != {VERSION}");
        let crc = u64::from_le_bytes(b[H_CRC_AT..H_CRC_AT + 8].try_into().unwrap());
        ensure!(crc == fnv1a64(&b[..H_CRC_AT]), "KV spill header checksum mismatch");
        let u64at = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
        let u32at = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        Ok(Header {
            build_key: u64at(16), model_key: u64at(24), rank: u32at(32), world: u32at(36), pos: u64at(40),
            kind: b[48], tail: b[49], full: b[50], rule: b[51], min_suffix: u64at(56),
            payload_bytes: u64at(64), tail_bytes: u64at(72), hist_len: u64at(80), vl_len: u64at(88),
            rings_len: u32at(96), srcs_len: u32at(100), spans_len: u32at(104), geometry_digest: u64at(112),
        })
    }
}

/// One KV source's region lengths (in file order: kv, index-K, index scale, frontier a, frontier b).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SrcLens {
    pub layer: u64,
    pub groups: u64,
    pub kv: u64,
    pub iq: u64,
    pub is: u64,
    /// `Some((a, b))` when the source has compressor frontiers
    pub front: Option<(u64, u64)>,
}

/// An image span key (`ImageSpanKey`: start, end, SHA-256 digest).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SpanKey {
    pub start: u64,
    pub end: u64,
    pub digest: [u8; 32],
}

/// Everything a restore needs besides the payload.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Meta {
    pub hist: Vec<u32>,
    pub vl: Vec<i8>,
    /// per layer: (ring_q bytes, ring_s bytes)
    pub rings: Vec<(u64, u64)>,
    pub srcs: Vec<SrcLens>,
    pub spans: Vec<SpanKey>,
}

impl Meta {
    /// Bytes of the metadata block, before the 4096-byte rounding.
    pub fn len(&self) -> usize {
        4 * self.hist.len() + self.vl.len() + 16 * self.rings.len() + 64 * self.srcs.len() + 48 * self.spans.len()
    }

    pub fn is_empty(&self) -> bool { self.len() == 0 }

    pub fn encode(&self) -> Vec<u8> {
        let mut b = vec![0u8; align(self.len())];
        let mut o = 0usize;
        for &t in &self.hist { b[o..o + 4].copy_from_slice(&t.to_le_bytes()); o += 4; }
        for &t in &self.vl { b[o] = t as u8; o += 1; }
        for &(q, s) in &self.rings { b[o..o + 8].copy_from_slice(&q.to_le_bytes()); b[o + 8..o + 16].copy_from_slice(&s.to_le_bytes()); o += 16; }
        for s in &self.srcs {
            for v in [s.layer, s.groups, s.kv, s.iq, s.is] { b[o..o + 8].copy_from_slice(&v.to_le_bytes()); o += 8; }
            match s.front {
                Some((a, c)) => { b[o] = 1; b[o + 8..o + 16].copy_from_slice(&a.to_le_bytes()); b[o + 16..o + 24].copy_from_slice(&c.to_le_bytes()); }
                None => { b[o] = 0; }
            }
            o += 24;
        }
        for s in &self.spans {
            b[o..o + 8].copy_from_slice(&s.start.to_le_bytes());
            b[o + 8..o + 16].copy_from_slice(&s.end.to_le_bytes());
            b[o + 16..o + 48].copy_from_slice(&s.digest);
            o += 48;
        }
        b
    }

    pub fn decode(b: &[u8], h: &Header) -> Result<Meta> {
        let need = 4 * h.hist_len as usize + h.vl_len as usize + 16 * h.rings_len as usize
            + 64 * h.srcs_len as usize + 48 * h.spans_len as usize;
        ensure!(b.len() >= need, "short metadata block: {} < {need}", b.len());
        let mut o = 0usize;
        let mut hist = Vec::with_capacity(h.hist_len as usize);
        for _ in 0..h.hist_len { hist.push(u32::from_le_bytes(b[o..o + 4].try_into().unwrap())); o += 4; }
        let vl: Vec<i8> = (0..h.vl_len as usize).map(|i| b[o + i] as i8).collect();
        o += h.vl_len as usize;
        let mut rings = Vec::with_capacity(h.rings_len as usize);
        for _ in 0..h.rings_len {
            rings.push((u64::from_le_bytes(b[o..o + 8].try_into().unwrap()), u64::from_le_bytes(b[o + 8..o + 16].try_into().unwrap())));
            o += 16;
        }
        let mut srcs = Vec::with_capacity(h.srcs_len as usize);
        for _ in 0..h.srcs_len {
            let g = |k: usize| u64::from_le_bytes(b[o + 8 * k..o + 8 * k + 8].try_into().unwrap());
            let (layer, groups, kv, iq, is) = (g(0), g(1), g(2), g(3), g(4));
            let front = if b[o + 40] != 0 {
                Some((u64::from_le_bytes(b[o + 48..o + 56].try_into().unwrap()), u64::from_le_bytes(b[o + 56..o + 64].try_into().unwrap())))
            } else { None };
            srcs.push(SrcLens { layer, groups, kv, iq, is, front });
            o += 64;
        }
        let mut spans = Vec::with_capacity(h.spans_len as usize);
        for _ in 0..h.spans_len {
            let mut digest = [0u8; 32];
            digest.copy_from_slice(&b[o + 16..o + 48]);
            spans.push(SpanKey { start: u64::from_le_bytes(b[o..o + 8].try_into().unwrap()),
                                 end: u64::from_le_bytes(b[o + 8..o + 16].try_into().unwrap()), digest });
            o += 48;
        }
        Ok(Meta { hist, vl, rings, srcs, spans })
    }
}

/// The region lengths in file order: per layer the ring pair, then per source the frontiers, then the
/// three position planes. The order is fixed, so a writer and a reader that agree on `Meta` agree on the
/// file.
pub fn region_lens(m: &Meta) -> Vec<usize> {
    let mut v = Vec::new();
    for &(q, s) in &m.rings { v.push(q as usize); v.push(s as usize); }
    for s in &m.srcs { if let Some((a, b)) = s.front { v.push(a as usize); v.push(b as usize); } }
    for s in &m.srcs { v.push(s.kv as usize); v.push(s.iq as usize); v.push(s.is as usize); }
    v
}

/// Digest of the region lengths: the geometry a lane must have to take this file.
pub fn geometry_digest(lens: &[usize]) -> u64 {
    let mut b = Vec::with_capacity(lens.len() * 8);
    for &l in lens { b.extend_from_slice(&(l as u64).to_le_bytes()); }
    fnv1a64(&b)
}

/// A source of bytes for the writer: `addr` is a device address (or, in tests, an offset into a byte
/// vector), `off` the offset inside the region.
pub trait ChunkSrc {
    fn read_into(&mut self, addr: u64, off: usize, dst: &mut [u8]) -> Result<()>;
}

/// A destination for the reader (same convention).
pub trait ChunkDst {
    fn write_from(&mut self, addr: u64, off: usize, src: &[u8]) -> Result<()>;
}

/// A 4096-byte-aligned buffer (`O_DIRECT` needs an aligned user buffer as well as an aligned offset).
pub struct Bounce {
    ptr: *mut u8,
    len: usize,
    pinned: bool,
}

unsafe impl Send for Bounce {}

impl Bounce {
    /// Page-aligned, page-locked host memory (`cuMemHostAlloc(PORTABLE)`): the one unavoidable temporary
    /// memory of the tier.
    pub fn pinned(len: usize) -> Result<Bounce> {
        let len = align(len.max(BLOCK));
        let mut p: *mut std::ffi::c_void = std::ptr::null_mut();
        let r = unsafe { cudarc::driver::sys::cuMemHostAlloc(&mut p, len, cudarc::driver::sys::CU_MEMHOSTALLOC_PORTABLE) };
        ensure!(r == cudarc::driver::sys::CUresult::CUDA_SUCCESS && !p.is_null(), "cuMemHostAlloc({len} B): {r:?}");
        Ok(Bounce { ptr: p as *mut u8, len, pinned: true })
    }

    /// Page-aligned heap memory (the CPU tests' bounce buffer).
    pub fn aligned(len: usize) -> Bounce {
        let len = align(len.max(BLOCK));
        let layout = std::alloc::Layout::from_size_align(len, BLOCK).expect("layout");
        let p = unsafe { std::alloc::alloc(layout) };
        assert!(!p.is_null(), "aligned alloc {len}");
        unsafe { std::ptr::write_bytes(p, 0, len) };
        Bounce { ptr: p, len, pinned: false }
    }

    pub fn len(&self) -> usize { self.len }
    pub fn is_empty(&self) -> bool { self.len == 0 }
    pub fn as_slice(&self) -> &[u8] { unsafe { std::slice::from_raw_parts(self.ptr, self.len) } }
    pub fn as_mut_slice(&mut self) -> &mut [u8] { unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) } }
}

impl Drop for Bounce {
    fn drop(&mut self) {
        if self.pinned {
            unsafe { cudarc::driver::sys::cuMemFreeHost(self.ptr as *mut std::ffi::c_void); }
        } else {
            let layout = std::alloc::Layout::from_size_align(self.len, BLOCK).expect("layout");
            unsafe { std::alloc::dealloc(self.ptr, layout); }
        }
    }
}

fn open_direct(path: &Path, write: bool) -> Result<File> {
    let mut o = OpenOptions::new();
    o.read(!write).write(write).custom_flags(libc::O_DIRECT);
    if write { o.create(true).truncate(true); }
    o.open(path).with_context(|| format!("KV spill: open {} O_DIRECT", path.display()))
}

/// File offsets of the metadata block and of every region, plus the trailer's offset.
pub struct Layout {
    pub meta_at: u64,
    pub regions: Vec<(u64, usize)>,
    pub tail_at: u64,
    pub trailer_at: u64,
    pub file_len: u64,
}

pub fn layout(h: &Header, m: &Meta) -> Layout {
    let meta_at = BLOCK as u64;
    let meta_len = align(m.len()) as u64;
    let mut at = meta_at + meta_len;
    let mut regions = Vec::new();
    for l in region_lens(m) {
        regions.push((at, l));
        at += align(l) as u64;
    }
    let tail_at = at;
    at += align(h.tail_bytes as usize) as u64;
    Layout { meta_at, regions, tail_at, trailer_at: at, file_len: at + BLOCK as u64 }
}

/// Fill `h`'s derived fields from `m` and the tail length, so the header and the metadata cannot disagree.
pub fn seal_header(h: &mut Header, m: &Meta, tail_len: usize) {
    h.hist_len = m.hist.len() as u64;
    h.vl_len = m.vl.len() as u64;
    h.rings_len = m.rings.len() as u32;
    h.srcs_len = m.srcs.len() as u32;
    h.spans_len = m.spans.len() as u32;
    h.tail_bytes = tail_len as u64;
    let lens = region_lens(m);
    h.geometry_digest = geometry_digest(&lens);
    h.payload_bytes = lens.iter().map(|&l| align(l) as u64).sum();
}

fn put_block(f: &File, path: &Path, at: u64, data: &[u8], crc: &mut u64) -> Result<()> {
    for &b in data { *crc ^= b as u64; *crc = crc.wrapping_mul(0x0000_0100_0000_01b3); }
    f.write_all_at(data, at).with_context(|| format!("KV spill: write {} at {at}", path.display()))
}

fn get_block(f: &File, path: &Path, buf: &mut Bounce, at: u64, n: usize, crc: &mut u64) -> Result<()> {
    f.read_exact_at(&mut buf.as_mut_slice()[..n], at).with_context(|| format!("KV spill: read {} at {at}", path.display()))?;
    for &b in &buf.as_slice()[..n] { *crc ^= b as u64; *crc = crc.wrapping_mul(0x0000_0100_0000_01b3); }
    Ok(())
}

/// Write one state. `addrs[i]` is the source of region `i` (see `region_lens`), `tail` the source of the
/// tail area (None = no tail). Returns the payload checksum.
pub fn write_state(path: &Path, h: &Header, m: &Meta, addrs: &[u64], tail: Option<u64>, buf: &mut Bounce,
                   src: &mut dyn ChunkSrc) -> Result<u64> {
    let lens = region_lens(m);
    ensure!(addrs.len() == lens.len(), "write_state: {} addresses for {} regions", addrs.len(), lens.len());
    let lay = layout(h, m);
    let f = open_direct(path, true)?;
    let chunk = buf.len();
    let mut crc: u64 = 0xcbf2_9ce4_8422_2325;
    buf.as_mut_slice()[..BLOCK].copy_from_slice(&h.encode());
    put_block(&f, path, 0, &buf.as_slice()[..BLOCK], &mut crc)?;
    for (i, block) in m.encode().chunks(chunk).enumerate() {
        buf.as_mut_slice()[..block.len()].copy_from_slice(block);
        put_block(&f, path, lay.meta_at + (i * chunk) as u64, &buf.as_slice()[..block.len()], &mut crc)?;
    }
    for (i, &(at, len)) in lay.regions.iter().enumerate() {
        let padded = align(len);
        let mut off = 0usize;
        while off < padded {
            let n = (padded - off).min(chunk);
            let real = len.saturating_sub(off).min(n);
            buf.as_mut_slice()[..real].fill(0);
            if real > 0 { src.read_into(addrs[i], off, &mut buf.as_mut_slice()[..real])?; }
            for b in &mut buf.as_mut_slice()[real..n] { *b = 0; }
            put_block(&f, path, at + off as u64, &buf.as_slice()[..n], &mut crc)?;
            off += n;
        }
    }
    if h.tail_bytes > 0 {
        let addr = tail.context("write_state: the header has a tail but no tail address")?;
        let padded = align(h.tail_bytes as usize);
        let mut off = 0usize;
        while off < padded {
            let n = (padded - off).min(chunk);
            let real = (h.tail_bytes as usize).saturating_sub(off).min(n);
            buf.as_mut_slice()[..real].fill(0);
            if real > 0 { src.read_into(addr, off, &mut buf.as_mut_slice()[..real])?; }
            for b in &mut buf.as_mut_slice()[real..n] { *b = 0; }
            put_block(&f, path, lay.tail_at + off as u64, &buf.as_slice()[..n], &mut crc)?;
            off += n;
        }
    }
    let mut tr = [0u8; BLOCK];
    tr[0..8].copy_from_slice(MAGIC);
    tr[8..16].copy_from_slice(&crc.to_le_bytes());
    tr[16..24].copy_from_slice(&h.payload_bytes.to_le_bytes());
    tr[24..32].copy_from_slice(&lay.file_len.to_le_bytes());
    buf.as_mut_slice()[..BLOCK].copy_from_slice(&tr);
    f.write_all_at(&buf.as_slice()[..BLOCK], lay.trailer_at).with_context(|| format!("KV spill: write trailer {}", path.display()))?;
    Ok(crc)
}

/// Read the header and the metadata only (validation before any payload is moved).
fn open_state(path: &Path) -> Result<(File, Header, Meta)> {
    let f = open_direct(path, false)?;
    let mut hb = Bounce::aligned(BLOCK);
    f.read_exact_at(hb.as_mut_slice(), 0).with_context(|| format!("KV spill: read header {}", path.display()))?;
    let h = Header::decode(hb.as_slice())?;
    let mlen = h.hist_len.checked_mul(4).and_then(|n| n.checked_add(h.vl_len))
        .and_then(|n| n.checked_add(16 * u64::from(h.rings_len) + 64 * u64::from(h.srcs_len)
                                  + 48 * u64::from(h.spans_len)))
        .context("KV spill: metadata length overflow")?;
    ensure!(mlen <= MAX_BOUNCE as u64, "KV spill: invalid metadata length {mlen}");
    let mlen = align(mlen as usize);
    let mut mb = Bounce::aligned(mlen.max(BLOCK));
    f.read_exact_at(&mut mb.as_mut_slice()[..mlen], BLOCK as u64).with_context(|| format!("KV spill: read metadata {}", path.display()))?;
    let m = Meta::decode(&mb.as_slice()[..mlen], &h)?;
    Ok((f, h, m))
}

/// Stream a state into `dsts` (one destination address per region, in `region_lens` order) and verify the
/// trailer checksum. On error the caller must discard the lane, which may have been partially overwritten.
fn read_payload(path: &Path, f: &File, h: &Header, m: &Meta, buf: &mut Bounce,
                dsts: &[u64], tail_dst: Option<u64>, dst: &mut dyn ChunkDst) -> Result<()> {
    let lens = region_lens(m);
    ensure!(dsts.len() == lens.len(), "read_state: {} destinations for {} regions", dsts.len(), lens.len());
    let lay = layout(h, m);
    let chunk = buf.len();
    let mut crc: u64 = 0xcbf2_9ce4_8422_2325;
    get_block(f, path, buf, 0, BLOCK, &mut crc)?;
    ensure!(buf.as_slice()[..BLOCK] == h.encode(), "KV spill: header changed during restore");
    let metadata = m.encode();
    for (i, block) in metadata.chunks(chunk).enumerate() {
        get_block(f, path, buf, BLOCK as u64 + (i * chunk) as u64, block.len(), &mut crc)?;
        ensure!(&buf.as_slice()[..block.len()] == block, "KV spill: metadata changed during restore");
    }
    for (i, &(at, len)) in lay.regions.iter().enumerate() {
        let padded = align(len);
        let mut off = 0usize;
        while off < padded {
            let n = (padded - off).min(chunk);
            let real = len.saturating_sub(off).min(n);
            get_block(f, path, buf, at + off as u64, n, &mut crc)?;
            if real > 0 { dst.write_from(dsts[i], off, &buf.as_slice()[..real])?; }
            off += n;
        }
    }
    if h.tail_bytes > 0 {
        let addr = tail_dst.context("read_state: the file has a tail but no tail destination")?;
        let padded = align(h.tail_bytes as usize);
        let mut off = 0usize;
        while off < padded {
            let n = (padded - off).min(chunk);
            let real = (h.tail_bytes as usize).saturating_sub(off).min(n);
            get_block(f, path, buf, lay.tail_at + off as u64, n, &mut crc)?;
            if real > 0 { dst.write_from(addr, off, &buf.as_slice()[..real])?; }
            off += n;
        }
    }
    f.read_exact_at(&mut buf.as_mut_slice()[..BLOCK], lay.trailer_at)
        .with_context(|| format!("KV spill: read trailer {}", path.display()))?;
    let tr = &buf.as_slice()[..BLOCK];
    ensure!(&tr[0..8] == MAGIC, "KV spill trailer magic mismatch in {}", path.display());
    let want = u64::from_le_bytes(tr[8..16].try_into().unwrap());
    ensure!(want == crc, "KV spill payload checksum mismatch in {} ({want:#x} != {crc:#x})", path.display());
    let file_len = u64::from_le_bytes(tr[24..32].try_into().unwrap());
    ensure!(file_len == lay.file_len, "KV spill file length {} != the layout's {}", file_len, lay.file_len);
    Ok(())
}

#[cfg(test)]
fn read_state(path: &Path, bounce: usize, dsts: &[u64], tail_dst: Option<u64>, dst: &mut dyn ChunkDst) -> Result<(Header, Meta)> {
    let (f, h, m) = open_state(path)?;
    read_payload(path, &f, &h, &m, &mut Bounce::aligned(bounce), dsts, tail_dst, dst)?;
    Ok((h, m))
}

/// The state's key: a 64-bit digest of (tokens, spans, rule, pos). The header carries all four, so a
/// collision is detected on restore, never trusted.
pub fn key_of(tokens: &[u32], spans: &[SpanKey], rule: u8, pos: usize) -> u64 {
    let mut b = Vec::with_capacity(4 * tokens.len() + 48 * spans.len() + 16);
    for &t in tokens { b.extend_from_slice(&t.to_le_bytes()); }
    for s in spans { b.extend_from_slice(&s.start.to_le_bytes()); b.extend_from_slice(&s.end.to_le_bytes()); b.extend_from_slice(&s.digest); }
    b.push(rule);
    b.extend_from_slice(&(pos as u64).to_le_bytes());
    fnv1a64(&b)
}

pub fn file_name(key: u64) -> String { format!("{key:016x}.kv") }

/// The binary's build identity (version + commit + kernel build): a file from another build is a miss.
pub fn build_key() -> u64 {
    let s = format!("{}|{}|{}", env!("CARGO_PKG_VERSION"), option_env!("TUNE_GIT_COMMIT").unwrap_or("unknown"), env!("KERNEL_BUILD_ID"));
    fnv1a64(s.as_bytes())
}

/// The model's geometry (layers, head dim, SWA slots, KV sources, ratios, world, lanes): a file from another model,
/// world size or lane count is a miss.
pub fn model_key(cfg: &crate::dsv41::config::Dsv41Config, world: usize, lanes: usize) -> u64 {
    let ratios: Vec<u32> = (0..cfg.layers).map(|i| cfg.ratio(i)).collect();
    let s = format!("{}|{}|{}|{:?}|{:?}|{}|{}", cfg.layers, cfg.head_dim, cfg.swa_slots(), cfg.kv_sources, ratios, world, lanes);
    fnv1a64(s.as_bytes())
}

// ---------------------------------------------------------------------------------------------------------------------
// Rank-local IO. Use the model stream so queued GPU writes finish before any D2H copy and the
// rank cannot mutate or recycle lane buffers until the transfer has completed.
pub(super) struct SpillIo {
    dir: PathBuf,
    quota: u64,
    bounce: Bounce,
}

impl SpillIo {
    pub fn new(dir: PathBuf, quota: u64, bounce: usize) -> Result<Self> {
        std::fs::create_dir_all(&dir).with_context(|| format!("KV spill: create {}", dir.display()))?;
        // The index starts empty. Remove the files that would otherwise escape its quota.
        for entry in std::fs::read_dir(&dir)? {
            let path = entry?.path();
            if path.extension().and_then(|x| x.to_str()) == Some("kv") {
                std::fs::remove_file(&path).with_context(|| format!("KV spill: sweep {}", path.display()))?;
            }
        }
        Ok(Self { dir, quota, bounce: Bounce::pinned(bounce.clamp(BLOCK, MAX_BOUNCE))? })
    }

    pub fn quota(&self) -> u64 { self.quota }

    fn path(&self, key: u64) -> PathBuf { self.dir.join(file_name(key)) }

    pub fn open(&self, key: u64) -> Result<(File, Header, Meta)> {
        open_state(&self.path(key))
    }

    pub fn write(&mut self, stream: u64, key: u64, h: &Header, m: &Meta, addrs: &[u64], tail: Option<u64>) -> Result<()> {
        write_state(&self.path(key), h, m, addrs, tail, &mut self.bounce,
                    &mut DevSrc(stream as cudarc::driver::sys::CUstream))?;
        Ok(())
    }

    pub fn read(&mut self, stream: u64, key: u64, file: &File, h: &Header, m: &Meta,
                dsts: &[u64], tail: Option<u64>) -> Result<()> {
        read_payload(&self.path(key), file, h, m, &mut self.bounce, dsts, tail,
                     &mut DevDst(stream as cudarc::driver::sys::CUstream))
    }

    pub fn delete(&self, key: u64) {
        let path = self.path(key);
        if let Err(e) = std::fs::remove_file(&path) {
            if e.kind() != io::ErrorKind::NotFound {
                crate::reprintln!("dsv41 kv spill: delete {} failed: {e}", path.display());
            }
        }
    }
}

struct DevSrc(cudarc::driver::sys::CUstream);

impl ChunkSrc for DevSrc {
    fn read_into(&mut self, addr: u64, off: usize, dst: &mut [u8]) -> Result<()> {
        let r = unsafe { cudarc::driver::sys::cuMemcpyDtoHAsync_v2(dst.as_mut_ptr() as *mut std::ffi::c_void, addr + off as u64, dst.len(), self.0) };
        ensure!(r == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "KV spill: dtoh: {r:?}");
        let rc = unsafe { cudarc::driver::sys::cuStreamSynchronize(self.0) };
        ensure!(rc == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "KV spill: stream sync: {rc:?}");
        Ok(())
    }
}

struct DevDst(cudarc::driver::sys::CUstream);

impl ChunkDst for DevDst {
    fn write_from(&mut self, addr: u64, off: usize, src: &[u8]) -> Result<()> {
        let r = unsafe { cudarc::driver::sys::cuMemcpyHtoDAsync_v2(addr + off as u64, src.as_ptr() as *const std::ffi::c_void, src.len(), self.0) };
        ensure!(r == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "KV spill: htod: {r:?}");
        let rc = unsafe { cudarc::driver::sys::cuStreamSynchronize(self.0) };
        ensure!(rc == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "KV spill: stream sync: {rc:?}");
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// CPU tests: the file format, the checksums and the failure paths, with a byte-vector source/destination.
// ---------------------------------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    struct MemSrc { bytes: Vec<u8> }
    impl ChunkSrc for MemSrc {
        fn read_into(&mut self, addr: u64, off: usize, dst: &mut [u8]) -> Result<()> {
            let a = addr as usize + off;
            ensure!(a + dst.len() <= self.bytes.len(), "mem src out of range");
            dst.copy_from_slice(&self.bytes[a..a + dst.len()]);
            Ok(())
        }
    }

    struct MemDst { bytes: Vec<u8> }
    impl ChunkDst for MemDst {
        fn write_from(&mut self, addr: u64, off: usize, src: &[u8]) -> Result<()> {
            let a = addr as usize + off;
            ensure!(a + src.len() <= self.bytes.len(), "mem dst out of range");
            self.bytes[a..a + src.len()].copy_from_slice(src);
            Ok(())
        }
    }

    fn tmp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("dsv41-kvspill-test-{}-{}", std::process::id(), name));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d.join("state.kv")
    }

    /// A synthetic state: 2 layers, 2 sources (one with frontiers), a tail.
    fn sample() -> (Header, Meta, Vec<u8>, usize, usize) {
        let m = Meta {
            hist: (0..300u32).collect(),
            vl: vec![-1i8; 300],
            rings: vec![(4096, 128), (4096, 128)],
            srcs: vec![
                SrcLens { layer: 0, groups: 7, kv: 7 * 288, iq: 7 * 64, is: 7 * 4, front: Some((512, 512)) },
                SrcLens { layer: 1, groups: 5, kv: 5 * 288, iq: 5 * 64, is: 5 * 4, front: None },
            ],
            spans: vec![SpanKey { start: 10, end: 199, digest: [0xAB; 32] }],
        };
        let lens = region_lens(&m);
        let payload: usize = lens.iter().map(|&l| align(l)).sum();
        let tail_len = 3 * 1024;
        let mut h = Header { build_key: 0x1122_3344, model_key: 0x5566_7788, rank: 0, world: 2, pos: 300,
                             kind: 0, tail: 1, full: 1, rule: 0, min_suffix: 0, ..Default::default() };
        seal_header(&mut h, &m, tail_len);
        // the source bytes: one vector holding every region back to back, plus the tail
        let mut bytes = vec![0u8; payload + align(tail_len)];
        for (i, b) in bytes.iter_mut().enumerate() { *b = (i * 31 % 251) as u8; }
        (h, m, bytes, payload, tail_len)
    }

    #[test]
    fn dsv41_kvspill_header_round_trips_and_rejects_a_bad_checksum() {
        let (h, _, _, _, _) = sample();
        let b = h.encode();
        assert_eq!(Header::decode(&b).unwrap(), h);
        let mut bad = b;
        bad[40] ^= 1; // pos
        assert!(Header::decode(&bad).is_err(), "a changed byte must fail the header checksum");
        let mut wrong = b;
        wrong[0] = b'X';
        assert!(Header::decode(&wrong).is_err());
    }

    #[test]
    fn dsv41_kvspill_metadata_round_trips() {
        let (h, m, _, _, _) = sample();
        let b = m.encode();
        assert_eq!(b.len(), align(m.len()));
        assert_eq!(Meta::decode(&b, &h).unwrap(), m);
    }

    #[test]
    fn dsv41_kvspill_file_round_trip_is_byte_identical() {
        let (h, m, bytes, payload, tail_len) = sample();
        let p = tmp("roundtrip");
        let lens = region_lens(&m);
        let mut addrs = Vec::new();
        let mut at = 0usize;
        for &l in &lens { addrs.push(at as u64); at += align(l); }
        let tail_addr = at as u64;
        let mut src = MemSrc { bytes: bytes.clone() };
        write_state(&p, &h, &m, &addrs, Some(tail_addr), &mut Bounce::aligned(BLOCK), &mut src).unwrap();
        // read back into a zeroed vector at the same offsets
        let mut out = MemDst { bytes: vec![0u8; payload + tail_len] };
        let (h2, m2) = read_state(&p, 4096, &addrs, Some(tail_addr), &mut out).unwrap();
        assert_eq!(h2, h);
        assert_eq!(m2, m);
        for (i, &l) in lens.iter().enumerate() {
            let a = addrs[i] as usize;
            assert_eq!(out.bytes[a..a + l], bytes[a..a + l], "region {i}");
        }
        assert_eq!(&out.bytes[tail_addr as usize..tail_addr as usize + tail_len], &bytes[tail_addr as usize..tail_addr as usize + tail_len]);
    }

    #[test]
    fn dsv41_kvspill_a_corrupt_payload_is_rejected_not_restored() {
        let (h, m, bytes, _, _) = sample();
        let p = tmp("corrupt");
        let lens = region_lens(&m);
        let mut addrs = Vec::new();
        let mut at = 0usize;
        for &l in &lens { addrs.push(at as u64); at += align(l); }
        let mut src = MemSrc { bytes };
        write_state(&p, &h, &m, &addrs, Some(at as u64), &mut Bounce::aligned(BLOCK), &mut src).unwrap();
        // flip one byte inside the first region
        let lay = layout(&h, &m);
        let mut f = std::fs::OpenOptions::new().read(true).write(true).open(&p).unwrap();
        let mut one = [0u8; 1];
        f.read_exact_at(&mut one, lay.regions[0].0 + 8).unwrap();
        one[0] ^= 0xFF;
        f.write_all_at(&one, lay.regions[0].0 + 8).unwrap();
        let mut out = MemDst { bytes: vec![0u8; h.payload_bytes as usize + h.tail_bytes as usize] };
        let e = read_state(&p, 4096, &addrs, Some(at as u64), &mut out).unwrap_err();
        assert!(format!("{e:#}").contains("checksum"), "{e:#}");
    }

    #[test]
    fn dsv41_kvspill_a_short_file_is_rejected() {
        let (h, m, bytes, _, _) = sample();
        let p = tmp("short");
        let lens = region_lens(&m);
        let mut addrs = Vec::new();
        let mut at = 0usize;
        for &l in &lens { addrs.push(at as u64); at += align(l); }
        let mut src = MemSrc { bytes };
        write_state(&p, &h, &m, &addrs, Some(at as u64), &mut Bounce::aligned(BLOCK), &mut src).unwrap();
        let len = std::fs::metadata(&p).unwrap().len();
        let f = std::fs::OpenOptions::new().write(true).open(&p).unwrap();
        f.set_len(len - 4096).unwrap(); // drop the trailer
        let mut out = MemDst { bytes: vec![0u8; h.payload_bytes as usize + h.tail_bytes as usize] };
        assert!(read_state(&p, 4096, &addrs, Some(at as u64), &mut out).is_err());
    }

    #[test]
    fn dsv41_kvspill_every_region_offset_is_4096_aligned_and_the_file_is_self_consistent() {
        let (h, m, _, _, _) = sample();
        let lay = layout(&h, &m);
        assert_eq!(lay.meta_at % 4096, 0);
        for &(at, _) in &lay.regions { assert_eq!(at % 4096, 0, "region at {at}"); }
        assert_eq!(lay.tail_at % 4096, 0);
        assert_eq!(lay.trailer_at % 4096, 0);
        assert_eq!(lay.file_len, lay.trailer_at + 4096);
        assert_eq!(h.payload_bytes, region_lens(&m).iter().map(|&l| align(l) as u64).sum::<u64>());
        assert_eq!(h.geometry_digest, geometry_digest(&region_lens(&m)));
    }

    #[test]
    fn dsv41_kvspill_o_direct_is_available_in_the_test_dir_or_the_fs_does_not_support_it() {
        let p = tmp("odirect");
        match open_direct(&p, true) {
            Ok(f) => {
                let mut b = Bounce::aligned(4096);
                b.as_mut_slice().fill(7);
                f.write_all_at(b.as_slice(), 0).unwrap();
                assert_eq!(std::fs::metadata(&p).unwrap().len(), 4096);
            }
            Err(e) => eprintln!("O_DIRECT unavailable on the test fs ({e}); SKIP"),
        }
    }

    #[test]
    fn dsv41_kvspill_the_key_depends_on_tokens_spans_rule_and_pos() {
        let t: Vec<u32> = (0..100).collect();
        let s = vec![SpanKey { start: 1, end: 9, digest: [1; 32] }];
        let k = key_of(&t, &s, 0, 100);
        assert_eq!(k, key_of(&t, &s, 0, 100));
        assert_ne!(k, key_of(&t, &s, 1, 100));
        assert_ne!(k, key_of(&t, &[], 0, 100));
        let mut t2 = t.clone(); t2[99] = 7;
        assert_ne!(k, key_of(&t2, &s, 0, 100));
    }
}
