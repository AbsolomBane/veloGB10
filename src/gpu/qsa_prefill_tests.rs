use super::*;

#[test]
fn cpu_direct_sealkv_geometry() {
    assert!(direct_sealkv_geometry(16, 2, 256));
    assert!(direct_sealkv_geometry(8, 1, 256));
    assert!(direct_sealkv_geometry(16, 1, 256));
    for (nh, nkv, hd) in [(0, 1, 256), (8, 0, 256), (16, 3, 256), (17, 1, 256), (8, 1, 128)] {
        assert!(!direct_sealkv_geometry(nh, nkv, hd));
    }
}

#[test]
fn cpu_adindex_geometry_and_budget() {
    assert_eq!(adindex_min_blocks("off", 4, 128, 512), None);
    assert_eq!(adindex_min_blocks("on", 4, 128, 512), Some(513));
    assert_eq!(adindex_min_blocks("auto", 4, 128, 512), Some(2049));
    assert_eq!(adindex_min_blocks("on", 2, 64, 256), Some(257));
    for (heads, hd, topk) in [(0, 128, 512), (5, 128, 512), (4, 127, 512), (4, 128, 513), (4, 128, 0)] {
        assert_eq!(adindex_min_blocks("on", heads, hd, topk), None);
    }
}

#[test]
#[ignore = "requires an idle CUDA device"]
fn qsa_adindex_fused_topk_exact_and_needle_recall() {
    use cudarc::driver::{CudaDevice, DevicePtr, LaunchAsync, LaunchConfig};
    use cudarc::nvrtc::Ptx;
    use half::bf16;

    let dev = CudaDevice::new(0).expect("CUDA device");
    let ptx = Ptx::from_src(crate::ptx_embed::GPU_BATCH);
    let fnames = ["qsa_score_prefill_b", "qsa_topk_b", "qsa_adindex_fused_topk_b"];
    dev.load_ptx(ptx, "gpu_batch_qsa_adindex_t", &fnames).expect("load_ptx");
    let f = |n: &str| dev.get_func("gpu_batch_qsa_adindex_t", n).unwrap();

    let (hd, heads, ratio, topk) = (128usize, 4usize, 4usize, 512usize);
    let sel_max = topk * ratio + ratio - 1; // 2051
    let qk_dim = (heads + 1) * hd;
    let pos_start = 10_000usize; // 2500+ blocks (> topk=512 -> exercises multi-tile streaming!)
    let n = 32usize;             // 2 ADIndex G=16 groups
    let nblk = (pos_start + n) / ratio; // 2508 blocks = 5 streaming tiles!

    // Upload minimal QsaParams (cos/sin/kw/qw unused by score+topk).
    let mut pb = Vec::with_capacity(64);
    for _ in 0..4 { pb.extend_from_slice(&0u64.to_le_bytes()); }
    pb.extend_from_slice(&1e-6f32.to_le_bytes());
    for v in [hd, heads, 64, ratio, topk, sel_max, 0] {
        pb.extend_from_slice(&(v as i32).to_le_bytes());
    }
    pb.extend_from_slice(&0u64.to_le_bytes());
    let params_d = dev.htod_sync_copy(&pb).unwrap();

    let mut rng = 0x9e3779b97f4a7c15u64;
    let mut next_f = || -> f32 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((rng >> 40) as f32) * (1.0 / 16777216.0) - 0.5
    };
    let mut qk_h = vec![bf16::from_f32(0.0); n * qk_dim];
    let mut blk_h = vec![bf16::from_f32(0.0); nblk * hd];
    for x in qk_h.iter_mut() { *x = bf16::from_f32(next_f() * 0.5); }
    for x in blk_h.iter_mut() { *x = bf16::from_f32(next_f() * 0.5); }

    // Plant a high-salience "needle" block at j = 777 specifically matching query qq = 5 (group 0)
    // and another needle block at j = 1888 specifically matching query qq = 29 (group 1)!
    let needle0 = 777usize;
    let needle1 = 1888usize;
    for d_i in 0..hd {
        let v0 = if d_i % 2 == 0 { 2.0f32 } else { -2.0f32 };
        let v1 = if d_i % 3 == 0 { 2.0f32 } else { -1.5f32 };
        blk_h[needle0 * hd + d_i] = bf16::from_f32(v0);
        blk_h[needle1 * hd + d_i] = bf16::from_f32(v1);
        for h in 0..heads {
            qk_h[5 * qk_dim + h * hd + d_i] = bf16::from_f32(v0);
            qk_h[29 * qk_dim + h * hd + d_i] = bf16::from_f32(v1);
        }
    }
    let qk_d = dev.htod_sync_copy(&qk_h).unwrap();
    let blk_d = dev.htod_sync_copy(&blk_h).unwrap();

    // 1. Reference path: qsa_score_prefill_b + qsa_topk_b.
    let scores_d = dev.alloc_zeros::<f32>(n * nblk).unwrap();
    let sel_ref_d = dev.alloc_zeros::<i32>(n * sel_max).unwrap();
    let pos_ref_d = dev.alloc_zeros::<i32>(n).unwrap();
    let smem = (8 * heads * hd * 4) as u32;
    unsafe {
        f("qsa_score_prefill_b").launch(
            LaunchConfig { grid_dim: (nblk.div_ceil(256) as u32, n.div_ceil(8) as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: smem },
            (*scores_d.device_ptr() as u64, *qk_d.device_ptr() as u64, *blk_d.device_ptr() as u64,
             *params_d.device_ptr() as u64, pos_start as i32, n as i32, nblk as i32, qk_dim as i32),
        ).unwrap();
        f("qsa_topk_b").launch(
            LaunchConfig { grid_dim: (n as u32, 1, 1), block_dim: (1024, 1, 1), shared_mem_bytes: 0 },
            (*sel_ref_d.device_ptr() as u64, *pos_ref_d.device_ptr() as u64, *scores_d.device_ptr() as u64,
             0u64, 0u64, 0u64, *params_d.device_ptr() as u64, nblk as i32, pos_start as i32),
        ).unwrap();
    }
    dev.synchronize().unwrap();
    let sel_ref = dev.dtoh_sync_copy(&sel_ref_d).unwrap();
    let pos_ref = dev.dtoh_sync_copy(&pos_ref_d).unwrap();

    // 2. AttnEx exact streaming (`group_sz = 1`) — MUST be 100% BIT-IDENTICAL to reference!
    let sel_g1_d = dev.alloc_zeros::<i32>(n * sel_max).unwrap();
    let pos_g1_d = dev.alloc_zeros::<i32>(n).unwrap();
    unsafe {
        f("qsa_adindex_fused_topk_b").launch(
            LaunchConfig { grid_dim: (n as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
            (*sel_g1_d.device_ptr() as u64, *pos_g1_d.device_ptr() as u64, *qk_d.device_ptr() as u64,
             *blk_d.device_ptr() as u64, *params_d.device_ptr() as u64,
             pos_start as i32, n as i32, nblk as i32, qk_dim as i32, 1i32),
        ).unwrap();
    }
    dev.synchronize().unwrap();
    let sel_g1 = dev.dtoh_sync_copy(&sel_g1_d).unwrap();
    let pos_g1 = dev.dtoh_sync_copy(&pos_g1_d).unwrap();
    assert_eq!(pos_g1, pos_ref, "AttnEx G=1 pos_sel diverged from reference!");
    for t in 0..n {
        let ns = (pos_ref[t] + 1) as usize;
        assert_eq!(
            &sel_g1[t * sel_max..t * sel_max + ns],
            &sel_ref[t * sel_max..t * sel_max + ns],
            "AttnEx G=1 selection list diverged at query t={t}"
        );
    }

    // 3. ADIndex (`group_sz = 16`) — verify strict causality, sortedness, AND 100% needle recall!
    let sel_g16_d = dev.alloc_zeros::<i32>(n * sel_max).unwrap();
    let pos_g16_d = dev.alloc_zeros::<i32>(n).unwrap();
    unsafe {
        f("qsa_adindex_fused_topk_b").launch(
            LaunchConfig { grid_dim: (n.div_ceil(16) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
            (*sel_g16_d.device_ptr() as u64, *pos_g16_d.device_ptr() as u64, *qk_d.device_ptr() as u64,
             *blk_d.device_ptr() as u64, *params_d.device_ptr() as u64,
             pos_start as i32, n as i32, nblk as i32, qk_dim as i32, 16i32),
        ).unwrap();
    }
    dev.synchronize().unwrap();
    let sel_g16 = dev.dtoh_sync_copy(&sel_g16_d).unwrap();
    let pos_g16 = dev.dtoh_sync_copy(&pos_g16_d).unwrap();
    for t in 0..n {
        let pc = (pos_start + t + 1) as i32;
        let ns = (pos_g16[t] + 1) as usize;
        assert!(ns <= sel_max && ns >= (topk - 4) * ratio, "query {t} nsel={ns} out of expected range");
        let row = &sel_g16[t * sel_max..t * sel_max + ns];
        assert!(row.windows(2).all(|w| w[0] < w[1]), "query {t} selection not strictly ascending");
        assert!(*row.last().unwrap() < pc, "query {t} violated causality (max={} >= pc={pc})", row.last().unwrap());
    }
    // Planted needles MUST be selected for their target queries (100% NIAH recall!).
    let r5 = &sel_g16[5 * sel_max..5 * sel_max + (pos_g16[5] + 1) as usize];
    let r29 = &sel_g16[29 * sel_max..29 * sel_max + (pos_g16[29] + 1) as usize];
    assert!(r5.contains(&((needle0 * ratio) as i32)), "ADIndex G=16 missed planted needle0!");
    assert!(r29.contains(&((needle1 * ratio) as i32)), "ADIndex G=16 missed planted needle1!");
    crate::reprintln!("[qsa-adindex test] G=1 BIT-EXACT PASS (32x2508 blks), G=16 causal+sorted+100% NIAH needle recall PASS!");
}

// Adapted from upstream's qsa_direct_tc_k8v4_and_sealkv_parity. Model-free and single-rank,
// with the production sink, seal lag, sub-chunk write, and a nonzero physical slot.
#[test]
#[ignore = "requires an idle CUDA device"]
fn qsa_direct_tc_sealkv_window_parity() {
    use cudarc::driver::{CudaDevice, LaunchAsync, LaunchConfig};
    use cudarc::nvrtc::Ptx;
    use half::bf16;

    let dev = CudaDevice::new(0).expect("CUDA device");
    let module = "gpu_batch_qsa_direct_t";
    let fnames = [
        "write_kv_prefill_sealkv_b", "sealkv_seal_blocks_k4v2_b", "sealkv_seal_blocks_k2v2_b",
        "dequant_kv_sealkv_k4v2_b", "dequant_kv_sealkv_k2v2_b", "gqa_attn_sel_prefill_tc",
        "gqa_attn_sel_prefill_tc_sealkv_k4v2", "gqa_attn_sel_prefill_tc_sealkv_k2v2",
    ];
    dev.load_ptx(Ptx::from_src(crate::ptx_embed::GPU_BATCH), module, &fnames).unwrap();
    let f = |name| dev.get_func(module, name).unwrap();
    let (nh, nkv, hd) = (16usize, 2usize, 256usize);
    let (slot, slots) = (1usize, 2usize);
    let nsub = hd / 128;
    let nh_packed = pack_nh(nh, hd, nkv);
    let scale = 1.0 / (hd as f32).sqrt();
    let sparse_switch = 2051;
    let windows = [1024, 1024, 16, 64, 64];
    let seq_len = windows.iter().sum::<usize>();
    let max_blocks = sealkv_max_blocks(seq_len);
    let lut = dev.htod_sync_copy(&crate::ergo::model::kv::build_sealkv_lut1024_f16()).unwrap();

    let mut rng = 0x1234_5678_9abc_def0u64;
    let mut input = |len| {
        let rows: Vec<bf16> = (0..len).map(|_| {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            bf16::from_f32(((rng >> 40) as f32 * (1.0 / 16777216.0) - 0.5) * 1.2)
        }).collect();
        dev.htod_sync_copy(&rows).unwrap()
    };
    let k = input(seq_len * nkv * hd);
    let v = input(seq_len * nkv * hd);

    for (seal_k, dq_k, direct_k, blk_bytes) in [
        ("sealkv_seal_blocks_k4v2_b", "dequant_kv_sealkv_k4v2_b", "gqa_attn_sel_prefill_tc_sealkv_k4v2", SEALKV_K4V2_BLK_BYTES),
        ("sealkv_seal_blocks_k2v2_b", "dequant_kv_sealkv_k2v2_b", "gqa_attn_sel_prefill_tc_sealkv_k2v2", SEALKV_K2V2_BLK_BYTES),
    ] {
        let k_sink = dev.alloc_zeros::<bf16>(slots * nkv * SEALKV_SINK_CAP * hd).unwrap();
        let v_sink = dev.alloc_zeros::<bf16>(slots * nkv * SEALKV_SINK_CAP * hd).unwrap();
        let k_tail = dev.alloc_zeros::<bf16>(slots * nkv * SEALKV_TAIL_CAP * hd).unwrap();
        let v_tail = dev.alloc_zeros::<bf16>(slots * nkv * SEALKV_TAIL_CAP * hd).unwrap();
        let sealed = dev.alloc_zeros::<u8>(slots * nkv * max_blocks * nsub * blk_bytes).unwrap();
        let ends = dev.htod_sync_copy(&[SEALKV_SINK_CAP as i32; 2]).unwrap();
        let desc = dev.htod_sync_copy(&[
            d(&k_sink), d(&v_sink), d(&k_tail), d(&v_tail),
            d(&sealed), d(&ends), d(&lut), max_blocks as u64,
        ]).unwrap();
        let mut start = 0;
        let mut seal_end = SEALKV_SINK_CAP;
        let mut compared = 0;
        for n in windows {
            let end = start + n;
            let offset = (start * nkv * hd * 2) as u64;
            unsafe {
                f("write_kv_prefill_sealkv_b").launch(
                    LaunchConfig { grid_dim: ((n * nkv * nsub) as u32, 1, 1), block_dim: (32, 1, 1), shared_mem_bytes: 0 },
                    (d(&desc), d(&k) + offset, d(&v) + offset, slot as i32, nkv as i32, hd as i32, n as i32, start as i32),
                ).unwrap();
                let target = sealkv_target_end(end);
                if target > seal_end {
                    let first_blk = (seal_end - SEALKV_SINK_CAP) / SEALKV_BLK_TOKENS;
                    let count = (target - seal_end) / SEALKV_BLK_TOKENS;
                    f(seal_k).launch(
                        LaunchConfig { grid_dim: (count as u32, (nkv * nsub) as u32, 32), block_dim: (64, 1, 1), shared_mem_bytes: 0 },
                        (d(&desc), slot as i32, nkv as i32, hd as i32, first_blk as i32, count as i32),
                    ).unwrap();
                    seal_end = target;
                }
            }
            start = end;
            if end <= sparse_switch {
                continue;
            }

            let q = input(n * nh * hd);
            let kdq = dev.alloc_zeros::<bf16>(nkv * end * hd).unwrap();
            let vdq = dev.alloc_zeros::<bf16>(nkv * end * hd).unwrap();
            let out_ref = dev.alloc_zeros::<bf16>(n * nh * hd).unwrap();
            let out_direct = dev.alloc_zeros::<bf16>(n * nh * hd).unwrap();
            let sel_max = sparse_switch;
            let mut rows = vec![-1i32; n * sel_max];
            let mut positions = Vec::with_capacity(n);
            for col in 0..n {
                let last = end - n + col;
                let mut selected = vec![0, 17, SEALKV_SINK_CAP - 1, seal_end - 1, seal_end];
                selected.extend((SEALKV_SINK_CAP..seal_end).step_by(19));
                selected.extend(last - 31..=last);
                selected.sort_unstable();
                selected.dedup();
                assert!(selected.len() <= sel_max && selected.last() == Some(&last));
                positions.push((selected.len() - 1) as i32);
                for (j, pos) in selected.into_iter().enumerate() {
                    rows[col * sel_max + j] = pos as i32;
                }
            }
            let sel = dev.htod_sync_copy(&rows).unwrap();
            let pos_sel = dev.htod_sync_copy(&positions).unwrap();
            let tc = LaunchConfig { grid_dim: ((n * nkv) as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
            unsafe {
                f(dq_k).launch(
                    LaunchConfig { grid_dim: ((end.div_ceil(4) * nkv * nsub) as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 },
                    (d(&kdq), d(&vdq), d(&desc), slot as i32, nkv as i32, hd as i32, end as i32, 0i32, end as i32, seal_end as i32),
                ).unwrap();
                f("gqa_attn_sel_prefill_tc").launch(tc,
                    (d(&out_ref), d(&q), d(&kdq), d(&vdq), end as i32, nh_packed, fbits(scale),
                        n as i32, d(&sel), d(&pos_sel), sel_max as i32),
                ).unwrap();
                f(direct_k).launch(tc,
                    (d(&out_direct), d(&q), d(&desc), slot as i32, nh_packed, fbits(scale),
                        n as i32, d(&sel), d(&pos_sel), sel_max as i32, seal_end as i32),
                ).unwrap();
            }
            dev.synchronize().unwrap();
            let reference = dev.dtoh_sync_copy(&out_ref).unwrap();
            let direct = dev.dtoh_sync_copy(&out_direct).unwrap();
            let (mut sq_err, mut sq_ref, mut max_err) = (0.0f64, 0.0f64, 0.0f64);
            for (a, b) in reference.iter().zip(&direct) {
                let (a, b) = (f64::from(a.to_f32()), f64::from(b.to_f32()));
                assert!(a.is_finite() && b.is_finite(), "{direct_k} produced non-finite output at end={end}");
                let err = (a - b).abs();
                max_err = max_err.max(err);
                sq_err += err * err;
                sq_ref += a * a;
            }
            let rel_l2 = (sq_err / sq_ref).sqrt();
            assert!(max_err <= 0.015 && rel_l2 <= 0.03, "{direct_k} end={end} max_abs={max_err:.6} rel_l2={rel_l2:.6}");
            eprintln!("[qsa-direct-tc test] {direct_k} end={end} max_abs={max_err:.6} rel_l2={rel_l2:.6} PASS");
            compared += 1;
        }
        assert_eq!(compared, 3);
    }
}
