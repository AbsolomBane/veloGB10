//! The gate/up element width and the live row count are separate CUDA inputs.

fn gate_mul_emul(y_gu: &[f32], entries: usize, rows_per_entry: usize, width: usize) -> Vec<f32> {
    (0..entries * rows_per_entry * width)
        .map(|i| {
            let row = i / width;
            let col = i - row * width;
            let g = y_gu[row * 2 * width + col];
            let u = y_gu[row * 2 * width + width + col];
            g / (1.0 + (-g).exp()) * u
        })
        .collect()
}

#[test]
fn gate_mul_writes_every_grouped_row_using_per_token_width() {
    let gate = 0.25f32;
    let scale = gate / (1.0 + (-gate).exp());
    for width in [512, 640] {
        for rows_per_expert in [1, 2, 3, 4, 8] {
            let experts = 8;
            let rows = experts * rows_per_expert;
            let mut gate_up = Vec::with_capacity(rows * 2 * width);
            for row in 0..rows {
                gate_up.extend(std::iter::repeat_n(gate, width));
                gate_up.extend((row * width..(row + 1) * width).map(|i| (i % 251) as f32));
            }
            let grouped = gate_mul_emul(&gate_up, experts, rows_per_expert, width);
            let compact = gate_mul_emul(&gate_up, rows, 1, width);
            assert_eq!(grouped, compact);
            assert_eq!(grouped.len(), rows * width);
            for (i, value) in grouped.into_iter().enumerate() {
                let expected = scale * (i % 251) as f32;
                assert_eq!(value.to_bits(), expected.to_bits(), "width {width}, row {}", i / width);
            }
        }
    }
}

#[test]
fn gate_mul_launchers_distinguish_expert_counts_from_row_counts() {
    let grouped = include_str!("moe.rs");
    let compact = include_str!("prefill_moe.rs");
    let fp4l = include_str!("fp4l_fwd/moe.rs");
    let kernel = include_str!("../../kernels/exl3_bench/03_gdn_router_dhead.cuh");
    assert!(kernel.contains("(*entries) * rows_per_entry * row_width"));
    assert!(kernel.contains("const long long row = i / row_width"));
    let grouped_args = "(&mut sc.din, &sc.ygu, mi as i64, &sc.esel, m as i32)";
    let compact_args = "(&mut psc.din, &psc.ygu, mi as i64, &psc.moerows, 1i32)";
    assert_eq!(grouped.matches(grouped_args).count(), 2);
    assert_eq!(compact.matches(compact_args).count(), 2);
    assert!(fp4l.contains(grouped_args) && fp4l.contains(compact_args));
}
