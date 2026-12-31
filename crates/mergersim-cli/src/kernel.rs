use mergersim_core::kernel::residual;
use std::{hint::black_box, time::Instant};
fn main() {
    let n = 150;
    let bytes =
        std::fs::read("target/workload.bin").expect("run benchmarks/check.py to prepare inputs");
    assert_eq!(bytes.len(), 8 * (n + n * n + 10000 * n));
    let values: Vec<_> = bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|x| f64::from_ne_bytes(*x))
        .collect();
    let (q, rest) = values.split_at(n);
    let (a, margins) = rest.split_at(n * n);
    let mut out = vec![0.; n];
    let mut times = vec![];
    let mut checksum = 0.;
    for trial in 0..10 {
        let start = Instant::now();
        checksum = 0.;
        for m in margins.chunks_exact(n) {
            residual(black_box(a), m, q, &mut out);
            checksum += black_box(&out).iter().sum::<f64>()
        }
        let elapsed = start.elapsed().as_secs_f64();
        if trial > 0 {
            times.push(elapsed)
        }
    }
    println!("{{\"times\":{times:?},\"checksum\":{checksum}}}")
}
