//! Binary transport is outside the timed region. Each invocation measures one kernel.
use mergersim_core::kernel::{integrate, logit_residuals, residual};
use std::{hint::black_box, time::Instant};

struct Market<'a> {
    mass: &'a [f64],
    mu: &'a [f64],
    observed: &'a [f64],
    initial: &'a [f64],
}

fn measure(mut run: impl FnMut(&mut [f64]), n: usize) {
    let mut out = vec![0.; n];
    let mut times = [0.; 9];
    run(&mut out);
    for time in &mut times {
        let start = Instant::now();
        run(black_box(&mut out));
        black_box(&out);
        *time = start.elapsed().as_secs_f64() * 1000.;
    }
    assert!(out.iter().all(|v| v.is_finite()));
    let bytes: Vec<_> = out.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write("target/rust.bin", bytes).unwrap();
    println!("{times:?}");
}

fn main() {
    let name = std::env::args().nth(1).unwrap();
    let bytes = std::fs::read(format!("target/{name}.bin")).unwrap();
    let values: Vec<_> = bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|x| f64::from_le_bytes(*x))
        .collect();
    let mut data = &values[..];
    if name == "local" {
        let mut columns = vec![];
        let mut length = 0;
        let mut counts = vec![];
        while !data.is_empty() {
            let n = *data.split_off_first().unwrap() as usize;
            let scale = *data.split_off_first().unwrap();
            let values = data.split_off(..n).unwrap();
            let firms: Vec<_> = data
                .split_off(..n)
                .unwrap()
                .iter()
                .map(|&f| f as usize)
                .collect();
            counts.resize(counts.len().max(n), 0);
            columns.push((scale, values, firms));
            length += n * 2;
        }
        let prepared: Vec<_> = columns
            .iter()
            .map(|(s, x, f)| {
                (
                    *s,
                    x.len(),
                    mergersim_core::blp::LocalColumn::new(x, f).unwrap(),
                )
            })
            .collect();
        measure(
            |output| {
                for _ in 0..64 {
                    let mut out = black_box(&mut *output);
                    for (scale, n, column) in &prepared {
                        let row = out.split_off_mut(..2 * n).unwrap();
                        column.counts(*scale, &mut counts, row).unwrap();
                    }
                }
            },
            length,
        );
    } else if name == "grouped" {
        let n = *data.split_off_first().unwrap() as usize;
        let firms = *data.split_off_first().unwrap() as usize;
        let ends: Vec<_> = data
            .split_off(..firms)
            .unwrap()
            .iter()
            .map(|&x| x as usize)
            .collect();
        let q = data.split_off(..n).unwrap();
        measure(
            |out| logit_residuals(q, &ends, 1., data, out).unwrap(),
            data.len(),
        );
    } else if name == "dense" {
        let n = *data.split_off_first().unwrap() as usize;
        let q = data.split_off(..n).unwrap();
        let a = data.split_off(..n * n).unwrap();
        assert_eq!(data.len(), n * 10000);
        measure(
            |out| {
                for (m, y) in data.chunks_exact(n).zip(out.chunks_exact_mut(n)) {
                    residual(a, m, q, y);
                }
            },
            data.len(),
        );
    } else {
        assert_eq!(name, "panel");
        let mut markets = vec![];
        let mut count = 0;
        let mut max_n = 0;
        while !data.is_empty() {
            let n = *data.split_off_first().unwrap() as usize;
            let r = *data.split_off_first().unwrap() as usize;
            count += n;
            max_n = max_n.max(n);
            markets.push(Market {
                mass: data.split_off(..r).unwrap(),
                mu: data.split_off(..r * n).unwrap(),
                observed: data.split_off(..n).unwrap(),
                initial: data.split_off(..n).unwrap(),
            });
        }
        let mut shares = vec![0.; max_n];
        measure(
            |mut out| {
                for market in &markets {
                    let n = market.observed.len();
                    let base = out.split_off_mut(..n).unwrap();
                    base.copy_from_slice(market.initial);
                    for _ in 0..16 {
                        integrate(market.mu, base, market.mass, &mut shares[..n]);
                        for i in 0..n {
                            base[i] *= market.observed[i] / shares[i];
                        }
                    }
                }
            },
            count,
        );
    }
}
