//! Reproducible multivariate normal parametric bootstrap.
use super::*;
#[derive(Debug, PartialEq)]
pub struct Interval {
    pub low: f64,
    pub median: f64,
    pub high: f64,
}
fn uniform(seed: &mut u64) -> f64 {
    *seed = seed.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *seed;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    (((z ^ (z >> 31)) >> 12) as f64 + 0.5) / 4503599627370496.
}
/// Lower triangular covariance factor, full square storage. Any failed replication aborts.
pub fn intervals(
    mean: &[f64],
    factor: &[f64],
    draws: usize,
    level: f64,
    seed: u64,
    workers: usize,
    stat: impl Fn(&[f64]) -> Result<Vec<f64>> + Sync,
) -> Result<Vec<Interval>> {
    let n = mean.len();
    require(
        n > 0
            && finite(mean)
            && factor.len() == n * n
            && finite(factor)
            && draws > 1
            && level > 0.
            && level < 1.
            && workers > 0
            && (0..n * n).all(|k| k % n <= k / n || factor[k] == 0.),
    )?;
    let mut rows = vec![Vec::new(); draws];
    let chunk =
        draws.div_ceil(workers.min(std::thread::available_parallelism().map_or(1, usize::from)));
    let run = &stat;
    std::thread::scope(|scope| -> Result<()> {
        let mut handles = vec![];
        for (block, part) in rows.chunks_mut(chunk).enumerate() {
            handles.push(scope.spawn(move || -> Result<()> {
                let mut z = vec![0.; n];
                let mut theta = z.clone();
                for (index, row) in part.iter_mut().enumerate() {
                    let mut state = seed.wrapping_add(
                        ((block * chunk + index) as u64).wrapping_mul(0xd1342543de82ef95),
                    );
                    for v in &mut z {
                        *v = (-2. * uniform(&mut state).ln()).sqrt()
                            * (std::f64::consts::TAU * uniform(&mut state)).cos()
                    }
                    for i in 0..n {
                        theta[i] = mean[i] + dot(&factor[i * n..][..i + 1], &z)
                    }
                    *row = run(&theta)?;
                    require(!row.is_empty() && finite(row))?
                }
                Ok(())
            }))
        }
        for h in handles {
            h.join().map_err(|_| "bootstrap worker panicked")??
        }
        Ok(())
    })?;
    let k = rows[0].len();
    require(rows.iter().all(|r| r.len() == k))?;
    let mut col = vec![0.; draws];
    let mut result = vec![];
    for j in 0..k {
        for (v, r) in col.iter_mut().zip(&rows) {
            *v = r[j]
        }
        col.sort_unstable_by(f64::total_cmp);
        let quantile = |p: f64| {
            let x = p * (draws - 1) as f64;
            let i = x as usize;
            col[i] + x.fract() * (col[(i + 1).min(draws - 1)] - col[i])
        };
        result.push(Interval {
            low: quantile((1. - level) / 2.),
            median: quantile(0.5),
            high: quantile((1. + level) / 2.),
        })
    }
    Ok(result)
}

/// Full-storage lower factor for a positive-definite covariance or weight matrix.
pub fn cholesky(matrix: &[f64], n: usize) -> Result<Vec<f64>> {
    require(n > 0 && n.checked_mul(n) == Some(matrix.len()) && finite(matrix))?;
    let mut l = vec![0.; matrix.len()];
    for i in 0..n {
        for j in 0..=i {
            let a = matrix[i * n + j];
            let b = matrix[j * n + i];
            require((a - b).abs() <= 1e-10 * (1. + a.abs().max(b.abs())))?;
            let v = (a + b) * 0.5 - dot(&l[i * n..][..j], &l[j * n..][..j]);
            l[i * n + j] = if i == j {
                if v <= 0. {
                    return Err("matrix is not positive definite");
                }
                v.sqrt()
            } else {
                v / l[j * n + j]
            }
        }
    }
    require(finite(&l))?;
    Ok(l)
}
