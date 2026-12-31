//! Differentiated-product merger analysis. Matrices are row-major.
pub mod blp;
pub mod bootstrap;
mod demand;
mod equilibrium;
pub mod kernel;
pub use demand::*;
pub use equilibrium::*;
pub type Result<T> = std::result::Result<T, &'static str>;
fn require(ok: bool) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err("invalid dimensions, domain or nonfinite input")
    }
}
fn finite(x: &[f64]) -> bool {
    x.iter().all(|v| v.is_finite())
}
fn positive(x: &[f64]) -> bool {
    finite(x) && x.iter().all(|&v| v > 0.)
}
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
fn norm(a: &[f64]) -> f64 {
    a.iter().fold(0f64, |m, v| m.max(v.abs()))
}
// Partial pivot elimination with multiple right hand sides.
fn solve(mut a: Vec<f64>, mut b: Vec<f64>, n: usize) -> Result<Vec<f64>> {
    require(n > 0 && a.len() == n * n && b.len().is_multiple_of(n) && finite(&a) && finite(&b))?;
    let m = b.len() / n;
    for k in 0..n {
        let r = (k..n)
            .max_by(|i, j| a[i * n + k].abs().total_cmp(&a[j * n + k].abs()))
            .unwrap();
        if a[r * n + k].abs() < 1e-15 {
            return Err("singular system");
        }
        for j in k..n {
            a.swap(k * n + j, r * n + j)
        }
        for j in 0..m {
            b.swap(k * m + j, r * m + j)
        }
        for i in k + 1..n {
            let f = a[i * n + k] / a[k * n + k];
            for j in k + 1..n {
                a[i * n + j] -= f * a[k * n + j]
            }
            for j in 0..m {
                b[i * m + j] -= f * b[k * m + j]
            }
        }
    }
    for i in (0..n).rev() {
        for j in 0..m {
            for k in i + 1..n {
                b[i * m + j] -= a[i * n + k] * b[k * m + j]
            }
            b[i * m + j] /= a[i * n + i]
        }
    }
    require(finite(&b))?;
    Ok(b)
}
fn jacobian(x: &[f64], f: impl Fn(&[f64]) -> Result<Vec<f64>>) -> Result<Vec<f64>> {
    let mut y = x.to_vec();
    let mut out = vec![];
    for j in 0..x.len() {
        let h = 6e-6 * x[j].abs().max(1.);
        y[j] = x[j] + h;
        let u = f(&y);
        y[j] = x[j] - h;
        let d = f(&y);
        y[j] = x[j];
        let (u, d, w) = match (u, d) {
            (Ok(u), Ok(d)) => (u, d, 2. * h),
            (Ok(u), Err(_)) => (u, f(x)?, h),
            (Err(_), Ok(d)) => (f(x)?, d, h),
            _ => return Err("derivative outside domain"),
        };
        out.resize(u.len() * x.len(), 0.);
        for i in 0..u.len() {
            out[i * x.len() + j] = (u[i] - d[i]) / w
        }
    }
    require(finite(&out))?;
    Ok(out)
}
