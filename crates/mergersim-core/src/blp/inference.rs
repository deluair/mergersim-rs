//! Sandwich inference from the linearization of the reduced GMM moments.
use super::*;
use nalgebra::{DMatrix as Matrix, DVector as Vector};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Variance {
    Hc0,
    Hc1,
    Hc2,
    Hc3,
    Crv1,
    Crv2,
    Crv3,
    /// Bartlett weights on market totals in caller-supplied chronological order.
    Hac(usize),
}

#[derive(Debug)]
pub struct Sandwich {
    pub covariance: Vec<f64>,
    pub standard_errors: Vec<f64>,
    pub clusters: usize,
}

fn cutoff(values: &[f64], rows: usize, cols: usize) -> f64 {
    values[0] * (rows.max(cols) as f64 * f64::EPSILON).max(1e-12)
}

pub(super) fn identified(j: &[f64], rows: usize, cols: usize) -> Result<Vec<f64>> {
    let s = Matrix::from_row_slice(rows, cols, j)
        .svd(false, false)
        .singular_values;
    if s[cols - 1] <= cutoff(s.as_slice(), rows, cols) {
        return Err("rank deficient moment Jacobian");
    }
    Ok(s.as_slice().to_vec())
}

/// Orthonormal basis for the instrument space scaled to Z'Z/N = I.
/// Drops redundant directions. Returns the row-major basis and effective rank.
pub fn instrument_basis(z: &[f64], rows: usize) -> Result<(Vec<f64>, usize)> {
    require(rows > 0 && !z.is_empty() && z.len().is_multiple_of(rows) && finite(z))?;
    let cols = z.len() / rows;
    let svd = Matrix::from_row_slice(rows, cols, z).svd(true, false);
    let tol = cutoff(svd.singular_values.as_slice(), rows, cols);
    let rank = svd.rank(tol);
    if rank == 0 {
        return Err("zero instrument rank");
    }
    let basis = svd.u.unwrap().columns(0, rank).transpose() * (rows as f64).sqrt();
    Ok((basis.as_slice().to_vec(), rank))
}

// Factor the weighted least-squares problem directly instead of squaring
// its condition number in normal equations. A positive ridge appends sqrt(ridge) I.
pub(super) fn least_squares(
    root: &Matrix<f64>,
    j: &[f64],
    g: &[f64],
    n: usize,
    random: usize,
    ridge: f64,
) -> Result<Vec<f64>> {
    let m = g.len();
    let mut a = (root * Matrix::from_row_slice(m, n, j)).resize(m + n, n, 0.);
    let mut rhs = Vector::zeros(m + n);
    rhs.rows_mut(0, m)
        .copy_from(&(-root * Vector::from_column_slice(g)));
    for i in 0..n {
        a[(m + i, i)] = if i < random { ridge } else { ridge.min(1e-7) }.sqrt();
    }
    let svd = a.svd(true, true);
    let tol = cutoff(svd.singular_values.as_slice(), m + n, n);
    if svd.rank(tol) < n {
        return Err("rank deficient least squares system");
    }
    Ok(svd.solve(&rhs, tol)?.as_slice().to_vec())
}

impl Problem {
    pub(super) fn weight_root(&self, m: usize) -> Result<Matrix<f64>> {
        if self.weight.is_empty() {
            Ok(Matrix::identity(m, m))
        } else {
            Ok(Matrix::from_row_slice(m, m, &bootstrap::cholesky(&self.weight, m)?).transpose())
        }
    }
    /// Fixed-weight, uncentered sandwich. Use the weight from the actual fit.
    /// Product blocks include both structural errors when estimating supply.
    pub fn sandwich(&self, t: &[f64], survey: &[f64], kind: Variance) -> Result<Sandwich> {
        use Variance::*;
        let (b, c, u, v, n) = self.dims()?;
        let k = t.len();
        let groups = self.markets.len();
        let product = matches!(kind, Hc0 | Hc1 | Hc2 | Hc3);
        require(k == self.random + b + c && (product || groups > 1))?;
        let lags = if let Hac(q) = kind {
            require(q < groups)?;
            q
        } else {
            0
        };
        let state = self.state(t)?;
        let m = state.mom.len();
        let micro = m - u - v;
        require(m >= k && survey.len() == micro * micro)?;
        if micro > 0 {
            bootstrap::cholesky(survey, micro)?;
        }
        let root = self.weight_root(m)?;
        let g = self.reduced_jacobian(t)?;
        let svd = (&root * Matrix::from_row_slice(m, k, &g)).svd(true, true);
        let tol = cutoff(svd.singular_values.as_slice(), m, k);
        if svd.rank(tol) < k {
            return Err("rank deficient weighted GMM Jacobian");
        }
        let influence = svd.pseudo_inverse(tol)? * root;
        let width = if v > 0 { 2 } else { 1 };
        let mut z = Matrix::zeros(m, n * width);
        let mut offsets = vec![0];
        let mut row = 0;
        for market in &self.markets {
            for j in 0..market.p.len() {
                for a in 0..u {
                    z[(a, row)] = market.zd[j * u + a] / n as f64;
                }
                for a in 0..v {
                    z[(u + a, row + 1)] = market.zs[j * v + a] / n as f64;
                }
                row += width;
                if product {
                    offsets.push(row);
                }
            }
            if !product {
                offsets.push(row);
            }
        }
        let map = &influence * z;
        let errors = |e: Vec<f64>| {
            if width == 2 {
                e
            } else {
                e.into_iter().step_by(2).collect()
            }
        };
        let residuals = Vector::from_vec(errors(state.errors));
        let adjustment = matches!(kind, Hc2 | Hc3 | Crv2 | Crv3);
        let derivative =
            if adjustment && width == 1 && self.markets.iter().all(|m| m.mass.len() == 1) {
                let mut de = Vec::with_capacity(n * k);
                for market in &self.markets {
                    for (j, p) in market.p.iter().enumerate() {
                        for a in 0..self.random {
                            de.push(p * market.income[a] - market.tastes[j * self.random + a]);
                        }
                        de.extend(market.x[j * b..][..b].iter().map(|v| -v));
                    }
                }
                Some(Matrix::from_row_slice(n, k, &de))
            } else if adjustment {
                let de = jacobian(t, |x| Ok(errors(self.state(x)?.errors)))?;
                Some(Matrix::from_row_slice(n * width, k, &de))
            } else {
                None
            };
        let gram = &map * map.transpose();
        let mut scores = Matrix::zeros(k, offsets.len() - 1);
        for (i, range) in offsets.windows(2).enumerate() {
            let (start, len) = (range[0], range[1] - range[0]);
            let block = map.columns(start, len);
            let mut e = residuals.rows(start, len).into_owned();
            if let Some(ref de) = derivative {
                let d = de.rows(start, len);
                if matches!(kind, Hc2 | Crv2) {
                    // Diagonal block of (I-H)(I-H)' for an oblique GMM projection.
                    let h = d * block;
                    let id = Matrix::identity(len, len);
                    let r = id - &h - h.transpose() + d * &gram * d.transpose();
                    let eig = r.symmetric_eigen();
                    if eig.eigenvalues.min() <= 1e-12 {
                        return Err("singular HC2/CRV2 residual block");
                    }
                    let q = eig.eigenvectors;
                    e = &q * (q.transpose() * e).component_div(&eig.eigenvalues.map(f64::sqrt));
                } else {
                    // Woodbury reduces a whole market deletion to a parameter-size solve.
                    let deletion = Matrix::identity(k, k) - block * d;
                    let rhs = block * &e;
                    let lu = deletion.clone().full_piv_lu();
                    if lu.u().diagonal().abs().min() <= 1e-12 {
                        return Err("singular HC3/CRV3 residual block");
                    }
                    let change = lu.solve(&rhs).ok_or("singular HC3/CRV3 residual block")?;
                    require((&deletion * &change - &rhs).amax() <= 1e-11 * (1. + rhs.amax()))?;
                    e += d * change;
                }
            }
            scores.set_column(i, &(block * e));
        }
        let mut cov = &scores * scores.transpose();
        for lag in 1..=lags {
            let cross =
                scores.columns(lag, groups - lag) * scores.columns(0, groups - lag).transpose();
            cov += (&cross + cross.transpose()) * (1. - lag as f64 / (lags + 1) as f64);
        }
        match kind {
            Hc1 => {
                require(n * width > k)?;
                cov *= (n * width) as f64 / (n * width - k) as f64;
            }
            Crv1 => cov *= groups as f64 / (groups - 1) as f64,
            _ => {}
        }
        if micro > 0 {
            let a = influence.columns(u + v, micro);
            cov += a * Matrix::from_row_slice(micro, micro, survey) * a.transpose();
        }
        require(finite(cov.as_slice()) && cov.diagonal().min() >= 0.)?;
        Ok(Sandwich {
            standard_errors: cov.diagonal().iter().map(|x| x.sqrt()).collect(),
            covariance: cov.transpose().as_slice().to_vec(),
            clusters: scores.ncols(),
        })
    }
}
