//! Joint random coefficients demand and marginal cost estimation.
use super::*;
mod inference;
pub use inference::*;
/// Agent-specific survey weights and statistics. Cells include the outside good last.
/// Second-choice cells use `[agent,first,second]`, first-choice cells `[agent,first]`.
#[derive(Clone, Debug)]
pub struct Micro {
    pub second: bool,
    pub weights: Vec<f64>,
    pub values: Vec<f64>,
    pub target: f64,
}
#[derive(Clone, Debug)]
pub struct Data {
    pub p: Vec<f64>,
    pub s: Vec<f64>,
    pub h: Vec<f64>,
    pub x: Vec<f64>,
    pub cost_x: Vec<f64>,
    pub zd: Vec<f64>,
    pub zs: Vec<f64>,
    pub mass: Vec<f64>,
    /// `[agent,parameter]` loadings on the positive price coefficient.
    pub income: Vec<f64>,
    /// `[agent,product,parameter]` random taste and demographic interactions.
    pub tastes: Vec<f64>,
    pub micro: Vec<Micro>,
}
#[derive(Clone, Copy, Debug)]
pub enum Strategy {
    Nested,
    Mpec,
}
pub struct Problem {
    pub markets: Vec<Data>,
    pub random: usize,
    pub log_cost: bool,
    /// Empty selects identity.
    pub weight: Vec<f64>,
}
#[derive(Debug)]
pub struct Fit {
    pub parameters: Vec<f64>,
    pub delta: Vec<f64>,
    pub moments: Vec<f64>,
    pub objective: Vec<f64>,
    pub feasibility: f64,
    /// Singular values of the reduced moment Jacobian, largest first.
    pub singular_values: Vec<f64>,
}
struct State {
    mom: Vec<f64>,
    eq: Vec<f64>,
    delta: Vec<f64>,
    errors: Vec<f64>,
}
impl Data {
    fn agents(&self, t: &[f64], delta: &[f64]) -> Result<Vec<Agent>> {
        let n = self.p.len();
        let k = t.len();
        let r = self.mass.len();
        require(
            n > 0
                && k > 0
                && r > 0
                && delta.len() == n
                && self.income.len() == r * k
                && self.tastes.len() == r * n * k
                && positive(&self.mass)
                && (self.mass.iter().sum::<f64>() - 1.).abs() < 1e-9
                && positive(&self.p),
        )?;
        (0..r)
            .map(|i| {
                let alpha = dot(t, &self.income[i * k..][..k]);
                require(positive(&[alpha]))?;
                let utility = (0..n)
                    .map(|j| delta[j] + dot(t, &self.tastes[(i * n + j) * k..][..k]))
                    .collect();
                Ok(Agent {
                    weight: self.mass[i],
                    alpha,
                    utility,
                })
            })
            .collect()
    }
    /// Mean utility excluding the complete price term.
    pub fn invert(&self, t: &[f64]) -> Result<Vec<f64>> {
        let n = self.p.len();
        let out = 1. - self.s.iter().sum::<f64>();
        require(self.s.len() == n && positive(&self.s) && out > 0.)?;
        let a = self.agents(t, &vec![0.; n])?;
        let log_s: Vec<_> = self.s.iter().map(|x| x.ln()).collect();
        let mut d: Vec<_> = log_s.iter().map(|x| x - out.ln()).collect();
        if a.len() == 1 {
            for (j, v) in d.iter_mut().enumerate() {
                *v += a[0].alpha * self.p[j] - a[0].utility[j];
            }
            require(finite(&d))?;
            return Ok(d);
        }
        let mut mu = Vec::with_capacity(n * a.len());
        let mut bounded = true;
        for agent in &a {
            for (u, p) in agent.utility.iter().zip(&self.p) {
                let index = u - agent.alpha * p;
                bounded &= index.abs() <= 300.;
                mu.push(index.exp());
            }
        }
        let mut v = vec![0.; n];
        let mut pred = vec![0.; n];
        let mut residual = |x: &[f64], r: &mut [f64]| -> Result<f64> {
            if bounded && x.iter().all(|v| v.abs() <= 300.) {
                for (v, x) in v.iter_mut().zip(x) {
                    *v = x.exp();
                }
                kernel::integrate(&mu, &v, &self.mass, &mut pred);
            } else {
                pred.fill(0.);
                for z in &a {
                    for j in 0..n {
                        v[j] = x[j] + z.utility[j] - z.alpha * self.p[j]
                    }
                    softmax(&mut v, true);
                    for j in 0..n {
                        pred[j] += z.weight * v[j]
                    }
                }
            }
            require(positive(&pred))?;
            for j in 0..n {
                r[j] = log_s[j] - pred[j].ln()
            }
            Ok(norm(r))
        };
        // SQUAREM-3 with a residual safeguard. Reject extrapolation outside
        // the log-share domain and retain two ordinary contraction steps.
        let mut r = vec![0.; n];
        let mut next = r.clone();
        let mut trial = r.clone();
        let mut curvature = r.clone();
        for _ in 0..10000 {
            if residual(&d, &mut r)? < 1e-12 {
                return Ok(d);
            }
            for j in 0..n {
                trial[j] = d[j] + r[j]
            }
            let err = residual(&trial, &mut next)?;
            if err < 1e-12 {
                return Ok(trial);
            }
            for j in 0..n {
                curvature[j] = next[j] - r[j]
            }
            let scale = (dot(&r, &r) / dot(&curvature, &curvature))
                .sqrt()
                .clamp(1., 1000.);
            for j in 0..n {
                trial[j] = d[j] + 2. * scale * r[j] + scale * scale * curvature[j];
                d[j] += r[j] + next[j];
            }
            if residual(&trial, &mut next).is_ok_and(|e| e < err) {
                for j in 0..n {
                    d[j] = trial[j] + next[j]
                }
            }
        }
        Err("BLP share contraction failed")
    }
    pub fn demand(&self, t: &[f64]) -> Result<Demand> {
        Ok(Demand::Mixed(self.agents(t, &self.invert(t)?)?))
    }
    fn survey(&self, a: &[Agent], m: &Micro) -> Result<f64> {
        let l = self.p.len() + 1;
        let width = if m.second { l } else { 1 };
        require(
            m.weights.len() == a.len() * l * width
                && m.values.len() == m.weights.len()
                && m.weights.iter().all(|x| *x >= 0.),
        )?;
        let (mut num, mut den) = (0., 0.);
        for (i, z) in a.iter().enumerate() {
            let mut index: Vec<_> = z
                .utility
                .iter()
                .zip(&self.p)
                .map(|(u, p)| u - z.alpha * p)
                .collect();
            index.push(0.);
            let mut v = index.clone();
            softmax(&mut v, false);
            for j in 0..l {
                // Avoid subtracting near-unit first-choice probabilities from one.
                let conditional = if m.second && v[j] > 0.5 {
                    let mut alt = index.clone();
                    alt[j] = f64::NEG_INFINITY;
                    softmax(&mut alt, false);
                    Some(alt)
                } else {
                    None
                };
                for k in 0..width {
                    if m.second && j == k {
                        continue;
                    }
                    let idx = (i * l + j) * width + k;
                    let w = z.weight
                        * v[j]
                        * m.weights[idx]
                        * if let Some(ref other) = conditional {
                            other[k]
                        } else if m.second {
                            v[k] / (1. - v[j])
                        } else {
                            1.
                        };
                    num += w * m.values[idx];
                    den += w
                }
            }
        }
        require(den > 0. && den.is_finite() && num.is_finite())?;
        Ok(num / den - m.target)
    }
}
impl Problem {
    fn dims(&self) -> Result<(usize, usize, usize, usize, usize)> {
        let d = self.markets.first().ok_or("no markets")?;
        let n = d.p.len();
        require(n > 0 && self.random > 0)?;
        let (b, c, u, v) = (
            d.x.len() / n,
            d.cost_x.len() / n,
            d.zd.len() / n,
            d.zs.len() / n,
        );
        let mut count = 0;
        for m in &self.markets {
            let j = m.p.len();
            require(
                j > 0
                    && m.s.len() == j
                    && positive(&m.s)
                    && m.s.iter().sum::<f64>() < 1.
                    && m.x.len() == j * b
                    && m.cost_x.len() == j * c
                    && m.zd.len() == j * u
                    && m.zs.len() == j * v
                    && u > 0
                    && (v > 0) == (c > 0),
            )?;
            if c > 0 {
                super::equilibrium::check(&m.h, j)?
            }
            count += j
        }
        Ok((b, c, u, v, count))
    }
    fn state(&self, x: &[f64]) -> Result<State> {
        let (b, c, u, v, count) = self.dims()?;
        let k = self.random;
        let l = k + b + c;
        require((x.len() == l || x.len() == l + count) && finite(x))?;
        let mut mom = vec![0.; u + v];
        let mut eq = vec![];
        let mut delta = vec![];
        let mut errors = vec![];
        for m in &self.markets {
            let n = m.p.len();
            let start = l + delta.len();
            let d = if x.len() == l {
                m.invert(&x[..k])?
            } else {
                x[start..start + n].to_vec()
            };
            let mut mc = vec![];
            if c > 0 || x.len() > l || !m.micro.is_empty() {
                let a = m.agents(&x[..k], &d)?;
                for micro in &m.micro {
                    mom.push(m.survey(&a, micro)?)
                }
                if c > 0 || x.len() > l {
                    let e = Demand::Mixed(a).evaluate(&m.p)?;
                    if c > 0 {
                        mc = super::equilibrium::costs(&m.p, &e, &m.h)?;
                    }
                    if x.len() > l {
                        eq.extend(e.q.iter().zip(&m.s).map(|(q, s)| q.ln() - s.ln()));
                    }
                }
            }
            for j in 0..n {
                let xi = d[j] - dot(&m.x[j * b..][..b], &x[k..k + b]);
                for (i, moment) in mom[..u].iter_mut().enumerate() {
                    *moment += xi * m.zd[j * u + i] / count as f64
                }
                let mut omega = 0.;
                if c > 0 {
                    omega = if self.log_cost { mc[j].ln() } else { mc[j] }
                        - dot(&m.cost_x[j * c..][..c], &x[k + b..l]);
                    for i in 0..v {
                        mom[u + i] += omega * m.zs[j * v + i] / count as f64
                    }
                }
                errors.extend([xi, omega])
            }
            delta.extend(d)
        }
        require(finite(&mom) && finite(&eq) && finite(&errors))?;
        Ok(State {
            mom,
            eq,
            delta,
            errors,
        })
    }
    pub fn moments(&self, t: &[f64]) -> Result<Vec<f64>> {
        Ok(self.state(t)?.mom)
    }
    fn weight_vec(&self, g: &[f64]) -> Vec<f64> {
        if self.weight.is_empty() {
            g.to_vec()
        } else {
            self.weight.chunks(g.len()).map(|r| dot(r, g)).collect()
        }
    }
    // Only the nonlinear prefix changes shares or recovered costs.
    fn reduced_jacobian(&self, x: &[f64]) -> Result<Vec<f64>> {
        let (b, c, u, v, count) = self.dims()?;
        let k = self.random;
        let n = x.len();
        require(n == k + b + c)?;
        let linear = c == 0
            && self
                .markets
                .iter()
                .all(|m| m.mass.len() == 1 && m.micro.is_empty());
        let nonlinear = if linear {
            vec![0.; u * k]
        } else {
            jacobian(&x[..k], |theta| {
                let mut trial = x.to_vec();
                trial[..k].copy_from_slice(theta);
                self.moments(&trial)
            })?
        };
        let mut j = vec![0.; n * (nonlinear.len() / k)];
        for (row, col) in j.chunks_exact_mut(n).zip(nonlinear.chunks_exact(k)) {
            row[..k].copy_from_slice(col);
        }
        for market in &self.markets {
            for i in 0..market.p.len() {
                for h in 0..u {
                    if linear {
                        for a in 0..k {
                            j[h * n + a] += market.zd[i * u + h]
                                * (market.income[a] * market.p[i] - market.tastes[i * k + a])
                                / count as f64;
                        }
                    }
                    for a in 0..b {
                        j[h * n + k + a] -=
                            market.zd[i * u + h] * market.x[i * b + a] / count as f64;
                    }
                }
                for h in 0..v {
                    for a in 0..c {
                        j[(u + h) * n + k + b + a] -=
                            market.zs[i * v + h] * market.cost_x[i * c + a] / count as f64;
                    }
                }
            }
        }
        Ok(j)
    }
    /// Damped Gauss-Newton with equality-constrained KKT steps for MPEC.
    pub fn fit(&self, initial: &[f64], strategy: Strategy, tol: f64, limit: usize) -> Result<Fit> {
        let (b, c, _, _, _) = self.dims()?;
        let l = self.random + b + c;
        require(initial.len() == l && positive(&[tol]))?;
        let mut x = initial.to_vec();
        let init = self.state(&x)?;
        let m = init.mom.len();
        require(m >= l)?;
        let root = self.weight_root(m)?;
        if matches!(strategy, Strategy::Mpec) {
            x.extend(init.delta)
        }
        let n = x.len();
        let r = n - l;
        let size = n + r;
        let mut objective = vec![];
        let mut ridge = if r == 0
            && c == 0
            && self
                .markets
                .iter()
                .all(|m| m.mass.len() == 1 && m.micro.is_empty())
        {
            0.
        } else {
            1e-7
        };
        for _ in 0..limit {
            let s = self.state(&x)?;
            let wg = self.weight_vec(&s.mom);
            let loss = dot(&wg, &s.mom);
            objective.push(loss);
            let j = if r == 0 {
                self.reduced_jacobian(&x)?
            } else {
                jacobian(&x, |z| {
                    let mut t = self.state(z)?;
                    t.mom.extend(t.eq);
                    Ok(t.mom)
                })?
            };
            let step = if r == 0 {
                inference::least_squares(&root, &j, &s.mom, n, self.random, ridge)?
            } else {
                let mut mat = vec![0.; size * size];
                let mut rhs = vec![0.; size];
                for i in 0..n {
                    let col: Vec<_> = (0..m).map(|h| j[h * n + i]).collect();
                    let w = self.weight_vec(&col);
                    rhs[i] = -dot(&col, &wg);
                    for a in 0..n {
                        mat[i * size + a] = (0..m).map(|h| w[h] * j[h * n + a]).sum()
                    }
                    mat[i * size + i] += ridge;
                    for h in 0..r {
                        mat[i * size + n + h] = j[(m + h) * n + i];
                        mat[(n + h) * size + i] = j[(m + h) * n + i];
                        rhs[n + h] = -s.eq[h]
                    }
                }
                solve(mat, rhs, size)?
            };
            // A small step under heavy damping alone cannot establish stationarity.
            let stationary = if r == 0 && ridge > 1e-5 {
                (0..n).all(|i| (0..m).map(|a| j[a * n + i] * wg[a]).sum::<f64>().abs() <= tol)
            } else {
                ridge <= 1e-5 && norm(&step[..n]) <= tol * (1. + norm(&x))
            };
            if stationary && norm(&s.eq) <= tol {
                let reduced = if r == 0 {
                    j
                } else {
                    self.reduced_jacobian(&x[..l])?
                };
                let singular_values = inference::identified(&reduced, m, l)?;
                return Ok(Fit {
                    singular_values,
                    parameters: x[..l].to_vec(),
                    delta: s.delta,
                    moments: s.mom,
                    objective,
                    feasibility: norm(&s.eq),
                });
            }
            let penalty = 2. * norm(&step[n..]) + 1.;
            let merit = |e: &[f64]| penalty * e.iter().map(|v| v.abs()).sum::<f64>();
            let mut scale = 1.;
            let mut accepted = false;
            for _ in 0..32 {
                let y: Vec<_> = x.iter().zip(&step).map(|(a, b)| a + scale * b).collect();
                if let Ok(t) = self.state(&y) {
                    if dot(&t.mom, &self.weight_vec(&t.mom)) + merit(&t.eq) < loss + merit(&s.eq) {
                        x = y;
                        accepted = true;
                        break;
                    }
                }
                scale *= 0.5
            }
            if accepted {
                // Persistent backtracking signals missing nonlinear curvature.
                // Increase damping on tastes, leaving the linear IV columns free.
                ridge = if r == 0 && scale < 0.25 {
                    (ridge.max(1e-6) / scale).min(1e8)
                } else if r == 0 && scale < 1. {
                    ridge
                } else {
                    (ridge * 0.25).max(1e-12)
                }
            } else {
                ridge = (ridge * 10.).max(1e-12);
                if ridge > 1e8 {
                    return Err("GMM line search failed");
                }
            }
        }
        Err("GMM iteration limit")
    }
    /// Conditional expectation over caller-provided equilibrium realizations, then GLS normalization.
    /// Rows alternate demand and supply for each product.
    pub fn optimal(&self, t: &[f64], realizations: &[Problem]) -> Result<Vec<f64>> {
        let (b, c, _, _, n) = self.dims()?;
        require(c > 0 && t.len() == self.random + b + c && !realizations.is_empty())?;
        let e = self.state(t)?.errors;
        let mut cov = vec![0.; 4];
        let mean = |i: usize| e.chunks(2).map(|r| r[i]).sum::<f64>() / n as f64;
        for i in 0..2 {
            for j in 0..2 {
                let (a, b) = (mean(i), mean(j));
                cov[i * 2 + j] =
                    e.chunks(2).map(|r| (r[i] - a) * (r[j] - b)).sum::<f64>() / n as f64
            }
        }
        let mut out = vec![0.; 2 * n * t.len()];
        for p in realizations {
            require(
                p.markets
                    .iter()
                    .map(|m| m.p.len())
                    .eq(self.markets.iter().map(|m| m.p.len()))
                    && p.dims()? == self.dims()?
                    && p.random == self.random
                    && p.log_cost == self.log_cost,
            )?;
            let j = jacobian(t, |x| Ok(p.state(x)?.errors))?;
            for (a, v) in out.iter_mut().zip(j) {
                *a += v / realizations.len() as f64
            }
        }
        for pair in out.chunks_mut(2 * t.len()) {
            pair.copy_from_slice(&solve(cov.clone(), pair.to_vec(), 2)?)
        }
        Ok(out)
    }
}
/// A validated, sorted market characteristic and dense firm indices.
/// Reuse across local-instrument thresholds without sorting again.
pub struct LocalColumn<'a> {
    x: &'a [f64],
    firms: &'a [usize],
    size: usize,
}

impl<'a> LocalColumn<'a> {
    pub fn new(x: &'a [f64], firms: &'a [usize]) -> Result<Self> {
        require(!x.is_empty() && firms.len() == x.len() && x.is_sorted() && finite(x))?;
        let largest = *firms.iter().max().unwrap();
        require(largest < x.len())?;
        Ok(Self {
            x,
            firms,
            size: largest + 1,
        })
    }
    /// Writes interleaved counts of other same-firm and rival products.
    pub fn counts(&self, scale: f64, counts: &mut [usize], out: &mut [f64]) -> Result<()> {
        let Self { x, firms, size } = *self;
        let n = x.len();
        require(counts.len() >= size && out.len() == 2 * n && scale.is_finite() && scale >= 0.)?;
        if scale == 0. {
            out.fill(0.);
            return Ok(());
        }
        counts[..size].fill(0);
        let (mut left, mut right) = (0, 0);
        for (i, &center) in x.iter().enumerate() {
            while right < n && x[right] - center < scale {
                counts[firms[right]] += 1;
                right += 1;
            }
            while center - x[left] >= scale {
                counts[firms[left]] -= 1;
                left += 1;
            }
            let own = counts[firms[i]];
            out[2 * i] = (own - 1) as f64;
            out[2 * i + 1] = (right - left - own) as f64;
        }
        Ok(())
    }
}

/// Gandhi-Houde local counts or squared distances. Same-firm columns precede rival columns.
/// Supply pooled ordered-pair standard deviations for local instruments.
pub fn differentiation(firm: &[usize], x: &[f64], local: Option<&[f64]>) -> Result<Vec<f64>> {
    let n = firm.len();
    require(n > 0 && !x.is_empty() && x.len().is_multiple_of(n) && finite(x))?;
    let k = x.len() / n;
    let mut z = vec![0.; 2 * n * k];
    if let Some(s) = local {
        require(s.len() == k)?;
        let mut labels = firm.to_vec();
        labels.sort_unstable();
        labels.dedup();
        let dense: Vec<_> = firm
            .iter()
            .map(|f| labels.binary_search(f).unwrap())
            .collect();
        let mut order: Vec<_> = (0..n).collect();
        let mut values = vec![0.; n];
        let mut firms = vec![0; n];
        let mut counts = vec![0; labels.len()];
        let mut result = vec![0.; 2 * n];
        for h in 0..k {
            order.sort_unstable_by(|&i, &j| x[i * k + h].total_cmp(&x[j * k + h]));
            for (r, &i) in order.iter().enumerate() {
                values[r] = x[i * k + h];
                firms[r] = dense[i];
            }
            LocalColumn::new(&values, &firms)?.counts(s[h], &mut counts, &mut result)?;
            for (r, &i) in order.iter().enumerate() {
                z[2 * i * k + h] = result[2 * r];
                z[(2 * i + 1) * k + h] = result[2 * r + 1];
            }
        }
        return Ok(z);
    }
    for i in 0..n {
        for j in 0..n {
            if i != j {
                let offset = (2 * i + usize::from(firm[i] != firm[j])) * k;
                for h in 0..k {
                    let d = x[i * k + h] - x[j * k + h];
                    z[offset + h] += d * d;
                }
            }
        }
    }
    require(finite(&z))?;
    Ok(z)
}

#[derive(Debug)]
pub struct Inference {
    pub first: Fit,
    pub second: Fit,
    pub weight: Vec<f64>,
    pub covariance: Vec<f64>,
    pub standard_errors: Vec<f64>,
}
impl Problem {
    /// Covariance of the mean moments. Survey covariance is supplied in
    /// moment units and must already reflect survey sample sizes.
    fn covariance(&self, t: &[f64], survey: &[f64], cluster: bool) -> Result<Vec<f64>> {
        let (_, _, u, v, n) = self.dims()?;
        let state = self.state(t)?;
        let m = state.mom.len();
        let k = m - u - v;
        require(survey.len() == k * k && finite(survey))?;
        if k > 0 {
            bootstrap::cholesky(survey, k)?;
        }
        let mut result = vec![0.; m * m];
        for i in 0..k {
            for j in 0..k {
                result[(i + u + v) * m + j + u + v] = survey[i * k + j]
            }
        }
        let mut errors = state.errors.as_chunks::<2>().0.iter();
        let mut scores = vec![0.; u + v];
        for market in &self.markets {
            for j in 0..market.p.len() {
                let e = errors.next().unwrap();
                for (a, score) in scores.iter_mut().enumerate() {
                    let value = if a < u {
                        market.zd[j * u + a] * e[0]
                    } else {
                        market.zs[j * v + a - u] * e[1]
                    };
                    *score += (value - state.mom[a]) / n as f64;
                }
                if !cluster || j + 1 == market.p.len() {
                    for i in 0..u + v {
                        for a in 0..u + v {
                            result[i * m + a] += scores[i] * scores[a]
                        }
                    }
                    scores.fill(0.);
                }
            }
        }
        Ok(result)
    }
    /// Efficient second-stage weighting and robust sandwich covariance.
    pub fn two_step(
        &self,
        start: &[f64],
        strategy: Strategy,
        tol: f64,
        limit: usize,
        survey: &[f64],
        cluster: bool,
    ) -> Result<Inference> {
        let first = self.fit(start, strategy, tol, limit)?;
        let m = first.moments.len();
        let n = start.len();
        let mut id = vec![0.; m * m];
        for i in 0..m {
            id[i * m + i] = 1.
        }
        let mut weight = solve(self.covariance(&first.parameters, survey, cluster)?, id, m)?;
        for i in 0..m {
            for j in 0..i {
                let v = (weight[i * m + j] + weight[j * m + i]) / 2.;
                weight[i * m + j] = v;
                weight[j * m + i] = v;
            }
        }
        let p = Self {
            markets: self.markets.clone(),
            random: self.random,
            log_cost: self.log_cost,
            weight: weight.clone(),
        };
        let second = p.fit(&first.parameters, strategy, tol, limit)?;
        let g = self.reduced_jacobian(&second.parameters)?;
        let s = self.covariance(&second.parameters, survey, cluster)?;
        let mut gt_w = vec![0.; n * m];
        let mut bread = vec![0.; n * n];
        for i in 0..n {
            for j in 0..m {
                gt_w[i * m + j] = (0..m).map(|k| g[k * n + i] * weight[k * m + j]).sum()
            }
            for j in 0..n {
                bread[i * n + j] = (0..m).map(|k| gt_w[i * m + k] * g[k * n + j]).sum()
            }
        }
        let influence = solve(bread, gt_w, n)?;
        let mut covariance = vec![0.; n * n];
        for i in 0..n {
            for j in 0..n {
                covariance[i * n + j] = (0..m)
                    .map(|k| influence[i * m + k] * dot(&s[k * m..][..m], &influence[j * m..][..m]))
                    .sum()
            }
        }
        require(finite(&covariance) && (0..n).all(|i| covariance[i * n + i] >= 0.))?;
        let standard_errors = (0..n).map(|i| covariance[i * n + i].sqrt()).collect();
        Ok(Inference {
            first,
            second,
            weight,
            covariance,
            standard_errors,
        })
    }
    /// Construct an equilibrium realization for optimal instruments.
    /// Shocks are interleaved xi, omega in market then product order.
    pub fn realization(&self, t: &[f64], shocks: &[f64], options: Options) -> Result<Self> {
        let (b, c, _, _, n) = self.dims()?;
        let k = self.random;
        require(
            c > 0 && t.len() == k + b + c && finite(t) && shocks.len() == 2 * n && finite(shocks),
        )?;
        let mut markets = self.markets.clone();
        let mut pairs = shocks.as_chunks::<2>().0.iter();
        for m in &mut markets {
            let mut d = vec![];
            let mut mc = vec![];
            for j in 0..m.p.len() {
                let e = pairs.next().unwrap();
                d.push(dot(&m.x[j * b..][..b], &t[k..k + b]) + e[0]);
                let cost = dot(&m.cost_x[j * c..][..c], &t[k + b..]) + e[1];
                mc.push(if self.log_cost { cost.exp() } else { cost });
            }
            let demand = Demand::Mixed(m.agents(&t[..k], &d)?);
            let market = Market {
                demand: &demand,
                price: &m.p,
                pre: &m.h,
                post: &m.h,
            };
            let o = market.simulate_costs(&mc, &mc, options)?;
            m.p = o.price;
            m.s = o.quantity;
        }
        Ok(Self {
            markets,
            random: k,
            log_cost: self.log_cost,
            weight: vec![],
        })
    }
}
/// Pooled standard deviations over distinct ordered product pairs.
pub fn local_scales(markets: &[(&[f64], usize)]) -> Result<Vec<f64>> {
    let &(x, n) = markets.first().ok_or("no markets")?;
    require(n > 0 && !x.is_empty())?;
    let k = x.len() / n;
    let mut sum = vec![0.; k];
    let mut count = 0;
    for &(x, n) in markets {
        require(n > 0 && k > 0 && x.len() == n * k && finite(x))?;
        count += n * (n - 1);
        // Sum of squared ordered differences equals 2 n times the centered sum of squares.
        for a in 0..k {
            let mean = x.chunks_exact(k).map(|r| r[a] - x[a]).sum::<f64>() / n as f64;
            let centered = x
                .chunks_exact(k)
                .map(|r| (r[a] - x[a] - mean).powi(2))
                .sum::<f64>();
            sum[a] += 2. * n as f64 * centered;
        }
    }
    require(count > 0 && finite(&sum))?;
    Ok(sum.iter().map(|x| (x / count as f64).sqrt()).collect())
}
