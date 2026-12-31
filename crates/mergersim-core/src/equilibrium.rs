use super::*;
pub fn ownership(firm: &[usize]) -> Vec<f64> {
    firm.iter()
        .flat_map(|i| firm.iter().map(move |j| f64::from(i == j)))
        .collect()
}
/// Investor-by-firm control and cash-flow rights, with own profit normalized to one.
pub fn partial(control: &[f64], cash: &[f64], n: usize) -> Result<Vec<f64>> {
    require(
        n > 0
            && control.len() == cash.len()
            && control.len().is_multiple_of(n)
            && control.iter().chain(cash).all(|x| (0.0..=1.).contains(x)),
    )?;
    let mut h = vec![0.; n * n];
    for (c, b) in control.chunks(n).zip(cash.chunks(n)) {
        for i in 0..n {
            for j in 0..n {
                h[i * n + j] += c[i] * b[j]
            }
        }
    }
    for i in 0..n {
        let own = h[i * n + i];
        require(own > 0.)?;
        for j in 0..n {
            h[i * n + j] /= own
        }
    }
    Ok(h)
}
pub(crate) fn check(h: &[f64], n: usize) -> Result<()> {
    require(
        n > 0
            && h.len() == n * n
            && finite(h)
            && h.iter().all(|x| *x >= 0.)
            && (0..n).all(|i| h[i * n + i] == 1.),
    )
}
pub fn mhhi(shares: &[f64], h: &[f64]) -> Result<f64> {
    let n = shares.len();
    check(h, n)?;
    require(shares.iter().all(|x| *x >= 0.) && (shares.iter().sum::<f64>() - 1.).abs() < 1e-8)?;
    Ok(10000.
        * h.chunks(n)
            .zip(shares)
            .map(|(r, s)| s * dot(r, shares))
            .sum::<f64>())
}
fn weighted(e: &Evaluation, h: &[f64]) -> Vec<f64> {
    let n = e.q.len();
    h.iter()
        .enumerate()
        .map(|(k, v)| v * e.jac[(k % n) * n + k / n])
        .collect()
}
pub(crate) fn diff(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(x, y)| x - y).collect()
}
pub(crate) fn costs(p: &[f64], e: &Evaluation, h: &[f64]) -> Result<Vec<f64>> {
    let m = solve(weighted(e, h), e.q.clone(), p.len())?;
    Ok(p.iter().zip(m).map(|(x, y)| x + y).collect())
}
fn foc(e: &Evaluation, p: &[f64], c: &[f64], h: &[f64]) -> Result<Vec<f64>> {
    let mut r = vec![0.; p.len()];
    kernel::residual(&weighted(e, h), &diff(p, c), &e.q, &mut r);
    require(finite(&r))?;
    Ok(r)
}
#[derive(Debug)]
pub struct Screen {
    pub hhi: f64,
    pub delta_hhi: f64,
    pub diversion: Vec<f64>,
    pub guppi: Vec<f64>,
    pub upp: Vec<f64>,
    pub ipr: Vec<f64>,
    pub cmcr: Vec<f64>,
    pub pass_through: Vec<f64>,
}
#[derive(Clone, Copy, Debug)]
pub enum Method {
    Newton,
    Zeta,
}
#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub method: Method,
    pub tol: f64,
    pub limit: usize,
    pub damping: f64,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            method: Method::Newton,
            tol: 1e-11,
            limit: 500,
            damping: 1.,
        }
    }
}
#[derive(Debug)]
pub struct Outcome {
    pub price: Vec<f64>,
    pub quantity: Vec<f64>,
    pub cost: Vec<f64>,
    pub delta_cs: f64,
    pub delta_ps: f64,
    pub residuals: Vec<f64>,
}
pub struct Market<'a> {
    pub demand: &'a Demand,
    pub price: &'a [f64],
    pub pre: &'a [f64],
    pub post: &'a [f64],
}
impl Market<'_> {
    pub fn recover(&self) -> Result<Vec<f64>> {
        let n = self.price.len();
        check(self.pre, n)?;
        check(self.post, n)?;
        costs(self.price, &self.demand.evaluate(self.price)?, self.pre)
    }
    fn derivative(&self, p: &[f64], c: &[f64], h: &[f64]) -> Result<Vec<f64>> {
        if let Demand::Mixed(agents) = self.demand {
            let mut d = vec![0.; p.len() * p.len()];
            kernel::MixedBuffer::new(p.len()).update(agents, p, c, h, Some(&mut d))?;
            return Ok(d);
        }
        jacobian(p, |x| foc(&self.demand.evaluate(x)?, x, c, h))
    }
    /// savings are absolute marginal cost reductions per unit.
    pub fn screen(&self, shares: &[f64], savings: &[f64]) -> Result<Screen> {
        let p = self.price;
        let n = p.len();
        let c = self.recover()?;
        require(shares.len() == n && savings.len() == n && finite(savings) && positive(&c))?;
        let e = self.demand.evaluate(p)?;
        let m = diff(p, &c);
        let hhi = mhhi(shares, self.pre)?;
        let mut diversion = vec![0.; n * n];
        let mut guppi = vec![0.; n];
        let mut upp = vec![0.; n];
        for i in 0..n {
            require(e.jac[i * n + i] < 0.)?;
            for j in 0..n {
                if i != j {
                    let k = i * n + j;
                    diversion[k] = -e.jac[j * n + i] / e.jac[i * n + i];
                    let d = diversion[k] * (self.post[k] - self.pre[k]);
                    guppi[i] += d * m[j] / p[i];
                    upp[i] += d * m[j] + diversion[k] * self.post[k] * savings[j]
                }
            }
            upp[i] -= savings[i]
        }
        let target = costs(p, &e, self.post)?;
        let cmcr = (0..n).map(|i| 1. - target[i] / c[i]).collect();
        let pass_through = solve(self.derivative(p, &c, self.pre)?, weighted(&e, self.pre), n)?;
        let after = diff(&c, savings);
        let mut ipr = solve(
            self.derivative(p, &after, self.post)?,
            foc(&e, p, &after, self.post)?,
            n,
        )?;
        for i in 0..n {
            ipr[i] /= -p[i]
        }
        Ok(Screen {
            hhi,
            delta_hhi: mhhi(shares, self.post)? - hhi,
            diversion,
            guppi,
            upp,
            ipr,
            cmcr,
            pass_through,
        })
    }
    pub fn simulate(&self, savings: &[f64], o: Options) -> Result<Outcome> {
        let c = self.recover()?;
        require(savings.len() == c.len() && finite(savings))?;
        self.simulate_costs(&c, &diff(&c, savings), o)
    }
    pub fn simulate_costs(&self, base: &[f64], c: &[f64], o: Options) -> Result<Outcome> {
        let mut p = self.price.to_vec();
        let n = p.len();
        check(self.post, n)?;
        require(
            c.len() == n
                && base.len() == n
                && finite(c)
                && finite(base)
                && positive(&[o.tol, o.damping])
                && o.damping <= 1.,
        )?;
        if matches!(o.method, Method::Zeta)
            && !matches!(self.demand, Demand::Mixed(_) | Demand::Nested { .. })
        {
            return Err("zeta requires discrete-choice demand");
        }
        let start = self.demand.evaluate(&p)?;
        if let (Demand::Mixed(agents), Method::Zeta) = (self.demand, o.method) {
            let mut buf = kernel::MixedBuffer::new(n);
            let mut trial = p.clone();
            let mut step = vec![0.; n];
            let mut residuals = Vec::with_capacity(o.limit.min(4096) + 1);
            buf.update(agents, &p, c, self.post, None)?;
            for iteration in 0..=o.limit {
                let err = norm(&buf.f);
                residuals.push(err);
                for (i, change) in step.iter_mut().enumerate() {
                    *change = buf.f[i] / buf.lambda[i]
                }
                if err.max(norm(&step)) <= o.tol {
                    let e = self.demand.evaluate(&p)?;
                    return Ok(Outcome {
                        delta_cs: self.demand.consumer_change(self.price, &p)?,
                        delta_ps: dot(&diff(&p, c), &e.q) - dot(&diff(self.price, base), &start.q),
                        price: p,
                        quantity: e.q,
                        cost: c.to_vec(),
                        residuals,
                    });
                }
                if iteration == o.limit {
                    break;
                }
                let mut scale = o.damping;
                loop {
                    for i in 0..n {
                        trial[i] = p[i] - scale * step[i]
                    }
                    if positive(&trial) && buf.update(agents, &trial, c, self.post, None).is_ok() {
                        let next = buf
                            .f
                            .iter()
                            .zip(&buf.lambda)
                            .map(|(f, l)| (f / l).abs())
                            .fold(0., f64::max);
                        if next.max(norm(&buf.f)) < err.max(norm(&step)) {
                            std::mem::swap(&mut p, &mut trial);
                            break;
                        }
                    }
                    scale *= 0.5;
                    if scale < 1e-12 {
                        return Err("zeta line search failed");
                    }
                }
            }
            return Err("equilibrium iteration limit");
        }
        let mut residuals = vec![];
        for iteration in 0..=o.limit {
            let e = self.demand.evaluate(&p)?;
            let f = foc(&e, &p, c, self.post)?;
            let err = norm(&f);
            residuals.push(err);
            let scaled = |r: &[f64], e: &Evaluation| {
                r.iter()
                    .zip(&e.lambda)
                    .map(|(f, l)| (f / l).abs())
                    .fold(norm(r), f64::max)
            };
            let merit = scaled(&f, &e);
            if merit <= o.tol {
                return Ok(Outcome {
                    delta_cs: self.demand.consumer_change(self.price, &p)?,
                    delta_ps: dot(&diff(&p, c), &e.q) - dot(&diff(self.price, base), &start.q),
                    price: p,
                    quantity: e.q,
                    cost: c.to_vec(),
                    residuals,
                });
            }
            if iteration == o.limit {
                break;
            }
            let step = match o.method {
                Method::Newton => solve(self.derivative(&p, c, self.post)?, f, n)?,
                Method::Zeta => f.iter().zip(e.lambda).map(|(x, l)| x / l).collect(),
            };
            let mut a = o.damping;
            loop {
                let trial: Vec<_> = p.iter().zip(&step).map(|(x, d)| x - a * d).collect();
                if let Ok(t) = self.demand.evaluate(&trial) {
                    if scaled(&foc(&t, &trial, c, self.post)?, &t) < merit {
                        p = trial;
                        break;
                    }
                }
                a *= 0.5;
                if a < 1e-12 {
                    return Err("equilibrium line search failed");
                }
            }
        }
        Err("equilibrium iteration limit")
    }
}
#[derive(Debug)]
pub struct CournotOutcome {
    pub price: Vec<f64>,
    pub quantity: Vec<f64>,
    pub cs: f64,
    pub ps: f64,
    pub residuals: Vec<f64>,
}
/// Inverse demand p = intercept - Bq. Solve the nonnegative quantity complementarity system.
pub fn cournot(intercept: &[f64], b: &[f64], c: &[f64], h: &[f64]) -> Result<CournotOutcome> {
    let n = c.len();
    check(h, n)?;
    require(
        intercept.len() == n && b.len() == n * n && finite(b) && finite(c) && finite(intercept),
    )?;
    if (0..n * n).any(|k| b[k] != b[(k % n) * n + k / n]) {
        return Err("Cournot surplus requires symmetric inverse demand");
    }
    let a: Vec<_> = (0..n * n)
        .map(|k| b[k] + h[k] * b[(k % n) * n + k / n])
        .collect();
    let y = diff(intercept, c);
    let mut q = vec![0.; n];
    let mut residuals = vec![];
    for _ in 0..10000 {
        for i in 0..n {
            require(a[i * n + i] > 0.)?;
            q[i] = (q[i] + (y[i] - dot(&a[i * n..][..n], &q)) / a[i * n + i]).max(0.)
        }
        require(finite(&q))?;
        let err = (0..n)
            .map(|i| q[i].min(dot(&a[i * n..][..n], &q) - y[i]).abs())
            .fold(0., f64::max);
        residuals.push(err);
        if err < 1e-11 {
            let price: Vec<_> = (0..n)
                .map(|i| intercept[i] - dot(&b[i * n..][..n], &q))
                .collect();
            return Ok(CournotOutcome {
                cs: dot(&diff(intercept, &price), &q) / 2.,
                ps: dot(&diff(&price, c), &q),
                price,
                quantity: q,

                residuals,
            });
        }
    }
    Err("Cournot iteration limit")
}
