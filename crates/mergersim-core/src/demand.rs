use super::*;
#[derive(Clone, Debug)]
pub struct Agent {
    pub weight: f64,
    pub alpha: f64,
    /// Utility at price zero.
    pub utility: Vec<f64>,
}
#[derive(Clone, Debug)]
pub enum Demand {
    Mixed(Vec<Agent>),
    Nested {
        utility: Vec<f64>,
        alpha: f64,
        group: Vec<usize>,
        sub: Vec<usize>,
        upper: f64,
        lower: f64,
    },
    Linear {
        price: Vec<f64>,
        quantity: Vec<f64>,
        slope: Vec<f64>,
    },
    LogLinear {
        price: Vec<f64>,
        quantity: Vec<f64>,
        elasticity: Vec<f64>,
    },
    /// Translog price index in log prices relative to base prices.
    Aids {
        price: Vec<f64>,
        share: Vec<f64>,
        budget: f64,
        beta: Vec<f64>,
        gamma: Vec<f64>,
    },
}
#[derive(Debug)]
pub struct Evaluation {
    pub q: Vec<f64>,
    pub jac: Vec<f64>,
    pub(crate) lambda: Vec<f64>,
    surplus: f64,
}
pub(crate) fn softmax(v: &mut [f64], outside: bool) -> f64 {
    let m = v
        .iter()
        .copied()
        .fold(if outside { 0. } else { f64::NEG_INFINITY }, f64::max);
    let mut sum = if outside { (-m).exp() } else { 0. };
    for x in v.iter_mut() {
        *x = (*x - m).exp();
        sum += *x
    }
    for x in v {
        *x /= sum
    }
    m + sum.ln()
}
fn groups(labels: &[usize], parent: &[usize]) -> (Vec<usize>, Vec<usize>) {
    let mut keys = vec![];
    let mut ids = vec![];
    for (&l, &p) in labels.iter().zip(parent) {
        let key = (l, p);
        ids.push(keys.iter().position(|x| *x == key).unwrap_or_else(|| {
            keys.push(key);
            keys.len() - 1
        }))
    }
    (ids, keys.into_iter().map(|x| x.1).collect())
}
fn inclusive(x: &mut [f64], id: &[usize], count: usize, scale: f64) -> Vec<f64> {
    let mut out = vec![f64::NEG_INFINITY; count];
    let mut sums = vec![0.; count];
    for (&v, &g) in x.iter().zip(id) {
        out[g] = out[g].max(v)
    }
    for (v, &g) in x.iter_mut().zip(id) {
        *v = ((*v - out[g]) / scale).exp();
        sums[g] += *v
    }
    for (v, &g) in x.iter_mut().zip(id) {
        *v /= sums[g]
    }
    for (v, s) in out.iter_mut().zip(sums) {
        *v += scale * s.ln()
    }
    out
}
impl Demand {
    pub fn logit(p: &[f64], s: &[f64], alpha: f64) -> Result<Self> {
        let g = vec![0; p.len()];
        let model = Self::nested(p, s, alpha, &g, &g, 0., 0.)?;
        let Self::Nested { utility, .. } = model else {
            unreachable!()
        };
        Ok(Self::Mixed(vec![Agent {
            utility,
            weight: 1.,
            alpha,
        }]))
    }
    pub fn nested(
        p: &[f64],
        s: &[f64],
        alpha: f64,
        group: &[usize],
        sub: &[usize],
        upper: f64,
        lower: f64,
    ) -> Result<Self> {
        let n = p.len();
        let outside = 1. - s.iter().sum::<f64>();
        require(
            n > 0
                && s.len() == n
                && positive(p)
                && positive(s)
                && outside > 0.
                && group.len() == n
                && sub.len() == n
                && positive(&[alpha])
                && 0. <= upper
                && upper <= lower
                && lower < 1.,
        )?;
        let (g, roots) = groups(group, &vec![0; n]);
        let (h, parent) = groups(sub, &g);
        let mut sg = vec![0.; roots.len()];
        let mut sh = vec![0.; parent.len()];
        for i in 0..n {
            sg[g[i]] += s[i];
            sh[h[i]] += s[i]
        }
        let utility = (0..n)
            .map(|i| {
                (s[i] / outside).ln()
                    - lower * (s[i] / sh[h[i]]).ln()
                    - upper * (sh[h[i]] / sg[g[i]]).ln()
                    + alpha * p[i]
            })
            .collect();
        Ok(Self::Nested {
            utility,
            alpha,
            group: g,
            sub: h,
            upper,
            lower,
        })
    }
    /// Calibrate either constant slopes or constant elasticities at the anchor.
    pub fn elasticities(p: &[f64], q: &[f64], e: &[f64], log: bool) -> Result<Self> {
        let n = p.len();
        require(
            n > 0 && q.len() == n && e.len() == n * n && positive(p) && positive(q) && finite(e),
        )?;
        let (price, quantity) = (p.to_vec(), q.to_vec());
        Ok(if log {
            Self::LogLinear {
                price,
                quantity,
                elasticity: e.to_vec(),
            }
        } else {
            Self::Linear {
                price,
                quantity,
                slope: e
                    .iter()
                    .enumerate()
                    .map(|(k, x)| x * q[k / n] / p[k % n])
                    .collect(),
            }
        })
    }
    /// Conditional PCAIDS with a single known own-price elasticity.
    pub fn pcaids(p: &[f64], w: &[f64], budget: f64, anchor: usize, own: f64) -> Result<Self> {
        let n = p.len();
        require(anchor < n && w.len() == n && w[anchor] < 1. && own < 0.)?;
        let k = (1. + own) / (1. - w[anchor]);
        let gamma = (0..n * n)
            .map(|t| k * w[t / n] * ((t / n == t % n) as u8 as f64 - w[t % n]))
            .collect();
        let d = Self::Aids {
            price: p.to_vec(),
            share: w.to_vec(),
            budget,
            beta: vec![0.; n],
            gamma,
        };
        d.evaluate(p)?;
        Ok(d)
    }
    pub fn evaluate(&self, p: &[f64]) -> Result<Evaluation> {
        let n = p.len();
        require(n > 0 && positive(p))?;
        let mut q = vec![0.; n];
        let mut jac = vec![0.; n * n];
        let mut lambda = vec![0.; n];
        let mut surplus = 0.;
        match self {
            Self::Mixed(agents) => {
                let mut v = vec![0.; n];
                let mut mass = 0.;
                for a in agents {
                    require(a.utility.len() == n && positive(&[a.alpha, a.weight]))?;
                    mass += a.weight;
                    for i in 0..n {
                        v[i] = a.utility[i] - a.alpha * p[i]
                    }
                    surplus += a.weight * softmax(&mut v, true) / a.alpha;
                    for i in 0..n {
                        let s = a.weight * v[i];
                        q[i] += s;
                        lambda[i] -= a.alpha * s;
                        for j in 0..n {
                            jac[i * n + j] += s * a.alpha * v[j]
                        }
                        jac[i * n + i] -= s * a.alpha
                    }
                }
                require((mass - 1.).abs() < 1e-8)?
            }
            Self::Nested {
                utility,
                alpha,
                group,
                sub,
                upper,
                lower,
            } => {
                require(
                    utility.len() == n
                        && group.len() == n
                        && sub.len() == n
                        && positive(&[*alpha])
                        && 0. <= *upper
                        && upper <= lower
                        && *lower < 1.,
                )?;
                let (g, roots) = groups(group, &vec![0; n]);
                let (h, parent) = groups(sub, &g);
                let a = 1. - lower;
                let b = 1. - upper;
                let mut l: Vec<_> = (0..n).map(|i| utility[i] - alpha * p[i]).collect();
                let mut m = inclusive(&mut l, &h, parent.len(), a);
                let mut t = inclusive(&mut m, &parent, roots.len(), b);
                surplus = softmax(&mut t, true) / alpha;
                for i in 0..n {
                    q[i] = l[i] * m[h[i]] * t[g[i]];
                    lambda[i] = -alpha * q[i] / a
                }
                for i in 0..n {
                    for j in 0..n {
                        let mut d = -q[j];
                        if g[i] == g[j] {
                            d += (1. - 1. / b) * m[h[j]] * l[j]
                        }
                        if h[i] == h[j] {
                            d += (1. / b - 1. / a) * l[j]
                        }
                        if i == j {
                            d += 1. / a
                        }
                        jac[i * n + j] = -alpha * q[i] * d
                    }
                }
            }
            Self::Linear {
                price,
                quantity,
                slope,
            }
            | Self::LogLinear {
                price,
                quantity,
                elasticity: slope,
            } => {
                require(
                    price.len() == n
                        && quantity.len() == n
                        && slope.len() == n * n
                        && positive(price)
                        && positive(quantity),
                )?;
                let log = matches!(self, Self::LogLinear { .. });
                let x: Vec<_> = (0..n)
                    .map(|i| {
                        if log {
                            (p[i] / price[i]).ln()
                        } else {
                            p[i] - price[i]
                        }
                    })
                    .collect();
                for i in 0..n {
                    let d = dot(&slope[i * n..][..n], &x);
                    q[i] = if log {
                        quantity[i] * d.exp()
                    } else {
                        quantity[i] + d
                    };
                    for j in 0..n {
                        jac[i * n + j] = slope[i * n + j] * if log { q[i] / p[j] } else { 1. }
                    }
                    lambda[i] = jac[i * n + i]
                }
            }
            Self::Aids {
                price,
                share,
                budget,
                beta,
                gamma,
            } => {
                require(
                    price.len() == n
                        && share.len() == n
                        && beta.len() == n
                        && gamma.len() == n * n
                        && positive(price)
                        && positive(share)
                        && positive(&[*budget])
                        && (share.iter().sum::<f64>() - 1.).abs() < 1e-9
                        && beta.iter().sum::<f64>().abs() < 1e-9,
                )?;
                let x: Vec<_> = (0..n).map(|i| (p[i] / price[i]).ln()).collect();
                let mut a = share.clone();
                for i in 0..n {
                    let row = &gamma[i * n..][..n];
                    require(
                        row.iter().sum::<f64>().abs() < 1e-9
                            && (0..n).all(|j| (row[j] - gamma[j * n + i]).abs() < 1e-9),
                    )?;
                    a[i] += dot(row, &x)
                }
                let index = (dot(&x, share) + dot(&x, &a)) / 2.;
                surplus = index;
                for i in 0..n {
                    q[i] = budget * (a[i] - beta[i] * index) / p[i];
                    for j in 0..n {
                        jac[i * n + j] = budget * (gamma[i * n + j] - beta[i] * a[j]) / p[i] / p[j]
                    }
                    jac[i * n + i] -= q[i] / p[i];
                    lambda[i] = jac[i * n + i]
                }
            }
        }
        require(positive(&q) && finite(&jac) && surplus.is_finite())?;
        Ok(Evaluation {
            q,
            jac,
            lambda,
            surplus,
        })
    }
    /// Positive is a consumer gain. For non-integrable systems use the straight-line surplus integral.
    pub fn consumer_change(&self, p: &[f64], r: &[f64]) -> Result<f64> {
        require(p.len() == r.len())?;
        let u = self.evaluate(p)?;
        let v = self.evaluate(r)?;
        match self {
            Self::Mixed(_) | Self::Nested { .. } => Ok(v.surplus - u.surplus),
            Self::Aids { budget, beta, .. } => {
                let log_b = |z: &[f64]| z.iter().zip(beta).map(|(x, b)| b * x.ln()).sum::<f64>();
                Ok(-budget * (v.surplus - u.surplus * (log_b(r) - log_b(p)).exp()).exp_m1())
            }
            Self::Linear { .. } => {
                let step = super::equilibrium::diff(p, r);
                Ok((dot(&step, &u.q) + dot(&step, &v.q)) * 0.5)
            }
            Self::LogLinear { .. } => {
                let step: Vec<_> = p.iter().zip(r).map(|(x, y)| x - y).collect();
                let mut sum = 0.;
                for k in 0..=128 {
                    let x: Vec<_> = p
                        .iter()
                        .zip(&step)
                        .map(|(x, d)| x - d * k as f64 / 128.)
                        .collect();
                    sum += dot(&step, &self.evaluate(&x)?.q)
                        * if k == 0 || k == 128 {
                            1.
                        } else if k % 2 == 1 {
                            4.
                        } else {
                            2.
                        }
                }
                Ok(sum / 384.)
            }
        }
    }
}
