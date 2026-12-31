//! Contiguous rows of the ownership-weighted transposed demand Jacobian.
pub fn residual(a: &[f64], margin: &[f64], quantity: &[f64], out: &mut [f64]) {
    let n = margin.len();
    assert!(n > 0 && a.len() == n * n && quantity.len() == n && out.len() == n);
    for ((row, q), v) in a.chunks_exact(n).zip(quantity).zip(out) {
        *v = q + product(row, margin)
    }
}
#[cfg(not(target_arch = "aarch64"))]
fn product(a: &[f64], b: &[f64]) -> f64 {
    super::dot(a, b)
}
#[cfg(target_arch = "aarch64")]
fn product(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let blocks = a.len() / 8;
    if blocks == 0 {
        return super::dot(a, b);
    }
    let result: f64;
    // SAFETY: both slices have at least 8 * blocks elements. Each iteration
    // advances both pointers by exactly 64 bytes. No stores or stack accesses.
    // All temporary vector registers and modified operands are declared.
    unsafe {
        std::arch::asm!(
            "movi v0.2d, #0", "movi v1.2d, #0",
            "movi v2.2d, #0", "movi v3.2d, #0",
            "2:",
            "ldp q4, q5, [{x}], #32", "ldp q6, q7, [{y}], #32",
            "ldp q16, q17, [{x}], #32", "ldp q18, q19, [{y}], #32",
            "fmla v0.2d, v4.2d, v6.2d", "fmla v1.2d, v5.2d, v7.2d",
            "fmla v2.2d, v16.2d, v18.2d", "fmla v3.2d, v17.2d, v19.2d",
            "subs {count}, {count}, #1", "b.ne 2b",
            "fadd v0.2d, v0.2d, v1.2d", "fadd v2.2d, v2.2d, v3.2d",
            "fadd v0.2d, v0.2d, v2.2d", "faddp d0, v0.2d",
            x=inout(reg) a.as_ptr()=>_, y=inout(reg) b.as_ptr()=>_,
            count=inout(reg) blocks=>_,
            out("v0") result, out("v1") _, out("v2") _, out("v3") _,
            out("v4") _, out("v5") _,out("v6") _,out("v7") _,
            out("v16") _,out("v17") _,out("v18") _,out("v19") _,
            options(nostack,readonly,pure)
        );
    }
    result + super::dot(&a[blocks * 8..], &b[blocks * 8..])
}

/// Reusable storage for mixed-logit Bertrand residuals and zeta updates.
pub(crate) struct MixedBuffer {
    prob: Vec<f64>,
    margin: Vec<f64>,
    weighted: Vec<f64>,
    pub f: Vec<f64>,
    pub lambda: Vec<f64>,
}
impl MixedBuffer {
    pub fn new(n: usize) -> Self {
        Self {
            prob: vec![0.; n],
            margin: vec![0.; n],
            weighted: vec![0.; n],
            f: vec![0.; n],
            lambda: vec![0.; n],
        }
    }
    // Caller validates agents, price and ownership dimensions once per solve.
    pub fn update(
        &mut self,
        agents: &[super::Agent],
        p: &[f64],
        c: &[f64],
        h: &[f64],
        mut derivative: Option<&mut [f64]>,
    ) -> super::Result<()> {
        let n = p.len();
        self.f.fill(0.);
        self.lambda.fill(0.);
        if let Some(d) = derivative.as_mut() {
            d.fill(0.)
        }
        for i in 0..n {
            self.margin[i] = p[i] - c[i]
        }
        for agent in agents {
            let alpha = agent.alpha;
            for (i, x) in self.prob.iter_mut().enumerate() {
                *x = agent.utility[i] - alpha * p[i]
            }
            super::demand::softmax(&mut self.prob, true);
            for i in 0..n {
                self.weighted[i] = self.prob[i] * self.margin[i]
            }
            for (i, row) in h.chunks_exact(n).enumerate() {
                let agg = product(row, &self.weighted);

                let q = agent.weight * self.prob[i];
                let b = 1. - alpha * (self.margin[i] - agg);
                self.f[i] += q * b;
                self.lambda[i] -= alpha * q;
                if let Some(d) = derivative.as_mut() {
                    for j in 0..n {
                        let own = f64::from(i == j);
                        let da = self.prob[j] * (row[j] - alpha * (row[j] * self.margin[j] - agg));
                        d[i * n + j] += q * alpha * (da - own - (own - self.prob[j]) * b)
                    }
                }
            }
        }
        super::require(
            super::finite(&self.f) && self.lambda.iter().all(|&v| v < 0. && v.is_finite()),
        )
    }
}

/// Integrate conditional logit probabilities with pre-exponentiated utilities.
/// exp_mu has one contiguous product row per agent. The caller bounds both
/// exponents to avoid overflow and supplies normalized positive masses.
pub fn integrate(exp_mu: &[f64], base: &[f64], mass: &[f64], shares: &mut [f64]) {
    let n = base.len();
    assert!(n > 0 && shares.len() == n && exp_mu.len() == mass.len() * n);
    shares.fill(0.);
    // Fuse four agent contributions to share one load and store per product.
    let mut rows = exp_mu.chunks_exact(4 * n);
    let (weights, tail) = mass.as_chunks::<4>();
    for (block, w) in rows.by_ref().zip(weights) {
        let (a, rest) = block.split_at(n);
        let (b, rest) = rest.split_at(n);
        let (c, d) = rest.split_at(n);
        let wa = w[0] / (1. + product(a, base));
        let wb = w[1] / (1. + product(b, base));
        let wc = w[2] / (1. + product(c, base));
        let wd = w[3] / (1. + product(d, base));
        for i in 0..n {
            shares[i] = a[i].mul_add(
                wa,
                b[i].mul_add(wb, c[i].mul_add(wc, d[i].mul_add(wd, shares[i]))),
            );
        }
    }
    for (row, &w) in rows.remainder().chunks_exact(n).zip(tail) {
        let scale = w / (1. + product(row, base));
        for (s, &a) in shares.iter_mut().zip(row) {
            *s += scale * a;
        }
    }
    for (s, &b) in shares.iter_mut().zip(base) {
        *s *= b;
    }
}

/// Batched homogeneous-logit FOCs when each product has one owner.
/// `ends` are exclusive firm boundaries in product order. Margins and output
/// use contiguous [block, product, draw] storage with 16 draws per block.
#[inline]
pub fn logit_residuals(
    q: &[f64],
    ends: &[usize],
    alpha: f64,
    margins: &[f64],
    out: &mut [f64],
) -> super::Result<()> {
    const B: usize = 16;
    let n = q.len();
    super::require(
        n > 0
            && super::positive(&[alpha])
            && super::positive(q)
            && q.iter().sum::<f64>() < 1.
            && ends.last() == Some(&n)
            && ends[0] > 0
            && ends.windows(2).all(|w| w[0] < w[1])
            && !margins.is_empty()
            && margins.len().is_multiple_of(n * B)
            && out.len() == margins.len(),
    )?;
    for (m, y) in margins.chunks_exact(n * B).zip(out.chunks_exact_mut(n * B)) {
        let m = m.as_chunks::<B>().0;
        let y = y.as_chunks_mut::<B>().0;
        let mut left = 0;
        for &end in ends {
            let mut total = [0.; B];
            for (row, &w) in m[left..end].iter().zip(&q[left..end]) {
                for i in 0..B {
                    total[i] = w.mul_add(row[i], total[i]);
                }
            }
            for ((row, dest), &share) in m[left..end]
                .iter()
                .zip(&mut y[left..end])
                .zip(&q[left..end])
            {
                for i in 0..B {
                    dest[i] = share * (-alpha).mul_add(row[i] - total[i], 1.);
                }
            }
            left = end;
        }
    }
    Ok(())
}
