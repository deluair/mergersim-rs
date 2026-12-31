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
