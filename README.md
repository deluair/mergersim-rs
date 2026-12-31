# mergersim-rs

Horizontal merger screening, differentiated-product equilibrium and random-coefficients demand estimation in Rust. The core crate has no external dependencies. The CLI runs calibrated logit scenarios and emits a JSON record with inputs, screening measures, counterfactual prices, costs, quantities, welfare changes and convergence history.

## Run a merger

Build with stable Rust 1.88+ and Cargo. Each headerless input row contains `price,share,pre_firm,post_firm,unit_cost_saving`. Firm IDs are unsigned integers. Prices and shares must be positive. Shares sum to less than one, leaving an outside good. The first argument is the positive coefficient on negative price.

The following exercise combines firms 18 and 19 in the [1988 automobile market](benchmarks/DATA.md), holding unit costs fixed.

```sh
cargo build --release --bin mergersim
awk -F, 'NR>1 {print $4 "," $3 "," $2 "," ($2==18 ? 19 : $2) ",0"}' \
  benchmarks/auto1988.csv | target/release/mergersim 1 zeta > target/merger.json
```

Use `newton` for damped Newton. The CLI normalizes inside unit shares for concentration. The library accepts an independent market definition, including revenue shares. To divest a product, assign its post-merger ID to the buyer. Positive savings lower marginal cost in price units.

## Library

Add `mergersim-core = { path = "crates/mergersim-core" }` to a workspace consumer. All matrices are row-major.

```rust
use mergersim_core::{ownership, Demand, Market, Options, Outcome, Result};

fn simulate(p: &[f64], shares: &[f64], alpha: f64, pre: &[usize],
            post: &[usize], savings: &[f64]) -> Result<Outcome> {
    let demand = Demand::logit(p, shares, alpha)?;
    let market = Market {
        demand: &demand, price: p,
        pre: &ownership(pre), post: &ownership(post),
    };
    market.simulate(savings, Options::default())
}
```

Use `Market::screen` for first-pass measures and `simulate_costs` for externally estimated costs. For BLP, construct one `blp::Data` per market, call `Problem::fit` or `two_step`, then pass the nonlinear prefix of the fitted parameters to `Data::demand`. Use that demand in the same market API. The [ledger](docs/CODEBASE_LEDGER.md) defines the arrays and moment order. [Executable tests](crates/mergersim-core/tests/engine.rs) cover estimation through simulation and confidence intervals.

## Methods

- **Screening.** With unit shares or revenue shares s and profit weights H, MHHI = 10,000 sᵀHs. Common firm IDs give ordinary HHI. For partial ownership, normalize each row of controlᵀ × cash-flow rights by its diagonal. ΔHHI is post minus pre. For Dᵢⱼ = ∂qᵢ/∂pⱼ, diversion i → j is −Dⱼᵢ/Dᵢᵢ for distinct goods. GUPPI sums incremental diversion-weighted margins divided by own price. UPP includes direct and diverted cost savings.
- **Pricing.** Set A = H ⊙ Dᵀ. Bertrand first-order conditions are F = q + A(p − c) = 0. Recover c = p + A⁻¹q by solving a linear system. Pass-through solves FₚT = A. IPR divides the first post-merger Newton price change by initial prices. CMCR gives fractional pre-cost reductions that preserve initial prices. Newton and Morrow–Skerlos zeta updates use backtracking. Zeta subtracts Λ⁻¹F with Λ the diagonal utility-slope term. Cournot uses projected iteration for affine inverse demand with nonnegative output.
- **Demand and welfare.** Logit and two-level nested logit invert observed shares. Equal nesting parameters collapse to one level. Linear and log-linear systems calibrate from elasticities. AIDS uses a translog price index with symmetry, adding-up and homogeneity checks. Conditional PCAIDS sets Γ = k(diag(w) − wwᵀ) from an anchor elasticity. Discrete-choice ΔCS uses the Small–Rosen log-sum change divided by each agent’s price coefficient. AIDS uses the expenditure function. ΔPS measures the change in variable profit. Positive values are gains. Scale discrete-choice totals by market size.
- **Estimation.** Minimize gᵀWg with safeguarded SQUAREM share inversion or explicit MPEC share constraints. Stack demand, Bertrand cost and survey moments, including demographic and first/second-choice statistics. Gandhi–Houde local and quadratic IVs and simulated [feasible optimal instruments](https://pyblp.readthedocs.io/en/stable/_api/pyblp.ProblemResults.compute_optimal_instruments.html) are available. Two-step GMM reports robust or market-clustered sandwich errors. `bootstrap::intervals` accepts a covariance factor and a scenario callback. One failed draw fails the run.

## Measured kernel performance

[Raw timings and versions](benchmarks/results.json) on an Apple M4, macOS arm64. Each sample times 10,000 dense 150-product residual evaluations and their checksum in process. One warmup precedes nine recorded samples. Inputs, compilation, file reads, process startup and random draws are outside the timers.

| Implementation | Median | Rust speedup |
|---|---:|---:|
| Rust 1.101, ARM64 NEON | 46.83 ms | 1.00× |
| Apple Clang 21, C11 -O3 | 104.62 ms | 2.23× |
| Python 3.9, NumPy 1.26, SciPy 1.11 BLAS | 65.27 ms | 1.39× |

All three sums equal **20.62131734660983** on [common binary-grid inputs](benchmarks/DATA.md). Separate tests use full-precision prices and shares. These ratios apply only to the residual kernel. Full counterfactuals update demand and iterate to convergence.

Run `scripts/verify.sh` locally with rustfmt, Clippy, Clang, Python, NumPy and SciPy installed. It tests release builds, checks documentation and repository hygiene, runs numerical parity checks and regenerates the timing JSON. There are no hosted workflows.

## Scope

The ARM64 implementation extends the share-inversion approach of [blp-silicon](https://github.com/deluair/blp-silicon) with a Rust-hosted assembly kernel and a portable scalar fallback. MPEC uses dense systems and finite-difference moment Jacobians. Large panels can be expensive. Identification, instrument validity, integration accuracy, local optimality and equilibrium uniqueness require case-specific checks. The tests do not establish full PyBLP parity. The CLI requires positive recovered costs for CMCR. PCAIDS holds category spending fixed. Linear and log-linear welfare uses a straight-line integral, which can depend on the path. Cournot reports surplus levels and assumes an integrable inverse demand for consumer surplus.

[MIT license](LICENSE)
