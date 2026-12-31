# mergersim-rs

Rust tools for horizontal merger screening, differentiated-product pricing and random-coefficients demand estimation. The CLI reads CSV or JSON and writes a JSON audit record. The library also supports survey moments, partial ownership, custom demand systems and constrained estimation.

## US automobiles, 1971–1990

The [BLP panel](data/MANIFEST.md) has 2,217 products and 4,000 integration nodes in 20 annual markets. The estimates below use the full panel. Prices stay in the source units. A positive α is the coefficient on **negative** price. Standard errors cluster products by year with the CRV1 correction.

| Specification | α | SE of α | Demand IV rank | Supply IV rank | GMM objective |
|---|---:|---:|---:|---:|---:|
| Logit IV | 0.178334 | 0.035087 | 12 | N/A | 0.242074 |
| Mixed logit, random `mpd` slope | 0.177959 | 0.038549 | 12 | N/A | 0.242048 |
| Logit with Bertrand supply | 0.257226 | 0.042246 | 12 | 18 | 6.250681 |

The random coefficient on `mpd × nodes3` is -0.110326 (SE 1.142634). The data give little precision on that loading. The supply specification fits cost in levels and adds a separate set of moments. Its objective is on a different scale. These are illustrative specifications. Instrument validity and the market definition need a separate economic argument.

**Identification check.** Adding the signed random slope to the joint supply fit gives a loading of 2.56e-09, with a standard error of 1.78e+08. The smallest singular value of the moment Jacobian is 1.6e-09. Treat this fit as a weak-identification diagnostic. Even the demand-only loading can change sign across nearby local solutions.

### Counterfactual merger of firms 18 and 19

This exercise holds unit costs fixed and calibrates α = 1 in each year. It normalizes inside unit shares for HHI, retaining the outside option for demand. Welfare is per potential buyer in source price units. The [receipt](benchmarks/results.json) includes all 20 annual scenarios.

| Market | Products | Inside share | Pre HHI | ΔHHI | Largest price increase | ΔCS | ΔPS |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1971 | 92 | 11.9894% | 3061.94 | 2292.33 | 0.060652 | -0.00338016 | 0.00019310 |
| 1988 | 150 | 10.8388% | 2216.28 | 1695.31 | 0.043649 | -0.00202957 | 0.00012228 |
| 1990 | 131 | 9.2199% | 2160.80 | 1667.46 | 0.035840 | -0.00143960 | 0.00007436 |

**Cost diagnostic.** At the IV estimate of α, 7 of the 150 products in 1988 have nonpositive implied marginal costs. With this specification, 10,000 normal draws of α and fresh cost recovery and equilibrium solves give conditional 95% percentile intervals of [-0.01870785, -0.00821752] for ΔCS and [0.00049508, 0.00112709] for ΔPS. Interpret these as sensitivity to α alone. CMCR requires positive baseline costs.

## Run

Build with stable Rust and Cargo. The recorded build used Rust 1.98.1.

```sh
cargo build --locked --release --bin mergersim
bin=target/release/mergersim
products=data/blp_products.csv
"$bin" 1 zeta "$products" 1988 18 19 > target/merger.json
"$bin" estimate "$products" crv1 > target/iv.json
"$bin" estimate "$products" hc3 data/blp_agents.csv > target/mixed.json
"$bin" estimate "$products" hac:2 - joint > target/joint.json
"$bin" 0.17833414157380756 zeta "$products" 1988 18 19 0.03508713418297547 10000
```

Use `newton` or `zeta`. For a panel, supply a year, the acquired firm ID and the buyer ID. The optional last two arguments select the α standard error and bootstrap draw count. For an individual scenario, run `mergersim ALPHA METHOD FILE` with CSV headers `price,share,pre,post,saving` or a JSON array of objects with those keys. Omit the file to pipe the same five fields without a header. Reassign a product's post-merger ID to model a divestiture. Positive savings lower marginal cost per unit.

IDs are unsigned integers. Each price and share must be positive and the inside shares must sum to less than one. Required fields reject blanks, nulls and nonfinite values with a record and field name. Dropping an incomplete product would change the outside share. Panel files require unique `(market_ids, car_ids)` pairs. The [ledger](docs/CODEBASE_LEDGER.md) gives the estimation columns, standard-error options and numerical conventions.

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
- **Estimation.** Minimize gᵀWg with safeguarded SQUAREM share inversion or explicit MPEC share constraints. Stack demand, Bertrand cost and survey moments, including demographic and first/second-choice statistics. Gandhi–Houde local and quadratic IVs and simulated [feasible optimal instruments](https://pyblp.readthedocs.io/en/stable/_api/pyblp.ProblemResults.compute_optimal_instruments.html) are available. Two-step GMM reports centered robust or market-clustered sandwich errors. For other corrections, use `Problem::sandwich` with the weighting matrix used for the fit. `bootstrap::intervals` accepts a covariance factor and a scenario callback. One failed draw fails the run.

## Same-host kernel timings

The [timing receipt](benchmarks/results.json) records nine in-process samples after one warmup on an Apple M5 Max with macOS-27.3.1-arm64-arm-64bit. Rust 1.98.1 used native CPU features. Apple Clang 21.0.0 used `-O3 -mcpu=native`. Python 3.12.14 used NumPy 2.6.0 and SciPy 1.18.1. Rscript and Stata were unavailable on PATH. No timings are attributed to either.

Each row reports elapsed milliseconds for the whole workload. The speedup is the engine median divided by Rust's median. A value below one means that engine ran faster. Differences are absolute against Rust. Full-precision checksums use `math.fsum` over every output.

| Workload | Engine | Median ms | Rust speedup | Checksum | Sum difference | Max element difference |
|---|---|---:|---:|---:|---:|---:|
| Dense FOCs | Rust | 25.413208 | 1.00× | 20.621456080563224 | 0 | 0 |
| Dense FOCs | Clang | 52.623000 | 2.07× | 20.621456080563224 | 0 | 6.07e-18 |
| Dense FOCs | SciPy | 9.893708 | 0.39× | 20.621456080563224 | 0 | 4.34e-18 |
| Grouped FOCs | Rust | 0.231833 | 1.00× | 20.621456080563227 | 0 | 0 |
| Grouped FOCs | Clang | 0.310000 | 1.34× | 20.621456080563227 | 0 | 0 |
| Grouped FOCs | NumPy | 1.959459 | 8.45× | 20.621456080563227 | 0 | 9.76e-19 |
| Panel inversion | Rust | 1.127333 | 1.00× | 2.5603685827840335 | 0 | 0 |
| Panel inversion | Clang | 3.066000 | 2.72× | 2.5603685827840335 | 0 | 2.6e-18 |
| Panel inversion | NumPy | 1.170167 | 1.04× | 2.5603685827840335 | 0 | 8.67e-18 |
| Local IV counts | Rust | 1.311291 | 1.00× | 720468.0 | 0 | 0 |
| Local IV counts | Clang | 1.129000 | 0.86× | 720468.0 | 0 | 0 |
| Local IV counts | NumPy | 100.048583 | 76.30× | 720468.0 | 0 | 0 |

The largest speedup over Python is for counting close products with a sorted sliding window. Clang was faster on the same counting algorithm. SciPy BLAS won the dense residual comparison. The grouped shortcut applies only to homogeneous logit with a single owner per product. The measurements do not establish a general 10× advantage or an end-to-end PyBLP speedup.

See [workload definitions](benchmarks/DATA.md) for the 10,000 margin draws, 443,400 product-agent pairs, 64 local-IV passes and timer boundaries. The [local verification script](scripts/verify.sh) checks repository hygiene, formatting, Clippy, documentation, release tests, independently computed estimates and equilibria, and numerical parity within `1e-10`. It writes a new receipt to `target/results.json` without replacing the published one. Set `PYTHON` to a Python executable with NumPy and SciPy. R runs when `Rscript` is on PATH.

## Limits

The ARM64 assembly accelerates dense dot products and integration. Other architectures use scalar dot products. MPEC uses dense KKT systems and finite differences. Large constrained panels can be expensive. The CLI offers fixed BLP specifications. Use the Rust API for other regressors, micro data, treatment of costs and custom weights. These comparisons cover specific formulas and kernels. They do not certify complete PyBLP equivalence, strong identification, global optimality or equilibrium uniqueness.

PCAIDS fixes category spending. Linear and log-linear surplus integrates along a straight price path and may depend on that path. Cournot requires symmetric inverse-demand slopes for its reported consumer surplus.

[MIT license](LICENSE)
