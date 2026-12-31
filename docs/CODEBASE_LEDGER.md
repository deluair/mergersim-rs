# Codebase ledger

Public matrices are flat row-major FP64 arrays. The core uses nalgebra for decompositions. The CLI uses csv and serde_json for file input and output. The library returns errors on rejected domains, failed linear solves and iteration limits. Product order must agree across every input.

| Path under crates | Responsibility | Verification |
|---|---|---|
| mergersim-core/src/lib.rs | Partial-pivot elimination with multiple right sides, finite differences with one-sided boundary fallback | Cost recovery, implicit derivatives and KKT solves |
| mergersim-core/src/demand.rs | Stable outside-good log sums, nested conditional probabilities, calibrated elasticities, translog expenditure | Anchor shares, central differences, adding up, proportional price scaling |
| mergersim-core/src/equilibrium.rs | Profit weights, concentration, screens, Newton, zeta, Cournot complementarity | Cost-neutral prices, divestitures, pass-through perturbations, solver agreement, exit |
| mergersim-core/src/blp.rs | SQUAREM-3, demand and supply errors, survey ratios, GMM, constrained Gauss–Newton and IVs | Dispersion recovery, joint moments, second choices, two-step covariance, equilibrium realizations |
| mergersim-core/src/blp/inference.rs | Instrument basis, weighted SVD step, fixed-weight sandwich | NumPy influence matrices, eight covariance comparisons |
| mergersim-core/src/bootstrap.rs | Cholesky, SplitMix64 and Box–Muller streams indexed by replication, scoped workers, interpolated percentiles | Worker-count invariance, failed replication propagation, 10,000 re-solved mergers |
| mergersim-core/src/kernel.rs | Dense and grouped residuals, mixed-logit workspace, four-agent integration | Scalar comparison for dimensions 1 through 33, numerical pass-through, C and BLAS parity |
| mergersim-cli/src/main.rs | Headerless stdin, CSV and JSON files, market selection and IV bootstrap | Independent SciPy root solve and automobile market equations |
| mergersim-cli/src/estimate.rs | Single-index random slope, optional Bertrand costs, annual panels | Full-panel IV estimates and mixed and joint objectives |
| mergersim-cli/src/kernel.rs | In-process monotonic timer, allocation outside timed region | Nine samples, checksum and elementwise differences |

## Estimation contract

For each market with J products, R integration agents and K nonlinear parameters, supply prices and shares of length J. Provide positive normalized agent mass. The income array is R × K and tastes is R × J × K. Their contractions with θ give a positive price coefficient and a utility shift. The index is δⱼ + tastesᵢⱼ θ − pⱼ incomeᵢ θ. Include the mean price coefficient in θ. Do not repeat price in X.

The parameter vector concatenates θ, demand coefficients β and cost coefficients γ. Design matrices x, cost_x and instruments zd, zs have J rows and common column counts across markets. Empty cost_x and zs select demand-only estimation. Supply requires J × J ownership h. Log costs require positive recovered costs.

Macro moments are product means of Zᴅ ξ and Zѕ ω with ξ = δ − Xβ and ω = transform(c) − X꜀γ. Micro moments follow in market order. Each is a survey-weighted probability ratio minus its target. The outside option is last. After first choice j, the probability of a distinct k is Pᵢₖ/(1−Pᵢⱼ). Set cell weights to zero to condition on a survey subsample. Supply the covariance of survey means for two-step estimation. Macro and survey samples are assumed independent.

Nested optimization solves shares at each evaluation. MPEC appends δ to the variables and imposes log-share equalities through a dense KKT solve. Nested fits differentiate linear columns analytically and use finite differences for the nonlinear prefix except in the single-agent demand-only case without surveys. MPEC uses numerical derivatives. Both use damping and backtracking. Record the initial vector, integration nodes, weighting matrix, objective history, residual moments and feasibility. For feasible optimal IVs, generate equilibrium samples with Problem::realization and pass them in the same product order to Problem::optimal. Use `instrument_basis` on stacked rows before refitting to remove redundant instrument directions.

## Panel estimation and inference, 2026-12-30

`mergersim estimate PRODUCTS SE [AGENTS|- [joint]]` sorts markets by numeric ID. The [manifest](../data/MANIFEST.md) defines the source files and keys. Required numeric fields reject missing and nonfinite entries. Incomplete rows are never silently discarded. The CLI uses these specifications.

| Block | Columns or rule |
|---|---|
| Demand | Intercept, hpwt, air, mpd and a coefficient α on negative prices |
| Excluded demand IVs | demand_instruments0 through demand_instruments7 |
| Optional heterogeneity | Signed loading on mpd × nodes3 with positive weights normalized by year |
| Optional supply | Unit costs in levels, intercept, hpwt, air, mpg, space and trend, ownership from firm_ids |
| Excluded supply IVs | supply_instruments0 through supply_instruments11 |

The basis for each block is √N times the retained left singular vectors of the full instrument matrix including that block's covariates. Keep singular values larger than the leading value times max(1e-12, max(rows, columns) × machine epsilon). Return both ranks. The CLI uses identity weights in this basis. Nested estimation solves an augmented least-squares system by SVD. At convergence both strategies check the reduced moment Jacobian for rank loss and report its singular values. Numerical rank does not diagnose weak identification.

`Problem::sandwich` uses the fitted weighting matrix, uncentered scores and a separate independent survey covariance block. Supply and demand errors for one product stay together. The following are fixed-weight linearizations. The [cluster corrections](https://jepusto.github.io/clubSandwich/reference/vcovCR.html) have distinct finite-sample conventions.

- `hc0` sums product score outer products. `hc1` multiplies by Nₑ/(Nₑ − K) for Nₑ structural error entries and K parameters.
- `crv1` sums market contributions and multiplies by G/(G − 1) for G markets.
- `hc2` and `crv2` precondition product or market residuals by the inverse square root of the corresponding block of (I − H)(I − H)ᵀ. H is the linearized structural error projection, potentially oblique. The working model has independent unit-variance structural errors.
- `hc3` and `crv3` apply the inverse of I − H on the deleted block via a parameter-size Woodbury solve. Singular adjustments are rejected.
- `hac:L` uses Bartlett weights 1 − lag/(L + 1) on successive market totals. L must be smaller than G. Supply chronologically ordered, equally spaced markets.
- The existing `two_step` method retains centered robust or market-clustered scores and requires invertible moment covariance. In particular, too few independent clusters can make the second-stage weight singular.

## Verification and limitations, 2026-12-30

VERIFIED locally with [scripts/verify.sh](../scripts/verify.sh). The release suite has 13 integration tests. The [timing receipt](../benchmarks/results.json) covers four in-process kernels with full-vector comparisons. [Protocol and sources](../benchmarks/DATA.md) specify every timer boundary. The 1988 market gave matching prices through panel CSV, JSON and headerless stdin. Blank, null and NaN prices were rejected. No hosted workflow or tracked runner artifact is required.

- Replaced rounded timing inputs with full precision. Retained the dense AArch64 FP64 routine with eight-element blocks and scalar tails. Grouped homogeneous-logit residuals use 16-draw blocks. Integration reuses exponentials inside safe bounds and falls back to shifted softmax outside them.
- Demand-only nested estimation skips unused supply Jacobians. Second-choice probabilities renormalize remaining utilities when a first choice dominates. Local IV counts use a sliding window after sorting. Ordered-pair scale calculation uses centered sums of squares.
- The initial full-market SVD deletion solve differed from NumPy beyond 1e-10. The smaller pivoted deletion solve passed all eight covariance comparisons at that tolerance. SciPy independently solved the 20 annual mergers. The 10,000-draw bootstrap also passed the inverse-α welfare scaling check.
- The 1988 IV specification implies seven nonpositive marginal costs at the point estimate. Report these in bootstrap output and retain the positive-cost requirement for CMCR. The α = 1 screening scenario is a separate calibration.
- A preliminary random loading on hpwt × nodes1 had a near-zero profiled optimum. The reported mpd × nodes3 demand estimate has a large clustered standard error. Combining that random slope with level-cost supply gave a near-zero slope in both the Rust fit and an independent profile. Repeated short steps in the joint fit motivated stronger damping on the nonlinear parameters after severe backtracking. Under heavy damping the solver now checks the gradient before reporting convergence. The signed demand-only loading has nearby local minima on either side of zero. Avoid interpreting a weakly identified random coefficient as evidence of heterogeneity.
- Rscript and Stata were unavailable. The base R branch remains unverified. Dense MPEC, other specifications and other hardware have no published speed claim.
