# Codebase ledger

The workspace has no third-party Rust dependencies. All matrices are flat row-major FP64 arrays. The library returns errors on rejected domains, failed linear solves and iteration limits. Product order must agree across every input.

| Path under crates | Responsibility | Verification |
|---|---|---|
| mergersim-core/src/lib.rs | Partial-pivot elimination with multiple right sides, finite differences with one-sided boundary fallback | Cost recovery, implicit derivatives and KKT solves |
| mergersim-core/src/demand.rs | Stable outside-good log sums, nested conditional probabilities, calibrated elasticities, translog expenditure | Anchor shares, central differences, adding up, proportional price scaling |
| mergersim-core/src/equilibrium.rs | Profit weights, concentration, screens, Newton, zeta, Cournot complementarity | Cost-neutral prices, divestitures, pass-through perturbations, solver agreement, exit |
| mergersim-core/src/blp.rs | SQUAREM-3, demand and supply errors, survey ratios, GMM, constrained Gauss–Newton, robust inference, IVs | Dispersion recovery, joint moments, second choices, two-step covariance, equilibrium realizations |
| mergersim-core/src/bootstrap.rs | Cholesky, SplitMix64 and Box–Muller streams indexed by replication, scoped workers, interpolated percentiles | Worker-count invariance, failed replication propagation, 10,000 re-solved mergers |
| mergersim-core/src/kernel.rs | Dense residual and reusable mixed-logit workspace | Scalar comparison for dimensions 1 through 33, numerical pass-through, C and BLAS parity |
| mergersim-cli/src/main.rs | Headerless market input, JSON audit record | Independent SciPy root solve and automobile market equations |
| mergersim-cli/src/kernel.rs | In-process monotonic timer, allocation outside timed region | Nine retained samples and exact checksum |

## Estimation contract

For each market with J products, R integration agents and K nonlinear parameters, supply prices and shares of length J. Provide positive normalized agent mass. The income array is R × K and tastes is R × J × K. Their contractions with θ give a positive price coefficient and a utility shift. The index is δⱼ + tastesᵢⱼ θ − pⱼ incomeᵢ θ. Include the mean price coefficient in θ. Do not repeat price in X.

The parameter vector concatenates θ, demand coefficients β and cost coefficients γ. Design matrices x, cost_x and instruments zd, zs have J rows and common column counts across markets. Empty cost_x and zs select demand-only estimation. Supply requires J × J ownership h. Log costs require positive recovered costs.

Macro moments are product means of Zᴅ ξ and Zѕ ω with ξ = δ − Xβ and ω = transform(c) − X꜀γ. Micro moments follow in market order. Each is a survey-weighted probability ratio minus its target. The outside option is last. After first choice j, the probability of a distinct k is Pᵢₖ/(1−Pᵢⱼ). Set cell weights to zero to condition on a survey subsample. Supply the covariance of survey means for two-step estimation. Macro and survey samples are assumed independent.

Nested optimization solves shares at each evaluation. MPEC appends δ to the variables and imposes log-share equalities through a dense KKT solve. Both use numerical moment derivatives, damping and backtracking. Record the initial vector, integration nodes, weighting matrix, objective history, residual moments and feasibility. For feasible optimal IVs, generate equilibrium samples with Problem::realization and pass them in the same product order to Problem::optimal. Remove redundant columns before refitting.

## Verification receipt

Run `scripts/verify.sh` from a checkout. The release suite in `crates/mergersim-core/tests/engine.rs` has 13 integration tests. Local checks also include rustfmt, Clippy with warnings denied, rustdoc, a workflow and tracked-artifact check, and independent numerical references. The [timing receipt](../benchmarks/results.json) retains the input digest, versions, checksums and individual samples. See [data provenance](../benchmarks/DATA.md) for the counterfactual and rounding rules.

The ARM64 routine reads two eight-double blocks per iteration, one from each input, then processes the remaining zero to seven entries in Rust. Its caller establishes equal lengths. The scalar fallback is selected at compile time. Only the dense product uses inline assembly. No external executable is required by the library.
