# Changelog

## Unreleased

### Added

- Relative gradient clipping for `NaturalDescent` through the `clip` keyword (default `Inf`: off). It works on every
  manifold and both Gaussian families. The sample gradients are rescaled by one positive factor when their size, in
  units of the posterior's width, exceeds `clip` times its running root-mean-square. The entropy term is not clipped.
- A documentation site, and CI workflows that run the tests and build the documentation.
- Support for Julia 1.10 and 1.11.
- `getq`, which returns the learned posterior of a parameter as a multivariate normal.

### Changed

- `sample` now extends `StatsBase.sample`, so it can be used together with Distributions.jl and StatsBase.jl. The
  random number generator must be an `AbstractRNG`.
- The `NaturalDescent` state's `momentum` tuple has a fourth entry, the running statistics used by `clip`. Optimiser
  states created with 0.3.0 or earlier need to be set up again.

### Fixed

- `NaturalDescent`'s `scale` now sets the initial standard deviation on every manifold. Before, `RiemannianManifold`
  started at `√scale` and diagonal `EuclidianManifold` at `softplus(scale)`. Results change for these two: for
  `RiemannianManifold` when `scale ≠ 1`, and for diagonal `EuclidianManifold` also with the default `scale = 1`, which
  used to start at about 1.31.
- `initq` with a full-covariance rule and a matrix no longer throws an `UndefVarError`.

## 0.3.0 (2026-09-30)

### Changed

- **Breaking:** `sample(rng, ps, tree)` returns `(weights, tree)` instead of only the weights. The returned tree holds
  the noise used for the draw and is the one to pass to `Optimisers.update`. The tree you pass in is no longer mutated,
  so it can be shared between concurrent `sample` calls.

  ```julia
  # before
  w = sample(rng, ps, tree)
  # after
  w, tree = sample(rng, ps, tree)
  ```

## 0.2.1 (2026-09-07)

### Fixed

- `sample` and `update_epsilon!` no longer fail on a tree that contains `nothing` entries.

## 0.2.0 (2026-08-27)

### Added

- Docstrings for the rules, manifolds, parameterisations and the tree-level functions.

### Fixed

- `sample` and `update_epsilon!` no longer fail on trees with parameters that have no optimiser state.
- `Optimisers.adjust` (for example, to change the learning rate) works with `NaturalDescent`.

## 0.1.0 (2026-07-03)

First release.

### Added

- `NaturalDescent`: natural-gradient variational inference with a diagonal or full-covariance Gaussian, natural
  momentum and a temperature `tau`, on three geometries: `LieGroupManifold`, `RiemannianManifold` and
  `EuclidianManifold`.
- `IVON`: Improved Variational Online Newton (Shen et al., 2024).
- `EVON`: Eigenspace Variational Online Newton (Minut et al., 2026), with optional Hessian and update clipping, a
  squared-gradient Hessian estimator, a QR-based eigenbasis refresh and momentum bias correction.
- The shared tree interface: `sample`, multi-sample `Optimisers.update`, and
  `Optimisers.setup(evon, fallback, model)` to use another rule for 1-D parameters.
- The per-leaf functions `natgrad`, `update`, `initq` and `update_epsilon!`.
