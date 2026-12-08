# Objective and posterior

## What is minimised

### IVON and EVON

Both minimise

```math
\lambda\,\mathbb{E}_{q}\big[\bar\ell(\theta)\big] + \mathrm{KL}\big(q \,\|\, p\big),
\qquad p = \mathcal{N}\big(0, (\lambda\delta)^{-1} I\big).
```

- ``\bar\ell`` is the loss whose gradient you pass to `update`, typically the **mean** negative log-likelihood. Do not
  add the prior to it: `delta` handles that.
- ``\lambda`` is the data scaling, called `lambda` in `IVON` and `zeta` in `EVON`.
- ``\delta`` is `delta`. The prior precision is ``\lambda\delta``, not ``\delta``.

For exact Bayesian inference with ``N`` data points:

| Loss you differentiate                            | Data scaling          |
|:--------------------------------------------------|:----------------------|
| mean cross-entropy or other mean negative log-likelihood | ``N``          |
| mean of ``\tfrac12 (y - \hat y)^2``, with noise standard deviation ``\sigma_y`` | ``N / \sigma_y^2`` |

A standard normal prior then means ``\delta = 1/\lambda``.

### NaturalDescent

`NaturalDescent` minimises

```math
\mathbb{E}_{q}\big[\ell(\theta)\big] - \tau\,\mathcal{H}(q),
```

where ``\mathcal{H}`` is the entropy and ``\ell`` is the **negative log joint**: the log-likelihood summed over the data,
plus the log-prior, with a minus sign. `tau = 1` is exact Bayesian inference and `tau = 0` gives MAP estimation.

## Reading the posterior

[`getq`](@ref) returns the posterior of one parameter as a multivariate normal over `vec(θ)`:

```julia
q = getq(opt_state.W)
mean(q), cov(q)          # from Statistics
```

For `EVON` the covariance is built as a dense matrix with `length(θ)²` entries, which is only practical for small
parameters.

The variational parameters of a parameter are in `tree.<name>.state.q`, a tuple whose first entry is the mean.

| Rule and setting                              | `state.q`    | Covariance                                   |
|:----------------------------------------------|:-------------|:---------------------------------------------|
| `IVON`                                        | `(m, h)`     | ``\mathrm{diag}\big(1/(\lambda(h+\delta))\big)`` |
| `EVON`                                        | `(M, H)`     | see below                                    |
| `NaturalDescent`, Lie group, diagonal         | `(m, σ)`     | ``\mathrm{diag}(\sigma^2)``                  |
| `NaturalDescent`, Lie group, full             | `(m, L)`     | ``L L^\top``                                 |
| `NaturalDescent`, Riemannian, diagonal        | `(m, s)`     | ``\mathrm{diag}(1/s)``                       |
| `NaturalDescent`, Riemannian, full            | `(m, S)`     | ``S^{-1}``                                   |
| `NaturalDescent`, Euclidean, diagonal         | `(m, ϕ)`     | ``\mathrm{diag}(\mathrm{softplus}(\phi)^2)`` |
| `NaturalDescent`, Euclidean, full             | `(m, L)`     | ``L L^\top``                                 |

For `EVON`, the eigenbases are `Q_L = state.precond[3]` and `Q_R = state.precond[4]`, and

```math
\mathrm{vec}(\Theta) \sim \mathcal{N}\Big(\mathrm{vec}(M),\;
(Q_R \otimes Q_L)\,\mathrm{diag}\big(\mathrm{vec}(V)\big)\,(Q_R \otimes Q_L)^\top\Big),
\qquad V = \frac{1}{\zeta (H + \delta)}.
```

Arrays with more than two dimensions are stored as matrices, with the first dimension as rows. `state.shape` holds the
original size.
