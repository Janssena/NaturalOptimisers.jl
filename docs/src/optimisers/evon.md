# EVON

Eigenspace Variational Online Newton (Minut et al., 2026), also known as SOAP-Bubbles, learns a correlated Gaussian
over each weight matrix. It runs an IVON-like update in the eigenbasis of SOAP's Kronecker-factored preconditioner.

```julia
EVON(eta, beta = (0.9, 0.999, 0.95); delta = 1, zeta = 1, init_scale = 1, init_mean = false,
     precond_freq = 10, hess_clip = Inf, hess_clip_ratio = Inf, clip_eps = 1e-8,
     update_clip = Inf, spectral = false, squared_grad = false, qr_eig = false,
     bias_correction = false)
```

## Which parameters

EVON needs at least two dimensions. Arrays with more than two are treated as matrices (first dimension × the rest).
Give 1-D parameters such as biases another rule:

```@example evon
using NaturalOptimisers, Optimisers

model = (W = zeros(4, 3), b = zeros(4))
tree = Optimisers.setup(EVON(0.1), Optimisers.AdamW(3e-3), model)
(tree.W.rule isa EVON, tree.b.rule isa Optimisers.AdamW)
```

## How it works

With ``G`` the gradient of one weight matrix, EVON keeps ``L = \mathrm{EMA}(G G^\top)`` and
``R = \mathrm{EMA}(G^\top G)``. Every `precond_freq` steps their eigenvectors ``Q_L`` and ``Q_R`` are recomputed. The
gradient is rotated into that basis, ``Q_L^\top G Q_R``, where a diagonal Gaussian is learned. Rotated back, this
gives the structured covariance shown in [Objective and posterior](../guide/posterior.md).

## Options

All are off by default, which follows Algorithm 2 of the paper.

| Keyword           | Effect                                                                            |
|:------------------|:----------------------------------------------------------------------------------|
| `hess_clip`       | fixed bound on each element of the Hessian estimate                               |
| `hess_clip_ratio` | bound relative to the current Hessian (the paper uses 10); overrides `hess_clip`  |
| `update_clip`     | bound on each element of the mean update                                          |
| `spectral`        | clip the update's singular values instead (Newton–Schulz); replaces `update_clip` |
| `squared_grad`    | use the squared gradient as Hessian estimate: positive and less noisy, but biased |
| `qr_eig`          | update the eigenbasis with one QR step, which is cheaper than `eigen`             |
| `bias_correction` | debias the gradient momentum, as IVON does                                        |

See [`EVON`](@ref) for the full description.
