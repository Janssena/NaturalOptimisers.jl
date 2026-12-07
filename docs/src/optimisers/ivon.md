# IVON

Improved Variational Online Newton (Shen et al., 2024) learns a diagonal Gaussian with an Adam-like update. It works
element by element, so it accepts parameters of any shape.

```julia
IVON(eta, beta = (0.9, 0.99995); delta = 1, lambda = 1, init_scale = 0.01,
     init_mean = false, clip = Inf, rescale = false)
```

## The update

The posterior is ``q = \mathcal{N}(m, \mathrm{diag}(\sigma^2))`` with ``\sigma^2 = 1/(\lambda(h+\delta))``, where ``h``
tracks the diagonal of the Hessian. No second derivatives are needed: with ``\theta = m + \sigma \odot \epsilon`` and
gradient ``\hat g`` at ``\theta``, the Hessian is estimated by ``\hat h = \hat g \odot \epsilon / \sigma``.

```math
\begin{aligned}
g &\leftarrow \beta_1 g + (1-\beta_1)\,\hat g \\
h &\leftarrow \beta_2 h + (1-\beta_2)\,\hat h + \tfrac12 (1-\beta_2)^2 (h - \hat h)^2 / (h+\delta) \\
m &\leftarrow m - \eta\, \big(g/(1-\beta_1^t) + \delta m\big) / (h + \delta)
\end{aligned}
```

## Settings

- `lambda` and `delta` define the data scaling and the prior, see [Objective and posterior](../guide/posterior.md).
- `init_scale` is the initial ``h``. Together with `lambda` and `delta` it sets the initial standard deviation,
  ``1/\sqrt{\lambda(h_0+\delta)}``.
- `beta[2]` is close to 1 by default, so ``h`` changes slowly. Short runs may need a smaller value such as `0.99`.
- `clip` bounds each element of the mean update before the learning rate is applied.
- `rescale=true` multiplies `eta` by `init_scale + delta`.

See [`IVON`](@ref) for the full description.
