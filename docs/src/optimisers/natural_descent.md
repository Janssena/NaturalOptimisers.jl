# NaturalDescent

Natural-gradient variational inference (the Bayesian learning rule) for a diagonal or full-covariance Gaussian, with
Adam-like momentum on the natural gradient.

```julia
NaturalDescent(η, β = (0.9, 0.99); tau = 1, scale = 1, meanfield = true,
               manifold = LieGroupManifold(), clip = Inf)
```

`NaturalDescent` works on **vector** parameters. Reshape matrices into vectors, or use [`IVON`](ivon.md) or
[`EVON`](evon.md). Its loss is the negative log joint, see [Objective and posterior](../guide/posterior.md).

## Example: a correlated Gaussian

For a quadratic loss the exact posterior is Gaussian, so the result can be checked:

```@example nd
using NaturalOptimisers, Optimisers, Random, Statistics

A = [2.0 0.8; 0.8 1.0]
b = [1.0, -1.0]
∇loss(w) = (θ = A * w.θ .+ b,)          # posterior: N(-A⁻¹b, A⁻¹)

function train(rng, model, tree; steps, num_samples)
    for _ in 1:steps
        ws, tree = sample(rng, model, tree; num_samples)
        tree, model = Optimisers.update(tree, model, [∇loss(w) for w in ws])
    end
    return tree
end

model = (θ = zeros(2),)
tree = Optimisers.setup(NaturalDescent(0.01; meanfield=false), model)
tree = train(MersenneTwister(0), model, tree; steps=3000, num_samples=32)

q = getq(tree.θ)
(mean = mean(q), exact_mean = -(A \ b))
```

```@example nd
(covariance = cov(q), exact_covariance = inv(A))
```

## Choosing a manifold

The manifold decides how the scale of ``q`` is stored and how it is kept positive definite.

| Manifold               | Stores                                | Update                                            | Source |
|:-----------------------|:--------------------------------------|:--------------------------------------------------|:-------|
| [`LieGroupManifold`](@ref) (default) | Cholesky factor ``L`` or ``\sigma`` | exponential map of the affine group  | Kıral et al. (2023) |
| [`RiemannianManifold`](@ref) | precision ``S`` or ``s``        | geodesic step with a second-order correction      | Lin et al. (2020) |
| [`EuclidianManifold`](@ref)  | ``L``, or ``\phi`` with ``\sigma = \mathrm{softplus}(\phi)`` | natural gradient in these coordinates | Khan et al. (2018) |

`scale` sets the initial standard deviation of ``q`` on every manifold.

## Gradient clipping

!!! note
    `clip` is not part of release 0.3.0. See the changelog.

A single unlikely sample can move ``q`` a long way. A finite `clip` limits this: the sample gradients are scaled down,
all by the same factor, when they are more than `clip` times larger than usual. "Usual" is a running
root-mean-square, measured relative to the width of ``q``. The first step is never clipped, and the entropy term is
left alone.

```julia
NaturalDescent(0.01; clip=3.0)
```

## Using the building blocks directly

`natgrad` computes the natural gradient and `update` takes the step on the manifold. Neither applies momentum or
clipping; `Optimisers.apply!` does.

```@example nd
rng = MersenneTwister(1)
rule = NaturalDescent(0.01; meanfield=false, manifold=RiemannianManifold())
state = Optimisers.init(rule, zeros(2))
update_epsilon!(rng, Optimisers.Leaf(rule, state))   # draw new noise

z = NaturalOptimisers.sample(rule, state, 1)         # weights from the first noise draw
∇m, ∇S = natgrad(rule, state, [A * z .+ b])          # one gradient per draw
m′, S′ = update(rule, state.q..., ∇m, ∇S)
m′
```
