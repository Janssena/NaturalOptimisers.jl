# NaturalOptimisers.jl

NaturalOptimisers.jl provides variational learning rules for
[Optimisers.jl](https://github.com/FluxML/Optimisers.jl). Instead of a point estimate, each rule learns a Gaussian
distribution ``q`` over the weights of your model. That distribution lives in the optimiser state, so the model itself
does not change.

| Rule                                          | Posterior it learns                             | Parameters it accepts        |
|:----------------------------------------------|:------------------------------------------------|:-----------------------------|
| [`NaturalDescent`](optimisers/natural_descent.md) | diagonal or full-covariance Gaussian        | vectors                      |
| [`IVON`](optimisers/ivon.md)                  | diagonal (mean-field) Gaussian                  | arrays of any shape          |
| [`EVON`](optimisers/evon.md)                  | Kronecker-structured Gaussian per weight matrix | arrays with 2 or more dims   |

## Installation

NaturalOptimisers.jl requires Julia 1.10 or newer.

```julia
using Pkg
Pkg.add("NaturalOptimisers")
```

## Quick start

Training has four steps: `setup` the optimiser tree, `sample` weights from ``q``, compute the gradient at those weights,
and `update`.

```@example quickstart
using NaturalOptimisers, Optimisers, Random, Statistics

# The loss is ½‖W − Wstar‖², with its gradient written by hand.
Wstar = [1.0 -2.0; 0.5 3.0]
∇loss(w) = (W = w.W .- Wstar,)

function train(rng, model, tree; steps)
    for _ in 1:steps
        w, tree = sample(rng, model, tree)                       # draw weights from q
        tree, model = Optimisers.update(tree, model, ∇loss(w))   # gradient at the draw
    end
    return model, tree
end

model = (W = zeros(2, 2),)
rule = IVON(0.2, (0.9, 0.99); delta=1.0, lambda=10.0, init_scale=1.0)
tree = Optimisers.setup(rule, model)

model, tree = train(MersenneTwister(0), model, tree; steps=2000)
nothing # hide
```

[`getq`](@ref) returns the learned posterior as a normal distribution over `vec(W)`. For this problem the exact answer is a mean of
`Wstar / 2` (the prior pulls halfway to zero) and a standard deviation of ``1/\sqrt{20} \approx 0.22``:

```@example quickstart
q = getq(tree.W)
reshape(mean(q), 2, 2)
```

```@example quickstart
reshape(std(q), 2, 2)
```

!!! warning "Pass on the tree that `sample` returns"
    `sample` returns `(weights, tree)`. The new tree records the noise used for the draw, which `update` needs. The tree
    you passed in is not modified.

## Where to go next

- [Training](guide/training.md): multiple samples, mixed optimiser trees, prediction and common pitfalls.
- [Objective and posterior](guide/posterior.md): how to set the data scaling and the prior.

## References

- Khan, Nielsen, Tangkaratt, Lin, Gal and Srivastava (2018). *Fast and Scalable Bayesian Deep Learning by
  Weight-Perturbation in Adam.*
- Lin, Schmidt and Khan (2020). *Handling the Positive-Definite Constraint in the Bayesian Learning Rule.*
- Khan and Rue (2023). *The Bayesian Learning Rule.*
- Kıral, Möllenhoff and Khan (2023). *The Lie-Group Bayesian Learning Rule.*
- Shen et al. (2024). *Variational Learning is Effective for Large Deep Networks.*
- Vyas et al. (2025). *SOAP: Improving and Stabilizing Shampoo using Adam.*
- Minut et al. (2026). *SOAP-Bubbles: Structured Weight Uncertainty for Neural Networks.*
