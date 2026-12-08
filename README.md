[![CPU tests](https://github.com/Janssena/NaturalOptimisers.jl/actions/workflows/test.yml/badge.svg?branch=main)](https://github.com/Janssena/NaturalOptimisers.jl/actions/workflows/test.yml)
[![Documentation (stable)](https://img.shields.io/badge/docs-stable-blue.svg)](https://janssena.github.io/NaturalOptimisers.jl/stable/)
[![Documentation (dev)](https://img.shields.io/badge/docs-dev-blue.svg)](https://janssena.github.io/NaturalOptimisers.jl/dev/)
[![Julia 1.10+](https://img.shields.io/badge/Julia-1.10%2B-9558B2?logo=julia&logoColor=white)](https://julialang.org)
[![MIT license](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

# NaturalOptimisers.jl

<p align="center">
  <img src="assets/logo.svg" alt="NaturalOptimisers.jl logo" width="300">
</p>

**Variational learning for everyone: learn an approximate Gaussian posterior over your model's parameters within the
[Optimisers.jl](https://github.com/FluxML/Optimisers.jl) interface you are already using!**

The variational approximation is stored in the optimiser state, meaning that no changes to your model itself are required. 
Just define a likelihood (and prior for NaturalDescent methods) and watch your distributions optimise!

### The package adds three Variational rules:

| Rule | Posterior it learns | Parameters | Method |
|------|---------------------|------------|--------|
| `NaturalDescent` | diagonal or full-covariance Gaussian | vectors | Bayesian learning rule, on a Lie-group, Riemannian or Euclidean geometry |
| `IVON` | diagonal Gaussian | any shape | Shen et al. (2024) |
| `EVON` | Kronecker-structured Gaussian per weight matrix | 2 or more dims | Minut et al. (2026) |

Posterior approximations of a 2-D logistic regression ([script](scripts/logistic_regression.jl)). EVON and
full-covariance `NaturalDescent` match the best full Gaussian. IVON's diagonal Gaussian cannot capture the correlation.

<p align="center">
  <img src="scripts/figures/logistic_regression.png" width="450" alt="Posterior of a 2-D logistic regression: EVON and NaturalDescent match the exact full Gaussian, IVON cannot represent the correlation">
</p>


## Installation

```julia
using Pkg
Pkg.add("NaturalOptimisers")
```

Julia 1.10 or newer is required.

## Quick start

Set up the optimiser tree, then repeat: sample weights, compute the gradient at them, update.

```julia
using NaturalOptimisers, Optimisers, Random, Statistics

Wstar = [1.0 -2.0; 0.5 3.0]
∇loss(w) = (W = w.W .- Wstar,)      # gradient of ½‖W − Wstar‖²; use any AD package

function train(rng, model, opt_state; steps)
    for _ in 1:steps
        ps, opt_state = sample(rng, model, opt_state)                       # draw weights from q
        opt_state, model = Optimisers.update(opt_state, model, ∇loss(ps))   # gradient at the draw
    end
    return model, opt_state
end

rng = MersenneTwister(0)
model = (W = zeros(2, 2),)
rule = IVON(0.2, (0.9, 0.99); delta=1.0, lambda=10.0, init_scale=1.0)
opt_state = Optimisers.setup(rule, model)
model, opt_state = train(rng, model, opt_state; steps=2000)

q = getq(opt_state.W)                               # posterior of W, a normal over vec(W)
μ = reshape(mean(q), size(model.W))                 # posterior mean
σ = reshape(std(q), size(model.W))                  # posterior standard deviation
```

`sample` returns the weights **and** a new opt_state that records the noise used for the draw. Pass that opt_state to `update`.

### Several samples per step

```julia
ps, opt_state = sample(rng, model, opt_state; num_samples=8)
opt_state, model = Optimisers.update(opt_state, model, [∇loss(p) for p in ps])
```

### Got a mixture of variational and deterministic parameters? Run EVON on matrices and another rule for the rest

```julia
opt_state = Optimisers.setup(EVON(0.1), Optimisers.AdamW(3e-3), model)
```

### Prediction

Average the predictions over several draws, using the `model` returned by the last update:

```julia
ps, _ = sample(rng, model, opt_state; num_samples=32)
ŷ = mean(predict, ps)
```

## Documentation

The [documentation](https://janssena.github.io/NaturalOptimisers.jl/stable/) covers:

- [Training](https://janssena.github.io/NaturalOptimisers.jl/stable/guide/training/): mixed trees, prediction and common pitfalls.
- [Objective and posterior](https://janssena.github.io/NaturalOptimisers.jl/stable/guide/posterior/): setting the data scaling and prior, and reading the covariance.
- [NaturalDescent](https://janssena.github.io/NaturalOptimisers.jl/stable/optimisers/natural_descent/),
  [IVON](https://janssena.github.io/NaturalOptimisers.jl/stable/optimisers/ivon/) and
  [EVON](https://janssena.github.io/NaturalOptimisers.jl/stable/optimisers/evon/).

Changes between versions are listed in the [changelog](CHANGELOG.md).

## Testing

```bash
julia --project=test -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
julia --project=test test/runtests.jl
```

The tests compare the natural gradients with analytical and automatic-differentiation references, and check the learned
posteriors against exact ones on quadratic problems and a binary logistic regression.

## References

- Khan et al. (2018), *Fast and Scalable Bayesian Deep Learning by Weight-Perturbation in Adam*
- Lin et al. (2020), *Handling the Positive-Definite Constraint in the Bayesian Learning Rule*
- Khan & Rue (2023), *The Bayesian Learning Rule*
- Kıral et al. (2023), *The Lie-Group Bayesian Learning Rule*
- Shen et al. (2024), *Variational Learning is Effective for Large Deep Networks*
- Vyas et al. (2025), *SOAP: Improving and Stabilizing Shampoo using Adam*
- Minut et al. (2026), *SOAP-Bubbles: Structured Weight Uncertainty for Neural Networks*
