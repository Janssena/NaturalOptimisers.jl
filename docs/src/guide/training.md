# Training

All rules share one interface. The examples on this page use the following setup.

```@example training
using NaturalOptimisers, Optimisers, Random

rng = MersenneTwister(0)
model = (W = randn(rng, 4, 3), b = randn(rng, 4))
∇loss(w) = (W = w.W .- 1, b = w.b .+ 1)   # gradient of a toy quadratic loss
nothing # hide
```

## The training loop

```@example training
function train(rng, model, tree; steps)
    for _ in 1:steps
        w, tree = sample(rng, model, tree)
        tree, model = Optimisers.update(tree, model, ∇loss(w))
    end
    return model, tree
end

tree = Optimisers.setup(IVON(0.1), model)
_, tree = train(rng, model, tree; steps=100)
nothing # hide
```

Compute the gradient with any automatic differentiation package, always at the sampled weights `w`. With Zygote:

```julia
w, tree = sample(rng, model, tree)
grad, = Zygote.gradient(loss, w)
tree, model = Optimisers.update(tree, model, grad)
```

For the parameters of a variational rule, `update` changes only the state. The arrays in `model` stay as they were, so
evaluating your model on `model` does **not** use what was learned. See [Prediction](@ref).

## Several samples per step

More samples per step give a less noisy gradient. With `num_samples`, `sample` returns a vector of weight sets. Pass a
vector with one gradient for each to `update`:

```@example training
function train_mc(rng, model, tree; steps, num_samples)
    for _ in 1:steps
        ws, tree = sample(rng, model, tree; num_samples)
        tree, model = Optimisers.update(tree, model, [∇loss(w) for w in ws])
    end
    return model, tree
end

tree = Optimisers.setup(IVON(0.1), model)
_, tree = train_mc(rng, model, tree; steps=100, num_samples=8)
nothing # hide
```

## Mixing rules

Parameters with an ordinary Optimisers.jl rule keep a point estimate: `sample` returns them unchanged from `model`.

To use `EVON` for every array with two or more dimensions and another rule for 1-D arrays, pass both to `setup`:

```@example training
tree = Optimisers.setup(EVON(0.1), Optimisers.AdamW(3e-3), model)
(tree.W.rule isa EVON, tree.b.rule isa Optimisers.AdamW)
```

For any other combination, build the tree yourself:

```@example training
tree = (
    W = Optimisers.setup(IVON(0.1), model.W),
    b = Optimisers.setup(Optimisers.Adam(1e-2), model.b),
)
nothing # hide
```

## Prediction

To average over the posterior, draw several weight sets and average the *predictions*:

```@example training
using Statistics

predict(w) = w.W' * w.b

tree = Optimisers.setup(IVON(0.1), model)
trained, tree = train(rng, model, tree; steps=100)

ws, _ = sample(rng, trained, tree; num_samples=32)
mean(predict, ws)
```

Use the `model` returned by the last `update`: parameters with an ordinary rule store their trained values there.

## Changing the learning rate and freezing

The usual Optimisers.jl tools work:

```@example training
tree = Optimisers.setup(IVON(0.1), model)
tree = Optimisers.adjust(tree, 0.01)      # new learning rate
Optimisers.freeze!(tree.b)                # stop updating b
nothing # hide
```

## Things to watch out for

- **The mean starts at zero**, not at your initial weights. To start from the weights, for example when fine-tuning,
  use `init_mean=true` (`IVON` and `EVON`).
- **Match the number type.** For `Float32` models, write the learning rate as a `Float32`, such as `IVON(0.1f0)`.
  With a `Float64` rule, `IVON` and `EVON` return `Float64` samples.
- **A model cannot be a bare vector of arrays**, because its gradient would look like a batch of samples. Wrap it in a
  `NamedTuple` or `Tuple`.
- **Name clashes.** Distributions.jl and StatsBase.jl also export `sample`. If one of them is loaded, write
  `NaturalOptimisers.sample`. The exported [`update`](@ref) is a low-level function of this package; for training,
  write `Optimisers.update`.
