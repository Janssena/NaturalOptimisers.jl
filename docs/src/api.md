# API reference

## Rules

```@docs
NaturalDescent
IVON
EVON
NaturalOptimisers.AbstractNaturalRule
```

## Sampling

`sample(rng, ps, tree)` is the function used in training. The methods `sample(rule, state, i)` draw the weights of a
single parameter from its `i`-th noise sample.

```@autodocs
Modules = [NaturalOptimisers]
Filter = f -> f === NaturalOptimisers.sample
```

## Posterior

```@docs
getq
```

## Training

```@docs
Optimisers.update(::Any, ::Any, ::AbstractVector{<:Union{AbstractArray,Tuple,NamedTuple}})
Optimisers.setup(::EVON, ::Optimisers.AbstractRule, ::Any)
update_epsilon!
```

## Manifolds

```@docs
AbstractManifold
LieGroupManifold
RiemannianManifold
EuclidianManifold
```

## Building blocks

```@docs
initq
natgrad
update
Optimisers.apply!
```

## Internals

These are not part of the public interface.

```@docs
NaturalOptimisers.clip_gradient
NaturalOptimisers.Parameterisation
NaturalOptimisers.MeanVar
NaturalOptimisers.MeanPrec
NaturalOptimisers.MeanSqrt
```
