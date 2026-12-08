using NaturalOptimisers
using Test
using Random
using Statistics
using Optimisers
using LinearAlgebra

@testset "`getq` matches the distribution that `sample` draws from" begin
    manifolds = (LieGroupManifold(), RiemannianManifold(), EuclidianManifold())
    cases = Any[("IVON", IVON(0.1f0), (2, 3)), ("IVON", IVON(0.1), (4,)),
        ("EVON", EVON(0.1f0; precond_freq=1), (2, 3)), ("EVON", EVON(0.1; precond_freq=1), (2, 3, 2))]
    for manifold in manifolds, meanfield in (true, false), T in (Float32, Float64)
        push!(cases, ("NaturalDescent $(nameof(typeof(manifold)))", NaturalDescent(T(0.1); meanfield, manifold), (3,)))
    end

    for (name, rule, dims) in cases
        @testset "$name $dims $(typeof(rule.eta))" begin
            T = typeof(rule.eta)
            rng = MersenneTwister(1)
            model = (w=zeros(T, dims),)
            opt_state = Optimisers.setup(rule, model)
            # A few steps, so that the scale (and EVON's eigenbasis) moves away from its initial value.
            for _ in 1:5
                ps, opt_state = sample(rng, model, opt_state)
                target = reshape(T.(1:prod(dims)), dims)
                opt_state, model = Optimisers.update(opt_state, model, (w=ps.w .- target,))
            end

            q = getq(opt_state.w)
            n = prod(dims)
            @test q isa (rule isa EVON || rule isa NaturalDescent{NaturalOptimisers.FullNormal} ?
                         NaturalOptimisers.FullNormal : NaturalOptimisers.DiagNormal)
            @test eltype(mean(q)) == T

            # Zero noise draws the mean, unit vectors as noise draw the columns of F, with Σ = F Fᵀ.
            state = opt_state.w.state
            noise = size(first(state.epsilon))
            empty!(state.epsilon)
            push!(state.epsilon, zeros(T, noise))
            append!(state.epsilon, [reshape(T.((1:n) .== i), noise) for i in 1:n])
            draw(i) = vec(NaturalOptimisers.sample(rule, state, i))
            F = reduce(hcat, [draw(i + 1) - draw(1) for i in 1:n])

            @test mean(q) ≈ draw(1)
            @test cov(q) ≈ F * F'
        end
    end

    @testset "Leaves without a posterior" begin
        @test_throws MethodError getq(Optimisers.setup(Optimisers.Adam(), zeros(2)))
    end
end
