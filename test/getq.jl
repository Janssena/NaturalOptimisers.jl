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
            full = rule isa EVON || rule isa NaturalDescent{NaturalOptimisers.FullNormal}
            @test q.Σ isa (full ? NaturalOptimisers.PDMats.PDMat : NaturalOptimisers.PDMats.PDiagMat)   # not `FullNormal`, which is Float64 only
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

    @testset "EVON with a wide spread of variances" begin
        # Σ = Q diag(V) Qᵀ is positive definite, but F Fᵀ is numerically indefinite in Float32: `getq` must not factorise it.
        rule = EVON(0.1f0; precond_freq=1)
        opt_state = Optimisers.setup(rule, (w=zeros(Float32, 4, 4),))
        state = opt_state.w.state
        rng = MersenneTwister(1)
        _, _, QL, QR = state.precond
        QL .= Matrix(qr(randn(rng, Float32, 4, 4)).Q)
        QR .= Matrix(qr(randn(rng, Float32, 4, 4)).Q)
        state.q[2] .= reshape(Float32.(exp10.(range(0, 10, length=16)) .- 1), 4, 4)   # V = 1/(H + δ) spans 1e10
        V = vec(1 ./ (state.q[2] .+ rule.delta))
        F = Float64.(kron(QR, QL) .* transpose(sqrt.(V)))
        q = getq(opt_state.w)
        x = randn(rng, Float32, 16)
        D = NaturalOptimisers.Distributions
        reference = D.logpdf(D.MvNormal(zeros(16), Symmetric(F * F')), Float64.(x))
        @test D.logpdf(q, x) ≈ reference rtol = 1e-4
    end

    @testset "A posterior that is narrow in some directions" begin
        # F Fᵀ is numerically indefinite in Float32 although F is a valid scale: `getq` must not factorise it again.
        rule = NaturalDescent(0.1f0; manifold=LieGroupManifold(), meanfield=false)
        opt_state = Optimisers.setup(rule, (w=zeros(Float32, 3),))
        state = opt_state.w.state
        F = Float32[1f-5 0 0; 0.5 1f-5 0; 0.3 0.7 1f-5]
        state.q[2].data .= F
        @test !isposdef(Symmetric(F * F'))                      # the plain Float32 construction would throw
        @test isposdef(Symmetric(Float64.(F) * Float64.(F)'))   # but the covariance is a valid one
        logpdf = NaturalOptimisers.Distributions.logpdf
        q = getq(opt_state.w)
        x = Float32[1f-6, 0.2, -0.3]
        z = Float64.(F) \ (Float64.(x) - Float64.(mean(q)))
        reference = -3 / 2 * log(2π) - sum(log, abs.(diag(Float64.(F)))) - sum(abs2, z) / 2
        @test logpdf(q, x) ≈ reference rtol = 1e-4
        # columns with a negative diagonal entry give the same covariance
        state.q[2].data .= F * Diagonal([-1f0, 1, -1])
        @test logpdf(getq(opt_state.w), x) ≈ reference rtol = 1e-4
        # a scale that is not finite is reported
        state.q[2].data[2, 1] = NaN32
        @test_throws DomainError getq(opt_state.w)
    end
end
