using NaturalOptimisers
using Test
using Random
using Statistics
using Optimisers
using LinearAlgebra
using LogExpFunctions

# Run `nsteps` NaturalDescent steps on a parameter vector, where `gradient(z)`
# returns the gradient of the potential ℓ(z) = -log p(y, z). Each step draws
# `nsamp` reparameterised samples, evaluates the gradient at each, and applies
# the rule. Returns the final optimiser state.
function run_nd!(rng, rule, state; gradient, nsteps::Int, nsamp::Int=1)
    dims = size(state.q[1])
    for _ in 1:nsteps
        empty!(state.epsilon)
        for _ in 1:nsamp
            push!(state.epsilon, randn(rng, Float64, dims))
        end
        zs = [NaturalOptimisers.sample(rule, state, s) for s in 1:nsamp]
        dx = [gradient(z) for z in zs]
        state, _ = Optimisers.apply!(rule, state, state.q[1], dx)
    end
    return state
end

# Reconstruct the covariance / variance from a converged state, per manifold's
# scale parameterisation: LieGroup/Euclidian store a Cholesky factor L (Σ = LLᵀ),
# Riemannian stores the precision S (Σ = S⁻¹). DiagNormal stores σ (LieGroup),
# the precision s (Riemannian), or ϕ with σ = softplus(ϕ) (Euclidian).
full_cov(::LieGroupManifold, q) = q[2] * q[2]'
full_cov(::EuclidianManifold, q) = q[2] * q[2]'
full_cov(::RiemannianManifold, q) = inv(Matrix(q[2]))
diag_var(::LieGroupManifold, q) = q[2] .^ 2
diag_var(::RiemannianManifold, q) = 1 ./ q[2]
diag_var(::EuclidianManifold, q) = softplus.(q[2]) .^ 2

@testset "NaturalDescent true-posterior recovery (τ = 1)" begin
    # With τ = 1 and a quadratic potential ℓ(z) = ½ zᵀAz + bᵀz (the negative
    # log-joint of a Gaussian model), the exact posterior among all Gaussians is
    #   N(-A⁻¹b, A⁻¹).
    # This is the same problem family used to validate IVON and EVON; here we run
    # the full sample → gradient → apply! loop to convergence for every manifold
    # and both the full-covariance and mean-field families.
    manifolds = (LieGroupManifold(), RiemannianManifold(), EuclidianManifold())
    η, steps, nsamp = 0.01, 8000, 64

    @testset "FullNormal recovers N(-A⁻¹b, A⁻¹)" begin
        # Non-diagonal SPD Hessian: the exact posterior covariance is full.
        rng = MersenneTwister(101)
        U = qr(randn(rng, 3, 3)).Q |> Matrix
        A = Symmetric(U * Diagonal([3.0, 1.5, 0.6]) * U')
        b = randn(rng, 3)
        gradient(z) = A * z + b
        m_star = -(A \ b)
        Σ_star = inv(A)

        for man in manifolds
            @testset "$(nameof(typeof(man)))" begin
                rule = NaturalDescent(η; tau=1.0, scale=1.0, meanfield=false, manifold=man)
                st = Optimisers.init(rule, zeros(3))
                st = run_nd!(MersenneTwister(7), rule, st; gradient, nsteps=steps, nsamp=nsamp)

                @test st.q[1] ≈ m_star rtol = 3e-2
                @test full_cov(man, st.q) ≈ Σ_star rtol = 5e-2
            end
        end
    end

    @testset "DiagNormal recovers the mean-field posterior" begin
        # Diagonal Hessian ⇒ the exact posterior is itself diagonal, so the
        # mean-field families recover it exactly: m* = -b ./ a, σ²* = 1 ./ a.
        rng = MersenneTwister(202)
        a = [3.0, 1.0, 0.5, 2.0]
        b = randn(rng, 4)
        gradient(z) = a .* z + b
        m_star = -b ./ a
        var_star = 1 ./ a

        for man in manifolds
            @testset "$(nameof(typeof(man)))" begin
                rule = NaturalDescent(η; tau=1.0, scale=1.0, meanfield=true, manifold=man)
                st = Optimisers.init(rule, zeros(4))
                st = run_nd!(MersenneTwister(7), rule, st; gradient, nsteps=steps, nsamp=nsamp)

                @test st.q[1] ≈ m_star atol = 8e-2
                @test diag_var(man, st.q) ≈ var_star rtol = 5e-2
            end
        end
    end
end

@testset "NaturalDescent relative clipping of the gradient samples (all manifolds)" begin
    @test_throws ArgumentError NaturalDescent(0.01; clip = -1)
    manifolds = (LieGroupManifold(), RiemannianManifold(), EuclidianManifold())
    for man in manifolds, meanfield in (false, true)
        @testset "$(nameof(typeof(man))) $(meanfield ? "DiagNormal" : "FullNormal")" begin
            d = meanfield ? 4 : 3
            rng = MersenneTwister(meanfield ? 202 : 101)
            if meanfield
                a = [3.0, 1.0, 0.5, 2.0]; b = randn(rng, d); A = Diagonal(a)
            else
                Q = qr(randn(rng, d, d)).Q |> Matrix; A = Symmetric(Q * Diagonal([3.0, 1.5, 0.6]) * Q'); b = randn(rng, d)
            end
            gradient(z) = A * z + b
            mkrule(; clip = Inf) = NaturalDescent(0.01; tau = 1.0, scale = 1.0, meanfield, manifold = man, clip)

            # off by default: the running statistics stay untouched
            off = run_nd!(MersenneTwister(7), mkrule(), Optimisers.init(mkrule(), zeros(d)); gradient, nsteps = 10, nsamp = 8)
            @test off.momentum[4] == (0.0, 0.0)
            rule = mkrule(clip = 10.0)
            st = Optimisers.init(rule, zeros(d))

            # a well behaved Gaussian target is recovered with clipping too (same problem and tolerances as the test above)
            st = run_nd!(MersenneTwister(7), rule, st; gradient, nsteps = 8000, nsamp = 64)
            @test st.q[1] ≈ -(A \ b) atol = 8e-2
            meanfield ? (@test diag_var(man, st.q) ≈ 1 ./ diag(A) rtol = 5e-2) : (@test full_cov(man, st.q) ≈ inv(A) rtol = 5e-2)

            # one improbable gradient (50 times the usual size): q changes far less with clipping (an unclipped step may even break the update: counted as an infinite change)
            function change(rule)
                try
                    st = run_nd!(MersenneTwister(3), rule, Optimisers.init(rule, zeros(d)); gradient, nsteps = 1000, nsamp = 8)
                    logscale(st) = meanfield ? sum(log.(sqrt.(diag_var(man, st.q)))) : 0.5 * logdet(full_cov(man, st.q))
                    l0 = logscale(st); empty!(st.epsilon); push!(st.epsilon, ones(d))
                    st, _ = Optimisers.apply!(rule, st, st.q[1], [50 .* gradient(NaturalOptimisers.sample(rule, st, 1))])
                    for _ in 1:100
                        st = run_nd!(MersenneTwister(4), rule, st; gradient, nsteps = 1, nsamp = 8)
                    end
                    return abs(logscale(st) - l0) / d
                catch
                    return Inf
                end
            end
            free = change(mkrule()); clipped = change(mkrule(clip = 5.0))
            @test isfinite(clipped)
            @test clipped < free / 2
            println("   spike: mean change of log scale without clipping $(round(free; digits = 3)), with clip = 5: $(round(clipped; digits = 3))")
        end
    end
end

@testset "`scale` is the initial standard deviation" begin
    for manifold in (LieGroupManifold(), RiemannianManifold(), EuclidianManifold()), meanfield in (true, false),
        T in (Float32, Float64), scale in (0.1, 1.0, 3.0)

        rule = NaturalDescent(T(0.1); scale, meanfield, manifold)
        state = Optimisers.init(rule, zeros(T, 3))
        # Unit vectors as noise: with a zero mean, the draws are the columns of the scale factor F, Σ = F Fᵀ.
        empty!(state.epsilon)
        append!(state.epsilon, [T.((1:3) .== i) for i in 1:3])
        F = reduce(hcat, [NaturalOptimisers.sample(rule, state, i) for i in 1:3])

        @test eltype(F) == T
        @test F * F' ≈ T(scale)^2 * I
    end
end

@testset "`initq` flattens a matrix for a full-covariance rule" begin
    for manifold in (LieGroupManifold(), RiemannianManifold(), EuclidianManifold())
        rule = NaturalDescent(0.1; meanfield=false, manifold)
        @test initq(rule, zeros(2, 3); scale=0.5) == initq(rule, zeros(6); scale=0.5)
    end
end
