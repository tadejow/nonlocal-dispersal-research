# ==============================================================================
# KGSAsym.jl
#
# Stationary Klausmeier--Gray--Scott model with an ASYMMETRIC non-local seed
# dispersal kernel in a closed habitat Omega = (0,L)^dim, dim = 1 or 2
# (Sections 4-5 of papers/spectrum/asymmetrical):
#
#   0 = d_v L v + v^2 w_water - B v                   (vegetation v)
#   0 = d_w Δ w_water - v^2 w_water - w_water + A     (water, Neumann BC)
#
#   L v(x) = ∫ J(x,y) v(y) dy - b(x) v(x),   b(x) = ∫ J(y,x) dy,
#   J(x,y) = w(x) - w(y) + j(x,y) + a(x)           (Assumption 2.1, (A1)-(A4))
#
# Choice of the kernel parts (see README_julia.md):
#   j(x,y) = j_p(|x-y|) = C_p exp(-λ_p |x-y|^p),  p ∈ {1,2,4}, unit mass,
#            second moment m2 (=1, as in the symmetric Julia/Python runs);
#   w(x)   = δ q(x) / |Ω|,       q : Ω -> [0,1] habitat quality ("welfare");
#   a(x)   = δ (max q - min q + α r(x)) / |Ω|,   r ≥ 0 optional attractivity;
#   kernel = "linear": w(x) = η x_1 with η = δ/(L|Ω|) (q = x_1/L, a constant),
#            i.e. a uniform drift towards x_1 = L (seed transport along a slope);
#   kernel = "balanced": ideal-free kernel, see balanced_welfare.
# Then w, a ≥ 0, j symmetric ≥ 0, J ≥ j ≥ 0, J(x,x) ≥ j_p(0) > 0, and the
# drift is Γ = |Ω|(2w - 2w̄ + a - ā) = δ(2(q - q̄) + α(r - r̄)).
# δ = 0 gives exactly the symmetric Neumann problem with kernel j_p.
#
# Discretisation: cell-centred grid, n cells per direction, h = L/n.
#   * j is truncated where j_p < cut_tol * j_p(0) (sparse) and normalised to
#     unit mass on the infinite lattice (as in the symmetric 2D code);
#   * the rank-two part (w(x)+a(x))·1 - 1·w(y) is NOT stored densely: two
#     scalar unknowns are added,  m = mean(v) = ∫ v/|Ω|  and  s = ∫ (q/|Ω|) v,
#     (both O(v), so they do not dominate the arclength norm),
#     so the whole Jacobian is sparse (UMFPACK);
#   * b is computed from the discrete kernel, hence  Σ_i (L v)_i h^dim = 0
#     exactly (discrete mass conservation);
#   * water: 3-point / 5-point Laplacian with reflecting ghost cells.
# Unknown vector: x = [v (ncell); w_water (ncell); m; s].
# ==============================================================================
module KGSAsym

using LinearAlgebra, SparseArrays, SpecialFunctions, Statistics, Printf
import KrylovKit
import BifurcationKit as BK

export Grid, make_grid, kernel_constants, build_model, F!, Jac, uniform_state,
       newton!, record_solution, assumption_check, AugShiftInvertEig, stationary_eig,
       relax_stable, pseudo_transient!, sync_aux!

# ------------------------------------------------------------------------------
# Grid
# ------------------------------------------------------------------------------
struct Grid
    dim::Int
    n::Int            # cells per direction
    L::Float64        # side length
    h::Float64
    hd::Float64       # cell volume h^dim
    ncell::Int
    X::Matrix{Float64}  # ncell × dim cell centres; linear index k = i + (j-1) n
end

function make_grid(dim::Int, n::Int, L::Float64)
    h = L / n
    xs = ((1:n) .- 0.5) .* h
    if dim == 1
        X = reshape(collect(xs), n, 1)
    elseif dim == 2
        X = zeros(n * n, 2)
        for j in 1:n, i in 1:n
            k = i + (j - 1) * n
            X[k, 1] = xs[i]; X[k, 2] = xs[j]
        end
    else
        error("dim must be 1 or 2")
    end
    return Grid(dim, n, L, h, h^dim, n^dim, X)
end

volume(g::Grid) = g.ncell * g.hd

# ------------------------------------------------------------------------------
# Generalised Gaussian journey kernel j_p(r) = C exp(-λ r^p)
#   dim = 1: ∫_R j = 1,   ∫ z^2 j = m2   (same constants as run-tipping-point.jl)
#   dim = 2: ∫_R² j = 1,  ∫ |z|^2 j = m2 (m2 = 1 reproduces C_SUB_2D, C_SG_2D of
#            run-bifurcation-2d.jl / get_bifurcation_diagram.py for p = 1, 4)
# ------------------------------------------------------------------------------
function kernel_constants(p::Real, dim::Int; m2::Real = 1.0)
    if dim == 1
        λ = (gamma(3 / p) / (gamma(1 / p) * m2))^(p / 2)
        C = p * λ^(1 / p) / (2 * gamma(1 / p))
    else
        λ = (gamma(4 / p) / (gamma(2 / p) * m2))^(p / 2)
        C = p * λ^(2 / p) / (2π * gamma(2 / p))
    end
    return C, λ
end

"""Sparse matrix Kj with (Kj v)_i ≈ ∫ j(x_i, y) v(y) dy (truncated, lattice-normalised)."""
function journey_matrix(g::Grid, p::Real; m2 = 1.0, cut_tol = 1e-10)
    C, λ = kernel_constants(p, g.dim; m2)
    rcut = (-log(cut_tol) / λ)^(1 / p)
    R = min(ceil(Int, rcut / g.h), g.n - 1)
    jfun(r) = C * exp(-λ * r^p)
    # offsets within the cut-off radius and lattice normalisation on Z^dim
    offs = Tuple{Int,Int,Float64}[]
    Rn = ceil(Int, rcut / g.h)            # normalise on the untruncated-by-domain lattice
    Z = 0.0
    if g.dim == 1
        for o in -Rn:Rn
            r = abs(o) * g.h
            r <= rcut || continue
            val = jfun(r); Z += val * g.hd
            abs(o) <= R && push!(offs, (o, 0, val))
        end
    else
        for oj in -Rn:Rn, oi in -Rn:Rn
            r = hypot(oi, oj) * g.h
            r <= rcut || continue
            val = jfun(r); Z += val * g.hd
            (abs(oi) <= R && abs(oj) <= R) && push!(offs, (oi, oj, val))
        end
    end
    n = g.n
    Is = Int[]; Js = Int[]; Vs = Float64[]
    sizehint!(Is, g.ncell * length(offs)); sizehint!(Js, g.ncell * length(offs)); sizehint!(Vs, g.ncell * length(offs))
    if g.dim == 1
        for i in 1:n, (o, _, val) in offs
            k = i + o
            1 <= k <= n || continue
            push!(Is, i); push!(Js, k); push!(Vs, val * g.hd / Z)
        end
    else
        for j in 1:n, i in 1:n
            row = i + (j - 1) * n
            for (oi, oj, val) in offs
                ii = i + oi; jj = j + oj
                (1 <= ii <= n && 1 <= jj <= n) || continue
                push!(Is, row); push!(Js, ii + (jj - 1) * n); push!(Vs, val * g.hd / Z)
            end
        end
    end
    return sparse(Is, Js, Vs, g.ncell, g.ncell), (C = C, λ = λ, rcut = rcut, Z = Z)
end

"""Neumann (reflecting) Laplacian, cell-centred, conservative."""
function neumann_laplacian(g::Grid)
    n = g.n
    D = spdiagm(-1 => ones(n - 1), 0 => -2.0 .* ones(n), 1 => ones(n - 1))
    D[1, 1] = -1.0; D[n, n] = -1.0
    D ./= g.h^2
    if g.dim == 1
        return D
    else
        In = sparse(1.0I, n, n)
        return kron(In, D) + kron(D, In)   # k = i + (j-1)n: i (x) is the fast index
    end
end

# ------------------------------------------------------------------------------
# Habitat quality q(x) ∈ [0,1] (welfare) and optional attractivity r(x) ≥ 0
# ------------------------------------------------------------------------------
# Smooth random landscape: cosine series (Neumann-compatible) with a Gaussian
# spectrum of correlation length ℓ and normal amplitudes from a fixed seed.
# It is a function of x (not of the grid), normalised to [0,1] on a fine
# reference grid, so mesh refinement sees the same landscape.
function _lcg_normals(seed::Integer, N::Int)
    st = UInt64(seed) * 0x9E3779B97F4A7C15 + 0x2545F4914F6CDD1D
    u() = (st = st * 0x5851F42D4C957F2D + 0x14057B7EF767814F; ((st >> 11) + 0.5) / 2.0^53)
    z = zeros(N)
    for i in 1:N
        z[i] = sqrt(-2log(u())) * cos(2π * u())          # Box–Muller
    end
    return z
end

function random_landscape(L::Real, dim::Int, ℓ::Real, seed::Integer)
    K = max(4, ceil(Int, 3L / (π * ℓ) * 2))                # modes up to exp(-9) of the spectrum
    spec(k) = exp(-(k * π * ℓ / L)^2 / 4)
    if dim == 1
        a = _lcg_normals(seed, K) .* [spec(k) for k in 1:K]
        f = x -> sum(a[k] * cos(k * π * x[1] / L) for k in 1:K)
        ref = [f((t,)) for t in range(0, L; length = 4001)]
    else
        z = reshape(_lcg_normals(seed, (K + 1)^2), K + 1, K + 1)
        a = [z[k1+1, k2+1] * spec(hypot(k1, k2)) * (k1 + k2 > 0) for k1 in 0:K, k2 in 0:K]
        f = x -> sum(a[k1+1, k2+1] * cos(k1 * π * x[1] / L) * cos(k2 * π * x[2] / L)
                     for k1 in 0:K, k2 in 0:K if a[k1+1, k2+1] != 0)
        t = range(0, L; length = 201)
        ref = [f((s1, s2)) for s1 in t, s2 in t]
    end
    lo, hi = extrema(ref)
    return x -> clamp((f(x) - lo) / (hi - lo), 0.0, 1.0)
end

function habitat_profile(kind::AbstractString, g::Grid; width = nothing, seed = 1)
    L = g.L
    wd = isnothing(width) ? (g.dim == 1 ? 2.0 : L / 10) : width
    gauss(c) = [exp(-sum(abs2, g.X[k, :] .- c) / (2wd^2)) for k in 1:g.ncell]
    c0 = fill(0.5L, g.dim)
    if kind == "flat" || kind == "none"
        return zeros(g.ncell)
    elseif kind == "bump"            # one favourable site (run-on depression)
        return gauss(c0)
    elseif kind == "gradient"        # monotone quality gradient along x (slope)
        return g.X[:, 1] ./ L
    elseif kind == "two_patches"     # two favourable sites of unequal quality
        c1 = g.dim == 1 ? [0.3L] : [0.3L, 0.3L]
        c2 = g.dim == 1 ? [0.75L] : [0.75L, 0.7L]
        return gauss(c1) .+ 0.6 .* gauss(c2)
    elseif kind == "random"          # patchy landscape, correlation length = width
        f = random_landscape(L, g.dim, wd, seed)
        return [f(Tuple(g.X[k, :])) for k in 1:g.ncell]
    elseif kind == "ring"            # 2D: favourable annulus (only meaningful in 2D)
        r0 = 0.3L
        return [exp(-(norm(g.X[k, :] .- c0) - r0)^2 / (2wd^2)) for k in 1:g.ncell]
    else
        error("unknown habitat profile '$kind'")
    end
end

# ------------------------------------------------------------------------------
# Balanced (ideal-free) kernel: choose w and a ≡ α such that the resource
# profile m is the principal eigenfunction of L, i.e. L m = 0 exactly.
#   With a ≡ α the condition L m = 0 is linear in w; its solution (up to a
#   constant, fixed by min w = 0) is
#     w_m = (κ - g)/(M + |Ω| m),   g = L_j m + α (M - |Ω| m),   M = ∫ m,
#     κ   = ∫ g/(M+|Ω|m) / ∫ 1/(M+|Ω|m).
#   (A4) J ≥ 0 holds if α ≥ osc(w_m); α is the fixed point α = osc(w_m(α)),
#   which exists (contraction) when osc((m̂-1)/(m̂+1)) < 1, m̂ = m / mean(m).
# All integrals are the discrete (midpoint) sums, so L m = 0 to round-off.
# ------------------------------------------------------------------------------
function balanced_welfare(m::AbstractVector, Kj, bj, hd, Om; tol = 1e-14, maxit = 10_000)
    M = hd * sum(m)
    Ljm = Kj * m .- bj .* m
    D = M .+ Om .* m
    mhat = m ./ (M / Om)
    contraction = maximum((mhat .- 1) ./ (mhat .+ 1)) - minimum((mhat .- 1) ./ (mhat .+ 1))
    contraction < 1 || error("resource too heterogeneous for an admissible balanced kernel: osc((m̂-1)/(m̂+1)) = $contraction ≥ 1")
    function wfor(α)
        gg = Ljm .+ α .* (M .- Om .* m)
        κ = sum(gg ./ D) / sum(1 ./ D)
        u = (κ .- gg) ./ D
        return u .- minimum(u)
    end
    α = 0.0
    for it in 1:maxit
        αn = maximum(wfor(α)) - minimum(wfor(α))
        abs(αn - α) <= tol * max(1.0, αn) && (α = αn; break)
        α = αn
    end
    w = wfor(α)
    return w, fill(α, length(m)), contraction
end

# ------------------------------------------------------------------------------
# Model assembly
# ------------------------------------------------------------------------------
"""
    build_model(g; p, A, B, d_v, d_w, delta, profile, width, alpha, attract, m2, cut_tol)

Returns a NamedTuple of parameters/operators used by `F!` and `Jac`. The
asymmetry strength `delta` and the rainfall `A` are continuation parameters.
"""
function build_model(g::Grid; p = 2.0, A = 2.0, B = 0.45, d_v = 1.0, d_w = 5.0,
                     delta = 0.0, profile = "bump", width = nothing,
                     alpha = 0.0, attract = "none", m2 = 1.0, cut_tol = 1e-10,
                     kernel = "welfare", delta_target = delta, seed = 1)
    d_w > d_v || @warn "Modelling rule violated: water should diffuse faster than seeds (d_w > d_v)."
    Kj, kinfo = journey_matrix(g, p; m2, cut_tol)
    Lap = neumann_laplacian(g)
    Om = volume(g)
    q = habitat_profile(profile, g; width, seed)
    r = habitat_profile(attract, g; width, seed = seed + 1)
    bj = vec(sum(Kj; dims = 1))                        # ∫ j(y,x) dy
    res = ones(g.ncell)                                # resource m (balanced kernel only)
    contraction = NaN
    if kernel == "welfare"
        # w = δ q/|Ω|, a = δ (max q - min q + α r)/|Ω|
        qn = q ./ Om                                       # w = δ qn
        an = ((maximum(q) - minimum(q)) .+ alpha .* r) ./ Om   # a = δ an
    elseif kernel == "linear"
        # w(x) = η x_1, η = δ/(L|Ω|): drift Γ = 2δ(x_1/L - 1/2) ∈ [-δ, δ] (same scale as the
        # welfare kernel); a = δ (max - min of x_1/L + α r)/|Ω| ≥ w(y) - w(x), hence J ≥ j ≥ 0
        q = g.X[:, 1] ./ g.L
        qn = q ./ Om
        an = ((maximum(q) - minimum(q)) .+ alpha .* r) ./ Om
    elseif kernel == "balanced"
        # resource m = 1 + δ_target q; at δ = δ_target the kernel is balanced
        # (L m = 0); δ ∈ [0, δ_target] interpolates linearly from the symmetric
        # kernel (J stays admissible: J = j + (δ/δ_target)(w(x)-w(y)+a), all ≥ 0)
        res = 1 .+ delta_target .* q
        if delta_target > 0
            wb, ab, contraction = balanced_welfare(res, Kj, bj, g.hd, Om)
            qn = wb ./ delta_target; an = ab ./ delta_target
        else
            qn = zeros(g.ncell); an = zeros(g.ncell)
        end
    else
        error("unknown kernel type '$kernel' (welfare | linear | balanced)")
    end
    bq = g.hd * (sum(qn) + sum(an)) .- Om .* qn        # b = bj + δ bq
    return (g = g, nc = g.ncell, hd = g.hd, Om = Om, Kj = Kj, Lap = Lap,
            q = q, r = r, qn = qn, an = an, bj = bj, bq = bq, res = res,
            href = 1 .+ delta_target .* q,             # habitat m = 1 + δ q (IFD reference)
            kernel = String(kernel), contraction = contraction,
            A = Float64(A), B = Float64(B), d_v = Float64(d_v), d_w = Float64(d_w),
            δ = Float64(delta), p = Float64(p), alpha = Float64(alpha), kinfo = kinfo)
end

# ------------------------------------------------------------------------------
# Residual and sparse (augmented) Jacobian
# ------------------------------------------------------------------------------
function F!(f, x, P)
    n = P.nc
    v = view(x, 1:n); w = view(x, n+1:2n)
    m = x[2n+1]; s = x[2n+2]
    fv = view(f, 1:n); fw = view(f, n+1:2n)
    δ = P.δ
    mul!(fv, P.Kj, v)
    @. fv = P.d_v * (fv + δ * P.Om * (P.qn + P.an) * m - δ * s - (P.bj + δ * P.bq) * v) + v * v * w - P.B * v
    mul!(fw, P.Lap, w)
    @. fw = P.d_w * fw - v * v * w - w + P.A
    f[2n+1] = m - P.hd * sum(v) / P.Om
    f[2n+2] = s - P.hd * dot(P.qn, v)
    return f
end

F(x, P) = F!(similar(x), x, P)

function Jac(x, P)
    n = P.nc
    v = x[1:n]; w = x[n+1:2n]
    δ = P.δ
    Jvv = P.d_v .* P.Kj + spdiagm(0 => -P.d_v .* (P.bj .+ δ .* P.bq) .+ 2 .* v .* w .- P.B)
    Jvw = spdiagm(0 => v .* v)
    Jwv = spdiagm(0 => -2 .* v .* w)
    Jww = P.d_w .* P.Lap + spdiagm(0 => -(v .* v) .- 1.0)
    colm = sparse(reshape(P.d_v * δ * P.Om .* (P.qn .+ P.an), n, 1))
    cols = sparse(reshape(fill(-P.d_v * δ, n), n, 1))
    Z1 = spzeros(n, 1)
    rowm = sparse(reshape(fill(-P.hd / P.Om, n), 1, n))
    rows = sparse(reshape(-P.hd .* P.qn, 1, n))
    Z1t = spzeros(1, n)
    return [Jvv Jvw colm cols;
            Jwv Jww Z1   Z1;
            rowm Z1t sparse([1.0]) sparse([0.0]);
            rows Z1t sparse([0.0]) sparse([1.0])]
end

# ------------------------------------------------------------------------------
# Uniform kinetic state and a plain Newton solver (used for the start-up
# continuation in δ, before the BifurcationKit continuation in A)
# ------------------------------------------------------------------------------
"""Upper uniform state v_{*,3}, w = A/(1+v^2) (requires A ≥ 2B), augmented."""
function uniform_state(P; branch = :upper)
    A, B = P.A, P.B
    disc = A^2 - 4B^2
    disc >= 0 || error("A = $A < 2B: no vegetated uniform state")
    v0 = branch == :upper ? (A + sqrt(disc)) / (2B) : (A - sqrt(disc)) / (2B)
    w0 = A / (1 + v0^2)
    n = P.nc
    v = fill(v0, n)
    return vcat(v, fill(w0, n), P.hd * sum(v) / P.Om, P.hd * dot(P.qn, v))
end

function newton!(x, P; tol = 1e-10, maxit = 50, verbose = false)
    f = F(x, P)
    nf = norm(f, Inf)
    for it in 1:maxit
        nf < tol && return x, true, it - 1
        dx = Jac(x, P) \ f
        t = 1.0
        while t > 1e-4                         # backtracking
            xn = x .- t .* dx
            fn = F(xn, P); nfn = norm(fn, Inf)
            if isfinite(nfn) && nfn < (1 - 1e-4 * t) * nf
                x .= xn; f = fn; nf = nfn; break
            end
            t /= 2
        end
        t <= 1e-4 && return x, false, it
        verbose && @printf("    newton it %2d  |F| = %.3e\n", it, nf)
    end
    return x, nf < tol, maxit
end

# ------------------------------------------------------------------------------
# Dynamics-following solvers (drought protocol): pseudo-transient continuation
# = implicit Euler for v_t = F_v, w_t = F_w (the two auxiliary equations are
# algebraic) with a step that grows as the residual drops (SER). It follows the
# dynamics to an attractor; a final eigenvalue check (and kicks along the
# unstable direction, towards lower biomass) makes sure the state is stable.
# ------------------------------------------------------------------------------
function sync_aux!(x, P)
    n = P.nc
    @views x[2n+1] = P.hd * sum(x[1:n]) / P.Om
    @views x[2n+2] = P.hd * dot(P.qn, x[1:n])
    return x
end

function pseudo_transient!(x, P; tol = 1e-10, dt0 = 0.1, dtmax = 1e8, maxit = 3000, growth = 2.0,
                           shrink = 0.5)
    n = P.nc
    Md = vcat(ones(2n), zeros(2))
    sync_aux!(x, P)
    f = F(x, P); r = norm(f, Inf); dt = dt0
    for it in 1:maxit
        r < tol && return true
        dx = (spdiagm(0 => Md ./ dt) - Jac(x, P)) \ f
        xn = x .+ dx
        @views xn[1:2n] .= max.(xn[1:2n], 0.0)
        sync_aux!(xn, P)
        fn = F(xn, P); rn = norm(fn, Inf)
        if isfinite(rn)
            x .= xn; f = fn
            dt = min(dt * clamp(r / max(rn, 1e-300), shrink, growth), dtmax)
            r = rn
        else
            dt /= 4
            dt < 1e-12 && return false
        end
    end
    return r < tol
end

# phase 1: implicit Euler that follows the transient (dt never shrinks, dt <= 10), needed
# for the slow passage near the ghost of a fold; phase 2: SER polishing of the end state
_relax!(x, P, tol) =
    pseudo_transient!(x, P; tol, dt0 = 0.1, dtmax = 10.0, growth = 1.5, shrink = 1.0, maxit = 1500) ||
    pseudo_transient!(x, P; tol)

"""Stable steady state reached from x0 by the dynamics at the parameters P.
Returns (x, ok, leading Re λ)."""
function relax_stable(x0, P; tol = 1e-10, kicks = 4, eps = 5e-2, nev = 8, σ = 0.05)
    n = P.nc
    x = copy(x0)
    sync_aux!(x, P)
    s = NaN
    # kick along the leading eigenvector (towards lower biomass) whenever the current
    # state is unstable: x0 itself (fold ghost or a steady state that lost stability at
    # a branch point) and every unstable steady state the relaxation stops at
    for k in 0:kicks
        λ, V, _, _ = AugShiftInvertEig(; σ)(Jac(x, P), nev)
        s = real(λ[1])
        if s > 1e-8
            φ = real.(V[1])[1:2n]
            φ ./= maximum(abs.(φ))
            sgn = sum(view(φ, 1:n)) > 0 ? -1.0 : 1.0   # towards lower biomass (drought)
            scale = eps * max(maximum(view(x, 1:n)), 1.0)
            @views x[1:2n] .= max.(x[1:2n] .+ sgn * scale .* φ, 0.0)
        elseif k > 0
            return x, true, s
        end
        _relax!(x, P, tol) || return x, false, s
    end
    λ, _, _, _ = AugShiftInvertEig(; σ)(Jac(x, P), nev)
    s = real(λ[1])
    return x, s < 1e-8, s
end

# ------------------------------------------------------------------------------
# Diagnostics
# ------------------------------------------------------------------------------
function record_solution(x, P)
    n = P.nc
    v = view(x, 1:n); w = view(x, n+1:2n)
    return (v_mean = sum(v) * P.hd / P.Om, v_max = maximum(v), v_min = minimum(v),
            w_mean = sum(w) * P.hd / P.Om,
            budget = abs(P.B * sum(v) * P.hd + sum(w) * P.hd - P.A * P.Om) / (P.A * P.Om),
            # distance to the ideal free distribution v ∝ m = 1 + δ q (L1 of normalised densities, ∈ [0,2])
            ifd_mismatch = sum(abs.(v ./ max(sum(v), 1e-300) .- P.href ./ sum(P.href))),
            # single-cell concentration: v_max / max over the neighbouring cells (> 1.5 => unresolved spike)
            spike_ratio = spike_ratio(v, P.g),
            # essential-spectrum indicator: max_x (2 v w - B - d_v b(x)). The non-local
            # operator does not smooth, so where this is > 0 a single point grows on its
            # own (the multiplication part of the linearisation is unstable) and the
            # state concentrates (Dirac-like, mesh dependent): continuous steady
            # states require ess_max < 0.
            ess_max = maximum(2 .* v .* w .- P.B .- P.d_v .* (P.bj .+ P.δ .* P.bq)))
end

"""Ratio of the maximum of v to the largest value in the neighbouring cells.
Resolved profiles give ≈ 1; one-cell concentrations (states whose amplitude
grows under mesh refinement, typically in a boundary cell) give ≫ 1."""
function spike_ratio(v, g::Grid)
    k = argmax(v)
    n = g.n
    nb = Float64[]
    if g.dim == 1
        k > 1 && push!(nb, v[k-1]); k < n && push!(nb, v[k+1])
    else
        i = mod1(k, n); j = div(k - 1, n) + 1
        i > 1 && push!(nb, v[k-1]); i < n && push!(nb, v[k+1])
        j > 1 && push!(nb, v[k-n]); j < n && push!(nb, v[k+n])
    end
    return v[k] / max(maximum(nb), 1e-300)
end

"""
Check of Assumption 2.1 (A1)-(A4) and of the spectral-gap condition
(Assumption 2.2) for the discrete kernel:
    λ_1 + |Ω| min w  >  -min_x ( ∫ j(x,y) dy - |Ω| w(x) ),
with λ_1 the largest non-zero eigenvalue of L_j (computed with KrylovKit).
"""
function assumption_check(P)
    δ = P.δ
    w = δ .* P.qn; a = δ .* P.an
    # J(x,y) - j(x,y) = w(x) - w(y) + a(x) ≥ min(a) + min(w) - max(w)
    Jmin_lower = minimum(a) + minimum(w) - maximum(w)
    Lj = P.Kj - spdiagm(0 => P.bj)          # symmetric
    vals, _, _ = KrylovKit.eigsolve(Lj, rand(P.nc), 3, :LR; issymmetric = true, tol = 1e-9, krylovdim = 40)
    vals = sort(real.(vals); rev = true)
    λ1 = vals[2]                             # vals[1] ≈ 0 (constants)
    lhs = λ1 + P.Om * minimum(w)
    rhs = -minimum(P.bj .- P.Om .* w)
    Γ = P.Om .* (2 .* w .- 2 * mean(w) .+ a .- mean(a))
    return (w_nonneg = minimum(w) >= 0, a_nonneg = minimum(a) >= 0,
            J_nonneg = Jmin_lower >= -1e-14, J_diag_pos = true,
            lambda0 = vals[1], lambda1 = λ1, gap_lhs = lhs, gap_rhs = rhs, gap_ok = lhs > rhs,
            Gamma_min = minimum(Γ), Gamma_max = maximum(Γ))
end

# ------------------------------------------------------------------------------
# Eigen-solver for the augmented system: shift-invert on the Schur complement.
# The true Jacobian of the (v,w) system is S = Jvv,ww - C D^{-1} R, where the
# last two rows/columns of the augmented Jacobian are R, C, D (= I).
# (S - σ I)^{-1} x = first 2n entries of the augmented solve with σ subtracted
# only on the first 2n diagonal entries. Returns the nev eigenvalues of S
# closest to σ, sorted by decreasing real part (BifurcationKit convention).
# ------------------------------------------------------------------------------
struct AugShiftInvertEig <: BK.AbstractMFEigenSolver
    σ::Float64
    tol::Float64
    krylovdim::Int
end
AugShiftInvertEig(; σ = 0.05, tol = 1e-9, krylovdim = 60) = AugShiftInvertEig(σ, tol, krylovdim)

function (eig::AugShiftInvertEig)(J, nev; kwargs...)
    N = size(J, 1)
    ns = N - 2
    shift = vcat(fill(eig.σ, ns), zeros(2))
    Fct = lu(J - spdiagm(0 => shift))
    buf = zeros(N)
    op(x) = begin
        buf[1:ns] .= x; buf[ns+1:end] .= 0.0
        y = Fct \ buf
        y[1:ns]
    end
    x0 = rand(ns) .- 0.5
    nev2 = min(nev, ns - 2)
    μ, vecs, info = KrylovKit.eigsolve(op, x0, nev2, :LM; tol = eig.tol,
                                       krylovdim = max(eig.krylovdim, 2nev2 + 10), maxiter = 300)
    λ = eig.σ .+ 1 ./ μ
    # extend eigenvectors with the two auxiliary components (m, s) = -R φ
    Rm = J[ns+1:end, 1:ns]
    full = [vcat(φ, -(Rm * φ)) for φ in vecs]
    idx = sortperm(λ; by = real, rev = true)
    return Complex.(λ[idx]), full[idx], info.converged >= nev2, info.numops
end

BK.geteigenvector(::AugShiftInvertEig, vecs, n::Union{Int, AbstractVector{Int64}}) = vecs[n]

"""Leading eigenvalues of the true (v,w) Jacobian at x (diagnostics)."""
stationary_eig(x, P; nev = 10, σ = 0.05) = AugShiftInvertEig(; σ)(Jac(x, P), nev)[1]

end # module
