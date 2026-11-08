# ==============================================================================
# Runner.jl -- shared driver for run-bifurcation-asym-1d.jl / -2d.jl
#
#   1. uniform state v_{*,3} at A = A_max for the symmetric kernel (δ = 0);
#   2. natural continuation (Newton) in δ from 0 to the target asymmetry;
#   3. pseudo-arclength continuation (BifurcationKit, PALC) in the rainfall A
#      from A_max downwards, through folds (also unstable branches), with
#      stability from the leading eigenvalues and detection of bifurcations;
#   4. profiles v, w saved every `save_every` continuation steps AND whenever
#      A crosses a multiple of `save_dA`;
#   5. optional branch switching at the first `switch` branch points.
# ==============================================================================
# --- environment: activate and instantiate julia/Project.toml (Julia 1.10) -----
# (needed when a job script is started directly, e.g. from the cluster GUI)
import Pkg
if Base.active_project() != joinpath(@__DIR__, "Project.toml")
    Pkg.activate(@__DIR__)
end
Pkg.instantiate()

include(joinpath(@__DIR__, "KGSAsym.jl"))
using .KGSAsym
using BifurcationKit, LinearAlgebra, SparseArrays, Statistics, Printf, DelimitedFiles, Dates
const BK = BifurcationKit

# ------------------------------------------------------------------------------
# Command-line parsing:  --key value   (lists as comma separated: --p 1,2,4)
# ------------------------------------------------------------------------------
function parse_args(args, defaults::Dict{String,Any})
    cfg = copy(defaults)
    i = 1
    while i <= length(args)
        a = args[i]
        startswith(a, "--") || error("unexpected argument '$a' (use --key value)")
        key = a[3:end]
        haskey(cfg, key) || error("unknown option --$key. Known: $(join(sort(collect(keys(cfg))), ", "))")
        i + 1 <= length(args) || error("missing value for --$key")
        val = args[i+1]
        old = cfg[key]
        cfg[key] = old isa Vector{Float64} ? parse.(Float64, split(val, ",")) :
                   old isa Vector{String}  ? String.(split(val, ",")) :
                   old isa Float64 ? parse(Float64, val) :
                   old isa Int ? parse(Int, val) :
                   old isa Bool ? parse(Bool, val) : String(val)
        i += 2
    end
    return cfg
end

fmt(x) = replace(@sprintf("%g", x), "." => "p")

function case_tag(cfg, p, δ, dw)
    prof = cfg["profile"] == "random" ? "random$(get(cfg, "seed", 1))" : cfg["profile"]
    prof = cfg["kernel"] == "balanced" ? "bal-$(prof)" : cfg["kernel"] == "linear" ? "lin" : prof
    dv = cfg["dv"] == 1 ? "" : "_dv$(fmt(cfg["dv"]))"          # d_v = 1: tags as before
    "dim$(cfg["dim"])_p$(fmt(p))_delta$(fmt(δ))_dw$(fmt(dw))$(dv)_$(prof)_n$(cfg["n"])"
end

# ------------------------------------------------------------------------------
# One continuation run
# ------------------------------------------------------------------------------
function run_case(cfg, p, δ, dw; outroot)
    t0 = time()
    tag = case_tag(cfg, p, δ, dw)
    outdir = joinpath(outroot, tag)
    if dw <= cfg["dv"]
        println("[skip] $tag: d_w = $dw <= d_v = $(cfg["dv"]) (water must diffuse faster than seeds)")
        return nothing
    end
    if isfile(joinpath(outdir, "branch.csv")) && !cfg["overwrite"]
        println("[skip] $tag (branch.csv exists, use --overwrite true)")
        return nothing
    end
    mkpath(outdir)
    println("\n", "="^78, "\n[case] $tag   ($(now()))\n", "="^78)

    g = make_grid(cfg["dim"], cfg["n"], cfg["L"])
    P0 = build_model(g; p, A = cfg["Amax"], B = cfg["B"], d_v = cfg["dv"], d_w = dw,
                     delta = 0.0, profile = cfg["profile"], width = cfg["width"] > 0 ? cfg["width"] : nothing,
                     alpha = cfg["alpha"], attract = cfg["attract"], m2 = cfg["m2"], cut_tol = cfg["cut_tol"],
                     kernel = cfg["kernel"], delta_target = δ, seed = get(cfg, "seed", 1))
    @printf("  cells = %d, unknowns = %d, nnz(Kj) = %d, kernel cut-off r = %.2f\n",
            P0.nc, 2P0.nc + 2, nnz(P0.Kj), P0.kinfo.rcut)

    # --- 1-2: start-up continuation in δ at A = A_max ---------------------------
    x = uniform_state(P0)
    P = P0
    δcur, dδ = 0.0, δ / max(cfg["delta_steps"], 1)
    while δcur < δ - 1e-14
        δtry = min(δ, δcur + dδ)
        Ptry = merge(P0, (δ = δtry,))
        xtry, ok, _ = newton!(copy(x), Ptry; tol = 1e-10)
        if ok
            x, P, δcur = xtry, Ptry, δtry
            dδ = min(2dδ, δ)
        else
            dδ /= 2
            dδ < 1e-6 && error("δ start-up continuation failed at δ = $δcur")
        end
    end
    P = merge(P0, (δ = δ,))
    x, ok, _ = newton!(x, P; tol = 1e-10)
    ok || error("Newton failed at the starting point")
    ev0 = stationary_eig(x, P; nev = 6)
    chk = assumption_check(P)
    @printf("  start: A = %.3f, δ = %.3f, mean v = %.4f, leading Re λ = %.3e\n",
            P.A, δ, record_solution(x, P).v_mean, real(ev0[1]))
    println("  assumptions: ", chk)
    flush(stdout)

    # --- 3: PALC in A -------------------------------------------------------------
    snaps = Vector{Vector{Float64}}()
    meta = Vector{NTuple{3,Float64}}()          # (step, A, v_mean)
    allx = Dict{Int,Vector{Float64}}()          # all states of the current branch (drought protocol)
    lastA = Ref(P.A)
    save_every, save_dA = cfg["save_every"], cfg["save_dA"]
    function finalise(z, tau, step, contres; k...)
        A = z.p
        crossed = save_dA > 0 && floor(A / save_dA + 1e-9) != floor(lastA[] / save_dA + 1e-9)
        if (save_every > 0 && step % save_every == 0) || crossed || step == 0
            push!(snaps, copy(z.u))
            push!(meta, (step, A, sum(view(z.u, 1:P.nc)) * P.hd / P.Om))
        end
        lastA[] = A
        cfg["drought"] && (allx[step] = copy(z.u))
        if cfg["progress"] > 0 && step % cfg["progress"] == 0
            @printf("    step %5d  A = %.5f  mean v = %.5f  (%.0f s)\n", step, A,
                    sum(view(z.u, 1:P.nc)) * P.hd / P.Om, time() - t0)
            flush(stdout)
        end
        return true
    end
    rec(xx, A; k...) = record_solution(xx, merge(P, (A = A,)))

    prob = BifurcationProblem(F!, x, P, (@optic _.A); J = Jac, record_from_solution = rec)
    eig = AugShiftInvertEig(; σ = cfg["eig_shift"])
    opt_newton = NewtonPar(tol = cfg["newton_tol"], max_iterations = 25, verbose = false, eigsolver = eig)
    make_opts(pmax) = ContinuationPar(p_min = cfg["Amin"], p_max = pmax + 1e-9,
                           ds = -cfg["ds"], dsmin = cfg["dsmin"], dsmax = cfg["dsmax"],
                           max_steps = cfg["max_steps"], nev = cfg["nev"],
                           detect_bifurcation = cfg["detect_bifurcation"], n_inversion = 6,
                           max_bisection_steps = 20, tol_stability = 1e-8,
                           newton_options = opt_newton, save_sol_every_step = 0,
                           detect_loop = false)
    opts = make_opts(cfg["Amax"])
    br = continuation(prob, PALC(), opts; normC = norminf, verbosity = cfg["verbosity"],
                      finalise_solution = finalise)
    @printf("  PALC done: %d steps, A ∈ [%.4f, %.4f], %d special points, %.0f s\n",
            length(br), minimum(br.param), maximum(br.param), length(br.specialpoint), time() - t0)

    save_branch(outdir, "", br, snaps, meta, P)
    xs_main = copy(allx)

    # --- 4b: drought protocol: after each loss of stability (fold / bifurcation)
    # jump to the stable state reached by the dynamics at A - jump_dA and continue.
    # Segments are saved as branch_seg1.csv, branch_seg2.csv, ...
    if cfg["drought"]
        brk, xs, seg = br, xs_main, 0
        while seg < cfg["max_segments"]
            b, st = brk.branch, brk.stable
            k = findfirst(i -> st[i-1] && !st[i], 2:length(b))
            isnothing(k) && break                       # stable down to A_min (or never stable)
            kk = k                                      # (2:length)[k] - 1 = last stable index
            haskey(xs, b.step[kk]) || break
            A_new = b.param[kk] - cfg["jump_dA"]
            A_new <= cfg["Amin"] && break
            Pn = merge(P, (A = A_new,))
            xn, okn, sn = relax_stable(xs[b.step[kk]], Pn)
            vm = record_solution(xn, Pn).v_mean
            @printf("  [drought] stability lost at A = %.4f -> jump to A = %.4f: mean v %.4f -> %.4f (%s)\n",
                    b.param[kk], A_new, b.v_mean[kk], vm, okn ? "stable" : "NOT converged")
            flush(stdout)
            if !okn
                em = record_solution(xs[b.step[kk]], Pn).ess_max
                @printf("  [drought] no continuous stable state: %s\n", em > 0 ?
                        "concentration (essential spectrum, ess_max = $(round(em; digits = 4)) > 0)" : "relaxation failed")
                break
            end
            vm >= cfg["desert_v"] || break              # desert reached
            seg += 1
            empty!(snaps); empty!(meta); empty!(allx); lastA[] = A_new
            probn = BifurcationProblem(F!, xn, Pn, (@optic _.A); J = Jac, record_from_solution = rec)
            brk = continuation(probn, PALC(), make_opts(A_new); normC = norminf, verbosity = 0,
                               finalise_solution = finalise)
            save_branch(outdir, "_seg$(seg)", brk, snaps, meta, P)
            xs = copy(allx)
        end
        @printf("  [drought] %d segments, %.0f s\n", seg, time() - t0)
    end

    # --- 5: optional branch switching (e.g. symmetric case, Turing points) ---------
    nsw = 0
    for (ib, sp) in enumerate(br.specialpoint)
        nsw >= cfg["switch"] && break
        sp.type in (:bp, :nd) || continue
        # a "bp" where the branch turns around in A is the fold itself (real eigenvalue
        # through 0 at the turning point): nothing to switch to
        i = findfirst(==(sp.step), br.branch.step)
        if !isnothing(i) && 2 < i < length(br) - 1
            Ab = br.branch.param
            (Ab[i-2] - Ab[i]) * (Ab[i+2] - Ab[i]) > 0 && continue
        end
        nsw += 1
        try
            empty!(snaps); empty!(meta); lastA[] = sp.param
            br2 = continuation(br, ib, opts;
                               normC = norminf, verbosity = 0, finalise_solution = finalise,
                               δp = -cfg["ds"])
            br2 isa AbstractVector && (br2 = br2[1])
            @printf("  branch %d from %s at A = %.4f: %d steps\n", nsw, sp.type, sp.param, length(br2))
            save_branch(outdir, "_bp$(nsw)", br2, snaps, meta, P)
        catch err
            println("  branch switching at point $ib (A = $(sp.param)) failed: ", sprint(showerror, err)[1:min(end, 300)])
        end
    end

    write_grid(outdir, P)
    write_config(outdir, cfg, P, p, δ, dw, chk, ev0, time() - t0, length(br))
    println("  -> $outdir  ($(round(time() - t0; digits = 1)) s)")
    flush(stdout)
    return br
end

# ------------------------------------------------------------------------------
# Output
# ------------------------------------------------------------------------------
function save_branch(outdir, suffix, br, snaps, meta, P)
    b = br.branch
    stab = br.stable
    nun = hasproperty(b, :n_unstable) ? b.n_unstable : fill(-1, length(b))
    open(joinpath(outdir, "branch$(suffix).csv"), "w") do io
        println(io, "step,A,v_mean,v_max,v_min,w_mean,budget_defect,ifd_mismatch,spike_ratio,ess_max,stable,n_unstable")
        for k in eachindex(b)
            @printf(io, "%d,%.10g,%.10g,%.10g,%.10g,%.10g,%.3e,%.6g,%.6g,%.6g,%d,%d\n", b.step[k], b.param[k],
                    b.v_mean[k], b.v_max[k], b.v_min[k], b.w_mean[k], b.budget[k], b.ifd_mismatch[k],
                    b.spike_ratio[k], b.ess_max[k], stab[k], nun[k])
        end
    end
    open(joinpath(outdir, "specialpoints$(suffix).csv"), "w") do io
        println(io, "type,step,A,v_mean,status,interval_lo,interval_hi")
        for sp in br.specialpoint
            sp.type in (:endpoint,) && continue
            @printf(io, "%s,%d,%.10g,%.10g,%s,%.10g,%.10g\n", sp.type, sp.step, sp.param,
                    sp.printsol.v_mean, sp.status, sp.interval[1], sp.interval[2])
        end
    end
    isempty(snaps) && return
    n = P.nc
    step2stable = Dict(b.step[k] => stab[k] for k in eachindex(b))
    writedlm(joinpath(outdir, "profiles_v$(suffix).csv"), hcat([s[1:n] for s in snaps]...), ',')
    writedlm(joinpath(outdir, "profiles_w$(suffix).csv"), hcat([s[n+1:2n] for s in snaps]...), ',')
    open(joinpath(outdir, "profiles_meta$(suffix).csv"), "w") do io
        println(io, "snapshot,step,A,v_mean,stable")
        for (i, (st, A, vm)) in enumerate(meta)
            @printf(io, "%d,%d,%.10g,%.10g,%d\n", i, Int(st), A, vm, get(step2stable, Int(st), -1))
        end
    end
end

function write_grid(outdir, P)
    g = P.g
    Γ = P.Om .* (2 .* P.δ .* P.qn .- 2 * mean(P.δ .* P.qn) .+ P.δ .* P.an .- mean(P.δ .* P.an))
    open(joinpath(outdir, "grid.csv"), "w") do io
        println(io, g.dim == 1 ? "x,q,r,m_habitat,w_welfare,a_attract,Gamma" : "x,y,q,r,m_habitat,w_welfare,a_attract,Gamma")
        for k in 1:g.ncell
            coords = join((@sprintf("%.10g", c) for c in g.X[k, :]), ",")
            @printf(io, "%s,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g\n", coords, P.q[k], P.r[k], P.href[k],
                    P.δ * P.qn[k], P.δ * P.an[k], Γ[k])
        end
    end
end

function write_config(outdir, cfg, P, p, δ, dw, chk, ev0, elapsed, nsteps)
    open(joinpath(outdir, "config.txt"), "w") do io
        println(io, "# KGS asymmetric bifurcation run, $(now())")
        for k in sort(collect(keys(cfg)))
            println(io, "$k = $(cfg[k])")
        end
        println(io, "\n# this case\np = $p\ndelta = $δ\nd_w = $dw\nd_v = $(P.d_v)")
        println(io, "kernel: C = $(P.kinfo.C), lambda = $(P.kinfo.λ), r_cut = $(P.kinfo.rcut), lattice mass Z = $(P.kinfo.Z)")
        println(io, "cells = $(P.nc), h = $(P.g.h), |Omega| = $(P.Om)")
        println(io, "kernel type = $(P.kernel)")
        if P.kernel == "linear"
            println(io, "linear kernel: w(x) = eta*x_1, eta = delta/(L|Omega|) = $(P.δ / (P.g.L * P.Om)), a = $(P.δ * P.an[1])")
        end
        if P.kernel == "balanced"
            Lm = P.Kj * P.res .+ P.δ .* (P.Om .* (P.qn .+ P.an) .* (P.hd * sum(P.res) / P.Om) .- P.hd * sum(P.qn .* P.res)) .-
                 (P.bj .+ P.δ .* P.bq) .* P.res
            println(io, "balanced kernel: resource m = 1 + delta*q, |L m|_inf = $(maximum(abs.(Lm))), contraction = $(P.contraction), alpha = $(P.δ * P.an[1])")
        end
        println(io, "\n# Assumption 2.1 / 2.2 check\n", join(["$k = $(getfield(chk, k))" for k in keys(chk)], "\n"))
        println(io, "\n# leading eigenvalues at the start point\n", join(string.(ev0), "\n"))
        println(io, "\nsteps = $nsteps\nelapsed_s = $elapsed")
    end
end

# ------------------------------------------------------------------------------
# Entry point
# ------------------------------------------------------------------------------
"""
    config(defaults, presets, preset; overrides...)

Configuration = defaults, then the chosen preset, then keyword overrides,
e.g. `config(DEFAULTS_1D, PRESETS_1D, "server"; p = [1.0], dw = [5.0])`.
"""
function config(defaults, presets, preset::AbstractString; overrides...)
    haskey(presets, preset) || error("unknown preset '$preset'; available: $(join(sort(collect(keys(presets))), ", "))")
    cfg = copy(defaults)
    for (k, v) in presets[preset]
        cfg[k] = v
    end
    for (k, v) in overrides
        key = String(k)
        haskey(cfg, key) || error("unknown option '$key'")
        old = cfg[key]
        cfg[key] = old isa Vector{Float64} ? Float64.(collect(v)) :
                   old isa Float64 ? Float64(v) : old isa Int ? Int(v) : v
    end
    cfg["preset"] = preset
    return cfg
end

function main(args, defaults)
    cfg = parse_args(args, defaults)
    cfg["blas_threads"] > 0 && BLAS.set_num_threads(cfg["blas_threads"])
    outroot = isempty(cfg["out"]) ? joinpath(@__DIR__, "..", "output", "julia_bifurcation_$(cfg["dim"])d") : cfg["out"]
    outroot = abspath(outroot)
    mkpath(outroot)
    println("BLAS threads: ", BLAS.get_num_threads(), ",  Julia threads: ", Threads.nthreads())
    println("output: $outroot")
    flush(stdout)
    for p in cfg["p"], δ in cfg["delta"], dw in cfg["dw"]
        try
            run_case(cfg, p, δ, dw; outroot)
        catch err
            println("[FAILED] ", case_tag(cfg, p, δ, dw), ": ", sprint(showerror, err))
            cfg["stop_on_error"] && rethrow()
        end
        GC.gc()
    end
end
