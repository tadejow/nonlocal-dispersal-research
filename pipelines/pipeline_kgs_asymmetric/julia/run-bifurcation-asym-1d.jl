# ==============================================================================
# 1D bifurcation diagram (rainfall A) of the KGS model with ASYMMETRIC
# non-local seed dispersal, Omega = (0, L), closed habitat (Neumann type).
# Counterpart of pipelines/pipeline_klausmeier/1d_simulations/run-bifurcation-1d.jl
# (BifurcationKit, PALC in A), with profiles saved along the branch.
#
# Cluster (GUI): start this file, or one of the job files asym_1d_p*.jl, with
# julia/Project.toml as dependencies. No command-line arguments are needed:
# edit the block "CELL 3: RUN" at the bottom (preset and overrides).
#
# Terminal (optional):  julia --project=. run-bifurcation-asym-1d.jl --p 1 --dw 5
# ==============================================================================
include(joinpath(@__DIR__, "Runner.jl"))

#%%
# ==============================================================================
# CELL 1: Default parameters (d_v = 2 in all experiments; preset "section5" = the
# earlier setting of Section 5 of the paper, d_v = 1, d_w ∈ {2, 5, 10})
# ==============================================================================
const DEFAULTS_1D = Dict{String,Any}(
    "dim" => 1,
    "p" => [1.0, 2.0, 4.0],          # journey kernel exponent: exp(-λ|x-y|^p)
    "delta" => [0.0, 0.25, 0.5, 1.0],# asymmetry strength (0 = symmetric kernel)
    "dw" => [5.0, 10.0, 20.0],       # water diffusion (d_w > d_v)
    "dv" => 2.0,                     # seed dispersal rate (d_v = 1: single-cell concentration, README)
    "B" => 0.45,
    "L" => 20.0,
    "n" => 400,                      # cells
    "m2" => 1.0,                     # second moment (variance) of the journey kernel
    "profile" => "bump",             # habitat quality q: bump | gradient | two_patches | random | flat
    "width" => 0.0,                  # width of the bumps (0 -> 2.0 in 1D)
    "kernel" => "welfare",           # welfare: w = δq/|Ω| | linear: w = ηx, η = δ/(L|Ω|) | balanced: ideal-free, L m = 0, m = 1 + δq
    "seed" => 1,                     # seed of the random landscape (profile = "random")
    "attract" => "none",             # extra attractivity profile r (none | bump | ...)
    "alpha" => 0.0,                  # a = δ (max q - min q + α r)/|Ω|
    "cut_tol" => 1e-10,              # kernel truncation (relative)
    "Amax" => 2.0, "Amin" => 0.05,
    "ds" => 0.005, "dsmin" => 1e-6, "dsmax" => 0.02,
    "max_steps" => 3000,
    "nev" => 12, "eig_shift" => 0.05, "detect_bifurcation" => 3,
    "newton_tol" => 1e-9,
    "delta_steps" => 10,
    "save_every" => 25,              # profile every k continuation steps (0 = off)
    "save_dA" => 0.05,               # ... and whenever A crosses a multiple of save_dA (0 = off)
    "switch" => 0,                   # branch switching at the first k branch points
    "drought" => true,               # drought protocol: after each loss of stability jump to the next stable state
    "jump_dA" => 0.005,              # ... at A_fold - jump_dA
    "max_segments" => 40, "desert_v" => 0.05,   # stop when mean v < desert_v
    "out" => "",                     # "" -> ../output/julia_bifurcation_1d
    "overwrite" => false, "stop_on_error" => false,
    "verbosity" => 0, "progress" => 100,
    "blas_threads" => 0,             # 0 = Julia default; set to the number of allocated CPUs
    "preset" => "paper",
)

#%%
# ==============================================================================
# CELL 2: Presets
# ==============================================================================
const PRESETS_1D = Dict{String,Dict{String,Any}}(
    "paper" => Dict(),
    # earlier setting of Section 5 (d_v = 1); reproduces model.py
    "section5" => Dict("dv" => 1.0, "dw" => [2.0, 5.0, 10.0]),
    # finer grid, more asymmetry levels (server runs)
    "server" => Dict("n" => 800, "ds" => 0.002, "dsmax" => 0.01, "max_steps" => 8000,
                     "save_every" => 20, "save_dA" => 0.025,
                     "delta" => [0.0, 0.125, 0.25, 0.5, 0.75, 1.0]),
    # parameters of run-bifurcation-1d.jl (vegetation d_u = 2, water d_v = 80, |Ω| = 50)
    "symmetric_jl" => Dict("L" => 50.0, "dv" => 2.0, "dw" => [80.0], "Amax" => 3.0, "n" => 300),
    # ~1 minute sanity check
    "test" => Dict("n" => 80, "p" => [2.0], "delta" => [0.5], "dw" => [5.0], "max_steps" => 400),
)

run_1d(preset::AbstractString = "paper"; overrides...) =
    main(String[], config(DEFAULTS_1D, PRESETS_1D, preset; overrides...))

#%%
# ==============================================================================
# CELL 3: RUN (only when this file is started directly, not when included)
# ==============================================================================
if abspath(PROGRAM_FILE) == @__FILE__
    if isempty(ARGS)
        PRESET = "server"
        run_1d(PRESET)                                   # e.g. run_1d(PRESET; p = [1.0], dw = [5.0])
    else                                                 # terminal: --preset server --p 1 ...
        i = findfirst(==("--preset"), ARGS)
        preset = isnothing(i) ? "paper" : ARGS[i+1]
        rest = isnothing(i) ? ARGS : vcat(ARGS[1:i-1], ARGS[i+2:end])
        main(rest, config(DEFAULTS_1D, PRESETS_1D, preset))
    end
end
