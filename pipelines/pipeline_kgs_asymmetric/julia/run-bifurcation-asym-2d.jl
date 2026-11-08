# ==============================================================================
# 2D bifurcation experiment (rainfall A) of the KGS model with ASYMMETRIC
# non-local seed dispersal on the square habitat Omega = (0, L)^2, closed
# habitat (Neumann type). Comparable with the symmetric 2D runs
# (pipelines/pipeline_klausmeier/1d_simulations/run-bifurcation-2d.jl and
# 2d_simulations/get_bifurcation_diagram.py): the symmetric part of the kernel
# is the radial generalised Gaussian j_p(r) = C_p exp(-λ_p r^p), p = 1, 2, 4,
# with unit mass and E|z|^2 = m2 (= 1 as there); δ = 0 is the symmetric case.
#
# Cluster (GUI): start this file, or one of the job files asym_2d_p*_delta*.jl, with
# julia/Project.toml as dependencies. No command-line arguments are needed:
# edit the block "CELL 3: RUN" at the bottom (preset and overrides).
#
# Profiles are stored column-wise (one column = one snapshot, cells in the
# order k = i + (j-1) n, x fast); grid.csv holds the coordinates.
# ==============================================================================
include(joinpath(@__DIR__, "Runner.jl"))

#%%
# ==============================================================================
# CELL 1: Default parameters
# ==============================================================================
const DEFAULTS_2D = Dict{String,Any}(
    "dim" => 2,
    "p" => [1.0, 2.0, 4.0],          # journey kernel exponent: exp(-λ r^p)
    "delta" => [0.0, 0.5, 1.0],      # asymmetry strength (0 = symmetric kernel)
    "dw" => [5.0],                   # water diffusion (d_w > d_v)
    "dv" => 2.0,                     # seed dispersal rate (d_v = 1: single-cell concentration, README)
    "B" => 0.45,
    "L" => 40.0,
    "n" => 48,                       # cells per direction (n^2 cells)
    "m2" => 1.0,                     # E|z|^2 of the journey kernel
    "profile" => "bump",             # habitat quality q: bump | gradient | two_patches | random | ring | flat
    "width" => 0.0,                  # width of the bumps (0 -> L/10 in 2D)
    "kernel" => "welfare",           # welfare: w = δq/|Ω| | linear: w = ηx, η = δ/(L|Ω|) | balanced: ideal-free, L m = 0, m = 1 + δq
    "seed" => 1,                     # seed of the random landscape (profile = "random")
    "attract" => "none",             # extra attractivity profile r (none | bump | ...)
    "alpha" => 0.0,                  # a = δ (max q - min q + α r)/|Ω|
    "cut_tol" => 1e-10,              # kernel truncation (relative)
    "Amax" => 2.0, "Amin" => 0.05,
    "ds" => 0.01, "dsmin" => 1e-6, "dsmax" => 0.03,
    "max_steps" => 1500,
    "nev" => 12, "eig_shift" => 0.05, "detect_bifurcation" => 3,
    "newton_tol" => 1e-9,
    "delta_steps" => 10,
    "save_every" => 10,              # profile every k continuation steps (0 = off)
    "save_dA" => 0.05,               # ... and whenever A crosses a multiple of save_dA (0 = off)
    "switch" => 0,                   # branch switching at the first k branch points
    "drought" => true,               # drought protocol: after each loss of stability jump to the next stable state
    "jump_dA" => 0.005,              # ... at A_fold - jump_dA
    "max_segments" => 40, "desert_v" => 0.05,   # stop when mean v < desert_v
    "out" => "",                     # "" -> ../output/julia_bifurcation_2d
    "overwrite" => false, "stop_on_error" => false,
    "verbosity" => 0, "progress" => 10,
    "blas_threads" => 0,             # 0 = Julia default; set to the number of allocated CPUs
    "preset" => "paper",
)

#%%
# ==============================================================================
# CELL 2: Presets
# ==============================================================================
const PRESETS_2D = Dict{String,Dict{String,Any}}(
    "paper" => Dict(),
    # earlier setting (d_v = 1)
    "section5" => Dict("dv" => 1.0),
    # finer grid (≈ 5.5 s per continuation step for p = 1 on 4 cores)
    "server" => Dict("n" => 64, "ds" => 0.005, "dsmax" => 0.02, "max_steps" => 3000,
                     "dw" => [5.0, 10.0], "save_every" => 10, "save_dA" => 0.025),
    # parameters of run-bifurcation-2d.jl: |Ω| = 60^2, veg. d_u = 0.1, water d_v = 40
    "symmetric_jl" => Dict("L" => 60.0, "dv" => 0.1, "dw" => [40.0], "Amax" => 1.8, "n" => 48),
    # parameters of get_bifurcation_diagram.py: |Ω| = 80^2, d_u = 1, d_v = 50
    "symmetric_py" => Dict("L" => 80.0, "dv" => 1.0, "dw" => [50.0], "Amax" => 1.8, "n" => 64),
    # ~1 minute sanity check
    "test" => Dict("n" => 16, "L" => 20.0, "p" => [2.0], "delta" => [0.5], "dw" => [5.0], "max_steps" => 300),
)

run_2d(preset::AbstractString = "paper"; overrides...) =
    main(String[], config(DEFAULTS_2D, PRESETS_2D, preset; overrides...))

#%%
# ==============================================================================
# CELL 3: RUN (only when this file is started directly, not when included)
# ==============================================================================
if abspath(PROGRAM_FILE) == @__FILE__
    if isempty(ARGS)
        PRESET = "server"
        run_2d(PRESET)                                   # e.g. run_2d(PRESET; p = [1.0], delta = [0.5])
    else                                                 # terminal: --preset server --p 1 ...
        i = findfirst(==("--preset"), ARGS)
        preset = isnothing(i) ? "paper" : ARGS[i+1]
        rest = isnothing(i) ? ARGS : vcat(ARGS[1:i-1], ARGS[i+2:end])
        main(rest, config(DEFAULTS_2D, PRESETS_2D, preset))
    end
end
