# ==============================================================================
# Cluster job: 1D bifurcation diagram, BALANCED (ideal-free) kernel, p = 4.
# Resource m = 1 + δ q (q = random landscape, seed 1), kernel built so that L m = 0 exactly;
# δ ∈ {0, 0.5, 1, 2, 3} (δ = 0: symmetric), d_v = 2, d_w ∈ {5, 10, 20}, n = 800,
# drought protocol + branch switching at the first 2 branch points (Turing branches for δ = 0).
# GUI: script = this file, dependencies = julia/Project.toml, 4 CPUs, 8 GB RAM.
# Output: pipelines/pipeline_kgs_asymmetric/output/julia_bifurcation_1d/  (tag *_dv2_bal-random1_*)
# ==============================================================================
include(joinpath(@__DIR__, "..", "run-bifurcation-asym-1d.jl"))

run_1d("server"; kernel = "balanced", profile = "random", p = [4.0], delta = [0.0, 0.5, 1.0, 2.0, 3.0],
       switch = 2, blas_threads = 4)
