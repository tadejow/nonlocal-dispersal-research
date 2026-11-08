# ==============================================================================
# Cluster job: 2D bifurcation experiment, BALANCED (ideal-free) kernel, p = 2.
# Resource m = 1 + δ q (q = random landscape, seed 1), δ ∈ {1, 2}, preset "server":
# n = 64, d_v = 2, d_w ∈ {5, 10}, drought protocol.
# Symmetric reference (δ = 0): asym_2d_p2_delta0.jl.
# GUI: script = this file, dependencies = julia/Project.toml, 4 CPUs, 16 GB RAM.
# Output: pipelines/pipeline_kgs_asymmetric/output/julia_bifurcation_2d/  (tag *_dv2_bal-random1_*)
# ==============================================================================
include(joinpath(@__DIR__, "..", "run-bifurcation-asym-2d.jl"))

run_2d("server"; kernel = "balanced", profile = "random", p = [2.0], delta = [1.0, 2.0], blas_threads = 4)
