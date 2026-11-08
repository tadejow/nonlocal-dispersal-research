# ==============================================================================
# Cluster job: 2D bifurcation experiment, kernel exponent p = 1, asymmetry δ = 0.5
# (δ = 0: symmetric kernel), preset "server" (n = 64, d_v = 2, d_w ∈ {5, 10}).
# GUI: script = this file, dependencies = julia/Project.toml, 4 CPUs, 16 GB RAM.
# Output: pipelines/pipeline_kgs_asymmetric/output/julia_bifurcation_2d/  (tag *_dv2_*)
# ==============================================================================
include(joinpath(@__DIR__, "..", "run-bifurcation-asym-2d.jl"))

run_2d("server"; p = [1.0], delta = [0.5], blas_threads = 4)
