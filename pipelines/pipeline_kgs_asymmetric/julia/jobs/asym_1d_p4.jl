# ==============================================================================
# Cluster job: 1D bifurcation diagram, kernel exponent p = 4,
# preset "server" (n = 800, δ ∈ {0, 0.125, 0.25, 0.5, 0.75, 1}, d_v = 2, d_w ∈ {5, 10, 20}).
# GUI: script = this file, dependencies = julia/Project.toml, 4 CPUs, 8 GB RAM.
# Output: pipelines/pipeline_kgs_asymmetric/output/julia_bifurcation_1d/  (tag *_dv2_*)
# ==============================================================================
include(joinpath(@__DIR__, "..", "run-bifurcation-asym-1d.jl"))

run_1d("server"; p = [4.0], blas_threads = 4)
