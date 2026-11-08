# ==============================================================================
# Cluster job: 1D bifurcation diagram, LINEAR asymmetric kernel, p = 4.
# w(x) = η x, η = δ/(L|Ω|) (uniform drift towards x = L, e.g. seeds carried along a slope),
# a constant (J ≥ j ≥ 0); δ ∈ {0, 0.1, 0.2, 0.3, 0.4} (δ = 0: symmetric; δ < 0.49 keeps the
# spectral-gap condition, Assumption 2.2), preset "server":
# n = 800, d_v = 2, d_w ∈ {5, 10, 20}, drought protocol.
# GUI: script = this file, dependencies = julia/Project.toml, 4 CPUs, 8 GB RAM.
# Output: pipelines/pipeline_kgs_asymmetric/output/julia_bifurcation_1d/  (tag *_dv2_lin_*)
# ==============================================================================
include(joinpath(@__DIR__, "..", "run-bifurcation-asym-1d.jl"))

run_1d("server"; kernel = "linear", p = [4.0], delta = [0.0, 0.1, 0.2, 0.3, 0.4], blas_threads = 4)
