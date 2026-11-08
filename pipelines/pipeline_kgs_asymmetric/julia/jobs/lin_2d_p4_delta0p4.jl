# ==============================================================================
# Cluster job: 2D bifurcation experiment, LINEAR asymmetric kernel, p = 4, δ = 0.4.
# w(x) = η x_1, η = δ/(L|Ω|) (uniform drift in the x direction), a constant (J ≥ j ≥ 0;
# δ < 0.43 keeps the spectral-gap condition, Assumption 2.2);
# preset "server": n = 64, d_v = 2, d_w ∈ {5, 10}, drought protocol.
# Symmetric reference (δ = 0): asym_2d_p4_delta0.jl.
# GUI: script = this file, dependencies = julia/Project.toml, 4 CPUs, 16 GB RAM.
# Output: pipelines/pipeline_kgs_asymmetric/output/julia_bifurcation_2d/  (tag *_dv2_lin_*)
# ==============================================================================
include(joinpath(@__DIR__, "..", "run-bifurcation-asym-2d.jl"))

run_2d("server"; kernel = "linear", p = [4.0], delta = [0.4], blas_threads = 4)
