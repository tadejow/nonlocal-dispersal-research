# Cluster job: ~1 min sanity check of the 1D code (run this first).
include(joinpath(@__DIR__, "..", "run-bifurcation-asym-1d.jl"))
run_1d("test"; out = joinpath(@__DIR__, "..", "..", "output", "julia_test_1d"), overwrite = true)
