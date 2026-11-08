# Cluster job: ~1 min sanity check of the 2D code (run this first).
include(joinpath(@__DIR__, "..", "run-bifurcation-asym-2d.jl"))
run_2d("test"; out = joinpath(@__DIR__, "..", "..", "output", "julia_test_2d"), overwrite = true)
