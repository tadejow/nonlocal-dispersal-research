# Cluster job: ~1 min sanity check of the balanced kernel (1D and 2D), random landscape.
include(joinpath(@__DIR__, "..", "run-bifurcation-asym-1d.jl"))
run_1d("test"; kernel = "balanced", profile = "random", delta = [1.0], dw = [10.0],
       out = joinpath(@__DIR__, "..", "..", "output", "julia_test_1d"), overwrite = true)
include(joinpath(@__DIR__, "..", "run-bifurcation-asym-2d.jl"))
run_2d("test"; kernel = "balanced", profile = "random", delta = [1.0], dw = [10.0],
       out = joinpath(@__DIR__, "..", "..", "output", "julia_test_2d"), overwrite = true)
