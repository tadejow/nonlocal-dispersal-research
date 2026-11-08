# Cluster job: ~1 min sanity check of the linear kernel w(x) = η x (1D and 2D).
include(joinpath(@__DIR__, "..", "run-bifurcation-asym-1d.jl"))
run_1d("test"; kernel = "linear", delta = [0.4], dw = [10.0],
       out = joinpath(@__DIR__, "..", "..", "output", "julia_test_1d"), overwrite = true)
include(joinpath(@__DIR__, "..", "run-bifurcation-asym-2d.jl"))
run_2d("test"; kernel = "linear", delta = [0.4], dw = [10.0],
       out = joinpath(@__DIR__, "..", "..", "output", "julia_test_2d"), overwrite = true)
