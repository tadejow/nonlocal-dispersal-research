# KGS pipeline with asymmetric dispersal (pipeline_kgs_asymmetric)

Numerical experiments for Sections 4–5 of the paper
`papers/spectrum/asymmetrical` ("Asymmetric case of non-local dispersal ...").

Model (stationary, 1D habitat Ω = (0, L), closed habitat):

    0 = d_v L v + v² w − B v                     vegetation, asymmetric non-local dispersal
    0 = d_w w'' − v² w − w + A,  w'(0)=w'(L)=0    water, local diffusion
    L v(x) = ∫ J(x,y) v(y) dy − b(x) v(x),   b(x) = ∫ J(y,x) dy
    J(x,y) = ω(x) − ω(y) + j(x,y) + a(x)

with ω = (δ/L)·(habitat quality profile), a = (δ/L)·max ω (so J ≥ 0) and
j a Gaussian (or Laplace) kernel with standard deviation σ. The asymmetry drift
is then Γ(x) = 2δ(ω(x) − mean ω); δ = 0 is the symmetric case.

## Files

* `model.py` – discretisation (cell-centred, midpoint quadrature; exact discrete
  mass conservation), water solution operator `W(v)`, residual/Jacobian,
  steady-state solver (pseudo-transient continuation → stable states, or plain
  Newton), linear stability, water budget check.
* `experiments.py` – the four experiments of Section 5 with a CLI.

## Running

```powershell
..\..\venv\Scripts\python.exe experiments.py --preset minimal
..\..\venv\Scripts\python.exe experiments.py --preset minimal --exp tipping --paper-figures ..\..\papers\spectrum\asymmetrical\figures
```

| experiment    | question for ecologists                                         | minimal (N=200) |
|---------------|-----------------------------------------------------------------|-----------------|
| `profiles`    | Where does vegetation settle under directed seed dispersal?     | ~5 s            |
| `bifurcation` | How does biomass respond to decreasing rainfall?                | ~1.5 min        |
| `drought`     | What does the vegetation look like as rainfall decreases?       | ~40 s           |
| `tipping`     | How does asymmetry move the rainfall tipping point A_c?         | ~9 min          |
| `validation`  | Check of the small-dispersal expansion (Prop. 4.3)              | ~5 s            |

Outputs: `output/<preset>/kgs_<exp>.png`, raw data in `kgs_<exp>.npz`,
timings in `run_log.json`.

## Server preset

`--preset server` uses N=1600 cells, rainfall steps 0.01 / 0.0025, 31 asymmetry
levels and 7 water-diffusion levels (all d_w > d_v = 1). Cost is dominated by dense 2N×2N linear
solves (O(N³)) and eigenvalue computations in `bifurcation`; run experiments
as separate jobs, e.g.

```bash
for e in profiles bifurcation tipping validation; do
  nohup python experiments.py --preset server --exp $e > log_$e.txt 2>&1 &
done
```

Planned next steps: 2D habitats (sparse/FFT-based quadrature for the non-local
term instead of the dense matrix), fat-tailed journey kernels (`journey="laplace"`),
and pseudo-arclength continuation to also trace the unstable branches.

## Notes

* When several experiments run in parallel, set `OMP_NUM_THREADS=1`
  (otherwise the BLAS threads compete and runs become ~20× slower).
* Known resolution issue: for the symmetric kernel with fast water diffusion
  (δ ≲ 0.125, d_w ≥ 5) and low rainfall, the solver finds states concentrated
  in a single boundary cell, whose amplitude grows under mesh refinement. They
  are flagged by `boundary_spike()`, drawn with crosses / open markers and
  excluded from A_c. Resolving them is a task for the server runs.
