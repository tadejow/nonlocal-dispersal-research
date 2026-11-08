# Julia bifurcation experiments (asymmetric kernel)

Bifurcation diagrams in the rainfall `A` for the stationary KGS model with
asymmetric non-local seed dispersal (Sections 4–5 of `papers/spectrum/asymmetrical`),
in 1D and 2D. Same approach as the symmetric Julia scripts in
`pipelines/pipeline_klausmeier/1d_simulations/run-bifurcation-{1d,2d}.jl`
(BifurcationKit, pseudo-arclength continuation in `A`), but with the closed
habitat of the paper (Neumann-type non-local operator, Neumann water).

```
0 = d_v L v + v² w − B v,           L v = ∫ J(x,y) v(y) dy − b(x) v(x),  b(x) = ∫ J(y,x) dy
0 = d_w Δw − v² w − w + A,          ∂_n w = 0
J(x,y) = w(x) − w(y) + j(x,y) + a(x)
```

## Choice of the kernel parts

| part | choice | why |
|------|--------|-----|
| journey `j` | `j_p(|x−y|) = C_p exp(−λ_p |x−y|^p)`, `p ∈ {1, 2, 4}`, unit mass, second moment `m2 = 1` | the same kernels as the symmetric runs (`run-tipping-point.jl` in 1D; `C_SUB_2D`, `C_SG_2D` of the 2D scripts are `p = 1, 4` with `E|z|² = 1`) |
| welfare `w` | `w = δ q / |Ω|`, `q : Ω → [0,1]` habitat quality (`bump`, `gradient`, `two_patches`, `random`, 2D also `ring`) | (A1) `w ≥ 0`; `|Ω|` scaling makes the drift independent of the domain size |
| attractivity `a` | `a = δ (max q − min q + α r) / |Ω|`, default `α = 0` | (A3) `a ≥ 0`, and `w(x) − w(y) + a(x) ≥ 0`, hence (A4) `J ≥ j ≥ 0`, `J(x,x) ≥ j_p(0) > 0` |

So the drift is `Γ = δ (2(q − q̄) + α(r − r̄))`; `δ = 0` is exactly the symmetric
Neumann problem with the kernel `j_p`, which is the baseline for the comparison.
With `α = 0`, `profile = bump` and preset `section5` (`d_v = 1`) the 1D setting is the one of Section 5
(the Julia code reproduces `model.py`: mean biomass 4.10167 and leading
eigenvalue −0.418 at `A = 2, δ = 0.5, d_w = 5, N = 80`).
Every run checks Assumption 2.1 and the spectral-gap condition 2.2 on the discrete
kernel and writes the result to `config.txt`.

Water always diffuses faster than seeds (`d_w > d_v`); cases with `d_w ≤ d_v` are skipped.

## Linear kernel: `kernel = "linear"`

`w(x) = η x₁` with `η = δ/(L|Ω|)`, `a ≡ δ (max − min of x₁/L)/|Ω|` (so `J ≥ j ≥ 0`), i.e. the
welfare kernel with the gradient `q = x₁/L`: a uniform drift towards `x₁ = L` (seeds carried
along a slope), drift `Γ = 2δ(x₁/L − 1/2) ∈ [−δ, δ]` on the same scale as the other kernels.
The maximum of `w` lies on the boundary, where `∫ j` is smallest, so the spectral-gap
condition (Assumption 2.2) holds only for `δ < 0.49` in 1D and `δ < 0.43` in 2D
(welfare bump: `δ < 0.98`); the `lin_*` jobs stay in this range. Note that in
`J = w(x) − w(y) + j + a(x)` the asymmetric part does not depend on `|x − y|` (long-range
jumps); for large `δ` the shape of the state hardly changes with `δ`. Tag `lin`.

## Balanced (ideal-free) kernel: `kernel = "balanced"`

For a resource (habitat) profile `m = 1 + δ q` the welfare `w` and a constant
attractivity `a ≡ α` are chosen such that `𝓛 m = 0`, i.e. the principal
eigenfunction of the dispersal operator is exactly `m` (balanced dispersal /
ideal free distribution, McPeek–Holt 1992, Cantrell–Cosner–Lou 2010). With
`a ≡ α` the condition is linear in `w` and has the explicit solution

    w_m = (κ − g)/(M + |Ω| m) + const,   g = 𝓛_j m + α (M − |Ω| m),   M = ∫ m,
    κ   = ∫ g/(M+|Ω|m) / ∫ 1/(M+|Ω|m),

and (A4) holds for `α = osc(w_m(α))` (fixed point; exists when
`osc((m̂−1)/(m̂+1)) < 1`, `m̂ = m/m̄`). The discrete version is exact:
`|𝓛 m|∞ ≈ 1e−16` (written to `config.txt`). `δ = 0` is the symmetric kernel;
during the start-up the kernel is interpolated linearly from the symmetric one.
Output tags carry `bal-<profile>`; `branch.csv` has the column `ifd_mismatch`
(L1 distance between the normalised `v` and `m`).

The cluster jobs `bal_*` use the landscape `profile = "random"`: a smooth random
field (cosine series compatible with Neumann conditions, Gaussian spectrum with
correlation length `width`, default 2 in 1D and `L/10` in 2D, scaled to `[0, 1]`),
reproducible through `seed` (tag `random<seed>`), and `d_v = 2` (next section).

## Concentration in single cells (essential spectrum)

The non-local operator does not smooth. The linearisation at `(v, w)` contains the
multiplication operator `2 v w − B − d_v b(x)`, `b(x) = ∫ J(y,x) dy`, whose range is
essential spectrum. Where

    ess_max = max_x ( 2 v w − B − d_v b(x) ) > 0

a single point grows on its own and the state concentrates (Dirac-like, amplitude
growing under mesh refinement). Near the boundary only part of the kernel lies inside
`Ω`, so `b ≈ 0.5–0.7` there instead of 1, and with `d_v = 1`, `B = 0.45` the condition is
violated already at moderate rainfall (balanced kernel, random landscape, p = 1,
δ = 1, d_w = 5: from `A ≈ 1.69` on). With `d_v = 2` it holds along the whole branch
(`ess_max ≈ −0.7`). `branch.csv` has the columns `ess_max` and `spike_ratio`
(`v_max` / largest neighbouring value); `plot_bifurcation.py` draws states with
`ess_max ≥ 0` or `spike_ratio > 1.5` as grey crosses and excludes them from the lines.
Tipping points must be read from the resolved part only. Therefore all experiments use
`d_v = 2` (default of both run scripts, `d_w ∈ {5, 10, 20}` in 1D, `{5, 10}` in 2D); the earlier
setting is the preset `section5`. Runs with `d_v ≠ 1` carry `_dv<d_v>` in the tag
(e.g. `..._dw10_dv2_bal-random1_n800`).

## Drought protocol (`drought = true`)

PALC follows the branch through folds, also back up along unstable states. To see
where the vegetation actually goes when rainfall decreases, after every loss of
stability (fold or branch point at `A_c`) the last stable state is relaxed by the
dynamics at `A_c − jump_dA` (linearly implicit Euler, `dt ≤ 10`, plus kicks along the
leading eigenvector towards lower biomass while the state is unstable) and a new PALC
segment starts from the stable state reached. Segments are saved as `branch_seg1.csv`,
`branch_seg2.csv`, ... (profiles `profiles_*_seg<k>.csv`); the protocol stops at the
desert (`mean v < desert_v`), at `A_min`, after `max_segments`, or when no resolved
stable state exists (the log says whether this is concentration, `ess_max > 0`).

## Numerics

* cell-centred grid on `(0, L)^dim`; discrete operator conserves mass exactly;
* `j` truncated where `j_p < 1e-10 j_p(0)` and normalised on the lattice (as in
  the symmetric 2D code); the rank-two part `(w(x)+a(x))·1 − 1·w(y)` is handled
  by two extra scalar unknowns (`mean v`, `∫ q v / |Ω|`), so the Jacobian is sparse;
* start: uniform state `v_{*,3}` at `A_max` with `δ = 0`, Newton continuation in `δ`
  up to the target value, then PALC in `A` downwards (through folds, so the
  unstable branches are traced as well);
* stability and bifurcation detection from the `nev` eigenvalues closest to
  the shift `eig_shift` (shift-invert, exact Schur complement of the augmented
  Jacobian). Increase `--nev` if you suspect missed instabilities;
* `--switch k`: branch switching at the first `k` branch points. Useful for
  `δ = 0`, where the main branch is the uniform state and the patterned
  (Turing) branches bifurcate from it.

## Files

| file | content |
|------|---------|
| `KGSAsym.jl` | model: grid, kernels, operators, residual, sparse Jacobian, eigen-solver, checks |
| `Runner.jl` | environment activation, continuation driver, output |
| `run-bifurcation-asym-1d.jl` | 1D experiment: defaults (CELL 1), presets (CELL 2), run block (CELL 3) |
| `run-bifurcation-asym-2d.jl` | 2D experiment: defaults, presets, run block |
| `test_*.jl`, `asym_*.jl`, `bal_*.jl`, `lin_*.jl` | one cluster job per file, no arguments needed (next to `Project.toml`, as the cluster requires) |
| `plot_bifurcation.py` | figures in the style of the symmetric experiments (matplotlib) |
| `Project.toml`, `Manifest.toml` | pinned environment (Julia 1.10, BifurcationKit 0.8.9) |

## Running on the cluster (GUI)

For every job: environment **Julia 1.10**, dependencies **`julia/Project.toml`**,
script one of the job files in `julia/` (`test_*.jl`, `asym_*.jl`, `bal_*.jl`, `lin_*.jl`), which lie in the same folder as `Project.toml`. The scripts activate and instantiate
`julia/Project.toml` themselves, so they also work when started from another
directory. Nothing has to be passed on the command line.

| job | what | suggested resources | approx. time |
|-----|------|--------------------|--------------|
| `test_1d.jl`, `test_2d.jl` | ~1 min sanity checks, output in `output/julia_test_{1d,2d}` | 4 CPU / 8 GB | 1 min |
| `asym_1d_p1.jl`, `asym_1d_p2.jl`, `asym_1d_p4.jl` | 1D welfare kernel, preset `server`: n = 800, δ ∈ {0, 0.125, 0.25, 0.5, 0.75, 1}, d_v = 2, d_w ∈ {5, 10, 20} (18 diagrams per job) | 4 CPU / 8 GB | a few hours |
| `test_balanced.jl` | ~1 min sanity check of the balanced kernel (1D + 2D, random landscape, d_v = 2) | 4 CPU / 8 GB | 1–2 min |
| `bal_1d_p1.jl`, `bal_1d_p2.jl`, `bal_1d_p4.jl` | 1D balanced kernel, random landscape: n = 800, δ ∈ {0, 0.5, 1, 2, 3}, d_v = 2, d_w ∈ {5, 10, 20}, drought protocol, branch switching (2) | 4 CPU / 8 GB | a few hours |
| `bal_2d_p1.jl`, `bal_2d_p2.jl`, `bal_2d_p4.jl` | 2D balanced kernel, random landscape: n = 64, δ ∈ {1, 2}, d_v = 2, d_w ∈ {5, 10}; symmetric reference = `asym_2d_p*_delta0.jl` | 4 CPU / 16 GB | 2–5 h |
| `test_linear.jl` | ~1 min sanity check of the linear kernel (1D + 2D) | 4 CPU / 8 GB | 1 min |
| `lin_1d_p1.jl`, `lin_1d_p2.jl`, `lin_1d_p4.jl` | 1D linear kernel `w = ηx`: n = 800, δ ∈ {0, 0.1, 0.2, 0.3, 0.4}, d_v = 2, d_w ∈ {5, 10, 20}, drought protocol | 4 CPU / 8 GB | a few hours |
| `lin_2d_p{1,2,4}_delta{0p2,0p4}.jl` | 2D linear kernel `w = ηx₁`: n = 64, d_v = 2, d_w ∈ {5, 10}; symmetric reference = `asym_2d_p*_delta0.jl` | 4 CPU / 16 GB | 1–3 h |
| `asym_2d_p{1,2,4}_delta{0,0p5,1}.jl` | 2D welfare kernel, preset `server`: n = 64 (4096 cells), d_v = 2, d_w ∈ {5, 10} (2 diagrams per job) | 4 CPU / 16 GB | 1–3 h (p = 1 slowest) |

Measured on 4 cores: 1D n = 800, p = 1: 0.8 s per continuation step; 2D n = 64:
5.5 s per step for p = 1 and 1.6 s for p = 4. A full branch (to the fold and back
along the unstable branch) is a few hundred steps.

Figures: Python job `plot_bifurcation.py` (requirements: `requirements.txt` of the
repo), no arguments; it reads `output/julia_bifurcation_{1d,2d}` and writes
`figures/` there.

To change a run, edit CELL 3 of the run script or the one-line call in a job,
e.g. `run_1d("server"; p = [1.0], dw = [5.0], switch = 3)`. Any key of the
defaults (CELL 1) can be overridden this way. The most important ones: `p`,
`delta`, `dw`, `dv`, `n`, `L`, `profile`, `Amax`, `Amin`, `ds`, `dsmax`,
`max_steps`, `save_every`, `save_dA`, `switch`, `nev`, `blas_threads`, `out`.

Presets: `paper` (= defaults: `L = 20` in 1D, `L = 40` in 2D, `d_v = 2`), `section5` (earlier `d_v = 1`,
1D `d_w ∈ {2, 5, 10}`), `server`, `test`,
and for a direct comparison with the old symmetric scripts `symmetric_jl`
(1D: `|Ω| = 50, d_v = 2, d_w = 80`; 2D: `|Ω| = 60², d_v = 0.1, d_w = 40`) and,
in 2D, `symmetric_py` (`|Ω| = 80², d_v = 1, d_w = 50`).

From a terminal the same scripts accept `--key value`, e.g.
`julia --project=. run-bifurcation-asym-1d.jl --preset server --p 1 --dw 5`.

## Figures

`plot_bifurcation.py` uses the style of `papers/klausmeier/symmetrical/figures`:
bifurcation diagrams as in `run-bifurcation-1d.jl` (1500×800 px, font 15, one panel
per kernel, Max orange / Avg green for the asymmetric kernel, Max cyan / Avg blue
dashed for the symmetric kernel δ = 0, red `B/A`, purple dashed `A = 2B`; unstable
parts faded), 1D profile galleries 2×3 (`Rainfall A ≈ …`, p = 1 orange, p = 2 green,
p = 4 cyan), and 2D galleries as in `get_bifurcation_patterns_galleries.py`
(2×3, `summer_r` for V, `Blues` for W, common colour scale, dpi 150).

## Output

One directory per case, `dim{1,2}_p{p}_delta{δ}_dw{d_w}[_dv{d_v}]_{profile}_n{n}/`:

* `branch.csv` – `step, A, v_mean, v_max, v_min, w_mean, budget_defect, ifd_mismatch, spike_ratio, ess_max, stable, n_unstable`
  (`budget_defect` is the relative error of `B∫v + ∫w = A|Ω|`, Prop. 4.2);
* `specialpoints.csv` – bifurcation points (`bp`, `hopf`, `fold`, ...) with `A`;
* `profiles_v.csv`, `profiles_w.csv` – one column per snapshot, saved every
  `save_every` continuation steps **and** whenever `A` crosses a multiple of
  `save_dA`; `profiles_meta.csv` – `snapshot, step, A, v_mean, stable`;
  in 2D the rows are cells `k = i + (j−1) n` (`x` fastest), coordinates in `grid.csv`;
* `grid.csv` – coordinates, `q`, `r`, `w`, `a`, `Γ`;
* `config.txt` – all parameters, kernel constants, assumption check, timings;
* files with suffix `_seg1`, `_seg2`, ... – drought segments; `_bp1`, `_bp2`, ... – switched branches (`--switch`).

Existing cases are skipped unless `--overwrite true`, so an interrupted batch
can simply be restarted.
