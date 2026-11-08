"""
Figures for the Julia runs (run-bifurcation-asym-1d.jl / -2d.jl), in the style
of the symmetric experiments (papers/klausmeier/symmetrical/figures):

  * bifurcation diagrams as in run-bifurcation-1d.jl: 1500x800 px, font 15,
    lw 2, Max orange / Avg green (asymmetric kernel), Max cyan / Avg blue dashed
    (symmetric kernel, delta = 0, as the "Local" reference there), red B/A,
    purple dashed A = 2B, one panel per kernel exponent p;
    unstable parts of the branches are drawn faded;
  * 1D profile galleries as in run-bifurcation-1d.jl (2x3, "Rainfall A ≈ ...",
    p = 1 orange (fat tails), p = 2 green, p = 4 cyan (thin tails));
  * 2D galleries as in get_bifurcation_patterns_galleries.py (2x3, figsize
    15x10, cmap summer_r for V and Blues for W, common colour scale, dpi 150).

    python plot_bifurcation.py                      # both ../output/julia_bifurcation_{1d,2d}
    python plot_bifurcation.py <output_root> [--A 1.5,1.2,1.1,1.025,0.774,0.651]

No arguments are needed (cluster GUI: Python environment, requirements.txt).
Figures are written to <output_root>/figures/.
"""
from __future__ import annotations

import argparse
import re
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

B = 0.45
TAG = re.compile(r"dim(?P<dim>\d)_p(?P<p>[\dp]+)_delta(?P<delta>[\dp]+)_dw(?P<dw>[\dp]+)(?:_dv(?P<dv>[\dp]+))?"
                 r"_(?P<prof>.+)_n(?P<n>\d+)")
KERNEL_COLOR = {1.0: "orange", 2.0: "green", 4.0: "cyan"}
KERNEL_NAME = {1.0: "Fat tails", 2.0: "Gaussian", 4.0: "Thin tails"}
A_TARGETS = {1: [1.5, 1.2, 1.1, 1.025, 0.774, 0.651], 2: [1.70, 1.41, 1.10, 0.80, 0.49, 0.20]}

# style of the Julia/Plots.jl figures (GR backend)
STYLE_1D = {
    "font.size": 15, "axes.titlesize": 15, "axes.labelsize": 15,
    "xtick.labelsize": 15, "ytick.labelsize": 15, "legend.fontsize": 15,
    "lines.linewidth": 2.0, "axes.grid": True, "grid.linestyle": "--", "grid.alpha": 0.3,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.fancybox": False, "legend.edgecolor": "black", "legend.framealpha": 1.0,
}
# style of the matplotlib 2D galleries (defaults + suptitle 18)
STYLE_2D = {"figure.titlesize": 18}


def num(s: str) -> float:
    return float(s.replace("p", "."))


def kname(p: float) -> str:
    return f"{KERNEL_NAME.get(p, 'Kernel')} (p = {p:g})"


def read_csv(path: Path) -> dict[str, np.ndarray]:
    d = np.atleast_1d(np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8"))
    return {k: d[k] for k in d.dtype.names}


def collect(root: Path):
    cases = {}
    for case in sorted(p for p in root.iterdir() if p.is_dir()):
        m = TAG.match(case.name)
        if m and (case / "branch.csv").exists():
            # d_v != 1 is part of the tag (..._dw10_dv2_...); keep it with the profile so that
            # cases with different d_v are never mixed (also not with the symmetric reference)
            prof = m["prof"] + (f"_dv{m['dv']}" if m["dv"] else "")
            key = (int(m["dim"]), num(m["p"]), num(m["delta"]), num(m["dw"]), prof)
            cases[key] = case
    return cases


def all_branches(case: Path, switched: bool = True):
    """branch.csv, drought segments branch_seg*.csv and (switched = True) switched branches branch_bp*.csv"""
    out = []
    for f in sorted(case.glob("branch*.csv")):
        sw = f.stem.startswith("branch_bp")
        if switched or not sw:
            br = read_csv(f)
            br["_switched"] = np.full(br["A"].shape, sw)
            out.append(br)
    return out


SPIKE = 1.5   # spike_ratio above this: one-cell concentration (mesh dependent, not resolved)


def plot_branch(ax, br, key, color, ls, label):
    """Stable parts full colour, unstable parts faded (same line style);
    concentrating states (ess_max > 0, or one-cell spikes spike_ratio > SPIKE) are not drawn as lines:
    the stable ones appear as grey crosses (as in the Python pipeline), the unstable ones are left out."""
    if "spike_ratio" in br:
        ok = br["spike_ratio"] <= SPIKE
        if "ess_max" in br:
            ok &= br["ess_max"] < 0          # essential spectrum unstable -> concentrating state
        bad = ~ok & (br["stable"] == 1)
        if "_switched" in br:
            bad &= ~br["_switched"]          # switched branches: resolved parts only
        if bad.any():
            ax.plot(br["A"][bad], br[key][bad], "x", color="grey", ms=4, alpha=0.6)
        if not ok.any():
            return -np.inf
        # keep only resolved states for the lines (gaps where spikes were)
        br = {k: np.where(ok, v, np.nan) if v.dtype.kind == "f" else v for k, v in br.items()}
    A, y, st = br["A"], br[key], br["stable"].astype(bool)
    start, first = 0, True
    for k in range(1, len(A) + 1):
        if k == len(A) or st[k] != st[start]:
            seg = slice(start, min(k + 1, len(A)))
            ax.plot(A[seg], y[seg], color=color, ls=ls, alpha=1.0 if st[start] else 0.35,
                    label=label if first else None)
            first = False
            start = k
    return np.nanmax(y) if np.isfinite(y).any() else -np.inf


# ------------------------------------------------------------------------------
# Bifurcation diagrams: one figure per (dim, delta, d_w, profile), panel per p
# ------------------------------------------------------------------------------
def symmetric_ref(cases, dim, p, dw, prof):
    """δ = 0 case for (dim, p, d_w): q does not enter the kernel for δ = 0, so any
    profile will do; prefer the same tag."""
    if (dim, p, 0.0, dw, prof) in cases:
        return cases[(dim, p, 0.0, dw, prof)]
    dv = re.search(r"_dv[\dp]+$", prof)
    for (d, pp, de, w, pr), case in sorted(cases.items()):
        dv2 = re.search(r"_dv[\dp]+$", pr)
        same_dv = (dv.group(0) if dv else "") == (dv2.group(0) if dv2 else "")
        if d == dim and pp == p and de == 0.0 and w == dw and same_dv:
            return case
    return None


def bifurcation_figures(cases, out: Path):
    groups = defaultdict(dict)
    for (dim, p, delta, dw, prof), case in cases.items():
        groups[(dim, delta, dw, prof)][p] = case
    with plt.rc_context(STYLE_1D):
        for (dim, delta, dw, prof), byp in sorted(groups.items()):
            ps = sorted(byp)
            fig, axs = plt.subplots(1, len(ps), figsize=(15, 8), sharex=True, sharey=True, squeeze=False)
            Amin, Amax, ymax = np.inf, -np.inf, -np.inf
            for i, (ax, p) in enumerate(zip(axs[0], ps)):
                for j, br in enumerate(all_branches(byp[p])):
                    ymax = max(ymax, plot_branch(ax, br, "v_max", "orange", "-", "Max (Asymmetric)" if j == 0 else None))
                    plot_branch(ax, br, "v_mean", "green", "-", "Avg (Asymmetric)" if j == 0 else None)
                    Amin, Amax = min(Amin, br["A"].min()), max(Amax, br["A"].max())
                sym = symmetric_ref(cases, dim, p, dw, prof)
                if delta > 0 and sym is not None:
                    for j, br in enumerate(all_branches(sym, switched=False)):   # drought path only
                        ymax = max(ymax, plot_branch(ax, br, "v_max", "cyan", "--", "Max (Symmetric)" if j == 0 else None))
                        plot_branch(ax, br, "v_mean", "blue", "--", "Avg (Symmetric)" if j == 0 else None)
                ax.set_title(kname(p))
                ax.set_xlabel("Rainfall A")
                if i == 0:
                    ax.set_ylabel("(Avg / Max) biomass density")
            Ac = np.linspace(max(Amin, 0.05), Amax, 200)
            for i, ax in enumerate(axs[0]):
                ax.plot(Ac, B / Ac, color="red", label="B/A")
                ax.axvline(2 * B, color="purple", ls="--", label="A = 2B")
                if i == 0:
                    ax.legend(loc="upper center")
            if np.isfinite(ymax):     # scale to the resolved states (crosses of concentrations may be clipped)
                axs[0][0].set_ylim(bottom=-0.05 * ymax, top=1.15 * ymax)
            fig.tight_layout()
            fig.savefig(out / f"bifurcation_diagram_{dim}d_delta{delta:g}_dw{dw:g}_{prof}.png", dpi=100)
            plt.close(fig)


# ------------------------------------------------------------------------------
# Snapshot selection (closest saved A, upper branch), as find_closest_solution
# ------------------------------------------------------------------------------
def resolved_snapshots(case: Path):
    """Stable, resolved snapshots along the drought path (main branch + drought segments):
    list of (suffix, column, A, v_mean)."""
    out = []
    for meta_f in sorted(case.glob("profiles_meta*.csv")):
        suffix = meta_f.stem[len("profiles_meta"):]
        if suffix.startswith("_bp") or not (case / f"branch{suffix}.csv").exists():
            continue
        meta = read_csv(meta_f)
        if meta["A"].size == 0:
            continue
        br = read_csv(case / f"branch{suffix}.csv")
        ok_step = set(br["step"][(br["stable"] == 1)
                                 & (br.get("ess_max", -np.ones_like(br["A"])) < 0)
                                 & (br.get("spike_ratio", np.ones_like(br["A"])) <= SPIKE)].astype(int))
        for j in range(meta["A"].size):
            if meta["stable"][j] == 1 and int(meta["step"][j]) in ok_step:
                out.append((suffix, j, float(meta["A"][j]), float(meta["v_mean"][j])))
    return out


def pick_snapshot(case: Path, A_target: float, tol: float = 0.05):
    """Closest stable resolved snapshot to A_target (within tol, highest biomass if several
    are equally close), or None (no vegetated stable state there)."""
    snaps = [s for s in resolved_snapshots(case) if abs(s[2] - A_target) < tol]
    if not snaps:
        return None
    dmin = min(abs(s[2] - A_target) for s in snaps)
    near = [s for s in snaps if abs(s[2] - A_target) <= dmin + 1e-3]
    return max(near, key=lambda s: s[3])


def lowest_resolved_A(case: Path) -> float:
    s = resolved_snapshots(case)
    return min(x[2] for x in s) if s else np.inf


def gallery_targets(targets, A_low):
    """Default rainfall values of the symmetric galleries; values below the end of the stable
    vegetated branch (A_low) are replaced by values between the last valid one and A_low."""
    valid = [t for t in targets if t >= A_low]
    k = len(targets) - len(valid)
    if k == 0 or not np.isfinite(A_low):
        return list(targets)
    top = valid[-1] if valid else max(targets)
    return valid + [round(float(a), 3) for a in np.linspace(top, A_low + 0.002, k + 1)[1:]]


def load_profiles(case: Path, which: str, suffix: str = ""):
    return np.loadtxt(case / f"profiles_{which}{suffix}.csv", delimiter=",", ndmin=2)


def gallery_1d(cases, out: Path, targets):
    groups = defaultdict(dict)
    for (dim, p, delta, dw, prof), case in cases.items():
        if dim == 1:
            groups[(delta, dw, prof)][p] = case
    with plt.rc_context(STYLE_1D):
        for (delta, dw, prof), byp in sorted(groups.items()):
            fig, axs = plt.subplots(2, 3, figsize=(15, 8), sharey=True)
            A_low = max(lowest_resolved_A(c) for c in byp.values())
            for idx, (ax, At) in enumerate(zip(axs.flat, gallery_targets(targets, A_low))):
                drawn = False
                for p in sorted(byp):
                    case = byp[p]
                    x = read_csv(case / "grid.csv")["x"]
                    sn = pick_snapshot(case, At)
                    if sn is not None:
                        ax.plot(x, load_profiles(case, "v", sn[0])[:, sn[1]], color=KERNEL_COLOR.get(p, "black"),
                                lw=2.5, label=f"Non-local ({KERNEL_NAME.get(p, '')}, p = {p:g})")
                        drawn = True
                    sym = symmetric_ref(cases, 1, p, dw, prof)
                    if delta > 0 and sym is not None and p == 2.0:
                        ss = pick_snapshot(sym, At)
                        if ss is not None:
                            ax.plot(read_csv(sym / "grid.csv")["x"], load_profiles(sym, "v", ss[0])[:, ss[1]],
                                    color="blue", ls="--", lw=2.5, label="Symmetric (p = 2)")
                            drawn = True
                if not drawn:
                    ax.text(0.5, 0.5, "no stable vegetated state", transform=ax.transAxes,
                            ha="center", va="center", color="grey")
                ax.set_title(f"Rainfall A ≈ {At:g}")
                ax.grid(alpha=0.1, ls="-")
                if idx % 3 == 0:
                    ax.set_ylabel("Biomass density")
                if idx >= 3:
                    ax.set_xlabel("x")
                if idx == 0:
                    ax.legend(loc="lower center", fontsize=12)
            fig.tight_layout()
            fig.savefig(out / f"bifurcation_profiles_1d_delta{delta:g}_dw{dw:g}_{prof}.png", dpi=100)
            plt.close(fig)


def gallery_2d(cases, out: Path, targets):
    with plt.rc_context(STYLE_2D):
        for (dim, p, delta, dw, prof), case in sorted(cases.items()):
            if dim != 2:
                continue
            grid = read_csv(case / "grid.csv")
            h = 2 * grid["x"].min()
            L = grid["x"].max() + grid["x"].min()
            extent = [0, L, 0, L]
            n = int(round(L / h))
            model = f"Non-local ({KERNEL_NAME.get(p, '')}, p = {p:g}), δ = {delta:g}, $d_w$ = {dw:g}"
            picks = [pick_snapshot(case, At) for At in gallery_targets(targets, lowest_resolved_A(case))]
            if all(pk is None for pk in picks):
                continue
            for which, cmap, sym, lab in (("v", "summer_r", "V", "Vegetation"), ("w", "Blues", "W", "Water")):
                prof_of = {pk[0]: load_profiles(case, which, pk[0]) for pk in picks if pk is not None}
                vmax = max(max(prof_of[pk[0]][:, pk[1]].max() for pk in picks if pk is not None), 0.1)
                fig, axes = plt.subplots(2, 3, figsize=(15, 10))
                fig.suptitle(f"{lab} density (${sym}$) profiles - {model}", fontsize=18)
                for idx, (ax, pk) in enumerate(zip(axes.flat, picks)):
                    if pk is None:
                        ax.set_axis_off()
                        continue
                    M = prof_of[pk[0]][:, pk[1]].reshape(n, n, order="F").T     # k = i + (j-1)n, x fastest
                    im = ax.imshow(M, extent=extent, cmap=cmap, origin="lower", vmin=0, vmax=vmax)
                    ax.set_title(f"A $\\approx$ {pk[2]:.2f}")
                    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label=f"{lab} ${sym}$")
                    if idx >= 3:
                        ax.set_xlabel("x")
                    if idx % 3 == 0:
                        ax.set_ylabel("y")
                plt.tight_layout()
                fig.savefig(out / f"gallery_{sym}_p{p:g}_delta{delta:g}_dw{dw:g}_{prof}_n{n}.png", dpi=150)
                plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    here = Path(__file__).resolve().parent
    ap.add_argument("root", type=Path, nargs="*",
                    default=[here.parent / "output" / "julia_bifurcation_1d",
                             here.parent / "output" / "julia_bifurcation_2d"],
                    help="output directories (default: ../output/julia_bifurcation_{1d,2d})")
    ap.add_argument("--A", default="", help="comma separated rainfall values for the galleries (6 values)")
    a = ap.parse_args()
    for root in a.root:
        if not root.is_dir():
            print(f"skip {root} (does not exist)")
            continue
        cases = collect(root)
        if not cases:
            print(f"skip {root} (no finished cases)")
            continue
        out = root / "figures"
        out.mkdir(exist_ok=True)
        bifurcation_figures(cases, out)
        for dim in {k[0] for k in cases}:
            targets = [float(s) for s in a.A.split(",")] if a.A else A_TARGETS[dim]
            (gallery_1d if dim == 1 else gallery_2d)(cases, out, targets)
        for f in sorted(out.glob("*.png")):
            print(f)


if __name__ == "__main__":
    main()
