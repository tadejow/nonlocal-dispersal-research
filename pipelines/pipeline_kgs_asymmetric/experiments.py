"""
Numerical experiments for Section 5 of
"Asymmetric case of non-local dispersal ..." (stationary KGS model).

Usage (from this directory):
    python experiments.py --preset minimal               # all experiments, laptop
    python experiments.py --preset server --exp tipping  # one experiment, fine grids
    python experiments.py --list

Every experiment writes  output/<preset>/<name>.npz  (raw data) and
output/<preset>/<name>.png (figure). With --paper-figures DIR the figures are
also copied to DIR (e.g. ../../papers/spectrum/asymmetrical/figures).
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model import KGSModel, KGSParams

HERE = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# Resolution presets
# ---------------------------------------------------------------------------
PRESETS = {
    "minimal": dict(N=200, dA=0.05, dA_fine=0.02,
                    deltas=[0.0, 0.25, 0.5, 1.0],
                    deltas_map=[0.0, 0.125, 0.25, 0.5, 0.75, 1.0],
                    dws_map=[2.0, 5.0, 10.0],
                    n_dw=9, n_dv=7),
    "server": dict(N=1600, dA=0.01, dA_fine=0.0025,
                   deltas=[0.0, 0.25, 0.5, 1.0],
                   deltas_map=list(np.round(np.linspace(0.0, 1.5, 31), 4)),
                   dws_map=[1.5, 2.0, 3.0, 5.0, 10.0, 20.0, 30.0],
                   n_dw=17, n_dv=11),
}

BASE = KGSParams()          # A=1.8, B=0.45, d_v=1, d_w=2 (> d_v), L=20, sigma=1, bump welfare
COLORS = ["#1b1b1b", "#2a7fb8", "#e08214", "#b2182b", "#5aae61", "#762a83"]

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight"})


def initial_guess(m: KGSModel) -> np.ndarray:
    st = m.kinetic_states(m.p.A, m.p.B)
    v3, w3 = st[1] if st is not None else (1.0, m.p.A / 2)
    N = m.p.N
    return np.concatenate([v3 * (1 + 0.05 * np.cos(2 * np.pi * m.x / m.p.L)),
                           w3 * np.ones(N)])


def solve(p: KGSParams, U0=None, newton=False):
    m = KGSModel(p)
    U0 = initial_guess(m) if U0 is None else U0
    if newton:
        U, ok, it = m.steady_state(U0, max_iter=3000, newton=True)
    else:
        U, ok, _ = m.stable_steady_state(U0)
    return m, U, ok


# ---------------------------------------------------------------------------
# Experiment 1: where does the vegetation settle?
# ---------------------------------------------------------------------------
def exp_profiles(cfg, out: Path):
    rows = ["bump", "gradient", "two_patches"]
    data = {}
    fig, axes = plt.subplots(2, len(rows), figsize=(11, 5.2), sharex=True)
    for c, kind in enumerate(rows):
        for k, delta in enumerate(cfg["deltas"]):
            p = BASE.copy(N=cfg["N"], welfare=kind, delta=delta)
            m, U, ok = solve(p)
            v, w = U[:p.N], U[p.N:]
            data[f"{kind}_{delta}_v"], data[f"{kind}_{delta}_w"] = v, w
            data[f"{kind}_{delta}_info"] = np.array([ok, m.stability(U), m.water_budget_defect(U)])
            lab = r"$\delta=%g$" % delta + ("" if ok else " (n.c.)")
            axes[0, c].plot(m.x, v, color=COLORS[k], lw=1.6, label=lab)
            axes[1, c].plot(m.x, w, color=COLORS[k], lw=1.6)
        data["x"] = m.x
        data[f"{kind}_omega"] = m.omega
        ax2 = axes[0, c].twinx()
        ax2.fill_between(m.x, 0, m.omega / max(m.omega.max(), 1e-12), color="#4daf4a", alpha=0.12, lw=0)
        ax2.set_ylim(0, 4); ax2.set_yticks([])
        axes[0, c].set_title({"bump": "one favourable site", "gradient": "quality gradient",
                              "two_patches": "two unequal sites"}[kind])
        axes[1, c].set_xlabel("$x$")
    axes[0, 0].set_ylabel("biomass $v$"); axes[1, 0].set_ylabel("water $w$")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"Stationary states, A={BASE.A}, B={BASE.B}, $d_v$={BASE.d_v}, $d_w$={BASE.d_w} "
                 "(green: habitat quality $q$)", fontsize=10)
    return fig, data


# ---------------------------------------------------------------------------
# Experiment 2: rainfall bifurcation diagrams
# ---------------------------------------------------------------------------
def boundary_spike(v: np.ndarray, ratio: float = 2.0) -> bool:
    """Grid-scale concentration at the habitat edge (a single boundary cell
    much denser than its neighbour). Such states are not resolved by the mesh
    (their amplitude grows under refinement) and are excluded from A_c."""
    return bool(v[0] > ratio * max(v[1], 1e-12) or v[-1] > ratio * max(v[-2], 1e-12))


def continuation_in_A(p: KGSParams, A_grid):
    """Follow the stable vegetated state as the rainfall decreases."""
    m = KGSModel(p.copy(A=A_grid[0]))
    U = initial_guess(m)
    res = []
    for A in A_grid:
        m.p.A = float(A)
        U, ok, s = m.stable_steady_state(U)
        v = U[:p.N]
        res.append((A, m.mean(v), v.max(), v.min(), float(ok), s, float(boundary_spike(v))))
        if m.mean(v) < 1e-8:
            # desert reached: remaining points are the (stable) desert state
            for A2 in A_grid[A_grid < A]:
                res.append((A2, 0.0, 0.0, 0.0, 1.0, -p.B, 0.0))
            break
    return np.array(res), m


def exp_bifurcation(cfg, out: Path):
    A_grid = np.round(np.arange(2.0, 0.3 - 1e-9, -cfg["dA"]), 6)
    data = {}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, dw in zip(axes, [2.0, 10.0]):
        for k, delta in enumerate(cfg["deltas"]):
            res, m = continuation_in_A(BASE.copy(N=cfg["N"], d_w=dw, delta=delta), A_grid)
            data[f"dw{dw}_delta{delta}"] = res
            A, mean, ok, stab = res[:, 0], res[:, 1], res[:, 4] > 0, res[:, 5]
            spike = res[:, 6] > 0
            alive = mean > 1e-8
            st = ok & alive & (stab < 0) & ~spike
            ax.plot(A[ok & alive & ~spike], mean[ok & alive & ~spike], color=COLORS[k], lw=0.8, alpha=0.5)
            sp_ = ok & alive & spike
            if sp_.any():
                ax.plot(A[sp_], mean[sp_], "x", ms=3, color=COLORS[k], alpha=0.6)
            ax.plot(A[st], mean[st], "o", ms=2.5, color=COLORS[k], label=r"$\delta=%g$" % delta)
        ax.plot(A_grid, 0 * A_grid, color="#888", lw=2, alpha=0.6)
        Ak = np.linspace(2 * BASE.B, 2.0, 200)
        ax.plot(Ak, (Ak + np.sqrt(Ak ** 2 - 4 * BASE.B ** 2)) / (2 * BASE.B), ":", color="#888",
                lw=1, label="kinetic $v_{*,3}$")
        ax.axvline(2 * BASE.B, color="#888", lw=0.8, ls="--")
        ax.set_title(f"$d_w = {dw:g}$"); ax.set_xlabel("rainfall $A$")
    axes[0].set_ylabel(r"mean biomass $\frac{1}{|\Omega|}\int v$")
    axes[0].legend(frameon=False, fontsize=8)
    return fig, data



# ---------------------------------------------------------------------------
# Experiment 2b: what does the vegetation look like during a drought?
# ---------------------------------------------------------------------------
def exp_drought(cfg, out: Path):
    A_grid = np.round(np.arange(2.0, 0.3 - 1e-9, -cfg["dA"]), 6)
    shots = [1.5, 1.1, 0.95, 0.8, 0.5]
    data = {}
    fig, axes = plt.subplots(2, 2, figsize=(10, 5.4), sharex=True)
    for r, dw in enumerate([2.0, 10.0]):
        for c, delta in enumerate([0.0, 0.5]):
            p = BASE.copy(N=cfg["N"], d_w=dw, delta=delta)
            m = KGSModel(p.copy(A=A_grid[0]))
            U = initial_guess(m)
            ax = axes[r, c]
            k = 0
            for A in A_grid:
                m.p.A = float(A)
                U, ok, s = m.stable_steady_state(U)
                if any(abs(A - a) < 1e-9 for a in shots):
                    v = U[:p.N]
                    data[f"dw{dw}_delta{delta}_A{A}"] = v
                    ax.plot(m.x, v, color=COLORS[k], lw=1.5, label=f"$A={A:g}$")
                    k += 1
                if A < min(shots) - 1e-9:
                    break
            data["x"] = m.x
            ax.set_title(f"$d_w={dw:g}$, $\\delta={delta:g}$")
            if r == 1:
                ax.set_xlabel("$x$")
            if c == 0:
                ax.set_ylabel("biomass $v$")
    axes[0, 0].legend(frameon=False, fontsize=8)
    return fig, data


# ---------------------------------------------------------------------------
# Experiment 3: tipping point vs asymmetry strength
# ---------------------------------------------------------------------------
def exp_tipping(cfg, out: Path):
    A_grid = np.round(np.arange(2.0, 0.05 - 1e-9, -cfg["dA_fine"]), 6)
    deltas = np.array(cfg["deltas_map"])
    data = {"deltas": deltas, "dws": np.array(cfg["dws_map"])}
    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    for k, dw in enumerate(cfg["dws_map"]):
        Ac, spiked = [], []
        for delta in deltas:
            res, m = continuation_in_A(BASE.copy(N=cfg["N"], d_w=dw, delta=float(delta)), A_grid)
            alive = (res[:, 1] > 1e-8) & (res[:, 4] > 0) & (res[:, 5] < 1e-9) & (res[:, 6] == 0)
            Ac.append(res[alive, 0].min() if alive.any() else np.nan)
            spiked.append(bool((res[:, 6] > 0).any()))
        Ac, spiked = np.array(Ac), np.array(spiked)
        data[f"Ac_dw{dw}"], data[f"spiked_dw{dw}"] = Ac, spiked
        ax.plot(deltas, Ac, "-", color=COLORS[k + 1], lw=1)
        ax.plot(deltas[~spiked], Ac[~spiked], "o", ms=4, color=COLORS[k + 1], label=f"$d_w={dw:g}$")
        if spiked.any():
            ax.plot(deltas[spiked], Ac[spiked], "o", ms=5, mfc="white", color=COLORS[k + 1],
                    label=f"$d_w={dw:g}$, unresolved")
    ax.axhline(2 * BASE.B, color="#888", ls="--", lw=0.8)
    ax.set_xlabel(r"asymmetry strength $\delta$"); ax.set_ylabel(r"tipping point $A_c$")
    ax.legend(frameon=False, fontsize=8)
    return fig, data


# ---------------------------------------------------------------------------
# Experiment 4: validation of the small-dispersal expansion (Proposition 4.3)
# ---------------------------------------------------------------------------
def exp_validation(cfg, out: Path):
    data = {}
    fig, ax1 = plt.subplots(figsize=(4.8, 3.4))
    axes = [None, ax1]
    # (b) small-dispersal expansion v(d_v) = v_* - d_v v_* F'(v_*)^{-1} Gamma + O(d_v^2)
    for k, dw in enumerate([2.0, 10.0]):
        p0 = BASE.copy(N=cfg["N"], delta=0.5, d_w=dw)
        m = KGSModel(p0)
        (_, _), (vs, ws) = m.kinetic_states(p0.A, p0.B)
        N = p0.N
        if dw == 0.0:
            Fp = p0.B * (1 - vs ** 2) / (1 + vs ** 2) * np.eye(N)
        else:
            Rinv = (-dw * m.Lap + sp.identity(N) * (1 + vs ** 2)).toarray()
            Fp = p0.B * (np.eye(N) - 2 * vs ** 2 * np.linalg.inv(Rinv))
        v1 = -vs * np.linalg.solve(Fp, m.Gamma)
        dvs = np.logspace(-3, -0.5, cfg["n_dv"])
        e = []
        for dv in dvs:
            # Newton started at the first-order guess: tracks the branch of
            # Proposition 4.3 even where it is dynamically unstable (Turing)
            guess = np.concatenate([vs + dv * v1, ws * np.ones(N)])
            if dw > 0:
                guess[N:] = KGSModel(p0.copy(d_v=float(dv))).water(guess[:N])
            else:
                guess[N:] = p0.A / (1 + guess[:N] ** 2)
            mm, U, ok = solve(p0.copy(d_v=float(dv)), U0=guess, newton=True)
            data[f"stab_dw{dw}_dv{dv:.4g}"] = np.array([mm.stability(U)])
            e.append(np.max(np.abs(U[:N] - vs - dv * v1)))
        data[f"dvs"], data[f"err_expansion_dw{dw}"] = dvs, np.array(e)
        axes[1].loglog(dvs, e, "o-", ms=3, color=COLORS[k + 1], label=f"$d_w={dw:g}$")
    axes[1].loglog(dvs, e[-1] * (dvs / dvs[-1]) ** 2, "--", color="#888", lw=0.8, label="$O(d_v^2)$")
    axes[1].set_xlabel("$d_v$"); axes[1].set_ylabel(r"$\|v - v_* - d_v v^{(1)}\|_\infty$")
    axes[1].legend(frameon=False, fontsize=8); axes[1].set_title("first-order expansion (Prop. 4.3)")
    return fig, data


EXPERIMENTS = {"profiles": exp_profiles, "bifurcation": exp_bifurcation, "drought": exp_drought,
               "tipping": exp_tipping, "validation": exp_validation}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", default="minimal", choices=list(PRESETS))
    ap.add_argument("--exp", default="all", help="comma-separated list or 'all'")
    ap.add_argument("--N", type=int, default=None, help="override number of cells")
    ap.add_argument("--paper-figures", default=None, help="copy PNGs to this directory")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.list:
        print("\n".join(EXPERIMENTS)); return
    cfg = dict(PRESETS[a.preset])
    if a.N:
        cfg["N"] = a.N
    out = HERE / "output" / a.preset
    out.mkdir(parents=True, exist_ok=True)
    names = list(EXPERIMENTS) if a.exp == "all" else a.exp.split(",")
    log = {}
    for name in names:
        t = time.time()
        fig, data = EXPERIMENTS[name](cfg, out)
        png = out / f"kgs_{name}.png"
        fig.savefig(png); plt.close(fig)
        np.savez(out / f"kgs_{name}.npz", **{k: np.asarray(v) for k, v in data.items()})
        log[name] = round(time.time() - t, 1)
        print(f"[{name}] done in {log[name]} s -> {png}")
        if a.paper_figures:
            Path(a.paper_figures).mkdir(parents=True, exist_ok=True)
            shutil.copy(png, Path(a.paper_figures) / png.name)
    (out / "run_log.json").write_text(json.dumps({"preset": a.preset, "cfg": cfg, "seconds": log},
                                                 indent=2, default=str))


if __name__ == "__main__":
    main()
