"""Chapter 25, Section 25.7: figure of the Maxwell eigenproblem test.

Reads the output of ``run_eigen.py`` and writes ``figs/eigen.pdf``, two
panels.

(a) Largest relative error of the twelve smallest positive eigenvalues
against the number N of unknowns of V^e_{h,0} (tau = 1), Voronoi
meshes (dark) and perturbed quadrilaterals (light), k = 1 (circles)
and k = 2 (squares), n = 4 ... 64, with reference slopes N^(-1) and
N^(-2), that is orders 2 and 4 with respect to N^(-1/2).

(b) Number of discrete eigenvalues below 10.5 pi^2 against the factor
tau of the stabilization (meshes with n = 16); the exact problem has 12
(dotted line). Larger counts are spurious eigenvalues.
"""

import csv
from pathlib import Path

import numpy as np
from _style import TEXTWIDTH_IN, plt
from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator

HERE = Path(__file__).parent
OUT = HERE / "output"
FIGS = HERE / "figs"
FAMILIES = ("voronoi", "quads")
DEGREES = (1, 2)
MARKERS = {1: "o", 2: "s"}
COLORS = {"voronoi": "0.1", "quads": "0.6"}
NAMES = {"voronoi": "Voronoi", "quads": "perturbed quads"}


def load(name: str) -> dict:
    """Return the columns of a CSV file (comment line skipped)."""
    with open(OUT / name) as fh:
        rows = list(csv.DictReader(ln for ln in fh if not ln.startswith("#")))
    out = {}
    for key in rows[0]:
        try:
            out[key] = np.array([float(r[key]) for r in rows])
        except ValueError:
            out[key] = np.array([r[key] for r in rows])
    return out


def slope(ax, n0, e0, p, text) -> None:
    """Draw the reference line e0 (N / n0)^(-p) over a factor 30 in N."""
    n = np.array([n0, n0 * 30.0])
    ax.loglog(n, e0 * (n / n0) ** (-p), ":", color="0.35", lw=0.8)
    ax.text(n[1] * 1.15, e0 * 30.0 ** (-p), text, fontsize=7,
            va="center", ha="left", color="0.35")


def convergence_panel(ax) -> None:
    """Panel (a): largest relative error against N."""
    for family in FAMILIES:
        for k in DEGREES:
            d = load(f"conv_{family}_k{k}.csv")
            ax.loglog(d["n_free"], d["rel_max"], "-", color=COLORS[family],
                      marker=MARKERS[k], ms=3.5, lw=0.8,
                      label=f"{NAMES[family]}, $k={k}$")
    slope(ax, 1.2e3, 2.0e-2, 1.0, r"$N^{-1}$")
    slope(ax, 1.2e3, 1.2e-4, 2.0, r"$N^{-2}$")
    ax.set_xlim(60, 2.5e5)
    ax.set_xlabel(r"unknowns $N$")
    ax.set_ylabel("largest relative error")
    ax.grid(True, which="major", lw=0.3, color="0.85")
    ax.set_title("(a) Orders 2 and 4 in $N^{-1/2}$", fontsize=8,
                 loc="left")


def tau_panel(ax) -> None:
    """Panel (b): eigenvalues below 10.5 pi^2 against tau."""
    for family in FAMILIES:
        for k in DEGREES:
            d = load(f"tau_{family}_k{k}.csv")
            ax.loglog(d["tau"], d["n_below_window"], "-",
                      color=COLORS[family], marker=MARKERS[k], ms=3.5,
                      lw=0.8)
    ax.axhline(12, ls=":", color="0.35", lw=0.8)
    ax.text(1.3e-3, 15.0, "exact: 12", fontsize=7, color="0.35",
            va="bottom")
    ax.yaxis.set_major_locator(FixedLocator([12, 25, 50, 100, 200]))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(9, 300)
    ax.set_xlim(5e-4, 2e3)
    ax.set_xlabel(r"stabilization factor $\tau$")
    ax.set_ylabel(r"eigenvalues below $10.5\,\pi^2$")
    ax.grid(True, which="major", lw=0.3, color="0.85")
    ax.set_title(r"(b) Spurious values for large $\tau$", fontsize=8,
                 loc="left")


def main() -> None:
    """Write the figure."""
    FIGS.mkdir(exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(TEXTWIDTH_IN, 0.58 * TEXTWIDTH_IN))
    convergence_panel(ax1)
    tau_panel(ax2)
    for ax in (ax1, ax2):
        ax.tick_params(labelsize=7)
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=7,
               frameon=False, bbox_to_anchor=(0.5, 0.0),
               handlelength=1.6, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(FIGS / "eigen.pdf")


if __name__ == "__main__":
    main()
