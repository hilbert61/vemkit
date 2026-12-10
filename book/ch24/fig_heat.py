"""Chapter 24, Section 24.7: figure of the heat-equation runs.

Reads the CSV files written by ``run_heat.py`` and writes
``figs/heat.pdf``, three panels:

(a) Space convergence: relative H^1 (solid) and L^2 (dashed) errors at
    T = 1 against the number of unknowns N, Crank-Nicolson, Voronoi
    meshes n = 4, 8, 16, 32, k = 1, 2, 3 (markers).
(b) Time convergence on the Voronoi mesh n = 16, k = 3: relative error
    in the mass norm against the reference with dt = 1/16384, backward
    Euler (circles) and Crank-Nicolson (squares), and the relative L^2
    error of Crank-Nicolson against the exact solution (dotted, open
    squares), which levels off at the spatial error.
(c) lambda_max h^2 against n on the Voronoi meshes, k = 1, 2, 3:
    with the mass stabilization and h the smallest element diameter
    (solid), without it and h the largest diameter (dashed); points
    where the mass matrix is singular to round-off (lambda_max = inf)
    are omitted. Markers as in (a).

The numbers quoted in the book are in ``output/summary.txt`` (written by
``run_heat.py summary``).
"""

import csv
import math
from pathlib import Path

from _style import TEXTWIDTH_IN, plt

HERE = Path(__file__).parent
OUT = HERE / "output"
FIGS = HERE / "figs"
DEGREES = (1, 2, 3)
MARK = {1: "o", 2: "s", 3: "^"}


def read(name: str) -> list[dict]:
    """Rows of a CSV file (comment line skipped), numbers converted."""
    with open(OUT / name) as fh:
        rows = list(csv.DictReader(ln for ln in fh if not ln.startswith("#")))
    out = []
    for r in rows:
        d = {}
        for key, v in r.items():
            try:
                d[key] = float(v)
            except ValueError:
                d[key] = v
        out.append(d)
    return out


def panel_space(ax) -> None:
    """Panel (a)."""
    for k in DEGREES:
        rows = read(f"space_voronoi_k{k}.csv")
        n = [r["n_dofs"] for r in rows]
        ax.loglog(n, [r["h1_rel"] for r in rows], "-", marker=MARK[k],
                  ms=3, lw=0.8, color="k", label=f"$k={k}$")
        ax.loglog(n, [r["l2_rel"] for r in rows], "--", marker=MARK[k],
                  ms=3, lw=0.8, color="k", mfc="white")
    ax.set_xlabel("$N$")
    ax.set_ylabel("relative error at $T$")
    ax.set_title("(a) space", fontsize=8)
    ax.legend(fontsize=6, frameon=False, loc="lower left")


def panel_time(ax) -> None:
    """Panel (b)."""
    for name, mark in (("be", "o"), ("cn", "s")):
        rows = read(f"time_{name}.csv")
        dt = [r["dt"] for r in rows]
        ax.loglog(dt, [r["time_mass_rel"] for r in rows], "-", marker=mark,
                  ms=3, lw=0.8, color="k",
                  label="BE" if name == "be" else "CN")
        if name == "cn":
            ax.loglog(dt, [r["l2_rel"] for r in rows], ":", marker=mark,
                      ms=3, lw=0.8, color="k", mfc="white",
                      label="CN, exact")
    x0 = 1.0 / 256
    ax.loglog([x0, 4 * x0], [1e-3, 4e-3], color="0.4", lw=0.5)
    ax.text(4.4 * x0, 4e-3, "1", fontsize=6, va="center", color="0.3")
    x0 = 1.0 / 128
    ax.loglog([x0, 4 * x0], [1e-5, 1.6e-4], color="0.4", lw=0.5)
    ax.text(4.4 * x0, 1.6e-4, "2", fontsize=6, va="center", color="0.3")
    ax.set_xlabel(r"$\Delta t$")
    ax.set_title("(b) time", fontsize=8)
    ax.set_ylim(5e-11, 5e-2)
    ax.legend(fontsize=6, frameon=False, loc="lower right",
              handlelength=2.5)


def panel_mass(ax) -> None:
    """Panel (c)."""
    for k in DEGREES:
        rows = read(f"mass_voronoi_k{k}.csv")
        s1 = [r for r in rows if r["tau_mass"] == 1.0]
        s0 = [r for r in rows if r["tau_mass"] == 0.0
              and math.isfinite(r["lam_hmax2"])]
        ax.semilogy([r["n"] for r in s1], [r["lam_hmin2"] for r in s1],
                    "-", marker=MARK[k], ms=3, lw=0.8, color="k")
        ax.semilogy([r["n"] for r in s0], [r["lam_hmax2"] for r in s0],
                    "--", marker=MARK[k], ms=3, lw=0.8, color="k",
                    mfc="white")
    ax.set_xscale("log", base=2)
    ax.set_xticks([4, 8, 16, 32])
    ax.set_xticklabels(["4", "8", "16", "32"])
    ax.set_xlabel("$n$")
    ax.set_ylabel(r"$\lambda_{\max} h^2$")
    ax.set_title("(c) mass stabilization", fontsize=8)
    ax.set_ylim(0.3, 1e14)
    ax.text(5.5, 0.8, r"with, $h=h_{\min}$", fontsize=6)
    ax.text(16, 3e5, r"without," "\n" r"$h=h_{\max}$", fontsize=6,
            ha="center")


def main() -> None:
    """Write ``figs/heat.pdf``."""
    FIGS.mkdir(exist_ok=True)
    fig, axs = plt.subplots(1, 3, figsize=(TEXTWIDTH_IN, 0.42 *
                                           TEXTWIDTH_IN))
    panel_space(axs[0])
    panel_time(axs[1])
    panel_mass(axs[2])
    for ax in axs:
        ax.tick_params(labelsize=6)
    fig.tight_layout(w_pad=0.6)
    fig.savefig(FIGS / "heat.pdf")


if __name__ == "__main__":
    main()
