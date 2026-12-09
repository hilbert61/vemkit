"""Chapter 13, Section 13.7: figure and summary of the numerical results.

Reads the output of ``run_nonconforming.py`` and writes

- ``figs/nonconforming.pdf``: three panels, conforming (solid) and
  nonconforming (dashed, monomial edge basis), k = 1, 2, 3.
  (a) Relative error E_1 against the number of degrees of freedom on
  the Voronoi meshes.
  (b) Small-edge meshes with n = 8: relative error E_1 against eps.
  (c) Same meshes: condition number of the global matrix against
  eps.
- ``output/summary.txt``: for every family, method and degree, the
  errors on the finest mesh and the rates between consecutive meshes
  with respect to N_dofs^(-1/2); the edge-basis comparison (k = 2, 3,
  monomial against Legendre); for the small-edge sweep, the ratios of
  E_1 and of the condition number to their values at eps = 0.1. All
  numbers are computed from the unrounded values of the output files.
"""

import csv
from pathlib import Path

import numpy as np
from _style import TEXTWIDTH_IN, plt

HERE = Path(__file__).parent
OUT = HERE / "output"
FIGS = HERE / "figs"
DEGREES = (1, 2, 3)
MARKERS = {1: "o", 2: "s", 3: "^"}
FAMILIES = ("squares", "voronoi")
METHODS = ("conforming", "nonconforming")


def load(family: str, method: str, k: int) -> dict:
    """Return the columns of a refinement CSV file as float arrays."""
    with open(OUT / f"refine_{family}_{method}_k{k}.csv") as fh:
        rows = list(csv.DictReader(fh))
    return {key: np.array([float(r[key]) for r in rows]) for key in rows[0]}


def load_sweep() -> list:
    """Return the rows of the small-edge sweep."""
    lines = (OUT / "sweep_small_edges_nc.txt").read_text().splitlines()
    return [ln.split() for ln in lines if not ln.startswith("#")][1:]


def rates(e, n) -> np.ndarray:
    """Rates between consecutive meshes with respect to n^(-1/2)."""
    return np.log(e[1:] / e[:-1]) / np.log(np.sqrt(n[:-1] / n[1:]))


def fmt_rates(r) -> str:
    """Format a list of rates."""
    return " ".join(f"{x:.2f}" for x in r)


def summary() -> str:
    """Return the text of output/summary.txt."""
    out = ["# refinement: errors on the finest mesh, rates with respect "
           "to N_dofs^(-1/2)",
           "family method k ndofs E1 rates(E1) E0 rates(E0)"]
    for fam in FAMILIES:
        for method in METHODS:
            for k in DEGREES:
                d = load(fam, method, k)
                n, e1, e0 = d["n_dofs"], d["h1_rel"], d["l2_rel"]
                out.append(f"{fam} {method} {k} {int(n[-1])} "
                           f"{e1[-1]:.3e} {fmt_rates(rates(e1, n))} "
                           f"{e0[-1]:.3e} {fmt_rates(rates(e0, n))}")
    out += ["", "# edge basis of the nonconforming method: E1 on all meshes "
            "and rates", "family basis k E1 rates(E1)"]
    for fam in FAMILIES:
        for k in (2, 3):
            for basis, method in (("monomial", "nonconforming"),
                                  ("legendre", "nc-legendre")):
                d = load(fam, method, k)
                e = " ".join(f"{x:.3e}" for x in d["h1_rel"])
                out.append(f"{fam} {basis} {k} {e} "
                           f"{fmt_rates(rates(d['h1_rel'], d['n_dofs']))}")
    out += ["", "# small edges, n = 8: E1 and cond, and their ratios to "
            "the values at eps = 0.1",
            "eps method k E1 E1/E1(0.1) cond cond/cond(0.1)"]
    rows = load_sweep()
    first = {}
    for r in rows:      # eps method k ndofs h_max E1_rel E0_rel cond
        eps, method, k = r[0], r[1], r[2]
        e1, c = float(r[5]), float(r[7])
        e1_ref, c_ref = first.setdefault((method, k), (e1, c))
        out.append(f"{eps} {method} {k} {e1:.3e} {e1 / e1_ref:.4f} "
                   f"{c:.3e} {c / c_ref:.3e}")
    return "\n".join(out) + "\n"


def figure():
    """Write figs/nonconforming.pdf."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(TEXTWIDTH_IN,
                                                       0.40 * TEXTWIDTH_IN))
    style = {"conforming": "-", "nonconforming": "--"}
    for k in DEGREES:
        for method, ls in style.items():
            d = load("voronoi", method, k)
            ax1.loglog(d["n_dofs"], d["h1_rel"], ls, marker=MARKERS[k],
                       ms=3, lw=0.8, color="k")
    rows = load_sweep()
    for k in DEGREES:
        for method, ls in style.items():
            sel = [r for r in rows if r[1] == method and int(r[2]) == k]
            eps = [float(r[0]) for r in sel]
            ax2.loglog(eps, [float(r[5]) for r in sel], ls,
                       marker=MARKERS[k], ms=3, lw=0.8, color="k")
            ax3.loglog(eps, [float(r[7]) for r in sel], ls,
                       marker=MARKERS[k], ms=3, lw=0.8, color="k")
    ax1.set_xlabel("degrees of freedom")
    titles = ((ax1, "(a) Voronoi, $E_{1}$"), (ax2, "(b) small edges, $E_{1}$"),
              (ax3, "(c) small edges, condition"))
    for ax, title in titles:
        ax.set_title(title, fontsize=8, pad=3)
    for ax in (ax2, ax3):
        ax.set_xlabel(r"$\varepsilon$")
        ax.invert_xaxis()
        ax.set_xticks([1e-1, 1e-4, 1e-8])
    handles = [plt.Line2D([], [], color="k", lw=0.8, ls="",
                          marker=MARKERS[k], ms=3, label=f"$k={k}$")
               for k in DEGREES]
    handles += [plt.Line2D([], [], color="k", lw=0.8, ls=ls, label=m)
                for m, ls in style.items()]
    fig.legend(handles=handles, fontsize=7, frameon=False, ncol=5,
               loc="upper center", bbox_to_anchor=(0.5, 1.10))
    fig.subplots_adjust(wspace=0.35)
    FIGS.mkdir(exist_ok=True)
    fig.savefig(FIGS / "nonconforming.pdf", bbox_inches="tight",
                pad_inches=0.02)


def main():
    """Write the summary and the figure."""
    (OUT / "summary.txt").write_text(summary())
    figure()


if __name__ == "__main__":
    main()
