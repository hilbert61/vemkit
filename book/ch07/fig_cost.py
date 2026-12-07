"""Chapter 7, Sections 7.4 and 7.5: figure and summary.

Writes

- ``figs/error_vs_dofs.pdf``: relative error E_1 against the number N
  of degrees of freedom for k = 1 .. 4, (a) Voronoi and (b) nonconvex
  octagons of Section 5.7; the data are the convergence runs of
  Section 5.7 (``../ch05/output/conv_<family>_k<k>.csv``, written by
  ``book/ch05/run_tests.py``);
- ``output/summary_practice.txt``: unknowns per element from
  ``output/cost.txt``, and the rates of the quadrature runs
  (``output/quad_k<k>_q<q>.csv``) between the last two meshes, computed
  from the unrounded values.
"""

import csv
from pathlib import Path

import numpy as np
from _style import TEXTWIDTH_IN, plt

HERE = Path(__file__).parent
OUT = HERE / "output"
CH5 = HERE.parent / "ch05" / "output"
FIGS = HERE / "figs"
MARKERS = {1: "o", 2: "s", 3: "^", 4: "D"}


def load(path: Path) -> dict:
    """Columns of a CSV file as float arrays."""
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    return {key: np.array([float(r[key]) for r in rows]) for key in rows[0]}


def rate(e, h) -> float:
    """Rate between the last two entries."""
    return float(np.log(e[-1] / e[-2]) / np.log(h[-1] / h[-2]))


def summary() -> str:
    """Return the text of output/summary_practice.txt."""
    out = ["# unknowns per element (n = 32)",
           "mesh k N_total/n_region N_skeleton/n_region reduction "
           "nnz_full/nnz_cond"]
    for line in (OUT / "cost.txt").read_text().splitlines()[3:]:
        m, k, nr, nt, ns, _, red, _, nnz, _, nnzc = line.split()
        out.append(f"{m} {k} {int(nt) / int(nr):.2f} "
                   f"{int(ns) / int(nr):.2f} {red} "
                   f"{int(nnz) / int(nnzc):.2f}")
    out += ["", "# quadrature of the load term, Voronoi n = 4 .. 32: "
            "finest errors and rates (last two meshes)",
            "k q E1 r(E1) E0 r(E0) E1/E1_default E0/E0_default"]
    for k in (1, 2, 3):
        ref = load(OUT / f"quad_k{k}_q{2 * k + 4}.csv")
        for q in sorted({1, k, 2 * k - 1, 2 * k + 4}):
            d = load(OUT / f"quad_k{k}_q{q}.csv")
            out.append(
                f"{k} {q} {d['h1_rel'][-1]:.3e} "
                f"{rate(d['h1_rel'], d['h_max']):.2f} "
                f"{d['l2_rel'][-1]:.3e} {rate(d['l2_rel'], d['h_max']):.2f} "
                f"{d['h1_rel'][-1] / ref['h1_rel'][-1]:.3f} "
                f"{d['l2_rel'][-1] / ref['l2_rel'][-1]:.3f}")
    return "\n".join(out) + "\n"


def figure():
    """Write figs/error_vs_dofs.pdf."""
    fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH_IN,
                                            0.40 * TEXTWIDTH_IN),
                             sharey=True)
    for ax, fam, tag in zip(axes, ("voronoi", "octagons"), "ab",
                            strict=True):
        for k in (1, 2, 3, 4):
            d = load(CH5 / f"conv_{fam}_k{k}.csv")
            ax.loglog(d["n_dofs"], d["h1_rel"], "-", marker=MARKERS[k],
                      ms=2.5, lw=0.7, color="k", label=f"$k={k}$")
        ax.set_xlabel("$N$")
        ax.set_title(f"({tag})", fontsize=8, pad=3)
        ax.tick_params(labelsize=6)
        ax.grid(True, which="major", lw=0.3, color="0.85")
    axes[0].set_ylabel("relative error $E_1$")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=7, frameon=False, ncol=4,
               loc="upper center", bbox_to_anchor=(0.5, 1.08))
    fig.subplots_adjust(wspace=0.08)
    fig.savefig(FIGS / "error_vs_dofs.pdf", bbox_inches="tight",
                pad_inches=0.02)


def main():
    """Write the summary and the figure."""
    FIGS.mkdir(exist_ok=True)
    text = summary()
    (OUT / "summary_practice.txt").write_text(text)
    print(text)
    figure()


if __name__ == "__main__":
    main()
