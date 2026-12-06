"""Chapter 5, figure and tables: convergence of Section 5.7.

Reads ``output/conv_<family>_k<k>.csv`` (written by ``run_tests.py``)
and writes

- ``figs/convergence.pdf``: relative errors E_1 (solid) and E_0
  (dashed) against the largest diameter h, one panel per family;
- ``output/summary.txt``: for every family and degree, the errors on
  the finest mesh and the rates between the last two meshes, with h
  and with N_dofs^(-1/2), computed from the unrounded CSV values; and
  the full table of the Voronoi family.
"""

import csv
from pathlib import Path

import numpy as np
from _style import TEXTWIDTH_IN, plt
from matplotlib.ticker import NullFormatter
from meshes import FAMILIES, LABELS

HERE = Path(__file__).parent
OUT_FIG = HERE / "figs" / "convergence.pdf"
OUT_TXT = HERE / "output" / "summary.txt"
DEGREES = (1, 2, 3, 4)
MARKERS = {1: "o", 2: "s", 3: "^", 4: "D"}


def load(family: str, k: int) -> dict:
    """Return the columns of a CSV file as float arrays."""
    with open(HERE / "output" / f"conv_{family}_k{k}.csv") as fh:
        rows = list(csv.DictReader(fh))
    return {key: np.array([float(r[key]) for r in rows]) for key in rows[0]}


def rate(e, h) -> float:
    """Rate between the last two entries."""
    return float(np.log(e[-1] / e[-2]) / np.log(h[-1] / h[-2]))


def summary() -> str:
    """Return the text of output/summary.txt."""
    out = ["# finest mesh: relative errors and rates between the last",
           "# two meshes (r_h with h_max, r_N with N_dofs^(-1/2))",
           "family k ndofs E1 r_h(E1) r_N(E1) E0 r_h(E0) r_N(E0)"]
    for fam in FAMILIES:
        for k in DEGREES:
            d = load(fam, k)
            h, hn = d["h_max"], d["n_dofs"] ** -0.5
            out.append(
                f"{fam} {k} {int(d['n_dofs'][-1])} "
                f"{d['h1_rel'][-1]:.2e} {rate(d['h1_rel'], h):.2f} "
                f"{rate(d['h1_rel'], hn):.2f} "
                f"{d['l2_rel'][-1]:.2e} {rate(d['l2_rel'], h):.2f} "
                f"{rate(d['l2_rel'], hn):.2f}")
    out += ["", "# Voronoi family: all levels",
            "k level n_region ndofs h_max E1 r_h(E1) E0 r_h(E0) Einf"]
    for k in DEGREES:
        d = load("voronoi", k)
        for i in range(len(d["h_max"])):
            r1 = r0 = float("nan")
            if i:
                r1 = rate(d["h1_rel"][:i + 1], d["h_max"][:i + 1])
                r0 = rate(d["l2_rel"][:i + 1], d["h_max"][:i + 1])
            out.append(
                f"{k} {i} {int(d['n_region'][i])} {int(d['n_dofs'][i])} "
                f"{d['h_max'][i]:.3e} {d['h1_rel'][i]:.2e} {r1:.2f} "
                f"{d['l2_rel'][i]:.2e} {r0:.2f} {d['li_rel'][i]:.2e}")
    return "\n".join(out) + "\n"


def figure():
    """Write figs/convergence.pdf."""
    fig, axes = plt.subplots(1, 4, figsize=(TEXTWIDTH_IN,
                                            0.36 * TEXTWIDTH_IN),
                             sharey=True)
    for ax, fam, tag in zip(axes, FAMILIES, "abcd", strict=True):
        for k in DEGREES:
            d = load(fam, k)
            ax.loglog(d["h_max"], d["h1_rel"], "-", marker=MARKERS[k],
                      ms=2.5, lw=0.7, color="k",
                      label=f"$k={k}$")
            ax.loglog(d["h_max"], d["l2_rel"], "--", marker=MARKERS[k],
                      ms=2.5, lw=0.7, color="0.45", mfc="w")
        ax.set_title(f"({tag})", fontsize=8, pad=3)
        ax.set_xlabel("$h$")
        ax.set_xticks([0.03, 0.1, 0.3])
        ax.set_xticklabels(["0.03", "0.1", "0.3"])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(labelsize=6)
        ax.grid(True, which="major", lw=0.3, color="0.85")
    axes[0].set_ylabel("relative error")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=7, frameon=False, ncol=4,
               loc="upper center", bbox_to_anchor=(0.5, 1.08))
    fig.subplots_adjust(wspace=0.08)
    fig.savefig(OUT_FIG, bbox_inches="tight", pad_inches=0.02)


def main():
    """Write the summary and the figure."""
    text = summary()
    OUT_TXT.write_text(text)
    print(text)
    figure()
    print(f"wrote {OUT_FIG}; families: "
          + ", ".join(LABELS[f] for f in FAMILIES))


if __name__ == "__main__":
    main()
