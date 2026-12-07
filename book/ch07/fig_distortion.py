"""Chapter 7, Section 7.1: figures and summary of the distortion study.

Reads the output of ``run_distortion.py`` and writes

- ``figs/distortion_meshes.pdf``: one mesh of each family, with the
  cells shaded by the quality indicator (q_E in the book, rho in the
  papers; white = 1, black = 0):
  octagons with w = 0.9 and elongated rectangles with A = 8 (both with
  n = 4), small edges with eps = 0.1 and collapsing cells with t = 0.1
  (both with n = 8); the parameters are larger than those of the
  computations so that the distortion is visible;
- ``figs/distortion_convergence.pdf``: relative errors E_1 (solid) and
  E_0 (dashed) against h_max for the refinement study, one panel per
  family;
- ``output/summary_distortion.txt``: errors on the finest mesh and
  rates between the last two meshes (with h_max and with
  N_dofs^(-1/2)) for the refinement study, and, for the sweeps, the
  ratio of E_1 to its value at the first parameter, with the mean and
  minimum of rho; all computed from the unrounded values.

The vertices of the meshes are marked with dots, so that the extra
vertices of the small-edge mesh are visible.
"""

import csv
from pathlib import Path

import numpy as np
from _style import TEXTWIDTH_IN, plt
from matplotlib.ticker import NullFormatter
from meshes import FAMILIES, LABELS, PARAMETER, REFINEMENT, build
from meshmanager.plot import plot_cell_data
from meshmanager.quality import mesh_quality

HERE = Path(__file__).parent
OUT = HERE / "output"
FIGS = HERE / "figs"
DEGREES = (1, 2, 3)
MARKERS = {1: "o", 2: "s", 3: "^"}
SHOWN = {"octagons": (4, 0.9), "elongated": (4, 8),
         "small_edges": (8, 0.1), "collapsing": (8, 0.1)}


def load(family: str, k: int) -> dict:
    """Return the columns of a refinement CSV file as float arrays."""
    with open(OUT / f"refine_{family}_k{k}.csv") as fh:
        rows = list(csv.DictReader(fh))
    return {key: np.array([float(r[key]) for r in rows]) for key in rows[0]}


def load_sweep(family: str) -> list:
    """Return the rows of a sweep file (parameter and stab as strings)."""
    lines = (OUT / f"sweep_{family}.txt").read_text().splitlines()
    return [ln.split() for ln in lines if not ln.startswith("#")][1:]


def rate(e, h) -> float:
    """Rate between the last two entries."""
    return float(np.log(e[-1] / e[-2]) / np.log(h[-1] / h[-2]))


def summary() -> str:
    """Return the text of output/summary_distortion.txt."""
    out = ["# refinement at fixed distortion: finest mesh, rates between",
           "# the last two meshes (r_h with h_max, r_N with "
           "N_dofs^(-1/2))",
           "family param k ndofs E1 r_h(E1) r_N(E1) E0 r_h(E0) r_N(E0)"]
    for fam in FAMILIES:
        p = REFINEMENT[fam][0]
        for k in DEGREES:
            d = load(fam, k)
            h, hn = d["h_max"], d["n_dofs"] ** -0.5
            out.append(
                f"{fam} {PARAMETER[fam]}={p:g} {k} {int(d['n_dofs'][-1])} "
                f"{d['h1_rel'][-1]:.2e} {rate(d['h1_rel'], h):.2f} "
                f"{rate(d['h1_rel'], hn):.2f} {d['l2_rel'][-1]:.2e} "
                f"{rate(d['l2_rel'], h):.2f} {rate(d['l2_rel'], hn):.2f}")
    out += ["", "# sweeps at n = 8: E1 / E1(first parameter), rho mean/min",
            "family stab param k E1 ratio rho_mean rho_min"]
    for fam in FAMILIES:
        rows = load_sweep(fam)
        for stab in dict.fromkeys(r[1] for r in rows):
            for k in DEGREES:
                sel = [r for r in rows if r[1] == stab and r[2] == str(k)]
                e0 = float(sel[0][5])
                for r in sel:
                    out.append(f"{fam} {stab} {r[0]} {k} {float(r[5]):.3e} "
                               f"{float(r[5]) / e0:.3f} {float(r[7]):.3f} "
                               f"{float(r[8]):.3f}")
    return "\n".join(out) + "\n"


def figure_meshes():
    """Write figs/distortion_meshes.pdf."""
    fig, axes = plt.subplots(1, 4, figsize=(TEXTWIDTH_IN,
                                            0.30 * TEXTWIDTH_IN))
    for ax, fam, tag in zip(axes, FAMILIES, "abcd", strict=True):
        n, p = SHOWN[fam]
        m = build(fam, n, p)
        rho = mesh_quality(m).rho
        plot_cell_data(m, rho, ax=ax, cmap="Greys_r", vmin=0.0, vmax=1.0,
                       colorbar=False, title=False)
        for coll in ax.collections:
            coll.set_linewidth(0.3)
        ax.plot(m.coords[:, 0], m.coords[:, 1], "o", ms=1.1, color="k",
                mew=0)
        ax.set_aspect("equal")
        ax.set_xlim(-0.01, 1.01)
        ax.set_ylim(-0.01, 1.01)
        ax.set_axis_off()
        ax.set_title(f"({tag})", fontsize=8, pad=3)
    sm = plt.cm.ScalarMappable(cmap="Greys_r",
                               norm=plt.Normalize(0.0, 1.0))
    cb = fig.colorbar(sm, ax=axes, fraction=0.015, pad=0.01)
    cb.set_label(r"$q_{\mathrm{E}}$", fontsize=8)
    cb.ax.tick_params(labelsize=6)
    fig.savefig(FIGS / "distortion_meshes.pdf", bbox_inches="tight",
                pad_inches=0.02)


def figure_convergence():
    """Write figs/distortion_convergence.pdf."""
    fig, axes = plt.subplots(1, 4, figsize=(TEXTWIDTH_IN,
                                            0.36 * TEXTWIDTH_IN),
                             sharey=True)
    for ax, fam, tag in zip(axes, FAMILIES, "abcd", strict=True):
        for k in DEGREES:
            d = load(fam, k)
            ax.loglog(d["h_max"], d["h1_rel"], "-", marker=MARKERS[k],
                      ms=2.5, lw=0.7, color="k", label=f"$k={k}$")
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
    fig.legend(handles, labels, fontsize=7, frameon=False, ncol=3,
               loc="upper center", bbox_to_anchor=(0.5, 1.08))
    fig.subplots_adjust(wspace=0.08)
    fig.savefig(FIGS / "distortion_convergence.pdf", bbox_inches="tight",
                pad_inches=0.02)


def main():
    """Write the summary and the two figures."""
    FIGS.mkdir(exist_ok=True)
    text = summary()
    (OUT / "summary_distortion.txt").write_text(text)
    print(text)
    figure_meshes()
    figure_convergence()
    print("families:", ", ".join(LABELS[f] for f in FAMILIES))


if __name__ == "__main__":
    main()
