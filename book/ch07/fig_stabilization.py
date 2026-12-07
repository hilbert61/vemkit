"""Chapter 7, Sections 7.2 and 7.3: figures and summary.

Reads the output of ``run_stabilization.py``, ``run_conditioning.py``
and ``run_distortion.py`` and writes

- ``figs/tau_sweep.pdf``: (a) relative error E_1 and (b) condition
  number of the global matrix against the stabilization factor tau,
  Voronoi mesh with n = 16, k = 1, 2, 3;
- ``figs/conditioning.pdf``: condition number of the global matrix
  (a) against h on uniform squares, k = 1 .. 5, scaled monomials
  (solid), orthonormal polynomials (dashed) and static condensation
  (dotted); (b) against k on the Voronoi mesh with n = 16, the same
  three variants;
- ``output/summary_stabilization.txt``: the data of the tables of
  Section 7.2 (stabilizations and projectors on the finest mesh,
  small-edge meshes, coefficients), computed from the unrounded values.
"""

import csv
from pathlib import Path

import numpy as np
from _style import TEXTWIDTH_IN, plt
from matplotlib.ticker import NullFormatter

HERE = Path(__file__).parent
OUT = HERE / "output"
FIGS = HERE / "figs"
MARKERS = {1: "o", 2: "s", 3: "^", 4: "D", 5: "v"}


def table(name: str) -> list:
    """Rows of a whitespace-separated output file (header skipped)."""
    lines = (OUT / name).read_text().splitlines()
    return [ln.split() for ln in lines if not ln.startswith("#")][1:]


def load(name: str) -> dict:
    """Columns of a CSV output file as float arrays."""
    with open(OUT / name) as fh:
        rows = list(csv.DictReader(fh))
    return {key: np.array([float(r[key]) for r in rows]) for key in rows[0]}


def rate(e, h) -> float:
    """Rate between the last two entries."""
    return float(np.log(e[-1] / e[-2]) / np.log(h[-1] / h[-2]))


def summary() -> str:
    """Return the text of output/summary_stabilization.txt."""
    out = ["# stabilizations and projectors, finest mesh (n = 32):",
           "# E1, E0 and rate of E1 between the last two meshes",
           "family k stab projector E1 r(E1) E0 E1/E1_ref E0/E0_ref"]
    for fam in ("voronoi", "octagons"):
        for k in (1, 2, 3, 4):
            ref = load(f"stab_{fam}_dofi_nabla_k{k}.csv")
            for stab in ("dofi", "diagonal", "boundary"):
                for proj in ("nabla", "zero"):
                    d = load(f"stab_{fam}_{stab}_{proj}_k{k}.csv")
                    out.append(
                        f"{fam} {k} {stab} {proj} {d['h1_rel'][-1]:.3e} "
                        f"{rate(d['h1_rel'], d['h_max']):.2f} "
                        f"{d['l2_rel'][-1]:.3e} "
                        f"{d['h1_rel'][-1] / ref['h1_rel'][-1]:.3f} "
                        f"{d['l2_rel'][-1] / ref['l2_rel'][-1]:.3f}")
    out += ["", "# small-edge meshes (n = 8): E1 / E1(eps = 0.1) and "
            "condition number", "stab k eps E1 ratio cond"]
    err = table("sweep_small_edges.txt")
    cnd = {(r[0], r[1], r[2]): float(r[3])
           for r in table("cond_small_edges.txt")}
    for stab in ("dofi", "diagonal", "boundary"):
        for k in ("1", "2", "3"):
            sel = [r for r in err if r[1] == stab and r[2] == k]
            e0 = float(sel[0][5])
            for r in sel:
                out.append(f"{stab} {k} {r[0]} {float(r[5]):.3e} "
                           f"{float(r[5]) / e0:.4f} "
                           f"{cnd[(r[0], stab, k)]:.3e}")
    out += ["", "# coefficients, uniform squares: E1 on each half, rate "
            "between the last two meshes", "case scaling k n E1_left "
            "r_left E1_right r_right E0_right"]
    for case in ("jump", "aniso"):
        rows = table(f"coef_{case}.txt")
        for scaling in ("trace", "none"):
            for k in ("1", "2", "3"):
                sel = [r for r in rows if r[0] == scaling and r[1] == k]
                h = np.array([float(r[4]) for r in sel])
                el = np.array([float(r[5]) for r in sel])
                er = np.array([float(r[7]) for r in sel])
                for i, r in enumerate(sel):
                    rl = rr = float("nan")
                    if i:
                        rl = rate(el[:i + 1], h[:i + 1])
                        rr = rate(er[:i + 1], h[:i + 1])
                    out.append(f"{case} {scaling} {k} {r[2]} {el[i]:.3e} "
                               f"{rl:.2f} {er[i]:.3e} {rr:.2f} "
                               f"{float(r[8]):.3e}")
    return "\n".join(out) + "\n"


def figure_tau():
    """Write figs/tau_sweep.pdf."""
    rows = table("tau.txt")
    fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH_IN,
                                            0.40 * TEXTWIDTH_IN))
    for k in (1, 2, 3):
        sel = [r for r in rows if r[1] == str(k)]
        t = np.array([float(r[0]) for r in sel])
        axes[0].loglog(t, [float(r[3]) for r in sel], "-",
                       marker=MARKERS[k], ms=2.5, lw=0.7, color="k",
                       label=f"$k={k}$")
        axes[1].loglog(t, [float(r[5]) for r in sel], "-",
                       marker=MARKERS[k], ms=2.5, lw=0.7, color="k")
    axes[0].set_ylabel("relative error $E_1$")
    axes[1].set_ylabel("condition number")
    for ax, tag in zip(axes, "ab", strict=True):
        ax.set_xlabel(r"$\tau$")
        ax.set_title(f"({tag})", fontsize=8, pad=3)
        ax.set_xticks([1e-4, 1e-2, 1, 1e2, 1e4])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(labelsize=6)
        ax.grid(True, which="major", lw=0.3, color="0.85")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=7, frameon=False, ncol=3,
               loc="upper center", bbox_to_anchor=(0.5, 1.08))
    fig.subplots_adjust(wspace=0.32)
    fig.savefig(FIGS / "tau_sweep.pdf", bbox_inches="tight",
                pad_inches=0.02)


VARIANT_STYLE = {"monomial": ("-", "k", "scaled monomials"),
                 "orthonormal": ("--", "0.35", "orthonormal"),
                 "monomial-condensed": (":", "0.55", "condensed")}


def figure_conditioning():
    """Write figs/conditioning.pdf."""
    fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH_IN,
                                            0.40 * TEXTWIDTH_IN))
    rows = table("cond_h.txt")
    for variant, (ls, col, _) in VARIANT_STYLE.items():
        for k in range(1, 6):
            sel = [r for r in rows if r[0] == variant and r[1] == str(k)]
            axes[0].loglog([float(r[3]) for r in sel],
                           [float(r[4]) for r in sel], ls,
                           marker=MARKERS[k], ms=2.5, lw=0.7, color=col,
                           mfc="w" if variant != "monomial" else col,
                           label=f"$k={k}$" if variant == "monomial"
                           else None)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=7, frameon=False, ncol=5,
               loc="upper center", bbox_to_anchor=(0.5, 1.08))
    axes[0].set_xlabel("$h$")
    axes[0].set_ylabel("condition number")
    axes[0].set_xticks([0.05, 0.1, 0.2, 0.4])
    axes[0].set_xticklabels(["0.05", "0.1", "0.2", "0.4"])
    axes[0].xaxis.set_minor_formatter(NullFormatter())
    rows = table("cond_k.txt")
    for variant, (ls, col, label) in VARIANT_STYLE.items():
        sel = [r for r in rows if r[0] == variant]
        axes[1].semilogy([int(r[1]) for r in sel],
                         [float(r[2]) for r in sel], ls, marker="o",
                         ms=2.5, lw=0.8, color=col, label=label)
    axes[1].set_xlabel("$k$")
    axes[1].set_xticks([1, 2, 3, 4, 5])
    axes[1].legend(fontsize=7, frameon=False)
    for ax, tag in zip(axes, "ab", strict=True):
        ax.set_title(f"({tag})", fontsize=8, pad=3)
        ax.tick_params(labelsize=6)
        ax.grid(True, which="major", lw=0.3, color="0.85")
    fig.subplots_adjust(wspace=0.32)
    fig.savefig(FIGS / "conditioning.pdf", bbox_inches="tight",
                pad_inches=0.02)


def main():
    """Write the summary and the two figures."""
    FIGS.mkdir(exist_ok=True)
    text = summary()
    (OUT / "summary_stabilization.txt").write_text(text)
    figure_tau()
    figure_conditioning()


if __name__ == "__main__":
    main()
