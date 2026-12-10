"""Figure 21.2 and ``output/summary.txt`` (book, Section 21.4).

Usage (from ``book/ch21``, after ``run_hyperelastic.py``)::

    python fig_hyperelastic.py

Panel (a): vertical tip displacement of Cook's membrane against the
number of unknowns for nu = 0.4999; panel (b): the same for nu = 0.3.
Solid lines: Voronoi meshes; dashed lines: quadrilaterals. Horizontal
line: reference (Voronoi, n = 64, stabilization ``shear``).
"""

import csv
from pathlib import Path

import _style
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
OUT = HERE / "output"
FIGS = HERE / "figs"
STABS = {"initial": ("S1, $\\alpha=2\\mu+\\lambda$", "C3", "s"),
         "shear": ("S2, $\\alpha=\\mu$", "C0", "o"),
         "trace": ("S3, $\\alpha=\\mathrm{tr}\\,\\mathbb{A}/4$", "C2", "^")}
FAMILIES = {"voronoi": "-", "quads": "--"}


def read_rows():
    """Return the rows of ``cook.csv``."""
    with open(OUT / "cook.csv") as fh:
        lines = [ln for ln in fh if not ln.startswith("#")]
    return list(csv.DictReader(lines))


def read_reference():
    """Return ``{nu: (tip_y, n_dofs)}``."""
    ref = {}
    for ln in (OUT / "cook_reference.txt").read_text().splitlines():
        if ln.startswith("#") or ln.startswith("nu"):
            continue
        f = ln.split()
        ref[float(f[0])] = (float(f[4]), int(f[2]))
    return ref


def main() -> None:
    """Draw the figure and write the summary."""
    rows = read_rows()
    ref = read_reference()
    fig, axes = plt.subplots(1, 2, figsize=(_style.TEXTWIDTH_IN, 2.5))
    for ax, nu, tag in zip(axes, (0.4999, 0.3), "ab", strict=True):
        for stab, (label, color, marker) in STABS.items():
            for fam, ls in FAMILIES.items():
                sel = [r for r in rows if r["family"] == fam
                       and r["stab"] == stab and float(r["nu"]) == nu]
                ax.plot([int(r["n_dofs"]) for r in sel],
                        [float(r["tip_y"]) for r in sel], ls=ls,
                        color=color, marker=marker, ms=3, lw=0.9,
                        label=label if fam == "voronoi" else None)
        ax.axhline(ref[nu][0], color="k", lw=0.6, ls=":")
        ax.set_xscale("log")
        ax.set_xlabel("number of unknowns")
        ax.set_title(f"({tag}) $\\nu={nu}$", fontsize=8)
        ax.grid(True, which="major", lw=0.3, alpha=0.5)
    axes[0].set_ylabel("vertical tip displacement")
    axes[0].set_ylim(0.0, 8.0)
    axes[1].set_ylim(5.0, 10.0)
    axes[1].legend(loc="lower right", fontsize=6.5, frameon=False)
    fig.tight_layout()
    FIGS.mkdir(exist_ok=True)
    fig.savefig(FIGS / "hyperelastic.pdf")

    lines = ["Cook's membrane, neo-Hookean, mu = 80 (run_hyperelastic.py)",
             "reference (voronoi n = 64, shear): "
             + ", ".join(f"nu = {nu}: tip_y = {v[0]!r} ({v[1]} dofs)"
                         for nu, v in ref.items()),
             "", "family nu stab n n_dofs tip_y tip_y-ref newton_max "
             "halvings"]
    for r in rows:
        nu = float(r["nu"])
        d = float(r["tip_y"]) - ref[nu][0]
        lines.append(f"{r['family']} {nu} {r['stab']} {r['n']} "
                     f"{r['n_dofs']} {float(r['tip_y']):.6f} {d:+.4e} "
                     f"{r['newton_max']} {r['halvings']}")
    (OUT / "summary.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
