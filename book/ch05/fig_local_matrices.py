"""Chapter 5, figure: structure of the local matrices on a pentagon.

Convex pentagon of Figures 1.6 and 3.2, degree k = 3: 18 degrees of
freedom (5 vertex values, 10 edge nodes, 3 moments) and 10 scaled
monomials. The figure shows the nonzero pattern and the magnitude
(log10 of the absolute value) of D (18 x 10), B (10 x 18) and of the
local stiffness matrix A^E (18 x 18), with lines separating the groups of
degrees of freedom and the degrees of the monomials.

Output: book/ch05/figs/local-matrices.pdf.
"""

from pathlib import Path

import numpy as np
from _style import PENTAGON, TEXTWIDTH_IN, plt
from meshmanager.build2d import build_mesh2d

from vemkit.local2d import LocalElement

OUT = Path(__file__).parent / "figs" / "local-matrices.pdf"


def show(ax, a, title, row_cuts, col_cuts):
    """Draw log10 |a| with the zero entries left white."""
    mag = np.full(a.shape, np.nan)
    nz = np.abs(a) > 1e-13 * np.abs(a).max()
    mag[nz] = np.log10(np.abs(a[nz]))
    im = ax.imshow(mag, cmap="viridis", vmin=-3, vmax=2,
                   interpolation="nearest")
    for c in row_cuts:
        ax.axhline(c - 0.5, color="k", lw=0.6)
    for c in col_cuts:
        ax.axvline(c - 0.5, color="k", lw=0.6)
    ax.set_title(title, fontsize=8)
    ax.set_xticks([])
    ax.set_yticks([])
    return im


def main():
    """Build the figure."""
    mesh = build_mesh2d(np.array(PENTAGON), [[0, 1, 2, 3, 4]])
    el = LocalElement(mesh, 0, 3)
    nv, nn = el.dofs.n_vertex, el.dofs.n_nodes
    deg = [1, 3, 6]                       # n_poly(0), n_poly(1), n_poly(2)
    dof_cuts = [nv, nn]
    fig, axes = plt.subplots(
        1, 3, figsize=(TEXTWIDTH_IN, 0.42 * TEXTWIDTH_IN),
        gridspec_kw={"width_ratios": [10, 18, 18]})
    show(axes[0], el.D, r"$\mathsf{D}$", dof_cuts, deg)
    show(axes[1], el.B, r"$\mathsf{B}$", deg, dof_cuts)
    im = show(axes[2], el.stiffness(), r"$\mathsf{A}^{\mathrm{E}}$", dof_cuts,
              dof_cuts)
    cb = fig.colorbar(im, ax=axes, shrink=0.8, pad=0.02)
    cb.set_label(r"$\log_{10}|\cdot|$")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
