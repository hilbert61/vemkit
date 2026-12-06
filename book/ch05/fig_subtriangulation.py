"""Chapter 5, figure: sub-triangulations of a polygon.

(a) Convex pentagon of Figures 1.6 and 3.2 with the fan of triangles
from its centroid. (b) A cell of the 8 x 8 mesh of nonconvex octagons
with random perturbation (MeshManager flag 811, wx = wy = 0.1): the
cell is not star-shaped with respect to its centroid, and the fan
contains negatively oriented triangles (hatched). (c) Ear-clipping
triangulation of the same cell. The script selects the non-star-shaped
cell with the most negative sub-triangle.

Output: book/ch05/figs/subtriangulation.pdf.
"""

from pathlib import Path

import numpy as np
from _style import PENTAGON, TEXTWIDTH_IN, plt
from matplotlib.patches import Polygon
from meshmanager.build2d import build_mesh2d
from meshmanager.generators import builtin_mesh

from vemkit.quadrature import ear_clipping

OUT = Path(__file__).parent / "figs" / "subtriangulation.pdf"


def signed_area(a, b, c):
    """Signed area of the triangle abc."""
    return 0.5 * ((b[0] - a[0]) * (c[1] - a[1])
                  - (b[1] - a[1]) * (c[0] - a[0]))


def fan_areas(v, c):
    """Signed areas of the fan triangles (c, v_i, v_{i+1})."""
    n = len(v)
    return np.array([signed_area(c, v[i], v[(i + 1) % n])
                     for i in range(n)])


def draw_cell(ax, v):
    """Outline and vertices of a cell."""
    ax.add_patch(Polygon(v, closed=True, fill=False, lw=1.0,
                         ec="k"))
    ax.plot(v[:, 0], v[:, 1], "ko", ms=2.5)
    ax.set_aspect("equal")
    ax.axis("off")


def draw_fan(ax, v, c):
    """Fan from c, hatching the negatively oriented triangles."""
    n = len(v)
    for i, a in enumerate(fan_areas(v, c)):
        tri = np.array([c, v[i], v[(i + 1) % n]])
        if a > 0:
            ax.add_patch(Polygon(tri, closed=True, fc="0.88", ec="0.4",
                                 lw=0.5))
        else:
            ax.add_patch(Polygon(tri, closed=True, fc="none",
                                 ec="0.2", lw=0.5, hatch="//////"))
    ax.plot(*c, marker="x", color="k", ms=5, mew=1.0)


def main():
    """Build the figure."""
    fig, axes = plt.subplots(1, 3, figsize=(TEXTWIDTH_IN,
                                            0.36 * TEXTWIDTH_IN))
    pent = build_mesh2d(np.array(PENTAGON), [[0, 1, 2, 3, 4]])
    v = pent.coords[pent.get_regn_vrtx(0)]
    draw_fan(axes[0], v, np.asarray(pent.coords_R(0)))
    draw_cell(axes[0], v)
    axes[0].set_title("(a)", fontsize=8)

    mesh = builtin_mesh(811, 8, wx=0.1, wy=0.1)
    best, worst = None, 0.0
    for r in range(mesh.n_region()):
        w = mesh.coords[mesh.get_regn_vrtx(r)]
        a = fan_areas(w, np.asarray(mesh.coords_R(r)))
        if a.min() < worst:
            best, worst = r, a.min()
    w = mesh.coords[mesh.get_regn_vrtx(best)]
    c = np.asarray(mesh.coords_R(best))
    draw_fan(axes[1], w, c)
    draw_cell(axes[1], w)
    axes[1].set_title("(b)", fontsize=8)
    for t in ear_clipping(w):
        axes[2].add_patch(Polygon(w[t], closed=True, fc="0.88",
                                  ec="0.4", lw=0.5))
    draw_cell(axes[2], w)
    axes[2].set_title("(c)", fontsize=8)
    for ax in axes[1:]:
        ax.set_xlim(w[:, 0].min() - 0.01, w[:, 0].max() + 0.01)
        ax.set_ylim(w[:, 1].min() - 0.01, w[:, 1].max() + 0.01)
    n_bad = sum(fan_areas(mesh.coords[mesh.get_regn_vrtx(r)],
                          np.asarray(mesh.coords_R(r))).min() <= 0
                for r in range(mesh.n_region()))
    print(f"cell {best}: {len(w)} vertices; {n_bad} of "
          f"{mesh.n_region()} cells are not star-shaped from the centroid")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
