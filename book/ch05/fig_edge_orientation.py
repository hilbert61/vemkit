"""Chapter 5, figure: orientation of a shared edge for k = 3.

Two elements share the vertical edge from (0, 0) to (0, 1). The global
orientation of the edge goes upwards. The pentagon on the left runs
along the edge upwards (same orientation), the quadrilateral on the
right runs downwards (opposite orientation), so the two elements list
the two interior Gauss-Lobatto nodes of the edge in opposite orders.
Local indices are zero-based, as in the companion code. The script
checks with ``vemkit.dofs.GlobalDofs`` that the two local indices of
each node are mapped to the same global index.

Output: book/ch05/figs/edge-orientation.pdf.
"""

from pathlib import Path

import numpy as np
from _style import TEXTWIDTH_IN, plt
from matplotlib.patches import FancyArrowPatch, Polygon
from meshmanager.build2d import build_mesh2d

from vemkit.dofs import GlobalDofs, LocalDofs

OUT = Path(__file__).parent / "figs" / "edge-orientation.pdf"
K = 3

COORDS = np.array([(0.0, 0.0), (0.0, 1.0),                     # 0, 1
                   (-0.9, 0.1), (-0.5, 1.3), (-1.1, 0.8),       # 2-4
                   (1.0, 0.1), (1.05, 1.1)])                    # 5, 6
LEFT = [2, 0, 1, 3, 4]      # counterclockwise; local edge 1 goes up
RIGHT = [0, 5, 6, 1]        # counterclockwise; local edge 3 goes down


def check_numbering(mesh):
    """Return the local indices of the shared nodes, after checking."""
    g = GlobalDofs(mesh, K)
    out = []
    for r, edge in ((0, 1), (1, 3)):
        loc = LocalDofs(mesh, r, K)
        nodes = loc.edge_node_dofs(edge)
        out.append((nodes, g.local_to_global(r)[nodes]))
    (nl, gl), (nr, gr) = out
    assert np.array_equal(gl, gr[::-1]), (gl, gr)
    return nl, nr


def main():
    """Draw the figure and write it to OUT."""
    mesh = build_mesh2d(COORDS, [LEFT, RIGHT])
    nl, nr = check_numbering(mesh)
    t = (1.0 - 1.0 / np.sqrt(5.0)) / 2.0          # Gauss-Lobatto, k = 3
    lower, upper = np.array([0.0, t]), np.array([0.0, 1.0 - t])

    fig, ax = plt.subplots(figsize=(0.62 * TEXTWIDTH_IN,
                                    0.42 * TEXTWIDTH_IN))
    for cell, fc in ((LEFT, "0.93"), (RIGHT, "0.86")):
        ax.add_patch(Polygon(COORDS[cell], closed=True, fc=fc, ec="k",
                             lw=0.9))
    ax.plot(COORDS[:, 0], COORDS[:, 1], "ko", ms=3)
    ax.plot([0, 0], [t, 1 - t], "o", mfc="w", mec="k", ms=4, mew=0.8)

    # local indices of the edge nodes in each element
    for (p, il, ir) in ((lower, nl[0], nr[1]), (upper, nl[1], nr[0])):
        ax.text(p[0] - 0.07, p[1], str(il), ha="right", va="center")
        ax.text(p[0] + 0.07, p[1], str(ir), ha="left", va="center")
    # traversal of the shared edge by each element
    for x, (y0, y1) in ((-0.32, (0.25, 0.75)), (0.32, (0.75, 0.25))):
        ax.add_patch(FancyArrowPatch((x, y0), (x, y1),
                                     arrowstyle="-|>", mutation_scale=7,
                                     lw=0.7, color="0.35"))
    # global orientation of the shared edge
    ax.add_patch(FancyArrowPatch((0.0, -0.12), (0.0, 1.12),
                                 arrowstyle="-|>", mutation_scale=9,
                                 lw=1.0, color="k", zorder=0))
    ax.text(0.04, 1.14, "global orientation", ha="left", va="bottom")

    # moments (k = 3: one per element), placed near the centroids
    for cell, idx in ((LEFT, 3 * len(LEFT)), (RIGHT, 3 * len(RIGHT))):
        c = COORDS[cell].mean(axis=0)
        ax.plot(*c, "s", mfc="w", mec="k", ms=9, mew=0.8)
        ax.text(*c, str(idx), ha="center", va="center", fontsize=6)

    ax.set_aspect("equal")
    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-0.2, 1.4)
    ax.axis("off")
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight", pad_inches=0.02)
    print(f"left nodes {nl}, right nodes {nr}; wrote {OUT}")


if __name__ == "__main__":
    main()
