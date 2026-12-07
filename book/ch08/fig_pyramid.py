"""Chapter 8, Section 8.8: sub-tetrahedralization of a polyhedron.

Writes ``figs/pyramid-tetrahedra.pdf``: a pentagonal prism with the
centre x_B of its inscribed ball, the pyramid conv({x_B} U F) over the
top face F, the fan of F from the centre x_F of its inscribed disc, and
one tetrahedron conv({x_B, x_F} U e) shaded.

The prism has a regular pentagon of circumradius 1 as cross-section and
height 1.2; the ball is centred on the axis at mid-height, and the disc
of the top face is centred on the axis.
"""

from pathlib import Path

import numpy as np
from _style import TEXTWIDTH_IN, plt
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

HERE = Path(__file__).parent
FIGS = HERE / "figs"

N, HEIGHT = 5, 1.2
ANG = 2 * np.pi * np.arange(N) / N + np.pi / 2
BOTTOM = np.column_stack([np.cos(ANG), np.sin(ANG), np.zeros(N)])
TOP = BOTTOM + np.array([0.0, 0.0, HEIGHT])
X_B = np.array([0.0, 0.0, HEIGHT / 2])
X_F = np.array([0.0, 0.0, HEIGHT])
SHADED = 3                              # edge (TOP[3], TOP[4])


def segments():
    """Edges of the prism."""
    segs = []
    for i in range(N):
        j = (i + 1) % N
        segs += [(BOTTOM[i], BOTTOM[j]), (TOP[i], TOP[j]),
                 (BOTTOM[i], TOP[i])]
    return segs


def main():
    """Draw the figure."""
    fig = plt.figure(figsize=(0.5 * TEXTWIDTH_IN, 0.5 * TEXTWIDTH_IN))
    ax = fig.add_subplot(projection="3d")
    ax.add_collection3d(Line3DCollection(segments(), colors="black",
                                         linewidths=0.8))
    ax.add_collection3d(Poly3DCollection([TOP], facecolors="0.92",
                                         edgecolors="none", alpha=0.6))
    fan = [(X_F, TOP[i]) for i in range(N)]
    ax.add_collection3d(Line3DCollection(fan, colors="0.45",
                                         linewidths=0.6))
    apex = [(X_B, TOP[i]) for i in range(N)] + [(X_B, X_F)]
    ax.add_collection3d(Line3DCollection(apex, colors="0.45",
                                         linewidths=0.6, linestyles="--"))
    a, b = TOP[SHADED], TOP[(SHADED + 1) % N]
    tet = [[X_B, a, b], [X_B, a, X_F], [X_B, b, X_F], [a, b, X_F]]
    ax.add_collection3d(Poly3DCollection(tet, facecolors="0.6",
                                         edgecolors="0.3", linewidths=0.6,
                                         alpha=0.55))
    labels = ((X_B, r"$\mathbf{x}_B$", (0.08, 0.0, -0.1)),
              (X_F, r"$\mathbf{x}_{\mathrm{f}}$", (-0.25, 0.1, 0.12)),
              (0.5 * (a + b), r"$\mathrm{e}$", (0.08, -0.12, 0.02)))
    for p, lab, off in labels:
        ax.scatter(*p, color="black", s=6, depthshade=False)
        ax.text(*(p + np.array(off)), lab)
    ax.text(*(TOP[1] + np.array([0.1, 0.05, 0.12])), r"$\mathrm{f}$")
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_zlim(-0.2, 1.4)
    ax.set_box_aspect((1, 1, 0.8))
    ax.view_init(elev=30, azim=-62)
    ax.set_axis_off()
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    fig.savefig(FIGS / "pyramid-tetrahedra.pdf")
    plt.close(fig)


if __name__ == "__main__":
    FIGS.mkdir(exist_ok=True)
    main()
