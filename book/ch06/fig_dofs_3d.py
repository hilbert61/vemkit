"""Chapter 6, Figure 6.2: degrees of freedom on a polyhedron.

The pentagonal prism of ``_style.prism`` for (a) k = 1 and (b) k = 2:
vertex values (black dots), values at the interior Gauss-Lobatto node
of each edge (white dots, k = 2 only), one moment per face (squares,
k = 2 only) and one interior moment (diamond, k = 2 only). The script
also prints the number of degrees of freedom, which must be 10 and 33.

Output: book/ch06/figs/dofs-3d.pdf.
"""

from pathlib import Path

import numpy as np
from _style import TEXTWIDTH_IN, plt, prism
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

OUT = Path(__file__).parent / "figs" / "dofs-3d.pdf"


def face_centroid(p):
    """Centroid of a planar polygon in 3D (fan from the vertex mean)."""
    m = p.mean(axis=0)
    area, cen = 0.0, np.zeros(3)
    for i in range(len(p)):
        a = 0.5 * np.linalg.norm(np.cross(p[i] - m, p[(i + 1) % len(p)] - m))
        area += a
        cen += a * (m + p[i] + p[(i + 1) % len(p)]) / 3.0
    return cen / area


def edges(faces):
    """Return the sorted list of the edges (vertex pairs)."""
    return sorted({tuple(sorted((f[i], f[(i + 1) % len(f)])))
                   for f in faces for i in range(len(f))})


def draw(ax, verts, faces, k):
    """Draw the prism and the degrees of freedom of degree k."""
    poly = Poly3DCollection([verts[f] for f in faces], lw=0.6,
                            edgecolor="k")
    poly.set_facecolor((0.85, 0.85, 0.85, 0.18))
    ax.add_collection3d(poly)
    ax.scatter(*verts.T, color="k", s=10, depthshade=False)
    n = len(verts)
    if k == 2:
        mids = np.array([0.5 * (verts[a] + verts[b])
                         for a, b in edges(faces)])
        ax.scatter(*mids.T, facecolor="w", edgecolor="k", s=10,
                   linewidths=0.7, depthshade=False)
        cens = np.array([face_centroid(verts[f]) for f in faces])
        ax.scatter(*cens.T, marker="s", facecolor="w", edgecolor="k",
                   s=16, linewidths=0.7, depthshade=False)
        ax.scatter(*verts.mean(axis=0), marker="D", color="0.35", s=14,
                   depthshade=False)
        n += len(mids) + len(cens) + 1
    ax.set_xlim(-0.2, 1.3)
    ax.set_ylim(-0.05, 1.2)
    ax.set_zlim(0.0, 1.0)
    ax.set_box_aspect((1.5, 1.25, 1.0), zoom=1.3)
    ax.view_init(elev=24, azim=-62)
    ax.set_axis_off()
    return n


def main():
    """Draw the figure and write it to OUT."""
    verts, faces = prism()
    fig = plt.figure(figsize=(TEXTWIDTH_IN, 0.42 * TEXTWIDTH_IN))
    counts = []
    for i, k in enumerate((1, 2)):
        ax = fig.add_axes([0.5 * i, 0.08, 0.5, 0.92], projection="3d")
        counts.append(draw(ax, verts, faces, k))
        fig.text(0.25 + 0.5 * i, 0.0, f"({'ab'[i]}) $k={k}$",
                 ha="center", fontsize=8)
    assert counts == [10, 33], counts
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, pad_inches=0.02)
    print(f"degrees of freedom: {counts}; wrote {OUT}")


if __name__ == "__main__":
    main()
