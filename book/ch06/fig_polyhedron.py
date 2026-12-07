"""Chapter 6, Figure 6.1: a polyhedron and one of its faces.

(a) The pentagonal prism of ``_style.prism`` with its top face
highlighted, and the local frame of that face: centroid, two
orthonormal tangent vectors and the outward unit normal.
(b) The top face in its own coordinates, with the degrees of freedom of
its two-dimensional space for k = 2: vertex values (black dots), edge
midpoints (white dots) and one moment (square).

Output: book/ch06/figs/polyhedron-face.pdf.
"""

from pathlib import Path

import numpy as np
from _style import TEXTWIDTH_IN, plt, prism
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

OUT = Path(__file__).parent / "figs" / "polyhedron-face.pdf"
TOP = 1                                      # index of the top face


def area_centroid(p):
    """Area and centroid of a planar polygon given by 2D coordinates."""
    x, y = p[:, 0], p[:, 1]
    xn, yn = np.roll(x, -1), np.roll(y, -1)
    cr = x * yn - xn * y
    a = cr.sum() / 2.0
    return a, np.array([((x + xn) * cr).sum(), ((y + yn) * cr).sum()]) / (
        6.0 * a)


def panel_3d(ax, verts, faces):
    """Draw the prism with the top face highlighted and its frame."""
    for i, f in enumerate(faces):
        poly = Poly3DCollection([verts[f]], lw=0.7, edgecolor="k")
        poly.set_facecolor((0.55, 0.55, 0.55, 0.55) if i == TOP
                           else (0.9, 0.9, 0.9, 0.25))
        ax.add_collection3d(poly)
    ax.scatter(*verts.T, color="k", s=4, depthshade=False)
    p = verts[faces[TOP]]
    _, c2 = area_centroid(p[:, :2])
    c = np.array([c2[0], c2[1], p[0, 2]])
    t1 = (p[1] - p[0]) / np.linalg.norm(p[1] - p[0])
    n = np.array([0.0, 0.0, 1.0])
    t2 = np.cross(n, t1)
    for v, lab, off in ((t1, r"$\boldsymbol{\tau}_1$", (0.08, -0.1, 0)),
                        (t2, r"$\boldsymbol{\tau}_2$", (-0.2, 0.05, 0.04)),
                        (n, r"$\mathbf{n}_{\mathrm{f}}$", (0.06, 0, -0.05))):
        ax.quiver(*c, *(0.6 * v), color="k", lw=0.9,
                  arrow_length_ratio=0.2)
        ax.text(*(c + 0.6 * v + np.array(off)), lab, fontsize=8)
    ax.scatter(*c, color="k", s=6, depthshade=False)
    ax.text(*(c + np.array([-0.25, -0.05, 0.03])),
            r"$\mathbf{x}_{\mathrm{f}}$", fontsize=8)
    ax.set_xlim(-0.2, 1.3)
    ax.set_ylim(-0.05, 1.2)
    ax.set_zlim(0.0, 1.6)
    ax.set_box_aspect((1.5, 1.25, 1.6), zoom=1.2)
    ax.view_init(elev=24, azim=-62)
    ax.set_axis_off()


def panel_face(ax, p):
    """Draw the top face in its own coordinates with the k = 2 dofs."""
    q = np.vstack([p, p[:1]])
    ax.fill(p[:, 0], p[:, 1], color="0.8", lw=0)
    ax.plot(q[:, 0], q[:, 1], "k-", lw=0.8)
    ax.plot(p[:, 0], p[:, 1], "ko", ms=3.5)
    mid = 0.5 * (q[:-1] + q[1:])
    ax.plot(mid[:, 0], mid[:, 1], "o", mfc="w", mec="k", ms=3.5, mew=0.8)
    _, c = area_centroid(p)
    ax.plot(*c, "s", mfc="w", mec="k", ms=5, mew=0.8)
    ax.set_xlabel(r"$\xi_1$", labelpad=1)
    ax.set_ylabel(r"$\xi_2$", labelpad=1)
    ax.set_aspect("equal")
    ax.tick_params(labelsize=6)


def main():
    """Draw the figure and write it to OUT."""
    verts, faces = prism()
    fig = plt.figure(figsize=(TEXTWIDTH_IN, 0.45 * TEXTWIDTH_IN))
    ax3 = fig.add_axes([0.0, 0.08, 0.55, 0.92], projection="3d")
    panel_3d(ax3, verts, faces)
    ax2 = fig.add_axes([0.66, 0.2, 0.33, 0.72])
    fig.text(0.27, 0.0, "(a)", ha="center", fontsize=8)
    fig.text(0.825, 0.0, "(b)", ha="center", fontsize=8)
    # coordinates of the top face in its frame (centroid at the origin)
    p = verts[faces[TOP]]
    _, c2 = area_centroid(p[:, :2])
    t1 = (p[1] - p[0])[:2] / np.linalg.norm(p[1] - p[0])
    t2 = np.array([-t1[1], t1[0]])
    loc = np.column_stack([(p[:, :2] - c2) @ t1, (p[:, :2] - c2) @ t2])
    panel_face(ax2, loc)
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, pad_inches=0.02)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
