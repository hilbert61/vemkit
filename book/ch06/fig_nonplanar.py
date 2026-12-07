"""Chapter 6, Figure 6.3: a non-planar quadrilateral face.

The four vertices (0,0,0), (1,0,0), (1,1,0.6), (0,1,0) do not lie on a
plane. (a) Split along a diagonal into two planar triangles, without new
vertices. (b) Fan of four planar triangles from an added vertex at the
average of the four vertices. Both splittings must be shared by the two
elements that meet at the face.

Output: book/ch06/figs/nonplanar-face.pdf.
"""

from pathlib import Path

import numpy as np
from _style import TEXTWIDTH_IN, plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

OUT = Path(__file__).parent / "figs" / "nonplanar-face.pdf"
QUAD = np.array([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.6),
                 (0.0, 1.0, 0.0)])
SHADES = ("0.88", "0.70", "0.80", "0.62")


def bilinear(ax):
    """Draw the bilinear surface through the four vertices, faintly."""
    s, t = np.meshgrid(np.linspace(0, 1, 9), np.linspace(0, 1, 9))
    p = ((1 - s) * (1 - t))[..., None] * QUAD[0] \
        + (s * (1 - t))[..., None] * QUAD[1] \
        + (s * t)[..., None] * QUAD[2] + ((1 - s) * t)[..., None] * QUAD[3]
    ax.plot_wireframe(p[..., 0], p[..., 1], p[..., 2], color="0.75",
                      lw=0.3)


def draw(ax, triangles, extra=None):
    """Draw planar triangles, the quadrilateral and its vertices."""
    bilinear(ax)
    for tri, c in zip(triangles, SHADES, strict=False):
        poly = Poly3DCollection([tri], lw=0.8, edgecolor="k")
        poly.set_facecolor(c)
        poly.set_alpha(0.75)
        ax.add_collection3d(poly)
    ax.scatter(*QUAD.T, color="k", s=10, depthshade=False)
    if extra is not None:
        ax.scatter(*extra, facecolor="w", edgecolor="k", s=22, zorder=10,
                   linewidths=0.8, depthshade=False)
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.set_zlim(0, 0.65)
    ax.set_box_aspect((1, 1, 0.65), zoom=1.05)
    ax.view_init(elev=25, azim=-120)
    ax.set_axis_off()


def main():
    """Draw the figure and write it to OUT."""
    fig = plt.figure(figsize=(TEXTWIDTH_IN, 0.36 * TEXTWIDTH_IN))
    ax = fig.add_axes([0.0, 0.08, 0.5, 0.92], projection="3d")
    draw(ax, [QUAD[[0, 1, 2]], QUAD[[0, 2, 3]]])
    c = QUAD.mean(axis=0)
    ax = fig.add_axes([0.5, 0.08, 0.5, 0.92], projection="3d")
    draw(ax, [np.array([QUAD[i], QUAD[(i + 1) % 4], c]) for i in range(4)],
         extra=c)
    fig.text(0.25, 0.0, "(a)", ha="center", fontsize=8)
    fig.text(0.75, 0.0, "(b)", ha="center", fontsize=8)
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, pad_inches=0.02)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
