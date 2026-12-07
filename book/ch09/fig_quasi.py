"""Chapter 9, Section 9.4: the quasi-interpolant on the sub-triangulation.

Writes ``figs/quasi-interpolant.pdf``: an element E of a centroidal
Voronoi mesh (30 seeds, generator seed 4, 30 Lloyd iterations) and its
neighbours, each split into the fan of triangles from the centre of its
largest ball (Proposition 8.7).  One fan triangle T of E with a side on
the boundary of E is shaded dark, and the union of the fan triangles
that share a point with T, where the Scott-Zhang interpolant of the
values on T takes its data, is shaded light.  The degrees of freedom of
the quasi-interpolant for k = 2 are marked on E: vertex and edge
midpoint values taken from the Scott-Zhang interpolant (dots), and the
moment taken from u (cross at the centroid).
"""

import sys
from pathlib import Path

import numpy as np
from _style import TEXTWIDTH_IN, plt
from matplotlib.patches import Polygon
from meshmanager.generators import voronoi_mesh

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "ch08"))
import geometry  # noqa: E402

FIGS = HERE / "figs"


def mesh_polygons():
    """Polygons of the mesh, as arrays of counterclockwise vertices."""
    m = voronoi_mesh(30, seed=4, lloyd=30)
    x = np.array([m.coords_V(i) for i in range(m.n_vertex())])
    polys = []
    for r in range(m.n_region()):
        p = x[m.get_regn_vrtx(r)]
        if geometry.area(p) < 0:
            p = p[::-1]
        polys.append(p)
    return polys


def centroid(p):
    """Area centroid of a counterclockwise polygon."""
    x, y = p[:, 0], p[:, 1]
    xn, yn = np.roll(x, -1), np.roll(y, -1)
    cr = x * yn - xn * y
    a = 0.5 * cr.sum()
    return np.array([((x + xn) * cr).sum(), ((y + yn) * cr).sum()]) / (6 * a)


def shares_point(a, b, tol=1e-12):
    """Check whether the polygons a and b have a common vertex."""
    d = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)
    return bool((d < tol).any())


def main():
    """Draw the figure."""
    polys = mesh_polygons()
    cent = np.array([p.mean(axis=0) for p in polys])
    e = int(np.argmin(np.linalg.norm(cent - 0.5, axis=1)))
    patch = [i for i, p in enumerate(polys) if shares_point(p, polys[e])]
    fans = {i: geometry.fan(polys[i], geometry.chebyshev_ball(polys[i])[0])
            for i in patch}
    tri = fans[e][0]
    omega = [t for i in patch for t in fans[i] if shares_point(t, tri)]

    fig, ax = plt.subplots(figsize=(0.55 * TEXTWIDTH_IN, 0.55 * TEXTWIDTH_IN))
    for t in omega:
        ax.add_patch(Polygon(t, facecolor="0.85", edgecolor="none"))
    ax.add_patch(Polygon(tri, facecolor="0.55", edgecolor="none"))
    for i in patch:
        for t in fans[i]:
            ax.add_patch(Polygon(t, fill=False, edgecolor="0.6", lw=0.4))
        ax.add_patch(Polygon(polys[i], fill=False, edgecolor="black",
                             lw=1.4 if i == e else 0.8))
    pe = polys[e]
    mids = 0.5 * (pe + np.roll(pe, -1, axis=0))
    ax.plot(pe[:, 0], pe[:, 1], "o", ms=3.5, color="black")
    ax.plot(mids[:, 0], mids[:, 1], "o", ms=3.5, mfc="white",
            mec="black", mew=0.8)
    ax.plot(*centroid(pe), "x", ms=6, color="black", mew=1.2)
    ax.annotate(r"$\mathrm{E}$", centroid(pe),
                xytext=(5, 5), textcoords="offset points")
    ax.annotate(r"$\mathrm{T}$", tri.mean(axis=0), xytext=(-4, -3),
                textcoords="offset points", fontsize=7)
    allp = np.vstack([polys[i] for i in patch])
    lo, hi = allp.min(axis=0), allp.max(axis=0)
    ax.set_xlim(lo[0] - 0.01, hi[0] + 0.01)
    ax.set_ylim(lo[1] - 0.01, hi[1] + 0.01)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout(pad=0.1)
    fig.savefig(FIGS / "quasi-interpolant.pdf")
    plt.close(fig)


if __name__ == "__main__":
    FIGS.mkdir(exist_ok=True)
    main()
