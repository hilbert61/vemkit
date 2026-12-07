"""Chapter 9, Section 9.1: regularity of virtual functions.

The function v with -Laplace(v) = 1 in E and v = 0 on the boundary
belongs to the local virtual element space of degree two.  It is
approximated by linear finite elements on a fan triangulation refined
uniformly NREF times (module fem_local), on the convex pentagon and on
the nonconvex hexagon of Figure 3.2.

Writes

- ``figs/corner-regularity.pdf``: |grad v_h| on the two elements at
  level DRAW_LEVEL, on a common colour scale clipped at CLIP, and the
  maximum of |grad v_h| against the refinement level;
- ``output/regularity.txt``: interior angles, the exponent
  1 - pi/omega of the reflex vertex of the hexagon, and, for each
  refinement level, the number of triangles, the maximum of |grad v_h|
  and log2 of its ratio to the previous level.

On the hexagon the maximum grows by the factor 2^(1 - pi/omega) at each
refinement, because |grad v| behaves like r^(pi/omega - 1) near the
reflex vertex; on the pentagon it converges.
"""

import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from _style import TEXTWIDTH_IN, plt
from fem_local import fan, gradients, refine

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "ch08"))
import geometry  # noqa: E402

OUT = HERE / "output"
FIGS = HERE / "figs"

PENTAGON = np.array([(0.0, 0.0), (1.0, 0.0), (1.25, 0.72),
                     (0.55, 1.15), (-0.15, 0.68)])
HEXAGON = np.array([(0.0, 0.0), (1.3, 0.0), (1.3, 1.0),
                    (0.9, 1.0), (0.65, 0.55), (0.0, 1.0)])
CASES = {"pentagon": (PENTAGON, PENTAGON.mean(axis=0)),
         "hexagon": (HEXAGON, np.array([0.65, 0.3]))}
LEVELS = range(4, 9)
DRAW_LEVEL = 7
CLIP = 0.6                              # upper end of the colour scale


def boundary_nodes(poly, pts):
    """Mask of the nodes that lie on the boundary of poly."""
    on = np.zeros(len(pts), dtype=bool)
    n = len(poly)
    for i in range(n):
        p, q = poly[i], poly[(i + 1) % n]
        e = q - p
        t = ((pts - p) @ e) / (e @ e)
        dist = np.abs((pts[:, 0] - p[0]) * e[1] - (pts[:, 1] - p[1]) * e[0])
        on |= (dist < 1e-10 * np.linalg.norm(e)) & (t > -1e-12) \
            & (t < 1 + 1e-12)
    return on


def solve_bubble(poly, x0, nref):
    """P1 solution of -Laplace(v) = 1 in poly, v = 0 on the boundary."""
    pts, tris = fan(poly, x0)
    for _ in range(nref):
        pts, tris = refine(pts, tris)
    p = pts[tris]
    d = np.stack([p[:, 2] - p[:, 1], p[:, 0] - p[:, 2],
                  p[:, 1] - p[:, 0]], axis=1)
    area = 0.5 * (d[:, 0, 0] * d[:, 1, 1] - d[:, 0, 1] * d[:, 1, 0])
    stiff = np.einsum("tik,tjk->tij", d, d) / (4 * area[:, None, None])
    rows = np.repeat(tris, 3, axis=1).ravel()
    cols = np.tile(tris, (1, 3)).ravel()
    a = sp.csr_matrix((stiff.ravel(), (rows, cols)), shape=(len(pts),) * 2)
    load = np.zeros(len(pts))
    np.add.at(load, tris.ravel(), np.repeat(area / 3, 3))
    free = ~boundary_nodes(poly, pts)
    u = np.zeros(len(pts))
    u[free] = spla.spsolve(a[free][:, free].tocsc(), load[free])
    return pts, tris, u


def main():
    """Run the refinement study and draw the figure."""
    omega = geometry.interior_angles(HEXAGON).max()
    expo = 1.0 - np.pi / omega
    lines = ["Function -Laplace(v) = 1, v = 0 on the boundary; P1 on a "
             "refined fan triangulation",
             f"hexagon: largest interior angle {np.degrees(omega):.4f} deg, "
             f"1 - pi/omega = {expo:.4f}", ""]
    maxima, drawn = {}, {}
    for name, (poly, x0) in CASES.items():
        lines.append(f"{name}: level, triangles, max|grad v_h|, "
                     "log2(ratio)")
        prev = None
        maxima[name] = []
        for lev in LEVELS:
            pts, tris, u = solve_bubble(poly, x0, lev)
            grad, _ = gradients(pts, tris, u)
            norm = np.linalg.norm(grad, axis=1)
            m = norm.max()
            maxima[name].append(m)
            rate = "" if prev is None else f"{np.log2(m / prev):9.4f}"
            lines.append(f"  {lev:2d} {len(tris):8d} {m:10.5f} {rate}")
            prev = m
            if lev == DRAW_LEVEL:
                drawn[name] = (pts, tris, norm)
        lines.append("")
    (OUT / "regularity.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    fig = plt.figure(figsize=(TEXTWIDTH_IN, 0.36 * TEXTWIDTH_IN))
    axes = [fig.add_axes([0.0, 0.10, 0.27, 0.82]),
            fig.add_axes([0.28, 0.10, 0.27, 0.82]),
            fig.add_axes([0.76, 0.24, 0.23, 0.66])]
    cax = fig.add_axes([0.575, 0.18, 0.015, 0.66])
    for ax, (name, (poly, _)) in zip(axes[:2], CASES.items(), strict=True):
        pts, tris, norm = drawn[name]
        tpc = ax.tripcolor(pts[:, 0], pts[:, 1], tris, facecolors=norm,
                           cmap="viridis", vmin=0.0, vmax=CLIP,
                           shading="flat", rasterized=True)
        closed = np.vstack([poly, poly[:1]])
        ax.plot(closed[:, 0], closed[:, 1], color="black", lw=0.8)
        ax.set_xlim(poly[:, 0].min() - 0.05, poly[:, 0].max() + 0.05)
        ax.set_ylim(poly[:, 1].min() - 0.05, poly[:, 1].max() + 0.05)
        ax.set_aspect("equal")
        ax.axis("off")
    cb = fig.colorbar(tpc, cax=cax, extend="max")
    cb.ax.tick_params(labelsize=6, width=0.5, length=2)
    cb.outline.set_linewidth(0.5)
    ax = axes[2]
    lev = np.array(list(LEVELS))
    for name, mk in (("pentagon", "o"), ("hexagon", "s")):
        ax.semilogy(lev, maxima[name], marker=mk, ms=3, lw=0.8,
                    color="black", label=name)
    ref = maxima["hexagon"][-1] * 2.0 ** (expo * (lev - lev[-1]))
    ax.semilogy(lev, ref, ls="--", lw=0.6, color="0.4",
                label=r"slope $1-\pi/\omega$")
    ax.set_xlabel(r"refinement level $\ell$", fontsize=7)
    ax.set_ylabel(r"$\max|\nabla v_h|$", fontsize=7)
    ax.set_yticks([0.4, 1.0, 2.0, 3.0])
    ax.set_yticklabels(["0.4", "1", "2", "3"])
    ax.minorticks_off()
    ax.legend(fontsize=6, frameon=False, loc="center",
              bbox_to_anchor=(0.5, 0.42))
    ax.tick_params(labelsize=6)
    fig.savefig(FIGS / "corner-regularity.pdf")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    FIGS.mkdir(exist_ok=True)
    main()
