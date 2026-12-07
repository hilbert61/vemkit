"""Chapter 8, Sections 8.1-8.2: geometric figures and their numbers.

Writes

- ``figs/assumption-examples.pdf``: four elements, one per panel:
  (a) a nonconvex element that is star-shaped, with its kernel
  (shaded) and the largest ball in the kernel (dashed);
  (b) a U-shaped element, which is not star-shaped (empty kernel),
  with a triangulation into ten right isosceles triangles;
  (c) a square with a cut corner, whose short edge has length
  eps * sqrt(2) with eps = 0.06;
  (d) a regular polygon with 24 edges;
- ``figs/fan-triangulation.pdf``: the fan sub-triangulation of
  element (a) from the centre of its largest ball, with the ball
  (dashed), one triangle shaded with its inscribed circle, and the
  distance from the centre to the line of its edge;
- ``output/geometry.txt``: for each element, the diameter h_E, the
  ratio rho_E / h_E of the radius of the largest ball in the kernel to
  the diameter, the kernel area ratio q_1, the ratio of the shortest
  edge to h_E, the number of edges, the perimeter over h_E and the
  smallest interior angle; for the fan of element (a), the smallest
  ratios r_T / h_E and h_T / h_E over the triangles and the bounds
  rho^2 / 3 and rho of Proposition 8.8, with rho the largest constant
  for which (M1) and (M2) hold on element (a).

All numbers are computed from unrounded values.
"""

from pathlib import Path

import geometry as g
import numpy as np
from _style import TEXTWIDTH_IN, plt
from matplotlib.patches import Circle, Polygon
from meshmanager.quality import kernel_polygon

HERE = Path(__file__).parent
OUT = HERE / "output"
FIGS = HERE / "figs"

STAR = np.array([(0.0, 0.0), (1.0, 0.1), (1.25, 0.7), (0.8, 0.62),
                 (0.95, 1.15), (0.25, 1.05), (-0.1, 0.55)])
U_SHAPE = np.array([(0, 0), (1, 0), (2, 0), (3, 0), (3, 1), (3, 2),
                    (2, 2), (2, 1), (1, 1), (1, 2), (0, 2), (0, 1)],
                   dtype=float)
EPS = 0.06
CUT_SQUARE = np.array([(EPS, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0),
                       (0.0, EPS)])
N_REGULAR = 24
REGULAR = np.array([(np.cos(2 * np.pi * i / N_REGULAR),
                     np.sin(2 * np.pi * i / N_REGULAR))
                    for i in range(N_REGULAR)])

ELEMENTS = {"(a) star-shaped": STAR, "(b) U-shaped": U_SHAPE,
            "(c) cut square": CUT_SQUARE, "(d) 24-gon": REGULAR}


def u_triangulation():
    """Ten triangles: two per unit square of the U-shaped element."""
    squares = [(0, 0), (1, 0), (2, 0), (0, 1), (2, 1)]
    tris = []
    for x, y in squares:
        tris.append(np.array([(x, y), (x + 1, y), (x + 1, y + 1)], float))
        tris.append(np.array([(x, y), (x + 1, y + 1), (x, y + 1)], float))
    return tris


def describe(points):
    """Numbers of Section 8.2 for one element."""
    h = g.diameter(points)
    _, r = g.chebyshev_ball(points)
    ker = kernel_polygon(points)
    q1 = g.area(ker) / g.area(points) if len(ker) else 0.0
    lengths = g.edge_lengths(points)
    return {"h": h, "rho_ball": max(r, 0.0) / h, "q1": q1,
            "min_edge": lengths.min() / h, "n_edges": len(points),
            "perimeter": g.perimeter(points) / h,
            "min_angle_deg": np.degrees(g.interior_angles(points).min())}


def draw_polygon(ax, points, **kw):
    """Add a closed polygon patch."""
    ax.add_patch(Polygon(points, closed=True, **kw))


def finish(ax, points, title):
    """Set limits, aspect ratio and title of one panel."""
    pts = np.asarray(points)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    pad = 0.06 * (hi - lo).max()
    ax.set_xlim(lo[0] - pad, hi[0] + pad)
    ax.set_ylim(lo[1] - pad, hi[1] + pad)
    ax.set_aspect("equal", adjustable="datalim")
    ax.axis("off")
    ax.set_title(title, fontsize=8)


def fig_examples():
    """Figure 8.1: the four example elements."""
    fig, axes = plt.subplots(1, 4, figsize=(TEXTWIDTH_IN, 0.30 * TEXTWIDTH_IN))
    for ax, (title, pts) in zip(axes, ELEMENTS.items(), strict=True):
        draw_polygon(ax, pts, facecolor="none", edgecolor="black", lw=0.8)
        ax.plot(pts[:, 0], pts[:, 1], "k.", ms=2.5)
        ker = kernel_polygon(pts)
        if len(ker) and pts is not U_SHAPE:
            draw_polygon(ax, ker, facecolor="0.80", edgecolor="none")
            c, r = g.chebyshev_ball(pts)
            ax.add_patch(Circle(c, r, fill=False, ls="--", lw=0.7))
            ax.plot(*c, "k+", ms=4)
        if pts is U_SHAPE:
            for tri in u_triangulation():
                draw_polygon(ax, tri, facecolor="none", edgecolor="0.55",
                             lw=0.5)
            draw_polygon(ax, pts, facecolor="none", edgecolor="black",
                         lw=0.8)
        finish(ax, pts, title)
    fig.tight_layout(pad=0.2, w_pad=0.6)
    fig.savefig(FIGS / "assumption-examples.pdf")
    plt.close(fig)


def fig_fan():
    """Figure 8.3: fan sub-triangulation of element (a)."""
    c, r = g.chebyshev_ball(STAR)
    tris = g.fan(STAR, c)
    k = 4                                # triangle on the edge (a_4, a_5)
    fig, ax = plt.subplots(figsize=(0.45 * TEXTWIDTH_IN,
                                    0.45 * TEXTWIDTH_IN))
    for i, tri in enumerate(tris):
        draw_polygon(ax, tri, facecolor="0.85" if i == k else "none",
                     edgecolor="0.45", lw=0.5)
    draw_polygon(ax, STAR, facecolor="none", edgecolor="black", lw=0.9)
    ax.plot(STAR[:, 0], STAR[:, 1], "k.", ms=3)
    ax.add_patch(Circle(c, r, fill=False, ls="--", lw=0.7))
    ax.plot(*c, "k.", ms=4)
    ax.annotate(r"$\mathbf{x}_B$", c, xytext=(-14, -9),
                textcoords="offset points")
    tri = tris[k]
    ax.add_patch(Circle(g.incenter(tri), g.inradius(tri), fill=False,
                        lw=0.6))
    a, b = tri[1], tri[2]
    t = (b - a) / np.linalg.norm(b - a)
    foot = a + ((c - a) @ t) * t
    ax.plot([c[0], foot[0]], [c[1], foot[1]], "k:", lw=0.8)
    mid = 0.5 * (c + foot)
    ax.annotate(r"$d_{\mathrm{e}}$", mid, xytext=(-13, -10),
                textcoords="offset points")
    em = 0.5 * (a + b)
    ax.annotate(r"$\mathrm{e}$", em, xytext=(-2, 4),
                textcoords="offset points")
    ax.annotate(r"$\mathrm{T}_{\mathrm{e}}$", (0.74, 0.99))
    finish(ax, STAR, "")
    fig.tight_layout(pad=0.1)
    fig.savefig(FIGS / "fan-triangulation.pdf")
    plt.close(fig)


def summary():
    """Write output/geometry.txt."""
    lines = ["Elements of Figure 8.1 (h_E diameter; rho_E radius of the "
             "largest ball in the kernel)", ""]
    head = ("element", "h_E", "rho_E/h_E", "q_1", "min h_e/h_E",
            "N_E", "|dE|/h_E", "min angle")
    lines.append("{:<18s}{:>9s}{:>11s}{:>8s}{:>13s}{:>5s}{:>10s}{:>11s}"
                 .format(*head))
    for title, pts in ELEMENTS.items():
        d = describe(pts)
        lines.append("{:<18s}{:9.4f}{:11.4f}{:8.4f}{:13.4f}{:5d}{:10.4f}"
                     "{:11.2f}".format(title, d["h"], d["rho_ball"], d["q1"],
                                       d["min_edge"], d["n_edges"],
                                       d["perimeter"], d["min_angle_deg"]))
    lines.append("")
    d = describe(STAR)
    rho = min(d["rho_ball"], d["min_edge"])
    c, r = g.chebyshev_ball(STAR)
    tris = g.fan(STAR, c)
    rt = min(g.inradius(t) for t in tris) / d["h"]
    ht = min(g.diameter(t) for t in tris) / d["h"]
    dist = g.line_distances(STAR, c).min() / d["h"]
    lines += ["Fan sub-triangulation of element (a) from the centre of "
              "its largest ball",
              f"  rho = min(rho_E/h_E, min h_e/h_E)       = {rho:.4f}",
              f"  min over T of r_T/h_E                 = {rt:.4f}"
              f"   (bound rho^2/3 = {rho**2 / 3:.4f})",
              f"  min over T of h_T/h_E                 = {ht:.4f}"
              f"   (bound rho     = {rho:.4f})",
              f"  min over e of dist(x_B, line e)/h_E  = {dist:.4f}"
              f"   (bound rho_E/h_E = {d['rho_ball']:.4f})",
              f"  perimeter/h_E                         = {d['perimeter']:.4f}"
              f"   (bound 2/(rho_E/h_E) = {2 / d['rho_ball']:.4f})",
              f"  number of edges                       = {d['n_edges']}"
              f"   (bound 2/rho^2 = {2 / rho**2:.1f})"]
    (OUT / "geometry.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    FIGS.mkdir(exist_ok=True)
    fig_examples()
    fig_fan()
    summary()
