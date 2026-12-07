"""The four distorted mesh families of Section 7.1 (unit square).

Each family depends on one distortion parameter ``p`` and on the
number ``n`` of cells along x:

- ``octagons``: ``n x n`` nonconvex octagons
  (``nonconvex_nonrandom_octo_mesh``, variant 1, octagon map 1,
  ``wx = wy = p``); ``p = 0`` gives squares with a vertex at the
  midpoint of every side; from ``p = 0.75`` on some cells are not
  star-shaped, and as ``p -> 1`` two vertices of these cells approach
  each other (at ``p = 1`` they coincide and the cells are no longer
  simple polygons, so ``p < 1``);
- ``elongated``: ``n x (p n)`` rectangles of aspect ratio ``p``
  (``quad_mesh(n, p n)``);
- ``small_edges``: ``n x n`` squares with an extra vertex on every
  side at fraction ``p`` of its length (``small_edge_mesh``);
- ``collapsing``: ``n x n`` trapezoids, one in two with parallel sides
  ``1/n`` and ``p/n`` (``collapsing_quad_mesh``).

Sections 7.2 and 7.3 also use two families of Section 5.7, built by
``section57(family, n)``: ``voronoi`` (centroidal Voronoi mesh with
``n**2`` cells, generator seed 1, 20 Lloyd iterations) and
``octagons`` (as above with ``p = 0.75``, the meshes of Section 5.7).

``REFINEMENT`` gives the fixed parameter and the levels of the
refinement study (``n = 4 * 2**l``); ``SWEEP`` gives the parameter
values of the study at fixed ``n = SWEEP_N``.
"""

from meshmanager.generators import (
    collapsing_quad_mesh,
    nonconvex_nonrandom_octo_mesh,
    quad_mesh,
    small_edge_mesh,
    voronoi_mesh,
)

FAMILIES = ("octagons", "elongated", "small_edges", "collapsing")
LABELS = {"octagons": "nonconvex octagons",
          "elongated": "elongated rectangles",
          "small_edges": "small edges", "collapsing": "collapsing cells"}
PARAMETER = {"octagons": "w", "elongated": "A",
             "small_edges": "eps", "collapsing": "t"}

REFINEMENT = {"octagons": (0.9, range(5)),
              "elongated": (8, range(4)),
              "small_edges": (1e-3, range(5)),
              "collapsing": (1e-2, range(5))}

SWEEP_N = 8
SWEEP = {"octagons": (0.0, 0.25, 0.5, 0.75, 0.9, 0.99),
         "elongated": (1, 8, 64, 512),
         "small_edges": tuple(10.0 ** -e for e in range(1, 9)),
         "collapsing": (1.0,) + tuple(10.0 ** -e for e in range(1, 7))}


def size(level: int) -> int:
    """Return ``n``, the number of cells along x at the level."""
    return 4 * 2 ** level


def build(family: str, n: int, p):
    """Return the mesh of the family with ``n`` cells along x."""
    if family == "octagons":
        return nonconvex_nonrandom_octo_mesh(n, variant=1, omap=1,
                                             wx=p, wy=p)
    if family == "elongated":
        return quad_mesh(n, int(p) * n)
    if family == "small_edges":
        return small_edge_mesh(n, p)
    if family == "collapsing":
        return collapsing_quad_mesh(n, p)
    raise ValueError(f"unknown family {family!r}")


def section57(family: str, n: int):
    """Return the mesh of Section 5.7 with ``n`` cells along x."""
    if family == "voronoi":
        return voronoi_mesh(n * n, seed=1, lloyd=20)
    if family == "octagons":
        return build("octagons", n, 0.75)
    raise ValueError(f"unknown family {family!r}")
