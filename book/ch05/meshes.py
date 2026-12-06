"""The four mesh families of Section 5.7 (unit square, five levels).

Level ``l = 0 .. 4`` uses ``n = 4 * 2**l``:

- ``voronoi``: centroidal Voronoi mesh with ``n**2`` cells (random
  seeds with generator seed 1, then 20 Lloyd iterations);
- ``quads``: ``n x n`` quadrilaterals, every interior vertex moved at
  random by up to ``0.5 * (1/n) / 2`` in each direction (MeshManager
  flag 102, ``wx = wy = 0.5``, generator seed 2);
- ``octagons``: ``n x n`` nonconvex octagons
  (``nonconvex_nonrandom_octo_mesh``, variant 1, octagon map 1,
  ``wx = wy = 0.75``): the cell corners stay on the Cartesian grid and
  every interior side carries an extra vertex, its midpoint moved by
  ``(+-3/8, +-3/8)`` times the cell size; the sign of the x shift is
  flipped before every row of horizontal sides and every column of
  vertical sides;
- ``hanging``: ``n x n`` squares, of which those with ``i + j`` even
  are split into four squares, so that every unrefined square has a
  hanging node at the midpoint of each interior side.
"""

from meshmanager.generators import (
    builtin_mesh,
    nonconvex_nonrandom_octo_mesh,
    quad_mesh,
    voronoi_mesh,
)
from meshmanager.refine import refine_by_quads

FAMILIES = ("voronoi", "quads", "octagons", "hanging")
LABELS = {"voronoi": "Voronoi", "quads": "perturbed quadrilaterals",
          "octagons": "nonconvex octagons", "hanging": "hanging nodes"}
LEVELS = range(5)


def size(level: int) -> int:
    """Return ``n``, the number of cells per side of the level."""
    return 4 * 2 ** level


def build(family: str, level: int):
    """Return the mesh of a family at a level."""
    n = size(level)
    if family == "voronoi":
        return voronoi_mesh(n * n, seed=1, lloyd=20)
    if family == "quads":
        return builtin_mesh(102, n, wx=0.5, wy=0.5)
    if family == "octagons":
        return nonconvex_nonrandom_octo_mesh(n, variant=1, omap=1,
                                             wx=0.75, wy=0.75)
    if family == "hanging":
        mesh = quad_mesh(n)
        marked = [(r % n + r // n) % 2 == 0 for r in range(mesh.n_region())]
        return refine_by_quads(mesh, marked)[0]
    raise ValueError(f"unknown family {family!r}")
