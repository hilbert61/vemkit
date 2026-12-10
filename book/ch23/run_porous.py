"""Chapter 23, Section 23.7: Darcy flow in a layered medium.

Usage (from ``book/ch23``)::

    python run_porous.py voronoi
    python run_porous.py quads

Problem (``vemkit.layered.layered_problem``): unit square, four
horizontal layers of equal thickness, permeability ``kappa = (1, 10**p,
1, 10**p) I`` from the bottom, ``p = 0, 2, 4, 6``; exact solution
``u = sin(pi x) sin(4 pi y) / kappa(y)`` (zero on the interfaces and on
the boundary, continuous flux), source ``f = 17 pi**2 sin(pi x)
sin(4 pi y)`` for every contrast; Dirichlet data on the whole boundary.

Method: conforming VEM of degree k = 1, 2, 3 (enhanced load), dofi
stabilization on ``I - Pi^nabla`` with tau = 1, scaled by the mean
eigenvalue of K on each element (``stab_scaling="trace"``, the scaling
of Theorem 23.1) or not scaled (``"none"``); sparse direct solver.

Meshes (meshmanager 0.0.16, aligned with the interfaces):

- ``voronoi``: ``layered_voronoi_mesh(n, 4, seed=1, lloyd=20)``, n = 16,
  64, 256, 1024 cells per layer, independent in each layer, hanging
  nodes on the interfaces;
- ``quads``: ``layered_quad_mesh(n, 4, perturb=0.3, seed=1)``, n = 8,
  16, 32, 64 (n x n quadrilaterals, interior nodes moved by up to 0.3
  of the grid size, interfaces straight).

Errors (one pass over the elements, rule of degree 2k + 4, projection
Pi^nabla_k of u_h): the relative energy error weighted by K (the norm
of Theorem 23.1) and the relative energy error of each layer.

Output: ``output/layers_<family>.csv``, one row per mesh, degree,
contrast and scaling, with a comment line giving the software versions
and the date.
"""

import csv
import platform
import sys
import time
from pathlib import Path

import meshmanager
import numpy as np
import scipy
from meshmanager.generators import layered_quad_mesh, layered_voronoi_mesh

import vemkit
from vemkit.elliptic import solve_elliptic
from vemkit.layered import layered_problem
from vemkit.quadrature import region_rule

OUT = Path(__file__).parent / "output"
LAYERS = 4
SIZES = {"voronoi": (16, 64, 256, 1024), "quads": (8, 16, 32, 64)}
DEGREES = (1, 2, 3)
POWERS = (0, 2, 4, 6)
SCALINGS = ("trace", "none")


def header() -> str:
    """Return the comment line with versions and date."""
    return (f"# python {platform.python_version()}, numpy {np.__version__},"
            f" scipy {scipy.__version__}, vemkit {vemkit.__version__}, "
            f"meshmanager {meshmanager.__version__}, "
            f"{time.strftime('%Y-%m-%d %H:%M')}")


def build(family: str, n: int):
    """Return a layered mesh of the unit square."""
    if family == "voronoi":
        return layered_voronoi_mesh(n, LAYERS, seed=1, lloyd=20)
    if family == "quads":
        return layered_quad_mesh(n, LAYERS, perturb=0.3, seed=1)
    raise ValueError(family)


def errors(sol, problem):
    """Relative K-weighted energy error and relative error per layer.

    Same quantities as ``vemkit.layered.weighted_energy_error`` and
    ``layer_energy_errors``, computed in one pass.
    """
    mesh, k = sol.mesh, sol.k
    ek = nk = 0.0
    el_, nl_ = np.zeros(LAYERS), np.zeros(LAYERS)
    for r in range(mesh.n_region()):
        el = sol.element(r)
        x, w = region_rule(mesh, r, 2 * k + 4)
        c = el.pi_nabla_star @ sol.local_dofs(r)
        gu = problem.exact.gradient(x)
        d = gu - np.einsum("nps,p->ns", el.basis.gradients(x), c)
        kap = problem.diffusion.value(x)[:, 0, 0]
        d2, g2 = (d ** 2).sum(axis=1), (gu ** 2).sum(axis=1)
        ek += w @ (kap * d2)
        nk += w @ (kap * g2)
        j = mesh.get_fR(r)
        el_[j] += w @ d2
        nl_[j] += w @ g2
    return float(np.sqrt(ek / nk)), np.sqrt(el_ / nl_)


def run(family: str) -> None:
    """All degrees, contrasts and scalings on one mesh family."""
    path = OUT / f"layers_{family}.csv"
    with open(path, "w", newline="") as fh:
        fh.write(header() + "\n")
        w = csv.writer(fh)
        w.writerow(["family", "n", "cells", "k", "p", "scaling", "ndofs",
                    "h", "weighted_rel"]
                   + [f"layer{j}_rel" for j in range(LAYERS)]
                   + ["seconds"])
        for n in SIZES[family]:
            mesh = build(family, n)
            for k in DEGREES:
                for p in POWERS:
                    pb = layered_problem([1.0, 10.0 ** p] * (LAYERS // 2))
                    for sc in SCALINGS:
                        t0 = time.perf_counter()
                        sol = solve_elliptic(mesh, k, pb, stab_scaling=sc)
                        wr, lay = errors(sol, pb)
                        sec = time.perf_counter() - t0
                        w.writerow([family, n, mesh.n_region(), k, p, sc,
                                    sol.n_dofs, repr(float(mesh.h_max())),
                                    repr(wr)] + [repr(float(v)) for v in lay]
                                   + [f"{sec:.3f}"])
                        fh.flush()
                        print(f"{family} n={n} k={k} p={p} {sc}: "
                              f"weighted {wr:.3e} layers "
                              + " ".join(f"{v:.2e}" for v in lay)
                              + f" ({sec:.1f} s)", flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for fam in sys.argv[1:] or list(SIZES):
        run(fam)
