"""Chapter 14, Section 14.6: adaptive and uniform refinement on the L-shape.

Usage (from ``book/ch14``)::

    python run_adaptive.py

Problem: -Lap u = 0 on the L-shaped domain (-1, 1)^2 minus
[0, 1] x [-1, 0], with the exact solution u = r^(2/3) sin(2 theta / 3)
of ``vemkit.problems.lshape_solution`` and Dirichlet data from it on
the whole boundary. Degrees k = 1, 2; dofi stabilization with tau = 1
in the solver and in the estimator.

Initial mesh: ``lshaped_domain_mesh`` built from the Voronoi mesh of the
unit square with 16 seeds (random generator seed 2) and 20 Lloyd
iterations, that is 48 convex cells (the base mesh and its two
reflections).

- adaptive: ``vemkit.estimators.adaptive_solve`` with the Dorfler
  parameter theta = 0.5; the loop stops after the first solve with at
  least MAX_DOFS unknowns;
- uniform: every element is marked and split by
  ``meshmanager.refine.refine_polygonal``; same stopping rule.

Output, one CSV file per strategy and degree,
``output/<strategy>_k<k>.csv`` (one row per solve: number of
elements and unknowns, estimator and its three parts, error
|u - Pi^nabla_k u_h|_{1,h} and its relative value, effectivity index
eta / error, number of marked elements, longest run of collinear
vertices on a side of an element). The adaptive mesh with the first
solve of at least MESH_DOFS unknowns (k = 1) is written to
``output/mesh_adaptive_k1.txt`` for the figure.
"""

import csv
import platform
import sys
import time
from pathlib import Path

import meshmanager
import numpy as np
import scipy
from meshmanager.generators import lshaped_domain_mesh, voronoi_mesh
from meshmanager.refine import refine_polygonal

import vemkit
from vemkit.errors import compute_errors
from vemkit.estimators import (
    AdaptiveStep,
    adaptive_solve,
    max_collinear_run,
    residual_estimator,
)
from vemkit.problems import PoissonProblem, lshape_solution
from vemkit.solve import solve_poisson

OUT = Path(__file__).parent / "output"
DEGREES = (1, 2)
THETA = 0.5
MAX_DOFS = 15000
MESH_DOFS = 2000
COLUMNS = ("iteration", "n_region", "n_dofs", "eta", "eta_r", "eta_j",
           "eta_s", "h1_abs", "h1_rel", "effectivity", "n_marked",
           "max_hanging")


def versions() -> str:
    """Return a line with the versions of the software."""
    return (f"python {platform.python_version()}, numpy {np.__version__}, "
            f"scipy {scipy.__version__}, vemkit {vemkit.__version__}, "
            f"meshmanager {meshmanager.__version__}")


def initial_mesh():
    """Return the Voronoi mesh of the L-shaped domain (48 cells)."""
    return lshaped_domain_mesh(voronoi_mesh(16, seed=2, lloyd=20))


def uniform_solve(mesh, k: int, problem, exact, max_dofs: int):
    """Uniform refinement with the same records as ``adaptive_solve``."""
    regn_level = vrtx_level = None
    steps = []
    for it in range(30):
        sol = solve_poisson(mesh, k, problem)
        est = residual_estimator(sol, problem)
        e = compute_errors(sol, exact)
        step = AdaptiveStep(it, mesh.n_region(), sol.n_dofs, est.eta,
                            est.total("r"), est.total("j"),
                            est.total("s"), 0, max_collinear_run(mesh))
        step.h1_abs, step.h1_rel = e.h1_abs, e.h1_rel
        step.effectivity = est.eta / e.h1_abs
        steps.append(step)
        if sol.n_dofs >= max_dofs:
            break
        step.n_marked = mesh.n_region()
        mesh, regn_level, vrtx_level, _ = refine_polygonal(
            mesh, np.ones(mesh.n_region(), dtype=bool), regn_level,
            vrtx_level)
    return steps


def write_steps(path: Path, steps, header: str) -> None:
    """Write one CSV row per step, with a comment line on top."""
    with open(path, "w", newline="") as fh:
        fh.write(f"# {header}\n")
        w = csv.writer(fh)
        w.writerow(COLUMNS)
        for s in steps:
            w.writerow([repr(float(v)) if isinstance(v, float) else v
                        for v in (getattr(s, c) for c in COLUMNS)])


def write_mesh(path: Path, mesh, header: str) -> None:
    """Write the vertices and the polygons of a mesh as plain text."""
    csr = mesh.regn_vrtx_csr
    with open(path, "w") as fh:
        fh.write(f"# {header}\n")
        fh.write(f"vertices {mesh.n_vertex()}\n")
        for x, y in mesh.coords:
            fh.write(f"{float(x)!r} {float(y)!r}\n")
        fh.write(f"regions {mesh.n_region()}\n")
        for r in range(mesh.n_region()):
            idx = csr.idx[csr.ptr[r]:csr.ptr[r + 1]]
            fh.write(" ".join(str(int(i)) for i in idx) + "\n")


def adapted_mesh(m0, pb) -> None:
    """Write the adaptive mesh of k = 1 with about MESH_DOFS unknowns."""
    _, sol = adaptive_solve(m0, 1, pb, theta=THETA, max_dofs=MESH_DOFS,
                            max_iter=60)
    write_mesh(OUT / "mesh_adaptive_k1.txt", sol.mesh,
               f"adaptive mesh, k = 1, theta = {THETA}, first solve with "
               f"at least {MESH_DOFS} unknowns ({sol.n_dofs}); "
               f"{versions()}")


def main() -> None:
    """Run the adaptive and uniform sequences for k = 1, 2."""
    OUT.mkdir(exist_ok=True)
    u = lshape_solution()
    pb = PoissonProblem(u)
    m0 = initial_mesh()
    print(versions())
    print(f"initial mesh {m0.get_mesh_name()}, {m0.n_region()} cells")
    for k in DEGREES:
        head = (f"L-shape, k = {k}, dofi tau = 1, theta = {THETA}, "
                f"max_dofs = {MAX_DOFS}, initial mesh "
                f"{m0.get_mesh_name()}; {versions()}")
        t = time.perf_counter()
        steps, _ = adaptive_solve(m0, k, pb, theta=THETA,
                                  max_dofs=MAX_DOFS, max_iter=60, exact=u)
        write_steps(OUT / f"adaptive_k{k}.csv", steps, "adaptive; " + head)
        print(f"k = {k} adaptive: {len(steps)} solves, "
              f"{time.perf_counter() - t:.1f} s")
        t = time.perf_counter()
        steps = uniform_solve(m0, k, pb, u, MAX_DOFS)
        write_steps(OUT / f"uniform_k{k}.csv", steps, "uniform; " + head)
        print(f"k = {k} uniform: {len(steps)} solves, "
              f"{time.perf_counter() - t:.1f} s")
    adapted_mesh(m0, pb)


if __name__ == "__main__":
    main()
    sys.exit(0)
