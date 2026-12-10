"""Chapter 21, Section 21.4: Cook's membrane in finite elasticity.

Usage (from ``book/ch21``)::

    python run_hyperelastic.py cook
    python run_hyperelastic.py reference

Common settings: lowest-order element of ``vemkit.hyperelasticity``
(k = 1), compressible neo-Hookean law split into the shear part on the
projected deformation gradient and the volumetric part on the element
volume change; shear modulus mu = 80; Poisson ratio nu = 0.3 and
nu = 0.4999, with lambda = 2 mu nu / (1 - 2 nu) (120 and 399920);
dead loads; 20 equal load steps (with 10 steps Newton diverges at the
third step for quads, n = 32, nu = 0.4999, ``shear``); Newton's method
with ``criterion="increment"`` and tol = 1e-8. For nu = 0.4999 the
residual stalls at a round-off floor of about 1e-6, above 1e-10 times
the load, and the Newton update stalls near 1e-10 times the change of
the solution in a step (Voronoi, n = 32, ``initial``); the column
``final_residual`` of ``cook.csv`` records the largest final residual
of each run.

Geometry: the quadrilateral with vertices (0, 0), (48, 44), (48, 60),
(0, 44), clamped on x = 0, with the uniform nominal shear traction
(0, 6.25) per unit reference length on x = 48 (total load 100) and zero
traction on the other two sides.

Meshes: ``voronoi`` (n^2 Voronoi cells of the unit square, generator
seed 1, 20 Lloyd iterations) and ``quads`` (n x n squares), both mapped
by the bilinear map of the four vertices; n = 4, 8, 16, 32.

Stabilizations: ``initial`` (alpha = 2 mu + lambda), ``shear``
(alpha = mu), ``trace`` (alpha = tr A(F_E) / 4 at the previous step).

cook
    All runs. Quantity: displacement of the vertex (48, 60).
    Output: ``output/cook.csv``.

reference
    Voronoi mesh with n = 64, stabilization ``shear``, both values of
    nu, 40 load steps (with 20 steps the update of step 11 inverts an
    element for nu = 0.4999). Output: ``output/cook_reference.txt``.

Each output file starts with a comment line giving the software
versions and the date.
"""

import csv
import platform
import sys
import time
from pathlib import Path

import meshmanager
import numpy as np
import scipy
from meshmanager import build_mesh2d
from meshmanager.generators import quad_mesh, voronoi_mesh

import vemkit
from vemkit.hyperelasticity import (
    HyperelasticProblem,
    NeoHookean,
    solve_hyperelastic,
)

OUT = Path(__file__).parent / "output"
SIZES = (4, 8, 16, 32)
REF_N = 64
REF_STEPS = 40
MU = 80.0
NUS = (0.3, 0.4999)
TRACTION = 6.25
STABS = ("initial", "shear", "trace")
SOLVER = dict(n_steps=20, tol=1e-8, criterion="increment")
TIP = np.array([48.0, 60.0])


def header() -> str:
    """Return the comment line with versions and date."""
    return (f"# python {platform.python_version()}, numpy {np.__version__},"
            f" scipy {scipy.__version__}, vemkit {vemkit.__version__}, "
            f"meshmanager {meshmanager.__version__}, "
            f"{time.strftime('%Y-%m-%d %H:%M')}")


def lame(nu: float) -> float:
    """Return lambda for the shear modulus MU and Poisson ratio nu."""
    return 2.0 * MU * nu / (1.0 - 2.0 * nu)


def cook_mesh(family: str, n: int):
    """Mesh of the unit square mapped onto Cook's membrane."""
    if family == "voronoi":
        m = voronoi_mesh(n * n, seed=1, lloyd=20)
    elif family == "quads":
        m = quad_mesh(n)
    else:
        raise ValueError(family)
    s, t = m.coords[:, 0], m.coords[:, 1]
    xy = np.column_stack([48.0 * s, 44.0 * s + 44.0 * t - 28.0 * s * t])
    cells = [m.get_regn_vrtx(r).tolist() for r in range(m.n_region())]
    return build_mesh2d(xy, cells, name=f"cook-{family}-{n}")


def cook_problem(nu: float) -> HyperelasticProblem:
    """Clamped at x = 0, shear traction on x = 48."""

    def traction(x, normal):
        out = np.zeros((len(x), 2))
        if normal[0] > 0.99:                       # side x = 48
            out[:, 1] = TRACTION
        return out

    return HyperelasticProblem(NeoHookean(lame(nu), MU),
                               traction=traction,
                               dirichlet=lambda m: m[:, 0] < 1e-9)


def run(family: str, n: int, nu: float, stab: str,
        n_steps: int | None = None) -> dict:
    """Solve one case; return a record."""
    mesh = cook_mesh(family, n)
    v = int(np.argmin(np.linalg.norm(mesh.coords - TIP, axis=1)))
    assert np.allclose(mesh.coords[v], TIP)
    t0 = time.perf_counter()
    opts = dict(SOLVER)
    if n_steps is not None:
        opts["n_steps"] = n_steps
    sol = solve_hyperelastic(mesh, cook_problem(nu), stab=stab, **opts)
    sec = time.perf_counter() - t0
    tip = sol.vertex_values()[v]
    its = sol.newton_iterations
    last = max(st["residuals"][-1] for st in sol.steps)
    return dict(family=family, n=n, n_region=mesh.n_region(), nu=nu,
                stab=stab, n_dofs=sol.info["n_dofs"],
                tip_x=repr(float(tip[0])), tip_y=repr(float(tip[1])),
                newton_total=sum(its), newton_max=max(its),
                halvings=sum(s["halvings"] for s in sol.steps),
                final_residual=f"{last:.3e}",
                seconds=f"{sec:.2f}")


def cook() -> None:
    """All runs on the four mesh sizes."""
    rows = []
    for family in ("voronoi", "quads"):
        for nu in NUS:
            for stab in STABS:
                for n in SIZES:
                    r = run(family, n, nu, stab)
                    rows.append(r)
                    print(family, nu, stab, n, r["tip_y"], r["newton_max"],
                          r["seconds"], flush=True)
    with open(OUT / "cook.csv", "w", newline="") as fh:
        fh.write(header() + "\n")
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def reference() -> None:
    """Fine Voronoi mesh, stabilization ``shear``."""
    lines = [header(),
             f"# voronoi n = {REF_N}, stab = shear, "
             f"{dict(SOLVER, n_steps=REF_STEPS)}",
             "nu n_region n_dofs tip_x tip_y newton_total seconds"]
    for nu in NUS:
        r = run("voronoi", REF_N, nu, "shear", REF_STEPS)
        lines.append(f"{nu} {r['n_region']} {r['n_dofs']} {r['tip_x']} "
                     f"{r['tip_y']} {r['newton_total']} {r['seconds']}")
        print(lines[-1], flush=True)
    (OUT / "cook_reference.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    tasks = {"cook": cook, "reference": reference}
    for name in sys.argv[1:] or list(tasks):
        tasks[name]()
