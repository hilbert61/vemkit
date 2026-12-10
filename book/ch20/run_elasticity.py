"""Chapter 20, Section 20.9: runs of the elasticity solver.

Usage (from ``book/ch20``)::

    python run_elasticity.py convergence
    python run_elasticity.py locking
    python run_elasticity.py cook

Common settings: dofi stabilization with tau = 1; Dirichlet data imposed
strongly on the nodal degrees of freedom; sparse direct solver.

convergence
    Exact solution ``vemkit.elasticity.smooth_field`` on the unit square
    (curl of sin^2(pi x) sin^2(pi y) plus mu/(mu + lambda) times the
    gradient of sin(pi x) sin(pi y)), lambda = mu = 1, Dirichlet data on
    the whole boundary, split form. Mesh families of Section 5.7:
    ``voronoi`` (n^2 cells, generator seed 1, 20 Lloyd iterations) and
    ``quads`` (n x n quadrilaterals with interior vertices moved at
    random, MeshManager flag 102, wx = wy = 0.5, seed 2), n = 4, 8, 16,
    32; k = 1, 2, 3; enhanced load. For k = 2 the load of the book
    (``load="low"``, projection onto the constants) is also run.
    Output: ``output/conv_<family>_k<k>_<load>.csv``.

locking
    Same exact solution with mu = 1 and lambda = 10^0, 10^1, ..., 10^8.
    (a) Sweep on fixed meshes: ``voronoi`` with n = 16 (256 cells),
    ``quads`` with n = 16, and ``triangles`` (16 x 16 cells, each split
    by one diagonal, ``tria_mesh(16, topology=0)``, 512 triangles);
    k = 1, 2; standard and split forms; enhanced load.
    Output: ``output/locking_<mesh>_k<k>_<form>.csv`` (one row per
    lambda).
    (b) Refinement at lambda = 10^8, split form, k = 1, 2: ``voronoi``
    and ``triangles`` (topology 0) with n = 4, 8, 16, 32.
    Output: ``output/locking_refine_<mesh>_k<k>.csv``.

cook
    Cook's membrane: the quadrilateral with vertices (0, 0), (48, 44),
    (48, 60), (0, 44), clamped on x = 0, with the uniform shear traction
    (0, 6.25) on x = 48 (total load 100) and zero traction on the other
    two sides; E = 250 and nu = 0.4999 (plane strain), no body force.
    Meshes: the Voronoi meshes of the unit square (n^2 cells, n = 4, 8,
    16, 32) mapped by the bilinear map of the four vertices; k = 1, 2,
    3; standard and split forms. Quantity: vertical displacement of the
    vertex (48, 60). Reference: split form, k = 3, n = 64.
    Output: ``output/cook.csv`` and ``output/cook_reference.txt``.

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
from meshmanager.generators import builtin_mesh, tria_mesh, voronoi_mesh

import vemkit
from vemkit.elasticity import (
    ElasticErrorRecord,
    ElasticProblem,
    compute_elastic_errors,
    lame_from_young,
    smooth_field,
    solve_elasticity,
)

OUT = Path(__file__).parent / "output"
SIZES = (4, 8, 16, 32)
DEGREES = (1, 2, 3)
LAMBDAS = tuple(10.0 ** e for e in range(9))
COOK_E, COOK_NU, COOK_T = 250.0, 0.4999, 6.25
COOK_REF_N = 64


def header() -> str:
    """Return the comment line with versions and date."""
    return (f"# python {platform.python_version()}, numpy {np.__version__},"
            f" scipy {scipy.__version__}, vemkit {vemkit.__version__}, "
            f"meshmanager {meshmanager.__version__}, "
            f"{time.strftime('%Y-%m-%d %H:%M')}")


def build(family: str, n: int):
    """Return a mesh of the unit square."""
    if family == "voronoi":
        return voronoi_mesh(n * n, seed=1, lloyd=20)
    if family == "quads":
        return builtin_mesh(102, n, wx=0.5, wy=0.5)
    if family == "triangles":
        return tria_mesh(n, topology=0)
    raise ValueError(family)


def write_records(path, records, extra=None) -> None:
    """Write error records (plus extra columns) to a CSV file."""
    names = list(ElasticErrorRecord.__dataclass_fields__)
    extra = extra or []
    keys = list(extra[0]) if extra else []
    with open(path, "w", newline="") as fh:
        fh.write(header() + "\n")
        w = csv.writer(fh)
        w.writerow(keys + names + ["seconds"])
        for i, (r, sec) in enumerate(records):
            d = r.as_dict()
            w.writerow([extra[i][k] for k in keys]
                       + [repr(d[n]) if isinstance(d[n], float) else d[n]
                          for n in names] + [f"{sec:.3f}"])


def run(mesh, k, lam, mu, form="split", load="enhanced"):
    """Solve with the smooth exact solution; return (record, seconds)."""
    pb = ElasticProblem(smooth_field(lam, mu), lam, mu)
    t0 = time.perf_counter()
    sol = solve_elasticity(mesh, k, pb, form=form, load=load)
    sec = time.perf_counter() - t0
    return compute_elastic_errors(sol, pb), sec


def convergence() -> None:
    """Refinement with lambda = mu = 1."""
    for family in ("voronoi", "quads"):
        for k in DEGREES:
            loads = ("enhanced", "low") if k == 2 else ("enhanced",)
            for load in loads:
                recs = [run(build(family, n), k, 1.0, 1.0, "split", load)
                        for n in SIZES]
                write_records(OUT / f"conv_{family}_k{k}_{load}.csv", recs)
                print(family, k, load, [f"{r.h1_rel:.3e}" for r, _ in recs],
                      flush=True)


def locking() -> None:
    """Sweep in lambda on fixed meshes, and refinement at lambda = 1e8."""
    for family in ("voronoi", "quads", "triangles"):
        mesh = build(family, 16)
        for k in (1, 2):
            for form in ("standard", "split"):
                recs = [run(mesh, k, lam, 1.0, form) for lam in LAMBDAS]
                write_records(OUT / f"locking_{family}_k{k}_{form}.csv", recs,
                              [{"lambda": lam} for lam in LAMBDAS])
                print(family, k, form, [f"{r.h1_rel:.2e}" for r, _ in recs],
                      flush=True)
    for family in ("voronoi", "triangles"):
        for k in (1, 2):
            recs = [run(build(family, n), k, 1e8, 1.0, "split")
                    for n in SIZES]
            write_records(OUT / f"locking_refine_{family}_k{k}.csv", recs)
            print("refine", family, k, [f"{r.h1_rel:.2e}" for r, _ in recs],
                  flush=True)


# ----------------------------------------------------------------------
# Cook's membrane
# ----------------------------------------------------------------------
def cook_mesh(n: int):
    """Voronoi mesh of the unit square mapped onto Cook's membrane."""
    m = voronoi_mesh(n * n, seed=1, lloyd=20)
    s, t = m.coords[:, 0], m.coords[:, 1]
    xy = np.column_stack([48.0 * s, 44.0 * s + 44.0 * t - 28.0 * s * t])
    cells = [m.get_regn_vrtx(r).tolist() for r in range(m.n_region())]
    return build_mesh2d(xy, cells, name=f"cook-{n}")


class CookProblem:
    """Cook's membrane: clamped at x = 0, shear traction at x = 48."""

    def __init__(self) -> None:
        self.lam, self.mu = lame_from_young(COOK_E, COOK_NU)

    def f(self, x):
        """Return the body force (zero)."""
        return np.zeros((len(x), 2))

    def g_dirichlet(self, x):
        """Return the clamped data (zero)."""
        return np.zeros((len(x), 2))

    def traction(self, x, normal):
        """Return the traction: (0, 6.25) on x = 48, zero elsewhere."""
        out = np.zeros((len(x), 2))
        if normal[0] > 0.99:                       # side x = 48
            out[:, 1] = COOK_T
        return out

    def dirichlet_faces(self, mesh):
        """Return the faces on x = 0."""
        bf = np.asarray(mesh.bnd_face_list, dtype=np.int64)
        return bf[mesh.face_mid_array[bf][:, 0] < 1e-9]

    def neumann_faces(self, mesh):
        """Return the other boundary faces."""
        bf = np.asarray(mesh.bnd_face_list, dtype=np.int64)
        return np.setdiff1d(bf, self.dirichlet_faces(mesh))


def cook_tip(mesh, k, form):
    """Vertical displacement at (48, 60), number of unknowns, seconds."""
    pb = CookProblem()
    t0 = time.perf_counter()
    sol = solve_elasticity(mesh, k, pb, form=form)
    sec = time.perf_counter() - t0
    v = int(np.argmin(np.linalg.norm(mesh.coords - [48.0, 60.0], axis=1)))
    assert np.allclose(mesh.coords[v], [48.0, 60.0])
    return float(sol.vertex_values()[v, 1]), sol.n_dofs, sec, sol.residual


def cook() -> None:
    """Tip displacement on mapped Voronoi meshes and a reference."""
    rows = []
    for n in SIZES:
        mesh = cook_mesh(n)
        for k in DEGREES:
            for form in ("standard", "split"):
                tip, nd, sec, res = cook_tip(mesh, k, form)
                rows.append(dict(n=n, n_region=mesh.n_region(), k=k,
                                 form=form, n_dofs=nd, tip=repr(tip),
                                 residual=f"{res:.3e}", seconds=f"{sec:.3f}"))
                print(n, k, form, nd, tip, flush=True)
    with open(OUT / "cook.csv", "w", newline="") as fh:
        fh.write(header() + "\n")
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    mesh = cook_mesh(COOK_REF_N)
    tip, nd, sec, res = cook_tip(mesh, 3, "split")
    (OUT / "cook_reference.txt").write_text(
        f"{header()}\n# split form, k = 3, Voronoi n = {COOK_REF_N}\n"
        f"n_region n_dofs tip residual seconds\n"
        f"{mesh.n_region()} {nd} {tip!r} {res:.3e} {sec:.3f}\n")
    print("reference", nd, tip, flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    tasks = {"convergence": convergence, "locking": locking, "cook": cook}
    for name in sys.argv[1:] or list(tasks):
        tasks[name]()
