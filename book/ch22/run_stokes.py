"""Chapter 22, Section 22.9: runs of the Stokes solvers.

Usage (from ``book/ch22``)::

    python run_stokes.py convergence
    python run_stokes.py robustness

Common settings: unit square; velocity prescribed on the whole
boundary; pressure mean set to zero by a Lagrange multiplier; dofi
stabilization with tau = 1; sparse direct solver. Methods:
``divfree`` (Section 22.2, load with Pi^0_{k-2}), ``reduced`` (the
reduced problem of Proposition 22.11) and ``componentwise``
(Section 22.3, consistency with Pi^0_{k-1} grad, load with
Pi^0_{k-2}).

convergence
    Exact solution: velocity = rotation of sin^2(pi x) sin^2(pi y),
    pressure sin(2 pi x) cos(2 pi y), nu = 1. Mesh families of
    Section 5.7: ``voronoi`` (n^2 cells, seed 1, 20 Lloyd iterations)
    and ``quads`` (n x n quadrilaterals with interior vertices moved
    at random, MeshManager flag 102, wx = wy = 0.5); k = 2 with
    n = 4, 8, 16, 32, 64 and k = 3 with n = 4, 8, 16, 32 (with n = 64
    the sparse direct solver of SciPy runs out of the 7 GB of memory of
    the machine used for the book).
    Output: ``output/conv_<family>_k<k>_<method>.csv``.

robustness
    Hydrostatic problems: zero velocity, f = grad p.
    (a) p = sin(2 pi x) cos(2 pi y), nu = 1, 1e-2, 1e-4; Voronoi meshes
    n = 4, 8, 16, 32; k = 2, 3; methods divfree and componentwise.
    Output: ``output/hydro_sine_k<k>_<method>.csv`` (one row per nu and
    mesh).
    (b) p = x^(k-1) + y^(k-1) - 2/k (amplitude 1), nu = 1e-4, Voronoi
    n = 16; k = 2, 3; both methods.
    Output: ``output/hydro_poly.csv``.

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
from meshmanager.generators import builtin_mesh, voronoi_mesh

import vemkit
from vemkit.stokes import (
    PolynomialPressure,
    SinePressure,
    StokesErrorRecord,
    StokesProblem,
    StreamVelocity,
    ZeroVelocity,
    compute_stokes_errors,
    solve_stokes,
)

OUT = Path(__file__).parent / "output"
SIZES = {2: (4, 8, 16, 32, 64), 3: (4, 8, 16, 32)}
ROBUST_SIZES = (4, 8, 16, 32)
DEGREES = (2, 3)
METHODS = ("divfree", "reduced", "componentwise")
NUS = (1.0, 1e-2, 1e-4)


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
    raise ValueError(family)


def write_records(path, records, extra) -> None:
    """Write error records plus extra columns to a CSV file."""
    names = list(StokesErrorRecord.__dataclass_fields__)
    keys = list(extra[0])
    with open(path, "w", newline="") as fh:
        fh.write(header() + "\n")
        w = csv.writer(fh)
        w.writerow(keys + names + ["seconds"])
        for (r, sec), ex in zip(records, extra, strict=True):
            d = r.as_dict()
            w.writerow([ex[k] for k in keys]
                       + [repr(d[n]) if isinstance(d[n], float) else d[n]
                          for n in names] + [f"{sec:.3f}"])


def run(mesh, k, problem, method):
    """Solve; return (record, seconds)."""
    t0 = time.perf_counter()
    if method == "reduced":
        sol = solve_stokes(mesh, k, problem, method="divfree", reduced=True)
    else:
        sol = solve_stokes(mesh, k, problem, method=method)
    sec = time.perf_counter() - t0
    return compute_stokes_errors(sol, problem), sec


def convergence() -> None:
    """Convergence on Voronoi and perturbed quadrilateral meshes."""
    pb = StokesProblem(StreamVelocity(), SinePressure(1.0), 1.0)
    for family in ("voronoi", "quads"):
        meshes = {n: build(family, n) for n in SIZES[2]}
        for k in DEGREES:
            for method in METHODS:
                recs, extra = [], []
                for n in SIZES[k]:
                    recs.append(run(meshes[n], k, pb, method))
                    extra.append(dict(family=family, n=n, variant=method))
                    r = recs[-1][0]
                    print(f"{family} k={k} {method} n={n}: "
                          f"h1 {r.h1_rel:.3e} p {r.pressure_rel:.3e} "
                          f"({recs[-1][1]:.1f} s)", flush=True)
                write_records(OUT / f"conv_{family}_k{k}_{method}.csv",
                              recs, extra)


def robustness() -> None:
    """Hydrostatic problems with sine and polynomial pressures."""
    meshes = {n: build("voronoi", n) for n in ROBUST_SIZES}
    for k in DEGREES:
        for method in ("divfree", "componentwise"):
            recs, extra = [], []
            for nu in NUS:
                pb = StokesProblem(ZeroVelocity(), SinePressure(1.0), nu)
                for n in ROBUST_SIZES:
                    recs.append(run(meshes[n], k, pb, method))
                    extra.append(dict(n=n, variant=method))
            write_records(OUT / f"hydro_sine_k{k}_{method}.csv", recs,
                          extra)
            print(f"hydro sine k={k} {method} done", flush=True)
    recs, extra = [], []
    for k in DEGREES:
        pb = StokesProblem(ZeroVelocity(), PolynomialPressure(k - 1, 1.0),
                           1e-4)
        for method in ("divfree", "componentwise"):
            recs.append(run(meshes[16], k, pb, method))
            extra.append(dict(n=16, variant=method))
    write_records(OUT / "hydro_poly.csv", recs, extra)
    print("hydro poly done", flush=True)


if __name__ == "__main__":
    tasks = dict(convergence=convergence, robustness=robustness)
    OUT.mkdir(exist_ok=True)
    for name in sys.argv[1:] or list(tasks):
        tasks[name]()
