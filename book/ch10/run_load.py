"""Chapter 10, Section 10.3: L2 order of the load terms (Table 10.1).

Usage (from ``book/ch10``)::

    python run_load.py shifted       # vertex centroid offset varies
    python run_load.py symmetric     # vertex centroid = barycentre
    python run_load.py voronoi
    python run_load.py summary

Problem: ``-Delta u = f`` on the unit square, ``u = sin(pi x) sin(pi y)``
(``vemkit.problems.solution(30)``), ``f = 2 pi**2 u``, homogeneous
Dirichlet data on the whole boundary.

Method: conforming VEM of degree k = 1, 2, 3, dofi stabilization on
``I - Pi^nabla`` with tau = 1, sparse direct solver
(``vemkit.loads.solve_poisson_load``). Two load terms:

- ``enhanced``: ``int_E f Pi^0_k v`` (book, eq:load-k);
- ``original``: ``|E| fbar_E <v>_E`` for k = 1 (eq:load-k1),
  ``int_E f Pi^0_{k-2} v`` for k >= 2 (eq:load-original-k).

The stiffness matrix is the same for both loads.

Meshes (n = 8, 16, 32, 64, 128):

- ``shifted``: the n x n squares of side h = 1/n, with one extra vertex
  on every horizontal edge at the abscissa ``x0 + t h``,
  ``t = 1/2 + 0.3 sin(2 pi xc)``, ``xc`` the abscissa of the centre of
  the edge. The elements are squares with two collinear extra vertices
  (hexagons); the barycentre is the centre and the vertex centroid is
  shifted along x by ``(1/2 - t) h / 3``, which varies smoothly across
  the mesh;
- ``symmetric``: the same construction with ``t = 1/2``; the vertex
  centroid is the barycentre on every element;
- ``voronoi``: ``voronoi_mesh(n * n, seed=1, lloyd=20)`` (the Voronoi
  family of Section 5.7).

Errors (rule of degree 2k + 4): relative L2 error of ``Pi^nabla_k u_h``
(computable in both spaces) and of ``Pi^0_k u_h`` (enhanced load only);
relative H1 seminorm error of ``Pi^nabla_k u_h``. Also recorded: the
offset sum ``S = sum_E |E| grad u(x_E) . (x_E - xbar_E)``, with ``x_E``
the barycentre and ``xbar_E`` the vertex centroid, which controls the
k = 1 loss (Section 10.3).

Output: ``output/load_<family>.csv`` (one row per mesh, degree and
load, with a comment line giving the software versions and the date)
and ``output/summary.txt`` (rates between consecutive meshes, against
``N_E**(-1/2)`` with ``N_E`` the number of elements, as in Section 5.7).
"""

import csv
import platform
import sys
import time
from pathlib import Path

import meshmanager
import numpy as np
import scipy
from meshmanager.build2d import build_mesh2d
from meshmanager.generators import voronoi_mesh

import vemkit
from vemkit.errors import compute_errors
from vemkit.loads import solve_poisson_load
from vemkit.problems import PoissonProblem, solution

OUT = Path(__file__).parent / "output"
SIZES = (8, 16, 32, 64, 128)
DEGREES = (1, 2, 3)
LOADS = ("original", "enhanced")
FAMILIES = ("shifted", "symmetric", "voronoi")
FIELDS = ("family", "n", "k", "load", "n_region", "n_dofs", "h_max",
          "l2_nabla", "l2_zero", "h1_nabla", "offset_sum")


def header() -> str:
    """Return the comment line with versions and date."""
    return (f"# python {platform.python_version()}, numpy {np.__version__},"
            f" scipy {scipy.__version__}, vemkit {vemkit.__version__}, "
            f"meshmanager {meshmanager.__version__}, "
            f"{time.strftime('%Y-%m-%d %H:%M')}")


def shifted_mesh(n: int, amplitude: float = 0.3):
    """Squares with one extra vertex on each horizontal edge."""
    h = 1.0 / n
    index, coords, regions = {}, [], []

    def vid(p):
        key = (round(p[0] * n * 1e6), round(p[1] * n * 1e6))
        if key not in index:
            index[key] = len(coords)
            coords.append(p)
        return index[key]

    for j in range(n):
        for i in range(n):
            x0, y0 = i * h, j * h
            t = 0.5 + amplitude * np.sin(2 * np.pi * (x0 + 0.5 * h))
            pts = [(x0, y0), (x0 + t * h, y0), (x0 + h, y0),
                   (x0 + h, y0 + h), (x0 + t * h, y0 + h), (x0, y0 + h)]
            regions.append([vid(p) for p in pts])
    return build_mesh2d(np.array(coords), regions,
                        name=f"shifted-{n}-{amplitude}")


def build(family: str, n: int):
    """Return the mesh of a family."""
    if family == "shifted":
        return shifted_mesh(n, 0.3)
    if family == "symmetric":
        return shifted_mesh(n, 0.0)
    if family == "voronoi":
        return voronoi_mesh(n * n, seed=1, lloyd=20)
    raise ValueError(family)


def offset_sum(mesh, exact) -> float:
    """``sum_E |E| grad u(x_E) . (x_E - xbar_E)``."""
    s = 0.0
    for r in range(mesh.n_region()):
        v = mesh.coords[mesh.get_regn_vrtx(r)]
        x, y = v[:, 0], v[:, 1]
        x1, y1 = np.roll(x, -1), np.roll(y, -1)
        cr = x * y1 - x1 * y
        area = cr.sum() / 2
        xc = np.array([((x + x1) * cr).sum(), ((y + y1) * cr).sum()]) \
            / (6 * area)
        g = exact.gradient(xc[None, :])[0]
        s += area * g @ (xc - v.mean(axis=0))
    return float(s)


def run(family: str) -> None:
    """Solve on all meshes, degrees and loads of a family."""
    OUT.mkdir(exist_ok=True)
    prob = PoissonProblem(solution(30))
    path = OUT / f"load_{family}.csv"
    with path.open("w", newline="") as fh:
        fh.write(header() + "\n")
        w = csv.DictWriter(fh, FIELDS)
        w.writeheader()
        for n in SIZES:
            mesh = build(family, n)
            s = offset_sum(mesh, prob.exact)
            for k in DEGREES:
                for load in LOADS:
                    t0 = time.time()
                    sol = solve_poisson_load(mesh, k, prob, load=load)
                    en = compute_errors(sol, prob.exact, l2="nabla")
                    ez = compute_errors(sol, prob.exact) \
                        if load == "enhanced" else None
                    w.writerow(dict(
                        family=family, n=n, k=k, load=load,
                        n_region=mesh.n_region(), n_dofs=sol.n_dofs,
                        h_max=f"{mesh.h_max():.6e}",
                        l2_nabla=f"{en.l2_rel:.6e}",
                        l2_zero=f"{ez.l2_rel:.6e}" if ez else "",
                        h1_nabla=f"{en.h1_rel:.6e}",
                        offset_sum=f"{s:.6e}"))
                    fh.flush()
                    print(f"{family} n={n} k={k} {load}: L2 "
                          f"{en.l2_rel:.3e} H1 {en.h1_rel:.3e} "
                          f"({time.time() - t0:.1f} s)", flush=True)
    print(f"wrote {path}")


def read(family: str):
    """Rows of a family's CSV file."""
    with (OUT / f"load_{family}.csv").open() as fh:
        lines = [ln for ln in fh if not ln.startswith("#")]
    return list(csv.DictReader(lines))


def rates(rows, key: str):
    """Rates of ``key`` against ``n_region**(-1/2)`` between meshes."""
    h = np.array([float(r["n_region"]) for r in rows]) ** -0.5
    e = np.array([float(r[key]) for r in rows])
    return np.log(e[:-1] / e[1:]) / np.log(h[:-1] / h[1:])


def summary() -> None:
    """Write ``output/summary.txt``."""
    out = [header(), ""]
    for family in FAMILIES:
        rows = read(family)
        out.append(f"== {family}")
        sums = {r["n"]: float(r["offset_sum"]) for r in rows}
        out.append("offset sum S: " + "  ".join(
            f"n={n}: {s:.3e}" for n, s in sums.items()))
        for k in DEGREES:
            for load in LOADS:
                rr = [r for r in rows if int(r["k"]) == k
                      and r["load"] == load]
                for key in ("l2_nabla", "l2_zero", "h1_nabla"):
                    if not rr[0][key]:
                        continue
                    err = "  ".join(f"{float(r[key]):.4e}" for r in rr)
                    rt = "  ".join(f"{x:.2f}" for x in rates(rr, key))
                    out.append(f"k={k} {load:8s} {key:8s} errors: {err}")
                    out.append(f"{'':22s} rates: {rt}")
        out.append("")
    text = "\n".join(out)
    (OUT / "summary.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in FAMILIES + ("summary",):
        sys.exit(__doc__)
    if sys.argv[1] == "summary":
        summary()
    else:
        run(sys.argv[1])
