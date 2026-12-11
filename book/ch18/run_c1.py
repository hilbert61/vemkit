"""Chapter 18, Section 18.4: C^1 virtual elements for the clamped plate.

Usage (from ``book/ch18``)::

    python run_c1.py convergence [voronoi|quads]
    python run_c1.py summary

Problem: Delta^2 u = f on the unit square, u = sin^2(pi x) sin^2(pi y),
clamped (u = grad u = 0 on the boundary).

Method: ``vemkit.c1``, element of minimal degree (r = 2) and family
(r = 3, 4), enhanced load ``int f Pi^0_ell v`` (ell = 2 for r = 2,
r - 2 otherwise), two stabilizations: ``dofi`` (the book, Eq.
``eq:reg-stabilization``, h^-2 times the Euclidean product) and
``diagonal`` (diag(max(h^-2, K_ii)), K the consistency matrix); factor
tau = 1; sparse direct solver.

Meshes: ``voronoi`` (n^2 cells, seed 1, 20 Lloyd iterations) and
``quads`` (n x n quadrilaterals with the interior vertices moved at
random, MeshManager flag 102, wx = wy = 0.5), as in Section 5.7;
n = 4, 8, 16, 32, 64.

``convergence``: relative errors of Pi^D u_h in the broken H^2 and H^1
seminorms and in the L^2 norm, and the largest vertex error over
max |u(V)| (``compute_c1_errors``), one CSV file per family, degree and
stabilization, ``output/conv_<family>_r<r>_<stab>.csv``. An optional
family name restricts the run to that family.

``summary``: patch test (polynomial of degree 2 for r = 2, r otherwise,
n = 8, both families and stabilizations), and, from the CSV files, the
rates between consecutive meshes against h_max and against N^(-1/2)
(N = number of global unknowns, from the unrounded errors), with an
informal verdict on the last two meshes against N^(-1/2) (within 0.2 of
the expected order: m - 1 for H^2, m for H^1, 2 for L^2 when r = 2
(Theorem ``thm:reg-lower``) and m + 1 for L^2 when r >= 3, with p = 1
on the square; m = 2 for r = 2, m = r otherwise; no expected order for
the vertex error), and the ratio of the errors of the two
stabilizations. Output ``output/c1_summary.txt``.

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
from vemkit.c1 import (
    C1ErrorRecord,
    PlateProblem,
    PolynomialPlate,
    SineSquared,
    compute_c1_errors,
    solve_plate,
)

OUT = Path(__file__).parent / "output"
SIZES = (4, 8, 16, 32, 64)
DEGREES = (2, 3, 4)
FAMILIES = ("voronoi", "quads")
STABS = ("dofi", "diagonal")
ERRORS = ("h2_rel", "h1_rel", "l2_rel", "vertex_rel")
TOLERANCE = 0.2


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


def degree(r: int) -> int:
    """Return the degree m of the reproduced polynomials."""
    return 2 if r == 2 else r


def expected(r: int) -> dict:
    """Return the expected orders of the relative errors."""
    m = degree(r)
    return {"h2_rel": m - 1, "h1_rel": m,
            "l2_rel": 2 if r == 2 else m + 1, "vertex_rel": None}


def path(family: str, r: int, stab: str) -> Path:
    """Return the CSV file of one series."""
    return OUT / f"conv_{family}_r{r}_{stab}.csv"


def convergence(families) -> None:
    """Compute the errors on the five meshes of each family."""
    OUT.mkdir(exist_ok=True)
    exact = SineSquared()
    problem = PlateProblem(exact)
    names = list(C1ErrorRecord.__dataclass_fields__)
    for family in families:
        meshes = {n: build(family, n) for n in SIZES}
        for r in DEGREES:
            for stab in STABS:
                rows = []
                for n in SIZES:
                    t0 = time.perf_counter()
                    sol = solve_plate(meshes[n], r, problem, stab=stab)
                    rec = compute_c1_errors(sol, exact)
                    sec = time.perf_counter() - t0
                    d = rec.as_dict()
                    rows.append([family, n, stab]
                                + [repr(d[k]) if isinstance(d[k], float)
                                   else d[k] for k in names]
                                + [f"{sec:.2f}"])
                    print(f"{family} r={r} {stab} n={n}: N {rec.n_dofs} "
                          f"H2 {rec.h2_rel:.3e} H1 {rec.h1_rel:.3e} L2 "
                          f"{rec.l2_rel:.3e} V {rec.vertex_rel:.3e} "
                          f"({sec:.1f} s)", flush=True)
                with open(path(family, r, stab), "w", newline="") as fh:
                    fh.write(header() + "\n")
                    w = csv.writer(fh)
                    w.writerow(["family", "n", "stab"] + names + ["seconds"])
                    w.writerows(rows)


def load(p: Path) -> dict:
    """Return the columns of a CSV file (comment line skipped)."""
    with open(p) as fh:
        rows = list(csv.DictReader(ln for ln in fh if not ln.startswith("#")))
    out = {}
    for key in rows[0]:
        try:
            out[key] = np.array([float(x[key]) for x in rows])
        except ValueError:
            out[key] = np.array([x[key] for x in rows])
    return out


def rates(e, h) -> np.ndarray:
    """Return the rates between consecutive meshes."""
    return np.log(e[1:] / e[:-1]) / np.log(h[1:] / h[:-1])


def summary() -> None:
    """Write the patch test and the rates."""
    lines = [header(), "", "Patch test (n = 8, polynomial of degree m)"]
    for family in FAMILIES:
        mesh = build(family, 8)
        for r in DEGREES:
            exact = PolynomialPlate(degree(r), seed=r)
            for stab in STABS:
                rec = compute_c1_errors(
                    solve_plate(mesh, r, PlateProblem(exact), stab=stab),
                    exact)
                worst = max(getattr(rec, e) for e in ERRORS)
                lines.append(f"patch {family} r={r} {stab}: largest "
                             f"relative error {worst:.2e}")
    lines += ["", "Rates between consecutive meshes (n = 4 -> 8 -> 16 -> 32"
              " -> 64) against h_max and against N^(-1/2), N the number of"
              " global unknowns"]
    for family in FAMILIES:
        for r in DEGREES:
            data = {s: load(path(family, r, s)) for s in STABS}
            for stab in STABS:
                d = data[stab]
                n = d["n_dofs"]
                lines.append("")
                lines.append(f"{family} r={r} {stab}: finest mesh "
                             f"{int(d['n_region'][-1])} cells, h_max "
                             f"{d['h_max'][-1]:.3e}, unknowns {int(n[-1])}")
                ok = True
                for e in ERRORS:
                    rh = rates(d[e], d["h_max"])
                    rn = rates(d[e], n ** -0.5)
                    exp = expected(r)[e]
                    if exp is not None:
                        ok &= bool(np.all(np.abs(rn[-2:] - exp) <= TOLERANCE))
                    tag = "-" if exp is None else str(exp)
                    lines.append(f"    {e:10s} finest {d[e][-1]:.3e}  r_h "
                                 + " ".join(f"{x:5.2f}" for x in rh)
                                 + "  r_N "
                                 + " ".join(f"{x:5.2f}" for x in rn)
                                 + f"  (expected {tag})")
                lines.append("    verdict (r_N, last two meshes): " + (
                    "orders as expected" if ok else
                    "some order differs by more than 0.2"))
            lines.append(f"{family} r={r}: ratio dofi/diagonal of the "
                         "errors, n = 4 .. 64")
            for e in ERRORS:
                q = data["dofi"][e] / data["diagonal"][e]
                lines.append(f"    {e:10s} " + " ".join(f"{x:7.2f}"
                                                       for x in q))
    (OUT / "c1_summary.txt").write_text("\n".join(lines) + "\n")


def main(argv) -> int:
    """Entry point."""
    if len(argv) >= 2 and argv[1] == "convergence":
        fams = argv[2:] or list(FAMILIES)
        if any(f not in FAMILIES for f in fams):
            print(__doc__)
            return 1
        convergence(fams)
        return 0
    if len(argv) == 2 and argv[1] == "summary":
        summary()
        return 0
    print(__doc__)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
