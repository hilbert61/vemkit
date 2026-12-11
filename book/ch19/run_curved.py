"""Chapter 19, Sections 19.1-19.2: straight versus curved boundary.

Usage (from ``book/ch19``)::

    python run_curved.py degree
    python run_curved.py refinement
    python run_curved.py summary

Problem: -Delta u = f on the unit disc, u = (1 - x^2 - y^2) e^x,
f = e^x (x^2 + y^2 + 4 x + 3), u = 0 on the circle (``DiscExact``).

Methods (``vemkit.curved.solve_disc``): ``curved``, the space with
mapped polynomial traces of Section 19.2 on the exact disc;
``straight``, the standard space on the polygon with the same vertices,
with the datum of the circle transferred to the boundary nodes by radial
projection (zero). Dofi stabilization (tau = 1), load with the enhanced
L2 projection, sparse direct solver.

Meshes: ``disc_mesh(n)``, a central regular polygon with 4n vertices and
n - 1 rings of 4n quadrilaterals.

``degree``: the mesh with n = 4 (49 cells), k = 1, ..., 6, both methods;
``output/degree.csv``.

``refinement``: n = 2, 4, 8, 16, k = 2 and 3, both methods;
``output/refinement.csv``.

``summary``: from the two files, the ratio straight/curved of the errors
on the fixed mesh, and the rates between consecutive meshes against
h_max and against N^(-1/2) (N = number of global unknowns), from the
unrounded errors; ``output/curved_summary.txt``.

Errors (``compute_curved_errors``): |u - Pi^nabla u_h|_{1,h} / |u|_1 and
||u - Pi^0 u_h||_0 / ||u||_0 on the domain of each method (disc or
polygon). Each output file starts with a comment line giving the
software versions and the date.
"""

import csv
import platform
import sys
import time
from pathlib import Path

import meshmanager
import numpy as np
import scipy

import vemkit
from vemkit.curved import (
    METHODS,
    CurvedErrorRecord,
    DiscExact,
    compute_curved_errors,
    disc_mesh,
    solve_disc,
)

OUT = Path(__file__).parent / "output"
N_FIXED = 4
DEGREES = (1, 2, 3, 4, 5, 6)
SIZES = (2, 4, 8, 16)
REF_DEGREES = (2, 3)


def header() -> str:
    """Return the comment line with versions and date."""
    return (f"# python {platform.python_version()}, numpy {np.__version__},"
            f" scipy {scipy.__version__}, vemkit {vemkit.__version__}, "
            f"meshmanager {meshmanager.__version__}, "
            f"{time.strftime('%Y-%m-%d %H:%M')}")


def write(path: Path, rows) -> None:
    """Write records (with the mesh parameter n) to a CSV file."""
    names = list(CurvedErrorRecord.__dataclass_fields__)
    with open(path, "w", newline="") as fh:
        fh.write(header() + "\n")
        w = csv.writer(fh)
        w.writerow(["n"] + names)
        for n, rec in rows:
            d = rec.as_dict()
            w.writerow([n] + [repr(d[k]) if isinstance(d[k], float)
                              else d[k] for k in names])


def run(n: int, k: int, method: str):
    """Solve and measure one case."""
    exact = DiscExact()
    rec = compute_curved_errors(solve_disc(disc_mesh(n), k, exact, method),
                                exact)
    print(f"n={n} k={k} {method:8s}: N {rec.n_dofs} H1 {rec.h1_rel:.3e} "
          f"L2 {rec.l2_rel:.3e}", flush=True)
    return rec


def degree() -> None:
    """Compute the errors against the degree on the fixed mesh."""
    OUT.mkdir(exist_ok=True)
    rows = [(N_FIXED, run(N_FIXED, k, m)) for k in DEGREES for m in METHODS]
    write(OUT / "degree.csv", rows)


def refinement() -> None:
    """Compute the errors under refinement for k = 2, 3."""
    OUT.mkdir(exist_ok=True)
    rows = [(n, run(n, k, m)) for k in REF_DEGREES for m in METHODS
            for n in SIZES]
    write(OUT / "refinement.csv", rows)


def load(name: str) -> list:
    """Return the rows of a CSV file (comment line skipped)."""
    with open(OUT / name) as fh:
        return list(csv.DictReader(ln for ln in fh if not ln.startswith("#")))


def summary() -> None:
    """Write ``output/curved_summary.txt``."""
    deg = load("degree.csv")
    lines = [header(), "", f"Fixed mesh n = {N_FIXED} "
             f"({deg[0]['n_region']} cells): relative errors and ratio "
             "straight/curved", "",
             f"{'k':>2s} {'N':>6s} {'H1 curved':>11s} {'H1 straight':>12s}"
             f" {'ratio':>8s} {'L2 curved':>11s} {'L2 straight':>12s}"
             f" {'ratio':>8s}"]
    by = {(int(r["k"]), r["method"]): r for r in deg}
    for k in DEGREES:
        c, s = by[(k, "curved")], by[(k, "straight")]
        h1c, h1s = float(c["h1_rel"]), float(s["h1_rel"])
        l2c, l2s = float(c["l2_rel"]), float(s["l2_rel"])
        lines.append(f"{k:2d} {int(c['n_dofs']):6d} {h1c:11.3e} {h1s:12.3e}"
                     f" {h1s / h1c:8.2f} {l2c:11.3e} {l2s:12.3e}"
                     f" {l2s / l2c:8.2f}")
    lines.append("")
    lines.append("Decrease of the curved errors from k to k + 1 (factor)")
    for k in DEGREES[:-1]:
        a, b = by[(k, "curved")], by[(k + 1, "curved")]
        lines.append(f"  k = {k} -> {k + 1}: H1 "
                     f"{float(a['h1_rel']) / float(b['h1_rel']):7.2f}  L2 "
                     f"{float(a['l2_rel']) / float(b['l2_rel']):7.2f}")
    lines.append(f"Area of the polygon (straight): "
                 f"{float(by[(1, 'straight')]['area']):.6f}; of the disc "
                 f"(curved): {float(by[(1, 'curved')]['area']):.15f}")
    ref = load("refinement.csv")
    lines += ["", "Refinement n = " + ", ".join(map(str, SIZES))
              + ": rates between consecutive meshes against h_max (r_h) "
              "and N^(-1/2) (r_N)"]
    for k in REF_DEGREES:
        for m in METHODS:
            rr = [r for r in ref if int(r["k"]) == k and r["method"] == m]
            h = np.array([float(r["h_max"]) for r in rr])
            nn = np.array([float(r["n_dofs"]) for r in rr])
            lines.append(f"k={k} {m}: finest {rr[-1]['n_region']} cells, "
                         f"N {rr[-1]['n_dofs']}")
            for e in ("h1_rel", "l2_rel"):
                v = np.array([float(r[e]) for r in rr])
                rh = np.log(v[1:] / v[:-1]) / np.log(h[1:] / h[:-1])
                rn = np.log(v[1:] / v[:-1]) / np.log(np.sqrt(nn[:-1] / nn[1:]))
                lines.append(f"    {e:7s} " + " ".join(f"{x:.3e}" for x in v)
                             + "  r_h " + " ".join(f"{x:5.2f}" for x in rh)
                             + "  r_N " + " ".join(f"{x:5.2f}" for x in rn))
    (OUT / "curved_summary.txt").write_text("\n".join(lines) + "\n")


def main(argv) -> int:
    """Entry point."""
    commands = {"degree": degree, "refinement": refinement,
                "summary": summary}
    if len(argv) != 2 or argv[1] not in commands:
        print(__doc__)
        return 1
    commands[argv[1]]()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
