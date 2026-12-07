"""Chapter 7, Sections 7.4 and 7.5: cost, condensation and pitfalls.

Usage::

    python run_practice.py cost
    python run_practice.py condensation
    python run_practice.py quadrature
    python run_practice.py fan

``cost``: uniform squares with ``n = 32`` and the Voronoi mesh of
Section 5.7 with ``n = 32``, k = 1 .. 5: unknowns of the space
(``vemkit.diagnostics.dof_counts``), unknowns left after the static
condensation of the interior moments, and size and number of nonzeros
of the global matrix with the Dirichlet unknowns removed, without and
with condensation (``reduced_matrix``). Output ``output/cost.txt``.

``condensation``: the Voronoi mesh of Section 5.7 with ``n = 16``,
k = 1 .. 5, problem of Section 5.7: the solution computed with and
without condensation (``solve_poisson(..., condense=...)``); output
the largest difference of the degrees of freedom relative to the
largest degree of freedom, and the errors E_1, E_0 of both solutions.
Output ``output/condensation.txt``.

``quadrature``: the Voronoi meshes of Section 5.7 with
``n = 4, 8, 16, 32``, k = 1, 2, 3, problem of Section 5.7, load term
computed with the centroid sub-triangle rule of degree q
(``quad_degree``) for q = 1, k, 2k - 1 and the default 2k + 4; the
errors are always computed with the rule of degree 2k + 4. One CSV
file per degree and q: ``output/quad_k<k>_q<q>.csv``.

``fan``: the nonconvex octagons of Section 7.1 with ``n = 8`` and
``delta = 3/8, 0.45`` (``p = 0.75, 0.9``). On every element that is not
star-shaped with respect to its centroid, the centroid fan rule of
degree 8 is built without the check of positivity
(``vemkit.quadrature.map_triangle`` on each sub-triangle). Output the
number of such elements, the fraction of negative weights, the
fraction of quadrature points outside their element, the error of the
rule on the monomials of degree at most 8 (exact integrals from
``monomial_integrals``) and on ``sin(2 pi x) sin(2 pi y)`` (compared
with the ear-clipping rule of the same degree), largest over the
elements. Output ``output/fan.txt``.
"""

import platform
import sys
import time
from pathlib import Path

import meshmanager
import numpy as np
import scipy
from matplotlib.path import Path as MplPath
from meshes import build, section57
from meshmanager.generators import quad_mesh

import vemkit
from vemkit.diagnostics import dof_counts, reduced_matrix
from vemkit.errors import compute_errors, write_csv
from vemkit.problems import PoissonProblem, solution
from vemkit.quadrature import (
    map_triangle,
    polygon_area_centroid,
    triangle_rule,
    triangulated_rule,
)
from vemkit.solve import solve_poisson

OUT = Path(__file__).parent / "output"


def versions() -> str:
    """Return a line with the versions of the software."""
    return (f"python {platform.python_version()}, numpy {np.__version__}, "
            f"scipy {scipy.__version__}, vemkit {vemkit.__version__}, "
            f"meshmanager {meshmanager.__version__}")


def cost():
    """Unknowns and nonzeros with and without condensation."""
    prob = PoissonProblem(solution(3))
    meshes = {"squares": quad_mesh(32), "voronoi": section57("voronoi", 32)}
    lines = ["# n = 32; matrices with the Dirichlet unknowns removed",
             f"# {versions()}",
             "mesh k n_region N_total N_skeleton N_interior reduction "
             "size_full nnz_full size_cond nnz_cond"]
    for name, m in meshes.items():
        for k in range(1, 6):
            d = dof_counts(m, k)
            a = reduced_matrix(m, k, prob)
            c = reduced_matrix(m, k, prob, condense_interior=True)
            lines.append(f"{name} {k} {m.n_region()} {d['total']} "
                         f"{d['skeleton']} {d['interior']} "
                         f"{d['reduction']:.2f} {a.shape[0]} {a.nnz} "
                         f"{c.shape[0]} {c.nnz}")
            print(lines[-1], flush=True)
    (OUT / "cost.txt").write_text("\n".join(lines) + "\n")


def condensation():
    """Full and condensed solutions coincide."""
    u = solution(3)
    m = section57("voronoi", 16)
    lines = ["# Voronoi mesh n = 16, problem of Section 5.7",
             f"# {versions()}",
             "k max|U_full-U_cond|/max|U_full| E1_full E1_cond E0_full "
             "E0_cond"]
    for k in range(1, 6):
        full = solve_poisson(m, k, PoissonProblem(u))
        cond = solve_poisson(m, k, PoissonProblem(u), condense=True)
        diff = np.abs(full.u - cond.u).max() / np.abs(full.u).max()
        ef, ec = compute_errors(full, u), compute_errors(cond, u)
        lines.append(f"{k} {diff:.3e} {ef.h1_rel:.10e} {ec.h1_rel:.10e} "
                     f"{ef.l2_rel:.10e} {ec.l2_rel:.10e}")
        print(lines[-1], flush=True)
    (OUT / "condensation.txt").write_text("\n".join(lines) + "\n")


def quadrature():
    """Load term with insufficient quadrature."""
    u = solution(3)
    meshes = [section57("voronoi", n) for n in (4, 8, 16, 32)]
    for k in (1, 2, 3):
        for q in sorted({1, k, 2 * k - 1, 2 * k + 4}):
            t0 = time.perf_counter()
            records = [compute_errors(
                solve_poisson(m, k, PoissonProblem(u), quad_degree=q), u)
                for m in meshes]
            write_csv(OUT / f"quad_k{k}_q{q}.csv", records)
            print(f"quadrature k={k} q={q}: "
                  f"{time.perf_counter() - t0:.1f} s", flush=True)
    (OUT / "config_quadrature.txt").write_text(
        f"{versions()}\nsolution {u.name}\nVoronoi n = 4, 8, 16, 32\n")


def fan_rule(v, degree):
    """Centroid fan rule without the positivity check (signed weights)."""
    _, c = polygon_area_centroid(v)
    ref = triangle_rule(degree)
    pts, wts = [], []
    for i in range(len(v)):
        p, w = map_triangle(ref, c, v[i], v[(i + 1) % len(v)])
        pts.append(p)
        wts.append(w)
    return np.vstack(pts), np.concatenate(wts)


def fan():
    """Statistics of the fan rule on elements that are not star-shaped."""
    deg = 8
    f = solution(3).value
    lines = ["# nonconvex octagons, n = 8, fan rule of degree 8 from the "
             "centroid on the elements not star-shaped w.r.t. it",
             f"# {versions()}",
             "delta n_elements n_bad neg_weight_frac outside_frac "
             "max_rel_err_monomials max_rel_err_sinsin"]
    for p in (0.75, 0.9):
        m = build("octagons", 8, p)
        csr, x = m.regn_vrtx_csr, m.coords
        n_bad = n_pts = n_neg = n_out = 0
        err_mono = err_f = 0.0
        for r in range(m.n_region()):
            v = x[csr.idx[csr.ptr[r]:csr.ptr[r + 1]]]
            pts, wts = fan_rule(v, deg)
            if np.all(wts > 0):
                continue
            n_bad += 1
            n_pts += len(wts)
            n_neg += int(np.sum(wts < 0))
            n_out += int(np.sum(~MplPath(v).contains_points(pts)))
            tp, tw = triangulated_rule(v, deg)
            area, cen = polygon_area_centroid(v)
            h = np.sqrt(((v[:, None] - v[None]) ** 2).sum(-1)).max()
            for a in range(deg + 1):
                for b in range(deg + 1 - a):
                    def mono(z, a=a, b=b, cen=cen, h=h):
                        return ((z[:, 0] - cen[0]) / h) ** a \
                            * ((z[:, 1] - cen[1]) / h) ** b
                    exact = tw @ mono(tp)
                    scale = np.abs(tw) @ np.abs(mono(tp))
                    err_mono = max(err_mono,
                                   abs(wts @ mono(pts) - exact) / scale)
            ref = tw @ f(tp)
            err_f = max(err_f, abs(wts @ f(pts) - ref)
                        / (np.abs(tw) @ np.abs(f(tp))))
        lines.append(f"{p / 2:g} {m.n_region()} {n_bad} "
                     f"{n_neg / n_pts:.4f} {n_out / n_pts:.4f} "
                     f"{err_mono:.3e} {err_f:.3e}")
        print(lines[-1], flush=True)
    (OUT / "fan.txt").write_text("\n".join(lines) + "\n")


def main(argv):
    """Dispatch on the first argument."""
    OUT.mkdir(exist_ok=True)
    jobs = {"cost": cost, "condensation": condensation,
            "quadrature": quadrature, "fan": fan}
    if len(argv) != 1 or argv[0] not in jobs:
        raise SystemExit(__doc__)
    jobs[argv[0]]()


if __name__ == "__main__":
    main(sys.argv[1:])
