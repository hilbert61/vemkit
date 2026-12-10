"""Chapter 10, Section 10.6.5: the two forms of the advection term.

Usage (from ``book/ch10``)::

    python run_advection.py run       # all runs, output/advection.csv
    python run_advection.py summary   # output/advection_summary.txt

Problem (Section 5.8): ``-div(K grad u) + b . grad u + c u = f`` on the
unit square, ``u = sin(2 pi x) sin(2 pi y)`` (``solution(3)``),
homogeneous Dirichlet data on the whole boundary, with

- ``K = [[1 + y^2, -x y], [-x y, 1 + x^2]]`` (``permeability(4)``);
  its smallest eigenvalue is 1 everywhere, so ``kappa_* = 1``;
- ``b = beta (-2 y^2 - x + 1, 3 x^2 - 2 y + 3)``
  (``velocity(3, beta, beta)``), ``beta = 1, 10``; on the unit square
  ``|b|_inf = 6 beta``;
- ``c`` constant: ``0``, ``c_thr`` or ``10 c_thr``, where
  ``c_thr = |b|_inf^2 / kappa_* = 36 beta^2`` is the threshold of
  eq:conv-variant-coercive evaluated with the nominal values
  ``C_0 = 1`` and ``min(1, c_*) = 1`` (``alpha_K = kappa_* / 2``).

Method: ``vemkit.elliptic.solve_elliptic`` with its defaults (enhanced
space, dofi stabilization scaled by the mean of tr(K)/2, no reaction
stabilization, quadrature degree 2k + 4), and the two advection forms

- ``ext``: ``int_E b . Pi^0_{k-1} grad u  Pi^0_k v`` (the form b_h of
  Section 10.6);
- ``int``: ``int_E b . grad(Pi^0_k u)  Pi^0_k v``
  (eq:conv-advection-variant).

Meshes: ``voronoi_mesh(n * n, seed=1, lloyd=20)``, n = 8, 16, 32, 64;
degrees k = 1, 2, 3.

Errors (``vemkit.errors.compute_errors`` defaults): relative L2 error of
``Pi^0_k u_h`` and relative H1 seminorm error of ``Pi^nabla_k u_h``.

Output: ``output/advection.csv`` (one row per form, beta, reaction,
degree and mesh; a comment line gives the software versions and the
date) and ``output/advection_summary.txt`` (errors and rates against
``N_E**(-1/2)``, and the ratio of the errors of the two forms on the
finest mesh).
"""

import csv
import platform
import sys
import time
from pathlib import Path

import meshmanager
import numpy as np
import scipy
from meshmanager.generators import voronoi_mesh

import vemkit
from vemkit.coefficients import constant_scalar, permeability, velocity
from vemkit.elliptic import solve_elliptic
from vemkit.errors import compute_errors
from vemkit.problems import EllipticProblem, solution

OUT = Path(__file__).parent / "output"
SIZES = (8, 16, 32, 64)
DEGREES = (1, 2, 3)
FORMS = ("ext", "int")
BETAS = (1.0, 10.0)
REACTIONS = ("zero", "threshold", "ten")
B_INF = 6.0          # max of |b| on the unit square for beta = 1
KAPPA_MIN = 1.0      # smallest eigenvalue of K
FIELDS = ("form", "beta", "reaction", "c", "n", "k", "n_region",
          "n_dofs", "h_max", "l2_zero", "h1_nabla")


def header() -> str:
    """Return the comment line with versions and date."""
    return (f"# python {platform.python_version()}, numpy {np.__version__},"
            f" scipy {scipy.__version__}, vemkit {vemkit.__version__}, "
            f"meshmanager {meshmanager.__version__}, "
            f"{time.strftime('%Y-%m-%d %H:%M')}")


def reaction_value(beta: float, kind: str) -> float:
    """Constant reaction of a setting."""
    thr = (B_INF * beta) ** 2 / KAPPA_MIN
    return {"zero": 0.0, "threshold": thr, "ten": 10.0 * thr}[kind]


def problem(beta: float, c: float) -> EllipticProblem:
    """Return the problem of Section 5.8 with scaled b and constant c."""
    return EllipticProblem(
        solution(3), diffusion=permeability(4),
        advection=velocity(3, beta, beta),
        reaction=None if c == 0.0 else constant_scalar(c))


def run() -> None:
    """Solve all the settings and write ``output/advection.csv``."""
    OUT.mkdir(exist_ok=True)
    path = OUT / "advection.csv"
    meshes = {n: voronoi_mesh(n * n, seed=1, lloyd=20) for n in SIZES}
    with path.open("w", newline="") as fh:
        fh.write(header() + "\n")
        w = csv.DictWriter(fh, FIELDS)
        w.writeheader()
        for form in FORMS:
            for beta in BETAS:
                for kind in REACTIONS:
                    c = reaction_value(beta, kind)
                    prob = problem(beta, c)
                    for k in DEGREES:
                        for n in SIZES:
                            mesh = meshes[n]
                            t0 = time.time()
                            sol = solve_elliptic(mesh, k, prob,
                                                 advection_form=form)
                            e = compute_errors(sol, prob.exact)
                            w.writerow(dict(
                                form=form, beta=f"{beta:g}",
                                reaction=kind, c=f"{c:g}", n=n, k=k,
                                n_region=mesh.n_region(),
                                n_dofs=sol.n_dofs,
                                h_max=f"{mesh.h_max():.6e}",
                                l2_zero=f"{e.l2_rel:.6e}",
                                h1_nabla=f"{e.h1_rel:.6e}"))
                            fh.flush()
                            print(f"{form} beta={beta:g} c={c:g} k={k} "
                                  f"n={n}: L2 {e.l2_rel:.3e} H1 "
                                  f"{e.h1_rel:.3e} "
                                  f"({time.time() - t0:.1f} s)",
                                  flush=True)
    print(f"wrote {path}")


def read():
    """Return the rows of ``output/advection.csv``."""
    with (OUT / "advection.csv").open() as fh:
        lines = [ln for ln in fh if not ln.startswith("#")]
    return list(csv.DictReader(lines))


def rates(rows, key: str):
    """Rates of ``key`` against ``n_region**(-1/2)`` between meshes."""
    h = np.array([float(r["n_region"]) for r in rows]) ** -0.5
    e = np.array([float(r[key]) for r in rows])
    return np.log(e[:-1] / e[1:]) / np.log(h[:-1] / h[1:])


def summary() -> None:
    """Write ``output/advection_summary.txt``."""
    rows = read()
    out = [header(), ""]

    def select(form, beta, kind, k):
        return [r for r in rows if r["form"] == form
                and float(r["beta"]) == beta and r["reaction"] == kind
                and int(r["k"]) == k]

    for beta in BETAS:
        for kind in REACTIONS:
            c = reaction_value(beta, kind)
            out.append(f"== beta = {beta:g}, reaction {kind} (c = {c:g})")
            for k in DEGREES:
                for form in FORMS:
                    rr = select(form, beta, kind, k)
                    for key in ("l2_zero", "h1_nabla"):
                        err = "  ".join(f"{float(r[key]):.4e}" for r in rr)
                        rt = "  ".join(f"{x:.2f}" for x in rates(rr, key))
                        out.append(f"k={k} {form:3s} {key:8s} {err}"
                                   f"   rates {rt}")
                fin = {f: select(f, beta, kind, k)[-1] for f in FORMS}
                for key in ("l2_zero", "h1_nabla"):
                    ratio = float(fin["int"][key]) / float(fin["ext"][key])
                    out.append(f"k={k} int/ext {key} on n={SIZES[-1]}: "
                               f"{ratio:.3f}")
            out.append("")
    path = OUT / "advection_summary.txt"
    path.write_text("\n".join(out) + "\n")
    print(f"wrote {path}")


def main(argv) -> None:
    """Dispatch the command."""
    if len(argv) != 2 or argv[1] not in ("run", "summary"):
        sys.exit(__doc__)
    {"run": run, "summary": summary}[argv[1]]()


if __name__ == "__main__":
    main(sys.argv)
