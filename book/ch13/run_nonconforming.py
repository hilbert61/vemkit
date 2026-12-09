"""Chapter 13, Section 13.7: numerical results of the nonconforming method.

Usage (from ``book/ch13``)::

    python run_nonconforming.py refinement [FAMILY ...]
    python run_nonconforming.py edge_basis [FAMILY ...]
    python run_nonconforming.py small_edges

The problem is that of Sections 5.7 and 7.1: exact solution
sin(2 pi x) sin(2 pi y) on the unit square, Dirichlet conditions on the
whole boundary, k = 1, 2, 3. Both methods use the dofi stabilization
with tau = 1 and the quadrature degree 2k + 4 of the load.

- conforming: ``vemkit.solve.solve_poisson`` with its defaults (load
  with Pi^0_k in the enhanced space), errors by
  ``vemkit.errors.compute_errors`` (E_1 with Pi^nabla_k, E_0 with
  Pi^0_k);
- nonconforming: ``vemkit.nonconforming.solve_poisson_nc`` with the
  enhanced load, errors by ``compute_errors_nc`` (E_1 and E_0 with
  Pi^nabla_k u_h, broken H^1 seminorm).

``refinement``: families ``squares`` (``quad_mesh(n, n)``) and
``voronoi`` (the centroidal Voronoi meshes of Section 5.7), with
n = 8, 16, 32, 64; one CSV file per family, method and degree,
``output/refine_<family>_<method>_k<k>.csv`` (columns of
``vemkit.errors``; the rates are computed by ``fig_nonconforming.py``).
The nonconforming method uses the monomial edge basis (the default).

``edge_basis``: the nonconforming method with the Legendre edge basis,
k = 2, 3, on the same meshes; output
``output/refine_<family>_nc-legendre_k<k>.csv``. Together with the
monomial runs of ``refinement`` it gives the comparison of
Section 13.6.

``small_edges``: the small-edge meshes of Section 7.1 with n = 8 and
eps = 10**-1 .. 10**-8, k = 1, 2, 3, conforming and nonconforming
(monomial edge basis). For each run: number of degrees of freedom,
relative errors and the spectral condition number of the global matrix
with the Dirichlet unknowns removed (dense eigenvalues,
``vemkit.diagnostics.condition_number``). Output
``output/sweep_small_edges_nc.txt``.
"""

import platform
import sys
import time
from pathlib import Path

import meshmanager
import numpy as np
import scipy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ch07"))
from meshes import SWEEP, SWEEP_N, build, section57  # noqa: E402
from meshmanager.generators import quad_mesh  # noqa: E402

import vemkit  # noqa: E402
from vemkit.assembly import assemble_global  # noqa: E402
from vemkit.diagnostics import (  # noqa: E402
    condition_number,
    reduced_matrix,
)
from vemkit.errors import compute_errors, write_csv  # noqa: E402
from vemkit.nonconforming import (  # noqa: E402
    NCGlobalDofs,
    NCLocalElement,
    compute_errors_nc,
    solve_poisson_nc,
)
from vemkit.problems import PoissonProblem, solution  # noqa: E402
from vemkit.solve import solve_poisson  # noqa: E402

OUT = Path(__file__).parent / "output"
DEGREES = (1, 2, 3)
SIZES = (8, 16, 32, 64)
FAMILIES = ("squares", "voronoi")


def versions() -> str:
    """Return a line with the versions of the software."""
    return (f"python {platform.python_version()}, numpy {np.__version__}, "
            f"scipy {scipy.__version__}, vemkit {vemkit.__version__}, "
            f"meshmanager {meshmanager.__version__}")


def mesh(family: str, n: int):
    """Return the mesh of the refinement study with n cells along x."""
    if family == "squares":
        return quad_mesh(n, n)
    return section57(family, n)


def run(method: str, m, k: int, u):
    """Solve and return the error record of one run."""
    if method == "conforming":
        return compute_errors(solve_poisson(m, k, PoissonProblem(u)), u)
    basis = "legendre" if method == "nc-legendre" else "monomial"
    sol = solve_poisson_nc(m, k, PoissonProblem(u), edge_basis=basis)
    return compute_errors_nc(sol, u)


def refinement_runs(families, methods, degrees):
    """Refinement study, one CSV file per family, method and degree."""
    u = solution(3)
    for fam in families:
        meshes = [mesh(fam, n) for n in SIZES]
        for method in methods:
            for k in degrees:
                t0 = time.perf_counter()
                records = [run(method, m, k, u) for m in meshes]
                write_csv(OUT / f"refine_{fam}_{method}_k{k}.csv", records)
                print(f"{fam} {method} k={k}: "
                      f"{time.perf_counter() - t0:.1f} s", flush=True)


def nc_reduced_matrix(m, k: int, u):
    """Global nonconforming matrix with the Dirichlet unknowns removed.

    Same assembly as ``solve_poisson_nc`` (dofi, tau = 1, monomial edge
    basis); every boundary face is a Dirichlet face.
    """
    gdofs = NCGlobalDofs(m, k)

    def systems():
        for r in range(m.n_region()):
            el = NCLocalElement(m, r, k)
            yield (gdofs.local_to_global(r), el.stiffness(1.0),
                   np.zeros(el.n_dofs))

    K, _ = assemble_global(systems(), gdofs.n_dofs)  # noqa: N806
    faces = np.asarray(PoissonProblem(u).dirichlet_faces(m), dtype=np.int64)
    free = np.setdiff1d(np.arange(gdofs.n_dofs), gdofs.face_dofs(faces))
    return K[free][:, free]


def small_edges():
    """Sweep over eps on the small-edge meshes, both methods."""
    u = solution(3)
    lines = [f"# small_edges, n = {SWEEP_N}, solution {u.name}, dofi, "
             "tau = 1, nonconforming with monomial edge basis",
             f"# {versions()}",
             "eps method k ndofs h_max E1_rel E0_rel cond"]
    t0 = time.perf_counter()
    for eps in SWEEP["small_edges"]:
        m = build("small_edges", SWEEP_N, eps)
        for method in ("conforming", "nonconforming"):
            for k in DEGREES:
                e = run(method, m, k, u)
                if method == "conforming":
                    a = reduced_matrix(m, k, PoissonProblem(u))
                else:
                    a = nc_reduced_matrix(m, k, u)
                c = condition_number(a.toarray(), "dense")
                lines.append(f"{eps:g} {method} {k} {e.n_dofs} "
                             f"{e.h_max:.6e} {e.h1_rel:.6e} "
                             f"{e.l2_rel:.6e} {c:.6e}")
                print(lines[-1], flush=True)
    (OUT / "sweep_small_edges_nc.txt").write_text("\n".join(lines) + "\n")
    print(f"small_edges: {time.perf_counter() - t0:.1f} s", flush=True)


def main(argv):
    """Dispatch on the first argument."""
    OUT.mkdir(exist_ok=True)
    fams = argv[1:] or list(FAMILIES)
    if argv[:1] == ["refinement"]:
        refinement_runs(fams, ("conforming", "nonconforming"), DEGREES)
    elif argv[:1] == ["edge_basis"]:
        refinement_runs(fams, ("nc-legendre",), (2, 3))
    elif argv[:1] == ["small_edges"]:
        small_edges()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
