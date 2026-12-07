"""Chapter 7, Section 7.1: robustness to mesh distortion.

Usage::

    python run_distortion.py refinement FAMILY [FAMILY ...]
    python run_distortion.py sweep FAMILY [FAMILY ...]

The problem is that of Section 5.7: exact solution
sin(2 pi x) sin(2 pi y) on the unit square, Dirichlet conditions on the
whole boundary, k = 1, 2, 3, with the defaults of
``vemkit.solve.solve_poisson`` (stabilization ``dofi`` on I - Pi^nabla,
quadrature degree 2k + 4) and of ``vemkit.errors.compute_errors``
(E_1 with Pi^nabla_k, E_0 with Pi^0_k).

``refinement``: the distortion parameter is fixed (``REFINEMENT`` in
``meshes.py``) and the mesh is refined; one CSV file per family and
degree, ``output/refine_<family>_k<k>.csv`` (columns of
``vemkit.errors``), and the quality indicator of each level in
``output/refine_<family>_quality.txt``.

``sweep``: the number of cells along x is fixed (``SWEEP_N``) and the
distortion parameter takes the values of ``SWEEP``; output
``output/sweep_<family>.txt`` with the parameter, k, the number of
degrees of freedom, the relative errors, and the mean and minimum of
the quality indicator rho. For the family ``small_edges`` the sweep
is run with the three stabilizations ``dofi``, ``diagonal`` and
``boundary``.
"""

import platform
import sys
import time
from pathlib import Path

import meshmanager
import numpy as np
import scipy
from meshes import (
    FAMILIES,
    PARAMETER,
    REFINEMENT,
    SWEEP,
    SWEEP_N,
    build,
    size,
)
from meshmanager.quality import mesh_quality

import vemkit
from vemkit.errors import compute_errors, write_csv
from vemkit.problems import PoissonProblem, solution
from vemkit.solve import solve_poisson

OUT = Path(__file__).parent / "output"
DEGREES = (1, 2, 3)


def versions() -> str:
    """Return a line with the versions of the software."""
    return (f"python {platform.python_version()}, numpy {np.__version__}, "
            f"scipy {scipy.__version__}, vemkit {vemkit.__version__}, "
            f"meshmanager {meshmanager.__version__}")


def refinement(families):
    """Refinement at fixed distortion."""
    u = solution(3)
    for fam in families:
        p, levels = REFINEMENT[fam]
        meshes = [build(fam, size(lev), p) for lev in levels]
        lines = [f"# {fam}, {PARAMETER[fam]} = {p:g}", f"# {versions()}",
                 "n n_region h_max rho_mean rho_min"]
        for lev, m in zip(levels, meshes, strict=True):
            q = mesh_quality(m)
            lines.append(f"{size(lev)} {m.n_region()} {m.h_max():.6e} "
                         f"{q.mean:.6e} {q.min:.6e}")
        (OUT / f"refine_{fam}_quality.txt").write_text(
            "\n".join(lines) + "\n")
        for k in DEGREES:
            t0 = time.perf_counter()
            records = [compute_errors(solve_poisson(m, k, PoissonProblem(u)),
                                      u) for m in meshes]
            write_csv(OUT / f"refine_{fam}_k{k}.csv", records)
            print(f"refinement {fam} k={k}: "
                  f"{time.perf_counter() - t0:.1f} s", flush=True)


def sweep(families):
    """Distortion sweep at fixed number of cells."""
    u = solution(3)
    for fam in families:
        stabs = (("dofi", "diagonal", "boundary") if fam == "small_edges"
                 else ("dofi",))
        lines = [f"# {fam}, n = {SWEEP_N}, solution {u.name}",
                 f"# {versions()}",
                 f"{PARAMETER[fam]} stab k ndofs h_max E1_rel E0_rel "
                 "rho_mean rho_min"]
        t0 = time.perf_counter()
        for p in SWEEP[fam]:
            m = build(fam, SWEEP_N, p)
            q = mesh_quality(m)
            for stab in stabs:
                for k in DEGREES:
                    sol = solve_poisson(m, k, PoissonProblem(u), stab=stab)
                    e = compute_errors(sol, u)
                    lines.append(f"{p:g} {stab} {k} {sol.n_dofs} "
                                 f"{m.h_max():.6e} {e.h1_rel:.6e} "
                                 f"{e.l2_rel:.6e} {q.mean:.6e} "
                                 f"{q.min:.6e}")
                    print(lines[-1], flush=True)
        (OUT / f"sweep_{fam}.txt").write_text("\n".join(lines) + "\n")
        print(f"sweep {fam}: {time.perf_counter() - t0:.1f} s", flush=True)


def main(argv):
    """Dispatch on the first argument."""
    OUT.mkdir(exist_ok=True)
    fams = argv[1:] or list(FAMILIES)
    if argv[:1] == ["refinement"]:
        refinement(fams)
    elif argv[:1] == ["sweep"]:
        sweep(fams)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
