"""Chapter 7, Section 7.3: conditioning of the global matrix.

Usage::

    python run_conditioning.py h
    python run_conditioning.py k
    python run_conditioning.py small_edges

The matrix is the global stiffness matrix of the Poisson problem with
the Dirichlet unknowns removed (``vemkit.diagnostics.reduced_matrix``),
stabilization ``dofi`` on I - Pi^nabla, and its condition number is
the ratio of the largest to the smallest eigenvalue
(``vemkit.diagnostics.global_condition_number``). Four variants:

- ``monomial``: scaled monomials for the moments and the projections
  (the default of vemkit);
- ``orthonormal``: orthonormal polynomials for both
  (``moment_basis = projection_basis = "orthonormal"``);
- ``monomial-condensed``, ``orthonormal-condensed``: the same, after
  static condensation of the interior moments.

``h``: uniform squares with ``n = 4, 8, 16, 32``, k = 1 .. 5; output
``output/cond_h.txt``.

``k``: the Voronoi mesh of Section 5.7 with ``n = 16`` (256 cells),
k = 1 .. 5; output ``output/cond_k.txt``.

``small_edges``: the small-edge meshes of Section 7.1 with ``n = 8``
and ``eps = 10**-1 .. 10**-8``, k = 1, 2, 3, monomial basis, with the
three stabilizations ``dofi``, ``diagonal`` and ``boundary``; output
``output/cond_small_edges.txt``.
"""

import platform
import sys
import time
from pathlib import Path

import meshmanager
import numpy as np
import scipy
from meshes import SWEEP, build, section57
from meshmanager.generators import quad_mesh

import vemkit
from vemkit.diagnostics import global_condition_number
from vemkit.problems import PoissonProblem, solution

OUT = Path(__file__).parent / "output"
VARIANTS = {
    "monomial": (dict(), False),
    "orthonormal": (dict(moment_basis="orthonormal",
                         projection_basis="orthonormal"), False),
    "monomial-condensed": (dict(), True),
    "orthonormal-condensed": (dict(moment_basis="orthonormal",
                                   projection_basis="orthonormal"), True),
}


def versions() -> str:
    """Return a line with the versions of the software."""
    return (f"python {platform.python_version()}, numpy {np.__version__}, "
            f"scipy {scipy.__version__}, vemkit {vemkit.__version__}, "
            f"meshmanager {meshmanager.__version__}")


def cond(mesh, k, variant, **extra):
    """Condition number of the reduced global matrix."""
    opts, condensed = VARIANTS[variant]
    prob = PoissonProblem(solution(3))
    return global_condition_number(mesh, k, prob, condense_interior=condensed,
                                   **opts, **extra)


def run_h():
    """Condition number against h on uniform squares."""
    lines = ["# uniform squares, stab dofi on I - Pi^nabla",
             f"# {versions()}", "variant k n h_max cond"]
    for n in (4, 8, 16, 32):
        m = quad_mesh(n)
        for k in range(1, 6):
            t0 = time.perf_counter()
            for variant in VARIANTS:
                c = cond(m, k, variant)
                lines.append(f"{variant} {k} {n} {m.h_max():.6e} {c:.6e}")
                print(lines[-1], flush=True)
            print(f"  n={n} k={k}: {time.perf_counter() - t0:.1f} s",
                  flush=True)
    (OUT / "cond_h.txt").write_text("\n".join(lines) + "\n")


def run_k():
    """Condition number against k on a Voronoi mesh."""
    m = section57("voronoi", 16)
    lines = ["# Voronoi mesh of Section 5.7, n = 16 (256 cells), "
             "stab dofi on I - Pi^nabla", f"# {versions()}",
             "variant k cond"]
    for k in range(1, 6):
        for variant in VARIANTS:
            c = cond(m, k, variant)
            lines.append(f"{variant} {k} {c:.6e}")
            print(lines[-1], flush=True)
    (OUT / "cond_k.txt").write_text("\n".join(lines) + "\n")


def run_small_edges():
    """Condition number on the small-edge meshes of Section 7.1."""
    lines = ["# small-edge meshes, n = 8, monomial basis, projector "
             "I - Pi^nabla", f"# {versions()}", "eps stab k cond"]
    for eps in SWEEP["small_edges"]:
        m = build("small_edges", 8, eps)
        for stab in ("dofi", "diagonal", "boundary"):
            for k in (1, 2, 3):
                c = cond(m, k, "monomial", stab=stab)
                lines.append(f"{eps:g} {stab} {k} {c:.6e}")
                print(lines[-1], flush=True)
    (OUT / "cond_small_edges.txt").write_text("\n".join(lines) + "\n")


def main(argv):
    """Dispatch on the first argument."""
    OUT.mkdir(exist_ok=True)
    jobs = {"h": run_h, "k": run_k, "small_edges": run_small_edges}
    if len(argv) != 1 or argv[0] not in jobs:
        raise SystemExit(__doc__)
    jobs[argv[0]]()


if __name__ == "__main__":
    main(sys.argv[1:])
