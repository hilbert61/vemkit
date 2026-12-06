"""Chapter 5, Section 5.7: patch test and convergence study.

Usage::

    python run_tests.py patch
    python run_tests.py patch-reversed
    python run_tests.py convergence FAMILY [FAMILY ...]
    python run_tests.py general

``patch``: for k = 1 .. 4 and the level-0 mesh (n = 4) of each family,
the exact solution is a random polynomial of degree k
(``vemkit.problems.polynomial_solution(k, seed=0)``), with Dirichlet
conditions on the sides x = 0 and y = 0 and Neumann conditions on the
sides x = 1 and y = 1. The relative errors E_1, E_0 and E_inf are
written to ``output/patch_test.txt``.

``patch-reversed``: the same test for k = 3 and 4, with a deliberate
error in the local-to-global map: the edge nodes are never reversed
(Section 5.4). Output: ``output/patch_test_reversed.txt``.

``convergence``: the exact solution is sin(2 pi x) sin(2 pi y) with
Dirichlet conditions on the whole boundary; k = 1 .. 4 and the five
levels of each family. One CSV file per family and degree is written to
``output/conv_<family>_k<k>.csv`` (columns of ``vemkit.errors``).

``general``: Section 5.8. The problem -div(K grad u) + b . grad u
+ c u = f with K = [[1 + y^2, -x y], [-x y, 1 + x^2]] (tensor flag 4),
b = (-2 y^2 - x + 1, 3 x^2 - 2 y + 3) and c = x^2 + y^3 + 1 (problem
flag 3 with vx = vy = 1), exact solution sin(2 pi x) sin(2 pi y),
Dirichlet conditions, Voronoi family, k = 1 .. 4, with
``vemkit.elliptic.solve_elliptic`` and its defaults (gradient
projection in diffusion and advection, stabilization scaled by the
mean of tr(K)/2, no reaction stabilization). Output:
``output/general_voronoi_k<k>.csv``.

Every Poisson run uses the defaults of ``vemkit.solve.solve_poisson``: the
stabilization (D1)-(D3) Euclidean product (``dofi``), the energy
projection in the stabilization, the vertex average as constant
condition, quadrature degree 2k + 4, no condensation; and the
defaults of ``vemkit.errors.compute_errors``: E_0 with Pi^0_k, E_1
with Pi^nabla_k.
"""

import platform
import sys
import time
from pathlib import Path

import meshmanager
import numpy as np
import scipy
from meshes import FAMILIES, LEVELS, build

import vemkit
from vemkit.errors import compute_errors, write_csv
from vemkit.problems import PoissonProblem, polynomial_solution, solution
from vemkit.solve import solve_poisson

OUT = Path(__file__).parent / "output"
DEGREES = (1, 2, 3, 4)


def versions() -> str:
    """Return a line with the versions of the software."""
    return (f"python {platform.python_version()}, numpy {np.__version__}, "
            f"scipy {scipy.__version__}, vemkit {vemkit.__version__}, "
            f"meshmanager {meshmanager.__version__}")


def dirichlet_left_bottom(mid):
    """Select the boundary faces on x = 0 and y = 0."""
    mid = np.asarray(mid)
    return (mid[:, 0] < 1e-12) | (mid[:, 1] < 1e-12)


def patch():
    """Run the patch test and write output/patch_test.txt."""
    lines = ["# patch test: relative errors, level-0 meshes (n = 4),",
             "# Dirichlet on x = 0 and y = 0, Neumann on x = 1 and y = 1",
             f"# {versions()}",
             "family k ndofs E1_rel E0_rel Einf_rel"]
    for fam in FAMILIES:
        mesh = build(fam, 0)
        for k in DEGREES:
            u = polynomial_solution(k, seed=0)
            sol = solve_poisson(mesh, k, PoissonProblem(
                u, dirichlet=dirichlet_left_bottom))
            e = compute_errors(sol, u)
            lines.append(f"{fam} {k} {sol.n_dofs} {e.h1_rel:.3e} "
                         f"{e.l2_rel:.3e} {e.li_rel:.3e}")
            print(lines[-1], flush=True)
    (OUT / "patch_test.txt").write_text("\n".join(lines) + "\n")


def patch_reversed():
    """Patch test with the orientation of the edges ignored."""
    from vemkit.dofs import GlobalDofs, LocalDofs

    def wrong_map(self, region):
        loc = LocalDofs(self.mesh, region, self.k)
        out = np.empty(loc.n_dofs, dtype=np.int64)
        out[:loc.n_vertex] = loc.vertices
        for e, f in enumerate(loc.faces):
            levels = np.arange(1, self.k)              # never reversed
            out[loc.edge_node_dofs(e)] = self.edge_node(f, levels)
        out[loc.interior_dofs()] = [self.interior(region, a)
                                    for a in range(loc.n_interior)]
        return out

    GlobalDofs.local_to_global = wrong_map
    lines = ["# patch test with the edge orientation ignored",
             f"# {versions()}", "family k E1_rel E0_rel Einf_rel"]
    for fam in FAMILIES:
        mesh = build(fam, 0)
        for k in (3, 4):
            u = polynomial_solution(k, seed=0)
            sol = solve_poisson(mesh, k, PoissonProblem(
                u, dirichlet=dirichlet_left_bottom))
            e = compute_errors(sol, u)
            lines.append(f"{fam} {k} {e.h1_rel:.3e} {e.l2_rel:.3e} "
                         f"{e.li_rel:.3e}")
            print(lines[-1], flush=True)
    (OUT / "patch_test_reversed.txt").write_text("\n".join(lines) + "\n")


def convergence(families):
    """Run the convergence study for the given families."""
    u = solution(3)
    for fam in families:
        meshes = [build(fam, lev) for lev in LEVELS]
        for k in DEGREES:
            t0 = time.perf_counter()
            records = []
            for mesh in meshes:
                sol = solve_poisson(mesh, k, PoissonProblem(u))
                records.append(compute_errors(sol, u))
            name = OUT / f"conv_{fam}_k{k}.csv"
            write_csv(name, records)
            print(f"{fam} k={k}: {time.perf_counter() - t0:.1f} s, "
                  f"wrote {name.name}", flush=True)
    (OUT / f"config_{'_'.join(families)}.txt").write_text(
        f"{versions()}\nsolution {u.name}\n")


def general():
    """Run the general elliptic problem on the Voronoi family."""
    from vemkit.coefficients import permeability, reaction, velocity
    from vemkit.elliptic import solve_elliptic
    from vemkit.problems import EllipticProblem

    u = solution(3)
    prob = EllipticProblem(u, diffusion=permeability(4),
                           advection=velocity(3, 1.0, 1.0),
                           reaction=reaction(3))
    meshes = [build("voronoi", lev) for lev in LEVELS]
    for k in DEGREES:
        records = [compute_errors(solve_elliptic(m, k, prob), u)
                   for m in meshes]
        write_csv(OUT / f"general_voronoi_k{k}.csv", records)
        print(f"general k={k} done", flush=True)
    (OUT / "config_general.txt").write_text(
        f"{versions()}\nsolution {u.name}\nK {prob.diffusion.name}\n"
        f"b {prob.advection.name}\nc {prob.reaction.name}\n")


def main(argv):
    """Dispatch on the first argument."""
    OUT.mkdir(exist_ok=True)
    if argv[:1] == ["patch"]:
        patch()
    elif argv[:1] == ["patch-reversed"]:
        patch_reversed()
    elif argv[:1] == ["general"]:
        general()
    elif argv[:1] == ["convergence"] and len(argv) > 1:
        convergence(argv[1:])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
