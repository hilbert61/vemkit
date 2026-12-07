"""Chapter 7, Section 7.2: choosing the stabilization.

Usage::

    python run_stabilization.py compare
    python run_stabilization.py tau
    python run_stabilization.py coefficients

``compare``: exact solution sin(2 pi x) sin(2 pi y) with Dirichlet
conditions (Section 5.7), Voronoi and octagon meshes of Section 5.7 with
``n = 4, 8, 16, 32``, k = 1 .. 4, the three stabilizations ``dofi``,
``diagonal`` and ``boundary`` combined with the two projectors
``nabla`` (I - Pi^nabla) and ``zero`` (I - Pi^0). One CSV file per
family, stabilization, projector and degree:
``output/stab_<family>_<stab>_<projector>_k<k>.csv``.

``tau``: the same problem on the Voronoi mesh with ``n = 16``, k = 1, 2,
3, stabilization ``dofi`` on I - Pi^nabla multiplied by
``tau = 10**-4 .. 10**4``. Output ``output/tau.txt`` with the relative
errors and the condition number of the global matrix (Dirichlet
unknowns removed, ``vemkit.diagnostics.global_condition_number``).

``coefficients``: ``-div(K grad u) = f`` on the uniform squares with
``n = 8, 16, 32, 64`` (aligned with the line x = 1/2), k = 1, 2, 3,
stabilization ``dofi`` on I - Pi^nabla, scaled by the mean of
tr(K)/2 on each element (``stab_scaling = "trace"``, default) or not
scaled (``"none"``). Two cases:

- ``jump``: K = 1 for x < 1/2 and K = 10**4 for x > 1/2, exact solution
  u = sin(2 pi x) sin(2 pi y) / K(x), which is continuous with a
  continuous flux K grad u . n across x = 1/2, and f = 8 pi**2
  sin(2 pi x) sin(2 pi y) on both sides;
- ``aniso``: K = diag(1, 10**-3), exact solution sin(2 pi x)
  sin(2 pi y).

The relative errors E_1 and E_0 (projections as in
``vemkit.errors.compute_errors``) are computed separately on the
elements with x < 1/2 and on those with x > 1/2, each relative to the
exact solution on the same half, because the two halves of the jump
solution differ by the factor 10**4. Output ``output/coef_<case>.txt``.
"""

import platform
import sys
import time
from pathlib import Path

import meshmanager
import numpy as np
import scipy
from meshes import section57
from meshmanager.generators import quad_mesh

import vemkit
from vemkit.coefficients import Tensor, constant_tensor
from vemkit.diagnostics import global_condition_number
from vemkit.elliptic import solve_elliptic
from vemkit.errors import compute_errors, write_csv
from vemkit.problems import EllipticProblem, PoissonProblem, Solution, solution
from vemkit.quadrature import region_rule
from vemkit.solve import solve_poisson

OUT = Path(__file__).parent / "output"
SIZES = (4, 8, 16, 32)
STABS = ("dofi", "diagonal", "boundary")
PROJECTORS = ("nabla", "zero")
TAUS = tuple(10.0 ** e for e in range(-4, 5))
JUMP = 1e4
COEF_SIZES = (8, 16, 32, 64)


def versions() -> str:
    """Return a line with the versions of the software."""
    return (f"python {platform.python_version()}, numpy {np.__version__}, "
            f"scipy {scipy.__version__}, vemkit {vemkit.__version__}, "
            f"meshmanager {meshmanager.__version__}")


def compare():
    """Stabilizations and projectors on two families."""
    u = solution(3)
    for fam in ("voronoi", "octagons"):
        meshes = [section57(fam, n) for n in SIZES]
        for stab in STABS:
            for proj in PROJECTORS:
                t0 = time.perf_counter()
                for k in (1, 2, 3, 4):
                    records = [compute_errors(
                        solve_poisson(m, k, PoissonProblem(u), stab=stab,
                                      projector=proj), u) for m in meshes]
                    write_csv(OUT / f"stab_{fam}_{stab}_{proj}_k{k}.csv",
                              records)
                print(f"compare {fam} {stab} {proj}: "
                      f"{time.perf_counter() - t0:.1f} s", flush=True)
    (OUT / "config_compare.txt").write_text(
        f"{versions()}\nsolution {u.name}\nsizes {SIZES}\n")


def tau():
    """Sweep of the stabilization factor."""
    u = solution(3)
    mesh = section57("voronoi", 16)
    lines = ["# tau sweep: Voronoi mesh n = 16, stab dofi on I - Pi^nabla",
             f"# {versions()}", "tau k ndofs E1_rel E0_rel cond"]
    for k in (1, 2, 3):
        for t in TAUS:
            prob = PoissonProblem(u)
            sol = solve_poisson(mesh, k, prob, tau=t)
            e = compute_errors(sol, u)
            cond = global_condition_number(mesh, k, prob, tau=t)
            lines.append(f"{t:g} {k} {sol.n_dofs} {e.h1_rel:.6e} "
                         f"{e.l2_rel:.6e} {cond:.6e}")
            print(lines[-1], flush=True)
    (OUT / "tau.txt").write_text("\n".join(lines) + "\n")


def _kx(x):
    return np.where(np.asarray(x, dtype=float)[:, 0] < 0.5, 1.0, JUMP)


def jump_tensor() -> Tensor:
    """K = 1 for x < 1/2, K = JUMP for x > 1/2 (times the identity)."""
    def value(x):
        k = _kx(x)
        out = np.zeros((len(k), 2, 2))
        out[:, 0, 0] = out[:, 1, 1] = k
        return out
    return Tensor(f"jump 1 | {JUMP:g} at x = 1/2", value,
                  lambda x: np.zeros((len(np.asarray(x)), 2)))


def jump_solution() -> Solution:
    """Return u = sin(2 pi x) sin(2 pi y) / K(x)."""
    base = solution(3)

    def scale(x):
        return 1.0 / _kx(x)
    return Solution(
        "sin(2 pi x) sin(2 pi y) / K(x)",
        lambda x: base.value(x) * scale(x),
        lambda x: base.gradient(x) * scale(x)[:, None],
        lambda x: base.hessian(x) * scale(x)[:, None, None])


def half_errors(sol, exact, left: bool):
    """Relative E_1 and E_0 on the elements of one half of the square.

    Same projections and quadrature as ``compute_errors``: E_1 with
    Pi^nabla_k, E_0 with Pi^0_k, rule of degree 2k + 4; the elements
    are selected by the abscissa of their centroid.
    """
    mesh, k = sol.mesh, sol.k
    xc = mesh.regn_coords_array[:, 0]
    e0 = n0 = e1 = n1 = 0.0
    for r in np.flatnonzero((xc < 0.5) == left):
        el = sol.element(r)
        x, w = region_rule(mesh, r, 2 * k + 4)
        uh = sol.local_dofs(r)
        u, gu = exact.value(x), exact.gradient(x)
        d0 = u - el.basis.values(x) @ (el.pi_zero_star @ uh)
        d1 = gu - np.einsum("nps,p->ns", el.basis.gradients(x),
                            el.pi_nabla_star @ uh)
        e0 += w @ d0 ** 2
        n0 += w @ u ** 2
        e1 += w @ (d1 ** 2).sum(axis=1)
        n1 += w @ (gu ** 2).sum(axis=1)
    return float(np.sqrt(e1 / n1)), float(np.sqrt(e0 / n0))


def coefficients():
    """Scaled and unscaled stabilization with jumping or anisotropic K."""
    cases = {
        "jump": EllipticProblem(jump_solution(), diffusion=jump_tensor()),
        "aniso": EllipticProblem(
            solution(3),
            diffusion=constant_tensor([[1.0, 0.0], [0.0, 1e-3]],
                                      name="diag(1, 1e-3)")),
    }
    meshes = [quad_mesh(n) for n in COEF_SIZES]
    for case, prob in cases.items():
        lines = [f"# {case}: K = {prob.diffusion.name}, "
                 f"u = {prob.exact.name}; uniform squares, stab dofi on "
                 "I - Pi^nabla", f"# {versions()}",
                 "scaling k n ndofs h_max E1_left E0_left E1_right "
                 "E0_right"]
        t0 = time.perf_counter()
        for scaling in ("trace", "none"):
            for k in (1, 2, 3):
                for n, m in zip(COEF_SIZES, meshes, strict=True):
                    sol = solve_elliptic(m, k, prob, stab_scaling=scaling)
                    el1, el0 = half_errors(sol, prob.exact, True)
                    er1, er0 = half_errors(sol, prob.exact, False)
                    lines.append(f"{scaling} {k} {n} {sol.n_dofs} "
                                 f"{m.h_max():.6e} {el1:.6e} {el0:.6e} "
                                 f"{er1:.6e} {er0:.6e}")
                    print(case, lines[-1], flush=True)
        (OUT / f"coef_{case}.txt").write_text("\n".join(lines) + "\n")
        print(f"coefficients {case}: {time.perf_counter() - t0:.1f} s",
              flush=True)


def main(argv):
    """Dispatch on the first argument."""
    OUT.mkdir(exist_ok=True)
    jobs = {"compare": compare, "tau": tau, "coefficients": coefficients}
    if len(argv) != 1 or argv[0] not in jobs:
        raise SystemExit(__doc__)
    jobs[argv[0]]()


if __name__ == "__main__":
    main(sys.argv[1:])
