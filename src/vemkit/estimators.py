"""Residual a posteriori error estimator and adaptive loop (2D).

Book, Chapter 14, Sections 14.2 and 14.6. For the conforming virtual
element solution ``u_h`` of ``-Delta u = f``, the local estimator of an
element ``E`` with diameter ``h_E`` is

    eta_E^2 = h_E^2 ||f + Lap Pi u_h||_E^2
              + (1/2) sum_{e interior} h_E ||[grad Pi u_h . n]||_e^2
              + sum_{e Neumann} h_E ||g_N - grad Pi u_h . n||_e^2
              + S_E((I - Pi) u_h, (I - Pi) u_h),

where ``Pi = Pi^nabla_k`` and ``S_E`` is the stabilizing term of the
discrete form (same ``stab``, ``projector``, ``tau`` and ``floor`` as
the solver). The three groups are returned separately.

The adaptive loop solves, estimates, marks with the Dorfler criterion
and refines with ``meshmanager.refine.refine_polygonal``, which splits
a marked polygon around its centroid and reuses the hanging nodes left
by earlier refinements.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from meshmanager.refine import refine_polygonal

from .errors import compute_errors
from .quadrature import gauss_legendre, region_rule
from .solve import solve_poisson
from .stabilization import projector_matrix, stabilization_matrix

__all__ = [
    "AdaptiveStep",
    "EstimatorRecord",
    "adaptive_solve",
    "dorfler_mark",
    "max_collinear_run",
    "residual_estimator",
]


@dataclass
class EstimatorRecord:
    """Local contributions of the residual estimator.

    Attributes
    ----------
    eta_r, eta_j, eta_s : ndarray, shape (n_region,)
        Squares of the element residual, jump (and Neumann) and
        stabilization terms of each element.
    """

    eta_r: np.ndarray
    eta_j: np.ndarray
    eta_s: np.ndarray

    @property
    def eta2(self) -> np.ndarray:
        """Squared local estimators ``eta_E^2``."""
        return self.eta_r + self.eta_j + self.eta_s

    @property
    def eta(self) -> float:
        """Global estimator ``(sum eta_E^2)^(1/2)``."""
        return float(np.sqrt(self.eta2.sum()))

    def total(self, name: str) -> float:
        """Square root of the sum of one group (``r``, ``j`` or ``s``)."""
        return float(np.sqrt(getattr(self, f"eta_{name}").sum()))


def _face_normal(p0, p1) -> np.ndarray:
    t = p1 - p0
    n = np.array([t[1], -t[0]])
    return n / np.linalg.norm(n)


def residual_estimator(sol, problem, *, quad_degree: int | None = None
                       ) -> EstimatorRecord:
    """Residual estimator of a conforming discrete solution.

    Parameters
    ----------
    sol : vemkit.solve.DiscreteSolution
        Solution of ``solve_poisson``; its options give the
        stabilization of the estimator.
    problem : vemkit.problems.PoissonProblem
        Source and boundary data of the solved problem.
    quad_degree : int, optional
        Degree of the element rule for the residual (default
        ``2 k + 4``).

    Returns
    -------
    EstimatorRecord
    """
    mesh, k = sol.mesh, sol.k
    deg = 2 * k + 4 if quad_degree is None else int(quad_degree)
    opts = sol.options
    nr = mesh.n_region()
    eta_r, eta_j, eta_s = np.zeros(nr), np.zeros(nr), np.zeros(nr)
    elements, coeffs, diam = [], [], np.zeros(nr)
    for r in range(nr):
        el = sol.element(r)
        uh = sol.local_dofs(r)
        c = el.pi_nabla_star @ uh
        elements.append(el)
        coeffs.append(c)
        diam[r] = el.monomials.h
        x, w = region_rule(mesh, r, deg)
        res = (np.asarray(problem.f(x), dtype=float)
               + el.basis.laplacians(x) @ c)
        eta_r[r] = diam[r] ** 2 * (w @ res ** 2)
        v = uh - projector_matrix(el, opts.get("projector", "nabla")) @ uh
        s0 = stabilization_matrix(el, opts.get("stab", "dofi"),
                                  opts.get("floor", 1.0))
        eta_s[r] = max(0.0, opts.get("tau", 1.0) * float(v @ s0 @ v))

    s, wq = gauss_legendre(k + 1)               # exact for degree 2k + 1
    coords, fv, fr = mesh.coords, mesh.face_vrtx_array, mesh.face_regn_array
    neumann = set(np.asarray(problem.neumann_faces(mesh), dtype=np.int64))
    for f in range(mesh.n_face()):
        p0, p1 = coords[fv[f, 0]], coords[fv[f, 1]]
        length = np.linalg.norm(p1 - p0)
        x = p0 + s[:, None] * (p1 - p0)
        n = _face_normal(p0, p1)
        r0, r1 = int(fr[f, 0]), int(fr[f, 1])
        inner = [r for r in (r0, r1) if r >= 0]

        def flux(r, x=x, n=n):
            g = np.einsum("nps,p->ns", elements[r].basis.gradients(x),
                          coeffs[r])
            return g @ n

        if len(inner) == 2:
            jump = flux(inner[0]) - flux(inner[1])
            sq = length * (wq @ jump ** 2)
            for r in inner:
                eta_j[r] += 0.5 * diam[r] * sq
        elif f in neumann:
            r = inner[0]
            if np.dot(n, x.mean(axis=0) - mesh.coords_R(r)) < 0:
                n = -n
            res = problem.g_neumann(x, n) - flux(r, n=n)
            eta_j[r] += diam[r] * length * (wq @ res ** 2)
    return EstimatorRecord(eta_r, eta_j, eta_s)


def dorfler_mark(eta2, theta: float = 0.5) -> np.ndarray:
    """Smallest set of elements carrying a fraction ``theta`` of ``eta^2``.

    Parameters
    ----------
    eta2 : array_like
        Squared local estimators.
    theta : float
        Marking parameter in ``(0, 1]``.

    Returns
    -------
    ndarray of int
        Indices of the marked elements, largest contribution first.
    """
    if not 0.0 < theta <= 1.0:
        raise ValueError("theta must be in (0, 1]")
    e = np.asarray(eta2, dtype=float)
    order = np.argsort(-e, kind="stable")
    cum = np.cumsum(e[order])
    n = int(np.searchsorted(cum, theta * cum[-1] * (1.0 - 1e-12))) + 1
    return order[:min(n, e.size)]


def max_collinear_run(mesh, tol: float = 1e-10) -> int:
    """Largest number of collinear interior vertices on a side of a region.

    A vertex is collinear when its two edges in the region lie on one
    line (relative cross product below ``tol``); it is a hanging node of
    the polygon. Returns 0 for a mesh without such vertices.
    """
    best = 0
    for r in range(mesh.n_region()):
        csr = mesh.regn_vrtx_csr
        p = mesh.coords[csr.idx[csr.ptr[r]:csr.ptr[r + 1]]]
        prev, nxt = np.roll(p, 1, axis=0), np.roll(p, -1, axis=0)
        a, b = p - prev, nxt - p
        cross = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
        flat = cross <= tol * np.linalg.norm(a, axis=1) * \
            np.linalg.norm(b, axis=1)
        if flat.all():
            continue
        start = int(np.argmin(flat))
        run = 0
        for f in np.roll(flat, -start):
            run = run + 1 if f else 0
            best = max(best, run)
    return best


@dataclass
class AdaptiveStep:
    """One iteration of the adaptive loop."""

    iteration: int
    n_region: int
    n_dofs: int
    eta: float
    eta_r: float
    eta_j: float
    eta_s: float
    n_marked: int
    max_hanging: int
    h1_abs: float = float("nan")
    h1_rel: float = float("nan")
    effectivity: float = float("nan")


def adaptive_solve(mesh, k: int, problem, *, theta: float = 0.5,
                   max_dofs: int | None = None, max_iter: int = 30,
                   exact=None, quad_degree: int | None = None,
                   **options):
    """Adaptive loop: solve, estimate, mark (Dorfler), refine.

    Parameters
    ----------
    mesh : meshmanager.Mesh2D
        Initial mesh.
    k : int
    problem : vemkit.problems.PoissonProblem
    theta : float
        Dorfler parameter.
    max_dofs : int, optional
        Stop after the first solve with at least this many unknowns.
    max_iter : int
        Largest number of solves.
    exact : vemkit.problems.Solution, optional
        Exact solution; if given, every step records the error ``E_1``
        (with ``Pi^nabla_k u_h``) and the effectivity index
        ``eta / |u - Pi u_h|_{1,h}``.
    quad_degree : int, optional
        Degree of the element rules of the load, the estimator and the
        error.
    **options
        Options of ``solve_poisson`` (``stab``, ``tau``, ...).

    Returns
    -------
    steps : list of AdaptiveStep
    sol : vemkit.solve.DiscreteSolution
        Solution on the last mesh.
    """
    regn_level = vrtx_level = None
    steps = []
    for it in range(max_iter):
        sol = solve_poisson(mesh, k, problem, quad_degree=quad_degree,
                            **options)
        est = residual_estimator(sol, problem, quad_degree=quad_degree)
        step = AdaptiveStep(it, mesh.n_region(), sol.n_dofs, est.eta,
                            est.total("r"), est.total("j"), est.total("s"),
                            0, max_collinear_run(mesh))
        if exact is not None:
            e = compute_errors(sol, exact, quad_degree=quad_degree)
            step.h1_abs, step.h1_rel = e.h1_abs, e.h1_rel
            step.effectivity = est.eta / e.h1_abs if e.h1_abs > 0 else \
                float("inf")
        steps.append(step)
        last = it == max_iter - 1 or (max_dofs is not None
                                      and sol.n_dofs >= max_dofs)
        if last:
            break
        marked = dorfler_mark(est.eta2, theta)
        step.n_marked = int(marked.size)
        mesh, regn_level, vrtx_level, _ = refine_polygonal(
            mesh, marked, regn_level, vrtx_level)
    return steps, sol
