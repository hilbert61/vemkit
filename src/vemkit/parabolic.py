"""The heat equation with the virtual element method (book Chapter 24).

Model problem on a polygonal domain with Dirichlet data on the whole
boundary::

    u_t - Delta u = f   in Omega x (0, T],
    u = g               on the boundary,
    u(0) = u_0.

Semi-discretization (book Section 24.1): stiffness matrix ``A`` of the
local forms of Chapter 3 (consistency plus stabilization), mass matrix
``M`` of the enhanced ``L^2`` projection plus a mass stabilization
scaled by ``tau_mass`` (book Section 11.6, ``LocalElement.mass``),
projected load ``F(t)_i = int f(t) Pi^0_k phi_i``. The system
``M U' + A U = F`` is integrated by the theta-scheme (book Section
24.2.2)::

    (M + theta dt A) U^n = (M - (1 - theta) dt A) U^{n-1}
                           + dt (theta F^n + (1 - theta) F^{n-1}),

``theta = 1`` backward Euler, ``theta = 1/2`` Crank-Nicolson,
``theta = 0`` explicit Euler (with the consistent mass matrix, so one
linear solve per step remains). The Dirichlet values at ``t_n`` are
imposed by elimination; the matrix of the reduced system is factorized
once.

The load is evaluated through a sparse matrix ``Q`` that maps the values
of ``f`` at the quadrature points of all elements to the global load
vector, ``F(t) = Q f(x_q, t)``, so a time step costs one evaluation of
``f`` and no element loop.

The largest eigenvalue of the pencil ``(A, M)`` on the interior
unknowns, which fixes the stability limit ``dt < 2 / lambda_max`` of
explicit Euler (book Proposition 24.5), is computed as the inverse of
the smallest eigenvalue of ``M x = mu A x`` by shift-invert at a negative
shift; this works also when ``M`` is singular (``mu = 0``, reported as
``lambda_max = inf``).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .assembly import assemble_global
from .dofs import GlobalDofs
from .local2d import LocalElement
from .problems import PoissonProblem, Solution
from .quadrature import region_rule
from .solve import DiscreteSolution, dirichlet_dofs, solve_poisson

__all__ = [
    "HeatMatrices",
    "HeatProblem",
    "HeatResult",
    "heat_matrices",
    "heat_polynomial_problem",
    "heat_sine_problem",
    "pencil_max_eigenvalue",
    "solve_heat",
]


# ---------------------------------------------------------------------------
# problems
# ---------------------------------------------------------------------------

class HeatProblem:
    """The heat equation with an exact solution.

    Parameters
    ----------
    solution_at : callable
        ``solution_at(t) -> Solution``: the exact solution at time ``t``
        (value, gradient, Hessian in space).
    time_derivative : callable
        ``time_derivative(x, t) -> (n,)``: ``u_t`` at points ``x``.
    name : str

    The source is ``f = u_t - Delta u``, the Dirichlet data and the
    initial value are those of the exact solution. Dirichlet conditions
    hold on the whole boundary.
    """

    def __init__(self, solution_at, time_derivative, name: str = "") -> None:
        self.solution_at = solution_at
        self.time_derivative = time_derivative
        self.name = name

    def exact(self, t: float) -> Solution:
        """Exact solution at time ``t``."""
        return self.solution_at(float(t))

    def f(self, x, t: float) -> np.ndarray:
        """Source ``u_t - Delta u`` at time ``t``."""
        x = np.asarray(x, dtype=float)
        return self.time_derivative(x, t) + self.exact(t).source(x)

    def g_dirichlet(self, x, t: float) -> np.ndarray:
        """Dirichlet data at time ``t``."""
        return self.exact(t).value(np.asarray(x, dtype=float))

    @staticmethod
    def dirichlet_faces(mesh) -> np.ndarray:
        """All boundary faces."""
        return np.asarray(mesh.bnd_face_list, dtype=np.int64)


def heat_sine_problem(decay: float = 1.0) -> HeatProblem:
    """``u = exp(-decay t) sin(pi x) sin(pi y)`` on the unit square.

    Zero on the boundary of the unit square;
    ``f = (2 pi^2 - decay) u``.
    """
    c = float(decay)
    pi = np.pi

    def at(t):
        e = np.exp(-c * t)

        def value(x):
            return e * np.sin(pi * x[:, 0]) * np.sin(pi * x[:, 1])

        def gradient(x):
            sx, sy = np.sin(pi * x[:, 0]), np.sin(pi * x[:, 1])
            cx, cy = np.cos(pi * x[:, 0]), np.cos(pi * x[:, 1])
            return e * pi * np.stack([cx * sy, sx * cy], axis=1)

        def hessian(x):
            sx, sy = np.sin(pi * x[:, 0]), np.sin(pi * x[:, 1])
            cx, cy = np.cos(pi * x[:, 0]), np.cos(pi * x[:, 1])
            h = np.empty((len(x), 2, 2))
            h[:, 0, 0] = h[:, 1, 1] = -pi ** 2 * sx * sy
            h[:, 0, 1] = h[:, 1, 0] = pi ** 2 * cx * cy
            return e * h

        return Solution("exp(-ct) sin(pi x) sin(pi y)", value, gradient,
                        hessian)

    def ut(x, t):
        return -c * at(t).value(x)

    return HeatProblem(at, ut, f"exp(-{c:g} t) sin(pi x) sin(pi y)")


def heat_polynomial_problem(sol: Solution, a: float = 1.0,
                            b: float = 1.0) -> HeatProblem:
    """``u = (a + b t) p(x)`` for a spatial solution ``p`` (patch test).

    When ``p`` is a polynomial of degree at most ``k``, the
    theta-scheme started from ``p`` reproduces ``u`` up to round-off
    (exact Ritz projection, exact mass and load forms on ``P_k``, load
    linear in time).
    """
    a, b = float(a), float(b)

    def at(t):
        s = a + b * t
        return Solution(f"({a:g} + {b:g} t) {sol.name}",
                        lambda x: s * sol.value(x),
                        lambda x: s * sol.gradient(x),
                        lambda x: s * sol.hessian(x))

    def ut(x, t):
        return b * sol.value(x)

    return HeatProblem(at, ut, f"({a:g} + {b:g} t) {sol.name}")


# ---------------------------------------------------------------------------
# matrices
# ---------------------------------------------------------------------------

@dataclass
class HeatMatrices:
    """Global matrices of the semi-discrete heat equation.

    Attributes
    ----------
    A, M : scipy.sparse.csr_matrix, shape (N, N)
        Stiffness and mass matrices.
    Q : scipy.sparse.csr_matrix, shape (N, n_q)
        Load operator: ``F = Q @ f(xq)``.
    xq : ndarray, shape (n_q, 2)
        Quadrature points of all elements.
    gdofs : GlobalDofs
    fixed, free : ndarray of int
        Dirichlet and interior unknowns.
    options : dict
        Options of the local forms.
    """

    A: sp.csr_matrix
    M: sp.csr_matrix
    Q: sp.csr_matrix
    xq: np.ndarray
    gdofs: GlobalDofs
    fixed: np.ndarray
    free: np.ndarray
    options: dict = field(default_factory=dict)

    def load(self, f, t: float) -> np.ndarray:
        """Load vector ``int f(t) Pi^0_k phi_i``."""
        return self.Q @ np.asarray(f(self.xq, t), dtype=float)


def heat_matrices(mesh, k: int, *, stab: str = "dofi",
                  projector: str = "nabla", tau: float = 1.0,
                  floor: float = 1.0, tau_mass: float = 1.0,
                  constant: str = "vertex_average",
                  quad_degree: int | None = None) -> HeatMatrices:
    """Assemble the stiffness and mass matrices and the load operator.

    Parameters
    ----------
    mesh : meshmanager.Mesh2D
    k : int
    stab, projector, tau, floor, constant
        As in ``LocalElement.stiffness`` and ``LocalElement``.
    tau_mass : float
        Factor of the mass stabilization (``LocalElement.mass``);
        ``0`` gives the unstabilized mass form, singular on elements
        with more degrees of freedom than ``dim P_k``.
    quad_degree : int, optional
        Degree of the element rule of the load (default ``2 k + 4``).
    """
    gdofs = GlobalDofs(mesh, k)
    deg = 2 * k + 4 if quad_degree is None else int(quad_degree)
    a_sys, m_sys = [], []
    rows, cols, vals, pts = [], [], [], []
    offset = 0
    for r in range(mesh.n_region()):
        el = LocalElement(mesh, r, k, constant=constant)
        g = gdofs.local_to_global(r)
        zero = np.zeros(el.n_dofs)
        a_sys.append((g, el.stiffness(stab=stab, projector=projector,
                                      tau=tau, floor=floor), zero))
        m_sys.append((g, el.mass(tau_mass), zero))
        x, w = region_rule(mesh, r, deg)
        lq = el.pi_zero_star.T @ (el.basis.values(x) * w[:, None]).T
        ii, jj = np.meshgrid(g, offset + np.arange(len(w)), indexing="ij")
        rows.append(ii.ravel())
        cols.append(jj.ravel())
        vals.append(lq.ravel())
        pts.append(x)
        offset += len(w)
    n = gdofs.n_dofs
    A, _ = assemble_global(a_sys, n)  # noqa: N806
    M, _ = assemble_global(m_sys, n)  # noqa: N806
    Q = sp.csr_matrix((np.concatenate(vals),  # noqa: N806
                       (np.concatenate(rows), np.concatenate(cols))),
                      shape=(n, offset))
    fixed = dirichlet_dofs(gdofs, np.asarray(mesh.bnd_face_list,
                                             dtype=np.int64))
    free = np.setdiff1d(np.arange(n), fixed)
    options = dict(stab=stab, projector=projector, tau=tau, floor=floor,
                   tau_mass=tau_mass, constant=constant,
                   quad_degree=quad_degree)
    return HeatMatrices(sp.csr_matrix(A), sp.csr_matrix(M), Q,
                        np.concatenate(pts), gdofs, fixed, free, options)


def pencil_max_eigenvalue(A, M, free=None) -> float:  # noqa: N803
    """Largest eigenvalue of ``A x = lambda M x`` on the unknowns ``free``.

    Computed as ``1 / mu_min`` with ``mu_min`` the smallest eigenvalue of
    ``M x = mu A x`` (``A`` symmetric positive definite on ``free``), by
    shift-invert at the negative shifts ``-s tr(M)/tr(A)``,
    ``s = 1e-6, 1e-10, 1e-14`` in turn until ARPACK converges (a nearly
    singular ``M`` has a cluster of small ``mu`` that a large shift
    cannot separate). Returns ``inf`` when ``mu_min`` vanishes to
    round-off (singular ``M``).
    """
    if free is not None:
        A = A[free][:, free]  # noqa: N806
        M = M[free][:, free]  # noqa: N806
    A = sp.csc_matrix(A)  # noqa: N806
    M = sp.csc_matrix(M)  # noqa: N806
    scale = A.diagonal().sum() / max(M.diagonal().sum(), 1e-300)
    if A.shape[0] <= 200:
        from scipy.linalg import eigh
        mu = eigh(M.toarray(), A.toarray(), eigvals_only=True)[0]
    else:
        mu = None
        for s in (1e-6, 1e-10, 1e-14):
            try:
                mu = spla.eigsh(M, k=1, M=A, sigma=-s / scale, which="LM",
                                ncv=40, maxiter=1000,
                                return_eigenvectors=False)[0]
                break
            except spla.ArpackNoConvergence:
                continue
        if mu is None:
            raise RuntimeError("eigsh did not converge at any shift")
    if mu <= 1e-12 / scale:
        return float("inf")
    return float(1.0 / mu)


# ---------------------------------------------------------------------------
# time stepping
# ---------------------------------------------------------------------------

@dataclass
class HeatResult:
    """Result of a theta-scheme run.

    Attributes
    ----------
    solution : DiscreteSolution
        Discrete solution at the final time (``compute_errors`` against
        ``problem.exact(t_final)``).
    t_final : float
    theta, dt : float
    n_steps : int
    energy : ndarray or None
        ``m_h(U^n, U^n)^(1/2)``, ``n = 0, ..., n_steps``, if recorded.
    info : dict
        ``n_dofs``, ``n_unknowns``, ``initial``, ``tau_mass``.
    """

    solution: DiscreteSolution
    t_final: float
    theta: float
    dt: float
    n_steps: int
    energy: np.ndarray | None = None
    info: dict = field(default_factory=dict)


def _initial_value(mesh, k, problem, mats, initial):
    """Degrees of freedom of the initial value."""
    gdofs = mats.gdofs
    if initial == "elliptic":
        opts = mats.options
        u0 = problem.exact(0.0)
        sol = solve_poisson(mesh, k, PoissonProblem(u0), stab=opts["stab"],
                            projector=opts["projector"], tau=opts["tau"],
                            floor=opts["floor"],
                            constant=opts["constant"])
        return sol.u.copy()
    if initial == "interpolant":
        u0 = problem.exact(0.0).value
        u = np.zeros(gdofs.n_dofs)
        for r in range(mesh.n_region()):
            el = LocalElement(mesh, r, k,
                              constant=mats.options["constant"])
            u[gdofs.local_to_global(r)] = el.dof_values(u0)
        return u
    raise ValueError("initial must be 'elliptic' or 'interpolant'")


def solve_heat(mesh, k: int, problem: HeatProblem, *, theta: float = 1.0,
               dt: float, n_steps: int, initial: str = "elliptic",
               record_energy: bool = False, mats: HeatMatrices | None = None,
               **options) -> HeatResult:
    """Integrate the heat equation with the theta-scheme.

    Parameters
    ----------
    mesh : meshmanager.Mesh2D
    k : int
    problem : HeatProblem
    theta : float in [0, 1]
        1 backward Euler, 1/2 Crank-Nicolson, 0 explicit Euler.
    dt : float
        Time step; the final time is ``n_steps * dt``.
    n_steps : int
    initial : {"elliptic", "interpolant"}
        ``"elliptic"``: discrete elliptic projection of ``u_0`` (VEM
        Poisson solution with source ``-Delta u_0`` and data ``u_0``,
        book Lemma 24.2 with the projected load); ``"interpolant"``:
        degrees of freedom of ``u_0``.
    record_energy : bool
        Store ``m_h(U^n, U^n)^(1/2)`` at every step.
    mats : HeatMatrices, optional
        Matrices from ``heat_matrices`` (reused across runs); otherwise
        assembled with ``options``.
    **options
        Passed to ``heat_matrices`` (``stab``, ``tau``, ``tau_mass``,
        ...).

    Returns
    -------
    HeatResult
    """
    theta = float(theta)
    if not 0.0 <= theta <= 1.0:
        raise ValueError("theta must lie in [0, 1]")
    if dt <= 0 or n_steps < 1:
        raise ValueError("dt must be positive and n_steps at least 1")
    if mats is None:
        mats = heat_matrices(mesh, k, **options)
    elif options:
        raise ValueError("give either mats or options, not both")
    A, M = mats.A, mats.M  # noqa: N806
    fixed, free = mats.fixed, mats.free
    xf = mats.gdofs.node_coords[fixed]
    lhs = (M + theta * dt * A).tocsr()
    rhs_m = (M - (1.0 - theta) * dt * A).tocsr()
    lu = spla.splu(lhs[free][:, free].tocsc())
    coupling = lhs[free][:, fixed]
    u = _initial_value(mesh, k, problem, mats, initial)
    f_old = mats.load(problem.f, 0.0)
    energy = [np.sqrt(max(u @ (M @ u), 0.0))] if record_energy else None
    t = 0.0
    for n in range(1, n_steps + 1):
        t = n * dt
        f_new = mats.load(problem.f, t)
        r = rhs_m @ u + dt * (theta * f_new + (1.0 - theta) * f_old)
        g = problem.g_dirichlet(xf, t)
        u_new = np.empty_like(u)
        u_new[fixed] = g
        u_new[free] = lu.solve(r[free] - coupling @ g)
        u, f_old = u_new, f_new
        if record_energy:
            energy.append(np.sqrt(max(u @ (M @ u), 0.0)))
    opts = dict(mats.options)
    sol = DiscreteSolution(mesh, k, mats.gdofs, u, 0.0, opts,
                           dict(n_dofs=mats.gdofs.n_dofs,
                                n_unknowns=len(free)))
    info = dict(n_dofs=mats.gdofs.n_dofs, n_unknowns=len(free),
                initial=initial, tau_mass=opts["tau_mass"])
    return HeatResult(sol, t, theta, float(dt), int(n_steps),
                      None if energy is None else np.array(energy), info)
