"""Solution of the 2D Poisson problem with the virtual element method.

The Dirichlet conditions are imposed strongly by elimination: the nodal
degrees of freedom on the Dirichlet faces take the values of ``g_D`` at
the nodes, and the reduced system on the remaining degrees of freedom,
symmetric and positive definite, is solved by a sparse direct method.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse.linalg as spla

from .assembly import assemble_global, neumann_load, poisson_local_systems
from .condensation import condense as condense_systems
from .condensation import n_skeleton
from .dofs import GlobalDofs
from .local2d import LocalElement

__all__ = [
    "DiscreteSolution",
    "dirichlet_dofs",
    "solve_local_systems",
    "solve_poisson",
    "solve_with_boundary_conditions",
]


def dirichlet_dofs(gdofs: GlobalDofs, faces) -> np.ndarray:
    """Sorted global indices of the nodal dofs on the given faces."""
    faces = np.asarray(faces, dtype=np.int64)
    if faces.size == 0:
        return np.zeros(0, dtype=np.int64)
    fv = gdofs.mesh.face_vrtx_array[faces].ravel()
    edge = [gdofs.edge_node(faces, q) for q in range(1, gdofs.k)]
    return np.unique(np.concatenate([fv, *edge]).astype(np.int64))


@dataclass
class DiscreteSolution:
    """Virtual element solution of a Poisson problem.

    Attributes
    ----------
    mesh : meshmanager.Mesh2D
    k : int
    gdofs : GlobalDofs
    u : ndarray, shape (N,)
        Global degrees of freedom.
    residual : float
        Euclidean norm of the residual of the reduced system, divided
        by the norm of its right-hand side (``resd`` of the C++ code).
    options : dict
        Options of the local forms (``stab``, ``projector``, ``tau``,
        ``floor``, ``constant``, ...).
    info : dict
        Size of the solved system: ``n_dofs`` (all unknowns),
        ``n_system`` (unknowns of the assembled system, the skeleton
        unknowns if condensed), ``n_unknowns`` (after removing the
        Dirichlet unknowns), ``nnz`` (nonzeros of the solved matrix),
        ``condensed`` (bool).
    """

    mesh: object
    k: int
    gdofs: GlobalDofs
    u: np.ndarray
    residual: float = 0.0
    options: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)

    @property
    def n_dofs(self) -> int:
        """Number of global degrees of freedom."""
        return self.gdofs.n_dofs

    def local_dofs(self, region: int) -> np.ndarray:
        """Degrees of freedom of the solution on a region."""
        return self.u[self.gdofs.local_to_global(region)]

    def element(self, region: int) -> LocalElement:
        """Local element of a region (with the solver's options)."""
        opts = self.options
        return LocalElement(
            self.mesh, region, self.k,
            constant=opts.get("constant", "vertex_average"),
            moment_basis=opts.get("moment_basis", "monomial"),
            projection_basis=opts.get("projection_basis", "monomial"))

    def projection(self, region: int, kind: str = "zero") -> np.ndarray:
        """Coefficients of ``Pi u_h`` on a region in the scaled monomials.

        ``kind="zero"``: the ``L^2`` projection ``Pi^0_k``;
        ``kind="nabla"``: the energy projection ``Pi^nabla_k``.
        """
        el = self.element(region)
        if kind == "zero":
            return el.pi_zero_star @ self.local_dofs(region)
        if kind == "nabla":
            return el.pi_nabla_star @ self.local_dofs(region)
        raise ValueError(f"unknown projection {kind!r}")

    def vertex_values(self) -> np.ndarray:
        """Values of ``u_h`` at the mesh vertices."""
        return self.u[:self.mesh.n_vertex()]


def solve_poisson(mesh, k: int, problem, *, stab: str = "dofi",
                  projector: str = "nabla", tau: float = 1.0,
                  floor: float = 1.0, constant: str = "vertex_average",
                  quad_degree: int | None = None,
                  condense: bool = False, moment_basis: str = "monomial",
                  projection_basis: str = "monomial") -> DiscreteSolution:
    """Solve ``-Delta u = f`` with the conforming VEM of degree ``k``.

    Parameters
    ----------
    mesh : meshmanager.Mesh2D
    k : int
    problem : vemkit.problems.PoissonProblem
        Source and boundary data. At least one boundary face must carry
        a Dirichlet condition.
    stab, projector, tau, floor, constant, quad_degree
        As in ``assemble_poisson``.
    condense : bool
        Eliminate the interior moments by static condensation
        (``vemkit.condensation``); the solution is the same up to
        round-off.
    moment_basis, projection_basis : {"monomial", "orthonormal"}
        As in ``LocalElement``.

    Returns
    -------
    DiscreteSolution
    """
    options = dict(stab=stab, projector=projector, tau=tau, floor=floor,
                   constant=constant, moment_basis=moment_basis,
                   projection_basis=projection_basis)
    gdofs = GlobalDofs(mesh, k)
    systems = poisson_local_systems(mesh, k, problem.f, gdofs,
                                    quad_degree=quad_degree, **options)
    u, res, info = solve_local_systems(mesh, gdofs, systems, problem,
                                       condense)
    return DiscreteSolution(mesh, k, gdofs, u, res, options, info)


def solve_local_systems(mesh, gdofs: GlobalDofs, local_systems, problem,
                        condense: bool = False):
    """Assemble (or condense) the local systems and solve.

    Returns
    -------
    u : ndarray, shape (N,)
    residual : float
    info : dict
        As ``DiscreteSolution.info``.
    """
    ns = n_skeleton(mesh, gdofs.k)
    if condense and ns < gdofs.n_dofs:
        cs = condense_systems(local_systems, ns, gdofs.n_dofs)
        us, res, stats = solve_with_boundary_conditions(
            mesh, cs.K, cs.F, gdofs, problem)
        u = cs.recover(us)
    else:
        condense = False
        K, F = assemble_global(local_systems, gdofs.n_dofs)  # noqa: N806
        u, res, stats = solve_with_boundary_conditions(mesh, K, F, gdofs,
                                                       problem)
    info = dict(n_dofs=gdofs.n_dofs, condensed=condense, **stats)
    return u, res, info


def solve_with_boundary_conditions(mesh, K, F, gdofs,  # noqa: N803
                                   problem):
    """Impose the boundary conditions and solve a global system.

    Neumann faces add ``int_F g_N v`` to ``F``; the nodal dofs of the
    Dirichlet faces are eliminated. The reduced system (symmetric or
    not) is solved by a sparse direct method. ``K`` may be the full
    system or the condensed skeleton system (its first ``n`` unknowns).

    Returns
    -------
    u : ndarray, shape (n,)
        ``n = K.shape[0]``.
    residual : float
        Relative residual of the reduced system.
    stats : dict
        ``n_system``, ``n_unknowns``, ``nnz``.
    """
    n = K.shape[0]
    d_faces = problem.dirichlet_faces(mesh)
    if len(d_faces) == 0:
        raise ValueError("pure Neumann problems are not supported; "
                         "select at least one Dirichlet face")
    F = np.array(F[:n], dtype=float)  # noqa: N806
    n_faces = problem.neumann_faces(mesh)
    if len(n_faces):
        F += neumann_load(  # noqa: N806
            mesh, gdofs, n_faces, problem.g_neumann)[:n]
    fixed = dirichlet_dofs(gdofs, d_faces)
    u = np.zeros(n)
    u[fixed] = problem.g_dirichlet(gdofs.node_coords[fixed])
    free = np.setdiff1d(np.arange(n), fixed)
    rhs = F[free] - K[free][:, fixed] @ u[fixed]
    A = K[free][:, free].tocsc()  # noqa: N806
    u[free] = spla.spsolve(A, rhs)
    nrm = np.linalg.norm(rhs)
    res = np.linalg.norm(A @ u[free] - rhs)
    stats = dict(n_system=n, n_unknowns=len(free), nnz=int(A.nnz))
    return u, (res / nrm if nrm > 0 else res), stats
