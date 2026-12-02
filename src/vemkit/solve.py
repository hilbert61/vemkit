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

from .assembly import assemble_poisson, neumann_load
from .dofs import GlobalDofs
from .local2d import LocalElement

__all__ = [
    "DiscreteSolution",
    "dirichlet_dofs",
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
        ``floor``, ``constant``).
    """

    mesh: object
    k: int
    gdofs: GlobalDofs
    u: np.ndarray
    residual: float = 0.0
    options: dict = field(default_factory=dict)

    @property
    def n_dofs(self) -> int:
        """Number of global degrees of freedom."""
        return self.gdofs.n_dofs

    def local_dofs(self, region: int) -> np.ndarray:
        """Degrees of freedom of the solution on a region."""
        return self.u[self.gdofs.local_to_global(region)]

    def element(self, region: int) -> LocalElement:
        """Local element of a region (with the solver's options)."""
        return LocalElement(self.mesh, region, self.k,
                            constant=self.options.get(
                                "constant", "vertex_average"))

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
                  quad_degree: int | None = None) -> DiscreteSolution:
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

    Returns
    -------
    DiscreteSolution
    """
    options = dict(stab=stab, projector=projector, tau=tau, floor=floor,
                   constant=constant)
    K, F, gdofs = assemble_poisson(  # noqa: N806
        mesh, k, problem.f, quad_degree=quad_degree, **options)
    u, res = solve_with_boundary_conditions(mesh, K, F, gdofs, problem)
    return DiscreteSolution(mesh, k, gdofs, u, res, options)


def solve_with_boundary_conditions(mesh, K, F, gdofs,  # noqa: N803
                                   problem):
    """Impose the boundary conditions and solve the global system.

    Neumann faces add ``int_F g_N v`` to ``F``; the nodal dofs of the
    Dirichlet faces are eliminated. The reduced system (symmetric or
    not) is solved by a sparse direct method.

    Returns
    -------
    u : ndarray, shape (N,)
    residual : float
        Relative residual of the reduced system.
    """
    d_faces = problem.dirichlet_faces(mesh)
    if len(d_faces) == 0:
        raise ValueError("pure Neumann problems are not supported; "
                         "select at least one Dirichlet face")
    n_faces = problem.neumann_faces(mesh)
    if len(n_faces):
        F = F + neumann_load(mesh, gdofs, n_faces,  # noqa: N806
                             problem.g_neumann)
    fixed = dirichlet_dofs(gdofs, d_faces)
    u = np.zeros(gdofs.n_dofs)
    u[fixed] = problem.g_dirichlet(gdofs.node_coords[fixed])
    free = np.setdiff1d(np.arange(gdofs.n_dofs), fixed)
    rhs = F[free] - K[free][:, fixed] @ u[fixed]
    A = K[free][:, free].tocsc()  # noqa: N806
    u[free] = spla.spsolve(A, rhs)
    nrm = np.linalg.norm(rhs)
    res = np.linalg.norm(A @ u[free] - rhs)
    return u, (res / nrm if nrm > 0 else res)
