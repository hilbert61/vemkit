"""Nonconforming virtual element method in two dimensions.

Book, Chapter 13. The local space of degree ``k`` on a polygon ``E`` is

    V_k^nc(E) = { v in H^1(E) : Lap v in P_{k-2}(E),
                  grad v . n in P_{k-1}(e) on every edge e },

with the degrees of freedom

- (N1) the edge moments ``(1/|e|) int_e v m^e_beta``, ``beta = 0..k-1``,
  where ``m^e_beta(x) = ((x - x_e) . t_e / h_e)^beta``, ``x_e`` is the
  midpoint and ``t_e`` the unit tangent of the mesh face, oriented from
  its first to its second vertex (so that the two regions sharing an
  edge use the same monomials);
- (N2) the interior moments ``(1/|E|) int_E v m_alpha``,
  ``|alpha| <= k - 2``, against the scaled monomials of ``E``.

Local numbering: the edge moments of local edge ``e`` are
``k e + beta`` (edge ``e`` joins local vertices ``e`` and ``e + 1``),
then the interior moments ``k n + alpha``. Global numbering: the moment
``beta`` of face ``F`` is ``k F + beta``; the interior moment ``alpha``
of region ``E`` is ``k nF + nR alpha + E``.

The energy projection uses Green's formula (``eq:ncf-green``): the
normal derivative of a polynomial of degree ``k`` is written in the edge
monomials, and its integral against ``v`` is a combination of the edge
moments. The constant is fixed by the boundary mean for ``k = 1`` and by
the cell mean for ``k >= 2`` (``eq:ncf-constant-condition``).

Local forms:

- ``K = pi_nabla_star^T G~ pi_nabla_star + tau (I - P)^T (I - P)``, with
  ``P = pi_nabla`` (dofi stabilization);
- load ``int_E f Pi^0_k phi_i`` with the enhanced ``L^2`` projection
  (default), or, in the original space, ``int_E f Pi^0_{k-2} phi_i`` for
  ``k >= 2`` and ``int_E f Pi^nabla_1 phi_i`` for ``k = 1``.

The Dirichlet condition is imposed on the edge moments of the boundary
faces (the moments of ``g_D``); the Neumann data enter through their
``L^2(e)`` projection onto ``P_{k-1}(e)``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
import scipy.sparse.linalg as spla
import scipy.special

from .assembly import assemble_global
from .errors import ErrorRecord
from .polynomials import ScaledMonomials, n_poly
from .quadrature import gauss_legendre, gram_matrix, region_rule

__all__ = [
    "EDGE_BASES",
    "NCDiscreteSolution",
    "NCGlobalDofs",
    "NCLocalElement",
    "compute_errors_nc",
    "edge_moments",
    "solve_poisson_nc",
]


def _check_degree(k: int) -> int:
    k = int(k)
    if k < 1:
        raise ValueError(f"degree must be >= 1, got {k}")
    return k


def _edge_frame(p0, p1):
    """Midpoint, length and unit tangent of the segment ``p0 -> p1``."""
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    t = p1 - p0
    length = float(np.linalg.norm(t))
    return 0.5 * (p0 + p1), length, t / length


EDGE_BASES = ("monomial", "legendre")


def _edge_monomials(x, mid, length, tangent, k: int,
                    basis: str = "monomial") -> np.ndarray:
    """Edge polynomials of degree ``< k``; shape ``(len(x), k)``.

    ``basis="monomial"``: ``m^e_beta = s^beta`` with
    ``s = (x - x_e) . t_e / h_e`` in ``[-1/2, 1/2]`` (book, (N1)).
    ``basis="legendre"``: ``sqrt(2 beta + 1) P_beta(2 s)``, orthonormal for
    ``(1/|e|) int_e p q``.
    """
    s = (np.asarray(x, dtype=float) - mid) @ tangent / length
    beta = np.arange(k)
    if basis == "monomial":
        return s[:, None] ** beta[None, :]
    if basis == "legendre":
        return np.sqrt(2 * beta + 1)[None, :] * scipy.special.eval_legendre(
            beta[None, :], 2.0 * s[:, None])
    raise ValueError(f"edge basis must be one of {EDGE_BASES}, "
                     f"got {basis!r}")


def edge_moments(func, p0, p1, k: int, n_points: int | None = None,
                 basis: str = "monomial") -> np.ndarray:
    """Scaled moments ``(1/|e|) int_e func m^e_beta``, ``beta < k``.

    The edge polynomials (``basis``, see ``_edge_monomials``) are oriented
    from ``p0`` to ``p1``. Gauss-Legendre rule with ``n_points`` points
    (default ``k + 3``).
    """
    mid, length, tangent = _edge_frame(p0, p1)
    s, w = gauss_legendre(k + 3 if n_points is None else int(n_points))
    x = np.asarray(p0, dtype=float) + s[:, None] * (
        np.asarray(p1, dtype=float) - np.asarray(p0, dtype=float))
    vals = np.asarray(func(x), dtype=float)
    return (w * vals) @ _edge_monomials(x, mid, length, tangent, k, basis)


class NCLocalElement:
    """Local nonconforming virtual element of degree ``k``.

    Parameters
    ----------
    mesh : meshmanager.Mesh2D
    region : int
    k : int
        Degree, ``k >= 1``.
    edge_basis : {"monomial", "legendre"}
        Polynomials of the edge moments (N1): the scaled monomials of the
        book (default) or the orthonormal Legendre polynomials. The
        choice changes the dofi stabilization, hence the solution.
    """

    def __init__(self, mesh, region: int, k: int,
                 edge_basis: str = "monomial") -> None:
        if edge_basis not in EDGE_BASES:
            raise ValueError(f"edge_basis must be one of {EDGE_BASES}, "
                             f"got {edge_basis!r}")
        self.edge_basis = edge_basis
        self.mesh = mesh
        self.region = int(region)
        self.k = _check_degree(k)
        self.vertices = np.asarray(mesh.get_regn_vrtx(self.region))
        self.faces = np.asarray(mesh.get_regn_face(self.region))
        self.n_edge = len(self.vertices)
        self.monomials = ScaledMonomials.from_region(mesh, self.region,
                                                     self.k)
        self.area = float(mesh.get_regn_measure(self.region))

    # ------------------------------------------------------------------
    # sizes and geometry
    # ------------------------------------------------------------------
    @property
    def n_interior(self) -> int:
        """Number of interior moments, ``dim P_{k-2}``."""
        return n_poly(self.k - 2)

    @property
    def n_dofs(self) -> int:
        """Number of local degrees of freedom, ``k n + k (k - 1) / 2``."""
        return self.k * self.n_edge + self.n_interior

    @property
    def n_poly(self) -> int:
        """Dimension of ``P_k``."""
        return self.monomials.n_poly

    def edge_dofs(self, edge: int) -> np.ndarray:
        """Local indices of the ``k`` moments of a local edge."""
        return self.k * int(edge) + np.arange(self.k)

    def interior_dofs(self) -> np.ndarray:
        """Local indices of the interior moments."""
        return np.arange(self.k * self.n_edge, self.n_dofs)

    @cached_property
    def vertex_coords(self) -> np.ndarray:
        """Coordinates of the vertices, counterclockwise."""
        return self.mesh.coords[self.vertices]

    def edge_geometry(self, edge: int):
        """Geometry of a local edge.

        Returns
        -------
        p0, p1 : ndarray, shape (2,)
            End points, counterclockwise as seen from the region.
        normal : ndarray, shape (2,)
            Unit normal pointing out of the region.
        face_frame : tuple
            ``(midpoint, length, tangent)`` of the mesh face, with the
            tangent oriented as the face (from its first to its second
            vertex); used by the edge monomials.
        """
        v = self.vertex_coords
        p0, p1 = v[edge], v[(edge + 1) % self.n_edge]
        t = p1 - p0
        normal = np.array([t[1], -t[0]]) / np.linalg.norm(t)
        fv = self.mesh.face_vrtx_array[self.faces[edge]]
        q0, q1 = self.mesh.coords[fv[0]], self.mesh.coords[fv[1]]
        return p0, p1, normal, _edge_frame(q0, q1)

    @cached_property
    def boundary_length(self) -> float:
        """Perimeter of the region."""
        v = self.vertex_coords
        return float(np.linalg.norm(np.roll(v, -1, axis=0) - v,
                                    axis=1).sum())

    # ------------------------------------------------------------------
    # projection matrices
    # ------------------------------------------------------------------
    @cached_property
    def H(self) -> np.ndarray:  # noqa: N802
        """``H[a, b] = int_E m_a m_b``."""
        return gram_matrix(self.monomials, self.vertex_coords)

    @cached_property
    def _monomial_moments(self) -> np.ndarray:
        """``int_E v m_a`` (``|a| <= k - 2``) from the interior dofs."""
        out = np.zeros((self.n_interior, self.n_dofs))
        if self.n_interior:
            out[:, self.interior_dofs()] = self.area * np.eye(
                self.n_interior)
        return out

    @cached_property
    def D(self) -> np.ndarray:  # noqa: N802
        """Degrees of freedom of the scaled monomials of degree ``k``."""
        d = np.empty((self.n_dofs, self.n_poly))
        k = self.k
        s, w = gauss_legendre(k + 1)              # exact to degree 2k + 1
        for e in range(self.n_edge):
            p0, p1, _, (mid, length, tangent) = self.edge_geometry(e)
            x = p0 + s[:, None] * (p1 - p0)
            me = _edge_monomials(x, mid, length, tangent, k,
                                 self.edge_basis)
            d[self.edge_dofs(e)] = (w[:, None] * me).T @ \
                self.monomials.values(x)
        ni = self.n_interior
        d[k * self.n_edge:] = self.H[:ni] / self.area
        return d

    def _constant_row(self) -> np.ndarray:
        """Coefficients of the constant-fixing functional on the dofs."""
        row = np.zeros(self.n_dofs)
        if self.k >= 2:                             # cell mean
            row[self.interior_dofs()[0]] = 1.0
        else:                                       # boundary mean
            for e in range(self.n_edge):
                # the polynomial of degree 0 is 1 in both edge bases
                _, _, _, (_, length, _) = self.edge_geometry(e)
                row[self.edge_dofs(e)[0]] = length / self.boundary_length
        return row

    @cached_property
    def B(self) -> np.ndarray:  # noqa: N802
        """Right-hand side of the energy projection.

        Rows ``1 ..``: ``int_E grad m_a . grad phi_j`` by Green's formula
        (``eq:ncf-green``); row 0: the constant condition.
        """
        k = self.k
        b = np.zeros((self.n_poly, self.n_dofs))
        s, _ = gauss_legendre(k)                    # k points: interpolation
        for e in range(self.n_edge):
            p0, p1, normal, (mid, length, tangent) = self.edge_geometry(e)
            x = p0 + s[:, None] * (p1 - p0)
            dn = self.monomials.gradients(x) @ normal   # (k, npoly)
            me = _edge_monomials(x, mid, length, tangent, k,
                                 self.edge_basis)           # (k, k)
            coef = np.linalg.solve(me, dn)          # dn = sum_b c_b m^e_b
            # int_e phi_j dn_a = |e| sum_b c_{b a} dof_{e, b}(phi_j)
            b[:, self.edge_dofs(e)] += length * coef.T
        if k >= 2:
            lap = self.monomials.laplacian_matrix()
            b -= lap.T @ self._monomial_moments
        b[0] = self._constant_row()
        return b

    @cached_property
    def G(self) -> np.ndarray:  # noqa: N802
        """``G = B D``."""
        return self.B @ self.D

    @cached_property
    def pi_nabla_star(self) -> np.ndarray:
        """Energy projection in the monomial basis, ``G^{-1} B``."""
        return np.linalg.solve(self.G, self.B)

    @cached_property
    def pi_nabla(self) -> np.ndarray:
        """Energy projection in the dof basis, ``D G^{-1} B``."""
        return self.D @ self.pi_nabla_star

    @cached_property
    def pi_zero_low_star(self) -> np.ndarray:
        """``L^2`` projection onto ``P_{k-2}`` in the monomial basis.

        Shape ``(dim P_{k-2}, n_dofs)``; empty for ``k = 1``.
        """
        ni = self.n_interior
        if ni == 0:
            return np.zeros((0, self.n_dofs))
        return np.linalg.solve(self.H[:ni, :ni], self._monomial_moments)

    @cached_property
    def C(self) -> np.ndarray:  # noqa: N802
        """``int_E phi_j m_a`` in the enhanced space.

        Moments of degree ``<= k - 2`` from the dofs, those of degree
        ``k - 1`` and ``k`` from ``Pi^nabla phi_j``
        (``eq:ncf-enhanced-space``).
        """
        ni = self.n_interior
        c = np.empty((self.n_poly, self.n_dofs))
        c[:ni] = self._monomial_moments
        c[ni:] = (self.H @ self.pi_nabla_star)[ni:]
        return c

    @cached_property
    def pi_zero_star(self) -> np.ndarray:
        """Enhanced ``L^2`` projection onto ``P_k``, ``H^{-1} C``."""
        return np.linalg.solve(self.H, self.C)

    # ------------------------------------------------------------------
    # local forms
    # ------------------------------------------------------------------
    def consistency(self) -> np.ndarray:
        """``int_E grad Pi phi_i . grad Pi phi_j``."""
        g = self.G.copy()
        g[0] = 0.0
        p = self.pi_nabla_star
        return p.T @ g @ p

    def stiffness(self, tau: float = 1.0) -> np.ndarray:
        """Local stiffness matrix with the dofi stabilization."""
        r = np.eye(self.n_dofs) - self.pi_nabla
        return self.consistency() + tau * r.T @ r

    def load(self, f, quad_degree: int | None = None,
             kind: str = "enhanced") -> np.ndarray:
        """Local load vector.

        ``kind="enhanced"`` (default): ``int_E f Pi^0_k phi_i`` with the
        enhanced ``L^2`` projection. ``kind="original"``:
        ``int_E f Pi^0_{k-2} phi_i`` for ``k >= 2`` and
        ``int_E f Pi^nabla_1 phi_i`` for ``k = 1``.
        """
        if kind not in ("enhanced", "original"):
            raise ValueError("kind must be 'enhanced' or 'original'")
        deg = 2 * self.k + 4 if quad_degree is None else int(quad_degree)
        x, w = region_rule(self.mesh, self.region, deg)
        fx = w * np.asarray(f(x), dtype=float)
        if kind == "enhanced":
            return self.pi_zero_star.T @ (fx @ self.monomials.values(x))
        if self.k >= 2:
            low = ScaledMonomials(self.monomials.center, self.monomials.h,
                                  self.k - 2)
            return self.pi_zero_low_star.T @ (fx @ low.values(x))
        return self.pi_nabla_star.T @ (fx @ self.monomials.values(x))

    def dof_values(self, func, quad_degree: int | None = None,
                   edge_points: int | None = None) -> np.ndarray:
        """Degrees of freedom (N1)-(N2) of a function.

        ``edge_points``: Gauss-Legendre points on each edge (default
        ``k + 3``); ``quad_degree``: degree of the element rule of the
        interior moments (default ``2 k``).
        """
        out = np.empty(self.n_dofs)
        for e in range(self.n_edge):
            fv = self.mesh.face_vrtx_array[self.faces[e]]
            out[self.edge_dofs(e)] = edge_moments(
                func, self.mesh.coords[fv[0]], self.mesh.coords[fv[1]],
                self.k, edge_points, self.edge_basis)
        if self.n_interior:
            deg = 2 * self.k if quad_degree is None else int(quad_degree)
            x, w = region_rule(self.mesh, self.region, deg)
            low = ScaledMonomials(self.monomials.center, self.monomials.h,
                                  self.k - 2)
            out[self.interior_dofs()] = (w * func(x)) @ low.values(x) \
                / self.area
        return out


class NCGlobalDofs:
    """Global numbering of the nonconforming degrees of freedom.

    Parameters
    ----------
    mesh : meshmanager.Mesh2D
    k : int
    """

    def __init__(self, mesh, k: int) -> None:
        self.mesh = mesh
        self.k = _check_degree(k)
        self.n_face = mesh.n_face()
        self.n_region = mesh.n_region()

    @property
    def n_dofs(self) -> int:
        """``k nF + nR k (k - 1) / 2``."""
        return self.k * self.n_face + self.n_region * n_poly(self.k - 2)

    def face_dofs(self, faces) -> np.ndarray:
        """Global indices of the edge moments of the given faces."""
        faces = np.atleast_1d(np.asarray(faces, dtype=np.int64))
        return (self.k * faces[:, None] + np.arange(self.k)).ravel()

    def local_to_global(self, region: int) -> np.ndarray:
        """Global indices of the local degrees of freedom of a region."""
        faces = np.asarray(self.mesh.get_regn_face(int(region)),
                           dtype=np.int64)
        ni = n_poly(self.k - 2)
        interior = self.k * self.n_face + self.n_region * np.arange(ni) \
            + int(region)
        return np.concatenate([self.face_dofs(faces), interior])


@dataclass
class NCDiscreteSolution:
    """Nonconforming virtual element solution of a Poisson problem."""

    mesh: object
    k: int
    gdofs: NCGlobalDofs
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

    def element(self, region: int) -> NCLocalElement:
        """Local element of a region (with the solver's edge basis)."""
        return NCLocalElement(self.mesh, region, self.k,
                              self.options.get("edge_basis", "monomial"))

    def projection(self, region: int) -> np.ndarray:
        """Coefficients of ``Pi^nabla_k u_h`` in the scaled monomials."""
        return self.element(region).pi_nabla_star @ self.local_dofs(region)


def solve_poisson_nc(mesh, k: int, problem, *, tau: float = 1.0,
                     quad_degree: int | None = None,
                     load: str = "enhanced",
                     edge_basis: str = "monomial") -> NCDiscreteSolution:
    """Solve ``-Delta u = f`` with the nonconforming VEM of degree ``k``.

    Parameters
    ----------
    mesh : meshmanager.Mesh2D
    k : int
    problem : vemkit.problems.PoissonProblem
        At least one boundary face must carry a Dirichlet condition.
    tau : float
        Factor of the dofi stabilization.
    quad_degree : int, optional
        Degree of the element rule of the load (default ``2 k + 4``).
    load : {"enhanced", "original"}
        Load term (``NCLocalElement.load``).
    edge_basis : {"monomial", "legendre"}
        As in ``NCLocalElement``.

    Returns
    -------
    NCDiscreteSolution
    """
    gdofs = NCGlobalDofs(mesh, k)

    def systems():
        for r in range(mesh.n_region()):
            el = NCLocalElement(mesh, r, k, edge_basis)
            yield (gdofs.local_to_global(r), el.stiffness(tau),
                   el.load(problem.f, quad_degree, load))

    K, F = assemble_global(systems(), gdofs.n_dofs)  # noqa: N806
    n = gdofs.n_dofs
    coords, fv = mesh.coords, mesh.face_vrtx_array
    for f in np.asarray(problem.neumann_faces(mesh), dtype=np.int64):
        p0, p1 = coords[fv[f, 0]], coords[fv[f, 1]]
        mid, length, tangent = _edge_frame(p0, p1)
        normal = np.array([tangent[1], -tangent[0]])
        # outward normal: the face belongs to one region only
        if np.dot(normal, mid - mesh.coords_R(_face_region(mesh, f))) < 0:
            normal = -normal
        b = edge_moments(lambda x, n=normal: problem.g_neumann(x, n),
                         p0, p1, k, basis=edge_basis)
        s, w = gauss_legendre(k + 1)
        x = p0 + s[:, None] * (p1 - p0)
        me = _edge_monomials(x, mid, length, tangent, k, edge_basis)
        mass = (w[:, None] * me).T @ me             # (1/|e|) int m_b m_c
        F[gdofs.face_dofs(f)] += length * np.linalg.solve(mass, b)
    d_faces = np.asarray(problem.dirichlet_faces(mesh), dtype=np.int64)
    if d_faces.size == 0:
        raise ValueError("at least one Dirichlet face is required")
    u = np.zeros(n)
    fixed = gdofs.face_dofs(d_faces)
    for f in d_faces:
        u[gdofs.face_dofs(f)] = edge_moments(
            problem.g_dirichlet, coords[fv[f, 0]], coords[fv[f, 1]], k,
            basis=edge_basis)
    free = np.setdiff1d(np.arange(n), fixed)
    rhs = F[free] - K[free][:, fixed] @ u[fixed]
    A = K[free][:, free].tocsc()  # noqa: N806
    u[free] = spla.spsolve(A, rhs)
    nrm = np.linalg.norm(rhs)
    res = float(np.linalg.norm(A @ u[free] - rhs))
    info = dict(n_dofs=n, n_unknowns=len(free), nnz=int(A.nnz))
    return NCDiscreteSolution(mesh, k, gdofs, u,
                              res / nrm if nrm > 0 else res,
                              dict(tau=tau, load=load,
                                   edge_basis=edge_basis), info)


def _face_region(mesh, face: int) -> int:
    """Return a region that contains a face (one on the boundary)."""
    for r in range(mesh.n_region()):
        if face in mesh.get_regn_face(r):
            return r
    raise ValueError(f"face {face} belongs to no region")


def compute_errors_nc(sol: NCDiscreteSolution, exact,
                      quad_degree: int | None = None) -> ErrorRecord:
    """Errors of ``Pi^nabla_k u_h`` against an exact solution.

    The ``H^1`` error is the broken seminorm of ``u - Pi^nabla_k u_h``,
    the ``L^2`` error the norm of the same difference, and the maximum
    error is taken at the quadrature points of the elements.
    """
    mesh, k = sol.mesh, sol.k
    deg = 2 * k + 4 if quad_degree is None else int(quad_degree)
    e0 = n0 = e1 = n1 = 0.0
    li = mu = 0.0
    for r in range(mesh.n_region()):
        el = sol.element(r)
        x, w = region_rule(mesh, r, deg)
        c = el.pi_nabla_star @ sol.local_dofs(r)
        u = exact.value(x)
        gu = exact.gradient(x)
        d0 = u - el.monomials.values(x) @ c
        d1 = gu - np.einsum("nps,p->ns", el.monomials.gradients(x), c)
        e0 += w @ d0 ** 2
        n0 += w @ u ** 2
        e1 += w @ (d1 ** 2).sum(axis=1)
        n1 += w @ (gu ** 2).sum(axis=1)
        li = max(li, float(np.abs(d0).max()))
        mu = max(mu, float(np.abs(u).max()))

    def rel(a, b):
        return a / b if b > 0 else a

    return ErrorRecord(
        mesh.n_region(), mesh.n_face(), mesh.n_vertex(), sol.n_dofs,
        float(mesh.h_max()), float(sol.residual),
        float(np.sqrt(e1)), float(rel(np.sqrt(e1), np.sqrt(n1))),
        float(np.sqrt(e0)), float(rel(np.sqrt(e0), np.sqrt(n0))),
        float(li), float(rel(li, mu)))
