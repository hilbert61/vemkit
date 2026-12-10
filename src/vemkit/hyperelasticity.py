"""Plane-strain hyperelasticity with the lowest-order virtual element.

Book, Chapter 21, Sections 21.1, 21.3 and 21.4. The element has degree
``k = 1``: the displacement is linear on each edge and the degrees of
freedom are the vertex values of the two components. The unknowns are
ordered by component, as in ``vemkit.elasticity``: ``u[c * N + i]`` is
component ``c`` at vertex ``i``.

The element energy is

    E_E(u) = |E| W_s(F_E) + |E| U(J_E) + (alpha / 2) S(u, u),

where

- ``F_E = I + Pi^0_0 grad u`` is the projected deformation gradient,
  computed from the vertex values by the boundary integral of ``u``;
- ``J_E`` is the ratio between the area of the deformed polygon and the
  area of ``E`` (exact mean of ``det F``, book eq:nl-volume);
- ``W_s(F) = mu/2 (tr F^T F - 2 - 2 ln det F)`` is the shear part and
  ``U(J) = lam/2 (ln J)^2`` the volumetric part of the compressible
  neo-Hookean law (book eq:nl-neo-hooke), split as in Section 21.3;
- ``S`` is the dofi product of ``(I - Pi^nabla_1) u``, with the energy
  projection of Chapter 3 applied to each component;
- ``alpha`` is the scaling of the stabilization, frozen at a given
  state (see ``HyperelasticLocalElement.alpha``).
"""

from __future__ import annotations

from functools import cached_property

import numpy as np

from vemkit.local2d import LocalElement

STABILIZATIONS = ("initial", "shear", "trace", "none")

# eps_ik eps_JL: derivative of the 2D cofactor matrix, cof(F)_iJ =
# eps_ik eps_JL F_kL.
_EPS = np.array([[0.0, 1.0], [-1.0, 0.0]])
_DCOF = np.einsum("ik,jl->ijkl", _EPS, _EPS)


class NeoHookean:
    """Compressible neo-Hookean material in plane strain.

    ``W(F) = W_s(F) + U(det F)`` with ``W_s(F) = mu/2 (tr F^T F - 2 -
    2 ln det F)`` and ``U(J) = lam/2 (ln J)^2``. For small displacement
    gradients ``W`` reduces to linear elasticity with Lame parameters
    ``lam`` and ``mu``.

    Fourth-order tangents are arrays ``A[i, J, k, L] = d P_iJ / d F_kL``.
    """

    def __init__(self, lam: float, mu: float) -> None:
        if mu <= 0.0 or lam < 0.0:
            raise ValueError("need mu > 0 and lam >= 0")
        self.lam = float(lam)
        self.mu = float(mu)

    # shear part --------------------------------------------------------
    @staticmethod
    def _det(F):  # noqa: N803
        d = float(np.linalg.det(F))
        if d <= 0.0:
            raise ValueError(f"det F = {d} <= 0")
        return d

    def shear_energy(self, F) -> float:  # noqa: N803
        """``W_s(F)``."""
        return 0.5 * self.mu * (float(np.sum(F * F)) - 2.0
                                - 2.0 * np.log(self._det(F)))

    def shear_stress(self, F) -> np.ndarray:  # noqa: N803
        """``dW_s/dF = mu (F - F^{-T})``."""
        self._det(F)
        return self.mu * (F - np.linalg.inv(F).T)

    def shear_tangent(self, F) -> np.ndarray:  # noqa: N803
        """``mu (delta_ik delta_JL + Finv_Li Finv_Jk)``."""
        self._det(F)
        g = np.linalg.inv(F)
        eye = np.eye(2)
        return self.mu * (np.einsum("ik,jl->ijkl", eye, eye)
                          + np.einsum("li,jk->ijkl", g, g))

    # volumetric part ---------------------------------------------------
    def vol_energy(self, J: float) -> float:  # noqa: N803
        """``U(J) = lam/2 (ln J)^2``."""
        if J <= 0.0:
            raise ValueError(f"J = {J} <= 0")
        return 0.5 * self.lam * np.log(J) ** 2

    def vol_d1(self, J: float) -> float:  # noqa: N803
        """``U'(J) = lam ln J / J``."""
        return self.lam * np.log(J) / J

    def vol_d2(self, J: float) -> float:  # noqa: N803
        """``U''(J) = lam (1 - ln J) / J^2``."""
        return self.lam * (1.0 - np.log(J)) / J ** 2

    # pointwise law -----------------------------------------------------
    def energy(self, F) -> float:  # noqa: N803
        """``W(F) = W_s(F) + U(det F)``."""
        return self.shear_energy(F) + self.vol_energy(self._det(F))

    def stress(self, F) -> np.ndarray:  # noqa: N803
        """First Piola-Kirchhoff stress ``dW/dF``."""
        J = self._det(F)  # noqa: N806
        cof = np.einsum("ijkl,kl->ij", _DCOF, F)
        return self.shear_stress(F) + self.vol_d1(J) * cof

    def tangent(self, F) -> np.ndarray:  # noqa: N803
        """Material tangent ``dP/dF``."""
        J = self._det(F)  # noqa: N806
        cof = np.einsum("ijkl,kl->ij", _DCOF, F)
        return (self.shear_tangent(F)
                + self.vol_d2(J) * np.einsum("ij,kl->ijkl", cof, cof)
                + self.vol_d1(J) * _DCOF)


class HyperelasticLocalElement:
    """Lowest-order virtual element for plane-strain hyperelasticity.

    Parameters
    ----------
    mesh : meshmanager.Mesh2D
    region : int
    material : NeoHookean
    stab : {"initial", "shear", "trace", "none"}
        Scaling of the stabilization: ``2 mu + lam`` (S1), ``mu`` (S2),
        ``tr A(F_E) / 4`` at a frozen state (S3), or no stabilization.
    """

    def __init__(self, mesh, region: int, material: NeoHookean,
                 stab: str = "shear") -> None:
        if stab not in STABILIZATIONS:
            raise ValueError(f"stab must be one of {STABILIZATIONS}, "
                             f"got {stab!r}")
        self.mesh = mesh
        self.region = int(region)
        self.material = material
        self.stab = stab
        self.scalar = LocalElement(mesh, region, 1)
        verts = np.asarray(mesh.get_regn_vrtx(self.region))
        X = np.array([mesh.coords_V(int(v)) for v in verts],  # noqa: N806
                     dtype=float)
        if _shoelace(X) < 0.0:
            raise ValueError("vertices of the region are not "
                             "counterclockwise")
        self.X = X
        self.n_vertex = len(verts)
        self.area = _shoelace(X)

    # sizes -------------------------------------------------------------
    @property
    def n_dofs(self) -> int:
        """Number of local unknowns, ``2 N``."""
        return 2 * self.n_vertex

    def _split(self, u) -> np.ndarray:
        """Vertex displacements as an ``N x 2`` array."""
        u = np.asarray(u, dtype=float)
        if u.shape != (self.n_dofs,):
            raise ValueError(f"expected {self.n_dofs} values")
        return u.reshape(2, self.n_vertex).T

    # kinematics --------------------------------------------------------
    @cached_property
    def q(self) -> np.ndarray:
        """Vectors ``q_i`` with ``Pi^0_0 grad u = sum_i u_i (x) q_i``.

        ``q_i = (|e_{i-1}| n_{i-1} + |e_i| n_i) / (2 |E|)``, from the
        boundary integral of ``u`` with ``u`` linear on each edge.
        """
        X = self.X  # noqa: N806
        nxt = np.roll(X, -1, axis=0)
        prv = np.roll(X, 1, axis=0)
        d = nxt - prv
        return np.column_stack([d[:, 1], -d[:, 0]]) / (2.0 * self.area)

    @cached_property
    def B(self) -> np.ndarray:  # noqa: N802
        """``d vec(F_E) / d u`` (``4 x 2N``), ``vec(F)[2 i + J] = F_iJ``."""
        n = self.n_vertex
        b = np.zeros((4, 2 * n))
        for c in range(2):
            for J in range(2):  # noqa: N806
                b[2 * c + J, c * n:(c + 1) * n] = self.q[:, J]
        return b

    def deformation_gradient(self, u) -> np.ndarray:
        """``F_E = I + Pi^0_0 grad u``."""
        return np.eye(2) + (self.B @ np.asarray(u, float)).reshape(2, 2)

    def volume_ratio(self, u) -> float:
        """``J_E``: deformed area over reference area."""
        return _shoelace(self.X + self._split(u)) / self.area

    def _area_gradient(self, u) -> np.ndarray:
        """Return the derivative of ``J_E`` with respect to the unknowns."""
        x = self.X + self._split(u)
        nxt = np.roll(x, -1, axis=0)
        prv = np.roll(x, 1, axis=0)
        g = np.zeros((self.n_vertex, 2))
        g[:, 0] = 0.5 * (nxt[:, 1] - prv[:, 1])
        g[:, 1] = 0.5 * (prv[:, 0] - nxt[:, 0])
        return g.T.reshape(-1) / self.area

    @cached_property
    def _area_hessian(self) -> np.ndarray:
        """Second derivative of ``J_E`` (constant)."""
        n = self.n_vertex
        h = np.zeros((2 * n, 2 * n))
        for i in range(n):
            j = (i + 1) % n
            # d^2 A / dx_i dy_j = 1/2, d^2 A / dy_i dx_j = -1/2
            h[i, n + j] += 0.5
            h[n + j, i] += 0.5
            h[n + i, j] -= 0.5
            h[j, n + i] -= 0.5
        return h / self.area

    # stabilization -----------------------------------------------------
    @cached_property
    def P(self) -> np.ndarray:  # noqa: N802
        """``Pi^nabla_1`` in the vertex basis, one component."""
        return np.asarray(self.scalar.pi_nabla, dtype=float)

    @cached_property
    def S(self) -> np.ndarray:  # noqa: N802
        """Dofi matrix of ``(I - Pi^nabla_1) u``, both components."""
        r = np.eye(self.n_vertex) - self.P
        s = r.T @ r
        z = np.zeros_like(s)
        return np.block([[s, z], [z, s]])

    def alpha(self, u_frozen=None) -> float:
        """Scaling of the stabilization.

        ``u_frozen`` is the state used by ``stab = "trace"`` (default:
        the reference configuration); the other choices ignore it.
        """
        m = self.material
        if self.stab == "initial":
            return 2.0 * m.mu + m.lam
        if self.stab == "shear":
            return m.mu
        if self.stab == "none":
            return 0.0
        uf = np.zeros(self.n_dofs) if u_frozen is None else u_frozen
        a = m.tangent(self.deformation_gradient(uf))
        return float(np.einsum("ijij->", a)) / 4.0

    # energy, residual, tangent -----------------------------------------
    def energy(self, u, u_frozen=None) -> float:
        """Element energy ``E_E(u)``."""
        u = np.asarray(u, dtype=float)
        m = self.material
        e = self.area * (m.shear_energy(self.deformation_gradient(u))
                         + m.vol_energy(self.volume_ratio(u)))
        return e + 0.5 * self.alpha(u_frozen) * float(u @ self.S @ u)

    def residual(self, u, u_frozen=None) -> np.ndarray:
        """Element residual ``d E_E / d u``."""
        u = np.asarray(u, dtype=float)
        m = self.material
        F = self.deformation_gradient(u)  # noqa: N806
        J = self.volume_ratio(u)  # noqa: N806
        r = self.area * self.B.T @ m.shear_stress(F).reshape(-1)
        r += self.area * m.vol_d1(J) * self._area_gradient(u)
        return r + self.alpha(u_frozen) * (self.S @ u)

    def tangent(self, u, u_frozen=None) -> np.ndarray:
        """Element tangent ``d^2 E_E / d u^2`` (scaling held fixed)."""
        u = np.asarray(u, dtype=float)
        m = self.material
        F = self.deformation_gradient(u)  # noqa: N806
        J = self.volume_ratio(u)  # noqa: N806
        a = m.shear_tangent(F).reshape(4, 4)
        k = self.area * self.B.T @ a @ self.B
        g = self._area_gradient(u)
        k += self.area * (m.vol_d2(J) * np.outer(g, g)
                          + m.vol_d1(J) * self._area_hessian)
        return k + self.alpha(u_frozen) * self.S


def _shoelace(x) -> float:
    """Signed area of a polygon with vertices ``x`` (``N x 2``)."""
    nxt = np.roll(x, -1, axis=0)
    return 0.5 * float(np.sum(x[:, 0] * nxt[:, 1] - nxt[:, 0] * x[:, 1]))
