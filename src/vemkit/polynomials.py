"""Polynomial spaces: scaled monomials and orthonormal bases.

The scaled monomials of an element ``E`` with centre ``x_E`` and
diameter ``h_E`` are (book, Chapter 2, ``eq:scaled-monomials``)

    ``m_alpha(x) = ((x - x_E) / h_E) ** alpha``, ``|alpha| <= k``.

They form a basis of ``P_k(E)``, whose dimension is given by
``eq:dim-Pk``. They are ordered by increasing degree and, within the
same degree, as in ``eq:monomials-2d``:

- in 2D: ``1, xi, eta, xi^2, xi eta, eta^2, ...`` (decreasing power of
  ``xi``); the index of ``(a, b)`` is ``b + d (d + 1) / 2`` with
  ``d = a + b``, as in the C++ class ``Poly2D``;
- in 3D: ``1, xi, eta, zeta, xi^2, xi eta, xi zeta, eta^2, eta zeta,
  zeta^2, ...`` (decreasing power of ``xi``, then of ``eta``).

A polynomial of degree at most ``k`` is represented by the vector of its
coefficients in this basis. Because the basis is hierarchical, the
first ``n_poly(j)`` coefficients of a polynomial of degree ``j <= k``
are its coefficients in the basis of degree ``j``.
"""

from __future__ import annotations

from functools import cache
from math import comb

import numpy as np
import scipy.linalg

__all__ = [
    "ScaledMonomials",
    "TransformedBasis",
    "exponents",
    "index",
    "n_poly",
    "orthonormalize",
]


def n_poly(k: int, dim: int = 2) -> int:
    """Dimension of the space of polynomials of degree at most ``k``.

    Book, Chapter 2, ``eq:dim-Pk``: ``binom(k + dim, dim)``. For
    ``k = -1`` the space is ``{0}`` and the dimension is 0.

    Parameters
    ----------
    k : int
        Degree, ``k >= -1``.
    dim : {2, 3}
        Space dimension.

    Returns
    -------
    int
    """
    _check_dim(dim)
    if k < -1:
        raise ValueError(f"degree must be >= -1, got {k}")
    return comb(k + dim, dim) if k >= 0 else 0


@cache
def _exponents(k: int, dim: int) -> tuple[tuple[int, ...], ...]:
    out = []
    for d in range(k + 1):
        if dim == 2:
            out += [(d - b, b) for b in range(d + 1)]
        else:
            for a in range(d, -1, -1):
                out += [(a, b, d - a - b) for b in range(d - a, -1, -1)]
    return tuple(out)


@cache
def _index_map(k: int, dim: int) -> dict[tuple[int, ...], int]:
    return {e: i for i, e in enumerate(_exponents(k, dim))}


def exponents(k: int, dim: int = 2) -> np.ndarray:
    """Exponents of the scaled monomials of degree at most ``k``.

    Parameters
    ----------
    k : int
        Degree, ``k >= -1``.
    dim : {2, 3}
        Space dimension.

    Returns
    -------
    ndarray of int, shape (n_poly(k, dim), dim)
        Row ``i`` is the multi-index of the ``i``-th scaled monomial, in
        the order of the book (``eq:monomials-2d``).
    """
    n_poly(k, dim)
    return np.array(_exponents(k, dim), dtype=np.int64).reshape(-1, dim)


def index(alpha) -> int:
    """Position of the scaled monomial with multi-index ``alpha``.

    Parameters
    ----------
    alpha : sequence of int
        Multi-index of length 2 or 3, nonnegative entries.

    Returns
    -------
    int
        The index ``i`` such that ``exponents(k)[i] == alpha`` for every
        ``k >= |alpha|``.
    """
    alpha = tuple(int(a) for a in alpha)
    _check_dim(len(alpha))
    if min(alpha) < 0:
        raise ValueError(f"multi-index must be nonnegative, got {alpha}")
    if len(alpha) == 2:
        d = sum(alpha)
        return alpha[1] + d * (d + 1) // 2
    return _index_map(sum(alpha), 3)[alpha]


def _check_dim(dim: int) -> None:
    if dim not in (2, 3):
        raise ValueError(f"dim must be 2 or 3, got {dim}")


class ScaledMonomials:
    """Scaled monomials of degree at most ``k`` on an element.

    Book, Chapter 2, ``eq:scaled-monomials``.

    Parameters
    ----------
    center : array_like, shape (dim,)
        Centre ``x_E`` (the barycentre of the element in the book).
    h : float
        Scaling length ``h_E`` (the diameter of the element).
    k : int
        Maximum degree, ``k >= 0``.
    """

    def __init__(self, center, h: float, k: int) -> None:
        center = np.asarray(center, dtype=float).ravel()
        _check_dim(center.size)
        if not h > 0:
            raise ValueError(f"h must be positive, got {h}")
        if k < 0:
            raise ValueError(f"degree must be >= 0, got {k}")
        self._center = center
        self._h = float(h)
        self._k = int(k)
        self._exp = exponents(k, center.size)

    @classmethod
    def from_region(cls, mesh, region: int, k: int) -> ScaledMonomials:
        """Scaled monomials of a region of a ``meshmanager`` mesh.

        The centre is the area centroid ``mesh.coords_R(region)`` and
        the scaling length is the diameter ``mesh.h_regn(region)``.
        """
        return cls(mesh.coords_R(region), mesh.h_regn(region), k)

    # ------------------------------------------------------------------
    # attributes
    # ------------------------------------------------------------------
    @property
    def center(self) -> np.ndarray:
        """Centre ``x_E``."""
        return self._center.copy()

    @property
    def h(self) -> float:
        """Scaling length ``h_E``."""
        return self._h

    @property
    def degree(self) -> int:
        """Maximum degree ``k``."""
        return self._k

    @property
    def dim(self) -> int:
        """Space dimension."""
        return self._center.size

    @property
    def n_poly(self) -> int:
        """Number of scaled monomials, ``dim P_k``."""
        return len(self._exp)

    @property
    def exponents(self) -> np.ndarray:
        """Multi-indices, shape ``(n_poly, dim)``."""
        return self._exp.copy()

    def __repr__(self) -> str:
        """Short description of the basis."""
        return (f"ScaledMonomials(center={self._center.tolist()}, "
                f"h={self._h!r}, k={self._k})")

    # ------------------------------------------------------------------
    # pointwise evaluation
    # ------------------------------------------------------------------
    def _powers(self, points):
        """Scaled coordinates and their powers 0..k."""
        pts = np.asarray(points, dtype=float)
        if pts.ndim == 1:
            pts = pts.reshape(1, -1)
        if pts.shape[1] != self.dim:
            raise ValueError(f"points must have {self.dim} columns, "
                             f"got shape {pts.shape}")
        xi = (pts - self._center) / self._h
        return xi[:, :, None] ** np.arange(self._k + 1)    # (n, dim, k+1)

    def _product(self, pw, exps, factor=None):
        """Products of powers for the multi-indices ``exps``."""
        val = np.ones((pw.shape[0], len(exps)))
        for i in range(self.dim):
            val *= pw[:, i, np.maximum(exps[:, i], 0)]
        if factor is not None:
            val *= factor
        return val

    def values(self, points) -> np.ndarray:
        """Values of the scaled monomials.

        Parameters
        ----------
        points : array_like, shape (n, dim) or (dim,)

        Returns
        -------
        ndarray, shape (n, n_poly)
        """
        return self._product(self._powers(points), self._exp)

    def gradients(self, points) -> np.ndarray:
        """Gradients of the scaled monomials.

        ``d m_alpha / d x_i = alpha_i / h_E * m_(alpha - e_i)``.

        Returns
        -------
        ndarray, shape (n, n_poly, dim)
        """
        pw = self._powers(points)
        out = np.empty((pw.shape[0], self.n_poly, self.dim))
        for i in range(self.dim):
            e = self._exp.copy()
            e[:, i] -= 1
            out[:, :, i] = self._product(pw, e, self._exp[:, i] / self._h)
        return out

    def hessians(self, points) -> np.ndarray:
        """Second derivatives of the scaled monomials.

        Returns
        -------
        ndarray, shape (n, n_poly, dim, dim)
        """
        pw = self._powers(points)
        out = np.empty((pw.shape[0], self.n_poly, self.dim, self.dim))
        h2 = self._h ** 2
        for i in range(self.dim):
            for j in range(i, self.dim):
                e = self._exp.copy()
                e[:, i] -= 1
                e[:, j] -= 1
                if i == j:
                    c = self._exp[:, i] * (self._exp[:, i] - 1) / h2
                else:
                    c = self._exp[:, i] * self._exp[:, j] / h2
                out[:, :, i, j] = self._product(pw, e, c)
                out[:, :, j, i] = out[:, :, i, j]
        return out

    def laplacians(self, points) -> np.ndarray:
        """Laplacians of the scaled monomials, shape ``(n, n_poly)``."""
        return np.trace(self.hessians(points), axis1=2, axis2=3)

    def evaluate(self, coeffs, points) -> np.ndarray:
        """Values of the polynomial with coefficients ``coeffs``.

        Parameters
        ----------
        coeffs : array_like, shape (n_poly,) or (n_poly, m)
            Coefficients in this basis (``m`` polynomials at once).
        points : array_like, shape (n, dim)

        Returns
        -------
        ndarray, shape (n,) or (n, m)
        """
        return self.values(points) @ np.asarray(coeffs, dtype=float)

    # ------------------------------------------------------------------
    # exact operations on coefficients
    # ------------------------------------------------------------------
    def derivative_matrix(self, i: int, degree: int | None = None):
        """Matrix of the derivative in direction ``i`` on coefficients.

        If ``c`` holds the coefficients of a polynomial of degree at
        most ``degree`` (default ``k``), then ``derivative_matrix(i) @ c``
        holds the coefficients of its derivative with respect to
        ``x_i``, a polynomial of degree at most ``degree - 1``.

        Returns
        -------
        ndarray, shape (n_poly(degree - 1), n_poly(degree))
        """
        if not 0 <= i < self.dim:
            raise ValueError(f"direction must be in [0, {self.dim})")
        deg = self._k if degree is None else int(degree)
        if not 0 <= deg <= self._k:
            raise ValueError(f"degree must be in [0, {self._k}]")
        exps = exponents(deg, self.dim)
        mat = np.zeros((n_poly(deg - 1, self.dim), len(exps)))
        for col, alpha in enumerate(exps):
            if alpha[i] > 0:
                beta = alpha.copy()
                beta[i] -= 1
                mat[index(beta), col] = alpha[i] / self._h
        return mat

    def laplacian_matrix(self, degree: int | None = None) -> np.ndarray:
        """Matrix of the Laplacian on coefficients.

        Returns
        -------
        ndarray, shape (n_poly(degree - 2), n_poly(degree))
        """
        deg = self._k if degree is None else int(degree)
        if deg < 1:
            return np.zeros((0, n_poly(deg, self.dim)))
        return sum(self.derivative_matrix(i, deg - 1)
                   @ self.derivative_matrix(i, deg)
                   for i in range(self.dim))

    def change_basis(self, other: ScaledMonomials) -> np.ndarray:
        """Matrix that rewrites polynomials in the basis ``other``.

        If ``c`` holds coefficients in this basis, ``T @ c`` holds the
        coefficients of the same polynomial in the scaled monomials of
        ``other`` (another centre and scaling length).

        Returns
        -------
        ndarray, shape (other.n_poly, self.n_poly)
        """
        if other.dim != self.dim:
            raise ValueError("the two bases have different dimensions")
        if other.degree < self._k:
            raise ValueError("the target basis must have degree "
                             f">= {self._k}")
        # (x - c) / h = s * (x - c') / h' + t
        s = other.h / self._h
        t = (other._center - self._center) / self._h
        mat = np.zeros((other.n_poly, self.n_poly))
        for col, alpha in enumerate(self._exp):
            terms = {(): 1.0}
            for i, a in enumerate(alpha):
                new = {}
                for key, val in terms.items():
                    for j in range(a + 1):
                        coef = comb(a, j) * s ** j * t[i] ** (a - j)
                        new[key + (j,)] = new.get(key + (j,), 0.0) \
                            + val * coef
                terms = new
            for beta, val in terms.items():
                mat[index(beta), col] += val
        return mat


class TransformedBasis:
    """A polynomial basis written in the scaled monomials.

    ``p_j = sum_a T[a, j] m_a``. ``T`` must be block upper triangular
    with respect to the degree (as the matrices of ``orthonormalize``
    with ``"mgs2"`` or ``"cholesky"``), so that the first ``n_poly(d)``
    functions span ``P_d`` for every ``d``. The interface is that of
    ``ScaledMonomials``; with ``T = I`` the two coincide.

    Parameters
    ----------
    monomials : ScaledMonomials
    transform : array_like, shape (n_poly, n_poly), optional
        ``T``; default: the identity.
    """

    def __init__(self, monomials: ScaledMonomials, transform=None) -> None:
        self.monomials = monomials
        n = monomials.n_poly
        t = np.eye(n) if transform is None else \
            np.array(transform, dtype=float)
        if t.shape != (n, n):
            raise ValueError(f"transform must have shape {(n, n)}")
        k, dim = monomials.degree, monomials.dim
        for d in range(k):
            if np.any(t[n_poly(d, dim):, :n_poly(d, dim)] != 0.0):
                raise ValueError("transform must be block upper "
                                 "triangular with respect to the degree")
        self.T = t

    @property
    def center(self) -> np.ndarray:
        """Centre of the monomials."""
        return self.monomials.center

    @property
    def h(self) -> float:
        """Scaling length of the monomials."""
        return self.monomials.h

    @property
    def degree(self) -> int:
        """Maximum degree."""
        return self.monomials.degree

    @property
    def dim(self) -> int:
        """Space dimension."""
        return self.monomials.dim

    @property
    def n_poly(self) -> int:
        """Number of basis functions."""
        return self.monomials.n_poly

    def _block(self, degree: int) -> np.ndarray:
        n = n_poly(degree, self.dim) if degree >= 0 else 0
        return self.T[:n, :n]

    def values(self, points) -> np.ndarray:
        """Values, shape ``(n, n_poly)``."""
        return self.monomials.values(points) @ self.T

    def gradients(self, points) -> np.ndarray:
        """Gradients, shape ``(n, n_poly, dim)``."""
        return np.einsum("nas,aj->njs", self.monomials.gradients(points),
                         self.T)

    def hessians(self, points) -> np.ndarray:
        """Hessians, shape ``(n, n_poly, dim, dim)``."""
        return np.einsum("nast,aj->njst", self.monomials.hessians(points),
                         self.T)

    def laplacians(self, points) -> np.ndarray:
        """Laplacians, shape ``(n, n_poly)``."""
        return self.monomials.laplacians(points) @ self.T

    def evaluate(self, coeffs, points) -> np.ndarray:
        """Values of the polynomial with coefficients ``coeffs``."""
        return self.values(points) @ np.asarray(coeffs, dtype=float)

    def to_monomials(self, coeffs) -> np.ndarray:
        """Coefficients in the scaled monomials, ``T @ coeffs``."""
        c = np.asarray(coeffs, dtype=float)
        return self.T[:len(c), :len(c)] @ c

    def derivative_matrix(self, i: int, degree: int | None = None):
        """As ``ScaledMonomials.derivative_matrix``, in this basis."""
        deg = self.degree if degree is None else int(degree)
        dm = self.monomials.derivative_matrix(i, deg)
        if dm.shape[0] == 0:
            return dm
        return np.linalg.solve(self._block(deg - 1), dm @ self._block(deg))

    def laplacian_matrix(self, degree: int | None = None) -> np.ndarray:
        """As ``ScaledMonomials.laplacian_matrix``, in this basis."""
        deg = self.degree if degree is None else int(degree)
        lm = self.monomials.laplacian_matrix(deg)
        if lm.shape[0] == 0:
            return lm
        return np.linalg.solve(self._block(deg - 2), lm @ self._block(deg))


def orthonormalize(gram, method: str = "mgs2") -> np.ndarray:
    """Coefficients of a basis orthonormal for a given Gram matrix.

    Given the Gram matrix ``G`` of a basis (for instance the matrix of
    the ``L^2`` inner products of the scaled monomials), return ``U``
    such that ``U.T @ G @ U`` is the identity. Column ``j`` of ``U``
    holds the coefficients of the ``j``-th orthonormal function.

    Parameters
    ----------
    gram : array_like, shape (n, n)
        Symmetric positive definite matrix.
    method : {"mgs2", "cholesky", "svd"}
        ``"mgs2"`` (default): modified Gram-Schmidt in the ``G`` inner
        product, with a second orthogonalization pass for every vector
        (book, Chapter 7). ``"cholesky"``: ``U = L^{-T}`` with
        ``G = L L^T``. Both give an upper triangular ``U``, so the first
        ``n_poly(j)`` orthonormal functions span ``P_j``. ``"svd"``:
        ``U = V diag(s)^{-1/2}`` from the eigendecomposition of ``G``;
        this ``U`` is not triangular.

    Returns
    -------
    ndarray, shape (n, n)

    Raises
    ------
    ValueError
        If ``gram`` is not square and symmetric, if ``method`` is
        unknown, or if a vector has a nonpositive norm (the matrix is
        singular or indefinite to working precision).
    """
    g = np.asarray(gram, dtype=float)
    if g.ndim != 2 or g.shape[0] != g.shape[1]:
        raise ValueError(f"gram must be a square matrix, got {g.shape}")
    scale = max(np.abs(g).max(), np.finfo(float).tiny)
    if not np.allclose(g, g.T, rtol=0.0, atol=1e-12 * scale):
        raise ValueError("gram must be symmetric")
    n = g.shape[0]
    eps = n * np.finfo(float).eps
    if method == "mgs2":
        u = np.zeros((n, n))
        for j in range(n):
            v = np.zeros(n)
            v[j] = 1.0
            for _ in range(2):
                for i in range(j):
                    v -= (u[:, i] @ g @ v) * u[:, i]
            norm2 = v @ g @ v
            if not norm2 > eps * g[j, j]:
                raise ValueError(f"vector {j} has nonpositive norm: the "
                                 "Gram matrix is singular or indefinite")
            u[:, j] = v / np.sqrt(norm2)
        return u
    if method == "cholesky":
        try:
            low = np.linalg.cholesky(g)
        except np.linalg.LinAlgError as exc:
            raise ValueError("the Gram matrix is not positive definite") \
                from exc
        return scipy.linalg.solve_triangular(low, np.eye(n),
                                             lower=True).T
    if method == "svd":
        w, v = np.linalg.eigh(g)
        if not w.min() > eps * w.max():
            raise ValueError("the Gram matrix is not positive definite")
        return v / np.sqrt(w)
    raise ValueError("method must be 'mgs2', 'cholesky' or 'svd'")
