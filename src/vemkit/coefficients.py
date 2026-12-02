"""Coefficients of the general second-order problem.

The problem ``-div(K grad u) + b . grad u + c u = f`` has a symmetric
positive definite diffusion tensor ``K``, an advection field ``b`` and
a reaction coefficient ``c``. The catalogue ports the diffusion tensors
of the C++ code (``SRC-PBLMS/kperm_base.hh``, ``perm_flag`` in
``data.lap``) and the velocity and reaction fields of its problems
(``SRC-PBLMS/pblm_mesh2D.hh``, ``pblm_flag``). The two-zone tensor
(``perm_flag = 3``) and the multiple-tensor map are not included.

All fields are evaluated at an array of points of shape ``(n, 2)``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

__all__ = [
    "PERM_FLAGS",
    "PBLM_FLAGS",
    "ScalarField",
    "Tensor",
    "VectorField",
    "constant_scalar",
    "constant_tensor",
    "constant_vector",
    "identity_tensor",
    "permeability",
    "reaction",
    "velocity",
]

Field = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class Tensor:
    """A symmetric diffusion tensor ``K(x)``.

    Attributes
    ----------
    name : str
    value : callable
        ``value(x) -> (n, 2, 2)``.
    divergence : callable
        ``divergence(x) -> (n, 2)``, the divergence of the columns,
        ``d_j = dK_0j/dx + dK_1j/dy`` (``Kder`` of the C++ code).
    constant : bool
        True if ``K`` does not depend on ``x``.
    """

    name: str
    value: Field
    divergence: Field
    constant: bool = False

    def trace(self, x) -> np.ndarray:
        """``tr K(x)``, shape ``(n,)``."""
        k = self.value(np.asarray(x, dtype=float))
        return k[:, 0, 0] + k[:, 1, 1]


@dataclass(frozen=True)
class VectorField:
    """An advection field ``b(x)``.

    Attributes
    ----------
    name : str
    value : callable
        ``value(x) -> (n, 2)``.
    divergence : callable
        ``divergence(x) -> (n,)``.
    """

    name: str
    value: Field
    divergence: Field


@dataclass(frozen=True)
class ScalarField:
    """A reaction coefficient ``c(x)``.

    Attributes
    ----------
    name : str
    value : callable
        ``value(x) -> (n,)``.
    """

    name: str
    value: Field


def _xy(x):
    x = np.asarray(x, dtype=float)
    return x[:, 0], x[:, 1]


def _sym(kxx, kxy, kyy):
    kxx, kxy, kyy = np.broadcast_arrays(kxx, kxy, kyy)
    out = np.empty((len(kxx), 2, 2))
    out[:, 0, 0], out[:, 0, 1], out[:, 1, 0], out[:, 1, 1] = \
        kxx, kxy, kxy, kyy
    return out


def _vec(a, b):
    a, b = np.broadcast_arrays(a, b)
    return np.column_stack((a, b)).astype(float)


def constant_tensor(matrix, name: str | None = None) -> Tensor:
    """Return a constant symmetric positive definite tensor."""
    m = np.asarray(matrix, dtype=float)
    if m.shape != (2, 2) or abs(m[0, 1] - m[1, 0]) > 1e-14 * abs(m).max():
        raise ValueError("the tensor must be a symmetric 2x2 matrix")
    if not (m[0, 0] > 0 and np.linalg.det(m) > 0):
        raise ValueError("the tensor must be positive definite")
    return Tensor(
        name or f"[[{m[0, 0]}, {m[0, 1]}], [{m[1, 0]}, {m[1, 1]}]]",
        lambda x: np.broadcast_to(m, (len(x), 2, 2)).copy(),
        lambda x: np.zeros((len(x), 2)), True)


def identity_tensor() -> Tensor:
    """Return the identity (Poisson problem)."""
    return constant_tensor(np.eye(2), "I")


def constant_vector(b, name: str | None = None) -> VectorField:
    """Constant advection field."""
    b = np.asarray(b, dtype=float)
    return VectorField(name or f"({b[0]}, {b[1]})",
                       lambda x: np.tile(b, (len(x), 1)),
                       lambda x: np.zeros(len(x)))


def constant_scalar(c: float, name: str | None = None) -> ScalarField:
    """Constant reaction coefficient."""
    c = float(c)
    return ScalarField(name or f"{c}", lambda x: np.full(len(x), c))


# ---------------------------------------------------------------------------
# diffusion tensors of the C++ code
# ---------------------------------------------------------------------------
def _rotated(kxx, kyy, alpha):
    # K = R(alpha) diag(kxx, kyy) R(alpha)^T, alpha in degrees,
    # R(alpha) the counterclockwise rotation by alpha
    a = np.deg2rad(alpha)
    r = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return constant_tensor(r @ np.diag([kxx, kyy]) @ r.T,
                           f"R({alpha}) diag({kxx}, {kyy}) R({alpha})^T")


def _bls1():
    return Tensor(
        "[[(x+1)^2 + y^2, -x y], [-x y, (x+1)^2]]",
        lambda x: _sym((_xy(x)[0] + 1) ** 2 + _xy(x)[1] ** 2,
                       -_xy(x)[0] * _xy(x)[1], (_xy(x)[0] + 1) ** 2),
        lambda x: _vec(2 * (_xy(x)[0] + 1) - _xy(x)[0], -_xy(x)[1]))


def _bls3():
    return Tensor(
        "[[1 + y^2, -x y], [-x y, 1 + x^2]]",
        lambda x: _sym(1 + _xy(x)[1] ** 2, -_xy(x)[0] * _xy(x)[1],
                       1 + _xy(x)[0] ** 2),
        lambda x: _vec(-_xy(x)[0], -_xy(x)[1]))


def _isotropic(name, f, fx, fy):
    return Tensor(name, lambda x: _sym(f(x), 0.0, f(x)),
                  lambda x: _vec(fx(x), fy(x)))


def _test_ale():
    def e(x):
        return np.exp(_xy(x)[0] + _xy(x)[1])

    def f(x):
        X, Y = _xy(x)  # noqa: N806
        return (X ** 2 + Y ** 3 + 1) * e(x)

    return _isotropic("(x^2 + y^3 + 1) exp(x + y) I", f,
                      lambda x: 2 * _xy(x)[0] * e(x) + f(x),
                      lambda x: 3 * _xy(x)[1] ** 2 * e(x) + f(x))


def _simple0(eps=1e-2):
    return _isotropic("(1 + 0.01 (x + y)) I",
                      lambda x: 1 + eps * (_xy(x)[0] + _xy(x)[1]),
                      lambda x: np.full(len(x), eps),
                      lambda x: np.full(len(x), eps))


def _simple1(eps=1e-2):
    def g(x):
        return eps * np.exp(_xy(x)[0] + _xy(x)[1])
    return _isotropic("(1 + 0.01 exp(x + y)) I", lambda x: 1 + g(x), g, g)


def _simple2():
    return Tensor(
        "[[1 + x + y, -x y], [-x y, 1 + x + y]]",
        lambda x: _sym(1 + _xy(x)[0] + _xy(x)[1], -_xy(x)[0] * _xy(x)[1],
                       1 + _xy(x)[0] + _xy(x)[1]),
        lambda x: _vec(1 - _xy(x)[0], 1 - _xy(x)[1]))


def _simple3():
    return Tensor(
        "[[100, x + y], [x + y, 100]]",
        lambda x: _sym(np.full(len(x), 100.0), _xy(x)[0] + _xy(x)[1],
                       100.0),
        lambda x: np.ones((len(x), 2)))


def _simple4():
    w = 2 * np.pi

    def kxy(x):
        X, Y = _xy(x)  # noqa: N806
        return -X * Y * np.sin(w * X * Y)

    def div(x):
        X, Y = _xy(x)  # noqa: N806
        s, c = np.sin(w * X * Y), np.cos(w * X * Y)
        return _vec(-X * s - w * X * X * Y * c, -Y * s - w * X * Y * Y * c)

    return Tensor(
        "[[1 + y^2, -x y sin(2 pi x y)], [-x y sin(2 pi x y), 1 + x^2]]",
        lambda x: _sym(1 + _xy(x)[1] ** 2, kxy(x), 1 + _xy(x)[0] ** 2),
        div)


PERM_FLAGS = {
    0: "constant [[kxx, kxy], [kxy, kyy]]",
    1: "rotated R(alpha) diag(kxx, kyy) R(alpha)^T, alpha in degrees",
    2: "[[(x+1)^2 + y^2, -x y], [-x y, (x+1)^2]] (BLS test case 1)",
    4: "[[1 + y^2, -x y], [-x y, 1 + x^2]] (BLS test case 3)",
    5: "(x^2 + y^3 + 1) exp(x + y) I",
    60: "(1 + 0.01 (x + y)) I",
    61: "(1 + 0.01 exp(x + y)) I",
    62: "[[1 + x + y, -x y], [-x y, 1 + x + y]]",
    63: "[[100, x + y], [x + y, 100]]",
    64: "[[1 + y^2, -x y sin(2 pi x y)], [., 1 + x^2]]",
}


def permeability(flag: int, kxx: float = 1.0, kyy: float = 1.0,
                 kxy: float = 0.0, alpha: float = 0.0) -> Tensor:
    """Diffusion tensor of the C++ catalogue (``perm_flag``).

    Parameters
    ----------
    flag : int
        One of ``PERM_FLAGS``.
    kxx, kyy, kxy, alpha
        ``perm_kxx``, ``perm_kyy``, ``perm_kxy``, ``perm_alpha``; used by
        flags 0 and 1 (``alpha`` in degrees).
    """
    if flag == 0:
        return constant_tensor([[kxx, kxy], [kxy, kyy]])
    if flag == 1:
        if not (kxx > 0 and kyy > 0):
            raise ValueError("kxx and kyy must be positive")
        return _rotated(float(kxx), float(kyy), float(alpha))
    builders = {2: _bls1, 4: _bls3, 5: _test_ale, 60: _simple0,
                61: _simple1, 62: _simple2, 63: _simple3, 64: _simple4}
    if flag not in builders:
        raise ValueError(f"unknown permeability flag {flag}; available: "
                         f"{sorted(PERM_FLAGS)}")
    return builders[flag]()


# ---------------------------------------------------------------------------
# advection and reaction of the C++ problems
# ---------------------------------------------------------------------------
PBLM_FLAGS = {
    0: "b = (vx, vy), c constant",
    2: "b = (vx x, vy y), c constant",
    3: "b = (vx (-2 y^2 - x + 1), vy (3 x^2 - 2 y + 3)), c = x^2 + y^3 + 1",
}


def velocity(pblm_flag: int, vx: float = 0.0, vy: float = 0.0
             ) -> VectorField:
    """Advection field of the C++ problem ``pblm_flag`` (0, 2 or 3)."""
    vx, vy = float(vx), float(vy)
    if pblm_flag == 0:
        return constant_vector([vx, vy])
    if pblm_flag == 2:
        return VectorField(
            f"({vx} x, {vy} y)",
            lambda x: _vec(vx * _xy(x)[0], vy * _xy(x)[1]),
            lambda x: np.full(len(x), vx + vy))
    if pblm_flag == 3:
        return VectorField(
            f"({vx} (-2 y^2 - x + 1), {vy} (3 x^2 - 2 y + 3))",
            lambda x: _vec(vx * (-2 * _xy(x)[1] ** 2 - _xy(x)[0] + 1),
                           vy * (3 * _xy(x)[0] ** 2 - 2 * _xy(x)[1] + 3)),
            lambda x: np.full(len(x), -vx - 2 * vy))
    raise ValueError(f"unknown problem flag {pblm_flag}; available: "
                     f"{sorted(PBLM_FLAGS)}")


def reaction(pblm_flag: int, c: float = 0.0) -> ScalarField:
    """Reaction coefficient of the C++ problem ``pblm_flag`` (0, 2, 3)."""
    if pblm_flag in (0, 2):
        return constant_scalar(c)
    if pblm_flag == 3:
        return ScalarField("x^2 + y^3 + 1",
                           lambda x: _xy(x)[0] ** 2 + _xy(x)[1] ** 3 + 1)
    raise ValueError(f"unknown problem flag {pblm_flag}; available: "
                     f"{sorted(PBLM_FLAGS)}")
