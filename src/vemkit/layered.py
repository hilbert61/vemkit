"""Darcy flow in layered media (book Section 23.7).

The unit square is divided into ``L`` horizontal layers by the interfaces
``0 = y_0 < y_1 < ... < y_L = 1``, and the permeability is a constant
multiple of the identity in each layer, ``K = kappa_j I`` for
``y_j < y < y_{j+1}``. The meshes of
:mod:`meshmanager.generators.layered` are aligned with the interfaces
and store the layer index of each cell in its region flag; this module
evaluates the permeability from the ordinate of the point, which gives
the same value at every point strictly inside a cell.

The test solution generalizes the jump test of Section 7.2 to several
layers (equally spaced interfaces ``y_j = j/L``)::

    u = sin(pi x) sin(L pi y) / kappa(y),
    f = (1 + L**2) pi**2 sin(pi x) sin(L pi y).

It vanishes on every interface and on the boundary, so it is continuous;
its normal flux ``kappa du/dy = L pi sin(pi x) cos(L pi y)`` is continuous
across the interfaces; and ``f`` does not depend on ``kappa``.

The error of Theorem 23.1 is the energy error weighted by the
permeability, :func:`weighted_energy_error`. In this norm the layers
with a large permeability carry little weight (there ``grad u`` is of
order ``1/kappa``), so the relative energy error of each layer,
:func:`layer_energy_errors`, is also needed to see the behaviour of the
method in every layer (as in the jump test of Section 7.2, where the
errors are computed on each half separately).
"""

from __future__ import annotations

import numpy as np

from .coefficients import Tensor
from .problems import EllipticProblem, Solution
from .quadrature import region_rule

__all__ = [
    "layer_energy_errors",
    "layer_index",
    "layered_interfaces",
    "layered_problem",
    "layered_sine_solution",
    "layered_tensor",
    "weighted_energy_error",
]


def layered_interfaces(layers: int, interfaces=None) -> np.ndarray:
    """Return ``[0, y_1, ..., y_{L-1}, 1]`` (equally spaced by default).

    Same convention as :func:`meshmanager.generators.layer_interfaces`.
    """
    if layers < 1:
        raise ValueError("layers must be at least 1")
    if interfaces is None:
        return np.linspace(0.0, 1.0, layers + 1)
    y = np.concatenate(([0.0], np.asarray(interfaces, dtype=float).ravel(),
                        [1.0]))
    if y.size != layers + 1 or np.any(np.diff(y) <= 0.0):
        raise ValueError("give layers - 1 increasing interfaces in (0, 1)")
    return y


def layer_index(x, yl) -> np.ndarray:
    """Index ``j`` of the layer that contains each point (by its ordinate).

    A point on an interface is assigned to the layer above it; the
    quadrature points of the cells of an aligned mesh never lie on an
    interface.
    """
    y = np.asarray(x, dtype=float)[:, 1]
    j = np.searchsorted(np.asarray(yl)[1:-1], y, side="right")
    return j.astype(np.int64)


def layered_tensor(values, interfaces=None) -> Tensor:
    """Permeability ``kappa_j I`` in layer ``j``.

    Parameters
    ----------
    values : sequence of float
        ``kappa_0, ..., kappa_{L-1}`` (positive), bottom layer first.
    interfaces : array_like, optional
        Interior interfaces (default equally spaced).
    """
    kap = np.asarray(values, dtype=float).ravel()
    if np.any(kap <= 0.0):
        raise ValueError("the permeabilities must be positive")
    yl = layered_interfaces(kap.size, interfaces)

    def value(x):
        k = kap[layer_index(x, yl)]
        out = np.zeros((k.size, 2, 2))
        out[:, 0, 0] = out[:, 1, 1] = k
        return out

    name = "layers " + " | ".join(f"{v:g}" for v in kap)
    return Tensor(name, value,
                  lambda x: np.zeros((len(np.asarray(x)), 2)))


def layered_sine_solution(values) -> Solution:
    """``u = sin(pi x) sin(L pi y) / kappa(y)`` on ``L`` equal layers."""
    kap = np.asarray(values, dtype=float).ravel()
    if np.any(kap <= 0.0):
        raise ValueError("the permeabilities must be positive")
    L = kap.size  # noqa: N806
    yl = layered_interfaces(L)
    m = L * np.pi

    def inv(x):
        return 1.0 / kap[layer_index(x, yl)]

    def value(x):
        x = np.asarray(x, dtype=float)
        return np.sin(np.pi * x[:, 0]) * np.sin(m * x[:, 1]) * inv(x)

    def gradient(x):
        x = np.asarray(x, dtype=float)
        sx, cx = np.sin(np.pi * x[:, 0]), np.cos(np.pi * x[:, 0])
        sy, cy = np.sin(m * x[:, 1]), np.cos(m * x[:, 1])
        g = np.column_stack((np.pi * cx * sy, m * sx * cy))
        return g * inv(x)[:, None]

    def hessian(x):
        x = np.asarray(x, dtype=float)
        sx, cx = np.sin(np.pi * x[:, 0]), np.cos(np.pi * x[:, 0])
        sy, cy = np.sin(m * x[:, 1]), np.cos(m * x[:, 1])
        h = np.empty((x.shape[0], 2, 2))
        h[:, 0, 0] = -np.pi ** 2 * sx * sy
        h[:, 0, 1] = h[:, 1, 0] = np.pi * m * cx * cy
        h[:, 1, 1] = -m ** 2 * sx * sy
        return h * inv(x)[:, None, None]

    name = (f"sin(pi x) sin({L} pi y) / kappa(y), kappa = "
            + " | ".join(f"{v:g}" for v in kap))
    return Solution(name, value, gradient, hessian)


def layered_problem(values) -> EllipticProblem:
    """``-div(K grad u) = f`` with the layered sine solution.

    Dirichlet conditions on the whole boundary (``u = 0`` there).
    """
    return EllipticProblem(layered_sine_solution(values),
                           diffusion=layered_tensor(values))


def weighted_energy_error(sol, exact, tensor,
                          quad_degree: int | None = None):
    """Energy error weighted by the permeability.

    ``E_K = (sum_E int_E K (grad u - grad Pi^nabla_k u_h) .
    (grad u - grad Pi^nabla_k u_h))^{1/2}``, the norm of Theorem 23.1,
    and its relative value ``E_K / (int K grad u . grad u)^{1/2}``.

    Parameters
    ----------
    sol : vemkit.solve.DiscreteSolution
    exact : vemkit.problems.Solution
    tensor : vemkit.coefficients.Tensor
    quad_degree : int, optional
        Degree of the element rule (default ``2 k + 4``).

    Returns
    -------
    tuple of float
        ``(E_K, E_K / |u|_K)``.
    """
    mesh, k = sol.mesh, sol.k
    deg = 2 * k + 4 if quad_degree is None else int(quad_degree)
    e = n = 0.0
    for r in range(mesh.n_region()):
        el = sol.element(r)
        x, w = region_rule(mesh, r, deg)
        c = el.pi_nabla_star @ sol.local_dofs(r)
        gu = exact.gradient(x)
        d = gu - np.einsum("nps,p->ns", el.basis.gradients(x), c)
        kx = tensor.value(x)
        e += w @ np.einsum("ni,nij,nj->n", d, kx, d)
        n += w @ np.einsum("ni,nij,nj->n", gu, kx, gu)
    e, n = float(np.sqrt(e)), float(np.sqrt(n))
    return e, (e / n if n > 0.0 else e)


def layer_energy_errors(sol, exact, n_layers: int | None = None,
                        quad_degree: int | None = None) -> np.ndarray:
    """Relative energy error in each layer.

    ``|u - Pi^nabla_k u_h|_{1,layer j} / |u|_{1,layer j}``, the cells of
    layer ``j`` being those with region flag ``j`` (as set by the layered
    generators of meshmanager).

    Parameters
    ----------
    sol : vemkit.solve.DiscreteSolution
    exact : vemkit.problems.Solution
    n_layers : int, optional
        Number of layers (default: largest region flag plus one).
    quad_degree : int, optional
        Degree of the element rule (default ``2 k + 4``).

    Returns
    -------
    numpy.ndarray
        One relative error per layer.
    """
    mesh, k = sol.mesh, sol.k
    deg = 2 * k + 4 if quad_degree is None else int(quad_degree)
    flags = np.array([mesh.get_fR(r) for r in range(mesh.n_region())])
    if np.any(flags < 0):
        raise ValueError("the region flags must be the layer indices")
    nl = int(flags.max()) + 1 if n_layers is None else int(n_layers)
    e, n = np.zeros(nl), np.zeros(nl)
    for r in range(mesh.n_region()):
        el = sol.element(r)
        x, w = region_rule(mesh, r, deg)
        c = el.pi_nabla_star @ sol.local_dofs(r)
        gu = exact.gradient(x)
        d = gu - np.einsum("nps,p->ns", el.basis.gradients(x), c)
        e[flags[r]] += w @ (d ** 2).sum(axis=1)
        n[flags[r]] += w @ (gu ** 2).sum(axis=1)
    return np.sqrt(e / np.where(n > 0.0, n, 1.0))
