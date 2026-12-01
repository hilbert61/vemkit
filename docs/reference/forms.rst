Local forms and stabilizations
==============================

Methods of ``vemkit.local2d.LocalElement`` and module
``vemkit.stabilization``.

LocalElement methods
--------------------

- ``consistency()`` -> ``pi_nabla_star^T G~ pi_nabla_star``, ``G~`` =
  ``G`` with row 0 zero (C++ ``stiffness_matrix_consistency``).
- ``stiffness(stab="dofi", projector="nabla", tau=1.0, floor=1.0)`` ->
  ``consistency() + tau (I - P)^T S0 (I - P)``.

  - ``projector``: ``"nabla"`` (``P = pi_nabla``, default, "Basic
    principles") or ``"zero"`` (``P = pi_zero``, C++
    ``stiffness_matrix_stability_term``).
  - ``stab``: ``"dofi"``, ``"diagonal"``, ``"boundary"``.

- ``mass(tau=1.0)`` -> ``pi_zero_star^T H pi_zero_star + tau |E| (I -
  pi_zero)^T (I - pi_zero)`` (dofi only, release 1).
- ``load(f, quad_degree=2k+4)`` -> ``pi_zero_star^T int_E f m`` (C++
  ``compute_virtual_rhs``); ``f(points)`` with points ``(m, 2)``;
  centroid sub-triangle rule.

vemkit.stabilization
--------------------

- ``STABILIZATIONS = ("dofi", "diagonal", "boundary")``,
  ``PROJECTORS = ("nabla", "zero")``.
- ``stabilization_matrix(el, kind="dofi", floor=1.0)`` -> ``S0``:

  - ``"dofi"``: identity.
  - ``"diagonal"``: ``diag(max(floor, K_ii))``, ``K =
    consistency_matrix(el)``; ``floor=0`` -> ``diag(K_ii)``.
  - ``"boundary"``: ``sum_e (h_E / |e|) A1`` on the ``k + 1`` nodes of
    each edge (``A1 = edge_stiffness_1d(k)``) plus identity on the
    interior moments (``k >= 2``).

- ``stabilizing_term(el, kind, projector, floor)`` -> ``(I - P)^T S0
  (I - P)``.
- ``projector_matrix(el, projector)`` -> ``el.pi_nabla`` or
  ``el.pi_zero``.
- ``consistency_matrix(el)``.
- ``edge_stiffness_1d(k)`` -> ``int_0^1 l_i' l_j'`` on the Gauss-Lobatto
  nodes, ``(k+1, k+1)``, exact, cached, read-only.
- ``ValueError`` for an unknown ``stab`` or ``projector``.

Properties checked by the tests
-------------------------------

- ``K`` symmetric; ``K D = B~^T`` (exact on ``P_k``); kernel = constants.
- ``M`` symmetric positive definite; ``M D = C^T``.
- ``load`` exact for ``f`` in ``P_k``: ``load = C^T c``.
- Dilation by ``lambda``: ``K`` unchanged; ``M`` and the load of a
  constant source times ``lambda^2``.
- Unit square, ``k = 1``: book ``eq:square-stiffness``.
- Largest eigenvalue of the dofi ``K`` on a Voronoi mesh: about 2.5
  (k = 1) to 1.7e8 (k = 5) (scaled-monomial moments).

.. automodule:: vemkit.stabilization
   :members:
