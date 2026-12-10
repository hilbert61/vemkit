Stokes flow: the local elements
===============================

Module ``vemkit.stokes`` (book, Chapter 22, Sections 22.2-22.3).
Pressures: discontinuous, degree ``k - 1``, scaled monomials of the
element.

Functions
---------

- ``divfree_dimension(k, n_edges)``: ``2 k N + (k-1)(k-2)/2 +
  k(k+1)/2 - 1`` (``eq:fl-dim``).

Classes
-------

- ``DivFreeLocalElement(mesh, region, k, nu=1.0)``, ``k >= 2``.

  - Local unknowns, in order: nodal values of ``u_x`` (``k N``), nodal
    values of ``u_y`` (``k N``), (D3) ``(1/|E|) int v . g_j``, (D4)
    ``(h_E/|E|) int div v m_a``, ``1 <= a < n_poly(k-1)``.
  - Index helpers: ``component_nodes(c)``, ``gperp_dofs()``,
    ``divmom_dofs()``; sizes ``n_nodes``, ``n_gperp``, ``n_divmom``,
    ``n_dofs``, ``n_pressure``, ``n_vpoly``.
  - ``gperp_basis``: basis of ``G_{k-2}^perp`` (columns, componentwise
    coefficients of ``[P_{k-2}]^2``), ``L^2``-orthogonal to
    ``grad P_{k-1}``, orthonormal for ``(1/|E|) int``.
  - ``div_star``: coefficients of ``div v`` in ``P_{k-1}``.
  - ``M``: ``int v . q``, ``q`` in ``[P_{k-2}]^2``; ``pi0_star``: ``L^2``
    projection onto ``[P_{k-2}]^2``.
  - ``D``, ``B_green``, ``B`` (constants fixed by the cell means),
    ``G``, ``G_exact``, ``pi_star``, ``pi``: energy projection onto
    ``[P_k]^2`` (``eq:fl-projection``).
  - ``consistency()``, ``stabilization()`` (dofi),
    ``stiffness(tau=1.0) = nu (consistency + tau stabilization)``
    (``eq:fl-ah``).
  - ``divergence_matrix()``: ``b(v, m_a) = -int m_a div v``, shape
    ``(n_pressure, n_dofs)``.
  - ``load(f)``: ``int f . Pi^0_{k-2} v``, ``f(points) -> (m, 2)``.
  - ``dof_values(func)``: interpolation; (D3) by a region rule, (D4) by
    Green's formula (no derivatives of ``func``).

- ``ComponentwiseStokesElement(mesh, region, k, nu=1.0,
  consistency="gradient")``, ``k >= 1`` (inf-sup needs ``k >= 2``).

  - Local unknowns: those of ``ElasticLocalElement`` (``u_x`` then
    ``u_y``); attributes ``elastic``, ``scalar``.
  - ``consistency="gradient"``: ``int Pi^0_{k-1} grad u : Pi^0_{k-1}
    grad v`` (Manzini-Mazzia); ``"nabla"``: ``int grad Pi^nabla u :
    grad Pi^nabla v``.
  - ``grad_star``: ``Pi^0_{k-1}`` of ``d_x v`` and ``d_y v`` for one
    component.
  - ``stabilization()``: dofi on ``(I - Pi^nabla)``, each component;
    ``stiffness(tau=1.0)``.
  - ``pi_div_star``, ``divergence_matrix()``: ``b(v, m_a) = -int m_a
    Pi^0_{k-1} div v`` (``eq:fl-bh``).
  - ``load(f, load="low")``: ``"low"`` or ``"enhanced"``, as
    ``ElasticLocalElement.load``; ``dof_values(func)``.

Constants
---------

- ``CONSISTENCIES = ("gradient", "nabla")``.

Tests
-----

``tests/test_stokes.py`` (48 tests): counts and pentagon; basis of
``G_{k-2}^perp``; interpolation of polynomials; projection, moments,
Green's formula and divergence exact on ``[P_k]^2``; consistency
against arbitrary virtual functions; kernel = constants; load exact for
data of degree ``k - 2``; componentwise consistency (both terms),
projected gradient, agreement of the two divergence matrices.
