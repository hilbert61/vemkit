Mixed virtual elements for the Darcy problem
============================================

Module ``vemkit.mixed`` (book, Chapter 15, Sections 15.2-15.3).

Problem: ``u = -K grad p``, ``div u = f`` in the domain, ``p = g`` on
the boundary; ``K`` constant, symmetric, positive definite.

Local space and unknowns
------------------------

- Space ``V_k(E)`` of ``eq:mix-local-space``, ``k >= 0``; dimension
  ``(k + 1) N + (k + 1)^2 - 1`` (``mixed_dimension(k, N)``).
- Local unknowns, in this order:

  - (F1) ``(1/|e|) int_e v . n_e s^b``, ``0 <= b <= k``, edge by edge
    in the order of ``mesh.get_regn_face``; ``n_e`` outward,
    ``s = (x - x_e) . t_e / |e|`` with ``t_e`` counterclockwise;
  - (F2) ``(h_E/|E|) int_E v . grad m_a``, ``1 <= |a| <= k``;
  - (F3) ``(1/(h_E |E|)) int_E v . x_perp m_a``, ``|a| <= k - 1``.

- Fields of ``[P_k]^2``: componentwise basis ``(m_a, 0)``, then
  ``(0, m_a)``, ``a < n_poly(k)``.
- Pressures: discontinuous, scaled monomials of degree ``k``.

Class ``MixedLocalElement(mesh, region, k, K=None)``
----------------------------------------------------

Raises ``ValueError`` for ``k < 0`` or a ``K`` that is not symmetric
positive definite. ``K=None`` is the identity.

Sizes and numbering:

- ``n_dofs``, ``n_edge_dofs``, ``n_f2``, ``n_f3``, ``n_interior``,
  ``n_poly`` (``dim P_k``), ``n_edges``;
- ``edge_slice(e)``: (F1) unknowns of edge ``e``;
- ``edge_signs``: ``+1`` if the element is the left region of the face;
- ``dof_signs``: local unknown = ``dof_signs * global unknown``.

Geometry: ``edge_frame(e)`` -> ``p0, p1, midpoint, length, tangent,
outward normal``; ``edge_rule(e, n)`` -> points, weights (sum ``|e|``),
``s``; ``edge_gram`` -> ``(1/|e|) int_e s^b s^c``.

Matrices (cached):

- ``H`` / ``H_full``: Gram matrices of the monomials of degree ``k`` /
  ``k + 1``; ``H2``: Gram matrix of the componentwise basis;
- ``D`` (``ndof x 2 n_poly(k)``): unknowns of the componentwise basis;
- ``boundary_moments`` (``n_poly(k+1) x ndof``):
  ``sum_e int_e v . n m_g``;
- ``grad_moments`` (``n_poly(k) x ndof``): ``int_E v . grad m_a`` from
  (F2);
- ``div_moments``, ``div_star``: moments and coefficients of
  ``div v`` (``lem:mix-div``);
- ``divergence``: ``b(v, q) = -int_E div v q``, shape
  ``(n_poly(k), ndof)``;
- ``split_matrix``: ``grad m_g`` (``1 <= |g| <= k + 1``) and
  ``x_perp m_a`` (``|a| <= k - 1``) in the componentwise basis
  (``eq:mix-split``), square, invertible;
- ``split_moments``: ``int_E v . w`` for these fields;
- ``M``: ``int_E v . q`` for the componentwise basis
  (``eq:mix-projection-moments``);
- ``pi_star = H2^{-1} M``, ``pi = D pi_star``: ``L^2`` projection onto
  ``[P_k]^2``;
- ``A_K = K^{-1} (x) H``: ``int_E K^{-1} p . q``.

Local forms:

- ``nu``: mean eigenvalue of ``K^{-1}``;
- ``consistency()``: ``pi_star^T A_K pi_star``;
- ``stabilization()``: ``nu |E| (I - pi)^T (I - pi)``
  (``eq:mix-stab-dofi``);
- ``stiffness()``: their sum (``eq:mix-local-form``).

Data:

- ``dof_values(field, quad_degree=None)``: interpolant; ``field(x)``
  returns shape ``(n, 2)``; default degree ``2 k + 6``;
- ``pressure_load(f, quad_degree=None)``: ``-int_E f m_a``;
- ``boundary_load(e, g, n_points=None)``: ``-int_e g v . n`` on the
  (F1) unknowns of edge ``e``;
- ``pressure_projection(p, quad_degree=None)``: ``Pi^0_k p`` in the
  monomials.

Problems
--------

- ``MixedProblem(name, pressure, gradient, hessian, K)``: callables on
  points of shape ``(n, 2)`` (gradient ``(n, 2)``, Hessian
  ``(n, 2, 2)``); methods ``flux(x) = -K grad p`` and
  ``source(x) = -K : hess p``.
- ``SinePressure(K=None)``: ``p = sin(pi x) sin(pi y)``, zero on the
  boundary of the unit square.
- ``PolynomialPressure(degree, K=None, seed=0)``: random polynomial in
  ``x - 1/2``; with ``degree = k + 1`` the patch test.

Global system
-------------

- ``mixed_global_map(mesh, k)`` -> ``(flux_maps, n_flux, n_pressure)``.
  Flux unknowns: ``k + 1`` per face (``face * (k + 1) + b``), oriented
  by the face (normal ``(t_y, -t_x)``, edge variable from the first to
  the second vertex); then the interior unknowns element by element.
  Pressures: ``n_poly(k)`` per element.
- ``solve_mixed(mesh, k, problem)`` -> ``MixedSolution``; boundary
  pressure ``problem.pressure``; sparse LU of the saddle-point matrix
  (``eq:mix-matrix``).
- ``MixedSolution``: ``flux``, ``pressure``, ``elements``,
  ``flux_maps``, ``residual`` (relative); ``local_flux(r)``,
  ``local_pressure(r)``.

Errors
------

- ``compute_mixed_errors(sol, problem, quad_degree=None)`` ->
  ``MixedErrorRecord`` (default degree ``2 k + 8``):

  - ``flux``: ``||u - Pi^0_k u_h||``;
  - ``div``: ``||f - div u_h||``;
  - ``pressure``: ``||p - p_h||``;
  - ``pressure_proj``: ``||Pi^0_k p - p_h||``;

  each with ``_abs`` and ``_rel`` (divided by the norm of the exact
  field). Expected orders: ``k + 1``, and ``k + 2`` for
  ``pressure_proj``.
- ``write_mixed_csv(path, records)``.

Tests
-----

``tests/test_mixed.py``: dimension; projection reproduces ``[P_k]^2``;
dofs of polynomial fields; exact moments and divergence; Green's
formula against (F2); symmetry, positivity and consistency of the local
form; commuting divergence; invalid input; patch test (``k = 0, 1, 2``,
six mesh families); flux continuity and conservation; convergence on
Voronoi meshes (``k = 0, 1``) and the CSV writer.
