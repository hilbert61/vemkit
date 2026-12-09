The nonconforming method
========================

Module ``vemkit.nonconforming`` (book, Chapter 13). Poisson problem in
two dimensions, degrees ``k >= 1``.

Degrees of freedom
------------------

- (N1) ``(1/|e|) int_e v q_beta``, ``beta = 0 .. k-1``, per edge; the
  edge polynomials are oriented as the mesh face (first to second
  vertex).

  - ``edge_basis="monomial"`` (default, book): ``q_beta = s^beta``,
    ``s = (x - x_e) . t_e / h_e`` in ``[-1/2, 1/2]``.
  - ``edge_basis="legendre"``: ``q_beta = sqrt(2 beta + 1) P_beta(2 s)``
    (orthonormal for ``(1/|e|) int_e``).

- (N2) ``(1/|E|) int_E v m_alpha``, ``|alpha| <= k - 2``, scaled
  monomials of the region.
- Local order: ``k e + beta`` for local edge ``e`` (vertices ``e`` and
  ``e + 1``), then ``k n + alpha``.
- Global order: ``k F + beta`` for face ``F``; ``k nF + nR alpha + E``
  for the interior moments of region ``E``.

Functions
---------

- ``edge_moments(func, p0, p1, k, n_points=None, basis="monomial")`` ->
  ``(k,)``; Gauss-Legendre with ``k + 3`` points by default; edge
  polynomials oriented from ``p0`` to ``p1``.
- ``solve_poisson_nc(mesh, k, problem, *, tau=1.0, quad_degree=None,
  load="enhanced", edge_basis="monomial")`` -> ``NCDiscreteSolution``.

  - Dirichlet: edge moments of ``g_D`` on the Dirichlet faces.
  - Neumann: ``|e|`` times the coefficients of the ``L^2(e)``
    projection of ``g_N`` onto ``P_{k-1}(e)``.
  - At least one Dirichlet face is required.

- ``compute_errors_nc(sol, exact, quad_degree=None)`` ->
  ``ErrorRecord`` with ``u - Pi^nabla_k u_h``: broken ``H^1``
  seminorm, ``L^2`` norm, maximum at the quadrature points.

Classes
-------

- ``NCLocalElement(mesh, region, k, edge_basis="monomial")``

  - Sizes: ``n_edge``, ``n_interior``, ``n_dofs = k n + k(k-1)/2``,
    ``n_poly``; ``edge_dofs(e)``, ``interior_dofs()``,
    ``edge_geometry(e)`` -> ``(p0, p1, normal, (mid, length,
    tangent))``.
  - ``D`` (dofs of the scaled monomials), ``B`` (Green's formula, row
    0: boundary mean for ``k = 1``, cell mean for ``k >= 2``),
    ``G = B D``, ``pi_nabla_star``, ``pi_nabla``.
  - ``H``, ``C`` (enhanced moments), ``pi_zero_star`` (enhanced
    ``L^2`` projection onto ``P_k``), ``pi_zero_low_star``
    (``L^2`` projection onto ``P_{k-2}``).
  - ``consistency()``, ``stiffness(tau=1.0)`` (dofi:
    ``tau (I - pi_nabla)^T (I - pi_nabla)``), ``load(f,
    quad_degree=None, kind="enhanced")``, ``dof_values(func,
    quad_degree=None, edge_points=None)``.

- ``NCGlobalDofs(mesh, k)``: ``n_dofs``, ``face_dofs(faces)``,
  ``local_to_global(region)``.
- ``NCDiscreteSolution``: ``mesh``, ``k``, ``gdofs``, ``u``,
  ``residual``, ``options`` (``tau``, ``load``, ``edge_basis``),
  ``info`` (``n_dofs``, ``n_unknowns``, ``nnz``); ``local_dofs(r)``,
  ``element(r)``, ``projection(r)``.

Tests
-----

``tests/test_nonconforming.py``: dimensions and global numbering;
reproduction of ``P_k`` by both projections; ``G`` against the polygon
integrals; projection from the moments of a smooth function; symmetry
and kernel of the stiffness; orientation of the edge moments; patch
test (``k = 1, 2, 3``, six mesh families, both edge bases, mixed
conditions); Crouzeix-Raviart on triangles (``k = 1``); rates on
squares and Voronoi meshes (Legendre basis); loss of one ``L^2`` order
for ``k = 2`` with ``load="original"``.
