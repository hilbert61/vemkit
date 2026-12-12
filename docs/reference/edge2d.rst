Two-dimensional edge virtual elements
=====================================

Module ``vemkit.edge2d`` (book, Section 16.2; Chapter 25, Sections
25.1 and 25.3).

Spaces
------

- Edge space ``V^e_k(E)`` of ``eq:cur-edge-2d``, ``k >= 1``: ``v . t``
  in ``P_k`` on each edge, ``div v`` in ``P_k``, ``rot v`` in
  ``P_{k-1}``; ``rot v = d_1 v_2 - d_2 v_1``, ``ROT q = (d_2 q,
  -d_1 q)``. Dimension ``edge_dimension(k, N) = (k + 1) N + n_poly(k)
  + n_poly(k - 1) - 1``.
- Nodal space ``V^n_{k+1}(E)`` of ``eq:cur-nodal-2d``. Dimension
  ``nodal_dimension(k, N) = (k + 1) N + n_poly(k)``.
- ``eps``, ``mu``: positive constants (``ValueError`` otherwise, and
  for ``k < 1``).

Local unknowns of the edge space, in this order:

- (E1) ``(1/|e|) int_e v . t s^b``, ``0 <= b <= k``, edge by edge in the
  order of ``mesh.get_regn_face``; ``t`` counterclockwise,
  ``s = (x - x_e) . t / |e|``;
- (E2) ``(1/(h_E |E|)) int_E v . x* m_a``, ``|a| <= k``,
  ``x* = x - x_E``, ``x_E`` the centroid;
- (E3) ``(h_E/|E|) int_E rot v m_a``, ``1 <= |a| <= k - 1``.

Fields of ``[P_m]^2``: componentwise basis ``(m_a, 0)``, then
``(0, m_a)``, ``a < n_poly(m)``.

Class ``EdgeLocalElement2D(mesh, region, k, eps=1.0, mu=1.0)``
--------------------------------------------------------------

Sizes and numbering: ``n_dofs``, ``n_edge_dofs``, ``n_e2``, ``n_e3``,
``n_interior``, ``n_edges``; ``edge_slice(e)``; ``edge_signs``;
``dof_signs`` (local unknown = sign * global unknown,
``sigma^(b + 1)`` on (E1), 1 on the interior).

Geometry: ``edge_frame(e)`` -> ``p0, p1, midpoint, length, tangent``;
``edge_rule(e, n)`` -> points, weights (sum ``|e|``), ``s``;
``edge_gram`` -> ``(1/|e|) int_e s^b s^c``.

Polynomial algebra:

- ``monomials``: scaled monomials of degree ``k + 2``;
- ``H_full``; ``H(m)``, ``H2(m)``: Gram matrices of the monomials and of
  the componentwise basis of degree ``m``;
- ``split_matrix(m)``: columns ``ROT m_g`` (``1 <= |g| <= m + 1``) and
  ``x* m_a`` (``|a| <= m - 1``), square, invertible
  (``eq:em-koszul-2d``).

Computable quantities (cached):

- ``rot_moments`` (``n_poly(k-1) x ndof``): ``int_E rot v m_a``; mean
  from (E1), the rest from (E3);
- ``rot_star``: coefficients of ``rot v``;
- ``boundary_moments`` (``n_poly(k+2) x ndof``):
  ``sum_e int_e (v . t) m_g``;
- ``edge_trace_gram``: ``sum_e int_e (v . t)(w . t)``;
- ``vector_moments(m)``, ``m in {k, k + 1}``: ``int_E v . q`` for the
  componentwise basis (Green formula ``eq:em-green-2d``);
- ``pi_star``, ``pi_star_k1``: ``Pi^0_k`` and ``Pi^0_{k+1}`` in the
  componentwise bases;
- ``D`` (``ndof x 2 n_poly(k)``): unknowns of the componentwise basis
  of ``[P_k]^2``; ``pi = D pi_star``.

Local forms (symmetrized, ``(A + A^T)/2``):

- ``stiffness()``: ``int_E mu^{-1} rot v rot w`` (exact);
- ``stabilization_form()``: ``S^E_e`` of ``eq:em-stab-2d``,
  ``h_E edge_trace_gram + h_E^2 int rot rot
  + int Pi^0_{k+1} . Pi^0_{k+1}``;
- ``mass_consistency()``: ``eps int_E Pi^0_k v . Pi^0_k w``;
- ``mass_stabilization()``: ``eps S^E_e((I - pi) v, (I - pi) w)``;
- ``mass(tau=1.0)``: ``eq:em-form-tau``.

Data: ``dof_values(field, quad_degree=None)``: interpolant;
``field(x)`` returns shape ``(n, 2)``; default degree ``2 k + 6``;
(E3) through the Green formula.

Global level
------------

- ``edge_global_map(mesh, k)`` -> ``maps, n_global, boundary``:
  ``k + 1`` unknowns per face (tangent from the first to the second
  vertex of the face), then ``n_poly(k) + n_poly(k - 1) - 1`` per
  element; ``boundary``: the unknowns of the boundary faces.
- ``assemble_edge2d(mesh, k, eps=1.0, mu=1.0)`` -> ``EdgeSystem2D``.
- ``EdgeSystem2D``: ``K``, ``Mc``, ``Ms`` (CSR, all unknowns),
  ``free`` (unknowns of ``V^e_{h,0}``), ``maps``, ``elements``;
  ``n_global``, ``n_free``; ``matrices(tau=1.0)`` -> ``K0, M0`` on
  ``V^e_{h,0}``, with ``M0 = Mc + tau Ms``.
- ``edge_interpolant(mesh, k, field, elements=None)``: global unknowns
  of the interpolant.

Nodal space and discrete gradient
---------------------------------

- Global nodal unknowns: vertex values; ``k`` moments
  ``(1/|e|) int_e q s^b``, ``0 <= b <= k - 1``, per face (``s`` along
  the face tangent); ``n_poly(k)`` moments
  ``(1/|E|) int_E grad q . x* m_a`` per element.
- ``nodal_free_dofs(mesh, k)``: unknowns of ``V^n_{h,0}``.
- ``nodal_interpolant(mesh, k, q, grad_q, quad_degree=None)``.
- ``discrete_gradient(mesh, k)``: sparse matrix, edge unknowns x nodal
  unknowns (global numbering); face rows by integration by parts,
  (E2) rows ``1/h_E`` times the interior nodal unknowns, (E3) rows
  zero.

Properties checked by ``tests/test_edge2d.py``
----------------------------------------------

- ``pi_star D = I``; ``pi_star_k1 D`` = embedding of ``[P_k]^2``;
  ``Pi^0_k Pi^0_{k+1} = Pi^0_k`` on the whole local space.
- ``rot`` exact on ``[P_k]^2``; ``D^T mass(tau) D = eps H2(k)`` for
  ``tau`` in ``{0, 1, 10}``; ``rank mass(0) = 2 n_poly(k)``;
  ``mass(1)`` positive definite; ``h^2`` scaling of the mass, scale
  invariance of the stiffness.
- Shared faces: neighbours write equal global unknowns.
- ``G (nodal interpolant of q) = edge interpolant of grad q`` for
  ``q`` of degree ``k + 1``; ``K G = 0``; ``rank G0 = dim V^n_{h,0}``;
  ``rank K0 = dim V^e_{h,0} - dim V^n_{h,0}
  = n_region n_poly(k - 1) - 1``.
- Dense eigensolve: number of zero eigenvalues ``= dim V^n_{h,0}``
  (``eq:em-eigen-kernel``); first twelve positive eigenvalues on the
  unit square within 1 percent (``k = 2``, perturbed quadrilaterals,
  ``n = 8``); eigenvalues nonincreasing in ``tau``.
