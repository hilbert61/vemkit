Orthonormal polynomial bases
============================

Options ``moment_basis`` and ``projection_basis`` (``"monomial"``
default, ``"orthonormal"``) of ``LocalElement``, ``solve_poisson``,
``solve_elliptic``, ``assemble_*``, ``*_local_systems``,
``reduced_matrix`` / ``global_condition_number`` (through
``**options``), ``mesh_local_indicators`` and the example scripts
(``--moment-basis``, ``--projection-basis``).

vemkit.polynomials.TransformedBasis
-----------------------------------

- ``TransformedBasis(monomials, transform=None)``: ``p_j = sum_a T[a,
  j] m_a``; ``T`` block upper triangular in the degree
  (``ValueError`` otherwise); ``T = I`` by default.
- Properties: ``monomials``, ``T``, ``center``, ``h``, ``degree``,
  ``dim``, ``n_poly``.
- ``values``, ``gradients``, ``hessians``, ``laplacians``,
  ``evaluate(c, x)``, ``to_monomials(c)`` (``T c``).
- ``derivative_matrix(i, degree)``, ``laplacian_matrix(degree)``: in
  this basis (``T_{d-1}^{-1} D_m T_d``).

vemkit.local2d.LocalElement
---------------------------

- ``LocalElement(mesh, region, k, constant="vertex_average",
  moment_basis="monomial", projection_basis="monomial")``.
- ``monomials`` (``ScaledMonomials``); ``basis`` (``TransformedBasis``,
  projection basis).
- ``H_monomials``: ``int_E m_a m_b``.
- ``orthonormal_transform``: ``U``, upper triangular, ``(1/|E|) U^T
  H_monomials U = I``; ``orthonormalize(..., "mgs2")``.
- ``moment_transform``: ``S`` (``n_interior x n_interior``); interior
  dofs ``(1/|E|) int_E v q_b``, ``q_b = sum_a S[a, b] m_a``; ``I`` or
  ``U[:ni, :ni]``.
- ``H``, ``D``, ``B``, ``G``, ``G_exact``, ``C``, ``pi_nabla_star``,
  ``pi_zero_star``: in the projection basis; ``pi_nabla``, ``pi_zero``
  unchanged in meaning.
- ``C``: enhancement against the monomials of degree ``k - 1``, ``k``
  (``T^T C_monomial``) -> the enhanced space does not depend on the
  projection basis.
- ``dof_values(func, quad_degree)``: dofs with the moments of the
  moment basis.
- ``vemkit.dofs.dof_values``: monomial moments (unchanged).

Effects
-------

- ``projection_basis``: same discrete solution (up to round-off);
  better accuracy of the projections.
- ``moment_basis``: different interior unknowns, stabilization and
  solution; same rates; better conditioning.
- ``vemkit.elliptic.gradient_projection``: uses ``C[:n_poly(k-2)]``
  (moments in the projection basis); valid for all four combinations.
- ``DiscreteSolution.element(r)`` rebuilds the element with the
  solver's bases.

Measured (Voronoi meshes; 32 x 32 squares)
-------------------------------------------

- ``max |Pi-nabla D - I|``, ``k = 5``: 1.7e-5 (monomial) -> 9.2e-11
  (orthonormal projection basis).
- Patch test, ``k = 5``: 4.6e-12 -> 1.2e-14 (both orthonormal).
- Global condition number, squares, ``k = 1 .. 5``: monomial moments
  2.1e2, 8.1e3, 6.2e5, 5.0e7, 3.2e9; orthonormal moments 2.1e2, 8.1e3,
  2.8e4, 1.0e5, 2.4e5; condensed (either basis) 2.1e2, 8.3e2, 1.2e3,
  1.8e3, 2.0e3.
- Largest local stiffness ratio, 50 Voronoi cells, ``k = 1 .. 5``:
  monomial 6.5e1, 1.6e3, 7.8e6, 2.6e10, 6.6e13; orthonormal 6.5e1,
  1.6e3, 9.7e3, 3.5e4, 9.5e4.

Tests
-----

- ``TransformedBasis`` vs monomials (values, derivatives, Laplacian,
  triangularity check).
- Orthonormality of ``U``; projections exact on ``P_k`` (``k = 1 ..
  5``, four combinations).
- Patch test (``k = 1 .. 4``, four combinations, five mesh families);
  general problem with constant coefficients.
- Projection basis leaves the solution unchanged; optimal rates with
  orthonormal moments; condensation with orthonormal bases.
- Conditioning: local ratio and global condition number reduced.
