Polynomial spaces
=================

Module ``vemkit.polynomials``. Book: Chapter 2 (``eq:dim-Pk``,
``eq:scaled-monomials``, ``eq:monomials-2d``); orthonormal bases,
Chapter 7.

Counting and indexing
---------------------

- ``n_poly(k, dim=2)``: ``binom(k + dim, dim)``; ``n_poly(-1) == 0``;
  ``ValueError`` for ``k < -1`` or ``dim`` not in ``{2, 3}``.
- ``exponents(k, dim=2)``: integer array ``(n_poly(k, dim), dim)``.

  - 2D: degree by degree, decreasing power of ``xi``:
    ``(0,0), (1,0), (0,1), (2,0), (1,1), (0,2), ...``
  - 3D: degree by degree, decreasing power of ``xi``, then of ``eta``:
    ``(0,0,0), (1,0,0), (0,1,0), (0,0,1), (2,0,0), (1,1,0), (1,0,1),
    (0,2,0), (0,1,1), (0,0,2), ...``
  - Hierarchical: ``exponents(k)[:n_poly(j)] == exponents(j)``.

- ``index(alpha)``: position of ``alpha``; in 2D
  ``b + d(d+1)/2``, ``d = a + b`` (C++ ``Poly2D::ab_to_ip``).

ScaledMonomials
---------------

``ScaledMonomials(center, h, k)``; ``m_alpha(x) = ((x - center)/h)^alpha``.

- ``ScaledMonomials.from_region(mesh, region, k)``: centre
  ``mesh.coords_R(region)`` (area centroid), ``h = mesh.h_regn(region)``
  (diameter).
- Attributes: ``center``, ``h``, ``degree``, ``dim``, ``n_poly``,
  ``exponents``.
- Pointwise (``points``: ``(n, dim)`` or ``(dim,)``):

  - ``values(points)`` -> ``(n, n_poly)``
  - ``gradients(points)`` -> ``(n, n_poly, dim)``
  - ``hessians(points)`` -> ``(n, n_poly, dim, dim)``
  - ``laplacians(points)`` -> ``(n, n_poly)``
  - ``evaluate(coeffs, points)`` -> ``values(points) @ coeffs``

- On coefficients (``p = sum_alpha c_alpha m_alpha``):

  - ``derivative_matrix(i, degree=k)`` -> ``(n_poly(degree-1),
    n_poly(degree))``; entry ``alpha_i / h`` at row
    ``index(alpha - e_i)``.
  - ``laplacian_matrix(degree=k)`` -> ``(n_poly(degree-2),
    n_poly(degree))``; ``sum_i D_i^(degree-1) D_i^(degree)``.
  - ``change_basis(other)`` -> ``(other.n_poly, n_poly)``; requires
    ``other.degree >= degree`` and the same ``dim``.

- Errors: ``ValueError`` for ``dim`` not in ``{2, 3}``, ``h <= 0``,
  ``k < 0``, points with the wrong number of columns, a direction out of
  range, a degree out of range.

orthonormalize
--------------

``orthonormalize(gram, method="mgs2") -> U`` with
``U.T @ gram @ U = I``; column ``j`` = coefficients of the ``j``-th
orthonormal function.

- ``"mgs2"`` (default): modified Gram-Schmidt in the ``gram`` inner
  product, two orthogonalization passes per vector; ``U`` upper
  triangular with positive diagonal.
- ``"cholesky"``: ``U = L^{-T}``, ``gram = L L^T``; upper triangular.
- ``"svd"``: ``U = V diag(w)^{-1/2}`` (eigendecomposition); not
  triangular; less accurate on ill-conditioned matrices.
- ``ValueError``: not square, not symmetric (relative tolerance
  ``1e-12``), unknown method, a vector whose squared norm is below
  ``n * eps`` times its original norm (``"mgs2"``), not positive definite
  (``"cholesky"``, ``"svd"``).

Correspondence with the C++ code
--------------------------------

- ``Poly2D::value``, ``grd``, ``hessian``, ``laplacian`` ->
  ``values``, ``gradients``, ``hessians``, ``laplacians``,
  ``derivative_matrix``, ``laplacian_matrix``.
- ``Poly2D::set_region`` (centre ``coords_R``, ``hR = h_regn``) ->
  ``from_region``.
- ``ortho_flag`` options 1 (Cholesky), 2 (SVD), 4 (Gram-Schmidt) ->
  ``method``; option 3 (random) is not provided.
- Integrals over polygons (``compute_moment`` and the like) are part of
  Step 4 (quadrature).

.. automodule:: vemkit.polynomials
   :members:
