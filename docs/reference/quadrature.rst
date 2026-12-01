Quadrature
==========

Module ``vemkit.quadrature``. Rules are ``(points, weights)``.

Segments
--------

- ``gauss_legendre(n)`` -> points, weights on ``[0, 1]``; ``n >= 1``;
  exact to degree ``2n - 1``; weights sum to 1.
- ``gauss_lobatto(n)`` -> points ``0, ..., 1`` and weights; ``n >= 2``;
  exact to degree ``2n - 3``; interior points = roots of
  ``P'_{n-1}`` (via Gauss-Jacobi ``(1, 1)``). Edge nodes of degree
  ``k``: ``gauss_lobatto(k + 1)``; equal to the C++ ``set_face_dofs``
  formulas for ``k = 1..5``.
- ``segment_rule(p0, p1, rule)`` -> points ``(n, dim)``, weights times
  ``|p1 - p0|``; runs from ``p0`` to ``p1``.

Triangles
---------

- ``triangle_rule(degree)`` -> rule on ``(0,0), (1,0), (0,1)``; collapsed
  product ``(u, v) -> (u (1 - v), u v)``, Gauss-Jacobi ``(0, 1)`` in
  ``u``, Gauss-Legendre in ``v``; ``(degree // 2 + 1)**2`` points;
  exact to degree ``2 (degree // 2) + 1``; positive weights summing to
  1/2; interior points.
- ``map_triangle(rule, a, b, c)`` -> affine image; weights times
  ``2 |T|`` (signed: negative for clockwise ``a, b, c``).

Polygons
--------

- ``polygon_area_centroid(vertices)`` -> signed area, centroid.
- ``polygon_rule(vertices, degree, center=None)`` -> sub-triangles
  ``(center, V_i, V_{i+1})``; default centre = centroid; exact to
  ``degree``; positive weights. ``ValueError`` if clockwise or not
  star-shaped with respect to the centre.
- ``region_rule(mesh, region, degree)`` -> ``polygon_rule`` with
  ``mesh.coords_R(region)`` as centre; falls back to
  ``triangulated_rule`` if the region is not star-shaped with respect
  to its centroid (e.g. ``builtin_mesh(811, 8, wx=0.1, wy=0.1)``).
- ``ear_clipping(vertices)`` -> ``(n - 2, 3)`` int array of
  counterclockwise triangles of a simple counterclockwise polygon;
  ``ValueError`` otherwise.
- ``triangulated_rule(vertices, degree)`` -> ``triangle_rule(degree)``
  on the ear-clipping triangles; exact to ``degree``; positive
  weights.
- ``monomial_integrals(basis, vertices, degree=None)`` -> ``int_E
  m_alpha`` for ``|alpha| <= degree`` (default ``basis.degree``), in the
  order of ``exponents(degree)``; boundary formula
  ``1/(2 + |alpha|) sum_e ((x_e - x_E) . n_e) int_e m_alpha``;
  Gauss-Legendre with ``degree // 2 + 1`` points per edge; any simple
  counterclockwise polygon, any centre; 2D only.
- ``gram_matrix(basis, vertices)`` -> ``H[i, j] = int_E m_i m_j`` (C++
  ``matH``).
- ``stiffness_gram(basis, vertices)`` -> ``int_E grad m_i . grad m_j``
  (C++ ``matG`` before the replacement of row 0).

Not included (decisions of 1 Dec 2026)
---------------------------------------

- Tables of triangle rules of the C++ code (Wandzura, Strang, VEM36,
  Gauss); may be added as options later.
- Tanh-sinh rules for singular integrands (not in release 1).

.. automodule:: vemkit.quadrature
   :members:
