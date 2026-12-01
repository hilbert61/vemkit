Degrees of freedom and local element
====================================

Modules ``vemkit.dofs`` and ``vemkit.local2d``. Book: Chapters 3-5.

LocalDofs
---------

``LocalDofs(mesh, region, k)``, ``k >= 1``.

- Numbering (C++ ``VEM_Region::set_face_dofs``):

  - vertices ``0 .. n-1``; vertex ``i`` is the first vertex of edge ``i``;
  - edge nodes ``n + i (k-1) + q``, ``q = 0 .. k-2``, counterclockwise as
    seen from the region (Gauss-Lobatto interior nodes);
  - moments ``k n + alpha``, ``|alpha| <= k-2``, value
    ``(1/|E|) int_E v m_alpha``.

- Sizes: ``n_vertex``, ``n_edge_nodes = n (k-1)``, ``n_interior =
  dim P_{k-2}``, ``n_nodes = k n``, ``n_dofs = k n + k (k-1)/2``.
- Indices: ``vertex_dofs()``, ``edge_node_dofs(edge=None)``,
  ``interior_dofs()``, ``edge_dofs(edge)`` (``k + 1`` nodes: first
  vertex, interior nodes, second vertex; C++ ``ilV``).
- Geometry: ``vertex_coords`` ``(n, 2)``, ``node_coords`` ``(k n, 2)``,
  ``edge_rule(edge)`` -> points, weights (times length), dofs.

GlobalDofs
----------

``GlobalDofs(mesh, k)`` (C++ ``Solver::vem_set_gdof``).

- ``n_dofs = nV + (k-1) nF + nR k(k-1)/2``.
- Vertex ``V`` -> ``V``; edge node of level ``q = 1 .. k-1`` of face
  ``F`` (from face vertex 0 to vertex 1) -> ``edge_node(F, q) = nV + nF
  (q-1) + F``; moment ``alpha`` of region ``E`` -> ``interior(E, alpha)
  = nV + (k-1) nF + nR alpha + E``.
- ``local_to_global(region)``: levels reversed when
  ``ok_regn_face(region, i)`` is false; cached.
- ``node_coords``: ``(nV + (k-1) nF, 2)``.
- ``boundary_dofs()``: sorted boundary vertices and edge nodes of
  boundary faces.

dof_values
----------

``dof_values(func, mesh, region, k, quad_degree=2k)``: ``func(points)``
at the nodes; moments by ``region_rule`` (centroid sub-triangles).

LocalElement
------------

``LocalElement(mesh, region, k, constant="vertex_average")``.

- ``constant``: ``"vertex_average"`` (default) or ``"boundary_mean"``
  (``k = 1`` only; ``ValueError`` for ``k >= 2``). For ``k >= 2`` the
  cell mean is used.
- Attributes: ``dofs`` (``LocalDofs``), ``basis``
  (``ScaledMonomials.from_region``), ``area``, ``n_dofs``, ``n_poly``.
- Matrices (cached; ``ndof = n_dofs``, ``npoly = n_poly``):

  - ``D`` ``(ndof, npoly)``: nodal values of ``m_alpha``; interior rows
    ``H[:dim P_{k-2}] / |E|``.
  - ``B`` ``(npoly, ndof)``: Gauss-Lobatto boundary term; ``-|E| L^T``
    on the moments (``L`` = ``basis.laplacian_matrix()``); row 0 =
    constant condition.
  - ``G = B D``; ``G_exact``: ``stiffness_gram`` with the same row 0
    (check).
  - ``pi_nabla_star = G^{-1} B`` ``(npoly, ndof)``; ``pi_nabla = D
    pi_nabla_star`` ``(ndof, ndof)``.
  - ``H`` ``(npoly, npoly)`` = ``gram_matrix``.
  - ``C`` ``(npoly, ndof)``: ``|E|`` on the moment of the same index
    for ``|alpha| <= k-2``; rows of ``H pi_nabla_star`` for ``|alpha| =
    k-1, k``.
  - ``pi_zero_star = H^{-1} C``; ``pi_zero = D pi_zero_star``.

- Accuracy of ``pi_*_star @ D = I`` (scaled monomials, test meshes):
  about ``1e-15`` (k = 1) to ``3e-9`` (k = 5).

Differences from the C++ code
-----------------------------

- Volume term of ``B`` from the exact Laplacian matrix instead of
  ``(Lap m, m) H2^{-1}``.
- ``boundary_mean`` option for ``k = 1``.
- Linear solves instead of explicit inverses.

.. automodule:: vemkit.dofs
   :members:

.. automodule:: vemkit.local2d
   :members:
