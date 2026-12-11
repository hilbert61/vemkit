Curved edges
============

Module ``vemkit.curved`` (book, Chapter 19, Section 19.2: mapped
polynomial traces).

Edge maps
---------

- ``SegmentArc(a, b)``: ``gamma(t) = a + t (b - a)``.
- ``CircleArc(center, radius, theta0, dtheta)``:
  ``gamma(t) = c + R (cos th, sin th)``, ``th = theta0 + t dtheta``;
  ``CircleArc.through(center, radius, a, b)`` gives the shorter arc
  from ``a`` to ``b``.
- Both provide ``point(t)`` (shape ``(n, 2)``) and ``tangent(t)``.

Mesh
----

- ``disc_mesh(n_rings, n_sectors=None, radius=1.0, center=(0, 0))`` ->
  ``DiscMesh``.

  - Central regular polygon with ``n_sectors`` vertices (default
    ``4 n_rings``), ``n_rings - 1`` rings of quadrilaterals; radii
    ``j radius / n_rings``.
  - ``ValueError`` if ``n_rings < 1`` or ``n_sectors < 3``.

- ``DiscMesh``: ``mesh``, ``center``, ``radius``, ``arcs`` (boundary
  face -> ``CircleArc`` from its first to its second vertex);
  ``curved_faces(region)``: local indices of the curved edges.

Quadrature
----------

- ``fan_rule(edges, center, degree, curved=())`` -> ``(points,
  weights)``: fan of curved triangles ``c + s (gamma_e(t) - c)``;
  Gauss-Legendre with ``degree // 2 + 2`` points in ``s`` and ``t``,
  six more in ``t`` on the edges listed in ``curved``; the region must
  be star-shaped with respect to ``center``.

Class ``CurvedElement``
-----------------------

``CurvedElement(mesh, region, k, arcs)``.

- Layout: ``dofs`` (``LocalDofs``), as ``LocalElement``.
- ``edges`` (maps in the local direction), ``curved`` (local indices),
  ``fan_center`` (vertex average), ``area``, ``centroid``, ``h``
  (diameter from samples of the edges), ``basis`` (``ScaledMonomials``
  at ``centroid`` with ``h``), ``n_dofs``, ``n_poly``.
- ``rule(degree)``: ``fan_rule`` of the element.
- ``node_coords``: vertices, then the images of the Gauss-Lobatto nodes.
- ``H``, ``G_exact`` (Gram matrices of values and gradients), ``D``,
  ``B`` (Green's formula, Gauss rule with ``k + 6`` points in ``t``),
  ``G`` (``G_exact`` with the constant row), ``pi_nabla_star``,
  ``pi_nabla``, ``pi_zero_star`` (enhanced).
- ``consistency()``, ``stiffness(tau=1.0)`` (dofi), ``load(f,
  quad_degree=None)`` (default degree ``2 k + 4``).

Problem and solver
------------------

- ``DiscExact``: ``u = (1 - x^2 - y^2) e^x``, ``value``, ``gradient``,
  ``source`` (``f = e^x (x^2 + y^2 + 4 x + 3)``).
- ``METHODS = ("curved", "straight")``.
- ``solve_disc(disc, k, exact, method="curved", tau=1.0)`` ->
  ``CurvedSolution``.

  - ``"curved"``: ``CurvedElement`` on the regions with a curved edge,
    data ``exact.value`` at the boundary nodes (on the circle).
  - ``"straight"``: ``LocalElement`` everywhere (polygon), data at the
    radial projection of each boundary node onto the circle.
  - ``ValueError`` for another method; ``info``: ``tau``,
    ``n_unknowns``.

- ``CurvedSolution``: ``disc``, ``k``, ``method``, ``gdofs``, ``u``,
  ``info``; ``n_dofs``, ``element(region)``, ``local_dofs(region)``.

Errors
------

- ``compute_curved_errors(sol, exact, quad_degree=None)`` ->
  ``CurvedErrorRecord``: ``k``, ``method``, ``n_region``, ``n_dofs``,
  ``h_max`` (of the polygonal mesh), ``h1_rel``
  (``|u - Pi^nabla u_h|_{1,h} / |u|_1``), ``l2_rel``
  (``||u - Pi^0 u_h||_0 / ||u||_0``), ``area`` (measure of the domain
  of the method); default rule degree ``2 k + 6``.
- ``write_curved_csv(path, records)``.

Scope
-----

- Circular arcs, Laplacian, Dirichlet data; no polynomial-preserving
  space, no interfaces, no 3D.
