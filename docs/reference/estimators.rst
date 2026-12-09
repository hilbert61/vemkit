The residual estimator and the adaptive loop
============================================

Module ``vemkit.estimators`` (book, Chapter 14). Conforming method,
Poisson problem, two dimensions, degrees ``k >= 1``.

Local estimator
---------------

For an element ``E`` of diameter ``h_E`` and ``Pi = Pi^nabla_k``:

- ``eta_r[E] = h_E^2 ||f + Lap Pi u_h||_E^2`` (element rule of degree
  ``quad_degree``, default ``2k + 4``);
- ``eta_j[E] = sum_e (1/2) h_E ||[grad Pi u_h . n]||_e^2`` over the
  interior edges ``e`` of ``E``, plus ``h_E ||g_N - grad Pi u_h . n||_e^2``
  over its Neumann edges (Gauss-Legendre, ``k + 1`` points);
- ``eta_s[E] = tau S_E((I - P) u_h, (I - P) u_h)`` with ``stab``,
  ``projector`` (``P``), ``tau`` and ``floor`` taken from
  ``sol.options``; negative round-off is clipped to zero.

Functions
---------

- ``residual_estimator(sol, problem, *, quad_degree=None)`` ->
  ``EstimatorRecord``.
- ``dorfler_mark(eta2, theta=0.5)`` -> ``ndarray`` of int: the smallest
  set, largest contributions first, whose sum is at least
  ``theta * sum(eta2)``; ``ValueError`` unless ``0 < theta <= 1``.
- ``max_collinear_run(mesh, tol=1e-10)`` -> int: largest number of
  consecutive collinear vertices on a side of a region (hanging nodes
  on one side).
- ``adaptive_solve(mesh, k, problem, *, theta=0.5, max_dofs=None,
  max_iter=30, exact=None, quad_degree=None, **options)`` ->
  ``(steps, sol)``.

  - Loop: ``solve_poisson`` (with ``options``), ``residual_estimator``,
    ``dorfler_mark``, ``meshmanager.refine.refine_polygonal`` with the
    region and vertex levels carried between iterations.
  - Stops after the first solve with ``n_dofs >= max_dofs`` or after
    ``max_iter`` solves.
  - ``steps``: list of ``AdaptiveStep``; ``sol``: solution on the last
    mesh.

Classes
-------

- ``EstimatorRecord``: ``eta_r``, ``eta_j``, ``eta_s`` (arrays of
  squares, one entry per region); ``eta2`` (their sum), ``eta``
  (global estimator), ``total(name)`` (``name`` in ``r``, ``j``,
  ``s``).
- ``AdaptiveStep``: ``iteration``, ``n_region``, ``n_dofs``, ``eta``,
  ``eta_r``, ``eta_j``, ``eta_s`` (global totals), ``n_marked`` (0 at
  the last step), ``max_hanging``; with ``exact``: ``h1_abs``,
  ``h1_rel`` (``compute_errors``) and ``effectivity = eta / h1_abs``.

Problem
-------

- ``vemkit.problems.lshape_solution()``: ``r^(2/3) sin(2 theta / 3)``,
  ``theta`` in ``[0, 2 pi)``; harmonic; zero on the edges at the
  reentrant corner of ``meshmanager.generators.lshaped_domain_mesh``
  (domain ``(-1, 1)^2`` minus ``[0, 1] x [-1, 0]``).

Tests
-----

``tests/test_estimators.py``: zero estimator for polynomial solutions
(``k = 1, 2, 3``, Dirichlet and mixed conditions); scaling of
``eta_s`` with ``tau``; effectivity index in ``(0.5, 10)`` with ratio
below 1.5 on uniform squares (``k = 1, 2``); Dorfler marking;
hanging-node count after one and two refinements; the L-shape solution
(boundary values, Laplacian, gradient); adaptive run on the L-shape,
``k = 1``, 1500 unknowns: rate below ``-0.4`` in ``N``, effectivity in
``(1, 5)``, at most four hanging nodes on a side.
