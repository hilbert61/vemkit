Darcy flow in layered media
===========================

Module ``vemkit.layered`` (book, Chapter 23, Sections 23.2 and 23.7).
Meshes: ``meshmanager.generators.layered_quad_mesh`` and
``layered_voronoi_mesh`` (meshmanager 0.0.16), aligned with the
interfaces, region flag = layer index.

Functions
---------

- ``layered_interfaces(layers, interfaces=None)`` -> array
  ``[0, y_1, ..., y_{L-1}, 1]``; equally spaced by default.
- ``layer_index(x, yl)`` -> layer of each point by its ordinate; a
  point on an interface goes to the layer above (quadrature points of
  aligned cells never lie on an interface).
- ``layered_tensor(values, interfaces=None)`` -> ``Tensor``
  ``kappa_j I`` in layer ``j``; zero divergence; values positive.
- ``layered_sine_solution(values)`` -> ``Solution``
  ``u = sin(pi x) sin(L pi y) / kappa(y)``, ``L = len(values)`` equal
  layers; ``u = 0`` on the interfaces and the boundary; flux
  ``kappa du/dy`` continuous; ``-div(K grad u) =
  (1 + L^2) pi^2 sin(pi x) sin(L pi y)``, independent of ``kappa``.
- ``layered_problem(values)`` -> ``EllipticProblem`` with the
  solution above and ``layered_tensor(values)``; Dirichlet on the
  whole boundary.
- ``weighted_energy_error(sol, exact, tensor, quad_degree=None)`` ->
  ``(E_K, E_K / |u|_K)``, ``E_K^2 = sum_E int_E K d . d``,
  ``d = grad u - grad Pi^nabla_k u_h``; rule of degree ``2k + 4``.
- ``layer_energy_errors(sol, exact, n_layers=None, quad_degree=None)``
  -> array of ``|u - Pi^nabla_k u_h|_{1,j} / |u|_{1,j}`` per layer
  ``j``, cells selected by region flag; ``ValueError`` if a flag is
  negative.

Solver options used with these problems
---------------------------------------

- ``solve_elliptic(mesh, k, problem, stab_scaling="trace")``: dofi
  stabilization scaled by ``nu_E = (1/(2|E|)) int_E tr K = kappa_j``
  (book eq. ``eq:pm-primal-local``); ``stab_scaling="none"``: unscaled.

Tests
-----

``tests/test_layered.py``: interfaces and layer index; tensor values
and agreement with the region flags at the quadrature points; continuity
of the solution and of its flux at the interfaces; source independent
of ``kappa``; derivatives against finite differences; patch test with
a piecewise linear solution with continuous flux (k = 1, 2, both
scalings, Voronoi and quadrilateral layered meshes); weighted error
equal to the energy error for ``K = I``; invariance of the relative
errors under a common factor of ``kappa``; layer errors with contrast
``1e4`` (scaled close to the contrast-free values, unscaled larger in
the layers with large ``kappa``); rate about 2 for ``k = 2``.
