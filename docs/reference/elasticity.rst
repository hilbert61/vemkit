Linear elasticity: the local element
====================================

Module ``vemkit.elasticity`` (book, Chapter 20, Sections 20.2-20.3).
Plane elasticity, Lame parameters ``lam >= 0``, ``mu > 0``, degree
``k >= 1``.

Degrees of freedom
------------------

- Each component: the dofs of ``vemkit.local2d.LocalElement`` (vertex
  values, ``k - 1`` Gauss-Lobatto values per edge, scaled moments of
  degree ``k - 2``).
- Local order: component by component, ``[0, n)`` for ``u_x``,
  ``[n, 2n)`` for ``u_y``; ``component_dofs(c)`` returns the slice.

Vector basis of ``[P_k]^2``
---------------------------

- 0, 1: translations; 2: rotation ``(m_y, -m_x)``; then ``(m_a, 0)``,
  ``|a| >= 1``, and ``(0, m_a)``, ``|a| >= 1``, ``a != (1, 0)``.
- ``T``: the basis in the component basis ``(m_a, 0), (0, m_a)``.

Functions
---------

- ``lame_from_young(E, nu)`` -> ``(lam, mu)``, plane strain,
  ``-1 < nu < 1/2``.

Classes
-------

- ``ElasticLocalElement(mesh, region, k, lam, mu)``

  - Sizes: ``n_scalar``, ``n_dofs = 2 n_scalar``, ``n_vpoly``.
  - Exact Gram matrices in the vector basis: ``G_eps`` (``int eps :
    eps``), ``G_div`` (``int div div``), ``G_C = 2 mu G_eps + lam
    G_div``.
  - ``D`` (dofs of the basis), ``R`` (rigid-motion conditions: boundary
    means of ``u_x``, ``u_y``, ``u . t``), ``B_green`` (``int eps(q_A) :
    eps(v)``, Green's formula), ``B_div`` (``int div q_A div v``).
  - ``B(energy)``, ``G(energy)``, ``pi_star(energy)``, ``pi(energy)``
    with ``energy="eps"`` (strain-energy projection,
    ``eq:ela-projection``) or ``energy="C"`` (projection orthogonal for
    the elastic energy).
  - ``pi_div_star``: ``L^2`` projection of ``div v`` onto ``P_{k-1}``
    (``eq:ela-div-proj``), scaled monomial coefficients.
  - ``stiffness(form="standard", tau=1.0)``:

    - ``"standard"``: ``Pi^C``, consistency ``G_C``, stabilization
      ``tau (2 mu + lam) (I - Pi^C)^T (I - Pi^C)``;
    - ``"split"``: ``2 mu (consistency G_eps with Pi^eps + tau (I -
      Pi^eps)^T (I - Pi^eps)) + lam pi_div_star^T H_{k-1}
      pi_div_star`` (``eq:ela-split-form``).

  - ``load(f, load="low", quad_degree=None)``, ``f(points) -> (m, 2)``:
    ``"low"`` (``eq:ela-load``: ``Pi^0_{k-2}``, vertex average for
    ``k = 1``) or ``"enhanced"`` (enhanced ``Pi^0_k`` per component).
  - ``dof_values(func)``, ``func(points) -> (m, 2)``.
  - ``projected_strain(u_local, points, energy="eps")`` -> ``(m, 3)``:
    ``eps_11, eps_22, eps_12``.
  - ``projected_stress(u_local, points, form="standard")`` -> ``(m,
    3)``: ``sigma_11, sigma_22, sigma_12``; split form with
    ``Pi^0_{k-1} div u`` in the volumetric part.

Notes
-----

- With ``Pi^eps`` in the standard form, (H1) holds for ``k <= 2`` and
  fails for ``k >= 3`` (test
  ``test_strain_projection_breaks_consistency_of_standard_form``).
- On triangles with ``k = 1``, both forms equal the linear finite
  element matrix (no stabilization).

Global solver (step 14b)
------------------------

Exact fields:

- ``SeparableField(terms, name)``: ``u_c = sum coef g(x) h(y)``,
  ``terms`` of ``(c, coef, g, h)`` with ``g(t, n)`` the ``n``-th
  derivative; methods ``derivative(x, a, b)``, ``value``, ``gradient``
  (``G[:, i, j] = d u_i / d x_j``), ``divergence``, ``strain``
  (``eps_11, eps_22, eps_12``), ``laplacian``, ``grad_div``.
- ``polynomial_field(k, seed=0)``: random vector polynomial of degree
  ``k``.
- ``smooth_field(lam, mu)``: ``curl psi + mu/(mu + lam) grad phi``,
  ``psi = sin^2(pi x) sin^2(pi y)``, ``phi = sin(pi x) sin(pi y)``,
  unit square; pressure and load bounded in ``lam``.

Problem:

- ``ElasticProblem(exact, lam, mu, dirichlet=None)``: ``f = -mu Delta
  u - (lam + mu) grad div u``; ``stress``, ``pressure``,
  ``g_dirichlet``, ``traction(x, normal)``, ``dirichlet_faces``,
  ``neumann_faces`` (same selector convention as
  ``vemkit.problems.PoissonProblem``).

Solver:

- ``elastic_local_systems(mesh, k, problem, gdofs, *, form, tau, load,
  quad_degree)`` -> iterator of ``(g, ke, fe)``.
- ``solve_elasticity(mesh, k, problem, *, form="standard", tau=1.0,
  load="low", quad_degree=None)`` -> ``ElasticSolution``; raises
  ``ValueError`` without Dirichlet faces.
- ``ElasticSolution``: ``mesh, k, gdofs, lam, mu, u, residual,
  options, info``; ``n_dofs = 2 N_s``, ``local_to_global(r)``,
  ``local_dofs(r)``, ``element(r)``, ``vertex_values()`` -> ``(nV,
  2)``.
- Global order: ``u[c N_s + i]``.

Errors:

- ``compute_elastic_errors(sol, problem, quad_degree=None)`` ->
  ``ElasticErrorRecord`` with ``h1`` (``Pi^C`` or ``Pi^eps`` by form),
  ``l2`` (enhanced ``Pi^0_k``), ``stress`` (Frobenius), ``pressure``
  (``lam Pi^0_{k-1} div u_h`` split, ``lam div Pi^C u_h`` standard);
  absolute and relative values; fields ``h_max``, ``n_dofs`` work with
  ``vemkit.errors.convergence_rates``.
- ``write_elastic_csv(path, records)``.
