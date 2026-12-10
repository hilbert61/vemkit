The heat equation
=================

Module ``vemkit.parabolic`` (book, Chapter 24, Sections 24.1-24.2 and
24.7). Dirichlet conditions on the whole boundary.

Problems
--------

- ``HeatProblem(solution_at, time_derivative, name="")``:
  ``exact(t)`` -> ``Solution`` at time ``t``; ``f(x, t) = u_t -
  Delta u``; ``g_dirichlet(x, t)``; ``dirichlet_faces(mesh)`` (all
  boundary faces).
- ``heat_sine_problem(decay=1.0)``: ``u = exp(-decay t) sin(pi x)
  sin(pi y)`` on the unit square, zero on the boundary,
  ``f = (2 pi^2 - decay) u``.
- ``heat_polynomial_problem(sol, a=1.0, b=1.0)``: ``u = (a + b t)
  sol(x)``; with ``sol`` a polynomial of degree ``<= k`` every scheme
  reproduces it to round-off (patch test).

Matrices
--------

- ``heat_matrices(mesh, k, *, stab="dofi", projector="nabla", tau=1.0,
  floor=1.0, tau_mass=1.0, constant="vertex_average",
  quad_degree=None)`` -> ``HeatMatrices``:

  - ``A``: stiffness, ``LocalElement.stiffness(stab, projector, tau,
    floor)``;
  - ``M``: mass, ``LocalElement.mass(tau_mass)``; ``tau_mass = 0``
    gives the unstabilized form (local rank ``dim P_k``);
  - ``Q``, ``xq``: load operator, ``F(t) = Q @ f(xq, t)`` equals the sum
    of ``LocalElement.load`` (rule of degree ``2k + 4`` by default);
    ``load(f, t)``;
  - ``gdofs``, ``fixed`` (Dirichlet nodal dofs), ``free``, ``options``.

- ``pencil_max_eigenvalue(A, M, free=None)`` -> largest eigenvalue of
  ``A x = lambda M x`` on ``free``; ``1 / mu_min`` with ``mu_min`` the
  smallest eigenvalue of ``M x = mu A x``: dense ``scipy.linalg.eigh``
  up to 200 unknowns, otherwise ``eigsh`` in shift-invert mode at
  ``sigma = -s tr(M)/tr(A)`` with ``s = 1e-6, 1e-10, 1e-14`` tried in
  turn until ARPACK converges (``ncv = 40``, ``maxiter = 1000``;
  ``RuntimeError`` if none does); ``inf`` if ``mu_min <= 1e-12
  tr(M)/tr(A)``.

Time stepping
-------------

- ``solve_heat(mesh, k, problem, *, theta=1.0, dt, n_steps,
  initial="elliptic", record_energy=False, mats=None, **options)`` ->
  ``HeatResult``:

  - scheme ``(M + theta dt A) U^n = (M - (1 - theta) dt A) U^{n-1} +
    dt (theta F^n + (1 - theta) F^{n-1})``; Dirichlet values at
    ``t_n`` by elimination; one ``splu`` factorization;
  - ``theta`` in ``[0, 1]`` (1 backward Euler, 1/2 Crank-Nicolson, 0
    explicit Euler with consistent mass);
  - ``initial="elliptic"``: VEM Poisson solution with source
    ``-Delta u_0`` and data ``u_0`` (same stiffness options);
    ``"interpolant"``: dofs of ``u_0``;
  - ``mats``: reuse matrices; then ``options`` must be empty;
  - ``ValueError`` for ``theta`` outside ``[0, 1]``, ``dt <= 0``,
    ``n_steps < 1``, an unknown ``initial``, or ``mats`` with options.

- ``HeatResult``: ``solution`` (``DiscreteSolution`` at ``t_final``;
  use ``compute_errors(result.solution, problem.exact(t_final))``),
  ``t_final``, ``theta``, ``dt``, ``n_steps``, ``energy`` (``m_h(U^n,
  U^n)^(1/2)``, ``n = 0..n_steps``, if ``record_energy``), ``info``
  (``n_dofs``, ``n_unknowns``, ``initial``, ``tau_mass``).

Tests
-----

``tests/test_parabolic.py``: source and boundary values of the sine
problem; patch test (polynomial of degree ``k`` times ``1 + 2t``,
``k = 1, 2, 3``, three schemes, both initial values, Voronoi and
distorted quadrilateral meshes); load operator against the element
loads; temporal orders 1 (backward Euler) and 2 (Crank-Nicolson) against
a reference with ``dt = 1/8192``; energy decay for ``theta = 1, 0.75,
0.5``; explicit Euler stable at ``0.95 * 2/lambda_max`` and unstable at
``1.05 * 2/lambda_max``; sparse and dense pencil eigenvalues agree;
singular mass gives ``inf``;
``lambda_max h^2`` constant on uniform squares (``n = 32, 64``, within
3 percent); local rank of the unstabilized mass; spatial orders ``k`` and
``k + 1`` for ``k = 1, 2`` (Crank-Nicolson, ``dt = 1/256``); argument
checks.
