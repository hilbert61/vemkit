General elliptic problems
=========================

Modules ``vemkit.coefficients``, ``vemkit.elliptic``, the class
``vemkit.problems.EllipticProblem`` and the script
``examples/elliptic_convergence.py``. Problem:
``-div(K grad u) + b . grad u + c u = f``.

vemkit.coefficients
-------------------

- ``Tensor(name, value, divergence, constant=False)``:
  ``value(x) -> (n, 2, 2)``; ``divergence(x) -> (n, 2)``,
  ``d_j = dK_0j/dx + dK_1j/dy`` (C++ ``Kder``); ``trace(x)``.
- ``VectorField(name, value, divergence)``: ``(n, 2)``, ``(n,)``.
- ``ScalarField(name, value)``: ``(n,)``.
- ``constant_tensor(matrix)`` (``ValueError`` unless symmetric positive
  definite), ``identity_tensor()``, ``constant_vector(b)``,
  ``constant_scalar(c)``.
- ``permeability(flag, kxx=1, kyy=1, kxy=0, alpha=0)`` (C++
  ``perm_flag``; ``PERM_FLAGS``):

  - ``0``: ``[[kxx, kxy], [kxy, kyy]]``.
  - ``1``: ``R(alpha) diag(kxx, kyy) R(alpha)^T``, ``alpha`` in degrees,
    ``R`` counterclockwise (the C++ class converts the angle with
    ``180/pi`` and uses the opposite sign of ``K_xy``; not reproduced).
  - ``2``: ``[[(x+1)^2 + y^2, -xy], [-xy, (x+1)^2]]`` (BLS 1);
    ``4``: ``[[1 + y^2, -xy], [-xy, 1 + x^2]]`` (BLS 3).
  - ``5``: ``(x^2 + y^3 + 1) exp(x + y) I``.
  - ``60``: ``(1 + 0.01 (x + y)) I``; ``61``: ``(1 + 0.01 exp(x + y))
    I``; ``62``: ``[[1 + x + y, -xy], [-xy, 1 + x + y]]``; ``63``:
    ``[[100, x + y], [x + y, 100]]``; ``64``: ``[[1 + y^2, -xy sin(2 pi
    xy)], [., 1 + x^2]]``.
  - Not available: ``3`` (two zones), multiple-tensor maps.

- ``velocity(pblm_flag, vx=0, vy=0)``, ``reaction(pblm_flag, c=0)``
  (C++ ``pblm_flag``; ``PBLM_FLAGS``):

  - ``0``: ``b = (vx, vy)``, ``c`` constant.
  - ``2``: ``b = (vx x, vy y)``, ``c`` constant.
  - ``3``: ``b = (vx (-2y^2 - x + 1), vy (3x^2 - 2y + 3))``,
    ``c = x^2 + y^3 + 1``.

vemkit.problems (additions)
---------------------------

- ``Solution.hessian`` for every solution; new flags ``4``, ``40``,
  ``5``, ``7`` (see the solver reference).
- ``EllipticProblem(exact, diffusion=None, advection=None,
  reaction=None, dirichlet=None)``:

  - ``f(x) = -(K : Hess u + div K . grad u) + b . grad u + c u``.
  - ``g_neumann(x, n) = K grad u . n`` (conormal flux).
  - Default ``diffusion``: identity; ``None`` advection/reaction: term
    absent.

vemkit.elliptic
---------------

- ``gradient_projection(el)`` -> ``(2, n_poly(k-1), n_dofs)``:
  ``Pi0_{k-1} d_s`` in the scaled monomials of degree ``k - 1``;
  ``H_{k-1}^{-1} C_s``, ``C_s`` = Gauss-Lobatto boundary term minus
  ``|E| D_s^T`` on the moments (C++ ``matPi0x``, ``matPi0y``).
- ``weighted_gram(el, weight, degree_a, degree_b, quad_degree=2k+4)``
  -> ``int_E w m_a m_b``; extra axes of ``weight`` first.
- ``diffusion_matrix(el, tensor, *, stab="dofi", projector="nabla",
  tau=1, floor=1, stab_scaling="trace", quad_degree)``:

  - ``sum_st P_s^T int K_st m m P_t + nu_E tau (I - P)^T S0 (I - P)``.
  - ``stab_scaling="trace"``: ``nu_E = (1 / (2|E|)) int_E tr K``
    (``= 1`` for ``K = I``); ``"none"``: ``nu_E = 1`` (C++).
  - ``K = I``, ``k = 1``: equal to ``LocalElement.stiffness``.

- ``advection_matrix(el, field, form="ext", quad_degree)``:

  - ``"ext"``: ``Pi0*^T sum_s int b_s m m_{k-1} P_s`` (``b .
    Pi0_{k-1} grad u``).
  - ``"int"``: ``b . grad Pi0_k u`` (first papers).

- ``reaction_matrix(el, field, stabilize=False, quad_degree)``:
  ``Pi0*^T int c m m Pi0*``; ``stabilize``: plus ``c_E |E| (I -
  Pi0)^T (I - Pi0)``, ``c_E`` mean of ``c``.
- ``assemble_elliptic(mesh, k, problem, *, stab, projector, tau, floor,
  stab_scaling, advection_form, reaction_stab, constant, quad_degree)``
  -> ``(K, F, gdofs)``.
- ``solve_elliptic(mesh, k, problem, **options)`` ->
  ``DiscreteSolution``; sparse LU; ``options`` stored in
  ``DiscreteSolution.options``.
- ``vemkit.solve.solve_with_boundary_conditions(mesh, K, F, gdofs,
  problem)`` -> ``(u, residual, stats)``: Neumann load, Dirichlet elimination,
  solve (shared by both solvers).

Comparison with the C++ code (gradient-projector version)
---------------------------------------------------------

- Same consistency term (``stiffness_matrix_consistency_EXT``).
- C++ stabilization: ``uR = 1`` -> ``stab_scaling="none"``;
  ``diff_stab_flag = 0`` -> ``projector="zero"``, ``1`` ->
  ``"nabla"``.
- C++ errors: ``Pi0_k`` for ``L2`` and ``H1`` -> ``h1="zero"``.
- The C++ code assembles diffusion only; compare with ``adve = reac =
  0``.

examples/elliptic_convergence.py
--------------------------------

- ``--soln --a --b --c --m``; ``--perm --kxx --kyy --kxy --alpha``.
- ``--pblm`` (0, 2, 3), ``--adve 1 --vx --vy``, ``--reac 1
  --reac-coef``.
- ``--k --mesh --wx --wy --n``; ``--stab --projector --stab-scaling
  --advection-form --reaction-stab``; ``--l2 --h1``; ``--out``;
  ``--write-meshes``.

Tests
-----

- Tensors, velocities: symmetry, positivity, divergence vs finite
  differences; rotated tensor eigenvectors.
- Solutions: Hessians vs finite differences; flags 4, 5 are
  ``K``-harmonic; flag 7 vanishes on ``x = 1`` and ``y = 1``;
  ``EllipticProblem.f`` vs finite differences of the flux.
- ``gradient_projection`` exact on ``P_k`` (``k = 1 .. 5``).
- ``K = I``, ``k = 1``: same matrix and solution as the Poisson solver.
- Patch test ``k = 1 .. 4``, 8 mesh families, constant ``K``, ``b``,
  ``c``; all options.
- Optimal rates: BLS tensor with pblm 3 coefficients (``k = 1 .. 3``),
  flags 4 and 5 with ``kyy / kxx = 0.1`` (``k = 1, 2``).
