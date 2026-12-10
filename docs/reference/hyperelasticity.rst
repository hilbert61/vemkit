Hyperelasticity: the lowest-order local element
===============================================

Module ``vemkit.hyperelasticity`` (book, Chapter 21, Sections 21.1,
21.3, 21.4). Plane strain, degree ``k = 1``, Lame parameters
``lam >= 0``, ``mu > 0``.

Conventions
-----------

- Unknowns: vertex values, ordered by component, ``u[c * N + i]``.
- Vertices of the region counterclockwise (checked).
- Fourth-order tangents: ``A[i, J, k, L] = d P_iJ / d F_kL``;
  ``vec(F)[2 i + J] = F_iJ``.

Classes
-------

- ``NeoHookean(lam, mu)``

  - ``shear_energy(F)``, ``shear_stress(F) = mu (F - F^{-T})``,
    ``shear_tangent(F)``.
  - ``vol_energy(J) = lam/2 (ln J)^2``, ``vol_d1(J)``, ``vol_d2(J)``.
  - ``energy(F)``, ``stress(F)``, ``tangent(F)``: pointwise law
    ``W_s(F) + U(det F)``.
  - Raises ``ValueError`` if ``det F <= 0`` or ``J <= 0``.

- ``HyperelasticLocalElement(mesh, region, material, stab="shear")``

  - ``stab``: ``"initial"`` (``alpha = 2 mu + lam``), ``"shear"``
    (``alpha = mu``), ``"trace"`` (``alpha = tr A(F_E) / 4`` at a
    frozen state), ``"none"`` (``alpha = 0``).
  - ``n_dofs = 2 N``; ``X`` (vertex coordinates); ``area``.
  - ``q`` (``N x 2``): ``Pi^0_0 grad u = sum_i u_i (x) q_i``.
  - ``B`` (``4 x 2N``): ``d vec(F_E) / d u``.
  - ``deformation_gradient(u)``: ``F_E = I + Pi^0_0 grad u``.
  - ``volume_ratio(u)``: ``J_E`` = deformed area / reference area.
  - ``P``: ``Pi^nabla_1`` in the vertex basis (one component);
    ``S``: dofi matrix of ``(I - Pi^nabla_1) u`` (both components).
  - ``alpha(u_frozen=None)``: scaling; ``u_frozen`` used by
    ``"trace"`` only (default: reference configuration).
  - ``energy(u, u_frozen=None)``: ``|E| W_s(F_E) + |E| U(J_E) +
    alpha/2 u^T S u``.
  - ``residual(u, u_frozen=None)``: gradient of the energy.
  - ``tangent(u, u_frozen=None)``: Hessian of the energy at fixed
    ``alpha`` (symmetric).

- ``HyperelasticProblem(material, g_dirichlet=None, traction=None,
  dirichlet=None)``

  - ``g_dirichlet(points) -> (m, 2)``: displacement at full load
    (default zero); ``traction(points, normal) -> (m, 2)``: nominal
    traction per unit reference length (default zero); ``dirichlet(
    midpoints) -> bool``: Dirichlet faces (default: whole boundary).
  - Methods ``g_dirichlet``, ``traction``, ``dirichlet_faces(mesh)``,
    ``neumann_faces(mesh)``.

- ``HyperelasticSolution``: ``mesh``, ``u`` (``u[c * nv + v]``),
  ``stab``, ``steps`` (per step: ``t``, ``iterations``, ``residuals``,
  ``increments``, ``reference``, ``halvings``), ``info``
  (``n_dofs``, ``n_unknowns``, ``tol``, ``criterion``); ``vertex_values()`` (``nv x 2``); ``newton_iterations``.

Functions
---------

- ``solve_hyperelastic(mesh, problem, *, stab="shear", n_steps=10,
  tol=1e-10, max_iter=25, max_halvings=10, criterion="residual")``

  - Load factor ``t = s / n_steps``, ``s = 1, ..., n_steps``; Dirichlet
    values and tractions scaled by ``t``.
  - First iteration of each step: linearized step with the Dirichlet
    increment.
  - Stop when ``||R_free|| <= tol * max(||R_0||, ||F_t||)``; with
    ``criterion="increment"`` also when the last update satisfies
    ``||du|| <= tol * ||u - u_prev||``.
  - ``"trace"`` scaling frozen at the previous step.
  - Updates that invert an element are halved (``max_halvings``).
  - Raises ``ValueError`` without Dirichlet faces; ``RuntimeError`` if
    Newton does not converge in ``max_iter`` iterations or a state
    cannot be made valid.

Constant
--------

- ``STABILIZATIONS = ("initial", "shear", "trace", "none")``.

Tests (``tests/test_hyperelasticity.py``)
-----------------------------------------

- Material stress and tangent against finite differences (shear part
  and full law); small-strain limit at ``F = I``; rejection of
  inverted states.
- Energy projection reproduces linear fields; affine deformations
  exact (``F_E``, ``J_E``, zero stabilization); linearization of
  ``J_E`` equals the projected divergence.
- Residual and tangent against finite differences for every scaling
  on six mesh families; reference state stress free.
- At rest, without stabilization: tangent equals
  ``ElasticLocalElement(..., k=1).stiffness("split", tau=0)``.
- Scalings at rest: ``2 mu + lam``, ``mu``, ``(6 mu + 2 lam)/4``, 0.
- Energy invariant under ``u* = Q u + (Q - I) X + c`` (book,
  Remark 21.4).
- Global: patch tests with Dirichlet data on the whole boundary and
  with nominal tractions; quadratic convergence of Newton's method
  (cantilever, three scalings); small-load agreement with the linear
  problem at rest (error ratio about 4 when the load is halved); path
  independence for fixed scalings; error handling.
